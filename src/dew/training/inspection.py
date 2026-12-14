"""Live inspection of a run's parameters, gradients and updates (row 2317).

A run names what it watches (`Inspection`): parameter paths by glob, the trees whose leaves at those paths
it summarizes, and every how many windows of steps. The summaries are reduced inside the jitted step,
over the global arrays (each process's share reduced in the one SPMD program, replicas counted once), so
only scalars leave the devices; they ride the step's commit telemetry (`dew.training.transaction.Committed`)
and are read one log late off the step loop (`dew.training.interval.LogWriter`). A run with no inspection
compiles its step unchanged; one with an inspection compiles a second, sampled step, which the loop takes
on the steps it samples."""

from __future__ import annotations

import dataclasses
import fnmatch
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from dew.distributed.batches import split_fields
from dew.nn.inspection import Watched, statistics
from dew.nn.sharding import layers_of
from dew.optim import parameter_name
from dew.state import occupied, refuse_unreplayed

if TYPE_CHECKING:
    from dew.batch import Batch
    from dew.training.trainer import Trainer

Target = Literal["params", "grads", "updates", "deltas"]
"""What a summary reads at a sampled commit: the parameters the update applies to, the pooled gradient the
optimizer is handed (unscaled, before its own transforms such as clipping), the optimizer's update, and the
parameters' actual change (`deltas`), which a constraint's projection or a post-step effect makes differ
from the update."""


@dataclasses.dataclass(frozen=True)
class Inspection:
    """What a run watches and how often (row 2317).

    `paths` are globs over a parameter's path under `params` (`dew.optim.parameter_name`:
    `layers_0/attn/q_proj/kernel`, `*norm*`), as a `ParamGroup`'s patterns are; each leaf a glob
    selects is summarized on its own, for each target: its mean, standard deviation, root mean square,
    largest magnitude, non-finite share and zero fraction. Every sampled step also reports each
    target's global L2 norm, over every parameter, and the update-to-weight ratio,
    ||update|| / ||params||. `every` is the windows of the run's accumulation steps between samples
    (`samples`): the update that commits in each, every `every`-th update of a run no step of which is
    rejected; the run's logs carry the latest sample, so a cadence of the logs' or a multiple of it reports
    each sample once."""

    paths: tuple[str, ...] = ()
    targets: tuple[Target, ...] = ("params", "grads", "updates", "deltas")
    every: int = 100
    modules: tuple[str, ...] = ()
    """Modules whose outputs a sampled step summarizes, by a glob of their class name (`*Attention`, `MLP`)
    or their path as the log names it (`layers_3/*`, a layer by its place in the decoder whether the stack
    scans or pipelines it): each call's output, its first array where it returns several, over a
    language model's real tokens (`dew.nn.inspection.watched_positions`), one summary a layer in a scanned
    stack and one a microbatch in a pipelined one (`dew.nn.inspection.watching`), logged as
    `inspect/activations/<module path>/<statistic>`, a pipelined layer by its place in the stack."""
    cotangents: bool = False
    """Whether a sampled step also summarizes the loss's cotangent at each watched output, over the same
    positions: its mean, standard deviation, root mean square, non-finite and zero shares (and histogram),
    from sufficient statistics a probe's gradient carries (`dew.nn.inspection.tapped`), so no tensor of
    the output's size is kept, logged as `inspect/cotangents/<module path>/<statistic>`. The sampled
    microbatch's own, its pipeline's microbatches summed; no parameter or update changes with it."""
    histogram: bool = False
    """Whether each summary also holds the share of its magnitudes in each decade
    (`dew.nn.inspection.HISTOGRAM_EDGES`), logged one scalar a bin."""

    @property
    def watched(self) -> Watched | None:
        """The activations a sampled step watches, where `modules` names any."""
        return Watched(self.modules, self.histogram, self.cotangents) if self.modules else None

    def __post_init__(self):
        if self.every < 1:
            raise ValueError(f"an inspection samples every positive number of windows, not {self.every}")
        unknown = {str(target) for target in self.targets} - {"params", "grads", "updates", "deltas"}
        if unknown:
            raise ValueError(f"an inspection's targets are params, grads, updates and deltas, not "
                             f"{sorted(unknown)}")
        if self.cotangents and not self.modules:
            raise ValueError("an inspection summarizes the cotangents of the modules it watches; name them "
                             "(modules)")

    def samples(self, step: int, accumulation: int) -> bool:
        """Whether the step that ends at `step` is sampled: each step of every `every`-th window of
        `accumulation` steps, the loop's count of the steps it attempts, so the update that commits in it
        is sampled at the window's end or early, where a run on the examples clock closes its last window
        short. A rejected step (a non-finite loss under a dynamic loss scale) drops its window and shifts
        the commits after it, which the loop sees only on the devices: a sampled window that then holds
        no commit skips its sample, as often as rejections so fall."""
        return -(-step // accumulation) % self.every == 0


def summaries(inspection: Inspection, params, grads, updates, stepped) -> dict[str, jax.Array]:
    """The scalars a sampled commit reports, by name: `<target>/<path>/<statistic>` for each leaf a path
    glob selects, `<target>/l2` for each target, and `update_to_weight`. `stepped` is the parameters after
    the commit, of which `deltas` are the change."""
    trees: dict[str, object] = {"params": params, "grads": grads, "updates": updates,
                                "deltas": jax.tree.map(lambda new, old: new.astype(jnp.float32)
                                                       - old.astype(jnp.float32), stepped, params)}
    found: dict[str, jax.Array] = {}
    for target in inspection.targets:
        tree = trees[target]
        found[f"{target}/l2"] = optax.global_norm(jax.tree.map(lambda leaf: leaf.astype(jnp.float32), tree))
        for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            for name, layer in _stored(path, leaf):
                if any(fnmatch.fnmatchcase(name, pattern) for pattern in inspection.paths):
                    found.update({f"{target}/{name}/{statistic}": value
                                  for statistic, value in statistics(
                                      layer, histogram=inspection.histogram).items()})
    weights = optax.global_norm(jax.tree.map(lambda leaf: leaf.astype(jnp.float32), params))
    found["update_to_weight"] = optax.global_norm(
        jax.tree.map(lambda leaf: leaf.astype(jnp.float32), updates)) / weights
    return found


def _stored(path: jax.tree_util.KeyPath, leaf: jax.Array) -> list[tuple[str, jax.Array]]:
    """Each stored layer a parameter's leaf holds, by its name (`parameter_name`) and its values: a
    stage-local run's stacked leaf its layers in its rows' order (`dew.nn.sharding.layers_of`), any other
    the leaf itself, so a path selects and reports a layer as it would with every layer whole."""
    from dew.nn.backbones.layer_names import array_rows

    layers, stacked = layers_of(path)
    if not stacked:
        return [(parameter_name(path), leaf)]
    return [(parameter_name(layer), row)
            for layer, row in zip(layers, array_rows(path, leaf, leaf.shape[:stacked]), strict=True)]


@struct.dataclass
class Summaries:
    """A sampled commit's scalars (`summaries`, `dew.training.transaction.watched_activations`) as one
    float32 vector, `values`, beside their names, `names`, which its step fixes as it traces: a sample
    crosses the step loop and reaches the host as one array, named off it by the log's reader
    (`logged`), not one scalar each (row 2723)."""

    values: jax.Array
    names: tuple[str, ...] = struct.field(pytree_node=False)


def stacked(scalars: Mapping[str, jax.Array], kept: jax.Array) -> Summaries | None:
    """`scalars` as one vector (`Summaries`) in their order, each zero where `kept` is false (an attempt
    that committed nothing), None where there are none, a step that samples nothing."""
    if not scalars:
        return None
    names = tuple(scalars)
    values = jnp.stack([jnp.asarray(scalars[name], jnp.float32) for name in names])
    return Summaries(jnp.where(kept, values, 0.), names)


def logged(inspected: Summaries) -> dict[str, float]:
    """A sample's scalars as a run logs them, under `inspect/`, each by its name."""
    return {f"inspect/{name}": float(value)
            for name, value in zip(inspected.names, np.asarray(inspected.values), strict=True)}


def inspected[LossT, EffectsT](trainer: Trainer[LossT, EffectsT], batch: Batch, *,
                                steps: int | None = None) -> dict[str, float]:
    """The scalars `trainer`'s inspection logs, of one sampled update over `batch` from the state the
    trainer places, its checkpoints' latest where it has them, else its start: the view a live run
    logs, for a loaded run on one batch offline. A trainer that accumulates steps to the end of its window,
    from where its state stands in it (a fresh window or a restored part of one), `batch` each of its
    microbatches, and reports the step that commits. An `OptimConfig` is built over
    `steps`, the run's length, as `fit(steps=...)` builds it. The stepped state is discarded."""
    if trainer.inspection is None:
        raise ValueError("the trainer names no inspection (TrainerAdvanced(inspection=...)) to report")
    # The phase the batch was read in (`PhasePasses.at`), read off its host fields, which no step takes.
    trainer.phase_passes.at(batch)
    # An objective that names its input field alone reads its shape off the batch, as `fit` does, through
    # the device steps of that phase.
    trainer._declare_input(lambda: batch)
    batch, _ = split_fields(batch)
    trainer._horizon(None if steps is None else steps // trainer.accumulation)
    state, _, _ = trainer.place()
    refuse_unreplayed(state, "inspect")
    # The step at that phase's pass count, as `fit` and a step compiled ahead build it, not the run's base.
    with trainer.phase_passes.scoped(trainer, trainer._compiler):
        step, window = trainer.compile(state, batch), int(state.window_size)
        # A window is split x accumulation microbatches (`TrainState.window_size`), and each call steps a
        # split's parts of it, a rejected part's place too: the window's rest, rounded up, in calls.
        split = window // trainer.accumulation
        committed = None
        for _ in range(-(-(window - occupied(state.window)) // split)):
            state, *_, committed = step(state, batch, sampled=True)
    if committed is None or committed.inspected is None or not int(committed.count):
        raise ValueError("the sampled window did not commit over this batch (a part of it rejected, its "
                         "loss not finite); inspect a batch whose window commits")
    return logged(jax.device_get(committed.inspected))
