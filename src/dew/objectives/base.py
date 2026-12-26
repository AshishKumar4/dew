"""What the trainer is optimizing.

The trainer handles the mechanics of training: the mesh, the compiled step,
the EMA copy, checkpoints and logging. An `Objective` defines what is learned:
it initialises the parameter tree, computes the loss from a batch and decides
what evaluation produces. To study a different question you write a different
objective, and the trainer stays the same.

The trainer gives an objective the step count and a random key in a `Step`.
The objective returns additive loss statistics, optionally with an `Aux` of
reports. These values are JAX pytrees.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import enum
import functools
import math
import weakref
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Generic,
    Literal,
    NamedTuple,
    NotRequired,
    Protocol,
    Self,
    TypedDict,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from jax._src import core as jax_core
from jax.tree_util import Partial
from typing_extensions import TypeIs, TypeVar

from dew import _cache, _facts
from dew._distributions import counter_key
from dew._records import JSON, RecordedSetting
from dew.artifacts import Artifact, Artifacts
from dew.batch import (
    EXAMPLE_ROWS,
    FROZEN,
    VALID_ROWS,
    Batch,
    PathFilter,
    Variables,
    dicts,
    everything,
    part,
    unboxed,
)
from dew.distributed.placement import Layout, RefinesLayout
from dew.nn.dense import NVFP4_AMAX, QUANTIZATION
from dew.nn.derivatives import contracted, surrogate
from dew.nn.inspection import INSPECTED, QK, Watched, watching
from dew.nn.kernels.options import Option, compiler_options, merged, owned_program
from dew.nn.numerics import Numerics
from dew.nn.precision import ROUNDING_STREAM, accumulated, at_least_fp32, fp32_sum, weighted_total
from dew.nn.progress import END, Progress, ReadsProgress
from dew.nn.protocols import HiddenStates, OutputTable, ProjectsParameters, StagedStacks
from dew.nn.sharding import LogicalAxes, abstract, boxed, boxed_axes, boxed_dispatches, rows_taken
from dew.objectives.drawn import WHOLE, Held, bound_draw, drawn_once, held_read, held_traced

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from flax import linen as nn
    from jax.sharding import Mesh
    from jax.typing import DTypeLike

    from dew.data.pipeline import DeviceStep, ObjectiveData
    from dew.data.text import Tokenizer
    from dew.distributed.placement import MeshSpec
    from dew.inference.images import TextToImage
    from dew.inference.tasks import BlockGeneration, MaskedGeneration, Processor, SavedRun, TextGeneration
    from dew.inputs import InputSpec
    from dew.interop.layouts import Unwritable
    from dew.interop.pretrained import Pretrained
    from dew.interop.releases import ReleasePlan
    from dew.nn.autoencoders import AutoEncoder
    from dew.nn.backbones.decoder_stack import DecoderBank
    from dew.nn.categorical import TokenGate
    from dew.nn.protocols import LoopGathering
    from dew.objectives.lm.chunked import Distilled, HeadRead
    from dew.sampling.guidance import Guidance
    from dew.state import TrainState

    type Task = TextGeneration | BlockGeneration | MaskedGeneration | TextToImage


type Initializer = Partial
"""An objective's `init` with its held variables bound as `Partial` children,
which a JIT takes as arguments (`Objective.initializer` says why)."""


class Stepping(Protocol):
    """An environment a rollout's program steps (`dew.rl.env.Env`, `Driven`), which a program holds by
    identity, named here by the one member every environment shares, as only `dew.rl` and
    `dew.objectives.rl` import `dew.rl` (docs/design/architecture.md)."""

    @property
    def action_size(self) -> int: ...


def own_objective(name: str, held: Hashable, objective: Hashable) -> None:
    """Refuse a step's `objective` other than `held`, the one `name`'s rollout made its policy for: a
    phase's pass count (`dew.training.phase_passes`) changes the policy, which a policy built or compiled
    once does not follow. Compared by identity, so of any loss and effects."""
    if objective is not held:
        raise ValueError(f"{name} acts with the objective it was made for, and this step trains another (a "
                         "phase's pass count, `phase_passes`); run it without phases that set the loop's "
                         "passes")


class Pooled:
    """A statistic a step pools over the microbatches it is read in before reading it (`Aux.metrics`,
    `dew.training.whole_step.whole_step`): `pooled` combines its parts as the whole batch would have made it,
    and `mean` reads it."""

    def joined(self, later: Pooled) -> Pooled:
        """This part and a `later` microbatch's of its own kind as one: by default their leaves summed."""
        return jax.tree.map(lambda mine, theirs: mine + theirs, self, later)

    @staticmethod
    def pooled(parts: Sequence[Pooled]) -> Pooled:
        """`parts`, one a microbatch, as one, each joined to those before it (`joined`)."""
        return functools.reduce(lambda whole, later: whole.joined(later), parts)

    def mean(self) -> tuple[jax.Array, jax.Array]:
        """Its value, and whether it has any mass."""
        raise NotImplementedError


@struct.dataclass
class Ratio(Pooled):
    """A loss numerator and its denominator, kept apart until the loss is reduced.

    Both parts sum across microbatches and devices, and only then does `mean`
    divide one by the other.

    The denominator (`mass`) is nonnegative and does not depend on the
    parameters. Zero mass means a zero numerator and no contribution.
    """
    total: jax.Array
    mass: jax.Array

    def mean(self) -> tuple[jax.Array, jax.Array]:
        """Return `total` over `mass`, or zero where the mass is zero, and whether there is any mass.

        The mass is treated as a constant, so no gradient flows through it.
        """
        mass = jax.lax.stop_gradient(self.mass)
        active = mass > 0
        dtype = jnp.result_type(self.total.dtype, mass.dtype, jnp.float32)
        value = self.total.astype(dtype) / jnp.where(active, mass.astype(dtype), 1)
        return jnp.where(active, value, 0), active


@struct.dataclass
class Exponentiated(Ratio):
    """A metric that is the exponential of a pooled mean: a perplexity, `exp` of its cross entropy's
    `Ratio`, pooled as that ratio is (`Aux.metrics`)."""

    def mean(self) -> tuple[jax.Array, jax.Array]:
        value, active = super().mean()
        return jnp.where(active, jnp.exp(value), 0), active


def joined_moments[M: (jax.Array, np.ndarray, float)](count: M, center: M, later_count: M, later_center: M
                                                      ) -> tuple[M, M, M, M]:
    """Two parts' row counts and means (by feature, arrays or floats) as the whole's, by Chan, Golub and
    LeVeque's pairwise update, which no part's sum of squares cancels against its mean in; and the means'
    difference and the weight the parts' summed squared deviations, or co-moments, join by: theirs added,
    and `weight` times the difference's square, or its outer product. The whole holds a row."""
    whole = count + later_count
    delta = later_center - center
    return whole, center + delta * later_count / whole, delta, count * later_count / whole


@struct.dataclass
class Moments(Pooled):
    """A batch's first and second moments over its rows, by feature: their `count`, `center` (the mean),
    `squares` (the summed squared deviations from it) and `products` (their summed outer products, None
    where `statistic` reads none), pooled over microbatches by Chan's parallel update, as the whole batch's
    would be; read as `statistic`: `"std"`, the features' mean population standard deviation, or
    `"offdiagonal"`, the RMS of the sample covariance's off-diagonal entries."""

    count: jax.Array
    center: jax.Array
    squares: jax.Array
    products: jax.Array | None
    statistic: str = struct.field(pytree_node=False)

    @classmethod
    def of(cls, rows: jax.Array, statistic: str, product: Callable | None = None,
           real: jax.Array | None = None) -> Self:
        """The moments of `rows` `[B, D]` in fp32, their co-moment by `product` (a matmul) where `statistic`
        reads it; over the rows `real` `[B]` marks where given (`Objective.real_rows`), a repeat filling an
        evaluation batch counted in none of them."""
        rows = rows.astype(jnp.float32)
        if real is None:
            count = jnp.asarray(rows.shape[0], jnp.float32)
            center = jnp.mean(rows, axis=0)
            deviations = rows - center
        else:
            held = real[:, None]
            count = jnp.sum(real.astype(jnp.float32))
            # Selected rather than multiplied, so a repeat holding a NaN adds nothing.
            center = jnp.sum(jnp.where(held, rows, 0), axis=0) / jnp.maximum(count, 1)
            deviations = jnp.where(held, rows - center, 0)
        products = None if statistic == "std" else (product or jnp.matmul)(deviations.T, deviations)
        squares = jnp.sum(deviations ** 2, axis=0)
        return cls(count, center, squares, products, statistic)

    def joined(self, later: Pooled) -> Moments:
        if not isinstance(later, Moments):
            raise TypeError(f"moments join moments, not a {type(later).__name__}")
        count, center, delta, weight = joined_moments(self.count, self.center, later.count, later.center)
        # A part of no rows (a microbatch of filler alone, `of`'s `real`) joins as nothing: the whole is the
        # other part, its center the other's and no correction, where Chan's update divides by a whole of
        # none or weighs an infinite difference by none.
        both = (self.count > 0) & (later.count > 0)
        center = jnp.where(both, center, jnp.where(later.count > 0, later.center, self.center))
        weight = jnp.where(both, weight, 0)
        delta = jnp.where(both, delta, 0)
        squares = self.squares + later.squares + weight * delta ** 2
        products = None if self.products is None or later.products is None else (
            self.products + later.products + weight * jnp.outer(delta, delta))
        return Moments(count, center, squares, products, self.statistic)

    def mean(self) -> tuple[jax.Array, jax.Array]:
        active = self.count > 0
        count = jnp.where(active, self.count, 1)
        if self.statistic == "std":
            value = jnp.mean(jnp.sqrt(self.squares / count))
        else:
            if self.products is None:
                raise ValueError("off-diagonal moments hold their products")
            dim = self.center.shape[0]
            covariance = self.products / jnp.maximum(count - 1, 1)
            off = covariance * (1.0 - jnp.eye(dim, dtype=covariance.dtype))
            value = jnp.sqrt(jnp.sum(off ** 2) / max(dim * (dim - 1), 1))
        return jnp.where(active, value, 0), active


@struct.dataclass
class Weighted(Pooled):
    """A loss or a metric of several terms, each a `Ratio` normalized by its own mass, summed with `weights`:
    `sum_i weight_i * term_i.mean()`, which has mass where any term of nonzero weight has.

    Each term sums across microbatches and devices as a `Ratio` does, so every term is its mean over the
    whole update before the weights combine them (`Objective.reduce_loss`), and a metric of them pools so
    (`Aux.metrics`): a router z-loss, the sum of its routers' ratios' means, weighs each by one.
    """

    terms: tuple[Ratio, ...]
    weights: tuple[float, ...] = struct.field(pytree_node=False)

    def mean(self) -> tuple[jax.Array, jax.Array]:
        """Return the weighted sum of the terms' means, and whether any term of nonzero weight has mass."""
        means = [(weight, *term.mean()) for weight, term in zip(self.weights, self.terms, strict=True)]
        value = functools.reduce(jnp.add, [weight * mean for weight, mean, _ in means])
        active = functools.reduce(jnp.logical_or, [active for weight, _, active in means if weight != 0],
                                  jnp.asarray(a=False))
        return value, active


Loss = TypeVar("Loss", default=Ratio | jax.Array | float)
Effects = TypeVar("Effects", default=None)


@dataclass(eq=False)
class Recorder:
    """What a loss's `Step.sample` and `Step.boundary` calls produced, by name, each with the examples
    (`Step.example_index`) its rows are: what one run records for others to replay (`Step.tape`). It records
    concrete values, a loss run outside `jax.jit`; a jitted step records through the trainer's `record`."""
    values: dict[str, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)

    def record(self, kind: str, name: str, examples: jax.Array, value: jax.Array) -> None:
        """Keep `value`, a `kind` ("sample" or "boundary") named `name`. A name is one kind and holds
        each example once, as a tape replays it by name and example alone."""
        if self.kinds.setdefault(name, kind) != kind:
            raise ValueError(f"{name!r} is recorded as a {self.kinds[name]} and as a {kind}: a tape "
                             "replays a name as one value")
        places = np.asarray(examples)
        held = [np.asarray(index) for index, _ in self.values.get(name, ())]
        if held and np.intersect1d(np.concatenate(held), places).size:
            raise ValueError(f"{name!r} is recorded twice for an example: a tape holds one value each")
        self.values.setdefault(name, []).append((places, np.asarray(value)))

    def tape(self, examples: int) -> dict[str, np.ndarray]:
        """Every recorded name's values placed at their examples, of `examples` in all: a `Step.tape`.
        Raises `ValueError` for a name not recorded for every example."""
        def placed(name, records):
            first = records[0][1]
            tape = np.zeros((examples, *first.shape[1:]), first.dtype)
            seen = np.zeros(examples, bool)
            for index, value in records:
                tape[index], seen[index] = value, True
            if not seen.all():
                raise ValueError(f"{name!r} is recorded for {int(seen.sum())} of the {examples} examples")
            return tape

        return {name: placed(name, records) for name, records in self.values.items()}


RECORD = "record/"
"""The prefix of the metrics under which a recording step (`TrainerAdvanced(record=True)`) returns what its
evaluations' `Step.sample` and `Step.boundary` calls produced, one array each (`recorded_metrics`),
which `taken_record` reads back as a `Recorded`."""


class Evaluated(TypedDict):
    """One evaluation's record (`Witness.report`): each kept value by name, `[rows, ...]`, the places
    of its rows (`Step.example_index`), and the trainer column the loss saw (`EXAMPLE_ROWS`), where
    its batch carried one."""
    values: dict[str, jax.Array]
    example_index: jax.Array
    column: NotRequired[jax.Array]


class Recorded(TypedDict):
    """A recording step's record (`transaction.recorded`): its evaluations' values by name and places
    stacked on a first axis, whether each row's place is the one its slot and column give it
    (`column_ok`), and which evaluations ran (`evaluated`)."""
    values: dict[str, jax.Array]
    example_index: jax.Array
    column_ok: jax.Array
    evaluated: jax.Array


_RECORDED_VALUES = f"{RECORD}values/"
"""Where a step's record keeps its named values among its metrics; each other field of `Recorded` sits
under `RECORD` by its own name."""


def recorded_metrics(record: Recorded) -> dict[str, jax.Array]:
    """`record` as a step's metrics, one array each under `RECORD`, as a compiled step returns them: each
    field `Recorded` declares by its name, its values under `_RECORDED_VALUES`."""
    fields = {f"{RECORD}{name}": record[name] for name in Recorded.__annotations__ if name != "values"}
    return {**fields, **{f"{_RECORDED_VALUES}{name}": value for name, value in record["values"].items()}}


def taken_record(metrics: Mapping[str, jax.Array]) -> tuple[Recorded | None, dict[str, jax.Array]]:
    """A step's record read back from its `metrics` (`recorded_metrics`), None for a step that
    records nothing, and the metrics without it."""
    rest = {name: value for name, value in metrics.items() if not name.startswith(RECORD)}
    if f"{RECORD}evaluated" not in metrics:
        return None, rest
    values = {name.removeprefix(_RECORDED_VALUES): value for name, value in metrics.items()
              if name.startswith(_RECORDED_VALUES)}
    fields = {name: metrics[f"{RECORD}{name}"] for name in Recorded.__annotations__ if name != "values"}
    return Recorded(values=values, **fields), rest


@dataclass(eq=False)
class Witness:
    """What one traced evaluation of a loss's `Step.sample` and `Step.boundary` calls produced, by name:
    the traced values themselves, which the evaluation returns as outputs (`RECORD`), so a compiled step
    reports what it ran, each microbatch and each replay its own, where a `Recorder` keeps concrete
    values of a loss run eagerly."""
    values: dict[str, jax.Array] = field(default_factory=dict)
    kinds: dict[str, str] = field(default_factory=dict)

    def keep(self, kind: str, name: str, value: jax.Array) -> None:
        """Keep `value`, a `kind` named `name`. Raises `ValueError` for a name an evaluation produces
        twice, which a witness could not tell apart."""
        if name in self.values:
            raise ValueError(f"{name!r} is produced twice in one evaluation ({self.kinds[name]} and {kind}); "
                             "a recording holds one value a name")
        self.values[name], self.kinds[name] = value, kind

    def report(self, batch: Batch, examples: jax.Array) -> Evaluated:
        """The evaluation's record (`Evaluated`) of the batch the loss saw and its rows' places."""
        evaluated = Evaluated(values=dict(self.values), example_index=examples)
        if EXAMPLE_ROWS in batch:
            evaluated["column"] = jnp.asarray(batch[EXAMPLE_ROWS], jnp.int32)
        return evaluated


EXAMPLE_STREAM = 0x6578616D
"""What a run folds its key with for its examples' draws (`Step.example_key`), apart from its attempts'."""

_STREAMS: dict[int, str] = {}


def stream(name: str) -> int:
    """The fold of a named draw (`Step.sample`): the same on every process and every run. Raises
    `ValueError` for a name whose fold another name has, which would draw what it draws."""
    fold = zlib.crc32(name.encode()) & 0x7FFFFFFF
    if _STREAMS.setdefault(fold, name) != name:
        raise ValueError(f"the draws {name!r} and {_STREAMS[fold]!r} fold alike; rename one")
    return fold


OBSERVED = (QK, INSPECTED, NVFP4_AMAX)
"""The collections a model call sows what a step observes in (`Step.observed`): its attention logit maxima,
its watched activations and its delayed-scaling NVFP4 projections' rows' largest magnitudes, each a pass's
own, which no state holds (`Objective.init`)."""


def observation_collections(qk: bool, watched: bool, amax: bool) -> list[str]:
    """The model collections requested by a step or a direct token-scoring call."""
    return [name for name, asked in ((QK, qk), (INSPECTED, watched), (NVFP4_AMAX, amax)) if asked]


def read_observations(sown: Variables, opened: Sequence[str]
                      ) -> tuple[Variables | None, Variables | None, Variables | None]:
    """Read a requested collection as empty if no module sowed to it; leave an unopened one absent."""
    return (sown.get(QK, {}) if QK in opened else None,
            sown.get(INSPECTED, {}) if INSPECTED in opened else None,
            sown.get(NVFP4_AMAX, {}) if NVFP4_AMAX in opened else None)


@struct.dataclass
class Step:
    """What the trainer tells an objective about the current step.

    `step` is the count of accepted microbatches over the microbatches each
    step's batch is read in (`Trainer.compile`), which is what an objective's
    own schedules index by, however the trainer splits its batches. `key` is
    new for every attempt at a microbatch, and a replayed microbatch gets the
    key of the attempt that first read it, so it draws the same randomness:
    the key a model's own streams (dropout) take.

    An example's draws are its own (`sample`): each row of the batch is an
    example of the update (`example_index`), and its draws fold from the
    update's key (`example_key`) and its place, so a step reads the same
    noise, times and masks for an example however the batch is split, pooled,
    sharded or resumed. A step built outside a run, with neither, reads its
    rows as the examples 0, 1, ... under `key`.
    """
    step: jax.Array
    key: jax.Array
    ema: Variables | None
    """The variables tree with the averaged leaves in place of the live ones,
    or None when the objective keeps no EMA."""
    training: bool = struct.field(pytree_node=False, default=True)
    """Whether model calls train; static so compiled losses can branch on the mode."""
    committed: jax.Array | None = None
    """The updates the run committed before this step's (`TrainState.updates`), or None for a
    step made outside a run (`updates`)."""
    example_key: jax.Array | None = None
    """The key every example of the update folds its draws from, the same for each microbatch the
    update pools and each replay of one; None outside a run, where `key` is."""
    example_index: jax.Array | None = None
    """Each row's place among the update's examples, `[rows]` int32: its step's place in the window
    times a step's rows, plus its row in the step's batch. None outside a run, where rows are 0, 1, ..."""
    example_count: int | None = struct.field(pytree_node=False, default=None)
    """How many examples the update pools, which a draw stratified over them reads (`places`); None
    outside a run, where it is the batch's rows."""
    tape: Mapping[str, jax.Array] | None = None
    """Values recorded by name, each indexed by example on its first axis, which `sample` and `boundary`
    read in place of drawing or computing them (`Recorder.tape`)."""
    recorder: Recorder | None = struct.field(pytree_node=False, default=None)
    """Where `sample` and `boundary` record what they produce, or None."""
    record: bool = struct.field(pytree_node=False, default=False)
    """Whether the loss returns what its `sample` and `boundary` calls produce as outputs (`RECORD`):
    a static flag, so a compiled step's cache holds one program a mode."""
    witness: Witness | None = struct.field(pytree_node=False, default=None)
    """The evaluation's collector of what `sample` and `boundary` produce, which `Objective._loss` opens
    inside the trace of a recording step (`record`); None otherwise."""
    qk_stats: bool = struct.field(pytree_node=False, default=False)
    """Whether the run's optimizer reads the step's attention logit maxima (`dew.optim.clips_qk`, its
    QK-Clip): the objective opens the `qk` collection in the model calls it trains through and returns
    what they sowed (`Aux.qk_stats`). Static, as opening a collection changes the program."""
    equations: bool = struct.field(pytree_node=False, default=False)
    """Whether the run's optimizer solves the objective's Gauss-Newton system (`dew.gauss_newton`): an
    objective that states one (`dew.objectives.residuals.Residuals`) returns it as its statistics, which
    the trainer pools and hands the update. Static, as stating it changes the program."""
    watched: Watched | None = struct.field(pytree_node=False, default=None)
    """The activations a sampled step watches (`dew.nn.inspection.watching`): the objective opens the
    `inspected` collection in the model call it trains through and returns what it sowed
    (`Aux.inspected`). None on every other step; static, as `qk_stats` is."""
    batch_statistics: tuple[jax.Array, ...] | None = None
    """Detached statistics over the step's logical minibatch (`Objective.batch_statistics`), computed
    once at a split step's first microbatch and held across its parts; None where the step is read whole
    or the objective states none."""
    amax: bool = struct.field(pytree_node=False, default=False)
    """Whether the run's variables hold the amax histories of a delayed-scaling NVFP4 recipe's projections
    (`dew.nn.dense.NVFP4_HISTORY`, row 12721): the objective opens the `NVFP4_AMAX` collection in the model
    calls it trains through and returns what they recorded (`Aux.amax`), which the trainer rolls into the
    histories once per committed update. Static, as `qk_stats` is."""

    def sown(self, *collections: str) -> list[str]:
        """The collections a model call the objective trains through opens: `collections`, the ones its
        objective reads, and those the step asks for, `qk` where the optimizer clips by it,
        `inspected` where the step watches activations and `nvfp4_amax` where the run's projections keep
        amax histories (`amax`). A call opening none returns an empty mapping beside its output."""
        return [*collections, *observation_collections(self.qk_stats, self.watched is not None, self.amax)]

    def observed(self, sown: Variables) -> tuple[Variables | None, Variables | None, Variables | None]:
        """What a model call that opened `sown()` sowed for the step: the attention logit maxima where
        the optimizer clips by them (`Aux.qk_stats`), each layer's at its weights' path, the watched
        activations (`Aux.inspected`), and the rows' largest magnitudes its delayed-scaling NVFP4
        projections recorded (`Aux.amax`). Each is None where the step asked for none: every objective that
        opens them returns them, as a run whose optimizer clips by the maxima refuses a step returning
        none (row 1608: a decision, supervised or continuous diffusion run under 'muonclip' took no
        update), and a run that keeps amax histories one returning none of its largest magnitudes."""
        return read_observations(sown, self.sown())

    def observed_by(self, towers: Mapping[str, Variables]
                    ) -> tuple[Variables | None, Variables | None, Variables | None]:
        """`observed` of a task that trains through more than one model call (`towers`, each call's sown
        collections under the name its variables lie under, `part`): each of the step's observations its
        towers' under their names, as the weights they are read beside lie (a clip's maxima, a probe's cut, an
        amax history); None where the step asked for none."""
        opened = self.sown()
        namespaced = {key: {name: sown.get(key, {}) for name, sown in towers.items()} for key in opened}
        return read_observations(namespaced, opened)

    def places(self, rows: int) -> tuple[jax.Array, int]:
        """The places among the update's examples of a batch's `rows` rows (`examples`) and how many
        examples the update pools: what a draw stratified over the update's examples reads, or a role
        the update gives a share of its examples, the same on every layout."""
        return self.examples(rows), rows if self.example_count is None else self.example_count

    def examples(self, rows: int) -> jax.Array:
        """The places among the update's examples of a batch's `rows` rows."""
        if self.example_index is None:
            return jnp.arange(rows, dtype=jnp.int32)
        if self.example_index.shape != (rows,):
            raise ValueError(f"this step's batch holds {self.example_index.shape[0]} examples, and a draw "
                             f"asked for {rows} rows")
        return self.example_index

    def _taped(self, tape: jax.Array, name: str, examples: jax.Array, row: tuple[int, ...]) -> jax.Array:
        """`tape`, the step's tape of `name`, at `examples`, checked against the update's examples and
        `row`."""
        needed = examples.shape[0] if self.example_count is None else self.example_count
        if tape.shape[0] < needed or tuple(tape.shape[1:]) != row:
            raise ValueError(f"the tape's {name!r} holds {tuple(tape.shape)}, and the step reads "
                             f"{needed} examples of {row}")
        return rows_taken(jnp.asarray(tape), examples)

    def sample(self, name: str, draw: Callable[..., jax.Array], shape: tuple[int, ...] | None = None, *,
               dtype=None, rows: int, documents: jax.Array | None = None) -> jax.Array:
        """`draw(key, shape, dtype=dtype)` for each of `rows` examples, under the example's own key folded
        with `name` (`stream`): `[rows, *shape]`, the same values an example draws on any layout, as
        `jax.random`'s draws take them. `dtype` is the draw's own, never a model's, so a float64 twin draws
        what the run drew; None leaves it out, and `shape` None calls `draw(key)`, a draw that fixes both. The
        key is the example's place folded into `counter_key` of the update's key, or of the attempt's outside
        a run. With `documents` (`[rows, slots, 2]`, `dew.batch.DOCUMENTS_FIELD`), one draw a document its
        rows name, `[rows, slots, *shape]`, under the update's key folded with its id's halves, the same
        however a run packs it (a slot of none draws under (-1, -1), which no reader of a document reads).
        With a `tape` holding `name`, its rows for these examples instead, at the draw's dtype."""
        examples = self.examples(rows)
        # Each half's bits as fold_in reads them, unsigned: the low half of an id past 2**31 included.
        halves = (None if documents is None
                  else jax.lax.bitcast_convert_type(jnp.asarray(documents, jnp.int32), jnp.uint32))
        return self._kept("sample", name, examples, self._drawn(name, draw, shape, dtype, examples, halves))

    def sample_update(self, name: str, draw: Callable[..., jax.Array], shape: tuple[int, ...] | None = None,
                      *, dtype=None, rows: int) -> jax.Array:
        """`sample`'s draws of `name` for every example of the update, in place order, where a batch of
        `rows` rows is a part of it (`places`): what a role the update gives a count of its examples
        by reads, the same on every layout. Not recorded: `sample` records the batch's own rows."""
        _, count = self.places(rows)
        return self._drawn(name, draw, shape, dtype, jnp.arange(count, dtype=jnp.int32))

    def _drawn(self, name, draw, shape, dtype, examples, documents: jax.Array | None = None) -> jax.Array:
        """`sample`'s draws for `examples`, or for their rows' `documents` (ids' halves, uint32)."""
        given = () if shape is None else (shape,)
        options = {} if dtype is None else {"dtype": dtype}

        def drawn(key):
            return draw(key, *given, **options)

        if self.tape is not None and name in self.tape:
            like = jax.eval_shape(drawn, jax.random.key(0))
            row = like.shape if documents is None else (documents.shape[1], *like.shape)
            return self._taped(self.tape[name], name, examples, row).astype(like.dtype)
        key = self.update_key(name)
        if documents is not None:
            return jax.vmap(jax.vmap(lambda half: drawn(jax.random.fold_in(jax.random.fold_in(key, half[0]),
                                                                           half[1]))))(documents)
        return jax.vmap(lambda example: drawn(jax.random.fold_in(key, example)))(examples)

    def _kept(self, kind: str, name: str, examples: jax.Array, value: jax.Array) -> jax.Array:
        """`value`, a `kind` named `name` for `examples`, kept by the step's `recorder` and `witness`."""
        if self.recorder is not None:
            self.recorder.record(kind, name, examples, value)
        if self.witness is not None:
            self.witness.keep(kind, name, value)
        return value

    def update_key(self, name: str) -> jax.Array:
        """The key of the update's draws `name` names, the same for every microbatch the update pools: the
        examples' key where the step carries one (`example_key`), else the step's, through its counter and
        folded with the name's stream. Each example's draw folds its place into it (`sample`)."""
        return jax.random.fold_in(counter_key(self.key if self.example_key is None else self.example_key),
                                  stream(name))

    def boundary(self, name: str, value: jax.Array) -> jax.Array:
        """`value`, one row an example, where the model's computation starts from it (a noised input,
        times, a mask, loss weights, a preprocessed target): a `tape` holding `name` replaces it with its
        rows for these examples, at `value`'s dtype, and a `recorder` keeps it."""
        examples = self.examples(value.shape[0])
        if self.tape is not None and name in self.tape:
            value = self._taped(self.tape[name], name, examples, value.shape[1:]).astype(value.dtype)
        return self._kept("boundary", name, examples, value)

    @property
    def updates(self) -> jax.Array:
        """The updates committed before this step's: the clock of an objective that alternates its
        networks update by update, which an update's accumulated microbatches share. A step made
        outside a run, where each step is its own update, counts its `step`."""
        return self.step if self.committed is None else self.committed


def training_rngs(key: jax.Array) -> dict[str, jax.Array]:
    """The RNG streams a model draws from `key` in a training pass: `dropout`,
    and `stochastic_rounding`, which a `dew.quantization.Quantization` with
    `bwd_stochastic_rounding` rounds its gradients from.

    The rounding stream is a fold of `key`, so its draws are not dropout's.
    A step's key is the same on every process of a pool, and so is every
    rounding draw. An objective passes it as a model apply's `rngs`."""
    return {"dropout": key, "stochastic_rounding": jax.random.fold_in(key, ROUNDING_STREAM)}


def model_rngs(key: jax.Array, *, training: bool) -> dict[str, jax.Array] | None:
    """The model's training streams from `key`, or none during evaluation."""
    return training_rngs(key) if training else None


@struct.dataclass
class Aux(Generic[Effects]):
    """Everything a loss returns besides its statistics.

    `metrics` go to the tracker. `variables` replace whole nonparameter
    collections. `effects` are additive observations that the optimizer
    applies once per committed update, not once per microbatch.
    """
    metrics: Mapping[str, jax.Array | Pooled]
    """The step's metrics, each the loss's own report, a number however it was stated: a metric stated as a
    `Pooled` statistic (a `Ratio`, its numerator and its mass; an `Exponentiated` one, its exponential; a
    batch's `Moments`) reads here as its value, and its statistic is kept in `pooled`, which the trainer
    pools over the microbatches a step is read in, so the step logs it as the step read whole would
    (docs/design/training.md, the logged metrics); an array is one microbatch's, which a step read in
    several logs as its last's, under `<name>/last_microbatch`, and a metric the objective shows
    (`Objective.shown`), which a run selects by, is refused as an array where a step is read in several."""
    variables: Variables | None = None
    """Whole nonparameter collections from one accepted microbatch, such as BatchNorm statistics.

    Each one replaces the collection of the same name. The optimizer updates
    the `params` collection, so it cannot appear here. Deferred router-bias
    updates go in `effects`."""
    qk_stats: Variables | None = None
    """The `qk` collection the attention layers sowed, which the optimizer's QK-Clip reads.

    It is nested by module path. Each attention layer holds `max_logits`, a
    tuple of an fp32 `[rows, heads]` array of per-head logit maxima for each
    call of the layer, one but where a model runs it again (a looped layer's
    passes, a head read at each exit: `dew.batch.sown_calls`), which the clip
    reads at their largest; an MLA layer also holds `qk_nope`, an int scalar
    giving its nope width, a call each alike.
    Rows are the batch's rows, with microbatches concatenated under a
    pipeline. It is None where the step asked for none (`Step.qk_stats`),
    and empty where it asked and no layer sowed any; a run whose optimizer
    clips by it refuses a step that returns None."""
    effects: Effects | None = None
    """Additive observations that `Objective.apply_effects` applies once per optimizer commit."""
    inspected: Variables | None = None
    """What the watched modules of the model call the objective trains through sowed
    (`dew.nn.inspection.INSPECTED`), where the step watches (`Step.watched`); None otherwise."""
    record: Evaluated | Recorded | None = None
    """What a recording evaluation's `Step.sample` and `Step.boundary` calls produced (`Step.record`),
    which `Objective._loss` fills (`Evaluated`) and a transaction stacks with its replays' (`Recorded`);
    None otherwise."""
    pooled: Mapping[str, Pooled] = struct.field(default_factory=dict)
    """The statistics behind the metrics stated as `Pooled`, by name, which the trainer pools across a
    step's microbatches (`dew.training.whole_step.whole_step`); set from `metrics` as an Aux is made."""
    amax: Variables | None = None
    """The `nvfp4_amax` collection a delayed-scaling NVFP4 recipe's projections sowed (`Step.amax`,
    `dew.nn.dense.NVFP4_AMAX`), named and nested as their histories (`dew.nn.dense.NVFP4_HISTORY`), each a
    tuple of its calls' largest magnitudes, which the trainer takes the largest of across the calls and a
    window's microbatches and rolls into the histories once per committed update (`dew.nn.dense.rolled`).
    None where the step asked for none (`Step.amax`)."""

    def __post_init__(self):
        # A metric stated as a statistic reads as its value; the statistic is kept for the trainer's pooling.
        stated = {name: value for name, value in self.metrics.items() if isinstance(value, Pooled)}
        if stated:
            object.__setattr__(self, "metrics", {name: value.mean()[0] if isinstance(value, Pooled) else value
                                                 for name, value in self.metrics.items()})
            object.__setattr__(self, "pooled", {**self.pooled, **stated})


def _has_aux(loss: Loss | tuple[Loss, Aux[Effects]]) -> TypeIs[tuple[Loss, Aux[Effects]]]:
    return isinstance(loss, tuple) and len(loss) == 2 and isinstance(loss[1], Aux)


@dataclass(frozen=True)
class Shown:
    """How the training display shows one reported metric.

    `better` says which way the metric improves, "higher" or "lower", and the
    display colours its change as progress or regress by it. `percent` shows a
    fraction as a percentage. `group` puts the metric under a heading other
    than its name's prefix, and `label` shows it under another name than its
    own. A metric with no `Shown` is shown under its name, without colour.
    """
    better: Literal["higher", "lower"] | None = None
    percent: bool = False
    group: str | None = None
    label: str | None = None


@dataclass(frozen=True)
class TrainingScalar[Statistics, Additions]:
    """A training metric an objective reports, chosen for `Best` to rank by or `Plateau` to stop on."""
    owner: Objective[Statistics, Additions]
    name: str
    shown: Shown


class TrainingScalars[Statistics, Additions]:
    """The training metrics an objective declares, as typed attributes an editor can complete.

    An objective whose metric names are known only at run time can be read by
    item lookup instead. Reading an undeclared name fails at once, before a
    fit starts, and completion lists only the objective's own names.
    """
    loss: TrainingScalar[Statistics, Additions]

    def __init__(self, owner: Objective[Statistics, Additions]):
        self._owner = owner

    def __getattr__(self, name: str) -> TrainingScalar[Statistics, Additions]:
        try:
            return self._owner._scalar(name)
        except ValueError as missing:
            raise AttributeError(str(missing)) from missing

    def __getitem__(self, name: str) -> TrainingScalar[Statistics, Additions]:
        return self._owner._scalar(name)

    def __dir__(self) -> list[str]:
        return sorted(set(object.__dir__(self)) | {'loss'} | set(self._owner.shown))


@struct.dataclass
class Prediction:
    """What a token objective scored a batch with, for comparison with a teacher.

    - `logits`: the `[B, S, vocab]` fp32 scores from the model's forward pass, None where the caller
      asked for none (`predict`'s `logits`): its loss scored them a tile at a time and held none.
    - `losses`: the `[B, S]` per-position loss the objective sums.
    - `weights`: the `[B, S]` weight the objective gives each position.
    - `hidden`: the `[B, S, D]` states of the layers the caller asked for,
      in the order asked.
    - `final`: the `[B, S, D]` final states its head scored (or the logits of a model that gives them
      from its tokens), which a caller reading every column scores through the head the loss read
      (`Objective.output_table`) a slice at a time (a distillation's full KL), none where the objective
      states none.
    - `distilled`: what a distillation's one pass over both heads read beside the losses
      (`dew.objectives.lm.chunked.HeadRead`).
    - `correct`: the `[B, S]` whether each target is its head's top-1, from the scores behind the losses,
      where they hold it (`predict`'s `correct` asks it): a validation's metrics off its loss's prediction.
    """
    logits: jax.Array | None
    losses: jax.Array
    weights: jax.Array
    hidden: tuple[jax.Array, ...]
    final: jax.Array | None = None
    distilled: Distilled | None = None
    correct: jax.Array | None = None


TEACHER = "teacher"
"""The collection of a distilling objective's frozen teacher variables."""


def projected_parts(params: Variables, owners: Mapping[str, ProjectsParameters | nn.Module | HiddenStates], *,
                    updated: bool) -> Variables:
    """`params` with each part `owners` names projected by its owner's constraint
    (`dew.nn.protocols.ProjectsParameters`, which an objective's `projected` also answers), where the tree
    holds that part and the owner declares one; the rest as they are. The projection of an objective that
    nests several networks' parameters under their names (`joined`)."""
    projected = {}
    for name, tree in params.items():
        owner = owners.get(name)
        projects = isinstance(owner, ProjectsParameters)
        projected[name] = owner.projected(tree, updated=updated) if projects else tree
    return projected


def with_projected(variables: Variables, project: Callable[[Variables], Variables]) -> Variables:
    """`variables` with its `params` collection as `project` returns it. A tree may hold none: flax
    leaves an empty collection out, so a parameter-free model's tree is `{}` or its state alone."""
    return {name: project(tree) if name == "params" else tree for name, tree in variables.items()}


def projected_draw(owner: nn.Module | ProjectsParameters, variables: Variables) -> Variables:
    """A module's or an objective's freshly drawn tree as training stores it: its parameters projected
    once by `owner`'s constraint (`updated=True`), as is where it declares none, and none of what its draw's
    pass observed (`OBSERVED`), which a module may sow as it initializes: a step's records are its own
    pass's, read before its own by none (`Objective.init`)."""
    variables = {name: tree for name, tree in variables.items() if name not in OBSERVED}
    if not isinstance(owner, ProjectsParameters):
        return variables
    return with_projected(variables, functools.partial(owner.projected, updated=True))


def joined(parts: Mapping[str, Variables]) -> Variables:
    """Nest each module's tree under its name in every collection it holds; the inverse of `part`."""
    collections = {collection for tree in parts.values() for collection in tree}
    return {collection: {name: tree[collection] for name, tree in parts.items() if collection in tree}
            for collection in sorted(collections)}


@dataclass(frozen=True)
class EMASpec:
    """Which leaves the EMA copy tracks, and how fast it follows them.

    `decay` is a schedule over steps because some objectives ramp the momentum; I-JEPA anneals it from 0.996
    to 1.0. The step it reads is the count of completed optimizer updates, or where `progressed` the run's
    progress, the share of its examples bound consumed before the update, in a run bounded in examples that
    no plan counts ahead (`TrainState.consumed`). `select` picks the tracked leaves, by default every one
    that moves (`follows`).
    """
    decay: optax.Schedule
    select: PathFilter = everything
    progressed: bool = False
    stated: Hashable = None
    """A value of its decay and selection where one states them (`constant`'s), which a trace of the step
    keeping the EMA is kept by (`Objective.traced_by`); None for a schedule or selection a function alone."""

    @classmethod
    def constant(cls, decay: float | None) -> EMASpec | None:
        """Follow what moves at a constant `decay`; None keeps no EMA."""
        return None if decay is None else cls(optax.constant_schedule(decay),
                                              stated=("constant", decay, "moving"))

    def follows(self, path: tuple[str, ...]) -> bool:
        """Whether the average holds `path`'s leaf: `select`'s, never a still collection's (`UNFOLLOWED`), its
        own average, read live (`with_ema`): a frozen base averaged was its bytes again (row 17030)."""
        return path[0] not in UNFOLLOWED and self.select(path)


UNFOLLOWED = frozenset({FROZEN, QUANTIZATION})
"""The collections no EMA follows (`EMASpec.follows`), which hold still: the frozen base and its packed form
(`LoRA.fp8_base`'s FP8 codes and scales, which an average promoted past their own type and refused to compile:
row 14086). An amax history (`NVFP4_HISTORY`) and what waits to roll (`NVFP4_PENDING`) the trainer keeps apart
from any spec (`Trainer._fresh_state`): averaged by none, a frozen reference's its start's (row 12993)."""


class SavedTask(Protocol):
    """The task class a saved run of an objective loads as (`Objective.saved_task`).

    It is a class whose `from_saved` builds the task from a run's pinned checkpoint
    (`dew.inference.tasks.SavedRun`), which `dew.pipeline` and `dew export` pin once; deriving
    from `dew.inference.tasks.SavedRunTask` adds `from_run`, which loads one from a run directory.
    Dew's tasks (`TextToImage`, `TextGeneration`, `BlockGeneration`, `MaskedGeneration`, `Decide`)
    are such classes, and a plugin can supply its own."""

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None) -> Self: ...


@runtime_checkable
class SettingsTask(SavedTask, Protocol):
    """A saved task that builds from the settings its run records (`Objective.task_settings`), over a
    model, its variables and a processor: a live objective builds it as a saved run loads it
    (`Objective.build_task`). Dew's token tasks (`TextGeneration`, `BlockGeneration`,
    `MaskedGeneration`) are such classes."""

    @classmethod
    def from_settings(cls, model: nn.Module, variables: Variables, settings,
                      processor: Processor | None) -> Self: ...


@runtime_checkable
class ReleasedTask(SavedTask, Protocol):
    """A saved task that publishes its run as a release of its own (`release_plan`, a decision task's
    format, a model's native release), which `dew export` writes in place of its model's source layout
    where it states the run's model (`unstated`), and its run's native release where it does not
    (`dew.interop.saved_sources.run_plan`)."""

    def release_plan(self) -> ReleasePlan | Unwritable:
        """Its release (`dew.interop.releases`), or why none states it."""
        ...

    @classmethod
    def unstated(cls, run: SavedRun) -> Unwritable | None:
        """Why its release does not state `run`'s model, read off the run's record before its weights are;
        None where it does."""
        ...


@runtime_checkable
class SourcedTask(SavedTask, Protocol):
    """A saved task that names the bundle a run starts from its run's native release as, where that is not
    its model's own (`dew.interop.pretrained.recorded_bundle`): a decision task's. Apart from publishing a
    release (`ReleasedTask`), as a task may do either alone."""

    @classmethod
    def source_kind(cls, run: SavedRun) -> type[Pretrained]:
        """The bundle a run that names `run`'s native release (`dew.inference.models.ReleasedRun`) starts
        from, which reads it (`Pretrained.from_saved`); refused where its task has none."""
        ...


class Omitted(enum.Enum):
    """A keyword the caller left out, where None is a value of its own.

    An objective built over a loaded bundle takes what the bundle supplies for
    such a keyword (`variables`, `processor`, a pipeline's `autoencoder`) only
    when it is omitted; an explicit None clears it.
    """

    OMITTED = "omitted"


OMITTED = Omitted.OMITTED


class ProgramModule(NamedTuple):
    """One module an objective's compiled programs execute (`Objective.program_key`)."""

    module: nn.Module
    head_tile: tuple[int, int] | None
    """The tile its vocabulary head computes the backward in, or None for a
    head that keeps its whole logits or a module without one."""
    trained: bool
    """Whether the step moves the module's parameters, so its backward runs:
    False for a frozen teacher or reference."""
    head_fused: bool = False
    """Whether its tiled head takes its gradient in the forward (`chunked.fused_head_loss`), which is faster
    than the tiled head's backward but holds a chunk of the whole vocabulary's logits beside it, more than a
    tile (`Objective.unfuse_head`)."""
    counted: bool = True
    """Whether the run's count of passes runs it (a phase's, or a microbatch's drawn count,
    `dew.training.phase_passes`): False for a frozen teacher, which runs its own passes."""


def head_tile_of[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> tuple[int, int] | None:
    """The tile the vocabulary head the objective trains computes its backward in (`ProgramModule.head_tile`),
    or None for a head that keeps its whole logits or an objective that trains no head: what `tile_head` moves
    and `restore_head` sets."""
    return next((entry.head_tile for entry in objective.program_key()
                 if entry.trained and entry.head_tile is not None), None)


def head_fused_of[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Whether the vocabulary head the objective trains takes its gradient in the forward
    (`ProgramModule.head_fused`): what `unfuse_head` moves and `restore_head` sets."""
    return any(entry.head_fused for entry in objective.program_key() if entry.trained)


def _same_objects(now: tuple, was: tuple) -> bool:
    """Whether `now` holds the very objects `was` held, in order (`Objective.program`'s keys)."""
    return len(now) == len(was) and all(mine is theirs for mine, theirs in zip(now, was, strict=True))


def _ruled_tangent(primals, tangents, value) -> jax.Array:
    """`_ruled`'s tangent: the value's own, and in `params` the rule's inner product with their tangent; a
    symbolic zero adds nothing. The value's side is a stopped gradient's, so no input's cotangent leaves
    beside the rule's gradients for the rule to tie."""
    from jax.custom_derivatives import SymbolicZero

    _, rule, _ = primals
    moved_value, _, moved = tangents
    changes = jax.tree.leaves(moved, is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
    total = jnp.zeros_like(value) if isinstance(moved_value, SymbolicZero) else moved_value
    for leaf, change in zip(jax.tree.leaves(rule), changes, strict=True):
        if not isinstance(change, SymbolicZero):
            total = total + accumulated(jnp.vdot, leaf, change)
    return total


_ruled = contracted("test_a_ruled_loss_holds_every_order")(
    surrogate(lambda value, rule, params: value, _ruled_tangent, symbolic_zeros=True))
"""`value`, whose derivative in `params` is `rule` (`Objective.with_gradients`): a surrogate
(`dew.nn.derivatives.surrogate`), the loss's own derivative replaced by a learning rule's."""


class Objective(ABC, Generic[Loss, Effects]):
    """Defines what is learned: the parameters, the loss and what evaluation produces."""

    def data(self, tokenizer: Tokenizer | None = None) -> ObjectiveData:
        """Record and host-batch steps for the training and evaluation branches."""
        from dew.data.pipeline import ObjectiveData

        return ObjectiveData()

    _inputs: InputSpec | None = None
    variables: Variables | None = None
    """The tree training starts from (a loaded checkpoint, an adapter's
    split), or None to draw one (`init`)."""
    processor: Processor | None = None
    """What turns text into ids and back for the objective's task, or None."""
    _fresh: tuple[str, ...] = ()
    """What the source `bind_model` bound drew fresh beside its loaded weights (`fresh_modules`)."""

    @property
    def inputs(self) -> InputSpec | None:
        """The declared input shapes, or None for a custom initializer without an `InputSpec`.

        The spec's sample is the batch field the loss reads, at its
        per-example shape. In a run without a rollout, the trainer checks the
        first batch against it (`InputSpec.check`). It is a property so that
        built-in objectives can narrow it; a diffusion objective, for example,
        requires a spec.
        """
        return self._inputs

    @inputs.setter
    def inputs(self, inputs: InputSpec | None) -> None:
        self._inputs = inputs

    named_inputs: str | None = None
    """The batch field an objective names as its sample alone, as `Supervised(inputs="x")` does, which a
    run declares as `inputs` at the per-example shape its model reads of the run's first batch
    (`Trainer.fit`); None where `inputs` declares the shapes in full, an explicit spec that overrides
    any the data would give, or declares none."""

    ema: EMASpec | None = None
    _phase_source: weakref.ReferenceType[Self] | None = None
    untraced: ClassVar[Mapping[str, str]] = {
        "_phase_source": "only the rollout checks who made a fixed-depth phase's policy",
        "parameter_axes": "a function of the modules its programs run (`program_key`), which the key holds",
        "_drawn_axes": "its draw's boxes, a memo `init` writes: a function of the modules the key holds",
        "_drawn_dispatches": "its draw's expert banks' dispatches, a memo beside `_drawn_axes`, as it is",
        "_drawn_shapes": "its draw's shapes, a memo `init` writes: a function of the modules and the held "
                         "tree the key holds",
        "_program_cache": "the programs `program` made by name, a memo its first call writes: each traces "
                          "the modules and settings the key holds",
        "processor": "the processor its data, previews and saved task read (`pipeline`), which no program "
                     "its loss, draw or optimizer traces reads"}
    """The attributes its trace key leaves out (`trace_key`), by name, each with why: what in the key
    carries it, or why no program its loss, draw or optimizer traces reads it. A class's own, beside its
    bases'; an attribute no class names here enters the key."""
    saved_task: ClassVar[type[SavedTask] | None] = None
    """The task class a saved run of this objective loads as, which `dew.pipeline` builds from the run.

    A subclass inherits its parent's. None means a saved run of this objective loads as no task."""
    settings: ClassVar[type[DataclassInstance] | None] = None
    """The dataclass of what a saved run records beside its objective and model (`task_settings`), the one
    list of those fields: the objective writes an instance, its `saved_task` reads it back, and a record
    holding any other field is refused (`dew.inference.tasks.SavedRun.pinned`). None records nothing more."""
    passes_progress: bool = False
    """Whether its training loss passes the run's progress (`progress`) to a model that reads it
    (`dew.nn.progress.ReadsProgress`); an objective that passes none refuses such a model, which would
    otherwise train at the run's end. An objective over another's model, a distillation's over its
    student, passes as that one does."""
    @property
    def reads_pass_counts(self) -> bool:
        """Whether its training loss runs a looped model at the count of passes its batch gives each row
        (`dew.batch.LOOP_PASSES`), which a run drawing its count per microbatch hands it
        (`dew.training.phase_passes.SampledPasses`); one that reads none would run every pass at the cap
        whatever count was drawn, so such a run refuses it."""
        return False

    def counted_forward(self, module: nn.Module) -> str | None:
        """The method its training loss reads a looped program module by (`program_key`), which takes the
        count of passes a call runs where its loss reads counts (`reads_pass_counts`), else None."""
        return None

    resumable: ClassVar[tuple[str, ...]] = ()
    """The arguments that weigh how the objective learns rather than say what it trains, which a run resumed
    under its name may change (`dew.config.RunConfig.check_resume`, a direct resume's `training_record`), as
    a later phase of training lowers a coefficient; every other argument the resume must keep. A class's
    own, beside its bases' (`resumed_freely`)."""
    executed: ClassVar[tuple[str, ...]] = ()
    """The settings that say how its programs execute and not what they compute (a head's tiling, which a
    fit's ladder sets), which a resume may change, as a model's own run fields (`dew._records.RUNS`); a
    class's own, beside its bases' (`resumed_freely`)."""
    ema_is_reference: ClassVar[bool] = False
    """Whether the objective's average is the frozen reference its loss compares against (an RL
    policy's), which validation, `pipeline` and a saved run's loader never read as the trained weights."""
    # The name an objective that trains other networks beside its model nests the model under in every
    # collection, as PPO nests its policy beside the critic; None when the saved tree is the model's.
    _model_part: ClassVar[str | None] = None
    # The name the model's tree nests its recorded model (`recorded_model`) under, beside parts its record
    # leaves out, as a decision model nests its backbone beside its head; None when the model's tree is
    # the recorded model's. A LoRA record's factors merge there (`dew.checkpoints.averaged`).
    _recorded_part: ClassVar[str | None] = None
    shown: Mapping[str, Shown] = {}
    """How the display shows the metrics `loss` reports, keyed by the names it reports them under.

    An entry under `loss` covers the loss itself, for an objective where the
    trainer's default (lower is better) does not hold."""
    resolved: ClassVar[tuple[str, ...]] = ()
    """The constructor arguments the objective resolves from what it is built around when they are left out,
    each held as an attribute of that name. A run records the value it resolved, which no default in the
    signature can say: a diffusion objective samples with a loaded pipeline's own guidance, else its fallback
    (`RunConfig.recorded`)."""

    def optimizer(self, tx: optax.GradientTransformation) -> optax.GradientTransformation:
        """Return the optimizer the trainer steps this objective's `params` with, built from `tx`.

        The default returns `tx` itself. An objective that trains several
        networks of its own, such as a few-step student and the fake score
        that critiques it, can give each network its own copy of `tx`, with
        its own state and update count, by `optax.multi_transform` over the
        networks. It can then alternate them with `optax.conditionally_mask`
        under `dew.held_updates.phased`, which says each update trains one of
        them, whose count is the trainer's number of committed updates, the clock
        its loss reads as `Step.updates`: every microbatch an update
        accumulates is of that update's phase, however many it takes.
        """
        return tx

    def averages(self, update: jax.Array) -> jax.Array:
        """Return whether the next update moves the EMA, given `update` committed updates so far.

        The default averages every update. An objective whose EMA follows one
        of the networks it alternates averages only on that network's
        updates; the rCM objective does this for its student.
        """
        return jnp.asarray(a=True)

    def bind_model[Model: nn.Module](self, source: Model | Source[Model], *,
                                      variables: Variables | None | Omitted = OMITTED,
                                      processor: Processor | None | Omitted = OMITTED) -> Model:
        """Hold `source`'s starting tree and processor as `variables` and `processor`, and return its model.

        A loaded source (`Source`, such as `Pretrained.load`'s) supplies all
        three, and `variables` and `processor` override its own, an explicit
        None included. A bare model supplies none, so what is omitted is None.
        The constructor keeps the model as `model`, the module the objective
        trains, which `program_key` names by default. A loaded task's tree, its
        projections packed for serving, is held as the model's own tree
        (`dew.nn.projections.unpacked`), and a tree of Flax `FrozenDict`s
        (a loaded task's) as dicts (`dew.batch.dicts`).
        """
        from dew.nn.projections import unpacked

        # What the source drew fresh beside the weights it loaded, none where other variables replace them.
        self._fresh = ()
        if _loaded(source) and isinstance(source, Extended) and (
                variables is OMITTED or variables is source.variables):
            self._fresh = tuple(source.fresh)
        if _loaded(source):
            variables = source.variables if variables is OMITTED else variables
            processor = source.text_processor if processor is OMITTED else processor
            model = source.model
        else:
            model = source
        # A held tree enters plain: a draw's boxes (`nn.with_logical_partitioning`) are its table's.
        self.variables = None if variables is OMITTED or variables is None else dicts(
            unpacked(model, unboxed(variables)))
        self.processor = None if processor is OMITTED else processor
        return model

    def held_variables(self) -> Variables | None:
        """Return the arrays this objective starts from, or None when it initializes them from a key.

        A continued-pretraining objective returns its checkpoint here, and one
        that keeps a frozen tower next to the model it trains returns the
        tower. The trainer calls this once and passes the result to `init`, so
        an objective never has to read its own held arrays inside a trace.
        The default is the starting tree, `variables`.

        A leaf of the `FROZEN` collection that `init` returns as it is, by
        reference, as the base `init` returns the whole collection (it projects
        `params` alone), is shared: the trainer's state holds that very array,
        which no step donates, so a run and its objective hold one frozen tree
        (`dew.state.apart`). A frozen leaf `init` builds, another
        array's copy or values of its own, is the state's own.
        """
        return self.variables

    counts_tokens: bool = False
    """Whether the objective counts the targets its loss scores (`scored_tokens`), for a run whose
    length is its tokens (`Trainer.fit(tokens=)`) and its tokens a second; an objective over
    another's batches, a distillation's, counts as that one does."""

    def scored_tokens(self, batch: Batch) -> np.ndarray:
        """Each row's tokens the loss scores, read before device placement: what a token budget commits. By
        default every real input, each row's `real_lengths` summed; an objective that scores fewer, a language
        model its shifted targets, counts those. The FLOP count reads the inputs (`real_lengths`)."""
        from dew.data.dataset import rows_of, take_batch

        return np.asarray([np.sum(self.real_lengths(take_batch(batch, np.array([index]))))
                           for index in range(rows_of(batch))], np.int64)

    def scored_units(self, variables: Variables, batch: Batch, step: Step) -> tuple[Loss, jax.Array] | None:
        """The statistics `loss` returns for `batch`, without its `Aux`, by the loss's own path (its
        configured terms, its mode and its model's draws under `step`), with each unit's share of their first
        leaf (a `Ratio`'s total, a routed decoder's prediction total): `[B]` for an example's, `[B, T]` for a
        token's, the shares summing to that leaf. A method that credits each unit by its own loss reads them
        (`dew.objectives.perturbation`). None, the default, where the objective states no units, whose whole
        statistics credit every unit; the model's other collections are left as they are."""
        return None

    def row_tokens(self, batch: Batch) -> int | None:
        """The tokens each of `batch`'s rows holds, read from its shapes alone, so a placed batch
        answers without a wait: the most a row's `scored_tokens` counts, and what a device steps of
        it (`dew.training.memory.step_options`). None where rows hold no token geometry, an image's,
        whose run reads its committed tokens off the devices at each step a count is due."""
        return None

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """Real row (or packed-segment) lengths, read before device placement.

        An objective supplies its own geometry; the base cannot infer token
        counts from an image, a padded tensor shape or a loss's weight.
        """
        from dew.nn.flops import MissingFlopsCount
        raise MissingFlopsCount(f"{type(self).__name__} does not declare real_lengths(batch)")

    def model_flops(self, model, batch: Batch) -> float:
        """Compose one forward's analytical work on this batch's real rows.

        Objectives that execute multiple networks, heads or differently
        sized sequences override this single assembly point. No compiler
        estimate replaces a missing count. `model=None` reads the objective's
        current model, as a prefetched batch does before it is placed.
        """
        from dew.nn.flops import MissingFlopsCount, counted_flops
        if model is None:
            model = vars(self).get("model")
        if model is None:
            raise MissingFlopsCount(f"{type(self).__name__} has no model to count for train/mfu")
        return counted_flops(model, self.real_lengths(batch))

    def training_flops(self, model, batch: Batch) -> float:
        """Full-FT forward/backward estimate, distinct from the forward count.

        Parameter-efficient objectives override this assembly point with
        frozen and trainable matrix work (4*N_frozen + 6*N_trainable), plus
        their attention/state terms. They cannot reuse three times forward
        work. Until their geometry is supplied, model_flops refuses the
        adapter by name rather than reporting a full-FT MFU for PEFT.
        """
        return 3 * self.model_flops(model, batch)

    def trace_key(self) -> Hashable | None:
        """A value of everything this objective's loss, its draw and its optimizer read beside their
        arguments, equal for two objectives whose losses trace alike, so a trace of one serves the other's
        equal fit, a refit or a resume in the same process building it anew (`traced_update_flops`; row
        3873). Complete by default: every attribute it holds, by its value (`frozen_value`), its cached
        properties read into it and an objective it holds by that one's key (`stated_trace`), beside its
        modules as its programs run them (`program_key`), its held tree's shapes and its EMA
        (`traced_by`); all but what its classes leave out by name, each with its reason (`untraced`). A
        setting no class names costs a trace where it differs, never another's program. None where a value
        states none (an array, a closure, an object compared by identity, an objective stating none). A
        key reads the objective as it is now, its modules and head as a fit's rung set them."""
        left = set(type(self)._untraced())
        cached = {name for klass in type(self).__mro__ for name, member in vars(klass).items()
                  if isinstance(member, functools.cached_property)} - left
        run = {id(entry.module) for entry in self.program_key()}
        state = {name: getattr(self, name) for name in sorted(cached)}
        state.update((name, value) for name, value in vars(self).items()
                     if name not in left and name not in HELD and id(value) not in run
                     and not self._classes(name, value))
        # An objective it holds by that one's key, which is frozen already, beside its own state's.
        held = {name: stated_trace(value) for name, value in state.items() if isinstance(value, Objective)}
        if any(key is None for key in held.values()):
            return None
        own = self.traced_by({name: value for name, value in state.items() if name not in held})
        return None if own is None else (own, tuple(sorted(held.items())))

    @classmethod
    def resumed_freely(cls) -> frozenset[str]:
        """The settings a resume may change, its own class's and its bases' (`resumable`, `executed`)."""
        return frozenset(name for klass in cls.__mro__ for name in (*vars(klass).get("resumable", ()),
                                                                   *vars(klass).get("executed", ())))

    def training_record(self) -> dict[str, JSON]:
        """What its loss computes beside its model (`Checkpoints.save`'s `training`, checked by
        `startup.computation_differs`): each traced public JSON setting except `resumed_freely`, plus held
        objectives' records; other values (modules, held trees) are omitted."""
        left = {*type(self)._untraced(), *type(self).resumed_freely(), *HELD}
        settings: dict[str, JSON] = {}
        for name, value in sorted(vars(self).items()):
            recorded = (value.training_record() if isinstance(value, Objective)
                        else _setting_record(value))
            if not name.startswith("_") and name not in left and not isinstance(recorded, _Unrecorded):
                settings[name] = recorded
        return settings

    def resumed(self, training: JSON) -> Self:
        """The objective continuing a checkpoint of record `training`, or `self` when unchanged."""
        del training
        return self

    def resumed_training(self, training: JSON) -> JSON:
        """Canonical JSON binding replaying `resumed` across trainers and AOT (default: full record)."""
        return training

    @classmethod
    def _untraced(cls) -> dict[str, str]:
        """What its trace key leaves out, by name, each with its reason: its own class's and its bases'
        (`untraced`)."""
        return {name: why for klass in reversed(cls.__mro__)
                for name, why in vars(klass).get("untraced", {}).items()}

    def _classes(self, name: str, value: TracedSetting) -> bool:
        """Whether `value`, held as `name`, is the value its class states of it (a fit's ladder setting the
        class's default on the objective), which the key holds by its class (`traced_by`'s modules and the
        caller's key, `stated_trace` by its class): so it keys alike held or not, and two classes of
        another default each key by their own."""
        stated = getattr(type(self), name, _ABSENT)
        if stated is _ABSENT:
            return False
        held = frozen_value(value)
        return held is not UNKEYED and held == frozen_value(stated)

    def traced_by(self, settings: TracedSetting) -> Hashable | None:
        """A trace key (`trace_key`) of the objective's `settings` (`frozen_value`) beside what every
        objective's trace reads: the modules its programs execute as they stand (`program_key`: after a
        rung's substitute, at its head's policy), its held tree's shapes (`held_shapes`), whose arrays pass
        as arguments, and the EMA its step keeps (`EMASpec.stated`); None where its EMA or a setting
        states no value."""
        stated = frozen_value(settings)
        if stated is UNKEYED or (self.ema is not None and self.ema.stated is None):
            return None
        return (tuple(self.program_key()), held_shapes(held_traced(self.held_variables())),
                None if self.ema is None else (self.ema.stated, self.ema.progressed), stated)

    def program_key(self) -> tuple[ProgramModule, ...]:
        """Every module this objective's compiled programs execute, in an order its configuration fixes.

        The trainer substitutes them (`substitute`) to rematerialize or
        quantize, and compiled evaluation programs are reused only while they
        are the same modules. The default is the `model` the objective
        holds, trained, with no head tile, or nothing for one that holds
        none. One that runs several networks overrides this and names each,
        a frozen teacher's untrained.
        """
        model = vars(self).get("model")
        return () if model is None else (ProgramModule(model, None, trained=True),)

    def placement(self, layout: Layout) -> Layout:
        """The run's `layout` as the modules this objective's programs run refine it for their own trees
        (`dew.distributed.placement.RefinesLayout`, a tier-3 model's torch names), each in its turn; the
        layout as it is where none does."""
        for entry in self.program_key():
            if isinstance(entry.module, RefinesLayout):
                layout = entry.module.placement(layout)
        return layout

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        """Replace the modules `program_key` names, one per entry in its order."""
        if len(modules) != len(self.program_key()):
            raise ValueError(f"{type(self).__name__} runs {len(self.program_key())} modules, "
                             f"and {len(modules)} were given")
        if modules:
            (self.model,) = modules

    def substituted(self, modules: Sequence[nn.Module]) -> Self:
        """A copy of this objective running `modules` (`substitute`), this one as it was: every objective
        it holds (a distillation's student and teacher, an actor) copied too, so the copy's substitution
        reaches none of this one's."""
        clone = copy.copy(self)
        for name, held in vars(self).items():
            if isinstance(held, Objective):
                setattr(clone, name, held.substituted([entry.module for entry in held.program_key()]))
        clone.substitute(modules)
        return clone

    def bank_sites(self, store: Variables) -> tuple[DecoderBank, ...]:
        """The scanned layer stacks this objective runs, which a host layout streams as banks, as they
        lie in `store`, the variables the banks are drawn from.

        Each site names a decoder's namespace below every variables
        collection, and its `StackView`, as the model declares them over the
        store's rows. An objective without a layer stack returns an empty
        tuple, and all its variables are entry variables. Only the execution
        snapshot uses these banks; the variables and optimizer trees the
        trainer keeps never take them on.
        """
        return ()

    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """Where the runs a pipeline over `stages` stages stacks lie in `store`, the variables a stage-local
        state is made from: the trainer keeps each stacked by stage on the stage's own devices, its optimizer
        state and EMA with it (`dew.training.stages`). The default is the `model` the objective holds, whose
        tree is the objective's own, as its model declares them (`StagedStacks`); an objective that holds its
        networks in parts of its tree says where each lies."""
        model = vars(self).get("model")
        return model.stage_sites(store, stages) if isinstance(model, StagedStacks) else ()

    @property
    def initializer(self) -> Initializer:
        """`init` as one value a JIT can take, with the held arrays as its arguments (`initializer_of`).

        The trainer builds the initial state inside one JIT. Were the held arrays captured, each would be a
        compiled constant: a loaded 0.6B model's 2.2 GiB embedded in the executable, too large for the
        compilation cache to store. `Partial` is a pytree whose bound arguments are its children, so they
        arrive as JIT arguments however deeply `init` nests its own compilation, and the call always goes
        through the public `init`. Its structure holds the objective weakly, as caches keyed by it outlive the
        fit; the value keeps it alive (`bound_draw`).
        """
        return self.initializer_of(self.held_variables())

    def initializer_of(self, held: Variables | None) -> Initializer:
        """`initializer` over `held`, the held tree laid out as a run holds it (each scanned run of a frozen
        model it nests one bank, `dew.training.execution.held_banks`), which `init` passes through."""
        held = held_traced(held)
        return bound_draw(self, type(self)._drawn, **({} if held is None else {"variables": held}))

    def _drawn(self, key: jax.Array, variables: Variables | None = None) -> Variables:
        """`init` within a fresh draw (`dew.objectives.drawn.fresh_draw`): its forward runs for the variables
        its modules make, none of its values reaching them, so every selector takes its op's generic program
        and no launch is derived, traced or certified at the draw's shapes, and no body of it is rewritten
        (row 11803). The one way a draw runs (`initializer`, `drawn.traced_draw`, `parameter_axes`, row
        12090), so every objective's passes through it once, its own `init` whole: a critic's, an encoder and
        predictor's, a feature probe's (Train 1205's review F2)."""
        from dew.objectives.drawn import fresh_draw

        with fresh_draw():
            # An override may take its variables by keyword alone, as the base names them.
            return self.init(key) if variables is None else self.init(key, variables=held_read(variables))

    _held_parts: ClassVar[bool] = False
    """Whether the held tree may be parts a fresh draw goes beside (a
    pipeline's frozen towers) rather than a starting tree, which holds `params`."""

    def init(self, key: jax.Array, variables: Variables | None = None) -> Variables:
        """Return the whole variables tree, every collection but those a pass observes (`OBSERVED`), from
        one key.

        It must be pure, because the trainer traces it once for shapes and
        once for values. `variables` is the held tree the caller supplies,
        which is how the trainer passes it as data; None means take it from
        this objective's own `held_variables`.

        A held tree that holds `params` is the starting tree, kept as given,
        split or whole; otherwise `fresh_variables` draws one. A held tree
        without `params` is refused, unless the objective holds parts a draw
        goes beside. `complete_variables` then adds what the objective's own
        modules need, and the whole tree's parameters are projected once
        (`projected`, `updated=True`), which leaves held parts that satisfy
        the model's constraint as they are and brings drawn ones to it. An
        objective of several networks overrides this whole.
        """
        held = self.held_variables() if variables is None else variables
        if jax_core.trace_state_clean():
            # Outside any trace, one program, not each operation's, its held arrays kept (row 8682): this
            # body's, which an override calling it then changes once (row 8730's class).
            return drawn_once(lambda tree, draw: self._initialized(draw, held_read(tree)), held_traced(held),
                              key, WHOLE, kept=(Held(self), "init"))
        return self._initialized(key, held_read(held_traced(held)))

    def _initialized(self, key: jax.Array, held: Variables | None) -> Variables:
        """`init`'s body over the held tree it resolved, which an override reaches through the base alone."""
        if held is not None and "params" in held:
            # A store a stage-local run handed on is read on its stored layers, whatever this run keeps.
            from dew.nn.backbones.layer_names import stored_layers

            tree = stored_layers(self, held)
        elif not held or self._held_parts:
            # None or an empty tree draws afresh: `parameter_axes` traces the objective's draw so.
            tree = self.fresh_variables(key, held or None)
        else:
            raise ValueError("variables is the variables dict ({'params': ...}) that "
                             "Pretrained.load and model.init return")
        tree = projected_draw(self, self.complete_variables(key, tree))
        if not held:
            # The draw `parameter_axes` reads, its boxes' names and dispatches static under any trace.
            self.__dict__.setdefault("_drawn_axes", boxed_axes(tree))
            self.__dict__.setdefault("_drawn_dispatches", boxed_dispatches(tree))
        # The draw's shapes, static under any trace (`drawn_shapes`).
        self.__dict__.setdefault("_drawn_shapes", _shapes_of(tree))
        return tree

    def drawn_shapes(self) -> Variables:
        """The shapes of the tree `init` draws, plain (`dew.batch.unboxed`), its held parts among them:
        those its first run recorded, under whatever trace it ran (a run's state traces it), else its draw
        traced for them (`initializer` under `abstract`), which records them. One draw serves every reader
        of its shapes (a stage-local run's layout, `dew.training.stages.StageLocal.of`; the trained modules a
        config names; a traced update's work), where a Qwen3.5-4B's state traced its draw twice, 9.5 of the
        16 s its start traced."""
        found = self.__dict__.get("_drawn_shapes")
        if found is None:
            # Its key made within the trace, nothing computed on any device (rows 12147-12150); the
            # initializer an argument, its held tree traced as the arrays it stands for (`abstract`, 7386).
            drawn = abstract(lambda initializer: initializer(jax.random.key(0)), self.initializer)
            found = self.__dict__.setdefault("_drawn_shapes", _shapes_of(drawn))
        return found

    @functools.cached_property
    def parameter_axes(self) -> dict[tuple[str, ...], LogicalAxes]:
        """The logical axes the objective's modules declare on the parameters they make
        (`nn.with_logical_partitioning`), by each parameter's path from its collection: one table, read off a
        fresh draw of every module traced for its shapes alone (`init` given an empty tree under
        `jax.eval_shape`), which placement, the optimizer and a checkpoint read for a drawn tree and a held
        one alike. A held tree's leaves are held to the draw's shapes, a leaf of another shape refused by its
        path: its axes would name another parameter's dimensions. An objective that draws no fresh tree
        (`fresh_variables`' `NotImplementedError`, its documented answer) holds no draw to read: its held tree
        is placed by its shapes (`dew.inference.place`), its towers by their tables. An objective that holds
        no tree reads the draw its `init` made first, which the trainer traces for its state's shapes
        (`_drawn_axes`), where another trace of it was seconds of a Qwen3.5-4B step's compile (row 4260)."""
        held = self.held_variables()
        if held is None and (drawn_axes := self.__dict__.get("_drawn_axes")) is not None:
            return {**self.tower_axes(), **drawn_axes}
        try:
            # Its key made within the trace: nothing computed, on any device (rows 12147-12150).
            drawn = abstract(lambda: self._drawn(jax.random.key(0), variables={}))
        except NotImplementedError:
            return self.tower_axes()
        if held is not None and "params" in held:
            shapes = {jax.tree_util.keystr(path): np.shape(leaf)
                      for path, leaf in jax.tree_util.tree_leaves_with_path(unboxed(dict(drawn)))}
            for path, leaf in jax.tree_util.tree_leaves_with_path(unboxed(dict(held))):
                name = jax.tree_util.keystr(path)
                if name in shapes and shapes[name] != np.shape(leaf):
                    raise ValueError(f"the held {name} is {np.shape(leaf)}, where the objective's modules "
                                     f"make it {shapes[name]}")
        self.__dict__.setdefault("_drawn_dispatches", boxed_dispatches(drawn))
        return {**self.tower_axes(), **boxed_axes(drawn)}

    def boxes(self) -> contextlib.AbstractContextManager[None]:
        """Its modules' boxes bound while the block runs (`sharding.boxed`): their axes and each expert bank's
        stated dispatch (`sharding.ExpertBox`, `expert_routes.exchange_axes`), off the draw `parameter_axes`
        reads, which records the banks' dispatches beside its axes (`_drawn_dispatches`)."""
        return boxed(self.parameter_axes, self.__dict__.get("_drawn_dispatches", {}))

    def tower_axes(self) -> dict[tuple[str, ...], LogicalAxes]:
        """The axes the frozen towers this objective holds beside its draw were drawn in, by their paths in
        its variables, each tower's own table (`dew.inputs.ConditionEncoder.parameter_axes`): none for an
        objective that holds none."""
        return {}

    def fresh_variables(self, key: jax.Array, held: Variables | None) -> Variables:
        """Draw the tree training starts from when none is held.

        `held` is the parts a draw goes beside, for an objective that holds
        them, else None. An objective that inherits `init` implements this.
        """
        raise NotImplementedError(f"{type(self).__name__} draws no fresh tree: give it variables, "
                                  "or implement fresh_variables")

    def fresh_modules(self) -> tuple[str, ...]:
        """The modules this objective trains that are drawn fresh beside a loaded base, by their paths
        under `params` (`backbone/layers_1/cross_attention`, `head`), which a run trains in a fresh group
        (`dew.optim.OptimConfig.fresh_groups`): what the source it trains drew (`Pretrained.fresh`, held
        where `bind_model` holds its tree as the objective's), an objective declaring besides what it
        draws beside the base it holds. One drawn with no parameter, a tied readout, the group leaves out
        (`fresh_trained`)."""
        return self._fresh

    def fresh_trained(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Those of `fresh_modules` that hold a parameter this objective trains, as its tree is drawn (its
        shapes alone), and those that are one (a parameter a loaded module gained, `Pretrained.with_model`):
        what a fresh group claims (`dew.optim.OptimConfig.claiming`). A tied readout is drawn with none."""
        modules = self.fresh_modules()
        if not modules:
            return (), ()
        from dew.optim import parameter_name

        names = [parameter_name(path) for path, _ in
                 jax.tree_util.tree_leaves_with_path(self.drawn_shapes()["params"])]
        return (tuple(module for module in modules if any(name.startswith(f"{module}/") for name in names)),
                tuple(module for module in modules if module in names))

    def complete_variables(self, key: jax.Array, tree: Variables) -> Variables:
        """Return `tree`, held or drawn, with what the objective's own modules
        add: a loss head, a projector, a phase's split. The default adds nothing."""
        return tree

    def program(self, name: Hashable, function: Callable, *, static_argnames: tuple[str, ...] = (),
                donate_argnames: tuple[str, ...] = (),
                holds: tuple[DeviceStep | AutoEncoder | Guidance | Stepping, ...] = (),
                modules: tuple[nn.Module, ...] = (), step: Mapping[str, Option] | None = None):
        """`function` jitted as this objective's program `name`, reused only while its modules and head
        tiles stay fixed (`program_key`), and under the context it traced in (`trace_context`).

        Every program that runs this objective's modules is one of these, whoever calls it: an
        evaluation, a rollout, a host step. Fit's ladder replaces the immutable Flax model and may
        change a tiled head, and `substitute` may quantize it at the same shapes. Argument shapes
        alone cannot identify those programs, nor can they the pipeline's microbatch count, the
        layout's rules or the links a model decides from. `name` names everything else the program
        fixes. `donate_argnames` are the arguments the program donates, as `jax.jit`'s are: a rollout's live
        state, written in place. `holds` are the objects `function` runs beyond the modules, as the device
        steps a host step runs, a sample's guidance and autoencoder or a rollout's environment, whose numbers
        it bakes in: the program is reused only while they are the same objects, and one over others replaces
        it. `modules` are the networks it runs beside the objective's own, an autoguide's or an autoencoder's:
        they key it as `holds` do. `step` are the XLA options of the training step the program is part of
        (`dew.training.memory.step_compiler_options`), so a host step's programs compile as the resident step
        does. Keep only the current specialization, not a history of old models or steps. The cache is the
        objective's, so its programs live as long as it does: the process-wide seam every other outer program
        shares (`dew.nn.kernels.options.program`) would keep each objective alive with them.
        """
        programs = tuple(program.module for program in self.program_key())
        heads = tuple((program.head_tile, program.head_fused) for program in self.program_key())
        cached = vars(self).get('_program_cache')
        if cached is None or not _same_objects(programs, cached[0]) or heads != cached[1]:
            cached = (programs, heads, {})
            self._program_cache = cached
        from dew.nn.sharding import trace_context
        # The options follow where the program runs (`compiler_options`), so they key it too.
        options = merged(compiler_options(), step)
        key = (name, trace_context(), tuple(sorted(options.items())))
        held = cached[2].get(key)
        kept = (*holds, *modules)
        if held is None or not _same_objects(kept, held[0]):
            # A program jits a fresh callable, so JAX traces it afresh even for the same bound method.
            held = (kept, owned_program(function, step=step,
                                        static_argnames=static_argnames, donate_argnames=donate_argnames))
            cached[2][key] = held
        return held[1]

    @property
    def scalars(self) -> TrainingScalars[Loss, Effects]:
        return TrainingScalars(self)

    def _scalar(self, name: str) -> TrainingScalar[Loss, Effects]:
        """Select a declared training scalar; `objective.loss` selects the loss itself."""
        if name != 'loss' and name not in self.shown:
            raise ValueError(f"the objective does not declare training scalar {name!r}")
        return TrainingScalar(self, name, self.shown.get(name, Shown(better='lower')))

    @abstractmethod
    def loss(self, variables: Variables, batch: Batch, step: Step) -> Loss | tuple[Loss, Aux[Effects]]:
        """Return additive loss statistics for `batch`, optionally paired with an `Aux` of reports.

        A `Ratio` declares a shared normalization mass, and a plain scalar is
        one term of unit mass. Composite statistics are Flax pytrees the
        objective defines; their leaves add across microbatches before
        `reduce_loss` runs on the sum.
        """

    def batch_statistics(self, variables: Variables,
                         part_at: Callable[[jax.Array], tuple[Batch, Step]],
                         split: int) -> tuple[jax.Array, ...] | None:
        """Detached statistics over a split step's logical minibatch (`Step.batch_statistics`), or None.

        Use this only where a minibatch-wide statistic needs the model's live forward (such as Brax PPO's
        current-critic advantage moments or Dreamer's imagined return percentiles); statistics from
        rollout outputs belong on the host before splitting. When `split > 1`, the step's first
        microbatch (`part` 0) runs this once, scanning `part_at(index)` over `0 .. split - 1` at one
        extra forward per part while holding one part's activations at a time, and keeps the stopped
        tuple on `Accumulation` for the remaining parts (including after a mid-window checkpoint
        restore). When `split == 1`, `loss` receives `Step.batch_statistics=None` and computes over its
        whole batch directly.
        """
        del variables, part_at, split
        return None

    def validation_loss(self, variables: Variables, batch: Batch,
                        step: Step) -> Loss | tuple[Loss, Aux[Effects]]:
        """Return `loss`'s statistics in evaluation mode, unless the objective scores held-out rows
        another way. The objective's own sampling still reads the evaluation key."""
        self._check_validation_loss()
        return self.loss(variables, batch, replace(step, training=False))

    def _check_validation_loss(self) -> None:
        """Refuse a validation loss this objective does not define (`validation_loss_refusal`),
        before fit places its state."""
        if (refusal := self.validation_loss_refusal) is not None:
            raise ValueError(refusal)

    @property
    def validation_loss_refusal(self) -> str | None:
        """Why this objective defines no validation loss, None where `validation_loss` scores held-out rows,
        which a validation pass then records whatever else reads it: the one policy of whether an objective
        has a validation loss, which an objective that scores held-out rows otherwise overrides."""
        return None

    @property
    def defines_validation_loss(self) -> bool:
        """Whether `validation_loss` scores held-out rows (`validation_loss_refusal`)."""
        return self.validation_loss_refusal is None

    @staticmethod
    def row_mean(values: jax.Array, batch: Batch, axis: int | tuple[int, ...] | None = None, *,
                 rows: int | tuple[int, ...] = 0, weights: jax.Array | None = None) -> Ratio:
        """Return the mean of `values` over `axis`, as the `Ratio` of their sum and count.

        `rows` is the axis of `values`, or the consecutive axes, that index `batch`'s
        rows. The sum runs over `axis` (every axis by default), and the count is the
        number of entries summed. When the batch is an evaluation batch with
        `VALID_ROWS`, a repeat row has zero weight in both, so a loss and every
        batch-wide term computed through this count each real record once. Without
        `VALID_ROWS`, as in training, this is the sum (`fp32_sum`) and the size.

        With `weights`, each value counts for its weight, broadcast to `values`: the `Ratio`
        is of their weighted sum and the weights' (`dew.nn.precision.weighted_total`), a value
        of weight 0, a padded target's loss, selected away before its product, so a NaN or an
        infinity there adds nothing.
        """
        dtype = at_least_fp32(values.dtype)
        axes = (tuple(range(values.ndim)) if axis is None
                else (axis,) if isinstance(axis, int) else tuple(axis))
        real = None
        if VALID_ROWS in batch:
            held = (rows,) if isinstance(rows, int) else rows
            shape = [values.shape[a] if a in held else 1 for a in range(values.ndim)]
            real = Objective.real_rows(batch, math.prod(values.shape[a] for a in held)).reshape(shape)
        if weights is not None:
            weights = jnp.broadcast_to(weights, values.shape)
            counted = weights if real is None else jnp.where(real, weights, 0)
            return Ratio(*weighted_total(values, counted, axes))
        if real is None:
            count = math.prod(values.shape[a] for a in axes)
            return Ratio(fp32_sum(values, axes), jnp.asarray(count, dtype))
        # Selected rather than multiplied, so a repeat holding a NaN still adds nothing.
        return Ratio(fp32_sum(jnp.where(real, values, jnp.zeros((), values.dtype)), axes),
                     jnp.sum(jnp.broadcast_to(real, values.shape).astype(dtype), axes))

    @staticmethod
    def row_moments(values: jax.Array, batch: Batch, axis: int | tuple[int, ...], *,
                    rows: int | tuple[int, ...] = 0) -> tuple[jax.Array, jax.Array]:
        """Return the mean and the biased variance of `values` over `axis`, over `batch`'s rows
        (`row_mean`), in two passes as `jnp.mean` and `jnp.var` take them; both drop `axis`."""
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        mean, _ = Objective.row_mean(values, batch, axes, rows=rows).mean()
        centered = values - jnp.expand_dims(mean, axes)
        var, _ = Objective.row_mean(jnp.square(centered), batch, axes, rows=rows).mean()
        return mean, var

    @staticmethod
    def real_rows(batch: Batch, rows: int) -> jax.Array:
        """Whether each of `batch`'s `rows` rows is a real record rather than a repeat filling an evaluation
        or rollout batch (`VALID_ROWS`), bool `[rows]`."""
        valid = batch.get(VALID_ROWS)
        if valid is None:
            return jnp.ones((rows,), bool)
        return jnp.asarray(valid, bool).reshape(rows)

    @staticmethod
    def row_weights(batch: Batch, rows: int) -> jax.Array:
        """Each of the batch's `rows` rows' weight, float32: 1 for a real row and 0 for a repeat that fills an
        evaluation batch (`VALID_ROWS`), and 1 for every row of a training batch (`real_rows`). A rule an
        objective computes itself weights its rows by this, as `row_mean` does."""
        return Objective.real_rows(batch, rows).astype(jnp.float32)

    @staticmethod
    def _clean_rows(batch: Batch, rows: int) -> tuple[Batch, jax.Array]:
        """`batch` with row-indexed entries on filler rows (`VALID_ROWS=False`) replaced by zeros so
        non-finite filler values never enter forward or reverse-mode AD, beside `real_rows`."""
        real = Objective.real_rows(batch, rows)
        if VALID_ROWS not in batch:
            return batch, real

        def neutral(leaf):
            entries = jnp.asarray(leaf)
            if entries.ndim == 0 or entries.shape[0] != rows:
                return leaf
            expanded = real.reshape(rows, *(1,) * (entries.ndim - 1))
            return jnp.where(expanded, entries, jnp.zeros((), entries.dtype))

        cleaned = {key: value if key == VALID_ROWS else jax.tree.map(neutral, value)
                   for key, value in batch.items()}
        return cleaned, real

    @staticmethod
    def accuracy(correct: jax.Array, batch: Batch, weights: jax.Array | None = None, *,
                 rows: int | tuple[int, ...] = 0) -> Ratio:
        """Return the right answers among the counted ones, as the `Ratio` of the two.

        `correct` is 1 where an answer is right and 0 where it is wrong, and
        `weights` (1 everywhere by default) is what each answer counts for, a
        target mask for instance. Both sums go through `row_mean` over every
        axis, with `rows` as it reads them, so a repeat row of an evaluation
        batch counts in neither. `.mean()` is the accuracy, and 0 when nothing
        is counted. Every accuracy an objective reports is this one.
        """
        counted = jnp.ones_like(correct) if weights is None else weights
        hits = Objective.row_mean(correct * counted, batch, rows=rows).total
        return Ratio(hits, Objective.row_mean(counted, batch, rows=rows).total)

    def _loss(self, variables: Variables, batch: Batch, step: Step, *,
              validation: bool = False) -> tuple[Loss, Aux[Effects]]:
        marked = batch
        if EXAMPLE_ROWS in batch:
            # The trainer's column of the examples' places is the step's (`Step.example_index`).
            batch = {name: value for name, value in batch.items() if name != EXAMPLE_ROWS}
        witness = Witness() if step.record and not validation else None
        step = step if witness is None else replace(step, witness=witness)
        if not (self.passes_progress or validation):
            self._refuse_unpassed_progress()
        if validation:
            # A validation's step is no training step, so its model reads the run's end (`progress`).
            loss = self.validation_loss(variables, batch, step)
        else:
            watched = step.watched
            with (watching(watched.modules, histogram=watched.histogram, cotangents=watched.cotangents)
                  if watched else contextlib.nullcontext()):
                loss = self.loss(variables, batch, step)
        if _has_aux(loss):
            stats, aux = loss
        else:
            stats, aux = loss, Aux[Effects](metrics={})
        if witness is not None:
            # A batch with no rows has no examples (`example_fields`), and records none.
            places = jnp.zeros((0,), jnp.int32) if step.example_index is None else step.example_index
            aux = replace(aux, record=witness.report(marked, places))
        return stats, aux

    def reduce_loss(self, stats: Loss) -> tuple[jax.Array, jax.Array]:
        """Return the objective value of summed statistics and whether they have any mass.

        A `Ratio` reduces by `Ratio.mean`, terms `Weighted` together by
        `Weighted.mean`, and a scalar is its own value with mass one. Other
        composite statistics need an override, since the default raises
        `TypeError` for them.
        """
        if isinstance(stats, (Ratio, Weighted)):
            return stats.mean()
        if isinstance(stats, (jax.Array, float, int)):
            value = jnp.asarray(stats)
            value = value.astype(at_least_fp32(value.dtype))
            if value.ndim != 0:
                raise ValueError("a unit-mass loss must be scalar")
            return value, jnp.asarray(a=True)
        raise TypeError("custom loss statistics require Objective.reduce_loss")

    @staticmethod
    def with_gradients(stats: Loss, gradients, params: Variables) -> Loss:
        """Return `stats` with `gradients` as their derivative in `params`: a gradient rule not the loss's.

        `gradients` has the structure of `stats`: for each scalar statistic,
        its gradient with respect to `params` (the trained `params`
        collection `loss` was given), or None for one no parameter moves.
        A rule is the derivative of the statistic as returned, a `Ratio`'s
        total say, so the step applies it over the mass after the reduction,
        as it does the total's own derivative. A
        `loss` that computes its own update rule (e-prop's eligibility traces,
        a forward-gradient or evolution-strategies estimate, a synthetic
        gradient) returns this. Each statistic keeps its value and takes the
        rule as its derivative in `params` (a custom JVP), so the trainer's
        one gradient path, with its microbatching, accumulation, sharding and
        logging, applies the rule as it applies `jax.grad`'s, and a pass that
        reads only the values, a validation pass's, never computes the rule.

        A rule binds to the parameter at its own path, so each statistic's
        gradients name exactly the parameters' paths, each leaf of its
        parameter's shape; any mapping container will do (a dict for a
        FrozenDict), and its dtype may differ. Anything else is refused,
        naming the statistic and the paths.
        """
        def paths(tree) -> dict:
            leaves = jax.tree_util.tree_leaves_with_path(tree)
            return {jax.tree_util.keystr(path): leaf for path, leaf in leaves}

        expected = paths(params)

        def held(where, value, gradient):
            value = jax.lax.stop_gradient(jnp.asarray(value))
            if gradient is None:
                return value
            name = jax.tree_util.keystr(where) or "the loss"
            if value.ndim:
                raise ValueError(f"{name} has supplied gradients, so it is a scalar, not {value.shape}")
            given = paths(gradient)
            if given.keys() != expected.keys():
                raise ValueError(f"the gradients of {name} name {sorted(given.keys() - expected.keys())}, "
                                 f"which no trained parameter is, and miss "
                                 f"{sorted(expected.keys() - given.keys())}")
            wrong = [f"{path} {jnp.shape(given[path])} for {jnp.shape(leaf)}"
                     for path, leaf in expected.items() if jnp.shape(given[path]) != jnp.shape(leaf)]
            if wrong:
                raise ValueError(f"the gradients of {name} are not their parameters' shapes: "
                                 f"{', '.join(wrong)}")
            rule = jax.tree.unflatten(jax.tree.structure(params), [given[path] for path in expected])
            return _ruled(value, jax.lax.stop_gradient(rule), params)

        return jax.tree_util.tree_map_with_path(held, stats, gradients)

    def scalar_loss(self, variables: Variables, batch: Batch, step: Step) -> tuple[jax.Array, Aux[Effects]]:
        """Return the reduced loss and the `Aux` for `batch`, so JAX can differentiate the loss directly."""
        stats, aux = self._loss(variables, batch, step)
        value, _ = self.reduce_loss(stats)
        return value, aux

    def tile_head(self, tile: tuple[int, int] | None = None) -> str | None:
        """Move a head that keeps its whole logits for the backward pass to a bounded tile.

        The tile is `tile`, or the objective's own when that is None. The return value describes the new
        tile, or is None when there was nothing to move, as for an objective with no such head. This is the
        first rung of the fit ladder (`dew.training.memory.recompute_more`,
        `dew.training.planning.FitSearch.ladder`), and a resumed run moves to the same rung again."""
        return None

    def tiles_first(self, templated: Callable[[], bool]) -> bool:
        """Whether a cold fit search starts its head at its tile (`memory.tiled_start`): none here."""
        return False

    def unfuse_head(self) -> str | None:
        """Move a tiled head that takes its gradient in the forward to the tiled head's backward.

        The fused head is the faster where it fits; its chunk holds the whole vocabulary's logits, which the
        tiled head bounds to a tile, so this is the rung of the fit ladder after `tile_head`. The return
        value describes the move, or is None where nothing moved, as for an objective whose step fuses no
        head."""
        return None

    def restore_head(self, tile: tuple[int, int] | None, *, fused: bool) -> None:
        """Set the head's backward tile to `tile`, None keeping its whole logits, and whether a tiled
        head takes its gradient in the forward (`unfuse_head`).

        The trainer fits each batch shape it meets on its own, so before it compiles a new shape it puts
        the objective back at the run's own rung, the head's included (`tile_head` and `unfuse_head` only
        ever move up). An objective with no such head has only None to restore."""
        if tile is not None:
            raise ValueError(f"{type(self).__name__} has no head to tile, so no tile {tile} to restore")

    def projected(self, params: Variables, *, updated: bool) -> Variables:
        """Return the stored parameters a training step reads and updates: the trainable `params`
        projected by the model's constraint (`dew.nn.protocols.ProjectsParameters`), as is where the
        model declares none.

        A step's forward reads `projected(params, updated=False)`, and its update applies to them,
        which the optimizer sees; the step stores the updated ones `projected(..., updated=True)`.
        The tree a run starts from is projected once with `updated=True` (`init`). The default
        projects the `model` this objective trains; an objective that trains several networks
        projects each one's own tree (`projected_parts`)."""
        model = vars(self).get("model")
        return model.projected(params, updated=updated) if isinstance(model, ProjectsParameters) else params

    def apply_effects(self, variables: Variables, effects: Effects) -> Variables:
        """Return replacement nonparameter collections computed from one accepted window's `effects`.

        The trainer calls this once per committed update with the effects
        summed over the window's microbatches. The default raises `TypeError`.
        """
        raise TypeError("deferred effects require Objective.apply_effects")

    def predict(self, params: Variables, batch: Batch, step: Step, *, train: bool,
                layers: Sequence[int] = (), logits: bool = True, terms: HeadRead | None = None,
                ce_gate: TokenGate = "none", correct: bool = False) -> tuple[Loss, Aux[Effects], Prediction]:
        """Return `(statistics, aux, Prediction)` for `batch`, matching `loss` (with `train` toggling
        dropout). `logits` requests whole `[B, S, vocab]` scores; `terms` delegates head scoring
        (`chunked.HeadRead`); `ce_gate` applies a detached `TokenGate` to cross entropy before combining
        per-pass or auxiliary terms; `correct` asks its targets' top-1 correctness (`Prediction.correct`).
        Raises `TypeError` when the objective scores no token logits."""
        raise TypeError(f"{type(self).__name__} scores no token logits")

    def final_states(self, params: Variables, batch: Batch, step: Step, *, layers: Sequence[int] = ()
                     ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """The final states its head scores `batch`'s targets from in evaluation mode at `step` and the states
        of `layers`, no head applied: what a frozen teacher gives a distillation that scores both heads in one
        pass (`terms`); for an objective that predicts by its head alone (`predicts_by_head`)."""
        raise TypeError(f"{type(self).__name__} predicts by no head")

    @property
    def predicts_by_head(self) -> bool:
        """Whether its prediction states the final states its logits are its head's of (`Prediction.final`),
        so a caller reading every column reads them a slice at a time through its head
        (`output_table`); none for an objective whose scores go through more than its head."""
        return False

    def output_table(self, variables: Variables) -> OutputTable | None:
        """The head its prediction's final states are scored through over `variables`, as one matrix
        (`dew.nn.protocols.head_table`); None where it predicts by no head (`predicts_by_head`) or no matrix
        alone is its head, whose whole logits a caller reading every column reads."""
        return None

    def evaluate(self, params: Variables, batch: Batch, step: Step) -> Artifacts | None:
        """Return scoring artifacts for every row of the global batch that all processes evaluate.

        Every process runs this numerical work, outside the optimizer's jit.
        Display sampling and decoding go in `preview`. Each scoring batch has
        its own key, and `step.ema` holds the averaged weights. The default
        returns `_evaluation_scores` over the `evaluation_variables`, compiled
        for the current modules, or None for an objective that scores no tokens.
        """
        if self._evaluation_scores is None:
            return None
        # Compiled for the current modules: run op by op, the model's forward would dispatch every operation
        # of every validation batch from the host, and jax's eager shard_map refuses the chunked head's map
        # over the data axis alone.
        scores = self.program('scores', self._evaluation_scores)
        return scores(self.evaluation_variables(params, step), batch, replace(step, ema=None))

    _evaluation_scores: Callable[..., Artifacts] | None = None
    """The per-token scores of one evaluation batch, a pure function of the weights, the batch and the pass's
    step, whose draws are its examples' (`Step.sample`), each pass's beside them where a loss weighs a looped
    model's (`dew.objectives.passes.PassReports`), or None when the objective scores no tokens."""

    _validation_scores: Callable[..., tuple[Loss, Artifacts]] | None = None
    """One validation batch's loss statistics and the artifacts `evaluate` returns for it, from one scoring of
    the batch: a pure function of the evaluation weights, the batch and the pass's step in evaluation mode.
    None when the objective scores the two apart. An objective that declares it returns what `validation_loss`
    and `evaluate` return, so a subclass that changes either declares its own (`joint_scores`)."""

    @property
    def joint_scores(self) -> Callable[..., tuple[Loss, Artifacts]] | None:
        """`_validation_scores` where one scoring of a validation batch gives its loss and what `evaluate`
        returns: declared by a class whose `evaluate` it reproduces, its own or a base's. None where it
        declares none, or a subclass overrides `evaluate` beneath it, which scores the two apart, its
        artifacts its own, until it declares joint scores of its own (row 19757)."""
        scores = self._validation_scores
        if scores is None:
            return None
        mro = type(self).__mro__
        declared = next(klass for klass in mro if "_validation_scores" in vars(klass))
        evaluated = next(klass for klass in mro if "evaluate" in vars(klass))
        return scores if mro.index(evaluated) >= mro.index(declared) else None

    def _validation_report(self, variables: Variables, batch: Batch, step: Step, *, loss: bool,
                           evaluate: bool) -> tuple[Loss | None, Artifacts | None]:
        """One validation batch's loss statistics where `loss`, and what
        `evaluate` returns where `evaluate`.

        `variables` are the weights `evaluate` takes; the loss reads their
        `evaluation_variables`. Where both are asked for and the objective
        scores them together (`joint_scores`), the batch is scored once.
        `step` is the evaluation's, no training step (`Step.training`).
        """
        weights = self.evaluation_variables(variables, step)
        if loss and evaluate and (joint := self.joint_scores) is not None:
            report = self.program('report', joint)
            return report(weights, batch, step)

        def validated_loss(variables, batch, step):
            # Named, as JAX's compile events name its program (`dew.telemetry.compiles.Compiles`).
            return self._loss(variables, batch, step, validation=True)[0]

        statistics = self.program('loss', validated_loss)(weights, batch, step) if loss else None
        return statistics, self.evaluate(variables, batch, step) if evaluate else None

    def _reports_by_program(self, *, loss: bool, evaluate: bool) -> bool:
        """Whether `_validation_report` with these flags runs the objective's programs alone (`program`):
        its loss, or its loss and scores together (`joint_scores`), which a run compiled ahead compiles
        over shapes (`dew.training.evaluation.warmed_ahead`); an `evaluate` of its own may read the batch on
        the host."""
        return not evaluate or (loss and self.joint_scores is not None)

    def evaluation_variables(self, variables: Variables, step: Step) -> Variables:
        """Return the weights a validation pass and a preview score: the step's average when the run keeps
        one, unless that average is the objective's frozen reference (`ema_is_reference`), else
        `variables`."""
        return variables if step.ema is None or self.ema_is_reference else step.ema

    def _pipeline_weights(self, state: TrainState, ema: bool | None) -> Variables:
        if self.ema_is_reference or ema is False or (ema is None and state.ema is None):
            return state.variables
        return state.averaged

    @classmethod
    def model_tree(cls, variables: Variables) -> Variables:
        """The model's own subtree of a tree this objective's class trains (`_model_part`), or the whole
        tree when the objective names none: what a saved run's loader reads (`SavedRun.variables`)."""
        return variables if cls._model_part is None else part(variables, cls._model_part)

    def model_variables(self, variables: Variables) -> Variables:
        """Return the model's own tree out of `variables` (trained and frozen collections together, or the
        model's part when the objective nests the model beside other networks)."""
        return self.model_tree(variables)

    def check(self, batch: Batch) -> None:
        """Refuse a host batch failing declared inputs/shapes (`InputSpec.check`) or values (`admit`)."""
        if self.inputs is not None:
            self.inputs.check(batch)
        self.admit(batch)

    def admit(self, batch: Batch) -> None:
        """Refuse a host batch failing token bounds or objective-specific invariants."""
        if self.inputs is not None:
            self.inputs.bounded(batch)

    def admit_at(self, batch: Batch, updates: jax.Array) -> None:
        """Check the batch against its committed update count before an executable reads it."""
        del batch, updates

    def admit_shapes(self, batch: Batch) -> None:
        """Refuse post-`DeviceStep` abstract shapes (`check_inputs`, row 18751)."""
        del batch

    def admit_device(self, batch: Batch) -> jax.Array | None:
        """Optional traced bool validating post-`DeviceStep` batch invariants (row 18751)."""
        del batch
        return None

    def bind_widths(self, widths: Mapping[str, object]) -> None:
        """Take the run's static widths, the facts its data's run-scoped steps bound (`Loader.widths`,
        such as a decision's `slots`), before the run records its task (`task_settings`). An objective
        whose task pads to none keeps none."""
        del widths

    def task_settings(self) -> DataclassInstance | None:
        """Return the task settings a saved step records beside its model (`settings`), or None when the
        objective declares no inference contract (`inference_record` puts them beside the model's record)."""
        return None

    def progress(self, step: Step) -> Progress:
        """The run's progress this step's loss passes a model that reads it (`dew.nn.progress`): the
        updates the run committed before a training step (`Step.committed`), and the run's end in any
        other, a validation's and its report's alike (`Step.training`), whose update clock stays as it
        is for what else reads it."""
        return Progress(step.committed) if step.training else END

    def progress_readers(self) -> tuple[nn.Module, ...]:
        """The trained modules its programs run (`program_key`), whatever the objective holds, whose
        computation changes over a run (`ReadsProgress`): those a training step passes the run's
        progress, or trains at the run's end."""
        return tuple(entry.module for entry in self.program_key() if entry.trained
                     and isinstance(entry.module, ReadsProgress) and entry.module.reads_progress())

    def _refuse_unpassed_progress(self) -> None:
        """Refuse a module that reads the run's progress (`progress_readers`) under an objective whose
        loss passes it none (`passes_progress`): it would train at the run's end."""
        for module in self.progress_readers()[:1]:
            raise ValueError(f"{type(self).__name__} passes its model no run's progress, which a "
                             f"{type(module).__name__} reads (dew.nn.progress): it would train at the "
                             f"run's end")

    def recorded_model(self) -> nn.Module:
        """The model a saved step's record names (`inference_record`): the objective's own."""
        return self.model

    def loop_input_shape(self, batch: Batch) -> tuple[int, int] | None:
        """The decoder's [rows, tokens] per microbatch, or None without a common layout."""
        return None

    def looped(self, variables: Variables) -> tuple[LoopGathering, Variables] | None:
        """The decoder whose one-block loop this objective's step runs, as the step runs it (every pass
        leaving through the coda where the loss scores each pass's exit, `dew.objectives.passes.exiting`),
        and its own variables cut from `variables`, the objective's tree whatever its leaves (arrays, their
        shardings or shapes): what a plan prices the loop's gathered passes by (`dew.training.plan`,
        `LoopGathering`). None where the step runs no one-block loop, as an objective over none says here."""
        del variables
        return None

    def run_tokenizer(self) -> Tokenizer | None:
        """The tokenizer the objective's task encodes text with (its processor's), which a checkpoint holds
        in the run (`dew.inference.tasks.hold_sources`); None where it has none."""
        from dew.inference.tasks import RunProcessor

        return self.processor.tokenizer if isinstance(self.processor, RunProcessor) else None

    def inference_record(self) -> JSON:
        """Return the model and task settings that let a saved step be rebuilt.

        It records the objective's import path, its `recorded_model`'s record,
        `task_settings`, field by field, the numerics the step trained under
        (`generation.run_precision`) and the attention kernel it pinned, if any, which a
        loaded task's calls trace under (`dew.inference.tasks.InItsForm.traced`). An
        objective that declares no task settings returns None; a custom research method
        can still restore its raw state.
        """
        from dew import _cache
        from dew.nn.kernels import generation
        from dew.registry import ModelConfig, import_path, record_fields, to_record

        settings = self.task_settings()
        if settings is None:
            return None
        # The attention kernel the run pins (`Diagnostics.kernels`, which `RunConfig.traced` names), where
        # it pins one: a loaded task traces under it (`SavedRun.kernels`), an execution choice beside the
        # model and objective, which a resume compares alone (the API02 review).
        pinned = dict(_cache.KERNEL_CHOICES.value).get('attention', 'auto')
        return {'objective': import_path(type(self)),
                'model': to_record(ModelConfig.from_model(self.recorded_model()), ModelConfig),
                **record_fields(settings, type(settings)),
                'precision': to_record(generation.numerics(), Numerics),
                **({} if pinned == 'auto' else {'kernels': {'attention': pinned}})}

    def build_task(self, variables: Variables, *,
                   processor: Processor | None | Omitted = OMITTED) -> Task | SavedTask:
        """Return the task over `variables`, the trained tree as the run keeps it.

        `processor` encodes and decodes in place of the objective's own, an explicit None included. An
        objective whose `saved_task` builds from the settings its run records (`SettingsTask`) builds it from
        its own (`task_settings`) over its model, as a saved run of it loads; any other overrides this, or has
        no inference task and raises `TypeError`. A plugin objective's task is its own `saved_task` class, so
        the return type also allows a `SavedTask` besides Dew's own tasks.
        """
        task, settings, model = self.saved_task, self.task_settings(), vars(self).get("model")
        if task is None or settings is None or model is None or not isinstance(task, SettingsTask):
            raise TypeError(f"{type(self).__name__} has no inference task")
        return task.from_settings(model, variables, settings,
                                  self.processor if processor is OMITTED else processor)

    def pipeline(self, state: TrainState, *, ema: bool | None = None,
                 processor: Processor | None | Omitted = OMITTED) -> Task | SavedTask:
        """Return the trained model as its inference task, over `state`'s weights.

        With `ema` None, the task uses `state.averaged` when the objective keeps an average and the live
        parameters otherwise, which is how `dew.pipeline` reads a run. True requires the average, and False
        selects the live parameters. An objective with a reference policy returns the trained policy, never
        the frozen reference its loss compares against. The arrays keep their placement. `build_task` builds
        the task, with `processor` in place of the objective's own.
        """
        return self.build_task(self._pipeline_weights(state, ema), processor=processor)

    @property
    def draws_preview(self) -> bool:
        """Whether `preview` draws anything (an LM objective's names samples to draw), so a run tracking its
        validation previews it by default (`dew.config.RunConfig.skipped_preview`)."""
        return True

    def preview_refusal(self) -> str | None:
        """Why this objective's `preview` cannot sample (a model that refuses generation), None where it can:
        a preview a run asks for is refused before its first step, one it takes by default is skipped,
        saying why (`dew.config.RunConfig.train`)."""
        return None

    def preview(self, params: Variables, batch: Batch, step: Step, *,
                scored: Artifacts | None = None) -> Artifacts | None:
        """Return one event's display artifacts, reusing the first batch's scores when given.

        The trainer calls this on every process, with a preview key in `step.key` that is separate from the
        scoring keys. Before any collective inside it, use `agree_process_phase` to agree on local setup and
        generation failures, so every process reaches the same point. Finish all gathers before decoding on
        the root process alone. The trainer agrees on the hook's final outcome across processes before it runs
        any later collective. The default returns `scored` when given, and otherwise the result of `evaluate`.
        """
        return scored if scored is not None else self.evaluate(params, batch, step)

    def preview_programs(self, params: Variables, batch: Batch, step: Step, *, scored: bool) -> None:
        """Compile the programs `preview` runs over `batch`, its leaves shapes (`jax.ShapeDtypeStruct`) under
        Dew's compile point's `collecting`, which runs nothing: an evaluation's warm-up does, beside its
        scores (`dew.training.evaluation.warmed_ahead`), and never calls `preview`, which reads a live batch's
        values (row 19796). The default preview's: `evaluate`'s where it is handed no scores (`scored`); an
        objective whose preview samples states its sampler's."""
        if not scored:
            self.evaluate(params, batch, step)


M = TypeVar("M", bound="nn.Module", covariant=True)


@runtime_checkable
class Source(Protocol[M]):
    """A loaded model an objective can train in place of a bare model: `LMObjective(qwen, seq_len=512)` reads
    its `model`, its `variables` as the starting tree and its `text_processor`. `dew.interop.Pretrained` is
    one; the protocol keeps `dew.objectives` from importing `dew.interop`. `M` is the kind of model it
    carries, which an objective that trains one kind checks when it reads it."""

    @property
    def model(self) -> M: ...

    @property
    def variables(self) -> Variables: ...

    @property
    def text_processor(self) -> Processor | None: ...


@runtime_checkable
class Extended(Protocol):
    """A loaded source that names what of its model it drew fresh beside the weights it loaded, by each
    parameter's or module's path under `params`, as `dew.interop.Pretrained` does (`fresh`)."""

    @property
    def fresh(self) -> tuple[str, ...]: ...


@runtime_checkable
class Ending(Protocol):
    """A loaded source that names the end-of-sequence ids its generation stops at, as
    `dew.interop.Pretrained` does (`eos_token_ids`)."""

    @property
    def eos_token_ids(self) -> tuple[int, ...]: ...


def ended(source: nn.Module | Source, eos_token_ids: Sequence[int] | Omitted) -> tuple[int, ...]:
    """The end-of-sequence ids a task over `source` stops at: `eos_token_ids` where given, else a
    loaded source's own (`Ending`), else none, as a bare model names none."""
    if eos_token_ids is not OMITTED:
        return tuple(eos_token_ids)
    return tuple(source.eos_token_ids) if isinstance(source, Ending) else ()


S = TypeVar("S")


def _loaded[Model: nn.Module](source: Model | Source[Model]) -> TypeIs[Source[Model]]:
    """Whether `source` is a loaded source rather than a bare model."""
    return isinstance(source, Source)


@runtime_checkable
class Metric(Protocol[S]):
    """Reduces a validation pass to one scalar, on the host.

    The metric computes statistics for each batch as it arrives, merges them
    into an accumulator and finalizes the accumulator once at the end.

    The first batch's statistics become the pass's accumulator. That state
    belongs to the one pass, so `merge` may update its buffers in place. A
    metric must never run process collectives or keep state between passes.
    It may have a `shown` attribute, a `Shown` for how the training display
    shows it, and a `fields` attribute, the batch fields it reads beside its
    artifact (`dew.eval.common.Mean.fields`, FID's reference images), which
    every split it scores holds from its first batch (row 10561).
    """

    @property
    def name(self) -> str: ...

    @property
    def reads(self) -> type:
        """The scoring artifact type this metric reads."""
        ...

    def __call__(self, artifact: Artifact, batch: Batch, /) -> S:
        """Compute one complete batch's sufficient statistics from the scoring artifact of type `reads`."""
        ...

    def merge(self, accumulated: S, contribution: S, /) -> S:
        """Merge one batch's statistics into the pass's accumulator and return the result."""
        ...

    def finalize(self, accumulated: S, /) -> float:
        """Return the scalar for the completed pass."""
        ...


def merge_totals(accumulated: tuple[float, float],
                 contribution: tuple[float, float]) -> tuple[float, float]:
    """Add one batch's (total, count) pair into a metric's accumulator.

    Every metric whose statistic is a sum over a count merges this way, so
    a pass over batches of different sizes still weighs by the count.
    """
    return accumulated[0] + contribution[0], accumulated[1] + contribution[1]


def mean_of_totals(accumulated: tuple[float, float]) -> float:
    """Divide a metric's summed total by its summed count."""
    return accumulated[0] / accumulated[1]


def traced_shapes(tree):
    """`tree` with each leaf the shape, dtype and weak type of its abstract value (`jax.typeof`): what a
    trace reads of arrays that pass to it as arguments, as `jax.eval_shape` would give them (a key's dtype,
    a weak type), tracing nothing and converting no array."""
    def shaped(leaf) -> jax.ShapeDtypeStruct:
        aval = jax.typeof(leaf)
        return jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)

    return jax.tree.map(shaped, tree)


def shapes_key(shapes) -> Hashable:
    """A tree of shapes (`traced_shapes`) as a value: its structure and its leaves."""
    return jax.tree.structure(shapes), tuple(jax.tree.leaves(shapes))


def held_shapes(tree) -> Hashable:
    """`tree`'s structure and each leaf's shape, dtype and weak type (`traced_shapes`), what a trace reads
    of a tree its arrays pass to as arguments; None for none."""
    return None if tree is None else shapes_key(traced_shapes(tree))


def stated_trace[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> Hashable | None:
    """`objective.trace_key()` where Dew defines its class, or where its class states its own (a user's
    override of `Objective.trace_key`, which states what its loss reads); else None: a class of a user's or
    another library's may read in its loss what none of its attributes holds (a module's global, a
    closure's cell), which the default key cannot state."""
    dews = type(objective).__module__.partition(".")[0] == "dew"
    return objective.trace_key() if dews or type(objective).trace_key is not Objective.trace_key else None


_ABSENT = object()
"""What a class states of a name it does not hold (`Objective._classes`)."""

class _Unrecorded:
    """A setting no training record states (`_setting_record`)."""


_UNRECORDED = _Unrecorded()


def _setting_record(value: TracedSetting) -> JSON | _Unrecorded:
    """`value` as a training record states it (`Objective.training_record`): a number, a string, a truth value
    or None as itself, a sequence of them as a list, a `RecordedSetting` as it states itself; anything else
    `_UNRECORDED`."""
    if isinstance(value, RecordedSetting):
        return value.setting_record()
    match value:
        case None | bool() | int() | float() | str() if type(value) in (type(None), bool, int, float, str):
            return value
        case list() | tuple() if type(value) in (list, tuple):
            parts: list[JSON] = []
            for part in value:
                recorded = _setting_record(part)
                if isinstance(recorded, _Unrecorded):
                    return _UNRECORDED
                parts.append(recorded)
            return parts
        case _:
            return _UNRECORDED

HELD = frozenset({"variables", "ema"})
"""The attributes every objective's key states its own way (`Objective.traced_by`): the tree it starts
from by its shapes (`held_variables`, whose arrays pass as arguments) and its EMA by its spec."""


class _Unkeyed:
    """A part of a trace's settings that states no value (a function, an object compared by identity)."""


UNKEYED = _Unkeyed()


type TracedSetting = (Hashable | Mapping[str, TracedSetting] | Sequence[TracedSetting] | DataclassInstance
                      | None)
"""A setting an objective holds, as its trace key states it (`Objective.trace_key`): a hashable value (a
number, a string, a Flax module, a frozen dataclass), a mapping or sequence of such, or a dataclass of them,
which `frozen_value` reads as a value, or refuses as none where any part is a function or an object
compared by identity."""


def frozen_value(value: TracedSetting) -> Hashable:
    """`value` as a value a trace can be kept by: a mapping as its sorted entries, a sequence as a tuple, a
    dataclass as its type and fields, recursively, a number, string or other hashable value as itself (a
    Flax module by its fields); `UNKEYED` where any part is a function, or an object of no value (one
    hashed by its identity, or not at all)."""
    from flax import linen as nn

    if isinstance(value, Mapping):
        entries = tuple(sorted((name, frozen_value(field)) for name, field in value.items()))
        return UNKEYED if any(field is UNKEYED for _, field in entries) else entries
    if isinstance(value, list | tuple):
        parts = tuple(map(frozen_value, value))
        return UNKEYED if any(part is UNKEYED for part in parts) else (type(value), parts)
    if is_dataclass(value) and not isinstance(value, type | nn.Module):
        stated = tuple((declared.name, frozen_value(getattr(value, declared.name)))
                       for declared in fields(value))
        return UNKEYED if any(part is UNKEYED for _, part in stated) else (type(value), stated)
    if ((callable(value) and not isinstance(value, nn.Module))
            or type(value).__hash__ in (None, object.__hash__)):
        return UNKEYED
    return value


_TRACED: weakref.WeakKeyDictionary[object, dict[Hashable, tuple[float, float]]] = (
    weakref.WeakKeyDictionary())

_KEYED_FLOPS: collections.OrderedDict[Hashable, _facts.Held[tuple[float, float]]] = collections.OrderedDict()
"""`traced_update_flops`' counts of objectives that state their trace (`Objective.trace_key`), by that key
and the batch's shapes, the `KEYED_FLOPS` latest (`_cache.holding`): a refit's objective, built anew, reads
its equal's."""

KEYED_FLOPS = 256


def _shapes_of(tree) -> Variables:
    """`tree`'s leaves' shapes and dtypes, unboxed (`dew.batch.unboxed`): arrays, tracers and abstract values
    alike."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype), unboxed(tree))


def traced_update_flops(objective: Objective[Loss, Effects], batch: Batch) -> tuple[float, float]:
    """The work of an update of `objective` on `batch` as its traced programs run it, for an objective whose
    work no closed form counts (`dew.nn.flops.traced_flops`): its loss's forward, and its loss's gradient's
    program, the forward and the backward as JAX differentiates it, none through a stopped gradient (a world
    model's imagined rollouts, whose actor learns by REINFORCE). Kept by the batch's shapes, so a run whose
    batches keep theirs traces once."""
    from dew.nn.flops import traced_flops

    shapes = traced_shapes(batch)
    signature = shapes_key(shapes)
    kept = _TRACED.setdefault(objective, {})
    if signature not in kept:
        def counted() -> tuple[float, float]:
            variables = objective.drawn_shapes()
            step = Step(step=jnp.zeros((), jnp.int32), key=jax.random.key(0), ema=None)
            rest = {name: value for name, value in variables.items() if name != "params"}

            def forward(variables: Variables, batch: Batch) -> jax.Array:
                return objective.scalar_loss(variables, batch, step)[0]

            def gradient(params: Variables, rest: Variables, batch: Batch) -> Variables:
                return jax.grad(lambda params: forward({**rest, "params": params}, batch))(params)

            return (traced_flops(forward, variables, shapes),
                    traced_flops(gradient, variables["params"], rest, shapes))

        key = stated_trace(objective)
        # An objective that states its trace reads its equal's counts (`_cache.holding`).
        kept[signature] = counted() if key is None else _cache.holding(
            _KEYED_FLOPS, (type(objective), key, signature), counted, KEYED_FLOPS)
    return kept[signature]

__all__ = [
    "OMITTED",
    "Aux",
    "EMASpec",
    "Exponentiated",
    "Metric",
    "Moments",
    "Objective",
    "Omitted",
    "Pooled",
    "Prediction",
    "ProgramModule",
    "Ratio",
    "SavedTask",
    "Shown",
    "Source",
    "Step",
    "TrainingScalar",
    "TrainingScalars",
    "joined",
    "model_rngs",
    "traced_update_flops",
    "training_rngs",
]
