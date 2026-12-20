"""Real-token work rides the batch and the step's existing metric read.

The prefetch worker counts host rows before placement. One scalar per row
then follows the batch's row sharding, so summing it in the step gives the
global count even on a multi-process mesh. No tokens move back to the host
and no new device_get waits in the step loop. The log's existing counters
sum these scalars along with losses across the reporting interval.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from dew.batch import CLOSES_WINDOW, EXAMPLES_CONSUMED, TOKENS, TRAINING_FLOPS, VALID_ROWS, Batch
from dew.data.dataset import rows_of, take_batch
from dew.nn.sharding import explicit_placement
from dew.objectives.base import Aux, Objective, Ratio
from dew.state import TokenCount

if TYPE_CHECKING:
    from dew.data.pipeline import DeviceStep



def prepare_counts[Loss, Effects](objective: Objective[Loss, Effects], batch: Batch, *, count_model: bool,
                                 counts: Sequence[Objective[Loss, Effects] | None] | None = None) -> Batch:
    """Count the source's host rows, preserving its checkpoint and model inputs. A run that draws its looped
    model's pass count per microbatch (`dew.training.phase_passes.SampledPasses`) states `counts`, its
    objective at each count from 1 to its cap (None at one its law never draws, whose work stands at 0): a
    row's work then stands at each, `[rows, cap]`, and each
    microbatch counts its own rows' at the count it runs (`step_counts`), each real row its own work's share
    of the batch's (rows of other lengths, a packed row's documents, other work)."""
    if not count_model and not objective.counts_tokens:
        return batch
    if any(name in batch for name in (TRAINING_FLOPS, TOKENS)):
        raise ValueError("the input batch contains reserved model-work telemetry columns")
    rows = rows_of(batch)
    counted = dict(batch)
    # A repeat that fills the batch (`VALID_ROWS`, `dew.data.dataset.FilledBatch`) is no work the run does
    # for its signal: it scores no target and counts no model work, a batch of repeats alone none.
    valid = batch.get(VALID_ROWS)
    real = np.ones(rows, bool) if valid is None else np.asarray(valid).reshape(rows) > 0
    if objective.counts_tokens:
        tokens = np.asarray(objective.scored_tokens(batch), np.uint64).reshape(rows)
        counted[TOKENS] = TokenCount.words(np.where(real, tokens, 0))
    if count_model:
        # Partition the assembled scalar over the batch's real rows. A shared conditioning row is counted
        # once, not once per example.
        held = batch if real.all() else take_batch(batch, np.flatnonzero(real))

        def spread(counted_at: Objective[Loss, Effects]) -> np.ndarray:
            training = counted_at.training_flops(None, held) if real.any() else 0.0
            if counts is None:
                # The step sums the batch whole: its real rows' even shares add to its work.
                shares = real.astype(np.float64)
            else:
                # A microbatch sums its own rows' work at its count: each real row's share is its own work's
                # part of the batch's, whose whole stays the batch's (a shared conditioning row's once).
                shares = np.zeros(rows)
                for row in np.flatnonzero(real):
                    shares[row] = counted_at.training_flops(None, take_batch(batch, slice(row, row + 1)))
            return (training * shares / max(shares.sum(), 1.0)).astype(np.float32)

        counted[TRAINING_FLOPS] = (spread(objective) if counts is None else np.stack(
            [np.zeros(rows, np.float32) if each is None else spread(each) for each in counts], axis=1))
    return counted


def uncounted(batch: Batch, counts: int | None = None) -> Batch:
    """`batch` with its work unknown: NaN where counted work would be, at each of a sampled pass count's
    `counts` where it states them (`prepare_counts`), so a step keeps its program and the global sum
    reports none (`step_counts`)."""
    rows = rows_of(batch)
    shape = (rows,) if counts is None else (rows, counts)
    return {**batch, TRAINING_FLOPS: np.full(shape, np.nan, np.float32)}


def step_counts(batch: Batch, part: Batch | None = None,
                passes: jax.Array | None = None) -> dict[str, jax.Array]:
    """Global device-side sums, returned with the step's other scalar metrics: the batch's work, or where its
    program runs a sampled pass count's `passes` (`prepare_counts`'s `counts`), its microbatch `part`'s
    rows' work at that count, which the step's whole sums over its microbatches (`whole_step`)."""
    work = {}
    if TRAINING_FLOPS in batch:
        worked = (batch[TRAINING_FLOPS] if passes is None or part is None
                  else jnp.take(part[TRAINING_FLOPS], passes - 1, axis=1))
        work[TRAINING_FLOPS] = jnp.sum(worked, dtype=jnp.float32)
    if TOKENS in batch:
        work[TOKENS] = TokenCount.sum(batch[TOKENS])
    return work


def batch_tokens(batch: Batch) -> jax.Array:
    """The real tokens of `batch`'s rows (`TOKENS`), as two uint32 words; none where it carries no count."""
    return TokenCount.sum(batch[TOKENS]) if TOKENS in batch else jnp.zeros((2,), jnp.uint32)


def batch_consumed(batch: Batch) -> jax.Array:
    """The source examples `batch`'s rows consume (`EXAMPLES_CONSUMED`), summed over the whole batch
    wherever its rows lie, int32; none where it carries no count."""
    if EXAMPLES_CONSUMED not in batch:
        return jnp.zeros((), jnp.int32)
    return jnp.sum(jnp.asarray(batch[EXAMPLES_CONSUMED], jnp.int32), dtype=jnp.int32)


def model_batch(batch: Batch) -> Batch:
    """The objective sees only its own inputs, not the trainer's accounting columns."""
    return {name: value for name, value in batch.items()
            if name not in (TRAINING_FLOPS, TOKENS, EXAMPLES_CONSUMED, CLOSES_WINDOW)}


BATCH_ADMITTED = "__dew_batch_admitted__"
"""Internal pooled-metric key carrying post-`DeviceStep` objective admission across microbatches and stripped
by `Trainer.fit` before logging (row 18751)."""


def with_admitted[E](aux: Aux[E], admitted: jax.Array | None) -> Aux[E]:
    """Attach a post-`DeviceStep` admission verdict (`Objective.admit_device`) to `aux.pooled` so split
    microbatches pool every microbatch's verdict (`whole_step`) and `Trainer.fit` refuses rejected batches."""
    if admitted is None:
        return aux
    return dataclasses.replace(aux, pooled={
        **aux.pooled,
        BATCH_ADMITTED: Ratio(admitted.astype(jnp.float32), jnp.ones((), jnp.float32)),
    })


def model_inputs(device: Sequence[DeviceStep], batch: Batch) -> Batch:
    """The objective's inputs of `batch`: the batch after the `device` steps its phase runs
    (`dew.training.phase_passes.PhasePasses.device`), traced into the compiled step, without the trainer's
    accounting columns (`model_batch`)."""
    for step in device:
        batch = step(batch)
    return model_batch(batch)


def model_shapes(device: Sequence[DeviceStep], batch: Batch) -> Batch:
    """`model_inputs`' output, traced only where `device` steps change it, each leaf of an Explicit axis
    typed as the step reads it (which `jax.eval_shape` drops on a mesh whose other axes are Auto)."""
    if not device:
        return model_batch(batch)
    traced, shapes = jax.make_jaxpr(lambda batch: model_inputs(device, batch), return_shape=True)(batch)
    return jax.tree.map(lambda aval: jax.ShapeDtypeStruct(
        aval.shape, aval.dtype, sharding=explicit_placement(aval), weak_type=aval.weak_type),
        jax.tree.unflatten(jax.tree.structure(shapes), traced.out_avals))
