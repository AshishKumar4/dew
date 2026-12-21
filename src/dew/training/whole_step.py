"""A step read in several microbatches as one: its loss as an unsplit step logs it, and its metrics pooled
over its microbatches (`whole_step`), the one program a split step runs on its microbatches' outputs
(`whole_step_program`)."""
from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew.batch import TOKENS, TRAINING_FLOPS
from dew.nn.kernels.options import OuterProgram, owned_program
from dew.objectives.base import RECORD, Objective, Pooled
from dew.training.interval import latest


def whole_step_program[L, E](objective: Objective[L, E], parted_work: bool = False) -> OuterProgram:
    """`whole_step` over `objective`'s statistics (`Objective.reduce_loss`), the one program a split step
    runs on its microbatches' outputs, compiled through Dew's compile point, which a run compiled ahead
    compiles with its step (`dew.training.ahead`); `parted_work` where each microbatch counts its own
    work (a sampled pass count's, `step_counts`)."""
    return owned_program(functools.partial(whole_step, reduce=objective.reduce_loss,
                                           shown=frozenset(objective.shown), parted_work=parted_work))


def whole_step[L](outputs, reduce: Callable[[L], tuple[jax.Array, jax.Array]],
                  shown: frozenset[str] = frozenset(), parted_work: bool = False):
    """A step's outputs from those of the microbatches it was read in: its loss as an unsplit step logs it,
    whatever the split (docs/design/training.md, the logged loss): where a microbatch of it commits, the
    latest such commit's update's, pooled over its window; elsewhere its own batch's, its microbatches'
    own statistics pooled (`Committed.own`) and reduced by `reduce` (`Objective.reduce_loss`); its
    metrics pooled by their own statistics (`_pooled`), a metric the objective shows (`shown`, which a
    run selects by) refused where it states none; finite and accepted where every microbatch was; and the
    commits' counts,
    tokens and norms summed, its inspection the latest part's that committed (`interval.latest`), as a
    run's interval keeps the latest sampled commit: a step of two commits (a window a rejection left part
    filled, then the closing part of a run's last batch) reports its second's summaries, never the two
    added. A pure function, which a step compiles as a program of its own (`dew.training.compiler`) or
    traces within its own (`dew.training.ahead`). Where each microbatch counted its own work
    (`parted_work`, a sampled pass count's), the step's is their sum."""
    losses, metrics, finite, accepted, committed = zip(*outputs, strict=True)
    report = {name: (sum(part[name] for part in metrics) if parted_work and name == TRAINING_FLOPS
                     else _pooled(name, [part[name] for part in metrics])) for name in metrics[-1]}
    if len(metrics) > 1:
        # A metric that states no pooling is one microbatch's, named so (`Aux.metrics`); a shown one, which
        # a run selects its best and its plateau by under its name, is refused.
        unpooled = sorted(name for name in shown & set(report) if not isinstance(report[name], Pooled))
        if unpooled:
            raise ValueError(f"the objective shows {', '.join(unpooled)}, which state no pooling over the "
                             "microbatches a step is read in; state each as a Ratio or Moments "
                             "(`Aux.metrics`), or read the step whole (split=1)")
        report = {(name if name.startswith(RECORD) or name in (TRAINING_FLOPS, TOKENS)
                   or isinstance(value, Pooled) else f"{name}/last_microbatch"): value
                  for name, value in report.items()}
    loss = losses[-1]
    if committed[-1].own is not None:
        owns = [part.own for part in committed]
        # Pooled as a window pools them (`Transaction.prepare_attempt`): a loss stated as one scalar as the
        # mean of its equal microbatches', statistics by their sums.
        scalar = all(isinstance(part, jax.Array) and part.ndim == 0 for part in owns)
        own = reduce(jax.tree.map(lambda *values: sum(values), *owns))[0]
        own = own / len(owns) if scalar else own
        # The latest part that commits logs its update's loss, its window pooled, whichever part it is: a
        # window a rejection left part filled commits at an earlier part, and the later ones open the next.
        loss = own.astype(loss.dtype)
        for part, update in zip(committed, losses, strict=True):
            loss = jnp.where(part.count > 0, update, loss)
    summed = jax.tree.map(lambda *values: sum(values),
                          *(dataclasses.replace(part, inspected=None, own=None, finite=None,
                                                unfinite_layer=None, unfinite_state=None, admitted=None)
                            for part in committed))
    walked = [part.unfinite_layer for part in committed if part.unfinite_layer is not None]
    admitted_parts = [part.admitted for part in committed if part.admitted is not None]
    # The state the step leaves is its last part's, whose committed state's report it keeps, a leaf's
    # index no sum over parts (row 8269).
    summed = dataclasses.replace(
        summed,
        unfinite_layer=functools.reduce(jnp.maximum, walked) if walked else None,
        unfinite_state=committed[-1].unfinite_state,
        admitted=jnp.all(jnp.stack(admitted_parts)) if admitted_parts else None,
    )
    sample = None
    for part in committed:
        if part.inspected is not None:
            sample = (part.count, part.inspected) if sample is None else latest(
                (part.count, part.inspected), sample)
    # A pooled statistic leaves the step as its value, the number a caller reads (`Aux.metrics`).
    report = {name: value.mean()[0] if isinstance(value, Pooled) else value for name, value in report.items()}
    return (loss, report, jnp.all(jnp.stack(finite)), jnp.all(jnp.stack(accepted)),
            dataclasses.replace(summed, inspected=None if sample is None else sample[1]))


def _pooled(name: str, values: list):
    """A step's metric `name` from its microbatches' `values`: a recording step's evaluations every
    microbatch's in the order they ran (`RECORD`); a `Pooled` statistic by its own pooling
    (`Pooled.pooled`); any other its last microbatch's (`Aux.metrics`), the model FLOPs and tokens among
    them, which every microbatch counts of the whole batch it is read from (`step_counts`)."""
    if name.startswith(RECORD):
        return jnp.concatenate(values)
    if isinstance(values[-1], Pooled):
        return Pooled.pooled(values)
    return values[-1]

