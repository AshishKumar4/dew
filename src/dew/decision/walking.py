"""A looped decision model's scoring walked from the host between its loop's pieces (`walked`): the layers
before the block and its first pass, each later pass, the head's read, three programs a pass shape whatever
the reading (one pass, every pass, a confidence exit stopping rows between passes), so a cold start compiles
those and no switch over the batch's buckets holds a copy of the block (`dew.nn.backbones.looping.LoopPiece`).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew.decision.inputs import DecisionInputs
from dew.decision.model import DecisionModel
from dew.decision.questions import KINDS
from dew.nn.backbones.looping import residual_reads
from dew.nn.inputs import ModelInputs, RowPlan, mesh_of
from dew.nn.kernels.options import compiling_together, program
from dew.nn.protocols import Looped

if TYPE_CHECKING:
    from dew.batch import Variables
    from dew.decision.task import ConfidenceExit, Decide


def walked(decide: Decide, variables: Variables, inputs: DecisionInputs, media: ModelInputs | None,
           confidence_exit: ConfidenceExit | None, repeats: jax.Array | None
           ) -> tuple[jax.Array, jax.Array | None, jax.Array | None]:
    """`Decide._forward` over a looped backbone (`walks_in_pieces`), its passes driven here between three
    programs, each compiled once a pass shape and shared by every reading (`DecisionModel.scoring_opened`,
    `scoring_later`, `scoring_answered`): the walk opened, its later passes, the head's read. Under
    `confidence_exit`, after pass `after` the head reads each row and the windows holding a row not yet sure
    (`_unsure_first`, the windows `repeats` marks sure) run on alone, taken into the fewest of the task's
    windows of this length that hold them (`_taken`), their unsure questions answered at the last pass, the
    sure ones where they stopped (`_merged`); then each question's 1-based pass and the windows each later
    pass ran, else None of either; a pass of rows holding media runs on every window, its media's rows apart
    from its windows'. Within a block compiling at once (`compiled_together`) each program is lowered once
    over the pass's shapes, its values unread."""
    model, backbone = decide.model, decide.model.backbone
    assert isinstance(backbone, Looped) and backbone.loop is not None, "a looped backbone's walk"
    steps = backbone.loop.steps
    after = steps if confidence_exit is None else min(confidence_exit.after, steps)
    opened = program(type(model).scoring_opened, static_argnums=(0,))
    later = program(type(model).scoring_later, static_argnums=(0,))
    answered = program(type(model).scoring_answered, static_argnums=(0,))

    def ran(held, inputs, start: int, end: int):
        for step in range(start, end):
            held = later(model, variables, held, inputs, jnp.int32(step), media=media)
        return held, answered(model, variables, held, inputs, media=media)
    held, logits = ran(opened(model, variables, inputs, media=media), inputs, 1, after)
    if confidence_exit is None or compiling_together():
        return logits, None, None
    # The questions' temperatures as a response divides their logits by (`Calibration`).
    table = decide.calibration.temperatures.table([kind.kind for kind in KINDS], inputs.options.shape[-1])
    sure, order, going = program(_unsure_first)(logits, inputs, table, repeats,
                                                confidence_exit.rest_bound)
    widths = [inputs.tokens.shape[0]] * (after - 1)
    if after < steps and media is not None and int(going):
        every = jnp.arange(inputs.tokens.shape[0], dtype=jnp.int32)
        logits = program(_merged)(logits, ran(held, inputs, after, steps)[1], sure, every)
        widths += [inputs.tokens.shape[0]] * (steps - after)
    elif after < steps and (count := int(going)):
        # The windows running on, placed as a pass of that many is, so its programs are that pass's.
        plan = RowPlan.over(mesh_of(variables), decide._windows_holding(inputs.tokens.shape[1], count))
        part, offsets = order[:plan.global_rows], residual_reads(backbone.loop) is not None
        taken = _by_rows(program(_taken, static_argnames="reads_offsets")((held, inputs), part,
                                                                          reads_offsets=offsets),
                         *_placing(plan), reads_offsets=offsets)
        logits = program(_merged)(logits, ran(*taken, after, steps)[1], sure, part)
        widths += [plan.global_rows] * (steps - after)
    passes = jnp.where(sure, after, steps).astype(jnp.int32)
    return logits, passes, jnp.asarray(widths + [0] * (steps - 1 - len(widths)), jnp.int32)


def walks_in_pieces(model: DecisionModel) -> bool:
    """Whether `model` scores by its looped backbone's pieces (`walked`): a backbone looping one block fixed,
    every pass run, of two passes or more (`looping.LoopPiece`)."""
    backbone = model.backbone
    loop = backbone.loop if isinstance(backbone, Looped) else None
    if loop is None or loop.steps < 2:
        return False
    sampled = residual_reads(loop) is not None and loop.sampler != "fixed"
    return not (loop.blocks is not None or loop.exit_threshold is not None or loop.shared_cache
                or loop.exit_gate or sampled)


def _unsure_first(logits: jax.Array, inputs: DecisionInputs, temperatures: jax.Array,
                  repeats: jax.Array | None, bound: jax.typing.ArrayLike
                  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A confidence exit's read of the head's `logits` after its pass (`walked`): whether each
    question's row is sure `[B, Q]` (`sure_rows`, a row's every token alike; a window `repeats` marks `[B]`,
    repeating another to fill the pass, sure as its rows are), the windows in the order they run on, those
    holding a real row not yet sure first, and how many those are."""
    from dew.decision.task import sure_rows

    rows = sure_rows(logits, inputs, temperatures, bound)
    rows = rows if repeats is None else rows | repeats[:, None]
    owned = inputs.question_segments[:, :, None] == inputs.segments[:, None, :]
    sure = jnp.all(~owned | rows[:, None, :], axis=-1)
    going = jnp.any(~rows & (inputs.segments > 0), axis=-1)
    return sure, jnp.argsort(~going, stable=True).astype(jnp.int32), jnp.sum(going)


def _by_rows(tree, first, second, *, reads_offsets: bool):
    """A scoring walk and its inputs `tree` (`walked`), `first` applied to every array whose rows lead
    it (the inputs', the walk's states and publications, the context's) and `second` to a residual-read
    loop's offsets, whose sub-blocks lead them (`looping.PassCarry`'s `bank` and `first`)."""
    held, inputs = tree
    loop = held.loop

    def mapped(function, value):
        return jax.tree.map(lambda leaf: function(leaf) if isinstance(leaf, jax.Array) and leaf.ndim
                            else leaf, value)
    offsets = functools.partial(mapped, second if reads_offsets else first)
    walked = loop._replace(x=mapped(first, loop.x), injected=mapped(first, loop.injected),
                           store=mapped(first, loop.store), left=mapped(first, loop.left),
                           bank=offsets(loop.bank), first=offsets(loop.first))
    return (held._replace(loop=walked, conditioning=mapped(first, held.conditioning),
                          spanned=mapped(first, held.spanned)), mapped(first, inputs))


def _taken(tree, rows: jax.Array, *, reads_offsets: bool):
    """The windows `rows` of a scoring walk and its inputs `tree` (`_by_rows`)."""
    return _by_rows(tree, lambda leaf: leaf[rows], lambda leaf: leaf[:, rows], reads_offsets=reads_offsets)


def _placing(plan: RowPlan):
    """How a pass of `plan`'s windows places a row-led array and a residual read's offsets (`_by_rows`):
    split by row over the mesh's request axes (`RowPlan.sharding`), as it is, without a mesh."""
    sharding = plan.sharding
    if sharding is None:
        return (lambda leaf: leaf), (lambda leaf: leaf)
    after = jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec(None, *sharding.spec))
    return (lambda leaf: jax.device_put(leaf, sharding)), (lambda leaf: jax.device_put(leaf, after))


def _merged(logits: jax.Array, gone: jax.Array, sure: jax.Array, rows: jax.Array) -> jax.Array:
    """The pass's option logits, each unsure question of the windows `rows` that ran on answered at the last
    pass (`gone`, theirs in order), every other where it stopped (`walked`)."""
    stopped = logits[rows]
    return logits.at[rows].set(jnp.where(sure[rows][..., None], stopped, gone))
