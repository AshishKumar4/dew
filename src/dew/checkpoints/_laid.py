"""What a run's trainer records beside the state a checkpoint holds (`_Laid`), and the part of the state a
save stages and writes (`stored_fields`): the one selection of a state's fields a checkpoint holds, in the
form it is stored in, made once a save has checked the state whole; and the envelope a run's persistent and
local saves both take (`Envelope`). The form a state is held in is its own (`TrainState.form`), which a save
outside a trainer reads as a trainer's does (row 20766)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from dew._records import JSON
from dew.distributed.held_rows import NO_TABLES, HeldRows

if TYPE_CHECKING:
    from dew.data.dataset import DataPartition
    from dew.mesh import LogicalAxes
    from dew.state import TrainState


@dataclasses.dataclass(frozen=True)
class _Snapshot:
    """Checked state and gathered cursor for one write, reusable across both tiers."""

    tree: dict

    @functools.cached_property
    def encoded(self):
        from dew.checkpoints._state_trees import _with_ema_deltas

        return _with_ema_deltas(self.tree)


@dataclasses.dataclass(frozen=True)
class _Laid:
    """What a run's trainer records beside the state it saves: the rung it trained on, its training record,
    the axes its model boxes and whether its EMA is a reference. Paired writes share their snapshot."""

    rung: JSON = None
    training: JSON = None
    boxed: Mapping[tuple[str, ...], LogicalAxes] | None = None
    snapshot: _Snapshot | None = None
    frozen_ema: bool = False


def stored_fields(state: TrainState, *, weights_only: bool) -> TrainState:
    """Cut the stage rows of retained fields, omitting the empty window and derived copies."""
    from dew.state import without_window

    return stored_form(state if weights_only else without_window(state), weights_only=weights_only)


def stored_form(state: TrainState, *, weights_only: bool = False) -> TrainState:
    """`state`'s fields a checkpoint holds (`held_fields`), in the form a checkpoint stores: each stacked
    run's rows cut onto its layers where its form stacks one (`HeldForm.saved`), its window as it stands:
    `stored_fields`', and over a state's shapes the programs a save runs, compiled before it
    (`dew.training._written.saved_programs`)."""
    from dew.state import held_fields

    kept = held_fields(weights_only=weights_only)
    selected = dataclasses.replace(state, **{field.name: None for field in dataclasses.fields(state)
                                             if field.name not in kept})
    return selected if state.form is None else state.form.saved(selected)


def laid_out(state: TrainState) -> tuple[HeldRows, bool]:
    """The host tables `state` holds padded past their own rows (`HeldForm.tables`), which its checkpoint
    writes as held and records the own rows of, and whether it holds rows each on its own stage's devices,
    on part of a pool (`HeldForm.apart`); none and no for a state held as it is stored."""
    return (NO_TABLES, False) if state.form is None else (state.form.tables, state.form.apart)


NOT_LAID = _Laid()
"""A state saved by a caller other than a run's trainer, which records nothing beside it."""


class Envelope(TypedDict):
    """The arguments both checkpoint tiers take from one step."""

    state: TrainState
    saved: bytes | None
    share: DataPartition | None
    control: dict | None
    artifact: JSON
    rollout: Mapping[str, object] | None
    _laid: _Laid
