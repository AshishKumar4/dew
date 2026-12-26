"""How a run's trainer laid out the state a checkpoint holds (`_Laid`), and the part of it a save stages and
writes (`_Laid.held`): the one selection of a state's fields a checkpoint holds, made once a save has checked
the state whole; and the envelope a run's persistent and local saves both take (`Envelope`)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from dew._records import JSON

if TYPE_CHECKING:
    from dew.data.dataset import DataPartition
    from dew.mesh import LogicalAxes
    from dew.state import TrainState
    from dew.training.stages import StageLocal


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
    """Placement and computation recorded by a trainer. Paired writes share their snapshot."""

    rung: JSON = None
    training: JSON = None
    boxed: Mapping[tuple[str, ...], LogicalAxes] | None = None
    held_apart: bool = False
    staging: StageLocal | None = None
    snapshot: _Snapshot | None = None
    frozen_ema: bool = False

    def held(self, state: TrainState, *, weights_only: bool) -> TrainState:
        """Cut the stage rows of retained fields, omitting the empty window and derived copies."""
        from dew.state import without_window

        return self.cut(state if weights_only else without_window(state), weights_only=weights_only)

    def cut(self, state: TrainState, *, weights_only: bool = False) -> TrainState:
        """`state`'s fields a checkpoint holds (`held_fields`), each stage's rows cut
        (`StageLocal.saved`), its window as it stands: `held`'s, and over a state's shapes the programs a
        save runs, compiled before it (`dew.training._written.saved_programs`)."""
        from dew.state import held_fields

        kept = held_fields(weights_only=weights_only)
        selected = dataclasses.replace(state, **{field.name: None for field in dataclasses.fields(state)
                                                 if field.name not in kept})
        return selected if self.staging is None else self.staging.saved(selected)


NOT_LAID = _Laid()
"""A state saved by a caller other than a run's trainer, laid out as nothing records."""


class Envelope(TypedDict):
    """The arguments both checkpoint tiers take from one step."""

    state: TrainState
    saved: bytes | None
    share: DataPartition | None
    control: dict | None
    artifact: JSON
    rollout: Mapping[str, object] | None
    _laid: _Laid
