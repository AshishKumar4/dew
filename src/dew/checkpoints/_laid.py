"""How a run's trainer laid out the state a checkpoint holds (`_Laid`), and the part of it a save stages and
writes (`_Laid.held`): the one selection of a state's fields a checkpoint holds, made once a save has checked
the state whole; and the envelope a run's persistent and local saves both take (`Envelope`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from dew._records import JSON

if TYPE_CHECKING:
    from dew.data.dataset import DataPartition
    from dew.mesh import LogicalAxes
    from dew.state import TrainState
    from dew.training.stages import StageLocal


@dataclasses.dataclass(frozen=True)
class _Laid:
    """How a run's trainer laid out the state a checkpoint holds, which a resume of it reads back and no
    other caller of `Checkpoints.save` states (`dew.training.Trainer`'s alone, row 11935): the rung its
    plan trained on, what its objective's loss computes (`training`), the axes its model boxed on its own
    parameters, and whether the state holds a pipeline's rows each on its own stage's devices
    (`dew.training.stages.StageLocal.saved`), which each tier writes by the processes holding them
    (`submesh.HeldApart`), staged so by `staging` (`held`)."""

    rung: JSON = None
    training: JSON = None
    boxed: Mapping[tuple[str, ...], LogicalAxes] | None = None
    held_apart: bool = False
    staging: StageLocal | None = None

    def held(self, state: TrainState, *, weights_only: bool) -> TrainState:
        """`state`'s fields its checkpoint holds (`dew.state.held_fields`; a resumable one's window left out
        where it holds no microbatch, `without_empty_window`), every other one None, staged by `staging`
        where given: a save's, once it has checked `state` whole, so it copies no field it does not write
        (row 12132: narrow copies, an empty window's gradient sum, a weights-only save's optimizer state)."""
        from dew.state import held_fields, without_empty_window

        kept = held_fields(weights_only=weights_only)
        whole = state if weights_only else without_empty_window(state)
        selected = dataclasses.replace(whole, **{field.name: None for field in dataclasses.fields(whole)
                                                 if field.name not in kept})
        return selected if self.staging is None else self.staging.saved(selected)


NOT_LAID = _Laid()
"""A state saved by a caller other than a run's trainer, laid out as nothing records."""


class Envelope(TypedDict):
    """What a checkpoint of a run's state holds on every tier, as `Checkpoints.save` and `save_local` each
    take it, their own metadata beside it: the state as saved, its data position (`saved`), the partition
    it was read by, the stop control, the artifact, the rollout's tree and how the trainer laid it out
    (`_laid`; `dew.training.Trainer`'s one envelope, row 4126)."""

    state: TrainState
    saved: bytes | None
    share: DataPartition | None
    control: dict | None
    artifact: JSON
    rollout: Mapping[str, object] | None
    _laid: _Laid
