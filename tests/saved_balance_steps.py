"""The steps the balanced reads a main saved the positions of run (`saved_balances`,
tests/fixtures/positions), and nothing else, as `saved_steps`' are: a mix holds each member by a digest of its
steps' files, so an edit here is a change of what those positions ran, and they must be saved again
(tools/positions_saved_by_main.py); an edit of the reads beside them is not."""

import dataclasses
from typing import ClassVar

import grain.python as pygrain
import numpy as np


@dataclasses.dataclass(frozen=True)
class Laid(pygrain.MapTransform):
    """Each window laid out by its own step (`dew.data.pipeline.LaysOutWindows`), as a grouped decision
    window's (`dew.decision.rows.PackedRows`): its documents under `segments`, and no field's segment ids."""

    lays_out_windows: ClassVar[bool] = True

    def map(self, element: dict) -> dict:
        first = int(element["length"])
        return {"index": element["index"], "text": np.ones(8, np.int32),
                "segments": np.asarray([1] * first + [2] * (8 - first), np.int32)}


def every(row: dict) -> bool:
    """Every row, of a step that may drop one, so each share reads its own stream."""
    return True
