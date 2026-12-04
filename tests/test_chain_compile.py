"""The token rows saved positions read (`Tokens`), and nothing else: a saved read's plan states an external
step by its class's path and its module's bytes (dew.data.plan's `StepIdentity`), so the positions main saved
over these rows (test_step_phases' fixtures, saved_positions_support's) resume only while this module's
bytes stand. Its tests were cut on 2026-12-03; edit it and those positions are refused."""

import dataclasses

import grain.python as grain
import numpy as np


@dataclasses.dataclass(frozen=True)
class Tokens(grain.MapTransform):
    """Rows of `max_length` tokens (`TokenGeometry`), `length` of them real."""

    max_length: int = 16

    def map(self, row):
        return {**row, "tokens": np.full(self.max_length, row["id"], np.int32),
                "valid": np.arange(self.max_length) < row["length"]}
