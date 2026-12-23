"""The steps the positions a main saved run (`saved_positions_support`, tests/fixtures/positions), and nothing
else: a plan keeps a step outside Dew that declares no identity, and a mix each member, by a digest of its
code's files (`dew.data.plan.StepIdentity.modules`), so an edit here is a change of what those positions ran,
and they must be saved again (tools/positions_saved_by_main.py); an edit beside the chains is not."""

import dataclasses
from collections.abc import Mapping

import grain.python as grain
import numpy as np


@dataclasses.dataclass(frozen=True)
class Tokens(grain.MapTransform):
    """Rows of `max_length` tokens (`TokenGeometry`), `length` of them real."""

    max_length: int = 16

    def map(self, row):
        return {**row, "tokens": np.full(self.max_length, row["id"], np.int32),
                "valid": np.arange(self.max_length) < row["length"]}


@dataclasses.dataclass(frozen=True)
class Conditioned:
    """A record step whose rows depend on a condition encoder, as a diffusion run's caption step's do
    (`dew.inputs.InputSpec.dependencies`): its identity names the encoder's class by the path the saving Dew
    imports it from. Each row as it is."""

    def dependencies(self) -> Mapping[str, object]:
        from dew.inputs import CLIPText
        from dew.registry import import_path

        return {"encoder": {"class": import_path(CLIPText), "fields": {"checkpoint": "saved"}}}

    def __call__(self, row):
        return row
