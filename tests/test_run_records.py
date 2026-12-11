"""A run config's record reads back as the config that wrote it.

`to_dict` writes every recorded field, `from_dict` builds the same value
back, a field the record lacks takes its declared default, and a field the
class does not declare is refused.
"""

import dataclasses
import functools
import json

from dew import registry
from dew.config import ObjectiveConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.config.lm import LMRunConfig
from dew.objectives.lm.objective import LMObjective
from dew.quantization import Quantization


def written(config) -> dict:
    """The record `save` writes, as the JSON file holds it."""
    return json.loads(json.dumps(config.to_dict()))


def test_a_record_keeps_what_it_states_and_defaults_what_it_lacks(tmp_path):
    run = DiffusionRunConfig()
    quantized = dataclasses.replace(run, trainer=dataclasses.replace(
        run.trainer, quantization=Quantization(dtype="fp8", patterns=(".*mlp.*",), weight_only=True)))
    assert DiffusionRunConfig.from_dict(written(quantized)) == quantized
    stated = LMRunConfig(
        objective=ObjectiveConfig(functools.partial(LMObjective, ema_decay=0.99)))
    assert LMRunConfig.from_dict({"objective": {"name": "lm", "fields": {"ema_decay": 0.99}}}) == stated
    assert LMRunConfig.from_dict({}).objective == ObjectiveConfig(functools.partial(
        registry.objectives["lm"]))

    # A field a decoder lost since is a saved run's to read without; a live record keeps it, for its model to
    # take or refuse (row 16200: a decoder's retired attention pin was dropped from a live record unsaid).
    record = LMRunConfig().record()
    record["fields"]["model"]["fields"]["attention_impl"] = "reference"
    assert written(LMRunConfig.read(record))["model"]["fields"]["attention_impl"] == "reference"
    (tmp_path / "run.json").write_text(json.dumps(record))
    assert "attention_impl" not in written(LMRunConfig.load(str(tmp_path / "run.json")))["model"]["fields"]
