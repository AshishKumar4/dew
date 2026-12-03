"""A run config's record reads back as the config that wrote it.

`to_dict` writes every recorded field, `from_dict` builds the same value
back, a field the record lacks takes its declared default, and a field the
class does not declare is refused.
"""

import dataclasses
import functools
import json
from pathlib import Path

from dew import registry
from dew.config import ObjectiveConfig
from dew.config.diffusion import DiffusionRunConfig
from dew.config.lm import LMRunConfig
from dew.objectives.lm.objective import LMObjective
from dew.quantization import Quantization

ROOT = Path(__file__).resolve().parents[1]


def written(config) -> dict:
    """The record `save` writes, as the JSON file holds it."""
    return json.loads(json.dumps(config.to_dict()))


def test_a_record_keeps_what_it_states_and_defaults_what_it_lacks():
    run = DiffusionRunConfig()
    quantized = dataclasses.replace(run, trainer=dataclasses.replace(
        run.trainer, quantization=Quantization(dtype="fp8", patterns=(".*mlp.*",), weight_only=True)))
    assert DiffusionRunConfig.from_dict(written(quantized)) == quantized
    stated = LMRunConfig(
        objective=ObjectiveConfig(functools.partial(LMObjective, ema_decay=0.99)))
    assert LMRunConfig.from_dict({"objective": {"name": "lm", "fields": {"ema_decay": 0.99}}}) == stated
    assert LMRunConfig.from_dict({}).objective == ObjectiveConfig(functools.partial(
        registry.objectives["lm"]))


PUBLISHED = ROOT / "tests" / "fixtures" / "runs" / "hybrid-dit-176m" / "run.json"


def changed(written, held, at: str = "") -> list[str]:
    """Where `written` does not keep what `held` states: a key it lacks, a
    list of another length, or another value. What `held` does not state is
    no change."""
    if isinstance(held, dict) and isinstance(written, dict):
        return [place for key, value in held.items() for place in
                (changed(written[key], value, f"{at}/{key}") if key in written else [f"{at}/{key}"])]
    if isinstance(held, list) and isinstance(written, list) and len(written) == len(held):
        return [place for index, pair in enumerate(zip(written, held, strict=True))
                for place in changed(*pair, f"{at}/{index}")]
    return [] if written == held else [at]


WRAPPERS = [("diffusion_gemma", "text"), ("dew.nn.multimodal:MultimodalTransformer", "language_model")]
"""Models that wrap a decoder in a field they declare, by alias and by import path."""


PINS = {"scan_layers": (True, "layer_scan", "scanned"),
        "attention_impl": ("reference", "attention", "reference")}
"""Each field an earlier decoder pinned its execution by (rows 4074, 11938): its pinning value, the kernel
choice it reads as now and the kernel it names there."""


LAYOUT = ROOT / "tests" / "fixtures" / "runs" / "hybrid-dit-176m" / "layout.json"


