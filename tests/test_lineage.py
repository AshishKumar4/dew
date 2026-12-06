"""A release of an unregistered model_type read through a registered family whose reading of it was
verified against the release's own code (`dew._lineage`, tools/lineage_reference.py), and refused where
nothing verified it, its structure alone never enough."""

import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest

from dew import _lineage
from dew.interop import Pretrained
from dew.interop.hf_decoders import section_types, structural_candidates

FIXTURES = Path(__file__).parent / "fixtures" / "hf"
SOURCE = FIXTURES / "qwen35-native-tiny"


def renamed(tmp_path: Path, **text_fields) -> Path:
    """The Qwen 3.5 fixture released under a type no family registers, `qwen9_test`, its text config
    `qwen9_test_text` with `text_fields` over its own and its vision config `qwen9_test_vision` (as
    Qwen4-MoE states `qwen4_moe_vision` where Qwen4-Exp states `qwen4_exp_vision`)."""
    directory = Path(shutil.copytree(SOURCE, tmp_path / "release"))
    config = json.loads((directory / "config.json").read_text())
    config["model_type"] = "qwen9_test"
    config["text_config"] = {**config["text_config"], "model_type": "qwen9_test_text", **text_fields}
    config["vision_config"] = {**config["vision_config"], "model_type": "qwen9_test_vision"}
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def verified(tmp_path: Path, monkeypatch, release: Path) -> None:
    """A lineage file holding `release`'s structure as Qwen 3.5's code under a new name, the process's."""
    config = json.loads((release / "config.json").read_text())
    entry = {"model_type": "qwen9_test", "text_model_type": "qwen9_test_text", "candidate": "qwen3_5",
             "candidate_text": "qwen3_5_text", "transformers": "a commit", "evidence": "a digest",
             "structure": _lineage.structure(config),
             "text_structure": _lineage.structure(config["text_config"]),
             "sections": section_types(config, "qwen3_5")}
    path = tmp_path / "lineage.json"
    path.write_text(json.dumps({"releases": [entry]}))
    monkeypatch.setenv(_lineage.FILE, str(path))


def test_a_release_whose_lineage_nothing_verified_is_refused_with_its_candidate_named(tmp_path):
    """A release of an unregistered type whose fields and weight names Qwen 3.5's wrapper reads whole is
    not loaded on that match, which says nothing of its code: it is refused, its candidate the family a
    lineage verification would test (`structural_candidates`)."""
    release = renamed(tmp_path)
    config = json.loads((release / "config.json").read_text())
    assert ("qwen3_5", "qwen3_5_text", ()) in structural_candidates(config)
    with pytest.raises(ValueError):
        Pretrained.load(release, dtype="float32")


def test_a_release_of_a_verified_lineage_loads_as_its_family_and_saves_as_published(tmp_path, monkeypatch):
    """A release whose structure a lineage file verified as Qwen 3.5's code under a new type loads through
    Qwen 3.5's family: the model and every variable the fixture's own, its record tier 2 through that
    family, and a save writes its config as published, under its own type; the same type with another
    structure (an activation its code may not compute) is refused."""
    release = renamed(tmp_path)
    verified(tmp_path, monkeypatch, release)
    loaded, own = (Pretrained.load(directory, dtype="float32") for directory in (release, SOURCE))
    assert loaded.model == own.model
    jax.tree.map(np.testing.assert_array_equal, loaded.variables, own.variables)
    assert (loaded.lineage["tier"], loaded.lineage["lineage"]) == (2, "qwen3_5")
    loaded.save(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    types = (saved["model_type"], saved["text_config"]["model_type"], saved["vision_config"]["model_type"])
    assert types == ("qwen9_test", "qwen9_test_text", "qwen9_test_vision")
    other = renamed(tmp_path / "other", hidden_act="gelu")
    with pytest.raises(ValueError):
        Pretrained.load(other, dtype="float32")
