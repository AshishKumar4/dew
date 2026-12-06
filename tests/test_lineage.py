"""A release of an unregistered model_type read through a registered family whose reading of it was
verified against the release's own code (`dew._lineage`, tools/lineage_reference.py), and refused where
nothing verified it, its structure alone never enough."""

import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from dew import _lineage
from dew.interop import Pretrained
from dew.interop.hf_decoders import section_types, structural_candidates

FIXTURES = Path(__file__).parent / "fixtures" / "hf"
SOURCE = FIXTURES / "qwen35-native-tiny"


class BackwardHalved(torch.autograd.Function):
    """The identity forward whose backward halves what it is handed."""

    @staticmethod
    def forward(ctx, logits):
        return logits.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient * 0.5


class HalvedConfig(LlamaConfig):
    """Llama's config under a type of its own, registered at runtime by a test."""

    model_type = "tier2-backward-halved"


class HalvedLlama(LlamaForCausalLM):
    """Llama whose logits are Llama's and whose gradients are half of Llama's (`BackwardHalved`): a release
    whose forward a family computes and whose backward it does not."""

    config_class = HalvedConfig

    def forward(self, *arguments, **keywords):
        output = super().forward(*arguments, **keywords)
        output.logits = BackwardHalved.apply(output.logits)
        return output


def renamed(tmp_path: Path, wrapper_fields: dict | None = None, **text_fields) -> Path:
    """The Qwen 3.5 fixture released under a type no family registers, `qwen9_test`, with `wrapper_fields`
    over its own, its text config `qwen9_test_text` with `text_fields` over its own and its vision config
    `qwen9_test_vision` (as Qwen4-MoE states `qwen4_moe_vision` where Qwen4-Exp states
    `qwen4_exp_vision`)."""
    directory = Path(shutil.copytree(SOURCE, tmp_path / "release"))
    config = json.loads((directory / "config.json").read_text())
    config.update(wrapper_fields or {})
    config["model_type"] = "qwen9_test"
    config["text_config"] = {**config["text_config"], "model_type": "qwen9_test_text", **text_fields}
    config["vision_config"] = {**config["vision_config"], "model_type": "qwen9_test_vision"}
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def verified(tmp_path: Path, monkeypatch, release: Path, code: dict[str, Path] | None = None) -> None:
    """A lineage file holding `release` as Qwen 3.5's code under a new name, the process's, its own code's
    modules `code` where it runs code of its own (`Lineage.code`)."""
    config = json.loads((release / "config.json").read_text())
    entry = {"model_type": "qwen9_test", "text_model_type": "qwen9_test_text", "candidate": "qwen3_5",
             "candidate_text": "qwen3_5_text", "transformers": "a commit", "evidence": "a digest",
             "structure": _lineage.structure(config),
             "text_structure": _lineage.structure(config["text_config"]),
             "configs": [_lineage.exact(config), _lineage.exact(config["text_config"])],
             "sections": section_types(config, "qwen3_5"),
             "code": [] if code is None else [_lineage.code_digest(code)]}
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
    """A release a lineage file verified as Qwen 3.5's code under a new type loads through Qwen 3.5's
    family, whole and its language model alone: the model and every variable the fixture's own, its record
    tier 2 through that family, and a save writes its config as published, under its own type, which loads
    again. The same type stating anything else is refused, nothing verified of it: another activation,
    another number its structure reads by type alone, or a repository's own code (`auto_map`)."""
    release = renamed(tmp_path)
    verified(tmp_path, monkeypatch, release)
    loaded, own = (Pretrained.load(directory, dtype="float32") for directory in (release, SOURCE))
    assert loaded.model == own.model
    jax.tree.map(np.testing.assert_array_equal, loaded.variables, own.variables)
    assert (loaded.lineage["tier"], loaded.lineage["lineage"]) == (2, "qwen3_5")
    text, own_text = (Pretrained.load(directory, dtype="float32", text_only=True)
                      for directory in (release, SOURCE))
    assert text.model == own_text.model
    loaded.save(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    types = (saved["model_type"], saved["text_config"]["model_type"], saved["vision_config"]["model_type"])
    assert types == ("qwen9_test", "qwen9_test_text", "qwen9_test_vision")
    assert Pretrained.load(tmp_path / "saved", dtype="float32").model == own.model
    code = {"auto_map": {"AutoConfig": "configuration_qwen9.Qwen9Config"}}
    for name, wrapper_fields, text_fields in (("activation", {}, {"hidden_act": "gelu"}),
                                              ("setting", {}, {"rms_norm_eps": 0.125}), ("code", code, {})):
        with pytest.raises(ValueError):
            Pretrained.load(renamed(tmp_path / name, wrapper_fields, **text_fields), dtype="float32")


def test_a_verified_release_running_its_own_code_loads_on_that_code_alone(tmp_path, monkeypatch):
    """A release a lineage file verified with code of its own (`auto_map`, `Lineage.code`) loads through its
    family on that code; the release at a revision changing its code alone, its config and weights as they
    were, is refused, nothing verified of the code it runs (train 1656's review)."""
    release = renamed(tmp_path, {"auto_map": {"AutoConfig": "configuration_qwen9.Qwen9Config"}})
    module = release / "configuration_qwen9.py"
    module.write_text("from transformers import PretrainedConfig\n\n\n"
                      "class Qwen9Config(PretrainedConfig):\n    model_type = 'qwen9_test'\n")
    verified(tmp_path, monkeypatch, release, code={"configuration_qwen9.py": module})
    assert Pretrained.load(release, dtype="float32").model == Pretrained.load(SOURCE, dtype="float32").model
    module.write_text(module.read_text() + "    scale = 2.0\n")
    with pytest.raises(ValueError):
        Pretrained.load(release, dtype="float32")


def test_a_lineage_candidate_computing_a_releases_logits_and_not_its_gradients_is_not_verified():
    """Tier 2's probe of a release against its lineage's one candidate (tools/lineage_reference.py's
    `verify`) holds its gradients as well as its logits: Llama's family computes `HalvedLlama`'s logits
    and not its backward, so no lineage of it is recorded."""
    from interop_support import tiny_config
    from transformers import AutoConfig, AutoModelForCausalLM

    from dew.interop import verify
    from dew.interop.hf_decoders import families

    AutoConfig.register(HalvedConfig.model_type, HalvedConfig, exist_ok=True)
    AutoModelForCausalLM.register(HalvedConfig, HalvedLlama, exist_ok=True)
    config = {**tiny_config("llama").to_dict(), "model_type": HalvedConfig.model_type}
    verdict = verify._verified(config, verify.ModelSource(HalvedConfig.model_type),
                               conventions=(("llama", families()["llama"]),))
    assert isinstance(verdict, verify.Unmapped), verdict


class TabledConfig(LlamaConfig):
    """Llama's config beside a table of `table_rows` rows, a size no field tier 2's probe shrinks."""

    model_type = "tier2-unshrunk-table"

    def __init__(self, table_rows: int = 1 << 25, **fields):
        self.table_rows = table_rows
        super().__init__(**fields)


TABLES_BUILT: list[str] = []
"""The device each `TabledLlama` built its table on, in order."""


class TabledLlama(LlamaForCausalLM):
    """Llama with a table of its config's `table_rows` rows beside it, which its forward reads nowhere; each
    build names the device its table lies on (`TABLES_BUILT`)."""

    config_class = TabledConfig

    def __init__(self, config):
        super().__init__(config)
        self.table = torch.nn.Embedding(config.table_rows, 1)
        TABLES_BUILT.append(self.table.weight.device.type)


def test_a_probe_whose_shrunken_reference_keeps_a_release_sized_tensor_is_refused_before_it_is_built():
    """Tier 2's probe refuses a type whose shrunken reference still holds a tensor at a size no field its
    shrink reads states (`_PROBE_TENSOR`), read on the model's meta skeleton: every build of it lies on the
    meta device, none allocated (Qwen 4's n-gram table took 160 GB in float32 before the shrink read its
    size)."""
    from interop_support import tiny_config
    from transformers import AutoConfig, AutoModelForCausalLM

    from dew.interop import verify

    AutoConfig.register(TabledConfig.model_type, TabledConfig, exist_ok=True)
    AutoModelForCausalLM.register(TabledConfig, TabledLlama, exist_ok=True)
    config = {**tiny_config("llama").to_dict(), "model_type": TabledConfig.model_type}
    TABLES_BUILT.clear()
    with pytest.raises(verify.ProbeUnavailable):
        verify._verified(config, verify.ModelSource(TabledConfig.model_type))
    assert TABLES_BUILT and set(TABLES_BUILT) == {"meta"}, TABLES_BUILT
