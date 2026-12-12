"""A release of an unregistered model_type read through a registered family whose reading of it was
verified against the release's own code (`dew._lineage`, tools/lineage_reference.py), and refused where
nothing verified it, its structure alone never enough."""

import dataclasses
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
    return renamed_source(SOURCE, tmp_path, "qwen9_test", wrapper_fields, **text_fields)


def renamed_source(source, tmp_path, kind, wrapper_fields=None, **text_fields):
    directory = Path(shutil.copytree(source, tmp_path / "release"))
    config = json.loads((directory / "config.json").read_text())
    config.update(wrapper_fields or {})
    config["model_type"] = kind
    config["text_config"].update(model_type=f"{kind}_text", **text_fields)
    config["vision_config"]["model_type"] = f"{kind}_vision"
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def verified(tmp_path: Path, monkeypatch, release: Path, family="qwen3_5") -> None:
    config = json.loads((release / "config.json").read_text())
    entry = {"model_type": config["model_type"], "text_model_type": config["text_config"]["model_type"],
             "candidate": family, "candidate_text": f"{family}_text", "transformers": "a commit",
             "evidence": "a digest",
             "structure": _lineage.structure(config),
             "text_structure": _lineage.structure(config["text_config"]),
             "configs": [_lineage.exact(config), _lineage.exact(config["text_config"])],
             "sections": section_types(config, family)}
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
    """Keep the published config for an unchanged release. Verify it before taking a runtime view."""
    release = renamed(tmp_path)
    verified(tmp_path, monkeypatch, release)
    loaded, own = (Pretrained.load(directory, dtype="float32") for directory in (release, SOURCE))
    assert loaded.model == own.model
    jax.tree.map(np.testing.assert_array_equal, loaded.variables, own.variables)
    assert (loaded.lineage["tier"], loaded.lineage["lineage"]) == (2, "qwen3_5")
    text, own_text = (Pretrained.load(directory, dtype="float32", text_only=True)
                      for directory in (release, SOURCE))
    assert text.model == own_text.model
    assert text.lineage == loaded.lineage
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
    qwen = renamed_source(FIXTURES / "qwen4-exp-native-tiny", tmp_path / "moe", "qwen4_moe",
                          mtp_num_hidden_layers=1)
    verified(tmp_path / "moe", monkeypatch, qwen, "qwen4_exp")

    def decoded():
        return Pretrained.load(qwen, text_only=True, prediction_depths=0,
                               modeling_overrides={"attention": {"full_attention": "causal"}})

    view = decoded()
    assert view.lineage["lineage"] == "qwen4_exp" and view.config["mtp_num_hidden_layers"] == 0
    original = json.loads((qwen / "config.json").read_text())
    original["text_config"]["mtp_num_hidden_layers"] = 2
    (qwen / "config.json").write_text(json.dumps(original))
    with pytest.raises(ValueError):
        decoded()


def test_a_decision_run_lowers_the_verified_moe_from_headers_without_loading_its_weights(
        tmp_path, monkeypatch):
    from run_kinds import decision
    from safetensors.numpy import load_file, save_file

    from dew.config import SourceOptions
    from dew.decision.config import DecisionRunConfig, RowBudgets
    from dew.training.ahead import AheadOfTime, CompiledAhead
    from dew.training.targets import AheadTarget

    release = renamed_source(FIXTURES / "qwen4-exp-native-tiny", tmp_path, "qwen4_moe",
                             mtp_num_hidden_layers=1)
    verified(tmp_path, monkeypatch, release, "qwen4_exp")
    # A wrong lookup buffer has valid headers. Only a reader of the payload can detect it.
    path = release / "model.safetensors"
    tensors = load_file(path)
    name = next(key for key in tensors if key.endswith("layer_multipliers"))
    tensors[name] = tensors[name] + 1
    save_file(tensors, path)
    base = decision(tmp_path, drawn=False)
    assert isinstance(base, DecisionRunConfig)
    run = dataclasses.replace(base, pretrained=str(release), validation=None, rows=RowBudgets(max_len=128),
                              source=SourceOptions(text_only=True, prediction_depths=0,
                                                   attention={"full_attention": "causal"}),
                              trainer=dataclasses.replace(base.trainer, steps=2, multi_host=False,
                                                          compilation_cache_dir=None))
    program = tmp_path / "ahead.dew-aot"
    with pytest.raises(CompiledAhead):
        run.lower(AheadTarget(generation="sm90", devices=1, path=str(program), capacity_gib=80))
    assert AheadOfTime.load(program).peak_bytes > 0
    with pytest.raises(ValueError):
        run.prepare()


@pytest.mark.parametrize("section", ["wrapper", "text"])
def test_a_release_naming_code_of_its_own_is_refused_though_a_lineage_states_its_config(tmp_path, monkeypatch,
                                                                                       section):
    """A lineage never authorizes repository code, even for an exact config."""
    code = {"auto_map": {"AutoConfig": "configuration_qwen9.Qwen9Config"}}
    release = (renamed(tmp_path, code) if section == "wrapper" else renamed(tmp_path, **code))
    verified(tmp_path, monkeypatch, release)
    for text_only in (False, True):
        with pytest.raises(ValueError):
            Pretrained.load(release, dtype="float32", text_only=text_only)


def test_a_source_prefers_its_portable_tokenizer_and_scopes_trust_to_the_reader(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    import huggingface_hub.constants as hub

    from dew.data.text import HFTokenizer, load_tokenizer
    from dew.decision.objective import tokenizer_of
    from dew.inference.tasks import RunProcessor, recorded_files, recorded_tokenizer

    cache, repo = tmp_path / "first", "offline/reader"
    monkeypatch.setattr(hub, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(hub, "HF_HUB_OFFLINE", True)
    snapshots = cache / "models--offline--reader" / "snapshots"
    source = snapshots / ("c" * 40) / "model"
    shutil.copytree(SOURCE, source)
    config = source / "tokenizer_config.json"
    local = json.loads(config.read_text())
    local.update(tokenizer_class="LocalTokenizer", auto_map={"AutoTokenizer": [None, "local.LocalTokenizer"]})
    config.write_text(json.dumps(local))
    (source / "local.py").write_text("from transformers import GemmaTokenizer\n"
                                    "class LocalTokenizer(GemmaTokenizer):\n"
                                    "    def encode(self, *args, **kwargs): return [13]\n")
    alternate = snapshots / ("d" * 40) / "model"
    shutil.copytree(source, alternate)
    portable = alternate / "tokenizer-compat"
    portable.mkdir()
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(SOURCE / file, portable)

    def read(path, *, trust=False):
        processor = Pretrained.load(repo, revision=path.parent.name, subfolder="model", text_only=True,
                                    weights=False, trust_remote_code=trust).processor
        assert processor is not None
        reader = tokenizer_of(processor)
        assert isinstance(reader, HFTokenizer)
        return processor.reference, reader

    expected = load_tokenizer(str(SOURCE), local_files_only=True).encode("hello")
    local_reader, standard = read(alternate)
    assert local_reader is load_tokenizer(str(portable), local_files_only=True)
    assert standard.encode("hello") == expected
    loaded, custom = read(source, trust=True)
    assert loaded is load_tokenizer(str(source), local_files_only=True, trust_remote_code=True)
    assert custom.encode("hello") == [13]
    ordinary, safe = read(source)
    assert ordinary is load_tokenizer(str(source), local_files_only=True)
    assert safe.encode("hello") == expected != [13]

    def recorded(tokenizer):
        run = RunProcessor(tokenizer)
        return recorded_tokenizer(run), recorded_files(run), getattr(tokenizer, "subfolder", None)

    manifest = json.dumps([recorded(custom), recorded(standard)])
    other = cache.rename(tmp_path / "second")
    restore = """import json, sys
import pytest
from dew.data.text import tokenizer_for
from dew.registry import trust_sources
def opened(entry):
    name, files, folder = entry
    return tokenizer_for(name, files=files, **({"subfolder": folder} if folder else {})).encode("hello")
custom, portable = json.loads(sys.argv[1])
expected = json.loads(sys.argv[3])
assert opened(portable) == expected
with pytest.raises(ValueError):
    opened(custom)
trust_sources((sys.argv[2],))
assert opened(custom) == [13] and opened(portable) == expected
"""
    subprocess.run([sys.executable, "-c", restore, manifest, repo, json.dumps(expected)], check=True,
                   env={**os.environ, "HF_HUB_CACHE": str(other), "HF_HUB_OFFLINE": "1"})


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


def _write_dist_record(site: Path, dist: Path) -> None:
    """Write a PEP 376 `RECORD` manifest hashing every file under `site / 'transformers'`."""
    import base64
    import hashlib

    lines = []
    for path in sorted((site / "transformers").rglob("*")):
        if path.is_file():
            raw = path.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode()
            lines.append(f"{path.relative_to(site).as_posix()},sha256={digest},{len(raw)}")
    lines.append(f"{(dist / 'RECORD').relative_to(site).as_posix()},,")
    (dist / "RECORD").write_text("\n".join(lines) + "\n")


def _transformers_site(site: Path, revision: str | None, fault: str):
    """An importable, isolated release with an executable marker and a real RECORD manifest."""
    pkg = site / "transformers"
    model = pkg / "models" / "unknown_fake_family"
    model.mkdir(parents=True)
    for path in (model.parent, model):
        (path / "__init__.py").touch()
    (model / "modeling_unknown_fake_family.py").write_text("x = 1\n")

    imported = site / "executed_source"
    init = pkg / "__init__.py"
    source = (f"from pathlib import Path\nPath({str(imported)!r}).write_text('verified_py')\n"
              "__version__ = '9.9.9'\nCONFIG_MAPPING = {}\n"
              "class AutoConfig: pass\nclass PretrainedConfig: pass\n")
    if fault == "stale":
        import os
        import py_compile

        init.write_text(source.replace("verified_py", "stale___pyc"))
        py_compile.compile(str(init), doraise=True)
        st = init.stat()
        init.write_text(source)
        os.utime(init, ns=(st.st_atime_ns, st.st_mtime_ns))
    else:
        init.write_text(source)

    for version in (["9.9.9", "8.8.8"] if fault == "ambiguous" else ["9.9.9"]):
        dist = site / f"transformers-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: transformers\nVersion: {version}\n")
        if revision is not None:
            url = {"url": "https://github.com/huggingface/transformers",
                   "vcs_info": {"vcs": "git", "commit_id": revision}}
            (dist / "direct_url.json").write_text(json.dumps(url))
        if fault != "no-record":
            _write_dist_record(site, dist)
    if fault == "tampered":
        init.write_text(source + "TAMPERED = True\n")

    # Stub huggingface_hub so an unverified CLI that skips revision verification reaches Hub.
    hub_marker = site / "hub_called"
    hub_pkg = site / "huggingface_hub"
    hub_pkg.mkdir(parents=True)
    (hub_pkg / "errors.py").write_text(
        "class LocalEntryNotFoundError(Exception): pass\n"
        "class IncompleteSnapshotError(LocalEntryNotFoundError): pass\n"
    )
    (hub_pkg / "__init__.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        f"MARKER = Path({str(hub_marker)!r})\n"
        "constants = SimpleNamespace(HF_HUB_OFFLINE=True)\n"
        "class HfApi:\n"
        "    def model_info(self, repo):\n"
        "        MARKER.write_text(repo)\n"
        "        return SimpleNamespace(sha='0' * 40)\n"
        "def snapshot_download(repo, revision=None, allow_patterns=None):\n"
        "    MARKER.write_text(f'{repo}:{revision}')\n"
        "    snap = MARKER.parent / 'snap'\n"
        "    snap.mkdir(exist_ok=True)\n"
        "    (snap / 'config.json').write_text(json.dumps({'model_type': 'unknown_fake_family'}))\n"
        "    return str(snap)\n"
    )
    return imported, hub_marker


def test_lineage_reference_refuses_unverified_or_mismatched_transformers_and_writes_no_record(tmp_path):
    """Both CLI paths verify provenance before any import or Hub call and bypass stale bytecode."""
    import hashlib
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    checkout = tmp_path / "checkout"
    script, record = checkout / "tools/lineage_reference.py", checkout / "src/dew/lineage.json"
    script.parent.mkdir(parents=True)
    record.parent.mkdir(parents=True)
    shutil.copy2(root / "tools/lineage_reference.py", script)
    sentinel = b'{"releases": []}'
    record.write_bytes(sentinel)

    def run(site, *args):
        path = os.pathsep.join(map(str, (site, root / "src", script.parent)))
        return subprocess.run([sys.executable, *args], env={**os.environ, "PYTHONPATH": path},
                              capture_output=True, text=True, check=False)

    commit = "a" * 40
    command = (str(script), "org/fake-repo", "--transformers")
    digest = hashlib.sha256(sentinel).digest()
    verify = ("--verify", json.dumps({"revision": "0" * 40, "model_type": "unknown_fake_family",
                                      "candidate": "llama", "text_model_type": None, "candidate_text": None}))
    for fault in ("no-vcs", "mismatch", "no-record", "tampered", "ambiguous", "verify-mismatch"):
        site = tmp_path / fault
        revision = None if fault == "no-vcs" else "b" * 40 if fault.endswith("mismatch") else commit
        imported, hub = _transformers_site(site, revision, fault)
        args = verify if fault == "verify-mismatch" else ("--write",)
        refused = run(site, *command, commit, *args)
        assert refused.returncode and not imported.exists() and not hub.exists(), fault
        assert hashlib.sha256(record.read_bytes()).digest() == digest, fault

    site = tmp_path / "matched"
    imported, hub = _transformers_site(site, commit, "stale")
    direct = (f"import lineage_reference as lr\n"
              f"assert lr.verified_transformers({commit[:10]!r}) == {commit!r}\n"
              f"assert lr.verified_transformers({commit!r}) == {commit!r}\nimport transformers")
    for expected, args in (
            ("verified_py", (*command, commit[:10])),
            ("stale___pyc", ("-c", "import transformers")),
            ("verified_py", ("-c", direct))):
        checked = run(site, *args)
        assert checked.returncode == 0 and imported.read_text() == expected, checked.stderr
        imported.unlink()
    assert hub.exists()
    checked = run(site, *command, commit, *verify)
    assert not imported.exists() or imported.read_text() == "verified_py", checked.stderr
