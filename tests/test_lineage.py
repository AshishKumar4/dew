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
    from dew.training._lowering import Lowered
    from dew.training.targets import LowerFor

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
    with pytest.raises(Lowered) as lowered:
        run.lower(LowerFor("sm90"))
    assert lowered.value.programs
    with pytest.raises(ValueError, match="layer_multipliers"):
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


def test_a_source_prefers_its_portable_tokenizer_and_scopes_trust_to_the_reader(tmp_path):
    from dew.data.text import load_tokenizer

    root = Path(shutil.copytree(SOURCE, tmp_path / "source"))
    config = root / "tokenizer_config.json"
    compatible = root / "tokenizer-compat"
    compatible.mkdir()
    for file in (config, root / "tokenizer.json"):
        shutil.copy(file, compatible)
    local = json.loads(config.read_text())
    local.update(tokenizer_class="LocalTokenizer", auto_map={"AutoTokenizer": [None, "local.LocalTokenizer"]})
    config.write_text(json.dumps(local))
    module = root / "local.py"
    module.write_text("from transformers import GemmaTokenizer\n"
                      "class LocalTokenizer(GemmaTokenizer):\n"
                      "    def encode(self, *args, **kwargs): return [13]\n")
    portable = Pretrained.load(root, text_only=True, weights=False).processor
    assert portable is not None
    expected = load_tokenizer(str(SOURCE), local_files_only=True)
    assert portable.reference is load_tokenizer(str(compatible), local_files_only=True)
    assert portable.reference(text="hello")["input_ids"] == expected("hello")["input_ids"]
    shutil.rmtree(compatible)
    custom = Pretrained.load(root, text_only=True, weights=False, trust_remote_code=True).processor
    trusted = load_tokenizer(str(root), local_files_only=True, trust_remote_code=True)
    assert custom is not None and custom.reference is trusted and trusted.encode("hello") == [13]
    with pytest.raises(ValueError):
        load_tokenizer(str(root), local_files_only=True)
    with pytest.raises(ValueError):
        Pretrained.load(root, text_only=True, weights=False, trust_remote_code=False)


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


def _plant_stale_pyc(init_file: Path, verified_src: str, stale_src: str) -> None:
    """Compile `stale_src` into `__pycache__`, then replace `init_file` with equal-size `verified_src`
    preserving the exact `(atime_ns, mtime_ns)` so CPython's default source loader reads the stale `.pyc`."""
    import os
    import py_compile

    size = max(len(verified_src.encode()), len(stale_src.encode()))
    padded_stale = stale_src + " " * (size - len(stale_src.encode()))
    padded_verified = verified_src + " " * (size - len(verified_src.encode()))
    init_file.write_text(padded_stale)
    py_compile.compile(str(init_file), doraise=True)
    st = init_file.stat()
    init_file.write_text(padded_verified)
    os.utime(init_file, ns=(st.st_atime_ns, st.st_mtime_ns))


def _run_fake_transformers_lineage(
    checkout: Path,
    name: str,
    direct_url: str | None,
    flag: str,
    *,
    include_record: bool = True,
    tamper_after_record: bool = False,
    duplicate_dist: bool = False,
    plant_stale_pyc: bool = False,
    extra_args: list[str] | None = None,
):
    """Build an isolated fake `transformers` + `huggingface_hub` site dir and run `lineage_reference.py`."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    site = checkout.parent / f"site-{name}"
    if site.exists():
        shutil.rmtree(site)
    pkg = site / "transformers"
    dist = site / "transformers-9.9.9.dist-info"
    pkg.mkdir(parents=True)
    dist.mkdir(parents=True)
    exec_marker = site / "executed_source"
    base_init = (
        '__version__ = "9.9.9"\n'
        "CONFIG_MAPPING = {}\n"
        "class AutoConfig:\n    pass\n"
        "class PretrainedConfig:\n    pass\n"
    )
    verified_init = (
        f"from pathlib import Path as _P\n"
        f"_P({str(exec_marker)!r}).write_text('verified_py')\n"
        + base_init
    )
    if plant_stale_pyc:
        stale_init = (
            f"from pathlib import Path as _P\n"
            f"_P({str(exec_marker)!r}).write_text('stale___pyc')\n"
            + base_init
        )
        _plant_stale_pyc(pkg / "__init__.py", verified_init, stale_init)
    else:
        (pkg / "__init__.py").write_text(verified_init)
    model_pkg = pkg / "models" / "unknown_fake_family"
    model_pkg.mkdir(parents=True)
    (pkg / "models" / "__init__.py").write_text("")
    (model_pkg / "__init__.py").write_text("")
    (model_pkg / "modeling_unknown_fake_family.py").write_text("x = 1\n")
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: transformers\nVersion: 9.9.9\n")
    if direct_url is not None:
        (dist / "direct_url.json").write_text(direct_url)
    if include_record:
        _write_dist_record(site, dist)
    if tamper_after_record:
        (pkg / "__init__.py").write_text((pkg / "__init__.py").read_text() + "TAMPERED = True\n")
    if duplicate_dist:
        stale = site / "transformers-8.8.8.dist-info"
        stale.mkdir(parents=True)
        (stale / "METADATA").write_text("Metadata-Version: 2.1\nName: transformers\nVersion: 8.8.8\n")
        if direct_url is not None:
            (stale / "direct_url.json").write_text(direct_url)
        _write_dist_record(site, stale)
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
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(site), str(root / "src"), str(checkout / "tools")]),
    }
    proc = subprocess.run(
        [sys.executable, str(checkout / "tools" / "lineage_reference.py"), "org/fake-repo",
         "--transformers", flag, *(extra_args or [])],
        env=env, capture_output=True, text=True, check=False,
    )
    return proc, hub_marker, exec_marker


def test_lineage_reference_refuses_unverified_or_mismatched_transformers_and_writes_no_record(tmp_path):
    """`tools/lineage_reference.py` refuses `--transformers` unless the actually imported
    `transformers` package matches a unique installed distribution whose PEP 376 `RECORD` hashes match
    the imported package and whose `direct_url.json` records a verified 40-char git `vcs_info.commit_id`
    matching the requested revision, writing nothing to `src/dew/lineage.json` on refusal."""
    import hashlib
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    checkout = tmp_path / "checkout"
    isolated_script = checkout / "tools" / "lineage_reference.py"
    isolated_lineage = checkout / "src" / "dew" / "lineage.json"
    isolated_script.parent.mkdir(parents=True)
    isolated_lineage.parent.mkdir(parents=True)
    shutil.copy2(root / "tools" / "lineage_reference.py", isolated_script)
    sentinel = b'{"releases": []}'
    isolated_lineage.write_bytes(sentinel)
    sentinel_digest = hashlib.sha256(sentinel).hexdigest()

    good_sha = "a" * 40
    other_sha = "b" * 40
    match_url = json.dumps({"url": "https://github.com/huggingface/transformers",
                            "vcs_info": {"vcs": "git", "commit_id": good_sha}})
    mismatch_url = json.dumps({"url": "https://github.com/huggingface/transformers",
                               "vcs_info": {"vcs": "git", "commit_id": other_sha}})

    refusal_cases: list[tuple[str, str | None, bool, bool, bool]] = [
        ("no-vcs", None, True, False, False),
        ("mismatch", mismatch_url, True, False, False),
        ("no-record", match_url, False, False, False),
        ("tampered", match_url, True, True, False),
        ("ambiguous", match_url, True, False, True),
    ]
    for case_name, url_json, has_record, tampered, duplicated in refusal_cases:
        proc, hub_marker, exec_marker = _run_fake_transformers_lineage(
            checkout, case_name, url_json, good_sha,
            include_record=has_record, tamper_after_record=tampered, duplicate_dist=duplicated,
            extra_args=["--write"],
        )
        assert proc.returncode != 0, case_name
        assert not hub_marker.exists(), case_name
        assert not exec_marker.exists(), f"{case_name} imported transformers before verification"
        assert hashlib.sha256(isolated_lineage.read_bytes()).hexdigest() == sentinel_digest, case_name

    # Valid `--verify` entry reaches Hub absent verification; mismatched commit refuses before Hub or import.
    verify_entry = json.dumps({
        "revision": "0" * 40,
        "model_type": "unknown_fake_family",
        "candidate": "llama",
        "text_model_type": None,
        "candidate_text": None,
    })
    verify_mismatch, verify_hub, verify_exec = _run_fake_transformers_lineage(
        checkout, "verify-mismatch", mismatch_url, good_sha, extra_args=["--verify", verify_entry]
    )
    assert verify_mismatch.returncode != 0
    assert not verify_hub.exists()
    assert not verify_exec.exists()

    # Matching-mtime-and-size stale `.pyc` fools default import, but `lineage_reference.py` bypasses
    # pre-existing bytecode caches and executes only verified on-disk source in parent and `--verify`.
    matched_cli, matched_hub, matched_exec = _run_fake_transformers_lineage(
        checkout, "matched", match_url, good_sha[:10], plant_stale_pyc=True
    )
    assert matched_cli.returncode == 0, matched_cli.stderr
    assert matched_hub.exists()
    assert matched_exec.read_text() == "verified_py"
    matched_exec.unlink()

    ok_pypath = os.pathsep.join([str(tmp_path / "site-matched"), str(root / "src"), str(checkout / "tools")])
    # Prove the planted stale `.pyc` actually executes under an ordinary unisolated Python import.
    plain_import = subprocess.run(
        [sys.executable, "-c", "import transformers"],
        env={**os.environ, "PYTHONPATH": ok_pypath}, capture_output=True, text=True, check=False,
    )
    assert plain_import.returncode == 0 and matched_exec.read_text() == "stale___pyc"
    matched_exec.unlink()

    # Both direct helper + import and `--verify` subprocess execute verified `.py`, never the stale `.pyc`.
    check = subprocess.run(
        [sys.executable, "-c",
         f"import lineage_reference as lr; "
         f"assert lr.verified_transformers({good_sha[:10]!r}) == {good_sha!r}; "
         f"assert lr.verified_transformers({good_sha!r}) == {good_sha!r}; "
         f"import transformers"],
        env={**os.environ, "PYTHONPATH": ok_pypath},
        capture_output=True, text=True, check=False,
    )
    assert check.returncode == 0, check.stderr
    assert matched_exec.read_text() == "verified_py"
    matched_exec.unlink()
    verify_stale = subprocess.run(
        [sys.executable, str(isolated_script), "org/fake-repo", "--transformers", good_sha,
         "--verify", verify_entry],
        env={**os.environ, "PYTHONPATH": ok_pypath}, capture_output=True, text=True, check=False,
    )
    assert not matched_exec.exists() or matched_exec.read_text() == "verified_py", verify_stale.stderr
