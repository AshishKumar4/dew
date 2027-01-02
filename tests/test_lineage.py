"""A new model type requires verified semantics, including the backward pass."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from dew import _lineage
from dew.interop import Pretrained
from dew.interop.hf_decoders import section_types

FIXTURES = Path(__file__).parent / "fixtures" / "hf"
SOURCE = FIXTURES / "qwen35-native-tiny"


def renamed(tmp_path, wrapper_fields=None, *, source=SOURCE, kind="qwen9_test", **text_fields):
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
             "evidence": "a digest", "structure": _lineage.structure(config),
             "text_structure": _lineage.structure(config["text_config"]),
             "configs": [_lineage.exact(config), _lineage.exact(config["text_config"])],
             "sections": section_types(config, family)}
    path = tmp_path / "lineage.json"
    path.write_text(json.dumps({"releases": [entry]}))
    monkeypatch.setenv(_lineage.FILE, str(path))


def moe(tmp_path, monkeypatch):
    source = renamed(tmp_path, source=FIXTURES / "qwen4-exp-native-tiny", kind="qwen4_moe",
                     mtp_num_hidden_layers=1)
    verified(tmp_path, monkeypatch, source, "qwen4_exp")
    return source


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
    qwen = moe(tmp_path / "moe", monkeypatch)

    def decoded():
        return Pretrained.load(qwen, text_only=True, prediction_depths=0,
                               modeling_overrides={"attention": {"full_attention": "causal"}})

    view = decoded()
    assert view.lineage["lineage"] == "qwen4_exp" and view.config["mtp_num_hidden_layers"] == 0
    # Count the tiny hybrid's active matrices and contractions independently. Two real
    # sequences cross the indexer's four-key budget and leave different incomplete blocks.
    lengths = np.array([0, 3, 8, 9])
    width, tokens = 64, lengths.sum()
    routed = width * (4 + 3 * 3 * 32 + 1)  # router, two selected experts, shared expert and gate
    streams = 4 * width * (2 * 8 + 4)
    memory = 5 * width**2 + 4 * width * 4
    recurrent = width * (2 * 32 + 3 * 64 + 8) + 128 * 4
    attention = width * ((3 * 4 + 2 * 2) * 32 + 17 * 16)
    weights = 4 * (routed + 2 * streams) + 2 * memory + 3 * recurrent + attention + 4 * width * 16
    products = 2 * weights * tokens
    dynamic = tokens * (4 * 2 * 2 * width + 2 * 2 * 4 * width + 3 * 6 * 4 * 16**2)
    for length in lengths:
        # Dew counts half a causal triangle's diagonal, including at a budget boundary.
        kept = [min(n // 2, 2) * 2 + n % 2 for n in range(length + 1)]
        dynamic += 2 * 4 * 64 * (sum(kept) - kept[-1] / 2)
        dynamic += 2 * 16 * 16 * sum(n // 2 for n in range(1, length + 1))
    assert view.model.model_flops(lengths) == products + dynamic
    assert view.model.parameter_flops(lengths) == products
    original = json.loads((qwen / "config.json").read_text())
    original["text_config"]["mtp_num_hidden_layers"] = 2
    (qwen / "config.json").write_text(json.dumps(original))
    with pytest.raises(ValueError):
        decoded()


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


def _write_dist_record(site: Path, dist: Path) -> None:
    """Write a PEP 376 `RECORD` manifest hashing every file under `site / 'transformers'`."""
    import base64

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

    # Exercise the real CLI offline. Reaching either hub operation records a marker.
    hub_marker = site / "hub_called"
    hub = site / "huggingface_hub"
    hub.mkdir()
    (hub / "errors.py").write_text("LocalEntryNotFoundError = IncompleteSnapshotError = FileNotFoundError\n")
    (hub / "__init__.py").write_text(f"""from pathlib import Path
from types import SimpleNamespace
marker = Path({str(hub_marker)!r})
constants = SimpleNamespace(HF_HUB_OFFLINE=True)
class HfApi:
    def model_info(self, repo):
        marker.write_text(repo)
        return SimpleNamespace(sha='0' * 40)
def snapshot_download(repo, **kwargs):
    marker.write_text(repo)
    return str(marker.parent / "snap")
""")
    snap = site / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps({"model_type": "unknown_fake_family"}))
    return imported, hub_marker


def test_lineage_reference_refuses_unverified_or_mismatched_transformers_and_writes_no_record(tmp_path):
    """Both CLI paths verify provenance before any import or Hub call and bypass stale bytecode."""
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
