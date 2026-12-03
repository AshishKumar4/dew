"""Behavioural proofs for interop metadata-only dispatch (`weights=False` across directory, DDUF,
single-file, FLUX.2 latent statistics, composite and `pack-quantized` compressed-tensors sources),
beam override admission, unified generation-config controls, and `medias` processor path/byte
atomicity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest
from interop_support import extract_fixture
from model_support import attending

from dew.interop import Pretrained
from dew.interop.generation_config import generation_config_of
from dew.interop.safetensors_io import read_file, write_file
from dew.sampling import Sampling

FIXTURES = Path(__file__).resolve().parent / "fixtures"
QWEN_TINY = FIXTURES / "hf" / "qwen3-tiny"
SINGLE_FILE = FIXTURES / "single_file" / "sd"


PROBE = Path(__file__).resolve().parent / "interop_hub_probe.py"


def _files(directory: Path) -> dict[str, Path]:
    """A directory's files by their repo-relative names, as a Hub repo of them serves them."""
    return {path.relative_to(directory).as_posix(): path for path in sorted(directory.rglob("*"))
            if path.is_file()}


def _payloads(path: Path) -> list[tuple[str, int, int]]:
    """Each stored tensor's name and its bytes' range in `path`: a safetensors file's, from its header as
    the format lays it (8 bytes of its length, then the header), and a DDUF archive's safetensors
    entries' at their offsets (huggingface_hub's `read_dduf_file`); none for any other file."""
    from huggingface_hub import read_dduf_file

    if path.suffix == ".dduf":
        places = [entry.offset for name, entry in read_dduf_file(path).items()
                  if name.endswith(".safetensors")]
    elif path.suffix == ".safetensors":
        places = [0]
    else:
        return []
    ranges = []
    with open(path, "rb") as stream:
        for offset in places:
            stream.seek(offset)
            length = int.from_bytes(stream.read(8), "little")
            start = offset + 8 + length
            for tensor, entry in json.loads(stream.read(length)).items():
                if tensor != "__metadata__":
                    begin, end = entry["data_offsets"]
                    ranges.append((tensor, start + begin, start + end))
    return ranges


def _weightless(hub, repo: str, files: dict[str, Path], declared: tuple[str, ...] = ()) -> None:
    """No byte of a stored tensor's payload left the Hub for `repo` but the `declared` metadata tensors'
    (a sidecar, a latent's statistics): every weight file it served, it served by ranges (`Served.asked`),
    each clear of every other tensor's payload."""
    for served in hub.served:
        if served.repo != repo or served.file is None or served.sent == 0:
            continue
        payloads = [(start, stop) for tensor, start, stop in _payloads(files[served.file])
                    if not tensor.endswith(declared)]
        if payloads:
            assert served.asked is not None, served
            begin, end = served.asked
            assert not any(begin < stop and start < end for start, stop in payloads), served


def _hub_loaded(root: Path, hub, repo: str, name: str, *, offline: bool = False, **request) -> dict:
    """`repo` loaded without its weights from `hub` (None: the Hub gone) in a process of its own
    (`interop_hub_probe.py`), its Hub caches and recorded answers under `root`, offline where asked: the
    probe's answer (`shapes`, or `refused`)."""
    import subprocess
    import sys

    from local_hub import hub_environment

    asked = root / name / "request.json"
    asked.parent.mkdir(parents=True)
    asked.write_text(json.dumps({"repo": repo, **request}))
    done = subprocess.run([sys.executable, str(PROBE), str(asked)],
                          env=hub_environment(hub, root, offline=offline), capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(asked.with_name("answer.json").read_text())


def _shapes_and_dtypes(variables: object) -> object:
    return jax.tree.map(lambda leaf: [list(leaf.shape), str(leaf.dtype)], variables)


@attending("xla")
def test_single_file_loads_without_weights_across_storage_dtypes_and_borrowed_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flux_root = tmp_path / "flux"
    extract_fixture(FIXTURES / "flux_source.tar.xz", flux_root)
    expected_flux = Pretrained.load(
        flux_root / "pipeline", dtype="float32", on_host=True
    )

    # The text encoder's position ids stored as transformers writes them (int64) and as a checkpoint may
    # (uint16): a storage dtype any torch tensor holds reads as its NumPy one (`pickles.host_dtype`).
    sd_tensors, sd_meta = read_file(SINGLE_FILE / "sd.safetensors")
    kw = {"dtype": "float32"}
    pos_key = "cond_stage_model.transformer.text_model.embeddings.position_ids"
    for stored in (np.int64, np.uint16):
        sf_repo = tmp_path / f"sf_repo_{np.dtype(stored).name}"
        shutil.copytree(SINGLE_FILE / "configs", sf_repo)
        pos_ids = np.arange(77, dtype=stored)[None, :]
        write_file({**{k: np.asarray(v) for k, v in sd_tensors.items()}, pos_key: pos_ids},
                   sf_repo / "sd.safetensors", sd_meta)
        expected_sf = Pretrained.load(sf_repo, single_file="sd.safetensors", on_host=True, **kw)
        # The load without weights in a cache of its own, which no conversion with weights wrote.
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / f"xdg_sf_{np.dtype(stored).name}"))
        local_sf = Pretrained.load(sf_repo, single_file="sd.safetensors", weights=False, **kw)
        assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(local_sf.variables))
        sf_cache_root = tmp_path / f"xdg_sf_{np.dtype(stored).name}" / "dew" / "single_file"
        assert not [p for p in sf_cache_root.rglob("*") if p.suffix == ".safetensors"]
        assert _shapes_and_dtypes(local_sf.variables) == _shapes_and_dtypes(expected_sf.variables)


    sharded_flux_repo = tmp_path / "sharded_flux_sf"
    shutil.copytree(flux_root / "pipeline", sharded_flux_repo)
    t5_dir = sharded_flux_repo / "text_encoder_2"
    t5_tensors, t5_meta = read_file(t5_dir / "model.safetensors")
    (t5_dir / "model.safetensors").unlink()
    t5_items = list(t5_tensors.items())
    mid = len(t5_items) // 2
    shard1 = {k: np.asarray(v) for k, v in t5_items[:mid]}
    shard2 = {k: np.asarray(v) for k, v in t5_items[mid:]}
    write_file(shard1, t5_dir / "model-00001-of-00002.safetensors", t5_meta)
    write_file(shard2, t5_dir / "model-00002-of-00002.safetensors", t5_meta)
    weight_map = dict.fromkeys(shard1, "model-00001-of-00002.safetensors") | dict.fromkeys(
        shard2, "model-00002-of-00002.safetensors"
    )
    (t5_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    tr_cfg = json.loads((sharded_flux_repo / "transformer" / "config.json").read_text()) | {
        "attention_head_dim": 128,
        "num_attention_heads": 24,
        "axes_dims_rope": [16, 56, 56],
        "num_layers": 1,
        "num_single_layers": 1,
    }
    (sharded_flux_repo / "transformer" / "config.json").write_text(json.dumps(tr_cfg))
    head = int(tr_cfg["attention_head_dim"])
    width = head * int(tr_cfg["num_attention_heads"])
    mlp = 4 * width
    in_ch = int(tr_cfg["in_channels"])
    joint = int(tr_cfg["joint_attention_dim"])
    pooled = int(tr_cfg["pooled_projection_dim"])
    linear_shapes: dict[str, tuple[int, int]] = {
        "time_in.in_layer": (width, 256),
        "time_in.out_layer": (width, width),
        "vector_in.in_layer": (width, pooled),
        "vector_in.out_layer": (width, width),
        "guidance_in.in_layer": (width, 256),
        "guidance_in.out_layer": (width, width),
        "txt_in": (width, joint),
        "img_in": (width, in_ch),
        "final_layer.linear": (in_ch, width),
        "final_layer.adaLN_modulation.1": (2 * width, width),
    }
    norm_names: list[str] = []
    for idx in range(int(tr_cfg["num_single_layers"])):
        linear_shapes[f"single_blocks.{idx}.modulation.lin"] = (3 * width, width)
        linear_shapes[f"single_blocks.{idx}.linear1"] = (3 * width + mlp, width)
        linear_shapes[f"single_blocks.{idx}.linear2"] = (width, width + mlp)
        norm_names += [
            f"single_blocks.{idx}.norm.query_norm.scale",
            f"single_blocks.{idx}.norm.key_norm.scale",
        ]
    for idx in range(int(tr_cfg["num_layers"])):
        for side in ("img", "txt"):
            prefix = f"double_blocks.{idx}.{side}"
            linear_shapes[f"{prefix}_mod.lin"] = (6 * width, width)
            linear_shapes[f"{prefix}_attn.qkv"] = (3 * width, width)
            linear_shapes[f"{prefix}_attn.proj"] = (width, width)
            linear_shapes[f"{prefix}_mlp.0"] = (mlp, width)
            linear_shapes[f"{prefix}_mlp.2"] = (width, mlp)
            norm_names += [f"{prefix}_attn.norm.query_norm.scale", f"{prefix}_attn.norm.key_norm.scale"]
    flux_sf_tensors = (
        {f"{k}.weight": np.zeros(sh, np.float16) for k, sh in linear_shapes.items()}
        | {f"{k}.bias": np.zeros((sh[0],), np.float16) for k, sh in linear_shapes.items()}
        | {k: np.ones((head,), np.float16) for k in norm_names}
    )
    write_file(flux_sf_tensors, sharded_flux_repo / "flux_tr.safetensors", {})
    from local_hub import LocalHub

    repos = {"acme/sd-sf": _files(sf_repo), "acme/flux-sharded-sf": _files(sharded_flux_repo)}
    root = tmp_path / "hub"
    with LocalHub(repos) as hub:
        hub_sf = _hub_loaded(root, hub, "acme/sd-sf", "sd", options={**kw, "single_file": "sd.safetensors"})
        hub_sharded_sf = _hub_loaded(root, hub, "acme/flux-sharded-sf", "flux",
                                     options={**kw, "single_file": "flux_tr.safetensors"})
    for repo in repos:
        _weightless(hub, repo, repos[repo])
    assert hub_sf["shapes"] == _shapes_and_dtypes(expected_sf.variables)
    for part in ("encoders", "autoencoder"):
        assert hub_sharded_sf["shapes"][part] == _shapes_and_dtypes(expected_flux.variables[part])


@attending("reference")
def test_a_saved_runs_policy_loads_whole_and_a_release_of_its_unwritten_parts_is_refused() -> None:
    """A saved run's policy holding what transformers' generation config holds no field of (criteria beside
    its EOS) loads natively, its bundle's generation config the part it holds (`written_part`), and its
    release, which a reader of that config alone would run without them, is refused before a file is
    written (the review of API02b: the bundle itself was refused, the run unloadable)."""
    from dataclasses import replace

    from dew.inference.tasks import TextSettings
    from dew.interop.generation_config import written_part
    from dew.sampling import decoding

    policy = Sampling(temperature=0, eos_token_ids=2, stopping=(decoding.MaxNewTokens(3),))
    assert "max_new_tokens" not in generation_config_of(written_part(policy), None)
    loaded = Pretrained.load(QWEN_TINY, dtype="float32", weights=False)
    with pytest.raises(ValueError):
        replace(loaded, settings=TextSettings(seq_len=8, max_new_tokens=3, tokenizer=None, processor=None,
                                              sampling=policy)).release_plan()
