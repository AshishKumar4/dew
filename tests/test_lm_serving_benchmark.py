"""The serving benchmark (tools/benchmark_lm_serving.py), run end to end on the CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from model_support import compiled_init
from process_support import device_flags

from dew.interop.pretrained import PretrainedDecoder
from dew.nn.backbones.causal_transformer import CausalTransformer

ROOT = Path(__file__).resolve().parents[1]
WIDTH, MLP, VOCABULARY = 256, 512, 512
"""A decoder wide enough that its embeddings, projections and MLP reach the
layout's `min_shard` (2**16 elements), so a mesh splits them."""
SLOTS, REQUESTS, PROMPT, OUTPUT = 2, 4, 8, 8


def checkpoint(directory: Path) -> Path:
    """A random decoder of `WIDTH`, saved in its Hugging Face layout by Dew's exporter."""
    model = CausalTransformer(vocab_size=VOCABULARY, emb_features=WIDTH, num_layers=2, num_heads=4,
                              head_dim=WIDTH // 4, mlp_features=MLP, max_seq_len=64, dtype="float32")
    variables = compiled_init(model, jax.random.key(0), jnp.zeros((1, PROMPT), jnp.int32))
    PretrainedDecoder.from_model(model, variables).save(directory)
    return directory


CPUS = {"JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "src"),
        "XLA_FLAGS": device_flags(2)}
"""The benchmark's environment: two CPU devices, Dew's source."""


def arguments(model: Path, out: Path, *options: str) -> list[str]:
    """The benchmark's command line, the tool first, serving `model` and writing its record to `out`."""
    return [str(ROOT / "tools" / "benchmark_lm_serving.py"), "--backend", "dew", "--model", str(model),
            "--slots", str(SLOTS), "--requests", str(REQUESTS), "--prompt", str(PROMPT), "--output",
            str(OUTPUT), "--vocab-limit", str(VOCABULARY), "--repeats", "1", "--out", str(out), *options]


def served(model: Path, out: Path, *options: str) -> dict:
    """The benchmark's record, served on two CPU devices."""
    subprocess.run([sys.executable, *arguments(model, out, *options)], check=True, env={**os.environ, **CPUS},
                   cwd=ROOT)
    return json.loads(out.read_text())


@pytest.mark.parametrize("kv", ["dense", "paged"])
@pytest.mark.parametrize("fixture", ["qwen35-tiny-mm", "gemma3-tiny-mm"])
def test_a_multimodal_model_serves_the_layout_asked_for(tmp_path, fixture, kv):
    """A multimodal model's wrapper hands the layout asked for to its text decoder, which holds the
    cache: `--kv dense` and `--kv paged` serve a Qwen3.5 wrapper, whose delta-net layers keep each
    row's state beside the attention layers' pages, and a Gemma 3 one, every requested token."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT / "src"),
           "XLA_FLAGS": device_flags(1)}
    done = subprocess.run([sys.executable, str(ROOT / "tools" / "benchmark_lm_serving.py"),
                           "--backend", "dew", "--model", str(ROOT / "tests" / "fixtures" / "hf" / fixture),
                           "--slots", "2", "--requests", "4", "--prompt", "8", "--output", "8",
                           "--vocab-limit", "200", "--repeats", "1", "--kv", kv,
                           "--out", str(tmp_path / "out.json")],
                          env=env, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    record = json.loads((tmp_path / "out.json").read_text())
    assert record["sweep"][0]["repeats"][0]["output_tokens"] == 4 * 8
    assert record["kv"] == kv and record.get("page_size") == (16 if kv == "paged" else None)
    assert record["text_only"] is False and record["peak_mode"] == "isolated"
    assert record["hardware"]["model_class"] == "MultimodalTransformer"
    if fixture == "qwen35-tiny-mm" and kv == "dense":
        out_to = tmp_path / "text_only.json"
        model_dir = str(ROOT / "tests" / "fixtures" / "hf" / fixture)
        ran = subprocess.run([sys.executable, str(ROOT / "tools" / "benchmark_lm_serving.py"),
                              "--backend", "dew", "--model", model_dir,
                              "--slots", "2,1", "--requests", "2", "--prompt", "8", "--output", "4",
                              "--vocab-limit", "200", "--repeats", "1", "--text-only", "--in-process-peak",
                              "--out", str(out_to)],
                             env=env, cwd=ROOT, capture_output=True, text=True)
        assert ran.returncode == 0, ran.stderr[-3000:]
        rec_to = json.loads(out_to.read_text())
        assert rec_to["text_only"] is True and rec_to["peak_mode"] == "in_process"
        assert rec_to["hardware"]["model_class"] == "CausalTransformer"
        assert all(p["repeats"][0]["output_tokens"] == 2 * 4 for p in rec_to["sweep"])
        for bad_args in (("--text-only",), ("--in-process-peak",), ("--peak-run", "0")):
            bad = subprocess.run([sys.executable, str(ROOT / "tools" / "benchmark_lm_serving.py"),
                                  "--backend", "vllm-engine", "--model", "dummy", *bad_args,
                                  "--out", str(tmp_path / "bad.json")],
                                 env=env, cwd=ROOT, capture_output=True, text=True)
            assert bad.returncode == 2, (bad_args, bad.returncode, bad.stderr)


@pytest.mark.gpu(reason="qualifies real GPU allocator high-water reporting for --in-process-peak (19187)")
def test_in_process_peak_reports_gpu_allocator_high_water_without_isolated_peak_run(tmp_path):
    """Row 19187: on a real GPU, `--in-process-peak` reports positive `process_peak_device_bytes` while
    leaving isolated `peak_device_bytes` unset and serving every requested token."""
    out_path = tmp_path / "gpu_in_process.json"
    model_dir = str(ROOT / "tests" / "fixtures" / "hf" / "qwen35-tiny-mm")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    ran = subprocess.run([sys.executable, str(ROOT / "tools" / "benchmark_lm_serving.py"),
                          "--backend", "dew", "--model", model_dir,
                          "--slots", "2,1", "--requests", "2", "--prompt", "8", "--output", "4",
                          "--vocab-limit", "200", "--repeats", "1", "--text-only", "--in-process-peak",
                          "--out", str(out_path)],
                         env=env, cwd=ROOT, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr[-3000:]
    record = json.loads(out_path.read_text())
    assert record["text_only"] is True and record["peak_mode"] == "in_process"
    assert all(
        p["peak_device_bytes"] is None
        and isinstance(p["process_peak_device_bytes"], int) and p["process_peak_device_bytes"] > 0
        and p["repeats"][0]["output_tokens"] == 2 * 4
        for p in record["sweep"]
    ), record["sweep"]
