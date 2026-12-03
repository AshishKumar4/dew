"""The serving benchmark (tools/benchmark_lm_serving.py), run end to end on the CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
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
    variables = model.init(jax.random.key(0), jnp.zeros((1, PROMPT), jnp.int32))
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


VLLM = {
    "__init__.py": '''import json, os

class SamplingParams:
    def __init__(self, **policy):
        json.dump(policy, open(os.environ["POLICY"], "w"))
        self.max_tokens = policy["max_tokens"]
''',
    "inputs.py": "class TokensPrompt(dict):\n    pass\n",
    "engine/__init__.py": "",
    "engine/arg_utils.py": ("class AsyncEngineArgs:\n    def __init__(self, **settings):\n"
                            "        self.settings = settings\n"),
    "v1/__init__.py": "", "v1/engine/__init__.py": "",
    "v1/engine/async_llm.py": '''import asyncio, types

class AsyncLLM:
    @classmethod
    def from_engine_args(cls, args):
        import json, os
        json.dump(args.settings, open(os.environ["ENGINE"], "w"))
        return cls()

    async def generate(self, prompt, policy, request_id):
        for count in range(1, policy.max_tokens + 1):
            await asyncio.sleep(0)
            yield types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=[0] * count)])

    def shutdown(self):
        pass
''',
}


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
