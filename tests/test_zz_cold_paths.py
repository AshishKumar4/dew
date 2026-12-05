"""Scratch: one Qwen3.5-9B scoring program (1×2048) for a compile-only A100, cold (a fresh cache each), by the
path a user takes: its parameters' shapes from an abstract init under the A100 (`assumed`) or under none
(`plain`, no GPU to certify for), and its program lowered by `jax.jit` or Dew's compile point (`dew`: `options.
jit`). Main-thread stack samples every 10 ms attribute each phase. Prints COLD; fails."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

CONFIG = Path(__file__).parent / "zz_qwen35_9b_config.json"

SCRIPT = textwrap.dedent('''
    import collections, contextlib, json, sys, threading, time
    import jax, jax.numpy as jnp, numpy as np, flax.linen as nn
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from dew import _cache
    from dew.interop.hf_decoders import decoder_config, translate_config
    from dew.nn.kernels import generation, options
    from dew.registry import models
    init_mode, lower_mode, path = sys.argv[1], sys.argv[2], sys.argv[3]
    _cache.persist_compilations()
    CATEGORIES = {
        "mosaic_lowering": ("pallas/mosaic_gpu/lowering.py", "experimental/mosaic/gpu/"),
        "xla_compile": ("jax/_src/compiler.py",),
        "certify_lowering": ("templates/report.py:_lowered_launch",),
        "certify": ("templates/report.py:certified",),
        "aside_wait": ("templates/report.py:_settled_aside", "templates/report.py:lowered_aside"),
        "derive": ("templates/base.py:derived",),
        "selection": ("kernels/selection.py",),
    }
    samples, total, phase = collections.Counter(), collections.Counter(), ["build"]
    main, sampling = threading.main_thread().ident, [True]
    def sample():
        while sampling[0]:
            frame = sys._current_frames().get(main)
            names = set()
            while frame is not None:
                names.add(f"{frame.f_code.co_filename}:{frame.f_code.co_name}")
                frame = frame.f_back
            total[phase[0]] += 1
            for category, marks in CATEGORIES.items():
                if any(mark in name for name in names for mark in marks):
                    samples[(phase[0], category)] += 1
            time.sleep(0.01)
    threading.Thread(target=sample, daemon=True).start()
    started = time.time()
    translated = translate_config(decoder_config(json.load(open(path))))
    model = models.build("causal_transformer", **{**translated, "max_seq_len": 4096}, dtype="bfloat16")
    target = Mesh(np.asarray(generation.compile_only_gpus("sm80", 1, 40 * 2**30)).reshape(1), ("data",))
    replicated = NamedSharding(target, PartitionSpec())
    init = lambda: nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32)))
    if init_mode == "assumed":
        with generation.assumed("sm80"), jax.set_mesh(target):
            shapes = jax.eval_shape(init)
    elif init_mode == "drawn":
        from dew.interop.drawn import initialized
        with generation.assumed("sm80"), jax.set_mesh(target):
            shapes = {"params": jax.eval_shape(lambda: initialized(model, jax.random.key(0)))["params"]}
    else:
        shapes = jax.eval_shape(init)
    built = time.time()
    phase[0] = "lower"
    with generation.assumed("sm80"), jax.set_mesh(target):
        params = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
            leaf.shape, jnp.bfloat16 if len(leaf.shape) >= 2 else leaf.dtype, sharding=replicated), shapes["params"])
        tokens = jax.ShapeDtypeStruct((1, 2048), jnp.int32, sharding=replicated)
        logits = lambda params, tokens: model.apply({"params": params}, tokens)
        program = jax.jit(logits) if lower_mode == "jax" else options.jit(logits)
        program.lower(params, tokens)
    done = time.time()
    sampling[0] = False
    spans = {"build": built - started, "lower": done - built}
    print("COLD " + json.dumps({"init": init_mode, "lower_mode": lower_mode, "build_seconds": round(spans["build"], 1),
                                "lower_seconds": round(spans["lower"], 1),
                                "samples": {f"{stage}:{category}": round(count / max(total[stage], 1) * spans[stage], 1)
                                            for (stage, category), count in sorted(samples.items())}}), flush=True)
''')


@pytest.mark.parametrize(("init", "lower"), [("assumed", "jax"), ("plain", "jax"), ("plain", "dew"), ("drawn", "dew")])
def test_probe(tmp_path, init, lower):
    environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache")}
    done = subprocess.run([sys.executable, "-c", SCRIPT, init, lower, str(CONFIG)], capture_output=True, text=True,
                          timeout=5400, env=environment)
    line = next((each for each in done.stdout.splitlines() if each.startswith("COLD ")), None)
    print(line or done.stderr[-3000:])
    assert False, "probe printed"
