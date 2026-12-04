"""Scratch: where an interpreted Pallas call's warm CPU goes (the TPU launch site of test_gemm_template, a
Mosaic GPU split kernel gradient), and what each interpreter parameter costs. Prints PROBE lines; fails."""
import cProfile
import functools
import io
import json
import pstats
import time

import jax
import jax.numpy as jnp
import pytest
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.experimental.pallas import tpu as pltpu
from test_gemm_template import CASES, SIZES, _dew, _draw, _gradient_draw, _gradients

from dew.nn.kernels import generation, grouped_launch
from dew.nn.kernels.templates import mosaic_tpu
from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling


def _timed(fn, args, calls=3):
    jax.block_until_ready(fn(*args))
    start, cpu = time.perf_counter(), time.process_time()
    for _ in range(calls):
        jax.block_until_ready(fn(*args))
    return (time.perf_counter() - start) / calls, (time.process_time() - cpu) / calls


def _profiled(fn, args):
    profile = cProfile.Profile()
    profile.enable()
    jax.block_until_ready(fn(*args))
    profile.disable()
    stream = io.StringIO()
    stats = pstats.Stats(profile, stream=stream).sort_stats("tottime")
    stats.print_stats(25)
    by_file: dict = {}
    for (file, _, _), (_, calls, tottime, _, _) in stats.stats.items():
        key = file.split("site-packages/")[-1].split("/src/")[-1]
        by_file[key] = by_file.get(key, 0.0) + tottime
    top = sorted(by_file.items(), key=lambda kv: -kv[1])[:20]
    return stats.total_tt, top, stream.getvalue()[-6000:]


def _tpu_site(params):
    spec = CASES["norm and bias"]

    def drawn(seed):
        x, w, *rest = _draw(seed)
        return (x, w.astype(jnp.bfloat16), *rest)

    args = _gradient_draw(spec, drawn)(0)
    original = pltpu.InterpretParams
    mosaic_tpu.pltpu.InterpretParams = functools.partial(original, **params)
    try:
        with (generation.assumed("v5e"), jax.default_matmul_precision("default"),
              generation.chosen(grouped_matmul="mosaic")):
            fn = jax.jit(_gradients(_dew(spec, interpret_on_cpu=True)))
            wall, cpu = _timed(fn, args)
            total, top, text = _profiled(fn, args)
    finally:
        mosaic_tpu.pltpu.InterpretParams = original
    return {"wall": wall, "cpu": cpu, "profiled_python_s": total, "top_files": top}, text


def _gpu_site(params):
    sizes = jnp.asarray(SIZES)
    tiles = tiling.Tiles(64, 64, 64, 2, 1, splits=3, family='wgmma')
    rng = jax.random.split(jax.random.key(0), 2)
    rows = int(sum(SIZES))
    x = jax.random.normal(rng[0], (rows, 128), jnp.bfloat16)
    dy = jax.random.normal(rng[1], (rows, 192), jnp.bfloat16)
    interpret = plgpu.InterpretGPUParams(**{"out_of_bounds_reads": "uninitialized", **params})
    fn = jax.jit(lambda x, dy: mosaic_gpu.tgmm(x, dy, sizes, tiles=tiles, out_dtype=jnp.float32,
                                                multiprocessors=1, interpret=interpret))
    wall, cpu = _timed(fn, (x, dy))
    total, top, text = _profiled(fn, (x, dy))
    return {"wall": wall, "cpu": cpu, "profiled_python_s": total, "top_files": top}, text


@pytest.mark.parametrize("site", ["tpu", "gpu"])
def test_probe(site):
    assert grouped_launch.INTERPRETED is not None
    variants = {"default": {}, "eager_dma": {"dma_execution_mode": "eager"},
                "zero_memory": {"uninitialized_memory": "zero"}} if site == "tpu" else {
        "default": {}, "zero_memory": {"uninitialized_memory": "zero"}}
    out, texts = {}, {}
    for name, params in variants.items():
        try:
            out[name], texts[name] = (_tpu_site if site == "tpu" else _gpu_site)(params)
        except Exception as error:  # noqa: BLE001
            out[name] = {"error": repr(error)[:400]}
    print("PROBE " + json.dumps({"site": site, **out}))
    print("PROFILE " + texts.get("default", "")[-5000:].replace("\n", " | "))
    assert False, "probe printed"
