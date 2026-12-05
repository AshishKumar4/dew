"""Scratch: one Qwen3.5-9B scoring program's lowering for an A100, unprofiled wall and then by phase (cProfile),
each in a fresh process. Prints LOWERING; fails."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

CONFIG = Path(__file__).parent / "zz_qwen35_9b_config.json"

SCRIPT = textwrap.dedent('''
    import cProfile, io, json, pstats, sys, time
    import jax, jax.numpy as jnp, numpy as np, flax.linen as nn
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    from dew.interop.hf_decoders import decoder_config, translate_config
    from dew.nn.kernels import generation
    from dew.registry import models
    mode, path = sys.argv[1], sys.argv[2]
    import collections, logging
    events = collections.Counter()
    jax.monitoring.register_event_listener(
        lambda event, **_: events.update([event]) if "lowering_cache" in event else None)
    handler = logging.StreamHandler(io.StringIO())
    logging.getLogger("jax._src.pallas.mosaic_gpu").addHandler(handler)
    logging.getLogger("jax._src.pallas.mosaic_gpu").setLevel(logging.DEBUG)
    from dew import _cache
    _cache.persist_compilations()
    profile = cProfile.Profile()
    profile.enable()
    started = time.time()
    translated = translate_config(decoder_config(json.load(open(path))))
    model = models.build("causal_transformer", **{**translated, "max_seq_len": 4096}, dtype="bfloat16")
    target = Mesh(np.asarray(generation.compile_only_gpus("sm80", 1, 40 * 2**30)).reshape(1), ("data",))
    replicated = NamedSharding(target, PartitionSpec())
    with generation.assumed("sm80"), jax.set_mesh(target):
        shapes = jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), jnp.zeros((1, 8), jnp.int32))))
        params = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(
            leaf.shape, jnp.bfloat16 if len(leaf.shape) >= 2 else leaf.dtype, sharding=replicated), shapes["params"])
        tokens = jax.ShapeDtypeStruct((1, 2048), jnp.int32, sharding=replicated)
        logits = jax.jit(lambda params, tokens: model.apply({"params": params}, tokens))
        built = time.time()
        lowered = logits.lower(params, tokens)
        done = time.time()
    profile.disable()
    out = {"mode": mode, "build_seconds": round(built - started, 1), "lower_seconds": round(done - built, 1),
           "events": dict(events), "lowering_cache_dir": jax.config.jax_pallas_lowering_cache_dir,
           "sources": __import__("os").environ.get("JAX_PALLAS_LOWERING_CACHE_SOURCES"),
           "log": handler.stream.getvalue()[-3000:]}
    if True:
        stream = io.StringIO()
        pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats("dew/|lowering|mosaic|compiler.py|pxla", 90)
        out["cumulative"] = stream.getvalue()[-14000:]
        stream = io.StringIO()
        pstats.Stats(profile, stream=stream).sort_stats("tottime").print_stats(30)
        out["tottime"] = stream.getvalue()[-6000:]
    print("LOWERING " + json.dumps(out), flush=True)
''')


def test_probe(tmp_path):
    results = []
    cache = tmp_path / "cache"
    for mode in ("cold", "warm"):
        environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(cache)}
        done = subprocess.run([sys.executable, "-c", SCRIPT, mode, str(CONFIG)], capture_output=True, text=True,
                              timeout=5400, env=environment)
        line = next((each for each in done.stdout.splitlines() if each.startswith("LOWERING ")), None)
        results.append(line or done.stderr[-3000:])
    for each in results:
        print(each)
    assert False, "probe printed"
