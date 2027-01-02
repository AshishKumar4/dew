"""Only a verified lowering on the intended devices may load a kept executable."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.mesh(devices=2)
def test_a_program_kept_for_one_device_runs_on_no_other(tmp_path):
    """Verify a matching device loads kept single- and multi-output programs via native
    `PlacedProgramKey` bindings while a second device or reordered device tuple builds its own."""
    import dataclasses

    from dew.nn.kernels.options import owned_program, placed, program_digest
    from dew.telemetry.compiles import Costs
    from dew.training.ahead import _BINDING_VERSION, AheadPrograms, keeping, kept

    # Multi-output lowerings carry distinct ordered `global_out_aval.<idx>` keys and never collide.
    probe = jnp.ones(4, dtype=jnp.float32)
    multi_a = program_digest(jax.jit(lambda x: (x, x.astype(jnp.float16))).lower(probe))
    multi_b = program_digest(jax.jit(lambda x: (x.astype(jnp.float16), x)).lower(probe))
    assert len(multi_a) == 64 and multi_a != multi_b
    assert placed(multi_a, (0, 1)) != placed(multi_a, (1, 0))

    first, second = jax.devices()[:2]
    values = jnp.arange(12, dtype=jnp.float32)
    with keeping() as programs:
        np.asarray(owned_program(lambda held: held * 3)(jax.device_put(values, first)))
        out_a, out_b = owned_program(lambda held: (held * 3, held + 1))(jax.device_put(values, first))
        np.asarray(out_a), np.asarray(out_b)
    saved = programs.save(tmp_path / "kept.programs")
    assert saved.kept is not None and len(saved.kept) == 2
    assert saved.kept_binding_version == _BINDING_VERSION
    assert all("@" not in key and len(key) == 64 for key in saved.kept)

    # Keyed archives of another binding format are refused as they load, never missed at every lookup.
    other = tmp_path / "other.programs"
    dataclasses.replace(saved, kept_binding_version=_BINDING_VERSION + 1).save(other)
    with pytest.raises(ValueError):
        AheadPrograms.load(other)

    with kept(tmp_path / "kept.programs"):
        for device in (first, second):
            costs = Costs()
            with costs:
                answer = owned_program(lambda held: held * 3)(jax.device_put(values, device))
                pair_a, pair_b = owned_program(lambda held: (held * 3, held + 1))(
                    jax.device_put(values, device)
                )
            assert answer.devices() == {device} and pair_a.devices() == {device}
            np.testing.assert_array_equal(np.asarray(answer), np.asarray(values) * 3)
            np.testing.assert_array_equal(np.asarray(pair_a), np.asarray(values) * 3)
            np.testing.assert_array_equal(np.asarray(pair_b), np.asarray(values) + 1)
            assert costs.totals["verified_seconds"] > 0
            assert (costs.totals["deserialized_seconds"] > 0) == (device == first)


SERVED_KEPT = """
import json
import sys

import jax
import numpy as np

from dew.nn.kernels.options import owned_program
from dew.telemetry.compiles import Compiles
from dew.training.ahead import kept, keeping

jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# The persistent cache's reads: each program served from it, and each it had none of.
events = []
jax.monitoring.register_event_listener(lambda event, **_: events.append(event))


def mixed(x):
    return jax.numpy.tanh(x @ x.T) * 2.0 + 1.0


drawn = np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / 4096
mode, path = sys.argv[1], sys.argv[2]
with Compiles(None) as compiles:
    if mode == "cache":
        out = owned_program(mixed)(drawn)
    elif mode == "keep":
        with keeping() as programs:
            out = owned_program(mixed)(drawn)
        programs.save(path)
    else:
        with kept(path):
            out = owned_program(mixed)(drawn)
print(json.dumps({"ok": bool(np.allclose(np.asarray(out), np.tanh(drawn @ drawn.T) * 2.0 + 1.0, atol=1e-5)),
                  "hits": sum(event == "/jax/compilation_cache/cache_hits" for event in events),
                  "misses": sum(event == "/jax/compilation_cache/cache_misses" for event in events),
                  "compiled": len(compiles.seconds)}))
"""
"""A CPU program, in a process of its own sharing one cache: compiled into the persistent cache (`cache`),
kept by `keeping` and saved to `path` (`keep`), or run from the file (`run`); whether it answered, how many
programs its cache served and had none of, and how many it compiled (`Compiles`)."""


def test_a_cpu_process_keeps_a_program_its_cache_serves_and_another_runs_it_compiling_nothing(tmp_path):
    """A block keeping its programs (`ahead.keeping`) reads JAX's persistent cache on a CPU as on a GPU: a
    program the cache serves is kept and saved whole, its kernels among it, and a third process handed the
    file runs it, answering as it compiled, and compiling nothing (row 20835: a CPU's served executable lost
    its kernels before JAX 0.12.2.post53, so a CPU block compiled each again, by the process's default
    backend, not the program's devices)."""
    from process_support import fresh

    path = str(tmp_path / "served.dew-aot")
    assert fresh(SERVED_KEPT, "cache", path, cache_dir=tmp_path / "cache", platforms="cpu")["ok"]
    keep = fresh(SERVED_KEPT, "keep", path, cache_dir=tmp_path / "cache", platforms="cpu")
    run = fresh(SERVED_KEPT, "run", path, cache_dir=tmp_path / "other", platforms="cpu")
    assert keep["ok"] and keep["hits"] and not keep["misses"], keep
    assert run["ok"] and not run["hits"] and not run["misses"] and not run["compiled"], run
