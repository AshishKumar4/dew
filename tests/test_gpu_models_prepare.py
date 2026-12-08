"""A GPU tier part's prepare of `tests/test_gpu_models.py`'s cells, emulated on a CPU: each arm of
`a_bf16_decoder_trains_and_serves_through_its_gpu_kernels` and `modernbert_states_in_bf16_on_the_gpu_kernels`
stated alike in the prepare and on another device's run, so the run finds what its prepare compiled (rows
11967, 11013).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = r"""
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import model_flows
import numpy as np
import test_causal_transformer as causal
import test_hf_modernbert as modernbert
import tier_wire
from arm_arithmetic import drawn_on_the_host, widened
from arm_store import _Ahead, _compile_arms, _first_draws, _stored_arm, _unlowered_arm, armed
from generation_support import node_target, node_topology
from gpu_flow import Cell, run_cells
from truths_ahead import (
    PROGRAMS,
    UNPREPARED,
    CompiledTruths,
    arm_role,
    compiled_truths,
    named,
    prepared,
)

from dew.parity_stages import staged_units
from dew.training.ahead import AheadPrograms

base, part = Path(sys.argv[1]), sys.argv[2]
cpus = jax.devices("cpu")
assert len(cpus) >= 2, f"expected >=2 cpu devices, got {cpus}"

CAUSAL_CELL = "a bf16 decoder trains on a packed batch and serves its cache through the GPU's kernels"

# 1. Real sm90 prepare of this part's GPU model cell (pattern of test_flow_cells.py): the causal decoder's, or
#    ModernBERT's beside the CPU prepare and run below; each part its own process, so each fits its group.
sm90_store = base / "sm90_store"
os.environ[model_flows.TOPOLOGY] = str(node_topology(base / "topology.bin", gpu="sm90"))
os.environ[tier_wire.PREPARE] = "1"
os.environ["PYTEST_CURRENT_TEST"] = (
    "tests/test_gpu_models.py::test_the_models_run_their_gpu_kernels_as_a_users_process_does (call)"
)
with prepared(sm90_store, stamp="a", target=node_target()):
    run_cells([Cell(CAUSAL_CELL, causal.a_bf16_decoder_trains_and_serves_through_its_gpu_kernels)]
              if part == "causal" else
              [Cell("ModernBERT's states in bf16 on its GPU kernels",
                    modernbert.modernbert_states_in_bf16_on_the_gpu_kernels)])

ro = CompiledTruths(sm90_store, prepare=False, stamp="a")
if part == "causal":
    assert ro.holds("a bf16 decoder on its GPU kernels"), "causal truths not prepared"
else:
    assert ro.holds(armed("ModernBERT bf16 states")), "ModernBERT bf16 dew arm not prepared"

# 2. Capture the cells' arms this part reads in PREPARE (cpus[0]) and RUN (cpus[1]) and prove every arm
#    has a statement and keeps the same arm_role across devices: the causal part reads the causal cell's
#    alone; ModernBERT's reads its own and the causal cell's reference arm (3. below).
captured = []

def capture(dew_fn, ref_fn, draw, label, **kw):
    captured.append((dew_fn, ref_fn, draw, label, kw))

causal.assert_as_exact = capture
modernbert.assert_as_exact = capture
cells = [causal.a_bf16_decoder_trains_and_serves_through_its_gpu_kernels]
if part == "modernbert":
    cells.append(modernbert.modernbert_states_in_bf16_on_the_gpu_kernels)

os.environ[tier_wire.PREPARE] = "1"
with jax.default_device(cpus[0]):
    for cell in cells:
        cell()
prep_causal, *prep_rest = captured

captured.clear()
os.environ.pop(tier_wire.PREPARE, None)
with jax.default_device(cpus[1]):
    for cell in cells:
        cell()
run_causal, *run_rest = captured

if part == "causal":
    c_label = prep_causal[3]
    c_dew_prep = arm_role("dew", prep_causal[0], c_label)
    c_dew_run = arm_role("dew", run_causal[0], c_label)
    assert c_dew_prep is not None, "causal dew arm has no statement"
    assert c_dew_prep == c_dew_run, f"causal dew arm_role drifted across devices: {c_dew_prep} != {c_dew_run}"

    c_ref_prep = arm_role("reference", prep_causal[1], c_label)
    c_ref_run = arm_role("reference", run_causal[1], c_label)
    assert c_ref_prep is not None, "causal reference arm has no statement"
    assert c_ref_prep == c_ref_run, (
        f"causal reference arm_role drifted across devices: {c_ref_prep}, {c_ref_run}")

    # The causal site's sm90 programs: where its prepare compiled them ahead, each arm's by the key the run
    # looks it up by, an arm this deviceless prepare lowers none of (cuDNN's launch, `selection.Unlowerable`)
    # marked compiled at run apart, by the lookup the run reads (`_stored_arm`: `_unlowered_arm`), and its
    # reference arm, portable XLA, always stored; or its site marked compiled at run whole, each arm compiled
    # on the GPU (`CompiledTruths.at_run`). Or its cell deferred whole to its run, recorded so
    # (`gpu_flow.run_cells`, `DEFERRED`), its arms' site never reached, each arm compiled on the GPU.
    c_sample = drawn_on_the_host(run_causal[2], 0)
    if not ro.holds(armed(c_label)):
        deferred = json.loads((sm90_store / tier_wire.DEFERRED).read_text())
        assert any(reason["error"].startswith(CAUSAL_CELL) for reason in deferred["reasons"]), deferred
    elif ro.at_run(armed(c_label)) is None:
        c_programs = AheadPrograms.load(ro.path(armed(c_label)) / PROGRAMS).programs
        assert ro.at_run(_unlowered_arm(armed(c_label), c_ref_run)) is None, (
            "the XLA reference arm went to run")
        for role_name in (c_dew_run, c_ref_run):
            if ro.at_run(_unlowered_arm(armed(c_label), role_name)) is None:
                assert named(role_name, c_sample) in c_programs, (
                    named(role_name, c_sample), sorted(c_programs))
    raise SystemExit(0)

(prep_mb,), (run_mb,) = prep_rest, run_rest
m_label = prep_mb[3]
m_dew_prep = arm_role("dew", prep_mb[0], m_label)
m_dew_run = arm_role("dew", run_mb[0], m_label)
assert m_dew_prep is not None, "ModernBERT dew arm has no statement"
assert m_dew_prep == m_dew_run, f"ModernBERT dew arm_role drifted across devices: {m_dew_prep} != {m_dew_run}"
c_label = prep_causal[3]
c_sample = drawn_on_the_host(run_causal[2], 0)

# Confirm ModernBERT's run-side program name matches what sm90 prepare stored.
mb_sample = drawn_on_the_host(run_mb[2], 0)
mb_programs = AheadPrograms.load(ro.path(armed(m_label)) / PROGRAMS).programs
assert named(m_dew_run, mb_sample) in mb_programs, (
    f"ModernBERT sm90 prepare missed run key {named(m_dew_run, mb_sample)} in {sorted(mb_programs)}"
)

# 3. End-to-end CPU prepare (cpus[0]) -> CPU run (cpus[1]) for causal reference arm + truth
#    and ModernBERT dew arm: hits stored executables with zero MissingTruth and zero UNPREPARED.
cpu_store = base / "cpu_store"
os.environ[tier_wire.PREPARE] = "1"
with jax.default_device(cpus[0]), compiled_truths(cpu_store, prepare=True, stamp="cpu") as store:
    _compile_arms(store, {"reference": (prep_causal[1], True)}, prep_causal[2], c_label,
                  firsts=_first_draws(prep_causal[2], range(staged_units(1)), c_label), orders=None,
                  compile=jax.jit)
    _compile_arms(store, {"dew": (prep_mb[0], False)}, prep_mb[2], m_label,
                  firsts=_first_draws(prep_mb[2], range(staged_units(1)), m_label), orders=None,
                  compile=jax.jit)

os.environ.pop(tier_wire.PREPARE, None)
with jax.default_device(cpus[1]), compiled_truths(cpu_store, prepare=False, stamp="cpu") as store:
    stored_ref = _stored_arm(store, c_label, run_causal[1], run_causal[1], "reference")
    assert isinstance(stored_ref, _Ahead), "causal reference arm ran unprepared"
    ref_out = stored_ref(*c_sample)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(ref_out))

    # Also verify float64 truth executes cleanly with the host NumPy batch/cotangent.
    with jax.enable_x64(True):
        truth_out = run_causal[4]["truth_fn"](*widened(c_sample))
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(truth_out))

    stored_mb = _stored_arm(store, m_label, run_mb[0], run_mb[0], "dew")
    assert isinstance(stored_mb, _Ahead), "ModernBERT dew arm ran unprepared"
    mb_out = stored_mb(*mb_sample)
    assert np.all(np.isfinite(np.asarray(mb_out)))

assert not (cpu_store / UNPREPARED).exists(), (cpu_store / UNPREPARED).read_text()
"""


@pytest.mark.parametrize("part", ["causal", "modernbert"])
def test_gpu_models_cells_prepare_and_match_arm_roles_across_devices(tmp_path, part):
    """Both `a_bf16_decoder_trains_and_serves_through_its_gpu_kernels` and
    `modernbert_states_in_bf16_on_the_gpu_kernels` state every arm without device sharding so prepare
    (cpu:0) and run (a distinct device) compute identical `arm_role` fingerprints with no MissingTruth.
    Each `part` prepares one cell for sm90 in its own process, ModernBERT's beside the CPU prepare and run
    of both cells' arms: one process for both took 163 s past its group's 120 (row 13134), the causal
    decoder's sm90 prepare 109 s of it."""
    flags = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2").strip()
    proc = subprocess.run(
        [sys.executable, "-c", WORKER, str(tmp_path), part],
        cwd=Path(__file__).parent,
        env={**os.environ, "XLA_FLAGS": flags},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"


CACHE_REUSE_WORKER = r"""
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import model_flows
import numpy as np
from generation_support import node_target, node_topology
from truths_ahead import PROGRAMS, SITE, CompiledTruths, compiled_truths, named

from dew.training.ahead import AheadPrograms

events = []
jax.monitoring.register_event_listener(lambda event, **_: events.append(event))

mode, store_path = sys.argv[1], Path(sys.argv[2])
shape = jax.ShapeDtypeStruct((16, 16), jnp.bfloat16)
programs = {"step": (lambda x: jnp.tanh(x @ x.T), (shape,))}
held = {"step": {"constants": (), "tree": jax.tree.structure(shape)}}

if mode == "gpu":
    os.environ[model_flows.TOPOLOGY] = str(node_topology(store_path.parent / "topology.bin", gpu="sm90"))
    target = node_target()
    with compiled_truths(store_path, prepare=True, stamp="s", target=target) as store:
        store.compile_site("cached-gpu-site", programs, held)
        store.compile_site("cached-gpu-memory-only", programs, held, at_run="deferred")
    ro = CompiledTruths(store_path, prepare=False, stamp="s")
    loaded = AheadPrograms.load(ro.path("cached-gpu-site") / PROGRAMS)
    site_doc = json.loads((ro.path("cached-gpu-site") / SITE).read_text())
    mem_doc = json.loads((ro.path("cached-gpu-memory-only") / SITE).read_text())
    print(json.dumps({
        "eligible": sum(e == "/jax/compilation_cache/compile_requests_use_cache" for e in events),
        "hits": sum(e == "/jax/compilation_cache/cache_hits" for e in events),
        "misses": sum(e == "/jax/compilation_cache/cache_misses" for e in events),
        "keys": sorted(loaded.programs),
        "has_elf": {k: b"\x7fELF" in v.executable for k, v in loaded.programs.items()},
        "trees": {k: [str(v.trees[0]), str(v.trees[1])] for k, v in loaded.programs.items()},
        "memory": site_doc["memory"],
        "at_run_memory": mem_doc["memory"],
    }))
elif mode in ("cpu-seed", "cpu-prepare", "cpu-plain"):
    def affine(x):
        return x * 2.0 + 1.0

    cpu_shape = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    placed = jax.sharding.make_single_device_sharding(jax.devices("cpu")[0])

    def counted(event):
        return sum(e == f"/jax/compilation_cache/{event}" for e in events)

    def plain():
        # The program a host prepare compiles (`CompiledTruths._compiled`), compiled as any jit is: through
        # the persistent cache.
        shape = jax.ShapeDtypeStruct(cpu_shape.shape, cpu_shape.dtype, sharding=placed)
        jax.jit(affine, out_shardings=placed).lower(shape).compile()

    # Each mode's own compile counted alone, apart from what the process compiled before it, a fresh process
    # each: a process compiles a program once, its later compiles of it served in memory.
    before = {event: counted(event) for event in ("cache_hits", "cache_misses")}
    if mode == "cpu-prepare":
        cpu_key = named("step", (cpu_shape,))
        cpu_held = {cpu_key: {"constants": (), "tree": jax.tree.structure(cpu_shape)}}
        with compiled_truths(store_path, prepare=True, stamp="s") as store:
            store.compile_site("cpu-site", {cpu_key: (affine, (cpu_shape,))}, cpu_held, host=True)
    else:
        plain()
    print(json.dumps({event: counted(event) - count for event, count in before.items()}))
else:
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    with compiled_truths(store_path, prepare=False, stamp="s") as store:
        out = store.called("cpu-site", "step", (x,))
    print(json.dumps({"ok": bool(np.array_equal(np.asarray(out), x * 2.0 + 1.0))}))
"""


def test_gpu_target_prepare_reuses_persistent_compilation_cache_and_keeps_cpu_uncached(tmp_path):
    """Compile-only GPU prepares in `truths_ahead.CompiledTruths.compile_site` read and write JAX's
    persistent compilation cache, serializing whole executables with identical memory analysis across
    processes, while CPU (`host=True`) prepares stay uncached so serialized XLA:CPU executables keep
    their kernels."""
    from process_support import fresh

    cache = tmp_path / "xla-cache"
    first = fresh(CACHE_REUSE_WORKER, "gpu", str(tmp_path / "store1"), cache_dir=cache)
    second = fresh(CACHE_REUSE_WORKER, "gpu", str(tmp_path / "store2"), cache_dir=cache)
    assert first["eligible"] >= 2 and first["misses"] >= 1, first
    assert second["eligible"] >= 2 and second["hits"] >= 2 and second["misses"] == 0, second
    assert second["keys"] == first["keys"] == ["step"]
    assert second["memory"] == first["memory"] and second["memory"]["step"]["output"] > 0
    assert second["at_run_memory"] == first["at_run_memory"]
    assert first["has_elf"] == {"step": True} and second["has_elf"] == {"step": True}
    assert second["trees"] == first["trees"]

    # Host CPU prepares remain uncached so serialized XLA:CPU executables load and run cleanly: a cache
    # holding the prepare's own program (a plain compile of it writes it) is read by none of the prepare's
    # compiles, and serves a plain compile of the program after it, each a fresh process; a fourth runs the
    # prepared executable.
    cpu_store, cpu_cache = tmp_path / "cpu-store", tmp_path / "cpu-cache"
    seeded = fresh(CACHE_REUSE_WORKER, "cpu-seed", str(cpu_store), cache_dir=cpu_cache)
    assert seeded["cache_misses"] >= 1, seeded
    prepared = fresh(CACHE_REUSE_WORKER, "cpu-prepare", str(cpu_store), cache_dir=cpu_cache)
    assert prepared == {"cache_hits": 0, "cache_misses": 0}, prepared
    assert fresh(CACHE_REUSE_WORKER, "cpu-plain", str(cpu_store), cache_dir=cpu_cache)["cache_hits"] >= 1
    assert fresh(CACHE_REUSE_WORKER, "cpu-run", str(cpu_store), cache_dir=tmp_path / "other")["ok"]

