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
