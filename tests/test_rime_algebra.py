"""Dew's programs through Rime's algebra engine: traced regions priced and rewritten, their proofs, and the
store that keeps their derivations. What the engine does with no traced program (its rewrites' proofs, the
calls it refuses, its verdict files) Rime's own suite holds (`AshishKumar4/rime`, `tests/`)."""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime as _rime
from jax.core import ShapedArray
from jax.extend.core import Primitive

from dew import algebra
from dew._rime import cost, facts as rime_facts, op_work, pricing, terms
from dew._rime.algebra import Affine, Chunk, Term, Token, TypedJobBuilder, decode_checked_dag, func_id, rel_id
from dew.algebra import derive, engine, extract, linear_scan, rules, stored
from dew.nn import activations
from dew.nn.kernels import setting


def _pattern(name: str, sort: str = "Term") -> dict:
    return {"kind": "var", "name": name, "sort": sort}


def _negated(operand: dict, params: dict) -> dict:
    return {"kind": "call", "op": "TermUnary", "args": [operand, {"kind": "str", "value": "neg"}, params]}


def _rewrite(left: dict, right: dict) -> dict:
    return {"kind": "rewrite", "lhs": left, "rhs": right, "when": []}


def test_a_stored_derivation_reads_back_under_its_own_name_alone():
    """A derivation's record, framed for its name, reads back whole; under another name, or with a bit
    changed, it is torn."""
    name, record = "a" * 40, {"format": stored.FORMAT, "ok": True}
    framed = stored._framed(name, record)
    assert stored._record(name, framed) == record
    for held, raw in (("b" * 40, framed), (name, framed[:-1] + bytes([framed[-1] ^ 1]))):
        with pytest.raises(stored.Torn):
            stored._record(held, raw)


def test_native_algebra_exact_milp_shared_choice_and_schedule_fidelity():
    """Shared-choice extraction agrees bit-for-bit on full reachable `Work` across greedy, B&B,
    and in-process HiGHS MILP (`exact_step_budget=0`)."""
    def shared_expr(a, b, c):
        # Shared subexpression `(a * c) + (b * c)` with a second consumer reusing `(a * c)`
        # creates a genuine shared-DAG tradeoff under `linear` distributivity.
        prod_ac = a * c
        return prod_ac + (b * c), prod_ac + c

    closed = jax.make_jaxpr(shared_expr)(
        *(jax.ShapeDtypeStruct((32, 32), jnp.float32) for _ in range(3))
    )
    region = terms.region(closed, {0: 4.0, 1: 4.0, 2: 4.0})
    target_h100 = setting.target("sm90")
    builder = TypedJobBuilder()
    _, roots = pricing.emit_bundle(builder, region, root_name="main")
    leaves, params = cost.region_payload(region, target_h100)
    literals, expected = cost.region_contract(region, roots=roots)
    nodes, seeds, root_refs = builder.build()

    unchecked = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_refs, region.equations, region.depth, ["identities", "linear"],
        target_h100, "fused", leaves, params, root_name="main",
        exact=False, checked=False, exact_step_budget=50_000,
        literals=literals, expected_roots=expected,
    )
    assert unchecked["certified_global"] is False
    assert unchecked["solver_within_tol"] is False
    greedy = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_refs, region.equations, region.depth, ["identities", "linear"],
        target_h100, "fused", leaves, params, root_name="main",
        exact=False, checked=True, exact_step_budget=50_000,
        literals=literals, expected_roots=expected,
    )
    bnb = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_refs, region.equations, region.depth, ["identities", "linear"],
        target_h100, "fused", leaves, params, root_name="main",
        exact=True, exact_step_budget=50_000,
        literals=literals, expected_roots=expected,
    )
    milp = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_refs, region.equations, region.depth, ["identities", "linear"],
        target_h100, "fused", leaves, params, root_name="main",
        exact=True, exact_step_budget=0,
        literals=literals, expected_roots=expected,
    )
    checked_milp = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, root_refs, region.equations, region.depth, ["identities", "linear"],
        target_h100, "fused", leaves, params, root_name="main",
        exact=False, checked=True, exact_step_budget=0,
        literals=literals, expected_roots=expected,
    )
    assert bnb["certified_global"] is True and milp["certified_global"] is True
    assert milp["verdict_telemetry"]["solved"] >= 1
    assert checked_milp["verdict_telemetry"]["solved"] >= 1

    node_bnb, levels_bnb, work_bnb, _, _ = extract.resolve_native_outcome(bnb)
    node_milp, levels_milp, work_milp, _, _ = extract.resolve_native_outcome(milp)
    node_chk, _, work_chk, _, _ = extract.resolve_native_outcome(checked_milp)
    assert node_bnb is not None and node_milp is not None and node_chk is not None
    assert float(levels_bnb[0]["valued"]) == float(levels_milp[0]["valued"])
    assert work_bnb == work_milp
    assert work_chk == greedy["total_work"]


def test_native_algebra_product_work_sums_rules_and_scan_schedule(monkeypatch):
    """Native product work (incl. 1-byte/4-bit dtypes), sums planning, runtime rules, and scan schedule."""
    target_h100 = setting.target("sm90")
    target_a100 = setting.target("sm80")
    pw_f32 = op_work.product_work(64, 128, 64, on=target_h100)
    assert pw_f32.operations == 64 * 128 * 64
    pw_bf16 = op_work.product_work(64, 128, 64, dtype=jnp.bfloat16, on=target_h100)
    assert pw_bf16.flops > 0.0
    pw_int4 = op_work.product_work(1, 1, 1, dtype=jnp.int4, on=target_h100)
    assert pw_int4.kept_bytes == 2.0
    pw_e8m0 = _rime.algebra_product_work(
        1, 1, 1, 1, "float8_e8m0fnu", [], asks_default=True, dot_arith=None, target=target_h100
    )
    assert pw_e8m0.kept_bytes == 2.0
    planned = pricing.sums_plan((((1,), (0,)), ((), ())), (16, 32), (32, 8))
    assert (
        planned.extent == (16, 32, 8)
        and planned.axes == (1,)
        and planned.spreads == ((0, 1), (1, 2))
        and planned.laid is None
    )
    # Behavioral witness for runtime-compiled rules: double negation splices when enabled,
    # and stays untouched when omitted.
    def double_neg(x):
        return jax.lax.neg(jax.lax.neg(x))

    x_var, p_var = _pattern("x"), _pattern("p", "i64")
    runtime_rs = rules.Rules.declared(
        "test_runtime_compile",
        "exact",
        (rules.RuleFamily("double neg", (_rewrite(_negated(_negated(x_var, p_var), p_var), x_var),),
                          (double_neg, lambda x: x, rules.Drawn(((4,),)))),),
        "test",
    )
    with monkeypatch.context() as scope:
        scope.setattr(rules, "RULES", rules.RULES.copy())
        rules.register(runtime_rs)
        _, runtime = engine.split_native_rulesets(rules.admitted(accurate=True))
    neg_region, _, neg_leaves, neg_params, neg_lits, neg_exp, nn, ns, nr = _pack_traced_region(
        double_neg,
        (jax.ShapeDtypeStruct((16,), jnp.float32),),
        target_h100,
    )
    without_rt = _rime.native_algebra_saturate_and_extract(
        nn, ns, nr, neg_region.equations, neg_region.depth, [], target_h100, "fused",
        neg_leaves, neg_params, root_name="main", literals=neg_lits, expected_roots=neg_exp,
    )
    with_rt = _rime.native_algebra_saturate_and_extract(
        nn, ns, nr, neg_region.equations, neg_region.depth, [], target_h100, "fused",
        neg_leaves, neg_params, root_name="main", literals=neg_lits, expected_roots=neg_exp,
        extra_rulesets=runtime,
    )
    assert decode_checked_dag(without_rt["dag"]) != Term.bundle((Term.leaf(0),))
    assert decode_checked_dag(with_rt["dag"]) == Term.bundle((Term.leaf(0),))

    # `linear_scan.derive` uses `schedule.facts` (never ambient target) and rejects unknown Schedule types.
    extents = linear_scan.Extents(tokens=64, keys=32, values=32, decay_keys=1)
    form_h100 = linear_scan.derive(
        extents, corrects=True, schedule=rime_facts.Fused(target_h100), precision=None,
        saturation=algebra.SATURATION, checked=True,
    )
    form_a100 = linear_scan.derive(
        extents, corrects=True, schedule=rime_facts.Fused(target_a100), precision=None,
        saturation=algebra.SATURATION, checked=True,
    )
    assert form_h100.price.value > 0.0 and np.isfinite(form_h100.price.value)
    assert form_h100.price.value != form_a100.price.value
    with pytest.raises(TypeError):
        cost.schedule_name(object())


def _pack_traced_region(fn, avals, target):
    closed = jax.make_jaxpr(fn)(*avals)
    reg = terms.region(closed)
    tb = TypedJobBuilder()
    _, roots = pricing.emit_bundle(tb, reg, root_name="main")
    leaves, params = cost.region_payload(reg, target)
    lits, exp = cost.region_contract(reg, roots=roots)
    nodes, seeds, root_bindings = tb.build()
    return reg, roots, leaves, params, lits, exp, nodes, seeds, root_bindings


_LINUX_GIL_FIFO_CHILD = """
import fcntl
import os
import pickle
import sys
import threading

import rime as _rime

from dew._rime.algebra import decode_checked_dag
from dew.nn.kernels import targets

with open(sys.argv[1], "rb") as fh:
    (
        nodes, seeds, root_bindings, eqs, depth, leaves, params, lits, exp,
        admitted, target_gen, device_kind, fifo_path,
    ) = pickle.load(fh)

target = targets.sku_target(device_kind) or targets.TARGETS[target_gen]
os.mkfifo(fifo_path)
read_chunk = 256
fd_r = os.open(fifo_path, os.O_RDONLY | os.O_NONBLOCK)
fd_pin: int | None = os.open(fifo_path, os.O_WRONLY)
f_setpipe_sz = getattr(fcntl, "F_SETPIPE_SZ", 1031)
f_getpipe_sz = getattr(fcntl, "F_GETPIPE_SZ", 1032)
fcntl.fcntl(fd_r, f_setpipe_sz, 4096)
pipe_cap = int(fcntl.fcntl(fd_r, f_getpipe_sz))
os.set_blocking(fd_r, True)

done = threading.Event()
worker_out: list[dict[str, object]] = []
worker_errors: list[BaseException] = []


def _bg_exact_extract() -> None:
    global fd_pin
    try:
        worker_out.append(
            _rime.native_algebra_saturate_and_extract(
                nodes, seeds, root_bindings, eqs, depth, admitted, target, "carry",
                leaves, params, root_name="main", exact=True, exact_step_budget=0,
                also_extract_stable=True, literals=lits, expected_roots=exp,
                oracle_options=[("output_flag", True), ("log_file", fifo_path)],
            )
        )
    except BaseException as exc:
        worker_errors.append(exc)
    finally:
        done.set()
        if fd_pin is not None:
            os.close(fd_pin)
            fd_pin = None


worker = threading.Thread(target=_bg_exact_extract)
total_bytes = 0
mid_call_bytes = 0
try:
    worker.start()
    while True:
        chunk = os.read(fd_r, read_chunk)
        if not chunk:
            break
        total_bytes += len(chunk)
        if not done.is_set():
            mid_call_bytes += len(chunk)
finally:
    os.close(fd_r)

worker.join()
assert not worker_errors, worker_errors
assert len(worker_out) == 1
assert decode_checked_dag(worker_out[0]["dag"]) is not None
assert total_bytes > pipe_cap + read_chunk and mid_call_bytes > 0, (
    f"FIFO backpressure did not exceed pipe capacity ({pipe_cap}+{read_chunk}): "
    f"total={total_bytes}, mid_call={mid_call_bytes}"
)
"""


def _assert_gil_detach_overlap(job, admitted, target, tmp_path):
    """Supervises the Linux 4096-byte FIFO kernel backpressure GIL-detach witness in a terminable
    child with a hard parent deadline so any GIL deadlock or pre-write stall fails boundedly."""
    import pickle
    import subprocess

    nodes, seeds, root_bindings, eqs, depth, leaves, params, lits, exp = job
    fifo_path = tmp_path / "highs_gil_handshake.fifo"
    payload_path = tmp_path / "gil_handshake_payload.pkl"
    payload_path.write_bytes(
        pickle.dumps((
            nodes, seeds, root_bindings, eqs, depth, leaves, params, lits, exp,
            admitted, target.generation, target.device_kind, str(fifo_path),
        ))
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _LINUX_GIL_FIFO_CHILD, str(payload_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=15.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(
            "bounded GIL-detach child exceeded 15s parent deadline "
            f"(GIL held across native HiGHS FIFO backpressure or worker stalled):\n{out}\n{err}"
        )
    assert proc.returncode == 0, (
        f"GIL-detach child failed (rc={proc.returncode}):\nstdout:\n{stdout}\nstderr:\n{stderr}"
    )


def test_proofs_nan_guard_norm_track_and_primitive_identity():
    """Unsound NaN guards and name-colliding foreign primitives stay opaque; deep `jax.jit` and
    sound `jax.lax` transfers propagate cleanly in Rust."""
    def _nan_guard(op):
        def _guarded(x):
            t = op(x)
            d = t - jnp.float32(1.0)
            return jax.lax.select_n(d != d, jnp.ones_like(t), t)

        return _guarded

    # Exact counterexample from review: `t = sqrt(x), d = t - 1, select_n(d != d, 1, t)` returns NaN at x=-1.
    unsound_guard = _nan_guard(jnp.sqrt)

    bad_out = unsound_guard(jnp.asarray([-1.0, 4.0], jnp.float32))
    assert bool(np.isnan(np.asarray(bad_out)[0]))
    closed_bad = jax.make_jaxpr(unsound_guard)(jax.ShapeDtypeStruct((2,), jnp.float32))
    _, apart_bad = terms.proven(closed_bad.jaxpr, deep=True)
    out_apart = apart_bad[closed_bad.jaxpr.outvars[0]]
    assert not out_apart.number
    assert not out_apart.finite

    # Composed counterexample: `t = sqrt(x); y = t * rsqrt(sum(t^2) + 1); select(d != d, 1, y)`.
    # Produces NaN at negative x, so `NormTrack` MUST NOT manufacture finiteness/unit_norm on `y`
    # and downstream `nan_guard_apart` MUST NOT trust `y` as a proven number!
    def composed_sqrt_norm_guard(x):
        t = jnp.sqrt(x)
        y = t * jax.lax.rsqrt(jnp.sum(t * t, axis=-1, keepdims=True) + jnp.float32(1.0))
        d = y - jnp.float32(1.0)
        return jax.lax.select_n(d != d, jnp.ones_like(y), y)

    bad_norm_out = composed_sqrt_norm_guard(jnp.asarray([[-1.0, 4.0]], jnp.float32))
    assert bool(np.isnan(np.asarray(bad_norm_out)[0, 0]))
    closed_comp = jax.make_jaxpr(composed_sqrt_norm_guard)(jax.ShapeDtypeStruct((1, 2), jnp.float32))
    _, apart_comp = terms.proven(closed_comp.jaxpr, deep=True)
    comp_apart = apart_comp[closed_comp.jaxpr.outvars[0]]
    assert not comp_apart.unit_norm and not comp_apart.finite and not comp_apart.number

    # Positive control + depth-8 nested `jax.jit` propagation (no silent depth-6 cutoff!) +
    # widening `bf16 -> f32` L2 normalization still proves `unit_norm` & `finite`.
    def unit_norm_inner(x):
        wide = x.astype(jnp.float32)
        denom = jax.lax.rsqrt(jnp.sum(wide * wide, axis=-1, keepdims=True) + jnp.float32(1e-6))
        return (wide * denom).astype(x.dtype)

    nested_fn = unit_norm_inner
    for _ in range(8):
        nested_fn = jax.jit(nested_fn)
    closed_deep = jax.make_jaxpr(nested_fn)(jax.ShapeDtypeStruct((2, 4), jnp.bfloat16))
    _, apart_deep = terms.proven(closed_deep.jaxpr, deep=True)
    deep_apart = apart_deep[closed_deep.jaxpr.outvars[0]]
    assert deep_apart.unit_norm and deep_apart.finite and deep_apart.number

    # Positive witness: when BOTH operands of `u - v` are proven numbers and one is finite, transfer refines
    # `select_n(d != d, 1, exp(x))` from non-finite `exp(x)` to `finite=True` because `d` is provably non-NaN.
    sound_guard = _nan_guard(jnp.exp)

    closed_good = jax.make_jaxpr(sound_guard)(jax.ShapeDtypeStruct((2,), jnp.float32))
    _, apart_good = terms.proven(closed_good.jaxpr, deep=True)
    good_apart = apart_good[closed_good.jaxpr.outvars[0]]
    assert good_apart.number and good_apart.finite

    # Foreign primitive with a colliding name ("slice") computing `sqrt` MUST stay opaque (never
    # inherit finiteness from `jax.lax.slice_p` by string name!), while real `jax.lax.slice` does.
    foreign_slice_p = Primitive("slice")
    foreign_slice_p.def_impl(lambda x: jnp.sqrt(x))
    foreign_slice_p.def_abstract_eval(lambda x: ShapedArray(x.shape, x.dtype))

    def uses_foreign_slice(x):
        return foreign_slice_p.bind(jnp.tanh(x))

    assert bool(np.isnan(np.asarray(uses_foreign_slice(jnp.asarray([-1.0, 4.0], jnp.float32)))[0]))
    closed_foreign = jax.make_jaxpr(uses_foreign_slice)(jax.ShapeDtypeStruct((2,), jnp.float32))
    _, apart_foreign = terms.proven(closed_foreign.jaxpr, deep=True)
    foreign_var = closed_foreign.jaxpr.outvars[0]
    assert foreign_var not in apart_foreign
    foreign_out = apart_foreign.get(foreign_var, _rime.ALGEBRA_NOWHERE)
    assert not foreign_out.finite and not foreign_out.number

    closed_real_slice = jax.make_jaxpr(lambda x: jax.lax.slice(jnp.tanh(x), (0,), (2,)))(
        jax.ShapeDtypeStruct((4,), jnp.float32)
    )
    _, apart_real_slice = terms.proven(closed_real_slice.jaxpr, deep=True)
    real_slice_out = apart_real_slice[closed_real_slice.jaxpr.outvars[0]]
    assert real_slice_out.finite and real_slice_out.number


def test_typed_prng_key_and_float0_cotangent_boundaries():
    """Typed PRNG keys (`jax.random.key`) and symbolic `float0` cotangents flow cleanly with
    exact physical byte widths and `NOWHERE` proofs."""
    # Typed PRNG key (`jax.random.key`) flows cleanly through `region`, `region_payload`, and `priced`.
    def stochastic(key, x):
        noise = jax.random.normal(key, x.shape, dtype=jnp.float32)
        return (x * jnp.float32(2.0)) + noise

    key0 = jax.random.key(0)
    x0 = jnp.ones((8, 8), jnp.float32)
    closed_rng = jax.make_jaxpr(stochastic)(key0, x0)
    region_rng = terms.region(closed_rng)
    target = setting.target("sm90")
    leaves_rng, _ = cost.region_payload(region_rng, target)
    assert leaves_rng[0]["dtype"].startswith("prng_key:")
    assert leaves_rng[0]["itemsize"] == 8
    priced_rng = pricing.priced(closed_rng, target)
    assert np.isfinite(priced_rng.value)

    # Symbolic `float0` input leaf & mixed-integer VJP cotangent flow cleanly with 0 bytes and `NOWHERE`.
    closed_f0_in = jax.make_jaxpr(lambda a, z: a + jnp.float32(1.0))(
        jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((4,), jax.dtypes.float0)
    )
    region_f0 = terms.region(closed_f0_in)
    leaves_f0, _ = cost.region_payload(region_f0, target)
    assert leaves_f0[1]["dtype"] == "float0" and leaves_f0[1]["itemsize"] == 0
    priced_f0 = pricing.priced(closed_f0_in, target)
    assert np.isfinite(priced_f0.value)
    assert terms.input_proof(1.0, jax.dtypes.float0) == (None, _rime.ALGEBRA_NOWHERE)

    def mixed_vjp_cotangent(x, indices, ct_out):
        _, vjp_fn = jax.vjp(lambda a, i: a + i.astype(jnp.float32), x, indices)
        return vjp_fn(ct_out)

    closed_vjp = jax.make_jaxpr(mixed_vjp_cotangent)(
        jnp.ones((4,), jnp.float32), jnp.arange(4, dtype=jnp.int32), jnp.ones((4,), jnp.float32)
    )
    out_aval = closed_vjp.jaxpr.outvars[1].aval
    assert isinstance(out_aval, ShapedArray) and out_aval.dtype == jax.dtypes.float0
    assert terms.analyze(closed_vjp) is not None


def test_a_lag_term_deeper_than_pythons_recursion_is_read_whole():
    """A region whose output is a chain of terms past Python's recursion limit crosses to the engine whole."""
    region = terms.region(jax.make_jaxpr(lambda x: jnp.sum(x, axis=-1))(
        jax.ShapeDtypeStruct((4,), jnp.float32)))
    deep: Term = Term.leaf(0)
    for _ in range(sys.getrecursionlimit() + 200):
        deep = deep.unary("neg", 0)
    region.outputs = [deep]
    assert derive._lag_cancels(region, (), 1.0) is True


def test_gelu_exact_tangent_stays_finite_at_float32_extremes():
    """Generated `gelu_exact` tangent stays finite (slopes 1.0 and 0.0, never NaN) at `±FLT_MAX`."""
    fmax = float(np.finfo(np.float32).max)
    x = jnp.asarray([fmax, -fmax, 0.0, 100.0, -100.0], jnp.float32)
    dx = jnp.ones_like(x)
    y, dy = jax.jvp(activations.exact_gelu, (x,), (dx,))
    y_np = np.asarray(y)
    dy_np = np.asarray(dy)
    assert np.all(np.isfinite(y_np)), y_np
    assert np.all(np.isfinite(dy_np)), dy_np
    assert float(dy_np[0]) == 1.0
    assert float(dy_np[1]) == 0.0
    assert float(dy_np[2]) == 0.5


def test_a_float_raised_to_an_integer_prices():
    """`jax.lax.pow` of a float by an integer, whose operands' dtypes differ, prices as it is traced."""
    closed = jax.make_jaxpr(jax.lax.pow)(ShapedArray((4, 8), jnp.float32), ShapedArray((4, 8), jnp.int32))
    assert np.isfinite(pricing.priced(closed, setting.target("sm90")).value)


def test_fp6_proof_lowering_runtime_rule_typecheck_and_catalogue_ownership(tmp_path):
    """Covers FP6 (`float6_e2m3fn`/`float6_e3m2fn`) proof/lowering, runtime rule schema checking,
    and catalogue ownership decoupling from legacy framed-JSON entries."""
    import hashlib
    import json
    import sys
    from pathlib import Path

    import dew
    from dew import _files

    # 1. FP6 dtypes lower cleanly through public `dew.jit` widened FP32 reductions without proof refusal.
    for dt in (jnp.float6_e2m3fn, jnp.float6_e3m2fn):
        fn = dew.jit(lambda x: jnp.sum(x.astype(jnp.float32), axis=-1))
        xs = jnp.ones((4, 8), dtype=dt)
        out = fn(xs)
        assert out.shape == (4,) and out.dtype == jnp.float32
        assert np.array_equal(np.asarray(out), np.full((4,), 8.0, dtype=np.float32))

    # 2. Runtime rule compiler checks its variables' declared sorts and rejects unbound RHS vars.
    x_int, y_term, p_term = _pattern("x", "i64"), _pattern("y"), _pattern("p")
    with pytest.raises(ValueError):
        rules.Rules.declared(
            "bad_sort_rule", "exact",
            (rules.RuleFamily("bad sort", (_rewrite(_negated(x_int, p_term), x_int),),
                              rules.Drawn(((4,),))),),
            "test",
        )
    with pytest.raises(ValueError):
        rules.Rules.declared(
            "bad_unbound_rule", "exact",
            (rules.RuleFamily("unbound", (_rewrite(_pattern("a"), y_term),),
                              rules.Drawn(((4,),))),),
            "test",
        )

    # 3. `derived_catalogue._foreign` accepts legacy BLAKE2b framed JSON and manifest-owned entries,
    #    while still refusing foreign files.
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import derived_catalogue

    cat_dir = tmp_path / "derived"
    cat_dir.mkdir()
    key = "a" * 40
    body = json.dumps({"format": 1, "forms": []}, sort_keys=True)
    digest = hashlib.blake2b(f"{key}\n{body}".encode(), digest_size=20).hexdigest()
    (cat_dir / f"{key}.json").write_text(f"{digest}\n{body}", encoding="utf-8")
    held = {Path(f"{key}.json"): "file"}
    assert derived_catalogue._foreign({}, held, cat_dir) == set()

    (cat_dir / "notes.txt").write_text("user file", encoding="utf-8")
    held_with_foreign = {**held, Path("notes.txt"): "file"}
    assert derived_catalogue._foreign({}, held_with_foreign, cat_dir) == {Path("notes.txt")}
    with pytest.raises(FileExistsError), _files.swapped(cat_dir, derived_catalogue._foreign):
        pass


def _assert_native_scan_and_session(target) -> None:
    from dew.nn.precision_values import dtype_lossless_in

    # Scan token affine recognition via `TypedJobBuilder.bind_form_of` (FormOf excluded from CheckedDag).
    tok_update = Token.scalar(Token.exp(Token.value(0))).times(Token.state()).plus(
        Token.column(Token.value(1)).times(Token.row(Token.value(2)))
    )
    tok_read = Token.read(Token.value(3), Token.state())
    tb_tok = TypedJobBuilder()
    tb_tok.emit_root("update", tb_tok.bind_form_of(tok_update))
    tb_tok.emit_root("readout", tb_tok.bind_form_of(tok_read))
    tn, ts, tr = tb_tok.build()
    tok_res = _rime.native_algebra_derive_scan_token(
        coupled=False, nodes=tn, seeds=ts, roots=tr, chain_depth=4, root_names=["update", "readout"],
    )
    assert tok_res["dags"][0] is not None and tok_res["dags"][1] is not None
    assert isinstance(decode_checked_dag(tok_res["dags"][0]), Affine)
    assert isinstance(decode_checked_dag(tok_res["dags"][1]), Affine)

    # Scan chunk derivation.
    extents = linear_scan.Extents(tokens=64, keys=32, values=32, decay_keys=1)
    chunk_loop = Chunk.plain(Chunk.token("U"))
    chunk_root = Chunk.pair(chunk_loop.outputs(), chunk_loop.state())
    tb_ch = TypedJobBuilder()
    tb_ch.emit_root("root", chunk_root)
    for val_node, (rows, cols) in linear_scan._leaf_shapes(extents).items():
        tb_ch.emit_set("rows_of", (val_node,), rows)
        tb_ch.emit_set("columns_of", (val_node,), cols)
    cn, cs, cr = tb_ch.build()
    ch_res = _rime.native_algebra_derive_scan_chunk(
        corrects=False, values_read=False, apart=0, across=False, before=False, erased=False,
        tokens=64, keys=32, values=32, decay_keys=1, readout_stride=1,
        target=target, schedule="fused", precision_names=["default"], asks_default=True,
        dot_arith=None, nodes=cn, seeds=cs, roots=cr, root_depth=4,
    )
    assert isinstance(decode_checked_dag(ch_res["dag"]), Chunk)
    assert ch_res["critical_work"].operations > 0.0 and ch_res["critical_work"].exponentials > 0.0

    # Unified lossless dtype containment matches Rust `DtypeInfo::lossless_in` (incl. FP8/FP6/complex).
    lossless_cases = (
        (jnp.bfloat16, jnp.float32, True),
        (jnp.float16, jnp.bfloat16, False),
        (jnp.float6_e2m3fn, jnp.float32, True),
        (jnp.float6_e3m2fn, jnp.float16, True),
        (jnp.float32, jnp.complex64, True),
        (jnp.complex64, jnp.float32, False),
        (jnp.int16, jnp.float32, False),
        (jnp.int32, jnp.int32, True),
    )
    for src_dt, dst_dt, expected in lossless_cases:
        assert dtype_lossless_in(src_dt, dst_dt) is expected

    # Interactive `RimeNativeSession` delta ingestion and O(1) queries.
    with _rime.RimeNativeSession() as sess:
        tb_s = TypedJobBuilder()
        x = Term.leaf(0)
        x_id = tb_s.bind(x)
        tb_s.emit_set("walked", (x,), 1)
        tb_s.emit_relation("local", x)
        dn, ds, dr = tb_s.take_delta()
        sess.ingest_delta(dn, ds, dr)
        assert sess.check_rel(rel_id("local"), [x_id]) is True
        assert sess.has_func(func_id("walked"), [x_id]) is True
        assert sess.lookup_i64(func_id("walked"), [x_id]) == 1
        assert sess.node_count() > 0


def test_native_egraph_end_to_end_pipeline_and_gil_detach(tmp_path):
    """End-to-end behavioral verification of native `TypedJobBuilder`, `RimeNativeSession`,
    `decode_checked_dag`, scan token/chunk derivation, unified lossless-cast table, and GIL detach."""
    target = setting.target("sm90")
    admitted = [rs.name for rs in rules.admitted(accurate=False)]

    # 1. Real traced JAX regions: logsumexp stability + dot distributivity + RMSNorm-style reduce.
    workloads = [
        (
            "logsumexp",
            lambda x: jnp.log(jnp.sum(jnp.exp(x), axis=-1)),
            (ShapedArray((16, 64), jnp.float32),),
        ),
        (
            "dot_distrib",
            lambda a, b, c: (a @ c) + (b @ c),
            (
                ShapedArray((32, 64), jnp.bfloat16),
                ShapedArray((32, 64), jnp.bfloat16),
                ShapedArray((64, 32), jnp.bfloat16),
            ),
        ),
        (
            "rmsnorm",
            lambda x, w: x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w,
            (ShapedArray((16, 64), jnp.float32), ShapedArray((64,), jnp.float32)),
        ),
    ]
    built_jobs = []
    for _label, fn, avals in workloads:
        reg, roots, leaves, params, lits, exp, n_nodes, n_seeds, n_roots = _pack_traced_region(
            fn, avals, target
        )
        out = _rime.native_algebra_saturate_and_extract(
            n_nodes, n_seeds, n_roots, reg.equations, reg.depth, admitted, target,
            "fused", leaves, params, root_name="main", compute_before=True,
            also_extract_stable=True, per_root_variants=4, literals=lits, expected_roots=exp,
        )
        assert decode_checked_dag(out["dag"]) is not None
        assert out["total_cost"][0]["valued"] > 0.0
        assert out["before_cost"] is not None
        assert out["total_cost"][0]["valued"] <= out["before_cost"][0]["valued"]
        assert len(out["per_root_variants"]) == len(roots)
        p_nat = _rime.native_algebra_price_traced_region(
            n_nodes, n_seeds, n_roots, target, "fused", leaves, params, root_name="main",
            literals=lits, expected_roots=exp,
        )
        assert p_nat["cost"][0]["valued"] == out["before_cost"][0]["valued"]
        built_jobs.append((n_nodes, n_seeds, n_roots, reg.equations, reg.depth, leaves, params, lits, exp))

    # 2. Equivalence checking (bounded distributivity `a*c + b*c == (a+b)*c`, vs distinct `a`).
    closed_eq = jax.make_jaxpr(lambda a, b, c: ((a * c) + (b * c), (a + b) * c, a))(
        ShapedArray((16, 32), jnp.float32),
        ShapedArray((16, 32), jnp.float32),
        ShapedArray((16, 32), jnp.float32),
    )
    reg_eq = terms.region(closed_eq, {0: 4.0, 1: 4.0, 2: 4.0})
    tb_eq = TypedJobBuilder()
    pricing.emit_region(tb_eq, reg_eq, include_summed=True)
    r0, r1, r2 = reg_eq.outputs[0], reg_eq.outputs[1], reg_eq.outputs[2]
    assert r0 is not None and r1 is not None and r2 is not None
    tb_eq.emit_root("lhs", r0)
    tb_eq.emit_root("rhs", r1)
    tb_eq.emit_root("other", r2)
    eq_nodes, eq_seeds, eq_roots = tb_eq.build()
    eq_leaves, eq_params = cost.region_payload(reg_eq)
    eq_lits, _ = cost.region_contract(reg_eq)
    assert _rime.native_algebra_check_equivalences(
        eq_nodes, eq_seeds, eq_roots, reg_eq.equations, reg_eq.depth, admitted,
        [("lhs", "rhs"), ("lhs", "other")], eq_leaves, eq_params, literals=eq_lits,
    ) == ["reorders", "not_equal"]

    _assert_native_scan_and_session(target)
    if sys.platform == "linux":
        _assert_gil_detach_overlap(built_jobs[2], admitted, target, tmp_path)


def test_the_store_command_verifies_a_batch_of_verdicts_without_jax(tmp_path):
    """`python -m _rime_store verify -z` answers for each path of a batch: a verdict under its own name in a
    `verdicts` directory is ok; one torn, misnamed, missing or anywhere else is bad, with why. A path that
    would break its lines ends the batch; `limit` prints the most bytes a verdict holds. The command imports
    neither JAX nor NumPy nor Dew."""
    import subprocess

    def ran(*arguments, given: bytes = b""):
        return subprocess.run([sys.executable, *arguments], input=given, capture_output=True, check=False)

    alone = ran("-c", "import _rime_store, sys; print(*{'jax', 'numpy', 'dew'} & {*sys.modules})")
    assert alone.returncode == 0 and not alone.stdout.strip(), alone
    name, other = "0" * 39 + "1", "0" * 39 + "2"
    verdicts = tmp_path / "verdicts"
    verdicts.mkdir()
    raw = stored._framed(name, {"format": _rime.ALGEBRA_VERDICT_FORMAT, "optimum": 1.5, "chosen": [0.0, 1.0]})
    good, *written = (verdicts / f"{name}.json", verdicts / f"{other}.json", verdicts / f"{name}.bin",
                      tmp_path / f"{name}.json")
    for path in (good, *written):
        path.write_bytes(raw)
    asked = [str(path) for path in (*written, verdicts / f"{'3' * 40}.json", good)]
    answered = ran("-m", "_rime_store", "verify", "-z",
                   given=b"".join(each.encode() + b"\0" for each in asked))
    assert answered.returncode == 0, answered.stderr
    lines = [line.split("\t") for line in answered.stdout.decode().splitlines()]
    assert [line[:2] for line in lines] == [*(["bad", each] for each in asked[:-1]), ["ok", str(good)]]
    assert all(len(line) == 3 and line[2].strip() for line in lines[:-1]), lines
    assert ran("-m", "_rime_store", "verify", f"{good}\n").returncode == 2
    assert ran("-m", "_rime_store", "limit").stdout == b"%d\n" % _rime.ALGEBRA_MAX_VERDICT_BYTES


def test_python_constructors_and_typed_builder_bind_directly_to_native_schema_ids():
    """Rows 17850 & 17865: Python `AlgebraNode` constructors bind directly to native Rust `CtorId`s
    (carrying `node.ctor_id` with exact `ref_of` resolution and rejecting unknown ops without spelling
    reconstruction), and `TypedJobBuilder` / `decode_checked_dag` derive every scalar, vector, ctor, seed,
    and DAG discriminant from `_rime.algebra_schema_ids()` and round-trip through a live native session."""
    from dew._rime import algebra as rime_algebra

    schema = _rime.algebra_schema_ids()
    assert {"ctors", "ctor_sorts", "funcs", "rels", "node_tags", "seed_tags", "dag_tags"} <= set(schema)
    ctors = schema["ctors"]
    node_tags = schema["node_tags"]
    seed_tags = schema["seed_tags"]

    # Every bound constructor on Term, Token, Affine, Chunk carries its exact native CtorId and sort.
    samples = [
        (Term.leaf, Term.leaf(0)),
        (Term.bundle, Term.bundle((Term.leaf(0),))),
        (Term.reduce, Term.leaf(0).reduce("add", (1,), 0)),
        (Token.state, Token.state()),
        (Affine.readout, Affine.readout(Token.state(), Token.zero())),
        (Chunk.entering, Chunk.entering()),
    ]
    for ctor_fn, node in samples:
        op = rime_algebra.ref_of(ctor_fn)
        assert op == node.op and node.ctor_id == ctors[op], (op, node)
        assert schema["ctor_sorts"][op] == type(node).__name__

    with pytest.raises(KeyError):
        Term("TermNonexistent", ())
    with pytest.raises(TypeError):
        Term("TokenState", ())
    with pytest.raises(KeyError):
        decode_checked_dag({"root": 0, "nodes": [(schema["dag_tags"]["Ctor"], "TermTypo", [])]})

    # Live TypedJobBuilder -> RimeNativeSession round-trip using schema-derived node & seed tags,
    # preserving NumPy integer vector elements and rejecting malformed vectors/bundles.
    tb = TypedJobBuilder()
    leaf = Term.leaf(0)
    red = leaf.reduce("add", (0, 1), 0)
    bundle = Term.bundle((red,))
    tb.bind(bundle)
    tb.emit_set("walked", (red,), 1)
    tb.emit_set("shape", (leaf,), (np.int64(16), 32))
    tb.emit_relation("local", red)
    tb.emit_union(leaf, leaf)
    with pytest.raises(TypeError):
        tb.bind(Term("TermBundle", ((0, 1),)))
    with pytest.raises(TypeError):
        tb.emit_set("shape", (leaf,), (0, "bad"))
    nodes, seeds, _ = tb.build()
    assert (node_tags["IntVec"], [16, 32]) in nodes, nodes
    emitted_node_tags = {entry[0] for entry in nodes}
    assert {node_tags["Int"], node_tags["Str"], node_tags["IntVec"], node_tags["TermVec"],
            node_tags["Ctor"]} <= emitted_node_tags, emitted_node_tags
    emitted_seed_tags = {entry[0] for entry in seeds}
    assert {seed_tags["Set"], seed_tags["Fact"], seed_tags["Union"]} == emitted_seed_tags
    with _rime.RimeNativeSession() as sess:
        sess.ingest_delta(nodes, seeds, [])
        assert sess.node_count() > 0
        assert sess.check_rel(rel_id("local"), [tb.handle_of(red)]) is True
        assert sess.lookup_i64(func_id("walked"), [tb.handle_of(red)]) == 1
        assert sess.lookup_i64_vec(func_id("shape"), [tb.handle_of(leaf)]) == [16, 32]


@pytest.mark.parametrize("written", [False, True], ids=["a broadcast view", "written out"])
def test_a_broadcast_constants_facts_are_read_over_its_values_once(written):
    """A written-out attention's fill, one value over `[8, 8, 512, 512]`, a broadcast view or every entry
    written, has its magnitude and its sign and size facts read over that value, its rank kept
    (`algebra_proofs._held_values`): as a `[1, 1, 1, 1]` array of it reads, and no read allocates its every
    entry (256 MB and 128 MB a read where each read it whole; a written-out one's bits compared a slice at a
    time, `dew._keys.repeats`)."""
    import tracemalloc

    from dew._rime import algebra_proofs

    fill = np.broadcast_to(np.float32(-3.0), (8, 8, 512, 512))
    fill = np.array(fill) if written else fill
    tracemalloc.start()
    try:
        facts = algebra_proofs._magnitude(fill), algebra_proofs._constant_apart(fill)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    one = np.full((1, 1, 1, 1), -3.0, np.float32)
    assert facts == (algebra_proofs._magnitude(one), algebra_proofs._constant_apart(one)), facts
    assert peak < fill.nbytes // 16, peak
