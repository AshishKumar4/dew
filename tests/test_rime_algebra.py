"""Behavioral and formal-certificate tests for Rime Stage 2b (`rime-algebra`).

Verifies the native Rust e-graph engine, proof analyzer, binary `RIMEDER1` derivation store,
SMT-LIB2 rule audit & mandatory Z3 proofs, panic-free PyO3 ingress, typed PRNG/`float0`
boundaries, GELU `±FLT_MAX` finite tails, and complete elimination of Python `egglog`.
"""

from __future__ import annotations

import hashlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import z3
from jax.core import ShapedArray
from jax.extend.core import Primitive
from reference_error import assert_as_exact

import _rime
from dew import algebra
from dew._rime.algebra import (
    Affine,
    Chunk,
    FactCall,
    Term,
    Token,
    TypedJobBuilder,
    decode_checked_dag,
    eq,
    func_id,
    rel_id,
    rewrite,
    var,
)
from dew.algebra import (
    carry,
    cost,
    derive,
    engine,
    extract,
    linear_scan,
    program,
    records,
    rules,
    setting,
    stored,
    terms,
)
from dew.nn import activations


def test_algebra_runs_end_to_end_without_python_egglog():
    """Dew's full algebra pass splices a cheaper form end-to-end without loading Python `egglog`."""
    def fn(a, b, c):
        ta, tb, tc = jnp.tanh(a), jnp.tanh(b), jnp.tanh(c)
        return (ta * tc) + (tb * tc)

    rewritten = algebra.rewritten(fn)

    def draw(seed: int):
        rng = np.random.default_rng(seed)
        return tuple(
            jnp.asarray(rng.standard_normal((16, 64)) * 0.25, jnp.float32) for _ in range(3)
        )

    with records.scope():
        jax.make_jaxpr(rewritten)(*(jax.ShapeDtypeStruct((16, 64), jnp.float32) for _ in range(3)))
        assert any(made.spliced and made.after < made.before for made in records.rewrites())

    assert_as_exact(jax.jit(rewritten), jax.jit(fn), draw, "rime native e-graph end-to-end", seeds=8)
    assert "egglog" not in sys.modules


def test_rimeder1_unified_store_roundtrip_and_tamper_rejection(tmp_path):
    """One unified `RIMEDER1` atomic file store powers `dew.algebra.stored` and rejects any bit flip."""
    key = hashlib.blake2b(b"rime-stage2b-entry", digest_size=32).hexdigest()
    payload = b"derived-region-payload-v1\x00\xff\x10"
    encoded = _rime.algebra_store_encode(key, payload)
    assert encoded.startswith(b"RIMEDER1")
    assert _rime.algebra_store_decode(key, encoded) == payload

    wrong_key = hashlib.blake2b(b"wrong-key", digest_size=32).hexdigest()
    with pytest.raises(_rime.StoreTornError):
        _rime.algebra_store_decode(wrong_key, encoded)

    for offset in (0, 8, 12, 44, len(encoded) - 1):
        corrupted = bytearray(encoded)
        corrupted[offset] ^= 0x01
        with pytest.raises(_rime.StoreTornError):
            _rime.algebra_store_decode(key, bytes(corrupted))

    primary = tmp_path / "primary"
    shipped = tmp_path / "shipped"
    entry_name = "entry.json"
    _rime.algebra_store_write_file(str(shipped / entry_name), key, payload)
    found = _rime.algebra_store_read_from_dirs([str(primary), str(shipped)], entry_name, key)
    assert found is not None and found[1] == payload
    assert _rime.algebra_store_read_file(str(primary / entry_name), key) is None

    updated = b"updated-primary-payload"
    _rime.algebra_store_write_file(str(primary / entry_name), key, updated)
    found_primary = _rime.algebra_store_read_from_dirs([str(primary), str(shipped)], entry_name, key)
    assert found_primary is not None and found_primary[1] == updated

    # Production `dew.algebra.stored` uses the exact same `RIMEDER1` file codec.
    sample_name = "a" * 40
    framed = stored._framed(sample_name, {"format": stored.FORMAT, "ok": True})
    assert framed.startswith(b"RIMEDER1")
    assert stored._record(sample_name, framed)["ok"] is True
    tampered = bytearray(framed)
    tampered[-1] ^= 0x01
    with pytest.raises(stored.Torn):
        stored._record(sample_name, bytes(tampered))
    assert len(_rime.RIME_ALGEBRA_SOURCE_DIGEST) == 64
    assert len(_rime.RIME_SOURCE_DIGEST) == 64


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
    _, roots = engine.emit_bundle(builder, region, root_name="main")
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


def test_native_algebra_product_work_sums_rules_and_scan_schedule():
    """Native product work (incl. 1-byte/4-bit dtypes), sums planning, runtime rules, and scan schedule."""
    target_h100 = setting.target("sm90")
    target_a100 = setting.target("sm80")
    pw_f32 = cost.product_work(64, 128, 64, on=target_h100)
    assert pw_f32.operations == 64 * 128 * 64
    pw_bf16 = cost.product_work(64, 128, 64, dtype=jnp.bfloat16, on=target_h100)
    assert pw_bf16.flops > 0.0
    pw_int4 = cost.product_work(1, 1, 1, dtype=jnp.int4, on=target_h100)
    assert pw_int4.kept_bytes == 2.0
    pw_e8m0 = _rime.algebra_product_work(
        1, 1, 1, 1, "float8_e8m0fnu", [], asks_default=True, dot_arith=None, target=target_h100
    )
    assert pw_e8m0.kept_bytes == 2.0
    with pytest.raises(ValueError):
        _rime.algebra_product_work(
            1, 1, 1, 1, "unknown_fake_dtype", [], asks_default=True, dot_arith=None, target=target_h100
        )
    tb_bad_dt = TypedJobBuilder()
    tb_bad_dt.emit_root("main", Term.bundle((Term.leaf(0),)))
    bd_nodes, bd_seeds, bd_roots = tb_bad_dt.build()
    with pytest.raises(ValueError):
        _rime.native_algebra_price_traced_region(
            bd_nodes, bd_seeds, bd_roots,
            target_h100,
            "fused",
            {0: {"shape": [4], "dtype": "unknown_fake_dtype"}},
            [],
            root_name="main",
        )
    planned = engine.sums_plan((((1,), (0,)), ((), ())), (16, 32), (32, 8))
    assert (
        planned.extent == (16, 32, 8)
        and planned.axes == (1,)
        and planned.spreads == ((0, 1), (1, 2))
        and planned.laid is None
    )
    # Behavioral witness for runtime-compiled rules: double negation splices when enabled,
    # and stays untouched when omitted.
    x_var, p_var = var("x", Term), var("p", int)
    runtime_rs = rules.Rules.declared(
        "test_runtime_compile",
        "exact",
        (rules.RuleFamily("double neg", (rewrite(x_var.unary("neg", p_var).unary("neg", p_var)).to(x_var),),
                          rules.Drawn(((4,),))),),
        "test",
    )
    assert runtime_rs.compiled is not None
    neg_region, _, neg_leaves, neg_params, neg_lits, neg_exp, nn, ns, nr = _pack_traced_region(
        lambda x: jax.lax.neg(jax.lax.neg(x)),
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
        extra_rulesets=[("double_neg", runtime_rs.compiled)],
    )
    assert decode_checked_dag(without_rt["dag"]) != Term.bundle((Term.leaf(0),))
    assert decode_checked_dag(with_rt["dag"]) == Term.bundle((Term.leaf(0),))

    # `linear_scan.derive` uses `schedule.facts` (never ambient target) and rejects unknown Schedule types.
    extents = linear_scan.Extents(tokens=64, keys=32, values=32, decay_keys=1)
    form_h100 = linear_scan.derive(
        extents, corrects=True, schedule=cost.fused(target_h100), precision=None,
        saturation=algebra.SATURATION, checked=True,
    )
    form_a100 = linear_scan.derive(
        extents, corrects=True, schedule=cost.fused(target_a100), precision=None,
        saturation=algebra.SATURATION, checked=True,
    )
    assert form_h100.price.value > 0.0 and np.isfinite(form_h100.price.value)
    assert form_h100.price.value != form_a100.price.value
    with pytest.raises(TypeError):
        cost.schedule_name(object())
    assert isinstance(carry.CARRIED.ruleset, str)


def _pack_traced_region(fn, avals, target):
    closed = jax.make_jaxpr(fn)(*avals)
    reg = terms.region(closed)
    tb = TypedJobBuilder()
    _, roots = engine.emit_bundle(tb, reg, root_name="main")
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

import _rime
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


def _z3_answer(script: str) -> z3.CheckSatResult:
    """Z3's answer to an SMT-LIB2 refutation script."""
    solver = z3.Solver()
    solver.from_string(script)
    return solver.check()


def _divisors(rule: dict) -> dict[str, bool]:
    """Each divisor a rule's facts bind through `log2_floor` (its existence means `|y| >= 2^floor`,
    so `y != 0`), and whether a fact `0 <= floor` also bounds it to `|y| >= 1`."""
    facts = rule.get("facts", rule.get("when", []))
    floors = {}
    for fact in facts:
        if fact["kind"] == "eq":
            for floor, call in ((fact["lhs"], fact["rhs"]), (fact["rhs"], fact["lhs"])):
                if (floor["kind"] == "var" and call["kind"] == "call" and call["op"] == "log2_floor"
                        and call["args"][0]["kind"] == "var"):
                    floors[floor["name"]] = call["args"][0]["name"]
    zero_le = {
        args[1]["name"]
        for fact in facts
        if fact["kind"] == "expr" and fact["expr"]["kind"] == "call" and fact["expr"]["op"] == "<="
        and len(args := fact["expr"]["args"]) == 2
        and args[0] == {"kind": "int", "value": 0}
        and args[1]["kind"] == "var"
    }
    return {divisor: floor in zero_le for floor, divisor in floors.items()}


def _consts(expr: z3.ExprRef, out: dict[str, z3.ExprRef]) -> dict[str, z3.ExprRef]:
    """The free constants of a Z3 expression, by name."""
    if z3.is_const(expr) and expr.decl().kind() == z3.Z3_OP_UNINTERPRETED:
        out[str(expr)] = expr
    for child in expr.children():
        _consts(child, out)
    return out


def _check_divisors(ob: dict, rule: dict) -> set[bool]:
    """Checks with Z3 that an obligation's discharged facts about each divisor its rule's facts
    bind are equivalent to what those facts state, `y != 0` or `|y| >= 1`; returns the kinds of
    statement it checked."""
    names: dict[str, z3.ExprRef] = {}
    for assertion in z3.parse_smt2_string(ob["smtlib2"]):
        _consts(assertion, names)
    guards = [z3.parse_smt2_string(f"(assert {fact})", decls=names)[0] for fact in ob["discharged_facts"]]
    checked = set()
    for divisor, at_least_one in _divisors(rule).items():
        if divisor not in names:
            continue
        y = names[divisor]
        own = [guard for guard in guards if set(_consts(guard, {})) == {divisor}]
        stated = z3.Or(y >= 1, y <= -1) if at_least_one else y != 0
        solver = z3.Solver()
        solver.add(z3.Xor(z3.And(*own), stated))
        assert solver.check() == z3.unsat, f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}] on {divisor}"
        checked.add(at_least_one)
    return checked


def test_z3_proves_every_audited_rewrite_and_admits_each_divisor_its_rule_states():
    """Z3 proves every real-arithmetic obligation the audit draws from the compiler's rulesets and
    from runtime rules, and finds a model for a wrong rewrite through the same pipeline. A division
    becomes an obligation only under its rule's own divisor facts, whose guards admit exactly the
    divisors those facts state, in the compiler's reciprocal rules as in runtime ones."""
    audit = _rime.algebra_smt_audit()
    x, y, z, p, floor = var("x"), var("y"), var("z"), var("p", int), var("floor", int)
    quotient = x.binary("mul", y, p).binary("div", z, p)
    regrouped = x.binary("mul", y.binary("div", z, p), p)
    divisor = eq(floor).to(FactCall("log2_floor", (z,)))
    rules = [
        rewrite(x.unary("neg", p).unary("neg", p)).to(x),
        rewrite(x.unary("neg", p)).to(x),
        rewrite(x.binary("fmul", y, p).binary("fadd", z, p)).to(x.binary("mul", y, p).binary("add", z, p)),
        rewrite(quotient).to(regrouped),
        rewrite(quotient).to(regrouped, divisor),
        rewrite(quotient).to(regrouped, divisor, FactCall("<=", (0, floor))),
    ]
    asts = [rule.to_ast_dict() for rule in rules]
    runtime = _rime.algebra_smt_audit_runtime("runtime", [{"name": "witnesses", "rules": asts}])
    held = {ob["rule_index"]: ob for ob in runtime["obligations"]}
    classified = {entry["rule_index"]: entry["reason"] for entry in runtime["classified_non_smt"]}
    assert set(held) == {0, 1, 4, 5}
    assert classified == {2: "marker_erasure_identity", 3: "unproven_divisor_domain"}
    assert _z3_answer(held[1]["smtlib2"]) == z3.sat

    for ob in [*audit["obligations"], held[0], held[4], held[5]]:
        assert ob["lhs_smt"] != ob["rhs_smt"], f"vacuous reflexivity in {ob}"
        assert _z3_answer(ob["smtlib2"]) == z3.unsat, f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}]"

    compiled = {
        (rs["name"], family["name"], index): rule
        for rs in _rime.algebra_rulesets_ast()
        for family in rs["families"]
        for index, rule in enumerate(family["rules"])
    }
    stated = {at_least_one for rule in compiled.values() for at_least_one in _divisors(rule).values()}
    proven = set()
    for ob in audit["obligations"]:
        if (rule := compiled.get((ob["ruleset"], ob["family"], ob["rule_index"]))) is not None:
            proven |= _check_divisors(ob, rule)
    assert proven == stated
    assert _check_divisors(held[4], asts[4]) == {False}
    assert _check_divisors(held[5], asts[5]) == {True}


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
    priced_rng = program.priced(closed_rng, target)
    assert np.isfinite(priced_rng.value)

    # Symbolic `float0` input leaf & mixed-integer VJP cotangent flow cleanly with 0 bytes and `NOWHERE`.
    closed_f0_in = jax.make_jaxpr(lambda a, z: a + jnp.float32(1.0))(
        jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((4,), jax.dtypes.float0)
    )
    region_f0 = terms.region(closed_f0_in)
    leaves_f0, _ = cost.region_payload(region_f0, target)
    assert leaves_f0[1]["dtype"] == "float0" and leaves_f0[1]["itemsize"] == 0
    priced_f0 = program.priced(closed_f0_in, target)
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


def test_pyo3_proof_and_query_boundary_is_panic_free_and_fails_distinctly():
    """Invalid domains/arities/ranks raise `ValueError` (never panic/hang); bad queries fail distinctly."""
    nowhere = _rime.ALGEBRA_NOWHERE
    for bad in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _rime.algebra_floor_log2(bad)
    for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _rime.algebra_log2_ceil(bad)
    with pytest.raises(ValueError):
        _rime.algebra_extremes("clamp", [nowhere, nowhere], [None, None])
    with pytest.raises(ValueError):
        _rime.algebra_shared_sign([nowhere], [None, None])
    with pytest.raises(ValueError):
        _rime.algebra_apart_bound("div", [None], [nowhere, nowhere], "float32")
    with pytest.raises(ValueError):
        _rime.algebra_reshape_kept([0], [2, 3], [6])
    with pytest.raises(ValueError):
        _rime.algebra_broadcast_kept([0], [2], [2, 3], [5])
    with pytest.raises(ValueError):
        _rime.algebra_broadcast_kept([0, 1], [2, 2], [2, 2], [0, 0])
    with pytest.raises(ValueError):
        _rime.algebra_plan_contraction_sums([5], [0], [], [], [16, 32], [32, 8])
    with pytest.raises(ValueError):
        _rime.algebra_plan_contraction_sums([0], [0], [0], [1], [16, 16], [16, 16])
    with pytest.raises(ValueError):
        _rime.algebra_plan_contraction_sums([1], [0], [], [], [16, 32], [64, 8])

    norm = _rime.NormTrack()
    with pytest.raises(ValueError):
        norm.record_reduce_sum(0, 1, 2, [5], -126)
    with pytest.raises(ValueError):
        norm.propagate_layout(0, 1, [-1], [1], None)

    # Boundary arithmetic & sign validation: invalid signs, i64::MIN bounds, huge saturation limits.
    for bad_sign in (-128, -2, 2, 127):
        with pytest.raises(ValueError):
            _rime.Apart(sign=bad_sign)
        with pytest.raises(ValueError):
            _rime.ALGEBRA_WHOLE._replace(sign=bad_sign)
    pos_fin = _rime.Apart(floor=0, sign=1, number=True, finite=True)
    assert _rime.algebra_apart_bound("sqrt", [-(1 << 63)], [pos_fin], "float32") == -(1 << 62)
    assert _rime.algebra_transcendental_apart("rsqrt", pos_fin, -(1 << 63)).floor == (1 << 62) - 1
    with pytest.raises(ValueError):
        _rime.algebra_lag_cancels([], [], [], [], [], [], -1.0)
    # Duplicate/out-of-range reduction axes and cyclic LagGraph MUST raise ValueError (never panic/wrap).
    with pytest.raises(ValueError):
        _rime.algebra_axis_moves("reduce_sum", kind="reduction", reduce_axes=[0, 0], layout=[2])
    with pytest.raises(ValueError):
        _rime.algebra_axis_moves("reduce_sum", kind="reduction", reduce_axes=[5], layout=[2])
    with pytest.raises(ValueError):
        _rime.algebra_lag_cancels(
            [{
                "op": "TermUnary",
                "children": [0],
                "text_arg": "neg",
                "int_arg": 0,
                "int_vec_arg": [],
                "shape": [4],
                "dtype": "float32",
            }],
            [],
            [None],
            [0],
            [],
            [],
            1.0,
        )
    # Deep lag term chain beyond Python's recursion limit serializes iteratively without RecursionError.
    closed_deep_lag = jax.make_jaxpr(lambda x: jnp.sum(x, axis=-1))(
        jax.ShapeDtypeStruct((4,), jnp.float32)
    )
    deep_region = terms.region(closed_deep_lag)
    deep_term: Term = Term.leaf(0)
    for _ in range(sys.getrecursionlimit() + 200):
        deep_term = deep_term.unary("neg", 0)
    deep_region.outputs = [deep_term]
    assert derive._lag_cancels(deep_region, (), 1.0) is True
    tb_lim = TypedJobBuilder()
    tb_lim.emit_root("main", Term.bundle((Term.leaf(0),)))
    ln, ls, lr = tb_lim.build()
    with pytest.raises(ValueError):
        _rime.native_algebra_saturate_and_extract(
            ln, ls, lr,
            4,
            1,
            ["identities"],
            setting.target("sm90"),
            "fused",
            {0: {"shape": [4], "dtype": "float32"}},
            [],
            root_name="main",
            growth=(1 << 63) - 1,
        )

    sm = _rime.SoftmaxTrack()
    with pytest.raises(ValueError):
        sm.record_reduce_max(0, 1, 2, [3])

    # Unknown rel/func id or missing named root fails loudly with `ValueError`.
    with _rime.RimeNativeSession() as session:
        tb_q = TypedJobBuilder()
        leaf_id = tb_q.bind(Term.leaf(0))
        tb_q.emit_root("main", Term.bundle((Term.leaf(0),)))
        qn, qs, qr = tb_q.take_delta()
        session.ingest_delta(qn, qs, qr)
        assert session.check_rel(rel_id("positive"), [leaf_id]) is False
        with pytest.raises(ValueError):
            session.check_rel(255, [leaf_id])
        target = setting.target("sm90")
        with pytest.raises(ValueError):
            session.lookup_i64(255, [leaf_id])
        with pytest.raises(ValueError):
            _rime.native_algebra_price_traced_region(
                qn, qs, qr, target, "fused", {0: {"shape": [4], "dtype": "float32"}}, [],
                root_name="missing_root",
            )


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


def test_fused_and_carry_forced_milp_accepts_unpriced_non_monotone_chain():
    """`Fused` and `Carry` forced MILP (`exact=True, exact_step_budget=0`) ignore unpriced chains
    outside Walk's monotone domain (a negative exposed latency) and return the exact same optimal
    price with or without them; a chain of no stages is no chain."""
    target = setting.target("sm90")
    with pytest.raises(ValueError):
        _rime.Chain(exposed=1.0, stages=0)
    non_monotone_chain = _rime.Chain(exposed=-1.0)
    leaves_clean = {
        0: {
            "shape": [64],
            "dtype": "float32",
            "outside_work": _rime.Work(operations=1024.0, device_bytes=4096.0),
        },
        1: {
            "shape": [64],
            "dtype": "float32",
            "outside_work": _rime.Work(operations=8192.0, device_bytes=16384.0),
        },
    }
    leaves_chained = {
        0: {
            "shape": [64],
            "dtype": "float32",
            "outside_work": _rime.Work(operations=1024.0, device_bytes=4096.0, chains=(non_monotone_chain,)),
        },
        1: {
            "shape": [64],
            "dtype": "float32",
            "outside_work": _rime.Work(operations=8192.0, device_bytes=16384.0, chains=(non_monotone_chain,)),
        },
    }
    tb = TypedJobBuilder()
    lx, ly = Term.leaf(0), Term.leaf(1)
    tb.emit_union(lx, ly)
    tb.emit_root("main", Term.bundle((lx,)))
    nodes, seeds, root_refs = tb.build()

    for schedule in ("fused", "carry"):
        out_clean = _rime.native_algebra_saturate_and_extract(
            nodes, seeds, root_refs, 2, 1, ["identities"], target, schedule, leaves_clean, [],
            root_name="main", exact=True, exact_step_budget=0,
        )
        out_chained = _rime.native_algebra_saturate_and_extract(
            nodes, seeds, root_refs, 2, 1, ["identities"], target, schedule, leaves_chained, [],
            root_name="main", exact=True, exact_step_budget=0,
        )
        node_clean, cost_clean, work_clean, _, _ = extract.resolve_native_outcome(out_clean)
        node_chained, cost_chained, work_chained, _, _ = extract.resolve_native_outcome(out_chained)
        assert cost_clean == cost_chained
        assert node_clean == node_chained
        assert work_clean.operations == 1024.0
        assert work_chained.operations == 1024.0
        active_level = 2 if schedule == "carry" else 0
        assert sum(cost_clean[active_level]["summed"]) > 0.0


def test_boundary_validator_rejects_corrupted_dot_and_consecutive_calls_stay_isolated():
    """Distinct interleaved jobs stay strictly isolated and `CheckedDag` rejects malformed
    `TermDot`/leaf/literal/root outputs at the Rust boundary before returning to Python."""
    target = setting.target("sm90")
    leaves_a = {
        **{i: {"shape": [8, 6, 16], "dtype": "float32"} for i in range(6)},
        6: {"shape": [16, 8], "dtype": "float32"},
    }
    params_a = [
        {"prim_name": "mul", "reduce_axes": [], "convert_new_dtype": None, "product": None},
        {
            "prim_name": "dot_general",
            "reduce_axes": [],
            "convert_new_dtype": None,
            "product": {
                "lhs_contracted": [2],
                "rhs_contracted": [0],
                "lhs_batch": [],
                "rhs_batch": [],
                "lhs_dtype": "float32",
                "rhs_dtype": "float32",
                "made_dtype": "float32",
            },
        },
    ]

    def build_valid_a():
        tb = TypedJobBuilder()
        t1, t10, t13 = Term.leaf(6), Term.leaf(1), Term.leaf(2)
        t14 = t10.binary("mul", t13, 0)
        t15 = t14.dot(t1, 1)
        tb.emit_set("reach", (), 126)
        tb.emit_relation("plain", 0)
        typed_shapes = (
            (t1, (16, 8)), (t10, (8, 6, 16)), (t13, (8, 6, 16)), (t14, (8, 6, 16)), (t15, (8, 6, 8)),
        )
        for node, shp in typed_shapes:
            tb.emit_set("shape", (node,), shp)
            tb.emit_set("dtype", (node,), "float32")
        tb.emit_root("main", Term.bundle((t15,)))
        return tb.build()

    a_nodes, a_seeds, a_roots = build_valid_a()
    expected_ok = [([8, 6, 8], "float32")]

    # Distinct A -> B -> A semantic isolation across different shapes, params, and rulesets.
    reg_b, _, leaves_b, params_b, lits_b, exp_b, b_nodes, b_seeds, b_roots = _pack_traced_region(
        lambda a, b, c: (a * c) + (b * c),
        tuple(jax.ShapeDtypeStruct((16, 32), jnp.bfloat16) for _ in range(3)),
        target,
    )

    res_a1 = _rime.native_algebra_saturate_and_extract(
        a_nodes, a_seeds, a_roots, 4, 3, ["identities", "contracted", "summed"], target, "fused",
        leaves_a, params_a, root_name="main", literals=[], expected_roots=expected_ok,
    )
    res_b = _rime.native_algebra_saturate_and_extract(
        b_nodes, b_seeds, b_roots, reg_b.equations, reg_b.depth, ["identities", "linear"], target, "fused",
        leaves_b, params_b, root_name="main", literals=lits_b, expected_roots=exp_b,
    )
    res_a2 = _rime.native_algebra_saturate_and_extract(
        a_nodes, a_seeds, a_roots, 4, 3, ["identities", "contracted", "summed"], target, "fused",
        leaves_a, params_a, root_name="main", literals=[], expected_roots=expected_ok,
    )
    assert decode_checked_dag(res_a1["dag"]) == decode_checked_dag(res_a2["dag"])
    assert decode_checked_dag(res_b["dag"]) != decode_checked_dag(res_a1["dag"])

    # Boundary validator rejects rank-2 TermDot, unknown leaf, out-of-bounds literal, and root mismatches.
    tb_bad_dot = TypedJobBuilder()
    t1_bad = Term.leaf(6)
    tb_bad_dot.emit_set("shape", (t1_bad,), (16, 8))
    tb_bad_dot.emit_set("dtype", (t1_bad,), "float32")
    tb_bad_dot.emit_root("main", Term.bundle((t1_bad.dot(t1_bad, 1),)))

    tb_bad_leaf = TypedJobBuilder()
    tb_bad_leaf.emit_root("main", Term.bundle((Term.leaf(99),)))

    tb_bad_lit = TypedJobBuilder()
    tb_bad_lit.emit_root("main", Term.bundle((Term.literal(0),)))

    for bad_tb in (tb_bad_dot, tb_bad_leaf, tb_bad_lit):
        bn, bs, br = bad_tb.build()
        with pytest.raises(ValueError):
            _rime.native_algebra_saturate_and_extract(
                bn, bs, br, 2, 1, [], target, "fused", leaves_a, params_a, root_name="main", literals=[]
            )
    for bad_expected in ([([8, 6, 16], "float32")], [([8, 6, 8], "bfloat16")]):
        with pytest.raises(ValueError):
            _rime.native_algebra_saturate_and_extract(
                a_nodes, a_seeds, a_roots, 4, 3, [], target, "fused", leaves_a, params_a,
                root_name="main", literals=[], expected_roots=bad_expected,
            )


def test_boundary_validator_enforces_pow_select_param_op_and_scoped_state():
    """`CheckedDag` accepts JAX mixed-dtype `lax.pow(f32, i32)` and bool/int `TermSelect` while
    rejecting param/op mismatches, unregistered primitives, float predicates, and unbound `TermState`."""
    target = setting.target("sm90")
    closed_pow = jax.make_jaxpr(lambda x, n: jax.lax.pow(x, n))(
        ShapedArray((4, 8), jnp.float32), ShapedArray((4, 8), jnp.int32)
    )
    priced_pow = program.priced(closed_pow, target)
    assert np.isfinite(priced_pow.value)

    typed_leaves = {
        0: {"shape": [16, 8], "dtype": "float32"},
        1: {"shape": [16, 8], "dtype": "bool"},
        2: {"shape": [16, 8], "dtype": "int32"},
    }
    typed_params = [
        {
            "prim_name": "add",
            "prim_kind": "binary",
            "prim_symbol": "add",
            "reduce_axes": [],
            "convert_new_dtype": None,
            "product": None,
        },
        {
            "prim_name": "add",
            "prim_kind": None,
            "prim_symbol": None,
            "reduce_axes": [],
            "convert_new_dtype": None,
            "product": None,
        },
    ]

    def bundle_job(expr: Term):
        tb = TypedJobBuilder()
        tb.emit_root("main", Term.bundle((expr,)))
        return tb.build()

    lx, lp = Term.leaf(0), Term.leaf(1)
    bad_cases = (
        (lx.compare("lt", lx, 0), [([16, 8], "bool")]),
        (lx.binary("add", lx, 1), [([16, 8], "float32")]),
        (Term.select(lx, lx, lx), [([16, 8], "float32")]),
        (Term.select(lp, Term.state(999, 7), lx), [([16, 8], "float32")]),
    )
    for bad_expr, exp in bad_cases:
        bn, bs, br = bundle_job(bad_expr)
        with pytest.raises(ValueError):
            _rime.native_algebra_saturate_and_extract(
                bn, bs, br, 2, 1, [], target, "fused", typed_leaves, typed_params,
                root_name="main", literals=[], expected_roots=exp,
            )
    for pred_leaf in (1, 2):
        ok_n, ok_s, ok_r = bundle_job(Term.select(Term.leaf(pred_leaf), lx, lx))
        ok_res = _rime.native_algebra_saturate_and_extract(
            ok_n, ok_s, ok_r, 2, 1, [], target, "fused", typed_leaves, typed_params,
            root_name="main", literals=[], expected_roots=[([16, 8], "float32")],
        )
        assert decode_checked_dag(ok_res["dag"]) == Term.bundle((Term.select(Term.leaf(pred_leaf), lx, lx),))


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

    # 2. Runtime rule compiler checks declared PatternVar sorts and rejects unbound RHS vars.
    x_int = var("x", int)
    y_term = var("y", Term)
    p_term = var("p", Term)
    with pytest.raises(ValueError):
        rules.Rules.declared(
            "bad_sort_rule", "exact",
            (rules.RuleFamily("bad sort", (rewrite(x_int.unary("neg", p_term)).to(x_int),),
                              rules.Drawn(((4,),))),),
            "test",
        )
    with pytest.raises(ValueError):
        rules.Rules.declared(
            "bad_unbound_rule", "exact",
            (rules.RuleFamily("unbound", (rewrite(var("a", Term)).to(y_term),),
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
    engine.emit_region(tb_eq, reg_eq, include_summed=True)
    r0, r1, r2 = reg_eq.outputs[0], reg_eq.outputs[1], reg_eq.outputs[2]
    assert r0 is not None and r1 is not None and r2 is not None
    tb_eq.emit_root("lhs", r0)
    tb_eq.emit_root("rhs", r1)
    tb_eq.emit_root("other", r2)
    eq_nodes, eq_seeds, eq_roots = tb_eq.build()
    assert _rime.native_algebra_check_equivalences(
        eq_nodes, eq_seeds, eq_roots, reg_eq.equations, reg_eq.depth, admitted,
        [("lhs", "rhs"), ("lhs", "other")],
    ) == [True, False]

    _assert_native_scan_and_session(target)
    if sys.platform == "linux":
        _assert_gil_detach_overlap(built_jobs[2], admitted, target, tmp_path)


def _bad_verdict_records(fmt: int) -> tuple[dict[str, object], ...]:
    return (
        {"format": fmt + 1, "optimum": 1.0, "chosen": [1.0]},
        {"format": True, "optimum": 1.0, "chosen": [1.0]},
        {"format": fmt, "optimum": True, "chosen": [1.0]},
        {"format": fmt, "optimum": float("nan"), "chosen": [1.0]},
        {"format": fmt, "optimum": 1.0, "chosen": [float("inf")]},
        {"format": fmt, "optimum": 1.0, "chosen": [False]},
        {"format": fmt, "optimum": 1.0, "chosen": "x"},
        {"format": fmt, "optimum": 1.0, "chosen": [1.0], "dual_bound": float("inf")},
        {"format": fmt, "optimum": 1.0, "chosen": [1.0], "dual_bound": True},
    )


def _assert_bin_verdict_and_linked_dir(tmp_path):
    """Produces a real `RIMEMLP1` `.bin` verdict and verifies linked store roots and linked
    `verdicts/` subdirectories stay refused and untouched."""
    store_root = tmp_path / "store"
    verdicts_dir = store_root / stored.VERDICTS
    target = setting.target("sm90")
    reg, _, leaves, params, lits, exp, nodes, seeds, roots = _pack_traced_region(
        lambda a, b, c, d: (a + b) + (c + d),
        tuple(jax.ShapeDtypeStruct((16,), jnp.float32) for _ in range(4)),
        target,
    )
    solved = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, roots, reg.equations, reg.depth, ["identities"], target, "fused",
        leaves, params, root_name="main", exact=True, exact_step_budget=0,
        literals=lits, expected_roots=exp, verdict_writable_dir=str(store_root),
    )
    assert solved["verdict_telemetry"]["solved"] >= 1
    assert solved["verdict_telemetry"]["write_failed"] == 0
    bin_files = sorted(verdicts_dir.glob("*.bin"))
    assert len(bin_files) == solved["verdict_telemetry"]["solved"]
    assert all(_rime.algebra_store_verify_verdict_file(p.stem, str(p)) for p in bin_files)
    bin_path = bin_files[0]
    bin_stem, bin_raw = bin_path.stem, bin_path.read_bytes()
    assert len(bin_stem) == 64
    assert _rime.algebra_store_verify_verdict_bytes(bin_stem, bin_raw)
    assert _rime.algebra_store_verify_verdict_file(bin_stem, str(bin_path))
    assert not _rime.algebra_store_verify_verdict_bytes("0" * 64, bin_raw)
    tampered_bin = bytearray(bin_raw)
    tampered_bin[-1] ^= 0x01
    bad_bin_path = verdicts_dir / f"{'1' * 64}.bin"
    bad_bin_path.write_bytes(bytes(tampered_bin))
    assert not _rime.algebra_store_verify_verdict_bytes(bin_stem, bytes(tampered_bin))
    # 1) Linked `verdicts/` under a real store root refuses reads/CLI and leaves target untouched.
    sentinel_store = tmp_path / "external_store"
    sentinel_dir = sentinel_store / stored.VERDICTS
    sentinel_dir.mkdir(parents=True)
    sentinel_file = sentinel_dir / bin_path.name
    sentinel_file.write_bytes(bin_raw)
    linked_sub_root = tmp_path / "linked_sub_root"
    linked_sub_root.mkdir()
    linked_verdicts = linked_sub_root / stored.VERDICTS
    linked_verdicts.symlink_to(sentinel_dir)
    linked_bin = linked_verdicts / bin_path.name
    res_linked_sub = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, roots, reg.equations, reg.depth, ["identities"], target, "fused",
        leaves, params, root_name="main", exact=True, exact_step_budget=0,
        literals=lits, expected_roots=exp, verdict_writable_dir=str(linked_sub_root),
    )
    assert res_linked_sub["verdict_telemetry"]["refused"] >= 1
    assert res_linked_sub["verdict_telemetry"]["write_failed"] >= 1
    assert not _rime.algebra_store_verify_verdict_file(bin_stem, str(linked_bin))
    # 2) Linked configured store root ABOVE a real `verdicts/` subdir is also refused consistently.
    linked_store_root = tmp_path / "linked_store_root"
    linked_store_root.symlink_to(sentinel_store)
    linked_root_bin = linked_store_root / stored.VERDICTS / bin_path.name
    res_linked_root = _rime.native_algebra_saturate_and_extract(
        nodes, seeds, roots, reg.equations, reg.depth, ["identities"], target, "fused",
        leaves, params, root_name="main", exact=True, exact_step_budget=0,
        literals=lits, expected_roots=exp, verdict_writable_dir=str(linked_store_root),
    )
    assert res_linked_root["verdict_telemetry"]["refused"] >= 1
    assert res_linked_root["verdict_telemetry"]["write_failed"] >= 1
    assert not _rime.algebra_store_verify_verdict_file(bin_stem, str(linked_root_bin))
    assert sentinel_file.read_bytes() == bin_raw
    assert sorted(p.name for p in sentinel_dir.iterdir()) == [bin_path.name]
    return verdicts_dir, bin_path, bad_bin_path, linked_bin, linked_root_bin


def test_rime_store_verdict_verifier_and_jax_free_cli(tmp_path):
    """`_rime` verifies both `RIMEMLP1` `.bin` and legacy `.json` `RIMEDER1` verdicts and
    `python -m _rime_store verify` runs without importing `jax`, `numpy`, or `dew`."""
    import os
    import subprocess

    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    probe_code = (
        "import _rime_store, sys; "
        "assert not [m for m in ('jax', 'numpy', 'dew') if m in sys.modules]; print('ok')"
    )
    probe = subprocess.run(
        [sys.executable, "-c", probe_code], capture_output=True, text=True, check=False, env=env,
    )
    assert probe.returncode == 0 and probe.stdout.strip() == "ok", probe.stderr
    verdicts_dir, bin_path, bad_bin_path, linked_bin, linked_root_bin = (
        _assert_bin_verdict_and_linked_dir(tmp_path)
    )
    good_name, fmt = "0123456789abcdef0123456789abcdef01234567", _rime.ALGEBRA_VERDICT_FORMAT
    good_path = verdicts_dir / f"{good_name}.json"
    good_raw = stored._framed(
        good_name, {"format": fmt, "optimum": 1.5, "chosen": [0.0, 1.0], "dual_bound": 1.25},
    )
    good_path.write_bytes(good_raw)
    assert _rime.algebra_store_verify_verdict_bytes(good_name, good_raw)
    assert _rime.algebra_store_verify_verdict_file(good_name, str(good_path))
    assert not _rime.algebra_store_verify_verdict_bytes("f" * 40, good_raw)
    float_fmt_id = "c" * 40
    float_fmt_path = verdicts_dir / f"{float_fmt_id}.json"
    float_fmt_raw = stored._framed(float_fmt_id, {"format": float(fmt), "optimum": 1.0, "chosen": [1.0]})
    float_fmt_path.write_bytes(float_fmt_raw)
    assert not _rime.algebra_store_verify_verdict_bytes(float_fmt_id, float_fmt_raw)
    for bad_num, rec in enumerate(_bad_verdict_records(fmt)):
        bad_id = f"{bad_num:040x}"
        assert not _rime.algebra_store_verify_verdict_bytes(bad_id, stored._framed(bad_id, rec)), rec
    sym_id, sym_target = "d" * 40, tmp_path / "real_verdict.json"
    sym_target.write_bytes(stored._framed(sym_id, {"format": fmt, "optimum": 1.0, "chosen": [1.0]}))
    sym_path = verdicts_dir / f"{sym_id}.json"
    sym_path.symlink_to(sym_target)
    assert not _rime.algebra_store_verify_verdict_file(sym_id, str(sym_path))
    oversized_id = "e" * 40
    oversized_payload = (
        f'{{"format":{fmt},"optimum":1.0,"chosen":[1.0]' + (" " * _rime.ALGEBRA_MAX_VERDICT_BYTES) + "}"
    ).encode()
    oversized_raw = _rime.algebra_store_encode(_rime.algebra_store_key_hex(oversized_id), oversized_payload)
    oversized_path = verdicts_dir / f"{oversized_id}.json"
    oversized_path.write_bytes(oversized_raw)
    assert not _rime.algebra_store_verify_verdict_bytes(oversized_id, oversized_raw)
    bad_ver_id = "9" * 40
    bad_ver_path = verdicts_dir / f"{bad_ver_id}.json"
    bad_ver_body = (
        b"RIMEDER1" + (99).to_bytes(4, "little") + bytes.fromhex(_rime.algebra_store_key_hex(bad_ver_id))
        + (2).to_bytes(8, "little") + b"{}"
    )
    bad_ver_path.write_bytes(bad_ver_body)
    bad_ver_path.write_bytes(bad_ver_body + bytes.fromhex(_rime.blake3_file(str(bad_ver_path))))
    assert not _rime.algebra_store_verify_verdict_file(bad_ver_id, str(bad_ver_path))
    wrong_ext = verdicts_dir / f"{good_name}.bin"
    wrong_ext.write_bytes(good_raw)
    batch = [
        str(oversized_path), str(sym_path), str(linked_bin), str(linked_root_bin), str(bad_ver_path),
        str(float_fmt_path), str(bin_path), str(bad_bin_path), str(good_path), str(wrong_ext),
    ]
    cli = subprocess.run(
        [sys.executable, "-m", "_rime_store", "verify", "-z"],
        input=b"\0".join(p.encode() for p in batch) + b"\0", capture_output=True, check=False, env=env,
    )
    assert cli.returncode == 0, cli.stderr.decode(errors="replace")
    dispositions: dict[str, str] = {}
    for line in cli.stdout.decode().splitlines():
        parts = line.split("\t")
        assert parts[0] in ("ok", "bad") and len(parts) == (2 if parts[0] == "ok" else 3), line
        if parts[0] == "bad":
            assert parts[2].strip(), line
        assert parts[1] not in dispositions, line
        dispositions[parts[1]] = parts[0]
    assert set(dispositions) == set(batch)
    assert {p for p, status in dispositions.items() if status == "ok"} == {str(bin_path), str(good_path)}
    assert subprocess.run(
        [sys.executable, "-m", "_rime_store", "verify", "--unknown-flag"],
        capture_output=True, text=True, check=False, env=env,
    ).returncode != 0
    limit_cli = subprocess.run(
        [sys.executable, "-m", "_rime_store", "limit"],
        capture_output=True, text=True, check=False, env=env,
    )
    assert limit_cli.returncode == 0 and limit_cli.stdout == f"{_rime.ALGEBRA_MAX_VERDICT_BYTES}\n"
    assert subprocess.run(
        [sys.executable, "-m", "_rime_store", "limit", "extra"],
        capture_output=True, text=True, check=False, env=env,
    ).returncode != 0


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
