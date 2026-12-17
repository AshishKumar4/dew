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
from dew._rime.algebra import FactCall, ProgramBuilder, Term, eq, rewrite, var
from dew.algebra import (
    carry,
    cost,
    derive,
    engine,
    extract,
    linear_scan,
    program,
    rules,
    setting,
    stored,
    terms,
)
from dew.nn import activations


def test_algebra_runs_end_to_end_without_python_egglog():
    """Importing and running Dew's full algebra pass never loads the Python `egglog` package."""
    def fn(x, w, b):
        shifted = x - jnp.max(x, axis=-1, keepdims=True)
        return jnp.sum((x @ w) + b, axis=-1) + jnp.sum(jnp.exp(shifted), axis=-1)

    rewritten = algebra.rewritten(fn)

    def draw(seed: int):
        rng = np.random.default_rng(seed)
        return (
            jnp.asarray(rng.standard_normal((8, 16)) * 0.25, jnp.float32),
            jnp.asarray(rng.standard_normal((16, 16)) * 0.1, jnp.float32),
            jnp.asarray(rng.standard_normal((16,)) * 0.05, jnp.float32),
        )

    assert_as_exact(jax.jit(rewritten), jax.jit(fn), draw, "rime stage2b end-to-end", seeds=8)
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
    """Shared-choice extraction agrees bit-for-bit on full reachable `Work` across greedy, B&B, and MILP."""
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
    leaves, params = cost.region_payload(region, target_h100)
    builder = ProgramBuilder()
    engine.emit_bundle(builder, region)
    prog, eqs, depth = builder.build(), region.equations, region.depth

    greedy = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities", "linear"], target_h100, "fused", leaves, params,
        exact=False, checked=True, exact_step_budget=50_000,
    )
    bnb = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities", "linear"], target_h100, "fused", leaves, params,
        exact=True, exact_step_budget=50_000,
    )
    milp = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities", "linear"], target_h100, "fused", leaves, params,
        exact=True, exact_step_budget=0,
    )
    checked_milp = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities", "linear"], target_h100, "fused", leaves, params,
        exact=False, checked=True, exact_step_budget=0,
    )
    assert greedy["status"] == "complete"
    assert bnb["status"] == "complete"
    assert milp["status"] == "needs_external_milp"
    assert checked_milp["status"] == "needs_external_milp"
    assert isinstance(milp["session"], _rime.RimeMilpSession)

    # Strict MilpSession contract: premature finish, malformed/nonbinary/duplicate/NaN solver
    # decisions MUST raise `ValueError` rather than silently falling back to greedy or overwriting.
    adversarial = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities", "linear"], target_h100, "fused", leaves, params,
        exact=True, exact_step_budget=0,
    )
    assert adversarial["status"] == "needs_external_milp"
    adv_sess = adversarial["session"]
    with pytest.raises(ValueError):
        adv_sess.finish()
    adv_step = adv_sess.next_step()
    assert adv_step is not None
    with pytest.raises(ValueError):
        adv_sess.next_step()
    adv_w = int(adv_step["width"])
    nonbin = [0.0] * adv_w
    nonbin[0] = 0.6
    with pytest.raises(ValueError):
        adv_sess.submit_solution(0.0, nonbin)
    with pytest.raises(ValueError):
        adv_sess.submit_solution(float("nan"), [0.0] * adv_w)
    with pytest.raises(ValueError):
        adv_sess.submit_solution(0.0, [1.0] * adv_w)
    with pytest.raises(ValueError):
        adv_sess.finish()

    node_bnb, levels_bnb, work_bnb, _, _ = extract.resolve_outcome(bnb, exact=True)
    node_milp, levels_milp, work_milp, _, _ = extract.resolve_outcome(milp, exact=True)
    node_chk, _, work_chk, _, _ = extract.resolve_outcome(checked_milp, checked=True)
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
    with pytest.raises(ValueError):
        _rime.algebra_price_traced_region(
            '(let x (TermLeaf 0)) (set (rime_root "main") (TermBundle (vec-of x)))',
            target_h100,
            "fused",
            {0: {"shape": [4], "dtype": "unknown_fake_dtype"}},
            [],
        )
    planned = engine.sums_plan((((1,), (0,)), ((), ())), (16, 32), (32, 8))
    assert (
        planned.extent == (16, 32, 8)
        and planned.axes == (1,)
        and planned.spreads == ((0, 1), (1, 2))
        and planned.laid is None
    )
    x_var, p_var = var("x", Term), var("p", int)
    runtime_rs = rules.Rules.declared(
        "test_runtime_compile",
        "exact",
        (rules.RuleFamily("double neg", (rewrite(x_var.unary("neg", p_var).unary("neg", p_var)).to(x_var),),
                          rules.Drawn(((4,),))),),
        "test",
    )
    assert "(ruleset custom_rs_" in str(runtime_rs.egglog_source)
    assert runtime_rs._rust_roots == frozenset({"neg"})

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
    bounds = [fact["expr"]["args"] for fact in facts
              if fact["kind"] == "expr" and fact["expr"]["kind"] == "call" and fact["expr"]["op"] == "<="]
    return {
        divisor: [{"kind": "int", "value": 0}, {"kind": "var", "name": floor}] in bounds
        for floor, divisor in floors.items()
    }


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
    with pytest.raises(ValueError):
        _rime.algebra_saturate_and_extract(
            '(let x (TermLeaf 0)) (set (rime_root "main") (TermBundle (vec-of x)))',
            4,
            1,
            ["identities"],
            setting.target("sm90"),
            "fused",
            {0: {"shape": [4], "dtype": "float32"}},
            [],
            growth=(1 << 63) - 1,
        )

    sm = _rime.SoftmaxTrack()
    with pytest.raises(ValueError):
        sm.record_reduce_max(0, 1, 2, [3])

    # Malformed query fails loudly with `ValueError` instead of returning `False`; missing named root fails.
    header = _rime.algebra_term_header(["identities"])
    with _rime.RimeEGraph(header) as session:
        session.run('(let leaf (TermLeaf 0)) (set (rime_root "main") (TermBundle (vec-of leaf)))')
        assert session.check("(positive leaf)") is False
        with pytest.raises(ValueError):
            session.check("(((")
        target = setting.target("sm90")
        with pytest.raises(ValueError):
            session.extract_priced(target, "fused", {}, [], root_name="missing_root")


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
    header = _rime.algebra_term_header(["identities"])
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
    program_src = (
        '(let x (TermLeaf 0))'
        '(let y (TermLeaf 1))'
        '(union x y)'
        '(set (rime_root "main") (TermBundle (vec-of x)))'
    )
    for schedule in ("fused", "carry"):
        with _rime.RimeEGraph(header) as s_clean, _rime.RimeEGraph(header) as s_chained:
            s_clean.run(program_src)
            s_chained.run(program_src)
            out_clean = s_clean.extract_priced(
                target, schedule, leaves_clean, [], exact=True, exact_step_budget=0
            )
            out_chained = s_chained.extract_priced(
                target, schedule, leaves_chained, [], exact=True, exact_step_budget=0
            )
            assert out_clean["status"] == "needs_external_milp"
            assert out_chained["status"] == "needs_external_milp"
            node_clean, cost_clean, work_clean, _, _ = extract.resolve_outcome(
                out_clean, exact=True, carry_mode=schedule == "carry"
            )
            node_chained, cost_chained, work_chained, _, _ = extract.resolve_outcome(
                out_chained, exact=True, carry_mode=schedule == "carry"
            )
            assert cost_clean == cost_chained
            assert node_clean == node_chained
            assert work_clean.operations == 1024.0
            assert work_chained.operations == 1024.0
            active_level = 2 if schedule == "carry" else 0
            assert sum(cost_clean[active_level]["summed"]) > 0.0


def test_boundary_validator_rejects_corrupted_dot_and_consecutive_calls_stay_isolated():
    """Fresh EGraph isolation prevents cross-call state aliasing and `CheckedDag` rejects malformed
    `TermDot`/leaf/root outputs at the Rust boundary before returning to Python."""
    target = setting.target("sm90")
    leaves = {
        1: {"shape": [8, 6, 16], "dtype": "float32"},
        2: {"shape": [8, 6, 16], "dtype": "float32"},
        6: {"shape": [16, 8], "dtype": "float32"},
    }
    params = [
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
    valid_prog = (
        '(set (reach) 126) (plain 0)'
        ' (let t1 (TermLeaf 6)) (let t10 (TermLeaf 1)) (let t13 (TermLeaf 2))'
        ' (set (shape t1) (vec-of 16 8)) (set (dtype t1) "float32")'
        ' (set (shape t10) (vec-of 8 6 16)) (set (dtype t10) "float32")'
        ' (set (shape t13) (vec-of 8 6 16)) (set (dtype t13) "float32")'
        ' (let t14 (TermBinary t10 "mul" t13 0))'
        ' (let t15 (TermDot t14 t1 1))'
        ' (set (shape t14) (vec-of 8 6 16)) (set (dtype t14) "float32")'
        ' (set (shape t15) (vec-of 8 6 8)) (set (dtype t15) "float32")'
        ' (set (rime_root "main") (TermBundle (vec-of t15)))'
    )
    expected_ok = [([8, 6, 8], "float32")]

    # 1. 12 consecutive calls share header key and must match a fresh call bit-for-bit.
    fresh = _rime.algebra_saturate_and_extract(
        valid_prog, 4, 3, ["identities", "contracted", "summed"], target, "fused", leaves, params,
        extra_rulesets=[("fresh", "rs_fresh", "(ruleset rs_fresh)")],
        root_name="main", literals=[], expected_roots=expected_ok,
    )
    assert fresh["status"] == "complete"
    for _ in range(12):
        res = _rime.algebra_saturate_and_extract(
            valid_prog, 4, 3, ["identities", "contracted", "summed"], target, "fused", leaves, params,
            root_name="main", literals=[], expected_roots=expected_ok,
        )
        assert res["arena"] == fresh["arena"]

    # 2. Boundary validator rejects rank-2 TermDot, unknown leaf, out-of-bounds literal, and root mismatches.
    bad_dot_prog = (
        '(let t1 (TermLeaf 6))'
        ' (set (shape t1) (vec-of 16 8)) (set (dtype t1) "float32")'
        ' (let t15 (TermDot t1 t1 1))'
        ' (set (rime_root "main") (TermBundle (vec-of t15)))'
    )
    bad_leaf_prog = '(let x (TermLeaf 99)) (set (rime_root "main") (TermBundle (vec-of x)))'
    bad_lit_prog = '(let x (TermLiteral 0)) (set (rime_root "main") (TermBundle (vec-of x)))'
    for bad_prog in (bad_dot_prog, bad_leaf_prog, bad_lit_prog):
        with pytest.raises(ValueError):
            _rime.algebra_saturate_and_extract(
                bad_prog, 2, 1, [], target, "fused", leaves, params, root_name="main", literals=[]
            )
    for bad_expected in ([([8, 6, 16], "float32")], [([8, 6, 8], "bfloat16")]):
        with pytest.raises(ValueError):
            _rime.algebra_saturate_and_extract(
                valid_prog, 4, 3, [], target, "fused", leaves, params,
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
    bad_cmp_with_add = (
        '(let x (TermLeaf 0)) (let c (TermCompare x "lt" x 0))'
        ' (set (rime_root "main") (TermBundle (vec-of c)))'
    )
    bad_foreign_op = (
        '(let x (TermLeaf 0)) (let y (TermBinary x "add" x 1))'
        ' (set (rime_root "main") (TermBundle (vec-of y)))'
    )
    bad_f32_select = (
        '(let x (TermLeaf 0)) (let s (TermSelect x x x))'
        ' (set (rime_root "main") (TermBundle (vec-of s)))'
    )
    bad_nested_state = (
        '(let p (TermLeaf 1)) (let x (TermLeaf 0))'
        ' (let s (TermSelect p (TermState 999 7) x))'
        ' (set (rime_root "main") (TermBundle (vec-of s)))'
    )
    for prog, exp in (
        (bad_cmp_with_add, [([16, 8], "bool")]),
        (bad_foreign_op, [([16, 8], "float32")]),
        (bad_f32_select, [([16, 8], "float32")]),
        (bad_nested_state, [([16, 8], "float32")]),
    ):
        with pytest.raises(ValueError):
            _rime.algebra_saturate_and_extract(
                prog, 2, 1, [], target, "fused", typed_leaves, typed_params,
                root_name="main", literals=[], expected_roots=exp,
            )
    for pred_leaf in (1, 2):
        ok_select = (
            f'(let p (TermLeaf {pred_leaf})) (let x (TermLeaf 0))'
            ' (let s (TermSelect p x x))'
            ' (set (rime_root "main") (TermBundle (vec-of s)))'
        )
        ok_res = _rime.algebra_saturate_and_extract(
            ok_select, 2, 1, [], target, "fused", typed_leaves, typed_params,
            root_name="main", literals=[], expected_roots=[([16, 8], "float32")],
        )
        assert ok_res["status"] == "complete"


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


def _assert_linked_verdicts_dir_refused(tmp_path, monkeypatch, good_name: str, good_raw: bytes):
    """Verifies symlinked `verdicts/` refuses valid reads/CLI and `keep_verdict` leaves its target intact."""
    sentinel_dir = tmp_path / "external_target"
    sentinel_dir.mkdir()
    sentinel_file = sentinel_dir / f"{good_name}.json"
    sentinel_file.write_bytes(good_raw)
    linked_root = tmp_path / "linked_root"
    linked_root.mkdir()
    (linked_root / stored.VERDICTS).symlink_to(sentinel_dir)
    linked_path = linked_root / stored.VERDICTS / f"{good_name}.json"
    with monkeypatch.context() as mp:
        mp.setenv("DEW_DERIVED_DIR", str(linked_root))
        stored.keep_verdict(good_name, 9.5, np.asarray([1.0, 2.0]), dual_bound=9.0)
        assert stored.verdict(good_name, 2) == stored.Verdict(None, refused=True)
    assert sentinel_file.read_bytes() == good_raw
    assert sorted(p.name for p in sentinel_dir.iterdir()) == [f"{good_name}.json"]
    with pytest.raises(_rime.StoreTornError):
        _rime.algebra_store_write_verdict_file(good_name, str(linked_path), b"{}")
    assert not _rime.algebra_store_verify_verdict_file(good_name, str(linked_path))
    return linked_path


def test_rime_store_verdict_verifier_and_jax_free_cli(tmp_path, monkeypatch):
    """`_rime` verifies `RIMEDER1` verdict bytes/files and `python -m _rime_store verify` runs
    without importing `jax`, `numpy`, or `dew` in a fresh interpreter."""
    import json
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
    monkeypatch.setenv("DEW_DERIVED_DIR", str(tmp_path))
    good_name, fmt = "0123456789abcdef0123456789abcdef01234567", _rime.ALGEBRA_VERDICT_FORMAT
    stored.keep_verdict(good_name, 1.5, np.asarray([0.0, 1.0]), dual_bound=1.25)
    good_path = tmp_path / stored.VERDICTS / f"{good_name}.json"
    good_raw = good_path.read_bytes()
    assert _rime.algebra_store_verify_verdict_bytes(good_name, good_raw)
    assert _rime.algebra_store_verify_verdict_file(good_name, str(good_path))
    assert not _rime.algebra_store_verify_verdict_bytes("f" * 40, good_raw)
    assert not _rime.algebra_store_verify_verdict_file("f" * 40, str(good_path))
    tampered = bytearray(good_raw)
    tampered[-1] ^= 0x01
    assert not _rime.algebra_store_verify_verdict_bytes(good_name, bytes(tampered))
    float_fmt_id = "c" * 40
    float_fmt_path = tmp_path / stored.VERDICTS / f"{float_fmt_id}.json"
    float_fmt_raw = stored._framed(float_fmt_id, {"format": float(fmt), "optimum": 1.0, "chosen": [1.0]})
    float_fmt_path.write_bytes(float_fmt_raw)
    assert stored.verdict(good_name, 2).held is not None
    assert stored.verdict(float_fmt_id, 1) == stored.Verdict(None, refused=True)
    assert not _rime.algebra_store_verify_verdict_bytes(float_fmt_id, float_fmt_raw)
    assert not _rime.algebra_store_verify_verdict_file(float_fmt_id, str(float_fmt_path))
    for idx, rec in enumerate(_bad_verdict_records(fmt)):
        bad_id = f"{idx:040x}"
        assert not _rime.algebra_store_verify_verdict_bytes(bad_id, stored._framed(bad_id, rec)), rec
    legacy_body = json.dumps({"format": 2, "optimum": 1.0, "chosen": [1.0]}, sort_keys=True)
    legacy_sum = hashlib.blake2b(f"{good_name}\n{legacy_body}".encode(), digest_size=20).hexdigest()
    assert not _rime.algebra_store_verify_verdict_bytes(good_name, f"{legacy_sum}\n{legacy_body}".encode())
    assert not _rime.algebra_store_verify_verdict_file(good_name, str(tmp_path / stored.VERDICTS))
    assert not _rime.algebra_store_verify_verdict_file(good_name, str(tmp_path / "missing.json"))
    sym_id, sym_target = "d" * 40, tmp_path / "real_verdict.json"
    sym_target.write_bytes(stored._framed(sym_id, {"format": fmt, "optimum": 1.0, "chosen": [1.0]}))
    sym_path = tmp_path / stored.VERDICTS / f"{sym_id}.json"
    sym_path.symlink_to(sym_target)
    linked_dir_verdict = _assert_linked_verdicts_dir_refused(tmp_path, monkeypatch, good_name, good_raw)
    assert not _rime.algebra_store_verify_verdict_file(sym_id, str(sym_path))
    assert stored.verdict(sym_id, 1) == stored.Verdict(None, refused=True)
    oversized_id = "e" * 40
    oversized_payload = (
        f'{{"format":{fmt},"optimum":1.0,"chosen":[1.0]' + (" " * _rime.ALGEBRA_MAX_VERDICT_BYTES) + "}"
    ).encode()
    oversized_raw = _rime.algebra_store_encode(_rime.algebra_store_key_hex(oversized_id), oversized_payload)
    oversized_path = tmp_path / stored.VERDICTS / f"{oversized_id}.json"
    oversized_path.write_bytes(oversized_raw)
    assert not _rime.algebra_store_verify_verdict_bytes(oversized_id, oversized_raw)
    assert not _rime.algebra_store_verify_verdict_file(oversized_id, str(oversized_path))
    assert stored.verdict(oversized_id, 1) == stored.Verdict(None, refused=True)
    assert not _rime.algebra_store_write_verdict_file(
        "f" * 40, str(tmp_path / stored.VERDICTS / f"{'f' * 40}.json"), oversized_payload
    )
    bad_ver_id = "9" * 40
    bad_ver_path = tmp_path / stored.VERDICTS / f"{bad_ver_id}.json"
    bad_ver_body = (
        b"RIMEDER1" + (99).to_bytes(4, "little") + bytes.fromhex(_rime.algebra_store_key_hex(bad_ver_id))
        + (2).to_bytes(8, "little") + b"{}"
    )
    bad_ver_path.write_bytes(bad_ver_body)
    bad_ver_path.write_bytes(bad_ver_body + bytes.fromhex(_rime.blake3_file(str(bad_ver_path))))
    assert stored.verdict(bad_ver_id, 1) == stored.Verdict(None, refused=True)
    assert not _rime.algebra_store_verify_verdict_file(bad_ver_id, str(bad_ver_path))
    bad_path = tmp_path / stored.VERDICTS / f"{'a' * 40}.json"
    bad_path.write_bytes(bytes(tampered))
    derived_file, short_file = tmp_path / f"{good_name}.json", tmp_path / stored.VERDICTS / "short.json"
    derived_file.write_bytes(good_raw)
    short_file.write_bytes(good_raw)
    missing_verdict = tmp_path / stored.VERDICTS / f"{'b' * 40}.json"
    batch = [
        str(oversized_path), str(sym_path), str(linked_dir_verdict), str(bad_ver_path),
        str(float_fmt_path), str(good_path), str(bad_path), str(derived_file),
        str(short_file), str(missing_verdict),
    ]
    cli = subprocess.run(
        [sys.executable, "-m", "_rime_store", "verify", "-z"],
        input=b"\0".join(p.encode() for p in batch) + b"\0", capture_output=True, check=False, env=env,
    )
    assert cli.returncode == 0, cli.stderr.decode(errors="replace")
    assert cli.stdout.decode().splitlines() == [
        f"bad\t{oversized_path}\tinvalid verdict", f"bad\t{sym_path}\tinvalid verdict",
        f"bad\t{linked_dir_verdict}\tinvalid verdict", f"bad\t{bad_ver_path}\tinvalid verdict",
        f"bad\t{float_fmt_path}\tinvalid verdict", f"ok\t{good_path}",
        f"bad\t{bad_path}\tinvalid verdict", f"bad\t{derived_file}\tnot a verdict",
        f"bad\t{short_file}\tnot a verdict", f"bad\t{missing_verdict}\tinvalid verdict",
    ]
    pos = subprocess.run(
        [sys.executable, "-m", "_rime_store", "verify", str(good_path), str(bad_path)],
        capture_output=True, text=True, check=False, env=env,
    )
    assert pos.returncode == 0 and pos.stdout.splitlines() == [
        f"ok\t{good_path}", f"bad\t{bad_path}\tinvalid verdict",
    ], pos.stderr
    assert subprocess.run(
        [sys.executable, "-m", "_rime_store", "verify", "--unknown-flag"],
        capture_output=True, text=True, check=False, env=env,
    ).returncode != 0
