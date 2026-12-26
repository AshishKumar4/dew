"""Dew's programs through Rime's algebra engine: traced regions priced and rewritten, their proofs, and the
store that keeps their derivations. What the engine does with no traced program (its rewrites' proofs, the
calls it refuses, its verdict files) Rime's own suite holds (`AshishKumar4/rime`, `tests/`)."""

from __future__ import annotations

import functools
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


def test_a_stored_derivation_reads_back_under_its_own_name_alone(tmp_path):
    """The catalogue owns verified derivations and its manifest entries. Foreign files block publication."""
    import hashlib
    import json
    from pathlib import Path

    from tool_support import run_from

    from dew import _files

    name, record = "a" * 40, {"format": stored.FORMAT, "ok": True}
    framed = stored._framed(name, record)
    assert stored._record(name, framed) == record
    for held, raw in (("b" * 40, framed), (name, framed[:-1] + bytes([framed[-1] ^ 1]))):
        with pytest.raises(stored.Torn):
            stored._record(held, raw)

    directory = tmp_path / "derived"
    directory.mkdir()
    current, old = Path(f"{name}.json"), Path("b" * 40 + ".json")
    (directory / current).write_bytes(framed)
    body = json.dumps({"format": 1, "forms": []})
    digest = hashlib.blake2b(f"{old.stem}\n{body}".encode(), digest_size=20).hexdigest()
    (directory / old).write_text(f"{digest}\n{body}")
    with run_from("derived_catalogue", "tools") as catalogue:
        held = {current: "file", old: "file"}
        assert not catalogue._foreign({}, held, directory)
        (directory / old).write_bytes(framed)
        assert catalogue._foreign({}, held, directory) == {old}
        manifest = Path(catalogue.CATALOGUE_MANIFEST)
        (directory / manifest).write_text(json.dumps(
            {"owner": catalogue.CATALOGUE_OWNER, "format": 1, "entries": [old.name]}))
        held[manifest] = "file"
        assert not catalogue._foreign({}, held, directory)
        notes = Path("notes.txt")
        (directory / notes).write_text("user file")
        assert catalogue._foreign({}, {**held, notes: "file"}, directory) == {notes}
        with pytest.raises(FileExistsError), _files.swapped(directory, catalogue._foreign):
            pass
        assert (directory / notes).read_text() == "user file"


def _extraction(region, target, admitted, *, schedule="fused"):
    """One typed job, including its price tables and root contracts, under each solver being compared."""
    builder = TypedJobBuilder()
    _, roots = pricing.emit_bundle(builder, region)
    literals, expected = cost.region_contract(region, roots=roots)
    return functools.partial(
        _rime.native_algebra_saturate_and_extract, *builder.build(), region.equations, region.depth,
        admitted, target, schedule, *cost.region_payload(region, target), root_name="main",
        literals=literals, expected_roots=expected)


def _exact_sum(*options):
    from dew._cache import ALGEBRA
    from dew.telemetry import derivations

    value = ShapedArray((16,), jnp.float32)
    closed = jax.make_jaxpr(lambda a, b, c, d: (a + b) + (c + d))(value, value, value, value)
    solve = _extraction(terms.region(closed), setting.target("sm90"), ["identities"])
    writable, shipped = extract.verdict_cache_dirs()
    with derivations.scope():
        raw = solve(exact=True, exact_step_budget=0, oracle_options=[*ALGEBRA.value.oracle, *options],
                    verdict_writable_dir=writable, verdict_fallback_dirs=shipped)
        form, levels, *_ = extract.resolve_native_outcome(raw)
        return [repr(form), float(levels[0]["valued"]), derivations.verdicts()]


def test_an_exact_extractions_verdict_is_read_only_where_its_solve_would_be_the_same(tmp_path, monkeypatch):
    """A verdict replays across hash seeds, including after repair. Changing the oracle or store requires
    a solve, and a writable path naming the shipped directory never writes to it."""
    from process_support import fresh

    def in_process(seed):
        return fresh("import json; from test_rime_algebra import _exact_sum; print(json.dumps(_exact_sum()))",
                     platforms="cpu", variables={"PYTHONHASHSEED": str(seed)})

    store = tmp_path / "shared"
    monkeypatch.setenv("DEW_DERIVED_DIR", str(store))
    form, price, cold = in_process(1)
    records = list((store / "verdicts").glob("*.bin"))
    assert records and cold == {"solved": len(records)}
    replay = [form, price, {"held": len(records)}]
    assert in_process(2) == replay
    assert _exact_sum(("time_limit", 1e6)) == [form, price, cold]

    with monkeypatch.context() as other:
        other.setenv("DEW_DERIVED_DIR", str(tmp_path / "elsewhere"))
        assert _exact_sum() == [form, price, cold]
        readonly = tmp_path / "shipped"
        readonly.mkdir()
        other.setenv("DEW_DERIVED_DIR", str(readonly))
        other.setenv("DEW_DERIVATIONS", str(readonly))
        assert _exact_sum() == [form, price, cold]
        assert not (readonly / "verdicts").exists()
        other.setenv("DEW_DERIVATIONS", str(store))
        assert _exact_sum() == replay

    for record in records:
        record.write_bytes(b"torn")
    assert _exact_sum() == [form, price, {"refused": len(records)}]
    assert in_process(3) == replay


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
    solve = _extraction(region, setting.target("sm90"), ["identities", "linear"])
    unchecked = solve(exact=False, checked=False, exact_step_budget=50_000)
    assert unchecked["certified_global"] is False and unchecked["solver_within_tol"] is False
    greedy = solve(exact=False, checked=True, exact_step_budget=50_000)
    bnb = solve(exact=True, exact_step_budget=50_000)
    milp = solve(exact=True, exact_step_budget=0)
    checked_milp = solve(exact=False, checked=True, exact_step_budget=0)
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
    closed = jax.make_jaxpr(double_neg)(ShapedArray((16,), jnp.float32))
    solve = _extraction(terms.region(closed), target_h100, [])
    without_rt, with_rt = solve(), solve(extra_rulesets=runtime)
    assert decode_checked_dag(without_rt["dag"]) != Term.bundle((Term.leaf(0),))
    assert decode_checked_dag(with_rt["dag"]) == Term.bundle((Term.leaf(0),))

    # Invalid argument sorts and an unbound RHS are separate failures of a runtime rule.
    integer = _pattern("x", "i64")
    for name, bad in (("bad_sort", _rewrite(_negated(integer, _pattern("p")), integer)),
                      ("unbound", _rewrite(_pattern("a"), _pattern("y")))):
        family = rules.RuleFamily(name, (bad,), rules.Drawn(((4,),)))
        with pytest.raises(ValueError):
            rules.Rules.declared(name, "exact", (family,), "test")

    # A scan's schedule supplies its target, regardless of the ambient device.
    def price(target):
        return linear_scan.derive(
            linear_scan.Extents(tokens=64, keys=32, values=32, decay_keys=1), corrects=True,
            schedule=rime_facts.Fused(target), precision=None, saturation=algebra.SATURATION, checked=True,
        ).price.value

    h100, a100 = price(target_h100), price(target_a100)
    assert 0 < h100 < np.inf and 0 < a100 < np.inf and h100 != a100
    with pytest.raises(TypeError):
        cost.schedule_name(object())


def _rms_region():
    def rms(x, w):
        return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * w

    return terms.region(jax.make_jaxpr(rms)(ShapedArray((16, 64), jnp.float32),
                                            ShapedArray((64,), jnp.float32)))


def _extract_through_pipe(path):
    """The solver's log exceeds the pipe's capacity. The reader must run during the native call."""
    import fcntl
    import os
    from concurrent.futures import ThreadPoolExecutor

    admitted = [rs.name for rs in rules.admitted(accurate=False)]
    solve = _extraction(_rms_region(), setting.target("sm90"), admitted, schedule="carry")
    os.mkfifo(path)
    with open(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb", buffering=0) as reader:
        os.set_blocking(reader.fileno(), True)
        capacity = fcntl.fcntl(reader, fcntl.F_SETPIPE_SZ, 4096)
        pin = os.open(path, os.O_WRONLY)

        def write():
            try:
                return solve(exact=True, exact_step_budget=0, also_extract_stable=True,
                             oracle_options=[("output_flag", True), ("log_file", path)])
            finally:
                os.close(pin)

        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(write)
            total = overlap = 0
            while chunk := reader.read(256):
                total += len(chunk)
                if not worker.done():
                    overlap += len(chunk)
            assert decode_checked_dag(worker.result()["dag"]) is not None
        assert total > capacity + 256 and overlap > 0, (capacity, total, overlap)


def test_proofs_nan_guard_norm_track_and_primitive_identity():
    """Prove facts through nested calls, keeping invalid roots and foreign primitives opaque."""
    def proof(fn, shape=(2,), dtype=jnp.float32):
        graph = jax.make_jaxpr(fn)(ShapedArray(shape, dtype)).jaxpr
        _, facts = terms.proven(graph, deep=True)
        return facts.get(graph.outvars[0])

    def guarded(op):
        def select(x):
            t = op(x)
            d = t - jnp.float32(1)
            return jax.lax.select_n(d != d, jnp.ones_like(t), t)
        return select

    def normalized(x):
        return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + jnp.float32(1))

    # A subtraction with NaN on its left cannot establish a number, even through normalization.
    for op, shape in ((jnp.sqrt, (2,)), (lambda x: normalized(jnp.sqrt(x)), (1, 2))):
        fn = guarded(op)
        out = fn(jnp.asarray([-1., 4.], jnp.float32).reshape(shape))
        assert np.isnan(np.asarray(out).flat[0])
        facts = proof(fn, shape)
        assert not facts.number and not facts.finite and not facts.unit_norm

    # The other side of the same guard is finite for exp. A widening normalization stays bounded
    # through deeper calls than the former inliner would visit.
    good = proof(guarded(jnp.exp))
    assert good.number and good.finite

    def normalize(x):
        wide = x.astype(jnp.float32)
        denom = jax.lax.rsqrt(jnp.sum(wide * wide, axis=-1, keepdims=True) + jnp.float32(1e-6))
        return (wide * denom).astype(x.dtype)

    nested = normalize
    for _ in range(8):
        nested = jax.jit(nested)
    deep = proof(nested, (2, 4), jnp.bfloat16)
    assert deep.unit_norm and deep.finite and deep.number

    # Only JAX's slice transfers tanh's facts. Another primitive of the same name can produce NaNs.
    foreign = Primitive("slice")
    foreign.def_impl(jnp.sqrt)
    foreign.def_abstract_eval(lambda x: ShapedArray(x.shape, x.dtype))

    def sliced(x):
        return foreign.bind(jnp.tanh(x))

    assert np.isnan(np.asarray(sliced(jnp.asarray([-1., 4.], jnp.float32)))[0])
    assert proof(sliced) is None
    real = proof(lambda x: jax.lax.slice(jnp.tanh(x), (0,), (2,)), (4,))
    assert real.finite and real.number


def test_typed_prng_key_and_float0_cotangent_boundaries():
    """Pricing reads a PRNG key's bytes and a symbolic zero's absence of bytes. Mixed integer powers
    trace and FP6 inputs widen to real sums under Dew's rewrites."""
    import dew

    reduce = dew.jit(lambda x: jnp.sum(x.astype(jnp.float32), axis=-1))
    for dtype in (jnp.float6_e2m3fn, jnp.float6_e3m2fn):
        out = reduce(jnp.ones((4, 8), dtype=dtype))
        assert out.dtype == jnp.float32
        np.testing.assert_array_equal(out, np.full((4,), 8.0, dtype=np.float32))

    def priced(fn, *avals):
        target = setting.target("sm90")
        closed = jax.make_jaxpr(fn)(*avals)
        assert np.isfinite(pricing.priced(closed, target).value)
        return cost.region_payload(terms.region(closed), target)[0]

    def stochastic(key, x):
        return x * jnp.float32(2) + jax.random.normal(key, x.shape, dtype=jnp.float32)

    keys = priced(stochastic, jax.eval_shape(jax.random.key, 0), ShapedArray((8, 8), jnp.float32))
    assert keys[0]["dtype"].startswith("prng_key:") and keys[0]["itemsize"] == 8
    priced(jax.lax.pow, ShapedArray((4, 8), jnp.float32), ShapedArray((4, 8), jnp.int32))

    vector = ShapedArray((4,), jnp.float32)
    leaves = priced(lambda a, z: a + jnp.float32(1), vector, ShapedArray((4,), jax.dtypes.float0))
    assert leaves[1]["dtype"] == "float0" and leaves[1]["itemsize"] == 0
    assert terms.input_proof(1.0, jax.dtypes.float0) == (None, _rime.ALGEBRA_NOWHERE)

    def mixed_vjp_cotangent(x, indices, ct_out):
        _, vjp_fn = jax.vjp(lambda a, i: a + i.astype(jnp.float32), x, indices)
        return vjp_fn(ct_out)

    closed_vjp = jax.make_jaxpr(mixed_vjp_cotangent)(vector, ShapedArray((4,), jnp.int32), vector)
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
    np.testing.assert_array_equal(dy_np[:3], [1.0, 0.0, 0.5])


def _assert_native_scan(target) -> None:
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


def test_native_egraph_end_to_end_pipeline_and_gil_detach(tmp_path):
    """The three traced workloads keep their root contracts and pay at most their unrevised price.
    An exact RMS extraction leaves other threads free to run while the solver writes its log."""
    target = setting.target("sm90")
    admitted = [rs.name for rs in rules.admitted(accurate=False)]

    x, matrix = ShapedArray((16, 64), jnp.float32), ShapedArray((32, 64), jnp.bfloat16)
    regions = (
        terms.region(jax.make_jaxpr(lambda x: jnp.log(jnp.sum(jnp.exp(x), axis=-1)))(x)),
        terms.region(jax.make_jaxpr(lambda a, b, c: (a @ c) + (b @ c))(
            matrix, matrix, ShapedArray((64, 32), jnp.bfloat16))),
        _rms_region(),
    )
    for region in regions:
        out = _extraction(region, target, admitted)(
            compute_before=True, also_extract_stable=True, per_root_variants=4)
        assert decode_checked_dag(out["dag"]) is not None
        assert out["before_cost"] is not None
        assert 0 < out["total_cost"][0]["valued"] <= out["before_cost"][0]["valued"]
        assert len(out["per_root_variants"]) == len(region.roots())
        assert pricing.price_fused_unsaturated(region, target).value == out["before_cost"][0]["valued"]

    # Distributivity joins the first two roots and keeps the third distinct.
    value = ShapedArray((16, 32), jnp.float32)
    closed_eq = jax.make_jaxpr(lambda a, b, c: ((a * c) + (b * c), (a + b) * c, a))(value, value, value)
    reg_eq = terms.region(closed_eq, {0: 4.0, 1: 4.0, 2: 4.0})
    tb_eq = TypedJobBuilder()
    pricing.emit_region(tb_eq, reg_eq, include_summed=True)
    for name, root in zip(("lhs", "rhs", "other"), reg_eq.outputs, strict=True):
        assert root is not None
        tb_eq.emit_root(name, root)
    assert _rime.native_algebra_check_equivalences(
        *tb_eq.build(), reg_eq.equations, reg_eq.depth, admitted, [("lhs", "rhs"), ("lhs", "other")],
        *cost.region_payload(reg_eq), literals=cost.region_contract(reg_eq)[0],
    ) == ["reorders", "not_equal"]

    _assert_native_scan(target)
    if sys.platform == "linux":
        import subprocess

        from process_support import fresh_environment

        # If the solver holds the GIL while blocked writing to the FIFO, terminate the deadlocked pair.
        child = ("import sys; from test_rime_algebra import _extract_through_pipe; "
                 "_extract_through_pipe(sys.argv[1])")
        subprocess.run([sys.executable, "-c", child, str(tmp_path / "log")],
                       env=fresh_environment(platforms="cpu"), check=True, timeout=15)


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
    nodes, seeds, _ = tb.take_delta()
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
        assert sess.has_func(func_id("walked"), [tb.handle_of(red)])
        assert sess.lookup_i64(func_id("walked"), [tb.handle_of(red)]) == 1
        tb.emit_set("walked", (leaf,), 1)
        tb.emit_relation("local", leaf)
        sess.ingest_delta(*tb.take_delta())
        assert sess.check_rel(rel_id("local"), [tb.handle_of(leaf)])
        assert sess.has_func(func_id("walked"), [tb.handle_of(leaf)])
        assert sess.lookup_i64(func_id("walked"), [tb.handle_of(leaf)]) == 1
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
