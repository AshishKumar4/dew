"""Dew's programs through Rime's algebra engine: traced regions priced and rewritten, their proofs, and the
store command that verifies verdict files. What the engine does with no traced program (its rewrites'
proofs, the calls it refuses, its verdict files) Rime's own suite holds (`AshishKumar4/rime`, `tests/`)."""

from __future__ import annotations

import functools
import sys

import jax
import jax.numpy as jnp
import rime as _rime
from jax.core import ShapedArray

from dew._rime import cost, op_work, pricing, terms
from dew._rime.algebra import TypedJobBuilder, decode_checked_dag
from dew.nn.kernels import setting

TERMS = ["identities", "contracted", "linear", "joined", "summed"]
"""The term rule sets a region's job here runs: Rime's that no dev-time tool alone takes."""


def _job(region, target, admitted, *, schedule="fused"):
    """Extract and price exactly the same typed nodes, literals and root contracts."""
    builder = TypedJobBuilder()
    _, roots = pricing.emit_bundle(builder, region)
    literals, expected = cost.region_contract(region, roots=roots)
    nodes = builder.build()
    prices = (target, schedule, *cost.region_payload(region, target))
    contract = {"root_name": "main", "literals": literals, "expected_roots": expected}
    solve = functools.partial(_rime.native_algebra_saturate_and_extract, *nodes, region.equations,
                              region.depth, admitted, *prices, **contract)
    price = functools.partial(_rime.native_algebra_price_traced_region, *nodes, *prices, **contract)
    return solve, price


def test_native_algebra_exact_milp_shared_choice_and_schedule_fidelity():
    """Shared-choice extraction agrees bit-for-bit on full reachable `Work` across greedy, B&B,
    and in-process HiGHS MILP (`exact_step_budget=0`)."""
    def shared_expr(a, b, c):
        # Factoring c into one product would lose the other output's reuse of a * c.
        prod_ac = a * c
        return prod_ac + (b * c), prod_ac + c

    value = ShapedArray((32, 32), jnp.float32)
    closed = jax.make_jaxpr(shared_expr)(value, value, value)
    region = terms.region(closed, {0: 4.0, 1: 4.0, 2: 4.0})
    solve, _ = _job(region, setting.target("sm90"), ["identities", "linear"])
    unchecked = solve(exact=False, checked=False, exact_step_budget=50_000)
    assert unchecked["certified_global"] is False and unchecked["solver_within_tol"] is False
    greedy = solve(exact=False, checked=True, exact_step_budget=50_000)
    bnb = solve(exact=True, exact_step_budget=50_000)
    milp = solve(exact=True, exact_step_budget=0)
    checked_milp = solve(exact=False, checked=True, exact_step_budget=0)
    assert bnb["certified_global"] is True and milp["certified_global"] is True
    assert milp["verdict_telemetry"]["solved"] >= 1
    assert checked_milp["verdict_telemetry"]["solved"] >= 1

    assert all(decode_checked_dag(outcome["dag"]) is not None for outcome in (bnb, milp, checked_milp))
    assert bnb["total_cost"][0]["valued"] == milp["total_cost"][0]["valued"]
    assert bnb["total_work"] == milp["total_work"]
    assert checked_milp["total_work"] == greedy["total_work"]


def test_native_algebra_product_work_and_sums():
    """Native product work (incl. 1-byte/4-bit dtypes) and sums planning."""
    target_h100 = setting.target("sm90")
    assert op_work.product_work(64, 128, 64, on=target_h100).operations == 64 * 128 * 64
    assert op_work.product_work(64, 128, 64, dtype=jnp.bfloat16, on=target_h100).flops > 0.0
    assert op_work.product_work(1, 1, 1, dtype=jnp.int4, on=target_h100).kept_bytes == 2.0
    pw_e8m0 = _rime.algebra_product_work(
        1, 1, 1, 1, "float8_e8m0fnu", [], asks_default=True, dot_arith=None, target=target_h100
    )
    assert pw_e8m0.kept_bytes == 2.0
    planned = pricing.sums_plan((((1,), (0,)), ((), ())), (16, 32), (32, 8))
    assert planned.extent == (16, 32, 8) and planned.axes == (1,)
    assert planned.spreads == ((0, 1), (1, 2)) and planned.laid is None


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

    solve, _ = _job(_rms_region(), setting.target("sm90"), TERMS, schedule="carry")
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


def test_native_egraph_end_to_end_pipeline_and_gil_detach(tmp_path):
    """The three traced workloads keep their root contracts and pay at most their unrevised price.
    An exact RMS extraction leaves other threads free to run while the solver writes its log."""
    target = setting.target("sm90")

    x, matrix = ShapedArray((16, 64), jnp.float32), ShapedArray((32, 64), jnp.bfloat16)
    regions = (
        terms.region(jax.make_jaxpr(lambda x: jnp.log(jnp.sum(jnp.exp(x), axis=-1)))(x)),
        terms.region(jax.make_jaxpr(lambda a, b, c: (a @ c) + (b @ c))(
            matrix, matrix, ShapedArray((64, 32), jnp.bfloat16))),
        _rms_region(),
    )
    for region in regions:
        solve, price = _job(region, target, TERMS)
        out = solve(compute_before=True, also_extract_stable=True, per_root_variants=4)
        assert decode_checked_dag(out["dag"]) is not None
        assert out["before_cost"] is not None
        before = out["before_cost"][0]["valued"]
        assert 0 < out["total_cost"][0]["valued"] <= before
        assert len(out["per_root_variants"]) == len(region.roots())
        assert price()["cost"][0]["valued"] == before == pricing.price_fused_unsaturated(region, target).value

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
        *tb_eq.build(), reg_eq.equations, reg_eq.depth, TERMS, [("lhs", "rhs"), ("lhs", "other")],
        *cost.region_payload(reg_eq), literals=cost.region_contract(reg_eq)[0],
    ) == ["reorders", "not_equal"]

    import subprocess

    from process_support import fresh_environment

    # If the solver holds the GIL while blocked writing to the FIFO, terminate the deadlocked pair.
    child = ("import sys; from test_rime_algebra import _extract_through_pipe; "
             "_extract_through_pipe(sys.argv[1])")
    subprocess.run([sys.executable, "-c", child, str(tmp_path / "log")],
                   env=fresh_environment(platforms="cpu"), check=True, timeout=15)
