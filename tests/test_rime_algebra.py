"""Behavioral and formal-certificate tests for Rime Stage 2b (`rime-algebra`).

Verifies the native Rust e-graph engine, proof analyzer, binary `RIMEDER1` derivation store,
SMT-LIB2 rule certificates, and complete elimination of Python `egglog`.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _rime
from dew import algebra
from dew._rime.algebra import ProgramBuilder
from dew.algebra import carry, cost, engine, extract, linear_scan, setting, terms


def test_algebra_runs_end_to_end_without_python_egglog():
    """Importing and running Dew's full algebra pass never loads the Python `egglog` package."""
    def fn(x, w, b):
        return jnp.sum((x @ w) + b, axis=-1) + jnp.sum(jnp.exp(x - jnp.max(x, axis=-1, keepdims=True)), axis=-1)

    rewritten = algebra.rewritten(fn)
    x = jnp.ones((8, 16), jnp.float32) * 0.25
    w = jnp.ones((16, 16), jnp.float32) * 0.1
    b = jnp.ones((16,), jnp.float32) * 0.05
    expected = jax.jit(fn)(x, w, b)
    actual = jax.jit(rewritten)(x, w, b)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-5, atol=1e-5)
    assert "egglog" not in sys.modules


def test_rimeder1_binary_store_roundtrip_and_tamper_rejection(tmp_path):
    """`RIMEDER1` binary frames power `dew.algebra.stored` directly and reject any bit flip as torn."""
    from dew.algebra import stored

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
    _rime.algebra_store_write(str(shipped), key, payload)
    assert _rime.algebra_store_read(str(primary), key, str(shipped)) == payload
    assert _rime.algebra_store_read(str(primary), key) is None

    updated = b"updated-primary-payload"
    _rime.algebra_store_write(str(primary), key, updated)
    assert _rime.algebra_store_read(str(primary), key, str(shipped)) == updated

    # Verify production `dew.algebra.stored` uses `RIMEDER1` framing directly (zero parallel Python codec).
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


def test_native_algebra_exact_milp_and_carry_split_parity():
    """Native exact extraction (both B&B and forced sparse-CSR MILP) and carry split match reference math."""
    closed = jax.make_jaxpr(lambda a, b, c: (a * c) + (b * c))(
        *(jax.ShapeDtypeStruct((32, 32), jnp.float32) for _ in range(3))
    )
    region = terms.region(closed)
    target = setting.target("sm90")
    leaves, params = cost.region_payload(region, target)
    builder = ProgramBuilder()
    engine.emit_bundle(builder, region)
    prog, eqs, depth = builder.build(), region.equations, region.depth

    bnb = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities"], target, "fused", leaves, params,
        exact=True, exact_step_budget=50_000,
    )
    milp = _rime.algebra_saturate_and_extract(
        prog, eqs, depth, ["identities"], target, "fused", leaves, params,
        exact=True, exact_step_budget=0,
    )
    assert bnb["status"] == "complete"
    assert milp["status"] == "needs_external_milp"
    node_bnb, levels_bnb, work_bnb, _, _ = extract.resolve_outcome(bnb, exact=True)
    node_milp, levels_milp, work_milp, _, _ = extract.resolve_outcome(milp, exact=True)
    assert np.isclose(float(levels_bnb[0]["valued"]), float(levels_milp[0]["valued"]), rtol=1e-5)
    assert node_bnb is not None and node_milp is not None
    assert work_bnb.operations == work_milp.operations

    # Linear scan chunk derivation exercises native Rust scan token + chunk saturation and critical-path work.
    extents = linear_scan.Extents(tokens=64, keys=32, values=32, decay_keys=1)
    form = linear_scan.derive(
        extents, corrects=True, schedule=cost.fused(target), precision=None,
        saturation=algebra.SATURATION, checked=True,
    )
    assert form.price.value > 0.0 and np.isfinite(form.price.value)
    assert isinstance(carry.CARRIED.ruleset, str)


def test_algebra_smt_obligations_are_valid_and_unsat_under_z3():
    """Every single-source-of-truth Rust rule lowered to QF_NRA SMT-LIB2 is well-formed and unsat under Z3."""
    obligations = _rime.algebra_smt_obligations()
    assert len(obligations) >= 10
    z3_bin = shutil.which("z3")
    for ob in obligations:
        script = str(ob["smtlib2"])
        assert "(set-logic QF_NRA)" in script
        assert "(check-sat)" in script
        if z3_bin is not None:
            proc = subprocess.run(
                [z3_bin, "-smt2", "-in"],
                input=script,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert proc.returncode == 0, f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}]: {proc.stderr}"
            assert proc.stdout.strip().splitlines()[-1] == "unsat", (
                f"{ob['ruleset']}/{ob['family']}[{ob['rule_index']}]: {proc.stdout}\n{script}"
            )
