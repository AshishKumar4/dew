"""The recurrence template's turned calls (`recurrence.Hooks.turns`, Mamba-3's rotating basis) as a GPU
compiles them: a forked call's load rotation placed on a mesh, and a forward-only call's temporaries
(`templates.recurrence.turned`). Their numbers are the turned sites' (tests/test_recurrence_chunk.py,
tests/test_recurrence_stability.py)."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from test_recurrence_chunk import chunk_on

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk


def test_a_turned_forked_call_lowers_for_a_gpu_under_a_mesh():
    """A turned forked call (`Hooks.turns`, Mamba-3's: its documents' load rotation, `Forked.turning`) with
    entry writes, through the public chunked op on the template, lowered for an H100 under a mesh, as
    training runs every call (`jax.set_mesh`): each operand its shard spec (`_template_launch`), where the
    load rotation took none and the specs' zip with the operands refused the call under any mesh (row
    7973)."""
    from test_recurrence_chunk import TURNED, entered_draw, entering_documents

    operands = entering_documents(entered_draw(TURNED, 0, entries=True)[0])
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(lambda given: chunk_on('mosaic_gpu', TURNED, given)).trace(operands).lower(
            lowering_platforms=("cuda",))


@COMPILES_ON_CPU
def test_a_forward_only_turned_call_keeps_no_more_than_its_frames():
    """A bf16 turned call (`Hooks.turns`, Mamba-3's) without a gradient, compiled for a compile-only H100: its
    temporaries at most the same call's unturned and its frames' own: its keys and queries turned, in their
    dtype, and per token and head its frames' double float, their relative one and their rotation (six fp32
    numbers a pair, `turned.frames`, `_in_last_frame`), where the turned wrapper traced its launch's
    pullback for any call and its forward took the training launches, which keep each chunk's memories and
    inverses for a backward no one runs (audit KPM-04)."""
    from kernel_compile import lowered_for

    rows, length, heads, keys, values = 1, 1024, 2, 128, 128
    hooks = dataclasses.replace(recurrence.Hooks(decay='scalar', delta=False, write_gate=True, skip=True),
                                turns=2)
    pairs = (jax.ShapeDtypeStruct((rows, length, heads, keys), jnp.bfloat16),) * 2
    rest = (jax.ShapeDtypeStruct((rows, length, heads, values), jnp.bfloat16),
            jax.ShapeDtypeStruct((rows, length, heads), jnp.float32),
            jax.ShapeDtypeStruct((rows, length, heads), jnp.float32),
            jax.ShapeDtypeStruct((heads,), jnp.float32))
    turn = jax.ShapeDtypeStruct((rows, length, heads, 2), jnp.float32)
    framed = 2 * math.prod(pairs[0].shape) * 2 + 6 * math.prod(turn.shape) * 4

    def temporaries(fn, *operands) -> int:
        """The compiled program's temporaries' bytes (`memory_analysis`)."""
        analysis = lowered_for(fn, operands, "sm90").compile().memory_analysis()
        assert analysis is not None
        return analysis.temp_size_in_bytes

    def called(hooks):
        def call(query, key, value, g, beta, skip, *turn):
            operands = Chunk(query, key, value, log_decay=g, beta=beta, skip=skip,
                             turn=turn[0] if turn else None)
            return chunk_on('mosaic_gpu', hooks, operands)[0]
        return call

    whole = temporaries(called(hooks), *pairs, *rest, turn)
    unturned = temporaries(called(dataclasses.replace(hooks, turns=0)), *pairs, *rest)
    assert whole <= unturned + framed


@pytest.mark.parametrize("group", [1, 4])
def test_turned_halves_shares_one_pair_score_pass_with_block_isolation(group):
    """Row 7672: `turned._halves` computes the pair-score pass (`do @ v^T`, `compensated_difference`, `exp`)
    once per chunk while keeping each bisection level's contractions block-diagonal.
    Checks:
    1. Exactly one pair-score `dot_general` reducing the distinct value width `values != keys` (vs `log2(C/g)`
       before), regardless of how many compact block contractions follow.
    2. 8-seed Check 1 parity against the direct pairwise crossing formula with an interior document cut at
       token 37 so the root bisection level carries both valid and masked pairs."""
    from reference_error import assert_as_exact

    from dew.nn.kernels.templates.recurrence import turned

    rows, heads, chunks, length, keys, values, pairs = 1, 2, 1, 64, 16, 24, 8
    scale = 0.5

    def direct_crossing(query, key, phi, value, d_out, log, beta, ids, teams):
        """Direct reference for `turned._halves`: `sum_{u < t <= s} dA_su (J R(phi_s - phi_u) q_s) . k_u`
        over same-document, later-group pairs (runs in `query.dtype` for fp32 reference and float64 truth)."""
        work = turned.at_least_fp32(query.dtype)
        q, k, v, do = (jnp.asarray(x, work) for x in (query, key, value, d_out))
        p = jnp.asarray(phi[0], work) + jnp.asarray(phi[1], work)
        g = jnp.asarray(log[0], work) + jnp.asarray(log[1], work)
        b = jnp.asarray(beta, work)
        doc, team = (jnp.broadcast_to(t, b.shape) for t in (ids, teams))
        kept = (team[..., :, None] > team[..., None, :]) & (doc[..., :, None] == doc[..., None, :])
        lag = g[..., :, None] - g[..., None, :]
        da = (jnp.where(kept, jnp.einsum("...iv,...jv->...ij", do, v), 0.0)
              * jnp.exp(jnp.where(kept, lag, -jnp.inf))
              * jnp.where(kept, scale * b[..., None, :], 0.0))
        d_phi = p[..., :, None, :] - p[..., None, :, :]
        q_exp = jnp.broadcast_to(q[..., :, None, :], (*q.shape[:-2], length, length, keys))
        q_rot = turned.scan.rotated(q_exp, jnp.cos(d_phi), jnp.sin(d_phi))
        crossed = turned._crossed(q_rot, k[..., None, :, :]) * da[..., None]
        idx = jnp.arange(length)
        crosses = (idx[None, None, :] < idx[:, None, None]) & (idx[:, None, None] <= idx[None, :, None])
        return jnp.einsum("...sua,tsu->...ta", crossed, crosses.astype(work))

    def draw(seed: int):
        rng = np.random.default_rng([7672, group, seed])
        q = jnp.asarray(rng.standard_normal((rows, heads, chunks, length, keys)).astype(np.float32))
        k = jnp.asarray(rng.standard_normal((rows, heads, chunks, length, keys)).astype(np.float32))
        v = jnp.asarray(rng.standard_normal((rows, heads, chunks, length, values)).astype(np.float32))
        do = jnp.asarray(rng.standard_normal((rows, heads, chunks, length, values)).astype(np.float32))
        ang = rng.uniform(-0.5, 0.5, (rows, heads, chunks, length, pairs)).astype(np.float32)
        phi_f64 = np.cumsum(ang.astype(np.float64), axis=-2)
        phi_hi = phi_f64.astype(np.float32)
        phi_lo = (phi_f64 - phi_hi.astype(np.float64)).astype(np.float32)
        g_step = -rng.uniform(0.01, 0.25, (rows, heads, chunks, length)).astype(np.float32)
        log_f64 = np.cumsum(g_step.astype(np.float64), axis=-1)
        log_hi = log_f64.astype(np.float32)
        log_lo = (log_f64 - log_hi.astype(np.float64)).astype(np.float32)
        beta = jnp.asarray(rng.uniform(0.1, 1.0, (rows, heads, chunks, length)).astype(np.float32))
        # Interior cut at token 37 (off the 32-token midpoint) so the root level has valid and masked pairs.
        ids = jnp.broadcast_to((jnp.arange(length) >= 37).astype(jnp.int32), (rows, 1, chunks, length))
        teams = jnp.broadcast_to((jnp.arange(length) // group).astype(jnp.int32),
                                 (rows, 1, chunks, length))
        return (q, k, (jnp.asarray(phi_hi), jnp.asarray(phi_lo)), v, do,
                (jnp.asarray(log_hi), jnp.asarray(log_lo)), beta, ids, teams)

    def ours(query, key, phi, value, d_out, log, beta, ids, teams):
        return turned._halves(query, key, phi, value, d_out, log, beta, ids, teams,
                              scale=scale, group=group)

    def score_dots(jaxpr) -> list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
        found = []
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                (lhs_c, rhs_c), _ = eqn.params["dimension_numbers"]
                lshape = eqn.invars[0].aval.shape
                rshape = eqn.invars[1].aval.shape
                oshape = eqn.outvars[0].aval.shape
                if (len(lhs_c) == 1 and len(rhs_c) == 1
                        and lshape[lhs_c[0]] == values and rshape[rhs_c[0]] == values):
                    found.append((lshape, rshape, oshape))
            for param in eqn.params.values():
                sub = getattr(param, "jaxpr", param)
                if hasattr(sub, "eqns"):
                    found.extend(score_dots(sub))
        return found

    dots = score_dots(jax.make_jaxpr(ours)(*draw(0)).jaxpr)
    assert len(dots) == 1, (group, dots)
    assert dots[0][2][-2:] == (length, length), dots
    assert_as_exact(jax.jit(ours), jax.jit(direct_crossing), draw,
                    f"turned _halves shared score pass (group={group})", seeds=8,
                    truth_fn=jax.jit(direct_crossing))


def test_turned_halves_keeps_overflowing_tangents_isolated_by_block():
    """Sol Pass 1 F1 witness (row 7672): an overflowing key tangent in block 15 (key 60, rotated by +pi/4
    into midpoint 61) must not contaminate an unrelated earlier token (token 2) with NaN via off-block zeros
    under forward-mode differentiation."""
    from dew.nn.kernels.templates.recurrence import turned

    rows, heads, chunks, length, keys, values, pairs = 1, 1, 1, 64, 2, 2, 1
    q = jnp.ones((rows, heads, chunks, length, keys), jnp.float32)
    k = jnp.zeros((rows, heads, chunks, length, keys), jnp.float32)
    v = jnp.ones((rows, heads, chunks, length, values), jnp.float32)
    do = jnp.ones((rows, heads, chunks, length, values), jnp.float32)
    ang = np.zeros((rows, heads, chunks, length, pairs), np.float32)
    ang[..., 61, 0] = np.float32(math.pi / 4.0)
    ang[..., 62, 0] = np.float32(-math.pi / 4.0)
    phi_f64 = np.cumsum(ang.astype(np.float64), axis=-2)
    phi_hi = jnp.asarray(phi_f64.astype(np.float32))
    phi_lo = jnp.asarray((phi_f64 - phi_f64.astype(np.float32).astype(np.float64)).astype(np.float32))
    log = (jnp.zeros((rows, heads, chunks, length), jnp.float32),) * 2
    beta = jnp.ones((rows, heads, chunks, length), jnp.float32)
    ids = jnp.zeros((rows, 1, chunks, length), jnp.int32)
    teams = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32), (rows, 1, chunks, length))

    dk = jnp.zeros_like(k).at[..., 60, :].set(jnp.float32(2.6e38))

    def fn(key_):
        return turned._halves(q, key_, (phi_hi, phi_lo), v, do, log, beta, ids, teams, scale=1.0, group=1)

    _, dtang = jax.jit(lambda: jax.jvp(fn, (k,), (dk,)))()
    tok2 = np.asarray(dtang[..., 2, :])
    assert np.all(np.isfinite(tok2)) and np.all(tok2 == 0.0), tok2
