"""The recurrence template's turned calls (`recurrence.Hooks.turns`, Mamba-3's rotating basis) as a GPU
compiles them and over forked calls adding a second table slot (`Chunk.adds`, row 8284): a forked call's
load rotation placed on a mesh, its added-slot walks and crossing gradients, and a forward-only call's
temporaries (`templates.recurrence.turned`). Their other numbers are the turned sites'
(tests/test_recurrence_chunk.py, tests/test_recurrence_stability.py)."""


import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import dew_path
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    CHUNK,
    DOCUMENTS,
    LENGTH,
    TURNED,
    chunk_on,
    cotangents,
    document_by_document,
    draw,
    entered_draw,
    entering_documents,
    formed,
    narrowed_draw,
)

from dew.algebra import scan
from dew.nn.kernels import generation
from dew.nn.kernels.recurrence_chunk import Chunk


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
    groups = length // group
    assert dots[0][2][-3:] == (groups * (groups - 1) // 2, group, group), dots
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


@pytest.mark.parametrize("kernel", ["xla", "mosaic_gpu"])
def test_turned_forked_adds_large_slots_stay_finite_under_first_decay(kernel):
    """Two-token turned document adding two `[M/2, M/2]` given slots (`M = 3 * 2^126`) with no writes,
    turns `(0, pi/4)` and decays `(1/4, 1)` on both public routes: rotating the opening sum into the
    document's last-token frame produces `sqrt(2) * M > FLT_MAX` before the walk applies the decay unless
    the rotated load carries a power-of-two scale (`table.Taking.before`, `recurrence_forked._opened_scaled`).
    Both routes stay finite and match float64 `document_by_document` under check 1."""
    base = narrowed_draw(TURNED, 0)[0]
    assert base.state is not None and base.turn is not None
    assert base.log_decay is not None and base.beta is not None
    rows, heads = base.query.shape[0], base.value.shape[2]
    keys, values = base.key.shape[3], base.value.shape[3]
    key_heads, dtype = base.key.shape[2], base.query.dtype
    docs, loads, stores, adds = ((0,),) * rows, ((1,),) * rows, ((0,),) * rows, ((2,),) * rows
    log_decay = jnp.broadcast_to(
        jnp.asarray([math.log(0.25), 0.0], jnp.float32)[None, :, None], (rows, 2, heads))
    turn = jnp.zeros((rows, 2, heads, TURNED.turns), jnp.float32).at[:, 1, :, 0].set(np.float32(math.pi / 4))
    zeros_k = jnp.zeros((rows, 2, key_heads, keys), dtype)
    zeros_v = jnp.zeros((rows, 2, heads, values), dtype)
    zeros_b = jnp.zeros((rows, 2, heads), jnp.float32)
    skip = jnp.zeros((heads,), jnp.float32)

    def build(magnitude, q_vals):
        state = jnp.zeros((rows, 2, heads, keys, values), jnp.float32)
        state = state.at[:, :, :, :2, :].set(magnitude * np.float32(0.5))
        q = jnp.zeros((rows, 2, key_heads, keys), dtype).at[:, :, :, :2].set(jnp.asarray(q_vals, dtype))
        return Chunk(q, zeros_k, zeros_v, log_decay=log_decay, beta=zeros_b, state=state,
                     skip=skip, turn=turn)

    def ours(op):
        return chunk_on(kernel, TURNED,
                        entering_documents(op, documents=docs, loads=loads, stores=stores, adds=adds),
                        chunk_size=CHUNK)

    def truth(op):
        return document_by_document(TURNED, op, documents=docs, loads=loads, stores=stores, adds=adds)

    # Deterministic witness: M = 3 * 2^126 overflows on -pi/4 rotation before decay, finite after.
    exact_m = np.float32(3.0 * 2.0 ** 126)
    det_op = build(exact_m, np.float32(0.25))
    det_out, det_final = jax.jit(ours)(det_op)
    assert np.all(np.isfinite(np.asarray(det_out))) and np.all(np.isfinite(np.asarray(det_final)))
    assert np.any(np.asarray(det_final[:, :, :2, :]) != 0)

    def draw(seed: int):
        if seed == 0:
            return (det_op,)
        rng = np.random.default_rng([82840, seed])
        mag = np.float32(rng.uniform(2.9, 3.25) * 2.0 ** 126)
        q_vals = rng.uniform(0.15, 0.35, (rows, 2, key_heads, 2)).astype(np.float32)
        return (build(mag, q_vals),)

    assert_as_exact(jax.jit(ours), jax.jit(truth), draw,
                    f"turned forked adds rotated load scale ({kernel})", seeds=8, truth_fn=jax.jit(truth))


@pytest.mark.parametrize("packed", [False, True], ids=["one", "packed"])
def test_a_16_bit_turned_calls_gradient_traces_on_an_explicit_row_axis(packed):
    """A bf16 turned call under the run's fast forms, its frames plain (`turned.plain_frames`), traced with
    its gradient on rows an Explicit axis splits, over one sequence and packed documents: its results placed
    as its rows are. The plain frames' chunk walk seeded whole met the rows it sums split, a carry JAX's scan
    refuses."""
    mesh = jax.make_mesh((2,), ("data",), (jax.sharding.AxisType.Explicit,), devices=jax.devices()[:2])
    rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    (operands,) = draw(TURNED, packed=packed, seed=0)
    operands = dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                                for name in ("query", "key", "value")})
    # Every rows-led array split by its rows; the skip, a value head's, whole.
    placed = jax.tree.map(lambda x: jax.device_put(x, rows) if x.ndim > 1 else x,
                          (operands, cotangents(operands, 0)))
    with jax.set_mesh(mesh):
        (output, final), gradients = jax.eval_shape(
            jax.jit(with_gradients(lambda given: chunk_on("xla", TURNED, given, chunk_size=CHUNK))), *placed)
    for result in (output, final, gradients.turn, gradients.key):
        assert jax.typeof(result).sharding.spec[0] == "data"


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize("length", [LENGTH, 1], ids=["sequence", "one token"])
def test_a_16_bit_turned_calls_first_turn_turns_the_memory_it_enters(length):
    """A bf16 turned call's first token's turn under the run's fast forms (its turns' gradient
    `turned._frames_turn_gradient`, mamba_ssm's sum of its frames' derivatives) turns its whole first
    document's frames alike, so of its operands only the memory entering, by minus that turn: its gradient
    on par from float64 with the gradient of the memory turned back by an angle before the call (check 1,
    the angle's derivative JAX's, through `scan.rotated`), where the memory's term left out leaves it zero.
    Each later token's, its frames' derivatives summed, is held to mamba_ssm's (test_mamba3's bf16 sites); a
    call of one token's, its continuation's, its memory term alone."""
    def drawn(seed):
        (operands,) = draw(TURNED, packed=False, seed=seed, length=length)
        operands = dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                                    for name in ("query", "key", "value")})
        return (operands, *cotangents(operands, seed))

    def gradient(argument):
        def run(operands, d_out, d_final):
            def loss(turn, angle):
                state = scan.rotated(operands.state, jnp.cos(angle)[:, :, None], -jnp.sin(angle)[:, :, None],
                                     axis=-2)
                out, final = chunk_on("xla", TURNED, dataclasses.replace(operands, turn=turn, state=state),
                                      chunk_size=CHUNK)
                wide = jnp.promote_types(out.dtype, jnp.float32)
                return (jnp.vdot(out.astype(wide), d_out.astype(wide))
                        + jnp.vdot(final.astype(wide), d_final.astype(wide)))

            angle = jnp.zeros_like(operands.turn[:, 0])
            found = jax.grad(loss, argnums=argument)(operands.turn, angle)
            return found[:, 0] if argument == 0 else found

        return jax.jit(formed("fast", run))

    assert_as_exact(gradient(0), dew_path(gradient(1)), drawn, f"{TURNED} bf16 first turn of {length}",
                    seeds=8)


def test_a_turned_forked_call_adding_a_slot_lowers_with_gradient_under_a_mesh():
    """A turned forked call adding a second table slot (`Chunk.adds`, row 8284) with entry writes lowers both
    its forward and its gradient on the template for an H100 under a mesh (`_turned_launch`,
    `_template_launch`)."""
    operands, seeded = entered_draw(TURNED, 0, entries=True)
    operands = entering_documents(operands, added=True)
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(lambda given: chunk_on('mosaic_gpu', TURNED, given)).trace(operands).lower(
            lowering_platforms=("cuda",))
        jax.jit(with_gradients(lambda given: chunk_on('mosaic_gpu', TURNED, given))).trace(
            operands, seeded).lower(lowering_platforms=("cuda",))


def test_turned_forked_adds_cancelling_given_slots_do_not_overflow_on_template():
    """Two given slots `[M, M]` and `[-M, -M]` (`M = 3 * 2^126`) summed under a `-pi/4` load rotation cancel
    to exact zero on the interpreted Mosaic template (`table.Taking.before` sums both slots before rotating;
    rotating each slot first overflowed to `inf + -inf = NaN`)."""
    operands = narrowed_draw(TURNED, 0)[0]
    assert operands.state is not None and operands.turn is not None
    assert operands.log_decay is not None and operands.beta is not None
    magnitude = np.float32(3.0 * 2.0 ** 126)
    shape = (operands.state.shape[0], 2, *operands.state.shape[2:])
    state = (jnp.zeros(shape, operands.state.dtype)
             .at[:, 0, :, :2, :].set(magnitude)
             .at[:, 1, :, :2, :].set(-magnitude))
    turn = jnp.zeros_like(operands.turn)
    for row, begins in enumerate(DOCUMENTS):
        turn = turn.at[row, jnp.asarray(begins), :, 0].set(np.float32(math.pi / 4))
    loads, stores, adds = ((1, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 0, 0)), ((2, 0, 0), (2, 0, 0))
    cancelling = dataclasses.replace(
        operands,
        query=jnp.ones_like(operands.query),
        key=jnp.zeros_like(operands.key),
        value=jnp.zeros_like(operands.value),
        log_decay=jnp.zeros_like(operands.log_decay),
        beta=jnp.zeros_like(operands.beta),
        state=state,
        turn=turn,
    )
    out, final = jax.jit(
        lambda op: chunk_on('mosaic_gpu', TURNED,
                            entering_documents(op, loads=loads, stores=stores, adds=adds),
                            chunk_size=CHUNK))(cancelling)
    assert np.all(np.isfinite(np.asarray(out))) and np.all(np.isfinite(np.asarray(final)))
    np.testing.assert_array_equal(np.asarray(out), 0.0)
    np.testing.assert_array_equal(np.asarray(final), 0.0)


@pytest.mark.parametrize("topology", [
    pytest.param((((1, 0, 0), (1, 2, 0)), ((1, 0, 0), (1, 2, 0)), ((0, 2, 2), (0, 0, 2))), id="zero-load",
                 marks=pytest.mark.check1_shards(seeds=32, per_task=32)),
    pytest.param((((1, 2, 2), (1, 2, 3)), ((1, 0, 0), (1, 2, 0)), ((0, 2, 2), (0, 0, 3))), id="same-slot",
                 marks=pytest.mark.check1_shards(seeds=32, per_task=32)),
])
def test_turned_forked_adds_edge_topologies_hold_first_and_second_order(topology):
    """Turned forked calls where a document loads slot zero while adding a stored slot (`zero-load`) or loads
    and adds the same stored slot (`same-slot`, doubling its state and storing-document turn gradient): both
    first-order VJP and second-order JVP of the turn gradient hold check 1 against each document alone.
    Thirty-two draws a map task: compiling its programs dominates a cold task, its draws little beside it."""
    loads, stores, adds = topology

    def draw(seed):
        operands, seeded = entered_draw(TURNED, seed)
        assert operands.turn is not None
        rng = np.random.default_rng([8284, seed])
        turn_dir = jnp.asarray(rng.standard_normal(operands.turn.shape), operands.turn.dtype)
        return operands, seeded, turn_dir

    def evaluated(run):
        def step(operands, seeded, turn_dir):
            out, grads = with_gradients(run)(operands, seeded)

            def turn_grad(turn):
                return with_gradients(run)(dataclasses.replace(operands, turn=turn), seeded)[1].turn

            _, d2_turn = jax.jvp(turn_grad, (operands.turn,), (turn_dir,))
            return out, grads, d2_turn

        return step

    ours = evaluated(lambda op: chunk_on(
        'xla', TURNED, entering_documents(op, loads=loads, stores=stores, adds=adds), chunk_size=CHUNK))
    alone = evaluated(lambda op: document_by_document(TURNED, op, loads=loads, stores=stores, adds=adds))
    assert_as_exact(ours, alone, draw, f"turned forked adds {topology}", seeds=32, truth_fn=alone)


def test_turned_forked_adds_large_state_keeps_gradients_finite():
    """A turned forked call adding two `1.25 * 2^125` given slots (past `2^125`, triggering `_entering`'s
    power-of-two scale guard) and a one-token consumer loading and adding the same stored slot with a
    `3 * 2^126` readout cotangent (so adding it twice overflows fp32 without `_gather_slot`'s scale guard):
    every output and gradient stays finite and the storing document's turn gradient matches float64."""
    from dew.nn.kernels.templates.recurrence import turned

    loads, stores, adds = ((1, 1, 2), (1, 1, 2)), ((1, 0, 0), (1, 0, 0)), ((1, 1, 1), (1, 1, 2))
    operands, seeded = entered_draw(TURNED, 0)
    assert operands.state is not None and operands.log_decay is not None
    # Keep q @ (slot1 + slot2) and do @ (slot1 + slot2) in fp32 while state > 2^125 triggers _entering.
    scaled = dataclasses.replace(
        operands, query=operands.query * (2.0 ** -6),
        state=jnp.full_like(operands.state, 1.25 * 2.0 ** 125),
        log_decay=jnp.full_like(operands.log_decay, -2.0))
    scaled_cot = (seeded[0] * (2.0 ** -6), seeded[1] * (2.0 ** -6))

    def ours(op, cot):
        return with_gradients(
            lambda given: chunk_on(
                'xla', TURNED, entering_documents(given, loads=loads, stores=stores, adds=adds),
                chunk_size=CHUNK))(op, cot)

    def reference(op, cot):
        return with_gradients(
            lambda given: document_by_document(TURNED, given, loads=loads, stores=stores, adds=adds))(op, cot)

    found = jax.jit(ours)(scaled, scaled_cot)
    with jax.enable_x64():
        wide_op = jax.tree.map(
            lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, scaled)
        wide_cot = jax.tree.map(lambda x: x.astype(jnp.float64), scaled_cot)
        truth = jax.jit(reference)(wide_op, wide_cot)
    tiny, huge = float(np.finfo(np.float32).tiny), float(np.finfo(np.float32).max)
    for got, exact in zip(jax.tree.leaves(found), jax.tree.leaves(truth), strict=True):
        got_np, exact_np = np.asarray(got), np.asarray(exact)
        if not np.issubdtype(got_np.dtype, jnp.floating):
            continue
        normal = np.isfinite(exact_np) & ((exact_np == 0.0) | ((np.abs(exact_np) >= tiny)
                                                                & (np.abs(exact_np) <= huge)))
        assert np.all(np.isfinite(got_np[normal])), (got_np.shape, np.sum(~np.isfinite(got_np[normal])))

    # One-token consumer loading and adding stored slot 1 with readout cotangent ~3 * 2^126 and zero decay:
    # the unscaled sum (~6 * 2^126) overflows fp32 unless `_gather_slot` doubles the slot's scale.
    rows, heads = 8, 4
    doc_firsts = ((0, 2),) * rows
    doc_loads, doc_stores, doc_adds = ((0, 2),) * rows, ((1, 0),) * rows, ((0, 2),) * rows
    docs = (jnp.asarray(doc_firsts, jnp.int32), jnp.asarray(doc_loads, jnp.int32),
            jnp.asarray(doc_stores, jnp.int32), jnp.asarray(doc_adds, jnp.int32))
    unit_turned = dataclasses.replace(TURNED, scale=1.0, turns=2, skip=False)
    log_decay = jnp.zeros((rows, 3, heads), jnp.float32)
    beta = jnp.broadcast_to(jnp.asarray([[[1.0], [1.0], [0.0]]], jnp.float32), (rows, 3, heads))
    given_state = jnp.zeros((rows, 1, heads, 4, 2), jnp.float32)
    d_final = jnp.zeros((rows, heads, 4, 2), jnp.float32)

    def draw_gather(seed: int):
        rng = np.random.default_rng([8284, seed])
        q = np.zeros((rows, 3, heads, 4), np.float32)
        q[:, 2] = rng.choice([-1.0, 1.0], (rows, heads, 4)) * rng.uniform(0.75, 1.0, (rows, heads, 4))
        k = np.zeros((rows, 3, heads, 4), np.float32)
        k[:, :2] = rng.standard_normal((rows, 2, heads, 4))
        v = np.zeros((rows, 3, heads, 2), np.float32)
        v[:, :2, :, 0] = rng.standard_normal((rows, 2, heads)) * (2.0 ** -120)
        do = np.zeros((rows, 3, heads, 2), np.float32)
        do[:, 2, :, 0] = rng.choice([-1.0, 1.0], (rows, heads)) * rng.uniform(2.75, 3.25, (rows, heads)) * (
            2.0 ** 126)
        t = np.zeros((rows, 3, heads, 2), np.float32)
        t[:, :2] = rng.uniform(-1.0, 1.0, (rows, 2, heads, 2))
        return tuple(jnp.asarray(x) for x in (q, k, v, do, t))

    def ours_gather(q, k, v, do, t):
        return turned.turn_gradient(
            q, k, v, do, log_decay, beta, given_state, d_final, t, None, scale=1.0, group=1,
            pairs=unit_turned.turns, documents=docs, held=1)[:, :2]

    def ref_gather(q, k, v, do, t):
        dtype = q.dtype
        scaled_v = v * jnp.asarray(2.0 ** 64, dtype)
        scaled_do = do * jnp.asarray(2.0 ** -64, dtype)
        small = Chunk(q, k, scaled_v, log_decay=log_decay.astype(dtype), beta=beta.astype(dtype),
                      turn=t, state=given_state.astype(dtype))
        return with_gradients(
            lambda given: document_by_document(
                unit_turned, given, documents=doc_firsts, loads=doc_loads, stores=doc_stores,
                adds=doc_adds))(small, (scaled_do, d_final.astype(dtype)))[1].turn[:, :2]

    assert_as_exact(ours_gather, ref_gather, draw_gather, "turned forked adds large gather scale",
                    seeds=8, truth_fn=ref_gather)
