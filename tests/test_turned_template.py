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
from generation_support import COMPILES_ON_CPU
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    CHUNK,
    DOCUMENTS,
    TURNED,
    chunk_on,
    document_by_document,
    entered_draw,
    entering_documents,
    narrowed_draw,
)

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk


def test_a_turned_forked_call_lowers_for_a_gpu_under_a_mesh():
    """A turned forked call (`Hooks.turns`, Mamba-3's: its documents' load rotation, `Forked.turning`) with
    entry writes, through the public chunked op on the template, lowered for an H100 under a mesh, as
    training runs every call (`jax.set_mesh`): each operand its shard spec (`_template_launch`), where the
    load rotation took none and the specs' zip with the operands refused the call under any mesh (row
    7973)."""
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
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8)),
    pytest.param((((1, 2, 2), (1, 2, 3)), ((1, 0, 0), (1, 2, 0)), ((0, 2, 2), (0, 0, 3))), id="same-slot",
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8)),
])
def test_turned_forked_adds_edge_topologies_hold_first_and_second_order(topology):
    """Turned forked calls where a document loads slot zero while adding a stored slot (`zero-load`) or loads
    and adds the same stored slot (`same-slot`, doubling its state and storing-document turn gradient): both
    first-order VJP and second-order JVP of the turn gradient hold check 1 against each document alone."""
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
