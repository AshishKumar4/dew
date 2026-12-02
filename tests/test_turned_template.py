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
from contract_support import GIVEN, HELD
from generation_support import COMPILES_ON_CPU
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import CHUNK, DOCUMENTS, TURNED, chunk_on, token_by_token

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


@pytest.mark.check1_shards(seeds=8, per_task=1)
def test_a_turned_forked_call_adding_a_slot_holds_on_the_template_interpreted():
    """The template's walks over a turned forked call whose documents add a second table slot (`Chunk.adds`
    under `Hooks.turns`, row 8284), interpreted off a GPU: `table.Taking`, `table.Returning`,
    `_tabled_gradients` and `turned._laid_documents` on par with each document alone."""
    from test_recurrence_chunk import the_templates_forked_documents_are_as_exact_as_each_alone

    the_templates_forked_documents_are_as_exact_as_each_alone(TURNED, added=True)


def test_a_turned_forked_call_adding_a_slot_lowers_with_gradient_under_a_mesh():
    """A turned forked call adding a second table slot (`Chunk.adds`, row 8284) with entry writes lowers both
    its forward and its gradient on the template for an H100 under a mesh (`_turned_launch`,
    `_template_launch`)."""
    from test_recurrence_chunk import entered_draw, entering_documents

    operands, seeded = entered_draw(TURNED, 0, entries=True)
    operands = entering_documents(operands, added=True)
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(lambda given: chunk_on('mosaic_gpu', TURNED, given)).trace(operands).lower(
            lowering_platforms=("cuda",))
        jax.jit(with_gradients(lambda given: chunk_on('mosaic_gpu', TURNED, given))).trace(
            operands, seeded).lower(lowering_platforms=("cuda",))


def _turned_document_by_document(operands, loads, stores, adds):
    """Each document of a turned forked call run alone through `token_by_token`, summing its `loads` and
    `adds` slots from the row's table (`GIVEN` given slots then `HELD` stored slots)."""
    named = ('query', 'key', 'value', 'log_decay', 'beta', 'turn')
    bounds = [tuple(zip(begins, (*begins[1:], operands.query.shape[1]), strict=True)) for begins in DOCUMENTS]
    zero_state = jnp.zeros_like(operands.state[0, 0])
    tables = [list(operands.state[row]) + [zero_state] * HELD for row in range(len(DOCUMENTS))]
    pieces = [[] for _ in DOCUMENTS]
    finals = jnp.zeros_like(operands.state[:, 0])
    for doc in range(len(DOCUMENTS[0])):
        row_finals = []
        for row in range(len(DOCUMENTS)):
            begin, end = bounds[row][doc]
            state = tables[row][loads[row][doc] - 1] if loads[row][doc] else zero_state
            if adds[row][doc]:
                state = state + tables[row][adds[row][doc] - 1]
            piece = dataclasses.replace(
                operands, **{name: getattr(operands, name)[row:row + 1, begin:end] for name in named},
                state=state[None], starts=None, loads=None, stores=None, adds=None, held=0,
                entry_key=None, entry_value=None, entry_weight=None)
            out, final = token_by_token(TURNED, piece)
            pieces[row].append(out[0])
            row_finals.append(final[0])
            if stores[row][doc]:
                tables[row][GIVEN + stores[row][doc] - 1] = final[0]
        finals = jnp.stack(row_finals)
    return jnp.stack([jnp.concatenate(row) for row in pieces]), finals


def _with_topology(operands, loads, stores, adds):
    """`operands` laid as a forked call with `DOCUMENTS` starts and explicit `(loads, stores, adds)`."""
    starts = jnp.zeros(operands.query.shape[:2], bool)
    for row, begins in enumerate(DOCUMENTS):
        starts = starts.at[row, jnp.asarray(begins)].set(True)
    return dataclasses.replace(
        operands, starts=starts, loads=jnp.asarray(loads, jnp.int32),
        stores=jnp.asarray(stores, jnp.int32), adds=jnp.asarray(adds, jnp.int32), held=HELD)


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
    from test_recurrence_chunk import entered_draw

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

    ours = evaluated(lambda op: chunk_on('xla', TURNED, _with_topology(op, loads, stores, adds),
                                         chunk_size=CHUNK))
    alone = evaluated(lambda op: _turned_document_by_document(op, loads, stores, adds))
    assert_as_exact(ours, alone, draw, f"turned forked adds {topology}", seeds=32, truth_fn=alone)


def test_turned_forked_adds_large_state_keeps_gradients_finite():
    """A turned forked call adding two `1.25 * 2^125` given slots (past `2^125`, triggering `_entering`'s
    power-of-two scale guard) and a `turn_gradient` call with `1.25 * 2^125` final cotangent (triggering
    `_gather_slot`'s scale guard): every output and gradient stays finite wherever float64 is normal."""
    from test_recurrence_chunk import entered_draw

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
            lambda given: chunk_on('xla', TURNED, _with_topology(given, loads, stores, adds),
                                   chunk_size=CHUNK))(op, cot)

    def reference(op, cot):
        return with_gradients(lambda given: _turned_document_by_document(given, loads, stores, adds))(op, cot)

    found = jax.jit(ours)(scaled, scaled_cot)
    with jax.enable_x64():
        wide_op = jax.tree.map(
            lambda x: x.astype(jnp.float64) if jnp.issubdtype(x.dtype, jnp.floating) else x, scaled)
        wide_cot = jax.tree.map(lambda x: x.astype(jnp.float64), scaled_cot)
        truth = jax.jit(reference)(wide_op, wide_cot)
    tiny, huge = float(np.finfo(np.float32).tiny), float(np.finfo(np.float32).max)
    for got, exact in zip(jax.tree.leaves(found), jax.tree.leaves(truth), strict=True):
        got_np, exact_np = np.asarray(got), np.asarray(exact)
        if not np.issubdtype(got_np.dtype, np.floating):
            continue
        normal = np.isfinite(exact_np) & ((exact_np == 0.0) | ((np.abs(exact_np) >= tiny)
                                                                & (np.abs(exact_np) <= huge)))
        assert np.all(np.isfinite(got_np[normal])), (got_np.shape, np.sum(~np.isfinite(got_np[normal])))

    # Exercise `_gather_slot`'s 2^125 guard directly on two stored-slot cotangent merges while keeping
    # `df * state` and `df * value` within fp32's range.
    assert operands.beta is not None and operands.turn is not None
    heads = operands.value.shape[2]
    query_h = jnp.repeat(operands.query, heads // operands.query.shape[2], axis=2)
    key_h = jnp.repeat(operands.key, heads // operands.key.shape[2], axis=2)
    firsts = jnp.asarray(DOCUMENTS, jnp.int32)
    docs = (firsts, jnp.asarray(loads, jnp.int32), jnp.asarray(stores, jnp.int32),
            jnp.asarray(adds, jnp.int32))
    small_state = operands.state * jnp.float32(2.0 ** -6)
    small_value = operands.value * jnp.float32(2.0 ** -6)
    small_dout = seeded[0] * jnp.float32(2.0 ** -6)
    d_turn = jax.jit(lambda st, df: turned.turn_gradient(
        query_h, key_h, small_value, small_dout, jnp.full_like(operands.log_decay, -2.0),
        operands.beta, st, df, operands.turn, None, scale=1.0, group=1, pairs=TURNED.turns,
        documents=docs, held=HELD))(small_state, jnp.full_like(seeded[1], 1.25 * 2.0 ** 125))
    assert np.all(np.isfinite(np.asarray(d_turn)))
