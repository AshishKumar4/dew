"""The chunked op's turned calls (`recurrence.Hooks.turns`, Mamba-3's rotating basis) as a GPU
compiles them and over forked calls adding a second table slot (`Chunk.adds`, row 8284): a forked call's
load rotation placed on a mesh, its added-slot walks and crossing gradients, and a forward-only call's
temporaries (`recurrence_turned`). Their other numbers are the turned sites'
(tests/test_recurrence_chunk.py, tests/test_recurrence_stability.py)."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import dew_path
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    CHUNK,
    LENGTH,
    TURNED,
    chunk_on,
    cotangents,
    document_by_document,
    draw,
    entered_draw,
    entering_documents,
    formed,
)

from dew.nn.kernels import decays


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
    the angle's derivative JAX's, through `decays.rotated`), where the memory's term left out leaves it zero.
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
                state = decays.rotated(operands.state, jnp.cos(angle)[:, :, None],
                                       -jnp.sin(angle)[:, :, None], axis=-2)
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
