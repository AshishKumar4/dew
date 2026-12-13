"""Forked calls over explicit row axes, entry writes and second table slots."""

import dataclasses
import functools

import jax
import pytest
from jax.sharding import PartitionSpec as P
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients
from test_recurrence_chunk import (
    ADDITIVE,
    CHUNK,
    FORKED_TEMPLATE_FORMS,
    HOOKS,
    chunk_on,
    entered_draw,
    entering_documents,
    the_templates_forked_documents_are_as_exact_as_each_alone,
    transitioned,
)

FORMS = dict(FORKED_TEMPLATE_FORMS)


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize('hooks', [HOOKS[0], HOOKS[4], ADDITIVE],
                         ids=['no-decay', 'delta-rule', 'additive-erase'])
def test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole(hooks):
    """A forked call (`Chunk.loads`: documents taking their memories up from its table, entry writes) on the
    output, last memory and every operand's gradient, and its tangent along its values, one program an arm,
    on par from float64 with the same call whole (check 1), each placed as its rows are (row 9690: its walk's
    carries, seeded within the rows' map whole, met the rows' token maps split in a gather JAX refuses; a
    no-decay call's gates, formed whole, its map's)."""
    mesh = jax.make_mesh((2,), ('data',), (jax.sharding.AxisType.Explicit,), devices=jax.devices()[:2])
    rows = jax.sharding.NamedSharding(mesh, P('data'))
    run = functools.partial(chunk_on, 'xla', hooks, chunk_size=CHUNK)

    def drawn(seed):
        operands, seeded = entered_draw(hooks, seed, entries=True)
        tangent = jax.random.normal(jax.random.key(seed + 31), operands.value.shape, operands.value.dtype)
        return transitioned(hooks, operands, seed), seeded, tangent

    def arm(place):
        # The draw placed by `place` before the call is differentiated, its documents laid within it alike.
        def ran(operands):
            return run(place(entering_documents(operands)))

        def differentiated(operands, cotangents, tangent):
            operands, cotangents, tangent = place((operands, cotangents, tangent))
            pushed = jax.jvp(lambda value: ran(dataclasses.replace(operands, value=value)), (operands.value,),
                             (tangent,))[1]
            return with_gradients(ran)(operands, cotangents), pushed

        return differentiated

    split = jax.jit(arm(lambda tree: jax.tree.map(lambda x: jax.device_put(x, rows), tree)))
    with jax.set_mesh(mesh):
        assert_as_exact(split, jax.jit(arm(lambda tree: tree)), drawn,
                        f'forked {hooks} on an explicit row axis', seeds=FEWEST_SEEDS)
        # Under AxisType.Explicit, output sharding is part of the traced type; eval_shape checks it without
        # compiling `split` a second time outside assert_as_exact's without-YNN arm (row 14446).
        (outputs, gradients), pushed = jax.eval_shape(split, *drawn(0))
    for placed in (*outputs, gradients.value, *pushed):
        assert jax.typeof(placed).sharding.spec[0] == 'data'


@pytest.mark.parametrize(('hooks', 'added'), [
    pytest.param(FORMS['gated-delta'], False, id='gated-delta',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=4)),
    pytest.param(FORMS['mamba2-ssd'], False, id='mamba2-ssd',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=4)),
    pytest.param(FORMS['kimi-delta'], True, id='kimi-delta-adding-a-slot',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
    pytest.param(FORMS['turned'], True, id='turned-adding-a-slot',
                 marks=pytest.mark.check1_shards(seeds=8, per_task=4)),
])
def test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted(hooks, added):
    """`the_templates_forked_documents_are_as_exact_as_each_alone` on each form; where `added`, each row's
    last document adding a second table slot (`ADDS`), whose two slots both take its entering memory's
    gradient through a load rotation, its earlier documents adding none, as a call adding none takes them."""
    the_templates_forked_documents_are_as_exact_as_each_alone(hooks, added=added)
