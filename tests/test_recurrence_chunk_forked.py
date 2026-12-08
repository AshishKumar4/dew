"""Forked recurrence Check 1 sites sharded per form and direction (row 14446): the portable math's forked call
with entry writes on an Explicit mesh row axis (`Chunk.loads`, `AxisType.Explicit`), and the recurrence
template's forked-document and added-slot walks interpreted off a GPU. Split from
tests/test_recurrence_chunk.py, whose length passed SLOP009's."""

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

EXPLICIT_ROW_AXIS_HOOKS = (
    ('no-decay', HOOKS[0]),
    ('delta-rule', HOOKS[4]),
    ('additive-erase', ADDITIVE),
)
"""The hooks checked on an Explicit row axis, each with its Check 1 site id prefix."""

EXPLICIT_ROW_AXIS_ALONG = (
    ('pulled-back', 'pulled back'),
    ('pushed-forward', 'pushed forward'),
)
"""The differentiation directions checked on an Explicit row axis, each with its site id suffix."""

CHECK1_SHARDS = {
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[no-decay-pulled-back]':
        {'seeds': 8, 'per_task': 8},
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[no-decay-pushed-forward]':
        {'seeds': 8, 'per_task': 8},
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[delta-rule-pulled-back]':
        {'seeds': 8, 'per_task': 8},
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[delta-rule-pushed-forward]':
        {'seeds': 8, 'per_task': 8},
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[additive-erase-pulled-back]':
        {'seeds': 8, 'per_task': 8},
    'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole[additive-erase-pushed-forward]':
        {'seeds': 8, 'per_task': 8},
    'test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted[gated-delta]':
        {'seeds': 8, 'per_task': 4},
    'test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted[kimi-delta]':
        {'seeds': 8, 'per_task': 2},
    'test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted[mamba2-ssd]':
        {'seeds': 8, 'per_task': 4},
    'test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted[turned]':
        {'seeds': 8, 'per_task': 4},
    'test_the_templates_documents_adding_a_slot_are_as_exact_as_each_alone_interpreted[kimi-delta]':
        {'seeds': 8, 'per_task': 2},
    'test_the_templates_documents_adding_a_slot_are_as_exact_as_each_alone_interpreted[turned]':
        {'seeds': 8, 'per_task': 4},
}
"""Per-case Check 1 sharding for the forked-call sites (tools/armada/session.py): each explicit-axis case
runs all eight first-stage draws in one task (setup is nearly the whole cost, <1 s/draw across all six), and
each interpreted template form runs its own map tasks and judge (four draws a task, two for Kimi delta
attention's per-key decay) instead of compiling all forms serially in every one-draw task (row 14446)."""


def explicit_row_axis_cases() -> list:
    """Explicit-row-axis `(hooks, along)` parameters, each marked from `CHECK1_SHARDS`."""
    test = 'test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole'
    return [pytest.param(hooks, along, id=f'{hook_id}-{along_id}',
                         marks=pytest.mark.check1_shards(**CHECK1_SHARDS[f'{test}[{hook_id}-{along_id}]']))
            for hook_id, hooks in EXPLICIT_ROW_AXIS_HOOKS
            for along_id, along in EXPLICIT_ROW_AXIS_ALONG]


def forked_template_cases(test: str, forms: tuple[str, ...] | None = None) -> list:
    """`FORKED_TEMPLATE_FORMS` as `test`'s parameters, those named `forms` where given, each marked from
    `CHECK1_SHARDS`."""
    return [pytest.param(hooks, id=ident,
                         marks=pytest.mark.check1_shards(**CHECK1_SHARDS[f'{test}[{ident}]']))
            for ident, hooks in FORKED_TEMPLATE_FORMS if forms is None or ident in forms]


@pytest.mark.parametrize(('hooks', 'along'), explicit_row_axis_cases())
def test_a_forked_call_on_an_explicit_row_axis_is_the_call_whole(hooks, along):
    """A forked call (`Chunk.loads`: documents taking their memories up from its table, entry writes) on the
    output, last memory and every operand's gradient (`pulled back`), or its tangent along its values, on
    par from float64 with the same call whole (check 1), each placed as its rows are (row 9690: its walk's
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
            if along == 'pulled back':
                return with_gradients(ran)(operands, cotangents)
            return jax.jvp(lambda value: ran(dataclasses.replace(operands, value=value)), (operands.value,),
                           (tangent,))[1]

        return differentiated

    split = jax.jit(arm(lambda tree: jax.tree.map(lambda x: jax.device_put(x, rows), tree)))
    with jax.set_mesh(mesh):
        assert_as_exact(split, jax.jit(arm(lambda tree: tree)), drawn,
                        f'forked {hooks} on an explicit row axis, {along}', seeds=FEWEST_SEEDS)
        # Under AxisType.Explicit, output sharding is part of the traced type; eval_shape checks it without
        # compiling `split` a second time outside assert_as_exact's without-YNN arm (row 14446).
        found = jax.eval_shape(split, *drawn(0))
    for placed in found if along != 'pulled back' else (*found[0], found[1].value):
        assert jax.typeof(placed).sharding.spec[0] == 'data'


@pytest.mark.parametrize('hooks', forked_template_cases(
    'test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted'))
def test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted(hooks):
    """`the_templates_forked_documents_are_as_exact_as_each_alone` interpreted off a GPU, each form of
    `FORKED_TEMPLATE_FORMS` its own check-1 site (`CHECK1_SHARDS`, row 14446)."""
    the_templates_forked_documents_are_as_exact_as_each_alone(hooks)


@pytest.mark.parametrize('hooks', forked_template_cases(
    'test_the_templates_documents_adding_a_slot_are_as_exact_as_each_alone_interpreted',
    forms=('kimi-delta', 'turned')))
def test_the_templates_documents_adding_a_slot_are_as_exact_as_each_alone_interpreted(hooks):
    """The template's walks over a forked call whose documents each add a second table slot (`Chunk.adds`,
    `ADDS`): the forward's taking sums both slots (`table.Taking`), the reverse walk returns the memory's
    gradient to both (`table.Returning`, the given slots' sum; Kimi delta attention's and turned calls' taken
    memories, row 8284), interpreted off a GPU (`the_templates_forked_documents_are_as_exact_as_each_alone`),
    each form its own check-1 site (`CHECK1_SHARDS`, row 14446). The slots' sum and return are the table's
    alone, whose code turns on a call's turning and on no other form: Kimi delta attention holds them on the
    unturned walks, a turned call on its own (`turned`); every form's slot reads and keeps are each form's
    own forked documents' (`test_the_templates_forked_documents_are_as_exact_as_each_alone_interpreted`)."""
    the_templates_forked_documents_are_as_exact_as_each_alone(hooks, added=True)
