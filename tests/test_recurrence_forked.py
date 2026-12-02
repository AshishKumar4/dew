"""A forked call's walk (`recurrence_forked.forked_steps`, `Chunk.loads`) at the documents' bound its table
gives: the walk the same whatever the bound past its row's documents (row 7952); and a call that reads the
memory entering its token (`Hooks.reads` 'before'), unforked or forked, on the recurrence template's own
walks on par with the portable math and each document alone (row 6267)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    ADDITIVE,
    CHUNK,
    FORMED,
    HOOKS,
    assert_forked_on_par,
    chunk_on,
    draw,
    entered_draw,
    entering_documents,
    narrowed_draw,
    token_by_token,
    transitioned,
)

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kernels.templates.recurrence import mainloop, template


@pytest.mark.parametrize('hooks', [HOOKS[4], ADDITIVE], ids=['the delta rule', 'an additive erase'])
def test_a_forked_walk_is_the_same_whatever_its_documents_bound(hooks):
    """A forked call (`Chunk.loads`) on the portable math with its table's documents bound at its own count
    and at its row's every token, the documents past its row taking no slot, storing none and writing no
    entry: its output and last memory bit for bit the same, the walk (`recurrence_forked.forked_steps`)
    stopping at the row's last segment at either bound (row 7952: a scan over the bound evaluated the chunk
    forms at every place past them, a 2048-token row of six documents 2080 windows against 38)."""
    operands = entering_documents(transitioned(hooks, entered_draw(hooks, 0, entries=True)[0], 0))
    extra = operands.query.shape[1] - operands.loads.shape[1]

    def bounded(x):
        """`x` `[B, D, ...]` with `extra` documents past its row, zero."""
        return jnp.pad(x, ((0, 0), (0, extra)) + ((0, 0),) * (x.ndim - 2))

    padded = dataclasses.replace(operands, **{name: bounded(getattr(operands, name)) for name in (
        'loads', 'stores', 'entry_key', 'entry_value', 'entry_weight')})
    run = jax.jit(functools.partial(chunk_on, 'xla', hooks, chunk_size=CHUNK))
    for found, expected in zip(jax.tree.leaves(run(padded)), jax.tree.leaves(run(operands)), strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected), strict=True)


ENTERING_READOUTS = [FORMED[9], FORMED[10], FORMED[11]]
"""The readouts a document's entering memory reaches at its first token: RWKV6's, a decay a key dimension
read before its update with its own write weighed (`Hooks.reads` 'before', `Hooks.own_weight`), the delta
rule's read before its update, and a write gate's own write weighed in a readout after it."""

BEFORE_GATED_FORMS = (
    ('gated-scalar', recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='before')),
    ('gated-none', recurrence.Hooks(decay='none', delta=False, write_gate=True, reads='before')),
)
"""The non-delta `reads='before'` forms the recurrence template runs natively in fp32 three-part form
(row 6267), held directly against float32 `token_by_token`."""


@pytest.mark.parametrize(('label', 'hooks', 'expected'), [
    ('delta-scalar', FORMED[10], 'mosaic_gpu'),
    ('gated-scalar', recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='before'),
     'mosaic_gpu'),
    ('gated-none', recurrence.Hooks(decay='none', delta=False, write_gate=True, reads='before'),
     'mosaic_gpu'),
    ('rwkv6-own-weight', FORMED[9], 'xla'),
    ('scalar-own-weight', recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='before',
                                           own_weight=True), 'xla'),
    ('vector-delta', recurrence.Hooks(decay='vector', delta=True, reads='before'), 'xla'),
], ids=lambda item: item if isinstance(item, str) else '')
@pytest.mark.parametrize('forked', (False, True), ids=('unforked', 'forked'))
def test_read_before_routes_to_the_template_while_unsupported_forms_hand_off(label, hooks, expected, forked):
    """On an assumed sm90 GPU, `reads='before'` under a scalar or no decay without `own_weight` routes both
    forward and training (unforked and forked) to the recurrence template (`mosaic_gpu`), never to the port
    or portable math; forms with `own_weight` or vector decay still hand off cleanly to `xla` (row 6267)."""
    del label
    if forked:
        operands, cotangents = narrowed_draw(hooks, 0)
        operands = entering_documents(operands)
    else:
        (operands,) = draw(hooks, packed=False, seed=0)
        operands = dataclasses.replace(
            operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                         for name in ('query', 'key', 'value', 'beta')
                         if getattr(operands, name) is not None})
        cotangents = (jax.ShapeDtypeStruct(operands.value.shape, jnp.float32),
                      jax.ShapeDtypeStruct(operands.state.shape, jnp.float32))

    def forward(op):
        out, final = chunk(hooks, op, chunk_size=CHUNK)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    with generation.assumed('sm90'), generation.routes() as found:
        jax.eval_shape(forward, operands)
        jax.eval_shape(with_gradients(forward), operands, cotangents)
    kernels = {route.kernel for route in found if route.choice == generation.Choice.GATED_DELTA_RULE}
    assert kernels == {expected}, f"{hooks} forked={forked}: {kernels}"


@pytest.mark.parametrize(('query_value', 'seed', 'cotangent', 'scale'), [
    (2.0 ** 65, 2.0 ** 64, 2.0 ** 64, 0.25),
    (2.0 ** 65, 2.0 ** 64, 2.0 ** 64, 0.),
    (2.0 ** -120, 2.0 ** 120, 2.0 ** -120, 2.0 ** -16),
])
def test_before_read_scales_the_contraction_in_range(query_value, seed, cotangent, scale):
    """The first output reads only the entering state; its read and transpose stay in range."""
    q = jnp.zeros((1, 1, 1, 64), jnp.bfloat16).at[0, 0, 0, 0].set(query_value)
    k = jnp.zeros_like(q)
    state = jnp.zeros((1, 1, 64, 64), jnp.float32).at[0, 0, 0, 0].set(seed)
    g = jnp.zeros((1, 1, 1), jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', delta=True, reads='before', scale=scale)

    def forward(q, h):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, k, state=h, log_decay=g, beta=g))[0]

    y, pull = jax.vjp(forward, q, state)
    dy = jnp.zeros_like(y).at[0, 0, 0, 0].set(cotangent)
    dq, dh = pull(dy)
    np.testing.assert_array_equal(y[0, 0, 0, 0], np.float32((query_value * scale) * seed))
    np.testing.assert_array_equal(dq[0, 0, 0, 0], np.float32((cotangent * scale) * seed))
    np.testing.assert_array_equal(dh[0, 0, 0, 0], np.float32((query_value * scale) * cotangent))


def test_read_before_preserves_tiny_components_beside_an_overflowing_dot():
    """Two reader bands on the same row: each contraction and its transpose sees both components."""
    q = jnp.zeros((1, 1, 1, 64), jnp.bfloat16).at[0, 0, 0, :2].set(
        jnp.array([2.0 ** 65, 2.0 ** -125], jnp.bfloat16))
    k = jnp.zeros_like(q)
    state = jnp.diag(jnp.zeros(64, jnp.float32).at[:2].set(jnp.array([2.0 ** 64, 2.0 ** 125])))[None, None]
    g = jnp.zeros((1, 1, 1), jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', reads='before', scale=0.375)

    def forward(q, state):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, k, state=state, log_decay=g, beta=g))

    (out, final), pull = jax.vjp(forward, q, state)
    dy = jnp.zeros_like(out).at[0, 0, 0, :2].set(jnp.array([2.0 ** 64, 2.0 ** -125], jnp.bfloat16))
    dq, dh = pull((dy, jnp.ones_like(final)))
    q64 = np.asarray(q[0, 0, 0], np.float64)
    dy64 = np.asarray(dy[0, 0, 0], np.float64)
    h64 = np.asarray(state[0, 0], np.float64)
    np.testing.assert_array_equal(out[0, 0, 0], (q64 * 0.375) @ h64)
    np.testing.assert_array_equal(dq[0, 0, 0], h64 @ (dy64 * 0.375))
    np.testing.assert_array_equal(dh[0, 0], (1. + np.outer(q64, dy64 * 0.375)).astype(np.float32))


def test_before_read_rounds_the_score_once_before_its_value_product():
    # Along two key features the score is exactly halfway between 1 and the next BF16.
    base = jnp.zeros((1, 3, 1, 64), jnp.bfloat16)
    q = base.at[0, 2, 0, :2].set(jnp.array([1., 2. ** -7], jnp.bfloat16))
    k = base.at[0, 0, 0, :2].set(jnp.array([1., .5], jnp.bfloat16))
    g = jnp.zeros(base.shape[:-1], jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', reads='before', scale=.75)
    y, _ = chunk_on('mosaic_gpu', hooks, Chunk(q, k, base.at[0, 0, 0, 0].set(1),
                                              log_decay=g, beta=jnp.ones_like(g)))
    np.testing.assert_array_equal(y[0, 2, 0, 0], .75)


def test_before_read_keeps_large_and_small_key_rows_in_one_score_tile():
    """The same query reads a subnormal raw score and an overflowing one; both values are finite."""
    def draw(entries):
        x = jnp.zeros((1, 3, 1, 64), jnp.bfloat16)
        for (t, i), value in entries.items():
            x = x.at[0, t, 0, i].set(jnp.asarray(value, x.dtype))
        return x

    q = draw({(2, 0): 2., (2, 1): 2. ** -125})
    k = draw({(0, 0): 2. ** -126, (1, 0): 2. ** 127})
    v = draw({(0, 0): 2. ** 120, (1, 1): 2. ** -64})
    h = jnp.zeros((1, 1, 64, 64), jnp.float32).at[0, 0, 0, 2].set(2. ** 60).at[0, 0, 1, 3].set(2. ** 125)
    g = jnp.zeros(q.shape[:-1], jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', scale=.25, reads='before', delta=False, write_gate=True)

    def run(v):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, v, state=h, log_decay=g, beta=jnp.ones_like(g)))

    (y, end), pull = jax.vjp(run, v)
    dy = draw({(2, 1): 1., (2, 2): 1., (2, 3): 1.})
    dv, = pull((dy, jnp.zeros_like(end).at[0, 0, 0, 0].set(2. ** -64)))
    np.testing.assert_array_equal(y[0, 2, 0, :4], [2. ** -7, 2. ** 62, 2. ** 59, .25])
    np.testing.assert_array_equal(dv[0, 1, 0, :4], [2. ** 63, 2. ** 126, 2. ** 126, 2. ** 126])


def test_before_read_recovers_a_score_and_its_cotangent_below_binary32():
    base = jnp.zeros((1, 3, 1, 64), jnp.bfloat16)
    q = base.at[0, 2, 0, :2].set(jnp.array([2. ** -60, 1.], jnp.bfloat16))
    k = base.at[0, 0, 0, 0].set(2. ** -80).at[0, 1, 0, 1].set(2. ** 60)
    v = base.at[0, 0, 0, 0].set(2. ** 120).at[0, 1, 0, 1].set(2. ** -70)
    g = jnp.zeros(base.shape[:-1], jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', reads='before', scale=2. ** -16)
    def forward(q):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, v, log_decay=g, beta=jnp.ones_like(g)))[0]

    y, pull = jax.vjp(forward, q)
    dq, = pull(base.at[0, 2, 0, 1].set(2. ** -70))
    np.testing.assert_array_equal(y[0, 2, 0, 0], 2. ** -36)
    np.testing.assert_array_equal(dq[0, 2, 0, 1], 2. ** -96)


def test_before_read_gates_the_value_adjoint_before_landing_it():
    # q*k*scale overflows FP32, but the write gate makes both the read and its value adjoint finite.
    vector = jnp.zeros((1, 2, 1, 64), jnp.bfloat16)
    q, k = vector.at[0, 1, 0, 0].set(2. ** 65), vector.at[0, 0, 0, 0].set(2. ** 66)
    g = jnp.zeros(q.shape[:-1], jnp.float32)
    hooks = recurrence.Hooks(decay='scalar', reads='before', scale=.25, delta=False, write_gate=True)
    def read(v):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, v, log_decay=g, beta=jnp.full_like(g, .25)))[0]

    y, pull = jax.vjp(read, vector.at[0, 0, 0, 0].set(1.))
    dv, = pull(vector.at[0, 1, 0, 0].set(1.))
    np.testing.assert_array_equal(y[0, 1, 0, 0], 2. ** 127)
    np.testing.assert_array_equal(dv[0, 0, 0, 0], 2. ** 127)


def test_before_read_keeps_the_scale_across_local_write_products():
    """A small score regains range through its value; a large score must not overflow the transpose."""
    def run(q0, k0, v0, scale, *, delta):
        def vector(values):
            return jnp.zeros((1, 2, 1, 64), jnp.bfloat16).at[0, :, 0, 0].set(jnp.array(values, jnp.bfloat16))

        q, k, v = vector([0, q0]), vector([k0, 0]), vector([v0, 0])
        g = jnp.zeros((1, 2, 1), jnp.float32)
        hooks = recurrence.Hooks(decay='scalar', reads='before', scale=scale, delta=delta,
                                 write_gate=not delta)

        def f(value):
            return chunk_on('mosaic_gpu', hooks, Chunk(q, k, value, log_decay=g, beta=jnp.ones_like(g)))[0]

        out, back = jax.vjp(f, v)
        np.testing.assert_array_equal(out[0, 1, 0, 0], np.float32((q0 * k0 * scale) * v0))
        (dv,) = back(vector([0, 1]))
        np.testing.assert_array_equal(dv[0, 0, 0, 0], jnp.asarray(q0 * k0 * scale, jnp.bfloat16))

    run(2. ** -60, 2. ** -60, 2. ** 120, 2. ** -16, delta=True)
    run(2. ** 65, 2. ** 64, 1., .25, delta=False)


def test_read_before_does_not_hit_port_cell_on_sm100():
    """A `reads='before'` delta-rule call at a timed B200 port-cell geometry (`recurrence_chunk.PORT_CELLS`)
    bypasses the port receipt (`PortCase.cell`), never routes to `fla` even when `port_kernel` is called
    with its default `readout=True`, and selects `mosaic_gpu`."""
    from dew.nn.kernels import recurrence_chunk

    hooks = FORMED[10]
    shapes = [jax.ShapeDtypeStruct((1, 4096, heads, 128), jnp.bfloat16) for heads in (16, 16, 48)]
    g = jax.ShapeDtypeStruct((1, 4096, 48), jnp.float32)
    beta = jax.ShapeDtypeStruct((1, 4096, 48), jnp.bfloat16)
    operands = Chunk(query=shapes[0], key=shapes[1], value=shapes[2], log_decay=g, beta=beta)
    base_case = recurrence_chunk.PortCase(
        varying=False, dtype=np.dtype(jnp.bfloat16), key_width=128, heads=(16, 48, 128),
        extent=recurrence_chunk.TIMED, device='sm100', product='forward', delta=True, decayed=True)
    assert base_case.cell in recurrence_chunk.PORT_CELLS
    assert dataclasses.replace(base_case, before=True).cell == ('sm100', None)
    with generation.assumed('sm100'):
        with generation.routes() as found:
            jax.eval_shape(lambda op: chunk(hooks, op), operands)
        with generation.chosen(gated_delta_rule='fla'):
            assert recurrence_chunk.port_kernel(
                shapes[0], shapes[1], shapes[2], g, beta, scale=hooks.scale) == 'fla'
            assert recurrence_chunk.port_kernel(
                shapes[0], shapes[1], shapes[2], g, beta, scale=hooks.scale, before=True) == 'xla'
    kernels = {route.kernel for route in found if route.choice == generation.Choice.GATED_DELTA_RULE}
    assert kernels == {'mosaic_gpu'}, found


@pytest.mark.check1_shards(seeds=8, per_task=1)
@pytest.mark.parametrize('hooks', [FORMED[10]], ids=str)
def test_a_forked_read_before_through_the_template_is_as_exact_as_each_document_alone(hooks):
    """A forked call whose readout reaches each document's entering memory at its first token, the delta
    rule's read before its update (`FORMED[10]`), in 16 bits through the template's own walks
    (`chunk_on('mosaic_gpu')`), against each document alone through it, interpreted off a GPU (check 1,
    row 6267)."""
    assert_forked_on_par('mosaic_gpu', hooks, functools.partial(narrowed_draw, hooks),
                         f'mosaic_gpu {hooks} a forked call\'s documents, against each alone', seeds=8,
                         alone=True)


@pytest.mark.check1_shards(seeds=8, per_task=2)
@pytest.mark.parametrize(('name', 'hooks'), BEFORE_GATED_FORMS, ids=[n for n, _ in BEFORE_GATED_FORMS])
def test_read_before_on_the_template_is_as_exact_as_token_by_token(name, hooks):
    """Non-delta `reads='before'` forms (scalar decay and no decay), forked with document memories from the
    table, run on the template's own walks (`mosaic_gpu`) on par from float64 with `token_by_token` across
    forward and all gradients (check 1, row 6267)."""
    assert_forked_on_par('mosaic_gpu', hooks, functools.partial(narrowed_draw, hooks),
                         f'mosaic_gpu {name} read-before forked vs token_by_token', seeds=8, alone=False)


@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_delta_read_before_on_the_template_is_as_exact_as_fla_shifted():
    """Delta-rule `reads='before'` (`FORMED[10]`, bf16) on `mosaic_gpu` held against the mathematically
    equivalent `reads='after'` call on `fla` (shifting updates one token earlier so token `t+1` reads state
    `S_{t+1}` and token `0` reads entering `state`), with float64 `token_by_token` as truth across output,
    final state, and all operand gradients (check 1, row 6267)."""
    hooks_before = FORMED[10]
    hooks_after = dataclasses.replace(hooks_before, reads='after')
    scale = hooks_before.scale
    assert scale is not None

    def shifted_draw(seed: int):
        (op,) = draw(hooks_before, packed=False, seed=seed)
        op = dataclasses.replace(
            op, **{name: getattr(op, name).astype(jnp.bfloat16)
                   for name in ('query', 'key', 'value', 'beta') if getattr(op, name) is not None})
        keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), 62671), 2)
        return op, (jax.random.normal(keys[0], op.value.shape), jax.random.normal(keys[1], op.state.shape))

    def ours(op):
        out, final = chunk_on('mosaic_gpu', hooks_before, op, chunk_size=CHUNK)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    def theirs(op):
        # Token 0 reads entering `state`; shifting queries left with a zero dummy final query keeps all T
        # updates live so `out_after[:, :-1]` matches tokens 1..T-1 and `final` matches `S_T` with live grads.
        group = op.value.shape[2] // op.query.shape[2]
        q0 = jnp.repeat(op.query[:, :1], group, axis=2).astype(jnp.float32)
        first = scale * jnp.einsum('bthk,bhkv->bthv', q0, op.state.astype(jnp.float32))
        shifted_q = jnp.concatenate([op.query[:, 1:], jnp.zeros_like(op.query[:, :1])], axis=1)
        rest, final = chunk_on('fla', hooks_after, dataclasses.replace(op, query=shifted_q), chunk_size=CHUNK)
        return jnp.concatenate([first, rest[:, :-1].astype(jnp.float32)], axis=1), final.astype(jnp.float32)

    def truth(op):
        return token_by_token(hooks_before, op)

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(theirs)), shifted_draw,
                    'mosaic_gpu delta-scalar read-before vs fla shifted', seeds=8,
                    truth_fn=jax.jit(with_gradients(truth)))


@pytest.mark.check1_shards(seeds=8, per_task=2)
def test_read_before_paired_chunk_matches_mamba_ssd_shifted():
    """An unforked bf16 `reads='before'` call spanning a paired 128-token chunk (two 64-row blocks, crossing
    the pair-block boundary in `exclusive_prefix`, `output.py`, `_local_back`, `_scores_back`, `_query_key`,
    and the shifted `after` decay gradient, plus a trailing partial chunk at length 129) held against the
    mathematically identical shifted `mamba_ssd` (`pallas`) `reads='after'` call from float64 across forward
    and backward (check 1)."""
    hooks_after = recurrence.Hooks(decay='scalar', rated=True, delta=False, reads='after')
    hooks_before = recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='before', scale=1.0)

    def paired_draw(seed: int):
        (operands,) = draw(hooks_after, packed=False, seed=seed, length=129)
        operands = dataclasses.replace(
            operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                         for name in ('query', 'key', 'value')})
        keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), 6267), 2)
        return operands, (jax.random.normal(keys[0], operands.value.shape),
                          jax.random.normal(keys[1], operands.state.shape))

    def ours(op):
        log_decay = op.beta * op.rate[None, None, :]
        out, final = template.mosaic_rule(
            op.query, op.key, op.value, log_decay, op.beta, op.state,
            tiles=mainloop.Tiles(block_v=16, stages=1, chunk=128),
            scale=1.0, delta=False, rounded=True, values_gated=False, before=True)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    def theirs(op):
        group = op.value.shape[2] // op.query.shape[2]
        q0 = jnp.repeat(op.query[:, :1], group, axis=2).astype(jnp.float32)
        first = jnp.einsum('bthk,bhkv->bthv', q0, op.state.astype(jnp.float32))
        shifted_q = jnp.concatenate([op.query[:, 1:], jnp.zeros_like(op.query[:, :1])], axis=1)
        rest, final = chunk_on('pallas', hooks_after, dataclasses.replace(op, query=shifted_q),
                               chunk_size=128)
        return jnp.concatenate([first.astype(jnp.bfloat16).astype(jnp.float32),
                                rest[:, :-1].astype(jnp.float32)], axis=1), final.astype(jnp.float32)

    def truth(op):
        op_t = dataclasses.replace(op, log_decay=op.beta * op.rate[None, None, :], rate=None)
        return token_by_token(hooks_before, op_t)

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(theirs)), paired_draw,
                    'mosaic_gpu read-before paired chunk=128 vs mamba_ssd shifted', seeds=8,
                    truth_fn=jax.jit(with_gradients(truth)))
