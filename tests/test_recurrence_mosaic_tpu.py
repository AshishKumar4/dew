"""The recurrence template's mainloop on a TPU core's bundle (`mosaic_tpu.MXU`, a v5e's facts): its training
check 1 against the recurrence a token at a time under Pallas TPU's interpreter off a TPU, its automatic
route's launches each a Mosaic TPU kernel a compile-only v5e's libtpu compiles, and the core's refusal of
products it does not multiply; the GPU bundles' cases are tests/test_recurrence_mosaic.py's."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import pytest
from generation_support import COMPILES_FOR_TPU
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import (
    FORMED,
    MOST_DOCUMENTS,
    chunk_on,
    cotangents,
    draw as hooked_draw,
    formed,
    token_by_token,
)
from test_recurrence_mosaic import NARROW, draw, taken

from dew.nn.kernels import generation, recurrence, recurrence_chunk
from dew.nn.kernels.templates.recurrence.template import mosaic_rule

pytestmark = pytest.mark.kernel


def _compiles_natively(step, operands) -> None:
    """`step` lowered for a compile-only v5e at `operands`: its recurrence launches each a Mosaic TPU kernel,
    which libtpu compiles."""
    from kernel_compile import lower_tpu_case

    from dew.nn.kernels.lowered import kernel_calls

    lowered = lower_tpu_case(step, operands, 'v5e')
    calls = [call for call in kernel_calls(lowered) if call.name.startswith('recurrence')]
    assert calls and all(call.kind == 'mosaic_tpu' for call in calls), calls
    lowered.compile()


@pytest.mark.parametrize(('hooks', 'name', 'seeds', 'packed'), [
    pytest.param(FORMED[0], 'the gated delta rule', 16, False, id='gated_delta_rule-one',
                 marks=pytest.mark.check1_shards(seeds=16, per_task=8)),
    pytest.param(FORMED[0], 'the gated delta rule', 16, True, id='gated_delta_rule-packed',
                 marks=pytest.mark.check1_shards(seeds=16, per_task=2)),
    pytest.param(FORMED[4], 'the rated scan', 32, False, id='rated_scan-one',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8)),
    pytest.param(FORMED[4], 'the rated scan', 32, True, id='rated_scan-packed',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8))])
def test_a_decayed_recurrence_trains_on_a_tpu_cores_bundle_as_exactly_as_the_recurrence_interpreted(
        hooks, name, seeds, packed):
    """The gated delta rule (`FORMED[0]`: a decay a head, unit keys and queries) and Mamba-2's rated scan
    (`FORMED[4]`: its rate a head's, a skip) on the mainloop at a TPU core's bundle (`mosaic_tpu.MXU`, a
    v5e's facts, its 128-token chunks), Pallas TPU's interpreter off a TPU: its output, final memory and
    every operand's gradient on par with the recurrence a token at a time's from float64 (check 1), over one
    sequence and packed documents (each document's memory reset at its first token), under the accurate
    forms, as `every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token` holds its
    forward on a GPU's bundles. Rows sized by what the float64 truth sums (`terms`): a write gate's gradient
    cancels by design where the memory already holds a token's value (its correction `v - S^T k`), its row's
    terms far past its result, where the row's own size held Dew to the reference's residue there and not to
    the rounding of what the row sums (row 16484). The rated scan's keys' gradient summed its scores'
    products from each pair's own token on lay 1.82 times the reference's distance (ledger 17126); its packed
    rate's gradient's draws spread past 16 seeds' interval (`dew.parity.Inconclusive`), 32 its own. The gated
    delta rule's packed draws two a task, each its interpreted forward and backward of about 19 s on a
    quiet host: eight took a task 521 s, past a group's 480 (row 17452), and four 525 s on a busy one (row
    19590)."""
    bound = {'max_segments': MOST_DOCUMENTS} if packed else {}
    (sample,) = hooked_draw(hooks, packed, 0)
    leaves, tree = jax.tree.flatten(sample)
    # Its floating operands differentiated; the others (its documents' starts, alike every draw) held.
    moving = [jnp.issubdtype(jnp.result_type(leaf), jnp.floating) for leaf in leaves]

    def stepped(call):
        def run(*values):
            given = iter(values)
            return call(jax.tree.unflatten(tree, [next(given) if moves else held
                                                  for held, moves in zip(leaves, moving, strict=True)]))
        return jax.jit(with_gradients(run))

    def drawn(seed):
        (operands,) = hooked_draw(hooks, packed, seed)
        values = [leaf for leaf, moves in zip(jax.tree.leaves(operands), moving, strict=True) if moves]
        return (*values, cotangents(operands, seed))

    dew = stepped(formed('accurate', functools.partial(chunk_on, 'mosaic_gpu', hooks, **bound)))
    reference = stepped(functools.partial(token_by_token, hooks))

    with generation.assumed('v5e', interpreted=True):
        assert_as_exact(dew, reference, drawn, f'{name} on a TPU core, packed={packed}', seeds=seeds,
                        terms=True)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_a_tpus_automatic_route_takes_the_template_and_each_launch_compiles_natively():
    """A gated delta rule on a compile-only v5e's automatic route (`recurrence_chunk._template_device`: the
    template where it takes the call) and a Mamba-2 layer's SSD named onto the template (which a TPU's route
    takes where its Pallas scan tiles no training call, `recurrence_chunk.TPU_RATED`): their launches
    derived and issued on a TPU core's bundle (`mainloop.tpu_offered`, `mosaic_tpu.MXU`), each a Mosaic TPU
    kernel libtpu compiles. The gated delta rule at 64-wide values,
    which a block takes in whole 128-lane rows (`MxuIssuer.narrowest_columns`; at a GPU swizzle's 16
    columns its output block was 64 wide, which Mosaic TPU refuses), its training step (forward and fast
    backward) and a forward alone, and its fp32 training step under the accurate forms, whose reverse walk
    reads the memory's gradient on an exponent grid (`algebra._read_product`); the bf16 SSD's training step
    over two key groups, whose GPU backward reads dB and dC group-major by Triton kernels
    (`mainloop_backward._grouped_takes`), the Mosaic read on a TPU."""
    from dew.nn.mixers.mamba2 import Mamba2

    shaped = jax.ShapeDtypeStruct
    operands = (shaped((1, 256, 2, 128), jnp.bfloat16), shaped((1, 256, 2, 128), jnp.bfloat16),
                shaped((1, 256, 4, 64), jnp.bfloat16), shaped((1, 256, 4), jnp.float32),
                shaped((1, 256, 4), jnp.bfloat16))

    def rule(*given):
        out, _ = recurrence_chunk.chunk_gated_delta_rule(*given, write_bound=1.0, unit_queries=True)
        return out.astype(jnp.float32).sum()

    layer = Mamba2(emb_features=64, num_heads=4, head_dim=128, state_size=128, n_groups=2, conv_kernel=4,
                   dtype=jnp.bfloat16)
    hidden = shaped((1, 256, 64), jnp.bfloat16)
    variables = jax.eval_shape(layer.init, jax.random.key(0), hidden)

    def scanned(variables, hidden):
        with generation.chosen(ssd='mosaic_gpu'):
            out = layer.apply(variables, hidden)
        return jnp.sum(jnp.asarray(out, jnp.float32))

    trained = jax.grad(rule, argnums=(0, 1, 2, 3, 4))
    widened = tuple(shaped(operand.shape, jnp.float32) for operand in operands)
    for step, given in ((rule, operands), (trained, operands), (formed('accurate', trained), widened),
                        (jax.grad(scanned), (variables, hidden))):
        _compiles_natively(step, given)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("form, narrowed", [(0, False), (1, True)], ids=["gated-delta", "kimi-delta"])
def test_a_forked_delta_rule_on_a_tpus_automatic_route_compiles_natively(form, narrowed):
    """A forked delta rule (documents taking up and storing a table's slots, `Chunk.loads`), its decay a
    head's in fp32 or a key dimension's in 16 bits (as the template's fast backward trains one), on a
    compile-only v5e's automatic route, the template's: its table walk reads its entries through the core's
    scalar memory (`Issuer.entry_of`), its slots through its vector memory, and keeps the slots its
    documents store with no thread barrier (`VmemRings.kept`), its forward and training step Mosaic TPU
    kernels libtpu compiles (row 16585: the walk loaded its table's entries where they lie in HBM, which
    Mosaic TPU refuses, and ordered its kept slots by a GPU warpgroup's barrier)."""
    from test_recurrence_chunk import FORKED_TEMPLATE_FORMS, entered_draw, entering_documents, narrowed_draw


    _, hooks = FORKED_TEMPLATE_FORMS[form]
    forked = entering_documents((narrowed_draw if narrowed else entered_draw)(hooks, 0)[0])

    def trained(query, key, value):
        out, final = recurrence_chunk.chunk(hooks, dataclasses.replace(forked, query=query, key=key,
                                                                       value=value), chunk_size=64)
        return out.astype(jnp.float32).sum() + final.sum()

    given = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (forked.query, forked.key, forked.value))
    for step in (trained, jax.grad(trained, argnums=(0, 1, 2))):
        _compiles_natively(step, given)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_kimis_delta_attention_on_a_tpus_automatic_route_compiles_natively():
    """Kimi delta attention (a decay a key dimension, the delta rule) on a compile-only v5e's automatic
    route, the template's (`recurrence_chunk._template_device`): its intra, own pairs' and key backward's
    launches in their whole-tile forms (`Call.whole_tiles`) on a TPU core's bundle, its own blocks each
    head's apart (`intra.own_shape`), its forward and its training step each Mosaic TPU kernels libtpu
    compiles; and a training step of 256-wide keys over one 128-token chunk, its launches' key blocks a
    tile's width (`mainloop.key_blocks`), each dividing the chunk and staged in one lane tile."""

    def shaped(tokens: int, keys: int) -> tuple:
        struct = jax.ShapeDtypeStruct
        return (struct((1, tokens, 2, keys), jnp.bfloat16), struct((1, tokens, 2, keys), jnp.bfloat16),
                struct((1, tokens, 4, 128), jnp.bfloat16), struct((1, tokens, 4, keys), jnp.float32),
                struct((1, tokens, 4), jnp.bfloat16))

    def rule(*given):
        out, _ = recurrence_chunk.chunk_gated_delta_rule(*given, write_bound=1.0, unit_queries=True,
                                                         decay_bound=-5.0)
        return out.astype(jnp.float32).sum()

    trained = jax.grad(rule, argnums=(0, 1, 2, 3, 4))
    for step, operands in ((rule, shaped(256, 128)), (trained, shaped(256, 128)),
                           (trained, shaped(128, 256))):
        _compiles_natively(step, operands)


@pytest.mark.parametrize('per_key', [False, True], ids=['head', 'key'])
def test_a_tpu_cores_bundle_refuses_an_fp16_call(per_key):
    """A v5e's MXU multiplies bf16 alone (`MxuIssuer.operand_dtypes`): an fp16 gated delta rule, its decay a
    head's or a key dimension's, on a TPU core's bundle is refused by the template's selection
    (`Mosaic.eligible`) and by its launches (`mainloop.multiplies` in `chunk_forward`), never lowered to
    products the core does not multiply."""
    hooks = recurrence.Hooks(decay='vector' if per_key else 'scalar', write_bound=1.0, unit_queries=True)
    with generation.assumed('v5e', interpreted=True):
        (given,) = draw(jnp.float16, 0, rows=1, length=64, key_heads=1, value_heads=1, key_width=128,
                        value_width=128, per_key=per_key)
        assert not taken(given, hooks)
        with pytest.raises(NotImplementedError):
            jax.eval_shape(functools.partial(mosaic_rule, tiles=NARROW), given.query, given.key, given.value,
                           given.log_decay, given.beta)
