"""Lightning attention (fla's simple GLA form, `recurrence_chunk.simple_gla`) on the recurrence template under
the run's fast forms, held to fla's own code: recorded fla-core at its sites interpreted off a GPU
(`fla_sites`, 'lightning'), fla run live on a GPU tier (`test_gpu_recurrence.lightning_cells`)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_sites import LIGHTNING_LEAVES, chunk_of, sites, the_template_is_as_exact_as_fla
from generation_support import COMPILES_ON_CPU, lowers
from process_support import fresh
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import MOST_DOCUMENTS, chunk_on, draw as hooked_draw, formed, token_by_token

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.templates import kernel_names
from dew.nn.kernels.templates.recurrence import template
from dew.nn.programs import NATIVE_KERNELS, equations

HOOKS = recurrence.Hooks(decay='scalar', delta=False)
"""Lightning attention's form: a decay a head, no delta rule, no write gate."""

LIGHTNING_SEEDS = 32
"""Lightning attention's fast forms' declared draws on a GPU tier, fla run live there
(`lightning_fast_forms_are_as_exact_as`)."""


def drawn(seed: int, packed: bool = False, **shape) -> Chunk:
    """A seed's lightning operands: the queries, keys and values bf16, as MiniMax's layer calls the rule."""
    (operands,) = hooked_draw(HOOKS, packed=packed, seed=seed, **shape)
    narrow = {name: getattr(operands, name).astype(jnp.bfloat16) for name in ('query', 'key', 'value')}
    return dataclasses.replace(operands, **narrow)


def at_fp32s_edge(seed: int) -> Chunk:
    """A seed's lightning operands with one write at fp32's edge: a key of 2^64 and a value of (145/128) 2^64
    decayed by exp(-0.1268) to the chunk's end, among normal keys and values, no queries read, no memory
    entering."""
    key, value = np.random.default_rng(seed).normal(size=(2, 1, 128, 1, 128))
    key[0, 0, 0, 0], value[0, 0, 0, 0] = 2.0 ** 64, 145 / 128 * 2.0 ** 64
    log_decay = np.zeros((1, 128, 1), np.float32)
    log_decay[0, 1, 0] = -0.1268
    return Chunk(np.zeros(key.shape, jnp.bfloat16), key.astype(jnp.bfloat16), value.astype(jnp.bfloat16),
                 log_decay=log_decay, state=np.zeros((1, 1, 128, 128), np.float32))


def lightning_fast_forms_are_as_exact_as(reference) -> None:
    """Lightning attention's form (`recurrence_chunk.simple_gla`) at bf16 under the run's fast forms, which
    take fla's rounding (`recurrence_chunk.chunk_rounding`), on the template: its output, final memory and
    every operand's gradient on par from float64 with `reference(operands, cotangents)`, fla's own code run as
    given on a GPU tier (`simple_gla_support.fla_simple_gla`), the truth the recurrence a token at a time in
    float64. Held whole there in fp32's three parts, lightning ran 4.9 times fla's forward on a GH200 (row
    6823)."""
    from test_recurrence_chunk import cotangents

    def given(seed):
        operands = drawn(seed)
        return operands, cotangents(operands, seed)

    dew = jax.jit(formed('fast', with_gradients(functools.partial(chunk_on, 'mosaic_gpu', HOOKS,
                                                                  chunk_size=64))))
    assert_as_exact(dew, reference, given, "lightning attention's fast forms on the template",
                    seeds=LIGHTNING_SEEDS,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, HOOKS))))


def fast(run):
    """`run` under the run's fast forms, which take fla's rounding (`recurrence_chunk.chunk_rounding`)."""
    return formed('fast', run)


@pytest.mark.check1_shards(seeds=32, per_task=4)
def test_lightning_attentions_fast_forms_are_as_exact_as_fla_interpreted():
    """Lightning attention at bf16 under the run's fast forms on the template, interpreted: its output, final
    memory and every operand's gradient on par from float64 with recorded fla-core 0.5.2's
    `chunk_simple_gla` (`fla_sites`' 'lightning', check 1), the truth the recurrence a token at a time in
    float64 (row 7255: a transcription of fla's rounding in JAX was this cell's reference, its gradients
    its own autodiff's, not fla's backward's)."""
    the_template_is_as_exact_as_fla(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64),
                                    'lightning', LIGHTNING_LEAVES, under=fast)



def _launch_outputs(fn, *operands) -> dict[str, list[int]]:
    """Each native launch's outputs in `fn`'s trace over `operands` (`programs.NATIVE_KERNELS`: a grid's
    call and a Mosaic GPU kernel's core map), its sub-programs' included (`programs.equations`), by kernel
    name less its launch's digest (`kernel_names.kernel_of`): a launch's count each time it is traced."""
    found: dict[str, list[int]] = {}
    for equation in equations(jax.make_jaxpr(fn)(*operands).jaxpr):
        if equation.primitive in NATIVE_KERNELS:
            name = kernel_names.kernel_of(str(equation.params["name"]))[0]
            found.setdefault(name, []).append(len(equation.outvars))
    return found


def _held_gradients(rule):
    """`(out, final, dq, dk, dv, [dbeta], dh0)` of `rule` with `log_decay` held fixed."""
    def ran(given, cotangent):
        fixed = given.log_decay

        def active(query, key, value, beta, state):
            return rule(dataclasses.replace(given, query=query, key=key, value=value, log_decay=fixed,
                                            beta=beta, state=state))

        (out, final), pull = jax.vjp(active, given.query, given.key, given.value, given.beta, given.state)
        dq, dk, dv, dbeta, dh0 = pull(cotangent)
        found = {"out": out, "final": final, "dq": dq, "dk": dk, "dv": dv, "dh0": dh0}
        if given.beta is not None:
            found["dbeta"] = dbeta
        return found

    return ran


def test_a_head_constant_lightning_decay_matches_the_broadcast_gradient():
    """For a dyadic decay the two prefixes agree through the ragged tail; dSlope is the sum of
    the live token-rate gradients."""
    def draw(seed):
        given = drawn(seed, length=67, value_width=64)
        slopes = -jnp.exp2(-jnp.arange(1, 1 + given.value.shape[2], dtype=jnp.float32))
        return given, slopes

    def read(operands, heads, *, dense, truth=False):
        rate = jnp.broadcast_to(heads, operands.value.shape[:3]) if dense else heads
        given = dataclasses.replace(operands, log_decay=rate)
        out, final = (token_by_token(HOOKS, given) if truth else
                      chunk_on('mosaic_gpu', HOOKS, given, chunk_size=64))
        return out.sum(dtype=rate.dtype) + final.sum()

    def grad(*, dense, truth=False):
        return jax.jit(jax.value_and_grad(functools.partial(read, dense=dense, truth=truth), argnums=1))

    assert_as_exact(grad(dense=False), grad(dense=True), draw, 'compact Lightning slope and its derivative',
                    seeds=8, truth_fn=grad(dense=True, truth=True))


def test_an_fp32_lightning_training_step_traces_on_an_h100s_template():
    """An fp32 lightning call's training step (a head's constant decay, no write gate: its states walk hands
    the values on as given, `states.walked_keys`' plain) traced for an H100's template, where its values
    pass between launches in fp32's three bf16 parts: it traces, the states launch's values held as given
    whatever their parts (a composed decoder's fp32 lightning layer raised on a check of their array's
    dtype against the held operand's)."""
    (given,) = hooked_draw(HOOKS, packed=False, seed=0, length=128, value_width=64)
    heads = -jnp.exp2(-jnp.arange(1, 1 + given.value.shape[2], dtype=jnp.float32))
    given = dataclasses.replace(given, log_decay=heads)

    def loss(query, key, value):
        out, final = chunk_on('mosaic_gpu', HOOKS, dataclasses.replace(given, query=query, key=key,
                                                                         value=value), chunk_size=64)
        return out.sum() + final.sum()

    with generation.assumed('sm90'):
        jax.eval_shape(jax.grad(loss, argnums=(0, 1, 2)), given.query, given.key, given.value)


@COMPILES_ON_CPU
@lowers('sm90')
@pytest.mark.parametrize(('length', 'heads'), [pytest.param(256, 2, id='one wave'),
                                               pytest.param(4096, 8, id='looping')])
def test_an_h100s_lightning_training_under_the_accurate_forms_compiles_spilling_nothing(length, heads):
    """MiniMax-Text-01's lightning layer (heads of 128 keys and values, a head's decay held) in bf16 under
    the run's accurate forms, its values passed between launches in fp32's three bf16 parts, its training
    step compiled for a compile-only H100 as a start compiles it (`kernel_compile.compile_mosaic_kernels`):
    the template's fast backward takes it, every build's launches compiled spilling nothing at the tiles its
    derivation steps to (row 17164). At one wave (two heads of 256 tokens: eight local-backward tiles, a
    program each) its 128-wide local backward spilled at the registers its model held, which the narrowing
    rung relieves (`template.Mosaic._narrowed`); looping (eight heads of 4096 tokens: 512 tiles past an
    H100's programs), each program carries its next tile (`mainloop._walk_laid`), which its fit counted
    nowhere, so the launch stated past a consumer's registers and the template refused the call."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, mosaic_failures, uncompiled

    (given,) = hooked_draw(HOOKS, packed=False, seed=0, length=length, key_heads=heads, value_heads=heads,
                           key_width=128, value_width=128)
    given = dataclasses.replace(given, **{name: getattr(given, name).astype(jnp.bfloat16)
                                          for name in ('query', 'key', 'value')})
    run = formed('accurate', functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64))

    def loss(query, key, value):
        out, final = run(dataclasses.replace(given, query=query, key=key, value=value))
        return out.astype(jnp.float32).sum() + final.sum()

    trained = jax.grad(loss, argnums=(0, 1, 2))
    shapes = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (given.query, given.key, given.value))
    case = KernelCase("an H100's lightning training under the accurate forms", lambda: (trained, shapes))
    with generation.chosen(gated_delta_rule='mosaic_gpu'):
        found = compile_mosaic_kernels([case], 'sm90')
    assert not (failed := mosaic_failures(found)), "\n".join(failed)
    # Every build's fast backward launches compiled, not the portable math's gradient beside a Mosaic forward.
    backward = ("recurrence_reverse", "recurrence_local_back", "recurrence_query_key")
    assert not (missing := uncompiled(found, backward)), missing


def _live_gradients(rule):
    """`(out, final, dq, dk, dv, [dbeta], dh0)` of `rule` differentiated in `log_decay` too."""
    def ran(given, cotangent):
        def active(query, key, value, log_decay, beta, state):
            return rule(dataclasses.replace(given, query=query, key=key, value=value, log_decay=log_decay,
                                            beta=beta, state=state))

        (out, final), pull = jax.vjp(active, given.query, given.key, given.value, given.log_decay,
                                     given.beta, given.state)
        dq, dk, dv, _dg, dbeta, dh0 = pull(cotangent)
        found = {"out": out, "final": final, "dq": dq, "dk": dk, "dv": dv, "dh0": dh0}
        if given.beta is not None:
            found["dbeta"] = dbeta
        return found

    return ran


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_lightning_attentions_gradients_with_its_decay_held_are_those_it_differentiates_interpreted():
    """A lightning layer's decay is a constant of its call (its slopes, `dew.nn.mixers.lightning`): no
    gradient reaches it, so the template's backward, reached through the chunked op's public route, forms no
    decay gradient (`mainloop.Call.decayed`), omitting decay outputs from scores and query-key launches, and
    its remaining gradients hold Check 1 against float64 `token_by_token` with decay held fixed."""
    from test_recurrence_chunk import cotangents

    (given, _) = chunk_of(sites()['lightning'].arrays(0))
    out_grad, final_grad = cotangents(given, 0)
    run = fast(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64))

    def with_decay(query, key, value, log_decay):
        return run(dataclasses.replace(given, query=query, key=key, value=value, log_decay=log_decay))

    def held(query, key, value):
        return with_decay(query, key, value, given.log_decay)

    def pulled(fn, *arguments):
        return jax.vjp(fn, *arguments)[1]((out_grad, final_grad))

    operands = (given.query, given.key, given.value)
    held_outs = _launch_outputs(functools.partial(pulled, held), *operands)
    live_outs = _launch_outputs(functools.partial(pulled, with_decay), *operands, given.log_decay)
    # No write gate exists: the local product returns dv alone, not another slab's gate partial.
    assert held_outs['recurrence_local_back'] == live_outs['recurrence_local_back'] == [1]
    # This reference draw groups two value heads; their score contributions must be summed.
    assert held_outs['recurrence_scores_back'] == [1] and live_outs['recurrence_scores_back'] == [2]
    assert held_outs["recurrence_query_key"] == [2] and live_outs["recurrence_query_key"] == [5]

    def draw_seed(seed):
        sample = drawn(seed)
        return sample, cotangents(sample, seed)

    assert_as_exact(jax.jit(_held_gradients(run)), jax.jit(_live_gradients(run)), draw_seed,
                    "lightning attention with decay held", seeds=8,
                    truth_fn=jax.jit(_held_gradients(functools.partial(token_by_token, HOOKS))))


@pytest.mark.parametrize("packed", [False, True], ids=["one row", "packed"])
@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_lightning_attention_two_key_blocks_wide_trains_as_its_halves_do_interpreted(packed):
    """Lightning attention 128 keys wide (MiniMax-Text-01's heads; two of the interpreted H100 bundle's key
    blocks) on the template under the run's fast forms, interpreted, over one row and packed documents: its
    states and reverse walks a key block a program (`states.walked_keys`, fla's chunk_fwd_h and
    chunk_bwd_dh), its output, final memory and every operand's gradient on par from float64 with its two
    64-key halves' calls' (a head's memory's key rows apart: the output and the values' gradient the halves'
    sums, the queries', keys' and initial memory's gradients each half's own; check 1, the truth the
    recurrence a token at a time in float64). Packed documents bounded as a layer bounds its batch
    (`MOST_DOCUMENTS`): unbounded, each dead slot of the layout walked by the interpreter took most of the
    site's 373 CPU-s a train; the unbounded layout's witness is test_recurrence_chunk's write."""
    from test_recurrence_chunk import cotangents

    bound = {'max_segments': MOST_DOCUMENTS} if packed else {}
    run = fast(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64, **bound))

    def halves(given):
        def half(keys):
            return run(dataclasses.replace(given, query=given.query[..., keys], key=given.key[..., keys],
                                           state=given.state[..., keys, :]))

        (out, final), (more, rest) = half(slice(0, 64)), half(slice(64, 128))
        summed = out.astype(jnp.float32) + more.astype(jnp.float32)
        return summed.astype(out.dtype), jnp.concatenate([final, rest], axis=-2)

    def draw(seed):
        given = drawn(seed, packed, key_width=128, value_width=64)
        return given, cotangents(given, seed)

    assert_as_exact(jax.jit(_held_gradients(run)), jax.jit(_held_gradients(halves)), draw,
                    f"lightning attention two key blocks wide, packed={packed}", seeds=8,
                    truth_fn=jax.jit(_held_gradients(functools.partial(token_by_token, HOOKS))))


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_the_lightning_head_consumes_its_own_score_gradient_on_chip():
    """One query/key head per value head, as in MiniMax: dScore feeds only that head's dQ/dK."""
    from test_recurrence_chunk import cotangents

    def draw(seed):
        given = drawn(seed)
        groups = given.value.shape[2] // given.key.shape[2]
        given = dataclasses.replace(given, query=jnp.repeat(given.query, groups, axis=2),
                                    key=jnp.repeat(given.key, groups, axis=2))
        return given, cotangents(given, seed)

    def fused(*args):
        from dew.nn.kernels import tuning
        from dew.nn.kernels.templates.recurrence import mainloop, template

        with tuning.pinned({template.Mosaic: mainloop.Tiles(16, 1, chunk=64, local_scores=True)}):
            return chunk_on('mosaic_gpu', HOOKS, *args, chunk_size=64)

    ours = _held_gradients(fast(fused))
    reference = _live_gradients(fast(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64)))
    assert 'recurrence_scores_back' not in _launch_outputs(ours, *draw(0))
    assert_as_exact(jax.jit(ours), jax.jit(reference), draw, 'Lightning fused score adjoint', seeds=8,
                    truth_fn=jax.jit(_held_gradients(functools.partial(token_by_token, HOOKS))))


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize('decay', ['scalar', 'vector'], ids=['gdn', 'kda'])
def test_delta_held_decay_omits_decay_outputs_and_holds_check1(decay):
    """Both scalar GDN and vector KDA honor `Call.decayed=False` end-to-end: runtime `backward_holds` uses
    the held-decay plan, backward launches omit decay-only outputs, and the remaining gradients hold Check 1
    against float64 `token_by_token` with decay held fixed."""
    from test_recurrence_chunk import cotangents

    hooks = recurrence.Hooks(decay=decay, delta=True)
    run = fast(functools.partial(chunk_on, 'mosaic_gpu', hooks, chunk_size=64))

    def draw_seed(seed):
        (sample,) = hooked_draw(hooks, packed=False, seed=seed)
        narrow = {name: getattr(sample, name).astype(jnp.bfloat16)
                  for name in ('query', 'key', 'value', 'beta')}
        sample = dataclasses.replace(sample, **narrow)
        return sample, cotangents(sample, seed)

    sample, cot = draw_seed(0)
    target = generation.gpu_target('sm90')
    bound = template.MOSAIC.bind(sample.query, sample.key, sample.value, sample.log_decay, sample.beta,
                                 sample.state, delta=True, rounded=True, decayed=False)
    with generation.assumed(target):
        tiles = template.MOSAIC.derived(bound, target)
        family = template.bundle(target)
        assert tiles is not None and family is not None
        assert template.backward_holds(sample.query, sample.key, sample.value, sample.log_decay, sample.beta,
                                       sample.state, tiles=tiles, family=family, target=target, delta=True,
                                       rounded=True, decayed=False)

    def with_decay(query, key, value, log_decay, beta):
        return run(dataclasses.replace(sample, query=query, key=key, value=value, log_decay=log_decay,
                                       beta=beta))

    def held(query, key, value, beta):
        return with_decay(query, key, value, sample.log_decay, beta)

    def pulled(fn, *arguments):
        return jax.vjp(fn, *arguments)[1](cot)

    held_outs = _launch_outputs(functools.partial(pulled, held), sample.query, sample.key, sample.value,
                                sample.beta)
    live_outs = _launch_outputs(functools.partial(pulled, with_decay), sample.query, sample.key,
                                sample.value, sample.log_decay, sample.beta)
    if decay == 'scalar':
        assert held_outs["recurrence_scores_back"] == [1] and live_outs["recurrence_scores_back"] == [2]
        assert held_outs["recurrence_query_key"] == [3] and live_outs["recurrence_query_key"] == [6]
        # The keys' and queries' finished gradients and beta's (`wy_backward._finishes_queries`), live the
        # decay's two besides.
        assert held_outs["recurrence_keys_back"] == [3] and live_outs["recurrence_keys_back"] == [5]
    else:
        assert held_outs["recurrence_reverse"] == [3] and live_outs["recurrence_reverse"] == [4]
        assert held_outs["recurrence_key_memory_back"] == [4]
        assert live_outs["recurrence_key_memory_back"] == [5]
        assert held_outs["recurrence_key_pairs_back"] == [3]
        assert live_outs["recurrence_key_pairs_back"] == [4]
        assert held_outs["recurrence_key_pairs_own"] == [3]
        assert live_outs["recurrence_key_pairs_own"] == [4]

    assert_as_exact(jax.jit(_held_gradients(run)), jax.jit(_live_gradients(run)), draw_seed,
                    f"delta ({decay}) with decay held", seeds=8,
                    truth_fn=jax.jit(_held_gradients(functools.partial(token_by_token, hooks))))


def test_fused_norm_route_keeps_frozen_decay_symbolic():
    """`_normed`'s fused-forward tangent (`symbolic_zeros=True`) keeps frozen decay symbolic so the inner
    recurrence plans and emits the held-decay backward rather than materializing a zero decay tangent."""
    from test_recurrence_chunk import cotangents
    from test_recurrence_epilogue import epilogue_draw, epilogue_norm

    hooks = recurrence.Hooks(decay='scalar', scale=0.125, output=epilogue_norm())
    q, k, v, g, beta, z, weight = epilogue_draw(0)
    sample = Chunk(q, k, v, log_decay=g, beta=beta, z=z, weight=weight)
    cot = cotangents(sample, 0)
    run = fast(functools.partial(chunk_on, 'mosaic_gpu', hooks, chunk_size=64, dtype=jnp.bfloat16))

    # Verify the forward-only trace takes the fused output-norm branch (`_normed`'s `alone`).
    forward_eqs = equations(jax.make_jaxpr(run)(sample).jaxpr)
    assert not any(eq.primitive.name == 'name' and eq.params.get('name') == 'recurrence_output'
                   for eq in forward_eqs), "expected fused-forward branch in _normed"

    def with_decay(query, key, value, log_decay, beta, z, weight):
        return run(dataclasses.replace(sample, query=query, key=key, value=value, log_decay=log_decay,
                                       beta=beta, z=z, weight=weight))

    def held(query, key, value, beta, z, weight):
        return with_decay(query, key, value, sample.log_decay, beta, z, weight)

    def pulled(fn, *arguments):
        return jax.vjp(fn, *arguments)[1](cot)

    held_outs = _launch_outputs(functools.partial(pulled, held), q, k, v, beta, z, weight)
    live_outs = _launch_outputs(functools.partial(pulled, with_decay), q, k, v, g, beta, z, weight)
    assert held_outs["recurrence_scores_back"] == [1] and live_outs["recurrence_scores_back"] == [2]
    assert held_outs["recurrence_keys_back"] == [3] and live_outs["recurrence_keys_back"] == [5]

HELD_DECAY_STEP = """
import json

import jax
import jax.numpy as jnp
from kernel_compile import lowered_for

from dew.nn.kernels import generation
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kernels.templates import refusals, report
from dew.nn.mixers.lightning import LIGHTNING

shapes = [jax.ShapeDtypeStruct((1, 512, 4, 128), jnp.bfloat16)] * 3
decay = jnp.broadcast_to(-jnp.asarray([0.02, 0.05, 0.1, 0.2], jnp.float32), (1, 512, 4))


def loss(q, k, v):
    out, _ = chunk(LIGHTNING, Chunk(q, k, v, log_decay=decay), chunk_size=64)
    return out.astype(jnp.float32).sum()


with (generation.chosen(gated_delta_rule="mosaic_gpu"),
      refusals.certifying(compile_only_gpus("sm80")[0]), refusals.certifying_aside()):
    lowered = lowered_for(jax.value_and_grad(loss, argnums=(0, 1, 2)), shapes, "sm80")
pulled = [each for each in report.certifications() if each.pulled and not each.refused]
certified = sorted({module for each in pulled for module, _ in each.kernels.values()})
emitted = sorted({call.config for call in kernel_calls(lowered) if call.kind == "mosaic_gpu"})
print(json.dumps({"refused": [str(why) for why in report.uncertified().values()],
                  "pulled": len(pulled), "unique_configs": len({each.config for each in pulled}),
                  "certified": certified, "emitted": emitted}))
"""
"""A lightning layer's training step (its decay a constant, as its slopes are) lowered for a compile-only
A100 on Mosaic GPU, each launch certified aside (`report.capture`), as benchmark_recurrence certifies it."""


def test_a_lightning_step_with_its_decay_held_is_certified_aside(tmp_path):
    """`HELD_DECAY_STEP`: each launch's certification replays its captured program in reverse mode over
    every operand (`templates.replay`), the decay's too, where the step's own derivative held it still: the
    template's rule takes its decay's gradient statically (`template.mosaic_rule`'s `decayed`, from
    `recurrence_chunk._per_product`'s live leaves), so its residuals are alike either way. Set by the decay's
    perturbation, an A100 run raised `StoreException: Store occupied with not-equal value` there."""
    found = fresh(HELD_DECAY_STEP, platforms="cpu", cache_dir=tmp_path)
    assert not found["refused"], found
    assert found["pulled"] and found["unique_configs"] == found["pulled"], found
    assert found["emitted"] and found["emitted"] == found["certified"], found
