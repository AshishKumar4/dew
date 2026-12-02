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
from generation_support import ONE_MULTIPROCESSOR
from process_support import fresh
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import chunk_on, draw as hooked_draw, formed, token_by_token
from test_recurrence_mosaic import template_call

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.templates import assembled
from dew.nn.kernels.templates.recurrence import template
from dew.nn.programs import NATIVE_KERNELS, equations

HOOKS = recurrence.Hooks(decay='scalar', delta=False)
"""Lightning attention's form: a decay a head, no delta rule, no write gate."""

LIGHTNING_SEEDS = 32
"""Lightning attention's fast forms' declared draws on a GPU tier, fla run live there
(`lightning_fast_forms_are_as_exact_as`)."""


def drawn(seed: int) -> Chunk:
    """A seed's lightning operands: the queries, keys and values bf16, as MiniMax's layer calls the rule."""
    (operands,) = hooked_draw(HOOKS, packed=False, seed=seed)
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


def test_lightning_attentions_write_at_fp32s_edge_is_as_exact_as_fla_interpreted():
    """Lightning attention's write under the run's fast forms rounds each token's decayed value, as fla's
    `chunk_fwd_kernel_h` does (`b_v * exp(g_last - g)` cast bf16 before `k^T v`), not its decayed key, as
    mamba_ssm's SSD places its write gate: at fp32's edge the two part. A key of 2^64 and a value of
    (145/128) 2^64 decayed by exp(-0.1268) to the chunk's end: rounded on the key, 113/128, the write is
    (16385/16384) 2^128, past fp32's largest; on the value, 255/256, (255/256) 2^128, fla's, finite (base
    review 3ee9253c9 F1). Over draws of that edge among normal keys and values, the final memory on par from
    float64 with recorded fla's (`fla_sites`' 'lightning at fp32's edge', check 1, row 7358)."""
    the_template_is_as_exact_as_fla(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64),
                                    "lightning at fp32's edge", ('final',), under=fast)


def query_key_programs(given: Chunk, target: generation.GpuTarget) -> int:
    """The programs the template's query and key backward launches over `given` at its derived tiles on
    `target`, bound as the run's fast forms bind it (`template_call` under `fast`: fla's rounding, values
    gated), the call the fla check runs."""
    def planned():
        bound = template_call(given, HOOKS)
        with generation.assumed(target):
            return template.MOSAIC.launches(bound, template.MOSAIC.derived(bound, target), target,
                                            backward=True)

    (query_key,) = (launch for launch in fast(planned)() if launch.name == 'recurrence_query_key')
    return query_key.programs


@pytest.mark.check1_shards(seeds=32, per_task=4)
def test_lightning_attentions_fast_forms_on_one_multiprocessor_are_as_exact_as_fla_interpreted():
    """`test_lightning_attentions_fast_forms_are_as_exact_as_fla_interpreted` on one multiprocessor
    (`ONE_MULTIPROCESSOR`), whose persistent launches hold fewer programs than an H100's, each walking several
    tiles in turn: its query and key backward's among them, whose first step's scores products are a segment
    of their own without the delta rule (`mosaic.Walk.persisted`, row 14296's theme)."""
    (given, _) = chunk_of(sites()['lightning'].arrays(0))
    assert query_key_programs(given, ONE_MULTIPROCESSOR) < query_key_programs(given,
                                                                               generation.gpu_target('sm90'))

    def on_one(run):
        def ran(*arguments):
            with generation.assumed(ONE_MULTIPROCESSOR, interpreted=True):
                return run(*arguments)
        return ran

    the_template_is_as_exact_as_fla(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64),
                                    'lightning', LIGHTNING_LEAVES, under=lambda run: on_one(fast(run)),
                                    label="lightning attention's fast forms on one multiprocessor")


def _launch_outputs(fn, *operands) -> dict[str, list[int]]:
    """Each native launch's outputs in `fn`'s trace over `operands` (`programs.NATIVE_KERNELS`: a grid's
    call and a Mosaic GPU kernel's core map), its sub-programs' included (`programs.equations`), by kernel
    name less its launch's digest (`assembled.kernel_of`): a launch's count each time it is traced."""
    found: dict[str, list[int]] = {}
    for equation in equations(jax.make_jaxpr(fn)(*operands).jaxpr):
        if equation.primitive in NATIVE_KERNELS:
            name = assembled.kernel_of(str(equation.params["name"]))[0]
            found.setdefault(name, []).append(len(equation.outvars))
    return found


def test_lightning_attentions_gradients_with_its_decay_held_are_those_it_differentiates_interpreted():
    """A lightning layer's decay is a constant of its call (its slopes, `dew.nn.mixers.lightning`): no
    gradient reaches it, so the template's backward, reached through the chunked op's public route, forms no
    decay gradient (`mainloop.Call.decayed`): its scores backward stores the scores' gradient alone, no pair
    terms beside it; and the queries', keys' and values' gradients under the run's fast forms are those, bit
    for bit, of the same call differentiated in its decay too."""
    from test_recurrence_chunk import cotangents

    (given, _) = chunk_of(sites()['lightning'].arrays(0))
    out_grad, final_grad = cotangents(given, 0)
    run = fast(functools.partial(chunk_on, 'mosaic_gpu', HOOKS, chunk_size=64))

    def with_decay(query, key, value, log_decay):
        return run(dataclasses.replace(given, query=query, key=key, value=value, log_decay=log_decay))

    def held(query, key, value):
        return with_decay(query, key, value, given.log_decay)

    operands = (given.query, given.key, given.value)

    def pulled(fn, *arguments):
        return jax.vjp(fn, *arguments)[1]((out_grad, final_grad))

    assert _launch_outputs(functools.partial(pulled, held), *operands)["recurrence_scores_back"] == [1]
    assert _launch_outputs(functools.partial(pulled, with_decay), *operands,
                           given.log_decay)["recurrence_scores_back"] == [2]
    for found, differentiated in zip(pulled(held, *operands), pulled(with_decay, *operands,
                                                                     given.log_decay)[:3], strict=True):
        np.testing.assert_array_equal(np.asarray(found), np.asarray(differentiated))



HELD_DECAY_STEP = """
import json

import jax
import jax.numpy as jnp
from kernel_compile import lowered_for

from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.kernels.templates import report
from dew.nn.mixers.lightning import LIGHTNING

shapes = [jax.ShapeDtypeStruct((1, 512, 4, 128), jnp.bfloat16)] * 3
decay = jnp.broadcast_to(-jnp.asarray([0.02, 0.05, 0.1, 0.2], jnp.float32), (1, 512, 4))


def loss(q, k, v):
    out, _ = chunk(LIGHTNING, Chunk(q, k, v, log_decay=decay), chunk_size=64)
    return out.astype(jnp.float32).sum()


with report.certifying(compile_only_gpus("sm80")[0]), report.certifying_aside():
    lowered_for(jax.value_and_grad(loss, argnums=(0, 1, 2)), shapes, "sm80")
print(json.dumps({"refused": [str(why) for why in report.uncertified().values()]}))
"""
"""A lightning layer's training step (its decay a constant, as its slopes are) lowered for a compile-only
A100, each launch certified aside (`report.capture`), as tools/benchmark_recurrence.py's run certifies it."""


def test_a_lightning_step_with_its_decay_held_is_certified_aside(tmp_path):
    """`HELD_DECAY_STEP`: each launch's certification replays its captured program in reverse mode over
    every operand (`templates.replay`), the decay's too, where the step's own derivative held it still: the
    template's rule takes its decay's gradient statically (`template.mosaic_rule`'s `decayed`, from
    `recurrence_chunk._per_product`'s live leaves), so its residuals are alike either way. Set by the decay's
    perturbation, M-JS-342's A100 run raised `StoreException: Store occupied with not-equal value` there."""
    found = fresh(HELD_DECAY_STEP, platforms="cpu", cache_dir=tmp_path)
    assert not found["refused"], found
