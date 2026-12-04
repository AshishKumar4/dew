"""The recurrence template's Mosaic GPU mainloop's gradient (`mainloop_backward.gradients`, its fast backward)
through the chunked op's explicit route, as test_recurrence_mosaic holds its forward: check 1 of the rule's
gradient against its reference's, both from float64, over a GPU's cases and, interpreted off one, the cases
that cover each launch (`INTERPRETED_GRADIENT`); a gradient the fast backward does not take, refused. A file
of its own: interpreted, the forward's and the gradient's checks together took 37 minutes in one process, past
a CI task's deadline."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import ROUNDED
from fla_sites import the_template_is_as_exact_as_fla
from generation_support import COMPILES_ON_CPU, INTERPRETS, ONE_MULTIPROCESSOR, runs
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import ROUTES, chunk_on, cotangents, formed, on_route, routed, token_by_token
from test_recurrence_mosaic import (
    COVERED,
    DTYPES,
    INTERPRETED_GRADIENT,
    NARROW,
    PACKED_DOCUMENTS,
    SHAPES,
    case_hooks,
    draw,
    geometry,
    interpreted,
    on_the_mainloop,
    recorded_site,
    refused_ladder,
    refuses_its_gradient,
    resource_operands,
    template_call,
)

from dew.nn.backbones.decoder_block import RematPolicy
from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.templates import bundles, mosaic_sm90, mosaic_sm100
from dew.nn.kernels.templates.recurrence import chunk_forward, mainloop, mainloop_backward, template
from dew.nn.kernels.templates.recurrence.template import mosaic_rule
from dew.nn.residuals import DELTA_RULE_RESIDUALS, recomputing

pytestmark = pytest.mark.kernel

REMATS = {'kept': ((), None), 'recomputed': (('delta_memory',), None), 'saved': ((), DELTA_RULE_RESIDUALS)}
"""The remat rungs a gradient case runs under, each the names its layers recompute (`recomputing`) and those a
checkpoint saves (`decoder_block.RematPolicy.save`, None for no checkpoint): the forward's memories kept,
recomputed in the backward, or kept by their names under a checkpoint saving the delta rule's (row 2023)."""

GRADIENT_GRID = [(case, dtype, remat) for remat in REMATS for dtype in DTYPES for case in SHAPES]
"""The gradient's cases, the CPU's (`INTERPRETED_GRADIENT`) and the GPU flow's."""


def drawn(dtype, seed: int, **shape) -> tuple[Chunk, tuple[jax.Array, jax.Array]]:
    """A draw's operands (`draw`), its documents' starts taken out (`restarted` puts them back: they are not
    differentiable), and cotangents of its output, in `dtype`, and its final memory, fp32, from the seed's
    own stream (`cotangents`)."""
    (operands,) = draw(dtype, seed, **shape)
    return dataclasses.replace(operands, starts=None), cotangents(operands, seed)


def restarted(fn, case: str):
    """`fn` on operands whose documents start as the case's draws' do (`draw`'s, the same each seed)."""
    (operands,) = draw(jnp.float32, 0, **geometry(case))
    return lambda drawn: fn(dataclasses.replace(drawn, starts=operands.starts))


def interpreted_gradient(case: str, dtype: str, remat: str) -> Callable:
    """An interpreted gradient case's test, its one declaration: the case among `INTERPRETED_GRADIENT` and
    its check 1 (`the_mosaic_gradient_is_as_exact_as_its_reference`) run by the test it decorates, a check-1
    site of its own (its `check1_shards` mark). Whole, these cases took 122 to 225 seconds (train 270's CI on
    66a222273, ledger 2127), 483 to 653 (train 479's on e82eab19a) and 474 (the recomputed one, train 521's
    on e65403fc9); a map task of 80 seeds of the three 256-seed cases took 525 s, one of 15 of the two
    128-seed cases 159 s (other-shards at 77a98366c), so each case is a site apart, on the routes its
    covering gives it (`COVERED`, `routed`)."""
    assert (case, dtype, remat) in INTERPRETED_GRADIENT, (case, dtype, remat)
    return routed(lambda: the_mosaic_gradient_is_as_exact_as_its_reference(case, DTYPES[dtype], remat),
                  COVERED[case, dtype, remat])


@pytest.mark.check1_shards(seeds=256, per_task=20)
@interpreted_gradient('packed documents', 'bf16', 'kept')
def test_a_packed_bf16_gradient_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` at packed documents in bf16, from the forward's
    memories kept: a task of 32 seeds took 122 s (grad-shards at 61f6e8d39)."""


@pytest.mark.check1_shards(seeds=256, per_task=32)
@interpreted_gradient('a ragged length', 'bf16', 'kept')
def test_a_ragged_bf16_gradient_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` at a ragged length in bf16, from the forward's
    memories kept."""


@pytest.mark.check1_shards(seeds=256, per_task=32)
@interpreted_gradient('one sequence', 'bf16', 'kept')
def test_a_bf16_gradient_over_one_sequence_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` at one sequence in bf16, from the forward's
    memories kept."""


@pytest.mark.check1_shards(seeds=128, per_task=16)
@interpreted_gradient('a decay a key dimension', 'bf16', 'kept')
def test_a_bf16_gradient_under_a_decay_a_key_dimension_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` under a decay a key dimension in bf16, from the
    forward's memories kept."""


@pytest.mark.check1_shards(seeds=128, per_task=12)
@interpreted_gradient('a decay a key dimension', 'fp32', 'kept')
def test_an_fp32_gradient_under_a_decay_a_key_dimension_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` under a decay a key dimension in fp32 under the
    run's fast forms (`key_backward` in `mainloop.FAST_PARTS` bf16 parts, refused at exact products,
    `mainloop.per_key_refusal`), from the forward's memories kept, held to recorded fla-core's fp32."""


@pytest.mark.check1_shards(seeds=128, per_task=12)
@interpreted_gradient('a ragged length', 'fp32', 'kept')
def test_a_ragged_fp32_gradient_is_as_exact_as_its_reference():
    """`the_mosaic_gradient_is_as_exact_as_its_reference` at a ragged length in fp32, from the forward's
    memories kept: 5.1 s a seed."""


def the_mosaic_gradient_is_as_exact_as_its_reference(case, dtype, remat):
    """The gradient of the mainloop's rule on par from float64 with its reference's over the case's draws
    (check 1, truth the recurrence a token at a time's in float64): in a 16-bit call the mainloop's fast
    backward (`mainloop_backward.gradients`, fla's DAG; under a decay a key dimension fla_kda's,
    `key_backward`) against recorded fla-core's (`fla_sites`: chunk_gated_delta_rule's, chunk_kda's), from
    the forward's memories kept, under a remat rung that recomputes them (`recomputing`) recomputed, or under
    a checkpoint saving the delta rule's names kept by them. A call the template refuses is checked refused
    and its gradient on the mainloop's rule (`on_the_mainloop`). A gradient the fast backward does not take
    (`mainloop_backward.fast_backward_form`) or one whose launches the device does not hold
    (`Mosaic.trains`), the rule refuses as it is traced: the delta rule's selector
    gives it the port or the portable math, whose check 1
    test_recurrence_chunk holds (row 1926: no kernel falls back inside itself)."""
    hooks = case_hooks(case)

    # Packed documents bounded as a layer bounds them (`PACKED_DOCUMENTS`).
    bound = {'max_segments': PACKED_DOCUMENTS} if SHAPES[case].get('packed') else {}

    # Plain functions: the gate compiles both arms alike (`reference_error._arms`).
    def compiled(fn):
        recomputed, saved = REMATS[remat]

        def traced(*arguments):
            run = restarted(functools.partial(fn, **bound), case)
            if saved is not None:
                run = jax.checkpoint(run, policy=RematPolicy(save=saved).checkpoint_policy())
            with recomputing(recomputed):
                return with_gradients(run)(*arguments)

        return traced

    on = on_the_mainloop(hooks, case, dtype)
    if on is None:
        return
    draws = functools.partial(drawn, dtype, **geometry(case))
    # Drawn on the host: a GPU tier's prepare runs no program on its device (row 7869).
    with jax.default_device(jax.devices("cpu")[0]):
        (sample,) = jax.device_get(draw(dtype, 0, **geometry(case)))
    # Judged under the forms the call runs (`on_the_mainloop`'s fast ones): an fp32 call's rounding reads the
    # product precision they set (`recurrence_chunk.fast_rounding`).
    if not formed('fast', trained)(sample, hooks):
        refuses_its_gradient(compiled(on), *draws(0))
        return
    recomputed, saved = REMATS[remat]

    def rule(given: Chunk):
        run = functools.partial(on, **bound)
        if saved is not None:
            run = jax.checkpoint(run, policy=RematPolicy(save=saved).checkpoint_policy())
        return run(given)

    def under(run):
        def traced(*arguments):
            with recomputing(recomputed):
                return run(*arguments)

        return traced

    the_template_is_as_exact_as_fla(rule, recorded_site(case, dtype),
                                    label=f'the mosaic gradient, {case} in {jnp.dtype(dtype).name}',
                                    under=under)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize('case', ['one sequence', 'packed documents'])
def test_tcgen05s_chunks_train_as_wgmma_does_interpreted(case):
    """The template's training step at a B200's derived tiles on its bundle (tcgen05's 64-row products into
    tensor memory read back in the WGMMA layout, `mosaic_sm100.CHUNKS`, interpreted: Mosaic GPU's interpreter
    models tensor memory and tcgen05's products) on par from float64 with the same tiles on wgmma's bundle
    (check 1, the truth the recurrence a token at a time in float64): its output, final memory and every
    operand's gradient in bf16 (row 4747). Wgmma's arm is held to recorded fla-core
    (`the_mosaic_gradient_is_as_exact_as_its_reference`)."""
    hooks, dtype = case_hooks(case), jnp.bfloat16
    (sample, _) = drawn(dtype, 0, **geometry(case))
    tiles = template.MOSAIC.derived(template_call(sample, hooks), generation.gpu_target('sm100'))
    assert tiles is not None

    def on(family):
        def rule(given):
            return template.mosaic_rule(given.query, given.key, given.value, given.log_decay, given.beta,
                                        given.state, tiles=tiles, family=family, delta=hooks.delta,
                                        scale=given.key.shape[-1] ** -0.5, bound=hooks.inverse_bound,
                                        rounded=True)
        return jax.jit(with_gradients(rule))

    assert_as_exact(on(mosaic_sm100.CHUNKS), on(mosaic_sm90.WGMMA), functools.partial(drawn, dtype,
                    **geometry(case)), f'tcgen05 chunks training, {case}', seeds=8,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, hooks))))


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize('family', ['wgmma', 'mma.sync'])
@pytest.mark.parametrize('case', ['one sequence', 'a decay a key dimension'])
def test_a_128_token_chunk_trains_as_64_does_interpreted(case, family):
    """The template's forward and fast backward (`chunk_forward.kept_forward`,
    `mainloop_backward.kept_backward`) at 128 tokens a chunk (`Tiles.chunk`), interpreted on wgmma's and
    mma.sync's bundles, on par from float64
    with the same launches at 64 (check 1, the truth the recurrence a token at a time in float64): the output,
    final memory and every operand's gradient in bf16 (row 4770). No rule derives 128 at the scoreboard's
    geometries, whose launches at 128 pass a GPU's resources (`template.chunk_of`'s step down,
    jsf-chunkchoice), so the launches are called as the rule calls them."""
    hooks, dtype = case_hooks(case), jnp.bfloat16
    bundle = bundles.of({'wgmma': 'sm90', 'mma.sync': 'sm80'}[family], jnp.bfloat16)
    (sample, _) = drawn(dtype, 0, **geometry(case))
    tiles = template.MOSAIC.derived(template_call(sample, hooks), generation.gpu_target('sm90'))
    assert tiles is not None

    def at(chunk):
        common = {'tiles': dataclasses.replace(tiles, chunk=chunk), 'family': bundle, 'interpret': True,
                  'delta': hooks.delta, 'rounded': True}

        def trained(given, cotangent):
            operands = (given.query, given.key, given.value, given.log_decay, given.beta, given.state)
            out, final, (inverse, kept) = chunk_forward.kept_forward(*operands, **common)
            grads, _ = mainloop_backward.kept_backward(*operands, *cotangent, inverse=inverse, kept=kept,
                                                       **common)
            # Its gradients of the operands, the skip's last beside them none.
            names = ('query', 'key', 'value', 'log_decay', 'beta', 'state')
            return (out, final), dataclasses.replace(given, **{
                name: grad.astype(operand.dtype)
                for name, grad, operand in zip(names, grads[:len(names)], operands, strict=True)})
        return jax.jit(trained)

    assert_as_exact(at(128), at(64), functools.partial(drawn, dtype, **geometry(case)),
                    f'128-token chunks training on {family}, {case}', seeds=8,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, hooks))))


@pytest.mark.parametrize('target', ['sm86', 'sm120'])
def test_kimis_fast_backward_holds_at_a_192_wide_value_head_on_a_99kb_gpu(target):
    """Kimi delta attention's 16-bit training at value heads 192 wide on a GPU of 99 KB of shared memory a
    block (an A10's, an RTX PRO 6000's) takes its fast backward (`Mosaic.trains`): its memory and values
    launches walk a value row a few blocks a step where whole rows overran the block (row 12192: 129024 and
    116736 bytes of its 101376, scratch jsf-v192)."""
    q, k, v, g, beta, h0 = resource_operands('kimi-linear-kda', jnp.bfloat16, 1, 4096)
    v, h0 = (jax.ShapeDtypeStruct((*x.shape[:-1], 192), x.dtype) for x in (v, h0))
    bound = template.MOSAIC.bind(q, k, v, g, beta, h0, None, bound=1.0, rounded=True)
    facts = generation.gpu_target(target)
    with generation.assumed(facts):
        assert template.MOSAIC.trains(bound, facts)


HOPPER_OF_99KB = dataclasses.replace(ONE_MULTIPROCESSOR,
                                     shared_limit=generation.gpu_target('sm86').shared_limit)
"""An H100's facts on one multiprocessor with an sm86's 99 KB of shared memory a block: warpgroup MMA's bundle
walks Kimi's 192-wide value rows a few blocks a step, its values launch persistent (its products' operands
in shared memory, `Family.operands_in_registers`), a program walking several tiles in turn."""


WALKED = ('recurrence_key_memory_back', 'recurrence_key_values_back')
"""The backward launches walking Kimi's value rows a few blocks a step (`key_backward`)."""


def walked_launches(given: Chunk, target, common: dict) -> dict[str, mainloop.Launch]:
    """The `WALKED` launches of the call `a_walked_value_row_trains_as_whole_rows_do` runs over `given`'s
    operands at its `common` forms, planned (`template.planned`) at `target`'s facts (a generation's, or a
    target's own), by name."""
    facts = target if isinstance(target, generation.GpuTarget) else generation.gpu_target(target)
    operands = (given.query, given.key, given.value, given.log_decay, given.beta, given.state)
    shapes = [None if x is None else jax.ShapeDtypeStruct(x.shape, x.dtype) for x in operands]
    forms = {name: value for name, value in common.items() if name != 'interpret'}
    launches = template.planned(*shapes, target=facts, backward=True, **forms)
    found = {launch.name: launch for launch in launches if launch.name in WALKED}
    assert set(found) == set(WALKED), sorted(launch.name for launch in launches)
    return found


def a_walked_value_row_trains_as_whole_rows_do(bundled: str, walked, whole) -> None:
    """Kimi delta attention's forward and fast backward (`chunk_forward.kept_forward`,
    `mainloop_backward.kept_backward`) at value heads 192 wide, interpreted on `bundled`'s bundle at the
    `walked` facts, whose shared memory its memory and values launches walk a value row a few blocks a step
    in (`key_backward._key_memory_tiles`, `_key_values_walked`; row 12192), on par from float64 with the same
    launches at the `whole` facts, which take whole rows (check 1, the truth the recurrence a token at a time
    in float64): the output, final memory and every operand's gradient in bf16."""
    case = 'a decay a key dimension'
    hooks, dtype = case_hooks(case), jnp.bfloat16
    shape = {**geometry(case), 'value_width': 192}
    bundle = bundles.of(bundled, jnp.bfloat16)
    common = {'tiles': NARROW, 'family': bundle, 'interpret': True, 'delta': hooks.delta, 'rounded': True}
    (sample, _) = drawn(dtype, 0, **shape)
    # The walked arm walks its rows where the other takes them whole, both launches: fewer bytes a step, each
    # held by a multiprocessor; where its products read shared memory, on fewer multiprocessors than the
    # other's, its persistent values launch's programs each walk several tiles.
    walking, taking = walked_launches(sample, walked, common), walked_launches(sample, whole, common)
    for name, launch in walking.items():
        assert launch.resident > 0 and launch.step_bytes < taking[name].step_bytes, (launch, taking[name])
    facts = walked if isinstance(walked, generation.GpuTarget) else generation.gpu_target(walked)
    fewer = facts.multiprocessors < generation.gpu_target(whole).multiprocessors
    if not bundle.operands_in_registers and fewer:
        values = 'recurrence_key_values_back'
        assert walking[values].programs < taking[values].programs, (walking[values], taking[values])

    def at(target):
        def trained(given, cotangent):
            operands = (given.query, given.key, given.value, given.log_decay, given.beta, given.state)
            with generation.assumed(target, interpreted=True):
                out, final, (inverse, kept) = chunk_forward.kept_forward(*operands, **common)
                grads, _ = mainloop_backward.kept_backward(*operands, *cotangent, inverse=inverse, kept=kept,
                                                           **common)
            names = ('query', 'key', 'value', 'log_decay', 'beta', 'state')
            return (out, final), dataclasses.replace(given, **{
                name: grad.astype(operand.dtype)
                for name, grad, operand in zip(names, grads[:len(names)], operands, strict=True)})
        return jax.jit(trained)

    assert_as_exact(at(walked), at(whole), functools.partial(drawn, dtype, **shape),
                    f'a value row walked on {bundled}, {case}', seeds=8,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, hooks))))


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_value_row_walked_a_few_blocks_a_step_trains_as_whole_rows_do_interpreted():
    """`a_walked_value_row_trains_as_whole_rows_do` on mma.sync's bundle at an sm86's facts, whose 99 KB of
    shared memory a block walks a value row, against an A100's, which takes it whole."""
    a_walked_value_row_trains_as_whole_rows_do('sm86', 'sm86', 'sm80')


@pytest.mark.check1_shards(seeds=8, per_task=4)
def test_a_persistent_program_walking_value_rows_trains_as_whole_rows_do_interpreted():
    """`a_walked_value_row_trains_as_whole_rows_do` on warpgroup MMA's bundle on a Hopper of 99 KB a block
    and one multiprocessor (`HOPPER_OF_99KB`), against an H100's whole rows: its values launch persistent as a
    whole row's is, its walk's segments and carry each tile's (`mosaic.Walk.persisted`, row 14296's theme),
    its one multiprocessor's programs fewer than an H100's, each walking several tiles in turn."""
    a_walked_value_row_trains_as_whole_rows_do('sm90', HOPPER_OF_99KB, 'sm90')


@pytest.mark.parametrize('case', ['a ragged length', 'a decay a key dimension'])
def test_a_recomputed_gradient_trains_as_its_kept_forward(case):
    """The gradient through the template (interpreted off a GPU) under the remat rung that recomputes the
    forward's memories (`recomputing(('delta_memory',))`), its recompute reading the inverse the forward
    kept (row 3591), over one draw of its recorded site: bitwise the gradient its kept memories give, whose
    check 1 against recorded fla holds both (`the_mosaic_gradient_is_as_exact_as_its_reference`)."""
    from fla_sites import LEAVES, ruled, sites
    on = on_the_mainloop(case_hooks(case), case, jnp.bfloat16)
    arrays = sites()[recorded_site(case, jnp.bfloat16)].arrays(0)

    def under(names):
        def run(given):
            with recomputing(names):
                return ruled(on, given, LEAVES)
        return run

    found = (jax.tree.leaves(jax.jit(under(names))(arrays)) for names in ((), ('delta_memory',)))
    for leaf, a, b in zip(LEAVES, *found, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b)), leaf


WALK_GRID = [('one sequence', 'forward'), ('one sequence', 'training')]
INTERPRETED_WALKS = {('one sequence', 'forward')}
"""A two-role walk's products: the forward interpreted off a GPU, its fast backward the GPU flow's."""
WALKS = interpreted(WALK_GRID, INTERPRETED_WALKS)


@runs('sm90')
@pytest.mark.parametrize(('case', 'product'), WALKS)
@pytest.mark.check1_shards(seeds=256, per_task=128)
def test_a_walk_of_two_roles_is_as_exact_as_its_reference(case, product):
    """The states and reverse launches with two value blocks of a sequence and head a program, one a
    consumer role (`Tiles.walkers`, warpgroup MMA's bundle, which the derivation gives a call whose walks
    fill more than a wave), on par from float64 with recorded fla-core's forward, or forward and gradient
    (`fla_sites`), over the case's draws (check 1, truth the recurrence a token at a time's): each role's
    columns, staging and stores its own. Off a GPU interpreted; a GPU that runs no Hopper kernels (an A100)
    skips it. Its interpreted forward's 256 recorded draws took 108 s whole with the shared cache warm
    (jsf-slow-37e5) and 135 to 148 s in main's CI (ea1d57903, 614382ac3): a site, two map tasks."""
    hooks = recurrence.Hooks(decay='scalar', scale=SHAPES[case]['key_width'] ** -0.5, write_bound=1.0)
    tiles = mainloop.Tiles(32, 1, walkers=2, chunk=64)

    def walked(given: Chunk):
        return mosaic_rule(given.query, given.key, given.value, given.log_decay, given.beta, given.state,
                           tiles=tiles, scale=hooks.scale, bound=hooks.inverse_bound,
                           family=bundles.of('sm90', jnp.bfloat16))

    site = f"walk/{'cpu' if mainloop.family_of() is None else 'gpu'}"
    if product == 'forward':
        the_template_is_as_exact_as_fla(walked, site, ('out', 'final'), f'a two-role walk, {case}')
        return
    the_template_is_as_exact_as_fla(walked, site, label=f'a two-role walk\'s gradient, {case}')


def _cancelling_group(seed: int, group: int = 16, length: int = 64, width: int = 16) -> tuple:
    """A draw whose key head's `group` value heads' own scores' gradients cancel across it exactly: each
    token's values one-hot at a column the seed draws, shared by the group, and its output's gradient there
    a dyadic a head, `+-A` (of order 128, alternating) with a fine remainder between, so each head's
    `ds = dO . v` is exact and their sum is the remainders' (about 1e-3, of terms of order 128), which an
    fp32 sum in any order rounds at `A`'s ulp; decays near zero (`log a = -40` a token), so a token's own pair
    alone reaches its query's and key's gradients, and no memory entering. `(operands, cotangents)`, fp32."""
    rng = np.random.default_rng([seed, 10551])
    query = rng.standard_normal((1, length, 1, width)).astype(np.float32)
    key = rng.standard_normal((1, length, 1, width)).astype(np.float32)
    column = rng.integers(0, width, length)
    value = np.zeros((1, length, group, width), np.float32)
    value[0, np.arange(length), :, column] = 1.0
    big = 128.0 * (1.0 + rng.integers(1, 2 ** 7, (length, 1)) / 2 ** 7)
    fine = rng.integers(-2 ** 12, 2 ** 12, (length, group)) / 2 ** 22
    signs = np.where(np.arange(group) % 4 == 0, 1.0, np.where(np.arange(group) % 4 == 2, -1.0, 0.0))
    terms = (big * signs + fine).astype(np.float32)
    d_out = 0.5 * rng.standard_normal((1, length, group, width)).astype(np.float32)
    d_out[0, np.arange(length), :, column] = terms
    log_decay = np.full((1, length, group), -40.0, np.float32)
    operands = Chunk(jnp.asarray(query), jnp.asarray(key), jnp.asarray(value),
                     log_decay=jnp.asarray(log_decay), state=jnp.zeros((1, group, width, width), jnp.float32))
    return operands, (jnp.asarray(d_out), jnp.zeros((1, group, width, width), jnp.float32))


@INTERPRETS
def test_a_groups_cancelling_scores_gradient_is_rounded_once_on_the_template_interpreted():
    """The template's gradient of a call without the delta rule (a decay a head) at sixteen value heads a key
    head, fp32 under the accurate forms, interpreted off a GPU: where the group's own scores' gradients
    cancel to about 1e-3 from terms of order 128 (`_cancelling_group`), its queries' and keys' gradients
    are the float64 truth's rounded once (check 1, `ROUNDED`): the group summed compensated
    (`mainloop_backward._grouped_scores`), which a plain fp32 sum, rounding each partial at the large terms'
    ulp, misses by percent (row 10551; row 2066's seed 117 lost a quarter of dq and dk)."""
    hooks = recurrence.Hooks(decay='scalar', delta=False)

    def gradients(kernel):
        def run(operands, cotangent):
            _, pulled = with_gradients(functools.partial(chunk_on, kernel, hooks, chunk_size=64))(operands,
                                                                                                 cotangent)
            return {'queries': pulled.query, 'keys': pulled.key}
        return run

    accurate = dataclasses.replace(generation.numerics(), forms='accurate')
    with generation.run_precision(accurate):
        assert_as_exact(jax.jit(gradients('mosaic_gpu')), ROUNDED, _cancelling_group,
                        "a key head's sixteen value heads' cancelling scores' gradient",
                        seeds=8, truth_fn=jax.jit(gradients('xla')))


ROUNDED_EXACTLY = {
    "a write": ({"x": 129 / 128, "B": 1.0, "C": 0.0, "dt": 129 / 256, "dy": 0.0}, "final", 16641 / 32768),
    "a write gate's gradient": ({"x": 1.0, "B": 1.0, "C": 129 / 128, "dt": 0.5, "dy": 129 / 128}, "ddt",
                                16641 / 16384),
}
"""One live token's rated scan whose value mamba_ssm's 16-bit arithmetic holds exactly, each case's operands
at the token (zero elsewhere, `A = D = 0`, no entering memory), the value it checks and that value: its
write, `(B dt)^T x` with `B dt` and `x` each a bf16 number (the gate on the keys' side, `_chunk_state_fwd`),
and its write gate's gradient, `dy (C B) x` summed in fp32 (`_chunk_scan_chunk_state_bwd_dx`)."""


@pytest.mark.parametrize('case', ROUNDED_EXACTLY)
def test_the_rated_scan_rounds_where_mamba_ssm_does(case):
    """A rated scan's (Mamba2's SSD) 16-bit call on the template under the run's fast forms, interpreted off
    a GPU, at one live token whose value mamba_ssm's arithmetic holds exactly (`ROUNDED_EXACTLY`): the
    template's is that value, its gate on the keys' side and its values' gradient in fp32 rounding nothing
    mamba_ssm's does not."""
    at, checked, value = ROUNDED_EXACTLY[case]
    hooks = recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True)
    rows, length, heads, states, width = 1, 64, 1, 64, 64

    def one(name, shape, dtype):
        return jnp.zeros(shape, jnp.float32).at[(0,) * len(shape)].set(at[name]).astype(dtype)

    x, B, C = (one(name, (rows, length, heads, size), jnp.bfloat16)
               for name, size in (("x", width), ("B", states), ("C", states)))
    dt = one("dt", (rows, length, heads), jnp.float32)
    dy = one("dy", (rows, length, heads, width), jnp.float32)
    zero = jnp.zeros((heads,), jnp.float32)

    def scanned(dt):
        return chunk_on('mosaic_gpu', hooks, Chunk(C, B, x, beta=dt, rate=zero, skip=zero), chunk_size=64)

    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')):
        if checked == "final":
            found = jnp.max(jnp.abs(scanned(dt)[1]))
        else:
            found = jax.grad(lambda dt: jnp.sum(scanned(dt)[0].astype(jnp.float32) * dy))(dt)[0, 0, 0]
    assert float(found) == value, f"{case}: {float(found)!r} where mamba_ssm's is {value!r}"


def test_the_rated_scans_skip_reaches_the_output_in_the_dtype_its_caller_asks():
    """A rated scan's (Mamba2's SSD) 16-bit call on the template under the run's fast forms, interpreted off
    a GPU, its output asked in float32 (Mamba-2's mixer asks it so, unrounded for the earlier shards' state it
    adds, `mamba2.chunk_ssd`): with no state term (`B = C = 0`) each output is its skip's product `x D` in
    float32, at `x = D = 129/128` 16641/16384, which a bfloat16 output rounds to 130/128."""
    hooks = recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True)
    rows, length, heads, states, width = 1, 64, 1, 64, 64
    x = jnp.full((rows, length, heads, width), 129 / 128, jnp.bfloat16)
    B = C = jnp.zeros((rows, length, heads, states), jnp.bfloat16)
    dt = jnp.full((rows, length, heads), 0.5, jnp.float32)
    skip = jnp.full((heads,), 129 / 128, jnp.float32)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='fast')):
        out, _ = chunk_on('mosaic_gpu', hooks, Chunk(C, B, x, beta=dt, rate=jnp.zeros((heads,), jnp.float32),
                                                     skip=skip), chunk_size=64, dtype=jnp.float32)
    assert out.dtype == jnp.float32
    assert bool(jnp.all(out == jnp.float32(129 / 128) * jnp.float32(129 / 128)))


def trained(given: Chunk, hooks: recurrence.Hooks) -> bool:
    """Whether the template's gradient runs a call over `given`'s operands under `hooks` on the device its
    launches run for (`Mosaic.trains`: the fast backward takes it, its launches held at the call's tiles)."""
    return template.MOSAIC.trains(template_call(given, hooks), template.Mosaic.launched())


@pytest.mark.parametrize("route", ROUTES)
def test_a_decay_a_key_dimensions_first_token_takes_no_gradient_where_its_sequence_starts_from_none(route):
    """Packed documents under a decay a key dimension: each document after its row's first starts from no
    memory, so its first token's decay scales nothing and its gradient is exactly zero in float64, as fla's
    port takes it (`fla_kda.first_decay_grad`). The template's from its chunk's end, every term of the chunk,
    held 1.5e-7 there against fla's 3.3e-9 on an A100 (row 5194); taken from the memory it scales, zero."""
    case = 'a decay a key dimension, packed'
    hooks = case_hooks(case)
    with on_route(route):
        # The route's geometry: its rows a GPU's, its documents' starts the draw's.
        given, cotangent = drawn(jnp.bfloat16, 0, **geometry(case))
        rule = restarted(functools.partial(chunk_on, 'mosaic_gpu', hooks), case)
        grads = jax.device_get(with_gradients(rule)(given, cotangent))
        (operands,) = draw(jnp.float32, 0, **geometry(case))
    starts = np.asarray(operands.starts)
    later = starts.copy()
    later[:, 0] = False
    dg = np.asarray(grads[1].log_decay)
    assert later.any() and np.all(dg[later] == 0.0)


@COMPILES_ON_CPU
def test_a_saved_fp32_gradient_under_the_highest_precision_runs_the_numbers_its_route_took():
    """An fp32 call's gradient on the template under its fast forms, in a remat saving the delta rule's
    names (`DELTA_RULE_RESIDUALS`) within a caller's 'highest' product precision, lowered for an H100 on
    this CPU (`kernel_compile.lowered_for`): its fast backward runs at the numbers the selector gave the
    call (`recurrence_chunk.chunk`'s `rounded`), not the accurate forms' the remat's pullback read later
    under 'highest', whose solve no sm90 thread holds (`base.Unfitted` natively, M-JS-63)."""
    from fla_sites import ruled
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    hooks = case_hooks("a ragged length")
    given, (dout, dfinal) = drawn(jnp.float32, 0, **SHAPES["a ragged length"])
    arrays = {"q": given.query, "k": given.key, "v": given.value, "g": given.log_decay, "beta": given.beta,
              "h0": given.state, "dy": dout, "dfinal": dfinal}
    run = formed("fast", functools.partial(chunk_on, "mosaic_gpu", hooks))
    saved = jax.checkpoint(run, policy=RematPolicy(save=DELTA_RULE_RESIDUALS).checkpoint_policy())
    abstract = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), arrays)
    with generation.assumed("sm90"), jax.default_matmul_precision("highest"):
        lowered = lowered_for(lambda arrays: ruled(saved, arrays), (abstract,), "sm90")
    assert any(call.name.startswith("recurrence_values_back") for call in kernel_calls(lowered, unrun=True))


@INTERPRETS
@pytest.mark.parametrize(("form", "packed"), [
    pytest.param("turned", False, id="turned-one sequence"),
    pytest.param("turned", True, id="turned-packed", marks=pytest.mark.check1_shards(seeds=8, per_task=4)),
    pytest.param("scalar delta", False, id="scalar delta-one sequence"),
    pytest.param("scalar delta", True, id="scalar delta-packed"),
    pytest.param("rated", False, id="rated-one sequence"),
    pytest.param("rated", True, id="rated-packed", marks=pytest.mark.check1_shards(seeds=128, per_task=12)),
])
def test_an_fp32_call_on_the_template_trains_as_the_portable_math_under_the_accurate_forms_interpreted(
        form, packed, request):
    """An fp32 call the fast backward takes in three bf16 parts under the accurate forms
    (`mainloop_backward.fast_backward_form`): Mamba-3's turned form (`TURNED`, row 7673), the gated delta
    rule's decay a head and Mamba2's rated scan (row 9700), each, where the template takes it, trains on the
    recurrence template's fast backward, output, final memory and every operand's gradient on par with the
    recurrence a token at a time from float64 (check 1, its oracle: no release rounds these forms), the turned
    form's two ranks a token, which no decode step takes, with the portable math's, as its bf16 cell is
    (test_recurrence_mosaic's turned call, row 7971); one it takes none of (the gated delta rule's at its
    draws' widths, no config whose launches the device holds) refused, its forced training call as check 1
    would run it. The rated scan's packed rate gradient, a head's sum over every token, was inconclusive at 40
    seeds (its pooled ratio 1.33 in [0.73, 1.89]): 128, 12 a task (~6.7 s a draw: 32 hit 616 s plus 34 s judge
    on 68d13caa4, row 14410). The turned form's packed eight seeds two tasks: whole, 150 s
    (tests/test_durations.json at fa6094e8d, row 10885)."""
    from map_judge import marked_seeds
    from test_recurrence_chunk import assert_packed_on_par, marked, token_by_token
    from test_recurrence_mosaic import LENGTH, REFUSED, TURNED, hooked_draw, taken
    from test_recurrence_stability import SITES

    hooks = TURNED if form == "turned" else SITES[form]
    documents = ((0, 24, 40), (10, 48))
    starts = marked(documents, LENGTH) if packed else None

    def on(operands, starts=None):
        return chunk_on("mosaic_gpu", hooks, dataclasses.replace(operands, starts=starts))

    def recurred(operands, starts=None):
        if hooks.ranks > 1:
            return chunk_on("xla", hooks, dataclasses.replace(operands, starts=starts))
        return token_by_token(hooks, dataclasses.replace(operands, starts=starts))

    def drawn(seed):
        (operands,) = hooked_draw(hooks, packed=False, seed=seed)
        return operands, cotangents(operands, seed)

    rule = formed("accurate", on)
    sample, cotangent = drawn(0)
    if not formed("accurate", taken)(dataclasses.replace(sample, starts=starts), hooks):
        with pytest.raises(REFUSED):
            jax.eval_shape(with_gradients(functools.partial(rule, starts=starts)), sample, cotangent)
        return
    shards = request.node.get_closest_marker("check1_shards")
    assert_packed_on_par(rule, recurred, drawn, f"{form} fp32 on the template", packed=packed,
                         documents=documents, length=LENGTH, seeds=marked_seeds(request) if shards else 8)


@INTERPRETS
@pytest.mark.parametrize("form", ["rated", "turned"])
def test_an_fp32_calls_scores_cancelling_in_their_leading_parts_train_as_the_recurrence_interpreted(form):
    """An fp32 call under the accurate forms whose queries are multiples of one direction and whose keys are
    projected off it in fp32, so every query-key product (the scores', and the memory's through the keys it
    holds) cancels to a residual of its roundings: the products' leading parts cancel and their lower orders,
    each order's terms in one accumulator (`Family.apart`'s `grouped`, row 15347), carry the result. Output,
    final memory and every operand's gradient on par with the recurrence a token at a time from float64
    (check 1), as the drawn calls are (the test above)."""
    from test_recurrence_chunk import assert_packed_on_par, token_by_token
    from test_recurrence_mosaic import LENGTH, TURNED, hooked_draw
    from test_recurrence_stability import SITES

    hooks = TURNED if form == "turned" else SITES[form]

    def on(operands, starts=None):
        return chunk_on("mosaic_gpu", hooks, dataclasses.replace(operands, starts=starts))

    def recurred(operands, starts=None):
        if hooks.ranks > 1:
            return chunk_on("xla", hooks, dataclasses.replace(operands, starts=starts))
        return token_by_token(hooks, dataclasses.replace(operands, starts=starts))

    def drawn(seed):
        (operands,) = hooked_draw(hooks, packed=False, seed=seed)
        query, key = operands.query, operands.key
        # One direction: the first token's query of each head; every query a multiple of it, every key with
        # its component along it removed in fp32 (a residual of the projection's roundings left).
        direction = query[:, :1]
        query = direction * jnp.linspace(0.5, 2.0, query.shape[1], dtype=query.dtype)[None, :, None, None]
        along = jnp.sum(key * direction, axis=-1, keepdims=True) / jnp.sum(direction * direction, axis=-1,
                                                                            keepdims=True)
        operands = dataclasses.replace(operands, query=query, key=(key - along * direction).astype(key.dtype))
        return operands, cotangents(operands, seed)

    assert_packed_on_par(formed("accurate", on), recurred, drawn, f"{form} fp32 cancelling scores",
                         packed=False, documents=(), length=LENGTH, seeds=8)


@COMPILES_ON_CPU
def test_an_fp32_turned_training_step_certifies_on_h100():
    """Mamba-3's turned form (`TURNED`) in fp32 lowers and certifies its training gradient on a compile-only
    H100 through the template's fast backward (row 7673), taking `mosaic_gpu` with every kernel unspilled."""
    from kernel_compile import lowered_for
    from test_recurrence_mosaic import TURNED, _certified_bodies, hooked_draw

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import report

    (operands,) = hooked_draw(TURNED, packed=False, seed=0)
    shaped = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), operands)
    before = {id(certified) for certified in report.certifications()}
    with report.refusals(), report.certifying(compile_only_gpus("sm90")[0]):
        lowered_for(jax.grad(lambda given: jnp.sum(chunk_on("mosaic_gpu", TURNED, given)[0])),
                    (shaped,), "sm90")
    found = [each for each in report.certifications()
             if id(each) not in before and each.op == type(template.MOSAIC).__name__]
    bodies = _certified_bodies(found)
    assert bodies and all(not entries[-1].refused for entries in bodies.values()), bodies


@pytest.mark.parametrize('kernel', ['recurrence_alone_output', 'recurrence_states'],
                         ids=['forward alone spent', 'training forward spent'])
def test_one_products_spent_ladder_leaves_the_others_launches(kernel):
    """The 27B gated delta net on an H100, one product's kernel refused at its derived tiles' base and every
    rung of its ladder from there (`Mosaic.rungs`, as a compile spends it): the derivation steps that
    product's tiles and leaves the other's launches as they were (`Mosaic._refused`'s product), the training
    call's where a forward alone spent its output launch, the forward alone's where the training forward
    spent its states. Named alike, a forward alone's spill refused the training call's candidates too (row
    10559)."""
    from dew.nn.kernels.templates import report

    operands = resource_operands('qwen3.5-27b-gdn', jnp.bfloat16, 1, 4096)
    bound = template.MOSAIC.bind(*operands, None, bound=1.0)
    alone = mainloop.ran_alone(kernel)
    with report.refusals(), generation.assumed('sm90'):
        target = template.Mosaic.launched()
        first = template.MOSAIC.derived(bound, target)
        base = template._base(first)
        identity = report._identity(template.MOSAIC, bound, generation.gpu_target())
        # The base refused first, whose ladder its rungs then are (`rungs` walks a refused config's).
        rungs = refused_ladder(identity, bound, base, {kernel})
        stepped = template.MOSAIC.derived(bound, target)

        def launches(tiles, training: bool):
            if training:
                return template.MOSAIC.launches(bound, tiles, target, backward=True)
            return template.MOSAIC.launches(bound, tiles.forward or tiles, target, backward=False)

        # Spent: past every rung of its ladder (none where its launch moves no registers), no raise answers.
        assert template.MOSAIC._exhausted(bound, base, target, training=not alone) and stepped is not None, (
            rungs, stepped)
        # The spent product off its ladder, the other's launches as they were.
        assert launches(stepped, not alone) != launches(first, not alone), (first, stepped)
        assert launches(stepped, alone) == launches(first, alone), (first, stepped)
