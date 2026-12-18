"""The recurrence template's Mosaic GPU mainloop (`dew.nn.kernels.templates.recurrence.mainloop`) through the
chunked op with the template named to its selectors (`chunk_on('mosaic_gpu', ...)`), compiled on a GPU of an
instruction family one of its bundles claims (mma.sync, wgmma): check 1 (`reference_error.assert_as_exact`) of
its output and final memory against its reference's (the recurrence a token at a time,
`test_recurrence_chunk.token_by_token`, in an fp32 call, the fla port in a 16-bit one), both from float64,
over one sequence a row and packed documents, value heads over fewer key heads, keys 64 and 128 wide, values
off a block's width, bf16 and fp32 operands and lengths off the chunks, and every hook combination the
mainloop takes (a decay a head or none, with and without the delta rule, Mamba2's rated decay, the skip and
the norm) on the chunked op's own draws (`test_recurrence_chunk`). Off such a GPU the cases run in Mosaic
GPU's interpreter on the interpreted target's bundle (`mainloop.issued`) at one row of a shorter length
(`INTERPRETED_LENGTH`), whose products are the dots they compute: coverage of the mainloop's algebra and its
roles' streams, not proof of its kernels, which the GPU gate is;
the stability suite holds the mainloop under its regimes there (tests/test_recurrence_stability.py)."""


import collections
import contextlib
import contextvars
import dataclasses
import functools
import types
from collections.abc import Callable

import jax
import jax.numpy as jnp
import kernel_matrix
import numpy as np
import pytest
from arm_store import ShapedAlike
from fla_gdn_support import KernelCase
from fla_sites import RECORDED, the_template_is_as_exact_as_fla
from generation_support import COMPILES_ON_CPU, lowers, production_refusals
from kernel_compile import (
    compile_mosaic_kernels,
    each_build,
    gate_generations,
    mosaic_failures,
    runs,
    spill_roles,
    spills,
)
from recurrence_gate_support import compiled_rung, refused_kernels, rejected
from reference_error import assert_as_exact, declared_seeds
from test_recurrence_chunk import (
    FORMED,
    HOOKS,
    KEY_WIDTH,
    LENGTH,
    MOST_DOCUMENTS,
    ROUTES,
    SEEDS as HOOK_SEEDS,
    assert_packed_on_par,
    chunk_on,
    cotangents,
    draw as hooked_draw,
    formed,
    hosted,
    on_route,
    routed,
    sigmoid,
    softplus,
    token_by_token,
    unit,
)

from dew.nn import programs
from dew.nn.kda import KimiDeltaAttention
from dew.nn.kernels import generation, recurrence, recurrence_chunk, targets
from dew.nn.kernels.recurrence_chunk import Chunk, chunk, chunk_rounding, fast_rounding, simple_gla
from dew.nn.kernels.selection import KernelRefused
from dew.nn.kernels.templates import (
    emission,
    kernel_names,
    launch_names,
    mosaic,
    product,
    refusals,
    report,
    resources,
)
from dew.nn.kernels.templates.base import Unfitted
from dew.nn.kernels.templates.recurrence import chunk_forward, intra, mainloop, mainloop_backward, template
from dew.nn.kernels.templates.recurrence.template import mosaic_rule
from dew.nn.residuals import recomputed_memory, recomputing
from tools import benchmark_recurrence

pytestmark = pytest.mark.kernel


SEEDS = 8
"""Draws a case takes, check 1's fewest (`reference_error.FEWEST_SEEDS`)."""


FLOOR = -5.0
"""The least log decay a token the draws give a decay a key dimension, Kimi delta attention's `lower_bound`
(`lower_bound * sigmoid`)."""


NARROW = mainloop.Tiles(32, 1, chunk=64)
"""A 32-wide value block one deep at fla's chunk."""


SHAPES = {
    'one sequence': {'rows': 2, 'length': 192, 'key_heads': 2, 'value_heads': 4, 'key_width': 128,
                     'value_width': 128},
    'a ragged length': {'rows': 2, 'length': 150, 'key_heads': 1, 'value_heads': 2, 'key_width': 64,
                        'value_width': 96},
    'packed documents': {'rows': 2, 'length': 200, 'key_heads': 1, 'value_heads': 3, 'key_width': 64,
                         'value_width': 64, 'packed': True},
    'packed, wide keys': {'rows': 1, 'length': 300, 'key_heads': 1, 'value_heads': 2, 'key_width': 128,
                          'value_width': 128, 'packed': True},
    'a decay a key dimension': {'rows': 2, 'length': 192, 'key_heads': 2, 'value_heads': 2, 'key_width': 64,
                                'value_width': 64, 'per_key': True},
    'a decay a key dimension, packed': {'rows': 2, 'length': 150, 'key_heads': 1, 'value_heads': 1,
                                        'key_width': 64, 'value_width': 64, 'packed': True, 'per_key': True},
}
"""Each case's operands: rows of `length` tokens over `value_heads` value heads a `key_heads` key heads serve,
and packed documents where `packed` (starting on and off the chunks' grid, one shorter than a chunk)."""


INTERPRETED_LENGTH = 140
"""Where Mosaic GPU's interpreter runs a case's launches (`narrowed`), its draws are one row of at most this
many tokens (three chunks, the last ragged, the packed documents' starts still on and off the chunks' grid):
the same structure in the interpreter within a test's ten minutes, which the full geometry is not."""


DTYPES = {'bf16': jnp.bfloat16, 'fp32': jnp.float32}


INTERPRETED_FORWARD = {('one sequence', 'fp32'), ('a ragged length', 'bf16'), ('packed documents', 'bf16'),
                       ('a decay a key dimension', 'bf16'), ('a decay a key dimension', 'fp32'),
                       ('a decay a key dimension, packed', 'bf16'),
                       ('a decay a key dimension, packed', 'fp32')}
"""The forward's cases off the GPU flow (`native`): each launch in each arithmetic (an fp32 call's three
parts, a 16-bit call's), over key blocks and key heads' groups, a ragged chunk, packed documents, a decay a
key dimension's launches packed and not, in fp32 too (refused at exact products). The CPU interprets each as
a drawn test of its own (`drawn_forward`) but the 16-bit call under a decay a key dimension, whose output
and final memory test_recurrence_mosaic_gradient's cell judges on the same recorded site (`fla_sites.ruled`'s
leaves) by the same launches: under a decay a key dimension the inference forward is the training forward's
launches keeping nothing (`chunk_forward.forward`, `kept_forward`'s `keeps`). Under a decay a head a 16-bit
call's ragged and packed cases are drawn tests of their own, at the forward's own tiles (`Tiles.forward`):
interpreted whole, the grid took several times these."""


INTERPRETED_GRADIENT = frozenset({
    ('packed documents', 'bf16', 'kept'), ('a ragged length', 'bf16', 'kept'),
    ('one sequence', 'bf16', 'kept'), ('a ragged length', 'bf16', 'recomputed'),
    ('a decay a key dimension', 'bf16', 'kept'), ('a decay a key dimension', 'fp32', 'kept'),
    ('a ragged length', 'fp32', 'kept')})
"""The gradient's cases the CPU interprets, each `(case, dtype, remat)` a check-1 site of its own
(test_recurrence_mosaic_gradient's `interpreted_gradient`): the fast backward's launches over a ragged chunk,
two key blocks and two key heads' groups, packed documents, its forward's memories kept and recomputed, under
a decay a key dimension (`key_backward`'s), and an fp32 call's under the run's fast forms: the whole grid
interpreted took several times these."""


FORWARD_SITES = frozenset(
    (case, dtype) for case, dtype in INTERPRETED_FORWARD
    if not (SHAPES[case].get('per_key') and DTYPES[dtype] == jnp.bfloat16
            and (case, dtype, 'kept') in INTERPRETED_GRADIENT))
"""The interpreted forward's sites (`drawn_forward`), each `(case, dtype)`: `INTERPRETED_FORWARD` but a
16-bit call under a decay a key dimension whose gradient site judges its output and final memory by the same
launches (`INTERPRETED_FORWARD`'s)."""


SEEDED_SITES = ({'route': 'sm80', 'case': 'a decay a key dimension', 'dtype': 'bf16', 'pass': 'kept'},
                {'route': None, 'case': 'a decay a key dimension', 'dtype': 'fp32', 'pass': 'forward'})
"""The interpreted sites at the routes their faults showed on, which every covering keeps: an A100's Kimi
delta attention gradients wrong unseen off a GPU while wgmma's alone was interpreted (row 5194), and an fp32
call's output under a decay a key dimension non-finite on every seed under the fast forms (audit A6)."""

ROWS_WITNESSES = (
    {'route': 'sm80', 'case': 'one sequence', 'dtype': 'fp32', 'pass': 'forward'},
    {'route': 'sm100', 'case': 'one sequence', 'dtype': 'fp32', 'pass': 'forward'},
    {'route': 'sm80', 'case': 'a decay a key dimension, packed', 'dtype': 'bf16', 'pass': 'forward'},
    {'route': 'sm100', 'case': 'a decay a key dimension, packed', 'dtype': 'fp32', 'pass': 'forward'})
"""The interpreted sites whose witness keeps their GPU geometry on each routed bundle
(`test_a_rows_witness_keeps_its_gpus_geometry_interpreted`), which every covering keeps: what only two rows
show, one site each on mma.sync's and tcgen05's routes, whose interpreted cells are tcgen05's only routine
check (no native tier runs a B200's). One sequence's fp32 forward under the fast forms: programs over rows by
heads, a row past the first (its launches' value tiles the GPU's too, which its narrowed values would not
reach). A decay a key dimension's packed forward: a packed row continuing its entering memory (`draw`'s
second row, its first document from token 9). Each site's own draws on the route are narrowed, its
arithmetic's every draw at the cost of the narrowed grid."""


ROWS_SEEDS = 8
"""The draws a rows witness takes at its GPU geometry (`ROWS_WITNESSES`): its programs' rows and heads a
layout a wrong offset breaks on any draw, judged in check 1's two looks; the route's arithmetic its site's
own every draw, narrowed. At its site's 64 draws a rows witness was most of the fp32 forward's CPU."""


_AT_GPU_GEOMETRY: contextvars.ContextVar[bool] = contextvars.ContextVar("at_gpu_geometry", default=False)
"""Whether a rows witness runs (`test_a_rows_witness_keeps_its_gpus_geometry_interpreted`): its site, on its
route, keeps the GPU's geometry (`narrowed`)."""


def narrowed(case: str, dtype=None, passed: str | None = None) -> bool:
    """Whether the draws of `case` in `dtype` at its pass `passed` ('forward', or the gradient's remat rung)
    are shortened and narrowed here: off a GPU of a family a bundle claims, and on a route the CPU checks
    (`on_route`, Mosaic GPU's interpreter running the route's bundle, `mainloop.issued`) but at a rows
    witness while it runs (`ROWS_WITNESSES`, `_AT_GPU_GEOMETRY`: its route, case, dtype and pass), which keeps
    its GPU geometry there. A narrowed site's launches run at the configs its GPU geometry's do, their grids
    alone smaller, on every route; a routed draw at the GPU's geometry interprets its larger grid's every
    program."""
    if mainloop.family_of() is None:
        return True
    site = {'route': generation.device_generation(), 'case': case,
            'dtype': None if dtype is None else dtype_label(dtype), 'pass': passed}
    return mainloop.issued()[1] and not (_AT_GPU_GEOMETRY.get() and site in ROWS_WITNESSES)


def dtype_label(dtype) -> str:
    """`dtype`'s name among `DTYPES`."""
    return {jnp.dtype(value): name for name, value in DTYPES.items()}[jnp.dtype(dtype)]


def covering(routes: tuple) -> dict[tuple, frozenset]:
    """Each interpreted site's routes, `(case, dtype, pass)` (a pass 'forward', or the gradient's remat
    rung) to those of `routes` it runs on: a covering set over route, case, dtype and pass chosen pairwise
    (testing.md: every pair of settings meets once; `kernel_matrix.pairwise`), `SEEDED_SITES` and
    `ROWS_WITNESSES` first, so each case's launches run on every route's bundle in some arithmetic and pass.
    An fp32 call's gradient runs on every route: it trains on the interpreter's route alone and is checked
    refused on the others (its native fast backward refused), which no pair may count as
    covered. The whole cross repeated pairs its covering holds once. Each site is priced by the seeds it
    draws (`recorded_seeds`), so the pairs a route must meet are
    met where they cost least: priced alike, the covering put tcgen05's route, whose interpreted gradient
    interprets each draw more slowly than the interpreter's own route, on two 256-seed
    gradients whose pairs a 128-seed gradient and the forward sites hold."""
    sites = sorted([(case, dtype, 'forward') for case, dtype in FORWARD_SITES]
                   + [site for site in INTERPRETED_GRADIENT if site[1] != 'fp32'])
    served = [{'route': route, 'case': case, 'dtype': dtype, 'pass': passed}
              for case, dtype, passed in sites for route in routes]
    seeded = [site for site in (*SEEDED_SITES, *ROWS_WITNESSES) if site['route'] in routes]
    covered = {site: frozenset(routes) for site in INTERPRETED_GRADIENT if site[1] == 'fp32'}
    # The recording's seeds read once: the covering prices every combination each choice.
    seeds = declared_seeds(RECORDED)
    for cell in kernel_matrix.pairwise(served, seeded, cost=lambda site: recorded_seeds(site, seeds)):
        key = (cell['case'], cell['dtype'], cell['pass'])
        covered[key] = covered.get(key, frozenset()) | {cell['route']}
    return covered


def recorded_site(case: str, dtype, passed: str) -> str:
    """Case `case`'s site of recorded fla-core in `dtype` at the geometry its draws at pass `passed` take here
    (`narrowed`, `fla_sites`)."""
    return f"mosaic/{case}/{dtype_label(dtype)}/{'cpu' if narrowed(case, dtype, passed) else 'gpu'}"


def recorded_seeds(site: dict, seeds: dict[str, int]) -> int:
    """The seeds a served site draws (`covering`'s price of it): its case's recorded fla-core seeds in its
    dtype (`recorded_site`) of the recording's `seeds` (`declared_seeds`), which its forward and its gradient
    each hold Dew to."""
    return seeds[recorded_site(site['case'], DTYPES[site['dtype']], site['pass'])]


COVERED = covering(ROUTES)
"""The interpreted sites' routes on this backend's routes (`covering`)."""


def interpreted(grid: list[tuple], chosen: set[tuple]) -> list:
    """`grid`'s parameters the CPU interprets, those in `chosen`, each id its values joined by '-'; the rest
    are the GPU flow's alone (`native`, tests/test_gpu_recurrence.py); a test's dtype taken by its id."""
    return [pytest.param(*(DTYPES.get(value, value) for value in values), id='-'.join(values))
            for values in grid if values in chosen]


def native(grid: list[tuple], chosen: set[tuple]) -> list[tuple[str, tuple]]:
    """`grid`'s parameters the GPU flow checks alone, those not in `chosen` (`interpreted`): each its id, its
    values joined by '-', and its values, a dtype taken by its id."""
    return [('-'.join(values), tuple(DTYPES.get(value, value) for value in values))
            for values in grid if values not in chosen]


INTERPRETED_HEADS = {'one sequence': {'key_heads': 1, 'value_heads': 2, 'value_width': 64},
                     'packed documents': {'value_heads': 2}}
"""Where a case is narrowed (`narrowed`), its heads and values narrowed to what each still checks (one
sequence two key blocks and a key head's group of value heads, packed documents their starts on and off the
chunks' grid), whole past the suite's bound a test (row 1850); one value head, or two chunks, left the
packed log decay unresolved within 40 seeds."""


def case_hooks(case: str) -> recurrence.Hooks:
    """Case `case`'s rule: the gated delta rule with a decay a head or a key dimension (Kimi delta
    attention's), its queries scaled by `Dk^-1/2`, its write gates and unit queries declared as `draw`'s."""
    per_key = SHAPES[case].get('per_key')
    return recurrence.Hooks(decay='vector' if per_key else 'scalar', scale=SHAPES[case]['key_width'] ** -0.5,
                            write_bound=1.0, unit_queries=True)


def geometry(case: str, dtype=None, passed: str | None = None) -> dict:
    """Case `case`'s operands as `SHAPES` gives them, shortened and narrowed where its site, in `dtype` at
    pass `passed`, is `narrowed` (`geometry_on`)."""
    return geometry_on(case, interpreted=narrowed(case, dtype, passed))


def geometry_on(case: str, interpreted: bool) -> dict:
    """Case `case`'s operands as `SHAPES` gives them, shortened and narrowed where `interpreted`
    (`INTERPRETED_LENGTH`, `INTERPRETED_HEADS`)."""
    shape = SHAPES[case]
    if not interpreted:
        return shape
    return {**shape, 'rows': 1, 'length': min(shape['length'], INTERPRETED_LENGTH),
            **INTERPRETED_HEADS.get(case, {})}


PACKED_DOCUMENTS = 5
"""The most documents a row of a packed draw holds (`draw`'s starts: its first row's five), the bound a
packed call takes as a layer passes its batch's (`max_segments`): the template lays its launches for that
many sequences a row, where unbounded it lays a row's every token (row 1850)."""


def draw(dtype, seed: int, *, rows: int, length: int, key_heads: int, value_heads: int, key_width: int,
         value_width: int, packed: bool = False, per_key: bool = False) -> tuple[Chunk]:
    """A draw's operands from `seed`, its keys' and values' dimensions each permuted by an order the seed
    draws (an exact symmetry of every head's recurrence): unit queries and keys, normal values, a log decay a
    head in (-inf, 0) or a key dimension's in (`FLOOR`, 0) (Kimi delta attention's bounded gate), a write
    gate in (0, 1), a memory entering; the queries, keys, values and write gate in `dtype` (`hosted`)."""
    rng = np.random.default_rng(seed)
    key_order, value_order = rng.permutation(key_width), rng.permutation(value_width)
    normal = np.random.default_rng([seed, 1]).standard_normal
    query = unit(normal((rows, length, key_heads, key_width)))[..., key_order]
    key = unit(normal((rows, length, key_heads, key_width)))[..., key_order]
    value = normal((rows, length, value_heads, value_width))[..., value_order]
    decays = normal((rows, length, value_heads) + ((key_width,) if per_key else ()))
    log_decay = (FLOOR * sigmoid(decays - 1.0))[..., key_order] if per_key else -softplus(decays - 1.0)
    beta = sigmoid(normal((rows, length, value_heads)))
    state = (0.3 * normal((rows, value_heads, key_width, value_width)))[:, :, key_order][..., value_order]
    starts = None
    if packed:
        starts = np.zeros((rows, length), bool)
        starts[0, [0, 23, 40, 128, length - 10]] = True
        if rows > 1:
            starts[1, [9, 64]] = True
        starts = jnp.asarray(starts)
    return (Chunk(hosted(query, dtype), hosted(key, dtype), hosted(value, dtype), log_decay=hosted(log_decay),
                  beta=hosted(beta, dtype), state=hosted(state), starts=starts),)


def template_call(given: Chunk, hooks: recurrence.Hooks):
    """The template's call over `given`'s operands under `hooks`, as the chunked op hands them over
    (`recurrence_chunk.chunk`): no decay a zero log decay a head, no write gate ones, the rule's form its
    hooks', its numbers the run's fast forms' where they are its forms (`rounded`, as its route resolves
    it: a rated scan's mamba_ssm's, `recurrence_chunk.fast_rounding`, else the delta rule's or fla's simple
    GLA's, `recurrence_chunk.chunk_rounding`, the latter values gated)."""
    heads = given.value.shape[:3]
    # NumPy's: no program on the default device, which a GPU tier's prepare runs none on (row 12005).
    g = np.zeros(heads, np.float32) if given.log_decay is None else given.log_decay
    beta = np.ones(heads, given.value.dtype) if given.beta is None else given.beta
    # The l2 norm rounds the queries and keys back to their own dtype before the rule reads them
    # (`recurrence_chunk.chunk`, row 184).
    query, key = given.query, given.key
    dtype = jnp.result_type(query, key, given.value)
    # fla's simple GLA its release's rounding, values gated, as the chunked op binds it (`_on_kernels`).
    values_gated = simple_gla(hooks)
    rounded = (fast_rounding(dtype) if hooks.rated
               else chunk_rounding(hooks.delta, dtype, released=values_gated))
    # Without the delta rule the template takes the skip, its output wide where an epilogue reads it; the
    # delta rule's skip is added after it, to its wide output.
    wide = hooks.output is not None or (hooks.skip and hooks.delta)
    return template.MOSAIC.bind(query, key, given.value, g, beta, given.state, given.starts,
                                delta=hooks.delta, wide=wide, bound=hooks.inverse_bound, rounded=rounded,
                                values_gated=values_gated, skip=None if hooks.delta else given.skip,
                                apart=hooks.apart)


def refuses_its_gradient(fn, *drawn) -> None:
    """`fn`'s gradient, traced over `drawn` where the template's fast backward does not take it (an fp32 call,
    a decay a key dimension's, launches the device does not hold): refused, by the template named to the
    selectors as its route's 'backward' requirement (`recurrence_chunk.MOSAIC_SUPPORTS`, `KernelRefused`), by
    the mainloop called directly (`mosaic_rule`) as not implemented."""
    with pytest.raises((KernelRefused, NotImplementedError)) as refused:
        jax.eval_shape(fn, *drawn)
    if isinstance(refused.value, KernelRefused):
        assert 'backward' in {refusal.code for refusal in refused.value.refusals}


def taken(given: Chunk, hooks: recurrence.Hooks) -> bool:
    """Whether the template takes a call over `given`'s operands under `hooks` on the device its launches run
    for (`Mosaic.eligible`: every launch's shared memory and registers within a block's and a thread's)."""
    return template.MOSAIC.eligible(template_call(given, hooks), template.Mosaic.launched())


REFUSED = (Unfitted, NotImplementedError, KernelRefused)
"""The template's refusals: no config whose launches the device holds, a call its mainloop does not take
(an fp32 call's decay a key dimension at exact products, `mainloop.per_key_refusal`), or a requirement of
its route's the named template fails (`selection.KernelRefused`)."""


def on_the_mainloop(hooks: recurrence.Hooks, case: str, dtype, forms: str = 'fast', passed: str = 'forward'):
    """The chunked op on the mainloop for `case`'s calls in `dtype` under the run's `forms` (`formed`), drawn
    at its site's geometry at pass `passed` (`geometry`):
    through the template's route where it takes them (`chunk_on('mosaic_gpu', ...)`, the template named to
    the selectors, at its derived tiles);
    else, the route refusing them (a launch's registers past a thread's), the mainloop's rule at its narrowest
    value block, one chunk in flight (`mosaic_rule`), whose arithmetic is the same at any tiles. None where
    the mainloop's rule refuses the call too (checked): an fp32 call's decay a key dimension at exact
    products (the accurate forms, `mainloop.per_key_refusal`); and on a GPU where its launches at those
    tiles pass the device's shared memory (an fp32 call's solve on an A100's block), whose arithmetic the
    CPU interprets. Drawn on the host: a GPU tier's prepare runs no program on its device (row 7869)."""
    with jax.default_device(jax.devices("cpu")[0]):
        (operands,) = jax.device_get(draw(dtype, 0, **geometry(case, dtype, passed)))
    if formed(forms, taken)(operands, hooks):
        return formed(forms, functools.partial(chunk_on, 'mosaic_gpu', hooks))
    with pytest.raises(REFUSED):
        jax.eval_shape(formed(forms, functools.partial(chunk_on, 'mosaic_gpu', hooks)), operands)
    family, _ = mainloop.issued()
    if SHAPES[case].get('per_key') and mainloop.per_key_refusal(dtype, rounded=forms == 'fast'):
        # The portable math's arm is test_recurrence_chunk's.
        with pytest.raises(NotImplementedError):
            jax.eval_shape(functools.partial(mosaic_rule, tiles=NARROW),
                           operands.query, operands.key, operands.value, operands.log_decay, operands.beta)
        return None
    narrowest = mainloop.Tiles(family.narrowest_columns(jnp.bfloat16), 1, chunk=64)
    if mainloop.family_of() is not None:
        *given, starts = [None if x is None else jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (
            operands.query, operands.key, operands.value, operands.log_decay, operands.beta, operands.state,
            operands.starts)]
        # Planned at the forms the rule runs (`formed`): an fp32 call's decay a key dimension the mainloop
        # takes under the fast forms alone (`mainloop.per_key_refusal`).
        launches = template.planned(*given, tiles=narrowest, family=family, starts=starts,
                                    rounded=forms == 'fast')
        if max(launch.shared for launch in launches) > targets.shared_budget(template.Mosaic.launched()):
            return None

    def rule(given: Chunk, max_segments: int | None = None):
        return mosaic_rule(given.query, given.key, given.value, given.log_decay, given.beta, given.state,
                           tiles=narrowest, starts=given.starts, max_segments=max_segments, scale=hooks.scale,
                           bound=hooks.inverse_bound, rounded=forms == 'fast',
                           recomputed=recomputed_memory())

    return rule


def drawn_forward(case: str, dtype: str) -> Callable:
    """A drawn forward case's test, each case of `INTERPRETED_FORWARD` one:
    `the_mosaic_forward_is_as_exact_as_its_reference` run by the test it decorates, a check-1 site of its own
    (its `check1_shards` mark): a whole case exceeds a task's budget; on the routes its covering gives it
    (`COVERED`, `routed`)."""
    assert (case, dtype) in FORWARD_SITES, (case, dtype)
    return routed(lambda: the_mosaic_forward_is_as_exact_as_its_reference(case, DTYPES[dtype]),
                  COVERED[case, dtype, 'forward'])


@pytest.mark.check1_shards(seeds=256, per_task=8)
@drawn_forward('one sequence', 'fp32')
def test_the_mosaic_forward_over_one_fp32_sequence_is_as_exact_as_its_reference():
    """`the_mosaic_forward_is_as_exact_as_its_reference` at an fp32 call over one sequence, under either
    forms, narrowed on every route; its programs over rows by heads at the GPU's geometry are its rows
    witnesses' (`ROWS_WITNESSES`). Eight draws a task: an fp32 draw over its three routes (None, sm80, sm100)
    its two arms interpreted each, beside the setup that compiles those six programs."""


@pytest.mark.check1_shards(seeds=256, per_task=6)
@drawn_forward('packed documents', 'bf16')
def test_the_mosaic_forward_over_packed_documents_is_as_exact_as_its_reference():
    """`the_mosaic_forward_is_as_exact_as_its_reference` at a 16-bit call over packed documents: six draws a
    task (sixteen took two of the file's groups past the task deadline, row 6745)."""


@pytest.mark.check1_shards(seeds=128, per_task=32)
@drawn_forward('a decay a key dimension, packed', 'bf16')
def test_the_packed_mosaic_forward_over_a_decay_a_key_dimension_is_as_exact_as_its_reference():
    """`the_mosaic_forward_is_as_exact_as_its_reference` at a 16-bit call of packed documents under a decay a
    key dimension, narrowed on every route; its packed row continuing its entering memory at the GPU's
    geometry on sm80's route its rows witness's (`ROWS_WITNESSES`)."""


@pytest.mark.check1_shards(seeds=128, per_task=8)
@drawn_forward('a decay a key dimension', 'fp32')
def test_the_mosaic_forward_over_an_fp32_decay_a_key_dimension_is_as_exact_as_its_reference():
    """`the_mosaic_forward_is_as_exact_as_its_reference` at an fp32 call under a decay a key dimension:
    refused at exact products (the accurate forms, `mainloop.per_key_refusal`), its arm the portable math's
    (test_recurrence_chunk's); under the fast forms held to recorded fla-core's fp32 at its 128 seeds."""


@pytest.mark.check1_shards(seeds=128, per_task=8)
@drawn_forward('a decay a key dimension, packed', 'fp32')
def test_the_packed_mosaic_forward_over_an_fp32_decay_a_key_dimension_is_as_exact_as_its_reference():
    """`the_mosaic_forward_is_as_exact_as_its_reference` at an fp32 call of packed documents under a decay a
    key dimension, as `test_the_mosaic_forward_over_an_fp32_decay_a_key_dimension_is_as_exact_as_its_
    reference`, recorded fla-core's at its 128 seeds, narrowed on every route; its packed row continuing its
    entering memory at the GPU's geometry on sm100's route its rows witness's (`ROWS_WITNESSES`)."""


def the_mosaic_forward_is_as_exact_as_its_reference(case: str, dtype) -> None:
    """The mainloop's output and final memory on par from float64 with its reference's over the case's draws
    (check 1, truth the recurrence a token at a time in float64): the gated delta rule with a decay a head or
    a key dimension (Kimi delta attention's), its queries scaled by `Dk^-1/2`. An fp32 call's reference
    under the accurate forms is the recurrence a token at a time in fp32, and under the fast forms, as a
    16-bit call's, recorded fla-core in the call's dtype (`fla_sites`), whose numbers it runs: the values
    between launches rounded to bf16 put the final memory 1e-3 from float64, which the fp32 recurrence holds
    to 6e-8. A call the template refuses is checked refused and its arithmetic on the mainloop's rule
    (`on_the_mainloop`)."""
    hooks = case_hooks(case)
    label = f'the mosaic forward, {case} in {jnp.dtype(dtype).name}'
    # The accurate forms' check is a pass of its own (`narrowed`): a rows witness's two rows are its fast
    # check's, the template at its derived tiles; the accurate check's launches (the template's, or where it
    # refuses the call the mainloop's rule at its narrowest tiles) lay the same programs over rows by heads.
    exact = (on_the_mainloop(hooks, case, dtype, forms='accurate', passed='accurate')
             if dtype == jnp.float32 else None)
    if exact is not None and SHAPES[case].get('packed'):
        # Bounded as below: an fp32 call's layout witnesses no slot the 16-bit one's does not.
        exact = functools.partial(exact, max_segments=PACKED_DOCUMENTS)
    if exact is not None:
        truth = jax.jit(functools.partial(token_by_token, hooks))
        # Shaped alike (`ShapedAlike`): `draw`'s shapes are its geometry's, a seed drawing values and
        # permutations alone.
        drawn = ShapedAlike(functools.partial(draw, dtype, **geometry(case, dtype, 'accurate')))
        assert_as_exact(jax.jit(exact), truth, drawn, f'{label} under the accurate forms', seeds=SEEDS,
                        truth_fn=truth)
    the_fast_forward_is_as_exact_as_fla(case, dtype, label)


def the_fast_forward_is_as_exact_as_fla(case: str, dtype, label: str, seeds: int | None = None) -> None:
    """`the_mosaic_forward_is_as_exact_as_its_reference`'s fast forms' check: the template's output and final
    memory (or the mainloop's rule's where it refuses the call, `on_the_mainloop`) on par from float64 with
    recorded fla-core's at the case's site (`recorded_site`), at its declared seeds or `seeds`."""
    hooks = case_hooks(case)
    on = on_the_mainloop(hooks, case, dtype)
    unbounded = SHAPES[case].get('per_key') and dtype != jnp.float32
    if on is not None and SHAPES[case].get('packed') and not unbounded:
        # Bounded as a layer bounds its batch (`PACKED_DOCUMENTS`, as the gradient's cells): unbounded, its
        # launches laid a slot a token, 409 chunk slots with 11 live, each walked by the interpreter one at
        # a time (a CPU profile). The unbounded layout keeps its witnesses: the 16-bit packed
        # forward under a decay a key dimension here (the delta rule's), and test_recurrence_chunk's
        # eight-draw packed template sites (no delta rule's); a layout's slots are no dtype's.
        on = functools.partial(on, max_segments=PACKED_DOCUMENTS)
    if on is not None:
        the_template_is_as_exact_as_fla(on, recorded_site(case, dtype, 'forward'), ('out', 'final'), label,
                                        seeds=seeds)


@pytest.mark.parametrize('site', [pytest.param(site, id=f"{site['route']}-{site['case']}-{site['dtype']}")
                                  for site in ROWS_WITNESSES])
def test_a_rows_witness_keeps_its_gpus_geometry_interpreted(site):
    """A rows witness (`ROWS_WITNESSES`) on its route's bundle at the GPU's geometry, its fast forward on par
    from float64 with recorded fla-core's there (`the_fast_forward_is_as_exact_as_fla`, `ROWS_SEEDS` draws):
    programs over rows by heads, a row past the first, and a packed row continuing its entering memory, on
    mma.sync's and tcgen05's routes; its site's every draw there narrowed."""
    case, dtype = site['case'], DTYPES[site['dtype']]
    token = _AT_GPU_GEOMETRY.set(True)
    try:
        with on_route(site['route']):
            assert not narrowed(case, dtype, 'forward'), site
            the_fast_forward_is_as_exact_as_fla(case, dtype, f"a rows witness on {site['route']}, {case}",
                                                seeds=ROWS_SEEDS)
    finally:
        _AT_GPU_GEOMETRY.reset(token)


UNSEEN = targets.GpuTarget("sm87", "NVIDIA Jetson AGX Orin", 163 * 1024, multiprocessors=16,
                              clock_hz=1.3e9, memory_bandwidth=204.8e9, host_links={})
"""A GPU the facts table names no row of: Jetson AGX Orin's Ampere (mma.sync's family), 163 KB of shared
memory a block, 16 multiprocessors, its clock and its memory's bandwidth, as its device reports them."""


def test_a_ranged_calls_inverse_states_the_fp32_parts_its_merges_issue():
    """A bf16 Kimi delta attention forward with no bound on its inverse for an H100: its fp32 merges
    (`Call.ranged`) on the intra walk's mma.sync bundle one transposed TF32 part, fla's (`_fast_parts`), its
    walk's pairs its fp32 keys' leading `pairs`: that launch states `pairs` times its walk's model and once
    its solve's, every other its model's or none (rows 4032; 5260, the doubling launch gone into the walk)."""
    from dew.nn.kernels import lowered
    shaped, width = jax.ShapeDtypeStruct, 64
    operands = [shaped((1, 256, 2, width), jnp.bfloat16)] * 2 + [shaped((1, 256, 4, width), jnp.bfloat16),
                                                                shaped((1, 256, 4, width), jnp.float32),
                                                                shaped((1, 256, 4), jnp.bfloat16)]
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        program = jax.jit(functools.partial(mosaic_rule, tiles=NARROW)).trace(*operands).lower(
            lowering_platforms=("cuda",))
    ratios = {call.name.split("__")[0]: (call.flops or 0.0) / call.model_flops
              for call in lowered.kernel_calls(program) if call.kind == "mosaic_gpu" and call.model_flops}
    pairs = len(product.terms(mainloop.FAST_PARTS, mainloop.FAST_PARTS))
    # The walk's model of one output's pairs, then of both's and the solve's (`intra._sub_chunk_flops`).
    one, both = (intra._sub_chunk_flops(types.SimpleNamespace(chunk=NARROW.chunk, width=width), width, n)
                 for n in (1, 2))
    assert ratios.pop("recurrence_alone_intra") == (pairs * 2 * one + both - 2 * one) / both
    assert set(ratios.values()) <= {0.0, 1.0}, ratios


TOKEN_LED = ("states", "output", "solved", "weighted", "query_key", "keys_back", "reverse", "local_back",
             "scores_back", "prefix", "intra", "key_scores_back", "key_memory_back", "key_values_back",
             "key_pairs_back")
"""The template's launches whose leading outputs a call's tokens lead (`token_outputs.TokenLaid`), by their
names past `recurrence_`: a step's remat keeper reads their rows through them (`dew.training.keeping`)."""


def _a_training_call(per_key: bool):
    """A bf16 gated delta rule's forward and gradient on an H100's template (`mosaic_rule`, the fast
    backward), two rows of 256 tokens over four value heads of two key heads, 128 wide, its decay a head's or
    (`per_key`) a key dimension's; each operand named the step's microbatch rows (`keeping.MICROBATCH_ROWS`),
    as a step's batch is: its traced program and its tokens."""
    from jax import ad_checkpoint

    from dew.training.keeping import MICROBATCH_ROWS

    rows, length, key_heads, value_heads, width = 2, 256, 2, 4, 128
    decays = (rows, length, value_heads, width) if per_key else (rows, length, value_heads)
    operands = [jax.ShapeDtypeStruct((rows, length, key_heads, width), jnp.bfloat16)] * 2 + [
        jax.ShapeDtypeStruct((rows, length, value_heads, width), jnp.bfloat16),
        jax.ShapeDtypeStruct(decays, jnp.float32),
        jax.ShapeDtypeStruct((rows, length, value_heads), jnp.bfloat16)]

    def trained(*given):
        batch = [ad_checkpoint.checkpoint_name(each, MICROBATCH_ROWS) for each in given]
        out, pull = jax.vjp(lambda *taken: mosaic_rule(*taken, tiles=NARROW, bound=1.0)[0], *batch)
        return out, pull(out)

    with generation.assumed("sm90"):
        return jax.make_jaxpr(trained)(*operands).jaxpr, rows * length


@pytest.mark.parametrize("per_key", [False, True], ids=["decay a head", "decay a key dimension"])
def test_a_training_calls_launches_state_their_outputs_rows_as_their_tokens(per_key):
    """A bf16 gated delta rule's forward and gradient on an H100's template (traced, compile only), its decay
    a head's or a key dimension's: every launch of `TOKEN_LED` it makes states its first output's leading
    dimension as its token operand's leading axis (`outputs.OUTPUT_DIMS`, `token_outputs.TokenLaid`,
    `launch_kernel`'s `rows`), that operand one its call's tokens lay (`[rows * length, ...]`), and so a
    step's remat keeper offers the residual the rule names, its memory (`keeping.named_saves`,
    `Residual.DELTA_MEMORY`): its
    rows followed through every launch that makes it (row 15861: they stated none, the name never offered;
    the per-key decay's prefix, whose limbs the memory holds, stated none until its review)."""
    import json

    from jax._src.pallas.mpmd import mpmd_map_p
    from reference_error import equations

    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS
    from dew.nn.residuals import Residual
    from dew.training.keeping import named_saves

    traced, tokens = _a_training_call(per_key)
    reached, unstated = set(), []
    for eqn in equations(traced):
        name = str(eqn.params.get("name", "")) if eqn.primitive is mpmd_map_p else ""
        launch = next((led for led in TOKEN_LED if name.startswith(f"recurrence_{led}")), None)
        if launch is None:
            continue
        reached.add(launch)
        declared = json.loads((eqn.ctx.xla_metadata or {}).get(OUTPUT_DIMS, "[]"))
        leading = declared[0][0] if declared and declared[0] else None
        if not (leading and leading[0][1] == 0 and eqn.invars[leading[0][0]].aval.shape[0] % tokens == 0):
            unstated.append((name, declared))
    # Each route's own launches: a decay a key dimension's its prefix, its sub-chunks' pairs and system
    # (`intra`) and its keyed backward (`key_backward`), a head's its solve and query-key backward.
    expected = ({"prefix", "intra", "states", "output", "key_memory_back"} if per_key else
                {"states", "output", "solved", "query_key", "reverse"})
    assert expected <= reached, reached
    assert not unstated, unstated
    assert Residual.DELTA_MEMORY in named_saves(traced, 0.5), named_saves(traced, 0.5)


def test_a_training_call_under_a_decay_a_key_dimension_forms_its_scores_and_gated_keys_once():
    """A bf16 gated delta rule's forward and gradient under a decay a key dimension on an H100's template
    (traced, compile only, `_a_training_call`): its intra walks (`own_pairs.intra_own`, `intra._intra`)
    launch in its forward alone and its keys gated to their chunks' ends in its weighting launch alone, its
    backward reading the scores and the keys the forward kept (`chunk_forward.kept_forward`), as fla_kda's
    reads its `Aqk`; formed again, the scores' walks (their `_scores` launches) and the keys' launch
    (`recurrence_decayed_keys`) took 218 and 34 us of a Kimi Linear layer's 2215 us training step on a
    B200."""
    from jax._src.pallas.mpmd import mpmd_map_p
    from reference_error import equations

    traced, _ = _a_training_call(per_key=True)
    launches = [str(eqn.params.get("name", "")).split("__")[0] for eqn in equations(traced)
                if eqn.primitive is mpmd_map_p]
    walks = [name for name in launches if name.startswith("recurrence_intra")]
    assert walks and not [name for name in walks if name.endswith("_scores")], walks
    assert "recurrence_decayed_keys" not in launches, launches


@pytest.mark.parametrize("per_key", [False, True], ids=["decay a head", "decay a key dimension"])
def test_a_training_calls_launches_state_every_outputs_dimensions(per_key):
    """A bf16 gated delta rule's forward and gradient on an H100's template (traced, compile only), its decay
    a head's or a key dimension's: every output of every launch it makes states each of its dimensions
    (`outputs.OUTPUT_DIMS`, no output and no dimension null), a value a token a head (`[HV, R]`), a key
    block's (`[blocks, HV, R]`) and the memories a sequence's (`[B HV Dk, Dv]`) theirs as the token operand
    leads them (`token_outputs.TokenLaid`), so the live buffers' provenance of a step that trains it reads
    none of them, nor any value made of one after, unknown (`live_buffers._custom` reads a null one so)."""
    import json

    from jax._src.pallas.mpmd import mpmd_map_p
    from reference_error import equations

    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS

    traced, _ = _a_training_call(per_key)
    launches, unstated = 0, []
    for eqn in equations(traced):
        name = str(eqn.params.get("name", "")) if eqn.primitive is mpmd_map_p else ""
        if not name.startswith("recurrence_"):
            continue
        launches += 1
        declared = json.loads((eqn.ctx.xla_metadata or {}).get(OUTPUT_DIMS, "null"))
        if declared is None or any(output is None or None in output for output in declared):
            unstated.append((name, declared))
    assert launches, "the call makes no launch of the template"
    assert not unstated, unstated


def test_each_launch_lowers_once_however_many_layers_call_it():
    """Two layers' bf16 gated delta rules of one shape, their forward and gradient, lowered for the GPU the
    test runs on, or off one an H100: each of the template's distinct launches is one Mosaic GPU call in the
    lowered program, which both layers call (`mainloop.lowered_once`), as many as one layer's. Each call
    site traced, lowered and serialized its own kernel: a Qwen3.5-4B step's first update waited 30 minutes
    on its layers' identical kernels (row 2102)."""
    from dew.nn.kernels import lowered

    rows, length, key_heads, value_heads, width = 1, 256, 2, 4, 128
    operands = [jax.ShapeDtypeStruct((rows, length, key_heads, width), jnp.bfloat16)] * 2 + [
        jax.ShapeDtypeStruct((rows, length, value_heads, width), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, length, value_heads), jnp.float32),
        jax.ShapeDtypeStruct((rows, length, value_heads), jnp.bfloat16)]

    def layers(count: int):
        def run(query, key, value, g, beta):
            total = jnp.float32(0.0)
            for layer in range(count):
                # Each layer's own queries, as each layer projects its own.
                scaled = query * (layer + 1)
                out = mosaic_rule(scaled, key, value, g, beta, tiles=NARROW, bound=1.0)[0]
                total = total + out.astype(jnp.float32).sum()
            return total

        return jax.grad(run, argnums=(0, 1, 2))

    # The GPU the test runs on where its family takes the call, else an H100 (Mosaic GPU lowers no Hopper
    # copy for an A100's device).
    lowered_for = generation.device_generation() if mainloop.family_of() is not None else "sm90"

    def kernels(count: int) -> int:
        # The program's Mosaic GPU calls, each lowered function's once (`lowered.custom_calls`).
        with generation.assumed(lowered_for):
            program = jax.jit(layers(count)).trace(*operands).lower(lowering_platforms=("cuda",))
        return sum(call.target.startswith("mosaic_gpu") for call in lowered.custom_calls(program))

    one = kernels(1)
    assert one > 0 and kernels(2) == one


NEAR_TWO_HOOKS = recurrence.Hooks(decay='scalar', scale=64 ** -0.5, write_bound=2.0)
"""The gated delta rule under write gates near two (twice a sigmoid's) on keys 64 wide, no decay."""


def near_two(seed: int) -> Chunk:
    """Unit keys within 1e-3 of one direction over 64 tokens under write gates near two, as queries too, bf16;
    no decay, no memory entering."""
    tokens, width = 64, 64
    normal = np.random.default_rng([seed, 53]).standard_normal
    base = normal((1, 1, 1, width))
    key = hosted(unit(base + 1e-3 * normal((1, tokens, 1, width))), jnp.bfloat16)
    value = hosted(normal((1, tokens, 1, width)), jnp.bfloat16)
    beta = hosted(2.0 * sigmoid(6.0 + normal((1, tokens, 1))), jnp.bfloat16)
    return Chunk(key, key, value, log_decay=jnp.zeros((1, tokens, 1), jnp.float32), beta=beta,
                 state=jnp.zeros((1, 1, width, width), jnp.float32))


TAKEN = HOOKS + FORMED
"""The chunked op's hook combinations, each run where the mainloop takes it and checked refused where not.
Their draws are fp32, whose delta-rule and per-key calls the template refuses (an fp32 solve's registers, a
per-key decay's factoring): the cases that run check 1 are the fp32 calls without the delta rule, a decay a
head or none, natively (the other forms, the delta rule without a decay, the gated linear attentions, the
rated scan in bf16 and the formed hooks, hold no float64 evidence on the template; their reference arm in
a 16-bit call is open)."""


def every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token(hooks, packed):
    """The chunked op on the mainloop, each hook combination it takes, its output and final memory on par with
    the recurrence a token at a time's from float64 over the site's declared draws (check 1), as
    test_recurrence_chunk holds the portable math; a call the template refuses (a launch's registers past a
    thread's) is checked refused, its arithmetic the forward check's (`on_the_mainloop`). The draws are fp32:
    a form whose bar is the portable math (no delta rule, no rated decay) runs under the run's own forms, its
    products in three bf16 parts under the fast forms too (`recurrence_chunk.chunk_rounding`; in two, row
    184's write gate cell was far off the portable math on every leaf); a form with a port (the delta
    rule's fla, the rated scan's mamba_ssm) under the accurate forms, its fast forms' two parts
    (`mainloop.FAST_PARTS`) held to the recorded port instead
    (`the_mosaic_forward_is_as_exact_as_its_reference`), which they put far off the fp32 recurrence; and
    fla's simple GLA, lightning attention's, whose fast forms take fla's rounding
    (`test_lightning_attentions_fast_forms_are_as_exact_as_flas_rounding_interpreted`)."""
    upstream = (hooks.delta or hooks.rated or recurrence_chunk.simple_gla(hooks)
                or recurrence_chunk.rwkv6(hooks))
    forms = 'accurate' if upstream else generation.numerics().forms
    (sample,) = hooked_draw(hooks, packed, 0)
    if not formed(forms, taken)(sample, hooks):
        with pytest.raises(REFUSED):
            formed(forms, jax.eval_shape)(functools.partial(chunk_on, 'mosaic_gpu', hooks), sample)
        return
    # Packed documents bounded as a layer bounds its batch (`max_segments`, the draw's most a row): unbounded,
    # the template laid a slot a token, each dead one walked by the interpreter (a CPU profile). The
    # unbounded layout's witnesses are test_recurrence_chunk's eight-draw packed template sites.
    bound = {'max_segments': MOST_DOCUMENTS} if packed else {}
    dew = jax.jit(formed(forms, functools.partial(chunk_on, 'mosaic_gpu', hooks, **bound)))
    reference = jax.jit(functools.partial(token_by_token, hooks))
    assert_as_exact(dew, reference, functools.partial(hooked_draw, hooks, packed),
                    f'the mosaic forward, {hooks} packed={packed} under the {forms} forms',
                    seeds=HOOK_SEEDS[hooks, packed])


GROUPED = recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='apart', ranks=2)
"""A readout apart from its token's two ranks' writes (Mamba-3 MIMO's, `recurrence.Hooks.ranks`)."""


TURNED = recurrence.Hooks(decay='scalar', delta=False, write_gate=True, skip=True, reads='apart', ranks=2,
                          turns=KEY_WIDTH // 2 - 2)
"""Mamba-3 MIMO's form: a decay a head's, a write gate, the skip, a readout apart from its token's two ranks'
writes, and the state's first key pairs turned each token (`Hooks.turns`), two pairs unturned."""


@pytest.mark.parametrize('packed', [
    pytest.param(False, id='one_sequence', marks=pytest.mark.check1_shards(seeds=32, per_task=16)),
    pytest.param(True, id='packed', marks=pytest.mark.check1_shards(seeds=32, per_task=8))])
def test_a_turned_call_on_the_template_is_on_par_with_the_portable_math_interpreted(packed):
    """A state that turns its key pairs (`TURNED`) through the chunked op on the template, its queries and
    keys turned into their documents' frames and its turns' gradient in the crossing form
    (`templates.recurrence.turned`), against the portable math's: output, final memory and every operand's
    gradient from float64 over one sequence or packed documents each beginning a token's ranks (check 1, row
    7419), its queries, keys, values and write gate in bf16 under the run's fast forms, as the template's fast
    backward trains it (`mainloop_backward.fast_backward_form`). Both arms take the turns' gradient from one
    crossing form (`turned.turn_gradient`), which the recurrence a token at a time holds
    (test_recurrence_chunk's turned states), not this pair (row 7971); packed, four tasks (row 6745); one
    sequence, two (row 11979). The template's packed call bounded as a layer bounds its batch
    (`max_segments`, its rows' most documents): unbounded it laid a slot a token, each dead one walked by the
    interpreter; the unbounded layout keeps its witnesses, test_recurrence_chunk's write over packed
    documents and test_recurrence_mosaic_gradient's fp32 delta rule's (a layout's slots are no form's)."""
    documents = ((0, 24, 40), (10, 48))
    most = max(len(firsts) + (firsts[0] != 0) for firsts in documents)

    def on(route, operands, starts=None):
        bound = {'max_segments': most} if route == 'mosaic_gpu' and starts is not None else {}
        return chunk_on(route, TURNED, dataclasses.replace(operands, starts=starts), **bound)

    def drawn(seed):
        (operands,) = hooked_draw(TURNED, packed=False, seed=seed)
        operands = dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                                    for name in ('query', 'key', 'value', 'beta')})
        return operands, cotangents(operands, seed)

    assert_packed_on_par(formed('fast', functools.partial(on, 'mosaic_gpu')), functools.partial(on, 'xla'),
                         drawn, f'{TURNED} on the template', packed=packed, documents=documents,
                         length=LENGTH, seeds=32)


HOOK_CELLS = [*((hooks, False) for hooks in TAKEN), *((hooks, True) for hooks in HOOKS if not hooks.skip)]
"""Each hook combination over one sequence; each decay's and write's over packed documents, whose starts
reset a walk alike whatever its skip, gates or norm (the rated scan's packed, a site of its own)."""


@pytest.mark.parametrize(('hooks', 'packed'), HOOK_CELLS)
def test_every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_interpreted(hooks, packed):
    """`every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token` interpreted off a
    GPU, check 1 from float64 at each cell's declared seeds: the arithmetic the GPU flow alone judged, which
    the CPU suite took no accuracy check of (its fast forms far off the recurrence reached main, row 3962)."""
    every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token(hooks, packed)


KEPT_SHAPES = (((1, 256, 2, 128), jnp.bfloat16), ((1, 256, 2, 128), jnp.bfloat16),
               ((1, 256, 4, 128), jnp.bfloat16), ((1, 256, 4), jnp.float32), ((1, 256, 4), jnp.bfloat16))
"""A bf16 gated delta rule's operands, a row of 256 tokens over four value heads of two key heads, 128 wide,
its decay a head's: `Tiles.kept_states`' witnesses'."""


def _kept_operands(seed: int) -> tuple:
    """`KEPT_SHAPES`' operands: queries, keys and values of a quarter's scale, a decay's log at most zero and
    write gates in (0, 1)."""
    keys = jax.random.split(jax.random.key(seed), 5)
    query, key, value = (jax.random.normal(k, shape, jnp.float32).astype(dtype) * 0.25
                         for k, (shape, dtype) in zip(keys[:3], KEPT_SHAPES, strict=False))
    g = -jax.nn.softplus(jax.random.normal(keys[3], KEPT_SHAPES[3][0], jnp.float32))
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], KEPT_SHAPES[4][0], jnp.float32)).astype(jnp.bfloat16)
    return query, key, value, g, beta


@pytest.mark.parametrize('form', ['gated delta training', 'ssd forward'])
def test_a_states_walk_keeping_its_memory_in_tensor_memory_is_the_walk_carrying_it(form):
    """A call on a B200's chunks interpreted (Mosaic GPU's interpreter models tensor memory and tcgen05's
    products), its states walk keeping the memory in tensor memory (`Tiles.kept_states`: the decay rescaling
    it in place, `corrections.rescaled`, and the write's products added onto it) against the same tiles
    carrying it in registers, alike bit for bit (a chunk's write one block's product onto the decayed memory,
    one fp32 add either way): the gated delta rule's training step, its output, final memory and every
    operand's gradient, its write's gated values staged once for both key slices; and a 16-bit SSD's forward
    alone, its write's keys gated on their side (`algebra.keys_gated_writes`)."""
    if form == 'ssd forward':
        keys = jax.random.split(jax.random.key(1), 5)
        operands = (*(jax.random.normal(k, shape, jnp.float32).astype(jnp.bfloat16) * 0.25
                      for k, shape in zip(keys[:3], ((1, 256, 1, 128), (1, 256, 1, 128), (1, 256, 8, 64)),
                                          strict=True)),
                    -jax.nn.softplus(jax.random.normal(keys[3], (1, 256, 8), jnp.float32)),
                    jax.nn.softplus(jax.random.normal(keys[4], (1, 256, 8), jnp.float32)))

        def stepped(tiles):
            return jax.jit(functools.partial(mosaic_rule, rounded=True, delta=False, scale=1.0, tiles=tiles))
    else:
        operands = _kept_operands(0)

        def stepped(tiles):
            def run(*given):
                out, final = mosaic_rule(*given, tiles=tiles, bound=1.0)
                return out.astype(jnp.float32).sum() + final.sum(), (out, final)

            return jax.jit(jax.grad(run, argnums=(0, 1, 2, 3, 4), has_aux=True))

    with generation.assumed('sm100', interpreted=True):
        kept, carried = (stepped(mainloop.Tiles(32, 1, chunk=64, kept_states=keeps))(*operands)
                         for keeps in (True, False))
    for found, expected in zip(jax.tree.leaves(kept), jax.tree.leaves(carried), strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param('sm100', marks=lowers('sm100')),
                                    pytest.param('sm103', marks=lowers('sm103'))])
def test_a_states_walk_keeping_its_memory_in_tensor_memory_lowers_on_a_blackwell(target):
    """The gated delta rule's training step at tiles whose states walk keeps the memory in tensor memory
    (`Tiles.kept_states`) compiled ahead for a B200 and a B300 (`kernel_compile.compile_mosaic_kernels`,
    compile-only): every launch lowers within its shared memory and registers, spilling none."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures, spills

    operands = tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in KEPT_SHAPES)
    tiles = mainloop.Tiles(32, 1, chunk=64, kept_states=True)

    def step(*given):
        return mosaic_rule(*given, tiles=tiles, bound=1.0)[0].astype(jnp.float32).sum()

    found = compile_mosaic_kernels(
        [KernelCase('kept', lambda: (jax.grad(step, argnums=(0, 1, 2, 3, 4)), operands))], target)
    assert not failures(found), failures(found)
    assert not spills(found), spills(found)


@COMPILES_ON_CPU
def test_mamba3s_forward_on_a_consumer_blackwell_certifies_on_the_template():
    """Mamba-3 SISO's forward (the benchmark's `mamba3-siso`: 64 heads of 64, a state of 128) on a
    compile-only RTX PRO 6000 (sm120, mma.sync on consumer-fed rings): its output launch states its scores
    as mma.sync's products hold them (`output._output_held`, no lag tile), so the derivation takes a config,
    which certifies unspilled. Stated at 268 registers at every output block, past a thread's 255, the call
    went to XLA where ptxas held its output launch at 218."""
    from tool_support import load

    from dew.nn.kernels.generation import compile_only_gpus

    bench = load("benchmark_recurrence")
    arms, _, inputs, _ = bench.jax_parts(bench.SHAPES['mamba3-siso'], host=True)
    structs = tuple(jax.tree.map(lambda a: jax.ShapeDtypeStruct(np.shape(a), a.dtype), inputs))
    before = {id(each) for each in report.certifications()}
    with (refusals.scope(), generation.assumed('sm120'), generation.routes() as routes,
          refusals.certifying(compile_only_gpus('sm120')[0])):
        jax.jit(arms["template"]).trace(*structs).lower(lowering_platforms=('cuda',))
    assert {route.kernel for route in routes} == {'mosaic_gpu'}, routes
    binaries = [binary for each in report.certifications() if id(each) not in before
                for _, binary in each.kernels.values()]
    assert binaries and not any(binary.refused for binary in binaries), binaries


@COMPILES_ON_CPU
@pytest.mark.parametrize('target', [pytest.param('sm100', marks=lowers('sm100')),
                                    pytest.param('sm103', marks=lowers('sm103')),
                                    'sm120'])
def test_a_calls_persistent_launches_claiming_their_tiles_lower_on_a_blackwell(target):
    """The gated delta rule's training step at tiles whose persistent launches claim their tiles as they run
    (`Tiles.claims`: `RingFamily.persist`'s `claimed`, the cluster launch control's, a program a tile)
    compiled ahead for a B200 and a B300 (`kernel_compile.compile_mosaic_kernels`, compile-only): every launch
    lowers within its shared memory and registers, spilling none, a claiming producer at its floor
    (`persistent.CLAIMING_REGISTERS`). On a consumer Blackwell, whose fed rings load on no producer of their
    own to claim tiles, the pin is refused (`Call.claimed`), not left waiting on claims none publishes."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, failures, spills

    shaped = jax.ShapeDtypeStruct
    operands = (shaped((1, 256, 2, 128), jnp.bfloat16), shaped((1, 256, 2, 128), jnp.bfloat16),
                shaped((1, 256, 4, 128), jnp.bfloat16), shaped((1, 256, 4), jnp.float32),
                shaped((1, 256, 4), jnp.bfloat16))
    tiles = mainloop.Tiles(32, 1, chunk=64, claims=True)

    def step(*given):
        return mosaic_rule(*given, tiles=tiles, bound=1.0)[0].astype(jnp.float32).sum()

    trained = jax.grad(step, argnums=(0, 1, 2, 3, 4))
    if target == 'sm120':
        with generation.assumed(target), pytest.raises(NotImplementedError):
            jax.eval_shape(trained, *operands)
        return
    found = compile_mosaic_kernels([KernelCase('claiming', lambda: (trained, operands))], target)
    assert not failures(found), failures(found)
    assert not spills(found), spills(found)


@pytest.mark.check1_shards(seeds=128, per_task=16)
def test_a_bf16_gated_delta_nets_training_step_with_its_norm_is_on_par_interpreted():
    """Row 184's gated delta net cell (tests/recurrence_matrix.py: the template, bf16, one sequence)
    interpreted off a GPU, its reference the portable math there (fla's Triton kernels run on a GPU alone):
    its output, final memory and every operand's gradient on par from float64 (check 1). The chunked op's l2
    norm rounds the normalized queries and keys to the call's own dtype; kept fp32, the call reached the
    template as an fp32 one, its final memory past the portable math's distance in two parts and fla's
    on a GH200. Over 128 draws, sixteen a map task: declared the
    fewest, its log decay's and bias's gradients resolved no factor over the 40 it staged to on the NumPy
    draws (row 4815)."""
    import recurrence_matrix

    recurrence_matrix._on_par("recurrence", ('sm90', 'gated delta net', 'mosaic_gpu', 'bfloat16', 'one'),
                              seeds=128)


def _launched(jaxpr) -> tuple[list[str], set[str]]:
    """A program's Mosaic GPU kernels by name (each `mpmd_map`'s call, interpreted or not) and the primitives
    it runs outside them."""
    from jax._src.pallas import mpmd

    names, outside = [], set()
    for equation in jaxpr.eqns:
        if equation.primitive is mpmd.mpmd_map_p:
            names.append(equation.params['meshes'][0].kernel_name)
            continue
        outside.add(equation.primitive.name)
        for body in programs.bodies(equation):
            inner, around = _launched(getattr(body, 'jaxpr', body))
            names, outside = names + inner, outside | around
    return names, outside


def test_a_differentiated_normed_call_launches_its_recurrence_once():
    """The gated delta rule under a gated output norm read back in its bf16 operands' dtype (`FORMED[3]`'s,
    as Qwen3.5's layer reads it) on an H100's template: alone, its forward alone's launches, the norm in its
    output launch (no root outside it); under `jax.value_and_grad`, its training forward's and backward's
    alone, no forward alone's beside them (`Realization.differentiated_meaning`): bound to its meaning with
    the fused launch's value, a value and gradient ran the recurrence twice."""
    hooks = dataclasses.replace(FORMED[3], output=dataclasses.replace(FORMED[3].output, read_in='bfloat16'))
    (operands,) = hooked_draw(hooks, packed=False, seed=0)

    def loss(query, key, value):
        given = dataclasses.replace(operands, query=query, key=key, value=value)
        return chunk_on('mosaic_gpu', hooks, given)[0].astype(jnp.float32).sum()

    def launched(fn):
        with generation.assumed('sm90'):
            return _launched(jax.jit(fn).trace(*(getattr(operands, name).astype(jnp.bfloat16)
                                                 for name in ('query', 'key', 'value'))).jaxpr.jaxpr)

    (alone, around), (trained, _) = launched(loss), launched(jax.value_and_grad(loss, argnums=(0, 1, 2)))
    assert any(name.startswith('recurrence_alone_output') for name in alone), alone
    assert not around & {'rsqrt', 'sqrt'}, sorted(around)
    assert trained and not any(name.startswith('recurrence_alone') for name in trained), trained


@pytest.mark.check1_shards(seeds=64, per_task=16)
def test_the_rated_hook_over_packed_documents_is_as_exact_as_the_recurrence_interpreted():
    """`every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token` at the rated scan
    over packed documents, a site of its own past two minutes interpreted, sixteen draws a task."""
    every_hook_the_mosaic_mainloop_takes_is_as_exact_as_the_recurrence_token_by_token(FORMED[4], packed=True)


RESOURCE_SHAPES = {
    **{name: (shape.key_heads, shape.value_heads, shape.key_width, shape.value_width, shape.kind == 'kda')
       for name, shape in benchmark_recurrence.SHAPES.items()
       if name in ('qwen3.5-27b-gdn', 'kimi-linear-kda', 'nemotron-h-4b-ssd', 'minimax-text-01-lightning')},
    'a write gate': (2, 2, 64, 64, False), 'a 192-wide value head': (16, 16, 128, 192, False)}
"""The scoreboard's geometries the resource gate compiles (`tools/benchmark_recurrence.SHAPES`, read there:
a gated delta net's, Kimi delta attention's, an SSD's and MiniMax-Text-01's lightning layer), an unrounded
write gate, and a gated delta rule's value head 192 wide, whose training launches take whole staged blocks
(a bf16 output gradient's 64-column swizzle; 96 columns cut one): key heads, value heads, key and value
widths, and whether the decay is a key dimension's."""


WHOLE = frozenset({'a write gate'})
"""The gate's forms without the delta rule whose numbers the run's fast forms leave whole
(`recurrence_chunk.chunk_rounding`): a write gate's, its intermediates in fp32's three parts, the accurate
forms' launches every form without the delta rule takes under the accurate numerics."""


RELEASED = frozenset({'minimax-text-01-lightning'})
"""The gate's forms without the delta rule that take their release's numbers where the run's fast forms do
(`recurrence_chunk.chunk_rounding`'s `released`): lightning attention's, fla's simple GLA."""


BOUNDED = {'kimi-linear-kda': KimiDeltaAttention.lower_bound}
"""The gate's forms whose layer bounds their decays a token, as it declares it (`KimiDeltaAttention`)."""


RATED = frozenset({'nemotron-h-4b-ssd'})
"""The gate's rated scans (Mamba2's SSD): no delta rule, its 16-bit call `rounded` (the fast forms), its
launches the keys-gated ones (`mainloop.Call.gated_keys`)."""


def resource_operands(name: str, dtype, rows: int, length: int) -> list[jax.ShapeDtypeStruct]:
    """`(q, k, v, g, beta, h0)` of `RESOURCE_SHAPES[name]`'s geometry over `rows` of `length` tokens, in
    `dtype` (the decay and the initial memory fp32), as `chunk_forward.forward` takes them."""
    key_heads, value_heads, key_width, value_width, per_key = RESOURCE_SHAPES[name]

    def array(*shape, kind=dtype):
        return jax.ShapeDtypeStruct(shape, kind)

    decay = (rows, length, value_heads) + ((key_width,) if per_key else ())
    return [array(rows, length, key_heads, key_width), array(rows, length, key_heads, key_width),
            array(rows, length, value_heads, value_width), array(*decay, kind=jnp.float32),
            array(rows, length, value_heads), array(rows, value_heads, key_width, value_width,
                                                    kind=jnp.float32)]


@COMPILES_ON_CPU
@lowers('sm90')
def test_the_resource_gate_reads_each_launch_of_one_kernel_apart():
    """The 27B gated delta net's forward launched twice in one program on an H100, at the derived forward's
    tiles (`_ran`) and the first variant's at another value block, which each of its kernels reads: a
    kernel's name compiled under both launches (`launch_names.launching`) is gated on each launch's evidence,
    the second's shared memory its own; one read by its name kept one's. The first variant's distinct tiles at
    the derived forward's block, the solve's issuer alone apart (`Tiles.issuers`), named every other kernel
    as the derived forward did."""
    target = 'sm90'
    facts = generation.gpu_target(target)
    family = template.bundle(facts)
    args = resource_operands('qwen3.5-27b-gdn', jnp.bfloat16, 1, 256)
    bound = template.MOSAIC.bind(*args, None, max_segments=None, bound=1.0)
    with generation.assumed(facts):
        derived, *forwards = (_ran(tiles, training=False) for tiles in template.MOSAIC.variants(bound))
        variant = next(tiles for tiles in forwards if tiles.block_v != derived.block_v)

    def call():
        def fn(*operands):
            launched = []
            for tiles in (derived, variant):
                with launch_names.launching(template.MOSAIC, bound, tiles):
                    launched.append(chunk_forward.forward(*operands, tiles=tiles, starts=None,
                                                          max_segments=None, family=family))
            return launched

        return fn, tuple(args)

    (record,) = compile_mosaic_kernels([KernelCase('two launches', call)], target)
    launches: dict[str, list] = {}
    for kernel in record['kernels']:
        assert not kernel['unread'], f"{kernel['kernel']}: {kernel['unread']}"
        launches.setdefault(kernel['kernel'], []).append((kernel['launch'], kernel['shared']))
    assert launches
    assert all(len({launch for launch, _ in found}) == 2 for found in launches.values()), launches
    assert any(len({shared for _, shared in found}) == 2 for found in launches.values()), launches


@lowers('sm90')
def test_two_launches_whose_padded_lengths_meet_name_their_own_kernels():
    """The 27B gated delta net's forward over 4089 tokens and over 4096 in one program on an H100, each at its
    derived forward's tiles (`_ran`) under its own launch (`launch_names.launching`): the mainloop pads both
    lengths to the same chunks, so its launches' statics meet, and each launch's kernels still carry its own
    launch's digest (`tuning.lowered_once` keys a trace on the launch tracing it). They shared one trace and
    the second's kernels were named for the first, a spill of one refused as the other (row 2941)."""
    from dew.nn.kernels.lowered import kernel_calls

    target = 'sm90'
    facts = generation.gpu_target(target)
    family = template.bundle(facts)
    lengths = (4089, 4096)
    operands = {length: resource_operands('qwen3.5-27b-gdn', jnp.bfloat16, 1, length) for length in lengths}
    with generation.assumed(facts):
        launches = {length: (bound := template.MOSAIC.bind(*operands[length], None, max_segments=None,
                                                           bound=1.0),
                             _ran(template.MOSAIC.variants(bound)[0], training=False))
                    for length in lengths}

    def both(*flat):
        outputs, at = [], 0
        for length in lengths:
            bound, tiles = launches[length]
            with launch_names.launching(template.MOSAIC, bound, tiles):
                outputs.append(chunk_forward.forward(*flat[at:at + 6], tiles=tiles, starts=None,
                                                     max_segments=None, family=family))
            at += 6
        return outputs

    with generation.assumed(facts):
        lowered = jax.jit(both).trace(*operands[4089], *operands[4096]).lower(lowering_platforms=('cuda',))
    named: dict[str, set] = {}
    for call in kernel_calls(lowered):
        if call.kind == 'mosaic_gpu':
            named.setdefault(call.name, set()).add(call.launched)
    assert named and None not in set().union(*named.values())
    assert all(len(found) == 2 for found in named.values()), named


@lowers('sm90')
def test_two_launches_apart_only_where_neither_builds_trace_once_each_naming_its_own():
    """Changing a backward-only residency cap leaves the forward kernel's trace reusable. Both
    calls must still carry their own launch digest so a spill refuses the right config."""
    from dew.telemetry.instrumentation import LAUNCH

    target = 'sm90'
    facts = generation.gpu_target(target)
    family = template.bundle(facts)
    operands = resource_operands('qwen3.5-27b-gdn', jnp.bfloat16, 1, 4096)
    with generation.assumed(facts):
        bound = template.MOSAIC.bind(*operands, None, max_segments=None, bound=1.0)
        tiles = _ran(template.MOSAIC.variants(bound)[0], training=False)
    capped = dataclasses.replace(tiles, residents=tiles.residents.held({'recurrence_key_scores_back': 1}))

    def both(*flat):
        outputs = []
        for config in (tiles, capped):
            with launch_names.launching(template.MOSAIC, bound, config):
                outputs.append(chunk_forward.forward(*flat, tiles=config, starts=None, max_segments=None,
                                                     family=family))
        return outputs

    with generation.assumed(facts):
        traced = jax.jit(both).trace(*operands)

    def kernels(jaxpr):
        # Each Mosaic GPU kernel's call (`plgpu.kernel`'s core map), none within a kernel's body.
        for equation in jaxpr.eqns:
            if programs.opaque(equation):
                yield equation
            for body in programs.bodies(equation):
                yield from kernels(body)

    calls: dict[str, list] = {}
    for equation in kernels(traced.jaxpr.jaxpr):
        (mesh,) = equation.params['meshes']
        calls.setdefault(mesh.kernel_name, []).append(
            (equation.params['jaxprs'], (equation.ctx.xla_metadata or {})[LAUNCH]))
    # Each kernel's two calls one body (a trace held, the second launch's taken), each its launch's own.
    assert calls and all(len(each) == 2 for each in calls.values()), calls
    assert all(first is second for (first, _), (second, _) in calls.values()), sorted(calls)
    assert all(one != other for (_, one), (_, other) in calls.values()), calls


@pytest.mark.parametrize('kernel', ['recurrence_alone_output', 'recurrence_states', 'recurrence_reverse'],
                         ids=['forward', 'training forward', 'backward'])
def test_a_compile_refusing_the_joined_tiles_steps_the_derivation_down(kernel):
    """A compile that refused the 27B gated delta net's derived tiles on an H100 (`refusals.refused_at`: a
    kernel spilled), its forward alone's output launch (`mainloop.named`), its training forward's states or
    its backward's: the derivation steps the refused tiles down, which the call takes (`fits`); a refusal of
    the joined tiles once matched none of the rules' candidates, and the call found none (`Unfitted`). The
    forward alone's steps its own (`Tiles.forward`): named as the training forward's, it stepped both. The
    refused product's own tiles step, not their issuers (`Tiles.issuers`): read at the tiles before their
    derivation issued them, the refusal stepped nothing and the derivation dropped every launch's issuer."""
    args = resource_operands('qwen3.5-27b-gdn', jnp.bfloat16, 1, 4096)
    bound = template.MOSAIC.bind(*args, None, bound=1.0)
    with refusals.scope(), generation.assumed('sm90'):
        target = template.Mosaic.launched()
        first = template.MOSAIC.derived(bound, target)
        identity = refusals._identity(template.MOSAIC, bound, generation.gpu_target())
        refusals.refuse([(identity, first, {kernel})])
        stepped = template.MOSAIC.derived(bound, target)
        taken = template.MOSAIC.fits(bound, target)
        legal = stepped is not None and template.MOSAIC.legal(bound, stepped, target)
    # The call takes legal tiles other than the refused ones, the refused product's stepped.
    assert legal and stepped != first and taken == (stepped,)
    training = kernel != 'recurrence_alone_output'
    assert template._unissued(stepped).product(training) != template._unissued(first).product(training)
    if kernel == 'recurrence_alone_output':
        trained = [template.MOSAIC.launches(bound, each, target, backward=True) for each in (first, stepped)]
        assert trained[0] == trained[1], (first, stepped)


def own_walks(op, bound, target) -> mainloop.Tiles:
    """The call's tiles derived with its walks on the device's own bundle (`Mosaic._derived_on`'s candidate
    of `template.bundle`), its other launches issued as `Mosaic._issued` prices them: a ladder stepping a
    walk's producer, which a walk takes on a producer-fed issuer alone (a B200's walks derived on mma.sync
    move none)."""
    return op._issued(bound, op._derived_on(bound, target, mainloop.Issuers(), {}), target)


def refused_ladder(identity: str, bound, tiles: mainloop.Tiles, kernels) -> list[mainloop.Tiles]:
    """`tiles` and each rung of its ladder (`Mosaic.rungs`) refused for `kernels`, as a compile spilling them
    at every rung refuses it (`tuning.KernelOp._climbed`): each rung's refusal recorded before the walk asks
    the next, which steps the kernels its rung's own compile refused. Its rungs, in order."""
    refusals.refuse([(identity, tiles, kernels)])
    rungs = []
    for rung in template.MOSAIC.rungs(bound, tiles):
        refusals.refuse([(identity, rung, kernels)])
        rungs.append(rung)
    return rungs


def _route_loss(options: dict):
    """A loss over the chunked op's route to the template (`recurrence_chunk.template_rule`) under `options`,
    as a training step takes its output and final memory."""
    from dew.nn.kernels import recurrence_chunk

    def loss(*given):
        out, final = recurrence_chunk.template_rule(*given, **options)
        return out.astype(jnp.float32).sum() + final.sum()

    return loss


@pytest.mark.parametrize('target', [pytest.param(name, marks=lowers(name)) for name in ('sm90', 'sm100')])
def test_a_launch_spilling_at_every_rung_refuses_the_tiles_that_plan_it_alike(target):
    """Lightning attention's training call, heads 64 wide, on a compile-only H100 and B200: where a compile
    spills its reverse walk at every rung of its ladder (its producer's and each program fewer,
    `Mosaic.rungs`) from the derived tiles' start (`Mosaic._started`: a B200's at its consumers' statement's
    share), the tiles a ring stage shallower, which the walk does not read (`mainloop.Launch.ring`), are
    refused unasked: their reverse walk plans as it did, so its ladder runs the same (`Mosaic._spilled`), and
    not before each rung from its start was refused. Read at the tiles alone, or before their start, a launch
    that moves registers was never read as spilled, and its tiles at another depth took its ladder again."""
    shape = jax.ShapeDtypeStruct
    # Heads 64 wide: at 128 its reverse walk takes a whole 128-token chunk at one program, no rung below it.
    given = shape((2, 256, 4, 64), jnp.bfloat16)
    operands = (given, given, given, shape((2, 256, 4), jnp.float32), shape((2, 256, 4), jnp.bfloat16))
    with refusals.scope(), generation.assumed(target):
        target = template.Mosaic.launched()
        bound = template.MOSAIC.bind(*operands, None, None, delta=False, rounded=True)
        # A shorter chunk can start with a deeper states ring. Each shallower ring can fit more
        # states programs, changing their producers' caps. The reverse walk has no ring and must
        # retain the same plan and starting cap through all the depths the tuner offers.
        tiles = own_walks(template.MOSAIC, bound, target)
        while tiles.stages != 2:
            step = tiles.stages - 1 if tiles.stages > 2 else 2
            wanted = dataclasses.replace(template._base(tiles), stages=step)
            adjacent, = [other for other in template.MOSAIC.neighbours(bound, tiles)
                         if template._base(other) == wanted]
            assert (adjacent.producers.of('recurrence_reverse') == tiles.producers.of('recurrence_reverse')
                    and template.MOSAIC._plans(bound, adjacent, target)['recurrence_reverse']
                    == template.MOSAIC._plans(bound, tiles, target)['recurrence_reverse'])
            tiles = adjacent
        shallower = dataclasses.replace(template._base(tiles), stages=1)
        assert target.generation != 'sm90' or shallower in template.MOSAIC.neighbours(bound, tiles), tiles
        assert not template.MOSAIC._refused(bound, shallower, target, training=True)
        # A B200's derived reverse walk starts at its consumers' statement's share (`Mosaic._started`).
        assert (tiles.producers.of('recurrence_reverse') is not None) == (target.generation == 'sm100'), tiles
        spilled, identity = {'recurrence_reverse'}, refusals._identity(template.MOSAIC, bound, target)
        # The ladder a compile spilling the reverse walk at every rung walks, in a scope of its own whose
        # refusals go with it: each history below is recorded whole in its own.
        with refusals.scope():
            held, *upper, foot = refused_ladder(identity, bound, tiles, spilled)
        # Its reverse walk's ladder steps its producer on the way: a rung capping a producer its base does
        # not.
        assert any(rung.producers != tiles.producers for rung in (held, *upper, foot)), (held, upper, foot)
        refusals.refuse([(identity, tiles, spilled)])
        # Its foot refused alone (a config pinned there) leaves the rungs above it unasked: nothing spent.
        refusals.refuse([(identity, foot, spilled)])
        assert not template.MOSAIC._refused(bound, shallower, target, training=True)
        # A rung that held the reverse walk and spilled another kernel is no evidence against the walk.
        refusals.refuse([(identity, held, {'recurrence_states'})])
        refusals.refuse([(identity, rung, spilled) for rung in upper])
        assert not template.MOSAIC._refused(bound, shallower, target, training=True)
    with refusals.scope(), generation.assumed(target):
        refusals.refuse([(identity, rung, spilled) for rung in (tiles, held, *upper, foot)])
        assert template.MOSAIC._refused(bound, shallower, target, training=True)


@lowers('sm90')
def test_an_output_launch_loads_the_blocks_each_value_block_reads_alike_once():
    """Nemotron-H 4B's SSD forward alone on an H100's template (8 groups of a state 128 wide, 96 heads of 80
    values), its output launch at the narrowest value block its bundle stages (`Family.narrowest_columns`),
    narrower than its values: each step streams its value block's entered memory and values alone, the
    chunk's queries and keys loaded once a tile (`output._output_once`), the keys at the swizzle the launch
    states for them (`output._output_swizzle`); streamed, each step loaded them again, its launch bound by its
    L2 traffic. The derivation's own output block is the widest whose launch hides its latency
    (`template._output_hides`), at the chunk its launches price least the whole width, a step a program."""
    shape = jax.ShapeDtypeStruct
    groups, heads, state, width = 8, 96, 128, 80
    keyed = shape((1, 4096, groups, state), jnp.bfloat16)
    valued = shape((1, 4096, heads, width), jnp.bfloat16)
    vectors = shape((1, 4096, heads), jnp.float32)
    with refusals.scope(), generation.assumed('sm90'):
        target = template.Mosaic.launched()
        bound = template.MOSAIC.bind(keyed, keyed, valued, vectors, vectors,
                                     skip=shape((heads,), jnp.float32), delta=False, rounded=True, wide=True,
                                     scale=1.0)
        derived = template.MOSAIC.derived(bound, target)
        block = template.bundle(target).narrowest_columns(jnp.bfloat16)
        tiles = dataclasses.replace(derived.forward or derived, block_o=block)
        (output,) = [launch for launch in template.MOSAIC.launches(bound, tiles, target, backward=False,
                                                                    training_forward=False)
                     if launch.name.split("__")[0].endswith("output")]
    assert width % block == 0 and block < width, tiles
    # A step's entered memory `[state, block]` and values `[chunk, block]`, bf16: no queries or keys.
    assert output.step_bytes == 2 * (state + tiles.chunk) * block, (output.step_bytes, tiles)
    # Loaded once, the keys staged at the launch's stated swizzle (their products' operand layout), the
    # queries at inference's: of the two `[chunk, state]` blocks, one stated.
    loaded = [leaf for leaf in jax.tree.leaves((output.scope.program, output.scope.walks))
              if getattr(leaf, "shape", None) == (1, tiles.chunk, state)
              and getattr(leaf, "dtype", None) == jnp.bfloat16]
    assert len(loaded) == 2, loaded
    assert sorted(bool(leaf.transforms) for leaf in loaded) == [False, True], loaded


def test_a_refusal_under_the_remat_rung_reaches_the_route():
    """Under the remat rung recomputing the delta rule's memory (`residuals.recomputing`), a refusal of every
    tile of the run's training call's launch (its identity as an H100's lowering names it, `refusals.traced`)
    reaches the route: a call naming the template is refused first for its launch (code 'launch'; its
    backward with it) where it was taken before. The route binds the run's launch, the rung's flag resolved
    alike (`residuals.recomputed_memory`); bound as kept, it judged another launch (row 4133)."""
    from dew.nn.kernels import recurrence_chunk
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.selection import KernelRefused

    operands = [jnp.zeros(shape, dtype) for shape, dtype in (
        ((1, 64, 1, 64), jnp.bfloat16), ((1, 64, 1, 64), jnp.bfloat16), ((1, 64, 2, 64), jnp.bfloat16),
        ((1, 64, 2), jnp.float32), ((1, 64, 2), jnp.bfloat16))]
    # The run's call as the chunked op's route makes it (`recurrence_chunk.chunk`'s options).
    options = {'max_segments': None, 'scale': None, 'delta': True, 'wide': False, 'bound': 1.0,
               'rounded': True}

    loss = _route_loss(options)

    def named() -> str:
        return recurrence_chunk.port_kernel(*operands, bound=1.0, product='training', report=False)

    # The run's rounded products are its declaration's at the default precision (`rounds_products`; the
    # suite's lanes configure 'highest').
    with (refusals.scope(), generation.assumed('sm90'), recomputing(('delta_memory',)),
          generation.chosen(gated_delta_rule='mosaic_gpu'), jax.default_matmul_precision('default')):
        target = template.Mosaic.launched()
        named()
        training = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
        lowered = training.trace(*operands).lower(lowering_platforms=('cuda',))
        (identity,) = {refusals.traced(call.launched).identity for call in kernel_calls(lowered)
                       if call.kind == 'mosaic_gpu' and call.launched is not None}
        # The run's launch bound as the run binds it, its identity the lowering's.
        bound = template.MOSAIC.bind(*operands, None, None, firsts=None, skip=None, recomputed=True,
                                     descending=mainloop_backward.descending_sums(), **options)
        assert refusals._identity(template.MOSAIC, bound, generation.gpu_target()) == identity
        # Each derived tiles refused with every rung of its ladder at once (`Mosaic.rungs`): refused a rung a
        # derivation, the walk derived hundreds of times (rows 6551, 6855).
        while (tiles := template.MOSAIC.derived(bound, target)) is not None:
            names = {launch.name for launch in template.MOSAIC.launches(bound, tiles, target, backward=True)}
            refused_ladder(identity, bound, tiles, names)
        with pytest.raises(KernelRefused) as refused:
            named()
        assert refused.value.refusals[0].code == 'launch'


def _model(launch: mainloop.Launch, family: mosaic.Family,
           target: targets.GpuTarget | None = None) -> resources.RegisterModel:
    """A launch's register model as the compile gate decides on it (`resources.register_model`,
    `kernel_compile.decisions`): its stated registers (`Launch.registers`) at its consumer roles
    (`Launch.consumers`, a walk's `Tiles.walkers`), by the bundle it issues by (`Launch.family`; the solve
    launch's warpgroup MMA layout without a producer), `family` where it names none; its producer lowered as
    its schedule lowers it (`Launch.producer`), bounded by the launch's shared-memory allocation, and moving
    registers where its plan's residency does (`Launch.resident`, `RegisterModel.moves`)."""
    facts = generation.gpu_target() if target is None else target
    model = resources.register_model(launch.family or family, launch.consumers, launch.registers,
                                     producer=launch.producer, shared=launch.shared, target=facts,
                                     programs=launch.resident or 1)
    # The plan reserves an upper bound, including reduction scratch a lowering can omit.
    # `GateCase.failures` checks that bound; RegisterModel.shared declares an exact allocation.
    return dataclasses.replace(model, shared=None)


def _models(launches: tuple[mainloop.Launch, ...], family: mosaic.Family,
            target: targets.GpuTarget) -> dict[str, resources.RegisterModel]:
    """Each kernel name's resource envelope across its launches, including backward recomputations."""
    combined: dict[str, mainloop.Launch] = {}
    for launch in launches:
        previous = combined.get(launch.name)
        if previous is None:
            combined[launch.name] = launch
            continue
        if ((previous.family or family) != (launch.family or family)
                or previous.consumers != launch.consumers or previous.producer != launch.producer):
            raise ValueError(f"{launch.name} names incompatible launch layouts")
        combined[launch.name] = dataclasses.replace(
            previous, registers=max(previous.registers, launch.registers),
            shared=max(previous.shared, launch.shared), resident=min(previous.resident, launch.resident))
    return {name: _model(launch, family, target) for name, launch in combined.items()}


NEIGHBOURS = 3
"""The most variants a call's derived tiles have beside them (`Mosaic.neighbours`: the value block either
side of the derived one and its stages' other depth), the resource gate's variant groups (`GATE_GROUPS`)."""

NEIGHBOURED = 'qwen3.5-27b-gdn'
"""The geometry whose forward's variants the gate compiles (`NEIGHBOURS`): the opt-in tuner's neighbours are
one rule (`Mosaic.neighbours`) whatever the form, compiled at the production gated delta net's; at every
geometry they were ~60 s of the gate's compiles."""


TWO_ROLES = 'two roles'
"""A training group's variant: its walks at two consumer roles a program (`Tiles.walkers`), compiled apart
from its derived tiles."""


PACKED_GATED = ('qwen3.5-27b-gdn', jnp.bfloat16, True, True, None)
"""The packed group every family's resource gate compiles: a scalar decay's packed training call takes its
quiet chunks' resets (`chunk_forward.resets`, `Call.runs`), a predicate in its state and reverse kernels'
stores that an unpacked call's launches hold none of."""


def _groups():
    """Exercise every forward, training where supported, and variants on unpacked rows."""
    for name, shape in RESOURCE_SHAPES.items():
        for dtype in (jnp.bfloat16, jnp.float32):
            if shape[4] and dtype == jnp.float32:
                continue
            for packed in (False, True):
                for training in (False, True):
                    if name == 'a 192-wide value head' and (not training or packed):
                        continue
                    if training and dtype == jnp.float32 and name != 'qwen3.5-27b-gdn':
                        continue
                    yield name, dtype, training, packed, None
                    if not packed:
                        if training:
                            yield name, dtype, training, packed, TWO_ROLES
                        elif dtype == jnp.bfloat16 and name == NEIGHBOURED:
                            for variant in range(NEIGHBOURS):
                                yield name, dtype, training, packed, variant


GATE_GROUPS = tuple(_groups())


def _form(name: str, dtype) -> dict:
    """A resource case's call form beside its operands under the run's fast forms (`rounded`, `fast_rounding`,
    an fp32 call's operands in two parts), as its route gives it: a rated scan's without the delta rule and
    wide, as Mamba-2's mixer reads its output (`chunk`'s fp32 `dtype`); lightning attention's at its
    release's rounding as `chunk` takes it (`chunk_rounding`'s `released`), its write gated on the values."""
    if name in WHOLE:
        return {'delta': False}
    if name in RELEASED:
        return {'delta': False, 'rounded': chunk_rounding(delta=False, dtype=dtype, released=True),
                'values_gated': True}
    if name in BOUNDED:
        return {'rounded': True, 'decay_bound': BOUNDED[name]}
    return {'delta': False, 'wide': True, 'rounded': True} if name in RATED else {'rounded': True}


def _skipped(name: str) -> dict:
    """The skip a rated scan's call hands the template (`recurrence_chunk._rated_scan`), its value heads'
    `[HV]`: in its output launch and reverse walk under the run's fast forms in 16 bits, else added to its
    output after its launches, landed fp32, and in its walk's gradient."""
    if name not in RATED:
        return {}
    return {'skip': jax.ShapeDtypeStruct((RESOURCE_SHAPES[name][1],), jnp.float32)}


def _ran(tiles, *, training: bool):
    """The tiles a product runs at: a training call's the derived ones, a forward without a gradient's its own
    (`Tiles.forward`, the derived where None)."""
    return tiles if training else tiles.forward or tiles


def _candidates(group, bound, args, starts, facts, family, refused):
    """Derive one product, including the forced-role cases which an ordinary grid cannot fill."""
    name, dtype, training, packed, variant = group
    with generation.assumed(facts):
        derived = template.MOSAIC.derived(bound, facts)
        if derived is None:
            if variant is None:
                refused.append(f"{name} {jnp.dtype(dtype).name}{' training' if training else ''}")
                assert not template.MOSAIC.eligible(bound, facts)
            return []
        if isinstance(variant, int):
            others = [tiles for tiles in template.MOSAIC.variants(bound) if tiles != derived]
            assert len(others) <= NEIGHBOURS, f"{name} has {len(others)} variants, past NEIGHBOURS"
            return [(tiles, '') for tiles in others[variant:variant + 1]]
        if training and not template.backward_holds(
                *args, tiles=derived, family=family, target=facts, starts=starts,
                max_segments=8 if packed else None, **_form(name, dtype), **_skipped(name)):
            refused.append(f"{name} {jnp.dtype(dtype).name} fast backward{' packed' if packed else ''}")
            return []
        candidates = [] if variant == TWO_ROLES else [(derived, '')]
        if not packed and (not training or variant == TWO_ROLES):
            ran = _ran(derived, training=training)
            two = template.MOSAIC._walked(bound, ran, facts, 2, training=training)
            if two.walkers == 2:
                candidates.append((template.MOSAIC._settled(bound, two, facts), 'two roles '))
            if facts.generation == 'sm100' and name in RATED and dtype == jnp.bfloat16 and not training:
                start = mainloop.Tiles(64, 1, None, 2, chunk=64)
                candidates.append((template.MOSAIC._settled(bound, start, facts), 'started '))
        return candidates


def _gate_call(name: str, dtype, given: list, starts, tiles, family, *, training: bool):
    """A gate case's call (`KernelCase`'s): `name`'s forward, or training step over the output's and final
    memory's cotangents in `given`, at `tiles` on `family`, over packed documents where `starts` are given.
    A training step runs as the template's call does (`Mosaic.launches`' backward): the forward keeping what
    its backward takes (`chunk_forward.kept_forward`, its output launch the step's own) and the backward
    taking it, each of its launches compiled as the step compiles it, its output wide where its form's is
    (a rated scan's, as Mamba-2's layer reads it: the backward takes its cotangent so)."""
    formed = _form(name, dtype)
    wide = formed.pop('wide', False)
    skip = list(_skipped(name).values())
    packed = starts is not None

    def fn(*operands):
        *operands, documents = operands if packed else (*operands, None)
        *operands, fused = (*operands, None) if not skip else operands
        options = dict(tiles=tiles, starts=documents, max_segments=8 if packed else None, family=family,
                       skip=fused, **formed)
        if not training:
            return chunk_forward.forward(*operands, wide=wide, **options)
        *inputs, out_grad, final_grad = operands
        out, final, (inverse, kept) = chunk_forward.kept_forward(*inputs, keeps=True, wide=wide, **options)
        grads = mainloop_backward.gradients(*inputs, out_grad, final_grad, inverse=inverse, kept=kept,
                                            **options)
        return out, final, grads

    return fn, (*given, *skip, *([starts] if packed else []))


def _gate_bound(name: str, dtype, *, packed: bool, rows: int = 1, length: int = 256) -> tuple:
    """Operand shapes, starts, and bound template call shared by `compiled_cases` and forced cases: a rated
    scan's from no entering memory, as Mamba-2's layer calls it (`mixers.mamba2.chunk_ssd`'s default), so
    its training takes the schedule a layer's does (`template._rate_schedule`)."""
    args = resource_operands(name, dtype, rows, length)
    if name in RATED:
        args[-1] = None
    starts = jax.ShapeDtypeStruct((rows, length), jnp.bool_) if packed else None
    # A delta rule's layer declares unit keys and sigmoid write gates (`recurrence.Hooks.inverse_bound`).
    bound = template.MOSAIC.bind(*args, starts, max_segments=8 if packed else None,
                                 bound=None if name in RATED else 1.0,
                                 **_form(name, dtype), **_skipped(name))
    return args, starts, bound


def _gate_case(facts, family, name: str, dtype, args, starts, bound, tiles: mainloop.Tiles, *,
               training: bool, packed: bool, kind: str = '', label: str | None = None,
               rows: int = 1, length: int = 256) -> tuple:
    """Executable `KernelCase`, planned launches, and ran tiles for `(name, dtype, tiles)` under `facts`."""
    tiles = _ran(tiles, training=training)
    _, value_heads, key_width, value_width, _ = RESOURCE_SHAPES[name]
    if label is None:
        label = (f"{name} {jnp.dtype(dtype).name} {'training' if training else 'forward'}"
                 f"{' packed' if packed else ''} {kind}{tiles}")
    launches = template.MOSAIC.launches(bound, tiles, facts, backward=training)
    given = list(args)
    if training:
        # The output's cotangent in the output's dtype: fp32 where its form's is wide.
        out_dtype = jnp.float32 if _form(name, dtype).get('wide') else dtype
        given += [jax.ShapeDtypeStruct((rows, length, value_heads, value_width), out_dtype),
                  jax.ShapeDtypeStruct((rows, value_heads, key_width, value_width), jnp.float32)]
    call = functools.partial(_gate_call, name, dtype, given, starts, tiles, family, training=training)
    return KernelCase(label, call, _models(launches, family, facts)), launches, tiles


@dataclasses.dataclass
class GateCase:
    """A compiled program and its resource contract, kept together through every ladder rung."""

    case: KernelCase
    bound: object
    tiles: mainloop.Tiles
    launches: tuple
    apart: frozenset = frozenset()

    def failures(self, record):
        from kernel_compile import failures

        found = failures(runs([record]))
        # The same kernel name can cover both a forward and a recomputation. Each
        # physical launch must fit the envelope and the assembler must admit its model.
        shared = {}
        for launch in self.launches:
            shared[launch.name] = max(launch.shared, shared.get(launch.name, 0))
        for run in runs([record]):
            for kernel in run.get("kernels", ()):
                owner = template._owner(kernel["kernel"], shared)
                limit = shared.get(owner, 0)
                if kernel["shared"] is not None and kernel["shared"] > limit:
                    found.append(f"{run['name']} {kernel['kernel']}: {kernel['shared']} shared bytes "
                                 f"past its plan's {limit}")
            if self.apart:
                refused = refused_kernels(run, self.apart)
                active = [k for k in run.get("kernels", ()) if k["kernel"] not in refused]
                if active:
                    found.extend(mosaic_failures([{**run, "kernels": active}]))
        if self.case.required and not self.apart:
            found.extend(mosaic_failures([record]))
        return found


def compiled_cases(target, group, refused):
    """The resource gate and its rejection tests compile the same plan at each configuration."""
    facts = generation.gpu_target(target)
    family = template.bundle(facts)
    name, dtype, training, packed, _ = group
    args, starts, bound = _gate_bound(name, dtype, packed=packed)
    for tiles, kind in _candidates(group, bound, args, starts, facts, family, refused):
        case, launches, tiles = _gate_case(facts, family, name, dtype, args, starts, bound, tiles,
                                           training=training, packed=packed, kind=kind)
        # For forced two-role plans only the launches the model rejects may spill.
        apart = frozenset(launch.name for launch in launches if kind == 'two roles ' and
                          launch.registers > _model(dataclasses.replace(launch, producer=None), family,
                                                    facts).budget)
        yield GateCase(case, bound, tiles, launches, apart)


def group_name(group: tuple) -> str:
    """A gate group's name (`GATE_GROUPS`): its geometry, dtype, product, documents and variant."""
    name, dtype, training, packed, variant = group
    return (f"{name}-{jnp.dtype(dtype).name}-{'training' if training else 'forward'}"
            f"{'-packed' if packed else ''}{'' if variant is None else f'-variant-{variant}'}")


def _gated(target: str, group: tuple):
    """The gate's test of `target` and `group`, named by them."""
    return pytest.param(target, group, id=f"{target}-{group_name(group)}")


@pytest.mark.parametrize('target, group', [_gated(target, group)
                                           for target in gate_generations(scoped=True, by_facts=True)
                                           for group in GATE_GROUPS
                                           if (target == 'sm90' or group == PACKED_GATED
                                               or (group[4] is None and not group[3]
                                                   and group[1] == jnp.bfloat16))
                                           and not (group[3] and group[1] == jnp.float32)])
def test_the_mosaic_mainloop_compiles_within_each_gpus_resources_as_its_model_decides(target, group):
    """The mainloop's launches (`compiled_cases`), compiled by Mosaic for a compile-only A100, A10, H100 and
    B200 on this CPU (tests/kernel_compile.py): every launch compiles within the multiprocessor's shared
    memory and tensor memory and at most its plan's shared memory (`template.planned`, from which
    the tiles are derived, `planned_failures`), no launch the template's legality holds spills a register
    once a spilling launch steps down as a run's compile steps it (`stepped_down`,
    `kernel_compile.mosaic_failures`). Lowering alone takes no device's budget: a launch past an A100's shared
    memory lowered and failed on the GPU (the fast backward's readout's third staging tile). The gated delta
    rule's 16-bit call and Kimi's, the production cells, derive tiles on every family, their fast backward
    holding wherever no open row declares it refused (`production_refusals`: a blanket pass on its refusal
    left a GPU's training cell compiling nothing). A GPU host's ptxas builds for its own GPU and those
    before it, not a newer one's (an A100's refuses sm_90a), so there the newer targets are the CPU suite's
    alone. A test a group of cases (`GATE_GROUPS`): every group on an H100, the production 16-bit unpacked
    ones and a packed scalar decay's training (`PACKED_GATED`) on every other family, one architecture of
    those whose launches take the same bundle at the same shared memory (`gate_generations`' `by_facts`: an
    A10's and an L4's cp.async-fed mma.sync at 99 KB, a B200's and a B300's tcgen05 at 227 KB)."""
    if jax.default_backend() == 'gpu':
        local = targets.capability(generation.device_generation())
        if local is not None and local < targets.capability(target):
            pytest.skip(f"this host's ptxas builds for its {local} GPU and before, not {target}")
    failed = []
    # Each build's ladder its own (`kernel_compile.each_build`): a build that holds keeps its derived tiles.
    for build in each_build(target):
        refused = []
        checks, spilled = stepped_down(target, group, refused, build)
        failures = [error for plan, record in checks for error in plan.failures(record)]
        failures.extend(production_refusals(target, group, refused, spilled))
        failed.extend(f"{build}: {error}" for error in failures)
        if target == 'sm100':
            failed += [f"{build}: {case}: no tiles derived" for case in refused
                       if case.startswith("a write gate bfloat16")]
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@lowers('sm100')
@pytest.mark.parametrize('name', ['qwen3.5-27b-gdn', 'nemotron-h-4b-ssd'])
def test_a_persistent_launch_walking_many_tiles_holds_within_its_model_on_a_blackwell(name):
    """A geometry's 16-bit training at its derived tiles, compiled for a compile-only B200 over one row of
    2048 tokens, so each persistent launch's programs walk several tiles (the gate's 256 tokens walk one): no
    launch spills, certification raising a launch's producer where it spills at setmaxnreg's least
    (`resources.Producers`): at its least, the walk's indices and addresses spilled once a program walked
    three tiles or more and ptxas allocated the consumers past their live set around them (row 5693)."""
    dtype, rows, length = jnp.bfloat16, 1, 2048
    facts = generation.gpu_target('sm100')
    family = template.bundle(facts)
    args = resource_operands(name, dtype, rows, length)
    bound = template.MOSAIC.bind(*args, None, max_segments=None, bound=None if name in RATED else 1.0,
                                 **_form(name, dtype), **_skipped(name))
    # The output's and the final memory's cotangents.
    cotangents = [jax.ShapeDtypeStruct(args[2].shape, dtype),
                  jax.ShapeDtypeStruct(args[5].shape, jnp.float32)]
    # Each build's ladder its own (`each_build`): a build that holds keeps its derived tiles.
    for build in each_build('sm100'):
        stepped = set()
        while True:
            # Derived as a run derives them, a launch spilling at the tiles before refused (`stepped_down`).
            with generation.assumed(facts):
                tiles = template.MOSAIC.derived(bound, facts)
                models = _models(template.MOSAIC.launches(bound, tiles, facts, backward=True), family, facts)
            call = functools.partial(_gate_call, name, dtype, [*args, *cotangents], None, tiles, family,
                                     training=True)
            (record,) = compile_mosaic_kernels([KernelCase(name, call, models)], 'sm100', builds=(build,))
            spilling = set().union(*spills([record]).values())
            if not spilling or tiles in stepped:
                break
            stepped.add(tiles)
            with generation.assumed(facts):
                refusals.refuse_launch(template.MOSAIC, bound, tiles, spilling)
        assert not mosaic_failures([record]), (build, mosaic_failures([record]))


@COMPILES_ON_CPU
@lowers('sm103')
def test_a_b300s_solve_runs_two_programs_a_multiprocessor_unspilled():
    """Qwen3.5-4B's gated delta net layer's training over a row of 2048 bf16 tokens on a compile-only B300:
    its solve keeping its inverse (`mainloop._solved`, tcgen05's chunked family, a consumer and a producer
    warpgroup) planned at two programs a multiprocessor, its consumers raised past the program's entry
    share, and compiled without a spill. At one program, one consumer warpgroup a multiprocessor walked each
    chunk's products alone; at two, the warpgroup index its role schedule held across the consumers' body
    spilled (`handoffs.Schedule.run`)."""
    dtype, rows, length = jnp.bfloat16, 1, 2048
    facts = generation.gpu_target('sm103')
    family = template.bundle(facts)
    shapes = (rows, length, 16, 128), (rows, length, 16, 128), (rows, length, 32, 128)
    args = [*(jax.ShapeDtypeStruct(shape, dtype) for shape in shapes),
            jax.ShapeDtypeStruct((rows, length, 32), jnp.float32),
            jax.ShapeDtypeStruct((rows, length, 32), dtype),
            jax.ShapeDtypeStruct((rows, 32, 128, 128), jnp.float32)]
    name = 'qwen3.5-27b-gdn'
    bound = template.MOSAIC.bind(*args, None, max_segments=None, bound=1.0, **_form(name, dtype),
                                 **_skipped(name))
    cotangents = [jax.ShapeDtypeStruct(args[2].shape, dtype),
                  jax.ShapeDtypeStruct(args[5].shape, jnp.float32)]
    with generation.assumed(facts):
        tiles = template.MOSAIC.derived(bound, facts)
        launches = template.MOSAIC.launches(bound, tiles, facts, backward=True)
    (solve,) = {launch.resident for launch in launches if launch.name.startswith("recurrence_solved")}
    assert solve == 2, launches
    call = functools.partial(_gate_call, name, dtype, [*args, *cotangents], None, tiles, family,
                             training=True)
    models = _models(launches, family, facts)
    (record,) = compile_mosaic_kernels([KernelCase(name, call, models)], 'sm103')
    solved = [kernel for kernel in record["kernels"] if kernel["kernel"].startswith("recurrence_solved")]
    assert solved and not mosaic_failures([{**record, "kernels": solved}]), solved


GDN_LAYER = (8, 1536, 16, 32, 128)
"""Qwen3.5-4B's gated delta net layer, `(batch, tokens, key heads, value heads, head width)`."""


def _gdn_layer_bound() -> tuple:
    """`GDN_LAYER`'s bf16 operands, abstract, and the template's call of them."""
    batch, length, keyed, heads, width = GDN_LAYER
    dtype, f32, name = jnp.bfloat16, jnp.float32, 'qwen3.5-27b-gdn'
    shaped = jax.ShapeDtypeStruct
    args = [*(shaped((batch, length, count, width), dtype) for count in (keyed, keyed, heads)),
            shaped((batch, length, heads), f32), shaped((batch, length, heads), dtype),
            shaped((batch, heads, width, width), f32)]
    return args, template.MOSAIC.bind(*args, None, max_segments=None, bound=1.0, **_form(name, dtype),
                                      **_skipped(name))


def _training_call(args: list, tiles: mainloop.Tiles, family) -> mainloop.Call:
    """The training call of `args` as the forward constructs it at `tiles` (`chunk_forward.observed`),
    abstract."""
    def prepare(*arrays):
        chunk_forward.prepared(*arrays, starts=None, max_segments=None, scale=None, delta=True, tiles=tiles,
                               family=family, interpret=False, rounded=True)
        return ()

    with chunk_forward.observed() as calls:
        jax.eval_shape(prepare, *args)
    return calls[0]


@pytest.mark.parametrize('target', ['sm90', 'sm103'])
def test_the_query_key_launchs_value_split_holds_programs_at_its_tiles_and_under_a_residency_cap(target):
    """Qwen3.5-4B's gated delta net layer's training on an H100 and a B300, planned at its derived tiles: its
    query/key gradient launch's value split (`mainloop_backward._query_key_split`) plans bytes loading and
    holds programs a multiprocessor, at its derived tiles and with its residents capped at one (a compile's
    step down, `mainloop.Residents`), the cap held."""
    args, bound = _gdn_layer_bound()
    facts = generation.gpu_target(target)
    with generation.assumed(facts):
        tiles = template.MOSAIC.derived(bound, facts)
        observed = _training_call(args, tiles, template.bundle(facts, jnp.bfloat16))
        capped = dataclasses.replace(tiles, residents=resources.Residents((("recurrence_query_key", 1),)))
        for config in (tiles, capped):
            (launch,) = [launch for launch in template.MOSAIC.launches(bound, config, facts, backward=True)
                         if launch.name == "recurrence_query_key"]
            # Under each cap the launch's plan holds programs at its split, and the cap holds.
            call = mainloop_backward.query_key_call(dataclasses.replace(observed, residents=config.residents))
            splits = mainloop_backward.query_key_splits(call)
            launched = {split: given for split, (_, given) in splits.items()}
            plans = {split: given.plan for split, given in launched.items()}
            ranks = mainloop_backward.query_key_ranks(launched, plans)
            taken = mainloop_backward._query_key_split(call)[0]
            assert launch.resident > 0, (target, config.residents, launch)
            assert ranks[taken][0] > 0, (target, config.residents, ranks)
            cap = call.residents.of(mainloop.named("recurrence_query_key", call))
            assert cap is None or launch.resident <= cap, (cap, launch)


def test_a_claiming_blackwells_query_key_launch_is_planned_as_it_launches():
    """Qwen3.5-4B's gated delta net layer's training on a B200 pinned to claim its persistent launches' tiles
    as they run (`Tiles.claims`, the cluster launch control's): its query/key gradient launch, chosen by the
    plans its caller lays (`mainloop_backward._query_key_chosen`, `mainloop.laid_launch`), is planned as it
    launches, at the registers its claiming producer lowers to (`persistent.CLAIMING_REGISTERS` up, its
    record's) and beside its claims' scratch (`Family.persist_scratch`): more bytes at its depth than the same
    call's unclaimed launch. Planned without them, the block it ranked and the residency its record stated
    were another launch's than the one it emitted."""
    from dew.nn.kernels.templates.persistent import CLAIMING_REGISTERS

    args, bound = _gdn_layer_bound()
    facts, tiles = generation.gpu_target('sm100'), mainloop.Tiles(32, 1, chunk=64, claims=True)
    with generation.assumed(facts):
        (record,) = [launch for launch in template.MOSAIC.launches(bound, tiles, facts, backward=True)
                     if launch.name == "recurrence_query_key"]
        trained = _training_call(args, tiles, template.bundle(facts, jnp.bfloat16))
        call = mainloop_backward.query_key_call(trained)
        claimed = mainloop_backward._query_key_chosen(call)[2].laid
        unclaimed = mainloop_backward._query_key_chosen(dataclasses.replace(call, claims=False))[2].laid
        assert claimed is not None and unclaimed is not None, (claimed, unclaimed)
        assert claimed.claimed and not unclaimed.claimed, (claimed.claimed, unclaimed.claimed)
        assert record.producer is not None and record.producer >= CLAIMING_REGISTERS, record
        assert claimed.planning.producer == record.producer, (claimed.planning, record)
        scratch = (resources.shared_bytes(call.family, claimed.scope(record.stages))
                   - resources.shared_bytes(call.family, unclaimed.scope(record.stages)))
        assert scratch > 0, (record, scratch)


def test_the_query_key_gradients_count_the_reductions_their_walk_adds():
    """Qwen3-Next's gated delta net layer's training over 12,288 tokens on an H100: its query/key gradient
    launch, on the bundle its tiles take for it (`mainloop.issuing`), walks each key head's value heads (and
    their value splits where its products read shared memory, `_walks_splits`), its fp32 queries' and keys'
    sums stored at its first step and each later step's added, a walked split's scores' products added at a
    value head's first split, its weights' gradient summed over a value head's splits in shared memory and
    stored once (`_weights_summed`), and its count of the launch's TMA reductions is those adds' bytes
    (`mainloop_backward._step_held`). Charged at every step, warpgroup MMA's 1.2 GB of adds counted 2,
    mma.sync's 0.2 counted 0.4."""
    dtype, f32 = jnp.bfloat16, jnp.float32
    length, keyed, heads, width = 12288, 16, 32, 128
    operands = [*(jax.ShapeDtypeStruct((1, length, count, width), dtype) for count in (keyed, keyed, heads)),
                *(jax.ShapeDtypeStruct((1, length, heads), each) for each in (f32, dtype))]

    def loss(*arrays):
        with generation.chosen(gated_delta_rule="mosaic_gpu"):
            return recurrence_chunk.chunk_gated_delta_rule(*arrays)[0].astype(f32).sum()

    with generation.assumed('sm90'), chunk_forward.observed() as calls:
        traced = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(*operands)
        # The backward's call (the last `prepared`), whose tiles name its launches' issuers.
        call = mainloop_backward.query_key_call(mainloop.issuing(calls[-1], mainloop_backward._query_key))
        vq, vb, launched = mainloop_backward._query_key_chosen(call)
        steps, splits = mainloop_backward._query_key_steps(call, vq), call.value_width // vq
        walked = mainloop_backward._walks_splits(call) and splits > 1
        # Its sums added into the output, not held in shared memory.
        assert not launched.holds, (call.family.name, vq, vb)
    (work,) = [emission.work_of(kernel) for kernel in programs.equations(traced.jaxpr)
               if kernel.primitive in programs.NATIVE_KERNELS
               and kernel_names.kernel_of(kernel.params.get("name") or "")[0] == "recurrence_query_key"]
    sums = 2 * length * keyed * width * 4
    adds = (steps - 1) * sums + walked * call.group * sums
    assert work is not None and work.bulk_reductions == adds, (call.family.name, vq, steps, work, adds)


def stepped_down(target: str, group: tuple, refused: list, build: str) -> tuple:
    """Follow build-specific refusal roles. Recheck the entire program at the settled rung."""
    stepped, spilled = set(), set()
    previous, owners = None, None
    while True:
        plans = list(compiled_cases(target, group, refused))
        base = template._base(plans[0].tiles) if len(plans) == 1 else None
        cases = [plan.case for plan in plans]
        for found in compiled_rung(cases, target, build, owners if base == previous else None):
            checks = list(zip(plans, found, strict=True))
            losses = [(plan, record, kernels) for plan, record in checks
                      if plan.case.required and (plan.case.name, plan.tiles) not in stepped
                      and (kernels := rejected(record, plan.apart))]
            if losses:
                break
        else:
            return checks, spilled

        previous = base
        owners = template._owners(losses[0][2], plans[0].launches) if len(plans) == 1 else None
        with generation.assumed(generation.gpu_target(target)):
            for plan, record, kernels in losses:
                stepped.add((plan.case.name, plan.tiles))
                spilled.update(kernels)
                roles = spill_roles([record])
                refusals.refuse_launch(template.MOSAIC, plan.bound, plan.tiles,
                                     {kernel: roles.get(kernel) for kernel in kernels})


@pytest.mark.parametrize("first", [False, True], ids=["forward first", "gradient first"])
def test_a_launchs_call_and_its_gradients_product_are_two_launches_in_either_order(first):
    """A recurrence launch traced as its call runs it and as a gradient's product (`refusals.pulled`), in
    either order in one process: each its own launch (`launch_names.launch_digest`, its calls' caller), read
    back in its own mode (`refusals.traced`, which a program's refusal's verdict keys on, `_held`), the two
    verdict keys apart (`_verdict_key`). One digest for both, the registry kept the first mode, and a training
    program's refusal was stored as the forward's verdict, a later start meeting it again by a whole-program
    compile."""
    name, dtype = 'kimi-linear-kda', jnp.bfloat16
    # A length of its own a parametrization: a launch identity neither order traced before.
    length = 256 if first else 512
    bound = template.MOSAIC.bind(*resource_operands(name, dtype, 1, length),
                                 jax.ShapeDtypeStruct((1, length), jnp.bool_), max_segments=8, bound=1.0,
                                 **_form(name, dtype))
    tiles = mainloop.Tiles(32, 3, 128, 2, chunk=64)

    def digest(reverse: bool) -> str:
        with contextlib.ExitStack() as scope:
            if reverse:
                scope.enter_context(refusals.pulled())
            with launch_names.launching(template.MOSAIC, bound, tiles):
                return launch_names.launch_digest()

    digests = {reverse: digest(reverse) for reverse in (first, not first)}
    assert digests[False] != digests[True]
    launches = {reverse: refusals.traced(found) for reverse, found in digests.items()}
    assert {reverse: launch.reverse for reverse, launch in launches.items()} == {False: False, True: True}
    keys = {report._verdict_key(launch.identity, launch.config, launch.reverse, launch.provenance,
                                generation.gpu_target().generation) for launch in launches.values()}
    assert len(keys) == 2 or keys == {None}, keys


@COMPILES_ON_CPU
@pytest.mark.parametrize("tiles", [pytest.param(mainloop.Tiles(32, 3, 128, 2, chunk=64),
                                                id="sm100-kimi-linear-kda-bfloat16-training-packed")])
def test_a_packed_key_decay_training_call_checks_forward_and_recomputed_kernels(tiles):
    """A forward and its backward's recomputations can share kernel names at different resource sizes:
    each name's model must cover both, while a model-refused launch remains a counterfactual. A launch whose
    producer spills at the least climbs the same ladder as a run's certification (row 6747)."""
    facts = generation.gpu_target('sm100')
    family = template.bundle(facts)
    label = 'packed key-decay training and its recomputations'
    args, starts, bound = _gate_bound('kimi-linear-kda', jnp.bfloat16, packed=True)

    def forced_case(current: mainloop.Tiles) -> tuple:
        case, launches, _ = _gate_case(
            facts, family, 'kimi-linear-kda', jnp.bfloat16, args, starts, bound, current,
            training=True, packed=True, label=label)
        apart = {label: {kernel for kernel, model in case.models.items()
                         if model.registers is not None and model.registers > model.budget}}
        return case, launches, apart

    for build in each_build('sm100'):
        current, owners = tiles, None
        while True:
            case, launches, apart = forced_case(current)
            for found in compiled_rung([case], 'sm100', build, owners):
                spilled = frozenset(rejected(found[0]))
                if spilled:
                    with generation.assumed(facts):
                        producers = template.MOSAIC._raised(bound, current, spilled, facts)
                    if producers is not None:
                        owners = template._owners(spilled, launches)
                        current = dataclasses.replace(current, producers=producers)
                        break
            else:
                break
        assert not GateCase(case, bound, current, launches, frozenset(apart[label])).failures(found[0])


@lowers('sm90')
def test_a_training_launchs_backward_kernels_carry_its_launch():
    """The gated delta rule's 16-bit training step on the template lowered for an H100: its fast backward's
    kernels, which JAX traces on the pullback after the launch's scope ended and a forward alone does not
    run, carry the launch that traced its forward (`launch_names.relaunched`), so a compile that finds one
    spilling refuses that launch and steps its training tiles (row 3851)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    name = 'qwen3.5-27b-gdn'
    args = resource_operands(name, jnp.bfloat16, 1, 256)

    def call(*given):
        return template.MOSAIC(*given, None, bound=1.0, **_form(name, jnp.bfloat16))[0]

    def trained(*given):
        out, pull = jax.vjp(call, *given)
        return pull(out)

    def launches(fn) -> dict:
        lowered = lowered_for(fn, args, 'sm90')
        return {found.name: found.launched for found in kernel_calls(lowered, unrun=True)
                if found.kind == 'mosaic_gpu'}

    forward, training = launches(call), launches(trained)
    assert set(training) - set(forward), (forward, training)
    assert len(set(training.values())) == 1 and None not in training.values(), training


@lowers('sm90')
def test_a_kimi_layers_training_kernels_keep_programs_every_process_states():
    """A bf16 Kimi delta attention layer's training step (its short conv, normalised queries and keys, and
    its recurrence on the template) lowered for an H100: each of its Mosaic GPU kernels' programs is one
    every process states (`kept_lowerings.hooked_program`), so a hooked launch of it is kept: each body its
    kernels inline a form keyed by its fields (the conv's taps split and its sums resized, the own pairs'
    bands, their blocks loaded, copied and inverted by thread). As functions local to their calls, their
    launches were keyed by none, lowered again in every process."""
    from kernel_compile import lowered_for

    from dew.nn import programs
    from dew.nn.kernels.templates import kept_lowerings

    layer = KimiDeltaAttention(emb_features=256, num_heads=2, head_dim=128, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, 256, 256), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)

    def trained(params, x):
        with generation.chosen(gated_delta_rule='mosaic_gpu', short_conv='mosaic_gpu'):
            return jax.grad(lambda p, v: jnp.sum(jnp.asarray(layer.apply(p, v), jnp.float32)),
                            argnums=(0, 1))(params, x)

    traces: list = []
    lowered_for(trained, (params, x), 'sm90', kept=traces)
    kernels = {str(equation.params.get("name_and_src_info", equation.params.get("name"))):
               equation.params["jaxprs"][0] if "jaxprs" in equation.params else equation.params["jaxpr"]
               for equation in programs.equations(traces[0].jaxpr.jaxpr)
               if equation.primitive in programs.NATIVE_KERNELS}
    local = [name for name, body in kernels.items() if not kept_lowerings.hooked_program(body)[1]]
    assert len(kernels) >= 4 and not local, local


def _step_certified(target: str, rows: int, *, packed: bool, op=None) -> list:
    """Qwen3.5-4B's gated delta net over `rows` rows of 12,288 tokens (`packed`: 17 documents a row) lowered
    for a compile-only `target` as a training step runs it (its gradient, certified as reverse mode runs it,
    `refusals.pulled`), through `op`'s certification where given (`tuning.KernelOp._certified` of its derived
    tiles), else through the call's route: the template's certifications it made and the configs it
    refused."""
    from dew.nn.kernels.generation import compile_only_gpus

    # Qwen3.5-4B's linear attention: 16 key heads and 32 value heads, each 128 wide.
    operands = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((rows, 12288, 16, 128), jnp.bfloat16), ((rows, 12288, 16, 128), jnp.bfloat16),
        ((rows, 12288, 32, 128), jnp.bfloat16), ((rows, 12288, 32), jnp.float32),
        ((rows, 12288, 32), jnp.bfloat16))]
    options = {'max_segments': 17 if packed else None, 'scale': None, 'delta': True, 'wide': False,
               'bound': 1.0, 'rounded': True}
    before = {id(certified) for certified in report.certifications()}
    with (refusals.scope(), generation.assumed(target), generation.chosen(gated_delta_rule='mosaic_gpu'),
          refusals.certifying(compile_only_gpus(target)[0])):
        # The template's rule called as the route's training product calls it, under reverse mode's
        # certification (`recurrence_chunk._per_product`'s `training`): `_route_loss` takes the rule itself.
        with refusals.pulled():
            if op is None:
                jax.jit(jax.grad(_route_loss(options), argnums=(0, 1, 2))).trace(*operands).lower(
                    lowering_platforms=('cuda',))
            else:
                bound = op.bind(*operands, None, bound=1.0, rounded=True)
                op._certified(bound, op.derived(bound, generation.gpu_target()))
        refused = [config for _, config, _ in refusals.refused_launches()]
    return [each for each in report.certifications()
            if id(each) not in before and each.op == type(op or template.MOSAIC).__name__], refused


def _reverse_walk_certified(op=None) -> list:
    """The 4B training step over its one 12,288-token row on a compile-only B200 (`_step_certified`)."""
    return _step_certified('sm100', 1, packed=False, op=op)


class OwnWalks(type(template.MOSAIC)):
    """The template with its walks derived on the device's own bundle (`own_walks`): a B200's reverse walk on
    tcgen05, its producer's ladder the one a certification walks."""

    def derived(self, ba, target):
        return own_walks(self, ba, target)


class PastItsTop(OwnWalks):
    """The template unstarted (no `Mosaic._started`), its ladders' first rung one that spills (its reverse
    walk's producer at 232 beside two resident programs, raised past their entry share of 128, its consumer
    left 24), its walks on the device's own bundle (`OwnWalks`)."""

    def _started(self, ba, tiles, target):
        return tiles

    def rungs(self, ba, config):
        from dew.nn.kernels.templates import resources

        yield template._limited(config, producers=resources.Producers((('recurrence_reverse', 232),)),
                                residents=config.residents, keys=mainloop.Keys())
        yield from super().rungs(ba, config)


def _certified_bodies(certified: list) -> dict[str, list]:
    """Each kernel's bodies `certified` compiled (each distinct module once, in order) with the binary its
    certification read of each, by the kernel's name."""
    found: dict[str, dict[str, object]] = collections.defaultdict(dict)
    for each in certified:
        for module, binary in each.kernels.values():
            found[binary.kernel].setdefault(module, binary)
    return {kernel: list(bodies.values()) for kernel, bodies in found.items()}


def assert_a_start_certifies_each_kernel_at_most_twice(certified: list) -> None:
    """Every kernel of a training step's start certified at most twice, the body it keeps unspilled: a
    launch spilling at its producer's least takes its consumers' statement's share next
    (`resources.stated_producer`), and a rung asked once is never asked again
    (`resources.Producers.stepped`)."""
    bodies = _certified_bodies(certified)
    assert bodies and all(len(found) <= 2 and not found[-1].refused for found in bodies.values()), bodies


@pytest.mark.parametrize('packed', [True, False], ids=['packed', 'one row'])
@pytest.mark.parametrize('target', ['sm103', 'sm90'])
def test_a_rows_walks_fill_the_device_or_take_a_program_a_pair(target, packed):
    """A gated delta net's training step over a 32,768-token row (16 key and 32 value heads of 128), traced
    as its GPU runs it: each states and reverse walk's launched grid (`mainloop.walk_lanes`). Packed, its
    documents unbounded (`max_segments` None: a sequence a chunk laid, 512), one wave of programs on one axis,
    each taking its turns of the pairs of a live sequence and a head's value block (`mainloop.lane_walks`):
    not a program a laid sequence, head and value block, which launched 65,536 programs to walk a few dozen
    documents' few thousand tiles, nor a lane of a tile's sequences, whose whole tiles left the rest of a
    wave idle. Unpacked, its one sequence's pairs fewer than a wave, a program a pair on the sequences' and
    tiles' own axes, which takes no turns."""
    from kernel_compile import lowered_for

    shape = jax.ShapeDtypeStruct
    length = 32768
    keyed = shape((1, length, 16, 128), jnp.bfloat16)
    operands = (keyed, keyed, shape((1, length, 32, 128), jnp.bfloat16), shape((1, length, 32), jnp.float32),
                shape((1, length, 32), jnp.bfloat16), shape((1, length), jnp.bool_))

    def step(q, k, v, g, beta, starts):
        out, final = recurrence_chunk.chunk_gated_delta_rule(
            q, k, v, g, beta, starts=starts if packed else None, max_segments=None)
        return out.astype(jnp.float32).sum() + final.sum()

    traced: list = []
    with refusals.scope():
        lowered_for(jax.grad(step, argnums=(0, 1, 2, 3, 4)), operands, target, kept=traced)
    with generation.assumed(target):
        multiprocessors = generation.gpu_target().multiprocessors
    # Each walk's grid, and the programs a wave of it holds: every multiprocessor at the residency its plan
    # compiled it at (`emission.resident_of`).
    grids = [(tuple(mesh.grid), tuple(mesh.grid_names), multiprocessors * emission.resident_of(eqn))
             for eqn in programs.equations(traced[0].jaxpr) if eqn.primitive.name == "mpmd_map"
             for mesh in eqn.params["meshes"] if "sequences" in (getattr(mesh, "grid_names", None) or ())]
    assert len(grids) == 2, grids
    if packed:
        assert all(grid == (wave,) and names == ("sequences",) for grid, names, wave in grids), grids
    else:
        assert all(names[:3] == ("sequences", "heads", "blocks") and grid[0] == 1
                   for grid, names, _ in grids), grids



@pytest.mark.parametrize('target', ['sm103', 'sm100'])
def test_a_walks_record_at_each_ring_depth_is_its_trace_there(target, monkeypatch):
    """A gated delta net's training call over a packed 32,768-token row (16 key and 32 value heads of 128,
    its documents unbounded): its walks as the plan records them at each depth of its states ring, replayed
    from a trace at one stage (`template.planned`, `Launch.deepened`), are as a trace at that depth records
    them: each walk's programs, the pairs its plan counts and its residency, which the depth moves
    (`mainloop.WalkGrid`). Replayed at the shallow trace's grid and pairs, a deeper ring holding a program
    fewer a multiprocessor counted a wave more than it runs (`template._waves`)."""
    shape = jax.ShapeDtypeStruct
    length = 32768
    keyed = shape((1, length, 16, 128), jnp.bfloat16)
    gates = shape((1, length, 32), jnp.float32), shape((1, length, 32), jnp.bfloat16)
    with refusals.scope(), generation.assumed(target):
        facts = template.Mosaic.launched()
        bound = template.MOSAIC.bind(keyed, keyed, shape((1, length, 32, 128), jnp.bfloat16), *gates, None,
                                     shape((1, length), jnp.bool_), max_segments=None, bound=1.0,
                                     rounded=True)
        tiles = template.MOSAIC.derived(bound, facts)

        def walks(stages: int) -> dict:
            at = dataclasses.replace(tiles, stages=stages)
            return {launch.name: (launch.programs, launch.walks, launch.resident)
                    for launch in template.MOSAIC.launches(bound, at, facts, backward=True)
                    if launch.name.split("__")[0] in mainloop.WALKS}

        depths = range(1, template._states_ring_limit(bound, tiles.chunk) + 1)
        replayed = {stages: walks(stages) for stages in depths}
        planned = template.planned
        # Each depth traced there, as a launch at it runs.
        monkeypatch.setattr(template, "planned",
                            lambda *args, target, **kwargs: planned(*args, target=None, **kwargs))
        traced = {stages: walks(stages) for stages in depths}
    assert replayed == traced, (replayed, traced)
    # Some depth moves a walk's residency, and with it its grid.
    assert len({found for at in traced.values() for found in at.values()}) > len(traced[1]), traced

def test_a_waves_walks_take_each_live_pair_once_and_as_many_chunks_as_each_other():
    """A wave's walk programs (`mainloop.lane_walks`) over a table of five live sequences of 9, 7, 4, 2 and 1
    chunks among empty ones, at three heads of two value blocks, seven programs: each pair of a live sequence
    and a tile walked once over them all, and every program's chunks within the longest sequence's of every
    other's (each turn of pairs a program's own place, from its far end every other turn). A lane of a
    tile's sequences each left a wave's every program past its whole tiles none."""
    chunks = jnp.asarray([4, 0, 9, 2, 0, 7, 1, 0], jnp.int32)
    zeros = jnp.zeros_like(chunks)
    table = mainloop.walks_table(zeros, chunks, jnp.arange(8, dtype=jnp.int32), zeros, zeros, zeros, zeros)
    tiles, programs = {"heads": 3, "blocks": 2}, 7

    def walked(sequence, tile):
        return int(sequence.row), int(sequence.chunks), (int(tile["heads"]), int(tile["blocks"]))

    def entry(at, column):
        return at.get()[column]

    taken, loads = [], []
    for lane in range(programs):
        walks = mainloop.lane_walks(table, jnp.int32(lane), programs, tiles, entry, walked)
        mine = [walks.at(k) for k in range(int(walks.total))]
        taken += [(row, tile) for row, _, tile in mine]
        loads.append(sum(count for _, count, _ in mine))
    assert sorted(taken) == sorted((row, (head, block)) for row in (0, 2, 3, 5, 6) for head in range(3)
                                   for block in range(2)), taken
    assert max(loads) - min(loads) <= 9, loads


@lowers('sm100')
@pytest.mark.parametrize('walks', ['derived', 'tcgen05'])
def test_a_b200_training_steps_start_certifies_each_kernel_at_most_twice(walks):
    """The 4B training step on a compile-only B200 (`_reverse_walk_certified`), its walks where its
    derivation takes them (`Mosaic.derived`) and on tcgen05 (`OwnWalks`): every kernel certified at most
    twice, none kept spilled; on tcgen05 its reverse walk, spilling at its least, starts at its consumers'
    statement's share (`Mosaic._started`) and holds there, its ladder's foot far below."""
    certified = _reverse_walk_certified(OwnWalks() if walks == 'tcgen05' else None)[0]
    if walks == 'tcgen05':
        assert certified[0].config.producers.of('recurrence_reverse') is not None, certified[0].config
    assert_a_start_certifies_each_kernel_at_most_twice(certified)


def _benchmark_start_certified(shape: str, target: str) -> list:
    """The certifications a training step of the scoreboard's `shape` (`tools/benchmark_recurrence`'s
    template arm, its forward and gradient) makes, lowered through its route for a compile-only `target` as
    reverse mode certifies it (`refusals.pulled`)."""
    from dew.nn.kernels.generation import compile_only_gpus

    bench = benchmark_recurrence
    arms, _, inputs, cotangents = bench.jax_parts(bench.SHAPES[shape], host=True)
    structs = tuple(jax.tree.map(lambda each: jax.ShapeDtypeStruct(np.shape(each), each.dtype),
                                 (cotangents, *inputs)))
    before = {id(each) for each in report.certifications()}
    with (refusals.scope(), generation.assumed(target), refusals.certifying(compile_only_gpus(target)[0]),
          refusals.pulled()):
        jax.jit(bench.forward_backward(arms['template'])).trace(*structs).lower(lowering_platforms=('cuda',))
    return [each for each in report.certifications() if id(each) not in before]


@lowers('sm90')
def test_an_h100s_ssd_training_start_plans_its_gated_local_backward_as_it_compiles():
    """Nemotron-H 4B's SSD training step (the scoreboard's: a row of 4,096 tokens, bf16) on a compile-only
    H100 through its route: its local backward, gating its values whole at an 80-wide value block beside the
    skip's sum, states the gate's fp32 tiles (`mainloop_backward._local_back_held`), so the plan it starts at
    holds and it is certified once, unspilled. Stated short of them, it planned two programs whose 128
    registers spilled 24 bytes, and was certified again at one."""
    certified = _benchmark_start_certified('nemotron-h-4b-ssd', 'sm90')
    found = _certified_bodies(certified)['recurrence_local_back']
    assert [binary.refused for binary in found] == [False], found


@lowers('sm90')
def test_a_launch_past_its_ladders_foot_is_certified_at_a_program_fewer():
    """Mamba-2's chunked recurrence at a small decoder's widths (8 heads of 16, a state of 32, 4 groups, bf16,
    its skip) on a compile-only H100, its query/key walk at 64-token chunks certified as a run's step
    certifies it: planned at three programs a multiprocessor, its consumers spilled at every rung of its
    producer's ladder, it holds at a program fewer and is kept unspilled. At three programs it raised
    Unfitted (row 6718). Its training call's own tiles take 128-token chunks there, whose walk holds from its
    first compile, no rung asked; at heads of 32 (tests/test_declared_cells_memory.py's guard's) its memories
    in two limbs (`mainloop.Call.limbed`, row 7877) plan the walk at two programs itself."""
    from dew.nn.kernels.generation import compile_only_gpus

    heads, width, state, groups = 8, 16, 32, 4
    shape = jax.ShapeDtypeStruct
    keyed = shape((2, 256, groups, state), jnp.bfloat16)
    valued = shape((2, 256, heads, width), jnp.bfloat16)
    vectors = shape((2, 256, heads), jnp.float32)
    tiles, name = mainloop.Tiles(16, 2, chunk=64), 'recurrence_query_key'
    before = {id(certified) for certified in report.certifications()}
    with (refusals.scope(), generation.assumed('sm90'), refusals.certifying(compile_only_gpus('sm90')[0]),
          refusals.pulled()):
        target = template.Mosaic.launched()
        # The rated scan's keywords as `recurrence_chunk.chunk` binds them.
        skip = shape((heads,), jnp.float32)
        bound = template.MOSAIC.bind(keyed, keyed, valued, vectors, vectors, skip=skip, delta=False,
                                     rounded=True, wide=True, scale=1.0)
        (planned,) = [launch for launch in template.MOSAIC.launches(bound, tiles, target, backward=True)
                      if launch.name == name]
        settled = template.MOSAIC._certified(bound, tiles, offered=lambda: None)
    walked = [each for each in report.certifications() if id(each) not in before and any(
        binary.kernel == name for _, binary in each.kernels.values())]
    assert planned.resident == 3 and walked, walked
    # Refused at three programs for its spill (row 6718's), not a refusal of another kind.
    assert any(binary.kernel == name and binary.spills > 0 for binary in walked[0].refused), walked
    # Rungs are certified one after another: the walk stops at the first that holds.
    held = [each.config.residents.of(name) for each in walked if not each.refused]
    assert held == [2] and settled == walked[-1].config, walked


@lowers('sm80')
def test_a_training_steps_gradient_lowers_after_one_certification_whatever_its_verdict():
    """The gated delta net's training step at its GPU flow's widths (tests/model_flows.py's Qwen3-Next-tiny: 2
    key heads and 4 value heads of 128, 2 rows of 256 tokens, bf16) on a compile-only A100: its gradient
    lowers, by the template or, where the template's tiles do not hold, the next kernel, and the template's
    start is one certification, as reverse mode runs it, whatever it answers: where no tiles held (its
    scores' backward past the registers a thread holds, row 6860), it certified tile after tile and raised
    Unfitted from inside the call (row 6816). Which route takes the call is the template's coverage (row
    6860), not this test's."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.generation import compile_only_gpus

    shape = jax.ShapeDtypeStruct
    qk, v = shape((2, 256, 2, 128), jnp.bfloat16), shape((2, 256, 4, 128), jnp.bfloat16)
    operands = Chunk(qk, qk, v, beta=shape((2, 256, 4), jnp.bfloat16), gate=shape((2, 256, 4), jnp.bfloat16),
                     log_a=shape((4,), jnp.float32), bias=shape((4,), jnp.float32))
    before = {id(certified) for certified in report.certifications()}
    # Lowered on the A100's compile-only devices: the next kernel the route takes is no Mosaic one.
    with refusals.scope(), refusals.certifying(compile_only_gpus('sm80')[0]):
        lowered_for(jax.grad(lambda given: jnp.sum(chunk(FORMED[0], given)[0].astype(jnp.float32))),
                    (operands,), 'sm80')
    # The training call's launch, certified as reverse mode runs it; its forward alone no step runs.
    certified = [each for each in report.certifications()
                 if id(each) not in before and each.op == type(template.MOSAIC).__name__]
    assert len(certified) == 1 and certified[0].pulled, certified


SERVED = """
import collections, json
from jax._src import monitoring
from dew.training.runtime import ready_process
import test_recurrence_mosaic as gate

served = collections.Counter()
monitoring.register_event_listener(lambda event, **_: served.update([event.rsplit("/", 1)[-1]])
                                   if "/dew/mosaic_gpu/lowerings/" in event else None)
ready_process()
"""
"""A fresh process's start as a run's (`ready_process`: its compilation cache and its kernels' lowerings kept
beside it), counting the kept lowerings' hits and misses (`served`): the lowering cache's processes' common
head."""


RUNG_LOWERED = SERVED + """
certified, refused = gate._reverse_walk_certified(gate.PastItsTop())
print(json.dumps({"served": dict(served), "kernels": [len(each.kernels) for each in certified],
                  "raised": [each.config.producers.of("recurrence_reverse") for each in certified],
                  "refused": [config.producers.of("recurrence_reverse") for config in refused],
                  "kept": bool(certified[-1].refused)}))
"""
"""A process configured as a run's (`SERVED`) certifying the 4B reverse walk from its producer's least
(`_reverse_walk_certified`, `PastItsTop`), where it spills and walks its ladder: the lowering cache's hits
and misses, each certification's kernels and its reverse walk's producer, the configs refused, and whether
its last was."""


@lowers('sm100')
def test_a_ladders_rung_reads_every_kernel_but_the_raised_one_from_the_lowering_cache(tmp_path):
    """In a process that keeps its lowerings as a run does (`RUNG_LOWERED`), the reverse walk's next
    rung lowers only the kernel its producer changed: every other kernel of the launch is the module it was
    at the floor (its identity, `launch_names.named`), read back from the lowerings a run keeps
    (`kept_lowerings.PallasLowerings`), whose key holds no caller metadata. Named by their launch's whole
    config, each rung lowered all nine of the launch's kernels again in Python. A rung that spills is
    refused, never the one kept: the template's that holds taken (`report.certified`)."""
    from process_support import fresh

    found = fresh(RUNG_LOWERED, cache_dir=tmp_path / "cache", platforms="cpu")
    assert found["raised"][1:] and found["raised"][-1] is not None, found
    assert found["served"].get("hit", 0) >= found["kernels"][-1] - 1, found
    assert 232 in found["refused"] and found["raised"][-1] != 232 and not found["kept"], found


SHARED_NAME = """
import dataclasses
import json

import jax
import jax.numpy as jnp
import test_recurrence_mosaic as gate
from kernel_compile import _device, lowered_for

from dew.nn.kernels import generation, tuning, verdict_store
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, kernel_names, refusals, report
from dew.nn.kernels.templates.recurrence import template

target = "sm90"
facts = generation.gpu_target(target)
device = _device(target).devices.flat[0]
# Two rungs of a training launch's producer ladder past its case's tiles (`_ladder`).
with generation.assumed(facts), refusals.scope():
    bound, rungs = next(
        (bound, rungs) for group in gate.GATE_GROUPS if group[2]
        for _, bound, tiles, _ in gate._cases(target, group)
        for launch in template.MOSAIC.launches(bound, tiles, facts, backward=True)
        if len(rungs := gate._ladder(bound, tiles, launch.name, facts)) == 2)
programs = []
with refusals.scope(), generation.assumed(facts), refusals.certifying(device):
    for rung in rungs:
        traced, shapes = template.MOSAIC.lowering(bound, rung)

        def program(*given, traced=traced):
            out, pullback = jax.vjp(traced, *given)
            return pullback(jax.tree.map(lambda leaf: jnp.ones(leaf.shape, leaf.dtype), out))

        programs.append(lowered_for(program, tuple(shapes), target))
    first, second = (set(report.kernel_modules(kernel_calls(program, unrun=True))) for program in programs)
    def spilling(executable):
        binary = next(binary for binary in assembled.binaries(executable)
                      if kernel_names.launch_name(binary.kernel, binary.launch) in first & second)
        return [dataclasses.replace(binary, spilled=8)]

    # The executable knows the body. Its lowered call identifies the rung that used it.
    found = report._misses_of(report._refused_binaries(programs[1], programs[1].compile(), spilling))
    report._held(found, programs[1])
    (identity, _), _, refused = found[0]
    where = report.verdict_target(device)
    keys = [report._verdict_key(identity, rung, refused.reverse, refused.provenance, where) for rung in rungs]
    verdicts = [verdict_store.stored_verdict(where, key) for key in keys]
print(json.dumps({"stored": [v is not None for v in verdicts],
                  "refused": [v is not None and any(b.refused for _, b in v.values()) for v in verdicts]}))
"""
"""Two rungs of one launch's producer ladder lowered for a compile-only H100 with certification on, the
second's program refusing a kernel whose name (its body's) the first rung's program shares (ptxas's measure
of its spills set, `Binary.spills`), and where each rung's verdict is stored and whether it refuses."""


@lowers("sm90")
def test_a_programs_refusal_is_stored_as_its_own_configs_verdict_whatever_body_name_it_shares(tmp_path):
    """A refusal of a program's compile is stored as the verdict of the config the program ran
    (`report._held`, its refusal's own launch and config), never another config's whose kernel shares the
    refused kernel's name: a rung's unchanged kernels keep their names along a ladder (`Mosaic.emitted`), so
    the name's first launch is another rung's, and a refusal stored there left the refused rung's acceptance
    standing, a later start taking it and compiling the program to refuse it again (row 6536)."""
    from process_support import fresh

    found = fresh(SHARED_NAME, cache_dir=tmp_path / "cache")
    assert found == {"stored": [False, True], "refused": [False, True]}


PROGRAM_LOWERED = SERVED + """
import jax, numpy as np
from dew.nn.kernels.generation import compile_only_gpus
# A step on one B200, compiled ahead for it: its program set on one compile-only device's mesh, as a trainer
# sets its step's (`jax.set_mesh`).
device = compile_only_gpus("sm100")[0]
mesh = jax.sharding.Mesh(np.array([device]), ("data",))
with jax.set_mesh(mesh):
    certified, _ = gate._reverse_walk_certified()
bodies = {kernel_hash for each in certified for kernel_hash, _ in each.kernels.values()}
print(json.dumps({"served": dict(served), "bodies": len(bodies)}))
"""
"""A process configured as a run's (`SERVED`) certifying the 4B reverse walk's training call and
lowering its program on one B200's mesh (`_reverse_walk_certified`): the lowering cache's hits and misses,
and the kernel bodies its certifications compiled."""


@lowers('sm100')
def test_a_program_on_one_gpu_reads_back_every_kernel_its_certification_lowered(tmp_path):
    """A training call certified on its own GPU and lowered in a program set on that one GPU's mesh
    (`PROGRAM_LOWERED`): each kernel body is lowered once in Python, by its certification on the program's
    mesh (`report._certifying_placement`), and the program reads it back from the lowering cache. On a mesh
    of its own, certification lowered the call's nine kernels to jaxprs of other abstract values, and the
    program lowered all nine again."""
    from process_support import fresh

    found = fresh(PROGRAM_LOWERED, cache_dir=tmp_path / "cache", platforms="cpu")
    assert found["served"].get("miss", 0) == found["bodies"], found


@functools.cache
def _cases(target: str, group: tuple) -> tuple:
    """The gate's `group`'s cases on `target` (`compiled_cases`, model alone): each `(label, bound, tiles,
    training)`."""
    return tuple((plan.case.name, plan.bound, plan.tiles, group[2])
                 for plan in compiled_cases(target, group, []))


def _ladder(bound, tiles, launch: str, facts) -> list:
    """`launch`'s producer ladder past a case's `tiles`: its first two raised configs (`Mosaic._raised`)."""
    rungs, rung = [], tiles
    while len(rungs) < 2 and (
            up := template.MOSAIC._raised(bound, rung, frozenset({launch}), facts)) is not None:
        rung = template._limited(rung, producers=up, residents=rung.residents, keys=rung.keys)
        rungs.append(rung)
    return rungs
