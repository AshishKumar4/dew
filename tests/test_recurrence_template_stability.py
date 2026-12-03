"""The recurrence template's stability on the path a call takes: its Mosaic GPU mainloop
(`template.mosaic_rule`, the template named to the selectors, `chunk_on('mosaic_gpu', ...)`), forward
and fast backward, over every form the stability suite holds (test_recurrence_stability's `SITES`: the gated
delta rule a decay a head and a key dimension, a write gate without the delta rule, the gated delta net's
formed gates and Mamba2's rated decay) under its regimes (`REGIMES`: decays near one and near zero, the
decay's bound, aligned keys with the write gate near one, resets on chunks' edges, saturated and spread gates,
long and fading memories, steep then mild decays), held as test_recurrence_stability holds the portable math:

- finite wherever the recurrence a token at a time in float64 is;
- check 1 (`assert_as_exact`): on par from float64 with its reference arm in the call's 16-bit dtype, its
  family's independent oracle (docs/design/testing.md): recorded fla-core where it runs the form (the delta
  rule with a decay; a write gate without it under a decay a head, fla's `chunk_simple_gla` on its keys
  gated, whose chunked state gradient takes the chunk's `q^T do` in one product as the template's does, 1.57
  times the token loop's distance, row 6755), the recurrence a token at a time where no fla release runs it,
  its distance from the portable math reported beside the verdict. Mamba2's rated
  decay runs under both forms (`forms_of`): the accurate ones held to the portable math, the fast ones, its
  16-bit numbers mamba_ssm's (`chunk_forward.prepared`), to the port of mamba_ssm's kernels, as recorded
  mamba_ssm holds them at the same inputs (test_mamba_ssd).

Natively on a GPU of a family the mainloop claims, in its GPU flow (tests/test_gpu_recurrence.py: interpreted,
one case's check 1 outran the CPU tier's hour); off one, the CPU interprets each form's forward on the regimes
that grow its tiles most for finiteness, and its fast backward's decay gradient under decays near zero. A form
or gradient the template refuses (`Mosaic.eligible`, `Mosaic.trains`) is checked refused and skipped, a
refusal and not numerical coverage (row 1968: the suite held only the portable arms)."""

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_sites import FAINT_CROSS, FLOOR_GATES, LEAVES, the_template_is_as_exact_as_fla
from generation_support import COMPILES_ON_CPU
from reference_error import FEWEST_SEEDS, assert_as_exact, widened, with_gradients
from test_recurrence_chunk import against_the_portable_math, chunk_on, draw, oracle, token_by_token
from test_recurrence_mosaic import NARROW, REFUSED, refuses_its_gradient, taken, template_call
from test_recurrence_stability import (
    GRADIENT_SEEDS,
    REGIMES,
    SEEDS,
    SITES,
    bf16,
    bounded,
    cotangents,
    restarting,
    stressed,
)

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk
from dew.nn.kernels.templates.recurrence import template

pytestmark = pytest.mark.kernel

HOOKS = SITES['scalar delta']
"""The template's default call: the gated delta rule, a decay a head."""

def forms_of(hooks) -> tuple[str | None, ...]:
    """The run's forms a form's checks run under: the rated scan's fast and accurate both, whose numbers
    differ (mamba_ssm's rounding, `chunk_forward.prepared`, and three fp32 parts); the accurate ones for a
    form whose queries and keys its l2 norm widens, an fp32 call, whose fast numbers take its operands in two
    bf16 parts past TF32's bits (`mainloop.FAST_PARTS`), held to recorded fla-core's TF32 by
    test_recurrence_mosaic and not to an fp32 arm (the gated net's final memory 42 to 52 times its fp32 port's
    distance from float64, interpreted and on an H100, row 3962); any other form's the run's own (None), which
    its numbers do not read."""
    if hooks.rated:
        return ('fast', 'accurate')
    return ('accurate',) if hooks.l2norm else (None,)


CASES = [(name, regime, product, forms) for name in SITES for forms in forms_of(SITES[name])
         for regime in REGIMES for product in ('forward', 'gradient')]
"""Every form's regimes, forward and gradient, under each of its forms: the GPU flow's alone
(tests/test_gpu_recurrence.py)."""

INTERPRETED = ('aligned keys', 'decays near zero')
"""The regimes the CPU interprets each form's forward under: where the template's tiles grow most, the
inverse's fp16 doubling (aligned keys, the write gate near one) and its pairs' clip (`algebra.between`'s
and `algebra.decay`'s, zero from a wholes' difference of -127) over chunks spanning tens of e-folds."""

FINITE_SEEDS = 2
"""The first draws a site holds finite wherever the float64 truth is (`assert_finite`), before its check 1."""


@functools.cache
def _jitted(fn):
    return jax.jit(fn)


def assert_finite(fn, truth, operands, regime: str) -> None:
    """`fn`'s leaves finite wherever the float64 truth's are, on `operands`, each jitted once by function
    (`_jitted`, so draws passing the same function share one compile instead of recompiling every draw, row
    12151)."""
    mine = jax.tree.leaves((fn if hasattr(fn, 'lower') else _jitted(fn))(*operands))
    with jax.enable_x64(new_val=True):
        exact = jax.tree.leaves((truth if hasattr(truth, 'lower') else _jitted(truth))(*widened(operands)))
    for ours, theirs in zip(mine, exact, strict=True):
        finite = np.isfinite(np.asarray(theirs))
        assert np.all(np.isfinite(np.asarray(ours, np.float64))[finite]), (
            f'{regime}: not finite where float64 is')


def reference_arm(hooks, forms: str | None, **bound):
    """The arm the template is held against for a form under `forms`, each in the call's 16-bit dtype, its
    family's oracle under the run's numerics (`oracle`): the fla port for the delta rule (the gated delta
    net's formed gates; with a decay on its operands as given, recorded fla-core, `fla_recorded`); for the
    rated scan the port of mamba_ssm's kernels under the fast forms (its numbers mamba_ssm's); the
    recurrence a token at a time, in fp32 with its output in the call's dtype, where no release computes the
    call's numbers, the rated scan's under the accurate forms among them (row 6797: Dew's own chunk math is
    never a cell's reference, testing.md). `bound` is a chunked arm's (`bounded`): the recurrence reads its
    documents' starts a token at a time."""
    upstream = oracle(hooks, jnp.bfloat16)
    if upstream == 'fla':
        return functools.partial(chunk_on, 'fla', hooks, **bound)
    if upstream is None or forms != 'fast':
        return functools.partial(token_by_token, hooks)
    return functools.partial(chunk_on, 'pallas', hooks, **bound)


def fla_recorded(hooks) -> bool:
    """Whether a form's reference is recorded fla-core (`fla_sites`): the delta rule with a decay, or a write
    gate without it under a decay a head (`chunk_simple_gla` on its keys gated), on its operands as given, no
    gates formed in the rule."""
    held = (hooks.delta and hooks.decay != 'none') or (hooks.write_gate and hooks.decay == 'scalar')
    return held and hooks.gates is None and not hooks.rated


@contextlib.contextmanager
def under(forms: str | None):
    """The run's numerics under `forms`, the run's own where None; the fast forms at the default product
    precision they round at (`rounds_products`; the suite's lanes configure 'highest')."""
    numerics = generation.numerics()
    with (generation.run_precision(numerics if forms is None else dataclasses.replace(numerics, forms=forms)),
          jax.default_matmul_precision('default') if forms == 'fast' else contextlib.nullcontext()):
        yield


def template_trains(operands: Chunk, hooks) -> bool:
    """Whether the template's fast backward takes a gradient over `operands` under `hooks` on the device its
    launches run for (`Mosaic.trains`)."""
    return template.MOSAIC.trains(template_call(operands, hooks), template.Mosaic.launched())


def runs(fn, hooks, operands: Chunk, drawn, product: str) -> bool:
    """Whether the template runs the case `fn` traces over `drawn`: a form it does not take (`taken`), or a
    gradient its fast backward does not (`Mosaic.trains`: an fp32 call's, a decay a key dimension's, or one
    whose launches the device does not hold), checked refused as `fn` traces, where it does not."""
    if not taken(operands, hooks):
        with pytest.raises(REFUSED):
            jax.eval_shape(fn, *drawn)
        return False
    if product == 'gradient' and not template_trains(operands, hooks):
        refuses_its_gradient(fn, *drawn)
        return False
    return True


RESTARTED = 'resets on chunk edges'
"""The one regime whose arms are its own (`_arms`): its documents restart on chunk edges (`restarting`), its
chunked arms bounded by them (`bounded`)."""


def _arms_regime(regime: str) -> str:
    """The regime `_arms` builds a case's arms for: `RESTARTED`'s own, else the first other, every other
    regime's arms alike, so a form's regimes of one shape trace its arms once."""
    return regime if regime == RESTARTED else next(other for other in REGIMES if other != RESTARTED)


@functools.cache
def _arms(name: str, regime: str, product: str, forms: str) -> tuple:
    """A case's arms (`the_template_stays_finite_and_on_par_where_chunked_forms_break`'s) at an arms regime
    (`_arms_regime`, the cache's key): the template's, its reference arm, the recurrence a token at a time
    and the portable math's, their gradients' where `product` is, where each case built and traced its own
    (the GPU tier's 120 traces of the template's at assert_finite; row 7377: keyed on the case's regime,
    each regime built its own)."""
    hooks = SITES[name]
    mosaic, portable = (functools.partial(chunk_on, kernel, hooks, **bounded(regime))
                        for kernel in ('mosaic_gpu', 'xla'))
    exact = functools.partial(token_by_token, hooks)
    with under(forms):
        reference = reference_arm(hooks, forms, **bounded(regime))
    if product == 'gradient':
        return tuple(with_gradients(restarting(fn, regime)) for fn in (mosaic, reference, exact, portable))
    return mosaic, reference, exact, portable


def the_template_stays_finite_and_on_par_where_chunked_forms_break(name, regime, product, forms):
    """Each form's 16-bit forward through the template, or its forward and gradient, under `forms`
    (`forms_of`), finite and on par with its reference arm's from float64 over every declared seed (check 1,
    which refuses any non-finite leaf on every draw using the prepared executables); a form or gradient it
    refuses is checked refused and skipped."""
    hooks = SITES[name]
    if product == 'forward':
        seeds = SEEDS[name, regime]

        def draws(seed):
            return (bf16(stressed(hooks, regime, seed)[0], hooks),)
    else:
        seeds = GRADIENT_SEEDS[name, regime]

        def draws(seed):
            operands, (out, final) = cotangents(hooks, regime, seed)
            return bf16(operands, hooks), (out.astype(jnp.bfloat16), final)

    import tier_wire

    # Drawn before its site on the host's CPU, then held as NumPy's: a GPU tier's prepare runs no program on
    # its compile-only device, and drawn there it left every site of the case unprepared (rows 8054,
    # 11010); the refusal probed outside the host's context, as the run's device plans the call (row 12003:
    # probed within it, a native run's template planned for the CPU's interpreted target).
    with jax.default_device(jax.devices("cpu")[0]):
        operands, drawn = jax.device_get((restarting(lambda given: given, regime)(draws(0)[0]), draws(0)))
    mosaic = _arms(name, _arms_regime(regime), 'forward', forms)[0]
    dew, reference, truth, portable = _arms(name, _arms_regime(regime), product, forms)
    with under(forms):
        if not runs(dew, hooks, operands, drawn, product):
            pytest.skip(f"the template refuses {name}'s {product}: a refusal, not numerical coverage")
        # A site a form: a name's accurate and fast forms' sites under one label left the second's truths
        # replacing the first's in a GPU tier's store, every case unprepared and its run red (rows 11010,
        # 12254).
        label = f'the template, {name} under {regime}, its {product}'
        label = label if forms is None else f'{label} ({forms} forms)'
        # Check 1 (`assert_as_exact` and `the_template_is_as_exact_as_fla`) refuses any non-finite leaf on
        # every draw using the prepared executables; a duplicate `assert_finite` pre-pass outside check 1
        # compiled unprepared on held GPUs (480 s on A100, 562 s on H100). The distance against the portable
        # math runs outside its sites, skipped during a GPU tier's prepare.
        preparing = tier_wire.preparing()
        if fla_recorded(hooks):
            the_template_is_as_exact_as_fla(mosaic, f"stability/{name}/{regime}/{product}",
                                            ('out', 'final') if product == 'forward' else LEAVES, label)
            return
        if not preparing and oracle(hooks, jnp.bfloat16) is None and (distance := against_the_portable_math(
                label, dew, portable, draws, truth, FEWEST_SEEDS)) is not None:
            print(f"{label}: its distance against the portable math's: {distance}", flush=True)
        assert_as_exact(dew, reference, draws, label, seeds=seeds, truth_fn=truth)


@pytest.mark.parametrize('forms', forms_of(SITES['rated']))
def test_a_ragged_chunks_last_real_write_holds_the_final_memory_interpreted(forms):
    """The rated scan's 16-bit forward through the template under the decay bound and `forms`, interpreted
    off a GPU, on par from float64 over check 1's fewest draws with its reference arm (`reference_arm`): the
    port of mamba_ssm's kernels under the fast forms, whose numbers the template's then are, the recurrence
    a token at a time under the accurate ones. Its rows end in a ragged chunk (70 tokens), and
    its last real token's write, which weighs most under a steep decay, is held outside the product as the
    portable math peels it; the padded last slot's put the final memory 2.0 times the portable math's
    distance, interpreted and on an H100."""
    hooks = SITES['rated']
    with under(forms):
        assert_as_exact(functools.partial(chunk_on, 'mosaic_gpu', hooks), reference_arm(hooks, forms),
                        lambda seed: (bf16(stressed(hooks, 'the decay bound', seed)[0], hooks),),
                        f'the template, rated under the decay bound, its forward ({forms} forms)',
                        seeds=FEWEST_SEEDS, truth_fn=functools.partial(token_by_token, hooks))


@pytest.mark.parametrize('forms', forms_of(SITES['rated']))
def test_an_fp32_rated_scan_through_the_template_stays_finite_interpreted(forms):
    """The rated scan's fp32 forward through the template under `forms`, interpreted off a GPU, finite
    wherever the float64 recurrence's is: its skip added after the walk where the template holds no 16-bit
    values (an fp32 call's two parts under the fast forms; fused there, its output launch failed the gated
    keys' check)."""
    hooks = SITES['rated']
    mosaic = functools.partial(chunk_on, 'mosaic_gpu', hooks)
    drawn = stressed(hooks, 'the decay bound', 0)
    with under(forms):
        assert runs(mosaic, hooks, drawn[0], drawn, 'forward')
        assert_finite(jax.jit(mosaic), jax.jit(functools.partial(token_by_token, hooks)), drawn,
                      'the decay bound')


CHECK1_SHARDS = {
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[gated-aligned_keys-accurate]":
        {"seeds": 128, "per_task": 32},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[scalar_delta-decays_near_zero]":
        {"seeds": 64, "per_task": 32},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[vector_delta-decays_near_zero]":
        {"seeds": 64, "per_task": 16},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[scalar_write-decays_near_zero]":
        {"seeds": 64, "per_task": 32},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[gated-decays_near_zero-accurate]":
        {"seeds": 128, "per_task": 32},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[rated-decays_near_zero-fast]":
        {"seeds": 256, "per_task": 64},
    "test_each_form_the_template_takes_stays_finite_and_on_par_interpreted[rated-decays_near_zero-accurate]":
        {"seeds": 256, "per_task": 64},
}
"""The interpreted forwards whose check-1 seeds run as map tasks, by node id, a literal the CI plan reads as
it reads a mark's (tools/armada/ci.py): their seeds and a task's share (`interpreted_cases`)."""


def interpreted_cases(test):
    """`test` parametrized by `CASES`' forwards under the regimes the CPU interprets (`INTERPRETED`), each
    marked to run its seeds as map tasks where `CHECK1_SHARDS` names its node, by `test`'s own name: a form
    or regime `SITES`, `forms_of` or `INTERPRETED` adds reaches the CPU cell (rows 9716, 11837)."""
    cases = []
    for name, regime, product, forms in CASES:
        if product != 'forward' or regime not in INTERPRETED:
            continue
        ident = '-'.join(part.replace(' ', '_') for part in (name, regime, forms) if part is not None)
        held = CHECK1_SHARDS.get(f"{test.__name__}[{ident}]")
        cases.append(pytest.param(name, regime, forms, id=ident,
                                  marks=[pytest.mark.check1_shards(**held)] if held else []))
    return pytest.mark.parametrize(('name', 'regime', 'forms'), cases)(test)


@interpreted_cases
def test_each_form_the_template_takes_stays_finite_and_on_par_interpreted(name, regime, forms):
    """Each form's 16-bit forward through the template, interpreted off a GPU under the regimes that grow its
    tiles most, held as its GPU flow cell is: finite, and its output and final memory on par from float64
    with its reference arm. Held finite alone, a write gate without the delta rule rounded as the SSD is
    (`recurrence_chunk.chunk_rounding`) put its final memory 2.1e4 times the portable math's distance from
    float64 unseen off a GPU (row 3962). Whole, the cells took 27 to 151 s (Kimi delta attention's aligned
    keys 128, the rated scan's decays near zero under the accurate forms 151, stab-case at d51a2d2cf): a site
    each, sharded over the most seeds a cell declares, eight draws a task, where every cell's 64 a task
    took 966.6 s, Kimi delta attention's decays near zero 329 of it (train 625's CI, armada job
    20261105212801-7b615468), and a cell's sixteen 638 s, past a train's bound (train de27b8e32's CI, row
    7458)."""
    the_template_stays_finite_and_on_par_where_chunked_forms_break(name, regime, 'forward', forms)


ORDINARY = tuple(regime for regime, (_, tokens) in REGIMES.items()
                 if tokens is None and regime not in INTERPRETED)
"""The regimes of a draw's own tokens beside `INTERPRETED`'s, which the CPU interprets each form's forward
under too (`test_each_form_the_template_takes_stays_on_par_in_its_ordinary_regimes_interpreted`):
a long sequence's and a fading memory's (`LONG` tokens) and decays near zero's (`NEAR_ZERO`) are past a task
interpreted, and their gradients everywhere, which the GPU tier runs whole (tests/test_gpu_recurrence.py's
`STRESS`, row 5461's ruling)."""


SHARDED_ORDINARY = (('vector delta', 'resets on chunk edges'), ('vector delta', 'the decay bound'),
                    ('rated', 'resets on chunk edges'), ('gated', 'resets on chunk edges'),
                    ('scalar delta', 'resets on chunk edges'), ('gated', 'saturated gates'),
                    ('gated', 'spread gates'), ('vector delta', 'saturated gates'))
"""The ordinary regimes' cases past a task whole, each a check-1 site of its own recorded seeds over map
tasks: Kimi delta attention's 32 seeds of 23 interpreted chunks (its 18 documents laid apart) at 10 s a draw
(16 before its unit queries' recording, M-JS-233), and its 64 seeds under the decay bound at 2.2 s (179 and
146 s whole at CI's rate, train of 2026-11-14 05:20Z); the rated scan's 64 seeds under resets on chunk
edges, each of its forms (121 s whole under the accurate ones, train 861's CI); the gated delta net's 32
there (130 to 143 s whole, tests/test_durations.json at dc7ebf822, row 10861); the gated delta net with a
decay a head, its 32 draws there (125 s whole, train 1196's CI, row 11974); the gated delta net's 128
under saturated gates and under spread gates, the accurate forms' (186 and 141 s whole, main's
tests/test_durations.json at fc1a40b63, row 12442); and Kimi delta attention's 32 recorded seeds under
saturated gates (its fla recording's, `the_template_is_as_exact_as_fla`; 131 s whole, train 1286's CI, row
12969). Their marks are literal parameters (`pytest.param`), as the plan reads a site's from the source."""


@pytest.mark.parametrize(('name', 'regime', 'forms'), [
    *((name, regime, forms) for name, regime, product, forms in CASES
      if product == 'forward' and regime in ORDINARY and (name, regime) not in SHARDED_ORDINARY),
    pytest.param('vector delta', 'resets on chunk edges', None, id='vector_delta-resets_on_chunk_edges',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8)),
    pytest.param('vector delta', 'the decay bound', None, id='vector_delta-the_decay_bound',
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param('rated', 'resets on chunk edges', 'fast', id='rated-resets_on_chunk_edges-fast',
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param('rated', 'resets on chunk edges', 'accurate', id='rated-resets_on_chunk_edges-accurate',
                 marks=pytest.mark.check1_shards(seeds=64, per_task=32)),
    pytest.param('gated', 'resets on chunk edges', 'accurate', id='gated-resets_on_chunk_edges-accurate',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=16)),
    pytest.param('scalar delta', 'resets on chunk edges', None, id='scalar_delta-resets_on_chunk_edges',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=16)),
    pytest.param('gated', 'saturated gates', 'accurate', id='gated-saturated_gates-accurate',
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param('gated', 'spread gates', 'accurate', id='gated-spread_gates-accurate',
                 marks=pytest.mark.check1_shards(seeds=128, per_task=32)),
    pytest.param('vector delta', 'saturated gates', None, id='vector_delta-saturated_gates',
                 marks=pytest.mark.check1_shards(seeds=32, per_task=8))])
def test_each_form_the_template_takes_stays_on_par_in_its_ordinary_regimes_interpreted(name, regime, forms):
    """`test_each_form_the_template_takes_stays_finite_and_on_par_interpreted` under the regimes of a draw's
    own tokens (`ORDINARY`): the CPU twin of each form's forward cell of the GPU tier's, each case a test of
    its own seeds, those past a task sharded apart (`SHARDED_ORDINARY`). Sharded together over the most seeds
    a case declares, every map task set up all 36 cases and drew each one's second stage past its own seeds
    whatever its first decided: 590 of a 714 s task's seconds drawing (train of 2026-11-14 05:20Z)."""
    the_template_stays_finite_and_on_par_where_chunked_forms_break(name, regime, 'forward', forms)


def compiled_gradient(hooks, name: str) -> list[dict]:
    """The template's bf16 gradient under `hooks` at the suite's narrow widths, compiled for a compile-only
    H100 as a start compiles it (`kernel_compile.compile_mosaic_kernels`: each launch's derived config
    certified as it traces, `report.certified`), its records."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels

    operands, (d_out, d_final) = cotangents(hooks, 'decays near one', 0)
    operands = bf16(operands, hooks)

    def loss(operands):
        out, final = chunk_on('mosaic_gpu', hooks, operands)
        return jnp.sum(out * d_out) + jnp.sum(final * d_final)

    def call():
        return jax.grad(loss), (jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), operands),)

    return compile_mosaic_kernels([KernelCase(name, call)], 'sm90')


def kimis_unit_keys_under_tiny_gates_at_the_floor_are_as_exact_as_fla():
    """Kimi delta attention's 16-bit gradient through the template under decays at its floor and write gates
    down to 2^-60 (fla_sites' `FLOOR_GATES`): its output, final memory and every operand's gradient on par
    with recorded fla-core's from float64 (check 1, 512 seeds), run natively in `test_gpu_recurrence`
    (interpreted off a GPU at 3 draws a task took 171 CI tasks / ~14.6 CPU-h, row 8835)."""
    mosaic = _arms('vector delta', 'the decay bound', 'forward', None)[0]
    the_template_is_as_exact_as_fla(mosaic, FLOOR_GATES, LEAVES,
                                    'the template, Kimi delta attention under tiny gates at the floor')


@COMPILES_ON_CPU
def test_kimis_unit_keys_under_tiny_gates_at_the_floor_stays_finite_interpreted():
    """Kimi delta attention's 16-bit gradient under `FLOOR_GATES`, interpreted off a GPU on `FINITE_SEEDS`
    draws: every leaf finite wherever float64 is (its 512-seed check 1 runs natively in
    `test_gpu_recurrence.template_stability_cells`)."""
    from fla_sites import chunk_of, sites

    site = sites()[FLOOR_GATES]
    mosaic = with_gradients(_arms('vector delta', 'the decay bound', 'forward', None)[0])
    truth = with_gradients(functools.partial(token_by_token, site.hooks))
    for seed in range(FINITE_SEEDS):
        assert_finite(mosaic, truth, chunk_of(site.arrays(seed)), FLOOR_GATES)


@COMPILES_ON_CPU
# A draw a task: two took 125 to 151 s (jsf-b22-a at 3c408b8a5, row 12442).
@pytest.mark.check1_shards(seeds=8, per_task=1)
def test_kimis_faint_cross_terms_are_as_exact_as_fla_interpreted():
    """Kimi delta attention's 16-bit gradient through the template, interpreted, over one key under faint
    write gates beside large ones and no decay (fla_sites' `FAINT_CROSS`): its output, final memory and
    every operand's gradient on par with recorded fla-core's from float64 (check 1). A token's own scores
    pair taken out of the log decay's terms after they were summed in fp32 lost the faint cross term
    beside it (base review 29b07fb60 F1, row 7906), which a cell held bitwise outside the gate (row 8569)."""
    mosaic = _arms('vector delta', 'the decay bound', 'forward', None)[0]
    the_template_is_as_exact_as_fla(mosaic, FAINT_CROSS, LEAVES,
                                    'the template, Kimi delta attention under faint cross terms')


@COMPILES_ON_CPU
def test_a_gradients_kernels_are_each_certified_as_its_program_lowers():
    """The gated delta net's bf16 gradient compiled for a compile-only H100 as a start compiles it
    (`compiled_gradient`): every Mosaic GPU kernel its program runs, its training forward's and its fast
    backward's, is one certification compiled alone, its launch certified as reverse mode runs it
    (`report.pulled`), so a spilling kernel of it refuses its config there, not in a retrace of the whole
    program (row 5905)."""
    record, = compiled_gradient(SITES['gated'], 'the gated delta net gradient')
    assert record["modules"] and set(record["modules"]) <= set(record["certified"]), record


@COMPILES_ON_CPU
def test_the_narrow_gated_delta_gradient_compiles_for_an_h100():
    """The gated delta rule's bf16 gradient at the suite's narrow widths (16-wide keys, 8-wide values, its
    gradient arms' heads), compiled for an H100 on this CPU (`compiled_gradient`) with no kernel failing: its
    values' backward, 8 programs a multiprocessor at its model, launched each thread at 32 registers, under
    the 34 its 16-column warpgroup MMAs assemble at (`Issuer.entry_floor`, M-JS-63)."""
    from kernel_compile import mosaic_failures

    assert mosaic_failures(compiled_gradient(HOOKS, 'the narrow gated delta gradient')) == []


def test_an_own_score_past_fp32s_range_reads_as_it_is():
    """Under a decay a key dimension a token's own score past fp32's range is `+inf` in the output, as the
    recurrence gives it, and every other entry is what its zero queries make it: one chunk of one head, unit
    decays, the queries and keys zero but one channel of token 1's, `2^64` each, so the token's own score is
    `2^128`; every write gate `2^-64` and value `2^64`, every corrected value one. The intra walk's read once
    placed each sub-chunk's own scores on its diagonal by a product against a shifted identity, `+inf` times
    the identity's zeros a NaN in token 1's column 0, which the causal mask keeps: its output was NaN."""
    length, width = 64, 64
    big = 2.0 ** 64
    keys = jnp.zeros((1, length, 1, width), jnp.bfloat16).at[0, 1, 0, 0].set(big)
    values = jnp.full((1, length, 1, width), big, jnp.bfloat16)
    decay = jnp.zeros((1, length, 1, width), jnp.float32)
    gates = jnp.full((1, length, 1), 2.0 ** -64, jnp.bfloat16)
    out, final = template.mosaic_rule(keys, keys, values, decay, gates, tiles=NARROW, scale=1.0)
    expected = jnp.zeros(out.shape, jnp.float32).at[0, 1].set(jnp.inf)
    np.testing.assert_array_equal(np.asarray(out, np.float32), np.asarray(expected))
    assert np.isfinite(np.asarray(final)).all()


def faint_read(length: int, width: int, read: float = 2.0 ** 100, value: float = 2.0 ** 60) -> tuple:
    """A read erase's operands at its range's edge: token 1 reads `read` along channel 0, which its decay
    takes by `2^-60`, token 0 writes `value` to value column 0, the first two tokens' write gates one:
    `(reads, values, write gates, log decays)` fp32."""
    reads = np.zeros((1, length, 1, width), np.float32)
    reads[0, 1, 0, 0] = read
    values = np.zeros_like(reads)
    values[0, 0, 0, 0] = value
    beta = np.zeros((1, length, 1), np.float32)
    beta[0, :2] = 1.0
    decay = np.zeros_like(reads)
    decay[0, 1, 0, 0] = -60 * np.log(2.0)
    return reads, values, beta, decay


def faint_read_call(length: int, width: int):
    """`faint_read`'s read erase, its keys and queries, and its call `(q, k, v, r) -> output` on `kernel` (the
    delta rule's, `chunk_on`) under a decay a key dimension, its reads undeclared (`Hooks.unit_reads`): token
    0 writes `2^60` along a key whose channel 0 is `2^-100`, token 1 decays channel 0 by `2^-60`, reads
    `2^100` along it and writes along channel 2, which its query reads."""
    unit = np.eye(width, dtype=np.float32)
    keys = np.zeros((1, length, 1, width), np.float32)
    keys[0, 0, 0], keys[0, 1, 0] = 2.0 ** -100 * unit[0] + unit[1], unit[2]
    queries = np.zeros_like(keys)
    queries[0, 1, 0] = unit[2]
    reads, values, beta, decay = faint_read(length, width)
    hooks = recurrence.Hooks(decay='vector', erase='read', scale=1.0)

    def run(kernel, q, k, v, r):
        operands = Chunk(q, k, v, log_decay=jnp.asarray(decay), beta=jnp.asarray(beta, jnp.bfloat16),
                         erase_read=r)
        return chunk_on(kernel, hooks, operands)[0]

    return tuple(jnp.asarray(x, jnp.bfloat16) for x in (queries, keys, values, reads)), run


def test_a_read_past_its_keys_range_takes_the_portable_math_which_keeps_its_gradient():
    """A read erase whose reads no hook declares at most one in size (`Hooks.unit_reads`) takes the portable
    math, the template handing it over where a call names it: its own pairs hold every factor at most one,
    which an unbounded read breaks (heads review of 675cd1ecc, 5b2aba881 and 4ab0cbdd1: folded into the key
    before the read its pair rounded to zero; in their transpose a pairs' gradient of `-2^60` times the read
    `2^100` was `-2^160` before its decay, the gradient nonfinite). On the portable math (`faint_read_call`)
    token 1's output in value column 0 moves `-2^100` times token 0's key's channel 0, every gradient finite.
    The portable math's forward loses that faint pair itself, `2^-100` decayed by `2^-60` (row 12888)."""
    length, width = 64, 32
    operands, run = faint_read_call(length, width)
    d_out = jnp.zeros((1, length, 1, width), jnp.bfloat16).at[0, 1, 0, 0].set(1.0)
    with generation.assumed("sm90", interpreted=True), generation.routes() as found:
        _, pull = jax.vjp(functools.partial(run, 'mosaic_gpu'), *operands)
        grads = pull(d_out)
    assert {route.kernel for route in found if route.choice == generation.Choice.GATED_DELTA_RULE} == {'xla'}
    assert all(np.isfinite(np.asarray(grad, np.float32)).all() for grad in grads)
    assert float(grads[1][0, 0, 0, 0]) == -(2.0 ** 100)


def test_a_key_decays_own_pairs_gradient_near_fp32s_range_is_finite_where_the_recurrences_is():
    """A read erase of unit reads (`Hooks.unit_reads`) under a decay a key dimension on the template, its
    cotangents near fp32's largest: token 0 writes `2^127` to value column 0 along channel 1, token 1 decays
    channel 0 by `2^-60`, reads `-1` along it and writes along channel 2, its query `(3/4)` on channel 0 and
    `(5/8)` on 2, its output's column 0 gradient `3/2`. Token 0's key's channel 0 takes the scores' term and
    the system's, `(18/16) 2^127` and `(15/16) 2^127`, both decayed by `2^-60`: `(33/16) 2^67`. The own pairs'
    transpose summed the two before the decay, `2^128` past fp32's range, the gradient `+inf`
    (`algebra.key_diagonal_pairs_back`; head review of a84db53d5)."""
    length, width = 64, 32
    unit = np.eye(width, dtype=np.float32)
    keys = np.zeros((1, length, 1, width), np.float32)
    keys[0, 0, 0], keys[0, 1, 0] = unit[1], unit[2]
    queries = np.zeros_like(keys)
    queries[0, 1, 0] = 0.75 * unit[0] + 0.625 * unit[2]
    reads, values, beta, decay = faint_read(length, width, read=-1.0, value=2.0 ** 127)
    hooks = recurrence.Hooks(decay='vector', erase='read', unit_reads=True, scale=1.0)
    d_out = jnp.zeros((1, length, 1, width), jnp.bfloat16).at[0, 1, 0, 0].set(1.5)

    def run(q, k, v, r):
        return chunk_on('mosaic_gpu', hooks, Chunk(q, k, v, log_decay=jnp.asarray(decay),
                                                   beta=jnp.asarray(beta, jnp.bfloat16), erase_read=r))[0]

    with generation.assumed("sm90", interpreted=True):
        _, pull = jax.vjp(run, *(jnp.asarray(x, jnp.bfloat16) for x in (queries, keys, values, reads)))
        grads = pull(d_out)
    assert all(np.isfinite(np.asarray(grad, np.float32)).all() for grad in grads)
    assert float(grads[1][0, 0, 0, 0]) == 33 / 16 * 2.0 ** 67


def test_the_templates_scaled_read_reaches_float32s_largest_without_overflowing():
    """The template's initial memory's gradient where the queries' reads of the output's gradient sum to
    `2 - 2^-23` and the read's scale is `2^127`: fp32's largest, exactly, as the walk's unsplit read sums it.
    A coarse read term (`mainloop_backward._coarse_read_issue`) rounded that sum to 2 before the scale and
    gave inf (row 15206); the portable math scales its queries first and is not finite here."""
    hooks = recurrence.Hooks(decay='scalar', delta=False, scale=2.0 ** 127)
    (given,) = draw(hooks, packed=False, seed=0, length=64, rows=1)
    query = np.zeros(given.query.shape, np.float32)
    out_grad = np.zeros(given.value.shape, np.float32)
    # Token 8 anchors the reads' column at 32; the others' products are 8, 2, -8 and -2^-23.
    for token, read, grad in ((0, 8., 1.), (16, 2., 1.), (32, -16., .5), (48, -1., 2. ** -23), (8, 0., 32.)):
        query[0, token, 0, 0] = read
        out_grad[0, token, :, 0] = grad
    given = dataclasses.replace(given, query=jnp.asarray(query, jnp.bfloat16), starts=None,
                                key=jnp.zeros(given.key.shape, jnp.bfloat16),
                                value=jnp.zeros(given.value.shape, jnp.bfloat16),
                                log_decay=jnp.zeros_like(given.log_decay), state=jnp.zeros_like(given.state))

    def read(state):
        out, _ = chunk_on('mosaic_gpu', hooks, dataclasses.replace(given, state=state), chunk_size=64)
        return jnp.sum(out.astype(jnp.float32) * out_grad)

    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
        memory = jax.jit(jax.grad(read))(given.state)
    np.testing.assert_array_equal(memory[0, :, 0, 0], np.finfo(np.float32).max)



LARGEST = float(np.finfo(np.float32).max)


def _rated_key_gradients(rows, scale: float = 1.0, key_dtype=jnp.float32) -> list[float]:
    """An fp32 rated call's key gradients at key 0's first lane under the accurate forms, a batch row each of
    `rows` `(products, query)`, one 64-token chunk of 256 value channels: zero keys, state, decay and skip,
    unit beta, the read's `scale`; each row's kept score (query 1, key 0) of a query `query` at lane 0, its
    scores' gradient the sum of `products` `(column, dO, V)`, its keys in `key_dtype`."""
    hooks = recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True, scale=scale)
    length, width, values, batch = 64, 16, 256, len(rows)
    queries = np.zeros((batch, length, 1, width), np.float32)
    value, out_grad = (np.zeros((batch, length, 1, values), np.float32) for _ in range(2))
    for row, (products, query) in enumerate(rows):
        queries[row, 1, 0, 0] = query
        for column, grad, read in products:
            out_grad[row, 1, 0, column] = grad
            value[row, 0, 0, column] = read
    given = Chunk(jnp.asarray(queries), jnp.zeros((batch, length, 1, width), key_dtype), jnp.asarray(value),
                  beta=jnp.ones((batch, length, 1), jnp.float32), rate=jnp.zeros((1,), jnp.float32),
                  skip=jnp.zeros((1,), jnp.float32), state=jnp.zeros((batch, 1, width, values), jnp.float32))

    def read(key):
        out, _ = chunk_on('mosaic_gpu', hooks, dataclasses.replace(given, key=key))
        return jnp.sum(out.astype(jnp.float32) * jnp.asarray(out_grad))

    with generation.run_precision(dataclasses.replace(generation.numerics(), forms='accurate')):
        key_grad = jax.jit(jax.grad(read))(given.key)
    return [float(key_grad[row, 0, 0, 0]) for row in range(batch)]


def _rated_key_gradient(products, query: float, scale: float = 1.0, key_dtype=jnp.float32) -> float:
    """`_rated_key_gradients`' of one row."""
    return _rated_key_gradients([(products, query)], scale, key_dtype)[0]


HALF_ULP = [(0, 12_132_675 * 2. ** -23, 1.), (64, 9 * 2. ** -28, 1.), (128, 9 * 2. ** -28, 1.)]
"""A compensated score `A + 1 ulp` where the one accumulator keeps `A`, against a query of `(177/128) 2^127`
(row 15301's review of 91d8c2c76)."""

CANCELLED = [(0, 2. ** 60, 2. ** 60), (64, 2. ** 30, 2. ** 60), (128, -2. ** 60, 2. ** 60),
             (192, -2. ** 30, 2. ** 60)]
"""Value blocks whose products cancel exactly, where the one accumulator keeps a residual that a query of
`2^40` takes to -inf (row 15314)."""


@pytest.mark.parametrize('key_dtype', [jnp.float32, jnp.bfloat16], ids=['fp32-keys', 'bf16-keys'])
def test_a_retried_row_leaves_its_batchs_other_rows_compensated(key_dtype):
    """Two batch rows of one call: one whose compensated score against a query near the largest takes the
    one accumulator's backward, one of cancelling value blocks where the one accumulator's residual is -inf:
    each its own, the retried row finite and the other's compensated 0, the retry a row's, not the call's
    (Main's witness, row 15301)."""
    near = 177 / 128 * 2.0 ** 127 if key_dtype == jnp.float32 else 7 / 4 * 2.0 ** 127
    products = HALF_ULP if key_dtype == jnp.float32 else [
        (0, 73 / 64 - 2. ** -23, 1.), (64, 9 * 2. ** -28, 1.), (128, 9 * 2. ** -28, 1.)]
    retried, cancelled = _rated_key_gradients([(products, near), (CANCELLED, 2.0 ** 40)], key_dtype=key_dtype)
    assert retried == float(jnp.finfo(key_dtype).max), retried
    assert cancelled == 0.0, cancelled


def test_a_mixed_calls_correctly_rounded_score_against_a_query_near_bf16s_largest_stays_finite():
    """A rated call of fp32 queries and values and bf16 keys, whose key gradient returns to bf16 after the
    rule: the compensated score `73/64` times the kept query `(7/4) 2^127` lands on bf16's overflow midpoint,
    where the one accumulator's, as float64's product, rounds to bf16's largest; the backward retried, its key
    gradient bf16's largest (row 15301's review of 40a7891ad)."""
    products = [(0, 73 / 64 - 2. ** -23, 1.), (64, 9 * 2. ** -28, 1.), (128, 9 * 2. ** -28, 1.)]
    key_grad = _rated_key_gradient(products, 7 / 4 * 2.0 ** 127, key_dtype=jnp.bfloat16)
    assert key_grad == float(jnp.finfo(jnp.bfloat16).max), key_grad


def test_an_fp32_calls_correctly_rounded_score_scaled_past_float32s_largest_retries():
    """An fp32 rated call's key gradient where its compensated score rounds up and the read's scale
    `10129639 2^104` takes it past fp32's largest, whose stored parts clip it: the backward retried with the
    one accumulator's value sum, its key gradient `4 - 2^-22` as float64's rounds, where the clipped parts
    gave 11.953125 (row 15301's review of cc91def89)."""
    products = [(0, 53 / 32, 1.), (64, 9 * 2. ** -28, 1.), (128, 9 * 2. ** -28, 1.)]
    assert _rated_key_gradient(products, 2.0 ** -126, scale=10_129_639 * 2.0 ** 104) == 4 - 2.0 ** -22


@pytest.mark.parametrize(('products', 'exact'), [
    ([(0, -3 * 2. ** 103, 1.), (64, LARGEST, 1.)], LARGEST - 3 * 2. ** 103),
    ([(0, LARGEST, 1.), (64, -2. ** 103, 1.)], LARGEST - 2. ** 103)],
    ids=['added-to-the-largest', 'subtracted-from-the-largest'])
def test_an_fp32_calls_value_blocks_summing_near_float32s_largest_stay_finite(products, exact):
    """An fp32 rated call's key gradient where its scores' gradient is a sum of value blocks' products near
    fp32's largest: finite, as float64's rounded to fp32 is, where a compensated sum in fp32's own frame read
    NaN (TwoSum's difference overflowing) or inf (a running total past the largest before a later block's
    product brought it back; review of 1e59bb2bf)."""
    key_grad = _rated_key_gradient(products, 1.0)
    assert np.isfinite(key_grad), key_grad
    assert abs(key_grad - exact) <= 2. ** 104, (key_grad, exact)


@pytest.mark.parametrize('scaled', [False, True], ids=['unit', 'scaled'])
@pytest.mark.parametrize('products', [
    [(0, 2. ** -30, 1.), (64, 1 + 2. ** -15, 1 - 2. ** -15), (128, -1., 1.)],
    [(0, 1., 1.), (64, 2. ** -30, 1.), (128, -1., 1.), (192, -2. ** -30, 1.)]],
    ids=['rounded-onto-a-larger', 'cancelled-in-turn'])
def test_an_fp32_calls_cancelling_value_blocks_leave_its_key_gradient_zero(products, scaled):
    """An fp32 rated call's key gradient where its scores' gradient is a sum of value blocks' products that
    cancel exactly, one lane each of 64-wide blocks: float64's 0, at unit scale and at values scaled by 2^60
    against a query of 2^40, where a residual of the blocks' fp32 sum (the parts' leading products apart, row
    15301's review; in one accumulator, row 15314) reached -inf."""
    scale = 2.0 ** 60 if scaled else 1.0
    scaled_products = [(column, grad * scale, read * scale) for column, grad, read in products]
    assert _rated_key_gradient(scaled_products, 2.0 ** 40 if scaled else 1.0) == 0.0
