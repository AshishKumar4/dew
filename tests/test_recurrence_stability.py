"""The recurrence template's stability (docs/design/kernel-templates.md: accuracy, performance and stability
together): the chunked op under the inputs that break chunked forms, each held to the same recurrence a
token at a time (`test_recurrence_chunk.token_by_token`, the decode step's reference) two ways:

- finite wherever the reference in float64 is finite: no NaN or inf of the chunked form's own, an
  exponent's overflow or an underflow's `0 * inf`;
- check 1 (`assert_as_exact`): on par with the reference from float64 over the regime's draws.

No merging of values the reference keeps apart is check 2's: every element within its operation's
certified bound of its float64 value keeps apart any two that float64 holds more than two fp32 spacings
apart, so the suite takes it with the chunk ops' certificates (`tests/op_certificates.py`).

The regimes: decays near one, whose memory accumulates, and over a long sequence; decays near zero, whose
pairs within a chunk span tens of e-folds; every token at the decay's range bound (Kimi delta attention's
lower bound, -5 a token); near-collinear keys with the write gate near one, whose WY system grows as
binomials; documents reset on chunks' first and last tokens; and saturated gates (write gates at 0 and 1,
Mamba's step through softplus at 30), and pre-activations spread over [-20, 20], which keep gates near 0 and 1
apart; a memory fading over a long sequence, whose output falls far below its scale; and a steep decay every
eighth token between mild ones, whose pairs after it are differences of large, nearly equal prefixes. Each
runs the portable math (`recurrence_chunk.chunk`'s `xla_mainloop`) forward and through its gradient
(`reference_error.with_gradients`, each seed's cotangents drawn with its operands), held to the recurrence's
by check 1; a decay a key dimension no steeper than the regime's floor (`FLOORS`), Kimi Linear's domain. The
template's Mosaic path, the default on a GPU, takes the same sites and regimes in
test_recurrence_template_stability (row 1968); this suite runs compiled on a GPU as on a CPU, where a CPU's
interpretation of a kernel judges its host's arithmetic, not the kernel's."""

import contextlib
import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_store import ShapedAlike
from reference_error import assert_as_exact, with_gradients
from ssd_support import mamba_side, rime_rated_scan
from test_recurrence_chunk import (
    CHUNK,
    KEY_WIDTH,
    LENGTH,
    TURNED,
    VALUE_HEADS,
    chunk_on,
    cotangents as drawn_cotangents,
    draw,
    hosted,
    sigmoid,
    softplus,
    token_by_token,
    unit,
)
from upstream_support import upstream_arm

from dew.nn.kernels import generation, recurrence
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.numerics import Numerics
from dew.parity_stages import staged_units

SITES = {'scalar delta': recurrence.Hooks(decay='scalar', scale=KEY_WIDTH ** -0.5),
         'vector delta': recurrence.Hooks(decay='vector', scale=KEY_WIDTH ** -0.5),
         'scalar write': recurrence.Hooks(decay='scalar', delta=False, write_gate=True),
         'gated': recurrence.Hooks(decay='scalar', gates=recurrence.Gates(), l2norm=True),
         'rated': recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True)}
"""The template's families as hooks: the gated delta rule's decay a head and a key dimension, a decay with a
write gate and no delta rule, the gated delta net's formed gates, and Mamba2's rated decay."""

PORTABLE_SITES = {**SITES, 'turned': TURNED, 'mamba3': dataclasses.replace(TURNED, reads='apart')}
"""The portable math's sites: the template's families, and a state turning its key pairs (`Hooks.turns`)
read after its update and apart from the token's own write (Mamba-3's), whose turns' gradient took a chunk's
exclusive prefixes as differences under each regime (row 8423). The template's 16-bit turned calls join its
families with mamba_ssm's recordings at these regimes, its reference at their dtype (testing.md), which
rounds its turned queries and keys to bf16 as the template does."""

LONG = 1024
"""A long sequence's tokens: 64 chunks, the memory carried through all of them."""

NEAR_ZERO = 256
"""Decays near zero's tokens: each token's own write dominates its output and its gate's gradient is a
few tokens' terms, so a draw averages more of them (at the draw's 70 the gated delta net's gate gradient
compared with itself did not resolve within 512 seeds)."""


def _decayed(operands: Chunk, hooks, log_decay: float, spread: float, rng: np.random.Generator) -> Chunk:
    """`operands` with every token's log decay near `log_decay` (within `spread` of it), formed through
    whichever operand the hooks read it from: the log decay itself, the gate's pre-activation (`gated`'s
    `-exp(log_a) softplus(gate + bias)`), or a rated decay's write gate (`rate * dt`)."""
    noise = spread * rng.uniform(-1.0, 1.0, operands.value.shape[:3])
    return _formed(operands, hooks, hosted(np.minimum(log_decay + noise, 0.0)))


def _steep(operands: Chunk, hooks, rng: np.random.Generator) -> Chunk:
    """Every eighth token's log decay steep, -1000, so the memory passes it all but nothing, and every other
    token's mild, near -0.02: after a steep token a chunk's prefix is large and each mild pair's decay a
    difference of two nearly equal prefixes (a decay a key dimension clipped to its floor, `stressed`)."""
    steep = np.arange(operands.value.shape[1]) % 8 == 0
    mild = -0.02 + 0.01 * rng.uniform(-1.0, 1.0, operands.value.shape[:3])
    return _formed(operands, hooks, hosted(np.where(steep[None, :, None], -1000.0, mild)))


def _formed(operands: Chunk, hooks, target) -> Chunk:
    """`operands` with every token's log decay `target` `[B, T, H]`, formed through whichever operand the
    hooks read it from (`_decayed`)."""
    if hooks.rated:
        # The log decay is `rate * dt`: dt the target over each head's rate, in float64 on the host and
        # rounded once (`hosted`), the same on every host and backend; a traced target's (a derivative taken
        # through the decays, tests/test_derived_stability.py) the program's own division.
        try:
            dt = np.asarray(target, np.float64) / np.asarray(operands.rate, np.float64)
        except jax.errors.TracerArrayConversionError:
            return dataclasses.replace(operands, beta=target / operands.rate)
        return dataclasses.replace(operands, beta=hosted(dt))
    if hooks.gates is not None:
        # softplus(gate + bias) * exp(log_a) = -log_decay, with log_a = 0 and the bias zero. Each branch takes
        # the inputs it selects alone, so an unselected one's derivative (expm1 past fp32's range, a log near
        # zero's square) never multiplies the zero that unselects it into NaN.
        live = -target > 1e-30
        positive = jnp.where(live, -target, 1.0)
        large = positive > 20.0
        formed = jnp.where(large, positive, jnp.log(jnp.expm1(jnp.where(large, 1.0, positive))))
        gate = jnp.where(live, formed, np.log(np.expm1(1e-30)))
        return dataclasses.replace(operands, gate=gate, log_a=jnp.zeros_like(operands.log_a),
                                   bias=jnp.zeros_like(operands.bias))
    shape = operands.log_decay.shape
    target = target if len(shape) == 3 else target[..., None] * jnp.ones(shape[-1:])
    return dataclasses.replace(operands, log_decay=target)


def _aligned_key(key: np.ndarray, normal: Callable) -> np.ndarray:
    """Every token's key within 1e-3 of the first token's fp32-rounded unit vector, on the host."""
    base = np.asarray(key, np.float64).astype(np.float32).astype(np.float64)[:, :1]
    return unit(base + 1e-3 * normal(key.shape))


def _aligned(operands: Chunk, hooks) -> Chunk:
    """The write gate near one: 0.999, or its logit where the gates form it through a sigmoid; a write the
    hooks take as one stays so. Keys are aligned on the host in `draw` (`_aligned_key`) before `hosted`."""
    near_one = np.log(0.999 / 0.001) if hooks.gates is not None else 0.999
    beta = None if operands.beta is None else jnp.full_like(operands.beta, near_one)
    return dataclasses.replace(operands, beta=beta)
def _reset(operands: Chunk) -> Chunk:
    """Documents starting on every chunk's first token and on every chunk's last token."""
    starts = _reset_starts(operands.value.shape[1])
    return dataclasses.replace(operands,
                               starts=jnp.broadcast_to(jnp.asarray(starts), operands.value.shape[:2]))


def _reset_starts(length: int) -> np.ndarray:
    """`_reset`'s marks on a row of `length` tokens: each chunk's first token and its last."""
    positions = np.arange(length)
    return (positions % CHUNK == 0) | (positions % CHUNK == CHUNK - 1)


def bounded(regime: str) -> dict:
    """The keyword a chunked arm takes over `regime`'s draws: the most documents a row holds
    (`max_segments`), a constant of the regime's draws, as every model layer passes its batch's
    (`Coordinates.max_segments`); none where the regime's rows are one sequence. Unbounded, the layout takes
    a row's every token as a document's possible first (`chunk_forward._layout`, `chunked_launch.sequences`):
    resets on chunk edges' 140 tokens became 145 chunks where their 18 documents take 23, and interpreted,
    the template's six cases of a map task took 691 s against 519 bounded (row 5906). The unbounded layout
    stays under test_recurrence_chunk's packed calls, which state none."""
    if regime != 'resets on chunk edges':
        return {}
    starts = _reset_starts(REGIMES[regime][1] or LENGTH)
    return {'max_segments': int(np.sum(starts[1:])) + 1}


def _saturated(operands: Chunk, hooks, rng: np.random.Generator) -> Chunk:
    """Write gates at the extremes: sigmoid's pre-activation at plus and minus 30 a token at random, or
    Mamba's step through softplus at 30 (a rated decay's 30 e-folds with the rate at -1)."""
    signs = np.where(rng.random(operands.value.shape[:3]) < 0.5, 30.0, -30.0)
    if hooks.rated:
        return dataclasses.replace(operands, beta=jnp.full_like(operands.beta, 30.0),
                                   rate=-jnp.ones_like(operands.rate))
    if hooks.gates is not None:
        return dataclasses.replace(operands, beta=hosted(signs))
    if operands.beta is None:
        return operands
    return dataclasses.replace(operands, beta=hosted(sigmoid(signs)))


def _spread(operands: Chunk, hooks, rng: np.random.Generator) -> Chunk:
    """Write gates spread through the transition: sigmoid's pre-activation uniform on [-20, 20], so the
    fp32 reference keeps gates near 0 and 1 apart, or Mamba's step through softplus of the same."""
    raw = rng.uniform(-20.0, 20.0, operands.value.shape[:3])
    if hooks.rated:
        return dataclasses.replace(operands, beta=hosted(softplus(raw)))
    if hooks.gates is not None:
        return dataclasses.replace(operands, beta=hosted(raw))
    return dataclasses.replace(operands, beta=hosted(sigmoid(raw)))


REGIMES = {
    'decays near one': (lambda o, h, rng, normal: _decayed(o, h, -1e-4, 5e-5, rng), None),
    'decays near zero': (lambda o, h, rng, normal: _decayed(o, h, -30.0, 5.0, rng), NEAR_ZERO),
    'the decay bound': (lambda o, h, rng, normal: _decayed(o, h, -5.0, 0.0, rng), None),
    'aligned keys': (lambda o, h, rng, normal: _aligned(o, h), None),
    'resets on chunk edges': (lambda o, h, rng, normal: _reset(o), None),
    'saturated gates': (lambda o, h, rng, normal: _saturated(o, h, rng), None),
    'spread gates': (lambda o, h, rng, normal: _spread(o, h, rng), None),
    'a long sequence': (lambda o, h, rng, normal: _decayed(o, h, -1e-3, 5e-4, rng), LONG),
    'a fading memory': (lambda o, h, rng, normal: _decayed(o, h, -0.1, 0.05, rng), LONG),
    'steep then mild': (lambda o, h, rng, normal: _steep(o, h, rng), None),
}
"""Each regime's transform of a draw's operands (`(operands, hooks, rng, normal)`: its uniforms the NumPy
generator's, its normals `normal(shape)`'s) and its tokens (the draw's own where None)."""

# Check 1 sample sizes, by regime. A row of the gradient table also sizes the template's gradient.
# Each regime names its own counts so reordering or adding regimes cannot silently shift a column.
_GRADIENT_FORMS = ('scalar delta', 'vector delta', 'scalar write', 'gated', 'rated', 'turned', 'mamba3')
_GRADIENT_COUNTS = {
    'decays near one':       (8,  8,  8,  32,  16,  64,  64),
    'decays near zero':     (64, 64, 64, 512, 128, 128, 128),
    'the decay bound':      (16, 16,  8,  64, 256,  64,  64),
    'aligned keys':          (8,  8,  8,  64, 128,  64,  64),
    'resets on chunk edges': (8,  8,  8,  64,  16,  64,  64),
    'saturated gates':       (8,  8,  8, 128,  16,  64,  64),
    'spread gates':          (8,  8,  8, 128, 128,  64,  64),
    'a long sequence':       (8,  8,  8,  32,  32,  64,  64),
    'a fading memory':       (8,  8,  8,  64, 256,  64,  64),
    'steep then mild':       (8,  8,  8,  64, 256,  64,  64),
}
GRADIENT_SEEDS = {(name, regime): seeds for regime, counts in _GRADIENT_COUNTS.items()
                  for name, seeds in zip(_GRADIENT_FORMS, counts, strict=True)}

# The two forms of the rated scan have different references. Keep each measured count, including
# the 128 draws the accurate scan needs under aligned keys.
_FORWARD_FORMS = (('scalar delta', None), ('vector delta', None), ('scalar write', None),
                  ('gated', 'accurate'), ('rated', 'fast'), ('rated', 'accurate'))
_FORWARD_COUNTS = {
    'decays near one':        (8,  8,  8,  8, 8,   8),
    'decays near zero':      (64, 64, 64,  8, 8,   8),
    'the decay bound':       (32, 32, 32,  8, 8,  32),
    'aligned keys':          (32, 16, 16,  8, 8, 128),
    'resets on chunk edges': (16,  8, 16, 16, 8,  32),
    'saturated gates':       (32, 16, 32,  8, 8,   8),
    'spread gates':          (32, 32, 32,  8, 8,  32),
    'a long sequence':        (8,  8,  8,  8, 8,  32),
    'a fading memory':        (8,  8,  8,  8, 8,   8),
    'steep then mild':       (16,  8,  8, 16, 8,  32),
}
SEEDS = {(name, regime, forms): seeds for regime, counts in _FORWARD_COUNTS.items()
         for (name, forms), seeds in zip(_FORWARD_FORMS, counts, strict=True)}

FLOORS = {'decays near one': -1.5e-4, 'decays near zero': -35.0, 'the decay bound': -5.0,
          'a long sequence': -1.5e-3, 'a fading memory': -0.15}
"""Each regime's declared per-token log decay floor, the steepest it draws: its decays' target less their
spread, or Kimi Linear's bound (-5, `dew.nn.kda`'s `lower_bound`) where the regime keeps the draw's own
decays or draws steeper ones (steep then mild's -1000), which a decay per key dimension is clipped to
(`stressed`)."""


def floor(regime: str) -> float:
    return FLOORS.get(regime, -5.0)


def stressed(hooks, regime: str, seed: int, *, value_heads: int = VALUE_HEADS,
             normal: Callable | None = None, shape: dict | None = None) -> tuple[Chunk]:
    """Draw `seed`'s operands for `hooks` under `regime` over `value_heads` value heads, a decay per key
    dimension no steeper than the regime's floor (`FLOORS`): its normals `normal(shape)`'s where given (a
    recorded site's, the same on every host, `recorded_inputs.normals`), else NumPy's; its rows and tokens
    `shape`'s where given (`draw`'s `rows` and `length`), else the draw's and the regime's."""
    transform, length = REGIMES[regime]
    shape = {**({} if length is None else {'length': length}), **(shape or {})}
    rng = np.random.default_rng([seed, 99])
    align_normal = normal or rng.standard_normal
    align = (lambda key: _aligned_key(key, align_normal)) if regime == 'aligned keys' else None
    (operands,) = draw(hooks, packed=False, seed=seed, value_heads=value_heads, normal=normal,
                       align_key=align, **shape)
    operands = transform(operands, hooks, rng, align_normal)
    if hooks.decay == 'vector':
        operands = dataclasses.replace(operands, log_decay=jnp.maximum(operands.log_decay, floor(regime)))
    return (operands,)


def cotangents(hooks, regime: str, seed: int, *, normal: Callable | None = None, shape: dict | None = None
               ) -> tuple[Chunk, tuple[jax.Array, jax.Array]]:
    """Draw `seed`'s operands under `regime` (`stressed`, at `shape` where given), their documents' starts
    taken out (`restarting` puts them back: they are not differentiable), and fp32 cotangents of their
    output `[B, S, Hv, Dv]` and final memory `[B, Hv, Dk, Dv]` from the seed's own key, which the float64
    truth takes as they are; every normal `normal(shape)`'s where given (`stressed`)."""
    (operands,) = stressed(hooks, regime, seed, value_heads=RATED_HEADS if hooks.rated else GRADIENT_HEADS,
                           normal=normal, shape=shape)
    return dataclasses.replace(operands, starts=None), drawn_cotangents(operands, seed, normal=normal)


GRADIENT_HEADS = 16
"""The gradient arms' value heads: a head's own parameters (the gates' `log_a` and `bias`) are a leaf of a
head each, which two heads do not resolve within 512 seeds."""

RATED_HEADS = 64
"""A rated decay's value heads, in its gradient arms and its GPU kernel's: its rate, a head's one factor of
every token's decay, did not resolve within 512 seeds at 16 heads under aligned keys, decays near zero, the
decay bound and steep then mild, and the kernel's final memory, every element of a head's a sum over the
same few steps, not at 2 heads under resets on chunk edges and spread gates (A100, receipt
gate-1341-ssd-port-sizing)."""


def restarting(fn, regime: str):
    """`fn` on operands whose documents start as the regime's do, a constant of their shape (`_reset`),
    which `cotangents` takes out of the draw."""
    if regime != 'resets on chunk edges':
        return fn
    return lambda operands: fn(_reset(operands))


@functools.cache
def _scan_arms(name, regime, *, rime=False, gradients=True):
    """Same program for all draws with the same layout. Only the reset layout binds a document
    bound and reinstates starts outside the differentiable operands. Length is an input shape."""
    hooks = PORTABLE_SITES[name]
    scan = rime_scan if rime else functools.partial(chunk_on, 'xla')
    arms = (functools.partial(scan, hooks, chunk_size=CHUNK, **bounded(regime)),
            functools.partial(token_by_token, hooks))
    return tuple(with_gradients(restarting(fn, regime)) for fn in arms) if gradients else arms


def layout(regime: str) -> str:
    """Ordinary draws share the first regime's programs. Resets require their own."""
    return regime if regime == 'resets on chunk edges' else 'decays near one'


CASES = [pytest.param(name, regime, id=f'{name}-{regime}') for name in PORTABLE_SITES for regime in REGIMES]


ACCELERATED = [(name, regime) for name in ('scalar delta', 'vector delta')
               for regime in ('decays near zero', 'aligned keys', 'resets on chunk edges')]
"""The gradient sites an accelerator holds too: the portable backward is a TPU's default and any GPU's past
its kernels, whose compilers fuse and round its arithmetic as the CPU's do not (its float64 evidence was
the CPU's alone); the delta rule a decay a head and a key
dimension under the regimes its chunked forms break hardest. A TPU runs them here; a GPU in its flow
(tests/test_gpu_recurrence.py)."""

TPU_ACCELERATED = [pytest.param(name, regime, id=f'{name}-{regime}-tpu',
                                marks=pytest.mark.tpu(reason="the portable backward as tpu compiles it"))
                   for name, regime in ACCELERATED]


GRADIENT_CASES = frozenset({
    ("turned", "decays near one"), ("mamba3", "decays near one"), ("gated", "decays near zero"),
    ("rated", "decays near zero"), ("vector delta", "decays near zero"), ("rated", "the decay bound"),
    ("gated", "the decay bound"), ("rated", "aligned keys"), ("scalar delta", "aligned keys"),
    ("turned", "resets on chunk edges"), ("vector delta", "resets on chunk edges"),
    ("gated", "saturated gates"),
    ("scalar write", "saturated gates"), ("gated", "spread gates"), ("rated", "spread gates"),
    ("gated", "a long sequence"), ("scalar delta", "a long sequence"), ("gated", "a fading memory"),
    ("scalar write", "a fading memory"), ("rated", "steep then mild"), ("mamba3", "steep then mild")})
"""The gradient's cases: every site under at least two regimes and every regime over at least two sites, each
regime's among the sites its check-1 counts (`_GRADIENT_COUNTS`) found hardest; no long regime (a long
sequence, a fading memory) over the rated, turned or Mamba-3 sites, past a task's budget in one process
(ledgers 2125, 8937 and 12408)."""


@pytest.mark.parametrize('name, regime', [*(case for case in CASES if tuple(case.values) in GRADIENT_CASES),
                                          *TPU_ACCELERATED])
def test_the_chunked_ops_gradient_is_as_exact_as_the_recurrences(name, regime):
    """The portable math's gradient finite wherever the reference's in float64 is, and on par with the
    token-by-token recurrence's from float64 (check 1) over the site's declared seeds."""
    scan, reference = _scan_arms(name, layout(regime))
    draws = functools.partial(cotangents, PORTABLE_SITES[name], regime)
    assert_as_exact(scan, reference, draws, f"the portable math's gradient, {name} under {regime}",
                    seeds=GRADIENT_SEEDS[name, regime])


DECAY_REGIMES = ('decays near zero', 'saturated gates', 'the decay bound', 'spread gates', 'aligned keys')
"""The regimes whose decay a head's gradient Rime's linear rule summed back from the chunk's cumulative
exponents, cancelling to their products' rounding (row 21335: on an A10G its rate's error 2.8e12, 7.5e13,
1038, 164 and 8.9 times mamba_ssm's, its step's 34, 33 and 5.5 times under the first three)."""

WRITTEN_FORMS = {'rated': ('rated', SITES['rated']),
                 'rated at a unit scale': ('rated', dataclasses.replace(SITES['rated'], scale=1.0)),
                 'scalar write': ('scalar write', SITES['scalar write'])}
"""The linear rule written at a gate under a decay a head, each form its selector takes (row 21335): Mamba-2's
rated scan as its layer hands it over (the scan's selector, `recurrence_chunk.SCAN`), the same scan stating
its unit scale (the delta rule's selector, `recurrence_chunk.GATED_DELTA`, rows 21359 and 21360), and a
write gate of its own (a gated linear attention's), each with its site's portable arm, on its site's
draws."""


def _decay_gradients(hooks, fn):
    """`fn`'s gradients (`with_gradients`') of the decay's own leaves alone, the rate's or the log decay's,
    and the step's."""
    def run(*inputs):
        _, gradients = fn(*inputs)
        return gradients.rate if hooks.rated else gradients.log_decay, gradients.beta
    return run


# The rated scan under the three regimes whose rate's error was largest (row 21335), each regime and each
# form at least once.
@pytest.mark.parametrize('form, regime', [
    ('rated', 'decays near zero'), ('rated', 'saturated gates'), ('rated', 'the decay bound'),
    ('rated at a unit scale', 'aligned keys'), ('scalar write', 'spread gates'),
    ('scalar write', 'decays near zero')],
    ids=lambda value: value)
def test_a_16_bit_written_decay_gradient_at_an_h100s_facts_is_as_exact_as_the_portable_maths(form, regime):
    """A bf16 linear rule written at a gate under a decay a head (`WRITTEN_FORMS`), its decay's and step's
    gradients on the kernels its selector takes at an H100's facts (Rime's launches lowered to their meaning
    off a GPU), their errors from the token recurrence's float64 on par with the portable math's (check 1)
    (`DECAY_REGIMES`, row 21335): its queries' and keys' gradients rounded to bf16 as the launches give them,
    a sum of their products back to a step's cancels to that rounding, as an fp32 call's TF32 products do on
    a GPU."""
    from generation_support import rime_routes

    site, hooks = WRITTEN_FORMS[form]
    kind = layout(regime)
    scan = with_gradients(restarting(
        functools.partial(chunk, hooks, chunk_size=CHUNK, **bounded(kind)), kind))

    def selected(*inputs):
        with rime_routes("sm90"):
            return scan(*inputs)

    portable, truth = _scan_arms(site, kind)
    assert_as_exact(_decay_gradients(hooks, selected), _decay_gradients(hooks, portable),
                    bf16_drawn(site, regime),
                    f"the {form} decay gradient at an H100's facts under {regime}",
                    seeds=GRADIENT_SEEDS[site, regime], truth_fn=_decay_gradients(hooks, truth))


def test_a_bf16_rated_scans_rate_gradient_on_rimes_whole_launches_is_as_exact_as_the_portable_maths():
    """Mamba-2's bf16 rated scan at Rime's kernel boundary on its whole launches (`rime_scan`'s `whole`: their
    states and scores fp32), planned as on an H100 and lowered to their meaning off a GPU: its rate's gradient
    from the token recurrence's float64 on par with the portable math's (check 1) at the decay bound, one of
    the regimes whose rate's error ran past mamba_ssm's on an H100 (row 21335). The output launch and its key
    backward take the write gate, the step, themselves, scaling each written token's scores and values in
    fp32 (`rime_delta._launched_gate`): the values written at their gate in bf16 first, a rounding the rate's
    gradient sums over every token, ran its error 7,600 times the portable math's here. Under decays near
    zero and saturated gates a step's exponent rounded once to base two, as mamba_ssm's `exp` rounds it,
    parts the launches from the portable math's exact exponents (`recurrence_algebra.raised`): a step of
    -30's, 1.2e-6 of its decay, the rate's residual there, which an H100's check holds to mamba_ssm's."""
    from generation_support import rime_routes

    regime = 'the decay bound'
    kind = layout(regime)
    scan = with_gradients(restarting(functools.partial(rime_scan, SITES['rated'], whole=True), kind))

    def launched(*inputs):
        with rime_routes("sm90"):
            return scan(*inputs)

    def rate(fn):
        return lambda *inputs: fn(*inputs)[1].rate

    portable, truth = _scan_arms('rated', kind)
    assert_as_exact(rate(launched), rate(portable), bf16_drawn('rated', regime),
                    f"the rated scan's rate gradient on Rime's whole launches under {regime}",
                    seeds=GRADIENT_SEEDS['rated', regime], truth_fn=rate(truth))


def _held_decay(fn):
    """`fn` as `with_gradients` runs it, its gradients the queries', keys' and values' alone: the decay and
    its gates held still, so a head decay's training (`recurrence_chunk._trains_decay`) takes no part."""
    def run(operands, cotangent):
        def taken(query, key, value):
            return fn(dataclasses.replace(operands, query=query, key=key, value=value))
        out, pull = jax.vjp(taken, operands.query, operands.key, operands.value)
        return out, *pull(cotangent)
    return run


@pytest.mark.parametrize('regime', ('decays near one', *DECAY_REGIMES))
def test_a_bf16_rated_scan_under_the_accurate_forms_on_rimes_fp32_launches_is_as_exact_as_portable(regime):
    """Mamba-2's bf16 rated scan as its layer hands it over at an H100's facts under the run's accurate forms
    (row 21206), whose selector gives its forward and a training of all but its decay Rime's launches at
    fp32, their products IEEE (`recurrence_chunk.rime_launched`, lowered to their meaning off a GPU): its
    output, final state and queries', keys' and values' gradients from the token recurrence's float64 on
    par with the portable math's under the same forms (check 1), under each decay regime. Its decay's
    training stays the portable math's until Rime's is held to mamba_ssm's (`recurrence_chunk._trains_decay`);
    a written form's call the accurate forms hand on (a write gate's final state at fp32 ran 2.1 times the
    portable math's error under decays near one, which compensates its exponents' sums)."""
    from generation_support import rime_routes

    site, hooks = WRITTEN_FORMS['rated']
    kind = layout(regime)
    accurate = Numerics(forms="accurate")
    call = _held_decay(restarting(functools.partial(chunk, hooks, chunk_size=CHUNK, **bounded(kind)), kind))
    portable, truth = (_held_decay(restarting(arm, kind)) for arm in _scan_arms(site, kind, gradients=False))

    drawn = bf16_drawn(site, regime)

    def selected(*inputs):
        with rime_routes("sm90"), generation.run_precision(accurate):
            return call(*inputs)

    def wide(*inputs):
        with generation.run_precision(accurate):
            return portable(*inputs)

    with rime_routes("sm90"), generation.run_precision(accurate), generation.routes() as found:
        jax.eval_shape(call, *drawn(0))
    assert {route.kernel for route in found if route.choice in ("ssd", "gated_delta_rule")} == {"rime"}, found
    assert_as_exact(selected, wide, drawn,
                    f"the rated scan on Rime's fp32 launches under the accurate forms, {regime}",
                    seeds=GRADIENT_SEEDS[site, regime], truth_fn=truth)


def the_portable_gradient_is_as_exact_as_flas_port(name, regime):
    """The portable math's gradient as a user's process computes it on a GPU, its state products at the run's
    precision (`recurrence_algebra.state_precision`: TF32 under the fast forms), held from the recurrence's
    float64 to fla's chunked port's (`chunk_on('fla')`: the delta rule's reference class, its products fla's,
    fp32 ones in TF32, its state read at bf16's 8 bits), never to the recurrence's exact fp32 sums, which the
    default pays for nowhere (testing.md); over the site's declared seeds. A GPU's alone: off one the port's
    kernels hand the call to the portable math."""
    hooks, kind = PORTABLE_SITES[name], layout(regime)
    scan, port = (with_gradients(restarting(functools.partial(
        chunk_on, kernel, hooks, chunk_size=CHUNK, **bounded(kind)), kind)) for kernel in ('xla', 'fla'))
    _, truth = _scan_arms(name, kind)
    draws = functools.partial(cotangents, hooks, regime)
    assert_as_exact(scan, port, draws, f"the portable math's gradient against fla's port, {name} under "
                    f"{regime}", seeds=GRADIENT_SEEDS[name, regime], truth_fn=truth)


def the_accurate_portable_gradient_is_as_exact_as_the_recurrences(name, regime):
    """`test_the_chunked_ops_gradient_is_as_exact_as_the_recurrences` under the accurate forms, whose state
    products are IEEE float32 (`recurrence_algebra.state_precision`) in any process: held to the recurrence's
    exact sums."""
    with generation.run_precision(Numerics(forms="accurate")):
        test_the_chunked_ops_gradient_is_as_exact_as_the_recurrences(name, regime)


def rime_scan(hooks, operands: Chunk, *, whole: bool = False, **laid):
    """The rated scan (`hooks`, Mamba-2's) on Rime's linear rule at its kernel boundary
    (`ssd_support.rime_rated_scan`), the native path whose training the scan's selector refuses until its
    launches give each step's decay gradient its own (ledger 21335), its output in the operands' dtype as
    `chunk` gives it, its launches' states and scores fp32 where `whole`; at the default product precision
    its fp32 products are declared at on a GPU (`recurrence_chunk._port_precision`; the suite's lanes
    configure 'highest'). Rime's launches lay their own chunks (`laid`, `chunk`'s)."""
    del hooks, laid
    precision = (jax.default_matmul_precision("default") if generation.cuda_at_least(8, 0)
                 else contextlib.nullcontext())
    with precision:
        return rime_rated_scan(operands.value, operands.beta, operands.rate, operands.key, operands.query,
                               operands.skip, operands.state, starts=operands.starts, wide=False, whole=whole)


SCAN_SEEDS = {
    'decays near one': (8, 16), 'decays near zero': (8, 256), 'the decay bound': (8, 512),
    'aligned keys': (8, 32), 'resets on chunk edges': (8, 8), 'saturated gates': (8, 16),
    'spread gates': (32, 128), 'a long sequence': (8, 8), 'a fading memory': (8, 256),
    'steep then mild': (8, 128),
}
"""Forward and gradient counts for the rated scan's GPU kernel at RATED_HEADS, sized against mamba_ssm on an
A100 (for the Pallas port of its kernels Rime's linear rule replaced)."""


def _mamba_ssm(regime: str, draws, seeds: int, *, gradients: bool):
    """mamba_ssm's own scan (`ssd_support.mamba_side`) on the regime's draws in the scan's chunks, the rated
    scan's upstream reference: a kernel is held to its upstream's own code at its dtype (testing.md), whose
    fp32 products are one TF32 as Rime's are; an arm the gate runs as given
    (`upstream_support.upstream_arm`), its declared seeds a block and their redraw in later blocks: a
    block's draws are one call's heads (`mamba_side`), whose state passing launches a program each head on
    CUDA's grid z, at most 65,535 (a 512-seed block of `RATED_HEADS` 32,768; the staged 2,560 seeds' 163,840
    exceeded it). Its results are the scan's tree: the output and final memory, and where `gradients`
    every operand's gradient, on the host: a block's every seed's held on a GPU filled a tier process's share
    (a fading memory's 256 seeds, row 6755's theme). With it the
    draw its check takes (`upstream_arm`'s): `(arm, drawn)`."""

    def run_block(drawn):
        operands = [args[0] for args in drawn]
        # The documents' starts are no operand of the scan's: the regime's own (`restarting`), mamba_ssm's
        # `seq_idx`.
        starts = restarting(lambda given: given.starts, regime)(operands[0])
        names = [path[0].name for path, _ in
                 jax.tree_util.tree_leaves_with_path(dataclasses.replace(operands[0], starts=None))]
        batch, _, heads, width = operands[0].value.shape
        given = (tuple(np.stack(parts) for parts in zip(*(args[1] for args in drawn), strict=True))
                 if gradients else
                 (np.zeros((len(drawn), *operands[0].value.shape), np.float32),
                  np.zeros((len(drawn), batch, heads, operands[0].key.shape[-1], width), np.float32)))
        found = mamba_side({name: np.stack([getattr(each, name) for each in operands]) for name in names},
                           given, starts, CHUNK)
        outputs = [(np.asarray(found["out"][index]), np.asarray(found["final"][index]))
                   for index in range(len(drawn))]
        if not gradients:
            return outputs
        return [(output, dataclasses.replace(each, **{name: np.asarray(found[f"d_{name}"][index],
                                                                      getattr(each, name).dtype)
                                                      for name in names}))
                for index, (output, each) in enumerate(zip(outputs, operands, strict=True))]

    return upstream_arm(run_block, draws, seeds, most=staged_units(seeds),
                        keyed=lambda operands, *cotangents: operands)


def _scan_case(regime, *, gradients):
    """Check each output, final memory and (for training) cotangent of the rated scan on Rime's linear rule
    against live mamba_ssm. The token recurrence supplies float64 truth. The GPU prepare needs only the first
    draw's shapes."""
    hooks = SITES['rated']
    forward, backward = SCAN_SEEDS[regime]
    seeds = backward if gradients else forward
    draws = (functools.partial(cotangents, hooks, regime) if gradients else
             functools.partial(stressed, hooks, regime, value_heads=RATED_HEADS))
    upstream, drawn = _mamba_ssm(regime, draws, seeds, gradients=gradients)
    scan, truth = _scan_arms('rated', layout(regime), rime=True, gradients=gradients)
    label = "the Rime SSD scan's gradient" if gradients else "the Rime SSD scan"
    assert_as_exact(scan, upstream, ShapedAlike(drawn), f"{label} under {regime}",
                    seeds=seeds, truth_fn=truth)


def the_rime_ssd_scan_stays_finite_and_exact_where_chunked_forms_break(regime):
    _scan_case(regime, gradients=False)


def the_rime_ssd_scans_gradient_is_as_exact_as_the_recurrences(regime):
    _scan_case(regime, gradients=True)


def bf16_drawn(site: str, regime: str) -> Callable:
    """A seed's bf16 operands of `site` under `regime` (`bf16`) and their cotangents, the output's in bf16."""
    def drawn(seed):
        operands, (output, final) = cotangents(SITES[site], regime, seed)
        return bf16(operands, SITES[site]), (output.astype(jnp.bfloat16), final)
    return drawn


def bf16(operands: Chunk, hooks) -> Chunk:
    """`operands` as a 16-bit call under `hooks` takes them: its queries, keys and values in bf16, its write
    gate in bf16 with the delta rule (as fla's layer holds it) and fp32 without (Mamba-2's step, which the
    template takes unrounded), its log decay and memory fp32."""
    names = ('query', 'key', 'value', 'beta') if hooks.delta else ('query', 'key', 'value')
    return dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                            for name in names})


