"""The linear recurrence's decode step (`dew.nn.kernels.recurrence.step`, the recurrence template's step on
Mosaic GPU): every combination of its hooks against its XLA form in float64, and the continuation contract a
decode token keeps (an idle row untouched, a bf16 state rounded as it is held)."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn import norms
from dew.nn.kernels import recurrence
from dew.nn.precision import FP32_SUMS

ROWS, KEY_HEADS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH, TAPS = 3, 2, 4, 128, 128, 4
"""The draws' shape: a model's 128 keys and values a head (Qwen3.5's, Kimi Linear's, Mamba2's state), the
template step's warpgroup a value column a thread; three rows, the second idle (an interpreted call of 16
rows took 6.2 s, armada jsf-steptime)."""
"""A decode token with grouped heads, idle rows and a four-tap history."""

NORMS = (None, norms.OutputNorm(1e-6, 'silu'), norms.OutputNorm(1e-6, 'sigmoid'))
AXES = {"conv": (None, recurrence.Conv('silu')), "l2norm": (False, True),
        "decay": ('none', 'scalar', 'vector', 'gates'), "delta": (False, True), "write_gate": (False, True),
        "skip": (False, True), "output": NORMS}
"""The hooks a decode token's step takes, each with its values (a decay of 'gates' the gated delta rule's)."""

COMBINATIONS = [dict(zip(AXES, values, strict=True)) for values in itertools.product(*AXES.values())
                # The delta rule and the gates read a write gate whatever `write_gate` says.
                if (values[2] != 'gates' or values[3])
                and not (values[4] and (values[3] or values[2] == 'gates'))]
"""Every combination of the hooks' values a step serves."""


def hooked(combination: dict) -> recurrence.Hooks:
    """A combination's hooks (`COMBINATIONS`)."""
    gated = combination["decay"] == 'gates'
    return recurrence.Hooks(**{**combination, "decay": 'scalar' if gated else combination["decay"],
                               "gates": recurrence.Gates() if gated else None})


HOOKS = [hooked(combination) for combination in COMBINATIONS]

SEEDS = dict(zip(HOOKS, (
    8, 16, 8, 8, 32, 8, 8, 16, 8, 8, 8, 8, 8, 16, 8, 8, 16, 16, 8, 16,
    8, 8, 8, 8, 8, 32, 8, 8, 8, 16, 8, 16, 16, 8, 32, 16, 16, 16, 8, 8,
    16, 8, 8, 16, 8, 8, 16, 16, 8, 32, 8, 8, 16, 16, 16, 32, 16, 16, 16, 16,
    8, 16, 16, 64, 32, 8, 8, 8, 8, 64, 8, 8, 8, 16, 8, 64, 32, 16, 8, 16,
    16, 32, 8, 16, 8, 16, 8, 64, 16, 16, 8, 32, 16, 64, 32, 32, 8, 32, 16, 64,
    32, 32, 8, 16, 8, 64, 16, 8, 8, 16, 8, 64, 64, 16, 8, 16, 16, 64, 64, 16,
    64, 16, 8, 32, 64, 8, 128, 16, 16, 32, 32, 16, 512, 32, 32, 256, 32, 32, 128, 16,
    16, 64, 32, 16, 32, 8, 8, 32, 32, 16, 128, 32, 32, 128, 32, 32, 64, 16, 8, 64,
    32, 16, 16, 32, 8, 16, 16, 16, 128, 32, 16, 128, 16, 16, 128, 64, 32, 128, 32, 64,
    8, 16, 8, 64, 32, 16, 8, 8, 8, 64, 32, 16, 8, 16, 16, 64, 32, 16, 8, 16,
    16, 64, 64, 32, 8, 8, 8, 128, 32, 16, 8, 8, 8, 128, 32, 16, 8, 16, 8, 128,
    32, 8, 8, 16, 8, 128, 16, 8, 8, 16, 8, 64, 16, 8, 8, 16, 8, 64, 32, 8,
), strict=True))
"""Each hook combination's declared seeds, sized independently by `seeds_for` on armada (2026-10-20).
The reference compared with itself resolves the factor in every leaf; the count holds at every config.
"""


FORMED = [
    recurrence.Hooks(decay='scalar', gates=recurrence.Gates(write='step', limit=(0.0, 0.5)), delta=False,
                     skip=True),
    recurrence.Hooks(decay='scalar', gates=recurrence.Gates(limit=(0.0, 0.5))),
    recurrence.Hooks(decay='scalar', scale=0.25),
    recurrence.Hooks(decay='vector', l2norm=True, scale=0.25),
    recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True, output=NORMS[1]),
    recurrence.Hooks(decay='vector', delta=False, reads='before', own_weight=True),
    recurrence.Hooks(decay='scalar', reads='before'),
    recurrence.Hooks(decay='vector', delta=False, write_gate=True, own_weight=True),
    recurrence.Hooks(decay='none', delta=False, reads='before'),
    recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='apart'),
    recurrence.Hooks(decay='vector', delta=False, reads='apart'),
    recurrence.Hooks(decay='scalar', delta=True, reads='apart'),
    recurrence.Hooks(decay='vector', l2norm=True, gates=recurrence.Gates(bound=-5.0), output=NORMS[2]),
    recurrence.Hooks(decay='vector', gates=recurrence.Gates(limit=(0.0, 0.5))),
    recurrence.Hooks(decay='scalar', gates=recurrence.Gates(bound=-5.0)),
    # Mamba-2's gated norm forms (`OutputNorm.gate_first`, `rounded`) in the step launch's epilogue.
    recurrence.Hooks(decay='scalar', output=norms.OutputNorm(1e-6, 'silu', gate_first=True)),
    recurrence.Hooks(decay='scalar',
                     output=norms.OutputNorm(1e-6, 'silu', gate_first=True, rounded=True)),
]
"""The launch's other prologue values: Mamba2's step gates clipped with the skip, the gated delta rule's
gates with a clipped step, a scale without the l2 norm and one under it, a rated decay with the
skip and the norm (`recurrence_chunk.chunk`'s SSD), and the readout's timing and its own write's weight
(`Hooks.reads`, `Hooks.own_weight`): RWKV6's (a decay a key dimension read before the update, its bonus),
the delta rule read before its update, a write gate's own write weighed in a readout after it, and a
readout of the state entering its token alone, undecayed and with no delta rule: its key walk sums one
term (`step._summed_keys`), which a tuple of one wrapped again failed to trace (audit 2026-11-17); and a
readout apart from its token's own write ('apart', row 7402), a decay a head's under a write gate
(Mamba-3's), a key dimension's, and the delta rule's (row 7608). The gates' law a key dimension's
(Kimi delta attention's bounded decay with its norm, a clipped step's) and a bounded decay a head's (row
1967)."""


BF16_SEEDS = {HOOKS[0]: 8, HOOKS[-1]: 16}
"""The bf16-state sites' seeds, sized by `seeds_for` on armada (2026-10-20), including every output."""

ONE_TAP_SEEDS = {jnp.float32: 256, jnp.bfloat16: 256}
"""Each one-tap operand dtype's seeds, sized by `seeds_for` on armada (2026-10-20) on the whole tree."""


def hook_id(form) -> str:
    """A test id for a hook combination (`recurrence.Hooks`, or a form nested in it): its fields that differ
    from their defaults, each `name=value`, so a field added or removed at its default renames no test (each
    id the durations record holds; the whole repr renamed every id with `Hooks.floor`)."""
    def value(given):
        return f"{type(given).__name__}({hook_id(given)})" if dataclasses.is_dataclass(given) else str(given)

    return ",".join(f"{field.name}={value(getattr(form, field.name))}" for field in dataclasses.fields(form)
                    if field.default is dataclasses.MISSING or getattr(form, field.name) != field.default)


def operands(hooks: recurrence.Hooks, seed: int = 0, state_dtype=jnp.float32,
             value_width: int = VALUE_WIDTH, key_width: int = KEY_WIDTH, rows: int = ROWS) -> recurrence.Step:
    """A decode token's operands for `hooks` over `rows` rows, `value_width` values and `key_width` keys a
    head, every third row from the second idle."""
    rng = np.random.default_rng(seed)

    def normal(*shape, scale=1.0):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.float32)

    channels = 2 * KEY_HEADS * key_width + VALUE_HEADS * value_width
    given = {'state': normal(rows, VALUE_HEADS, key_width, value_width, scale=0.3).astype(state_dtype),
             'active': jnp.asarray(np.arange(rows) % 3 != 1)}
    if hooks.conv is not None:
        given |= {'token': normal(rows, channels), 'held': normal(rows, TAPS - 1, channels),
                  'taps': normal(channels, TAPS, scale=0.5)}
        if hooks.conv.bias:
            given['conv_bias'] = normal(channels, scale=0.5)
    else:
        given |= {'query': normal(rows, KEY_HEADS, key_width), 'key': normal(rows, KEY_HEADS, key_width) / 4,
                  'value': normal(rows, VALUE_HEADS, value_width)}
    if hooks.gates is not None:
        # A decay a key dimension's gate and bias each key dimension's (Kimi delta attention's).
        keyed = (key_width,) if hooks.decay == 'vector' else ()
        given['gate'] = normal(rows, VALUE_HEADS, *keyed)
        if hooks.gates.write == 'sigmoid':
            given['beta'] = normal(rows, VALUE_HEADS)
        given |= {'log_a': normal(VALUE_HEADS, scale=0.3), 'bias': normal(VALUE_HEADS, *keyed, scale=0.3)}
    elif hooks.rated:
        # Mamba2's: the step through softplus is the write gate, the rate `A = -exp(A_log)` a head's.
        given |= {'beta': jax.nn.softplus(normal(rows, VALUE_HEADS) - 1.0),
                  'rate': -jnp.exp(normal(VALUE_HEADS, scale=0.5))}
    else:
        if hooks.decay == 'scalar':
            given['log_decay'] = -jnp.abs(normal(rows, VALUE_HEADS, scale=0.2))
        elif hooks.decay == 'vector':
            given['log_decay'] = -jnp.abs(normal(rows, VALUE_HEADS, key_width, scale=0.2))
        if hooks.gated_write:
            given['beta'] = jax.nn.sigmoid(normal(rows, VALUE_HEADS))
    if hooks.own_weight:
        given['own'] = normal(VALUE_HEADS, key_width, scale=0.5)
    if hooks.skip:
        given['skip'] = normal(VALUE_HEADS)
    if hooks.output is not None:
        given |= {'z': normal(rows, VALUE_HEADS, value_width), 'weight': normal(value_width)}
    return recurrence.Step(**given)


def orbit(given: recurrence.Step, seed: int) -> recurrence.Step:
    """Permute every head's key and value dimensions alike, an exact symmetry of a decode token.

    The state moves on both axes, the per-key decay with the keys, the output gate and norm weight
    with the values, and the conv's channels with the projections they hold. Every arm runs on this
    layout, so its outputs stay in it.
    """
    rng = np.random.default_rng(seed)
    key_width, value_width = given.state.shape[-2:]
    keys, values = rng.permutation(key_width), rng.permutation(value_width)
    moved = {'state': given.state[..., keys, :][..., values]}
    for name in ('query', 'key'):
        if (array := getattr(given, name)) is not None:
            moved[name] = array[..., keys]
    for name in ('value', 'z', 'weight'):
        if (array := getattr(given, name)) is not None:
            moved[name] = array[..., values]
    if given.log_decay is not None and given.log_decay.ndim == 3:
        moved['log_decay'] = given.log_decay[..., keys]
    if given.token is not None:
        value_heads = given.state.shape[1]
        key_heads = (given.token.shape[-1] - value_heads * value_width) // (2 * key_width)
        key_channels = np.arange(key_heads * key_width).reshape(key_heads, key_width)[:, keys].ravel()
        value_channels = np.arange(value_heads * value_width).reshape(value_heads, value_width)
        channels = np.concatenate((key_channels, key_heads * key_width + key_channels,
                                   2 * key_heads * key_width + value_channels[:, values].ravel()))
        moved |= {'token': given.token[..., channels], 'held': given.held[..., channels],
                  'taps': given.taps[channels]}
    return dataclasses.replace(given, **moved)


def draw(hooks: recurrence.Hooks, seed: int, state_dtype=jnp.float32, value_width: int = VALUE_WIDTH,
         key_width: int = KEY_WIDTH, rows: int = ROWS) -> tuple[recurrence.Step]:
    """Fresh operands and an independent exact orbit, deterministically keyed by the draw's seed."""
    operand_seed, orbit_seed = (int(value) for value in np.random.SeedSequence(seed).generate_state(2))
    return (orbit(operands(hooks, operand_seed, state_dtype, value_width, key_width, rows), orbit_seed),)


def summed(hooks: recurrence.Hooks):
    """The XLA form's step with its fp32 products summed in fp32 (`FP32_SUMS`), as the GPU the
    interpreted kernel stands for sums them, where a CPU test process sums them in float64
    (`precision.accumulated`): the reference arm of a launch's check, the plain form's float64 run its
    truth."""

    @jax.jit
    def run(operands):
        with jax.default_matmul_precision(FP32_SUMS):
            return recurrence.step_reference(hooks, operands)
    return run


NARROW = {recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True): 8,
          recurrence.Hooks(decay='scalar'): 8,
          recurrence.Hooks(conv=recurrence.Conv('silu', order='vkq', bias=True), decay='scalar', delta=False,
                           gates=recurrence.Gates(write='step', limit=(0.0, 0.5)), skip=True): 8}
"""Mamba2's step (its rated decay and skip), the gated delta rule's, and Mamba2's fused token (its conv over
x, B and C with their bias, its step's gates and skip), over heads of 64 values, and their declared
seeds."""


def test_a_write_gate_without_the_delta_rule_scales_what_the_token_writes():
    """Without the delta rule a write gate is an input gate: a zero gate writes nothing, so a zero
    state stays zero and the output is zero, in the launch and in its XLA form."""
    hooks = recurrence.Hooks(decay='none', delta=False, write_gate=True)
    # A warpgroup's keys, as the launch steps them (`templates.recurrence.step.fits`).
    ones = jnp.ones((2, 1, 128))
    given = recurrence.Step(jnp.zeros((2, 1, 128, 128)), query=ones, key=ones, value=ones,
                            beta=jnp.zeros((2, 1)))
    for step in (recurrence.step, recurrence.step_reference):
        out, _, state = step(hooks, given)
        np.testing.assert_array_equal(np.asarray(out), 0.0)
        np.testing.assert_array_equal(np.asarray(state), 0.0)


SKIPPED = recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True)


def skipped(skip, value):
    """The skip `D v` alone (`recurrence.skipped` over a zero output)."""
    return recurrence.skipped(SKIPPED, jnp.zeros_like(value), value, {'skip': skip}, jnp.float32)


def forward_mode(fn):
    """`fn`'s output and tangent under `jax.jvp`, and its tangent under `jax.linearize`, along a direction."""
    def run(skip, value, d_skip, d_value):
        output, tangent = jax.jvp(fn, (skip, value), (d_skip, d_value))
        return output, tangent, jax.linearize(fn, skip, value)[1](d_skip, d_value)

    return run


