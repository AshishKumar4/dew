"""The recurrence's chunked op (`dew.nn.kernels.recurrence_chunk.chunk`) on its portable math:
every hook combination it takes, a sequence over several chunks and a ragged last one, packed documents
too, held to the same recurrence run a token at a time (the decode step's reference,
`recurrence.step_reference`) under the accuracy gate (tests/reference_error.py), both from float64."""

import collections
import contextlib
import dataclasses
import functools
import itertools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tiny_models
from arm_arithmetic import on_float64_device
from arm_store import ShapedAlike
from contract_support import ADDS, CANCELLING_LEVELS, FORKED, GIVEN, HELD, normal_float32
from delta_rule_support import document_spans, joined_documents, sixteen_bit_chunked, stacked_documents
from flax import linen as nn
from jax.sharding import Mesh, PartitionSpec as P
from reference_error import (
    FEWEST_SEEDS,
    assert_as_exact,
    assert_rounds_where_the_reference_does,
    assert_rows_near,
    dew_path,
    equations,
    widened,
    with_gradients,
)

from dew.nn import norms
from dew.nn.kernels import generation, recurrence, recurrence_chunk, recurrence_mainloop
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.precision import l2norm

ROWS, LENGTH, KEY_HEADS, VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH = 2, 70, 1, 2, 16, 8
CHUNK = 16
"""Tokens a chunk: 70 tokens are four whole chunks and a ragged six."""

NORMED_WIDTH = 32
"""The values' width under the epilogue's norm: a row of 8 can have its RMS come near zero, where the
norm magnifies every rounding before it, and the reference compared with itself then does not
resolve (Mamba2's SSD with its norm over packed documents, at 512 seeds)."""

HOOKS = [recurrence.Hooks(decay=decay, delta=delta, write_gate=not delta, skip=skip,
                          scale=KEY_WIDTH ** -0.5 if delta else None)
         for decay, delta, skip in itertools.product(('none', 'scalar', 'vector'), (True, False),
                                                     (False, True))]
"""The decay kinds, the delta rule or a write gate alone (R = 0, Mamba2's SSD and the gated linear
attentions), with and without the skip."""

FORMED = [
    recurrence.Hooks(decay='scalar', gates=recurrence.Gates(), l2norm=True),
    recurrence.Hooks(decay='scalar', gates=recurrence.Gates(write='step', limit=(0.0, 0.5)), delta=False,
                     skip=True),
    recurrence.Hooks(decay='vector', l2norm=True, output=norms.OutputNorm(1e-6)),
    recurrence.Hooks(decay='scalar', scale=KEY_WIDTH ** -0.5,
                     output=norms.OutputNorm(1e-5, 'sigmoid')),
    recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True),
    recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True, output=norms.OutputNorm(1e-5)),
    recurrence.Hooks(decay='scalar', rated=True, l2norm=True),
    recurrence.Hooks(decay='vector', delta=False, write_gate=True, skip=True,
                     output=norms.OutputNorm(1e-6, 'sigmoid')),
    recurrence.Hooks(decay='scalar', delta=False),
    recurrence.Hooks(decay='vector', delta=False, reads='before', own_weight=True),
    recurrence.Hooks(decay='scalar', reads='before', scale=KEY_WIDTH ** -0.5),
    recurrence.Hooks(decay='vector', delta=False, write_gate=True, own_weight=True),
    recurrence.Hooks(decay='scalar', delta=False, write_gate=True, reads='apart'),
    recurrence.Hooks(decay='vector', delta=False, reads='apart'),
    recurrence.Hooks(decay='scalar', delta=True, reads='apart'),
]
"""The prologue's and epilogue's hooks: the gated delta rule's gates and l2 norm, Mamba2's step gates
clipped with the skip, the gated RMS norm after the l2 norm and after a plain scale, Mamba2's SSD as
`chunk_ssd` hands it over (a rated decay, the step its write gate), with its gated norm, a rated decay
under the delta rule and the l2 norm, the norm after the skip, a decay without any write gate, and the
readout of the memory entering its token (`Hooks.reads`): RWKV6's, a decay a key dimension with its own
write weighed (`Hooks.own_weight`), and the delta rule's; a write gate's own write weighed in a readout
after it, its own weight added to the query's read of the write, as the decode step adds it; and the
readout apart from its token's own write ('apart', row 7402): Mamba-3's, a decay a head and a write gate,
which the template forms, a decay a key dimension's, and the delta rule's, its corrected write apart from the
read (the state after its decay), which the portable math alone does (row 7608: its corrected scan refused an
apart read, a crash)."""

PACKED = (False, True)


def formed(forms: str, fn):
    """Use the run's arithmetic, including default product precision for the fast forms."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with (generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)),
              jax.default_matmul_precision('default') if forms == 'fast' else contextlib.nullcontext()):
            return fn(*args, **kwargs)

    return run


CHUNK_KERNELS = {op.choice: frozenset(kernel.name for kernel in op.kernels)
                 for op in (recurrence_chunk.GATED_DELTA, recurrence_chunk.SCAN)}
"""The delta and SSD kernels each selector recognizes, including its portable implementation."""


def chunk_on(kernel: str, hooks, *args, **kwargs):
    """Name the kernel on each selector that runs it. Only the upstream ports serve just one route."""
    named = {choice: kernel for choice, names in CHUNK_KERNELS.items() if kernel in names}
    with generation.chosen(**named):
        return chunk(hooks, *args, **kwargs)


PACKED_DOCUMENTS = ((0, 23, 40), (9, 48))
"""`draw`'s packed documents, the turned and transition sites' too: each row's documents' first tokens, a
row's first continuing its given memory."""


def marked(documents, length: int) -> np.ndarray:
    """Each row's `documents` (its documents' first tokens) as the `[rows, length]` marks of those tokens."""
    starts = np.zeros((len(documents), length), bool)
    for row, firsts in enumerate(documents):
        starts[row, list(firsts)] = True
    return starts


def assert_packed_on_par(dew: Callable, reference: Callable, draw: Callable, label: str, *, packed: bool,
                        documents, length: int, seeds: int, **options) -> None:
    """Check 1 of a sequence rule `dew` against `reference` (its form a token at a time, each taking packed
    documents' `starts`), output and every operand's gradient (`with_gradients`) from float64 at `seeds`
    draws, over one sequence or, `packed`, the rows' `documents` (`marked`)."""
    starts = marked(documents, length) if packed else None
    assert_as_exact(jax.jit(with_gradients(functools.partial(dew, starts=starts))),
                    jax.jit(with_gradients(functools.partial(reference, starts=starts))), draw,
                    f'{label} packed={packed}', seeds=seeds, **options)


def hosted(x, dtype=jnp.float32) -> jax.Array:
    """A float64 NumPy draw rounded once to fp32, then to `dtype`, as JAX takes it. A recorded site's draws
    (`fla_sites`) are NumPy's, their arithmetic float64's, the same bits on any host and jaxlib: JAX's
    draws and their transcendentals on a host CPU were not (an A100 node drew two gpu-geometry sites'
    inputs apart from the recording's, where a cpu-geometry one's matched)."""
    return jnp.asarray(np.asarray(x, np.float64).astype(np.float32)).astype(dtype)


def sigmoid(x):
    """The logistic function of a float64 draw (`hosted`)."""
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    """`log(1 + e^x)` of a float64 draw (`hosted`)."""
    return np.logaddexp(0.0, x)


def unit(x):
    """A float64 draw's vectors over its last axis scaled to unit length (`hosted`)."""
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True))


def cotangents(operands: Chunk, seed: int, *, normal: Callable | None = None) -> tuple[jax.Array, jax.Array]:
    """Cotangents of `operands`' output `[B, S, Hv, Dv]`, in their values' dtype, and of their final memory
    `[B, Hv, Dk, Dv]`, fp32: normals of the seed's own stream (`hosted`), or `normal(shape)`'s where given (a
    recorded site's, the same on every host, `recorded_inputs.normals`)."""
    normal = normal or np.random.default_rng([seed, 101]).standard_normal
    batch, length, heads, width = operands.value.shape
    return (hosted(normal((batch, length, heads, width)), operands.value.dtype),
            hosted(normal((batch, heads, operands.key.shape[-1], width))))


def draw(hooks: recurrence.Hooks, packed: bool, seed: int, *, length: int = LENGTH, rows: int = ROWS,
         value_heads: int = VALUE_HEADS, value_width: int | None = None, key_heads: int = KEY_HEADS,
         key_width: int = KEY_WIDTH, normal: Callable | None = None,
         align_key: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[Chunk]:
    """A sequence's operands for `hooks` from `seed` (`hosted`), its keys' and values' dimensions each
    permuted by an order the seed draws (an exact symmetry of every head's recurrence): fresh queries, keys
    and values (`NORMED_WIDTH` wide under the norm), a log decay a
    head or a key dimension in (-1, 0), a gate in (0, 1), a skip, a memory entering, `length` tokens over
    `value_heads` value heads and `key_heads` key heads `key_width` wide, the values `value_width` wide where
    given, and with `packed` documents starting at tokens 0, 23 and 40 of the first row and 9 and 48 of the
    second, 48 a chunk's first token; its normals `normal(shape)`'s where given (`cotangents`), or NumPy's."""
    rng = np.random.default_rng(seed)
    normal = normal or np.random.default_rng([seed, 1]).standard_normal
    width = value_width or (VALUE_WIDTH if hooks.output is None else NORMED_WIDTH)
    key_order, value_order = rng.permutation(key_width), rng.permutation(width)
    turned = {}
    if hooks.turns:
        # A turned state's symmetry: its turned pairs permuted among themselves, each pair's keys adjacent
        # and its turn moved with it, the unturned keys among themselves; a turn of up to 3 radians a token.
        pairs = rng.permutation(hooks.turns)
        key_order = np.concatenate([np.stack([2 * pairs, 2 * pairs + 1], axis=-1).reshape(-1),
                                    2 * hooks.turns + rng.permutation(key_width - 2 * hooks.turns)])
        turn = rng.uniform(-3.0, 3.0, (rows, length, value_heads, hooks.turns))
        turned = {'turn': hosted(turn[..., pairs])}
    query = normal((rows, length, key_heads, key_width))[..., key_order]
    key = unit(normal((rows, length, key_heads, key_width)))[..., key_order]
    value = normal((rows, length, value_heads, width))[..., value_order]
    vector = hooks.decay == 'vector'
    log_decay = -softplus(normal((rows, length, value_heads) + ((key_width,) if vector else ())) - 1.0)
    if vector:
        log_decay = log_decay[..., key_order]
    written = normal((rows, length, value_heads))
    beta = sigmoid(written)
    skip = normal((value_heads,))
    state = (0.3 * normal((rows, value_heads, key_width, width)))[:, :, key_order][..., value_order]
    gates = {}
    if hooks.gates is not None:
        # Pre-activations: the gate and beta raw, `log_a` and `bias` a head's.
        gates = {'gate': hosted(normal((rows, length, value_heads))),
                 'log_a': hosted(0.5 * normal((value_heads,))), 'bias': hosted(normal((value_heads,)))}
        beta = written
    if hooks.rated:
        # The step through softplus is the write gate; the rate is `A = -exp(A_log)`, a head's.
        beta = softplus(written - 1.0)
        gates = {'rate': hosted(-np.exp(0.5 * normal((value_heads,))))}
    epilogue = {}
    if hooks.output is not None:
        epilogue = {'z': hosted(normal((rows, length, value_heads, width))[..., value_order]),
                    'weight': hosted((1.0 + 0.1 * normal((width,)))[value_order])}
    starts = jnp.asarray(marked(PACKED_DOCUMENTS, length))[:rows] if packed else None
    own = {'own': hosted(0.5 * normal((value_heads, key_width))[..., key_order])} if hooks.own_weight else {}
    reads_beta = hooks.gated_write if hooks.gates is None else hooks.gates.write == 'sigmoid'
    plain = hooks.decay != 'none' and hooks.gates is None and not hooks.rated
    if align_key is not None:
        key = align_key(key)
    return (Chunk(hosted(query), hosted(key), hosted(value), log_decay=hosted(log_decay) if plain else None,
                  beta=hosted(beta) if reads_beta else None, skip=hosted(skip) if hooks.skip else None,
                  state=hosted(state), starts=starts, **gates, **epilogue, **own, **turned),)


# A decode step's held convolution history is a row array. A chunk's held slot count
# has the same name but is static. Only dynamic sequence operands have a token axis.
_DYNAMIC = {field.name for field in dataclasses.fields(Chunk) if not field.metadata.get("static")}
_TOKEN_FIELDS = tuple(field.name for field in dataclasses.fields(recurrence.Step)
                      if field.metadata.get("rows") and field.name != "state" and field.name in _DYNAMIC)
_PARAMETERS = tuple(field.name for field in dataclasses.fields(recurrence.Gated)
                    if not field.metadata.get("rows"))


def token_by_token(hooks: recurrence.Hooks, operands: Chunk, *, segment: int | None = None,
                   step=recurrence.step_reference):
    """Scan the independent decode reference. A document reset precedes its first update.
    Pass tokens as scan inputs so the transpose writes each gradient at its own position.
    Model-width calls checkpoint whole segments to keep one boundary state per segment.
    """
    operands = jax.tree.map(jnp.asarray, operands)
    state = operands.state.astype(jnp.promote_types(operands.value.dtype, jnp.float32))
    rows, length = operands.query.shape[:2]
    params = {name: getattr(operands, name) for name in _PARAMETERS}
    tokens = {name: x for name in _TOKEN_FIELDS if (x := getattr(operands, name)) is not None}
    if "log_decay" in tokens and tokens["log_decay"].ndim == 1:
        tokens["log_decay"] = jnp.broadcast_to(tokens["log_decay"], operands.value.shape[:3])
    if hooks.substeps > 1:
        for name in ("key", "value", "beta"):
            if name in tokens:
                x = tokens[name]
                tokens[name] = x.reshape(rows, length, hooks.substeps, *x.shape[2:])
    starts = jnp.zeros((rows, length), bool) if operands.starts is None else operands.starts
    steps = jax.tree.map(lambda x: jnp.moveaxis(x, 1, 0), (starts, tokens))

    def one_token(state, inputs):
        first, fields = inputs
        state = jnp.where(first.reshape(rows, *([1] * (state.ndim - 1))), 0.0, state)
        out, _, state = step(hooks, recurrence.Step(state, **fields, **params))
        return state, out

    def walked(state, tokens):
        return jax.lax.scan(one_token, state, tokens)

    if segment is None or length <= segment:
        state, out = walked(state, steps)
    else:
        full = length // segment * segment
        blocks = jax.tree.map(lambda x: x[:full].reshape(-1, segment, *x.shape[1:]), steps)
        state, out = jax.lax.scan(jax.checkpoint(walked), state, blocks)
        out = out.reshape(full, *out.shape[2:])
        if full < length:
            state, tail = jax.checkpoint(walked)(state, jax.tree.map(lambda x: x[full:], steps))
            out = jnp.concatenate((out, tail))
    return jnp.moveaxis(out, 0, 1), state


def release(hooks: recurrence.Hooks) -> str | None:
    """The upstream library a form's family has a release of, whose own code is its oracle (testing.md): fla's
    for the delta rule, its simple GLA (lightning attention's, `recurrence_chunk.simple_gla`) and RWKV6
    (`recurrence_chunk.rwkv6`), mamba_ssm's for the rated scan; None for a write gate without the delta
    rule, whose oracle is the recurrence a token at a time (`token_by_token`)."""
    if hooks.delta or recurrence_chunk.simple_gla(hooks) or recurrence_chunk.rwkv6(hooks):
        return "fla"
    return "mamba_ssm" if hooks.rated else None


def oracle(hooks: recurrence.Hooks, dtype) -> str | None:
    """A cell's independent oracle at `dtype` (testing.md): its form's release (`release`) where the run's
    declaration admits that release's products for the dtype (`recurrence_chunk.upstream_precision`: fp32's
    TF32 at no more than the default) and its route takes the release's numbers (a simple GLA's under the
    fast forms alone, `recurrence_chunk.fast_rounding`), else None, the recurrence a token at a time: no run
    of the release computes the call's numbers there."""
    found = release(hooks)
    taken = hooks.delta or hooks.rated or recurrence_chunk.fast_rounding(dtype)
    return found if found is not None and taken and recurrence_chunk.upstream_precision(dtype) else None


def against_the_portable_math(label: str, dew_fn, portable_fn, draw, truth_fn, seeds: int) -> str | None:
    """`dew_fn`'s distance from float64 against Dew's own chunk math's (`portable_fn`, the portable math),
    each leaf's pooled RMS ratio over the first `seeds` draws (`draw(seed)`, `truth_fn` the float64 truth on
    them): reported beside a cell's verdict, never judged (testing.md: Dew's own chunk math is no cell's
    reference). Computed once a site (`map_judge.sharded`'s one unit): by the map task that holds it, the
    judge reading it back, which draws nothing; None in every other map task."""
    from map_judge import sharded

    def distance(start: int, stop: int) -> str:
        del start, stop
        def compiled(fn):
            return fn if hasattr(fn, 'lower') else jax.jit(fn)

        arms = {"dew": compiled(dew_fn), "portable": compiled(portable_fn)}
        truth = compiled(truth_fn)
        errors: dict[str, dict[str, list[float]]] = {}
        for seed in range(seeds):
            drawn = draw(seed)
            with jax.enable_x64(new_val=True):
                exact = [np.asarray(x, np.float64) for x in jax.tree.leaves(truth(*widened(drawn)))]
            for arm, fn in arms.items():
                for (path, leaf), true in zip(jax.tree_util.tree_flatten_with_path(fn(*drawn))[0],
                                             exact, strict=True):
                    errors.setdefault(jax.tree_util.keystr(path), {}).setdefault(arm, []).append(
                        float(np.mean((np.asarray(leaf, np.float64) - true) ** 2)))
        return ", ".join(f"{name} {np.sqrt(sum(arms['dew']) / max(sum(arms['portable']), 1e-300)):.3g}"
                         for name, arms in errors.items())

    found = sharded(f"{label}, against the portable math", distance, 1, upto=1)
    return None if found is None else found[0]


def stepped(hooks: recurrence.Hooks, state, query, key, value, log_decay, beta):
    """A decode token of `hooks` through `recurrence.step`: `(output, state')`."""
    token = recurrence.Step(state, query=query, key=key, value=value, log_decay=log_decay, beta=beta)
    out, _, updated = recurrence.step(hooks, token)
    return out, updated


TURNED = recurrence.Hooks(decay='scalar', delta=False, write_gate=True, skip=True, turns=KEY_WIDTH // 2 - 2)
"""Mamba-3's form: a decay a head's, a write gate, the skip, and the state's first key pairs turned each token
(`Hooks.turns`), two pairs unturned. Its sites' oracle is the recurrence a token at a time, the spec's own
where the upstream has no form at the cell's dtype (docs/design/testing.md's recurrence cells): mamba_ssm's
Mamba-3 (`mamba3_siso_combined`, state-spaces/mamba e9594ce1c) casts its queries, keys, values, trapezoid
and angles to bf16 (mamba_ssm/ops/triton/mamba3/mamba3_siso_combined.py:384-392) and turns a token by
`tanh(angle) pi dt` (angle_dt.py:94, bounded), so an fp32 call's arbitrary turns have none there; its bf16
layer sites are held to it recorded (row 7923)."""

UNDECAYED = recurrence.Hooks(decay='none', delta=False, write_gate=True, skip=True)
"""A linear write gate with its skip under no decay: the form whose launch properties the Rime tests below
hold, which Rime's launches train while they refuse the linear rule's training of a decay a head (ledger
21335, `recurrence_chunk._trains_decay`), the properties none of the decay's. A turned state turns under a
head's decay alone, so Rime's launches take a turned call's forward alone."""


OJA = recurrence.Hooks(decay='vector', erase='values', scale=KEY_WIDTH ** -0.5)
"""Oja's rule with a gate a value dimension (`Hooks.erase` 'values', fla's gated_oja_rule), row 9028."""


def oja_edge(state, key, value, beta):
    """A decode token of Oja's rule over one key, a query of one, no decay and scale one, in fp32 (`OJA`'s
    through `recurrence.step`): `(output, memory)` of a memory `state` `[Dv]`, a key `key` `[1]`, values
    `value` `[Dv]` and a write gate `beta`."""
    def held(x, *shape):
        return jnp.reshape(jnp.asarray(x, jnp.float32), (1, 1, *shape))

    token = recurrence.Step(held(state, 1, len(state)), query=held([1.0], 1), key=held(key, 1),
                            value=held(value, len(value)), log_decay=jnp.zeros((1, 1), jnp.float32),
                            beta=held(beta))
    out, _, updated = recurrence.step(dataclasses.replace(OJA, decay='scalar', scale=1.0), token)
    return out.ravel(), updated.ravel()


@pytest.mark.parametrize(('state', 'key', 'value', 'beta', 'expected'), [
    ([-2.0 ** 127], [2.0 ** 127], [1.0], 0.25, [-2.0 ** 126]),
    ([2.0 ** 120, 0.0], [0.0], [2.0 ** -60, 1.0], 2.0 ** -100, [2.0 ** 120, -2.0 ** -40]),
    ([2.0 ** 127] * 4, [0.0], [0.5] * 4, 0.25, [2.0 ** 127 - 2.0 ** 125] * 4)],
    ids=['a correction past the largest', 'a gated value past the least', 'an ungated read past the largest'])
@pytest.mark.usefixtures('accurate_forms')
def test_an_oja_decode_tokens_gate_scales_its_formed_correction(state, key, value, beta, expected):
    """A decode token of Oja's rule (`oja_edge`) under the accurate forms (`Numerics.accurate`), its
    memory and output exact in fp32: the gated correction `beta k - beta v^T S^T` one exact sum, which neither
    its ungated parts past fp32's largest (2^128) nor `beta v` past its least (2^-160) loses; the fast forms
    sum it in fp32 as the reference does."""
    out, updated = oja_edge(state, key, value, beta)
    assert (out.tolist(), updated.tolist()) == (expected, expected)


@pytest.mark.usefixtures('accurate_forms')
def test_an_oja_decode_tokens_gate_gradient_sums_its_terms_exactly():
    """The gate's derivative of a decode token of Oja's rule (`oja_edge`) under the accurate forms
    (`Numerics.accurate`) at a memory `[2^31, 2, 0, 0]`, values of 1/2 and a key of 2^30: its write's `k`
    2^30 and its erase's read `v^T S^T` 2^30 + 1, summed exactly, give twice its second output's -1, where
    each rounded apart cancelled to zero."""
    def second(beta):
        return 2.0 * oja_edge([2.0 ** 31, 2.0, 0.0, 0.0], [2.0 ** 30], [0.5] * 4, beta)[0][1]

    assert float(jax.grad(second)(jnp.float32(0.25))) == -1.0


RWKV7_FLOOR = -math.exp(-0.5)
"""RWKV7's least log decay, `w = exp(-e^{-1/2} sigmoid(x))`'s."""

ADDITIVE = recurrence.Hooks(decay='vector', erase='additive', scale=KEY_WIDTH ** -0.5)
"""RWKV7's additive diagonal plus low rank, a token erasing along its own vector the state it enters beside
its write (`recurrence_chunk._erases_laid`, `recurrence_forms.Transition.erased`)."""

UNTIED = recurrence.Hooks(decay='vector', erase='untied', scale=KEY_WIDTH ** -0.5)
"""GDN-2's and Comba's erase vectors of their own under a decay a key dimension's, which laid tokens take."""

STRIDED = {
    "two updates a token": (recurrence.Hooks(decay='scalar', substeps=2, scale=KEY_WIDTH ** -0.5), 2),
    "three updates a token": (recurrence.Hooks(decay='vector', substeps=3, scale=KEY_WIDTH ** -0.5), 3),
    "untied erase": (UNTIED, 2)}
"""The calls whose token is laid updates (`recurrence_chunk._laid`), each with its updates a token:
DeltaProduct's (`Hooks.substeps`, Gated DeltaProduct's decay a head over two, a decay a key dimension over
three) and an untied erase's two."""


@pytest.mark.parametrize('stride', [2, 4])
@pytest.mark.parametrize('delta', [True, False], ids=['delta rule', 'plain write'])
@pytest.mark.parametrize(('decay', 'width'), [('scalar', KEY_WIDTH), ('vector', 1)],
                         ids=["a head's decay", "a key dimension's decay over one key"])
def test_a_strided_walk_reads_every_strided_update_alone(stride, delta, decay, width):
    """The portable walk reading every `stride`-th update alone (`xla_mainloop`'s `readout_stride`, row
    15159): given only those updates' queries, `[B, S / stride, H, Dk]`, its outputs are the full walk's at
    those updates bit for bit and its final memory the full walk's, a strided call's tokens read without the
    others' work formed and dropped; a decay a key dimension's over keys one wide too, whose pairs the forms
    take a head's way (`decays.paired`, row 21291)."""
    hooks = recurrence.Hooks(decay=decay, delta=delta, write_gate=not delta, scale=width ** -0.5)
    (given,) = draw(hooks, packed=False, seed=15159, length=4 * CHUNK, key_width=width)

    def walked(query, readout_stride):
        return recurrence_mainloop.xla_mainloop(
            recurrence_mainloop.Tiles(CHUNK), query, given.key, given.value, given.log_decay, given.beta,
            scale=hooks.scale, delta=delta, readout_stride=readout_stride)

    out, final = walked(given.query, 1)
    read, read_final = walked(given.query[:, stride - 1::stride], stride)
    assert read.shape[1] == given.query.shape[1] // stride
    np.testing.assert_array_equal(np.asarray(read), np.asarray(out[:, stride - 1::stride]))
    np.testing.assert_array_equal(np.asarray(read_final), np.asarray(final))


@pytest.mark.parametrize('case', list(STRIDED))
@pytest.mark.parametrize('packed', PACKED, ids=['one sequence', 'packed'])
def test_a_strided_call_on_the_portable_walk_is_as_exact_as_its_tokens(case, packed):
    """A call whose token is laid updates (`STRIDED`) on the portable math, its walk reading each token's
    last update alone (`xla_mainloop`'s `readout_stride`, row 15159): its output, final memory and every
    operand's gradient on par from float64 with the recurrence a token at a time (check 1), over one
    sequence and packed documents."""
    hooks, stride = STRIDED[case]
    del stride

    def drawn(seed):
        (operands,) = draw(hooks, packed=packed, seed=seed)
        # The output's cotangent a token's each, the token's updates laid apart.
        seeded = cotangents(operands, seed)
        if hooks.substeps > 1:
            # A token's updates' keys, values and write gates in turn, `substeps` a token (`Hooks.substeps`).
            (updates,) = draw(dataclasses.replace(hooks, substeps=1), packed=False, seed=seed,
                              length=operands.query.shape[1] * hooks.substeps)
            operands = dataclasses.replace(operands, key=updates.key, value=updates.value, beta=updates.beta)
        # Every draw's documents alike (`draw`'s), taken by the arms, no gradient's leaf.
        return dataclasses.replace(transitioned(hooks, operands, seed), starts=None), seeded

    starts = draw(hooks, packed=packed, seed=0)[0].starts

    def documented(run):
        return lambda given: run(dataclasses.replace(given, starts=starts))

    ours = jax.jit(with_gradients(documented(lambda given: chunk_on('xla', hooks, given, chunk_size=CHUNK))))
    truth = jax.jit(with_gradients(documented(functools.partial(token_by_token, hooks))))
    assert_as_exact(ours, truth, drawn, f"the portable walk of a strided call, {case}", seeds=8,
                    truth_fn=truth)


def test_a_strided_call_on_rimes_launches_reads_each_tokens_last_update():
    """A DeltaProduct call of two updates a token (`Hooks.substeps`) named onto Rime's chunked launches, its
    token's updates laid in turn (`recurrence_chunk._laid`), at an H100's facts: its output each token's last
    update's, the same launches' over the laid updates read at every second one bit for bit, and its final
    memory theirs; Rime's launches read every update, the op dropping the rest."""
    from generation_support import interprets

    hooks = recurrence.Hooks(decay='scalar', substeps=2, scale=KEY_WIDTH ** -0.5)
    # Values 16 wide, the narrowest Rime's launches lay; 16-bit tokens, as a layer hands them over.
    (given,) = draw(hooks, packed=False, seed=8281, value_width=16)
    (updates,) = draw(dataclasses.replace(hooks, substeps=1), packed=False, seed=8282, value_width=16,
                      length=given.query.shape[1] * 2)
    sixteen = functools.partial(jnp.asarray, dtype=jnp.bfloat16)
    given = dataclasses.replace(given, query=sixteen(given.query), key=sixteen(updates.key),
                                value=sixteen(updates.value), beta=updates.beta)
    query, g, *_ = recurrence_chunk._substeps_laid(2, given.query, given.log_decay, None, None, None)
    laid = dataclasses.replace(given, query=query, log_decay=g)
    # Rime's launches lower to their composites' meaning off a GPU, not an interpreter's.
    with generation.assumed("sm90" if interprets() else None):
        out, final = chunk_on('rime', hooks, given, chunk_size=CHUNK)
        every, last = chunk_on('rime', dataclasses.replace(hooks, substeps=1), laid, chunk_size=CHUNK)
    assert out.shape == given.query.shape[:2] + given.value.shape[2:]
    np.testing.assert_array_equal(np.asarray(out), np.asarray(every[:, 1::2]))
    np.testing.assert_array_equal(np.asarray(final), np.asarray(last))


@pytest.mark.parametrize('hooks', [UNTIED, dataclasses.replace(UNTIED, erase='read')],
                         ids=['untied erase', 'undeclared reads'])
def test_a_delta_rules_erase_of_its_own_takes_rimes_launches(hooks):
    """The delta rule's erase along vectors of its own (GDN-2's and Comba's untied erase, its laid tokens in
    their common dtype) and along reads of its own not declared unit (`Hooks.unit_reads`), each a transition
    of its own the template takes none of, at an H100's facts, its tokens and erase vectors 16-bit as a layer
    hands them over: the delta rule's selector takes Rime's chunked launches for its forward and its
    gradient, not the portable math (a handoff of every transition of its own ahead of Rime's needs sent both
    there, and an untied erase laid its tokens in its decay's fp32)."""
    # Its values 16 wide, the narrowest Rime's launches lay.
    (given,) = draw(hooks, packed=False, seed=20254, value_width=16)
    query, key, value = (jnp.asarray(x, jnp.bfloat16) for x in (given.query, given.key, given.value))
    erased = dataclasses.replace(given, query=query, key=key, value=value, erase_read=key,
                                 erase_key=key if hooks.erase == 'untied' else None)

    def loss(query, key, value):
        out, final = chunk(hooks, dataclasses.replace(erased, query=query, key=key, value=value),
                           chunk_size=CHUNK)
        return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)

    # The gradient's trace selects the forward's kernel and the training product's.
    with generation.assumed("sm90"), generation.routes() as found:
        jax.eval_shape(jax.grad(loss, argnums=(0, 1, 2)), erased.query, erased.key, erased.value)
    kernels = {route.kernel for route in found if route.choice == "gated_delta_rule"}
    assert kernels == {"rime"}, found


@pytest.mark.parametrize("widths", [(16, 16), (11, 9)], ids=["whole", "partial"])
def test_an_untied_erase_on_rimes_launches_is_as_exact_as_a_16_bit_chunked_reference(widths):
    """GDN-2's and Comba's untied erase (`UNTIED`) on Rime with whole or partial key and value tiles.
    Its tokens and erase vectors are 16-bit, on par from float64 with its two tokens a token
    (the erase, keys `a` read along `b` under its decay and gate, then the write, no decay or read, its
    query on the second) chunked as the upstream's kernels round them (`sixteen_bit_chunked`, an
    implementation of its own), the truth its recurrence a token at a time (check 1): its output, final
    memory and every operand's gradient. An erase read along the keys, or one laid update's gradient landing
    on the other, moves its leaves far past the reference's."""
    from generation_support import interprets

    sixteen = functools.partial(jnp.asarray, dtype=jnp.bfloat16)

    def drawn(seed):
        (operands,) = draw(UNTIED, packed=False, seed=seed, key_width=widths[0], value_width=widths[1])
        laid = transitioned(UNTIED, operands, seed)
        laid = dataclasses.replace(laid, **{name: sixteen(getattr(laid, name))
                                            for name in ('query', 'key', 'value', 'erase_key', 'erase_read')})
        return laid, cotangents(laid, seed)

    def on_rime(given):
        # Rime's launches lower to their composites' meaning off a GPU, not an interpreter's.
        with generation.assumed("sm90" if interprets() else None):
            return chunk_on('rime', UNTIED, given, chunk_size=CHUNK)

    def reference(given):
        def laid(first, second):
            # A token's two updates each written to its own slot, apart from the launches' own laying.
            rows, tokens, *rest = first.shape
            slots = jnp.zeros((rows, 2 * tokens, *rest), jnp.result_type(first, second))
            return slots.at[:, 0::2].set(first).at[:, 1::2].set(second)

        zero = jnp.zeros_like
        out, final = sixteen_bit_chunked(
            laid(zero(given.query), given.query), laid(given.erase_key, given.key),
            laid(zero(given.value), given.value), laid(given.log_decay, zero(given.log_decay)),
            laid(given.beta, given.beta), given.state, laid(given.erase_read, zero(given.erase_read)))
        return out[:, 1::2], final

    assert_as_exact(jax.jit(with_gradients(on_rime)), jax.jit(with_gradients(reference)), drawn,
                    "an untied erase on Rime's launches", seeds=8,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, UNTIED))))


def test_a_forked_linear_pullback_keeps_the_selected_state_instead_of_every_slot():
    """All documents enter the same slots in both calls. Unused table capacity must not grow
    the tape by a copy of those slots per chunk."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    hooks = UNDECAYED
    operands, _ = narrowed_draw(hooks, 0, value_width=16)
    fork = entering_documents(operands, by_firsts=True)

    def held_bytes(slots):
        def run(query, beta):
            given = dataclasses.replace(fork, query=query, beta=beta, held=slots)
            return chunk_on("rime", hooks, given)

        with generation.assumed("sm90"):
            saved = saved_residuals(run, fork.query, fork.beta)
        return sum(aval.size * aval.dtype.itemsize for aval, _ in saved if isinstance(aval, ShapedArray))

    assert held_bytes(2 * HELD) == held_bytes(HELD)


@pytest.mark.parametrize("rated", [False, True])
def test_a_float64_scan_keeps_the_low_bits_of_its_writes_on_a_gpu(rated):
    """The step and its cotangent carry bits a float32 state cannot represent."""
    hooks = recurrence.Hooks(decay="scalar", delta=False, rated=rated, write_gate=not rated)
    with jax.enable_x64(new_val=True), jax.default_matmul_precision("default"), generation.assumed("sm90"):
        x = jnp.ones((1, CHUNK + 1, 1, 16), jnp.float64)
        basis = jnp.zeros_like(x).at[..., 0].set(1.0)
        write = 1.0 + 2 ** -30
        gate = jnp.zeros(x.shape[:-1], x.dtype).at[:, -1].set(write)
        decay = {"rate": jnp.zeros((1,), x.dtype)} if rated else {"log_decay": jnp.zeros_like(gate)}

        def scan(values):
            out, final = chunk(hooks, Chunk(basis, basis, values, beta=gate, **decay))
            return out[0, -1, 0, 0], final[0, 0, 0, 0]

        (out, final), gradient = jax.jit(jax.value_and_grad(scan, has_aux=True))(x)
        np.testing.assert_array_equal([out, final, gradient[0, -1, 0, 0]], [write] * 3)


@pytest.mark.parametrize("packed", [False, True])
def test_a_linear_writes_reset_cuts_the_earlier_states_gradient_through_the_skip(packed):
    """A gated linear write read after its update, its skip cancelling the readout, on Rime's chunked
    launches: each token's write takes the readout's whole gradient, and a reset cuts the earlier state's."""
    from generation_support import interprets

    x = jnp.ones((1, CHUNK + 1, 1, 16), jnp.bfloat16)
    basis = jnp.zeros_like(x).at[..., 0].set(1)
    gate = jnp.zeros(x.shape[:-1], jnp.float32).at[:, -1].set(1.0 + 2 ** -10)
    state = jnp.zeros((1, 1, 16, 16), jnp.float32)
    starts = (jnp.arange(x.shape[1])[None] == CHUNK) if packed else None

    def loss(memory, writes):
        call = Chunk(basis, basis, x, beta=writes, state=memory, skip=-jnp.ones((1,), jnp.float32),
                     starts=starts)
        out, final = chunk_on("rime", UNDECAYED, call)
        return out[0, -1, 0, 0].astype(jnp.float32), final[0, 0, 0, 0]

    with generation.assumed("sm90" if interprets() else None):
        _, (dmemory, dwrites) = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(state, gate)
    np.testing.assert_array_equal(dmemory[0, 0, 0, 0], 0 if packed else 1)
    np.testing.assert_array_equal(dwrites[0, :, 0], np.arange(x.shape[1]) == CHUNK if packed
                                  else np.ones(x.shape[1]))


def test_a_turned_call_on_rimes_launches_reads_its_documents_frames():
    """A turned call (`TURNED`, Mamba-3's state turning its key pairs) of packed documents named onto Rime's
    chunked launches at an H100's facts: its output and final memory bit for bit those of the same launches,
    unturned, over its queries, keys and entering memory in its documents' frames (`turned.bound`, each
    value head's), Rime's launches taking a turned call through its frames (`_turned_or_plain`)."""
    from generation_support import interprets

    from dew.nn.kernels import recurrence_turned as turned

    # Values 16 wide, the narrowest Rime's launches lay; 16-bit tokens, as a layer hands them over.
    (given,) = draw(TURNED, packed=True, seed=7420, value_width=16)
    sixteen = functools.partial(jnp.asarray, dtype=jnp.bfloat16)
    given = dataclasses.replace(given, query=sixteen(given.query), key=sixteen(given.key),
                                value=sixteen(given.value))
    heads = given.value.shape[2]
    query, key = (jnp.repeat(x, heads // x.shape[2], axis=2) for x in (given.query, given.key))
    query, key, state, _, _ = turned.bound(query, key, given.value, given.state, None, given.turn,
                                           given.starts, None)
    framed = dataclasses.replace(given, query=query, key=key, state=state, turn=None)
    # Lowered for an H100 off a GPU, its launches their composites' meaning there: an interpreted assumption
    # targets no GPU compiler, whose Rime launches no selector admits (`generation.rime_capability`).
    with generation.assumed("sm90" if interprets() else None):
        out, final = chunk_on('rime', TURNED, given, chunk_size=CHUNK)
        unturned = dataclasses.replace(TURNED, turns=0)
        plain_out, plain_final = chunk_on('rime', unturned, framed, chunk_size=CHUNK)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(plain_out))
    np.testing.assert_array_equal(np.asarray(final), np.asarray(plain_final))


def transitioned(hooks: recurrence.Hooks, operands, seed: int):
    """`operands` with `hooks`' transition's own: erase vectors of unit norm (`erase_key`, `erase_read`;
    RWKV7's, additive, `a` scaled so `a b^T` stays inside the decay, a key's `exp(g) / 2` at most), or a log
    decay along the values in (-1, 0) (`value_decay`). An additive erase's log decays RWKV7's, in
    `[-exp(-1/2), 0]`, every seventh at its least."""
    rng = np.random.default_rng([9029, seed])
    if hooks.erase == 'additive':
        steps = rng.uniform(RWKV7_FLOOR, 0.0, operands.log_decay.shape)
        steps[:, ::7] = RWKV7_FLOOR
        operands = dataclasses.replace(operands, log_decay=hosted(steps))
    keys = operands.key.shape
    if hooks.erase in ('untied', 'additive'):
        a, b = (unit(rng.standard_normal(keys)) for _ in range(2))
        if hooks.erase == 'additive':
            a = 0.5 * np.exp(np.asarray(operands.log_decay, np.float64))[:, :, :keys[2]] * a
        operands = dataclasses.replace(operands, erase_key=hosted(a), erase_read=hosted(b))
    if hooks.value_decay:
        across = rng.uniform(-1.0, 0.0, operands.value.shape)
        operands = dataclasses.replace(operands, value_decay=hosted(across))
    return operands


def test_an_additive_erases_decay_gradient_is_its_decays_alone():
    """RWKV7's additive erase (`Hooks.erase` 'additive', `S' = D S - a (b^T S)`) through the chunked op, one
    token of no decay (`g = 0`) and no write over a memory `(1, 2^-27)`, erase vectors `b = (1, 0)` and `a =
    (0, 1/2)`: its final memory's second key's gradient by the decay exactly 2^-27, the decay's alone, the
    erase reading the memory before its decay independent of it (`recurrence_forms.Transition.erased`, row
    9670). Laid as the delta rule's correction of the decayed memory (`b exp(-g)` read through `D S`), its
    decay entered twice, the second key's `2^-27 - 1/2` rounded to `-1/2` before its decay, and the two
    cancelled to zero (row 9029)."""
    hooks = recurrence.Hooks(decay='scalar', erase='additive', scale=1.0)

    def held(x, *shape):
        return jnp.reshape(jnp.asarray(x, jnp.float32), shape)

    def second(log_decay):
        operands = Chunk(held([1.0, 0.0], 1, 1, 1, 2), held([0.0, 0.0], 1, 1, 1, 2), held([1.0], 1, 1, 1, 1),
                         log_decay=log_decay, beta=held([1.0], 1, 1, 1),
                         state=held([1.0, 2.0 ** -27], 1, 1, 2, 1), erase_key=held([0.0, 0.5], 1, 1, 1, 2),
                         erase_read=held([1.0, 0.0], 1, 1, 1, 2))
        return chunk(hooks, operands)[1][0, 0, 1, 0]

    assert float(jax.grad(second)(jnp.zeros((1, 1, 1), jnp.float32))[0, 0, 0]) == 2.0 ** -27


def assert_finite_where_float64_is(operands, seeded, hooks=TURNED) -> None:
    """`hooks`' chunked op over `operands` on the portable math, its output and every gradient under the
    cotangents `seeded`: finite wherever the recurrence a token at a time's in float64 is a normal float32,
    the leaf named where one is not (a mark's gradient, float0, skipped)."""
    ours = jax.jit(with_gradients(lambda given: chunk_on('xla', hooks, given, chunk_size=CHUNK)))(operands,
                                                                                                   seeded)
    with jax.enable_x64(new_val=True), on_float64_device():
        exact = jax.jit(with_gradients(lambda given: token_by_token(hooks, given)))(*widened((operands,
                                                                                              seeded)))
    leaves = jax.tree_util.tree_leaves_with_path(ours)
    for (path, made), truth in zip(leaves, jax.tree.leaves(exact), strict=True):
        if not jnp.issubdtype(made.dtype, jnp.floating):
            continue
        held = normal_float32(np.asarray(truth))
        wrong = held & ~np.isfinite(np.asarray(made, np.float64))
        assert not wrong.any(), (jax.tree_util.keystr(path), int(wrong.sum()))


def test_a_turned_documents_discarded_memory_keeps_every_gradient_finite():
    """A one-token turned call whose token begins a document (its memory entering, every entry 2^127,
    discarded), a query of its first key, zero keys, values, turns and log decays, an output cotangent of 2
    on each of its first two value columns: its output and every gradient finite wherever float64's is a
    normal float32, the turns' zero, where the turns' gradient contracted the discarded memory with the
    output's cotangent before its zero readers took it out, 2^128 then 0 times inf (row 8519)."""
    (operands,) = draw(TURNED, packed=False, seed=0, length=1)
    zero = {name: jnp.zeros_like(getattr(operands, name)) for name in ('key', 'value', 'log_decay', 'turn')}
    first = jnp.zeros_like(operands.query).at[..., 0].set(1.0)
    operands = dataclasses.replace(operands, query=first,
                                   beta=jnp.ones_like(operands.beta),
                                   state=jnp.full_like(operands.state, 2.0 ** 127),
                                   starts=jnp.ones(operands.value.shape[:2], bool), **zero)
    d_out = jnp.zeros_like(operands.value).at[..., :2].set(2.0)
    seeded = (d_out, jnp.zeros_like(operands.state))
    assert_finite_where_float64_is(operands, seeded)


ENTRY_CASES = ["three levels beside the largest", "the levels' own ties"]
"""Entry writes whose terms cancel across exponent bands beside a surviving last one: three levels beside
the largest of drawn factors, and those levels as `contract_support.CANCELLING_LEVELS` gives them, each key
and value scaled by a drawn power of two, so its products keep their exact ties (row 8840). A tie and a band
below two that cancel are the aligned sum's own cases (tests/test_aligned_sum.py)."""


@pytest.mark.usefixtures("accurate_forms")
@pytest.mark.parametrize("case", ENTRY_CASES)
@pytest.mark.parametrize("values_first", [False, True], ids=["keys first", "values first"])
def test_an_entry_write_of_cancelling_terms_is_its_exact_sum(values_first, case):
    """A document's entry write (`forked_documents.entry_write`) of cancelling terms across exponent bands
    beside a surviving last term, under the accurate forms (terms past fp32's range are theirs alone): its
    write, its tangent along the weight and the weight's gradient on par from float64 with the surviving last
    term alone (check 1, row 8715), in both layouts, where three levels cancelling beside the largest summed
    to inf (row 8757)."""
    from dew.nn.kernels.forked_documents import entry_write

    def draw(seed):
        case_id = ENTRY_CASES.index(case)
        rng = np.random.default_rng([8715, seed, int(values_first), case_id])
        rows = 16
        if case == "the levels' own ties":
            keys, values = (np.asarray(part) for part in zip(*CANCELLING_LEVELS, strict=True))
            key = (keys[:, None] * 2.0 ** -rng.integers(0, 4, (rows, 1, 4))).astype(np.float32)
            terms = (values[:, None] * 2.0 ** -rng.integers(1, 4, (rows, 1, 4))).astype(np.float32)
        else:
            k0 = (2.0 ** 26 * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            k1 = (2.0 * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            k2 = rng.uniform(0.5, 0.9, (rows, 1, 4)).astype(np.float32)
            k3 = rng.uniform(0.5, 0.9, (rows, 1, 4)).astype(np.float32)
            key = np.concatenate([k0, k1, k2, k1, k2, k0, k3], axis=1)
            v0 = (2.0 ** 127 * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            v1 = (2.0 ** 127 * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            v2 = (2.0 ** 103 * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            last = (0.5 * np.finfo(np.float32).max * rng.uniform(0.5, 0.9, (rows, 1, 4))).astype(np.float32)
            terms = np.concatenate([v0, v1, -v2, -v1, v2, -v0, last], axis=1)
        value = np.swapaxes(terms, -1, -2) if values_first else terms
        weight = rng.uniform(0.5, 1.0, (rows, 1, 1)).astype(np.float32)
        dweight = rng.uniform(0.5, 1.0, (rows, 1, 1)).astype(np.float32)
        cotangent = rng.uniform(-0.05, 0.05, (rows, 4, 4)).astype(np.float32)
        return (jnp.asarray(key), jnp.asarray(value), jnp.asarray(weight), jnp.asarray(dweight),
                jnp.asarray(cotangent))

    def evaluated(written):
        def run(key, value, weight, dweight, cotangent):
            out, tangent = jax.jvp(lambda w: written(key, value, w), (weight,), (dweight,))
            _, pull = jax.vjp(lambda w: written(key, value, w), weight)
            return out, tangent, pull(cotangent)[0]

        return jax.jit(run)

    def formula(key, value, weight):
        if values_first:
            return weight * jnp.einsum("...vr,...rk->...vk", value, key)
        return weight * jnp.einsum("...rk,...rv->...kv", key, value)

    def surviving(key, value, weight):
        return formula(key[:, -1:], value[:, :, -1:] if values_first else value[:, -1:], weight)

    ours = evaluated(lambda k, v, w: entry_write(k, v, w, values_first=values_first))
    exact_surviving = evaluated(surviving)
    assert_as_exact(ours, exact_surviving, draw,
                    f"entry_write cancelling bands, values_first={values_first}, case={case}",
                    seeds=FEWEST_SEEDS, truth_fn=exact_surviving)


TURNED_LONG = 512
"""A long turned row's tokens: its documents' angles each a few hundred tokens' turns."""

LONG_DOCUMENTS = ((0, 150, 330), (0, 210, 400))
"""Each long row's documents' first tokens: three documents of 110 to 210 tokens a row."""


def short_memory_draw(seed: int, forked: bool):
    """`draw`'s (`entered_draw`'s where `forked`, its entry writes too) operands of `TURNED_LONG` tokens for
    `TURNED`, each token's log decay in (-3, -2), a memory keeping a few tokens, and cotangents."""
    if forked:
        operands, seeded = entered_draw(TURNED, seed, entries=True, length=TURNED_LONG)
    else:
        (operands,) = draw(TURNED, packed=False, seed=seed, length=TURNED_LONG)
        seeded = cotangents(operands, seed)
    rng = np.random.default_rng([seed, 7419])
    log_decay = hosted(rng.uniform(-3.0, -2.0, operands.log_decay.shape))
    return dataclasses.replace(operands, log_decay=log_decay), seeded


@pytest.mark.parametrize('layout', ['one sequence', 'packed', 'forked'])
def test_a_turned_states_long_documents_under_a_short_memory_are_as_exact_as_the_recurrence(layout):
    """A state that turns its key pairs (`Hooks.turns`) over long documents (`TURNED_LONG` tokens,
    `LONG_DOCUMENTS`) under a decay keeping a few tokens (`short_memory_draw`), through the portable math,
    against the recurrence a token at a time (each document alone from its table slot's memory where
    forked): output, final memory and every operand's gradient from float64 (check 1). Every document reads
    in its own last token's frame (`recurrence_turned`): read in frames from its root's first
    token and turned back, a recent write took two roundings of a whole turn the recurrence's takes none of,
    the final memory's worst row 9.6 times the recurrence's (main's per-chunk frames 8.9; row 7419). Its
    oracle the recurrence: `TURNED`'s note."""
    if layout == 'forked':
        assert_forked_on_par('xla', TURNED, functools.partial(short_memory_draw, forked=True),
                             f'xla {TURNED} long forked documents under a short memory', seeds=32,
                             documents=LONG_DOCUMENTS)
        return

    def turned(operands, starts=None):
        return chunk_on('xla', TURNED, dataclasses.replace(operands, starts=starts), chunk_size=CHUNK)

    def tokens(operands, starts=None):
        return token_by_token(TURNED, dataclasses.replace(operands, starts=starts))

    assert_packed_on_par(turned, tokens, functools.partial(short_memory_draw, forked=False),
                         f'{TURNED} long documents under a short memory', packed=layout == 'packed',
                         documents=LONG_DOCUMENTS, length=TURNED_LONG, seeds=32)


DOCUMENTS = ((0, 23, 40), (0, 9, 48))
"""Each row's packed documents' first tokens under `draw`'s `packed`."""


def entered_draw(hooks, seed: int, entries: bool = False, length: int = LENGTH,
                 value_width: int | None = None, *, leaves: bool = False):
    """`draw`'s packed operands of `length` tokens (values `value_width` wide where given) over a table of
    `GIVEN` memories a row, with `entries` an entry write a document (`Chunk.entry_key`: two terms a document,
    a weight a value head), and cotangents of the output and the row's last memory or all its stores."""
    (operands,) = draw(hooks, packed=True, seed=seed, length=length, value_width=value_width)
    keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), 9), 6)
    given = 0.3 * jax.random.normal(keys[0], (ROWS, GIVEN, *operands.state.shape[1:]))
    out = jax.random.normal(keys[1], operands.value.shape)
    final = jax.random.normal(keys[2], (ROWS, HELD, *given.shape[2:]) if leaves else operands.state.shape)
    # The documents' bounds and slots are the call's structure, which the arms close over: no gradient.
    drawn = dataclasses.replace(operands, state=given, starts=None, leaves=leaves)
    if entries:
        documents = len(DOCUMENTS[0])
        drawn = dataclasses.replace(
            drawn,
            entry_key=0.3 * jax.random.normal(keys[3], (ROWS, documents, 2, *operands.key.shape[2:])),
            entry_value=0.3 * jax.random.normal(keys[4], (ROWS, documents, 2, *operands.value.shape[2:])),
            entry_weight=jax.random.uniform(keys[5], (ROWS, documents, operands.value.shape[2])))
    return drawn, (out, final)


def _entry_writes(operands):
    """All documents' independent weighted sums of rank-one entry writes, document-major."""
    if operands.entry_key is None:
        return None
    work = jnp.promote_types(operands.entry_value.dtype, jnp.float32)
    group = operands.entry_value.shape[3] // operands.entry_key.shape[3]
    key = jnp.repeat(operands.entry_key.astype(work), group, axis=3)
    written = jnp.einsum('bdrhk,bdrhv->bdhkv', key, operands.entry_value.astype(work))
    return jnp.swapaxes(operands.entry_weight[..., None, None] * written, 0, 1)


def entering_documents(operands, documents=DOCUMENTS, by_firsts: bool = False, added: bool = False, *,
                       loads=None, stores=None, adds=None):
    """`operands` with `documents` (default `DOCUMENTS`) a forked call's, entering `loads`/`stores`
    (default `FORKED`) by starts or `Chunk.firsts` (`by_firsts`), and adding `adds` (`ADDS` when `added`)."""
    loads = jnp.asarray([row[0] for row in FORKED] if loads is None else loads, jnp.int32)
    stores = jnp.asarray([row[1] for row in FORKED] if stores is None else stores, jnp.int32)
    adds = jnp.asarray(ADDS if adds is None else adds, jnp.int32) if (added or adds is not None) else None
    firsts = jnp.asarray(documents, jnp.int32) if by_firsts else None
    starts = None if by_firsts else jnp.asarray(marked(documents, operands.query.shape[1]))
    return dataclasses.replace(operands, starts=starts, firsts=firsts, loads=loads, stores=stores,
                               adds=adds, held=HELD)


def _neutral(hooks: recurrence.Hooks, name: str) -> float:
    """A padded token's value of field `name` under `hooks` (`stacked_documents`'): zero, or where the hooks
    form the decay and the write gate from pre-activations (`recurrence.gated`), one far below zero."""
    formed = name == 'gate' or (name == 'beta' and hooks.gates is not None)
    return -1e30 if formed else 0.0


def document_by_document(hooks, operands, run=None, documents=DOCUMENTS, added: bool = False, *,
                         loads=None, stores=None, adds=None):
    """Each document of `operands` run alone through `run(hooks, piece)` (`token_by_token` where None),
    entering its `loads` table slot (default `FORKED`), plus `adds` (`ADDS` when `added`) and entry write,
    storing into `stores`; k-th documents run padded in one call (`stacked_documents`, `_neutral`)."""
    run = token_by_token if run is None else run
    spans = document_spans(documents, operands.query.shape[1])
    count = len(documents[0])
    longest = max(end - begin for _, begin, end in spans)

    def padded(name, x):
        scale = hooks.substeps if name in ("key", "value", "beta") else 1
        pieces = [(r, lo * scale, hi * scale) for r, lo, hi in spans]
        fields = stacked_documents(x, pieces, longest * scale, _neutral(hooks, name))
        return jnp.swapaxes(fields.reshape(len(documents), count, *fields.shape[1:]), 0, 1)

    fields = {name: padded(name, x) for name in _TOKEN_FIELDS if (x := getattr(operands, name)) is not None}
    given = operands.state.shape[1]
    rows = jnp.arange(len(documents))
    load_slots = jnp.asarray([row[0] for row in FORKED] if loads is None else loads).T
    store_slots = jnp.asarray([row[1] for row in FORKED] if stores is None else stores).T
    add_rows = ADDS if added and adds is None else adds
    add_slots = None if add_rows is None else jnp.asarray(add_rows).T
    # One-based slots, with an immutable zero at slot 0; writing the discard slot cannot alias
    # an entering memory.
    table = jnp.pad(operands.state, ((0, 0), (1, HELD + 1), *((0, 0),) * (operands.state.ndim - 2)))

    def step(table, token):
        fields, load, store, extra, entry = token
        initial = table[rows, load]
        if extra is not None:
            initial = initial + table[rows, extra]
        if entry is not None:
            initial = initial + entry
        piece = dataclasses.replace(operands, **fields, state=initial, starts=None, loads=None, stores=None,
                                    adds=None, held=0, leaves=False, entry_key=None, entry_value=None,
                                    entry_weight=None)
        out, final = run(hooks, piece)
        dest = jnp.where(store > 0, given + store, table.shape[1] - 1)
        return table.at[rows, dest].set(final), (out, final)

    inputs = (fields, load_slots, store_slots, add_slots, _entry_writes(operands))
    table, (outputs, finals) = jax.lax.scan(step, table, inputs)

    def flat(x):
        return jnp.swapaxes(x, 0, 1).reshape(len(spans), *x.shape[2:])

    outputs, last = joined_documents(flat(outputs), flat(finals), spans, len(documents))
    return outputs, table[:, given + 1:-1] if operands.leaves else last


def test_a_decoder_of_equal_gated_delta_net_layers_traces_the_portable_walk_once():
    """A Qwen3.5 toy decoder (tests/architecture_cases.py's, three equal gated delta net layers) traced
    unrolled for its training step on the portable math: each layer's walk the one trace (`_walk_once`: the
    forms its facts derive once, the walk one jitted function), where every layer derived its forms and
    traced its walk again, 0.65 s a layer (a 4B decoder's plan spent 70 s of its trace there, row 5556)."""
    model = tiny_models.build_model("causal_transformer+qwen35", dtype="float32")
    tokens = jnp.arange(2 * 16, dtype=jnp.int32).reshape(2, 16) % 16
    params = nn.unbox(model.init(jax.random.key(0), tokens))["params"]

    def loss(params):
        return jnp.sum(model.apply({"params": params}, tokens).astype(jnp.float32))

    with generation.chosen(gated_delta_rule='xla', layer_scan='plain'):
        graph = jax.make_jaxpr(jax.grad(loss))(params)
    # Each of the walk's traces (the step's forward, and the one its linearization takes) the three layers'.
    layers = collections.Counter(id(equation.params["jaxpr"]) for equation in equations(graph)
                                 if equation.params.get("name") == "recurrence_walk")
    assert layers and set(layers.values()) == {3}, layers


def test_fla_refuses_a_forked_call_named_or_handed_to_it():
    """fla's varlen port runs a call's documents as sequences of their own in parallel, so no forked call
    (`Chunk.loads`), whose documents enter earlier documents' finals, is one it takes (inherently). A forked
    call naming it (`generation.chosen`), and its table of memories `[B, S', Hv, Dk, Dv]` handed to its rule
    directly, are refused alike: the selector's typed refusal, its reason and row, never a shape's error."""
    from dew.nn.kernels.selection import KernelRefused

    hooks = HOOKS[4]
    operands = entering_documents(entered_draw(hooks, 0)[0])
    with pytest.raises(KernelRefused) as named:
        chunk_on('fla', hooks, operands, chunk_size=CHUNK)
    assert recurrence_chunk.PORT_FORKED in named.value.refusals
    g = jnp.zeros(operands.value.shape[:3])
    with pytest.raises(KernelRefused) as handed:
        recurrence_chunk.fla_rule(operands.query, operands.key, operands.value, g, g, operands.state)
    assert handed.value.refusals == [recurrence_chunk.PORT_FORKED]


def test_the_runs_accurate_forms_hand_a_16_bit_call_on_from_rimes_launches():
    """Rime's chunked launches round a call's states and scores at the upstream's points, the run's fast
    forms' numbers (`recurrence_chunk._rime_forms`): a 16-bit forked delta rule at an H100's facts that its
    selector gives Rime's launches under the fast forms is handed on from them under the accurate forms,
    named or not, to a kernel that keeps them whole, the forms its route's refusal."""
    from dew.nn.numerics import Numerics

    hooks = HOOKS[4]
    operands = entering_documents(narrowed_draw(hooks, 0, value_width=16)[0])

    def routed(**named):
        with generation.routes() as found, generation.chosen(**named):
            jax.eval_shape(lambda: chunk(hooks, operands, chunk_size=CHUNK))
        return [route for route in found if route.choice == 'gated_delta_rule']

    with generation.assumed("sm90"):
        assert {route.kernel for route in routed()} == {'rime'}
        with generation.run_precision(Numerics(forms="accurate")):
            chosen, named = routed(), routed(gated_delta_rule='rime')
            assert chosen and all(route.kernel != 'rime' for route in chosen), chosen
            assert named and all(route.kernel != 'rime' and route.preferred == 'rime'
                                 and route.refusal.code == 'forms' for route in named), named


def assert_forked_on_par(kernel: str, hooks, draw, site: str, *, seeds: int, alone: bool = False,
                         documents=DOCUMENTS, by_firsts: bool = False, added: bool = False,
                         trained: bool = True) -> None:
    """A forked call on `kernel` (`entering_documents` of `draw`'s operands; `Chunk.loads`: a request's
    questions entering its shared part's final memory, a chain's each its predecessor's): its output, the
    row's last memory and every operand's gradient, the given memories' included, against each document a
    sequence of its own from its table slot's memory in the row's order (`document_by_document`), through
    `kernel`'s call where `alone`, else the recurrence a token at a time, which in float64 is their truth
    (check 1); `documents` its rows' first tokens (`DOCUMENTS` where not given), given by their first slots
    alone where `by_firsts` (`entering_documents`); where `added`, each document adding its `ADDS` slot
    (`Chunk.adds`); its output and the row's last memory alone where not `trained`, the draw's cotangent
    unread."""
    def judged(fn):
        return with_gradients(fn) if trained else lambda operands, cotangent: fn(operands)

    def ours(operands):
        out, final = chunk_on(kernel, hooks, entering_documents(operands, documents, by_firsts, added),
                              chunk_size=CHUNK)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    @functools.partial(jax.jit, static_argnums=0)
    def own(hooks, piece):
        return chunk_on(kernel, hooks, piece, chunk_size=CHUNK)

    def theirs(operands):
        out, final = document_by_document(hooks, operands, own if alone else None, documents, added)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    wide = jax.jit(judged(lambda operands: document_by_document(hooks, operands, documents=documents,
                                                                added=added)))

    # The gate widens the truth's inputs (`reference_error._truth_and_terms`).
    reference = jax.jit(judged(theirs))
    assert_as_exact(jax.jit(judged(ours)), dew_path(reference) if alone else reference, draw, site,
                    seeds=seeds, truth_fn=wide)


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize('entries', [False, True], ids=["slots alone", "entry writes"])
@pytest.mark.parametrize('hooks', [HOOKS[4], HOOKS[8]], ids=["a head's decay", "a key dimension's decay"])
def test_a_forked_call_on_rimes_walks_is_as_exact_as_each_document_alone(hooks, entries):
    """A forked call on Rime's chunked delta rule (`rime_delta.local_rule`, its launches' meanings off a GPU):
    each document entering its slot of the table of memories (`Chunk.loads`; the chunk and forks tables its
    walks read, laid from the documents' firsts, `rime_delta.document_tables`) and a storing one leaving its
    final in a held slot, its output, the row's last memory and every operand's gradient, the given memories'
    included, a 16-bit call's (`narrowed_draw`), on par from float64 with each document a call of its own on
    the same rule from its slot's memory (check 1, the truth each alone the recurrence a token at a time): the
    states' walk taking up a slot, and the gradient's walk adding a document's entering gradient to its slot's
    and a held slot's to its leaver's final, the same launches' arithmetic; with `entries` each document
    adding its entry write to the memory it enters (`Chunk.entry_key`, `Forked.entry`), its gradient the
    memory's it entered."""
    from dew.nn.kernels import rime_delta
    from dew.nn.kernels.forked_documents import Forked

    def ours(operands):
        forked = entering_documents(operands, by_firsts=True)
        entry = Forked.of(forked, None, forked.firsts, jnp.float32).entry
        written = None if entry is None else recurrence_chunk._entry_writes(entry, forked.value.shape[2])
        tokens = (forked.query, forked.key, forked.value, forked.log_decay, forked.beta, forked.state)
        out, final = rime_delta.local_rule(*tokens, None, None, forked.firsts, forked.loads, forked.stores,
                                           written, scale=hooks.scale, held=HELD)
        return out.astype(jnp.float32), final.astype(jnp.float32)

    def alone(hooks, piece):
        return rime_delta.local_rule(piece.query, piece.key, piece.value, piece.log_decay, piece.beta,
                                     piece.state, scale=hooks.scale)

    def theirs(operands):
        out, final = document_by_document(hooks, operands, jax.jit(alone, static_argnums=0))
        return out.astype(jnp.float32), final.astype(jnp.float32)

    # The gate widens the truth's inputs (`reference_error._truth_and_terms`), its outputs theirs.
    truth = jax.jit(with_gradients(lambda operands: document_by_document(hooks, operands)))
    assert_as_exact(jax.jit(with_gradients(ours)), dew_path(jax.jit(with_gradients(theirs))),
                    ShapedAlike(functools.partial(narrowed_draw, hooks, entries=entries, value_width=16)),
                    f"rime {hooks} a forked call's documents{' with entry writes' * entries}, against each "
                    "alone", seeds=8, truth_fn=truth)


@pytest.mark.parametrize('kernel', ['xla', 'rime'])
def test_a_call_in_lanes_leaves_what_each_of_its_documents_does_alone(kernel):
    """Documents that each begin at a multiple of a chunk's tokens (`Chunk.lane`, a server's prompts in
    lanes, the last lane's padding before its tokens), one of a lane and a half beside two of a lane and less,
    and one of a whole row: the output, and the memory each leaves in the slot it stores it in
    (`Chunk.leaves`), zero at a slot none does, on par from float64 with each document alone from the memory
    it enters (check 1)."""
    from generation_support import interprets

    hooks, lane, lanes = HOOKS[4], recurrence.CHUNK_SIZE, 4
    # Each row's documents, by the lane each begins at and its tokens.
    documents = [(0, 0, 100), (0, 2, 30), (0, 3, 64), (1, 0, 4 * 64)]

    def places(first: int, tokens: int) -> np.ndarray:
        """A document's tokens' places in its row: its lanes' in turn, the last's at its end."""
        whole = (tokens - 1) // lane * lane
        return first * lane + np.r_[:whole, whole + lane - (tokens - whole):whole + lane]

    def given(seed: int) -> tuple[Chunk]:
        (operands,) = draw(hooks, packed=False, seed=seed, length=lanes * lane, value_width=16)
        entering = 0.3 * np.random.default_rng([seed, 2]).standard_normal(
            (ROWS, lanes, *operands.state.shape[1:]))
        narrow = {name: getattr(operands, name).astype(jnp.bfloat16 if kernel == 'rime' else jnp.float32)
                  for name in ('query', 'key', 'value')}
        return (dataclasses.replace(operands, state=jnp.asarray(entering, jnp.float32), **narrow),)

    def in_lanes(operands: Chunk):
        loads, stores = np.zeros((2, ROWS, lanes), np.int32)
        starts, valid = np.zeros((2, ROWS, lanes * lane), bool)
        for row, first, tokens in documents:
            at = np.count_nonzero(loads[row])
            loads[row, at], stores[row, at] = first + 1, first + math.ceil(tokens / lane)
            starts[row, first * lane], valid[row, places(first, tokens)] = True, True
        out, left = chunk_on(kernel, hooks, dataclasses.replace(
            operands, starts=jnp.asarray(starts), valid=jnp.asarray(valid), loads=jnp.asarray(loads),
            stores=jnp.asarray(stores), held=lanes, leaves=True, lane=lane, independent=True),
            chunk_size=lane)
        return jnp.where(valid[..., None, None], out, 0).astype(jnp.float32), left

    def alone(kernel: str, operands: Chunk):
        out, left = jnp.zeros_like(operands.value), jnp.zeros_like(operands.state)
        for row, first, tokens in documents:
            at = places(first, tokens)
            own, final = chunk_on(kernel, hooks, dataclasses.replace(operands, state=operands.state[
                row:row + 1, first], **{name: getattr(operands, name)[row:row + 1, at] for name in (
                    'query', 'key', 'value', 'log_decay', 'beta')}), chunk_size=lane)
            out = out.at[row, at].set(own[0].astype(out.dtype))
            left = left.at[row, first + math.ceil(tokens / lane) - 1].set(final[0].astype(left.dtype))
        return out.astype(jnp.promote_types(out.dtype, jnp.float32)), left

    with generation.assumed("sm90" if kernel == 'rime' and interprets() else None):
        assert_as_exact(jax.jit(in_lanes), jax.jit(functools.partial(alone, kernel)), given,
                        f"{kernel} documents in lanes against each alone", seeds=8,
                        truth_fn=jax.jit(functools.partial(alone, 'xla')))


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize('entries, by_firsts', [(False, False), (True, False), (False, True)],
                         ids=["slots alone", "entry writes", "by firsts alone"])
@pytest.mark.parametrize('hooks', [HOOKS[4], HOOKS[8], TURNED],
                         ids=["a head's decay", "a key dimension's decay", "turned memory"])
def test_a_forked_call_named_onto_rime_takes_its_launches_as_each_document_alone(hooks, entries, by_firsts):
    """A forked call with the delta rule's kernel named Rime's (`RIME_DELTA`, its selector admitting a call
    whose documents each enter one slot, `PortCase.slots`, each with its entry write where `entries`) at an
    H100's facts, a 16-bit call: its output, the row's last memory and every gradient (the entry writes'
    terms' among them) on par from float64 with each document alone on Rime's route (`assert_forked_on_par`,
    check 1); its documents given by their starts or by their first slots alone (`by_firsts`: no
    `Chunk.starts`), its chunks laid from the documents' firsts either way (`rime_delta.document_tables`).
    A turned child loads a parent into its own basis: its output and the row's last memory alone, Rime's
    launches refusing the training of its decay a head (`recurrence_chunk._trains_decay`, ledger 21335)."""
    from generation_support import interprets

    # Rime's launches lower to their composites' meaning off a GPU, not an interpreter's; its values 16 wide,
    # the narrowest its launches lay.
    with generation.assumed("sm90" if interprets() else None):
        drawn = ShapedAlike(functools.partial(narrowed_draw, hooks, entries=entries, value_width=16))
        site = f"rime {hooks} a forked call's documents{' with entry writes' * entries} on its route"
        assert_forked_on_par('rime', hooks, drawn, site, seeds=8, alone=True, by_firsts=by_firsts,
                             trained=hooks is not TURNED)


@pytest.mark.check1_shards(seeds=80, per_task=40)
@pytest.mark.parametrize('hooks', [HOOKS[4], HOOKS[9], HOOKS[6], FORMED[0], *FORMED[9:12]], ids=str)
def test_documents_entering_memories_of_their_own_are_as_exact_as_each_alone(hooks):
    """80 draws, 40 a task: at 40 a skip's and a gated decay's bias's gradients, two entries a head, were
    inconclusive; compiling its seven forms' programs dominates a cold task, its draws little beside it, and
    a task of more draws holds the memory a task of one does.
    The portable math's walk over a forked call, each document laid from a chunk's edge and its table slot's
    memory taken up there, the stored finals kept in the walk's table (`xla_mainloop`, `_walk`), against
    each document a sequence of its own the recurrence a token at a time (`assert_forked_on_par`): a slot
    entered twice sums both documents' gradients. The readouts reaching a document's entering memory at its
    first token among them (RWKV6's, the delta rule's read before its update, a write gate's own write
    weighed): a window refused RWKV6's, its memory entering mid-chunk."""
    assert_forked_on_par('xla', hooks, functools.partial(entered_draw, hooks),
                         f'xla {hooks} a forked call\'s documents', seeds=80)


def _bf16(operands, *extra):
    return dataclasses.replace(operands, **{name: getattr(operands, name).astype(jnp.bfloat16)
                                            for name in ('query', 'key', 'value', *extra)
                                            if getattr(operands, name) is not None})


def narrowed_draw(hooks, seed: int, entries: bool = False, value_width: int | None = None):
    """`entered_draw`'s operands (its entry writes where `entries`, values `value_width` wide where given)
    with their queries, keys, values and write gate in bf16, a 16-bit call as the recurrence template's fast
    backward trains it (`mainloop_backward.fast_backward_form`)."""
    operands, seeded = entered_draw(hooks, seed, entries=entries, value_width=value_width)
    return _bf16(operands, 'beta'), seeded


@pytest.mark.parametrize("leaves", [False, True], ids=["last", "stored"])
def test_a_turned_forked_call_adding_a_slot_is_as_exact_as_each_alone(leaves):
    """A turned forked call whose documents add a second table slot (`Chunk.adds` under `Hooks.turns`, row
    8284): its output, returned memories and every gradient (including the storing document's turns) on par
    with each document alone. A returned store takes its own gradient and those of both its readers."""
    assert_forked_on_par('xla', TURNED, functools.partial(entered_draw, TURNED, entries=True, leaves=leaves),
                         f"xla {TURNED} forked documents adding a slot, leaves={leaves}",
                         seeds=32, added=True)


def _gradient_arms(hooks, starts, **shape):
    """Each draw changes only the differentiable operands. Both routes and the token oracle see
    the same fixed document starts."""
    def drawn(seed):
        operands, = draw(hooks, packed=False, seed=seed, **shape)
        operands = _bf16(operands)
        return operands, cotangents(operands, seed)

    def restarted(fn):
        return jax.jit(with_gradients(lambda operands: fn(dataclasses.replace(operands, starts=starts))))

    return drawn, restarted, restarted(functools.partial(token_by_token, hooks))


def documents_alone(hooks, run, documents):
    """`run(operands)` (`(out, final)` of a call's operands) of packed rows with each of `documents`'
    documents (and a row's tokens before its first, which continue its given memory) a row of its own,
    unpacked, padded with tokens that leave a memory as it is (`stacked_documents`, `_neutral`): each document
    from a chunk's first token, the layout a packed call took before its rows kept their own chunks. Returns
    the rows' outputs, each row's final memory its last document's."""
    def laid_alone(operands):
        rows, length = operands.query.shape[:2]
        pieces = document_spans(documents, length)
        longest = max(end - begin for _, begin, end in pieces)
        laid = {name: stacked_documents(getattr(operands, name), pieces, longest, _neutral(hooks, name))
                for name in _TOKEN_FIELDS if getattr(operands, name) is not None}
        entering = jnp.stack([operands.state[row] if begin == 0 and 0 not in documents[row]
                              else jnp.zeros_like(operands.state[row]) for row, begin, _ in pieces])
        alone = dataclasses.replace(operands, **laid, state=entering, starts=None)
        out, final = run(alone)
        return joined_documents(out, final, pieces, rows)

    return laid_alone


@pytest.mark.parametrize("name", ["rwkv6/bf16/one sequence", "rwkv6/bf16/packed", "lightning"])
def test_the_linear_walk_on_rime_is_as_exact_as_fla(name):
    """Lightning attention and RWKV6 on Rime's fast bf16 route. Compare the output, final memory
    and every gradient with recorded fla-core and the independent float64 token recurrence. Lightning's
    decay its heads' slopes, constants of its layer (`lightning.lightning_slopes`), is held still: Rime's
    launches train no decay a head's gradient (`recurrence_chunk._trains_decay`, ledger 21335)."""
    from fla_sites import RECORDED, SIMPLE_RECORDED, ruled, simple_gla, sites
    from generation_support import interprets
    from reference_error import as_given, declared_seeds, indexed_recording, recording

    site = sites()[name]
    simple = simple_gla(site.hooks)
    source = SIMPLE_RECORDED if simple else RECORDED
    seeds = declared_seeds(source)[name]
    leaves = tuple(leaf for leaf in site.leaves if not (simple and leaf == "dg"))
    exact = functools.partial(token_by_token, site.hooks)
    inputs, reference, truth = indexed_recording(
        recording(source), name, seeds, inputs_of=site.arrays, leaves=leaves,
        truth_fn=jax.jit(lambda arrays: ruled(exact, arrays, leaves)))
    walk = functools.partial(chunk_on, "rime", site.hooks)

    def run(index, arrays):
        del index
        return ruled(walk, arrays, leaves)

    with generation.assumed("sm90" if interprets() else None):
        assert_as_exact(jax.jit(formed("fast", run)), as_given(reference), inputs, name, seeds=seeds,
                        truth_fn=as_given(truth))


RIME_DOCUMENTS = ((0, 23, 24, 40, 64, 101), (9, 48, 130))
"""Packed rows of `RIME_LENGTH` tokens' documents' first tokens on Rime's chunks (`chunked.CHUNK`, 64 tokens):
three starting within one chunk, one a token long, one on a chunk's first token, one in a tail chunk, and a
row's first continuing its given memory past its first token into its second chunk."""

RIME_LENGTH = 160
"""Rows of two whole chunks of Rime's and a tail."""


@pytest.mark.check1_shards(seeds=8, per_task=8)
@pytest.mark.parametrize('hooks', [HOOKS[4], HOOKS[8]], ids=["a head's decay", "a key dimension's decay"])
def test_a_packed_call_on_rimes_launches_lays_its_rows_on_their_own_chunks(hooks):
    """A 16-bit packed call on Rime's chunked delta rule (`rime_delta.local_rule`, its launches' meanings off
    a GPU) laid on its rows' own chunks however many documents they hold (`chunked.dense_table`: `ceil(T /
    C)` chunks a row, each marking the documents starting at its rows, so its per-chunk states never grow
    with its documents): its output, final memory and every operand's gradient on par from float64 (check 1)
    with each document a call of its own on the same rule (`documents_alone`), the truth the recurrence a
    token at a time, over `RIME_DOCUMENTS`."""
    from dew.nn.kernels import rime_delta

    def on_rime(operands):
        return rime_delta.local_rule(operands.query, operands.key, operands.value, operands.log_decay,
                                     operands.beta, operands.state, operands.starts, scale=hooks.scale)

    sample, restarted, truth = _gradient_arms(hooks, marked(RIME_DOCUMENTS, RIME_LENGTH), length=RIME_LENGTH,
                                              value_width=16)

    def drawn(seed):
        operands, gradients = sample(seed)
        # One short-memory head. Its 39-token document decays enough that computing a ratio
        # through the reset into the next document would overflow, even with a zero key.
        begin, end, _ = RIME_DOCUMENTS[1]
        decay = operands.log_decay.at[1, begin:end, 0].add(-3.0)
        return dataclasses.replace(operands, log_decay=decay), gradients

    # Both layouts must run the same launches. The separate native accuracy site
    # compares their bf16 rule with upstream FLA and the float64 token recurrence.
    alone = restarted(documents_alone(hooks, on_rime, RIME_DOCUMENTS))
    assert_as_exact(restarted(on_rime), dew_path(alone), drawn,
                    f'rime {hooks} over packed rows, against each document alone', seeds=8, truth_fn=truth)


RATED = recurrence.Hooks(decay='scalar', rated=True, delta=False, skip=True)
WHOLE = recurrence.Hooks(decay='scalar', delta=False, write_gate=True, skip=True)
"""A rated decay (`rate` times the write gate) and the same log decay given whole."""

RATED_SEEDS = 8
"""The rated-decay site's declared seeds, sized paired by `seeds_for` on armada."""


def rated_draw(seed: int) -> tuple:
    """A decode token over a memory and a chunked sequence, each with its write gate in [0, 0.5), a rate a
    head in [-2, -0.1) and a skip: `(token, sequence)`, each a dict of the step's or chunk's operands."""
    rng = np.random.default_rng(seed)
    # The token's heads of 128 keys (`stepped`).
    rows, heads, width, stepped = 2, 2, 16, 128
    rate = -jnp.asarray(rng.uniform(0.1, 2.0, (heads,)), jnp.float32)
    skip = jnp.asarray(rng.standard_normal((heads,)), jnp.float32)
    token = {name: jnp.asarray(rng.standard_normal((rows, heads, stepped)), jnp.float32)
             for name in ('query', 'key', 'value')}
    token |= {'state': jnp.asarray(rng.standard_normal((rows, heads, stepped, stepped)), jnp.float32),
              'beta': jnp.asarray(rng.uniform(0.0, 0.5, (rows, heads)), jnp.float32), 'rate': rate,
              'skip': skip}
    sequence = {name: jnp.asarray(rng.standard_normal((rows, LENGTH, heads, width)), jnp.float32)
                for name in ('query', 'key', 'value')}
    steps = jnp.asarray(rng.uniform(0.0, 0.5, (rows, LENGTH, heads)), jnp.float32)
    sequence |= {'beta': steps, 'rate': rate, 'skip': skip}
    return token, sequence


def decayed(hooks, token: dict, sequence: dict, launch=recurrence.step) -> tuple:
    """`hooks`' decode token on the `launch` and on its reference, and its chunked sequence on the portable
    math, `rated_draw`'s operands read as `hooks` reads them: a rated decay's rate, or that rate times the
    write gate given whole as the log decay."""
    def operands(given: dict, leading) -> dict:
        given = dict(given)
        rate = given.pop('rate')
        return given | ({'rate': rate} if hooks.rated else {'log_decay': rate[leading] * given['beta']})

    stepped = [step(hooks, recurrence.Step(**operands(token, (None, slice(None)))))[::2]
               for step in (launch, recurrence.step_reference)]
    chunked = chunk_on('xla', hooks, Chunk(**operands(sequence, (None, None, slice(None)))), chunk_size=CHUNK)
    return (*stepped, chunked)


def test_a_rated_decay_is_its_log_decay():
    """A rated decay (`rate` times the write gate) steps a decode token, on the launch and on its reference,
    and a chunked sequence on the portable math as the same log decay given whole: on par with the whole
    decay's from float64 over the site's seeds (check 1), whose truth is the reference's arithmetic in
    float64: the launch takes no float64 operands (interpreted under x64, its key sums' loop failed to
    lower, i32 against i64, once the interpreter joined two halves as a GPU does)."""
    assert_as_exact(functools.partial(decayed, RATED), functools.partial(decayed, WHOLE), rated_draw,
                    'a rated decay against its log decay', seeds=RATED_SEEDS,
                    truth_fn=functools.partial(decayed, WHOLE, launch=recurrence.step_reference))


@pytest.mark.parametrize("hooks", [FORMED[0], UNDECAYED], ids=["delta rule", "write gate and skip"])
def test_a_call_of_16_bit_keys_and_fp32_values_launches_rime_in_their_common_dtype(hooks):
    """A call of bf16 queries and keys and fp32 values on Rime's launches, at an H100's facts and lowered to
    their composites' meaning off a GPU: its launches take the operands' common dtype, fp32, the one its
    planner is asked of (`port_case`; `rime_rule`'s `dtype`), and a skip's wide read of its values none
    narrower: its output and every operand's gradient as exact as the portable math's (check 1). Launched
    in the keys' bf16, its values rounded to it, they were not."""
    from generation_support import rime_routes

    def drawn(seed):
        (given,) = draw(hooks, packed=False, seed=seed, value_width=16)
        given = dataclasses.replace(given, query=jnp.asarray(given.query, jnp.bfloat16),
                                    key=jnp.asarray(given.key, jnp.bfloat16))
        return given, cotangents(given, seed)

    def on(kernel):
        def run(given):
            with rime_routes("sm90"):
                return chunk_on(kernel, hooks, given, chunk_size=CHUNK)
        return run

    assert_as_exact(jax.jit(with_gradients(on('rime'))), jax.jit(with_gradients(on('xla'))), drawn,
                    "16-bit keys and fp32 values on Rime's launches", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(with_gradients(functools.partial(token_by_token, hooks))))


def test_a_16_bit_skips_training_compiles_its_values_gradient_wide():
    """A bf16 write gate with a skip (`UNDECAYED`), its forward and gradient compiled for an H100
    (`kernel_compile.lowered_for`), read at the launches XLA makes of Rime's recurrence composites: its
    backward emits its values' gradient `dV_new` fp32 (`bwd_dq_dh`'s `wide`), which the skip's adds to before
    it rounds, no fallback to the portable math among them."""
    from jax.extend.mlir import ir
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import reached_operations, rime_launch, typed

    (given,) = draw(UNDECAYED, packed=False, seed=0, value_width=16)
    given = dataclasses.replace(given, **{name: jnp.asarray(getattr(given, name), jnp.bfloat16)
                                          for name in ('query', 'key', 'value')})
    shaped = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), (given, cotangents(given, 0)))

    def launch(operation):
        name = rime_launch(operation)
        if name != "rime.recurrence_chunk_bwd_dq_dh":
            return None
        stated = ir.DictAttr(operation.attributes["composite_attributes"])
        attrs = {stated[at].name: stated[at].attr for at in range(len(stated))}
        return typed(operation.results), "wide" in attrs and ir.BoolAttr(attrs["wide"]).value

    with generation.routes() as found:
        launches = reached_operations(lowered_for(jax.jit(with_gradients(
            lambda given: chunk(UNDECAYED, given, chunk_size=CHUNK))), shaped, "sm90"), launch)
    assert {route.kernel for route in found if route.choice in ("ssd", "gated_delta_rule")} == {"rime"}, found
    backward = [results for results, wide in launches if wide]
    assert backward and all(results[2][1] == "f32" for results in backward), launches


def test_xla_ssd_does_not_spread_an_overflowing_memory_cotangent():
    hooks = recurrence.Hooks(decay='scalar', rated=True, delta=False)
    zeros = jnp.zeros((1, 64, 1, 16), jnp.float32)
    query = zeros.at[0, (0, 8), 0, 8].set(1.0)
    state = jnp.zeros((1, 1, 16, 16), jnp.float32)
    operands = Chunk(query, zeros, zeros, beta=jnp.zeros((1, 64, 1), jnp.float32),
                     rate=-jnp.ones((1,), jnp.float32), state=state)
    big = np.float32(2.0 ** 127)
    d_out = zeros.at[0, 0, 0, 0].set(-big).at[0, 8, 0, 0].set(big)
    d_final = state.at[0, 0, 8, 0].set(big)

    def loss(memory):
        out, final = chunk_on('xla', hooks, dataclasses.replace(operands, state=memory), chunk_size=64)
        return jnp.sum(out * d_out) + jnp.sum(final * d_final)

    gradient = np.asarray(jax.jit(jax.grad(loss))(state))[0, 0]
    expected = np.zeros_like(gradient)
    expected[8, 0] = gradient[8, 0]
    np.testing.assert_array_equal(gradient, expected)
    # The reverse scan may overflow before the opposite read cotangent cancels the extra contribution.
    assert gradient[8, 0] in (big, np.inf)


def _value_gradient(run, hooks, operands):
    """The gradient of `run(hooks, operands)`'s output summed, its cotangent ones, in the values."""
    def loss(value):
        out, _ = run(hooks, dataclasses.replace(operands, value=value))
        return jnp.sum(out.astype(jnp.promote_types(out.dtype, jnp.float32)))

    return jax.grad(loss)(operands.value)


def test_a_value_read_by_the_write_and_the_skip_rounds_its_gradient_once():
    """A 16-bit value both the recurrence writes and the skip adds (`D v`), their value gradients nearly
    cancelling (`D` near -1 against a write gate near 1): its gradient sums both in the working precision and
    rounds once, as the recurrence a token at a time does (`recurrence_chunk._read_once`). Rounded to bf16
    apart and added in it, the sum kept neither's low bits: a write gate's value gradient's worst row 11.6
    times the token recurrence's (row 5447)."""
    hooks = recurrence.Hooks(decay='none', delta=False, write_gate=True, skip=True)
    operands = Chunk(query=jnp.full((1, 1, 1, 1), 1.0078125, jnp.bfloat16),
                     key=jnp.ones((1, 1, 1, 1), jnp.bfloat16), value=jnp.ones((1, 1, 1, 8), jnp.bfloat16),
                     beta=jnp.full((1, 1, 1), 0.99609375, jnp.bfloat16),
                     skip=jnp.array([-0.9999], jnp.float32), state=jnp.zeros((1, 1, 1, 8), jnp.float32))

    dew = jax.jit(lambda x: _value_gradient(lambda hooks, x: chunk_on('xla', hooks, x), hooks, x))(operands)
    reference = jax.jit(lambda x: _value_gradient(token_by_token, hooks, x))
    with jax.enable_x64(new_val=True):
        truth = reference(widened((operands,))[0])
    assert_rounds_where_the_reference_does(dew, reference(operands), truth, 'a write and a skip of one value')


@pytest.mark.parametrize("read", ["output", "value gradient"])
def test_a_write_and_a_skip_of_one_value_on_rimes_launches_add_before_they_round(read):
    """A 16-bit write gate's call with a skip (`D v`) on Rime's launches, at an H100's facts and lowered to
    their composites' meaning off a GPU, whose write and skip nearly cancel (`D` near -1 against a write gate
    near 1): its launches' output, and the values' gradient through them (`dV_new`), stay wide where the
    skip's adds to them in the working precision, and round once, as the recurrence a token at a time does.
    Rounded to bf16 before the skip's sum, each kept none of the launches' low bits: Mamba-2's step write
    gate's output 28 times the reference's. Its output's cotangent is ones, exact in bf16, the dtype the
    launches' products read it in (`rime_delta._backward`'s fast-form contract): the gradient's site is
    `dV_new`'s own rounding, not a wide cotangent's."""
    from generation_support import rime_routes

    hooks = UNDECAYED
    unit = jnp.zeros((1, 1, 1, 16), jnp.bfloat16).at[..., 0].set(1)
    operands = Chunk(query=unit * 1.0078125, key=unit, value=jnp.ones((1, 1, 1, 16), jnp.bfloat16),
                     beta=jnp.full((1, 1, 1), 0.99609375, jnp.bfloat16),
                     skip=jnp.array([-0.9999], jnp.float32), state=jnp.zeros((1, 1, 16, 16), jnp.float32))

    def read_of(run, operands):
        return run(hooks, operands)[0] if read == "output" else _value_gradient(run, hooks, operands)

    with rime_routes("sm90"):
        dew = jax.jit(lambda x: read_of(lambda hooks, x: chunk_on('rime', hooks, x), x))(operands)
    reference = jax.jit(lambda x: read_of(token_by_token, x))
    with jax.enable_x64(new_val=True):
        truth = reference(widened((operands,))[0])
    assert_rounds_where_the_reference_does(dew, reference(operands), truth,
                                           f'a write and a skip on Rime, {read}')


def test_a_step_write_gates_chunked_reference_is_its_recurrence_where_it_rounds_nothing():
    """A 16-bit step write gate's check 1 reference (`recurrence_matrix._chunked`: its linear rule chunked as
    the upstream's kernels round it, its gates its step's, its skip added before the output rounds) computes
    its form: in float64, where its roundings round nothing, its output, final memory and every operand's
    gradient are the recurrence a token at a time's, within float64's rounding, so the 16-bit roundings alone
    part it from the truth."""
    import recurrence_matrix

    case = {"generation": "sm90", "form": "write gate", "kernel": "rime", "dtype": "bfloat16",
            "documents": "one"}
    with jax.enable_x64(new_val=True):
        drawn = widened(recurrence_matrix._drawn(case, 0))
        chunked = jax.jit(recurrence_matrix._chunked(case))(*drawn)
        token = jax.jit(with_gradients(recurrence_matrix._truth(case)))(*drawn)
    for (path, ours), theirs in zip(jax.tree_util.tree_flatten_with_path(chunked)[0], jax.tree.leaves(token),
                                    strict=True):
        assert_rows_near(ours, theirs, jax.tree_util.keystr(path), scaled=1e-9)


PORTABLE_SEEDS = 8
"""The portable rule's differentiation sites' declared draws (check 1), sized by `seeds_for` (paired, on
armada): the remat rung's gradients, the public seam's tangents, two forwards and a TPU's scan under
forward mode."""


def test_a_rated_scan_traced_for_a_jvp_on_a_tpu_gives_its_tangent():
    """A rated scan the TPU's Pallas scan tiles takes in reverse mode alone, its custom VJP giving no tangent
    (row 1869, audit K2): Mamba-2's SSD scan (`mamba2.SSD` without its skip, whose own custom VJP refuses a
    jvp, row 1933) traced for `jax.jvp` (`forward_mode_attention`) on an assumed v6e gives its tangent, on par
    with the scan's on this CPU over the draws (check 1), truth its float64 run."""
    import dataclasses

    from dew.nn.attention import forward_mode_attention
    from dew.nn.mixers.mamba2 import SSD

    hooks = dataclasses.replace(SSD, skip=False)

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 6)
        x, direction = (jax.random.normal(key, (1, 64, 4, 16)) for key in keys[:2])
        B, C = (jax.random.normal(key, (1, 64, 2, 16)) for key in keys[2:4])
        dt = jax.nn.softplus(jax.random.normal(keys[4], (1, 64, 4)))
        A = -jnp.exp(jax.random.normal(keys[5], (4,)))
        return x, direction, B, C, dt, A

    def tangent(target=None):
        def run(x, direction, B, C, dt, A):
            def scan(x):
                return chunk(hooks, Chunk(C, B, x, beta=dt, rate=A), chunk_size=CHUNK, dtype=x.dtype)[0]
            with generation.assumed(target), forward_mode_attention():
                return jax.jvp(scan, (x,), (direction,))[1]
        return run

    assert_as_exact(jax.jit(tangent("v6e")), jax.jit(tangent()), draw, "a TPU's scan under jvp",
                    seeds=PORTABLE_SEEDS, truth_fn=tangent())


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("replicated", [(), (2, 5)], ids=["every operand split", "values and memory whole"])
@pytest.mark.parametrize("entering", [False, True], ids=["zero memory", "a memory entering"])
def test_the_derived_rule_runs_in_a_shard_map_that_checks_varying_axes(entering, replicated):
    """The portable math's forms derived from the token update (`recurrence_mainloop.xla_mainloop`, a CPU's
    route, named `generation.chosen(gated_delta_rule='xla')`) inside a `shard_map` that checks varying
    axes over operands that vary by row, or with the values and the entering memory whole beside split keys
    and gates, from a zero memory and from one that enters: its carries vary as its operands do, and its
    outputs and gradients are finite."""
    keys = jax.random.split(jax.random.key(2911), 7)
    q = l2norm(jax.random.normal(keys[0], (2, 32, 1, 16)))
    k = l2norm(jax.random.normal(keys[1], (2, 32, 1, 16)))
    v = jax.random.normal(keys[2], (2, 32, 2, 16))
    g = -jnp.exp(jax.random.normal(keys[3], (2, 32, 2)) - 2.0)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (2, 32, 2)))
    state = jax.random.normal(keys[5], (2, 2, 16, 16)) if entering else None
    do = jax.random.normal(keys[6], v.shape)
    rows = P("data")

    def rule(q, k, v, g, beta, *given):
        return recurrence_chunk.chunk_gated_delta_rule(q, k, v, g, beta, *given, chunk_size=16)[0]

    operands = (q, k, v, g, beta, *(() if state is None else (state,)))
    # A whole operand holds one device's rows, the same on every device.
    operands = tuple(x[:1] if index in replicated else x for index, x in enumerate(operands))
    specs = tuple(P() if index in replicated else rows for index in range(len(operands)))
    mapped = jax.shard_map(rule, mesh=Mesh(np.asarray(jax.devices()[:2]), ("data",)), in_specs=specs,
                           out_specs=rows, check_vma=True)
    with generation.chosen(gated_delta_rule='xla'):
        got = jax.jit(jax.value_and_grad(lambda *given: jnp.sum(mapped(*given) * do),
                                         argnums=range(len(operands))))(*operands)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(got))


def test_a_call_inside_a_map_holding_an_axis_manual_selects_its_kernel():
    """The chunked op traced inside a map that holds one mesh axis manual and leaves another automatic (a
    DiLoCo replica's step, `dew.training.diloco`): its selectors bind the template's call on each shard of the
    axes its own map holds (`sharding.shard_shapes`), and the trace completes. A sharding over the whole mesh
    there named the manual axis, a manual subgroup JAX refuses, and the selection raised before any kernel
    ran."""
    from jax.sharding import AbstractMesh, AxisType

    mesh = AbstractMesh((2, 2), ("outer", "data"), axis_types=(AxisType.Auto, AxisType.Auto))
    hooks = recurrence.Hooks(decay="scalar", delta=True)
    given = jax.ShapeDtypeStruct((4, 128, 2, 64), jnp.float32)
    heads = jax.ShapeDtypeStruct((4, 128, 2), jnp.float32)

    def inner(query, key, value, g, beta):
        return chunk(hooks, Chunk(query, key, value, log_decay=g, beta=beta))[0]

    mapped = jax.shard_map(inner, mesh=mesh, in_specs=P("outer"), out_specs=P("outer"), axis_names={"outer"})
    with jax.sharding.use_abstract_mesh(mesh):
        out = jax.eval_shape(mapped, given, given, given, heads, heads)
    assert out.shape == given.shape


def test_the_scalar_replay_keeps_a_read_its_state_rescues_from_its_decay():
    """A token's read through the portable forms' scalar replay (`recurrence_forms._replay_step`) where the
    reader times its decay is past fp32's subnormals (a query of 2^-100 against a decay of e^-80) and the
    state rescues it (2^100): the output and the log decay's cotangent are normal, exactly sixteen and 128
    times fp32's e^-80 (every product a power of two times it), as a read of the decayed state forms them (a
    decay moved onto the reader underflowed both to 0); the chunked rule's read of a memory through `-100 log
    2` (its stated range, no write) on par with the recurrence a token at a time (check 1, each row by its own
    size)."""
    from types import SimpleNamespace

    from dew.nn.kernels import recurrence_forms

    q = jnp.full((16,), 2. ** -100, jnp.float32)
    state = jnp.full((16, 8), 2. ** 100, jnp.float32)
    d_out = jnp.ones((8,), jnp.float32)
    zero_k, zero_v = jnp.zeros_like(q), jnp.zeros_like(d_out)
    form = SimpleNamespace(erased=False, per_key=False, values_read=False, corrected=False)

    def read(g):
        factor = jnp.broadcast_to(jnp.exp(g), q.shape)
        _, out = recurrence_forms._replay_step(form, state, zero_k, zero_v, jnp.asarray(0., state.dtype),
                                               zero_k, None, None, factor, factor[:, None], 1.,
                                               readout=(q, zero_v))
        return out

    out, pull = jax.vjp(read, jnp.asarray(-80., jnp.float32))
    unit = np.asarray(jnp.exp(jnp.float32(-80.)))  # the replay's own exp
    np.testing.assert_array_equal(np.asarray(out), np.full((8,), 16 * unit, np.float32))
    np.testing.assert_array_equal(np.asarray(pull(d_out)[0]), np.float32(128 * unit))

    def drawn(seed):  # each draw's decay a head summing to -100 log 2 over its 64 tokens
        rng = np.random.default_rng(seed)
        draws = (rng.standard_normal(shape, np.float32) for shape in [(1, 64, 2, 8)] * 3 + [(1, 2, 8, 8)])
        return (*draws, np.full((1, 64, 2), -100 * np.log(2) / 64, np.float32))

    chunked = jax.jit(lambda q, k, v, memory, g: recurrence_mainloop.xla_mainloop(
        recurrence_mainloop.Tiles(16), q, k, v, g, 0 * g, memory, scale=8 ** -0.5, delta=True)[0])
    tokens = jax.jit(lambda q, k, v, memory, g: recurrence_chunk.recurrent_delta_rule(
        q, k, v, g[..., None], 0 * g, memory)[0])
    assert_as_exact(chunked, tokens, drawn, "a read through -100 log 2, no write", seeds=FEWEST_SEEDS)


def test_a_forked_chunk_crossing_a_scan_tile_sums_only_its_own_tokens_in_both_directions():
    """The two rows have different chunk edges. One short chunk ends at a tile boundary, one starts a
    token before it and continues into a tail. The transpose never crosses into a sibling's gradient."""
    from generation_support import rime_routes

    from dew.nn.kernels import rime_delta

    lengths = ((63, 64, 3, 20), (64, 11, 64, 11))
    bits = np.zeros((2, 150), bool)
    # Powers of two in base two keep every term and every partial sum exact.
    exponents = np.arange(2 * 150 * 6).reshape(2, 150, 2, 3) % 4
    values = -np.exp2(exponents.astype(np.float32))
    expected = np.empty_like(values)
    reverse = np.empty_like(values)
    for row, parts in enumerate(lengths):
        start = 0
        for size in parts:
            bits[row, start] = True
            here = values[row, start:start + size]
            expected[row, start:start + size] = here.cumsum(axis=0)
            reverse[row, start:start + size] = here[::-1].cumsum(axis=0)[::-1]
            start += size
    with rime_routes("sm90"):
        def run(x, starts):
            return tuple(rime_delta._cumulated(x, starts, reverse=back, aligned=False)
                         for back in (False, True))

        forward, pulled = jax.jit(run)(values * np.float32(math.log(2)), bits)
    np.testing.assert_array_equal(forward, expected)
    np.testing.assert_array_equal(pulled, reverse)
