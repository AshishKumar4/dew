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
from arm_store import ShapedAlike
from contract_support import ADDS, FORKED, GIVEN, HELD
from delta_rule_support import document_spans, joined_documents, sixteen_bit_chunked, stacked_documents
from flax import linen as nn
from jax.sharding import Mesh, PartitionSpec as P
from reference_error import assert_as_exact, dew_path, equations, widened, with_gradients

from dew.nn import norms
from dew.nn.kernels import generation, recurrence, recurrence_chunk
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


OJA = recurrence.Hooks(decay='vector', erase='values', scale=KEY_WIDTH ** -0.5)
"""Oja's rule with a gate a value dimension (`Hooks.erase` 'values', fla's gated_oja_rule), row 9028."""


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


# Each strided case once, one sequence and packed each at least once.
@pytest.mark.parametrize('packed, case', [(True, 'three updates a token'), (False, 'two updates a token'),
                                          (True, 'untied erase')],
                         ids=['packed-three updates a token', 'one sequence-two updates a token',
                              'packed-untied erase'])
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
