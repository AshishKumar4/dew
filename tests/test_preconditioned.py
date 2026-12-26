"""Preconditioned delta rules, read erasure and derivatives of the saturated squash."""

import dataclasses

import delta_rule_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets
from map_judge import marked_seeds
from reference_error import assert_as_exact, with_gradients
from test_recurrence_chunk import hosted, sigmoid, softplus

from dew.nn.kernels import generation
from dew.nn.kernels.preconditioned import CENTER, preconditioned_delta_rule, preconditioned_keys
from dew.nn.kernels.recurrence import Hooks
from dew.nn.kernels.recurrence_chunk import Chunk, chunk
from dew.nn.precision import l2norm

SHAPE = (2, 40, 8, 16, 16, 8)
"""Rows, tokens, key heads, value heads, keys and values: two whole chunks of 16 tokens and a part one,
each pair of value heads sharing a key head's moment; eight key heads, so a draw's centers' gradient, each a
key head's sum over every token and key, holds eight (two held its pooled ratio's interval past 1.5 at 80
draws)."""
CHUNK = 16
ROUTED = (2, 80, 2, 4, 32, 32)
"""The delta rule erasing along reads of its own on Rime's chunked launches (`rime_rule`'s `reads`): a whole
chunk of their 64 tokens and a part one, two value heads a key head's."""
INTERPRETED = interprets()


def chunked(query, key, value, log_decay, beta, atk_decay, atk_beta, state, atk_state, center, starts=None):
    """Run the preconditioned recurrence with its two entering states."""
    return preconditioned_delta_rule(query, key, value, log_decay, beta, atk_decay, atk_beta, state,
                                     atk_state, starts, center=center, chunk_size=CHUNK)


def read_erased(query, key, value, log_decay, beta, state, reads):
    """The delta rule erasing along reads of its own (`recurrence.Hooks.erase` 'read') a token at a time in
    the operands' dtype, `S' = (I - beta k b^T) exp(g) S + beta k v^T`, read `q^T S' Dk^-1/2`, its decay a
    head's or a key dimension's (`log_decay` `[B, S, HV]` or `[B, S, HV, Dk]`), each key head's queries, keys
    and reads its value heads': `(output, final memory)`."""
    group = value.shape[2] // key.shape[2]
    query, key, reads = (jnp.repeat(x, group, axis=2) for x in (query, key, reads))

    def one(memory, token):
        q, k, v, g, b, r = token
        memory = memory * (jnp.exp(g)[..., None] if g.ndim == 3 else jnp.exp(g)[..., None, None])
        corrected = v - jnp.einsum('bhk,bhkv->bhv', r, memory)
        memory = memory + jnp.einsum('bhk,bhv->bhkv', b[..., None] * k, corrected)
        return memory, jnp.einsum('bhk,bhkv->bhv', q * q.shape[-1] ** -0.5, memory)

    steps = tuple(jnp.moveaxis(x, 1, 0) for x in (query, key, value, log_decay, beta, reads))
    final, out = jax.lax.scan(one, state, steps)
    return jnp.moveaxis(out, 0, 1), final


def with_key_decays(query, key, value, log_decay, beta, state, reads):
    """Give every key the same decay as its head."""
    keyed = jnp.broadcast_to(log_decay[..., None], (*log_decay.shape, key.shape[-1]))
    return read_erased_routed(query, key, value, keyed, beta, state, reads)



def but_state(fn):
    """`with_gradients(fn)` for `fn(query, key, value, log_decay, beta, state, reads)`, its entering memory
    closed over: every input's gradient but its."""
    def run(query, key, value, log_decay, beta, state, reads, cotangent):
        out, pull = jax.vjp(lambda q, k, v, g, b, r: fn(q, k, v, g, b, state, r), query, key, value,
                            log_decay, beta, reads)
        return out, *pull(cotangent)
    return run


def along_its_keys(query, key, value, log_decay, beta, state):
    """`read_erased_routed` reading along its own keys: the keys' gradient their reads' and their own
    summed by the derivative."""
    return read_erased_routed(query, key, value, log_decay, beta, state, key)


def kimis(query, key, value, log_decay, beta, state):
    """Kimi's delta attention (the delta rule erasing along its keys) under a decay a key dimension on Rime's
    launches, as `read_erased_routed` runs the read erase."""
    fast = dataclasses.replace(generation.numerics(), forms='fast')
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=False),
          generation.run_precision(fast), generation.chosen(gated_delta_rule="rime")):
        return chunk(Hooks(decay='vector', scale=query.shape[-1] ** -0.5),
                     Chunk(query, key, value, log_decay=log_decay, beta=beta, state=state))


def recurrence_along_its_keys(query, key, value, log_decay, beta, state):
    """`read_erased` reading along its own keys: Kimi's delta attention a token at a time."""
    return read_erased(query, key, value, log_decay, beta, state, key)


def key_decayed_along_its_keys(seed):
    """`sixteen_bit_read_erase`'s draw of a seed with each key its own log decay, a sigmoid's log about the
    head's, its reads gone (the call reads along its keys, normalized: its reads declared unit)."""
    q, k, v, g, beta, state, reads, cotangents = sixteen_bit_read_erase(seed)
    k = reads
    normal = np.random.default_rng([1459, 4, seed]).standard_normal
    keyed = hosted(-softplus(-(normal((*g.shape, k.shape[-1])) + 3.0)))
    return q, k, v, keyed, beta, state, cotangents


def read_erase_operands(seed):
    """A seed's fp32 operands of `ROUTED`'s shape, as PGDN gives its delta rule: its reads unit keys, its
    keys the reads scaled a channel at a time within ATK's squash's range (2/3 to 3/2), log decays a
    sigmoid's log, write gates a sigmoid's, an entering memory, and the cotangents."""
    rows, length, key_heads, value_heads, keys, values = ROUTED
    normal = np.random.default_rng([1458, 2, seed]).standard_normal
    reads = normal((rows, length, key_heads, keys))
    reads = reads / np.sqrt(np.sum(reads ** 2, axis=-1, keepdims=True))
    written = reads * np.exp(np.log(1.5) * np.tanh(normal(reads.shape)))
    gates = (rows, length, value_heads)
    drawn = (normal((rows, length, key_heads, keys)), written, normal((rows, length, value_heads, values)),
             -softplus(-(normal(gates) + 3.0)), sigmoid(normal(gates)),
             normal((rows, value_heads, keys, values)), reads, normal((rows, length, value_heads, values)),
             normal((rows, value_heads, keys, values)))
    return tuple(hosted(x) for x in drawn)


def routed(*operands, kernel: str = "rime", target: str = "sm90"):
    """`chunked` with the delta rule on `kernel` (Rime's launches where unnamed) under the run's
    fast forms, where an fp32 call's products round as fla's do (`recurrence_chunk.fast_rounding`), at
    `target`'s facts (an H100's)."""
    fast = dataclasses.replace(generation.numerics(), forms='fast')
    with (generation.assumed(target if INTERPRETED else None, interpreted=INTERPRETED and kernel != "rime"),
          generation.run_precision(fast), generation.chosen(gated_delta_rule=kernel)):
        return chunked(*operands)


def operands(per_key: bool, shape: tuple[int, ...] = SHAPE):
    """A seed's fp32 operands as fla's layers form them (`hosted`), of `shape` (`SHAPE`'s order): the log
    decays `log sigmoid` of normals (the memory's near one; a key dimension's each where `per_key`), ATK's
    decays near one and its gates a sigmoid's, the write gates a sigmoid's, entering states and moments (a
    moment nonnegative), the key heads' centers about fla's default, and the cotangents of the output and
    both final states."""
    rows, length, key_heads, value_heads, keys, values = shape

    def at(seed):
        normal = np.random.default_rng([1458, per_key, length, seed]).standard_normal
        gates = (rows, length, value_heads)
        keyed = (rows, length, key_heads)
        q, k = (normal((*keyed, keys)) for _ in range(2))
        v = normal((rows, length, value_heads, values))
        log_decay = -softplus(-(normal((*gates, keys) if per_key else gates) + 3.0))
        atk_decay = -softplus(-(normal(keyed) + 4.0))
        state = normal((rows, value_heads, keys, values))
        atk_state = np.abs(normal((rows, key_heads, keys))) * 0.1
        center = CENTER + 0.1 * normal((key_heads,))
        finals = (hosted(normal(state.shape)), hosted(normal(atk_state.shape)))
        cotangent = (hosted(normal(v.shape)), finals)
        gated = (log_decay, sigmoid(normal(gates)), atk_decay, sigmoid(normal(keyed)))
        drawn = (q, k, v, *gated, state, atk_state, center)
        return (*(hosted(x) for x in drawn), cotangent)
    return at


def read_erased_routed(query, key, value, log_decay, beta, state, reads, *, group: int = 1,
                       kernel: str = "rime"):
    """The chunked op's delta rule erasing along `reads` (`recurrence.Hooks.erase` 'read') on Rime's chunked
    launches (or `kernel`) under the run's fast forms at an H100's facts, its queries, keys and reads repeated
    `group` times over their heads first (each value head a key head of its own where `group` is the
    call's)."""
    query, key, reads = (jnp.repeat(x, group, axis=2) for x in (query, key, reads))
    # Its reads unit keys (`read_erase_operands`'), declared so.
    hooks = Hooks(decay='vector' if log_decay.ndim == 4 else 'scalar', erase='read', unit_reads=True,
                  scale=query.shape[-1] ** -0.5)
    fast = dataclasses.replace(generation.numerics(), forms='fast')
    # Rime's launches lower to their composites' meaning off a GPU, not an interpreter's.
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED and kernel != "rime"),
          generation.run_precision(fast), generation.chosen(gated_delta_rule=kernel)):
        return chunk(hooks, Chunk(query, key, value, log_decay=log_decay, beta=beta, erase_read=reads,
                                  state=state))


def sixteen_bit_read_erase(seed):
    """`read_erase_operands`' draw of a seed as a 16-bit call takes it: its queries, keys, values, reads and
    the output's cotangent bf16."""
    q, k, v, g, beta, state, reads, d_out, d_final = read_erase_operands(seed)
    q, k, v, reads, d_out = (x.astype(jnp.bfloat16) for x in (q, k, v, reads, d_out))
    return q, k, v, g, beta, state, reads, (d_out, d_final)


@pytest.mark.check1_shards(seeds=16, per_task=8)
def test_a_grouped_read_erase_on_rimes_launches_is_as_exact_as_a_16_bit_chunked_reference(request):
    """A 16-bit delta rule erasing along reads of its own, apart from its keys, on Rime's launches, its keys
    and reads a key head's over two value heads each (`ROUTED`), on par from float64 with the same call
    chunked as the upstream's kernels round it (`delta_rule_support.sixteen_bit_chunked`: an implementation
    of its own, 16-bit products into fp32 sums), its truth the recurrence a token at a time (check 1): its
    output, final memory and every operand's gradient. A read taken from the keys or dropped on every
    Rime call, a value head reading another key head's keys or reads, or a gradient summed onto the wrong
    key head moves its leaves far past the reference's (head review of 410aee86f, train review 20281). Its
    seeds two tasks' (row 20088: a task of all 16 ran past a task's bound)."""
    assert_as_exact(jax.jit(with_gradients(read_erased_routed)),
                    jax.jit(with_gradients(delta_rule_support.sixteen_bit_chunked)),
                    sixteen_bit_read_erase, "a grouped read erase on Rime's launches",
                    seeds=marked_seeds(request), truth_fn=jax.jit(with_gradients(read_erased)))


@pytest.mark.check1_shards(seeds=16, per_task=8)
def test_a_read_erase_on_rimes_launches_is_as_exact_as_fla_on_its_tied_rule(request):
    """A 16-bit delta rule erasing along reads of its own on Rime's chunked launches
    (`recurrence_chunk.RIME_DELTA`, named: the reads its WY launch's Gram rows and `W`'s keys, each key head's
    over two value heads, `ROUTED`), its reads its keys, on par from float64 with fla's chunked rule
    (`fla_rule`, its kernels interpreted off a GPU) of the same rule tied to its keys: the bar a delta rule's
    Rime route is held to, fla's rounding (bf16 products into fp32 sums), where no fla kernel erases along
    reads of their own (check 1, the truth its recurrence a token at a time): its output, final memory and
    every operand's gradient, the keys' through both their writes and their reads."""
    def tied(query, key, value, log_decay, beta, state):
        return read_erased_routed(query, key, value, log_decay, beta, state, key, kernel="rime")

    def ported(query, key, value, log_decay, beta, state):
        hooks = Hooks(decay='vector' if log_decay.ndim == 4 else 'scalar', scale=query.shape[-1] ** -0.5)
        fast = dataclasses.replace(generation.numerics(), forms='fast')
        with (generation.assumed("sm90" if INTERPRETED else None, interpreted=INTERPRETED),
              generation.run_precision(fast), generation.chosen(gated_delta_rule="fla")):
            return chunk(hooks, Chunk(query, key, value, log_decay=log_decay, beta=beta, state=state))

    def truth(query, key, value, log_decay, beta, state):
        return read_erased(query, key, value, log_decay, beta, state, key)

    def draw(seed):
        # Its keys its unit reads (`read_erase_operands`'), so the tied rule's keys are the read erase's.
        q, _, v, g, beta, state, reads, cotangents = sixteen_bit_read_erase(seed)
        return q, reads, v, g, beta, state, cotangents

    assert_as_exact(jax.jit(with_gradients(tied)), jax.jit(with_gradients(ported)), draw,
                    "a read erase on Rime's launches", seeds=marked_seeds(request),
                    truth_fn=jax.jit(with_gradients(truth)))


@pytest.mark.parametrize("per_key", [False, True], ids=["pgdn", "pkda"])
def test_a_preconditioned_write_and_its_adjoint_cross_a_chunk(per_key):
    """Read the first write after a partial final chunk. ATK scales the write by 1/2,
    but the erasure reads the original unit key. A read with the scaled key would
    retain 7/8 of the initial state instead of 3/4. The second coordinate sees only
    decay, and in PKDA has a different rate.
    """
    shape = (1, 65, 1, 64)
    zeros = jnp.zeros(shape, jnp.bfloat16)
    query = zeros.at[:, -1, :, 0].set(1)
    key = zeros.at[:, 0, :, 0].set(1)
    value = zeros.at[:, 0].set(5)
    beta = jnp.full(shape[:-1], 0.5)
    decays = jnp.zeros_like(beta).at[:, 32].set(-jnp.log(2.0))
    if per_key:
        decays = jnp.broadcast_to(decays[..., None], shape).at[:, 32, :, 1].set(-jnp.log(4.0))
    initial = jnp.ones((1, 1, 64, 64))

    def run(value, state):
        # At the write the second moment is 1/2, so log(moment + eps) - center = 1.
        y, (final, _) = preconditioned_delta_rule(
            query, key, value, decays, beta, jnp.zeros_like(beta), beta, state, center=-jnp.ones((1,)),
            eps=0.5, x=4.0, scale=1.0)
        return y[:, -1], final

    fast = dataclasses.replace(generation.numerics(), forms="fast")
    with (generation.assumed("sm90" if INTERPRETED else None, interpreted=False),
          generation.run_precision(fast), generation.chosen(gated_delta_rule="rime")):
        (out, final), pull = jax.vjp(run, value, initial)
        dv, dstate = pull((jnp.ones_like(out), jnp.ones_like(final)))
    expected = jnp.full_like(initial, 0.5).at[..., 0, :].set(1)
    if per_key:
        expected = expected.at[..., 1, :].set(0.25)
    np.testing.assert_array_equal(out, expected[..., 0, :])
    np.testing.assert_array_equal(final, expected)
    np.testing.assert_array_equal(dv, zeros.at[:, 0].set(0.25))
    np.testing.assert_array_equal(dstate, expected.at[..., 0, :].set(0.75))


@pytest.mark.mesh(devices=2)
def test_the_rule_runs_in_a_shard_map_that_checks_varying_axes():
    """The chunked rule's rows split over a checked `shard_map`'s axis, its centers replicated: its output,
    final states and every operand's gradient finite, and the centers' gradient of the unsplit rule's
    signs, the sum of each shard's (ReviewRecurrenceBatch: a pullback returning a shard's own centers'
    cotangent to a replicated center is refused)."""
    from jax.sharding import Mesh, PartitionSpec

    *given, cotangent = operands(per_key=False)(0)
    rows = PartitionSpec('data')
    specs = (*(rows,) * (len(given) - 1), PartitionSpec())
    mesh = Mesh(np.asarray(jax.devices()[:2]), ('data',))
    mapped = jax.shard_map(chunked, mesh=mesh, in_specs=specs, out_specs=rows, check_vma=True)

    def pulled(rule):
        return jax.jit(lambda *x: jax.vjp(rule, *x)[1](cotangent))(*given)

    found, split, whole = jax.jit(mapped)(*given), pulled(mapped), pulled(chunked)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves((found, split)))
    np.testing.assert_array_equal(np.sign(np.asarray(split[-1])), np.sign(np.asarray(whole[-1])))


KEY_DECAY_CASES = {
    'head decays': (but_state(with_key_decays), but_state(read_erased_routed),
                    but_state(read_erased), sixteen_bit_read_erase),
    'along its keys': (with_gradients(along_its_keys), with_gradients(kimis),
                       with_gradients(recurrence_along_its_keys), key_decayed_along_its_keys),
}
"""Rime's read erase under a decay a key dimension (PKDA's), its reference and truth (its
recurrence a token at a time in float64) and draw: each key's decay the head's against the same call under
that decay a head, every leaf but the entering memory's gradient; each key its own decay, reading along its
keys, against Kimi's delta attention, every leaf."""


@pytest.mark.check1_shards(seeds=16, per_task=8)
@pytest.mark.parametrize('case', KEY_DECAY_CASES)
def test_a_key_decays_read_erase_on_rimes_launches_is_as_exact_as_its_reference(case, request):
    """The delta rule erasing along reads of its own under a decay a key dimension (PKDA's) on Rime's
    launches, 16-bit, its output, final memory and operands' gradients on par from float64 with a reference
    (check 1): 'head decays', each key's decay the head's, against the same call under that decay a head: a
    system whose rows and columns trade the reads and the keys, weights formed from the keys, or a gradient
    landing on the other, lands far past it; every leaf but the entering memory's gradient, which a decay a
    key dimension's reverse walk forms further from float64 than a decay a head's. 'along its keys', each
    key its own decay, reading along its keys, against Kimi's delta attention on the same launches, every
    leaf, the keys' gradient its reads' and its own summed: a read's decay taken from another key's, or a
    term lost between the reads' gradient and the keys', moves it far past. Its seeds two tasks'."""
    dew, reference, truth, draw = KEY_DECAY_CASES[case]
    assert_as_exact(jax.jit(dew), jax.jit(reference), draw,
                    f"a key decay's read erase on Rime's launches: {case}", seeds=marked_seeds(request),
                    truth_fn=jax.jit(truth))


def test_the_squash_saturated_keeps_the_centers_and_moments_gradients():
    """ATK's squash saturated, a center of -2^25 (where `1 + |r|` rounds to `|r|`): the preconditioned keys'
    gradients in the centers and in the moment entering nonzero and of float64's signs, where the quotient
    rule's `1 + |r| - |r|` cancelled them to zero (fla's ATK backward's `dr / (1 + |r|)^2`, 2^-50)."""
    rows, length, heads, keys = 1, 4, 2, 8
    normal = np.random.default_rng(1459).standard_normal
    key = jnp.asarray(l2norm(jnp.asarray(normal((rows, length, heads, keys)), jnp.float32)))
    decay = jnp.full((rows, length, heads), -0.1, jnp.float32)
    beta = jnp.full((rows, length, heads), 0.5, jnp.float32)
    state = jnp.full((rows, heads, keys), 0.25, jnp.float32)
    center = jnp.full((heads,), -(2.0 ** 25), jnp.float32)
    cotangent = jnp.asarray(normal((rows, length, heads, keys)), jnp.float32)

    def pulled(center, state):
        return jnp.sum(preconditioned_keys(key, decay, beta, state, center=center)[0] * cotangent)

    found = [np.asarray(x) for x in jax.grad(pulled, argnums=(0, 1))(center, state)]
    with jax.enable_x64(new_val=True):
        wide = (jnp.asarray(x, jnp.float64) for x in (key, decay, beta, state, center, cotangent))
        key64, decay64, beta64, state64, center64, cotangent64 = wide

        def truth(center, state):
            written = preconditioned_keys(key64, decay64, beta64, state, center=center)[0]
            return jnp.sum(written * cotangent64)

        expected = [np.asarray(x) for x in jax.grad(truth, argnums=(0, 1))(center64, state64)]
    for got, want in zip(found, expected, strict=True):
        assert np.all(got != 0)
        np.testing.assert_array_equal(np.sign(got), np.sign(want))



def test_the_squash_saturated_keeps_its_second_derivative():
    """The squash's second derivative where it saturates, `r = 2^25` (`1 + |r|` rounding to `|r|`): forward
    over reverse of `(s(r) - 1)^2 / 2` nonzero and of float64's sign, about `3 2^-100`, where the squash's
    derivative rule returned its primal as a quotient, which the second derivative took through the
    quotient rule again and cancelled to zero (ReviewRecurrenceBatch)."""
    from dew.nn.kernels.preconditioned import _squash

    def loss(r):
        return 0.5 * (_squash(r) - 1.0) ** 2

    def second(r):
        return jax.jvp(jax.grad(loss), (r,), (jnp.ones_like(r),))[1]

    found = float(second(jnp.float32(2.0 ** 25)))
    with jax.enable_x64(new_val=True):
        expected = float(second(jnp.float64(2.0 ** 25)))
    assert found != 0 and np.sign(found) == np.sign(expected)

