"""Dew's compile point (`dew.nn.kernels.options.OuterProgram`): a program returning a token, one whose
results' layouts and weak types its warm-up keeps, and functions closing over typed PRNG keys compile there
as `jax.jit` compiles them (row 5860)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import dew_programs
from reference_error import assert_as_exact

from dew.nn.kernels import options


def _results(program, argument):
    """`program`'s results warmed (`options.compiled_together`) and prepared (`options.collecting`), and its
    executable's output shapes."""
    with options.compiled_together():
        warmed = program(argument)
    with options.collecting():
        prepared = program(argument)
    return warmed, prepared, options.compiled_output_shapes(program.executable(argument))


def test_a_program_returning_a_token_compiles_at_the_compile_point():
    """A program returning a token beside its value compiles at Dew's compile point, warmed and prepared
    alike (`options.compiled_together`, `options.collecting`), each result of its stated type."""
    program = options.owned_program(lambda x: (x + 1, jax.lax.create_token()))
    x = np.arange(4, dtype=np.float32)
    value, token = program(x)
    token.block_until_ready()
    np.testing.assert_array_equal(value, x + 1)
    for shape, abstract in _results(program, x):
        assert shape.shape == value.shape and abstract == jax.typeof(token)


@pytest.mark.parametrize("major_to_minor", [(0, 1), (1, 0)], ids=["row-major", "column-major"])
def test_a_warm_up_returns_each_result_in_the_layout_its_program_states(major_to_minor):
    """A warm-up must preserve the weak scalar and explicit device layout that the next call sees."""
    from jax.experimental.layout import Format, Layout

    sharding = jax.sharding.make_single_device_sharding(jax.devices()[0])
    placement = Format(Layout(major_to_minor), sharding)
    project = options.jit(lambda x: jnp.broadcast_to(x, (8, 128)), out_shardings=placement)
    scalar = jax.device_put(jnp.asarray(1.), sharding)
    stated = jax.ShapeDtypeStruct((8, 128), scalar.dtype, sharding=placement, weak_type=True)
    for returned in (*_results(project, scalar), project(scalar)):
        assert options.abstract_signature(returned) == options.abstract_signature(stated), returned


def test_a_program_closing_over_a_typed_key_compiles_at_the_compile_point():
    """A function closing over a typed PRNG key compiles at Dew's compile point (`options.program`), drawing
    bit for bit as `jax.jit` (row 5860)."""
    key = jax.random.key(7)

    def sampled(x):
        return jnp.exp(x), jax.random.normal(key, x.shape)

    x = jnp.linspace(-1.0, 1.0, 16)
    _, drawn = options.program(sampled)(x)
    np.testing.assert_array_equal(np.asarray(drawn), np.asarray(jax.jit(sampled)(x)[1]))


ATTENTION_KEY_SEEDS = 8
"""The captured-key attentions' declared draws against the function under `jax.jit` (check 1)."""


def keyed_attention(q, k, v, key):
    """Multi-head attention `[batch, time, heads, width]` whose logits add a bias `key` draws."""
    bias = jax.random.normal(key, (q.shape[0], q.shape[2], q.shape[1], k.shape[1]), q.dtype)
    logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) * 0.25 + bias
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), v)


def attention_draw(salt: int):
    """`keyed_attention`'s queries, keys and values, drawn from `salt`'s stream."""
    def draw(seed):
        rng = np.random.default_rng([salt, seed])
        return tuple(jnp.asarray(rng.standard_normal((2, 16, 2, 8)), jnp.float32) for _ in range(3))
    return draw


CAPTURED_KEYS = {
    "a captured key's": (5861, lambda keys, q: keys[0]),
    "a selected key's": (5862, lambda keys, q: jax.lax.select(q[0, 0, 0, 0] > 0, *keys)),
}


@pytest.mark.parametrize("bias", list(CAPTURED_KEYS))
def test_an_attention_whose_bias_draws_from_a_captured_key_compiles_at_the_compile_point(bias):
    """An attention whose bias draws from a captured typed key, the key or one selected by the queries,
    compiles at Dew's compile point (`options.program`) and holds check 1 (row 5860)."""

    salt, chosen = CAPTURED_KEYS[bias]
    keys = jax.random.key(salt), jax.random.key(salt + 1)

    def attended(q, k, v):
        return keyed_attention(q, k, v, chosen(keys, q))

    assert_as_exact(dew_programs(options.program(attended)), attended, attention_draw(salt),
                    f"an attention with {bias} bias", seeds=ATTENTION_KEY_SEEDS)


def test_a_block_compiling_as_xla_writes_it_turns_rimes_rewriter_off_for_every_compile_within():
    """A block compiling as XLA writes it (`compiled_with(without_pass(..., RIME_REWRITER_PASS))`, a
    reference arm's, `arm_arithmetic.Unrewritten`) turns both Rime passes off for every compile within it
    (`options.rime_passes_disabled`, which `compiling.targeted` asks as each compiles): a program built
    before it opened, whose options are its own, and one holding Rime's composites among them; an explicit
    `xla` choice turns only `RIME_FUSION_PASS` off; outside both, neither."""
    from dew import kernels
    from dew.nn.kernels.options import (
        RIME_FUSION_PASS,
        RIME_REWRITER_PASS,
        compiled_with,
        rime_passes_disabled,
        without_pass,
    )

    asked = [rime_passes_disabled()]
    with kernels.use(attention="xla"):
        asked.append(rime_passes_disabled())
    with compiled_with(without_pass(None, RIME_REWRITER_PASS)):
        asked.append(rime_passes_disabled())
    assert asked == [None, RIME_FUSION_PASS, RIME_REWRITER_PASS], asked
