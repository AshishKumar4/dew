"""The LM head's fused loss on Rime's launches (`dew.nn.kernels.linear_ce`, `LINEAR_CE_OP`), the kernel arm of
`dew.objectives.lm.chunked`: its gate and its compile at production heads (rows 6103, 12136, 12457)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from kernel_compile import lowered_for
from reference_error import as_given, assert_as_exact

from dew.nn.kernels import generation, selection
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.precision import rounded_to
from dew.nn.protocols import OutputTable
from dew.objectives.lm import chunked

LAUNCHES = frozenset({"linear_ce", "linear_ce_merge"})
"""Rime's fused loss's launches, by their composites' names: each vocabulary tile's terms, then their
merge."""


def test_chunked_linear_ce_non_gated_cases_take_existing_path_untouched():
    """`LINEAR_CE_OP`'s gate, its misses on `chunked._forward`'s XLA path (rows 12136, 12457); an fp32 head,
    a dtype Rime's fused loss takes none of, refuses a `linear_ce='rime'` pin."""
    rng = np.random.default_rng(12136)
    x = jnp.asarray(rng.standard_normal((64, 64)) / 8.0, jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((128, 64)) / 8.0, jnp.bfloat16)
    t = jnp.asarray(rng.integers(0, 128, size=(64,)), jnp.int32)
    scale = jnp.asarray(rng.uniform(0.8, 1.2, size=(128,)), jnp.float32)

    cases = [
        ("predict", x, OutputTable(w, vocab_major=True, precision=chunked.BF16), {"predict": True}),
        ("excluded", x, OutputTable(w, vocab_major=True, precision=chunked.BF16),
         {"predict": False, "excluded": 0}),
        ("temperature", x, OutputTable(w, vocab_major=True, precision=chunked.BF16),
         {"predict": False, "temperature": 2.0}),
        ("scaled", x, OutputTable(w, vocab_major=True, scale=scale, precision=chunked.BF16),
         {"predict": False}),
        ("softcap", x, OutputTable(w, vocab_major=True, softcap=20.0, precision=chunked.BF16),
         {"predict": False}),
    ]
    for name, hidden, head, kwargs in cases:
        with generation.assumed("sm90"), generation.chosen(linear_ce="xla"):
            ref_loss, _, ref_log_z = chunked.chunked_cross_entropy(
                hidden, head, t, chunks=2, tile=(64, 64), **kwargs)
        with (generation.assumed("sm90"), generation.chosen(linear_ce="rime"),
              generation.routes() as seen):
            got_loss, _, got_log_z = chunked.chunked_cross_entropy(
                hidden, head, t, chunks=2, tile=(64, 64), **kwargs)
        assert not any(r.kernel == "rime" for r in seen if r.choice == "linear_ce"), (name, seen)
        np.testing.assert_array_equal(np.asarray(got_loss), np.asarray(ref_loss))
        np.testing.assert_array_equal(np.asarray(got_log_z), np.asarray(ref_log_z))
    wide, wide_head = x.astype(jnp.float32), OutputTable(w.astype(jnp.float32), vocab_major=True)
    with generation.assumed("sm90"), generation.chosen(linear_ce="rime"), pytest.raises(
            selection.KernelRefused):
        chunked.chunked_cross_entropy(wide, wide_head, t, chunks=2, tile=(64, 64), predict=False)

    # Unnamed, a bf16 head takes Rime's launches on a GPU, and on a host chunked XLA.
    def bf16_loss(x, w, t):
        return chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True, precision=chunked.BF16), t,
                                             chunks=2, tile=(64, 64), predict=False)

    with generation.assumed("sm90"), generation.routes() as taken:
        jax.eval_shape(bf16_loss, x, w, t)
    assert any(r.choice == "linear_ce" and r.kernel == "rime" for r in taken), taken
    with generation.routes() as hosted:
        jax.eval_shape(bf16_loss, x, w, t)
    assert not any(r.choice == "linear_ce" and r.kernel == "rime" for r in hosted), hosted


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90")),
                                 pytest.param("sm100", marks=lowers("sm100"))])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_cross_entropy_compiles_on_rimes_launches(gpu: str, with_bias: bool):
    """`chunked.chunked_cross_entropy(..., predict=False)` on a compile-only sm80, sm90 and sm100, biased or
    not: its fused loss is Rime's two launches, each vocabulary tile's terms then their merge (rows 6103,
    12136), and the step compiles."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)
    b = jax.ShapeDtypeStruct((512,), jnp.float32)

    def fn(a, weight, targets, *bias):
        loss, _, _ = chunked.chunked_cross_entropy(
            a, OutputTable(weight, vocab_major=True, bias=bias[0] if bias else None, precision=chunked.BF16),
            targets, chunks=2, tile=(256, 256), predict=False)
        return loss

    with generation.chosen(linear_ce="rime"):
        lowered = lowered_for(fn, (x, w, t, *((b,) if with_bias else ())), gpu)
    assert LAUNCHES <= {call.name.split("__")[0] for call in kernel_calls(lowered)}, kernel_calls(lowered)
    lowered.compile()


def _eighths(keys, tokens: int, features: int, vocab: int) -> tuple[jax.Array, jax.Array]:
    """A bf16 head's states `[tokens, features]` and matrix `[vocab, features]` of eighths, drawn at `keys`'
    first two: every product's sum exact in any order."""
    states, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                     for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
    return states.astype(jnp.bfloat16), table.astype(jnp.bfloat16)


def _drawn_head(seed, tokens: int, features: int, vocab: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`_eighths` at `seed` and each token's target column."""
    keys = jax.random.split(jax.random.key(seed), 3)
    return *_eighths(keys, tokens, features, vocab), jax.random.randint(keys[2], (tokens,), 0, vocab)


def test_a_target_past_the_vocabulary_scores_its_partition_on_the_fused_loss():
    """A bf16 head's fused loss (`linear_ce='rime'`, an sm90's launches as the composites' decomposition runs
    them) over 97 words, a padded vocabulary, with some targets the padding id 97: each such token's loss its
    log partition, its target's logit zero (`categorical.label_logit`, the merge's `keep_oob_logsumexp`), not
    an infinite loss from the padded column past the vocabulary; on par with XLA's chunked loss (check 1)
    against the float64 head whose logits round to bf16. Operands of eighths, so every product's sum is exact
    in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        hidden, table, targets = _drawn_head(seed, tokens, features, vocab)
        return hidden, table, targets.at[::7].set(vocab)

    def loss(kernel):
        def run(hidden, table, targets):
            head = OutputTable(table, vocab_major=True, precision=chunked.BF16)
            with generation.assumed("sm90"), generation.chosen(linear_ce=kernel):
                losses = chunked.chunked_cross_entropy(hidden, head, targets, 2, tile=(64, 64), predict=False)
            return losses[0]

        return run

    def truth(hidden, table, targets):
        product = jnp.einsum("td,vd->tv", hidden.astype(jnp.float64), table.astype(jnp.float64))
        logits = rounded_to(product, jnp.bfloat16)
        picked = jnp.take_along_axis(logits, jnp.minimum(targets, vocab - 1)[:, None], axis=-1)[:, 0]
        return jax.nn.logsumexp(logits, axis=-1) - jnp.where(targets < vocab, picked, 0.0)

    with generation.routes() as routes:
        jax.eval_shape(loss("rime"), *draw(0))
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["rime"], routes
    assert_as_exact(jax.jit(loss("rime")), jax.jit(loss("xla")), draw, "bf16 head past its vocabulary",
                    seeds=32, truth_fn=as_given(truth))
