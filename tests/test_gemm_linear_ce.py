"""`MOSAIC_LINEAR_CE`, the kernel arm of `dew.objectives.lm.chunked`: its gating and sm80/sm90
spill-free compilation (rows 6103, 12136, 12139)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers
from kernel_compile import compile_mosaic_kernels, mosaic_failures
from reference_error import as_given, assert_as_exact, with_gradients

from dew.nn.kernels import generation, selection, tuning
from dew.nn.kernels.templates.gemm import linear_ce
from dew.nn.kernels.templates.gemm.tiling import Tiles
from dew.nn.precision import rounded_to
from dew.nn.protocols import OutputTable
from dew.objectives.lm import chunked


def test_chunked_linear_ce_non_gated_cases_take_existing_path_untouched():
    """`MOSAIC_LINEAR_CE`'s gate, its misses on `chunked._forward`'s XLA path (rows 12136, 12457);
    an fp32 head, a dtype the kernel takes none of, refuses a `linear_ce='mosaic'` pin."""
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
        with (generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"),
              generation.routes() as seen):
            got_loss, _, got_log_z = chunked.chunked_cross_entropy(
                hidden, head, t, chunks=2, tile=(64, 64), **kwargs)
        assert not any(r.kernel == "mosaic" for r in seen), (name, seen)
        np.testing.assert_array_equal(np.asarray(got_loss), np.asarray(ref_loss))
        np.testing.assert_array_equal(np.asarray(got_log_z), np.asarray(ref_log_z))
    wide, wide_head = x.astype(jnp.float32), OutputTable(w.astype(jnp.float32), vocab_major=True)
    with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"), pytest.raises(
            selection.KernelRefused):
        chunked.chunked_cross_entropy(wide, wide_head, t, chunks=2, tile=(64, 64), predict=False)
    with generation.assumed("sm90"), generation.chosen(linear_ce="xla"):
        ref_wide, _, _ = chunked.chunked_cross_entropy(wide, wide_head, t, chunks=2, tile=(64, 64),
                                                       predict=False)
    with generation.assumed("sm90"), generation.routes() as seen:
        got_wide, _, _ = chunked.chunked_cross_entropy(wide, wide_head, t, chunks=2, tile=(64, 64),
                                                       predict=False)
    assert not any(r.kernel == "mosaic" for r in seen), seen
    np.testing.assert_array_equal(np.asarray(got_wide), np.asarray(ref_wide))
    # Unnamed, a head at a precision the kernel takes none of stays on XLA untouched.
    with generation.assumed("sm90"), generation.routes() as seen:
        got_def, _, _ = chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True), t,
                                                      chunks=2, tile=(64, 64), predict=False)
    assert not any(r.kernel == "mosaic" for r in seen), seen
    # Unnamed, a bf16 head the kernel takes takes its launch on a GPU (no generation or vocabulary
    # allowlist), and on a host, where it would run interpreted, chunked XLA.
    def bf16_loss(x, w, t):
        return chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True, precision=chunked.BF16), t,
                                             chunks=2, tile=(64, 64), predict=False)

    with generation.assumed("sm90"), generation.routes() as taken:
        jax.eval_shape(bf16_loss, x, w, t)
    assert any(r.choice == "linear_ce" and r.kernel == "mosaic" for r in taken), taken
    with generation.routes() as hosted:
        jax.eval_shape(bf16_loss, x, w, t)
    assert not any(r.kernel == "mosaic" for r in hosted), hosted
    with generation.assumed("sm90"), generation.chosen(linear_ce="xla"):
        ref_def, _, _ = chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True), t,
                                                      chunks=2, tile=(64, 64), predict=False)
    np.testing.assert_array_equal(np.asarray(got_def), np.asarray(ref_def))


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90"))])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_cross_entropy_compiles_spill_free(gpu: str, with_bias: bool):
    """`chunked.chunked_cross_entropy(..., predict=False)` compiles spill-free through `MOSAIC_LINEAR_CE`
    on sm80 and sm90 (rows 6103, 12136)."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)
    b = jax.ShapeDtypeStruct((512,), jnp.float32) if with_bias else None

    def fn(a, weight, targets, *rest):
        bias = rest[0] if rest else None
        with generation.chosen(linear_ce="mosaic"):
            loss, _, _ = chunked.chunked_cross_entropy(
                a, OutputTable(weight, vocab_major=True, bias=bias, precision=chunked.BF16), targets,
                chunks=2, tile=(256, 256), predict=False)
            return loss

    args = (x, w, t, b) if with_bias else (x, w, t)
    with generation.assumed(gpu), generation.chosen(linear_ce="mosaic"):
        records = compile_mosaic_kernels([KernelCase(f"linear_ce_{gpu}_bias{with_bias}",
                                                     lambda: (fn, args))], gpu)
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    assert all(any(k["kernel"] == linear_ce.LINEAR_CE for k in rec["kernels"]) for rec in records), records




@lowers("sm90")
def test_a_4b_heads_fused_loss_keeps_its_derived_warpgroup_tile_on_sm90():
    """`MOSAIC_LINEAR_CE` at a 4B model's head (8192 tokens of 2560 features into 151936 words, bf16) compiled
    for a compile-only sm90 at the tile its derivation takes, a wgmma one, no compile refusing it (spilling,
    or its warpgroup MMAs serialized: `report.refused`): its summaries written from registers, where a staged
    bulk copy's alignment check between its tiles serialized every wgmma tile's MMAs (C7520) and the launch
    stepped down to a spilling mma.sync tile."""
    x = jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((8192,), jnp.int32)

    def fn(x, w, t):
        return linear_ce.MOSAIC_LINEAR_CE(x, w, t, None, transpose_rhs=True, interpret=False)[0]

    with generation.assumed("sm90"), tuning.seen() as derived:
        jax.eval_shape(fn, x, w, t)
    with generation.assumed("sm90"), tuning.seen() as compiled:
        records = compile_mosaic_kernels([KernelCase("linear_ce 4b head", lambda: (fn, (x, w, t)))], "sm90")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    taken = {each.config for each in derived}
    assert {each.config for each in compiled} == taken, (taken, [each.config for each in compiled])
    assert all(isinstance(config, Tiles) and config.family == "wgmma" for config in taken), taken


@pytest.mark.parametrize("biased", [False, True], ids=["plain", "biased"])
def test_a_bf16_heads_gradients_on_the_templates_products_hold_check_1(biased):
    """`chunked_cross_entropy`'s gradients of a bf16 head on its fused loss (`linear_ce='mosaic'`, an sm90's
    launches interpreted, its grouped products' too): a plain head's tiles on the template's products
    (`linear_ce.head_tile_gradients`, its logits' cotangent formed in the first's epilogue), a biased one's
    on XLA's token-tiled body, each on par with the whole head's logits over drawn heads (check 1) against
    the float64 head whose logits round to bf16 (`rounded_to`, its cotangent rounding with them). Which ran
    is the loss's routes': the plain head's backward takes the fused choice its forward takes and launches
    its products on the template, the biased one's takes its forward's alone and launches none. Operands of
    eighths, so every product's sum is exact in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        hidden, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                         for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
        bias = jax.random.normal(keys[2], (vocab,), jnp.float32) / 17 if biased else None
        targets = jax.random.randint(keys[3], (tokens,), 0, vocab)
        cotangent = jax.random.normal(jax.random.fold_in(keys[3], 1), (tokens,), jnp.float32)
        return hidden.astype(jnp.bfloat16), table.astype(jnp.bfloat16), bias, targets, cotangent

    def head(table, bias):
        return OutputTable(table, vocab_major=True, bias=bias, precision=chunked.BF16)

    def fused(hidden, table, bias, targets, cotangent):
        def loss(hidden, table):
            return chunked.chunked_cross_entropy(hidden, head(table, bias), targets, 2, tile=(64, 64),
                                                 predict=False)[0]

        with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic", grouped_matmul="mosaic"):
            return with_gradients(loss)(hidden, table, cotangent)

    def whole(hidden, table, bias, targets, cotangent):
        def loss(hidden, table):
            logits = head(table, bias).logits(hidden)
            picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            return jax.nn.logsumexp(logits, axis=-1) - picked

        return with_gradients(loss)(hidden, table, cotangent)

    def truth(hidden, table, bias, targets, cotangent):
        def loss(hidden, table):
            product = jnp.einsum("td,vd->tv", hidden.astype(jnp.float64), table.astype(jnp.float64))
            logits = rounded_to(product, jnp.bfloat16) + (0.0 if bias is None else bias.astype(jnp.float64))
            picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            return jax.nn.logsumexp(logits, axis=-1) - picked

        return with_gradients(loss)(hidden, table, cotangent)

    with generation.routes() as routes:
        jax.eval_shape(fused, *draw(0))
    taken = [route.kernel for route in routes if route.choice == "linear_ce"]
    assert taken == ["mosaic"] * (1 if biased else 2), taken
    products = {route.kernel for route in routes if route.choice == "grouped_matmul"}
    assert products == (set() if biased else {"mosaic"}), products
    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, f"bf16 head{' biased' if biased else ''} fused",
                    seeds=32, truth_fn=as_given(truth))


def test_a_named_fused_heads_gradients_run_interpreted_on_a_host_of_no_gpu():
    """A plain bf16 head's gradients on its fused loss named on a host (`linear_ce='mosaic'`, no GPU assumed):
    its launches, the backward's products among them (`linear_ce.head_tile_gradients`), run interpreted on
    the interpreted GPU, and its gradients are the unfused loss's (operands of eighths: every product's sum
    exact in any order, each logit and its cotangent rounding alike)."""
    tokens, features, vocab = 64, 32, 80
    keys = jax.random.split(jax.random.key(3), 3)
    hidden, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                     for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
    targets = jax.random.randint(keys[2], (tokens,), 0, vocab)

    def gradients(kernel):
        def loss(hidden, table):
            head = OutputTable(table, vocab_major=True, precision=chunked.BF16)
            losses = chunked.chunked_cross_entropy(hidden, head, targets, 2, tile=(32, 48), predict=False)[0]
            return losses.sum()

        with generation.chosen(linear_ce=kernel), generation.routes() as routes:
            pulled = jax.grad(loss, argnums=(0, 1))(hidden.astype(jnp.bfloat16), table.astype(jnp.bfloat16))
        return pulled, [route.kernel for route in routes if route.choice == "linear_ce"]

    (d_hidden, d_table), taken = gradients("mosaic")
    (want_hidden, want_table), _ = gradients("xla")
    assert taken == ["mosaic", "mosaic"], taken
    for got, want in ((d_hidden, want_hidden), (d_table, want_table)):
        np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=1e-2)
