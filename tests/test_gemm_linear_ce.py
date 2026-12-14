"""`MOSAIC_LINEAR_CE`, the kernel arm of `dew.objectives.lm.chunked`: its gating and sm80/sm90
spill-free compilation (rows 6103, 12136, 12139)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers
from jax.extend import core as jcore
from kernel_compile import compile_mosaic_kernels, mosaic_failures
from reference_error import as_given, assert_as_exact, with_gradients

from dew.nn.kernels import generation, selection, tuning
from dew.nn.kernels.templates.gemm import linear_ce
from dew.nn.kernels.templates.gemm.pricing import family_of, tile_columns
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


@pytest.mark.parametrize("tile", [(64, 64), None], ids=["tiled", "whole"])
@pytest.mark.parametrize("biased", [False, True], ids=["plain", "biased"])
def test_a_bf16_heads_gradients_on_the_templates_products_hold_check_1(biased, tile):
    """`chunked_cross_entropy`'s gradients of a bf16 head on its fused loss (`linear_ce='mosaic'`, an sm90's
    launches interpreted, its grouped products' too): a plain tiled head's tiles on the template's products
    (`linear_ce.head_tile_gradients`, its logits' cotangent formed in the first's epilogue), a plain head
    that keeps its whole logits on the two products whose prologues form that cotangent from them
    (`linear_ce.head_chunk_gradients`), a biased one's on XLA's, each on par with the whole head's logits
    over drawn heads (check 1) against the float64 head whose logits round to bf16 (`rounded_to`, its
    cotangent rounding with them). Which ran is the loss's routes': a plain head launches its products on
    the template, a biased one none; the tiled head's backward takes the fused choice its forward takes, the
    biased one's its forward's alone. Operands of eighths, so every product's sum is exact in any order."""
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
            return chunked.chunked_cross_entropy(hidden, head(table, bias), targets, 2, tile=tile,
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
    if tile is not None:
        taken = [route.kernel for route in routes if route.choice == "linear_ce"]
        assert taken == ["mosaic"] * (1 if biased else 2), taken
    products = {route.kernel for route in routes if route.choice == "grouped_matmul"}
    assert products == (set() if biased else {"mosaic"}), products
    label = f"bf16 head{' biased' if biased else ''} {'whole' if tile is None else 'tiled'} fused"
    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, label, seeds=32, truth_fn=as_given(truth))


def test_a_named_fused_heads_gradients_run_interpreted_on_a_host_of_no_gpu():
    """A plain bf16 head's gradients on its fused loss named on a host (`linear_ce='mosaic'`, no GPU assumed):
    its launches, the backward's products among them (`linear_ce.head_tile_gradients`), run interpreted on
    the interpreted GPU, as the forward's does, where the backward's products asked a CPU target to
    interpret them; its numerics are the check-1 test's above
    (`test_a_bf16_heads_gradients_on_the_templates_products_hold_check_1`)."""
    tokens, features, vocab = 64, 32, 80
    keys = jax.random.split(jax.random.key(3), 3)
    hidden = jax.random.normal(keys[0], (tokens, features), jnp.float32).astype(jnp.bfloat16)
    table = jax.random.normal(keys[1], (vocab, features), jnp.float32).astype(jnp.bfloat16)
    targets = jax.random.randint(keys[2], (tokens,), 0, vocab)

    def loss(hidden, table):
        head = OutputTable(table, vocab_major=True, precision=chunked.BF16)
        losses = chunked.chunked_cross_entropy(hidden, head, targets, 2, tile=(32, 48), predict=False)[0]
        return losses.sum()

    with generation.chosen(linear_ce="mosaic"), generation.routes() as routes:
        d_hidden, d_table = jax.grad(loss, argnums=(0, 1))(hidden, table)
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["mosaic", "mosaic"], routes
    assert (d_hidden.shape, d_table.shape) == (hidden.shape, table.shape)


def _chunk_terms(logits, targets):
    """A chunk's row terms from its bf16 logits widened, as the fused head forms them: each row's maximum,
    its exponentials' sum against it and that sum without the target's column."""
    wide = logits.astype(jnp.float32)
    peaks = jnp.max(wide, axis=-1)
    exponentials = jnp.exp(wide - peaks[:, None])
    target = jnp.arange(wide.shape[1])[None, :] == targets[:, None]
    return peaks, jnp.sum(exponentials, axis=-1), jnp.sum(jnp.where(target, 0.0, exponentials), axis=-1)


def test_a_bf16_heads_chunk_gradients_on_the_templates_prologued_products_hold_check_1():
    """A bf16 head's logits over a chunk of tokens (`linear_ce.head_terms`') and its gradients from them
    (`linear_ce.head_chunk_gradients`, the logits' cotangent formed in each product's prologue), an sm90's
    launches interpreted, on par with XLA's bf16 head (check 1) against the float64 head whose logits round
    to bf16 (`rounded_to`): each token's loss weighted and its log partition's z-loss term, the row terms
    the caller's own of the stored logits. Its logits the fused loss's launch's and its two products the
    template's (the routes' and the launches'), each prologue in its launch. Operands of eighths, so every
    product's sum is exact in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        states, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                         for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
        targets = jax.random.randint(keys[2], (tokens,), 0, vocab)
        d_loss = jax.random.normal(keys[3], (tokens,), jnp.float32)
        d_partition = jax.random.normal(keys[4], (tokens,), jnp.float32) / 7
        return states.astype(jnp.bfloat16), table.astype(jnp.bfloat16), targets, d_loss, d_partition

    def fused(states, table, targets, d_loss, d_partition):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", linear_ce="mosaic"):
            terms = linear_ce.head_terms(states, table, targets)
            assert terms is not None
            logits = terms[-1]
            d_states, d_table = linear_ce.head_chunk_gradients(
                logits, table, states, targets, *_chunk_terms(logits, targets), d_loss, d_partition)
        return logits.astype(jnp.float32), d_states, d_table

    def loss(logits, targets, d_loss, d_partition):
        partition = jax.nn.logsumexp(logits, axis=-1)
        picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
        return jnp.sum(d_loss * (partition - picked) + d_partition * partition)

    def whole(states, table, targets, d_loss, d_partition):
        # XLA's bf16 head, its logits' cotangent by autodiff rounded to bf16 as both products read it.
        logits = OutputTable(table, vocab_major=True, precision=chunked.BF16).logits(states)
        d_logits = jax.grad(loss)(logits, targets, d_loss, d_partition).astype(jnp.bfloat16)
        return (logits, jnp.einsum("tv,vd->td", d_logits, table, preferred_element_type=jnp.float32),
                jnp.einsum("tv,td->vd", d_logits, states, preferred_element_type=jnp.float32))

    def truth(states, table, targets, d_loss, d_partition):
        def head(states, table):
            product = jnp.einsum("td,vd->tv", states, table)
            return rounded_to(product, jnp.bfloat16)

        states, table, d_loss, d_partition = (each.astype(jnp.float64)
                                              for each in (states, table, d_loss, d_partition))
        return head(states, table), *jax.grad(lambda states, table: loss(
            head(states, table), targets, d_loss, d_partition), argnums=(0, 1))(states, table)

    with generation.routes() as routes, tuning.seen() as launched:
        jax.eval_shape(fused, *draw(0))
    assert [route.kernel for route in routes if route.choice == "grouped_matmul"] == ["mosaic"] * 2, routes
    assert {type(each.op).__name__ for each in launched} == {"MosaicLinearCE", "MosaicGmm", "MosaicTgmm"}, (
        launched)
    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, "bf16 head's chunk on the template", seeds=32,
                    truth_fn=as_given(truth))


def test_a_4b_heads_chunk_gradients_compile_with_their_prologues_on_sm90():
    """`linear_ce.head_terms` and `linear_ce.head_chunk_gradients` at a 4B model's head (a 2048-token
    chunk of 2560 features into 151936 words, bf16) compiled for a compile-only sm90: no compile refusing
    a launch (spilling, or its warpgroup MMAs serialized: `report.refused`), its three products the
    template's wgmma launches, each prologue in its product's."""
    states = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((2048,), jnp.float32)
    targets = jax.ShapeDtypeStruct((2048,), jnp.int32)

    def fn(states, table, targets, peaks, masses, rests, d_loss, d_partition):
        terms = linear_ce.head_terms(states, table, targets)
        assert terms is not None
        return linear_ce.head_chunk_gradients(terms[-1], table, states, targets, peaks, masses, rests, d_loss,
                                              d_partition)

    operands = (states, table, targets, *(rows,) * 5)
    with (generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"), generation.routes() as routes,
          tuning.seen() as compiled):
        records = compile_mosaic_kernels([KernelCase("4b head chunk", lambda: (fn, operands))], "sm90")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}, routes
    assert all(isinstance(each.config, Tiles) and each.config.family.startswith("wgmma")
               for each in compiled), [each.config for each in compiled]


@pytest.mark.parametrize("vocab", [97, 256], ids=["padded", "whole"])
def test_a_bf16_heads_terms_and_stored_logits_from_one_launch_hold_check_1(vocab):
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`linear_ce.head_terms`, `MOSAIC_LINEAR_CE`'s `logits`), an sm90's launch interpreted, on par with XLA's
    bf16 head (check 1) against the float64 head whose logits round to bf16 (`rounded_to`): the logits as
    stored, each token's loss and log partition, and the share of its row's mass off its target, over a
    vocabulary its tiles pad and one they hold whole. Operands of eighths, so every product's sum is exact in
    any order."""
    tokens, features = 96, 64

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        states, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                         for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
        return (states.astype(jnp.bfloat16), table.astype(jnp.bfloat16),
                jax.random.randint(keys[2], (tokens,), 0, vocab))

    def fused(states, table, targets):
        with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"):
            terms = linear_ce.head_terms(states, table, targets)
        assert terms is not None
        loss, peak, mass, rest, logits = terms
        return logits.astype(jnp.float32), loss, peak + jnp.log(mass), rest / mass

    def terms(logits, targets):
        partition = jax.nn.logsumexp(logits, axis=-1)
        picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
        return logits, partition - picked, partition, 1 - jnp.exp(picked - partition)

    def whole(states, table, targets):
        return terms(OutputTable(table, vocab_major=True, precision=chunked.BF16).logits(states), targets)

    def truth(states, table, targets):
        product = jnp.einsum("td,vd->tv", states.astype(jnp.float64), table.astype(jnp.float64))
        return terms(rounded_to(product, jnp.bfloat16), targets)

    with tuning.seen() as launched:
        jax.eval_shape(fused, *draw(0))
    assert {type(each.op).__name__ for each in launched} == {"MosaicLinearCE"}, launched
    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, "bf16 head's terms and stored logits", seeds=32,
                    truth_fn=as_given(truth))


def test_a_4b_heads_terms_compile_with_their_stored_logits_on_sm90():
    """`linear_ce.head_terms` at a 4B model's head (a 2048-token chunk of 2560 features into 151936 words,
    bf16) for a compile-only sm90: its one launch stores the chunk's logits at their own shape beside its
    row terms, a wgmma tile its derivation's, no compile refusing it (spilling, or its warpgroup MMAs
    serialized: `report.refused`)."""
    states = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    targets = jax.ShapeDtypeStruct((2048,), jnp.int32)

    with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"), tuning.seen() as derived:
        shapes = jax.eval_shape(linear_ce.head_terms, states, table, targets)
    assert shapes is not None and [each.shape for each in shapes] == [(2048,)] * 4 + [(2048, 151936)], shapes
    assert all(isinstance(each.config, Tiles) and each.config.family == "wgmma" for each in derived), derived
    with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"):
        records = compile_mosaic_kernels([KernelCase("4b head terms", lambda: (linear_ce.head_terms,
                                                                               (states, table, targets)))],
                                         "sm90")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)


def test_a_fused_bf16_heads_gradients_taken_in_its_forward_on_the_templates_products_hold_check_1():
    """`fused_head_loss`'s weighted sum of a bf16 head's cross entropies and z-loss, its gradients taken in
    its forward (`linear_ce='mosaic'`, an sm90's launches interpreted, its grouped products' too): a plain
    head's chunk logits held as the launch taking its rows' terms stores them, bf16, and its two backward
    products forming their cotangent from them as they read them (`linear_ce.head_chunk_gradients`), on par
    with the fused head on XLA over drawn heads and weights (check 1) against the float64 fused law: the
    gradients taken at a unit cotangent, the logits' cotangent rounding to bf16 with them (`rounded_to`),
    then scaled by the sum's. Which ran is the loss's routes': the plain head takes the fused choice and
    launches its products on the template, a biased head none. Operands of eighths, so every product's sum
    is exact in any order."""
    tokens, features, vocab, z_loss = 96, 64, 97, 1e-2

    def draw(seed, biased=False):
        keys = jax.random.split(jax.random.key(seed), 5)
        hidden, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                         for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
        bias = jax.random.normal(keys[2], (vocab,), jnp.float32) / 17 if biased else None
        targets = jax.random.randint(keys[3], (tokens,), 0, vocab)
        # Weights known in the forward, some targets weighed at nothing.
        weights = jax.random.uniform(keys[4], (tokens,), jnp.float32) * jax.random.bernoulli(keys[4], .8,
                                                                                            (tokens,))
        cotangent = jax.random.normal(jax.random.fold_in(keys[3], 1), (), jnp.float32)
        return hidden.astype(jnp.bfloat16), table.astype(jnp.bfloat16), bias, targets, weights, cotangent

    def head(table, bias):
        return OutputTable(table, vocab_major=True, bias=bias, precision=chunked.BF16)

    def fused(hidden, table, bias, targets, weights, cotangent, kernel="mosaic"):
        def loss(hidden, table):
            return chunked.fused_head_loss(hidden, head(table, bias), targets, weights, z_loss=z_loss,
                                           tile=(64, 64), predict=False)[0]

        with generation.assumed("sm90"), generation.chosen(linear_ce=kernel, grouped_matmul=kernel):
            return with_gradients(loss)(hidden, table, cotangent)

    def truth(hidden, table, bias, targets, weights, cotangent):
        def loss(hidden, table):
            product = jnp.einsum("td,vd->tv", hidden.astype(jnp.float64), table.astype(jnp.float64))
            logits = rounded_to(product, jnp.bfloat16)
            picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
            log_z = jax.nn.logsumexp(logits, axis=-1)
            terms = log_z - picked + z_loss * jnp.square(log_z)
            return jnp.sum(jnp.where(weights != 0, weights.astype(jnp.float64) * terms, 0))

        total, *gradients = with_gradients(loss)(hidden, table, jnp.ones((), jnp.float64))
        return total, *(cotangent * gradient for gradient in gradients)

    for biased, launched in ((False, {"mosaic"}), (True, set())):
        with generation.routes() as routes:
            jax.eval_shape(fused, *draw(0, biased))
        taken = [route.kernel for route in routes if route.choice == "linear_ce"]
        # A plain head's chunks each select the launch storing their logits (96 tokens, chunks of 64).
        assert taken == ([] if biased else ["mosaic"] * 2), (biased, taken)
        products = {route.kernel for route in routes if route.choice == "grouped_matmul"}
        assert products == launched, (biased, products)
    assert_as_exact(jax.jit(fused), jax.jit(functools.partial(fused, kernel="xla")), draw, "fused bf16 head",
                    seeds=32, truth_fn=as_given(truth))


def _padded(jaxpr, shape: tuple[int, ...]) -> list:
    """The `pad` equations of `jaxpr` and every program within it whose operand is of `shape`."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pad" and tuple(eqn.invars[0].aval.shape) == shape:
            found.append(eqn)
        for param in eqn.params.values():
            for inner in param if isinstance(param, (tuple, list)) else (param,):
                if isinstance(inner, jcore.ClosedJaxpr):
                    found += _padded(inner.jaxpr, shape)
                elif isinstance(inner, jcore.Jaxpr):
                    found += _padded(inner, shape)
    return found


def test_a_4b_heads_fused_loss_takes_whole_products_over_its_unpadded_head_on_sm90():
    """`MOSAIC_LINEAR_CE` at a 4B model's head (8192 tokens of 2560 features into 151936 words, bf16) for a
    compile-only sm90: its derivation weighs every width one warpgroup MMA spans, not only those dividing
    the vocabulary (151936 is 593.5 tiles of 256), and takes 256 columns, which its walk prices below
    128's; its launch reads the head's matrix as it is, the last column tile partial
    (`linear_ce._width_partial`), no padded copy of the head made; no compile refusing it (spilling, or its
    warpgroup MMAs serialized: `report.refused`)."""
    x = jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((8192,), jnp.int32)

    def fn(x, w, t):
        return linear_ce.MOSAIC_LINEAR_CE(x, w, t, None, transpose_rhs=True, interpret=False)[0]

    with generation.assumed("sm90"), tuning.seen() as derived:
        program = jax.make_jaxpr(fn)(x, w, t)
    widths = {tile_columns(each.config, family_of(each.config, jnp.bfloat16)) for each in derived}
    assert widths == {256}, widths
    assert not _padded(program.jaxpr, w.shape), "the head's matrix padded"
    with generation.assumed("sm90"):
        records = compile_mosaic_kernels([KernelCase("4b head", lambda: (fn, (x, w, t)))], "sm90")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)


def test_a_target_past_the_vocabulary_scores_its_partition_on_the_fused_loss():
    """A bf16 head's fused loss (`linear_ce='mosaic'`, an sm90's launch interpreted) over 97 words, a padded
    vocabulary, with some targets the padding id 97: each such token's loss its log partition, its target's
    logit zero (`categorical.label_logit`), not an infinite loss from the padded column past the vocabulary;
    on par with XLA's chunked loss (check 1) against the float64 head whose logits round to bf16. Operands
    of eighths, so every product's sum is exact in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        hidden, table = (jnp.round(jax.random.normal(key, shape, jnp.float32) * 8) / 8
                         for key, shape in ((keys[0], (tokens, features)), (keys[1], (vocab, features))))
        targets = jax.random.randint(keys[2], (tokens,), 0, vocab).at[::7].set(vocab)
        return hidden.astype(jnp.bfloat16), table.astype(jnp.bfloat16), targets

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
        jax.eval_shape(loss("mosaic"), *draw(0))
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["mosaic"], routes
    assert_as_exact(jax.jit(loss("mosaic")), jax.jit(loss("xla")), draw, "bf16 head past its vocabulary",
                    seeds=32, truth_fn=as_given(truth))
