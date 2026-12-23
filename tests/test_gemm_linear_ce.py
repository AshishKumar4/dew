"""`MOSAIC_LINEAR_CE`, the kernel arm of `dew.objectives.lm.chunked`: its gating and sm80/sm90/sm100
spill-free compilation (rows 6103, 12136, 12139)."""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers
from jax.extend import core as jcore
from kernel_compile import compile_mosaic_kernels, mosaic_failures
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, with_gradients

from dew.nn.kernels import generation, grouped_matmul, selection, targets, tuning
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


HALF_LANE = Tiles(64, 128, 64, 2, 1, family="tcgen05.64")
"""One CTA's 64-row tcgen05 tile (`mosaic_sm100.Tcgen05Rings64`): half-lane tensor memory's accumulators."""


@pytest.mark.parametrize(("gpu", "tile"), [pytest.param("sm80", None, marks=lowers("sm80")),
                                           pytest.param("sm90", None, marks=lowers("sm90")),
                                           pytest.param("sm100", None, marks=lowers("sm100")),
                                           pytest.param("sm100", HALF_LANE, marks=lowers("sm100"),
                                                        id="sm100-64-rows")])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_cross_entropy_compiles_spill_free(gpu: str, tile, with_bias: bool):
    """`chunked.chunked_cross_entropy(..., predict=False)` compiles spill-free through `MOSAIC_LINEAR_CE`
    on sm80, sm90 and sm100, a biased head's on sm100 reading its bias in tensor memory's own layout (rows
    6103, 12136), and on one CTA's 64-row tcgen05 tile, its half-lane tile read whole (row 17329)."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 256), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)
    b = jax.ShapeDtypeStruct((512,), jnp.float32) if with_bias else None

    def fn(a, weight, targets, *rest):
        bias = rest[0] if rest else None
        with (generation.chosen(linear_ce="mosaic"),
              tuning.pinned({} if tile is None else {linear_ce.MosaicLinearCE: tile})):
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




def test_a_heads_walk_reads_its_targets_and_each_bias_tile():
    # One turn, one program per SM and full waves. With no copy latency the target bytes
    # still use the same stream bandwidth. Adding a wait costs one latency per wave.
    tile = Tiles(128, 128, 64, 3, 1, family="tcgen05", turns=1)
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        assert target.copy_latency and target.multiprocessors and target.memory_rate
        fixed, _ = target.copy_latency

        def timed(copy):
            part = dataclasses.replace(target.part or targets.Measured(), copy=copy)
            clocks = dataclasses.replace(target.clocks, copy=copy)
            return target.replace(measured={target.device_kind: part}, clocked={target.device_kind: clocks})

        streamed, staged = timed(None), timed((fixed, 0.0))
        for waves in (1, 3):
            width = waves * target.multiprocessors * tile.block_n
            quote = functools.partial(linear_ce._walk_seconds, tile, shape=(tile.share, width, 256),
                                      dtype=jnp.bfloat16, logits=False)
            plain = quote(target=staged)
            waited = quote(target=streamed) + waves * fixed
            biased = waited + width * jnp.dtype(jnp.float32).itemsize / target.memory_rate
            assert_computes_the_oracle(np.float64(plain), np.float64(waited), "target copies", roundings=8)
            assert_computes_the_oracle(np.float64(quote(target=staged, has_bias=True)),
                                       np.float64(biased), "target and bias copies", roundings=10)


@lowers("sm90")
def test_a_4b_heads_fused_loss_keeps_its_derived_warpgroup_tile_on_sm90():
    """`MOSAIC_LINEAR_CE` at a 4B model's head (8192 tokens of 2560 features into 151936 words, bf16) compiled
    for a compile-only sm90 at the tile its derivation takes, a wgmma one, no compile refusing it (spilling,
    or its warpgroup MMAs serialized: `refusals.refused`): its summaries written from registers, where a
    staged bulk copy's alignment check between its tiles serialized every wgmma tile's MMAs (C7520) and the
    launch stepped down to a spilling mma.sync tile."""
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


@pytest.mark.parametrize(("biased", "tile", "distilled"), [
    (False, (64, 64), False), (False, None, False), (True, (64, 64), False), (True, None, False),
    (False, (64, 64), True)], ids=["plain-tiled", "plain-whole", "biased-tiled", "biased-whole", "distilled"])
def test_a_bf16_heads_gradients_on_the_templates_products_hold_check_1(biased, tile, distilled):
    """`chunked_cross_entropy`'s gradients of a bf16 head on its fused loss (`linear_ce='mosaic'`, an sm90's
    launches interpreted, its grouped products' too): a plain tiled head's tiles on the template's products
    (`linear_ce.head_tile_gradients`, its logits' cotangent formed in the first's epilogue), a head that
    keeps its whole logits and a biased one on XLA's cotangent and products, each on par with the whole
    head's logits over drawn heads (check 1) against the float64 head whose logits round to bf16
    (`rounded_to`, its cotangent rounding with them); and a plain tiled head distilled from a plain bf16
    teacher (`chunked.head_distillation`, its loss each token's cross entropy and forward KL), the KL's
    cotangent formed beside the cross entropy's in the same epilogue (`head_tile_gradients`' `beside`, row
    19646), against the float64 heads whose logits each round to bf16. Which ran is the launches the step
    took: a tiled head's fused loss and the plain whole head's one launch storing its logits
    (`linear_ce.head_terms`), the plain tiled heads' backward its products on the template, the others none;
    its routes report those alone, the backward's question of the fused choice none. Operands of eighths, so
    every product's sum is exact in any order."""
    tokens, features, vocab = 96, 64, 97

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        bias = jax.random.normal(keys[2], (vocab,), jnp.float32) / 17 if biased else None
        targets = jax.random.randint(keys[3], (tokens,), 0, vocab)
        cotangent = jax.random.normal(jax.random.fold_in(keys[3], 1), (tokens,), jnp.float32)
        # The teacher's states and table, of eighths as the student's: drawn apart from them.
        teacher = _eighths(jax.random.split(jax.random.fold_in(keys[3], 2)), tokens, features, vocab)
        return *_eighths(keys, tokens, features, vocab), bias, targets, cotangent, *teacher

    def head(table, bias):
        return OutputTable(table, vocab_major=True, bias=bias, precision=chunked.BF16)

    def fused(hidden, table, bias, targets, cotangent, reference, theirs):
        def loss(hidden, table):
            if not distilled:
                return chunked.chunked_cross_entropy(hidden, head(table, bias), targets, 2, tile=tile,
                                                     predict=False)[0]
            # Its tokens as two rows of positions, which a distillation reads.
            rows = (2, tokens // 2)
            ones = jnp.ones(rows, jnp.float32)
            (losses, _, _), read = chunked.head_distillation(
                hidden.reshape(*rows, features), head(table, bias), targets.reshape(rows), ones,
                reference.reshape(*rows, features), head(theirs, None), ones > 0, 1.0, tile=tile,
                predict=False)
            return (losses + read.divergence).reshape(tokens)

        with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic", grouped_matmul="mosaic"):
            return with_gradients(loss)(hidden, table, cotangent)

    def terms(logits, targets, teacher):
        # Each token's cross entropy, and its forward KL from the teacher's logits where distilled.
        picked = jnp.take_along_axis(logits, targets[:, None], axis=-1)[:, 0]
        ce = jax.nn.logsumexp(logits, axis=-1) - picked
        if not distilled:
            return ce
        q = jax.nn.softmax(teacher, axis=-1)
        return ce + jnp.sum(q * (jax.nn.log_softmax(teacher, axis=-1) - jax.nn.log_softmax(logits, axis=-1)),
                            axis=-1)

    def whole(hidden, table, bias, targets, cotangent, reference, theirs):
        teacher = head(theirs, None).logits(reference).astype(jnp.float32) if distilled else None

        def loss(hidden, table):
            return terms(head(table, bias).logits(hidden), targets, teacher)

        return with_gradients(loss)(hidden, table, cotangent)

    def truth(hidden, table, bias, targets, cotangent, reference, theirs):
        def rounded(states, matrix):
            product = jnp.einsum("td,vd->tv", states.astype(jnp.float64), matrix.astype(jnp.float64))
            return rounded_to(product, jnp.bfloat16)

        teacher = rounded(reference, theirs) if distilled else None

        def loss(hidden, table):
            logits = rounded(hidden, table) + (0.0 if bias is None else bias.astype(jnp.float64))
            return terms(logits, targets, teacher)

        return with_gradients(loss)(hidden, table, cotangent)

    with generation.routes() as routes, tuning.seen() as launched:
        jax.eval_shape(fused, *draw(0))
    losses = [each for each in launched if isinstance(each.op, linear_ce.MosaicLinearCE)]
    # A distillation's tiles read both heads' terms through the launch, a launch at each tile it traces.
    assert bool(losses) if distilled else len(losses) == (0 if biased and tile is None else 1), losses
    reported = [route.kernel for route in routes if route.choice == "linear_ce"]
    assert reported == ["mosaic"] * len(losses), routes
    template = (grouped_matmul.MosaicGmm, grouped_matmul.MosaicTgmm)
    products = [each for each in launched if isinstance(each.op, template)]
    assert bool(products) == (not biased and tile is not None), products
    label = (f"bf16 head{' biased' if biased else ''} {'whole' if tile is None else 'tiled'} "
             f"{'distilled' if distilled else 'fused'}")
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

    with generation.chosen(linear_ce="mosaic"), tuning.seen() as launched:
        d_hidden, d_table = jax.grad(loss, argnums=(0, 1))(hidden, table)
    assert sum(isinstance(each.op, linear_ce.MosaicLinearCE) for each in launched) == 1, launched
    assert any(isinstance(each.op, grouped_matmul.MosaicTgmm) for each in launched), launched
    assert (d_hidden.shape, d_table.shape) == (hidden.shape, table.shape)


@pytest.mark.parametrize(("gpu", "tile"), [("sm90", None), ("sm100", None), ("sm100", HALF_LANE)],
                         ids=["sm90", "sm100", "sm100-64-rows"])
@pytest.mark.parametrize("vocab", [97, 256], ids=["padded", "whole"])
def test_a_bf16_heads_terms_and_stored_logits_from_one_launch_hold_check_1(vocab, gpu, tile):
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`linear_ce.head_terms`, `MOSAIC_LINEAR_CE`'s `logits`), an sm90's launch and an sm100's interpreted (the
    latter's rows reduced in tensor memory's own layout; on a 64-row tcgen05 tile, its half-lane tile read
    whole as its chunks give it, `Tcgen05Issuer.native_reads`, row 17329), on par with XLA's bf16 head
    (check 1) against the float64 head whose logits round to bf16 (`rounded_to`): the logits as stored, each
    token's loss and log partition, and the share of its row's mass off its target, over a vocabulary its
    tiles pad and one they hold whole. Operands of eighths, so every product's sum is exact in any order."""
    draw = functools.partial(_drawn_head, tokens=96, features=64, vocab=vocab)

    def fused(states, table, targets):
        with (generation.assumed(gpu), generation.chosen(linear_ce="mosaic"),
              tuning.pinned({} if tile is None else {linear_ce.MosaicLinearCE: tile})):
            terms = linear_ce.head_terms(states, table, targets, best=False)
        assert terms is not None
        loss, peak, mass, rest, _, logits = terms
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
    [stored] = launched
    assert isinstance(stored.op, linear_ce.MosaicLinearCE) and stored.arguments.arguments["logits"], stored
    assert tile is None or stored.config == tile, stored.config
    assert_as_exact(jax.jit(fused), jax.jit(whole), draw, "bf16 head's terms and stored logits", seeds=32,
                    truth_fn=as_given(truth))


def test_a_heads_row_summaries_scale_with_its_rows_in_a_steps_memory_plan():
    """`MOSAIC_LINEAR_CE`'s row summaries a column tile (its rows' first columns at their maxima among them,
    `best`), beside a whole head's stored logits (`head_terms`'), descend from its rows' axis in a step's
    memory plan (`live_buffers.provenance` of the
    module XLA compiles for an H100, its custom call's `OUTPUT_DIMS`), as the logits do: a batch-sized plan
    scales them with the batch, where a constant extent held 74 MiB of a 4B head's at 8192 rows fixed."""
    from live_buffers_support import descended, instruction_ids, module_bytes

    x = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((512, 64), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((256,), jnp.int32)

    def fn(x, w, t):
        return linear_ce.MOSAIC_LINEAR_CE(x, w, t, None, transpose_rhs=True, interpret=False, logits=True,
                                          best=True)

    with generation.assumed("sm90"):
        module = jax.jit(fn).trace(x, w, t).lower(lowering_platforms=("cuda",)).as_text(dialect="hlo")
    found = descended(module)
    calls = instruction_ids(module_bytes(module)).items()
    [launch] = [found[name] for name, each in calls if each.opcode == "custom-call"
                and isinstance(found.get(name), list) and len(found[name]) >= 6]
    # The summaries `[column tiles, rows]`, then the logits `[rows, columns]`: each one's rows the rows'
    # (argument 0, axis 0), its column tiles the head's, of no argument's batch.
    rows = [summary[1] for summary in launch[:5]] + [launch[5][0]]
    assert rows == [frozenset({(0, 0)})] * 6, launch


def test_a_4b_heads_terms_compile_with_their_stored_logits_on_sm90():
    """`linear_ce.head_terms` at a 4B model's head (a 2048-token chunk of 2560 features into 151936 words,
    bf16) for a compile-only sm90, its rows' predictions formed too: its one launch stores the chunk's
    logits at their own shape beside its row terms, a wgmma tile its derivation's, no compile refusing it
    (spilling, or its warpgroup MMAs serialized: `refusals.refused`)."""
    terms = functools.partial(linear_ce.head_terms, best=True)
    states = jax.ShapeDtypeStruct((2048, 2560), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    targets = jax.ShapeDtypeStruct((2048,), jnp.int32)

    with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"), tuning.seen() as derived:
        shapes = jax.eval_shape(terms, states, table, targets)
    assert shapes is not None and [each.shape for each in shapes] == [(2048,)] * 5 + [(2048, 151936)], shapes
    assert all(isinstance(each.config, Tiles) and each.config.family == "wgmma" for each in derived), derived
    with generation.assumed("sm90"), generation.chosen(linear_ce="mosaic"):
        case = KernelCase("4b head terms", lambda: (terms, (states, table, targets)))
        records = compile_mosaic_kernels([case], "sm90")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)


B200_HEAD = (24576, 2048, 248320)
"""A B200 step's whole head: 6 sequences of 4096 tokens of 2048 features into 248320 words."""


@lowers("sm100")
def test_a_wide_heads_terms_and_predictions_keep_their_pair_tile_on_sm100():
    """`MOSAIC_LINEAR_CE` as `linear_ce.head_terms` launches it on a GPU at a B200 step's whole head
    (`B200_HEAD`, bf16: its logits stored, rounded to bf16, its rows' predictions formed) for a compile-only
    sm100: it keeps the tcgen05 pair tile its derivation takes, no compile refusing it (a spill,
    `refusals.refused`), its rows reduced in tensor memory's own layout. Reduced in its epilogue's, every
    tcgen05 tile spilled and the launch stepped down to an mma.sync tile, 4.3x slower."""
    tokens, features, vocab = B200_HEAD
    x = jax.ShapeDtypeStruct((tokens, features), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((vocab, features), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((tokens,), jnp.int32)

    def fn(x, w, t):
        return linear_ce.MOSAIC_LINEAR_CE(x, w, t, None, transpose_rhs=True, round_logits=True,
                                          interpret=False, logits=True, best=True)

    with generation.assumed("sm100"), tuning.seen() as derived:
        jax.eval_shape(fn, x, w, t)
    taken = {each.config for each in derived}
    assert all(isinstance(config, Tiles) and config.family == "tcgen05.pair" for config in taken), taken
    with generation.assumed("sm100"), tuning.seen() as compiled:
        records = compile_mosaic_kernels([KernelCase("b200 head terms", lambda: (fn, (x, w, t)))], "sm100")
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    assert {each.config for each in compiled} == taken, (taken, [each.config for each in compiled])


def test_a_fused_bf16_heads_gradients_taken_in_its_forward_on_the_templates_products_hold_check_1():
    """`fused_head_loss`'s weighted sum of a bf16 head's cross entropies and z-loss, its gradients taken in
    its forward (`linear_ce='mosaic'`, an sm90's launches interpreted): a plain head's chunk logits held as
    the launch taking its rows' terms stores them, bf16 (`linear_ce.head_terms`), its gradients formed from
    them by XLA's cotangent and products, on par with the fused head on XLA over drawn heads and weights
    (check 1) against the float64 fused law: the gradients taken at a unit cotangent, the logits' cotangent
    rounding to bf16 with them (`rounded_to`), then scaled by the sum's. Which ran is the loss's routes': a
    plain head's chunks each take the launch, a biased head none, and neither a template's product.
    Operands of eighths, so every product's sum is exact in any order."""
    tokens, features, vocab, z_loss = 96, 64, 97, 1e-2

    def draw(seed, biased=False):
        keys = jax.random.split(jax.random.key(seed), 5)
        hidden, table = _eighths(keys, tokens, features, vocab)
        bias = jax.random.normal(keys[2], (vocab,), jnp.float32) / 17 if biased else None
        targets = jax.random.randint(keys[3], (tokens,), 0, vocab)
        # Weights known in the forward, some targets weighed at nothing.
        weights = jax.random.uniform(keys[4], (tokens,), jnp.float32) * jax.random.bernoulli(keys[4], .8,
                                                                                            (tokens,))
        cotangent = jax.random.normal(jax.random.fold_in(keys[3], 1), (), jnp.float32)
        return hidden, table, bias, targets, weights, cotangent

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

    for biased in (False, True):
        with generation.routes() as routes:
            jax.eval_shape(fused, *draw(0, biased))
        taken = [route.kernel for route in routes if route.choice == "linear_ce"]
        # A plain head's chunks each select the launch storing their logits (96 tokens, chunks of 64).
        assert taken == ([] if biased else ["mosaic"] * 2), (biased, taken)
        products = {route.kernel for route in routes if route.choice == "grouped_matmul"}
        assert products == set(), (biased, products)
    assert_as_exact(jax.jit(fused), jax.jit(functools.partial(fused, kernel="xla")), draw, "fused bf16 head",
                    seeds=32, truth_fn=as_given(truth))


@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
def test_a_fused_heads_predictions_are_its_launchs_none_read_back_from_its_stored_logits(gpu):
    """`fused_head_loss`'s predictions of a plain bf16 head, its gradients taken in its forward on the
    launch that stores each chunk's logits (`linear_ce.head_terms`, an sm90's launch and an sm100's
    interpreted, the latter's rows reduced in tensor memory's own layout): each
    row's first column at its maximum, XLA's head's to the column, over a vocabulary of three column tiles
    the last one padded, the launch's own (each tile's first column at its row's maximum beside its other
    terms), so no argmax reads a chunk's stored logits back (an H100's step read a 248320-word head's for
    it, 2 ms a 2048-token chunk). Operands of eighths, whose bf16 logits tie often; and a row gone NaN (a
    training activation's: its first NaN, column 0) and one past fp32's largest (its first infinite logit,
    not a column the softmax's finite peak names), each `jnp.argmax`'s of the row's bf16 logits (XLA's head
    breaks no tie of NaNs)."""
    vocab = 300
    draw = functools.partial(_drawn_head, tokens=96, features=64, vocab=vocab)

    def predicted(hidden, table, targets, kernel="mosaic"):
        def loss(hidden, table):
            head = OutputTable(table, vocab_major=True, precision=chunked.BF16)
            total, (_, best, _) = chunked.fused_head_loss(hidden, head, targets, jnp.ones(targets.shape),
                                                          tile=(64, 64), predict=True)
            return total, best

        with generation.assumed(gpu), generation.chosen(linear_ce=kernel, grouped_matmul=kernel):
            *_, best = with_gradients(loss, has_aux=True)(hidden, table, jnp.ones(()))
        return best

    with generation.routes() as routes:
        program = jax.make_jaxpr(predicted)(*draw(0))
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["mosaic"] * 2, routes
    read = [eqn for eqn in _equations(program.jaxpr, "argmax") if eqn.invars[0].aval.shape[-1] == vocab]
    assert not read, read
    for seed in range(4):
        args = draw(seed)
        np.testing.assert_array_equal(jax.jit(predicted)(*args),
                                      jax.jit(functools.partial(predicted, kernel="xla"))(*args))
    hidden, table, targets = draw(0)
    hidden = hidden.at[0].set(jnp.nan).at[1].set(jnp.zeros_like(hidden[1]).at[0].set(3e38))
    logits = jnp.einsum("td,vd->tv", hidden[:2].astype(jnp.float32), table.astype(jnp.float32))
    np.testing.assert_array_equal(jax.jit(predicted)(hidden, table, targets)[:2],
                                  jnp.argmax(logits.astype(jnp.bfloat16), axis=-1))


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


def _equations(jaxpr, primitive: str) -> list:
    """The `primitive` equations of `jaxpr` and of every program within it."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == primitive:
            found.append(eqn)
        for param in eqn.params.values():
            for inner in param if isinstance(param, (tuple, list)) else (param,):
                if isinstance(inner, jcore.ClosedJaxpr):
                    found += _equations(inner.jaxpr, primitive)
                elif isinstance(inner, jcore.Jaxpr):
                    found += _equations(inner, primitive)
    return found


def _padded(jaxpr, shape: tuple[int, ...]) -> list:
    """The `pad` equations of `jaxpr` and every program within it whose operand is of `shape`."""
    return [eqn for eqn in _equations(jaxpr, "pad") if tuple(eqn.invars[0].aval.shape) == shape]


def test_a_4b_heads_fused_loss_takes_whole_products_over_its_unpadded_head_on_sm90():
    """`MOSAIC_LINEAR_CE` at a 4B model's head (8192 tokens of 2560 features into 151936 words, bf16) for a
    compile-only sm90: its derivation weighs every width one warpgroup MMA spans, not only those dividing
    the vocabulary (151936 is 593.5 tiles of 256), and takes one whose last column tile is partial, its walk
    pricing every column tile's row summaries beside its products; its launch reads the head's matrix as it
    is, the last column tile partial (`linear_ce._width_partial`), no padded copy of the head made; no
    compile refusing it (spilling, or its warpgroup MMAs serialized: `refusals.refused`)."""
    x = jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((151936, 2560), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((8192,), jnp.int32)

    def fn(x, w, t):
        return linear_ce.MOSAIC_LINEAR_CE(x, w, t, None, transpose_rhs=True, interpret=False)[0]

    with generation.assumed("sm90"), tuning.seen() as derived:
        program = jax.make_jaxpr(fn)(x, w, t)
    widths = {tile_columns(each.config, family_of(each.config, jnp.bfloat16)) for each in derived}
    assert widths and all(w.shape[0] % width for width in widths), widths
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
        jax.eval_shape(loss("mosaic"), *draw(0))
    assert [route.kernel for route in routes if route.choice == "linear_ce"] == ["mosaic"], routes
    assert_as_exact(jax.jit(loss("mosaic")), jax.jit(loss("xla")), draw, "bf16 head past its vocabulary",
                    seeds=32, truth_fn=as_given(truth))
