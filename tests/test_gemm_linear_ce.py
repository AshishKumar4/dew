"""Check-1 accuracy, normalizer (`peak`/`mass`/`rest`) parity, gating, sm80/sm90 spill-free compilation,
and TPU derivation tests for the `MOSAIC_LINEAR_CE` kernel arm of `dew.objectives.lm.chunked` (rows 6103,
12136, 12139)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import lowers
from kernel_compile import compile_mosaic_kernels

from dew.nn.kernels import generation, selection
from dew.nn.kernels.templates.gemm import linear_ce
from dew.nn.protocols import OutputTable
from dew.objectives.lm import chunked


def test_chunked_linear_ce_non_gated_cases_take_existing_path_untouched():
    """Cases outside `MOSAIC_LINEAR_CE`'s gate (`predict=True`, `excluded`, `temperature!=1`, scaled
    columns, `softcap`, or unselected default) take `chunked._forward`'s existing XLA path untouched and
    stay bit-equal to `linear_ce='xla'`; an fp32 head, a dtype the kernel takes none of, does so unpinned and
    refuses a `linear_ce='mosaic'` pin (rows 12136, 12457)."""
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
    # Default unselected mode also stays on XLA untouched.
    with generation.assumed("sm90"), generation.routes() as seen:
        got_def, _, _ = chunked.chunked_cross_entropy(x, OutputTable(w, vocab_major=True), t,
                                                      chunks=2, tile=(64, 64), predict=False)
    assert not any(r.kernel == "mosaic" for r in seen), seen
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
    for rec in records:
        assert not rec.get("error"), rec
        assert any(k["kernel"] == linear_ce.LINEAR_CE for k in rec["kernels"]), rec
        assert all(k.get("spilled") == 0 for k in rec["kernels"]), rec


def test_linear_cross_entropy_mixed_dtype_refuses_native():
    """`MOSAIC_LINEAR_CE` refuses mismatched bf16/fp32 operands across eligibility, direct call, and
    `LINEAR_CE_OP` selection (row 6103)."""
    with generation.assumed("sm90"):
        ba = linear_ce.MOSAIC_LINEAR_CE.bind(
            jax.ShapeDtypeStruct((64, 64), jnp.bfloat16), jax.ShapeDtypeStruct((64, 64), jnp.float32),
            jax.ShapeDtypeStruct((64,), jnp.int32), None, transpose_rhs=True, interpret=True)
        assert not linear_ce.MOSAIC_LINEAR_CE.eligible(ba, generation.gpu_target())
        tile = linear_ce.derive_linear_ce((64, 64, 64), jnp.bfloat16, generation.gpu_target(), interpret=True)
        assert tile is not None
        with pytest.raises(ValueError):
            linear_ce.linear_ce(jnp.zeros((64, 64), jnp.bfloat16), jnp.zeros((64, 64), jnp.float32),
                                jnp.zeros((64,), jnp.int32), tiles=tile, multiprocessors=1, interpret=True)
        with generation.chosen(linear_ce="mosaic"), pytest.raises(selection.KernelRefused):
            linear_ce.mosaic_linear_ce(jnp.zeros((64, 64), jnp.bfloat16), jnp.zeros((64, 64), jnp.float32),
                                       jnp.zeros((64,), jnp.int32))


@pytest.mark.parametrize(("generation_name", "family", "shape"), [
    ("sm90", "wgmma", (1, 131072, 4096)), ("sm100", "tcgen05.pair", (256, 896, 4096))],
    ids=["one-consumer fallback", "B200 pair"])
def test_a_linear_cross_entropys_band_reads_the_rows_and_columns_its_launch_walks(generation_name, family,
                                                                                 shape):
    """A linear cross-entropy of one row tile (`derive_linear_ce`), its geometry held by `refused` to one tile
    shape: on an H100 one row's band (`resources.band`) reads the one row tile its launch walks, not the four
    of the rows its tiles are searched at (a cooperative unit's 256), so it takes every column tile a wave
    reaches; on a B200 pair (256 rows, one pair's row tile, as a pair takes no fewer) its column tiles are the
    pair's, its vocabulary rounded up to them (896 columns: 4 tiles of 256, not 3). Theme 5874's review: a
    one-consumer 64 x 64 fallback had taken band 32 of 2048, and a pair's remainder been dropped."""
    _, width, _ = shape
    cluster = 2 if family == "tcgen05.pair" else 1
    side = 128 if cluster > 1 else 64

    def refused(tile):
        return tile.family != family or (tile.block_m, tile.block_n) != (side, side)

    with generation.assumed(generation_name):
        target = generation.gpu_target()
        tile = linear_ce.derive_linear_ce(shape, jnp.bfloat16, target, refused=refused)
    assert tile is not None and not refused(tile), tile
    columns = -(-width // (tile.block_n * cluster))
    reached = target.multiprocessors * tile.programs // cluster
    assert tile.grid_block_n == 1 << (min(columns, reached).bit_length() - 1), tile
