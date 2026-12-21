"""Whole rows and packed tiles through interpretation and device compilation."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for
from lowered_reads import mosaic_grid

from dew.nn import programs
from dew.nn.kernels import generation, launches, tuning
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, emission, outputs, refusals, rows, scan

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]


def _check(call, args, expected, chip="sm90"):
    with generation.assumed(chip, interpreted=True):
        got = call(*map(jnp.asarray, args), interpret=True)
    assert jax.tree.structure(got) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(lambda *xs: call(*xs, interpret=False), tuning.shapes(args), chip)

        lowered = lower()
        # Each Mosaic GPU launch states its cost to XLA's analysis (its `cost_estimate_json`).
        assert all(call.flops is not None for call in kernel_calls(lowered, unrun=True)
                   if call.kind == "mosaic_gpu")
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        return assembled.binaries(executable)


def test_a_padded_rows_first_two_choices_and_total_share_one_warpgroup():
    def choose(row, x):
        indices = row.iota(x.size)
        empty = row.full(x.size, 0, jnp.int32)

        def step(i, state):
            scores, ranks = state
            _, best = row.argmax(scores)
            return jnp.where(indices == best, -jnp.inf, scores), jnp.where(indices == best, i + 1, ranks)

        _, ranks = jax.lax.fori_loop(0, 2, step, (x, empty))
        return ranks, x + row.sum(jnp.where(x > 0, x, 0))

    def launch(x, *, interpret):
        def result(source):
            return tuple(outputs.output(t, outputs.axis(source, 0), outputs.axis(source, 1))
                         for t in (jnp.int32, jnp.float32))

        return rows.map_rows(x, choose, out_type=result, name="rank", pad=-jnp.inf)

    x = np.ones((2, 257), np.float32)
    x[:, (3, 256)] = 7
    ranks = np.zeros((2, 384), np.int32)
    ranks[:, (3, 256)] = (1, 2)
    expected = np.pad(x + x.sum(1, keepdims=True), ((0, 0), (0, 127)), constant_values=-np.inf)
    kernel, = _check(launch, (x,), (ranks, expected))
    assert kernel.threads == 128


@pytest.mark.parametrize("live", [37, None], ids=["bounded", "whole"])
@pytest.mark.parametrize("transpose", [True, False])
def test_a_block_transform_bounds_each_matrix_before_packing(transpose, live):
    """A block map reads each matrix's live rows alone, zeros past them, and every row where all are live,
    then packs the hook's codes and scales (row 16562: a whole input still read and compared a bound per
    load)."""
    def packed(x, scale):
        value = (x * scale).astype(jnp.uint8)
        pairs = value.reshape(value.shape[0], -1, 2).astype(jnp.uint32)
        shifts = jax.lax.broadcasted_iota(jnp.uint32, pairs.shape, 2) * jnp.uint32(4)
        return (pairs << shifts).sum(-1).astype(jnp.uint8), value.reshape(value.shape[0], -1, 16).max(-1)

    def launch(x, scale, *, interpret):
        settings = {"block": 16, "transpose": transpose, "interpret": interpret,
                    "live": None if live is None else jnp.int32(live)}
        codes = rows.map_blocks(x, packed, name="codes", code_dtype=jnp.uint8, pack=2, tensor=scale,
                                **settings)
        data = rows.map_blocks(x, lambda v: (2 * v).astype(jnp.bfloat16), name="values", decoded=True,
                               code_dtype=jnp.bfloat16, **settings)
        return (*codes, data)

    x = np.random.default_rng(16).integers(0, 8, (2, 48, 160)).astype(np.float32)
    wanted = (x * 2).astype(np.uint8)
    if live is not None:
        wanted[:, live:] = 0
    data = wanted.astype(jnp.bfloat16)
    if transpose:
        wanted = wanted.swapaxes(-1, -2)
    codes = wanted[..., ::2] + 16 * wanted[..., 1::2]
    scales = wanted.reshape(*wanted.shape[:-1], -1, 16).max(-1)
    _check(launch, (x, np.array(2, np.float32)), (codes, scales, data), "sm103")


def _split(x, dy, *, interpret=False):
    return rows.pointwise((x, dy), lambda a, b, d: (a * d, b * d, a + b), parts=(2, 1),
                          output_parts=(2, 1), dtypes=(x.dtype, dy.dtype), name="split", interpret=interpret)


def test_one_launch_maps_leaves_of_their_own_shapes_each_at_its_own_scalars():
    """A step's optimizer leaves, of three shapes, mapped in one launch (`rows.leaves`): each leaf's own
    scalar and the call's beside it, an integer position carried, the first output in its operand's
    buffer, each leaf's sum of a term beside, a leaf's tail past its last whole chunk masked."""
    shapes = [(3, 5), (rows.LEAF_CHUNK + 7,), (2, rows.LEAF_CHUNK)]
    rng = np.random.default_rng(0)
    args = [part for shape in shapes for part in (rng.integers(-8, 8, size=shape).astype(np.float32) / 4,
                                                  rng.integers(0, 9, size=shape).astype(np.int32))]
    rates = np.array([[0.5], [0.25], [2.0]], np.float32)

    def call(*operands, interpret):
        return rows.leaves([operands[at:at + 2] for at in range(0, len(operands), 2)],
                           lambda x, n, rate, kept: (x * kept - rate * n.astype(jnp.float32), n + 1),
                           dtypes=(jnp.float32, jnp.int32), name="leaves", interpret=interpret,
                           aliases=((0, 0),), group_scalars=jnp.asarray(rates),
                           call_scalars=(jnp.float32(0.75),),
                           partial=lambda x, n, y, m: m.astype(jnp.float32))

    mapped = [(x * np.float32(0.75) - rate * n.astype(np.float32), n + 1)
              for (x, n), rate in zip(zip(args[::2], args[1::2], strict=True), rates[:, 0], strict=True)]
    _check(call, args, (mapped, np.array([m.sum() for _, m in mapped], np.float32)))

    def uniform(*operands, interpret):
        return rows.leaves([operands[at:at + 2] for at in range(0, len(operands), 2)],
                           lambda x, n, kept: (x * kept,), dtypes=(jnp.float32,), name="leaves",
                           interpret=interpret, call_scalars=(jnp.float32(0.75),))

    # Leaves of no scalars of their own, the call's alone.
    _check(uniform, args, ([(x * np.float32(0.75),) for x in args[::2]], None))

    def copied(*operands):
        return rows.leaves([operands], lambda x: (x,), dtypes=(jnp.float32,), name="leaves", interpret=True)

    # A stacked expert bank of 2^31 elements, whole chunks, is read a chunk a row; a leaf with a tail past
    # 2^31 elements is refused, its map left its caller's.
    bank = jax.ShapeDtypeStruct((8, 256, 2048, 512), jnp.float32)
    with generation.assumed("sm90", interpreted=True):
        (((held,),), _) = jax.eval_shape(copied, bank)
        assert held.shape == bank.shape
        with pytest.raises(ValueError):
            jax.eval_shape(copied, jax.ShapeDtypeStruct((2**31 + 7,), jnp.float32))


@pytest.mark.parametrize("width", [127, 256, 19 * 1024])
def test_a_packed_map_separates_ranges_and_preserves_result_types(width):
    x = np.random.default_rng(17).integers(-3, 4, (3, 2 * width)).astype(jnp.bfloat16)
    dy = np.full((3, width), 2, np.float32)
    a, b = np.split(x, 2, axis=1)
    _check(_split, (x, dy), (x + x, (a + b).astype(np.float32)))
    if width % scan.THREADS == 0:
        # Each contiguous range is tiled exactly. No program straddles a range boundary.
        with generation.assumed("sm90"):
            lowered = lowered_for(_split, tuning.shapes((x, dy)), "sm90")
        (call,) = kernel_calls(lowered, unrun=True)
        programs = math.prod(mosaic_grid(call.ir))
        assert programs % x.shape[0] == 0 and dy.size % programs == 0


def test_a_wide_packed_map_fits_both_halves_of_each_side_at_its_requested_residency():
    """Two matrices carry three logical operands, and the outputs do the same."""
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        packed, single = (jax.ShapeDtypeStruct((2048, n), jnp.float32) for n in (8192, 4096))
        traced = jax.make_jaxpr(_split)(packed, single)
        kernel, = [e for e in programs.equations(traced.jaxpr) if e.primitive in programs.NATIVE_KERNELS]
        assert emission.resident_of(kernel) * 6 * single.shape[1] <= target.multiprocessor.registers


@pytest.mark.parametrize(("width", "size", "programs"), [
    (128, 12, 2), (151, 12, 2), (2560, 12, 2), (5120, 12, 2), (8192, 12, 2), (8320, 12, 2), (65536, 12, 2),
    # A residue's rows no whole count of programs takes (five, two programs) and past the programs a
    # forward's multiprocessors hold (685 a residue, seven programs): the first programs walk a row more.
    (128, 15, 2), (128, 2055, 7)])
def test_a_row_reduction_precedes_the_map_and_partials_keep_their_residue(width, size, programs):
    """A row reduction and its map, forward and reverse (a weight a residue of three rows), interpreted on
    Mosaic GPU's warpgroups and lowered for an H100: each row's total and its map exact, and each reverse
    program's partial its residue's rows it walked (`programs` a residue, the first ones a row more where
    they divide the rows unevenly), compiled unspilled."""
    def launch(x, weight, *, interpret):
        def terms(value, *, weight, statistic, mask):
            return value, value

        def finish(value, total):
            return (value + total[:, None], None), total

        y, _, stats = rows.reduce_rows((x,), terms, finish, name="total", interpret=interpret,
                                       dtypes=(x.dtype, None))

        def reverse(value, *, weight, statistic, mask):
            return value * weight, (value, statistic)

        def gradient(held, total):
            value, statistic = held
            return (value - total[:, None], statistic[:, None] + value), value

        dx, dg, partial = rows.reduce_rows((x,), reverse, gradient, weight=weight, statistics=stats,
                                           name="partials", programs=programs, interpret=interpret,
                                           dtypes=(x.dtype, x.dtype))
        return y, dx, dg, partial

    x = np.random.default_rng(7).integers(-3, 4, (size, width)).astype(np.float32)
    weight = np.arange(3, dtype=np.float32)[:, None] * np.ones((3, width), np.float32)
    total = x.sum(1, keepdims=True)
    dx = x - (x * np.tile(weight, (size // 3, 1))).sum(1, keepdims=True)
    # Program `group * 3 + residue` walks its residue's rows `row // 3` of `group` in turn among them.
    walked = np.arange(size)
    partial = np.stack([x[(walked % 3 == index % 3) & ((walked // 3) % programs == index // 3)].sum(0)
                        for index in range(3 * programs)])
    _check(launch, (x, weight), (x + total, dx, x + total, partial))


@pytest.mark.parametrize(("width", "parts"), [(128, 4), (2560, 4), (128, 1)])
def test_a_row_reductions_formed_operand_is_formed_from_its_sides_at_each_tile(width, parts):
    """A row reduction's first operand formed in the kernel from its sides (`reduce_rows`' `formed`), never
    read: a hyper-connection's mixed streams, each `bf16(post[k] * out) + bf16(sum_j comb[j, k] * old[j])` in
    fp32, formed from the streams it mixes (a row's parts side by side), the branch, each part's weight and
    the mixing matrix a row (its rows `parts` values operands), summed whole and mapped back, the formed
    streams written as a row's parts (`Parted`), as its sum and map both read them; one stream's too (a
    hyper-connection of one, its residual weighted)."""

    def rounded(value):
        return value.astype(jnp.bfloat16).astype(jnp.float32)

    def launch(old, out, post, *comb, interpret):
        def form(old, out, post, *comb):
            return tuple(rounded(post[k] * out) + rounded(sum((comb[j][k] * old[j] for j in range(1, parts)),
                                                              comb[0][k] * old[0]))
                         for k in range(parts))

        def terms(formed, *, weight, statistic, mask):
            return sum(each * each for each in formed), formed

        def finish(formed, total):
            return (tuple(each + total[:, None] for each in formed),), total

        return rows.reduce_rows((old, out, post, *comb), terms, finish, name="mixed", interpret=interpret,
                                dtypes=(rows.Parted(jnp.float32),), parts=parts,
                                parted=("rows", None, "values", *("values",) * parts),
                                formed=(form, 3 + parts))

    rng = np.random.default_rng(5)
    old = rng.integers(-2, 3, (12, parts, width)).astype(np.float32)
    out, post = (rng.integers(-2, 3, shape).astype(np.float32) for shape in ((12, width), (12, parts)))
    comb = rng.integers(-1, 2, (12, parts, parts)).astype(np.float32)
    formed = post[:, :, None] * out[:, None, :] + np.einsum("rjk,rjw->rkw", comb, old)
    total = (formed * formed).sum((1, 2))
    expected = ((formed + total[:, None, None]).reshape(12, parts * width), total)
    _check(launch, (old.reshape(12, parts * width).astype(jnp.bfloat16), out.astype(jnp.bfloat16), post,
                    *(comb[:, j] for j in range(parts))), expected)


def test_a_whole_bfloat16_rows_norm_gradient_keeps_each_programs_partial():
    """A blocked input and its derivative share a one-row tile through a 12-trip reverse."""
    def normalized(x, dy, weight, square, *, interpret):
        def terms(x, dy, *, weight, statistic, mask):
            inverse = jax.lax.rsqrt(statistic)
            scaled, m = x * inverse[:, None], dy * weight
            return m * scaled, (x, m, scaled, dy, inverse, statistic)

        def finish(carry, total):
            x, m, scaled, dy, inverse, square = carry
            adjust = total * (-0.5 / square) / x.shape[-1]
            return (m * inverse[:, None] + 2 * x * adjust[:, None],), dy * scaled

        return rows.reduce_rows((x, dy), terms, finish, name="norm", dtypes=(x.dtype,), weight=weight,
                                statistics=square, programs=2, interpret=interpret)

    rng = np.random.default_rng(17)
    x, dy, weight = (rng.choice([-2., 2.], size=s).astype(np.float32)
                     for s in ((24, 2048), (24, 2048), (2048,)))
    h, m = x / 2, dy * weight
    dx = (m - h * np.mean(m * h, axis=1, keepdims=True)) / 2
    dw = (h * dy).reshape(12, 2, -1).sum(0)
    args = (x.astype(jnp.bfloat16), dy.astype(jnp.bfloat16), weight, np.full(24, 4., np.float32))
    _check(normalized, args, (dx.astype(jnp.bfloat16), dw))


def _totaled(x):
    """Each row of `x` plus its total, and the totals: a forward row reduction (`rows.reduce_rows`) as a GPU
    runs it."""
    def terms(value, *, weight, statistic, mask):
        return value, value

    def finish(value, total):
        return (value + total[:, None], None), total

    y, _, stats = rows.reduce_rows((x,), terms, finish, name="total", interpret=False, dtypes=(x.dtype, None))
    return y, stats


def _totaled_and_summed(x):
    """`_totaled`, its map's rows summed again as it writes them (`reduce_rows`' `along`)."""
    def terms(value, *, weight, statistic, mask):
        return value, value

    def finish(value, total):
        return (value + total[:, None], None), total, (value,)

    y, _, summed, stats = rows.reduce_rows((x,), terms, finish, name="total", interpret=False,
                                           dtypes=(x.dtype, None), along=(rows.Along(),))
    return y, summed, stats


def _stores_across_a_pair(reduction, chip: str, rows: int = 4) -> tuple[bool, int]:
    """Whether `reduction` of `(rows, 65536)` fp32 rows lowers for `chip` to one Mosaic GPU launch whose
    CTAs store across their pair (`across.total_across_pair`'s distributed shared memory), and the CTAs it
    launches (its grid's programs times its cluster's)."""
    from jax.extend import core as jcore

    shape = jax.ShapeDtypeStruct((rows, 65536), jnp.float32)
    with generation.assumed(chip):
        lowered = lowered_for(reduction, (shape,), chip)
        closed = jax.make_jaxpr(reduction)(shape)
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]
    kernels = [eqn for eqn in programs.equations(closed.jaxpr) if eqn.primitive in programs.NATIVE_KERNELS]
    stored = {eqn.primitive.name for kernel in kernels for body in jcore.jaxprs_in_params(kernel.params)
              for eqn in programs.equations(body)}
    # The CTAs the launch issues: its `gpu.launch`'s grid as CUDA takes it, a pair's two CTAs each.
    (call,) = kernel_calls(lowered, unrun=True)
    return "async_store_smem" in stored, math.prod(mosaic_grid(call.ir))


@pytest.mark.parametrize("chip", ["sm90", "sm100"])
def test_a_row_wider_than_a_ctas_shared_memory_reduces_over_a_pair(chip):
    """A forward reduction of rows too wide to stage in one CTA's shared memory runs on CTA pairs, each
    staging its half of a row and the halves' sums totaled across the pair through distributed shared
    memory (`across.total_across_pair`): it lowers for an H100 and a B200 and stores across its pair (row
    16566 C1: QuACK's cluster reduction of a wide row, read from device memory once; interpreted, it runs
    on one CTA, as the 65536-wide reduction checks); of more rows than a wave's pairs, its pairs one wave of
    the device's CTAs (a CTA a multiprocessor at that width, two a pair)."""
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import emission

    paired, ctas = _stores_across_a_pair(_totaled, chip)
    assert paired and ctas == 2 * 4, ctas
    with generation.assumed(chip):
        multiprocessors = generation.gpu_target().multiprocessors
    paired, ctas = _stores_across_a_pair(_totaled, chip, rows=4 * multiprocessors)
    assert paired and ctas <= multiprocessors, (ctas, multiprocessors)

    # Emission counts both CTAs' halves of every row a pair walks, its rows many trips a pair: the pair's
    # arithmetic an element, a step's times the steps over the row's elements, that of the same rows half as
    # wide, which one CTA walks, within the pair's exchange of its halves' sums (about a hundredth); never
    # half of it, the once a pair's step counted alone gives (row 17654), nor twice it.
    def counted(width: int) -> float:
        with generation.assumed(chip):
            rows = 8 * generation.gpu_target().multiprocessors
            traced = launches.priced_trace(_totaled, jax.ShapeDtypeStruct((rows, width), jnp.float32))
            (_, launched), = emission.launched_kernels(traced.jaxpr) or ()
        return (launched.work.operations + launched.work.flops) / (rows * width)

    paired_element, alone_element = counted(65536), counted(32768)
    assert alone_element <= paired_element <= 1.1 * alone_element, (paired_element, alone_element)


@pytest.mark.parametrize("chip", ["sm90", "sm100"])
def test_a_wide_row_whose_map_sums_its_rows_reduces_on_one_cta(chip):
    """A wide row's forward reduction whose map sums its mapped rows again (`reduce_rows`' `along`) runs
    on one CTA, never a pair: each of a pair's CTAs maps its half of a row, so each would sum its half alone
    and write it as the whole row's."""
    assert not _stores_across_a_pair(_totaled_and_summed, chip)[0]


def a_row_reduced_over_a_pair_maps_both_halves_by_the_whole_rows_total():
    """On a GPU of CTA pairs (a GPU flow's cell, `test_gpu_gemm`), rows too wide for one CTA's shared memory
    reduced over a pair map each CTA's half by the whole row's total and save that total: halves of
    distinct sums, each half's map and the statistic checked against the whole row (interpreted, the
    reduction runs on one CTA, so only a native run reaches the pair's exchange through distributed shared
    memory)."""
    x = np.random.default_rng(23).integers(-3, 4, (4, 65536)).astype(np.float32)
    # Each row's right half offset by its own count: its halves' sums differ, row by row.
    x[:, 32768:] += np.arange(1, 5, dtype=np.float32)[:, None]
    whole = x.sum(1)
    y, stats = jax.jit(_totaled)(jnp.asarray(x))
    np.testing.assert_array_equal(np.asarray(y), x + whole[:, None])
    np.testing.assert_array_equal(np.asarray(stats), whole)


@pytest.mark.parametrize("width", [2560, 5120, 6656])
def test_a_row_no_power_of_two_tile_divides_reduces_on_the_warpgroup(width):
    """Whole warpgroup rows keep their reduction in registers even with an odd number of vectors."""
    with generation.assumed("sm90"):
        lowered = lowered_for(_totaled, (jax.ShapeDtypeStruct((8, width), jnp.bfloat16),), "sm90")
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]
    binary, = assembled.binaries(lowered.compile())
    assert not binary.spills and (binary.shared or 0) < width * jnp.dtype(jnp.bfloat16).itemsize


@pytest.mark.parametrize(("chip", "width", "gated"), [
    ("sm80", 64, False), ("sm90", 128, True), ("sm100", 256, False), ("sm103", 128, True),
    ("sm103", 6656, False)])
def test_norms_share_rows_within_warps_or_stage_their_partials(chip, width, gated):
    """The normalized rows, their input gradients and their accumulated scale gradient all
    use the same row boundaries, including several different rows sharing one warpgroup."""
    from reference_error import assert_fp32_reduction_bound

    from dew.nn.kernels import norm_swiglu
    from dew.nn.norms import gated_rms_normalized, rms_normalized

    def step(x, scale, gate, dy):
        def norm(a, w, g):
            if gated:
                return gated_rms_normalized(a, g, w, 1e-6, a.dtype, "silu", implementation="pallas")
            return rms_normalized(a, w, 1e-6, a.dtype, scale_offset=False, scale_after_cast=False,
                                  fp32_statistics=True, implementation="pallas")

        y, pull = jax.vjp(norm, x, scale, gate)
        return y, *pull(dy)

    rng = np.random.default_rng(width)
    count = 33 if gated else 32
    x, gate, dy = (jnp.asarray(rng.choice([-1, 1], (count, width)), jnp.bfloat16) for _ in range(3))
    # Vary each row's statistic and each column's scale independently.
    x = x * jnp.asarray(rng.choice([1, 2, 4], (count, 1)), x.dtype)
    args = (x, jnp.asarray(rng.choice([-1, 1], width), jnp.float32), gate, dy)
    with generation.assumed(chip, interpreted=True):
        got = step(*args)
        # Same arithmetic on the masked engine: each program owns one row.
        with tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 8),
                            norm_swiglu.RmsBackward: norm_swiglu.ReverseConfig(1, x.shape[0], 8)}):
            want = step(*args)
    for index, (actual, ref) in enumerate(zip(got, want, strict=True)):
        if index == 2:
            # dscale sums one product per row. Normalized inputs, SiLU and dy are
            # each bounded by one for these rows. Packed lanes change the sum order.
            assert_fp32_reduction_bound(actual, ref, x.shape[0], x.shape[0])
        else:
            np.testing.assert_array_equal(actual, ref)
    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(step, tuning.shapes(args), chip)

        with tuning.seen() as calls:
            lowered = lower()
        if gated:
            blocks = [each.config.rows for each in calls if isinstance(
                each.config, (norm_swiglu.RowsConfig, norm_swiglu.ReverseConfig))]
            assert blocks and all(height > 1 for height in blocks)
        assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"] * 2
        binaries = assembled.binaries(compiling.compiled(lowered, relower=lower))
        assert len(binaries) == 2 and all(not b.spills for b in binaries) and not refusals.misses()


def test_routes_sum_in_fp32_and_store_the_token_dtype_directly():
    from dew.nn.kernels import routed

    def pull(values, slots):
        return routed.routes_summed(values, slots, jnp.bfloat16)

    table = jnp.array([[2, 1], [0, 2]], jnp.int32)
    values = jnp.broadcast_to(jnp.array([2., -255.5, 256.], jnp.float32)[:, None], (3, 128))
    with generation.assumed("sm103", interpreted=True), generation.chosen(routed_sum="pallas"):
        got = pull(values, table)
    expected = jnp.broadcast_to(jnp.array([0.5, 258.], jnp.bfloat16)[:, None], got.shape)
    np.testing.assert_array_equal(got, expected, strict=True)

    # A nearly full first wave on the B200, then many waves on the B300.
    for chip, tokens in (("sm100", 144), ("sm103", 8192)):
        specs = (jax.ShapeDtypeStruct((tokens * 8, 2048), jnp.float32),
                 jax.ShapeDtypeStruct((tokens, 8), jnp.int32))
        with generation.routes() as choices:
            executable = lowered_for(pull, specs, chip).compile()
        assert [r.kernel for r in choices if r.choice == generation.Choice.ROUTED_SUM] == ["pallas"]
        assert executable.memory_analysis().temp_size_in_bytes == 0

    # A top-two gather fits one 52-element vector per thread. No second
    # program may reread the routing table for the other half of a token.
    specs = (jax.ShapeDtypeStruct((16384, 6656), jnp.float32),
             jax.ShapeDtypeStruct((8192, 2), jnp.int32))
    with generation.chosen(routed_sum="pallas"):
        lowered = lowered_for(pull, specs, "sm103")
    call, = kernel_calls(lowered)
    assert math.prod(mosaic_grid(call.ir)) == 8192
    binary, = assembled.binaries(lowered.compile(), spills=True)
    assert not binary.spills and not binary.frame


def test_a_norms_reverse_finds_the_programs_its_rows_walk_on_the_warpgroup():
    """`rows.whole_programs` states the programs at which the warpgroup's walk takes a reverse's rows, as
    `reduce_rows` takes them: the count asked, whatever it divides (4096 rows at 342 programs), at most a
    residue's rows (a decode's 3 rows at 342: three), none where the rows split unevenly over the weight's
    residues, no warpgroup tile divides the width or no Mosaic GPU lowers (row 16566 C1: a norm choosing its
    warps by the engine's own statement of which walk runs)."""
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        found = (rows.whole_programs(target, 4096, 8320, 1, 342, mosaic=True),
                 rows.whole_programs(target, 3, 8320, 1, 342, mosaic=True),
                 rows.whole_programs(target, 4096, 8320, 3, 342, mosaic=True),
                 rows.whole_programs(target, 4096, 151, 1, 342, mosaic=True),
                 rows.whole_programs(target, 4096, 8192, 1, 342, mosaic=False))
    assert found == (342, 3, None, None, None)


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_an_ungated_norms_wide_rows_take_the_masked_launch_at_their_own_warps(stream):
    """An ungated norm's training step over bf16 rows on an sm90, one wide row a program, a plain norm's and a
    stream's seam's (its branch joined, both its outputs read): forward and reverse on Triton's masked launch
    at the fewest warps whose threads hold at most `norm_swiglu.ROW_SHARE` of the row each, two at 2560 wide
    and eight at 4096, where four took the row engine's warpgroup walk, which ran slower on an H100 at both;
    256-wide heads, several rows a program, reduced within each of the four warps."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.norms import RMSNorm, Squared, rms_normalized

    def step(x, branch, scale, cotangent):
        def forward(x, branch, scale):
            if stream:
                # Adding a branch invalidates a projection's saved statistic.
                # The seam must still read both rows and pull both gradients.
                saved = jax.lax.stop_gradient(jnp.square(x.astype(jnp.float32)).sum(-1, keepdims=True))
                layer = RMSNorm(epsilon=1e-6, dtype=jnp.bfloat16, implementation="pallas")
                return layer.apply({"params": {"scale": scale}}, Squared(x, saved), branch, method=layer.seam)
            return (rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                                   fp32_statistics=True, implementation="pallas"),)

        outs, pull = jax.vjp(forward, x, branch, scale)
        return outs, *pull((cotangent,) * len(outs))

    found, reverses = {}, {}
    for width in (2560, 4096, 256):
        rows = jax.ShapeDtypeStruct((12288, width), jnp.bfloat16)
        with generation.assumed("sm90"), tuning.seen() as seen:
            scale = jax.ShapeDtypeStruct((width,), jnp.float32)
            lowered = lowered_for(step, (rows, rows, scale, rows), "sm90")
            count = generation.gpu_target().multiprocessors
        configs = [each.config for each in seen]
        found[width] = ({config.warps for config in configs if isinstance(config, norm_swiglu.RowsConfig)},
                        {config.warps for config in configs if isinstance(config, norm_swiglu.ReverseConfig)},
                        [call.kind for call in kernel_calls(lowered, unrun=True)])
        reverses[width] = {config.programs for config in configs
                           if isinstance(config, norm_swiglu.ReverseConfig)}
    assert found == {2560: ({2}, {2}, ["triton"] * 2), 4096: ({8}, {8}, ["triton"] * 2),
                     256: ({4}, {4}, ["mosaic_gpu"] * 2)}, found
    if not stream:
        # A plain norm's one-row reverse: two programs a multiprocessor at 4096 wide, four at 2560.
        assert (reverses[4096], reverses[2560]) == ({2 * count}, {4 * count}), reverses


def test_an_ungated_norms_one_row_reverse_takes_the_programs_its_multiprocessors_hold():
    """An ungated norm's one-row reverse on the masked launch over 12288 bf16 rows on an sm90 (4096 and 2560
    wide, the wide rows' test's, `test_an_ungated_norms_wide_rows_take_the_masked_launch_at_their_own_warps`):
    two programs a multiprocessor at eight warps at 4032, a width the warpgroup walk refuses; a weight a row
    of each 4 (a hyper-connection's streams' norm), whose launch runs a residue's programs 4 times over, a
    quarter of them each; over 1024 rows, fewer than such a grid walks twelve each, twelve rows a program as
    before."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.norms import rms_normalized

    def step(x, scale, cotangent):
        def forward(x, scale):
            return rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                                  fp32_statistics=True, implementation="pallas")

        return jax.vjp(forward, x, scale)[1](cotangent)

    found, count = {}, 0
    for shape, weight in (((1024, 4096), (4096,)), ((12288, 4032), (4032,)), ((3072, 4, 4096), (4, 4096))):
        x = jax.ShapeDtypeStruct(shape, jnp.bfloat16)
        with generation.assumed("sm90"), tuning.seen() as seen:
            lowered_for(step, (x, jax.ShapeDtypeStruct(weight, jnp.float32), x), "sm90")
            count = generation.gpu_target().multiprocessors
        [config] = {each.config for each in seen if isinstance(each.config, norm_swiglu.ReverseConfig)}
        found[shape] = (config.programs, config.warps)
    expected = {(1024, 4096): (86, 8), (12288, 4032): (2 * count, 8), (3072, 4, 4096): (2 * count // 4, 8)}
    assert found == expected, found


@pytest.mark.parametrize(("width", "weighted", "chip"), [(256, True, "sm90"), (256, False, "sm100"),
                                                         (200, True, "sm90")])
def test_a_gathered_sum_adds_each_rows_routes_in_order_and_rounds_once(width, weighted, chip):
    """Each output row is its routes' rows summed in fp32 in route order, each scaled by its weight, rounded
    once to the rows' dtype, whatever repeats its table holds (an MoE combine's inverse permutation, and a
    row taken twice): a whole warpgroup tile, or a masked launch for a width no warpgroup tile divides."""
    generator = np.random.default_rng(width)
    tokens, routes = 16, 4
    source = generator.standard_normal((tokens * routes, width)).astype(jnp.bfloat16)
    table = generator.permutation(tokens * routes).astype(np.int32).reshape(tokens, routes)
    table[3] = table[2]
    weights = generator.random((tokens, routes)).astype(np.float32)
    total = source[table[:, 0]].astype(np.float32) * (weights[:, :1] if weighted else 1)
    for k in range(1, routes):
        total = total + source[table[:, k]].astype(np.float32) * (weights[:, k:k + 1] if weighted else 1)

    def call(*operands, interpret):
        return rows.gather_sum(*operands, name="combine", interpret=interpret)

    _check(call, (source, table, weights) if weighted else (source, table), total.astype(jnp.bfloat16), chip)


@pytest.mark.parametrize(("width", "chip"), [(256, "sm90"), (256, "sm100"), (200, "sm90")])
def test_a_gathered_sum_starts_from_its_tokens_initial_rows(width, chip):
    """With initial rows (a shared expert's output beside the routed ones), each output row is its initial
    row, then its routes' rows each scaled by its weight, summed in fp32 in that order and rounded once to
    the rows' dtype: on a whole warpgroup tile and on a masked launch for a width no warpgroup tile
    divides."""
    generator = np.random.default_rng(width + 1)
    tokens, routes = 16, 4
    source = generator.standard_normal((tokens * routes, width)).astype(jnp.bfloat16)
    table = generator.permutation(tokens * routes).astype(np.int32).reshape(tokens, routes)
    weights = generator.random((tokens, routes)).astype(np.float32)
    initial = generator.standard_normal((tokens, width)).astype(jnp.bfloat16)
    total = initial.astype(np.float32)
    for k in range(routes):
        total = total + source[table[:, k]].astype(np.float32) * weights[:, k:k + 1]

    def call(source, table, weights, initial, *, interpret):
        return rows.gather_sum(source, table, weights, initial=initial, name="combine", interpret=interpret)

    _check(call, (source, table, weights, initial), total.astype(jnp.bfloat16), chip)


def test_a_gathered_sum_over_more_tokens_than_a_grids_y_takes_launches_them_along_its_x():
    """A routed combine over 65,536 tokens (two 32,768-token sequences a GPU, as a validation step's), its
    tokens a program each: launched along its blocks' x, the axis CUDA takes past 65,535 blocks
    (`launches.CUDA_GRID`), and nothing past y's or z's. Laid as its body names its axes, tokens first, Mosaic
    GPU launched them along y, which CUDA refused (`CUDA_ERROR_INVALID_VALUE`)."""
    tokens, routes, width = 65_536, 4, 2048
    args = (jax.ShapeDtypeStruct((tokens * routes, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((tokens, routes), jnp.int32),
            jax.ShapeDtypeStruct((tokens, routes), jnp.float32))

    def combined(*operands):
        return rows.gather_sum(*operands, name="combine", interpret=False)

    with generation.assumed("sm100"), refusals.scope():
        lowered = lowered_for(combined, args, "sm100")
    calls = kernel_calls(lowered, unrun=True)
    rime_gather = [call for call in calls if call.kind == "rime" and call.name == "gather_row"]
    if rime_gather:
        assert any((tokens, routes) in call.operands for call in rime_gather), rime_gather
    else:
        grids = [mosaic_grid(call.ir) for call in calls if call.kind == "mosaic_gpu"]
        assert grids and all(x >= tokens and y <= launches.CUDA_GRID[1] and z <= launches.CUDA_GRID[2]
                             for x, y, z in grids), grids


def test_a_mosaic_grid_folded_past_z_is_ordered_within_cudas_grid():
    """A packed recurrence walk's grid (16,392 sequences, 8 heads, 64 blocks and 64 key blocks): Mosaic GPU
    folds all but its last two axes into z, 131,136 blocks as laid, past CUDA's 65,535, though no axis alone
    passes it. Ordered, each axis keeps its name and its extent, and the order's folded z, its y and its x
    fit CUDA's grid; refused as laid before."""
    grid, names = (16_392, 8, 64, 64), ("sequences", "heads", "blocks", "key_blocks")
    ordered, named = launches.launch_order(grid, names)
    assert dict(zip(named, ordered, strict=True)) == dict(zip(names, grid, strict=True))
    *folded, y, x = ordered
    assert (math.prod(folded) <= launches.CUDA_GRID[2] and y <= launches.CUDA_GRID[1]
            and x <= launches.CUDA_GRID[0]), ordered


def test_a_mosaic_grid_no_order_launches_within_cudas_grid_is_refused():
    """A Mosaic GPU grid of two axes past 65,535 blocks, which no order of its axes launches within CUDA's
    grid (one axis alone past y's and z's bound): refused as it is laid, never launched."""
    with pytest.raises(ValueError):
        launches.launch_order((70_000, 70_000), ("tokens", "experts"))


@pytest.mark.parametrize(("width", "chip"), [(256, "sm90"), (8192, "sm100"), (200, "sm90")])
def test_a_gathered_dot_takes_each_routes_row_against_its_tokens(width, chip):
    """Each route's output is the dot of the row its table names with its token's row, summed in fp32 and
    rounded once: a routed combine's weights' cotangent, on a whole warpgroup tile, a row of several tiles,
    and a masked launch for a width no warpgroup tile divides (small integers, so every order sums alike)."""
    generator = np.random.default_rng(width)
    tokens, routes = 16, 4
    source = generator.integers(-4, 5, (tokens * routes, width)).astype(jnp.bfloat16)
    table = generator.permutation(tokens * routes).astype(np.int32).reshape(tokens, routes)
    table[5] = table[4]
    against = generator.integers(-4, 5, (tokens, width)).astype(jnp.bfloat16)
    expected = np.einsum("tkd,td->tk", source[table].astype(np.float32), against.astype(np.float32))

    def call(*operands, interpret):
        return rows.gather_dot(*operands, dtype=jnp.float32, name="combine_weights", interpret=interpret)

    _check(call, (source, table, against), expected.astype(np.float32), chip)
