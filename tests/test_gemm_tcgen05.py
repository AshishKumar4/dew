"""`mosaic_gpu.gmm`'s shared mainloop on tcgen05: `mosaic_sm100.RINGS`, the old Blackwell mainloop
folded in by template push piece 7, and its two-CTA pair `mosaic_sm100.PAIR`."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from reference_error import assert_as_exact
from test_gemm_template import biased, doubled, scaled_rows

from dew.nn.kernels import generation, grouped_launch
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling

TILES = (tiling.Tiles(128, 128, 64, 2, 1, family='tcgen05'),
         tiling.Tiles(128, 256, 64, 3, 2, family='tcgen05'))
"""A tile of each accumulator width, its accumulators within the 512 columns of tensor memory, its ring within
a B200's shared memory beside two outputs' staging (four stages asked past it, row 4449)."""


ONE_TURN = dataclasses.replace(TILES[1], turns=1)
"""The 256-column tile at one accumulator turn (`Tiles.turns`): its epilogue reads a tile out before the next
tile's products issue."""


def held_turns(tiles: tiling.Tiles) -> int:
    """The accumulator turns a launch at `tiles` holds: its own (`Tiles.turns`), else its bundle's."""
    from dew.nn.kernels.templates import bundles

    return tiles.turns or bundles.named(tiles.family, jnp.bfloat16, None).turns

PAIRED = tiling.Tiles(128, 128, 64, 4, 1, cluster=2, family='tcgen05.pair')
"""`mosaic_sm100.PAIR`'s tile, each CTA accumulating its 128 rows by the pair's 256 columns.
Mosaic GPU's interpreter models no collective tcgen05 product; B200 or nvgpu-lean's simulator only."""


TAIL_TILE = tiling.Tiles(128, 256, 64, 3, 2, family='tcgen05')
"""A tcgen05 tile of two of tensor memory's chunks (128 columns each) a tile, whose balanced tail its
programs fix up a chunk at a time (`Tcgen05Rings.moved_partials`)."""


def _tail_product(generation_name: str, rows: int, depth: int, width: int, programs: int | None = None,
                  tail=None):
    """A dense bf16 forward at `TAIL_TILE` on `generation_name` and its abstract operands, its last wave
    balanced as `tail` states or as `pricing.dense_tail` prices it over `programs` multiprocessors."""
    from dew.nn.kernels.templates.gemm import pricing

    with generation.assumed(generation_name):
        target = generation.gpu_target()
        programs = programs or target.multiprocessors
        if tail is None:
            quote = pricing.dense_tail(TAIL_TILE, jnp.bfloat16, (rows, depth, width), (2, 2), target,
                                       programs, stored=2, plain=True)
            assert quote is not None, (generation_name, rows, depth, width)
            tail = quote.tail

    def product(x, w, interpret=False):
        with generation.assumed(generation_name):
            return mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=TAIL_TILE, transpose_rhs=False,
                                  out_dtype=jnp.float32, multiprocessors=programs, interpret=interpret,
                                  dense=True, balanced=tail)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16))


def _claimed_product(rows: int, depth: int, width: int):
    """A dense bf16 forward at `TAIL_TILE` claimed (`Tiles.claimed`, a program a tile, each claimed as the
    launch runs by its issuing warpgroup, `mosaic_sm100.CLAIMING`) on a B200, and its abstract operands."""
    tiles = dataclasses.replace(TAIL_TILE, claimed=True)

    def product(x, w, interpret=False):
        with generation.assumed("sm100"):
            return mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=tiles, transpose_rhs=False,
                                  out_dtype=jnp.float32, interpret=interpret, dense=True,
                                  multiprocessors=generation.gpu_target().multiprocessors)

    return product, (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16))


def a_claimed_dense_product_stores_each_tile_its_programs_claim_on_a_b200():
    """On a B200 (a GPU flow's cell, `test_gpu_gemm`), a dense product whose programs claim its tiles as they
    run (`Tiles.claimed`: a program a tile, its issuing warpgroup claiming the next from the cluster launch
    control) loads, multiplies and stores each tile as the static walk does: 512 tiles of distinct sums over
    148 multiprocessors, each checked bitwise against the whole product (lowering the scheduler alone runs
    none of that path)."""
    rows, depth, width = 4096, 512, 4096
    product, _ = _claimed_product(rows, depth, width)
    x, w = (jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)
            for key, shape in ((0, (rows, depth)), (1, (1, depth, width))))
    got = jax.jit(product)(x, w)
    expected = np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(np.asarray(got, np.float32).reshape(expected.shape), expected)


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_dense_product_on_tcgen05_fixes_its_balanced_tail_up_in_tensor_memory(generation_name):
    """`Tcgen05Rings.moved_partials`: partials leave tensor memory a chunk at a time, the last arriver
    reading back chunk by chunk; a chunk merged at another's columns, or one left out, would differ."""
    from dew.nn.kernels.templates import tail

    balanced = tail.Tail(waves=1, iterations=8, partitions=3, steps=8)
    product, _ = _tail_product(generation_name, 256, 512, 512, programs=3, tail=balanced)
    x, w = (jax.random.randint(jax.random.key(key), shape, -1, 2).astype(jnp.bfloat16)
            for key, shape in ((0, (256, 512)), (1, (1, 512, 512))))
    got = jax.jit(functools.partial(product, interpret=grouped_launch.INTERPRETED))(x, w)
    expected = np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(np.asarray(got, np.float32).reshape(expected.shape), expected)


@INTERPRETS
@pytest.mark.parametrize(("generation_name", "tiles"), [
    ("sm90", tiling.Tiles(64, 64, 64, 2, 1, family="wgmma")),
    ("sm90", tiling.Tiles(128, 64, 64, 2, 1, family="wgmma")),
    ("sm100", tiling.Tiles(128, 64, 64, 2, 1, family="tcgen05")),
    ("sm100", tiling.Tiles(64, 64, 64, 2, 1, family="tcgen05.64"))],
    ids=["wgmma-64", "wgmma-128", "tcgen05-128", "tcgen05-64"])
def test_a_grouped_decodes_tiles_read_their_groups_live_rows_and_compute_every_group(generation_name, tiles):
    """Row 17329: a decode step's skinny groups (1, 0, 3, 16, 0, 5, 9 and 0 rows, two rows past them all)
    on a grouped launch whose tiles read their group's live rows alone (`mosaic_gpu.reads_live_rows`: the
    least rung of whole 8-row tiles holding them, `rings.live_rungs`), each slot's other rows whatever it
    last held, one CTA's 64-row tcgen05 tiles among them (`mosaic_sm100.RINGS_64`: half-lane tensor memory
    read out whole): each group's rows times its matrix as numpy's, the rows past every group zero.
    Integers, so every product and sum is exact."""
    sizes = (1, 0, 3, 16, 0, 5, 9, 0)
    rows = sum(sizes) + 2
    rng = np.random.default_rng(41)
    x = jnp.asarray(rng.integers(-3, 4, size=(rows, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-3, 4, size=(len(sizes), 128, 64)), jnp.bfloat16)
    product = functools.partial(mosaic_gpu.gmm, tiles=tiles, transpose_rhs=False, out_dtype=jnp.float32,
                                multiprocessors=2, interpret=grouped_launch.INTERPRETED)
    with generation.assumed(generation_name):
        got = jax.jit(product)(x, w, jnp.asarray(sizes, jnp.int32))
    expected = np.zeros((rows, 64))
    for group, (end, size) in enumerate(zip(np.cumsum(sizes), sizes, strict=True)):
        held = np.asarray(x, np.float64)[end - size:end]
        expected[end - size:end] = held @ np.asarray(w[group], np.float64)
    np.testing.assert_array_equal(np.asarray(got, np.float64), expected)


@INTERPRETS
def test_a_product_at_one_accumulator_turn_is_its_two_turn_tiles_product():
    """The shared mainloop at one tcgen05 CTA's 256-column tile at one accumulator turn (`ONE_TURN`: its
    epilogue reads a tile out before the next tile's products issue), interpreted as a B200's over grouped
    rows, plain and reading a bias and a row scale beside its accumulators (side tiles its epilogue copies
    and awaits): bitwise the same tile's at two turns."""
    inputs = _draw(0)
    with generation.assumed("sm100"):
        for case in ("plain", "bias", "row scale"):
            one, two = (jax.jit(_epilogued(case, tiles, interpret=True))(*inputs)
                        for tiles in (ONE_TURN, TILES[1]))
            for got, want in zip(one, two, strict=True):
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


SIDE_TILES = (("rows", "columns"),) * 2
"""Two side operands of a product's output's shape, a tile each beside its accumulator's."""


def _side_summed(acc, gate, up, *scaled):
    """A two-output epilogue over two side tiles (`_pulled_sides`' form): the products times one, plus the
    other, each rounded to bf16; the first times a row's value where `scaled` holds one."""
    times = up if not scaled else up * scaled[0][:, None]
    return (acc * times).astype(jnp.bfloat16), (acc + gate).astype(jnp.bfloat16)


@INTERPRETS
@pytest.mark.parametrize("partitions", [2, 3], ids=["tail tiles one program each", "tail tiles shared"])
def test_a_tailed_products_epilogue_takes_its_side_tiles_on_every_tile_its_programs_walk(partitions):
    """A dense product's epilogue of two side tiles and two outputs at a one-CTA 128 x 64 tile over four
    programs, its last wave's two tiles balanced (`tail.Tail`: 4 steps each in `partitions` ranges),
    interpreted as a B200's: its whole wave's tiles copy their side tiles under their products, as does a
    tail tile one program walks whole (two ranges, each on the tiles' edges); a tail tile several programs
    walk (three ranges) is loaded by the program that combines it, once the others' partials are in
    (`mosaic_gpu._SideAwaits`): both outputs exact (row 17645)."""
    from dew.nn.kernels.templates import tail

    rows, depth, width = 256, 256, 192
    rng = np.random.default_rng(17645)
    x = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2, 3, (1, depth, width)) / 4, jnp.bfloat16)
    gate, up = (jnp.asarray(rng.integers(-4, 5, (rows, width)) / 4, jnp.bfloat16) for _ in range(2))
    with generation.assumed("sm100"):
        got = mosaic_gpu.gmm(x, w, jnp.asarray([rows], jnp.int32), tiles=tiling.Tiles(128, 64, 64, 3, 1,
                             family="tcgen05"), transpose_rhs=False, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16,) * 2, multiprocessors=4, dense=True,
                             interpret=grouped_launch.INTERPRETED, epilogue=_side_summed,
                             epilogue_operands=(gate, up), epilogue_axes=SIDE_TILES,
                             balanced=tail.Tail(waves=1, iterations=8, partitions=partitions, steps=4))
    product = jnp.asarray(np.asarray(x, np.float32) @ np.asarray(w[0], np.float32))
    for found, expected in zip(got, _side_summed(product, gate, up), strict=True):
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.asarray(expected, np.float32))


@INTERPRETS
@pytest.mark.parametrize("partitions", [2, 3], ids=["tail tiles one program each", "tail tiles shared"])
def test_a_tailed_kernel_gradients_epilogue_takes_its_side_tiles_on_every_tile_its_programs_walk(partitions):
    """A dense kernel gradient (`mosaic_tgmm.tgmm`, 256 rows into 256 x 192) through a momentum's update, a
    side tile of its gradient's shape, at a one-CTA 128 x 64 tile over four programs, its last wave's two
    tiles balanced (`tail.Tail`: 4 steps each in `partitions` ranges), interpreted as a B200's: the launch
    takes the tail, its partials an output, where an epilogue's side tiles kept its tiles whole (row 17896);
    its whole wave's tiles and a tail tile one program walks copy their side tiles under their products, a
    tail tile several programs walk is loaded by the program combining it, as a product's are
    (`mosaic_gpu._SideAwaits`): the update exact."""
    from kernel_outputs import launched_outputs

    from dew.nn.kernels.templates import tail

    rows, depth, width = 256, 256, 192
    rng = np.random.default_rng(17896)
    x = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    dy = jnp.asarray(rng.integers(-2, 3, (rows, width)), jnp.bfloat16)
    momentum = jnp.asarray(rng.integers(-8, 9, (depth, width)), jnp.float32)

    def gradient(x, dy, momentum):
        with generation.assumed("sm100"):
            return mosaic_tgmm.tgmm(x, dy, np.asarray([rows], np.int32), tiles=tiling.Tiles(
                128, 64, 64, 3, 1, family="tcgen05"), out_dtype=jnp.float32, multiprocessors=4, dense=True,
                interpret=grouped_launch.INTERPRETED, epilogue=lambda sums, momentum: momentum * 0.5 + sums,
                epilogue_operands=(momentum,), epilogue_axes=SIDE_TILES[:1],
                balanced=tail.Tail(waves=1, iterations=8, partitions=partitions, steps=4))

    ((_, (partials, got)),) = launched_outputs(gradient, x, dy, momentum)
    assert partials.dtype == np.float32 and partials.ndim == 5, partials.shape
    want = np.asarray(momentum) * 0.5 + np.asarray(x, np.float32).T @ np.asarray(dy, np.float32)
    np.testing.assert_array_equal(np.asarray(got).reshape(depth, width), want)


def _side_tiled_launch(kernel: str, block_n: int = 64, *, side_slots: int = 1, scaled: bool = False):
    """A B200's launch of four one-CTA tiles at one accumulator turn over two programs, each program's
    second tile's side tiles restaged after its first's: `gmm`'s dense product (256 rows of 64 by two
    `block_n`-column tiles at 128 x `block_n`; at 128 columns, two of tcgen05's 64-column read-outs a tile,
    their side tiles in `side_slots` stagings) through `_side_summed`, `scaled` by a row's value (a side
    along no column), or `tgmm`'s dense kernel gradient (64 rows into 512 x 128 at 128 x 128) through a
    momentum's update, a side tile of its gradient's shape; and its operands."""
    if kernel == "gmm":
        def launched(x, w, gate, up, *rows):
            with generation.assumed("sm100"):
                return mosaic_gpu.gmm(x, w, jnp.asarray([256], jnp.int32), tiles=tiling.Tiles(
                    128, block_n, 64, 2, 1, family="tcgen05", turns=1, side_slots=side_slots),
                    transpose_rhs=False, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                    multiprocessors=2, dense=True, balanced=False, epilogue=_side_summed,
                    epilogue_operands=(gate, up, *rows), epilogue_axes=SIDE_TILES + (("rows",),) * len(rows))

        return launched, (jnp.zeros((256, 64), jnp.bfloat16), jnp.zeros((1, 64, 2 * block_n), jnp.bfloat16),
                          *(jnp.zeros((256, 2 * block_n), jnp.bfloat16),) * 2,
                          *((jnp.zeros((256,), jnp.bfloat16),) if scaled else ()))

    def gradient(x, dy, momentum):
        with generation.assumed("sm100"):
            return mosaic_tgmm.tgmm(x, dy, np.asarray([64], np.int32), tiles=tiling.Tiles(
                128, 128, 64, 2, 1, family="tcgen05", turns=1), out_dtype=jnp.float32, multiprocessors=2,
                dense=True, balanced=False, epilogue=lambda sums, momentum: momentum * 0.5 + sums,
                epilogue_operands=(momentum,), epilogue_axes=SIDE_TILES[:1])

    return gradient, (jnp.zeros((64, 512), jnp.bfloat16), jnp.zeros((64, 128), jnp.bfloat16),
                      jnp.zeros((512, 128), jnp.float32))


def _launch_tables(function, operands: tuple) -> dict[int, np.ndarray]:
    """The integer operands of `function`'s first launch (its group tables), by place, as its program
    computes them from `operands` before the launch: what the protocol checker reads of its global memory
    (`ring_protocol.programs`' `known`)."""
    import ring_protocol
    from jax.extend import core as jcore

    from dew.nn.programs import called

    def launched(jaxpr: jcore.Jaxpr, consts, values: list) -> list:
        held = dict(zip((*jaxpr.constvars, *jaxpr.invars), (*consts, *values), strict=True))
        for equation in jaxpr.eqns:
            read = [atom.val if isinstance(atom, jcore.Literal) else held[atom] for atom in equation.invars]
            if equation.primitive.name == "mpmd_map":
                return read
            inner = called(equation)
            if inner is not None and next(ring_protocol._bodies(inner), None) is not None:
                return launched(inner, inner.consts, read)
            out = equation.primitive.bind(*read, **equation.params)
            held.update(zip(equation.outvars, out if equation.primitive.multiple_results else [out],
                            strict=True))
        raise ValueError("the program launches no kernel")

    closed = jax.make_jaxpr(function)(*operands)
    return {place: value for place, value in enumerate(map(np.asarray, launched(
        closed.jaxpr, closed.consts, list(operands)))) if value.dtype.kind in "iu"}


@pytest.mark.parametrize("kernel", ["gmm", "tgmm"])
def test_a_tcgen05_epilogue_copies_its_whole_side_tiles_before_it_awaits_the_products_in_every_interleaving(
        kernel):
    """tcgen05's epilogue issues each tile's whole side tiles' copies before it awaits the tile's products
    (`mosaic_gpu._SideAwaits`, `persistent.PersistentWalk.finishing`), a product's (`gmm`) and a kernel
    gradient's (`tgmm`) alike, as their programs' synchronization traces it (`ring_protocol.programs`):
    the epilogue's first copy before its first wait on any barrier but its copies', where the products'
    commit is; and every interleaving of its roles holds (`explore`): no copy refills a side tile's
    staging its last tile's finish still reads, none left unawaited (row 17645)."""
    from ring_protocol import explore

    epilogue, threads, arrivals = _epilogue_program(*_side_tiled_launch(kernel))
    loads = [at for at, event in enumerate(epilogue) if event.kind == "load"]
    copies = {epilogue[at].argument for at in loads}
    awaited = [at for at, event in enumerate(epilogue) if event.kind == "wait" and event.at not in copies]
    assert loads and awaited and loads[0] < awaited[0], [(event.kind, event.at) for event in epilogue[:12]]
    assert explore(threads, arrivals) > 0


def _epilogue_program(launched, operands: tuple) -> tuple:
    """`launched`'s first launch's synchronization on two programs (`ring_protocol.programs`, its group
    tables read as its program computes them, `_launch_tables`): the epilogue's events (the warpgroup's that
    loads and stores), every warpgroup's, and their arrivals."""
    from generation_support import on_the_host
    from ring_protocol import programs

    with on_the_host():
        tables = _launch_tables(launched, operands)
        threads, arrivals = programs(launched, *operands, threads=2, known=lambda place, _: tables.get(place))
    (epilogue,) = [program for program in threads
                   if any(event.kind == "load" for event in program)
                   and any(event.kind == "store" for event in program)]
    return epilogue, threads, arrivals


def test_a_tcgen05_epilogue_staging_its_side_tiles_in_chunks_copies_each_next_chunk_as_it_reads_one():
    """tcgen05's epilogue reading each 128 x 128 tile of a product out 64 columns at a time (its read-out),
    its side tiles along its columns staged a chunk at a time in two slots (`Tiles.side_slots`) and a row's
    value once a tile (`allocations.side_plan`): its next chunk's copies issued before it awaits a chunk's
    (`mosaic_gpu._finished`), two chunks' copies of each side along its columns in flight as it awaits the
    first, beside the row's value's one, their latency under the last chunk's epilogue and stores, each
    staging refilled as often as the others, a tile at a time, as its program's synchronization traces it
    (`ring_protocol.programs`); and every interleaving of its roles holds (`explore`): no copy refills a
    slot a chunk still reads, none left unawaited. Each chunk's copied and awaited as it was read out, a
    B300's adapted shift's one-CTA tile ran at 0.60x XLA's (row 17914); its shares, a row's value each,
    were restaged in both slots, a chunk at a time (its review)."""
    from collections import Counter

    from ring_protocol import explore

    epilogue, threads, arrivals = _epilogue_program(*_side_tiled_launch("gmm", block_n=128, side_slots=2,
                                                                        scaled=True))
    loads = [at for at, event in enumerate(epilogue) if event.kind == "load"]
    copied = Counter(epilogue[at].argument for at in loads)
    first = next(at for at, event in enumerate(epilogue) if event.kind == "wait" and event.at in copied)
    in_flight = {epilogue[at].argument for at in loads if at < first}
    assert len(in_flight) == 2 * len(SIDE_TILES) + 1, [(event.kind, event.at) for event in epilogue[:16]]
    assert len(set(copied.values())) == 1, copied
    assert explore(threads, arrivals) > 0


def test_a_b300s_ragged_tile_prices_the_side_columns_its_last_piece_copies():
    """A B300 tcgen05 tile 160 columns wide, read out 64 at a time, its epilogue's side of a tile's rows by
    its columns staged a read-out chunk at a time beside a row's value staged once (`allocations.side_plan`):
    the bytes its finish's copies move are its own columns', 64, 64 and its ragged last piece's 32
    (`SidePlan.spans`, as its launch copies them), its first piece's the row's and its first chunk's, where
    three whole 64-column pieces were priced, a fifth more; and its finish waits on each piece's copy at
    its own bytes (row 18002)."""
    from dew.nn.kernels.templates.gemm import pricing

    tile = tiling.Tiles(128, 160, 64, 3, 1, family="tcgen05", side_slots=2)
    bf16, f32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
    with generation.assumed("sm103"):
        target = generation.gpu_target()
        family = pricing.family_of(tile, bf16, target)
        awaits = pricing.side_awaits(family, (128, 160), 64, ((("rows", "columns"), bf16), (("rows",), f32)),
                                     target, turns=2, slots=2)
    assert awaits.pieces == ((128 * 64 * 2 + 128 * 4, 64, 1), (128 * 64 * 2, 64, 1),
                             (128 * 32 * 2, 32, 1)), awaits
    assert awaits.moved == 128 * 160 * 2 + 128 * 4, awaits
    # Its finish's quote (`SplitWalk.finished`, a byte a step): each next piece's copy waits at its own bytes
    # past the epilogue of the 64-column piece before it, which hides the short last copy wholly and a full
    # one's in part, where each piece's epilogue was priced a third of the tile's.
    chunk = 128 * 48 * 2
    walk = pricing.SplitWalk(1, 1, 1, 1, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, finishing=chunk * 160 / 64,
                             awaited_pieces=awaits.pieces, awaited_bytes=awaits.moved, stores=1)
    first, full, _ = awaits.pieces
    assert walk.finished() == chunk * 160 / 64 + first.moved + full.moved - chunk, walk


EPILOGUES = {
    "plain": ((), None, (jnp.bfloat16,)),
    "transposed": ((), None, (jnp.bfloat16,)),
    "bias": ((("bias", ("columns",)),), biased, (jnp.bfloat16,)),
    "row scale": ((("scale", ("rows",)),), scaled_rows, (jnp.float32,)),
    "two outputs": ((), doubled, (jnp.bfloat16, jnp.float32)),
}
"""Each case's epilogue side operands (drawn by name, with their launch axes), epilogue and
output dtypes; the cases the fold's old Blackwell mainloop's tests held."""


SIZES = (0, 70, 1, 129, 100, 0)


ROWS, DEPTH, WIDTH = 307, 128, 512


DRAWN = ("x", "w", "bias", "scale")


SEEDS = 8
"""Each site's declared draws (`reference_error.seeds_for` of the plain program on them)."""


def _draw(seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, DEPTH)), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(len(SIZES), DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.bfloat16),
            jnp.asarray(rng.normal(size=(WIDTH,)), jnp.float32),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(ROWS,)), jnp.float32))


def _epilogued(case: str, tiles: tiling.Tiles, *, interpret: bool):
    """The shared mainloop at `tiles` running `case`'s epilogue (`EPILOGUES`), over every multiprocessor of
    the GPU (one, interpreted)."""
    sides, epilogue, dtypes = EPILOGUES[case]
    programs = tiles.cluster if interpret else generation.gpu_target().multiprocessors

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        w = jnp.swapaxes(drawn["w"], 1, 2) if case == "transposed" else drawn["w"]
        outs = mosaic_gpu.gmm(drawn["x"], w, jnp.asarray(SIZES, jnp.int32), tiles=tiles,
                              transpose_rhs=case == "transposed", out_dtype=dtypes[0],
                              multiprocessors=programs,
                              interpret=grouped_launch.INTERPRETED if interpret else False, epilogue=epilogue,
                              epilogue_operands=tuple(drawn[name] for name, _ in sides),
                              epilogue_axes=tuple(axes for _, axes in sides),
                              out_dtypes=dtypes if len(dtypes) > 1 else None)
        return outs if isinstance(outs, tuple) else (outs,)
    return run


def _plain(case: str, *, truth: bool = False):
    """The program the mainloop stands for: each group's rows times its matrix summed wide, the rows past the
    routed ones zero, the epilogue, each output rounded once (in float64 as truth)."""
    sides, epilogue, dtypes = EPILOGUES[case]

    def run(*inputs):
        drawn = dict(zip(DRAWN, inputs, strict=True))
        wide = jnp.promote_types(drawn["x"].dtype, jnp.float32)
        acc = jax.lax.ragged_dot(drawn["x"], drawn["w"].astype(drawn["x"].dtype), jnp.asarray(SIZES),
                                 preferred_element_type=wide)
        acc = jnp.where((jnp.arange(ROWS) < sum(SIZES))[:, None], acc, 0)
        if epilogue is not None:
            acc = epilogue(acc, *(drawn[name] for name, _ in sides))
        outs = acc if isinstance(acc, tuple) else (acc,)
        return tuple(out.astype(jnp.float64 if truth else dtype)
                     for out, dtype in zip(outs, dtypes, strict=True))
    return run


def tcgen05s_epilogues_hold_check_1_on_blackwell(case, tiles):
    """On a B200 or B300 over every multiprocessor, `tiles` a CTA's or a pair's (`PAIRED`), where the
    interpreter's synchronization is the hardware's (tests/test_gpu_gemm.py's cells)."""
    assert_as_exact(jax.jit(_epilogued(case, tiles, interpret=False)), jax.jit(_plain(case)), _draw,
                    f"{case} at {tiles} on Blackwell", seeds=SEEDS, truth_fn=_plain(case, truth=True))


def _pair_gradient(out_dtype, *, k_major: bool = False, rows: int = 4096, depth: int = 1024,
                   width: int = 1024):
    """`mosaic_tgmm.tgmm`'s dense x^T dy on `PAIRED`, as cuBLASLt runs a B200's (cta_group::2): each CTA
    128 of 256 depth rows, operands' blocks split via `rings.Paired`; `k_major`, as blockwise FP8's lie."""
    def product(lhs, rhs):
        return mosaic_tgmm.tgmm(lhs, rhs, jnp.asarray([rows], jnp.int32), tiles=PAIRED, out_dtype=out_dtype,
                               multiprocessors=generation.gpu_target("sm100").multiprocessors, dense=True,
                               k_major=k_major)[0]

    shapes = tuple(jax.ShapeDtypeStruct((extent, rows) if k_major else (rows, extent), jnp.bfloat16)
                   for extent in (depth, width))
    return product, shapes


def pairs_dense_kernel_gradient_holds_check_1_on_blackwell(out_dtype, k_major):
    """`_pair_gradient` over a 4096-row step against XLA's x^T dy (tests/test_gpu_gemm.py's cell)."""
    product, shapes = _pair_gradient(out_dtype, k_major=k_major)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return tuple(rng.normal(size=shape.shape).astype(shape.dtype) for shape in shapes)
    def plain(lhs, rhs, wide=jnp.float32):
        lhs, rhs = (lhs.T, rhs.T) if k_major else (lhs, rhs)
        return jnp.dot(lhs.T.astype(wide), rhs.astype(wide),
                       precision=jax.lax.Precision.HIGHEST).astype(wide if wide == jnp.float64 else out_dtype)

    assert_as_exact(jax.jit(product), jax.jit(plain), draw, f"a pair's dense kernel gradient into "
                    f"{jnp.dtype(out_dtype).name} on Blackwell", seeds=SEEDS,
                    truth_fn=functools.partial(plain, wide=jnp.float64))


