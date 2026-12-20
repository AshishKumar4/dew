"""A TPU core's kernel toolkit (`dew.nn.kernels.templates.mosaic_tpu`): its reads through HBM, its programs'
adds into one ref in turn, its plans within its scoped VMEM and the GEMM template's kernel bodies on its
bundle, interpreted on the host's CPU and lowered for a TPU v5e on any host."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import on_a_v5e, on_the_host
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import swizzling


def _read_through(x, rows, index, *, interpret):
    """`x * index[0] + rows[:, None]` on a TPU core, each operand left in HBM and read through its family
    (`tile_of`, `scalar_of`, `rows_of`), the result stored by a copy out of VMEM."""
    from jax.experimental.pallas import tpu as pltpu

    from dew.nn.kernels.templates import mosaic_tpu
    family = mosaic_tpu.MXU

    def body(x_hbm, rows_hbm, index_hbm, out_hbm):
        value = (family.tile_of(x_hbm) * family.scalar_of(index_hbm).astype(jnp.float32)
                 + family.rows_of(rows_hbm)[:, None])

        def write(held):
            held[...] = value
            pltpu.sync_copy(held, out_hbm)

        swizzling.run_scoped(write, pltpu.VMEM(x.shape, jnp.float32))

    launch = family.kernel(body, out_type=jax.ShapeDtypeStruct(x.shape, jnp.float32), grid=(1,),
                           grid_names=("programs",), consumers=1, interpret=interpret, name="reads")
    return launch(x, rows, index)


def test_a_tpu_core_reads_its_hbm_operands_through_its_family():
    """A TPU core's tile, row vector and scalar read from operands left in HBM (`VmemRings.tile_of`,
    `rows_of`, `scalar_of`, each through a copy): interpreted on any host, exactly `x * index[0] + rows`, on
    the host's CPU (`on_the_host`: its interpreter's callbacks make no program a tier's prepare stores);
    lowered for a TPU v5e."""
    x = np.arange(8 * 128, dtype=np.float32).reshape(8, 128)
    rows, index = np.arange(8, dtype=np.float32) * 1000, np.asarray([3], np.int32)
    with on_the_host():
        got = _read_through(x, rows, index, interpret=True)
    np.testing.assert_array_equal(np.asarray(got), x * 3 + rows[:, None])
    shapes = [jax.ShapeDtypeStruct(each.shape, each.dtype) for each in (x, rows, index)]
    with on_a_v5e():
        jax.jit(functools.partial(_read_through, interpret=False)).trace(*shapes).lower(
            lowering_platforms=("tpu",))


def _added_in_place(x, *, interpret):
    """Three programs of a TPU core each adding `x * (its index + 1)` into one in-place ref's rows
    (`VmemRings.added`, the ref a `jax.new_ref` the launch takes as an operand), beside an output each
    program writes its index into: the ref after the launch, and the output."""
    from jax.experimental.pallas import tpu as pltpu

    from dew.nn.kernels.templates import mosaic_tpu
    family = mosaic_tpu.MXU
    summed = jax.new_ref(jnp.zeros(x.shape, jnp.float32))

    def body(x_hbm, summed_hbm, out_hbm):
        index = family.program_index("programs")
        family.added(family.tile_of(x_hbm) * (index + 1).astype(jnp.float32), summed_hbm, interpret,
                     smem=None)

        def write(held):
            held[...] = jnp.full(held.shape, index, jnp.int32)
            pltpu.sync_copy(held, out_hbm.at[pl.ds(index, 1)])

        swizzling.run_scoped(write, pltpu.VMEM((1, 128), jnp.int32))

    launch = family.kernel(body, out_type=jax.ShapeDtypeStruct((3, 128), jnp.int32), grid=(3,),
                           grid_names=("programs",), consumers=1, interpret=interpret, name="added")
    out = launch(x, summed)
    return summed[...], out


def test_a_tpu_cores_programs_add_into_an_in_place_ref_in_turn():
    """Three programs of a TPU core adding into one ref the launch takes in place (a launch's dQ, its grouped
    dK and dV), each read-modify-write through VMEM in turn: interpreted on any host, the ref holds the three
    adds' sum exactly, and the launch's own output each program's row, on the host's CPU (`on_the_host`);
    lowered for a TPU v5e."""
    x = np.arange(8 * 128, dtype=np.float32).reshape(8, 128)
    with on_the_host():
        summed, out = jax.jit(functools.partial(_added_in_place, interpret=True))(x)
    np.testing.assert_array_equal(np.asarray(summed), x * 6)
    np.testing.assert_array_equal(np.asarray(out), np.repeat(np.arange(3, dtype=np.int32)[:, None], 128, 1))
    with on_a_v5e():
        jax.jit(functools.partial(_added_in_place, interpret=False)).trace(
            jax.ShapeDtypeStruct(x.shape, x.dtype)).lower(lowering_platforms=("tpu",))


def _gemm_on_a_tpu_core():
    """The GEMM template's kernel bodies on a TPU core's bundle (`mosaic_tpu.MXU`), each `(call, operands,
    expected)` at small integers, so each product is exact in fp32: a dense forward with a bias epilogue, its
    tiles whole and its last partial (256 rows over 384, stored through a window read back), the grouped
    forward (three groups, one empty, rows past the routed ones zero) with its matrices stored as they come
    and transposed, and the grouped kernel gradient."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling

    rows, depth, width = 384, 512, 256
    tiles = tiling.Tiles(128, 128, 128, 2, 1, family="mxu")
    rng = np.random.default_rng(4)
    x, w, dy = (rng.integers(-3, 4, shape).astype(jnp.bfloat16)
                for shape in ((rows, depth), (3, depth, width), (rows, width)))
    bias = rng.integers(-3, 4, (width,)).astype(np.float32)
    sizes = np.asarray([100, 0, 250], np.int32)
    xf, wf, dyf = (np.asarray(each, np.float32) for each in (x, w, dy))
    unrouted = np.zeros((rows - 350, width), np.float32)
    routed = np.concatenate([xf[:100] @ wf[0], xf[100:350] @ wf[2], unrouted])
    grouped = functools.partial(mosaic_gpu.gmm, tiles=tiles, out_dtype=jnp.float32, multiprocessors=2)
    return {
        "dense bias": (functools.partial(mosaic_gpu.gmm, tiles=tiles, transpose_rhs=False,
                                         out_dtype=jnp.float32, multiprocessors=1, dense=True,
                                         epilogue=lambda acc, b: acc + b[None, :], epilogue_operands=(bias,),
                                         epilogue_axes=(("columns",),)),
                       (x, w[:1], None), xf @ wf[0] + np.asarray(bias)[None, :]),
        "dense partial": (functools.partial(mosaic_gpu.gmm, tiles=dataclasses.replace(tiles, block_m=256),
                                            transpose_rhs=False, out_dtype=jnp.float32, multiprocessors=1,
                                            dense=True), (x, w[:1], None), xf @ wf[0]),
        "grouped": (functools.partial(grouped, transpose_rhs=False), (x, w, sizes), routed),
        "grouped transposed": (functools.partial(grouped, transpose_rhs=True),
                               (x, np.swapaxes(w, 1, 2), sizes), routed),
        "kernel gradient": (functools.partial(mosaic_tgmm.tgmm, tiles=tiles, out_dtype=jnp.float32,
                                              multiprocessors=2), (x, dy, sizes),
                            np.stack([xf[:100].T @ dyf[:100], np.zeros((depth, width), np.float32),
                                      xf[100:350].T @ dyf[100:350]])),
    }


@pytest.mark.parametrize("case", ["dense bias", "dense partial", "grouped", "grouped transposed",
                                  "kernel gradient"])
def test_the_gemms_kernel_bodies_run_on_a_tpu_core(case):
    """Interpreted on any host, each of the GEMM template's kernel bodies on a TPU core's bundle gives its
    product exactly, and it lowers for a TPU v5e, its devices abstract. Interpreted on the host's CPU
    (`on_the_host`), its operands NumPy's."""
    call, operands, expected = _gemm_on_a_tpu_core()[case]
    with on_the_host():
        np.testing.assert_array_equal(np.asarray(call(*operands, interpret=True)), expected)
    abstract = [None if each is None else jax.ShapeDtypeStruct(each.shape, each.dtype) for each in operands]
    with on_a_v5e():
        jax.jit(call).trace(*abstract).lower(lowering_platforms=("tpu",))


def test_tpu_prices_device_rereads_at_memory_rate():
    """A TPU has no L2 cache: `cost.rates` prices `Work.l2_bytes` rereads at `target.memory_rate`."""
    from dew._rime import facts as cost
    from dew.nn.kernels import targets

    for name in ("v5e", "v6e"):
        target = targets.TARGETS[name]
        assert target.memory_rate is not None
        reread = cost.units(cost.Work(l2_bytes=1 << 20), cost.rates(target, device=True))[0].device
        compulsory = cost.units(cost.Work(device_bytes=1 << 20), cost.rates(target, device=True))[0].device
        assert reread == compulsory > 0.0, (name, reread, compulsory)


def test_a_tpu_walk_counts_hbm_rereads_and_holds_accumulators():
    """`emission` counts guaranteed `tpu.dma_wait_p` HBM reads into `Work.l2_bytes` across `VmemRings.walk`
    both plain (`held=False`) and with scoped VMEM `held=` refs (`held=True`), keeping exact interpreted sums
    over empty/single/multi-step walks; `VmemRings.atomic_adds` is False."""
    from dew._rime import facts as cost
    from dew.nn.kernels import targets
    from dew.nn.kernels.templates import emission, mosaic_sm90, mosaic_tpu, swizzling

    family = mosaic_tpu.MXU
    steps, rows, cols, programs = 4, 128, 128, 8
    x = np.arange(steps * rows * cols, dtype=np.float32).reshape(steps * rows, cols).astype(jnp.bfloat16)

    def make_launch(*, held: bool, dynamic: bool, interpret: bool):
        def entry(x_hbm, limit_hbm, out_hbm):
            def body(out_smem, *, streams):
                prog = family.program_index("programs")
                views = {"x": (x_hbm, lambda step: (step, 0))}
                opened = family.opened(streams, views)
                hi = family.scalar_of(limit_hbm) if dynamic else steps

                def step(index, slots, carry, accs):
                    del index
                    tile = family.tile_of(slots["x"]).astype(jnp.float32)
                    return carry, (accs[0] + tile,)

                if held:
                    _, (acc,) = swizzling.run_scoped(
                        lambda home: family.walk(opened, ((step, 0, hi),), (), ((rows, cols),),
                                                 interpret, held=(home,)),
                        family.staged_memory((rows, cols), jnp.float32))
                else:
                    _, (acc,) = family.walk(opened, ((step, 0, hi),), (), ((rows, cols),), interpret)
                family.stored((acc,), (out_hbm.at[prog],), smem=out_smem)

            family.program_scoped(body, family.staged_memory((rows, cols), jnp.float32),
                                  streams=family.streams({"x": ((rows, cols), jnp.bfloat16)}, 2, 1))

        return family.kernel(
            entry, out_type=jax.ShapeDtypeStruct((programs, rows, cols), jnp.float32),
            grid=(programs,), grid_names=("programs",), consumers=1, interpret=interpret,
            cost=cost.Stated(programs * steps), name="tpu_walk_reads")

    x_s = jax.ShapeDtypeStruct(x.shape, x.dtype)
    lim_s = jax.ShapeDtypeStruct((1,), jnp.int32)
    v5e = targets.TARGETS["v5e"]
    assert v5e.memory_rate is not None
    for held in (False, True):
        for dynamic in (False, True):
            # When `dynamic`, every program also reads the 4-byte `limit_hbm` scalar via `scalar_of`.
            expected_rereads = (programs - 1) * (steps * rows * cols * 2 + (4 if dynamic else 0))
            with on_a_v5e():
                traced = jax.make_jaxpr(make_launch(held=held, dynamic=dynamic, interpret=False))(x_s, lim_s)
                ((_, launched),) = emission.launched_kernels(traced.jaxpr)
                assert launched.work.l2_bytes == float(expected_rereads), (held, dynamic, launched.work)
                sec = cost.launch_seconds(launched.work, programs, v5e)
                assert sec >= (programs * steps * rows * cols * 2) / v5e.memory_rate, (held, dynamic, sec)
        for count in (0, 1, steps):
            limit = np.asarray([count], np.int32)
            with on_the_host():
                got = jax.jit(make_launch(held=held, dynamic=True, interpret=True))(x, limit)
            expected = np.broadcast_to(
                np.asarray(x.reshape(steps, rows, cols)[:count], np.float32).sum(axis=0),
                (programs, rows, cols))
            np.testing.assert_array_equal(np.asarray(got), expected)

    assert not mosaic_tpu.MXU.atomic_adds and mosaic_sm90.WGMMA.atomic_adds


def test_a_tpu_cores_copies_cost_it_only_where_its_program_waits_on_them():
    """A TPU core's copies from its HBM run beside its compute (`cost.overlapped`): of two programs of one
    vector work, the one copying for half its compute's time costs a v5e, a v6e and an H100 no more than the
    one copying a twentieth; a program waiting on a copy with nothing beside it (`Chain.exposed`) costs a TPU
    core that wait the more; and a TPU core's vector and transcendental work add, one sequencer issuing
    both."""
    from dew._rime import facts as cost
    from dew.nn.kernels import targets

    def priced(target, **work) -> float:
        return cost.launch_seconds(cost.Work(operations=1 << 30, **work), 1, target)

    for name in ("v5e", "v6e", "sm90"):
        target = targets.TARGETS[name]
        at = cost.rates(target, device=True)
        computed = (1 << 30) / at.cuda
        lean, rich = (priced(target, device_bytes=int(share * computed * at.device)) for share in (0.05, 0.5))
        assert lean == rich, (name, lean, rich)
        if targets.tpu(target):
            waiting = [priced(target, chains=(cost.Chain(exposed=share * computed),))
                       for share in (0.25, 0.5)]
            assert priced(target) < waiting[0] < waiting[1], (name, waiting)
            assert priced(target) < priced(target, exponentials=int(0.5 * computed * at.special)), name


def test_a_tpu_walk_waits_its_first_blocks_and_its_stores_and_hides_each_block_a_step_ahead():
    """A TPU core's program waits out the copies nothing runs beside (`emission`'s count of a DMA's wait,
    `Chain.exposed`): an attention forward's walk on a v5e its query tile's, its first key and value blocks'
    and its output's, none of the blocks it copies a step ahead. So its walk over twice the keys waits as
    long, and one over twice the key block waits that block's added bytes the longer, at its core's HBM
    rate."""
    from dew._rime import facts as cost
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention as template, attention_mosaic
    from dew.nn.kernels.templates.attention_mosaic_derivation import forward_price_work

    def exposed(tokens: int, block_k: int) -> float:
        # The forward's launch as its derivation counts it at the tile (its emission's work).
        query = jax.ShapeDtypeStruct((1, tokens, 4, 128), jnp.bfloat16)
        spans = template.spans(tokens, tokens, 1)
        op, args = attention_mosaic._forward_call(query, query, query, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        family = op._named(target.generation, query.dtype, tokens)["mxu"]
        tiles = next(config for config in op.offered(ba, family, target)
                     if (config.block_q, config.block_k, config.columns) == (256, block_k, None))
        (entry,) = forward_price_work(*op._price_inputs(ba), tiles, target)
        return max(chain.exposed for chain in entry.emitted.work.chains)

    with generation.assumed("v5e"):
        target = generation.gpu_target()
        rate = cost.core_rates(target).device
        short, long, wider = exposed(2048, 512), exposed(4096, 512), exposed(2048, 1024)
    assert short == long > 0
    # The key and value blocks' added bytes, read back from their wait at the core's HBM rate.
    assert round((wider - short) * rate) == 2 * 512 * 128 * 2


def test_a_tpu_kernels_prologue_copy_and_its_conditional_store_both_wait_on_its_path():
    """A TPU kernel's copy started before a walk of one static trip (a scan, counted trip by trip, its slot by
    value) and waited in it, then a store a branch on its data makes at once: its program waits out both
    in turn (`emission`'s count, `Chain.exposed`), the branch's wait after the walk's, not beside it."""
    from jax import lax
    from jax.experimental.pallas import tpu as pltpu

    from dew._rime import facts as cost
    from dew.nn import programs
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import emission

    def kernel(source, out, slots, semaphores):
        pltpu.make_async_copy(source.at[0], slots.at[0], semaphores.at[0]).start()

        def walk(index, carry):
            pltpu.make_async_copy(source.at[0], slots.at[index % 2], semaphores.at[index % 2]).wait()
            return carry

        lax.fori_loop(0, 1, walk, 0)

        # A branch on the data it copied, which no count holds.
        @pl.when(slots[0, 0, 0] > 0)
        def _():
            pltpu.sync_copy(slots.at[0], out)

    tile = jax.ShapeDtypeStruct((2, 8, 128), jnp.float32)
    call = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(tile.shape[1:], tile.dtype), grid=(2,),
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                          out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          scratch_shapes=[pltpu.VMEM(tile.shape, tile.dtype), pltpu.SemaphoreType.DMA((2,))])
    with generation.assumed("v5e"):
        rate = cost.core_rates(generation.gpu_target()).device
        traced = jax.make_jaxpr(call)(tile)
        (launch,) = (equation for equation in programs.equations(traced.jaxpr)
                     if equation.primitive in programs.NATIVE_KERNELS)
        (role,) = emission.emitted_of(launch, cost.Stated(steps=1)).roles
    waited = max(chain.exposed for chain in role.fixed.chains)
    # The copy's bytes and the store's, read back from their waits at the core's HBM rate.
    assert round(waited * rate) == 2 * 8 * 128 * 4


def test_a_v5e_grouped_gemms_tiles_wait_their_own_copies_once_a_tile():
    """A v5e grouped bf16 product's persistent tiles (`VmemRings.persist`), each walking its group's rows in a
    loop of as many steps as they take: what a tile waits on outside its walk (its first blocks, its store)
    waits on its tile's path (`Role.tiled`), once a tile, never at each of its walk's steps (row 16684: a
    kernel gradient's tile waits at every step of its walk); its store, of a tile it walks or one past its
    program's range, one arm of one conditional, waited once (row 16685: two `when`s, two stores)."""
    from dew._rime import facts as cost
    from dew.nn import programs
    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.templates import emission

    def waited(rows: int, made: str) -> tuple[int, int]:
        # The bytes a tile's path and a walk's step wait on, at the core's HBM rate.
        x = jax.ShapeDtypeStruct((rows, 1024), jnp.bfloat16)
        w = jax.ShapeDtypeStruct((4, 1024, 1024), jnp.bfloat16)
        sizes = jax.ShapeDtypeStruct((4,), jnp.int32)

        def loss(x, w, sizes):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

        traced = jax.make_jaxpr(jax.grad(loss, argnums=1))(x, w, sizes)
        (launch,) = (equation for equation in programs.equations(traced.jaxpr)
                     if equation.primitive in programs.NATIVE_KERNELS
                     and emission._body(equation).debug_info.func_name.startswith(f"dew_{made}_"))
        (role,) = emission.emitted_of(launch, cost.Stated(steps=1)).roles
        walks = [chain.exposed for walk in role.walks for chain in walk.chains]
        return (round(max((chain.exposed for chain in role.tiled.chains), default=0.0) * rate),
                round(max(walks, default=0.0) * rate))

    with (generation.assumed("v5e"), generation.chosen(grouped_matmul="mosaic"),
          jax.default_matmul_precision("default")):
        rate = cost.core_rates(generation.gpu_target()).device
        gradient = [waited(rows, "tgmm") for rows in (2048, 8192)]
        product = waited(2048, "gmm")
    # A kernel gradient's tile waits as long over four times the rows, none of it at its steps.
    assert gradient[0] == gradient[1] and gradient[0][0] > 0 and gradient[0][1] == 0, gradient
    # A product's tile waits its one store of a 512 x 1024 bf16 output tile, once.
    assert product == (1 << 20, 0), product


def test_a_v5e_prices_an_attention_forwards_tiles_in_the_order_it_runs_them():
    """A v5e's attention forward (B1 S8192 32/8 heads d128) at tiles within its default VMEM, priced as it
    runs them: a deep query tile rereading its keys and values less first, ahead of the shallow one of the
    widest key block the longest of its units took, and that one ahead of a shallower one; its copies' waits
    at each program's start and end (`Chain.exposed`) part what the longest unit alone priced alike."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention as template, attention_mosaic

    tokens = 8192
    query = jax.ShapeDtypeStruct((1, tokens, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 8, 128), jnp.bfloat16)
    with generation.assumed("v5e"):
        target = generation.gpu_target()
        op, args = attention_mosaic._forward_call(query, key, key, template.spans(tokens, tokens, 1), None,
                                                  scale=None, natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.NONE, interpret=False)
        family = op._named(target.generation, query.dtype, tokens)["mxu"]
        offered = {(config.block_q, config.block_k): config for config in op.offered(ba, family, target)
                   if config.columns is None}
        tiles = ((512, 1024), (256, 2048), (128, 2048))
        prices = [op.price_config(ba, offered[tile], target) for tile in tiles]
    assert prices == sorted(prices), prices


def test_a_tpu_walks_pieces_are_the_price_its_greedy_and_exact_extractions_both_read():
    """An algebra walk's pieces on a TPU core (`algebra.cost.Walk.pieces`), whose longest the exact extraction
    and its oracle minimize, are its tile's units as `cost.walked` prices them: its vector and transcendental
    work one piece, which a softmax tile takes both of, so both extractions read the greedy one's price."""
    from dew._rime import facts as cost
    from dew.algebra import cost as algebra_cost
    from dew.nn.kernels import targets

    work = cost.Work(operations=1 << 24, exponentials=1 << 22)
    for name in ("v5e", "v6e", "sm90"):
        target = targets.TARGETS[name]
        assert max(algebra_cost.Walk(target).pieces(work)) == cost.walked(work, target), name
