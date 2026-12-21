"""CPU first filters for the kernels: each of the fla port's declared configs, and the delta rule's and
the short conv's kernels at their training shapes, compiles for its GPU within the block's shared
memory, and the port's dots refuse mixed dtypes. None runs a kernel, so the GPU tier, whose kernel tests
are the verdict, runs none of them: the file carries no `kernel` mark."""

import contextlib
import dataclasses
import functools
import itertools
import json
import logging
import os
import threading
from pathlib import Path

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import kda_training_cases
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, generations, lowers
from kernel_compile import TPU_TOPOLOGIES, Uncounted, compile_kernels, failures, gate_generations, lowered_for
from process_support import fresh

from dew import _facts
from dew.nn.kernels import (
    chunked_launch,
    fla_gdn,
    fla_kda,
    gemm,
    generation,
    grouped_matmul,
    grouped_quantized,
    targets,
    tuning,
)
from dew.nn.kernels.templates import assembled, bundles, compiling, refusals, report, resources, swizzling
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, pricing, tiling
from dew.nn.kernels.templates.gemm.hooks import Hooks


@pytest.mark.parametrize("module", [fla_gdn, fla_kda])
def test_a_trace_finds_each_of_the_rules_launches(module):
    """The rule's forward and backward, traced (`tuning.seen`): each of its kernels is a launch; the
    gated delta rule's eight and the recurrence template's decay prefix, and Kimi delta attention's
    seven with the prefix and the memory kernels it shares."""
    shared = {chunked_launch.ChunkLocalCumsum, *((fla_gdn.ChunkFwdH, fla_gdn.ChunkBwdDhu) if module is fla_kda
                                             else ())}
    assert {type(ba.op) for ba in support.rule_launches(module)} == shared | {
        type(op) for op in vars(module).values() if isinstance(op, chunked_launch._Launch)}


def test_a_launch_clips_its_blocks_to_the_operands():
    """Blocks wider than a call's keys or values shrink to them: on an A100, whose picks block 64 values
    or more, the heuristic fits a call's 64-wide keys and 32-wide values."""
    q = jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 64, 1, 32), jnp.bfloat16)
    h = jax.ShapeDtypeStruct((1, 1, 64, 32), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 64, 1), jnp.float32)
    spans = chunked_launch.sequences(1, 64)
    ba = fla_gdn._CHUNK_FWD_O.bind(q, q, v, h, g, None, *spans, scale=1.0, chunk=64, interpret=True)
    with generation.assumed("sm80"):
        tiles = fla_gdn._CHUNK_FWD_O._get_heuristics_config(ba)
    assert tiles.bk <= q.shape[-1] and tiles.bv <= v.shape[-1], tiles


TRITON_TARGETS = ("sm80", "sm120")
"""The GPUs the Triton kernels' compile gates take: mma.sync's two shared-memory budgets, an A100's 164 KiB
and the consumer parts' ~100 KiB (an Ada's 100 KiB the same budget an RTX PRO 6000's is, for the same
issuer)."""


TRITON_SHAPES = ("27b", "wide keys")
"""The shapes the declared configs compile at (`support.COMPILED_SHAPES`): Qwen3.5-27B's training shape, its
three value heads a key head no power of two (0.8B's and 9B's the same widths and chunk at a power of two),
and the widest keys the port takes."""


@functools.cache
def _config_cases(target: str) -> tuple:
    """Build only the selected target's real operands. Each case has its own launch name."""
    return tuple(case for case in support.kernel_cases(target) if case.name.split("/")[4] in TRITON_SHAPES)


@pytest.mark.parametrize(("target", "part"), [
    pytest.param(target, part, id=f"{target}-part{part + 1}")
    for target in TRITON_TARGETS for part in range(4)])
def test_every_declared_kernel_config_compiles_on_tritons_compiler_within_its_block(target, part):
    """Four strided batches per GPU. Compile every selected shape and dtype with XLA's CUDA backend."""
    cases = _config_cases(target)[part::4]
    found = compile_kernels(cases, target)
    assert cases and len(found) == len(cases)
    assert not (errors := failures(found)), "\n".join(errors)


@pytest.mark.parametrize("case_index", [0, 1], ids=["kda", "kda-keys-256"])
@pytest.mark.parametrize("target", TRITON_TARGETS)
def test_kimi_delta_attentions_kernels_compile_on_tritons_compiler_within_each_gpus_block(target, case_index):
    """Every kernel of the port's forward and backward at the training shape, lowered as on the GPU and
    compiled by XLA's CUDA backend for a compile-only device on this CPU (tests/kernel_compile.py), within
    the compile bound and the block's shared memory (row 10557: each case its own pytest node)."""
    cases = list(kda_training_cases())
    assert len(cases) == 2
    found = compile_kernels([cases[case_index]], target)
    assert len(found) == 1
    assert not failures(found), "\n".join(failures(found))


@COMPILES_ON_CPU
@lowers("sm90")
def test_the_cooperative_grouped_matmul_compiles_for_hopper_within_its_resources():
    """Compile both a lone and a cooperative Hopper producer against their register models."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch = grouped_matmul.MosaicGmm()
    with generation.assumed("sm90"):
        ba = launch.bind(bf16((1024, 512)), bf16((4, 512, 1024)), jax.ShapeDtypeStruct((4,), jnp.int32),
                         out_dtype="bfloat16", trans_rhs=False, interpret=False)
    tiles = [tiling.Tiles(128, 128 * n, 64, 3, 1, warpgroups=n, family="wgmma") for n in (1, 2)]
    _compile_tiles("sm90", launch, ba, [(f"gmm {tile}", tile) for tile in tiles])


@COMPILES_ON_CPU
@lowers("sm80")
def test_a_kernel_gradients_planner_sizes_the_ring_its_kernel_allocates():
    """Empty gather tables require the same staging as ordinary dense products (row 15607)."""
    operand = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    launch = grouped_matmul.MosaicTgmm()
    with generation.assumed("sm80"):
        ba = launch.bind(operand, operand, jax.ShapeDtypeStruct((1,), jnp.int32), (), (None, None),
                         out_dtype="float32", interpret=False, dense=True)
        assert launch.eligible(ba, generation.gpu_target())
    tile = tiling.Tiles(128, 128, 64, 3, 1, warpgroups=2, family="mma.sync")
    _compile_tiles("sm80", launch, ba, [(f"tgmm no tables {tile}", tile)])


def _spilling_forward(rows: int, devices):
    from kernel_compile import paired_inputs, paired_projection

    args = paired_inputs(devices, rows, 2048, 4096, 8)
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32, sharding=args[0].sharding)
    return functools.partial(paired_projection, Uncounted()), (*args, sizes)


@lowers("sm90")
def test_a_compile_beside_other_threads_mosaic_compiles_reads_only_its_own_kernels():
    """A run compiles its programs from several threads at once (scoring's pass shapes, row 2790). A compile
    through `compiling.compiled` beside a thread compiling other spilling Mosaic programs throughout finishes,
    refuses its own launch alone and steps it down: a scoring run crashed here, the compile's dump directory
    removed under the other thread's writes, and the other thread's kernels read as the compile's own."""
    from concurrent.futures import ThreadPoolExecutor

    from kernel_compile import _device

    devices = _device("sm90")
    mesh = generation.gpu_mesh(devices, "sm90")
    started, stop = threading.Event(), threading.Event()

    def others():
        # Launches of other rows, so other kernels, spilling as the reading compile's does; a failure
        # releases the wait for it too, and its result raises it.
        rows = 4096
        try:
            with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
                while not stop.is_set():
                    rows += 64
                    forward, shapes = _spilling_forward(rows, devices)
                    lowered = jax.jit(forward).trace(*shapes).lower()
                    started.set()
                    lowered.compile()
        finally:
            started.set()

    traced = []
    forward, shapes = _spilling_forward(4096, devices)

    def lowered():
        with tuning.seen() as seen:
            program = jax.jit(forward).trace(*shapes).lower()
        traced.append(seen[0].config)
        return program

    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(others)
        started.wait()
        try:
            with (refusals.scope(), generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh)):
                compiling.compiled(lowered(), relower=lowered)
                refused = refusals.refused_launches()
        finally:
            stop.set()
        other.result()
    *stepped, kept = traced
    assert stepped and kept not in stepped
    assert {config for _, config, _ in refused} == set(stepped)


GEMM_SHAPES = {"qwen3 gate": (4096, 2048, 768, 128), "mixtral up": (4096, 4096, 14336, 8),
               "mixtral down": (4096, 14336, 4096, 8), "deepseek-v3 up": (4096, 7168, 2048, 256),
               "deepseek-v3 decode down": (64, 2048, 7168, 256),
               "llama up": (4096, 4096, 14336, 1), "qwen3.5-4b up": (24576, 2560, 9216, 1),
               "qwen3.5-4b down": (24576, 9216, 2560, 1), "qwen3.5-4b key": (24576, 2560, 1024, 1),
               "qwen3.5-4b gates": (24576, 2560, 64, 1), "narrow kernel gradient": (4096, 64, 256, 1),
               "unaligned": (4096, 200, 100, 4), "unaligned in whole 16 bytes": (4096, 200, 136, 4)}
"""Real projections' extents `(rows, depth, width, groups)` for the GEMM mainloops' compile gate, over which
the derived tiles move: MoE expert products (Qwen3-30B-A3B's, Mixtral's and DeepSeek-V3's: rows a few tiles a
group, or less than one, a wide and a deep product, and a decode step's, 8 tokens' top-8 rows over 256
experts), dense ones (Llama 3 8B's up, and Qwen3.5-4B's training step at its 24,576 rows a device: its widest,
deepest, narrow key and narrowest gate products, its HLO 10-28), and a kernel gradient of 64 output rows,
which one consumer computes, and grouped products of a depth and width no tile divides: on a TMA family a
product's last step and column tile run partial where its rows along them are whole 16 bytes (200 x 136;
`mosaic_gpu.partial_runs`, row 5299), its width padded where they are not (100: 200-byte bf16 rows,
`grouped_matmul._Mosaic._aligned`)."""

PLAIN_GATE_FORMS = ("forward", "input gradient", "kernel gradient", "dense kernel gradient")
"""The forms the gate compiles on every generation, at each of `GATE_SHAPES`: each product's walk, its
operands read as given and transposed and its kernel gradient's stages, at every boundary its kernels are
built for."""

GATE_SHAPES = ("llama up", "qwen3 gate", "deepseek-v3 decode down", "narrow kernel gradient", "unaligned",
               "unaligned in whole 16 bytes")
"""The projections a plain form's gate compiles at, one of each boundary its kernels are built for
(`_boundary`): dense and grouped whole tiles, a group's rows under one tile (a decode step's), a kernel
gradient of one consumer's rows walking fewer steps than its stages, a width padded and partial runs of whole
16-byte rows. The other projections' tiles are the derivation's at other extents, which a launch's
certification holds as it compiles them (a tile whose kernels spill refused, its derivation taking the
next)."""

FAMILY_SHAPES = ("llama up", "deepseek-v3 decode down", "unaligned in whole 16 bytes")
"""The projections a plain form compiles at on a generation whose family another compiles first
(`_family_first`): its kernels the family's, a generation's own the tiles its shared memory derives, a dense
product's, a decode step's and a grouped call's partial runs of whole 16-byte rows."""

CROSSING_SHAPE = "llama up"
"""The projection every other form compiles at: a dtype's, a hook's, a pair's and a running sum's kernel is
its plain form's crossed with them (`CROSSED_FORMS`' rule), its boundaries the plain form's."""


@functools.cache
def _gemm_forms(rows: int, depth: int, width: int, groups: int) -> list:
    """Abstract fixture for each GEMM form, shared by the capability matrix and the compile gate."""
    from test_gemm_paired import swiglu
    from test_gemm_template import biased, casted, doubled, gated, normed, scaled, scaled_rows, silu_residual

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    vector = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    whole = jax.ShapeDtypeStruct((1,), jnp.int32)
    x, w, dy = shaped((rows, depth)), shaped((groups, depth, width)), shaped((rows, width))
    x16, w16, dy16 = (jax.ShapeDtypeStruct(array.shape, jnp.float16) for array in (x, w, dy))
    # An FP8 product's operands (E4M3), its matrix K-major as Hopper's FP8 tensor cores read it (row 3620).
    x8, w8 = (jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn)
              for shape in ((rows, depth), (groups, width, depth)))
    gmm, tgmm, hooks = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm(), Hooks
    norm = hooks(normed, (("rows",), ("depth",)))
    forward = {"interpret": False, "out_dtype": "bfloat16", "trans_rhs": False}
    backward = {"interpret": False, "out_dtype": "float32"}
    return [
        ("forward", gmm, (x, w, sizes), {**forward, "out_dtype": "float32"}),
        ("forward bf16", gmm, (x, w, sizes), forward),
        ("forward fp16", gmm, (x16, w16, sizes), {**forward, "out_dtype": "float16"}),
        ("forward fp8", gmm, (x8, w8, sizes),
         {**forward, "out_dtype": "float32", "trans_rhs": True, "exact_sums": True}),
        ("input gradient", gmm, (dy, w, sizes), {**backward, "trans_rhs": True}),
        ("input gradient fp16", gmm, (dy16, w16, sizes),
         {**forward, "out_dtype": "float16", "trans_rhs": True}),
        ("kernel gradient", tgmm, (x, dy, sizes), {**backward, "out_dtype": "bfloat16"}),
        ("kernel gradient fp32", tgmm, (x, dy, sizes), backward),
        ("kernel gradient fp16", tgmm, (x16, dy16, sizes), backward),
        ("kernel gradient exact fp32", tgmm, (x, dy, sizes), {**backward, "exact_sums": True}),
        ("dense kernel gradient", tgmm, (x, dy, whole), {**backward, "out_dtype": "bfloat16", "dense": True}),
        ("dense kernel gradient exact fp32", tgmm, (x, dy, whole),
         {**backward, "exact_sums": True, "dense": True}),
        ("forward exact fp32", gmm, (x, w, sizes), {**forward, "out_dtype": "float32", "exact_sums": True}),
        ("input gradient exact fp32", gmm, (dy, w, sizes),
         {**backward, "trans_rhs": True, "exact_sums": True}),
        ("normed biased forward", gmm,
         (x, w, sizes, (vector((rows,)), vector((depth,))), (vector((width,)),)),
         {**forward, "hooks": hooks(normed, (("rows",), ("depth",)), biased, (("columns",),))}),
        ("normed biased input gradient", gmm,
         (dy, w, sizes, (vector((rows,)), vector((width,))), (vector((depth,)),)),
         {**backward, "trans_rhs": True,
          "hooks": hooks(normed, (("rows",), ("depth",)), biased, (("columns",),), ("float32",))}),
        ("normed kernel gradient", tgmm, (x, dy, sizes, (vector((rows,)), vector((depth,)))),
         {**backward, "hooks": norm}),
        ("exact normed kernel gradient", tgmm, (x, dy, sizes, (vector((rows,)), vector((depth,)))),
         {**backward, "exact_sums": True, "hooks": norm}),
        ("fp16 normed biased forward", gmm,
         (x16, w16, sizes, (vector((rows,)), vector((depth,))), (vector((width,)),)),
         {**forward, "out_dtype": "float16",
          "hooks": hooks(normed, (("rows",), ("depth",)), biased, (("columns",),))}),
        ("cast forward", gmm, (x, w, sizes, (vector((depth,)),)),
         {**forward, "hooks": hooks(casted, (("depth",),))}),
        ("gated forward", gmm, (x, w, sizes, (shaped((rows, depth)),)),
         {**forward, "hooks": hooks(gated, (("rows", "depth"),))}),
        ("gated kernel gradient", tgmm, (x, dy, sizes, (shaped((rows, depth)),)),
         {**backward, "hooks": hooks(gated, (("rows", "depth"),))}),
        ("residual forward", gmm, (x, w, sizes, (), (vector((width,)), shaped((rows, width)))),
         {**forward,
          "hooks": hooks(epilogue=silu_residual, epilogue_axes=(("columns",), ("rows", "columns")))}),
        ("two bf16 outputs forward", gmm, (x, w, sizes),
         {**forward, "hooks": hooks(epilogue=doubled, out_dtypes=("bfloat16", "bfloat16"))}),
        ("scaled forward", gmm, (x, w, sizes, (), (vector((width,)),)),
         {**forward, "out_dtype": "float32",
          "hooks": hooks(epilogue=scaled, epilogue_axes=(("columns",),), out_dtypes=("float32",))}),
        ("row scaled forward", gmm, (x, w, sizes, (), (vector((rows,)),)),
         {**forward, "hooks": hooks(epilogue=scaled_rows, epilogue_axes=(("rows",),))}),
        ("paired swiglu forward", gmm, (x, w, sizes),
         {**forward, "paired": w, "hooks": hooks(epilogue=swiglu)}),
        ("paired forward", gmm, (x, w, sizes),
         {**forward, "paired": w, "hooks": hooks(out_dtypes=("bfloat16", "bfloat16"))}),
        # Each product summed apart, two running sums beside two steps' products (a paired product into fp32
        # at a precision above the default: the gathered cells' paired product spilled on a GH200 where the
        # model counted one product's pair).
        ("paired forward exact fp32", gmm, (x, w, sizes),
         {**forward, "paired": w, "out_dtype": "float32", "exact_sums": True,
          "hooks": hooks(out_dtypes=("float32", "float32"))}),
    ]


def _check_registers(gpu, form, tile, fits):
    (_, launch, args, options), = [call for call in _gemm_forms(*GEMM_SHAPES["qwen3 gate"])
                                   if call[0] == form]
    with generation.assumed(gpu):
        ba = launch.bind(*args, **options)
        assert launch.legal(ba, tile, generation.gpu_target()) == fits, (form, launch.registers(ba, tile))


@pytest.mark.parametrize(("form", "block_n", "held"), [("paired swiglu forward", 128, False),
                                                       ("paired swiglu forward", 64, True),
                                                       ("paired forward", 128, True)])
def test_an_sm100_swiglu_pairs_model_holds_the_next_chunks_loads_beside_its_hook(form, block_n, held):
    """The paired hook overlaps the next two tensor-memory loads only on a two-chunk tile."""
    tile = tiling.Tiles(128, block_n, 64, 3, 1, warpgroups=1, family="tcgen05")
    _check_registers("sm100", form, tile, held)


@pytest.mark.parametrize(("form", "block_n", "warpgroups", "held"), [
    ("gated kernel gradient", 256, 1, False), ("gated kernel gradient", 128, 1, True),
    ("kernel gradient", 256, 1, True), ("gated kernel gradient", 256, 2, True)])
def test_an_h100s_one_consumer_gated_kernel_gradient_model_holds_its_whole_step(form, block_n, warpgroups,
                                                                                 held):
    """The gated rewrite and the cotangent's zeroed atoms are live together (row 14297)."""
    tile = tiling.Tiles(64 * warpgroups, block_n, 64, 3, 1, warpgroups=warpgroups, family="wgmma")
    _check_registers("sm90", form, tile, held)


COOPERATIVE = 2
"""The consumers every launch form holds a tile at beside one (CUTLASS's sm90 cooperative kernel's two): a
family's third holds where its registers do, which an H100's gated kernel gradient's at 192 rows spill."""


def _contract_consumers(family) -> set[int]:
    """The consumer counts a form's contract holds at on `family`: one, and the cooperative count it runs."""
    return {1, min(family.consumers, COOPERATIVE)}


def _consumer_tiles(launch, ba, tile, target):
    """Keep the derived step and residency where legal. Try half the columns first with
    multiple consumers, since the wide step can exhaust their registers (row 14297)."""
    family = pricing.family_of(tile, jnp.bfloat16)
    for consumers in sorted(_contract_consumers(family)):
        widths = tile.block_n, tile.block_n // 2
        heights = dict.fromkeys((tile.block_m // tile.warpgroups * consumers, tile.block_m))
        proposals = itertools.product(widths[::-1] if consumers > 1 else widths, heights,
                                      (tile.block_k, 2 * tile.block_k), dict.fromkeys((tile.programs, 1)),
                                      range(tile.stages, 1, -1))
        for width, rows, depth, programs, stages in proposals:
            try:
                given = dataclasses.replace(tile, warpgroups=consumers, block_m=rows, block_n=width,
                                            block_k=depth, stages=stages, programs=programs,
                                            cluster=tile.cluster if consumers > 1 else 1)
            except ValueError:
                continue
            if launch.legal(ba, given, target):
                yield consumers, given
                break


def _derived_calls(generation_name, shape, forms=None):
    """Bind and derive once per form. Only the compile gate needs the full register model."""
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        for name, launch, args, options in _gemm_forms(*GEMM_SHAPES[shape]):
            if forms is None or name in forms:
                ba = launch.bind(*args, **options)
                if (tile := launch.eligible_tile(ba, target)) is not None:
                    yield name, launch, ba, tile, target


def _pinned(label, launch, ba, tile):
    return support.KernelCase(label, functools.partial(launch.lowering, ba, tile),
                              {launch.KERNEL: _model(launch, ba, tile)})


def _compile_tiles(generation_name, launch, ba, tiles):
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    with generation.assumed(generation_name):
        cases = [_pinned(label, launch, ba, tile) for label, tile in tiles]
    found = compile_mosaic_kernels(cases, generation_name)
    assert len(found) == len(cases) and all(record.get("kernels") for record in found), found
    assert not (failed := mosaic_failures(found)), failed


@COMPILES_ON_CPU
@lowers("sm103")
def test_a_grouped_tf32_products_first_tiles_fit_before_certification():
    """An eight-group product's forward and weight gradient. Compile the planner's first choices
    directly so a retry after a spill cannot hide a missing operand fragment."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    x, w, dy = (jax.ShapeDtypeStruct(shape, jnp.float32)
                for shape in ((12288, 2560), (8, 2560, 1024), (12288, 1024)))
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32)
    cases = []
    with generation.assumed("sm103"):
        for op, rhs, options in ((grouped_matmul.MosaicGmm(), w, {"trans_rhs": False}),
                                 (grouped_matmul.MosaicTgmm(), dy, {})):
            ba = op.bind(x, rhs, sizes, out_dtype="float32", interpret=False, **options)
            tile = op.eligible_tile(ba, generation.gpu_target())
            assert tile is not None
            cases.append(_pinned(op.KERNEL, op, ba, tile))
    assert not (failed := mosaic_failures(compile_mosaic_kernels(cases, "sm103"))), failed


def _model(launch, ba, config) -> resources.RegisterModel:
    """The planner's shared bytes, producer register moves and residency at this tile."""
    family = pricing.family_of(config, ba.arguments['tokens'].dtype)
    planned = launch.launch_of(ba, config)
    shared = resources.shared_bytes(family, planned.scope(config.stages))
    return resources.register_model(family, config.warpgroups, launch.registers(ba, config), shared=shared,
                                    producer=planned.producer, programs=config.programs,
                                    moves=mosaic_gpu.MOVES, target=generation.gpu_target())


def _emitted_forms(family) -> set[str]:
    """Derive the expected cases from the fixtures' operands and the family contract alone.
    The implementation's own eligibility check must never decide what coverage it owes."""
    if family is None:
        return set()
    forms = set()
    for name, launch, operands, options in _gemm_forms(*GEMM_SHAPES[CROSSING_SHAPE]):
        hooks = options.get("hooks", Hooks())
        paired = "paired" in options
        fp8 = operands[0].dtype == jnp.float8_e4m3fn
        if (paired and not family.takes_pairs) or (fp8 and not family.fp8_formats):
            continue
        if not family.takes_prologue_tiles and any(len(axes) > 1 for axes in hooks.prologue_axes):
            continue
        if not family.issues_in_consumers and not options.get("dense"):
            # A kernel gradient's rows stage, and a prologue on it, rewritten in a role of its family's own.
            if isinstance(launch, grouped_matmul.MosaicTgmm) and not family.rewrites_in_persist:
                continue
            if hooks.prologue is not None and not mosaic_gpu.prologue_rewritten(family, hooks.prologue):
                continue
            if options.get("exact_sums") and not (fp8 or paired):
                continue
        forms.add(name)
    return forms


@pytest.mark.parametrize("shape", GATE_SHAPES)
@pytest.mark.parametrize("generation_name", generations(*gate_generations(stated=True)))
def test_every_gemm_form_derives_a_tile_at_every_shape(generation_name, shape):
    """Every GEMM Mosaic GPU launch form a generation emits derives a tile at each of the gate's projections
    (`GATE_SHAPES`, `_derived_calls`), each on the most capable issuer whose bundle takes it
    (`bundles.groups`, its launches stating their tiles' accumulators): a B200's exact sums, which tcgen05's
    bundle refuses, on mma.sync's (row 4727), its kernel gradients, a prologue's too, in tcgen05's rewriting
    role. An eligibility regression fails here rather than leaving the compile gate fewer cases."""
    forms = {name for name, *_ in _derived_calls(generation_name, shape)}
    # A grouped call's tile storing each group's rows from a row known only as it runs stores a share of
    # staged rows of no whole 128-byte units by its threads (row 14182, `stores._rows_share`): every form
    # derives one, an unaligned width's too.
    assert forms == _generation_forms(generation_name), forms ^ _generation_forms(generation_name)


@functools.cache
def _family_first(generation_name: str) -> bool:
    """Whether `generation_name` is the first of the gate's generations (`gate_generations`, by capability)
    whose most capable bundle is its family's (`bundles.of`'s name): the one that compiles the family's
    crossings and its contract, each of its forms' code its family's whatever the generation."""
    family = bundles.of(generation_name, jnp.bfloat16, stated=True)
    for name in gate_generations(stated=True):
        found = bundles.of(name, jnp.bfloat16, stated=True)
        if found is not None and found.name == family.name:
            return name == generation_name
    return False


@functools.cache
def _generation_forms(generation_name: str) -> set[str]:
    """The forms a generation's GEMM launches emit (`_emitted_forms`), each on the most capable issuer
    whose bundle takes it (`bundles.groups`)."""
    return {form for group in bundles.groups(generation_name, jnp.bfloat16, stated=True)
            for form in _emitted_forms(group[0])}


def _gate_forms(generation_name: str) -> set[str]:
    """The forms a generation's compile gate holds: every one its launches emit (`_generation_forms`) on
    the first generation of its family (`_family_first`), the plain ones alone on the others."""
    forms = _generation_forms(generation_name)
    return forms if _family_first(generation_name) else forms & set(PLAIN_GATE_FORMS)


def _gate_cases(generation_name: str, form: str):
    """Derive in this gate's refusal scope, keeping each distinct tile, boundary and walk."""
    kept = set()
    shapes = GATE_SHAPES if _family_first(generation_name) else FAMILY_SHAPES
    if form not in PLAIN_GATE_FORMS:
        shapes = (CROSSING_SHAPE,)
    for shape in shapes:
        for name, launch, ba, tile, target in _derived_calls(generation_name, shape, {form}):
            key = _gate_key(GEMM_SHAPES[shape], tile)
            if key not in kept:
                kept.add(key)
                yield support.KernelCase(f"{name} {tile}, as a call settles it",
                                         functools.partial(launch.lowering, ba, None),
                                         required=launch.legal(ba, tile, target))


def _gate_key(extents: tuple[int, int, int, int], tile) -> tuple:
    """What a projection's kernel is built from beyond its extents' constants, by which the compile gate
    keeps one projection of each (`_gate_cases`, row 12629): its tile, its boundaries (`_boundary`), and its
    walk's depth in steps up to one past its stages, `min(steps, stages + 1)`: the IR bakes its extents in,
    but only its static trip count changes its structure (the pipeline unrolls its drain per static step
    count, a walk of fewer steps than stages its own prologue and drain, and ptxas unrolls small static
    loops), each a register and spill profile of its own; its strides and other extents are constants."""
    steps = -(-extents[1] // tile.block_k)
    return repr(tile), _boundary(extents, tile), min(steps, tile.stages + 1)


def test_the_compile_gate_keeps_a_walk_of_fewer_steps_than_stages_apart():
    """Two projections of one tile and boundaries, one walking fewer depth steps than the tile's stages and
    one as many or more, are kept apart by the compile gate (`_gate_key`): the short walk's prologue and
    drain unroll to another kernel (row 12629). Two that both walk past one more than the stages share
    one."""
    tile = tiling.Tiles(128, 128, 64, 4, 1, warpgroups=2, family="wgmma")
    short, deep, deeper = ((4096, depth, 4096, 1) for depth in (128, 4096, 8192))
    assert _gate_key(short, tile) != _gate_key(deep, tile)
    assert _gate_key(deep, tile) == _gate_key(deeper, tile)


def _boundary(extents: tuple[int, int, int, int], tile) -> tuple:
    """What a projection's `(rows, depth, width, groups)` asks of a launch's kernels at `tile` beyond the
    tile: dense or grouped, a group's rows under one tile (a decode step's), and its depth and width whole
    tiles, partial ones in whole 16-byte rows, or padded (`mosaic_gpu.partial_runs`,
    `grouped_matmul._Mosaic._aligned`)."""
    rows, depth, width, groups = extents

    def edge(extent: int, block: int) -> str:
        return "whole" if extent % block == 0 else "partial" if extent * 2 % 16 == 0 else "padded"

    return (groups == 1, rows // groups < tile.block_m, edge(depth, tile.block_k), edge(width, tile.block_n))


CROSSED_FORMS = {
    "forward bf16": "forward (bf16 operands) and forward fp16 (a 16-bit output's store)",
    "input gradient fp16": "input gradient (its walk) and forward fp16 (16-bit operands)",
    "kernel gradient fp16": "kernel gradient (its walk) and forward fp16 (16-bit operands)",
    "fp16 normed biased forward": "normed biased forward (its prologue) and forward fp16",
    "paired forward exact fp32": "paired forward (its pair) and forward exact fp32 (its running sum)",
    "dense kernel gradient exact fp32": "dense kernel gradient and kernel gradient exact fp32",
    "exact normed kernel gradient": "normed kernel gradient and kernel gradient exact fp32",
}
"""The forms the gate compiles no case of, each a crossing of classes other forms compile, by its covers: a
sweep that went red went red together (the red-witness rule's one case a distinguishing dimension: the
walk, the operands' and the output's 16-bit class, a prologue, an epilogue, a running sum, a pair)."""


@COMPILES_ON_CPU
@pytest.mark.parametrize("generation_name", generations(*gate_generations(stated=True)))
def test_each_gemm_mainloop_compiles_at_its_picks_within_each_gpus_resources(generation_name):
    """Compile each picked walk and consumer count under every supported CUDA toolchain.
    Leave operand and hook construction until the selected generation actually runs."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    failed = []
    forms = _gate_forms(generation_name) - CROSSED_FORMS.keys()
    assert forms, generation_name
    for form in sorted(forms):
        # The gate's certifications refuse within its own refusals, none of them read by another test's
        # derivation, nor by another form's (`refusals.scope`).
        with refusals.scope():
            cases = list(_gate_cases(generation_name, form))
            # A plain form's every consumer count (the family's contract): a crossed form's code its plain
            # form's crossed with a dtype, hook, pair or sum, which a consumer count crosses as it does the
            # plain form's (`CROSSED_FORMS`' rule).
            contract = ([pinned for _, pinned in _contract_cases(generation_name, form).values()]
                        if _family_first(generation_name) and form in PLAIN_GATE_FORMS
                        and form in _family_forms(generation_name) else [])
            # The contract's witnesses first, each its own kernels' first compile in the process, whose
            # reports the gate reads (Mosaic compiles a module once a process); the gate's launches then
            # certify as they trace.
            found = compile_mosaic_kernels(contract + cases, generation_name) if cases else []
        gated = zip(cases, found[len(contract):], strict=True)
        required = [record for case, record in gated if case.required]
        failed += [f"{form}: {failure}" for failure in (
            ([] if cases else ["it has no case at any projection"]) + failures(found)
            + mosaic_failures(found[:len(contract)]) + mosaic_failures(required, traced_models=True)
            + [f"{record['name']} reads no kernel of its own" for record in found
               if not record["kernels"] or any(kernel["unread"] for kernel in record["kernels"])])]
    assert not failed, "\n".join(failed)


GATE_CASE = """
import dataclasses, json, sys
import kernel_compile as kc
import test_kernel_configs as configs
from dew.nn.kernels.templates import refusals, report

def forward():
    return next(configs._gate_cases("sm90", "forward"))

def resources(run):
    return [[k["kernel"], k["registers"], k["spilled"], k["cap"]] for k in run["kernels"]]
"""

BUILD_VERDICTS = GATE_CASE + """
import compile_records
cache = {}
compile_records.STORE[:] = [cache.get, cache.__setitem__]
calls, refused = [], set()
remade, read_kernels, alike = kc._Rebuilt.__call__, kc._read_kernels, kc._judged_alike
case = forward()._replace(trace_evidence=lambda trace: calls.append(trace.out_info))

def judging(self, kernels):
    found = remade(self, kernels)
    if plant:
        for name, (module, binary) in found.items():
            if binary.kind == "mosaic_gpu" and module is not None and (not refused or module in refused):
                refused.add(module)
                found[name] = module, dataclasses.replace(binary, spilled=64)
    return found

def reading(run, *args, **kwargs):
    read_kernels(run, *args, **kwargs)
    if mode == "first spills" and not records and run["kernels"]:
        run["kernels"][0]["spilled"] = 64

def verdict(build, run):
    return {"build": build, "lowered": run["lowered"], "same": "same" in run, "traced": len(calls),
            "certifications": run["certifications"], "kernels": resources(run)}

kc._Rebuilt.__call__, kc._read_kernels = judging, reading
results = {}
for mode in sys.argv[1:]:
    records = results[mode] = []
    refused.clear()
    if mode == "together":
        with refusals.scope():
            for arm in ("traced", "alike", "planted"):
                calls.clear()
                plant = arm == "planted"
                kc._judged_alike = (lambda *_: None) if arm == "traced" else alike
                [first] = kc._compiled_here([case], "sm90")
                [(build, run)] = first["builds"].items()
                records.append(dict(verdict(build, run), first=first["lowered"], models=run["stated_models"]))
    else:
        for build in kc.each_build("sm90"):
            for _ in range(2):
                calls.clear()
                plant = mode == "planted" and len(records) == 2
                [run] = kc._compiled_here([case], "sm90", (build,), test=mode)
                records.append(verdict(build, run))
print(json.dumps(results))
"""


def _refused_launches(run):
    return [certified for certified in run["certifications"]
            if any(verdict for *_, verdict in certified["kernels"].values())]



@COMPILES_ON_CPU
@lowers("sm90")
def test_a_build_holding_the_first_builds_verdicts_selects_its_program_untraced():
    """Both builds with and without trace reuse, then a different verdict forced on the second; and a gate's
    second-build calls each take their first-build pair's program untraced while every verdict before held,
    where once a call's verdicts differ from its pair's (a refusal its pair held, or a spill the second
    build's program lacks), that call and every one after it traces: every mode in one compiler session."""
    verdicts = fresh(BUILD_VERDICTS, "together", "plain", "planted", "first spills")
    traced, alike, planted = verdicts["together"]
    out = verdicts["together"]
    assert (traced["traced"], alike["traced"], planted["traced"]) == (2, 1, 2), out
    assert traced["same"] and traced["lowered"] == traced["first"], traced
    assert {key: value for key, value in alike.items() if key != "traced"} == {
        key: value for key, value in traced.items() if key != "traced"}, (alike, traced)
    refused = _refused_launches(planted)
    assert refused and not planted["same"] and planted["lowered"] != planted["first"], planted
    for mode in ("plain", "planted", "first spills"):
        _second_build_holds(mode, *verdicts[mode])


def test_every_optional_compile_record_is_sealed_locally_while_the_store_is_down(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import compile_evidence

    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("DEW_XLA_CACHE_URL", "http://unreached.invalid")
    monkeypatch.setenv("DEW_COMPILE_OUTBOX_STORE", "http://unreached.invalid")
    monkeypatch.setenv("DEW_XLA_CACHE_TOKEN", "test")
    writer = compile_evidence.Publications()
    monkeypatch.setattr(compile_evidence, "WRITES", writer)
    monkeypatch.setattr(compile_evidence.records, "recorded", lambda *_: None)

    def never_write(*args, **kwargs):
        pytest.fail("a test waited for its optional store")

    monkeypatch.setattr(compile_evidence.records, "written", never_write)
    def produce(i):
        key = compile_evidence.PREFIX + f"{i:064x}"
        refused = compile_evidence.Evidence(None, None, (), str(i), None, None)
        return compile_evidence.evidence(key, lambda: refused)

    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(produce, range(128)))
    files = tmp_path / "compile-cache-outbox" / compile_evidence.PREFIX
    kept = [json.loads((files / f"{i:064x}").read_bytes())["refusal"] for i in range(128)]
    assert kept == [x.refusal for x in values]
    assert (writer.queued, writer.skipped) == (128, 0)
    # Re-publishing an existing key via written_once preserves the first writer's bytes with no stray temps.
    writer.put(compile_evidence.PREFIX + f"{0:064x}", "test", b'{"refusal":"overwrite"}')
    assert json.loads((files / f"{0:064x}").read_bytes())["refusal"] == "0"
    assert not [p for p in files.iterdir() if p.name.startswith(".")]


def test_a_nonagent_store_keeps_healthy_writes_even_after_one_write_failed(tmp_path, monkeypatch):
    import compile_evidence

    # GPU sessions have an artifact directory but no CPU agent capable of publishing into their store.
    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path / "out"))
    monkeypatch.delenv("DEW_COMPILE_OUTBOX_STORE", raising=False)
    store = tmp_path / "objects"
    store.mkdir()
    monkeypatch.setenv("DEW_XLA_CACHE_URL", store.as_uri())
    writer = compile_evidence.Publications()
    writer.put("illegal:key", "test", b"failure")
    def publish(i):
        worker_key = compile_evidence.PREFIX + f"{i:064x}"
        writer.put(worker_key, "test", str(i).encode())
        return compile_evidence.records.store("test").get(worker_key)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(publish, range(128)))
    assert rows == [str(i).encode() for i in range(128)]
    assert (writer.queued, writer.skipped) == (128, 1)


STORED_COMPILE = GATE_CASE + """
import compile_evidence, compile_records, hashlib, os
from dew.telemetry.compiles import Compiles

mode, path = sys.argv[1:]
store = json.load(open(path)) if os.path.exists(path) else {}
made = {"launches": 0, "programs": 0}

def write(key, evidence):
    made["programs" if evidence.get("program") else "launches"] += 1
    store[key] = evidence

compile_records.STORE[:] = [store.get, write]
"""

KEPT_COMPILES = STORED_COMPILE + """
if mode == "ptxas":
    stated = compile_evidence.version
    compile_evidence.version = lambda tool: stated(tool) + " (another build)"
with refusals.scope():
    case = forward()
    with Compiles(None) as compiled:
        [found] = kc._compiled_here([case], "sm90")
json.dump(store, open(path, "w"))
print(json.dumps({"made": made, "compiles": compiled.count, "kernels": resources(found),
                  **{key: found[key] for key in ("lowered", "binaries", "thunks", "certifications")}}))
"""



@COMPILES_ON_CPU
@lowers("sm90")
def test_a_kept_compile_record_serves_the_compile_its_toolchain_makes_and_another_misses(tmp_path,
                                                                                       monkeypatch):
    """A kept compile record (`compile_records`) serves a process of the same ptxas and XLA flags, which
    compiles nothing; another toolchain reads none; a record that printed no PTX or whose PTX the binder
    cannot bind serves none (rows 15492, 15662)."""
    import compile_records

    store = tmp_path / "store.json"

    def ran(mode: str, flags: str = "") -> dict:
        options = f"{os.environ.get('XLA_FLAGS', '')} {flags}".strip()
        return fresh(KEPT_COMPILES, mode, str(store), flags=options)

    fill, hit = ran("fill"), ran("hit")
    assert fill["made"]["launches"] and fill["made"]["programs"], fill["made"]
    assert hit["made"] == {"launches": 0, "programs": 0}, hit["made"]
    assert fill.pop("compiles") > hit.pop("compiles") == 0
    assert {key: value for key, value in hit.items() if key != "made"} == {
        key: value for key, value in fill.items() if key != "made"}
    for other in (ran("ptxas"), ran("flag", "--xla_gpu_enable_command_buffer=")):
        assert other["made"] == fill["made"], other["made"]
    # A program's record whose dumps lack a kernel's PTX (a process that compiled its module before prints
    # none) is no record of what the gate reads: read, it compiles again, its kernels' evidence whole (train
    # 1653, an H100 write gate's kernel stating no registers or spills from such a record).
    records = json.loads(store.read_text())
    for body in records.values():
        if body.get("program"):
            body["dumps"] = dict(list(body["dumps"].items())[1:])
    store.write_text(json.dumps(records))
    lacking = ran("hit")
    assert lacking["made"] == {"launches": 0, "programs": fill["made"]["programs"]}, lacking["made"]
    assert lacking["kernels"] == fill["kernels"]

    stated, body = next((key, value) for key, value in json.loads(store.read_text()).items()
                        if value["dumps"] and value["thunks"])
    printing = tmp_path / "dumps"
    printing.mkdir()
    monkeypatch.setenv(compile_records.DUMPS, str(printing))
    live = compile_records._restored(body, None, routed=False)
    assert live is not None
    rebuilt = []

    def compiled():
        rebuilt.append(True)
        for name, text in body["dumps"].items():
            (printing / name).write_text(text)
        return live

    # A record has to carry the whole executable and one unambiguous dump per Mosaic body.
    dumps = body["dumps"]
    doubled = {**dumps, **{f"again-{name}": text for name, text in dumps.items()}}
    name = body["thunks"][0][0]
    for missing in ({"dumps": {}}, {"dumps": doubled},
                    {"thunks": [[name, "truncated"]]}, {"thunks": [[name, "gA=="]]}):
        cache = {stated: {**body, **missing}}
        monkeypatch.setattr(compile_records, "STORE", [cache.get, cache.__setitem__])
        rebuilt.clear()
        compile_records.kept(stated, compiled)
        assert rebuilt and cache[stated]["dumps"] == dumps

    # A fresh compile that found no new PTX must not publish partial evidence either.
    cache.clear()
    compile_records.kept(stated, lambda: live)
    assert not cache


ROUTED_KEPT = STORED_COMPILE + """
read, reader = [], kc.collective_axes


def collectives(module, mesh):
    # The module the reader is handed, by its bytes, and, rereading, one more collective than it holds.
    read.append(hashlib.sha256(module).hexdigest())
    found = reader(module, mesh)
    return found | {("all-reduce", frozenset({"data"}))} if mode == "reread" else found


kc.collective_axes = collectives
case = configs._nvfp4(16)
with Compiles(None) as compiled:
    [found] = kc.compile_mosaic_kernels([case], "sm80")
json.dump(store, open(path, "w"))
print(json.dumps({"route": found["route"], "made": sum(made.values()), "read": read,
                  "compiles": compiled.count}))
"""



@COMPILES_ON_CPU
def test_a_kept_compiles_route_is_read_by_the_readers_of_its_run(tmp_path):
    """A routed case's compile kept (`compile_records`) keeps its compiled module, and each run reads its
    route from it by the run's own readers (`kernel_compile._route`): a run whose collectives' reader changed
    reads the change from the kept compile, where a route kept whole answered with the reader that compiled
    it (row 15516), the compile gate judging stale evidence. The rereading run compiles nothing: its reader
    is handed the module the filling run compiled, byte for byte (row 15661)."""
    store = tmp_path / "store.json"

    filled, reread = (fresh(ROUTED_KEPT, mode, str(store)) for mode in ("fill", "reread"))
    assert filled["made"] and filled["read"], filled
    assert filled["route"]["collectives"] == [] and filled["route"]["launches"] == ["dew_gmm"], filled
    assert filled["compiles"] > reread["compiles"] == reread["made"] == 0
    assert reread["read"] == filled["read"], reread
    assert reread["route"]["collectives"] == [["all-reduce", ["data"]]], reread


def _second_build_holds(mode: str, first0, first1, second0, second1) -> None:
    assert (first0["traced"], first1["traced"]) == (1, 1), (first0, first1)
    if mode == "plain":
        assert (second0["traced"], second1["traced"]) == (0, 0) and second0["same"] and second1["same"]
        for second in (second0, second1):
            assert {key: second[key] for key in ("lowered", "kernels")} == {
                key: first0[key] for key in ("lowered", "kernels")}, (second, first0)
    elif mode == "planted":
        refused = _refused_launches(second0)
        assert second0["traced"] == 1 and refused and second0["lowered"] != first0["lowered"], second0
        assert second1["traced"] == 1 and not second1["same"], second1
    else:
        assert any(spilled for *_, spilled, _ in first0["kernels"]), first0
        assert second0["traced"] == 0 and second0["same"], second0
        assert not any(spilled for *_, spilled, _ in second0["kernels"]), second0
        assert second1["traced"] == 1 and not second1["same"], second1


GATHERED_ON_A_B200 = {
    "input gradient, its rows gathered": ("gmm", (4096, 1024), (4, 8192, 1024), (4096,)),
    "kernel gradient, its tokens gathered": ("tgmm", (2048, 1024), (4096, 8192), "tokens"),
    "kernel gradient, its cotangent gathered": ("tgmm", (4096, 8192), (4096, 1024), "cotangent"),
}
"""The expert down projection's gathered launches of a mixture of experts' step on a B200 (tests/test_compile_
ahead's every-template cell, the hybrid compile-ahead step's: 4 experts of 8192 by 1024), each its operands'
shapes and what its table gathers."""


def _gathered_on_a_b200(name: str):
    """The launch of `GATHERED_ON_A_B200`'s case `name` and its bound call."""
    kind, rows, matrix, gathered = GATHERED_ON_A_B200[name]
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    indices = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.int32)
    if kind == "gmm":
        launch = grouped_matmul.MosaicGmm()
        return launch, launch.bind(shaped(rows), shaped(matrix), indices((4,)), gather=indices(gathered),
                                   out_dtype="bfloat16", trans_rhs=True, interpret=False)
    launch = grouped_matmul.MosaicTgmm()
    tables = (indices((4096,)), None) if gathered == "tokens" else (None, indices((4096,)))
    return launch, launch.bind(shaped(rows), shaped(matrix), indices((4,)), gather=tables,
                               out_dtype="float32", interpret=False)


@COMPILES_ON_CPU
@lowers("sm100")
@pytest.mark.parametrize("name", GATHERED_ON_A_B200)
def test_a_b200s_gathered_launch_fits_its_derived_resources(name):
    """Each of the B200's gathered launches compiles at its derived tile as its model plans it
    (`mosaic_failures`): the shared memory the planner sized, its gathered stream's barriers among it (row
    5358: planned as plain ones, 976 bytes short), and the producer registers its schedule lowers to."""
    launch, arguments = _gathered_on_a_b200(name)
    with refusals.scope(), generation.assumed("sm100"):
        tile = launch.derived(arguments, generation.gpu_target())
        assert tile is not None
        _compile_tiles("sm100", launch, arguments, [(name, tile)])


@lowers("sm90")
@pytest.mark.parametrize("name", GATHERED_ON_A_B200)
def test_an_h100s_gathered_launch_certifies_its_tile_at_its_first_compile(name):
    """The B200's gathered launches certified on a compile-only H100 as a run takes them: each at its first
    compile, nothing spilling, its producer at setmaxnreg's least, as its warpgroup MMA's consumers hold
    their accumulators in registers (`producers.started`): at its entry share the producer left them too few,
    which spilled, and the kernel gradient certified only at a later compile."""
    from dew.nn.kernels.generation import compile_only_gpus

    launch, arguments = _gathered_on_a_b200(name)
    [device] = compile_only_gpus("sm90", 1)
    with refusals.scope(), generation.assumed("sm90"), refusals.certifying(device):
        before = len(report.certifications())
        tile = launch.taken(arguments)
        certified = report.certifications()[before:]
    assert tile.producers.of(launch.KERNEL) is None, tile
    assert len(certified) == 1, [(each.config, [b.spills for b in each.refused]) for each in certified]
    assert not certified[-1].refused


@COMPILES_ON_CPU
def test_a_b200s_dense_kernel_gradient_runs_no_rewriting_role():
    """The 4B's up projection's dense kernel gradient (24,576 rows of 2560 by 9216, fp32) on a compile-only
    B200 derives a tile legal for its call (a pair's among its candidates, `mosaic_sm100.PAIR`), and its
    kernel runs the threads its planning prices for a stage read as loaded
    (`grouped_matmul._Mosaic.unstaged`): its producer's and its derived tile's consumers' warpgroups
    (`.maxntid`), no further warpgroup rewriting each step (an extra rewriting warpgroup issued many times
    cuBLAS's instructions in that role's predicated LDSM, PRMT and SEL), compiled within its resources."""
    import kernel_compile as kc

    from dew.nn.kernels import gemm

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    operands = (bf16((24576, 2560)), bf16((24576, 9216)))

    def kernel_gradient(x, dy):
        # At the default precision, a step's: no promoted sums (`templates.product.promoted`).
        return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32, precision=jax.lax.Precision.DEFAULT)

    # The launch's tile as this process traces it (its selection's), its kernel's threads as its compile's
    # records state them, wherever the compile ran (`kernel_compile.compiled_apart`).
    with generation.chosen(grouped_matmul="mosaic"), generation.assumed("sm100"), tuning.seen() as seen:
        jax.jit(kernel_gradient).trace(*operands)
        target = generation.gpu_target()
        assert seen and all(observed.op.legal(observed.arguments, observed.config, target)
                            for observed in seen), seen
    # A warpgroup's 128 threads for each consumer the derivation chose and the producer's, none rewriting.
    planned = {128 * (observed.config.warpgroups + 1) for observed in seen}
    with generation.chosen(grouped_matmul="mosaic"):
        found = kc.compile_mosaic_kernels([support.KernelCase("up kernel gradient",
                                                              lambda: (kernel_gradient, operands))], "sm100")
    threads = {kernel["threads"] for record in found for kernel in record.get("kernels", [])}
    assert threads == planned, (threads, planned)
    failed = kc.mosaic_failures(found)
    assert not failed, "\n".join(failed)


def _contract_cases(generation_name: str, form: str | None = None) -> dict:
    """For each form and consumer count keep the first legal tile, under this gate's refusals."""
    contract = _family_forms(generation_name)
    pending = set(contract if form is None else {form} & contract)
    found = {}
    for shape in GEMM_SHAPES:
        if not pending:
            break
        for name, launch, ba, tile, target in _derived_calls(generation_name, shape, pending):
            for consumers, legal in _consumer_tiles(launch, ba, tile, target):
                if (name, consumers) not in found:
                    label = f"{name} x{consumers} {legal}"
                    found[name, consumers] = legal, _pinned(label, launch, ba, legal)
            family = pricing.family_of(tile, jnp.bfloat16)
            if all((name, n) in found for n in _contract_consumers(family)):
                pending.remove(name)
    return found


@functools.cache
def _family_forms(generation_name: str) -> set[str]:
    """The forms a generation's most capable bundle emits (`_emitted_forms`): its family contract's."""
    return _emitted_forms(bundles.of(generation_name, jnp.bfloat16))


@pytest.mark.parametrize("generation_name", generations(*gate_generations()))
def test_each_family_emits_every_launch_form_at_each_consumer_count(generation_name):
    """The whole contract a Mosaic GPU Family bundle offers its templates is present: every launch form it
    emits (`_emitted_forms`: plain and transposed right operands, 16-bit and fp32 stores, fixed and streamed
    side vectors and tiles, several outputs, the running sum) at one consumer and at the cooperative count
    its family runs (`_contract_consumers`, `_contract_cases`), each form among those the compile gate
    compiles for the generation, where its contract compiles beside its picks. A form's consumers are those
    of the family its launch derives on (a B200's GEMM forms tcgen05's, one consumer, where its contract
    bundle, mma.sync's fed rings, takes two)."""
    family = bundles.of(generation_name, jnp.bfloat16)
    assert family is not None
    # Every contract form is compiled beside the gate's picks (`test_each_gemm_mainloop_compiles_...`).
    assert generation_name in gate_generations(stated=True)
    gated = _family_forms(generation_name) if _family_first(generation_name) else set(PLAIN_GATE_FORMS)
    assert _family_forms(generation_name) & gated <= _gate_forms(generation_name)
    cases = _contract_cases(generation_name)
    launched = {name: pricing.family_of(tile, jnp.bfloat16) for (name, _), (tile, _) in cases.items()}
    assert set(launched) == _emitted_forms(family), sorted(_emitted_forms(family) ^ set(launched))
    expected = {(form, count) for form, emitting in launched.items()
                for count in _contract_consumers(emitting)}
    got = set(cases)
    assert got == expected, (sorted(expected - got), sorted(got - expected))


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("tpu", sorted(TPU_TOPOLOGIES))
def test_a_compile_only_tpu_is_its_generations_target_and_holds_its_stated_vmem(tpu):
    """Each TPU generation Dew states a compile-only topology of (`GpuTarget.compile_topology`): libtpu's
    devices of it resolve to that generation's target, a TPU's (a TPU7x's kind, 'TPU7x', among them), and its
    stated VMEM is what libtpu holds a Mosaic kernel to: pipelined blocks within its scoped limit compile and
    past it are refused, a scratch within its VMEM compiles and past it is refused (row 9026)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_tpus

    device = compile_only_tpus(TPU_TOPOLOGIES[tpu])[0]
    target = generation.gpu_target(device.device_kind)
    assert (target.generation, targets.tpu(target)) == (tpu, True), device.device_kind
    placed = NamedSharding(Mesh(np.array([device]), ("x",)), PartitionSpec())

    def compiles(rows: int, **options) -> bool:
        scratch = options.pop("scratch", None)

        def kernel(x_ref, o_ref, *scratches):
            for held in scratches:
                held[...] = jnp.zeros(held.shape, held.dtype)
            o_ref[...] = x_ref[...] + sum(jnp.sum(held[...], axis=0, keepdims=True) for held in scratches)

        shape = (8, 128) if scratch else (rows, 128)
        call = pl.pallas_call(
            kernel, out_shape=jax.ShapeDtypeStruct(shape, jnp.float32),
            scratch_shapes=[pltpu.VMEM((scratch, 128), jnp.float32)] if scratch else [],
            **({} if scratch else {"grid": (1,), "in_specs": [pl.BlockSpec(shape, lambda i: (0, 0))],
                                   "out_specs": pl.BlockSpec(shape, lambda i: (0, 0))}),
            compiler_params=pltpu.CompilerParams(**options))
        operand = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=placed)
        try:
            jax.jit(call).trace(operand).lower(lowering_platforms=("tpu",)).compile()
        except jax.errors.JaxRuntimeError:
            return False
        return True

    # A block's pipeline holds two buffers of it in the scoped limit: 0.8 and 1.5 of it held.
    row_bytes = 128 * 4
    assert compiles(int(0.4 * target.scoped_vmem) // row_bytes)
    assert not compiles(int(0.75 * target.scoped_vmem) // row_bytes)
    unbounded = {"vmem_limit_bytes": 4 * 2 ** 30}
    assert compiles(0, scratch=(target.vmem_bytes - 8 * 2 ** 20) // row_bytes, **unbounded)
    assert not compiles(0, scratch=(target.vmem_bytes + 2 * 2 ** 20) // row_bytes, **unbounded)


TPU_STATED = {f"{tpu} {name} {role}": (tpu, role, depth, width, None, None)
              for tpu in ("v5e", "v6e")
              for name, (depth, width) in (("up", (2560, 9216)), ("down", (9216, 2560)))
              for role in ("forward", "kernel gradient")}
TPU_STATED["v6e down kernel gradient at 1152 x 1280 x 512"] = (
    "v6e", "kernel gradient", 9216, 2560, tiling.Tiles(1152, 1280, 512, 2, 1, family="mxu"), None)
TPU_STATED["v6e grouped kernel gradient at 512 x 512 x 1024"] = (
    "v6e", "kernel gradient", 2560, 9216, tiling.Tiles(512, 512, 1024, 2, 1, family="mxu"),
    (1000, 3000, 2500, 1692))
TPU_STATED["v5e up kernel gradient at 640 x 1024 x 1024"] = (
    "v5e", "kernel gradient", 2560, 9216, tiling.Tiles(640, 1024, 1024, 2, 1, family="mxu"), None)
TPU_STATED["v5e square forward"] = ("v5e", "forward", 4096, 4096, None, None)
TPU_STATED["v5e square kernel gradient"] = ("v5e", "kernel gradient", 4096, 4096, None, None)
"""Qwen3.5-4B's up and down projections at 8192 tokens on a TPU v5e and v6e, forward and kernel gradient, at
the tile each derives, the down projection's kernel gradient at the 1152 x 1280 x 512 tile it held past a
v6e's scoped VMEM (row 14248), and the up projection's kernel gradient over four groups whose boundaries
fall within 1024-row steps at 512 x 512 x 1024, whose neighbours' rows its boundary steps zero, past
its statement selected whole (row 14327); the up projection's kernel gradient on a v5e at 640 x 1024 x 1024,
past XLA's default scoped VMEM (`targets.GpuTarget.kernel_vmem`); a 4096-wide square projection's forward
on a v5e, whose derived
1024-deep tile held more than it stated, and its kernel gradient, whose left block the launch reads
transposed (row 10152); a dense case's groups None."""


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("case", list(TPU_STATED))
def test_a_tpu_gemm_tile_compiles_within_the_vmem_its_derivation_states(case):
    """A TPU GEMM's tile (`TPU_STATED`) states scoped VMEM within its core's budget (`targets.shared_budget`)
    and compiles for a compile-only TPU with libtpu's scoped VMEM limited to what it states (`staged_bytes`),
    the limit its launch's kernel states past XLA's default (`mosaic_tpu.VmemRings.kernel`): its accumulators
    held in VMEM in
    place and its tiles stored with no tile-sized value beside them (`mosaic_tpu.VALUES`). Carried, a v5e's
    1024 x 1024 x 512 product held more than it stated and so did the v6e's down projection's kernel
    gradient at 1152 x 1280 x 512 (rows 10152, 14248, 14318); its outputs staged once where every store is a
    whole tile (`allocations.stores_whole`), and a grouped kernel gradient's boundary steps zeroing their
    neighbours' rows a slab at a time (row 14327)."""
    from jax.sharding import Mesh, make_single_device_sharding

    from dew.nn.kernels.generation import compile_only_tpus

    tpu, role, depth, width, pinned, groups = TPU_STATED[case]
    device = compile_only_tpus(TPU_TOPOLOGIES[tpu])[0]
    placed = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16,
                               sharding=make_single_device_sharding(device))
    dense = groups is None
    group_sizes = (8192,) if dense else groups
    sizes = jax.ShapeDtypeStruct((len(group_sizes),), jnp.int32)
    gradient = role == "kernel gradient"
    args = (placed((8192, depth)), placed((8192, width) if gradient else (1, depth, width)))
    launch = grouped_matmul.MosaicTgmm() if gradient else grouped_matmul.MosaicGmm()
    with generation.assumed(tpu):
        target = generation.gpu_target()
        options = {"out_dtype": "float32"} if gradient else {"out_dtype": "bfloat16", "trans_rhs": False}
        bound = launch.bind(*args, sizes, interpret=False, dense=dense, **options)
        tile = pinned or launch.derived(bound, target)
        stated = launch.staged_bytes(bound, tile, target)
        assert stated <= targets.shared_budget(target) and launch.legal(bound, tile, target), (tile, stated)

        def gemm(x, y):
            group = jnp.asarray(group_sizes, jnp.int32)
            if gradient:
                return mosaic_tgmm.tgmm(x, y, group, tiles=tile, out_dtype=jnp.float32, multiprocessors=1,
                                       dense=dense)
            return mosaic_gpu.gmm(x, y, group, tiles=tile, transpose_rhs=False, out_dtype=jnp.bfloat16,
                                  multiprocessors=1, dense=dense)

        with jax.set_mesh(Mesh(np.array([device]), ("data",))):
            lowered = jax.jit(gemm).trace(*args).lower(lowering_platforms=("tpu",))
    lowered.compile(compiler_options={"xla_tpu_scoped_vmem_limit_kib": str(-(-stated // 1024))})


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_a_tpu_kernel_states_its_vmem_limit_where_its_tile_passes_xlas_default():
    """A TPU launch's kernel states its VMEM limit (`CompilerParams.vmem_limit_bytes`) where its tile's
    statement passes XLA's default scoped VMEM, at no less than the statement and within the core's VMEM, and
    compiles there for a compile-only v5e with XLA's default left as it is; a tile within the default states
    none, so it compiles as a kernel stating none: Qwen3.5-4B's up projection's kernel gradient at 512 x 1024
    x 512 and at 640 x 1024 x 1024 (`TPU_STATED`)."""
    from kernel_compile import compile_tpu_kernels, trace_tpu_case

    from dew.nn import programs

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    args = (bf16((8192, 2560)), bf16((8192, 9216)), jax.ShapeDtypeStruct((1,), jnp.int32))
    launch = grouped_matmul.MosaicTgmm()
    for tile, past in ((tiling.Tiles(512, 1024, 512, 2, 1, family="mxu"), False),
                       (tiling.Tiles(640, 1024, 1024, 2, 1, family="mxu"), True)):
        with generation.assumed("v5e"):
            target = generation.gpu_target()
            stated = launch.staged_bytes(launch.bind(*args, interpret=False, dense=True, out_dtype="float32"),
                                         tile, target)
        assert (stated > target.scoped_vmem) == past, (tile, stated)
        configured = functools.partial(launch.replace(config=tile), interpret=False, dense=True,
                                       out_dtype="float32")
        traced = trace_tpu_case(configured, args, "v5e")
        limits = [equation.params["compiler_params"].vmem_limit_bytes
                  for equation in programs.equations(traced.jaxpr.jaxpr)
                  if programs.opaque(equation) and "compiler_params" in equation.params]
        assert limits, tile
        if past:
            assert all(stated <= limit <= target.vmem_bytes for limit in limits), (tile, stated, limits)
        else:
            assert limits == [None] * len(limits), (tile, limits)
        case = support.KernelCase(f"kernel gradient {tile}", lambda configured=configured: (configured, args))
        found = compile_tpu_kernels([case], "v5e")
        assert not [record["error"] for record in found if "error" in record], found


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("tpu", sorted(TPU_TOPOLOGIES))
def test_each_gemm_tpu_mainloop_compiles_at_its_picks_with_libtpu(tpu):
    """The GEMM template's launches on a TPU core (the MXU's bundle: `MosaicGmm` forward and input gradient,
    `MosaicTgmm`), at the tile each derives from the TPU's facts (its scoped VMEM a measurement's), compiled
    by libtpu for a compile-only TPU of each generation Dew states a topology of
    (`GpuTarget.compile_topology`, a v5p's and a TPU7x's among them, row 9026) on this CPU."""
    from kernel_compile import compile_tpu_kernels

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    # A Qwen3 MoE gate-up's widths, rows a few tiles a group.
    rows, depth, width, groups = 4096, 2048, 1536, 8
    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    calls = [("forward", grouped_matmul.MosaicGmm(),
              (bf16((rows, depth)), bf16((groups, depth, width)), sizes),
              {"out_dtype": "bfloat16", "trans_rhs": False}),
             ("input gradient", grouped_matmul.MosaicGmm(),
              (bf16((rows, width)), bf16((groups, depth, width)), sizes),
              {"out_dtype": "bfloat16", "trans_rhs": True}),
             ("kernel gradient", grouped_matmul.MosaicTgmm(),
              (bf16((rows, depth)), bf16((rows, width)), sizes), {"out_dtype": "bfloat16"})]
    cases, taken = [], set()
    with generation.assumed(tpu):
        target = generation.gpu_target()
        for name, launch, args, options in calls:
            ba = launch.bind(*args, interpret=False, **options)
            if (config := launch.eligible_tile(ba, target)) is None:
                continue
            configured = functools.partial(launch.replace(config=config), interpret=False, **options)
            taken.add(name)
            cases.append(support.KernelCase(f"{name} {config}",
                                            lambda configured=configured, args=args: (configured, args)))
    forms = {"forward", "input gradient", "kernel gradient"}
    assert taken == forms
    found = compile_tpu_kernels(cases, tpu)
    failed = [f"{record['name']}: {record['error']}" for record in found if "error" in record]
    assert not failed, "\n".join(failed)


@pytest.mark.parametrize("generation_name", generations("sm80"))
def test_a_program_that_launches_no_triton_kernel_gives_no_evidence(generation_name):
    """A case whose program XLA compiles without a Triton kernel (an elementwise op, XLA's own fusion)
    states no kernel's shared bytes: the gate fails it, never reading the missing launch as none used
    (row 1381)."""
    operand = jax.ShapeDtypeStruct((8,), jnp.float32)
    case = support.KernelCase("no Triton kernel", lambda: (lambda x: x * 2, (operand,)))
    assert failures(compile_kernels([case], generation_name))


ROUTED_ROWS, ROUTED_DEPTH, ROUTED_WIDTH = 256, 512, 256
"""A dense projection's rows, depth and width, its rows split over a route test's two devices."""


def _gpt_oss_projected():
    """gpt-oss-120b's expert projection (2880 wide and deep, four experts' rows) forward and backward through
    the GEMM template, its launch named, the gradient in both operands."""
    from dew.nn.kernels import gemm

    def step(x, w, sizes):
        def projected(x, w):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

        with generation.chosen(grouped_matmul="mosaic"):
            return jax.grad(projected, argnums=(0, 1))(x, w)

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    return step, (shaped((512, 2880)), shaped((4, 2880, 2880)), jax.ShapeDtypeStruct((4,), jnp.int32))


@COMPILES_ON_CPU
@lowers("sm80")
def test_an_amperes_gemm_copies_its_blocks_promised_in_bounds():
    """An A100's GEMM, its forward and its gradients at the gate's tiles, issues each cp.async copy without a
    source size (`cp.async`'s `src-size`, a bounds check a transfer: its `nvvm.cp.async.shared.global`'s
    optional size operand): its launch extends every operand its blocks read past, so its specs promise
    their copies in bounds (`mosaic_sm80`'s `oob_fill_mode`), where a pipeline that checks a block sliced
    from a dynamically started view (the fork's zero-fill) would bound every transfer of the sm80 cells,
    unchanged at their pin otherwise. Read from each kernel's own lowered module, as its call lowers it,
    whatever compiled before it in the process."""
    import jax.experimental.mosaic.gpu as mgpu
    from jax.extend.mlir import ir
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_calls

    uncopied, bounded = [], []
    with refusals.scope():
        for form in ("forward", "input gradient", "kernel gradient"):
            cases = list(_gate_cases("sm80", form))
            assert any(case.required for case in cases), form
            for case in cases:
                fn, specs = case.call()
                copies = 0
                for call in kernel_calls(lowered_for(fn, specs, "sm80"), unrun=True):
                    if call.kind != "mosaic_gpu":
                        continue
                    module = mgpu.deserialized(call.ir)
                    found: list[bool] = []

                    def visit(operation, found=found):
                        # Each copy, whether it states its bounds (an operand past its two addresses).
                        if operation.name == "nvvm.cp.async.shared.global":
                            found.append(len(operation.operands) > 2)
                        return ir.WalkResult.ADVANCE

                    with module.context:
                        module.operation.walk(visit, ir.WalkOrder.PRE_ORDER)
                    copies += len(found)
                    bounded += [(case.name, call.name)] * sum(found)
                if case.required and not copies:
                    uncopied.append(case.name)
    assert not uncopied, uncopied[:4]
    assert not bounded, bounded[:4]


@COMPILES_ON_CPU
@lowers("sm80")
def test_an_amperes_dense_product_compiles_its_tile_within_its_registers():
    """Llama-3-8B's down projection forward on a compile-only A100, 8192 tokens, the template named: the tile
    its launch takes compiles by Mosaic and ptxas within the registers its model prices, spilling nothing
    (`mosaic_failures`), its last wave's merge priced only where its registers hold it (row 5271)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    rows, weights = bf16((8192, 14336)), bf16((14336, 4096))
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(lambda x, w: gemm.gemm(x, w, None, out_dtype=jnp.bfloat16), rows, weights)
    [(tile, ba)] = [(observed.config, observed.arguments) for observed in launches]
    with generation.assumed("sm80"):
        model = _model(ba.op, ba, tile)
    case = support.KernelCase(f"llama-3-8b down forward {tile}", lambda: ba.op.lowering(ba, tile),
                              {"dew_gmm": model})
    found = compile_mosaic_kernels([case], "sm80")
    assert found and all(record.get("kernels") for record in found), found
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
def test_a_consumer_fed_dense_kernel_gradient_compiles_its_derived_tile_within_its_registers():
    """The compile gate's dense kernel gradient on a compile-only RTX PRO 6000 (mma.sync.fed, two consumers),
    the 4B's up projection's and a decode step's down: the tile its launch derives compiles as derived, its
    walk's stated steps holding the next step's right block within its model, no spill for certification to
    step down from (`mosaic_failures`)."""
    for shape in ("llama up", "deepseek-v3 decode down"):
        [(_, launch, ba, tile, _)] = list(_derived_calls("sm120", shape, {"dense kernel gradient"}))
        _compile_tiles("sm120", launch, ba, [(f"{shape} dense kernel gradient {tile}", tile)])


def _blockwise_projected():
    """A blockwise-scaled FP8 MoE projection (`gemm.blockwise_fp8_product`, DeepSeek-V3's 1 x 128 rows and
    128 x 128 weight blocks, eight experts) through the template named."""
    from dew.nn.kernels import gemm

    def product(rows, matrices, sizes, row_scales, column_scales):
        with generation.chosen(blockwise_fp8="mosaic"):
            return gemm.blockwise_fp8_product(rows, matrices, sizes, row_scales, column_scales,
                                              out_dtype=jnp.bfloat16)

    fp8 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float8_e4m3fn)
    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    return product, (fp8((4096, 2048)), fp8((8, 768, 2048)), jax.ShapeDtypeStruct((8,), jnp.int32),
                     f32((16, 4096)), f32((8, 16, 6)))


def _nvfp4_projected(rows: int, named: str | None, depth: int = 4096, width: int = 14336):
    """Use the deployed packed operand, including its static form, without allocating the full matrix."""
    from dew.nn.kernels import formats

    shape = jax.ShapeDtypeStruct
    matrix = jax.eval_shape(formats.NvFp4.of, shape((depth, width), jnp.float32),
                            shape((depth // 16, width), jnp.float8_e4m3fn), 1.0)

    def product(lhs, matrix):
        with generation.chosen(**({} if named is None else {"nvfp4": named})):
            return gemm.nvfp4_product(lhs, matrix, out_dtype=jnp.bfloat16)

    return product, (shape((rows, depth), jnp.bfloat16), matrix)


@pytest.mark.parametrize("rows", [1, 16, 64])
@pytest.mark.parametrize(("depth", "width"), [(4096, 4096), (4096, 14336), (14336, 4096)],
                         ids=["q/o", "up", "down"])
def test_a_hoppers_nvfp4_decode_tile_bands_its_columns_and_stages_unrestaged(depth, width, rows):
    """Llama-3-8B's NVFP4 projections at a decode step's rows on an H100, the selector's packed launch
    (traced, `tuning.seen`): at 64 rows, which no swap takes (a role's rows), its tile's planar snake bands
    every column tile a wave reaches (its one row tile spanned, `resources.band`: 64 column tiles a band at
    q/o and down, 128 of up's 224), as the parent of row 5874 did where the balanced band of 8 measured
    slower; at 1 and 16 rows, its swapped call's derived tile (`_swapped_tile`: warpgroup MMA's fed ring)
    keeps its outputs unrestaged at every height (`_swapped_tiles`), which measured slower restaged to four
    stages at (32, 1)."""
    product, operands = _nvfp4_projected(rows, None, depth, width)
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        with tuning.seen() as launches:
            jax.eval_shape(product, *operands)
        packed = [(observed.op, observed.config, observed.arguments) for observed in launches
                  if isinstance(observed.op, grouped_quantized.MosaicPackedGmm)]
        assert packed, launches
        for op, config, ba in packed:
            assert isinstance(config, tiling.Tiles), config
            swapped = op._swapped_tiles(ba, target)
            if rows == 64:
                columns = width // config.block_n
                assert not swapped and not config.swapped, config
                assert config.grid_block_n == 1 << (min(columns, 132).bit_length() - 1), config
            else:
                assert swapped and all(tile.staging is None for tile in swapped), swapped


@pytest.mark.parametrize(("generation_name", "family", "cluster", "searched", "walked", "width", "band"), [
    ("sm100", "tcgen05.pair", 2, 256, 256, 3072, 8), ("sm90", "wgmma", 1, 256, 1, 131072, 128)],
    ids=["pair's columns", "walked rows"])
def test_a_bands_columns_are_its_clusters_and_its_rows_the_walked_ones(generation_name, family, cluster,
                                                                      searched, walked, width, band):
    """A derived tile's band (`derivation._shaped`, `resources.band`) over one row tile: a B200 pair's
    128 x 128 CTAs hold 256 columns a tile (`pricing.tile_columns`), so 3072 columns are 12 column tiles and
    the band 8 (not 16 of 24 counted a CTA's, a walk of one remainder); a call whose
    tiles are searched at rows aligned up (`linear_ce`'s 256 for one row) bands the rows its launch walks,
    one row tile, every column tile its wave reaches (128, not 32 of four searched row tiles)."""
    from dew.nn.kernels.templates.gemm import derivation

    with generation.assumed(generation_name):
        target = generation.gpu_target()
        layout = pricing.family_of(tiling.Tiles(128, 128, 64, 2, 1, cluster=cluster, family=family),
                                   jnp.bfloat16, target)
        side = 128 if cluster > 1 else 64
        tile = derivation._shaped(layout, side, side, 64, consumers=1, programs=1, rows=searched, width=width,
                                  multiprocessors=target.multiprocessors, grouped=False, walked=walked)
    assert tile.grid_block_n == band, tile


def _gathered_projection(*, gradient=False):
    """A gathered gate/up pair and the pullback of one projection scattered into its slots."""
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tokens, matrix = shaped((1024, 2048)), shaped((8, 2048, 768))
    slots = jax.ShapeDtypeStruct((2048,), jnp.int32)
    sizes = jnp.full((8,), 256, jnp.int32)

    def paired(x, table, gate, up):
        return jnp.stack(gemm.gemm(x, gate, sizes, out_dtype=jnp.bfloat16, out_dtypes=(jnp.bfloat16,) * 2,
                                   paired=up, gather=table))

    def pulled(x, table, scatter, w, cotangent):
        def project(x, w):
            return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16, gather=table, scatter=scatter)
        return jax.vjp(project, x, w)[1](cotangent)

    if gradient:
        return pulled, (tokens, slots, slots, matrix, shaped((2048, 768)))
    return paired, (tokens, slots, matrix, matrix)


def _blockwise_gradient():
    """A blockwise-scaled FP8 MoE projection's kernel gradient (`gemm.blockwise_fp8_kernel_gradient`: 2048
    deep, 768 wide, eight experts of 4 to 12 whole 128-row blocks) through the template named."""
    from dew.nn.kernels import gemm

    def gradient(lhs_t, rhs_t, row_scales, column_scales):
        with generation.chosen(blockwise_fp8="mosaic"):
            return gemm.blockwise_fp8_kernel_gradient(lhs_t, rhs_t, jnp.asarray([4, 12, 8, 4, 4, 8, 8, 16]),
                                                      row_scales, column_scales, out_dtype=jnp.float32)

    fp8 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float8_e4m3fn)
    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    return gradient, (fp8((2048, 8192)), fp8((768, 8192)), f32((64, 2048)), f32((64, 768)))


MX_BLOCKS = {"experts": (4, 12, 8, 4, 4, 8, 8, 16), "dense": (64,)}
"""A block-scaled projection's groups' 128-row blocks (`_block_scaled`): an MoE layer's eight experts, or a
dense projection's one matrix over its 8192 rows."""


def _block_scaled(format_: str, blocks: tuple[int, ...]):
    """One native product with `blocks` of 128 rows a matrix, 2048 deep and 768 wide."""
    from mx_matrix import FORMATS

    choice, form, product, _ = FORMATS[format_]

    def run(rows, matrices):
        with generation.chosen(**{choice: "mosaic"}):
            return product(form.quantized(rows), form.quantized(matrices), jnp.asarray(blocks),
                           out_dtype=jnp.bfloat16)

    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    return run, (f32((128 * sum(blocks), 2048)), f32((len(blocks), 768, 2048)))


def test_block_scale_copies_overlap_only_the_steps_that_give_back_their_slots():
    """A wider scale box reduces copy count but cannot issue ahead of the operand rings."""
    from reference_error import assert_within_roundings

    target = targets.TARGETS["sm103"]
    fixed = 1e-6
    clocks = dataclasses.replace(target.clocks, copy=(fixed, fixed / 65536))
    slower = target.replace(clocked={**target.clocked, target.device_kind: clocks})
    product, args = _block_scaled("nvfp4", (4,))
    with generation.assumed("sm103"), tuning.seen() as seen:
        jax.eval_shape(product, *args)
        [(op, ba)] = [(c.op, c.arguments) for c in seen if isinstance(c.op, grouped_quantized.MosaicMxGmm)]
        narrow = tiling.Tiles(128, 128, 256, 2, 1, family="tcgen05")
        deeper = dataclasses.replace(narrow, stages=3)
        spanned = dataclasses.replace(narrow, scale_span=4)
        fourth = dataclasses.replace(narrow, stages=4)
        for tile in (narrow, deeper, spanned, fourth):
            assert op.takes(ba, tile, slower)
        # FP4 stages two codes a byte. Every legal slot is visible to the planner.
        family = op.launch_family(ba, fourth, slower)
        plan = resources.plan([op.launch_of(ba, fourth, slower)], family, slower, programs=1)
        assert plan is not None and plan[0].stages >= fourth.stages
        steps = []
        for tile in (narrow, deeper, spanned):
            walk = op._priced(ba, tile, slower)
            assert walk is not None
            steps.append(walk.step_seconds)
        # Saturate the producer. Four times the scale bytes on one in four
        # steps keeps the same mean. Only the third operand slot doubles the lead.
        assert steps[2] == steps[0] == 2 * steps[1]
        assert op._walk_seconds(ba, deeper, slower) < op._walk_seconds(ba, spanned, slower)
        # Place the ordinary transfer under the product while exposing the
        # wider box. Its excess shows up only at the two box boundaries.
        codes = (narrow.block_m + narrow.block_n) * narrow.block_k // 2
        scales = codes // 8  # one scale per sixteen FP4 codes
        floor = op._priced_step(ba, narrow, slower, placed=False)[1]
        assert floor is not None
        per_byte = floor / (codes + scales)
        clocks = dataclasses.replace(target.clocks, copy=(0.0, per_byte))
        crossing = target.replace(clocked={**target.clocked, target.device_kind: clocks})
        ordinary = op._priced_step(ba, narrow, crossing)[1]
        peaked = op._priced_step(ba, spanned, crossing)[1]
        assert peaked is not None and ordinary is not None and peaked > ordinary
        # Rate, box transfer and the two weighted contributions round independently.
        expected = ordinary + scales * per_byte * (1 - 1 / spanned.scale_span)
        assert_within_roundings(peaked, expected, roundings=4, dtype=np.float64)


def _projection(name, call, operands, *launches, weights=None):
    """A replicated projection. When the experts must stay whole, check the shard they actually read."""
    from kernel_compile import Expected

    expected = Expected(axes=(("data", 1),), specs=(None,) * operands, launches=frozenset(launches),
                        shards={} if weights is None else {"dew_gmm": weights})
    return support.KernelCase(name, call, expected=expected)


def _nvfp4(rows, named=None):
    return _projection(f"nvfp4 {rows} rows", functools.partial(_nvfp4_projected, rows, named), 2, "dew_gmm")


GATHERED = (
    _projection("gathered projection", _gathered_projection, 4, "dew_gmm"),
    _projection("gathered projection gradient", functools.partial(_gathered_projection, gradient=True),
                5, "dew_tgmm"),
)
MX = tuple(_projection(f"mx {name} projection", functools.partial(_block_scaled, "mxfp8", blocks), 2,
                       "dew_gmm") for name, blocks in MX_BLOCKS.items())


@pytest.mark.parametrize(("target", "cases"), [
    pytest.param("sm80", (
        _projection("gpt-oss projection", _gpt_oss_projected, 3, "dew_gmm", "dew_tgmm",
                    weights=(4, 2880, 2880)),
        _nvfp4(64, "packed"), _nvfp4(16),
    ), id="sm80", marks=COMPILES_ON_CPU),
    pytest.param("sm90", (
        _projection("blockwise fp8", _blockwise_projected, 5, "dew_gmm", weights=(8, 768, 2048)),
    ), id="sm90-fp8", marks=COMPILES_ON_CPU),
    pytest.param("sm90", (
        _nvfp4(16), _nvfp4(4096, "packed"), *GATHERED,
        _projection("blockwise fp8 gradient", _blockwise_gradient, 4, "dew_tgmm"),
    ), id="sm90"),
    pytest.param("sm100", (
        *GATHERED, *MX, _projection("nvfp4 projection", functools.partial(
            _block_scaled, "nvfp4", MX_BLOCKS["experts"]), 2, "dew_gmm"),
    ), id="sm100"),
    pytest.param("sm103", MX, id="sm103"),
])
def test_compiled_projections_launch_their_products_and_gradients(target, cases):
    """Read all the target's routes from the same compile gate. Check each CUDA build separately,
    including the automatic decode routes and the named packed prefill and block-scaled projections."""
    from kernel_compile import compile_mosaic_kernels, route_failures

    assert route_failures(cases, compile_mosaic_kernels(cases, target)) == []



@pytest.mark.parametrize("platform", ["sm100", "sm103"])
def test_block_scaled_steps_charge_the_emitted_instruction_lengths(platform):
    """Four K64s or K96+K96+K64 cover one E2M1 tile. Only the tensor time changes."""
    from kernel_compile import _device, compiling_for
    from reference_error import assert_within_roundings

    from dew._rime import facts as cost
    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    with compiling_for(platform, _device(platform)):
        rates = cost.rates(generation.gpu_target(), device=False)
        assert rates.tensor is not None
        for choice in ("nvfp4", "mxfp8"):
            run, args = _block_scaled(choice, (2,))
            body = jax.make_jaxpr(run)(*args).jaxpr
            # The product's launch: the one native kernel stating FLOPs (its quantize launch, a row launch,
            # states none, or no cost at all).
            [kernel] = [eqn for eqn in programs.equations(body) if eqn.primitive in programs.NATIVE_KERNELS
                        and (estimate := eqn.params.get("cost_estimate")) is not None and estimate.flops]
            flops = 2 * 256 * 2048 * 768
            assert kernel.params["cost_estimate"].flops == flops
            work = emission.work_of(kernel)
            assert work is not None
            if choice == "mxfp8":
                assert work.fp8_flops == flops
            else:
                wide = 3 * flops / 4 if platform == "sm103" else 0
                assert work.nvfp4_flops == flops - wide
                assert work.nvfp4_k96_flops == wide
                # The clock cap, two mode rates, division by each, their sum and the reciprocal.
                expected = rates.tensor * (16 / 3 if wide else 4)
                measured = [cost.units(work, rates)[0].tensor,
                            *(pricing._tensor_rate(rates, jnp.float4_e2m1fn, k) for k in (256, 128))]
                assert_within_roundings(measured, [flops / expected, expected, rates.tensor * 4],
                                        roundings=7, dtype=np.float64)


def test_each_triton_call_needs_a_launch_of_its_own():
    """A program's Triton calls, one named as another begins and one made twice, compiled for a compile-only
    A100: with every custom kernel its executable launches (`assembled.launched_kernels`), the gate reads
    their shared bytes; without one of the two `probe` launches, or without `probe_headroom`'s, it has no
    evidence (row 1381), where matching a launch by a name's prefix took one launch for both calls."""
    from kernel_compile import _compiled, triton_evidence, triton_kernel

    def program(x):
        def call(name, operand):
            return triton_kernel(lambda row: row * 2, x, name)(operand)
        return call("probe", call("probe_headroom", call("probe", x)) + 1)

    operand = jax.ShapeDtypeStruct((16, 128), jnp.float32)
    compiled = _compiled(support.KernelCase("probe", lambda: (program, (operand,))), "sm80", {})
    assert compiled is not None
    launched, calls = compiled
    assert calls == {"probe": 2, "probe_headroom": 1}
    assert "shared" in triton_evidence(calls, launched)
    for said in ("probe", "probe_headroom"):
        dropped = next(index for index, (name, _) in enumerate(launched) if name == said)
        without = launched[:dropped] + launched[dropped + 1:]
        evidence = triton_evidence(calls, without)
        # Refused, naming the call whose launch is gone, and no other.
        assert "shared" not in evidence and said in evidence["error"].split()
        assert ({"probe", "probe_headroom"} - {said}).isdisjoint(evidence["error"].split())


def test_records_a_failed_process_of_their_own_wrote_are_refused():
    """A test whose Mosaic GPU modules this process compiled before its gate, printing no PTX of them, runs
    again in a pytest process of its own (`kernel_compile.compiled_apart`), whose records are written before
    its own checks and teardown: a test that wrote them there and then failed gives none (row 1877)."""
    import apart_records
    from kernel_compile import compiled_apart

    test = os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]
    if apart_records.RECORDS in os.environ:
        apart_records.written(Path(os.environ[apart_records.RECORDS]), test, 0, [])
        pytest.fail("this test failed after it wrote its records, as a failed teardown does")
    with pytest.raises(RuntimeError):
        compiled_apart(test, 0)


def _scratch_estimate(size=1024):
    """A body's scratch as its lowering states it (`lowered_reads.MosaicLaunch`): `size` shared bytes, no
    tensor memory."""
    return size, 0


@COMPILES_ON_CPU
def test_the_resource_gate_refuses_spills_and_invalid_allocations():
    """Read complete, contradictory and incomplete reports through the compile gate."""
    from kernel_compile import inherited, mosaic_failures, reports

    within = {"kernel": "k", "unread": [], "shared": 1024, "tmem": 256, "registers": 168, "spilled": 0,
              "cap": 168}
    record = {"name": "case", "limit": 2048, "tmem_limit": 512, "kernels": [within]}
    assert not mosaic_failures([record])
    for past in ({"shared": 4096}, {"tmem": 513}, {"spilled": 40},
                 {"unread": ["shared bytes", "tensor memory columns"], "shared": None, "tmem": None}):
        assert mosaic_failures([{**record, "kernels": [{**within, **past}]}])
    for incomplete in ({"kernels": []}, {"shared": 4096}, {"uncertified": ["Oversized at Rows(1)"]}):
        assert mosaic_failures([{**record, **incomplete}])

    complete = _scratch_estimate()
    compiled = {"a": {"registers": 168, "spilled": 0}, "b": {"registers": 255, "spilled": 40}}
    binary = assembled.Binary("a", None, 168, 0, "mosaic_gpu", shared=1024)
    partial = reports({"a": complete, "c": (1024, None)},
                      [binary, dataclasses.replace(binary, kernel="b", registers=255, frame=40)])
    a, b, c = [inherited(dataclasses.asdict(held), compiled, "sm90") for held in partial]
    assert not a["unread"]
    assert set(b["unread"]) == {"shared bytes", "tensor memory columns"}
    assert set(c["unread"]) == {"shared bytes", "tensor memory columns", "binary", "registers", "spills"}
    assert len(mosaic_failures([{**record, "kernels": [{**each, "cap": 255} for each in (a, b, c)]}])) == 2
    for scratch, shared, evidence in ((1024, 512, None), (0, 512, None), (0, 512, 16), (0, 0, 16)):
        with pytest.raises(ValueError):
            reports({"a": _scratch_estimate(scratch)}, [dataclasses.replace(binary, shared=shared)],
                    allocated={"a": evidence})
    [missing] = reports({"a": complete}, [])
    unbound = inherited(dataclasses.asdict(missing), compiled, "sm90")
    assert "binary" in unbound["unread"] and mosaic_failures([{**record, "kernels": [unbound]}])


def test_a_kernel_no_ptx_covers_takes_its_binarys_figures_only_under_every_build_its_gpus_run(monkeypatch):
    """Only the entire toolchain can stand in for missing PTX. Retain losses on cache hits."""
    import kernel_compile as kc

    def judged(build, gpu, notes=()):
        monkeypatch.setattr(kc, "cuda_builds", lambda: [build])
        binary = assembled.Binary("a", None, 168, 0, "mosaic_gpu", shared=1024, notes=notes)
        [read] = kc.reports({"a": _scratch_estimate()}, [binary])
        return kc.inherited(dataclasses.asdict(read), {}, gpu)

    taken = judged("cuda13", "sm100")
    assert (taken["registers"], taken["spilled"]) == (168, 0) and not taken["unread"], taken
    for code in (assembled.IGNORED_RAISE, "C7512"):
        noted = judged("cuda13", "sm100", (assembled.AssemblerNote(code, "loss"),))
        run = {"name": "decode", "limit": 2048, "tmem_limit": 512, "kernels": [{**noted, "cap": 168}]}
        assert kc.mosaic_failures([run])
    for gpu in ("sm90", "sm100"):
        held = judged("cuda12", gpu)
        assert held["registers"] is None and {"registers", "spills"} <= set(held["unread"]), held


def test_the_resource_gate_refuses_two_kernels_of_one_name_and_launch():
    """Evidence of one kernel's name and launch from two kernels is one kernel's at most: two modules
    (`report.kernel_modules`) or two binaries (`reports`) of one raise."""
    from kernel_compile import reports

    from dew.nn.kernels.lowered import KernelCall, KernelsOfOneName

    calls = [KernelCall("mosaic_gpu", "k", b"", module, None, "0123456789") for module in ("aa", "bb")]
    assert report.kernel_modules(calls[:1]) == {"k__l0123456789": "aa"}
    with pytest.raises(KernelsOfOneName):
        report.kernel_modules(calls)
    binaries = [assembled.Binary("k", "0123456789", registers, 0, "mosaic_gpu") for registers in (168, 200)]
    assert len(reports({}, binaries[:1])) == 1
    with pytest.raises(ValueError):
        reports({}, binaries)


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
def test_splash_compiles_for_a_v5e_with_libtpu():
    """Dew's splash path, forward and backward, compiled by libtpu for a compile-only v5e on this CPU
    (tests/kernel_compile.py): within the v5e's scoped VMEM, as the blocks splash takes are sized
    (`dew.nn.kernels.splash.block_sizes`)."""
    from kernel_compile import compile_tpu_kernels

    from dew.nn.attention import scaled_dot_product_attention

    def call():
        def step(query, key, value):
            def loss(q, k, v):
                return jnp.sum(scaled_dot_product_attention(q, k, v, implementation="tpu", causal=True)
                               .astype(jnp.float32))
            return jax.grad(loss, argnums=(0, 1, 2))(query, key, value)

        shape = jax.ShapeDtypeStruct((1, 2048, 4, 128), jnp.float32)
        return step, (shape, shape, shape)

    found = compile_tpu_kernels([support.KernelCase("splash fp32", call)], "v5e")
    assert not [record for record in found if "error" in record], found


def _grouped_call(launch, *, width: int = 4096):
    """`launch` bound to a grouped GEMM of 8 experts' 2048 x `width` bf16 matrices over 4096 tokens."""
    x = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((8, 2048, width), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((8,), jnp.int32)
    return launch.bind(x, weights, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False)


class _Named(logging.Handler):
    """Captures compile watchdog lines naming `_unrun_kernels_program` until `wanted` arrive."""

    def __init__(self, wanted: int):
        super().__init__(logging.WARNING)
        self.lines: list[str] = []
        self.wanted, self.reached = wanted, threading.Event()

    def emit(self, record):
        if (line := record.getMessage()).startswith("XLA ") and "jit_stepped" in line:
            self.lines.append(line)
            if len(self.lines) >= self.wanted:
                self.reached.set()


@contextlib.contextmanager
def _watchdog_lines(wanted: int):
    """Attach `_Named(wanted)` to `dew.kernels` after any earlier watchdog exits."""
    _watcher_ended()
    handler, logger = _Named(wanted), logging.getLogger("dew.kernels")
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def _minutes_pass(monkeypatch):
    """Advance `compiling.time.monotonic` by 61 s per reading so watchdog intervals fire immediately."""
    readings = itertools.count(step=61.0)
    monkeypatch.setattr(compiling.time, "monotonic", lambda: next(readings))


def _watcher_ended():
    """Wait for the compile watchdog thread to exit after its last compile ends."""
    for thread in threading.enumerate():
        if thread.name == "dew-compiles-watched":
            thread.join(30)
            assert not thread.is_alive()


def _compile_held(monkeypatch, until: threading.Event) -> list[bool]:
    """Hold `jax.stages.Lowered.compile` until `until` fires, recording each wait outcome."""
    waited: list[bool] = []
    # A compile's result is the lowering it stands in for, the outcome its waits recorded beside it.
    monkeypatch.setattr(jax.stages.Lowered, "compile",
                        lambda lowered, *a, **kw: (waited.append(until.wait(30)), lowered)[1])
    return waited


def _unrun_kernels_program():
    """Lower an sm90 program containing an unreachable Pallas kernel inside a 0-trip `while_loop`."""
    from kernel_compile import triton_kernel

    shape = jax.ShapeDtypeStruct((128,), jnp.float32)
    unrun = jax.jit(triton_kernel(lambda row: row + 1, shape, "unrun_kernel"))
    double = jax.jit(triton_kernel(lambda row: row * 2, shape, "doubled"))
    minus = jax.jit(triton_kernel(lambda row: row - 1, shape, "decremented"))

    def stepped(x):
        initial = jax.lax.while_loop(lambda _: False, unrun, x)
        return jax.lax.fori_loop(0, 3, lambda i, row: jax.lax.cond(row[0] > i, double, minus, row), initial)

    return lowered_for(stepped, (shape,), "sm90")


def test_a_compile_that_runs_past_its_interval_is_named_each_interval_with_every_kernel_xla_compiles(
        monkeypatch):
    """`compiling.xla_compiled` logs each overdue interval with all XLA-compiled kernels (including unrun
    ones) and options, and logs nothing when a compile finishes within the interval (row 15392)."""
    from dew.nn.kernels.lowered import kernel_calls, kernel_launches, reached_calls

    lowered, options = _unrun_kernels_program(), {"xla_gpu_autotune_level": 0}
    compiled = kernel_calls(lowered, unrun=True)
    weighted = kernel_launches(lowered, unrun=True)
    assert compiled == [call for call, _ in weighted]
    assert {call.name for call in reached_calls(lowered)} == {"doubled", "decremented"}
    assert {call.name: count for call, count in weighted} == {
        "unrun_kernel": 0, "doubled": 0, "decremented": 3}
    with _watchdog_lines(2) as named:
        waited = _compile_held(monkeypatch, until=named.reached)
        with monkeypatch.context() as clock:
            _minutes_pass(clock)
            compiling.xla_compiled(lowered, options)
            _watcher_ended()
    with _watchdog_lines(1) as unnamed:
        compiling.xla_compiled(lowered, options)
        _watcher_ended()
    lines = named.lines
    assert waited == [True, True] and len(lines) >= 2
    assert all("unrun_kernel" in line and "xla_gpu_autotune_level" in line for line in lines), lines
    assert unnamed.lines == []


def test_a_watchdog_line_a_handler_holds_holds_no_compile(monkeypatch):
    """Watchdog logging runs outside the compile lock so a blocked log handler never stalls compiles
    (row 15783)."""
    class Held(logging.Handler):
        def __init__(self):
            super().__init__(logging.WARNING)
            self.holding, self.released = threading.Event(), threading.Event()

        def emit(self, record):
            if record.getMessage().startswith("XLA "):
                self.holding.set()
                self.released.wait(30)

    lowered, handler, logger = _unrun_kernels_program(), Held(), logging.getLogger("dew.kernels")
    first, another = (threading.Thread(target=compiling.xla_compiled, args=(lowered, None)) for _ in range(2))
    with _watchdog_lines(1):
        waited = _compile_held(monkeypatch, until=handler.holding)
        _minutes_pass(monkeypatch)
        logger.addHandler(handler)
        try:
            first.start()
            assert handler.holding.wait(30)
            first.join(10)
            another.start()
            another.join(10)
            held = first.is_alive() or another.is_alive()
        finally:
            handler.released.set()
            logger.removeHandler(handler)
        first.join(30)
        another.join(30)
        _watcher_ended()
    assert waited == [True, True] and not held


def test_a_compile_that_ends_as_the_watchdog_reads_its_program_is_never_named(monkeypatch):
    """A compile that finishes while the watchdog reads `Lowered.compiler_ir` outside the lock is never
    logged (row 15392)."""
    reading, ended, read = threading.Event(), threading.Event(), jax.stages.Lowered.compiler_ir

    def held(lowered, *args, **options):
        if threading.current_thread().name == "dew-compiles-watched":
            reading.set()
            ended.wait(30)
        return read(lowered, *args, **options)

    lowered = _unrun_kernels_program()
    with _watchdog_lines(1) as named:
        monkeypatch.setattr(jax.stages.Lowered, "compiler_ir", held)
        waited = _compile_held(monkeypatch, until=reading)
        _minutes_pass(monkeypatch)
        compiling.xla_compiled(lowered, None)
        ended.set()
        _watcher_ended()
    assert waited == [True] and named.lines == []


def test_a_price_is_keyed_by_the_environment_variables_dew_reads_alone(monkeypatch):
    """`options.price_context` and `trace_context` key only on `dew._environment.KEYED` (ignoring probe env
    vars and a store's location, keying on wide arithmetic and `DEW_LINEAGE`; rows 15720, 15733, 16555)."""
    from dew.nn.kernels import options

    for key in ("DEW_PROBE_PROFILE", "DEW_LINEAGE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DEW_WIDE_CPU_ARITHMETIC", "0")
    alone, traced = options.price_context(), options.trace_context()
    monkeypatch.setenv("DEW_PROBE_PROFILE", "1")
    monkeypatch.setenv("DEW_RUNG_RECORDS", "elsewhere")
    probed = options.price_context()
    assert options.trace_context() == traced
    monkeypatch.setenv("DEW_WIDE_CPU_ARITHMETIC", "1")
    widened = options.price_context()
    assert options.trace_context() != traced
    monkeypatch.setenv("DEW_LINEAGE", "candidate-lineage.json")
    verified = options.price_context()
    assert alone is not None and probed == alone and widened is not None and widened != alone
    assert verified is not None and verified != widened


def test_a_trace_held_by_its_state_is_held_in_any_recordings_scope():
    """Fact recordings share traces. A step's own recording and policy split traces but share prices."""
    import contextvars

    from dew import newton_schulz
    from dew.nn import moe
    from dew.nn.kernels import options
    from dew.training.ahead import stepping_whole, whole_steps

    with _facts.recording():
        first, price = options.trace_context(), options.price_context()
    with _facts.recording():
        assert first == options.trace_context()
    with stepping_whole(), newton_schulz.released(2), moe.fixed_routers():
        before = options.trace_context()
        moe.balancing([("router",)])
        assert first != before != options.trace_context()
        assert price is not None and options.price_context() == price
        foreign = contextvars.copy_context()
        foreign.run(contextvars.ContextVar("stepping_whole").set, whole_steps())
        assert foreign.run(options.price_context) is None


def test_a_price_traced_held_by_stage_keys_the_stage_local_sites():
    """`options.price_context` keys on `sharding.held_by_stage` placements (row 15691)."""
    from dew.nn import sharding
    from dew.nn.backbones.decoder_stack import DecoderBank, StackView
    from dew.nn.kernels import options

    def priced(groups):
        view = StackView(groups, stages=2, staged=("params",))
        with sharding.held_by_stage([DecoderBank(("decoder",), view)]):
            return options.price_context()

    assert options.price_context() is not None
    held, other = priced(((0, 4), (4, 4))), priced(((0, 8),))
    assert held is not None and held == priced(((0, 4), (4, 4))) and other is not None and other != held


def test_a_derivation_for_a_target_reads_that_targets_refusals():
    """`MosaicGmm.derived` reads refusals of its argument target, not the ambient assumed GPU (row 10986)."""
    launch = grouped_matmul.MosaicGmm()
    arguments = _grouped_call(launch)
    b200 = targets.TARGETS["sm100"]
    with refusals.scope():
        with generation.assumed(b200):
            identity, *_ = refusals.derivation_inputs(launch, arguments, b200)
        with generation.assumed(targets.TARGETS["sm90"]):
            tile = launch.derived(arguments, b200)
            refusals.refuse([(identity, tile, {"dew_gmm"})])
            assert launch.derived(arguments, b200) != tile, tile


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
def test_a_grouped_calls_walk_takes_every_column_tile_and_a_dense_ones_a_power_of_two(dense):
    """An H100's Mosaic GEMM forward of 4096 rows by 1024 to 768 columns (`MosaicGmm.derived`): a grouped
    call's (four groups) planar snake walks every column tile a band, each row block read once (row 5666); a
    dense call's (`gemm`'s `group_sizes=None`, one group) a power of two of them, as a dense walk's band is
    (`resources.band`; row 7348: a dense call had taken the grouped band)."""
    launch = grouped_matmul.MosaicGmm()
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    groups = 1 if dense else 4
    arguments = launch.bind(shaped((4096, 1024)), shaped((groups, 1024, 768)),
                            jax.ShapeDtypeStruct((groups,), jnp.int32), out_dtype="bfloat16", trans_rhs=False,
                            interpret=False, dense=dense)
    with refusals.scope(), generation.assumed("sm90"):
        tile = launch.derived(arguments, generation.gpu_target())
    columns = 768 // tile.block_n  # three or six: no power of two, so the two bands differ
    assert (tile.grid_block_n & (tile.grid_block_n - 1) == 0) if dense else tile.grid_block_n == columns, tile


@pytest.mark.parametrize("swizzle", [swizzling.UNSWIZZLED, 32, 64, 128])
def test_a_traced_staged_address_is_the_staging_rules_at_every_row_below_its_anchor(swizzle):
    """The staged address traced in a kernel's MLIR (`swizzling.TracedStaging`), its anchor at a row and a
    column and each row below it within the anchor's tile, folds to the staging's own address
    (`swizzling.staged_address`) of that row and column, for a block of 256-byte rows at each swizzle: the
    one traced form a drain reads a staged tile by."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import passmanager
    from jax.experimental.mosaic.gpu import utils as mgpu_utils
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import func

    row_bytes = 256
    staging = swizzling.TracedStaging(row_bytes, swizzle)
    cases = [(row, column, below) for row in range(0, 24, 3) for column in range(0, row_bytes, 48)
             for below in (None, *range(swizzling.TILE_ROWS - row % swizzling.TILE_ROWS))]
    with jax_mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.create()
        i32 = ir.IntegerType.get_signless(32)
        with ir.InsertionPoint(module.body):
            function = func.FuncOp("addresses", ir.FunctionType.get([], [i32] * len(cases)))
            with ir.InsertionPoint(function.add_entry_block()):
                anchors = {(row, column): staging.anchor(mgpu_utils.c(row, i32), mgpu_utils.c(column, i32))
                           for row, column, _ in cases}
                func.ReturnOp([staging.address(anchors[row, column],
                                               None if below is None else mgpu_utils.c(below, i32))
                               for row, column, below in cases])
        passmanager.PassManager.parse("builtin.module(canonicalize)").run(module.operation)
        returned = function.entry_block.operations[len(function.entry_block.operations) - 1]
        folded = [ir.IntegerAttr(value.owner.attributes["value"]).value for value in returned.operands]
    assert folded == [swizzling.staged_address(row + (below or 0), column, row_bytes, swizzle)
                      for row, column, below in cases]


@pytest.mark.parametrize(("shape", "dtype"), [((128, 64), jnp.bfloat16), ((128, 192), jnp.bfloat16),
                                              ((64, 64), jnp.float32), ((16, 8), jnp.bfloat16)])
def test_an_mma_sync_output_tile_stages_where_its_accumulators_stores_pass_the_banks_once(shape, dtype):
    """An mma.sync output tile's staging (`Issuer.fragment_swizzle`): each warp store of its accumulator
    fragment (an 8-row slab by 8 columns, two elements a lane) passes shared memory's banks the fewest times
    at the staging chosen, once a phase where a swizzle's row fits its columns, by the staging's own address
    arithmetic (`swizzling.staged_address`); plain, a 64-column slab's rows share their banks (row 5271's
    dense kernel gradient's bank conflicts)."""
    from dew.nn.kernels.templates import mosaic_sm80

    family = mosaic_sm80.Mma(jnp.dtype(dtype))
    itemsize = jnp.dtype(dtype).itemsize
    row_bytes = shape[1] * itemsize

    def passes(swizzle: int) -> int:
        addresses = [swizzling.staged_address(lane // 4, (2 * (lane % 4)) * itemsize, row_bytes, swizzle)
                     for lane in range(32)]
        return swizzling.wavefronts(addresses, 2 * itemsize)

    chosen = family.fragment_swizzle(shape, dtype)
    phases = 32 * 2 * itemsize // (swizzling.BANKS * 4)
    if row_bytes % swizzling.NARROWEST_SWIZZLE_BYTES == 0:
        assert chosen != swizzling.UNSWIZZLED and passes(chosen) == phases
    else:
        assert chosen == swizzling.UNSWIZZLED
    if row_bytes == 128:
        assert passes(swizzling.UNSWIZZLED) > phases


def test_a_gathered_steps_price_counts_the_four_row_gathers_its_rings_swizzle_issues():
    """A BF16 cotangent 96 columns wide needs three 64-byte gathers per four rows.
    At 64 and 128 columns the ring uses 128-byte gathers. The two layouts cross over
    to warp copies at different bandwidths."""
    b200 = targets.TARGETS["sm100"]
    per = 1e-6  # an instruction's seconds past any step's products or shared bytes
    for bytes_per_gather in (128, 384, 1024):
        copy = per / bytes_per_gather
        clocks = dataclasses.replace(b200.clocks, gather=(0.0, per), copy=(0.0, copy))
        stated = b200.replace(clocked={**b200.clocked, b200.device_kind: clocks})
        for block_n, pieces in ((96, 3), (128, 2), (64, 1)):
            tile = tiling.Tiles(128, block_n, 64, 4, 8, family="tcgen05")
            step = pricing.step_seconds(tile, stated, (2, 2), issued=jnp.bfloat16,
                                        gathered_dtypes=((), (jnp.dtype(jnp.bfloat16),)), gathered_steps=True)
            assert step == min(64 / pricing.GATHER_ROWS * pieces * per, 64 * block_n * 2 * copy)


@pytest.mark.parametrize("gradient", [False, True], ids=["product", "kernel gradient"])
def test_a_gathered_products_every_range_stream_is_priced_at_its_gathers(gradient):
    """Row 17137: an expert projection (or its kernel gradient) of tokens' four streams summed (a parted
    prologue's four column ranges), its rows at a sort's order, on a B200 stating a gather fact its steps
    are bound by: each range is a gathered stream of its own (`allocations.gathered_streams`, the launch's
    `mosaic_gpu.GatheredRange` rings; `allocations.gathered_rings`, a kernel gradient's), so its step issues
    four streams' four-row gathers where the one range's call issues one's, its walk at a tile priced by
    them all (the gather fact a microsecond an instruction, so the walk is the gathers')."""
    from test_gemm_parted import stream_sum

    from dew.nn.kernels.templates.gemm import Gather
    from dew.nn.kernels.templates.gemm.hooks import Parted
    from dew.nn.kernels.templates.hooks import Hook

    b200 = targets.TARGETS["sm100"]
    clocks = dataclasses.replace(b200.clocks, gather=(0.0, 1e-6))
    stated = b200.replace(clocked={**b200.clocked, b200.device_kind: clocks})
    tokens, slots, depth, width, groups = 4096, 8, 1024, 1024, 8
    kind = grouped_matmul.MosaicTgmm if gradient else grouped_matmul.MosaicGmm

    def launched(streams: int):
        hooked = {"prologue": Hook(Parted(stream_sum, streams), ())} if streams > 1 else {}

        def projected(x, other, order, sizes):
            gather = Gather(order, slots, in_range=True)
            if gradient:
                return gemm.gemm_t(x, other, sizes, gather=(gather, None), out_dtype=jnp.float32, **hooked)
            return gemm.gemm(x, other, sizes, gather=gather, out_dtype=x.dtype, **hooked)

        other = (tokens * slots, width) if gradient else (groups, depth, width)
        operands = (jax.ShapeDtypeStruct((tokens, streams * depth), jnp.bfloat16),
                    jax.ShapeDtypeStruct(other, jnp.bfloat16), *(
                        jax.ShapeDtypeStruct((count,), jnp.int32) for count in (tokens * slots, groups)))
        with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as seen:
            jax.eval_shape(projected, *operands)
        [launch] = [each for each in seen if type(each.op) is kind]
        return launch.arguments

    tile = tiling.Tiles(128, 128, 64, 4, 8, family="tcgen05")
    one, four = launched(1), launched(4)
    with generation.assumed("sm100"):
        walks = [kind()._walk_seconds(arguments, tile, stated) for arguments in (one, four)]
    assert walks[1] > 3 * walks[0], walks


def test_a_walk_ranks_the_qkv_input_gradients_as_a_gh200_ran_them():
    """A decoder's q/k/v input gradient arms on a GH200 (apart, joined, side by side chained through fp32),
    priced as the walk prices each launch with its stores' bytes: side by side cheaper than joined where it
    ran faster and dearer where it ran slower, as measured."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    step = pricing.step_seconds(tile, target, (2, 2), issued=jnp.bfloat16)

    def launch(contraction: int, depth: int, width: int, stored: float) -> float:
        walk = pricing.gmm_walk(tile, pricing.family_of(tile, jnp.bfloat16), rows=depth, called=depth,
                                width=width, depth=contraction, groups=None).priced(
            operand_bytes=contraction * (depth + width) * 2, held=depth, width=width, stored=stored,
            uniform_depth=True, itemsizes=(2, 2), multiprocessors=target.multiprocessors, step_seconds=step,
            bandwidth=target.memory_rate, launch_seconds=target.launch_seconds)
        return walk.seconds(1) + target.launch_seconds

    def arms(rows: int, hidden: int, widths: tuple[int, ...]) -> dict[str, float]:
        total = sum(widths)
        forward = launch(hidden, rows, total, 2)
        grads = sum(launch(rows, hidden, width, 2) for width in widths)
        # Side by side: the input gradient's products chained last first, each adding the last's fp32 sum.
        chain = [launch(width, rows, hidden, 4 + 4 * bool(at) if at < len(widths) - 1 else 2 + 4)
                 for at, width in enumerate(widths[::-1])]
        copies = 2 * 2 * 2 * (hidden * total + rows * total) / target.memory_rate
        return {"beside": forward + sum(chain) + grads,
                "joined": forward + launch(total, rows, hidden, 2) + launch(rows, hidden, total, 2) + copies}

    ran_faster = {(2048, 2560, (8192, 1024, 1024)): True, (2048, 4096, (4096, 1024, 1024)): True,
                  (12288, 4096, (4096, 1024, 1024)): False}
    for (rows, hidden, widths), beside_faster in ran_faster.items():
        priced = arms(rows, hidden, widths)
        assert (priced["beside"] < priced["joined"]) == beside_faster, (rows, hidden, priced)


def test_a_build_stating_its_gpus_kind_derives_from_that_parts_facts_and_loads_on_that_kind_alone():
    """A build that states the kind of GPU it compiled for (a host's own topology's) takes that part's facts
    within its generation (`built_target`: a GH200's own, not the canonical H100's),
    refuses a part of another generation, and keeps the canonical target for a kind the table names no part
    of; its build target loads on that kind alone, where a canonical build loads on any part of its
    generation (row 13252)."""
    from dew.nn.kernels.generation import built_target, gpu_target
    from dew.training.ahead import BuildTarget

    gh200 = built_target("sm90", device_kind="NVIDIA GH200 480GB")
    canonical = built_target("sm90")
    assert gh200 == gpu_target("NVIDIA GH200 480GB") and gh200 != canonical
    assert built_target("sm90", 114, device_kind="NVIDIA GH200 480GB").multiprocessors == 114
    assert built_target("sm90", device_kind="NVIDIA H999 unknown") == canonical
    assert built_target("sm90", device_kind=canonical.device_kind) == canonical
    with pytest.raises(ValueError):
        built_target("sm80", device_kind="NVIDIA GH200 480GB")
    stated = BuildTarget.built(gh200, 1, device_kind="NVIDIA GH200 480GB")
    anywhere = BuildTarget.built(canonical, 1)
    h100 = dataclasses.replace(stated, device_kind=gpu_target("sm90").device_kind)
    assert stated.differences(stated) == [] and stated.differences(h100) != []
    assert anywhere.differences(h100) == [] and anywhere.differences(stated) == []


def test_a_programs_lowering_over_a_hosts_own_gpus_derives_for_its_kind_and_admits_its_own_kernels(tmp_path):
    """Within `lowering_for` over a node's own topology's GPUs (`host_gpus`, a prepare's), the GPU in effect
    is that kind's own target, the program for that GPU alone (`assumed`, not portable), certified on that
    device, so a kernel whose plan holds to its GPU's model (cuDNN's) is refused for no portability; over
    the generation's compile-only GPUs it is portable and cuDNN's refused so (rows 13252, 13275)."""
    from generation_support import node_topology

    from dew.nn import attention_kernels
    from dew.nn.kernels.generation import assumption, built_target, gpu_target
    from dew.training.ahead import host_gpus, lowering_for

    own = host_gpus("sm90", node_topology(tmp_path / "topology.bin", gpu="sm90"), 1)
    with lowering_for("sm90", devices=own):
        assert gpu_target() == built_target("sm90", device_kind=own[0].device_kind)
        assert not assumption().portable and report._certifying_device() == own[0]
        refused = attention_kernels.unlowered("cudnn")
        assert refused is None or "compiled for any" not in refused
    with lowering_for("sm90"):
        assert gpu_target() == built_target("sm90") and assumption().portable
        assert "compiled for any" in attention_kernels.unlowered("cudnn")


def test_a_build_pinned_to_a_kind_loads_on_no_list_mixing_kinds_in_either_order():
    """A list of GPUs of one generation and multiprocessors whose kinds differ (an H100's and an H200's, both
    132) states no one kind (`held_kind`), whichever comes first: a build pinned to the H100 is refused
    there, a generation's canonical build is not, and none is made over them as a host's own (`host_kind`,
    which every build over a host's GPUs is pinned by) (row 13276)."""
    from dew.nn.kernels.generation import built_target
    from dew.training.ahead import BuildTarget, held_kind, host_kind

    @dataclasses.dataclass(frozen=True)
    class Gpu:
        device_kind: str
        platform: str = "gpu"

    h100, h200 = Gpu("NVIDIA H100 80GB HBM3"), Gpu("NVIDIA H200")
    assert held_kind([h100, h100]) == host_kind([h100, h100]) == h100.device_kind
    pinned = BuildTarget.built(built_target("sm90", device_kind=h100.device_kind), 2,
                               device_kind=h100.device_kind)
    canonical = BuildTarget.built(built_target("sm90"), 2)
    for mixed in ([h100, h200], [h200, h100]):
        assert held_kind(mixed) is None
        # No build is made over them as a host's own (`host_gpus`, the step's and a program's compile).
        with pytest.raises(ValueError):
            host_kind(mixed)
        loading = dataclasses.replace(pinned, device_kind=held_kind(mixed))
        assert pinned.differences(loading) != [] and canonical.differences(loading) == []
