"""CPU first filters for the kernels: each of the fla port's declared configs, and the delta rule's and
the short conv's kernels at their training shapes, compiles for its GPU within the block's shared
memory, and the port's dots refuse mixed dtypes. None runs a kernel, so the GPU tier, whose kernel tests
are the verdict, runs none of them: the file carries no `kernel` mark."""

import dataclasses
import functools
import itertools
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import CONV_SHAPES, conv_training_cases, kda_training_cases
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, generations, lowers
from jax.sharding import PartitionSpec
from kernel_compile import TPU_TOPOLOGIES, Uncounted, compile_kernels, failures, gate_generations

from dew import _cache, _facts
from dew.nn.kernels import (
    chunked_launch,
    fla_gdn,
    fla_kda,
    gemm,
    generation,
    grouped_matmul,
    grouped_quantized,
    tuning,
)
from dew.nn.kernels.templates import assembled, bundles, copies, report, resources, swizzling
from dew.nn.kernels.templates.gemm import mosaic_gpu, pricing, tiling
from dew.nn.kernels.templates.gemm.hooks import Hooks


def rule_launches(module) -> list:
    """The launches the rule of `module` (`fla_gdn`, `fla_kda`) makes forward and backward, as its trace
    records them (`tuning.seen`)."""
    per_key = module is fla_kda
    q = jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((1, 64, 2, 64), jnp.bfloat16)
    g = jax.ShapeDtypeStruct((1, 64, 2, *(64,) * per_key), jnp.float32)
    h0 = jax.ShapeDtypeStruct((1, 2, 64, 64), jnp.float32)
    port = fla_kda.chunk_kda if per_key else fla_gdn.chunk_gated_delta_rule

    def rule(*args):
        return port(*args, None, 0.125, 64, interpret=True)

    def both(q, k, v, g, beta, h0, do):
        # The output returned, so the forward's every launch is live: a dead one is DCE'd (jax 0.12).
        (out, final), pull = jax.vjp(rule, q, k, v, g, beta, h0)
        return out, pull((do, jnp.zeros_like(final)))

    beta = g.update(shape=g.shape[:3], dtype=jnp.bfloat16)
    with tuning.seen() as found:
        jax.make_jaxpr(both)(q, q, v, g, beta, h0, v)
    return [observed.keyed for observed in found]


@pytest.mark.parametrize("module", [fla_gdn, fla_kda])
def test_a_trace_finds_each_of_the_rules_launches(module):
    """The rule's forward and backward, traced (`tuning.seen`): each of its kernels is a launch; the
    gated delta rule's eight and the recurrence template's decay prefix, and Kimi delta attention's
    seven with the prefix and the memory kernels it shares."""
    shared = {chunked_launch.ChunkLocalCumsum, *((fla_gdn.ChunkFwdH, fla_gdn.ChunkBwdDhu) if module is fla_kda
                                             else ())}
    assert {type(ba.op) for ba in rule_launches(module)} == shared | {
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


@pytest.mark.parametrize("target", ["sm80", "sm120"])
def test_the_kernel_cases_lower_each_kernel_on_abstract_operands(target):
    """The compile gate's cases (`kernel_cases`) hold each kernel the gated delta rule launches forward
    and backward, at both dtypes at every compiled shape the dtype takes (fp32 keys at most
    `fla_gdn.WIDEST` wide), the decay prefix (`recurrence.cumulated`) reversed too, each once, on
    abstract operands of that shape lowered as on the GPU."""
    cases = list(support.kernel_cases(target))
    names = [case.name.split("/") for case in cases]
    assert len({tuple(name) for name in names}) == len(names)
    assert all(name[0] == target for name in names)
    covered = {(kernel, dtype, shape, *reverse) for _, kernel, dtype, _, shape, *reverse in names}
    launched = {ba.op.NAME for ba in rule_launches(fla_gdn)}
    reversals = {kernel: [(), ("reverse",)] if kernel == "cumulated" else [()]
                 for kernel in launched}
    assert covered == {(kernel, dtype, shape, *reverse)
                       for kernel in launched for dtype in ("bfloat16", "float32")
                       for shape, geometry in support.COMPILED_SHAPES.items()
                       if dtype == "bfloat16" or geometry["width"] <= fla_gdn.WIDEST
                       for reverse in reversals[kernel]}
    by_name = dict(zip((case.name for case in cases), cases, strict=True))
    for name, case in by_name.items():
        fn, args = case.call()
        geometry = support.COMPILED_SHAPES[name.split("/")[4]]
        assert fn.keywords["interpret"] is False
        assert args and all(isinstance(arg, jax.ShapeDtypeStruct) for arg in args)
        assert args[0].shape[:2] == (geometry["batch"], geometry["length"])


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("left,right", [(jnp.bfloat16, jnp.float32), (jnp.float32, jnp.bfloat16),
                                       (jnp.float16, jnp.bfloat16)])
def test_the_shared_dot_rejects_mismatches_before_interpret_widening(exact, left, right):
    a, b = jnp.ones((2, 2), left), jnp.ones((2, 2), right)
    with pytest.raises(TypeError):
        fla_gdn._dot(a, b, exact=exact)


def test_the_shared_dot_preserves_narrow_products_with_fp32_accumulation():
    a = jnp.asarray([[1.0, 0.5], [-0.25, 2.0]], jnp.bfloat16)
    got = fla_gdn._dot(a, a.T, exact=True)
    assert got.dtype == jnp.float32
    expected = a.astype(jnp.float32) @ a.T.astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@functools.cache
def _config_cases(target: str) -> dict:
    """Each declared config's case at each declared shape `target` runs it at (`support.kernel_cases`), by
    name."""
    return {case.name: case for case in support.kernel_cases(target)}


CONFIG_TESTS = [(target, name) for target in ("sm80", "sm89", "sm120") for name in _config_cases(target)]
"""A test each declared config at each declared shape and dtype it compiles at (`support.kernel_cases`, an
fp32 call's keys no wider than `fla_gdn.WIDEST`)."""


@pytest.mark.parametrize(("target", "name"), CONFIG_TESTS)
def test_every_declared_kernel_config_compiles_on_tritons_compiler_within_its_block(target, name):
    """Each declared config at each declared shape and dtype, a test each, lowered as on the GPU and compiled
    by XLA's CUDA backend for a compile-only device on this CPU (tests/kernel_compile.py): it compiles, to
    no more shared memory than its GPU's block holds. A kernel that does not compile (a two-result inline
    asm, a mixed-dtype dot) fails here and never reaches a GPU."""
    found = compile_kernels([_config_cases(target)[name]], target)
    assert found, "the compile gate must not be vacuous"
    assert not failures(found), "\n".join(failures(found))


@pytest.mark.parametrize("case_index", [0, 1], ids=["kda", "kda-keys-256"])
@pytest.mark.parametrize("target", ["sm80", "sm89", "sm120"])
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
@pytest.mark.parametrize("target", gate_generations(scoped=True))
def test_the_short_convs_kernels_compile_within_each_gpus_resources(target):
    """Each of the short conv's training cases (the recurrence template's conv, `templates.recurrence.conv`)
    lowered as on the GPU and compiled by Mosaic for a compile-only device on this CPU through ptxas
    (tests/kernel_compile.py): within the block's shared memory, no register spilled."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    found = compile_mosaic_kernels(list(conv_training_cases()), target)
    assert len(found) == 2 * len(CONV_SHAPES) + 2
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))


def _diagonal_case(*, packed: bool) -> support.KernelCase:
    """The diagonal scan's training step through its VJP (`templates.recurrence.diagonal`, its four launches:
    16 spans a row) over bf16 writes at HGRN 1.3B's 2048 channels, eight rows of 4096 tokens, whole or
    packed."""
    from dew.nn.kernels.templates.recurrence import diagonal, mainloop

    def call():
        x = jax.ShapeDtypeStruct((8, 4096, 2048), jnp.bfloat16)
        g = jax.ShapeDtypeStruct(x.shape, jnp.float32)
        state = jax.ShapeDtypeStruct((8, 2048), jnp.float32)
        starts = jax.ShapeDtypeStruct(x.shape[:2], jnp.bool_) if packed else None

        def grads(x, g, state, starts):
            family, _ = mainloop.issued(jnp.float32)

            def loss(x, g, state):
                out, final = diagonal.diagonal_scan(x, g, state, starts, family=family, interpret=False)
                return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)

            return jax.grad(loss, argnums=(0, 1, 2))(x, g, state)
        return grads, (x, g, state, starts)
    return support.KernelCase("diagonal/packed" if packed else "diagonal", call)


def _wkv4_case(*, packed: bool) -> support.KernelCase:
    """RWKV4's WKV's training step through its VJP (`templates.recurrence.wkv4`, its four launches: 32 spans
    a row) over bf16 keys and values at RWKV-4 1.5B's 2048 channels, eight rows of 4096 tokens, whole or
    packed."""
    from dew.nn.kernels.templates.recurrence import mainloop, wkv4

    def call():
        channel = jax.ShapeDtypeStruct((2048,), jnp.float32)
        key = jax.ShapeDtypeStruct((8, 4096, 2048), jnp.bfloat16)
        state = jax.ShapeDtypeStruct((8, 3, 2048), jnp.float32)
        starts = jax.ShapeDtypeStruct(key.shape[:2], jnp.bool_) if packed else None

        def grads(decay, bonus, key, value, state, starts):
            family, _ = mainloop.issued(jnp.float32)

            def loss(decay, bonus, key, value, state):
                out, final = wkv4.wkv4(decay, bonus, key, value, state, starts, family=family,
                                       interpret=False)
                return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)

            return jax.grad(loss, argnums=(0, 1, 2, 3, 4))(decay, bonus, key, value, state)
        return grads, (channel, channel, key, key, state, starts)
    return support.KernelCase("wkv4/packed" if packed else "wkv4", call)


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", gate_generations(scoped=True))
def test_the_channel_walks_kernels_compile_within_each_gpus_resources(target):
    """The channel walks' training launches (`templates.recurrence.walks`: the diagonal scan's and RWKV4's
    WKV's) over whole rows and packed ones, lowered as on the GPU and compiled by Mosaic for a compile-only
    device on this CPU through ptxas (tests/kernel_compile.py): within the block's shared memory (each
    backward's kept states), no register spilled."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    cases = [case(packed=packed) for case in (_diagonal_case, _wkv4_case) for packed in (False, True)]
    found = compile_mosaic_kernels(cases, target)
    assert len(found) == len(cases)
    assert not mosaic_failures(found), "\n".join(mosaic_failures(found))



@COMPILES_ON_CPU
@lowers("sm90")
def test_the_cooperative_grouped_matmul_compiles_for_hopper_within_its_resources():
    """The GEMM template's Mosaic GPU grouped matmul, lone and cooperative, compiled by Mosaic for a
    compile-only H100 on this CPU through ptxas (tests/kernel_compile.py): within the multiprocessor's
    shared memory, no register spilled. The resource gate every Mosaic GPU mainloop takes."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew.nn.kernels.templates.gemm import tiling

    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    args = (bf16((1024, 512)), bf16((4, 512, 1024)), jax.ShapeDtypeStruct((4,), jnp.int32))
    launch = grouped_matmul.MosaicGmm()
    with generation.assumed("sm90"):
        ba = launch.bind(*args, out_dtype="bfloat16", trans_rhs=False, interpret=False)

    def case(tiles):
        with generation.assumed("sm90"):
            model = _model(launch, ba, tiles)
        return support.KernelCase(f"gmm {tiles}", lambda: launch.lowering(ba, tiles), {"dew_gmm": model})

    found = compile_mosaic_kernels([case(tiling.Tiles(128, 128, 64, 3, 1, family='wgmma')),
                                    case(tiling.Tiles(128, 256, 64, 3, 1, warpgroups=2,
                                                          family='wgmma'))], "sm90")
    assert len(found) == 2 and all(record.get("kernels") for record in found), found
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@COMPILES_ON_CPU
@lowers("sm90")
@pytest.mark.parametrize(("block_m", "block_n", "cluster"), [(128, 128, 1), (64, 128, 1), (128, 128, 2),
                                                          (64, 256, 2)])
def test_a_pingpong_tile_compiles_within_its_resources_as_its_register_model_prices_it(block_m, block_n,
                                                                                       cluster):
    """A Hopper GEMM pinned to a ping-pong tile (`Tiles.pingpong`: two consumers each holding a whole
    tile's accumulators, their products in turn), legal at a consumer's 64 rows (its granularity whole roles
    of the rows one consumer holds, `Tiles.sharing`), its forward and its input gradient, grouped and dense,
    and a dense kernel gradient (its stages read as loaded; exactly summed into fp32 too where its two
    accumulators fit, 64 x 128), compiled by Mosaic and ptxas for a compile-only H100: spilling nothing, its
    turns' barriers within its planned shared memory (`mosaic_failures`)."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures


    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    tile = tiling.Tiles(block_m, block_n, 64, 3, 1, warpgroups=2, cluster=cluster, family='wgmma',
                            pingpong=True)
    gmm, tgmm = grouped_matmul.MosaicGmm(), grouped_matmul.MosaicTgmm()
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    calls = {"grouped forward": (gmm, (bf16((1024, 512)), bf16((4, 512, 1024)), sizes), {"trans_rhs": False}),
             "grouped input gradient": (gmm, (bf16((1024, 1024)), bf16((4, 512, 1024)), sizes),
                                        {"trans_rhs": True}),
             "dense forward": (gmm, (bf16((1024, 512)), bf16((1, 512, 1024)), one),
                               {"trans_rhs": False, "dense": True}),
             "dense kernel gradient": (tgmm, (bf16((1024, 512)), bf16((1024, 1024)), one), {"dense": True})}
    if block_m * block_n <= 64 * 128:
        calls["exact dense kernel gradient"] = (tgmm, (bf16((1024, 512)), bf16((1024, 1024)), one),
                                                {"dense": True, "exact_sums": True, "out_dtype": "float32"})
    cases = []
    for name, (launch, args, options) in calls.items():
        with generation.assumed("sm90"):
            ba = launch.bind(*args, interpret=False, **{"out_dtype": "bfloat16", **options})
            model = _model(launch, ba, tile)
            assert launch.legal(ba, tile, generation.gpu_target()), name
        cases.append(support.KernelCase(f"{name} {tile}",
                                        lambda ba=ba, launch=launch: launch.lowering(ba, tile),
                                        {launch.KERNEL: model}))
    found = compile_mosaic_kernels(cases, "sm90")
    assert len(found) == len(cases) and all(record.get("kernels") for record in found), found
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)


@lowers("sm90")
def test_a_dense_gemm_mainloop_keeps_each_steps_products_running_past_it():
    """The dense GEMM's mainloop at a cluster pair's 128 x 256 tile, compiled for a compile-only H100 as the
    GPU compiles it, has its HGMMAs left running while the next step's operands are awaited: ptxas
    serializes none (its note C7514, a wait for each HGMMA). A guard on every step of a rotation, a cond
    between a warpgroup's products, had it serialize the walk (K40's SASS: 16 waits for 16 HGMMAs), a loop
    the gate's registers and spills called clean."""
    from kernel_compile import PTX, _compiled, _read_printed, ptxas_notes, ptxas_read

    from dew.nn.kernels.templates.gemm import mosaic_gpu

    def call():
        def gmm(lhs, rhs, sizes):
            return mosaic_gpu.gmm(lhs, rhs, sizes, tiles=tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2,
                                                                          cluster=2, family='wgmma'),
                                  transpose_rhs=False, out_dtype=jnp.bfloat16, dense=True,
                                  multiprocessors=generation.gpu_target("sm90").multiprocessors)

        return gmm, (jax.ShapeDtypeStruct((4096, 4096), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1, 4096, 4096), jnp.bfloat16),
                     jax.ShapeDtypeStruct((1,), jnp.int32))

    record = {"name": "dense gmm", "generation": "sm90", "limit": generation.gpu_target("sm90").shared_limit}
    # A real compile, as the gate's (`kernel_compile._run`): Mosaic prints a module's PTX only as it compiles
    # it, and a program the shared persistent cache loads compiles nothing (train 953; this test's own under
    # JAX 0.12.1.post4, its PTX unprinted); its certification's verdicts kept from a run's store.
    with (tempfile.TemporaryDirectory(prefix="dew-dense-gemm-") as directory, _cache.uncached(),
          tempfile.TemporaryDirectory(prefix="dew-verdicts-") as verdicts, tuning.verdicts_kept_in(verdicts)):
        _compiled(support.KernelCase("dense gmm", call), "sm90", record, directory)
        assert "error" not in record, record["error"]
        # Its certification's PTX as it lowered, or its program's as it compiled.
        _read_printed(Path(directory, "lowering").glob("*.ptx"), record["certified"])
        _read_printed(Path(directory, "compiling").glob("*.ptx"), record["modules"])
        (module,) = record["modules"].values()
        notes = ptxas_notes(PTX[module], "sm90")
    read = ptxas_read(notes)
    # A report that states the kernel's registers was read; none of its serialization codes is there.
    assert read.registers > 0 and read.losses == (), notes


def _spilling_forward(launch, rows: int, devices):
    """A paired SwiGLU forward of `launch` at `rows` rows, its abstract operands placed on `devices`."""
    placed = jax.sharding.NamedSharding(devices, PartitionSpec())
    shapes = [jax.ShapeDtypeStruct(shape, dtype, sharding=placed)
              for shape, dtype in (((rows, 2048), jnp.bfloat16), ((8, 2048, 4096), jnp.bfloat16),
                                   ((8, 2048, 4096), jnp.bfloat16), ((8,), jnp.int32))]

    def forward(x, gate, up, sizes):
        return launch(x, gate, sizes, paired=up, hooks=Hooks(
            epilogue=lambda g, u: jax.nn.silu(g) * u), out_dtype="bfloat16", trans_rhs=False, interpret=False)

    return forward, shapes


def _lowering(forward, shapes, traced: list):
    """`forward` lowered at `shapes` afresh at each call, the config its launch takes added to `traced`."""
    def lowered():
        with tuning.seen() as seen:
            program = jax.jit(forward).trace(*shapes).lower()
        traced.append(seen[0].config)
        return program

    return lowered


@lowers("sm90")
def test_a_spilling_launch_is_refused_and_its_derivation_steps_down_until_one_fits():
    """A compile that finds a template launch's kernel spilling (`report.compiled`, owner 10-29) refuses that
    launch's config and lowers again, where the derivation takes its next tile by its own rule, for as long
    as a config not refused before spills; the kept program's own spills are recorded and not stepped. A
    paired SwiGLU forward whose model counts no registers, compiled for a compile-only H100 on this CPU
    through ptxas; the refusals saved with the kept program derive it again. A derivation left no config
    refuses the program (test_kernel_spills)."""
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import report

    devices = jax.sharding.Mesh(np.array(compile_only_gpus("sm90")), ("data",))
    traced = []
    lowered = _lowering(*_spilling_forward(Uncounted(), 4096, devices), traced)

    with (report.refusals(), generation.assumed("sm90"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        original = lowered()
        report.compiled(original, relower=lowered)
        misses, refused = report.misses(), report.refused_launches()
    *stepped, kept = traced
    assert stepped and kept not in stepped
    assert [miss.config for miss in misses if miss.stepped] == stepped
    assert all(miss.config == kept for miss in misses if not miss.stepped)
    assert {config for _, config, _ in refused} == set(stepped)
    # Another process seeded with the run's refusals (its plan's) derives the tile this compile kept.
    with (report.refusals(), generation.assumed("sm90"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        report.refuse(refused)
        lowered()
    assert traced[-1] == kept
    # An already compiled artifact emits no new ptxas report; a fresh decision scope still steps past its
    # observed spill.
    with (report.refusals(), generation.assumed("sm90"),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        report.compiled(original, relower=lowered)
        assert [(miss.config, miss.stepped) for miss in report.misses()[:1]] == [
            (miss.config, miss.stepped) for miss in misses[:1]]
        assert report.refused_launches() == refused



class OnlyItsWidest(Uncounted):
    """The grouped forward offered its widest paired tile alone (128 x 256, two accumulators of 128
    registers a thread), which spills in every compile: a launch certification refuses every config of."""

    def candidate(self, ba, config, target):
        return super().candidate(ba, config, target) and config.block_n == 256


@lowers("sm90")
def test_a_launch_certification_refuses_every_config_of_holds_no_call_and_its_route_moves_on():
    """A launch whose every offered config spills as a compile-only H100 assembles it, certified there
    (`report.certifying`): its call's taking finds none (`tuning.KernelOp.taken` None), so its eligibility
    reads that it holds no call (`Template.holds`) and its route takes another implementation before the
    call, where the call raised mid-trace (an A100's gated delta net flow, its scores backward
    spilling 8 bytes at every config). Asked again, as the call asks after its route, it compiles nothing and
    records each miss once; a call made anyway refuses with `report.Exhausted`."""
    from dew.nn.kernels.generation import compile_only_gpus

    devices = jax.sharding.Mesh(np.array(compile_only_gpus("sm90")), ("data",))
    forward, shapes = _spilling_forward(OnlyItsWidest(), 4096, devices)
    x, gate, up, sizes = shapes
    op = OnlyItsWidest()
    with (report.refusals(), generation.assumed("sm90"), report.certifying(devices.devices.flat[0]),
          jax.sharding.use_abstract_mesh(generation.gpu_mesh(devices, "sm90"))):
        ba = op.bind(x, gate, sizes, paired=up, hooks=Hooks(epilogue=lambda g, u: jax.nn.silu(g) * u),
                     out_dtype="bfloat16", trans_rhs=False, interpret=False)
        assert op.taken(ba) is None
        assert not op.holds(ba)
        misses = report.misses()
        assert misses and all(not miss.stepped for miss in misses[-1:]), misses
        certified = len(report.certifications())
        assert op.taken(ba) is None
        assert report.misses() == misses and len(report.certifications()) == certified
        with pytest.raises(report.Exhausted):
            jax.jit(forward).trace(*shapes)


@lowers("sm90")
def test_programs_compiled_at_once_sharing_a_spilling_launch_keep_what_compiles_in_turn_keep():
    """Two programs sharing a template launch whose first config spills, compiled at once
    (`report.compiled_at_once`): the first's compile refuses that config and steps it down; the second,
    lowered before that refusal committed, is lowered again past it, so both keep the stepped tile and the
    refusals are those compiling them in turn leaves, the second neither refusing the first config again
    nor stepping its own past the kept one (review of the concurrent compiles)."""
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import report

    devices = jax.sharding.Mesh(np.array(compile_only_gpus("sm90")), ("data",))
    mesh = generation.gpu_mesh(devices, "sm90")
    outcomes = {}
    for mode in ("turn", "once"):
        traced = []
        lowered = _lowering(*_spilling_forward(Uncounted(), 4096, devices), traced)
        with report.refusals(), generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
            programs = [(lowered(), None, lowered) for _ in range(2)]
            if mode == "turn":
                report.compiled(programs[0][0], relower=lowered)
                report.compiled(lowered(), relower=lowered)
            else:
                report.compiled_at_once(programs)
            # The configs each compile met spilling and whether it stepped past them, and the refusals left.
            outcomes[mode] = ([(miss.config, miss.stepped) for miss in report.misses()],
                              [config for _, config, _ in report.refused_launches()])
    assert outcomes["once"] == outcomes["turn"]
    assert outcomes["turn"][1]

@lowers("sm90")
def test_a_compile_beside_other_threads_mosaic_compiles_reads_only_its_own_kernels():
    """A run compiles its programs from several threads at once (scoring's pass shapes, row 2790). A compile
    through `report.compiled` beside a thread compiling other spilling Mosaic programs throughout finishes,
    refuses its own launch alone and steps it down: a scoring run crashed here, the compile's dump directory
    removed under the other thread's writes, and the other thread's kernels read as the compile's own."""
    from concurrent.futures import ThreadPoolExecutor

    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.templates import report

    devices = jax.sharding.Mesh(np.array(compile_only_gpus("sm90")), ("data",))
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
                    forward, shapes = _spilling_forward(Uncounted(), rows, devices)
                    lowered = jax.jit(forward).trace(*shapes).lower()
                    started.set()
                    lowered.compile()
        finally:
            started.set()

    traced = []
    lowered = _lowering(*_spilling_forward(Uncounted(), 4096, devices), traced)

    with ThreadPoolExecutor(1) as pool:
        other = pool.submit(others)
        started.wait()
        try:
            with (report.refusals(), generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh)):
                report.compiled(lowered(), relower=lowered)
                refused = report.refused_launches()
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

PLAIN_FORMS = ("forward", "forward bf16", "forward fp16", "input gradient", "input gradient fp16",
               "kernel gradient", "kernel gradient fp32", "kernel gradient fp16", "dense kernel gradient")
"""The forms every family's GEMM launches emit: each product and output dtype they take, and a dense kernel
gradient, its stages read as loaded (`mosaic_gpu.rows_unstaged`)."""

FP8_FORMS = ("forward fp8",)
"""The FP8 forms a family whose products take FP8 operands emits (`Family.fp8_formats`)."""

EXACT_FORMS = ("kernel gradient exact fp32", "forward exact fp32", "input gradient exact fp32",
               "dense kernel gradient exact fp32")
"""The exactly summed forms every family emits: an fp32 output of 16-bit products
(`templates.product.promoted`)."""

HOOKED_FORMS = ("normed biased forward", "normed biased input gradient",
                "normed kernel gradient", "exact normed kernel gradient", "fp16 normed biased forward",
                "cast forward", "gated forward", "gated kernel gradient", "residual forward",
                "two bf16 outputs forward", "scaled forward", "row scaled forward")
"""The hooked and exactly summed forms a family whose model counts what they hold emits
(every family's model counts them): prologues (a norm, a cast, SwiGLU's gate tile, where its kernels lower a
prologue over a side tile, `Family.takes_prologue_tiles`), epilogues over side vectors and a
side tile, a second output, and the running sum, each priced by what it materializes
(`grouped_matmul._Mosaic.registers`)."""

PROLOGUE_FORMS = ("normed biased forward", "normed biased input gradient", "normed kernel gradient",
                  "exact normed kernel gradient", "fp16 normed biased forward", "cast forward",
                  "gated forward", "gated kernel gradient")
"""The hooked forms with a prologue, which prepares a consumer's step (`Family.issues_in_consumers`)."""

PROLOGUE_TILED_FORMS = ("gated forward", "gated kernel gradient")
"""The hooked forms whose prologue reads a side operand's tile (SwiGLU's gate)."""

PAIRED_FORMS = ("paired swiglu forward", "paired forward", "paired forward exact fp32")
"""The paired products a family whose launches take a pair whole emits (`Family.takes_pairs`, row 2100)."""


def _gemm_forms(rows: int, depth: int, width: int, groups: int) -> list:
    """Each GEMM Mosaic launch form (`PLAIN_FORMS`, `PAIRED_FORMS`, `HOOKED_FORMS`) at a projection's
    extents: its name, launch, abstract operands and options."""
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
        ("paired swiglu forward", gmm, (x, w, sizes, (), (), w),
         {**forward, "hooks": hooks(epilogue=swiglu)}),
        ("paired forward", gmm, (x, w, sizes, (), (), w),
         {**forward, "hooks": hooks(out_dtypes=("bfloat16", "bfloat16"))}),
        # Each product summed apart, two running sums beside two steps' products (a paired product into fp32
        # at a precision above the default: the gathered cells' paired product spilled 324 bytes on a GH200
        # where the model counted one product's pair, M-EM-19c).
        ("paired forward exact fp32", gmm, (x, w, sizes, (), (), w),
         {**forward, "out_dtype": "float32", "exact_sums": True,
          "hooks": hooks(out_dtypes=("float32", "float32"))}),
    ]


class GemmCase(NamedTuple):
    """A GEMM launch's compile case (`_gemm_mainloop_cases`): its form (`_gemm_forms`' name), its tile, the
    consumer count of a family contract's case (`every_consumer_count`, else None) and the kernel case
    compiled."""

    form: str
    tile: Any
    consumers: int | None
    case: support.KernelCase


@pytest.mark.parametrize(("form", "block_n", "held"), [("paired swiglu forward", 128, False),
                                                       ("paired swiglu forward", 64, True),
                                                       ("paired forward", 128, True)])
def test_an_sm100_swiglu_pairs_model_holds_the_next_chunks_loads_beside_its_hook(form, block_n, held):
    """A paired SwiGLU's hook on sm100 runs on one tensor-memory chunk of both accumulators while the next
    chunk's are loaded (`Tcgen05Issuer.chunks`): its two-chunk tile at one consumer (128 x 128), which spilled
    28 bytes at its 248 registers under JAX 0.12.1.post4 where its model held 176, is past the registers its
    model leaves a consumer; its one-chunk tile (128 x 64) and the unhooked pair's two-chunk tile, each of
    which compiled spill-free there, within them (probe/gemm-pin4e 1cfed0f492, compile-only sm100)."""
    (name, launch, args, options), = [call for call in _gemm_forms(*GEMM_SHAPES["qwen3 gate"])
                                      if call[0] == form]
    tile = tiling.Tiles(128, block_n, 64, 3, 1, warpgroups=1, family="tcgen05")
    with generation.assumed("sm100"):
        ba = launch.bind(*args, **options)
        assert launch.legal(ba, tile, generation.gpu_target()) == held, (name, launch.registers(ba, tile))


@pytest.mark.parametrize(("form", "block_n", "warpgroups", "held"), [
    ("gated kernel gradient", 256, 1, False), ("gated kernel gradient", 128, 1, True),
    ("kernel gradient", 256, 1, True), ("gated kernel gradient", 256, 2, True)])
def test_an_h100s_one_consumer_gated_kernel_gradient_model_holds_its_whole_step(form, block_n, warpgroups,
                                                                                 held):
    """An H100's one consumer preparing a gated kernel gradient's step whole (`mosaic_gpu._staged_halves`,
    its rewrite beside the zeroing of the cotangent's every atom): its 64 x 256 tile, which spilled 40 bytes
    at its 248 registers under JAX 0.12.1.post4 where its model held 226, is past the registers its model
    leaves a consumer; its 64 x 128, the unhooked 64 x 256 and two consumers' 128 x 256 (the same 64 rows a
    consumer), each of which compiled spill-free there, within them (row 14297, probe/gemm-pin4e
    1cfed0f492, compile-only sm90)."""
    (name, launch, args, options), = [call for call in _gemm_forms(*GEMM_SHAPES["qwen3 gate"])
                                      if call[0] == form]
    tile = tiling.Tiles(64 * warpgroups, block_n, 64, 3, 1, warpgroups=warpgroups, family="wgmma")
    with generation.assumed("sm90"):
        ba = launch.bind(*args, **options)
        assert launch.legal(ba, tile, generation.gpu_target()) == held, (name, launch.registers(ba, tile))


def _gemm_mainloop_cases(generation_name: str, shape: str, *, every_consumer_count: bool = False,
                         form: str | None = None, settled: bool = False) -> list[GemmCase]:
    """Each GEMM Mosaic launch form a `generation_name` GPU runs at the projection `shape`
    (`GEMM_SHAPES`, `_gemm_forms`), at the one tile its launch derives from the generation's facts
    (`Template.derived`), or with `settled` the one it settles on as a call (`KernelOp.lowering` at None:
    the launch's certification, where the gate's compile certifies, refusing a tile whose kernels spill and
    its derivation taking the next); each a family's mainloop only where it takes the call
    (`Template.eligible`). With `every_consumer_count`, each form at one consumer and at the family's most
    (`Family.consumers`) where that tile is legal instead, each case named with its count (`x1`, `x2`).
    With `form`, that form's alone. Each a record (`GemmCase`)."""
    calls = [call for call in _gemm_forms(*GEMM_SHAPES[shape]) if form is None or call[0] == form]
    cases = []
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        for name, launch, args, options in calls:
            ba = launch.bind(*args, **options)
            if not launch.eligible(ba, target):
                continue
            config = launch.derived(ba, target)
            configs = {(f"{name} {config}", None): config}
            if every_consumer_count:
                family = pricing.family_of(config, jnp.bfloat16)
                configs = {}
                for consumers in sorted({1, min(family.consumers, tiling.CONSUMERS)}):
                    # Each consumer keeps its share of the derived tile's rows, else the tile's rows split
                    # among them where its registers hold no more (mma.sync's one-consumer tile, two of
                    # whose shares no consumer holds), at as many of its stages as the block holds (a
                    # one-consumer tile's deeper ring past two consumers' rows); one consumer runs alone, a
                    # cluster being two consumers' (`tiling.Tiles`).
                    shares = dict.fromkeys((config.block_m // config.warpgroups * consumers, config.block_m))
                    # As many programs a multiprocessor as the derived tile's, else one, whose registers its
                    # consumers then share alone.
                    residencies = dict.fromkeys((config.programs, 1))
                    # At the derived step's depth, else twice it.
                    depths = dict.fromkeys((config.block_k, 2 * config.block_k))
                    # At more than one consumer, half the derived tile's columns first, else its own: two
                    # consumers' registers are the scarce ones, so the contract's witness there is the form's
                    # geometry with the fewest registers a consumer (sm120's two-consumer forward spills at
                    # every 256-column tile of the derived one's search). At one, its own first, half it
                    # where the model refuses every tile of its own (an sm100 SwiGLU pair's two chunks; an
                    # H100's one-consumer gated kernel gradient at 256 columns, row 14297).
                    widths = dict.fromkeys((config.block_n // 2, config.block_n) if consumers > 1
                                           else (config.block_n, config.block_n // 2))
                    staged = (_replaced(config, warpgroups=consumers, block_m=rows_, block_n=columns,
                                        block_k=depth, stages=stages, programs=programs,
                                        cluster=config.cluster if consumers > 1 else 1)
                              for columns in widths for rows_ in shares for depth in depths
                              for programs in residencies for stages in range(config.stages, 1, -1))
                    tile = next((tile for tile in staged
                                 if isinstance(tile, tiling.Tiles) and launch.legal(ba, tile, target)),
                                None)
                    if tile is not None:
                        configs[(f"{name} x{consumers} {tile}", consumers)] = tile
            kernel = "dew_tgmm" if isinstance(launch, grouped_matmul.MosaicTgmm) else "dew_gmm"
            for (label, consumers), config in configs.items():
                if settled:
                    # The launch as a call takes it: certification refuses a derived tile whose kernels spill
                    # and the derivation takes the next, as a run's start does, within the gate's compile.
                    case = support.KernelCase(f"{label}, as a call settles it",
                                              lambda launch=launch, ba=ba: launch.lowering(ba, None),
                                              required=launch.legal(ba, config, target))
                else:
                    case = _pinned_case(label, launch, ba, config, kernel, target)
                cases.append(GemmCase(name, config, consumers, case))
    return cases


def _pinned_case(label: str, launch, ba, config, kernel: str, target) -> support.KernelCase:
    """`launch`'s call `ba` compiled at `config` (`KernelOp.lowering`), its `kernel`'s model the template's at
    that tile, required where the tile is legal on `target`."""
    return support.KernelCase(label, lambda: launch.lowering(ba, config),
                              {kernel: _model(launch, ba, config)}, required=launch.legal(ba, config, target))


def _replaced(config, **changes):
    """`config` with `changes`, or its tile type's refusal of them (`tiling.Tiles`' own checks, a
    `ValueError`), which a search passes over."""
    try:
        return dataclasses.replace(config, **changes)
    except ValueError as refusal:
        return refusal


def _model(launch, ba, config) -> resources.RegisterModel:
    """What a launch's model decides at `config` for the call `ba` at its residency (`Tiles.programs`, where
    the launch's own model, `mosaic_gpu.gmm`'s `registers`, decides its register moves, which the gate holds
    its producer to, `producer_failures`), and the shared memory the planner sized it by
    (`resources.shared_bytes` of `launch_of`'s allocations, including barriers), against the kernel's
    own."""
    family = pricing.family_of(config, ba.arguments['tokens'].dtype)
    planned = launch.launch_of(ba, config)
    shared = resources.shared_bytes(family, planned.scope(config.stages))
    return resources.register_model(family, config.warpgroups, launch.registers(ba, config), shared=shared,
                                    producer=planned.producer, programs=config.programs,
                                    moves=mosaic_gpu.MOVES, target=generation.gpu_target())


def _emitted_forms(family) -> set[str]:
    """The forms a family's GEMM launches emit (`PLAIN_FORMS`, `EXACT_FORMS`, `HOOKED_FORMS`, `FP8_FORMS`):
    none without a bundle, the exactly summed ones (every family's model counts a running sum), the hooked
    ones (a prologue over a side tile where its kernels lower one, `Family.takes_prologue_tiles`), the
    paired ones where its launches take a pair whole (`Family.takes_pairs`), the FP8 ones where its products
    take FP8 (`Family.fp8_formats`); where its consumers do not issue their products, none whose step prepares
    them (`Family.issues_in_consumers`: a kernel gradient's consumer zeroes its stage's neighbouring rows
    first, an exactly summed step takes its product apart) but a product's prologue its family's own role
    rewrites the stage by (`mosaic_gpu.prologue_rewritten`, tcgen05's); at every projection, its widths
    padded to whole tiles where they are not (`grouped_matmul._Mosaic._aligned`)."""
    if family is None:
        return set()
    tiled = () if family.takes_prologue_tiles else PROLOGUE_TILED_FORMS
    forms = {*PLAIN_FORMS, *(PAIRED_FORMS if family.takes_pairs else ()), *EXACT_FORMS,
             *(set(HOOKED_FORMS) - set(tiled)),
             *(FP8_FORMS if family.fp8_formats else ())}
    if not family.issues_in_consumers:
        # A dense kernel gradient's step prepares nothing (`mosaic_gpu.rows_unstaged`); a prologue's does.
        rewritten = mosaic_gpu.prologue_rewritten(family, lambda rows: rows)
        forms = {form for form in forms
                 if (form.startswith("dense") or ("kernel gradient" not in form and form not in EXACT_FORMS))
                 and (form not in PROLOGUE_FORMS or (rewritten and "kernel gradient" not in form))}
    return forms


@pytest.mark.parametrize("shape", GEMM_SHAPES)
@pytest.mark.parametrize("generation_name", generations(*gate_generations(stated=True)))
def test_every_gemm_form_derives_a_tile_at_every_shape(generation_name, shape):
    """Every GEMM Mosaic GPU launch form a generation emits derives a tile at every real projection
    (`_gemm_mainloop_cases`), each on the most capable issuer whose bundle takes it (`bundles.groups`, its
    launches stating their tiles' accumulators): a B200's kernel gradients and exact sums, which tcgen05's
    bundle refuses, on mma.sync's (row 4727). An eligibility regression fails here rather than leaving the
    compile gate fewer cases."""
    cases = _gemm_mainloop_cases(generation_name, shape)
    forms, wanted = {case.form for case in cases}, _gate_forms(generation_name)
    # A grouped call's tile stores each group's rows by TMA from a row known only as it runs, so its staged
    # rows must be whole 128-byte units (row 14182: an RTX PRO 6000 faults otherwise, M-FS-115); a grouped
    # form whose output rows are none may derive no Mosaic tile, its call routed elsewhere. Every other form,
    # and every form at an aligned width, derives one.
    assert forms <= wanted and wanted - forms <= _grouped_unaligned(generation_name, shape), wanted - forms



def _grouped_unaligned(generation_name: str, shape: str) -> set[str]:
    """The gate's forms at `shape` that store a grouped call's rows by TMA (a `gmm` launch, neither dense nor
    scattered, its padding family, `_families`' first as `_aligned` reads it, staging its outputs by TMA,
    `Transport.stores_chunks`) into rows of no whole 128-byte units at the width its launch's tiles pad it
    to (`_aligned_extents`' whole tiles, as its derivation reads it: a partial last tile's chunks are its
    whole tiles') in a dtype it stores (`_stored_dtypes`, its epilogue's outputs'): those a grouped call's
    alignment may leave without a Mosaic tile (row 14182)."""
    found = set()
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        for form, launch, operands, options in _gemm_forms(*GEMM_SHAPES[shape]):
            if (form not in _gate_forms(generation_name) or not isinstance(launch, grouped_matmul.MosaicGmm)
                    or options.get("dense") or options.get("scatter") is not None):
                continue
            ba = launch.bind(*operands, **options)
            families = launch._families(ba, target)
            if not families or not families[0].stores_chunks:
                continue
            width = launch._aligned_extents(ba, families[0], target, config=None)[1]["width"]
            if any(width * jnp.dtype(dtype).itemsize % copies.SHARED_ALIGNMENT
                   for dtype in grouped_matmul._stored_dtypes(ba)):
                found.add(form)
    return found

def _gate_forms(generation_name: str) -> set[str]:
    """The forms a generation's GEMM launches emit (`_emitted_forms`), each on the most capable issuer
    whose bundle takes it (`bundles.groups`): what its compile gate holds."""
    forms, taken = set(), set()
    for group in bundles.groups(generation_name, jnp.bfloat16, stated=True):
        own = _emitted_forms(group[0]) - taken
        taken |= own
        forms |= own
    return forms


def _gate_cases(generation_name: str, form: str) -> list:
    """A form's cases at the projections whose calls differ in what their kernels are built from, each at
    the tile its launch settles on as a call (`_gemm_mainloop_cases`' `settled`): one projection of each
    derived tile, boundary and walk (`_gate_key`), a call the gate traces whole (certification settles a tile
    by its whole call), not every projection that derives the same kernel structure again. Derived where they
    compile, in the gate's refusals (`report.refusals`)."""
    kept: dict = {}
    for shape in GEMM_SHAPES:
        for case in _gemm_mainloop_cases(generation_name, shape, form=form, settled=True):
            kept.setdefault(_gate_key(GEMM_SHAPES[shape], case.tile), case)
    return list(kept.values())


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


def _by_form(names: tuple[str, ...], forms_of: Callable[[str], set[str]]) -> list:
    """A test each form `forms_of(generation)` names for each generation of `names`, marked as
    `generations` marks it: `(generation, form)`, stated without deriving a tile, so collecting the
    module derives nothing (row 5492: a derivation of every case at import cost each of the gate's rows
    ~41 s)."""
    return [pytest.param(name, form, marks=param.marks, id=f"{name}-{form}")
            for param in generations(*names) for name in param.values for form in sorted(forms_of(name))]


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "form"), _by_form(gate_generations(stated=True), _gate_forms))
def test_each_gemm_mainloop_compiles_at_its_picks_within_each_gpus_resources(generation_name, form):
    """Every distinct GEMM Mosaic GPU kernel of a form a generation runs at a real projection (`_gate_cases`),
    a test each form, at the tile its launch settles on as a call (its certification refusing a derived tile
    whose kernels spill, its derivation taking the next), compiled by Mosaic for a compile-only device of the
    generation on this CPU through ptxas, with the JAX this checkout pins. Required launches must spill
    nothing under every CUDA build the gate judges and state the model its shared bytes are checked by;
    compiler errors and missing reports fail any. A tile another build's certification would settle on
    before or past the gate build's goes unqualified here, as a tile a build stepped down to did when the gate
    compiled the derived tile (row 10766). Beside them, each launch form of the form's family
    contract (`_contract_cases`: each consumer count) lowers within the block spilling nothing, before any
    consumer adopts a Family head; no version guard skips it."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    # The gate's certifications refuse within its own refusals, none of them read by another test's
    # derivation (`report.refusals`).
    with report.refusals():
        cases = [each.case for each in _gate_cases(generation_name, form)]
        contract = ([each.case for each in _contract_cases(generation_name, form)]
                    if form in _family_forms(generation_name) else [])
        assert cases
        # The contract's witnesses first, each its own kernels' first compile in the process, whose reports
        # the gate reads (Mosaic compiles a module once a process); the gate's launches then certify as they
        # trace.
        found = compile_mosaic_kernels(contract + cases, generation_name)
    failed = failures(found) + mosaic_failures(found[:len(contract)])
    required = [record for case, record in zip(cases, found[len(contract):], strict=True) if case.required]
    failed += mosaic_failures(required, traced_models=True)
    assert not failed, "\n".join(failed)
    assert all(record["kernels"] and all(not kernel["unread"] for kernel in record["kernels"])
               for record in found)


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


@lowers("sm100")
@pytest.mark.parametrize("name", GATHERED_ON_A_B200)
def test_a_b200s_gathered_launch_certifies_its_tcgen05_tile_at_its_first_compile(name):
    """Each of the B200's gathered launches, certified on a compile-only B200 as a run takes it
    (`tuning.KernelOp.taken`), takes its derived tcgen05 128 x 128 tile at one certification, nothing
    spilling: its producer, which gathers a step's rows, starts at its ladder's top (`producers.started`, the
    program's entry share). At setmaxnreg's least each spilled its load warp's gathers (row 6783): the
    kernel gradients stepped to 128 x 64 and then to mma.sync, three certifications each; from the least
    up the ladder, two each, the input gradient two where a constant 40 had held it at one."""
    from dew.nn.kernels.generation import compile_only_gpus

    launch, arguments = _gathered_on_a_b200(name)
    [device] = compile_only_gpus("sm100", 1)
    with report.refusals(), generation.assumed("sm100"), report.certifying(device):
        before = len(report.certifications())
        tile = launch.taken(arguments)
        certified = report.certifications()[before:]
    assert (tile.family.startswith("tcgen05"), tile.block_m, tile.block_n) == (True, 128, 128), tile
    assert tile.producers.of(launch.KERNEL) is not None, tile
    assert len(certified) == 1, [(each.config, [b.spills for b in each.refused]) for each in certified]
    assert not certified[-1].refused


@COMPILES_ON_CPU
@lowers("sm100")
@pytest.mark.parametrize("name", GATHERED_ON_A_B200)
def test_a_b200s_gathered_launch_fits_its_derived_resources(name):
    """Each of the B200's gathered launches compiles at its derived tile as its model plans it
    (`mosaic_failures`): the shared memory the planner sized, its gathered stream's barriers among it (row
    5358: planned as plain ones, 976 bytes short), and the producer registers its schedule lowers to."""
    from kernel_compile import compile_mosaic_kernels, mosaic_failures

    from dew._devices import cuda_builds

    launch, arguments = _gathered_on_a_b200(name)
    with report.refusals(), generation.assumed("sm100"):
        tile = launch.derived(arguments, generation.gpu_target())
        assert tile is not None
        found = compile_mosaic_kernels([support.KernelCase(name, lambda: launch.lowering(arguments, tile),
                                                           {launch.KERNEL: _model(launch, arguments, tile)})],
                                       "sm100")
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)

    if cuda_builds() == ['cuda13']:
        # Row 5759: the offline PTX assembly and the CUDA13 plugin's own cubin must agree on the
        # actual gathered producer, not merely both fit a cap. A cuda12-only compile rebuilds it.
        for kernel in found[0]['kernels']:
            binary = kernel['binary_registers'], kernel['binary_spilled']
            assert (kernel['registers'], kernel['spilled']) == binary, kernel


def test_a_refused_gathering_producer_offers_its_whole_ladder_and_its_refused_tile_is_no_pick():
    """The B200's gathered input gradient's derived tile, its producer at its ladder's top
    (`producers.started`), refused as a compile finding its kernel spilling refuses it
    (`report.refuse_launch`): its rungs (`_Mosaic.rungs`) are offered whole, each a lower producer above the
    least, though no compile refused any of them, so certification asks them in turn, the first that holds
    taken (`tuning.KernelOp._climbed`); the refused tile is no pin or stored pick (`pinnable`)."""
    launch, arguments = _gathered_on_a_b200("input gradient, its rows gathered")
    with report.refusals(), generation.assumed("sm100"):
        tile = launch.derived(arguments, generation.gpu_target())
        least = resources.facts().raises().lowest
        report.refuse_launch(launch, arguments, tile, {launch.KERNEL})
        ladder = [tile.producers.of(launch.KERNEL),
                  *(rung.producers.of(launch.KERNEL) for rung in launch.rungs(arguments, tile))]
        pinnable = launch.pinnable(arguments, tile)
    assert len(ladder) > 2 and all(high > low > least for high, low in itertools.pairwise(ladder)), ladder
    assert not pinnable


@lowers("sm90")
@pytest.mark.parametrize("name", GATHERED_ON_A_B200)
def test_an_h100s_gathered_launch_certifies_its_tile_at_its_first_compile(name):
    """The B200's gathered launches certified on a compile-only H100 as a run takes them: each at its first
    compile, nothing spilling, its producer at setmaxnreg's least, as its warpgroup MMA's consumers hold
    their accumulators in registers (`producers.started`): at its entry share the producer left them 168,
    which spilled, the kernel gradient certified at its sixth compile (train 952 F2)."""
    from dew.nn.kernels.generation import compile_only_gpus

    launch, arguments = _gathered_on_a_b200(name)
    [device] = compile_only_gpus("sm90", 1)
    with report.refusals(), generation.assumed("sm90"), report.certifying(device):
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
    (`.maxntid`), no further warpgroup rewriting each step (em35d: a third, 384 threads, 6.7x cuBLAS's
    instructions in that role's predicated LDSM, PRMT and SEL), compiled within its resources."""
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


@functools.cache
def _contract_cases(generation_name: str, form: str | None = None) -> list:
    """Each launch form of a family's contract (`_family_forms`; or `form` alone) at each consumer count
    (`_gemm_mainloop_cases(every_consumer_count=True)`), at the first projection whose rows give it a legal
    tile (two consumers' rows past a few rows a MoE expert takes, mma.sync's): a form only another bundle of
    the generation emits (a B200's gated forward, tcgen05's rewritten prologue beside mma.sync's contract)
    is that bundle's, compiled at the gate's picks."""
    found: dict = {}
    contract = _family_forms(generation_name)
    target_forms = ({form} & contract) if form is not None else contract
    for shape in GEMM_SHAPES:
        for case in _gemm_mainloop_cases(generation_name, shape, every_consumer_count=True, form=form):
            if case.form in contract:
                found.setdefault((case.form, case.consumers), case)
        if target_forms.issubset({key[0] for key in found}):
            by_form = {name: pricing.family_of(case.tile, jnp.bfloat16) for (name, _), case in found.items()}
            if all(all((name, count) in found
                       for count in {1, min(by_form[name].consumers, tiling.CONSUMERS)})
                   for name in target_forms):
                break
    return list(found.values())


def _family_forms(generation_name: str) -> set[str]:
    """The forms a generation's most capable bundle emits (`_emitted_forms`): its family contract's."""
    return _emitted_forms(bundles.of(generation_name, jnp.bfloat16))


@pytest.mark.parametrize("generation_name", generations(*gate_generations()))
def test_each_family_emits_every_launch_form_at_each_consumer_count(generation_name):
    """The whole contract a Mosaic GPU Family bundle offers its templates is present: every launch form it
    emits (`_emitted_forms`: plain and transposed right operands, 16-bit and fp32 stores, fixed and streamed
    side vectors and tiles, several outputs, the running sum) at one consumer and at the family's most
    (`_contract_cases`), each form among those the compile gate compiles for the generation, where its
    contract compiles beside its picks. A form's most consumers are those of the family its launch derives
    on (a B200's GEMM forms tcgen05's, one consumer, where its contract bundle, mma.sync's fed rings, takes
    two)."""
    family = bundles.of(generation_name, jnp.bfloat16)
    assert family is not None
    # Every contract form is compiled beside the gate's picks (`test_each_gemm_mainloop_compiles_...`).
    assert generation_name in {name for param in generations(*gate_generations(stated=True))
                               for name in param.values}
    assert _family_forms(generation_name) <= _gate_forms(generation_name)
    cases = _contract_cases(generation_name)
    launched = {case.form: pricing.family_of(case.tile, jnp.bfloat16) for case in cases}
    assert set(launched) == _emitted_forms(family), sorted(_emitted_forms(family) ^ set(launched))
    expected = {(form, count) for form, emitting in launched.items()
                for count in {1, min(emitting.consumers, tiling.CONSUMERS)}}
    got = {(case.form, case.consumers) for case in cases}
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

    from dew.training.ahead import compile_only_tpus

    device = compile_only_tpus(TPU_TOPOLOGIES[tpu])[0]
    target = generation.gpu_target(device.device_kind)
    assert (target.generation, generation.tpu(target)) == (tpu, True), device.device_kind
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
"""Qwen3.5-4B's up and down projections at 8192 tokens on a TPU v5e and v6e, forward and kernel gradient, at
the tile each derives, the down projection's kernel gradient at the 1152 x 1280 x 512 tile it held 33.30 MiB
at past a v6e's 32 (row 14248), and the up projection's kernel gradient over four groups whose boundaries
fall within 1024-row steps at 512 x 512 x 1024, whose neighbours' rows its boundary steps zero, 0.48 MiB past
its statement selected whole (row 14327, probe/gemm-40-v4); a dense case's groups None."""


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("case", list(TPU_STATED))
def test_a_tpu_gemm_tile_compiles_within_the_vmem_its_derivation_states(case):
    """A TPU GEMM's tile (`TPU_STATED`) states scoped VMEM within its core's and compiles for a compile-only
    TPU with libtpu's scoped VMEM limited to what it states (`staged_bytes`): its accumulators held in VMEM in
    place and its tiles stored with no tile-sized value beside them (`mosaic_tpu.VALUES`). Carried, a v5e's
    1024 x 1024 x 512 product held 0.5 MiB past what it stated and the v6e's down projection's kernel
    gradient at 1152 x 1280 x 512 33.30 MiB, now 22.64 (rows 10152, 14248, 14318; probe/gemm-40-v0, v4); its
    outputs staged once where every store is a whole tile (`allocations.stores_whole`), and a grouped kernel
    gradient's boundary steps zeroing their neighbours' rows a slab at a time (row 14327)."""
    from jax.sharding import Mesh, make_single_device_sharding

    from dew.training.ahead import compile_only_tpus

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
        assert stated <= target.scoped_vmem and launch.legal(bound, tile, target), (tile, stated)

        def gemm(x, y):
            group = jnp.asarray(group_sizes, jnp.int32)
            if gradient:
                return mosaic_gpu.tgmm(x, y, group, tiles=tile, out_dtype=jnp.float32, multiprocessors=1,
                                       dense=dense)
            return mosaic_gpu.gmm(x, y, group, tiles=tile, transpose_rhs=False, out_dtype=jnp.bfloat16,
                                  multiprocessors=1, dense=dense)

        with jax.set_mesh(Mesh(np.array([device]), ("data",))):
            lowered = jax.jit(gemm).trace(*args).lower(lowering_platforms=("tpu",))
    lowered.compile(compiler_options={"xla_tpu_scoped_vmem_limit_kib": str(-(-stated // 1024))})


@COMPILES_FOR_TPU
@pytest.mark.usefixtures("libtpu_shared")
@pytest.mark.parametrize("tpu", sorted(TPU_TOPOLOGIES))
def test_each_gemm_tpu_mainloop_compiles_at_its_picks_with_libtpu(tpu):
    """The GEMM template's launches on a TPU core (the MXU's bundle: `MosaicGmm` forward and input gradient,
    `MosaicTgmm`), at the tile each derives from the TPU's facts (its scoped VMEM a measurement's: v5e and
    v5p 16 MiB, v6e and TPU7x 32 MiB, M-EM-37 and FS-9026-VMEM4/5), compiled by libtpu for a compile-only TPU
    of each generation Dew states a topology of (`GpuTarget.compile_topology`, a v5p's and a TPU7x's among
    them, row 9026) on this CPU."""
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
            if not launch.eligible(ba, target):
                continue
            config = launch.derived(ba, target)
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


def _projected(local: bool):
    """A dense projection's forward and backward through the GEMM template (`gemm.gemm`, its launch chosen,
    as the dense selector picks XLA's dot), the gradient in both operands: its rows per shard
    (`sharding.manual_map`) where `local`, else left to the partitioner."""
    from dew.nn import sharding
    from dew.nn.kernels import gemm

    def projected(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    def step(x, w):
        # Mapped as it traces, on the mesh its program lowers for (`manual_map` reads the mesh in context).
        specs = (PartitionSpec("data"), PartitionSpec())
        forward = sharding.manual_map(projected, specs, PartitionSpec("data")) if local else projected
        with generation.chosen(grouped_matmul="mosaic"):
            return jax.grad(lambda x, w: forward(x, w).astype(jnp.float32).sum(), argnums=(0, 1))(x, w)

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    return step, (shaped((ROUTED_ROWS, ROUTED_DEPTH)), shaped((ROUTED_DEPTH, ROUTED_WIDTH)))


@COMPILES_ON_CPU
@pytest.mark.parametrize("local", [True, False], ids=["per-shard", "partitioned"])
def test_a_routes_launches_run_per_shard_with_only_their_planned_collectives(local):
    """A dense projection's forward and backward through the GEMM template, its rows split over two
    compile-only H100s and compiled for them: run per shard (`sharding.manual_map`), both gradients launch
    (the forward's product, which no gradient reads, is the program's to drop), each reading its shard's
    rows (the cotangent's, the input's), and the program sums by one all-reduce over the rows' axis (the
    weight's gradient) and moves nothing (`kernel_compile.Expected`, its route evidence). Left to the
    partitioner, the same evidence refuses the program (a null control): an opaque launch's operands
    gathered to every device, or no program at all."""
    from kernel_compile import Expected, compile_mosaic_kernels, route_failures

    expected = Expected(axes=(("data", 2),), specs=(PartitionSpec("data"), None),
                        launches=frozenset({"dew_gmm", "dew_tgmm"}),
                        shards={"dew_gmm": (ROUTED_ROWS // 2, ROUTED_WIDTH), "dew_tgmm": (ROUTED_ROWS // 2,
                                                                                     ROUTED_DEPTH)},
                        collectives=frozenset({("all-reduce", frozenset({"data"}))}))
    cases = [support.KernelCase("projection", lambda: _projected(local), expected=expected)]
    found = compile_mosaic_kernels(cases, "sm90")
    failed = route_failures(cases, found)
    assert (failed == []) == local, failed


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
    with report.refusals():
        for form in ("forward", "input gradient", "kernel gradient"):
            cases = _gate_cases("sm80", form)
            assert any(each.case.required for each in cases), form
            for each in cases:
                fn, specs = each.case.call()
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
                    bounded += [(each.case.name, call.name)] * sum(found)
                if each.case.required and not copies:
                    uncopied.append(each.case.name)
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
def test_an_amperes_gpt_oss_projection_runs_the_template_named_for_it():
    """gpt-oss-120b's 2880-wide expert projection, forward and backward, the template named, compiled for a
    compile-only A100: its program launches the template's grouped product and kernel gradient, a product
    reading the experts' matrices whole (`kernel_compile.Expected`, its route evidence). Every tile width
    dividing 2880 is an odd multiple of 64, whose ragged store's one-row rung no warpgroup's strided layout
    holds: the template refused each such tile, so the call it was named for (row 4474), until that rung was
    copied in a row's layout (`swizzling.copied`)."""
    from kernel_compile import Expected, compile_mosaic_kernels, route_failures

    expected = Expected(axes=(("data", 1),), specs=(None, None, None),
                        launches=frozenset({"dew_gmm", "dew_tgmm"}), shards={"dew_gmm": (4, 2880, 2880)})
    cases = [support.KernelCase("gpt-oss projection", _gpt_oss_projected, expected=expected)]
    assert route_failures(cases, compile_mosaic_kernels(cases, "sm80")) == []


@COMPILES_ON_CPU
def test_a_route_whose_launch_runs_no_trip_does_not_take_it():
    """A route's launches are those its run reaches: the template's grouped product named inside a loop of no
    trips lowers all the same, and its route evidence (`kernel_compile.Expected`) states no launch of it,
    so a case expecting one fails (`route_failures`), under every build its GPUs run."""
    from kernel_compile import Expected, compile_mosaic_kernels, judged_builds, route_failures

    from dew.nn.kernels import gemm

    def step(x, w, sizes):
        def trip(_, total):
            with generation.chosen(grouped_matmul="mosaic"):
                return total + gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

        return jax.lax.fori_loop(0, 0, trip, jnp.zeros((), jnp.float32))

    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    operands = (shaped((256, 512)), shaped((2, 512, 512)), jax.ShapeDtypeStruct((2,), jnp.int32))
    expected = Expected(axes=(("data", 1),), specs=(None, None, None), launches=frozenset({"dew_gmm"}))
    cases = [support.KernelCase("a projection of no trips", lambda: (step, operands), expected=expected)]
    found = compile_mosaic_kernels(cases, "sm80")
    failed = route_failures(cases, found)
    assert len(failed) == len(judged_builds("sm80")), failed
    assert all(failure.startswith("a projection of no trips") and "no launch of dew_gmm" in failure
               for failure in failed), failed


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


@COMPILES_ON_CPU
def test_an_hoppers_blockwise_fp8_product_runs_the_template_named_for_it():
    """A blockwise-scaled FP8 MoE projection, the template named, compiled for a compile-only H100: its
    program launches the template's grouped product, reading the experts' FP8 matrices whole
    (`kernel_compile.Expected`, its route evidence; row 4518)."""
    from kernel_compile import Expected, compile_mosaic_kernels, route_failures

    expected = Expected(axes=(("data", 1),), specs=(None,) * 5, launches=frozenset({"dew_gmm"}),
                        shards={"dew_gmm": (8, 768, 2048)})
    cases = [support.KernelCase("blockwise fp8", _blockwise_projected, expected=expected)]
    assert route_failures(cases, compile_mosaic_kernels(cases, "sm90")) == []


def _nvfp4_projected(rows: int, named: str | None):
    """An NVFP4 projection of `rows` rows (`gemm.nvfp4_product`, Llama-3-8B's up: 4096 deep, 14336 wide),
    its kernel `named`, else the selector's."""
    from dew.nn.kernels import formats, gemm

    matrix = formats.NvFp4.of(jnp.zeros((4096, 14336), jnp.float32),
                              jnp.ones((256, 14336), jnp.float8_e4m3fn), 1.0)

    def product(lhs):
        with generation.chosen(**({} if named is None else {"nvfp4": named})):
            return gemm.nvfp4_product(lhs, matrix, out_dtype=jnp.bfloat16)

    return product, (jax.ShapeDtypeStruct((rows, 4096), jnp.bfloat16),)


@COMPILES_ON_CPU
@pytest.mark.parametrize(("rows", "named"), [(64, "packed"), (16, None)], ids=["named", "decode-cell"])
def test_an_amperes_nvfp4_product_compiles_and_runs_its_packed_kernel(rows, named):
    """An NVFP4 projection on a compile-only A100, its packed kernel named, or at a decode step's rows with no
    kernel named (`grouped_cells.NVFP4_CELLS`' A100 decode cell, receipt W13-a100-4-M-NS-8b-a100: 2.6-3.6x the
    matrix decoded once a call): its program launches the template's packed product
    (`kernel_compile.Expected`, its route evidence), which ptxas compiles, its E2M1 codes decoded by their
    form's traced reading (`BitForm.traced`, row 3733), its E4M3 block scales by integer arithmetic
    (`bits.scales_decoded`) where their FP8 conversion took sm89's `cvt .e4m3x2` and an A100's ptxas refused
    the kernel (W8-a100, M-NS-8; row 3621)."""
    from kernel_compile import Expected, compile_mosaic_kernels, route_failures

    expected = Expected(axes=(("data", 1),), specs=(None,), launches=frozenset({"dew_gmm"}))
    cases = [support.KernelCase(f"nvfp4 {rows} rows", functools.partial(_nvfp4_projected, rows, named),
                                expected=expected)]
    assert route_failures(cases, compile_mosaic_kernels(cases, "sm80")) == []


@pytest.mark.parametrize("rows", [1, 16, 64])
@pytest.mark.parametrize(("depth", "width"), [(4096, 4096), (4096, 14336), (14336, 4096)],
                         ids=["q/o", "up", "down"])
def test_a_hoppers_nvfp4_decode_tile_bands_its_columns_and_stages_unrestaged(depth, width, rows):
    """Llama-3-8B's NVFP4 projections at a decode step's rows on an H100, the selector's packed launch
    (traced, `tuning.seen`): at 64 rows, which no swap takes (a role's rows), its tile's planar snake bands
    every column tile a wave reaches (its one row tile spanned, `resources.band`: 64 column tiles a band at
    q/o and down, 128 of up's 224), as the parent of row 5874 did where the balanced band of 8 ran 2x slower
    (M-FS-89c/d); at 1 and 16 rows, its swapped call's derived tile (`_swapped_tile`: warpgroup MMA's
    fed ring) keeps its outputs unrestaged, which ran 1.65x slower restaged to four stages at (32, 1)
    (M-FS-89c/d)."""
    from dew.nn.kernels import formats

    held = formats.NvFp4(jax.ShapeDtypeStruct((width, depth // 8), jnp.uint32),
                         jax.ShapeDtypeStruct((width, depth // 16), jnp.float8_e4m3fn),
                         jax.ShapeDtypeStruct((), jnp.float32))
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        with tuning.seen() as launches:
            jax.eval_shape(lambda lhs, held: gemm.nvfp4_product(lhs, held, out_dtype=jnp.bfloat16),
                           jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16), held)
        packed = [(observed.op, observed.config, observed.arguments) for observed in launches
                  if isinstance(observed.op, grouped_quantized.MosaicPackedGmm)]
        assert packed, launches
        for op, config, ba in packed:
            assert isinstance(config, tiling.Tiles), config
            swapped = op._swapped_tile(ba, target)
            if rows == 64:
                columns = width // config.block_n
                assert swapped is None and not config.swapped, config
                assert config.grid_block_n == 1 << (min(columns, 132).bit_length() - 1), config
            else:
                assert swapped is not None and swapped.staging is None, swapped


@pytest.mark.parametrize(("generation_name", "family", "cluster", "searched", "walked", "width", "band"), [
    ("sm100", "tcgen05.pair", 2, 256, 256, 3072, 8), ("sm90", "wgmma", 1, 256, 1, 131072, 128)],
    ids=["pair's columns", "walked rows"])
def test_a_bands_columns_are_its_clusters_and_its_rows_the_walked_ones(generation_name, family, cluster,
                                                                      searched, walked, width, band):
    """A derived tile's band (`derivation._shaped`, `resources.band`) over one row tile: a B200 pair's
    128 x 128 CTAs hold 256 columns a tile (`pricing.tile_columns`), so 3072 columns are 12 column tiles and
    the band 8 (not 16 of 24 counted a CTA's, a walk of one remainder, theme 5874's review); a call whose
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


def test_a_hoppers_nvfp4_decode_runs_its_packed_kernel():
    """An NVFP4 projection at a decode step's 16 rows on a compile-only H100, no kernel named
    (`grouped_cells.NVFP4_CELLS`' H100 decode cell, receipt W7-gh200-8-M-NS-8-h100: 2.4-4.5x the matrix
    decoded once a call): its program launches the template's packed product (`kernel_compile.Expected`, its
    route evidence)."""
    _assert_launches("sm90", "nvfp4 16 rows", functools.partial(_nvfp4_projected, 16, None), 1, "dew_gmm")


def test_a_hoppers_nvfp4_prefill_shares_its_stage_decode():
    """An NVFP4 projection at a prefill's 4096 rows on a compile-only H100, its packed kernel named: its
    consumers share each stage's decode, each its share of the columns, meeting at a named barrier
    (`packed.shared_decode`, row 3621's prefill), which ptxas compiles (`kernel_compile.Expected`)."""
    _assert_launches("sm90", "nvfp4 4096 rows", functools.partial(_nvfp4_projected, 4096, "packed"), 1,
                     "dew_gmm")


def _gathered_projection():
    """An expert projection of gathered rows (`gemm.gemm`'s `gather`: Qwen3-30B-A3B's gate|up, 2048 deep and
    768 wide, eight experts, 1024 tokens of top-2 slots), its tokens read where they lie."""
    from dew.nn.kernels import gemm

    sizes = jnp.full((8,), 256, jnp.int32)

    def product(tokens, table, first, second):
        # Both projections, stacked: the gate's and the up's.
        return jnp.stack(gemm.gemm(tokens, first, sizes, out_dtype=jnp.bfloat16,
                                   out_dtypes=(jnp.bfloat16,) * 2, paired=second, gather=table))

    return product, (jax.ShapeDtypeStruct((1024, 2048), jnp.bfloat16),
                     jax.ShapeDtypeStruct((2048,), jnp.int32),
                     *(jax.ShapeDtypeStruct((8, 2048, 768), jnp.bfloat16),) * 2)


def test_a_hoppers_gathered_projection_runs_the_template_producers_gather():
    """A paired expert projection of gathered rows on a compile-only H100 (row 1376): its own cell
    ('grouped forward gathered', which no old route reads), its program launching the template's grouped
    product, whose producer warpgroup gathers each step's rows by cp.async into the swizzled ring
    (`gathered.Ring`), which ptxas compiles (`kernel_compile.Expected`, its route evidence)."""
    _assert_launches("sm90", "gathered projection", _gathered_projection, 4, "dew_gmm")


def test_a_b200s_gathered_projection_runs_the_template_load_warps_gathers():
    """A paired expert projection of gathered rows on a compile-only B200 (row 1376): its program launches the
    template's grouped product on tcgen05's bundle, whose load warp gathers each step's rows by TMA's
    four-row gathers (`gathered.Committed`), which ptxas compiles (`kernel_compile.Expected`)."""
    _assert_launches("sm100", "gathered projection", _gathered_projection, 4, "dew_gmm")


def _gathered_projection_gradient():
    """The reverse pass of an expert projection of gathered rows whose rows land at their slots (`gemm.gemm`'s
    `gather` and `scatter`: Qwen3-30B-A3B's 2048-deep, 768-wide experts, eight, 1024 tokens of top-2 slots),
    its kernel gradient reading the tokens and the cotangent where they lie (`gemm_t`'s `gather`)."""
    from dew.nn.kernels import gemm

    sizes = jnp.full((8,), 256, jnp.int32)

    def gradient(tokens, table, slots, matrices, cotangent):
        def product(tokens, matrices):
            return gemm.gemm(tokens, matrices, sizes, out_dtype=jnp.bfloat16, gather=table, scatter=slots)

        return jax.vjp(product, tokens, matrices)[1](cotangent)

    return gradient, (jax.ShapeDtypeStruct((1024, 2048), jnp.bfloat16),
                      *(jax.ShapeDtypeStruct((2048,), jnp.int32),) * 2,
                      jax.ShapeDtypeStruct((8, 2048, 768), jnp.bfloat16),
                      jax.ShapeDtypeStruct((2048, 768), jnp.bfloat16))


def test_a_hoppers_gathered_projections_reverse_pass_reads_its_rows_where_they_lie():
    """The reverse pass of a gathered, scattered expert projection on a compile-only H100 (row 1376): its
    program launches the template's kernel gradient, whose producer gathers each step's token rows and
    cotangent rows by cp.async (`gathered.Ring`), which ptxas compiles (`kernel_compile.Expected`)."""
    _assert_launches("sm90", "gathered projection gradient", _gathered_projection_gradient, 5, "dew_tgmm")


def test_a_b200s_gathered_projections_reverse_pass_reads_its_rows_on_the_template():
    """The reverse pass of a gathered, scattered expert projection on a compile-only B200 (row 4852): its
    kernel gradient on the template's next issuer, mma.sync's consumer-fed rings, whose loading consumer
    gathers each step's token and cotangent rows by cp.async (`gathered.Ring`), which ptxas compiles."""
    _assert_launches("sm100", "gathered projection gradient", _gathered_projection_gradient, 5, "dew_tgmm")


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


def test_an_hoppers_blockwise_fp8_kernel_gradient_runs_the_template_named_for_it():
    """A blockwise-scaled FP8 kernel gradient, the template named, compiled for a compile-only H100: its
    program launches the template's kernel gradient (`kernel_compile.Expected`, its route evidence; row
    4518)."""
    _assert_launches("sm90", "blockwise fp8 gradient", _blockwise_gradient, 4, "dew_tgmm")


def _assert_launches(target: str, name: str, case, operands: int, launch: str):
    """`case`, compiled for a compile-only `target` on one device, its `operands` unplaced, launches the
    template's `launch` (`kernel_compile.Expected`, its route evidence)."""
    from kernel_compile import Expected, compile_mosaic_kernels, route_failures

    expected = Expected(axes=(("data", 1),), specs=(None,) * operands, launches=frozenset({launch}))
    cases = [support.KernelCase(name, case, expected=expected)]
    assert route_failures(cases, compile_mosaic_kernels(cases, target)) == []


def _mx_projection():
    """An MX MoE projection (`gemm.mxfp8_product`: 2048 deep, 768 wide, eight experts of whole 128-row
    blocks) through the template named."""
    from dew.nn.kernels import formats, gemm

    def product(rows, matrices):
        with generation.chosen(mxfp8="mosaic"):
            return gemm.mxfp8_product(formats.MxFp8.quantized(rows), formats.MxFp8.quantized(matrices),
                                      jnp.asarray([4, 12, 8, 4, 4, 8, 8, 16]), out_dtype=jnp.bfloat16)

    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    return product, (f32((8192, 2048)), f32((8, 768, 2048)))


def test_a_blackwells_mx_product_runs_the_template_named_for_it():
    """An MX MoE projection, the template named, compiled for a compile-only B200: its program launches the
    template's grouped product (`kernel_compile.Expected`, its route evidence), each 32 depths of its FP8
    operands scaled in the block-scaled tensor cores' products (row 4519)."""
    _assert_launches("sm100", "mx projection", _mx_projection, 2, "dew_gmm")


def test_an_mx_products_tile_holds_its_block_scale_rings_in_tensor_memory_too():
    """An MXFP8 projection's tile on a B200 is legal only where its accumulators and its block-scale rings'
    tensor memory, live in one scope, fit the device's 512 columns (`stream_tensor_columns`, its rings'
    physical columns in the layout they are allocated in): 128 x 256 at two 128-deep stages, its
    accumulators' 512 columns beside its rings' 24 more, refused (B7: the fork's allocator raised at
    lowering); the tile its launch derives, legal."""
    from kernel_compile import lowered_for

    product, specs = _mx_projection()
    with generation.assumed("sm100"), tuning.seen() as seen:
        lowered_for(product, specs, "sm100")
    taken = [(observed.op, observed.config, observed.arguments) for observed in seen
             if isinstance(observed.op, grouped_quantized.MosaicMxGmm)]
    assert taken
    wide = tiling.Tiles(128, 256, 128, 2, 1, warpgroups=1, family="tcgen05")
    with generation.assumed("sm100"):
        target = generation.gpu_target()
        assert all(op.legal(ba, config, target) and not op.legal(ba, wide, target)
                   for op, config, ba in taken)
        # Its rings' tensor memory, as the layout they are allocated in takes it: a's 8 columns and b's two
        # 128-row tiles' 16.
        family = pricing.family_of(wide, jnp.float8_e4m3fn)
        op, _, ba = taken[0]
        assert family.stream_tensor_columns(op._allocations(ba, wide, family).blocks, wide.stages) == 24


def _nvfp4_block_projection():
    """An NVFP4 MoE projection, both operands E2M1 (`gemm.nvfp4_block_product`: 2048 deep, 768 wide, eight
    experts of whole 128-row blocks) through the template named."""
    from dew.nn.kernels import formats, gemm

    def product(rows, matrices):
        with generation.chosen(nvfp4_block="mosaic"):
            operands = (formats.NvFp4Block.quantized(rows), formats.NvFp4Block.quantized(matrices))
            return gemm.nvfp4_block_product(*operands, jnp.asarray([4, 12, 8, 4, 4, 8, 8, 16]),
                                            out_dtype=jnp.bfloat16)

    f32 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)
    return product, (f32((8192, 2048)), f32((8, 768, 2048)))


def test_a_blackwells_nvfp4_product_runs_the_template_named_for_it():
    """An NVFP4 MoE projection, the template named, compiled for a compile-only B200: its program launches
    the template's grouped product (`kernel_compile.Expected`), each sixteen depths of its E2M1 operands
    scaled by their E4M3 scales in the block-scaled tensor cores' products (`kind::mxf4nvf4`, row 4519)."""
    _assert_launches("sm100", "nvfp4 projection", _nvfp4_block_projection, 2, "dew_gmm")


def test_each_triton_call_needs_a_launch_of_its_own():
    """A program's Triton calls, one named as another begins and one made twice, compiled for a compile-only
    A100: with every custom kernel its executable launches (`assembled.launched_kernels`), the gate reads
    their shared bytes; without one of the two `probe` launches, or without `probe_headroom`'s, it has no
    evidence (row 1381), where matching a launch by a name's prefix took one launch for both calls."""
    from jax.experimental import pallas as pl
    from kernel_compile import _compiled, triton_evidence

    def double(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

    def program(x):
        shape = jax.ShapeDtypeStruct(x.shape, x.dtype)

        def call(name, operand):
            return pl.pallas_call(double, out_shape=shape, name=name)(operand)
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
    """A test that compiles Mosaic GPU kernels after another capability's runs again in a pytest process of
    its own (`kernel_compile.compiled_apart`), whose records are written before its own checks and teardown:
    a test that wrote them there and then failed gives none (row 1877)."""
    import apart_records
    from kernel_compile import compiled_apart

    test = os.environ["PYTEST_CURRENT_TEST"].rsplit(" ", 1)[0]
    if apart_records.RECORDS in os.environ:
        apart_records.written(Path(os.environ[apart_records.RECORDS]), test, 0, [])
        pytest.fail("this test failed after it wrote its records, as a failed teardown does")
    with pytest.raises(RuntimeError):
        compiled_apart((9, 0), test, 0)


def test_a_capabilitys_cells_read_their_own_records_from_a_process_of_their_own(monkeypatch, tmp_path):
    """A cell of the session that states a capability other than the one the process compiles for
    (`kernel_compile.Gated`), and a test that states none, each read their own records from the process
    that compiled them (`compiled_apart`), none where its call did not pass there (a skip)."""
    from types import SimpleNamespace

    import apart_records
    import kernel_compile
    from kernel_compile import Gated

    def cell(nodeid, **params):
        return SimpleNamespace(nodeid=nodeid, callspec=SimpleNamespace(params=params))

    session = [cell("a", generation_name=Gated("sm90"), index=0),
               cell("b", generation_name=Gated("sm90"), index=1),
               cell("c", generation_name=Gated("sm100"), index=0), SimpleNamespace(nodeid="d"),
               cell("e", generation_name=Gated("sm90"), index=2)]
    def ran_apart(tests):
        directory = Path(tempfile.mkdtemp(dir=tmp_path))
        monkeypatch.setenv(apart_records.RECORDS, str(directory))
        for test in tests:
            apart_records.written(directory, test, 0, [{"name": test}])
            skipped = test == "e"
            for when in ("setup", "teardown") if skipped else ("setup", "call", "teardown"):
                passed = not (skipped and when == "setup")
                apart_records.reported(SimpleNamespace(nodeid=test, failed=False, passed=passed, when=when))
        monkeypatch.delenv(apart_records.RECORDS)
        return directory

    monkeypatch.setattr(apart_records, "SESSION", session)
    monkeypatch.setattr(kernel_compile, "_APART", {})
    monkeypatch.setattr(kernel_compile, "_ran_apart", ran_apart)
    assert kernel_compile.compiled_apart((9, 0), "a", 0) == [{"name": "a"}]
    assert kernel_compile.compiled_apart((9, 0), "b", 0) == [{"name": "b"}]
    assert kernel_compile.compiled_apart((9, 0), "d", 0) == [{"name": "d"}]
    with pytest.raises(RuntimeError):
        kernel_compile.compiled_apart((9, 0), "e", 0)


@COMPILES_ON_CPU
def test_the_resource_gate_refuses_spills_and_invalid_allocations():
    """A record the gate reads (`mosaic_failures`): a kernel past its shared memory, its tensor memory or
    spilling fails."""
    from kernel_compile import inherited, mosaic_failures, reports

    within = {"kernel": "k", "unread": [], "shared": 1024, "tmem": 256, "registers": 168, "spilled": 0,
              "cap": 168}
    record = {"name": "case", "limit": 2048, "tmem_limit": 512, "kernels": [within]}
    assert not mosaic_failures([record])
    for past in ({"shared": 4096}, {"tmem": 513}, {"spilled": 40}):
        assert mosaic_failures([{**record, "kernels": [{**within, **past}]}])
    # A kernel whose reports state no resources, spilling nothing, is no evidence: it fails, as a record
    # with no kernel does (row 1877: a contract gate read only its shared count and positive spills).
    unstated = {**within, "unread": ["shared bytes", "tensor memory columns"], "shared": None, "tmem": None}
    assert mosaic_failures([{**record, "kernels": [unstated]}])
    assert mosaic_failures([{**record, "kernels": []}])
    # The program's own refusal of a block past shared memory fails it whatever its Mosaic kernels say.
    assert mosaic_failures([{**record, "shared": 4096}])
    # A launch certification could not compile alone fails it, its kernels clean (`report.uncertified`).
    assert mosaic_failures([{**record, "uncertified": ["Oversized at Rows(1): no block holds it"]}])
    # A binary without an estimate, an estimate without a field, or a kernel whose PTX no compile covered,
    # is read as missing, not as within.
    complete = "Resources(smem_scratch_bytes=1024, tmem_scratch_cols=0, tmem_collective_scratch_cols=0)"
    compiled = {"a": {"registers": 168, "spilled": 0}, "b": {"registers": 255, "spilled": 40}}
    a, b, c = (inherited(dataclasses.asdict(found), compiled, "sm90") for found in reports(
        {"a": complete, "c": "Resources(smem_scratch_bytes=1024)"},
        [assembled.Binary("a", None, 168, 0, "mosaic_gpu", shared=1024),
         assembled.Binary("b", None, 255, 40, "mosaic_gpu", shared=1024)]))
    assert not a["unread"]
    assert set(b["unread"]) == {"shared bytes", "tensor memory columns"}
    assert set(c["unread"]) == {"shared bytes", "tensor memory columns", "binary", "registers", "spills"}
    # Each at the cap its compile states (`compile_mosaic_kernels`'), which these records skip.
    assert len(mosaic_failures([{**record, "kernels": [{**each, "cap": 255} for each in (a, b, c)]}])) == 2
    # An estimate past the shared memory its binary's launch asks for is another kernel's: it raises.
    with pytest.raises(ValueError):
        reports({"a": complete}, [assembled.Binary("a", None, 168, 0, "mosaic_gpu", shared=512)])
    # A complete estimate and its PTX's compile without a binary: no compiled kernel, read as missing.
    (unbound,) = (inherited(dataclasses.asdict(found), compiled, "sm90")
                  for found in reports({"a": complete}, []))
    assert "binary" in unbound["unread"]
    assert mosaic_failures([{**record, "kernels": [unbound]}])


def test_a_kernel_no_ptx_covers_takes_its_binarys_figures_only_under_every_build_its_gpus_run(monkeypatch):
    """A kernel whose module this process compiled before the gate, so no PTX of it was dumped, takes its
    registers and spills from its executable's binary only where this process's CUDA builds are every build
    the generation's GPUs run, the gate judging a kernel by its worst result under each: cuda13 alone for a
    B200, which takes them; cuda12 alone for an H100, which runs cuda13 too, whose ptxas spills where
    cuda12's held and holds where it spilled (rows 5671, 5759, 5761), and for a B200, which runs cuda13
    alone: unread."""
    import kernel_compile
    from kernel_compile import inherited, reports

    complete = "Resources(smem_scratch_bytes=1024, tmem_scratch_cols=0, tmem_collective_scratch_cols=0)"
    (found,) = reports({"a": complete}, [assembled.Binary("a", None, 168, 0, "mosaic_gpu", shared=1024)])
    judged = {}
    for builds, gpu in ((["cuda13"], "sm100"), (["cuda12"], "sm90"), (["cuda12"], "sm100")):
        monkeypatch.setattr(kernel_compile, "cuda_builds", lambda builds=builds: builds)
        judged[builds[0], gpu] = inherited(dataclasses.asdict(found), {}, gpu)
    taken = judged["cuda13", "sm100"]
    assert (taken["registers"], taken["spilled"]) == (168, 0) and not taken["unread"], taken
    for record in (judged["cuda12", "sm90"], judged["cuda12", "sm100"]):
        assert record["registers"] is None and {"registers", "spills"} <= set(record["unread"]), record


def test_the_resource_gate_refuses_two_kernels_of_one_name_and_launch():
    """Evidence of one kernel's name and launch from two kernels is one kernel's at most: two modules
    (`report.kernel_modules`) or two binaries (`reports`) of one raise."""
    from kernel_compile import reports

    from dew.nn.kernels.lowered import KernelCall

    calls = [KernelCall("mosaic_gpu", "k", b"", module, None, "0123456789") for module in ("aa", "bb")]
    assert report.kernel_modules(calls[:1]) == {"k__l0123456789": "aa"}
    with pytest.raises(report.KernelsOfOneName):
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


def test_a_refusal_applies_only_to_the_target_capacities_that_generated_its_kernel():
    """The same operand shapes and tile can lower for different device capacities in one process. A
    refusal belongs to the target that generated it; rate-only differences do not change that tile's code."""
    import dataclasses

    from dew.nn.kernels.templates import report

    launch = grouped_matmul.MosaicGmm()
    arguments = _grouped_call(launch)
    target = generation.TARGETS["sm90"]
    with report.refusals(), generation.assumed(target):
        tile = launch.derived(arguments, target)
        report.refuse([(report._identity(launch, arguments, generation.gpu_target()), tile, {"dew_gmm"})])
        assert report.refused(launch, arguments, tile, generation.gpu_target())
        with generation.assumed(dataclasses.replace(target, clock_hz=1.98e9)):
            assert report.refused(launch, arguments, tile, generation.gpu_target())
        with generation.assumed(dataclasses.replace(target, multiprocessors=64)):
            assert not report.refused(launch, arguments, tile, generation.gpu_target())
        with generation.assumed(dataclasses.replace(target, shared_limit=128 * 1024)):
            assert not report.refused(launch, arguments, tile, generation.gpu_target())


def test_a_trace_held_by_its_state_is_held_in_any_recordings_scope():
    """The state a held trace is keyed by (`options.trace_context`, the algebra's written regions') is the
    same in two fresh recordings (`_facts.recording`): a recording is what a trace records into, no
    trace reads it, so identical regions traced in two of them share one trace (row 6668)."""
    from dew.nn.kernels import options

    with _facts.recording():
        first = options.trace_context()
    with _facts.recording():
        second = options.trace_context()
    assert first == second


def test_a_derivation_for_a_target_reads_that_targets_refusals():
    """A grouped GEMM launch derived for a B200 within a block assuming an H100 steps past the tile a B200's
    compile refused: its derivation reads the refusals of the target it derives for
    (`report.derivation_inputs`, `report.refused`), where it read the assumed GPU's and derived the refused
    tile again (row 10986). Shapes only."""
    from dew.nn.kernels.templates import report

    launch = grouped_matmul.MosaicGmm()
    arguments = _grouped_call(launch)
    b200 = generation.TARGETS["sm100"]
    with report.refusals():
        # The B200's identity of the launch, as a B200's certification records its refusal.
        with generation.assumed(b200):
            identity, *_ = report.derivation_inputs(launch, arguments, b200)
        with generation.assumed(generation.TARGETS["sm90"]):
            tile = launch.derived(arguments, b200)
            report.refuse([(identity, tile, {"dew_gmm"})])
            assert launch.derived(arguments, b200) != tile, tile


def test_a_recording_holds_while_the_refusals_its_trace_read_answer_alike():
    """A trace's read of a launch's refusals (its legality's, `report.refused`) is recorded with its answer
    (`_facts.recording`): the record holds while that launch's refusals stay as they were, a refusal of
    another launch among them, and not once its own launch is refused another config (`_facts.still`)."""
    from dew.nn.kernels.templates import report

    launch = grouped_matmul.MosaicGmm()
    arguments = _grouped_call(launch)
    other = _grouped_call(launch, width=2048)
    target = generation.TARGETS["sm90"]
    with report.refusals(), generation.assumed(target):
        tile = launch.derived(arguments, target)
        with _facts.recording() as reads:
            assert not report.refused(launch, arguments, tile, target)
        assert reads and _facts.still(reads)
        report.refuse([(report._identity(launch, other, target), launch.derived(other, target), {"dew_gmm"})])
        assert _facts.still(reads)
        report.refuse([(report._identity(launch, arguments, target), tile, {"dew_gmm"})])
        assert not _facts.still(reads)


def test_refusals_cross_processes_only_through_an_explicit_handoff(tmp_path):
    """A shared compilation cache is not a shared derivation registry. A fresh process sees no foreign
    refusals; a handed plan can seed exactly the refusals it exported."""
    import json
    import subprocess
    import sys

    tile = "tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, family='wgmma')"
    preamble = ("import json, sys\n"
                "from dew.nn.kernels import tuning\n"
                "from dew.nn.kernels.templates import report\n"
                "from dew.nn.kernels.templates.gemm import tiling\n")
    snapshot = ("print(json.dumps([[identity, tuning.encoded(config), sorted(kernels)] "
                "for identity, config, kernels in report.refused_launches()]))")
    environment = {**os.environ, "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "cache")}

    seed = preamble + f"report.refuse([('a launch', {tile}, {{'dew_gmm'}})])\n" + snapshot
    exported = subprocess.run([sys.executable, "-c", seed], check=True, env=environment,
                              capture_output=True, text=True).stdout
    assert len(json.loads(exported)) == 1
    fresh = subprocess.run([sys.executable, "-c", preamble + snapshot], check=True, env=environment,
                           capture_output=True, text=True)
    assert json.loads(fresh.stdout) == []
    handoff = (preamble + "report.refuse((identity, tuning.decoded(config), kernels) "
               "for identity, config, kernels in json.load(sys.stdin))\n" + snapshot)
    handed = subprocess.run([sys.executable, "-c", handoff], check=True, env=environment,
                            input=exported, capture_output=True, text=True)
    assert json.loads(handed.stdout) == json.loads(exported)


def test_programs_compiled_at_once_are_the_ones_compiled_in_turn():
    """Programs compiled at once (`report.compiled_at_once`) return, in the order given, executables that
    compute what their own programs do, as those compiled one after another do, on inputs that tell the
    programs apart: those lowered in distinct MLIR contexts (here, each on a thread of its own, as JAX lowers
    a thread's programs in one) and those sharing one alike, whose compiles JAX's cache key reads without
    writing their context from 0.12.0.1.post54; each program compiled once (`Compiles`' events). Each
    executable's output is bitwise its own program's compiled by JAX (`Lowered.compile`) under the options
    Dew compiles it with for its target (`report.targeted`: a lane's fp32 products at HIGHEST take cuBLAS's
    GEMM, `triton_wrong`, where JAX 0.12.1's XLA keeps Triton's under deterministic ops): one module, one
    compiler, one executable's arithmetic."""
    import threading

    from dew.nn.kernels.templates import report
    from dew.telemetry.compiles import Compiles

    square = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    functions = (lambda x, y: x @ y, lambda x, y: jnp.tanh(x) + y, lambda x, y: jnp.sum(x * y, axis=0))
    apart: list = [None] * len(functions)

    def lowered(index: int) -> None:
        apart[index] = jax.jit(functions[index]).lower(square, square)
    threads = [threading.Thread(target=lowered, args=(index,)) for index in range(len(functions))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    shared = [jax.jit(function).lower(square, square) for function in functions]
    keys = jax.random.split(jax.random.key(11))
    x, y = (jax.random.normal(key, (256, 256), jnp.float32) for key in keys)
    ran = []
    for lowerings in (apart, shared):
        with Compiles(None) as compiles:
            together = report.compiled_at_once([(lowered, None, lambda lowered=lowered: lowered)
                                                for lowered in lowerings])
        assert len([program for program in compiles.programs if program.kind == "compiled"]) == len(functions)
        alone = [report.compiled(lowered, relower=lambda lowered=lowered: lowered) for lowered in lowerings]
        ran.append((lowerings, [[np.asarray(executable(x, y)) for executable in executables]
                                for executables in (together, alone)]))
    # JAX's own compiles after every counted one, none of them a cache entry those read.
    for lowerings, outputs in ran:
        expected = [np.asarray(lowered.compile(report.targeted(lowered, None))(x, y))
                    for lowered in lowerings]
        for got in outputs:
            for value, want in zip(got, expected, strict=True):
                np.testing.assert_array_equal(value, want)


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
def test_a_grouped_calls_walk_takes_every_column_tile_and_a_dense_ones_a_power_of_two(dense):
    """An H100's Mosaic GEMM forward of 4096 rows by 1024 to 768 columns (`MosaicGmm.derived`): a grouped
    call's (four groups) planar snake walks every column tile a band, each row block read once (row 5666,
    M-EM-68); a dense call's (`gemm`'s `group_sizes=None`, one group) a power of two of them, as a dense
    walk's band is (`resources.band`; row 7348: a dense call had taken the grouped band)."""
    launch = grouped_matmul.MosaicGmm()
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    groups = 1 if dense else 4
    arguments = launch.bind(shaped((4096, 1024)), shaped((groups, 1024, 768)),
                            jax.ShapeDtypeStruct((groups,), jnp.int32), out_dtype="bfloat16", trans_rhs=False,
                            interpret=False, dense=dense)
    with report.refusals(), generation.assumed("sm90"):
        tile = launch.derived(arguments, generation.gpu_target())
    columns = 768 // tile.block_n  # three or six: no power of two, so the two bands differ
    assert (tile.grid_block_n & (tile.grid_block_n - 1) == 0) if dense else tile.grid_block_n == columns, tile


@lowers("sm80")
def test_a_balanced_tail_of_two_by_two_warps_lowers_its_partials_for_an_a100():
    """The 4B up projection's dense kernel gradient on an A100 at 128 x 128, one program a multiprocessor
    (mma.sync's warps two by two, `MmaIssuer.specialized`; its tiles past the multiprocessors' walked by a
    balanced tail, programs leaving fp32 partials in a workspace), compiled by Mosaic for a compile-only A100:
    it lowers, each partial read in the accumulator's layout (`Family.fixed_up`), and spills no register (no
    layout of the loaded partial satisfied the two-by-two accumulator's combine before)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, runs, spills

    [(name, launch, args, options)] = [call for call in _gemm_forms(*GEMM_SHAPES["qwen3.5-4b up"])
                                       if call[0] == "dense kernel gradient"]
    with generation.assumed("sm80"):
        ba = launch.bind(*args, **options)
        tile = dataclasses.replace(launch.derived(ba, generation.gpu_target()), block_m=128, block_n=128,
                                   stages=3, programs=1)
        assert pricing.family_of(tile, jnp.bfloat16).specialized(128, 128).m_warps == 2
        found = compile_mosaic_kernels([KernelCase(name, lambda: launch.lowering(ba, tile))], "sm80")
    # Every build's run (`runs`): a spill one build's alone is the tile's.
    assert not [run.get("error") for run in runs(found) if run.get("error")]
    assert [len(run["kernels"]) for run in runs(found)] == [1] * len(runs(found)) and spills(found) == {}


@pytest.mark.parametrize("shape", [(64, 128), (64, 64), (32, 64)], ids=lambda shape: f"{shape[0]}x{shape[1]}")
def test_an_mma_sync_stage_takes_its_copies_and_ldmatrix_reads_in_one_pass_a_phase(shape):
    """A 16-bit step stage an A100's cp.async copies in and mma.sync's ldmatrix reads, at the swizzle it
    stages at (`swizzling.copied_swizzle`): each copy phase (8 lanes, 16 bytes each, a row's consecutive
    chunks) and each ldmatrix phase (8 lanes, a 16-byte chunk of 8 consecutive rows at one column, its
    transposed read's too) passes shared memory's banks once, by the staging's address arithmetic
    (`swizzling.staged_address`)."""
    swizzle = swizzling.copied_swizzle(shape, jnp.bfloat16)
    row_bytes = shape[1] * 2
    for row in range(0, shape[0], 8):
        for chunk in range(0, row_bytes, 16 * 8 if row_bytes >= 128 else row_bytes):
            copies = [swizzling.staged_address(row + (chunk + 16 * lane) // row_bytes,
                                               (chunk + 16 * lane) % row_bytes, row_bytes, swizzle)
                      for lane in range(8)]
            assert swizzling.wavefronts(copies, 16) == 1, (row, chunk, swizzle)
        for column in range(0, row_bytes, 16):
            reads = [swizzling.staged_address(row + lane, column, row_bytes, swizzle) for lane in range(8)]
            assert swizzling.wavefronts(reads, 16) == 1, (row, column, swizzle)


@pytest.mark.parametrize("swizzle", [swizzling.UNSWIZZLED, 32, 64, 128])
def test_a_traced_staged_address_is_the_staging_rules_at_every_row_below_its_anchor(swizzle):
    """The staged address traced in a kernel's MLIR (`swizzling.TracedStaging`), its anchor at a row and a
    column and each row below it within the anchor's tile, folds to the staging's own address
    (`swizzling.staged_address`) of that row and column, for a block of 256-byte rows at each swizzle: the
    one traced form a drain reads a staged tile by (train 1204's review F3)."""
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
    """An mma.sync output tile's staging (`Mma.stored_swizzle`): each warp store of its accumulator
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

    chosen = family.stored_swizzle(shape, dtype)
    phases = 32 * 2 * itemsize // (swizzling.BANKS * 4)
    if row_bytes % swizzling.NARROWEST_SWIZZLE_BYTES == 0:
        assert chosen != swizzling.UNSWIZZLED and passes(chosen) == phases
    else:
        assert chosen == swizzling.UNSWIZZLED
    if row_bytes == 128:
        assert passes(swizzling.UNSWIZZLED) > phases


def test_a_walk_ranks_the_qkv_input_gradients_as_a_gh200_ran_them():
    """Each arm of a decoder's q/k/v step on a GH200 (M-EM-70d: each projection apart on the template, their
    kernels joined, or side by side, `beside`, its input gradient three products chained through their fp32
    output), priced as the walk prices each launch (`pricing.Walk.priced`, its output's store at its outputs'
    and read operands' bytes an element) at the template's 128 x 256 tile, the joined arm's copies at the
    memory's rate: side by side cheaper than joined where it ran faster (1 x 2048 rows of the 4B's and 8B's
    widths), dearer where it ran slower (4 x 3072 of the 8B's), as measured (0.613 against 0.744 ms, 0.545
    against 0.608, 2.877 against 2.694). Priced at its walks alone, the 8B's side by side priced under
    joined: its chain's fp32 hand-offs, written and read back, were no part of it."""
    target = generation.gpu_target("NVIDIA GH200 480GB")
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    step = pricing.step_seconds(tile, target, (2, 2), issued=jnp.bfloat16)

    def launch(contraction: int, depth: int, width: int, stored: float) -> float:
        walk = pricing.gmm_walk(tile, pricing.family_of(tile, jnp.bfloat16), rows=depth, called=depth,
                                width=width, depth=contraction, groups=None).priced(
            operand_bytes=contraction * (depth + width) * 2, held=depth, width=width, stored=stored,
            itemsizes=(2, 2), multiprocessors=target.multiprocessors, step_seconds=step,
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


def test_a_walk_stores_each_output_and_reads_each_epilogue_operand_at_its_dtype():
    """A decode step's 4096 x 4096 product on an H100 at the derived tile, as the launch prices its walk
    (`MosaicGmm._priced`, `SplitWalk.seconds`): its output stored at its dtype's bytes, a second
    fp32 output's and an fp32 residual its epilogue reads adding theirs, each the walk's store of `rows` x
    `width` elements at the memory's rate; and a kernel gradient split into fp32 partials stores its output
    at the call's own bf16, half its fp32 partials' pass (`MosaicTgmm._priced`)."""
    s = jax.ShapeDtypeStruct
    with generation.assumed("sm90"):
        target = generation.gpu_target()
        launch = grouped_matmul.MosaicGmm()
        rows, width = 16, 4096
        tokens, kernel = s((rows, 4096), jnp.bfloat16), s((1, 4096, width), jnp.bfloat16)
        sizes = s((1,), jnp.int32)
        plain = launch.bind(tokens, kernel, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False,
                            dense=True)
        tile = launch.derived(plain, target)
        residual = s((rows, width), jnp.float32)
        added = launch.bind(tokens, kernel, sizes, (), (residual,), out_dtype="bfloat16", trans_rhs=False,
                            interpret=False, dense=True,
                            hooks=Hooks(epilogue=lambda acc, r: acc + r,
                                        epilogue_axes=(("rows", "columns"),)))
        two = launch.bind(tokens, kernel, sizes, out_dtype="bfloat16", trans_rhs=False, interpret=False,
                          dense=True, hooks=Hooks(epilogue=lambda acc: (acc, acc),
                                                  out_dtypes=("bfloat16", "float32")))
        priced = {name: launch._priced(ba, tile, target) for name, ba in
                  (("plain", plain), ("added", added), ("two", two))}
        # Its output's store at 2 bytes an element; 6 with an fp32 residual read, or a second fp32 output:
        # each walk's stored steps its held elements' bytes over the device's bandwidth and step, its held
        # elements its partials' (4 bytes an element, `SplitWalk.passes`, the same rows and width).
        def stored_bytes(walk) -> float:
            return 4 * walk.stored / walk.passes

        assert [round(stored_bytes(priced[name]), 9) for name in ("plain", "added", "two")] == [2, 6, 6]
        seconds = {name: walk.seconds(tile.splits) for name, walk in priced.items()}
        assert seconds["plain"] < seconds["added"] == seconds["two"]

        gradient = grouped_matmul.MosaicTgmm()
        ba = gradient.bind(s((24576, 2560), jnp.bfloat16), s((24576, 1024), jnp.bfloat16), sizes,
                           out_dtype="bfloat16", interpret=False, dense=True)
        unsplit = gradient.derived(ba, target)
        # The split's output stored as the unsplit call's (bf16), its fp32 partials' passes apart.
        walks = {count: gradient._priced(ba, dataclasses.replace(unsplit, splits=count), target)
                 for count in (1, 4)}
        assert walks[4].stored == walks[1].stored
        assert walks[4].stored * 2 == walks[4].passes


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
    from dew.nn.kernels.templates import report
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
    from dataclasses import dataclass

    from dew.nn.kernels.generation import built_target
    from dew.training.ahead import BuildTarget, held_kind, host_kind

    @dataclass(frozen=True)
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
