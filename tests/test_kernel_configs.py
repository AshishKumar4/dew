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
import math
import os
import threading
from pathlib import Path

import fla_gdn_support as support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime
from fla_gdn_support import kda_training_cases
from generation_support import COMPILES_FOR_TPU, COMPILES_ON_CPU, generations
from kernel_compile import TPU_TOPOLOGIES, compile_kernels, failures, lowered_for

from dew import _facts
from dew.nn.kernels import (
    chunked_launch,
    fla_gdn,
    fla_kda,
    gemm,
    generation,
    grouped_quantized,
    targets,
    tuning,
)
from dew.nn.kernels.templates import assembled, compiling, report, resources, swizzling
from dew.nn.kernels.templates.gemm import pricing, tiling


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


def test_qwen35_27bs_gated_delta_rule_trains_on_the_port_for_a_b300_within_its_tensor_memory():
    """Qwen3.5-27B's gated delta net trained in bf16 (its 4,096-token row, 16 key heads of 48 value heads,
    each 128 wide: three value heads a key head) on the route a run choosing the port takes
    (`recurrence_chunk.chunk_gated_delta_rule` under `gated_delta_rule="fla"`), lowered as on a B300 and
    compiled by XLA's CUDA backend for a compile-only device on this CPU: it takes the port, its reverse's
    dqkwg among its launches, and every launch compiles within a block, dqkwg stepping past a config whose
    kernel XLA refuses for asking more of a B300's 512 tensor memory columns than it holds (960 at 32-wide
    value blocks, row 19543) as past a block's shared memory, where the route refused the port and its
    program refused to compile."""
    from dew.nn.kernels import recurrence_chunk

    def call():
        bf16 = jnp.bfloat16
        keys = jax.ShapeDtypeStruct((1, 4096, 16, 128), bf16)
        values = jax.ShapeDtypeStruct((1, 4096, 48, 128), bf16)
        gates = jax.ShapeDtypeStruct((1, 4096, 48), jnp.float32)

        def grads(q, k, v, g, beta):
            def loss(*operands):
                out, final = recurrence_chunk.chunk_gated_delta_rule(*operands)
                return jnp.sum(out.astype(jnp.float32)) + jnp.sum(final)
            with generation.chosen(gated_delta_rule="fla"):
                return jax.grad(loss, argnums=(0, 1, 2, 3, 4))(q, k, v, g, beta)

        return grads, (keys, keys, values, gates, gates.update(dtype=bf16))

    found = compile_kernels([support.KernelCase("gdn 27b training", call)], "sm103")
    assert len(found) == 1 and not failures(found), "\n".join(failures(found))
    assert any(name.startswith("fla_chunk_bwd_dqkwg") for name in found[0]["launches"]), found[0]["launches"]


def test_every_optional_compile_record_is_sealed_locally_while_the_store_is_down(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import compile_evidence

    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path))
    monkeypatch.setenv("DEW_XLA_CACHE_URL", "http://unreached.invalid")
    monkeypatch.setenv("DEW_COMPILE_OUTBOX_STORE", "http://unreached.invalid")
    monkeypatch.setenv("DEW_XLA_CACHE_TOKEN", "test")
    writer = compile_evidence.Publications()
    monkeypatch.setattr(compile_evidence, "WRITES", writer)
    records = compile_evidence.records()
    monkeypatch.setattr(records, "recorded", lambda *_: None)

    def never_write(*args, **kwargs):
        pytest.fail("a test waited for its optional store")

    monkeypatch.setattr(records, "written", never_write)
    def produce(i):
        key = compile_evidence.PREFIX + f"{i:064x}"
        refused = compile_evidence.Evidence(None, None, (), str(i), None, None)
        return compile_evidence.evidence(key, lambda: refused)

    with ThreadPoolExecutor(8) as pool:
        values = list(pool.map(produce, range(128)))
    files = tmp_path / "compile-cache-outbox" / records.CACHE_PREFIX / compile_evidence.PREFIX
    kept = [json.loads((files / f"{i:064x}").read_bytes())["refusal"] for i in range(128)]
    assert kept == [x.refusal for x in values]
    assert (writer.queued, writer.skipped) == (128, 0)
    # Re-publishing an existing key preserves the first writer's bytes with no stray temps.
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
    records = compile_evidence.records()
    writer = compile_evidence.Publications()
    writer.put("illegal:key", "test", b"failure")
    def publish(i):
        worker_key = compile_evidence.PREFIX + f"{i:064x}"
        writer.put(worker_key, "test", str(i).encode())
        return records.store("test").get(f"{records.CACHE_PREFIX}/{worker_key}")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(publish, range(128)))
    assert rows == [str(i).encode() for i in range(128)]
    assert (writer.queued, writer.skipped) == (128, 1)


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


@pytest.mark.parametrize("generation_name", generations("sm80"))
def test_a_program_that_launches_no_triton_kernel_gives_no_evidence(generation_name):
    """A case whose program XLA compiles without a Triton kernel (an elementwise op, XLA's own fusion)
    states no kernel's shared bytes: the gate fails it, never reading the missing launch as none used
    (row 1381)."""
    operand = jax.ShapeDtypeStruct((8,), jnp.float32)
    case = support.KernelCase("no Triton kernel", lambda: (lambda x: x * 2, (operand,)))
    assert failures(compile_kernels([case], generation_name))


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


@pytest.mark.parametrize("swizzle", [swizzling.UNSWIZZLED, 32, 64, 128])
def test_a_traced_staged_address_is_the_staging_rules_at_every_row_below_its_anchor(swizzle):
    """The staged address traced in a kernel's MLIR (`swizzling.TracedStaging`), its anchor at a row and a
    column and each row below it within the anchor's tile, folds to the staging's own address
    (`rime.schedule_staged_address`) of that row and column, for a block of 256-byte rows at each swizzle: the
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
    assert folded == [rime.schedule_staged_address(row + (below or 0), column, row_bytes, swizzle)
                      for row, column, below in cases]


@pytest.mark.parametrize(("shape", "dtype"), [((128, 64), jnp.bfloat16), ((128, 192), jnp.bfloat16),
                                              ((64, 64), jnp.float32), ((16, 8), jnp.bfloat16),
                                              ((128, 128), jnp.int8), ((128, 64), jnp.int8)])
def test_an_mma_sync_output_tile_stages_where_its_accumulators_stores_pass_the_banks_once(shape, dtype):
    """An mma.sync output tile's staging (`Issuer.fragment_swizzle`): each warp store of its accumulator
    fragment (an 8-row slab by 8 columns, two elements a lane) passes shared memory's banks the fewest times
    at the staging chosen, once a phase where a swizzle's row fits its columns, by the staging's own address
    arithmetic (`rime.schedule_staged_address`), a one-byte tile's too, whose lanes' two elements fill half a
    word; plain, rows of 128 bytes share their banks (row 5271's dense kernel gradient's bank conflicts)."""
    from dew.nn.kernels.templates import mosaic_sm80

    family = mosaic_sm80.Mma(jnp.dtype(dtype))
    itemsize = jnp.dtype(dtype).itemsize
    row_bytes = shape[1] * itemsize

    def passes(swizzle: int) -> int:
        addresses = [rime.schedule_staged_address(lane // 4, (2 * (lane % 4)) * itemsize, row_bytes, swizzle)
                     for lane in range(32)]
        return rime.schedule_wavefronts(addresses, 2 * itemsize)

    chosen = family.fragment_swizzle(shape, dtype)
    phases = math.ceil(32 * 2 * itemsize / 128)  # of 32 banks, 4 bytes each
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
