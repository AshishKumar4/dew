"""A training step lowered for a CUDA GPU on a host without one (`dew.training._lowering`)."""


import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from dew.nn.kernels.generation import (
    assumed,
    chosen as kernel_choices,
    device_generation,
    gpu_mesh,
    gpu_target,
    routes,
    runtime_facts,
    triton_runs,
)
from dew.nn.kernels.lowered import custom_calls
from dew.nn.kernels.targets import TARGETS, GpuTarget
from dew.telemetry import instrumentation
from dew.training import TrainerAdvanced
from dew.training._lowering import kernel_report

ROOT = Path(__file__).resolve().parents[1]


def _doubled(x):
    """A Pallas kernel that interprets wherever Dew's kernels do (`triton_runs`)."""
    from kernel_compile import triton_kernel

    return triton_kernel(lambda row: row * 2, x, "doubled", interpret=not triton_runs())(x)


FAMILIES = {
    ('rms_norm', 'pallas'): ("step", {"rms_norm_forward", "rms_norm_backward"}),
    ('swiglu', 'pallas'): ("step", {"swiglu_forward", "swiglu_backward"}),
    ('gated_delta_rule', 'fla'): ("step", {"recurrence_cumulated", "fla_kkt_solve", "fla_recompute_w_u",
                                           "fla_chunk_fwd_h", "fla_chunk_fwd_o", "fla_chunk_bwd_dv_local",
                                           "fla_chunk_bwd_dhu", "fla_chunk_bwd_dqkwg",
                                           "fla_prepare_wy_repr_bwd"}),
    ('ssd', 'pallas'): ("mamba2", {f"mamba_{name}" for name in (
        "chunk_cumsum_fwd", "chunk_state_fwd", "state_passing_fwd", "bmm_chunk_fwd", "chunk_scan_fwd",
        "chunk_scan_bwd_dstates", "state_passing_bwd", "chunk_scan_chunk_state_bwd_dx", "chunk_state_bwd_db",
        "chunk_scan_bwd_dc", "chunk_scan_bwd_dcb", "bmm_chunk_bwd", "chunk_scan_bwd_ddacs_stable",
        "chunk_cumsum_bwd")}),
}


GPUS = ['sm80', 'sm89', 'sm90', 'sm120']
"""The CUDA generations Dew's sessions take and its measured cells name: the A100's, the L4's, the H100's
and the G4's."""


GMM = 2 * 256 * 128 * 128
"""The multiply-adds of each grouped product of the step `_reported` lowers: forward, input and weight
gradients of 256 rows by 128 by 128."""


def _reported(generation: str, layers: int = 1, *, scanned: bool = False):
    """A grouped GEMM's forward and backward, `layers` times over one shape (as a model's same-shape layers
    each call it, its kernels lowered once, `tuning.lowered_once`), unrolled or under a scan (`scanned`, as
    a decoder runs a stack of like layers), beside a Triton kernel, lowered on this CPU for
    `generation`'s GPU, with the routes its dispatches reported (`routes`)."""
    from dew.nn.kernels import gemm

    def step(x, w, sizes):
        def layer(x, w, scale):
            return gemm.gemm(x * scale, w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()

        def loss(x, w):
            if scanned:
                scales = jnp.arange(1, layers + 1, dtype=x.dtype)
                return jax.lax.scan(lambda total, scale: (total + layer(x, w, scale), None),
                                    jnp.float32(0), scales)[0]
            return sum(layer(x, w, layer_index + 1) for layer_index in range(layers))

        return jax.grad(loss, argnums=(0, 1))(x, w), _doubled(x)

    x, w = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)
    # The template's launches, by choice: a host holding dew_cutlass would route sm90's grouped GEMM there.
    with (assumed(generation), jax.sharding.use_abstract_mesh(mesh), kernel_choices(grouped_matmul="mosaic"),
          routes() as found):
        lowered = jax.jit(step).trace(x, w, sizes).lower(lowering_platforms=("cuda",))
    return lowered, found


def templated_calls(record) -> dict[str, int]:
    """A kernel report's template launches, by kernel name, with the calls of each."""
    return {entry["name"]: entry["calls"] for entry in record["launches"] if entry["kind"] == "mosaic_gpu"}


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("stacked", ["one", "unrolled", "scanned"])
@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_steps_kernel_report_names_its_launches_and_the_flop_count_sizes_them_as_it_does(generation,
                                                                                             stacked):
    """A grouped GEMM's step lowered for the GPU (row 1895): its kernel report lists the program's
    launches, the template's by kernel name with the FLOPs each states, a Triton launch's stating none,
    and the FLOP count of the same program counts the stated FLOPs and leaves out, as unsized, the
    launches the report does. Each template launch states the hardware's work its walk emits (row 14181:
    its groups' tiles, each group past the first starting one more where the data puts its boundary in a
    tile, at least its products' own) and declares the model's apart, its products' exactly. Two
    same-shape layers, whose kernels lower once and run from each layer's call (row 2905), or under a scan
    whose body runs them once a trip (row 2933), make twice one layer's launches and FLOPs in both."""
    from dew.telemetry.instrumentation import hlo_flops

    layers = 1 if stacked == "one" else 2
    lowered, found = _reported(generation, layers, scanned=stacked == "scanned")
    record = kernel_report(found, lowered).record()
    if layers > 1:
        lowered_alone, found_alone = _reported(generation)
        once = templated_calls(kernel_report(found_alone, lowered_alone).record())
        assert once and templated_calls(record) == {name: layers * calls for name, calls in once.items()}
    launches = {entry["name"]: entry for entry in record["launches"]}
    templated = [entry for entry in record["launches"] if entry["kind"] == "mosaic_gpu"]
    assert all(entry["flops"] >= entry["calls"] * GMM for entry in templated)
    assert launches["doubled"]["kind"] == "triton" and launches["doubled"]["flops"] is None
    unstated = sum(entry["calls"] for entry in record["launches"] if entry["flops"] is None)
    assert record["unsized"] == unstated
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None
    assert (flops.hardware, flops.unsized) == (sum(entry["flops"] for entry in templated), unstated)
    assert flops.model == sum(entry["calls"] for entry in templated) * GMM


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_norms_triton_launches_state_their_work_and_the_flop_count_sizes_them(generation):
    """A residual stream's RMSNorm over rows no warpgroup's tile divides (200 wide: a masked Triton launch),
    its gradient lowered for the GPU: its forward and backward launches state the work they do, no matrix
    product, so the kernel report reads each at no FLOPs and the step's FLOP count sizes every launch (a
    Triton call stated no estimate, the fork's Pallas-Triton lowering dropping it: an H100 hybrid step counted
    its 710 norm launches unsized)."""
    loss, shapes = _norm_step(64, width=200)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh), routes() as found:
        lowered = jax.jit(jax.grad(loss)).trace(*shapes).lower(lowering_platforms=("cuda",))
    record = kernel_report(found, lowered).record()
    normed = [entry for entry in record["launches"] if entry["name"].startswith("rms_norm")]
    assert normed and all(entry["kind"] == "triton" and entry["flops"] == 0 for entry in normed), normed
    counted = instrumentation.hlo_flops(lowered.as_text(dialect="hlo"))
    assert counted is not None and counted.unsized == 0 == record["unsized"], (counted, record["unsized"])


def _stated_doubled():
    """A Pallas-Triton launch (`launches.pallas_call`) stating its cost, 7 FLOPs a call."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    from dew.nn.kernels import launches

    def kernel(source, out):
        out[...] = source[...] * 2

    return launches.pallas_call(
        kernel, name="stated", out_shape=jax.ShapeDtypeStruct((16, 128), jnp.float32),
        compiler_params=pltriton.CompilerParams(),
        cost_estimate=pl.CostEstimate(flops=7, transcendentals=0, bytes_accessed=0))


def _stated_counts(function, generation: str, *shapes) -> tuple[list[dict], instrumentation.StepFlops | None]:
    """`function` lowered for the GPU over `shapes` on `generation`: the kernel report's entries of its stated
    launches (`_stated_doubled`'s), and the step's FLOP count."""
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh), routes() as found:
        lowered = jax.jit(function).trace(*shapes).lower(lowering_platforms=("cuda",))
    stated = [entry for entry in kernel_report(found, lowered).record()["launches"]
              if entry["name"].startswith("stated")]
    return stated, instrumentation.hlo_flops(lowered.as_text(dialect="hlo"))


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_triton_launch_states_its_estimate_as_its_vmap_scales_it(generation):
    """A Pallas-Triton launch stating its cost (7 FLOPs a call), vmapped over 3 rows, lowered for the GPU: its
    call states 21 (its backend config's `cost_estimate_json`), the estimate as Pallas's batching scales it,
    which the kernel report and the step's FLOP count read (one stated before the vmap would read 7)."""
    (stated,), counted = _stated_counts(jax.vmap(_stated_doubled()), generation,
                                        jax.ShapeDtypeStruct((3, 16, 128), jnp.float32))
    assert (stated["kind"], stated["flops"]) == ("triton", 21), stated
    assert counted is not None and (counted.hardware, counted.unsized) == (21, 0), counted


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_switch_over_triton_launches_counts_its_costliest_branch(generation):
    """A switch whose index a run alone knows, over a stated Triton launch (7 FLOPs) and three of it in turn:
    the kernel report counts its costliest branch, 21, as the step's FLOP count does, reading Triton's
    statements as Mosaic GPU's to weigh its branches (each priced at none, the first was counted, 7)."""
    doubled = _stated_doubled()

    def switched(index, source):
        return jax.lax.switch(index, (doubled, lambda held: doubled(doubled(doubled(held)))), source)

    stated, counted = _stated_counts(switched, generation, jax.ShapeDtypeStruct((), jnp.int32),
                                     jax.ShapeDtypeStruct((16, 128), jnp.float32))
    assert sum(entry["flops"] for entry in stated) == 21, stated
    assert counted is not None and (counted.hardware, counted.unsized) == (21, 0), counted


def test_a_kernel_is_named_from_its_location_wherever_the_location_nests_the_name():
    """A Mosaic GPU call's kernel name and launch (`lowered._kernel_name`) from its location's name stack
    wherever the location nests it: its own, a call site's callee's, a fused location's part (a rewrite
    that merged operations); a location that carries no name gives none, and the report names the call by
    its hash."""
    from jax.extend.mlir import ir

    from dew.nn.kernels import lowered

    with ir.Context():
        named = ir.Location.name("jit(step)/attention_forward__l0123456789/mpmd_map")
        source = ir.Location.file("model.py", 1, 1)
        for location in (named, ir.Location.callsite(named, [source]), ir.Location.fused([source, named])):
            assert lowered._kernel_name(location) == ("attention_forward", "0123456789")
        assert lowered._kernel_name(ir.Location.fused([source])) is None


def test_a_tpu_grouped_gemm_states_its_cost_to_the_flop_count():
    """The grouped GEMM's two launches on a TPU core (the template's, on the MXU's bundle), lowered for a TPU
    on this CPU, state the work their walks emit (row 14181: 256 rows in two groups at 128-row tiles,
    three tiles where the data puts the groups' boundary within one, its 1.5x the products'), which the
    kernel report and the FLOP count both read, and declare the model's apart, its products' exactly."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
    from dew.telemetry.instrumentation import hlo_flops

    tiles = tiling.Tiles(128, 128, 128, 2, 1, family='mxu')
    lhs, rhs = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128),
                                                                                    jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)

    def step(lhs, rhs, sizes):
        out = mosaic_gpu.gmm(lhs, rhs, sizes, tiles=tiles, transpose_rhs=False, out_dtype=jnp.bfloat16,
                             multiprocessors=1)
        return out, mosaic_tgmm.tgmm(lhs, out, sizes, tiles=tiles, out_dtype=jnp.bfloat16, multiprocessors=1)

    device = jax.sharding.AbstractDevice(device_kind=TARGETS["v5e"].device_kind, num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,),
                                     abstract_device=device)
    with assumed("v5e"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(step).trace(lhs, rhs, sizes).lower(lowering_platforms=("tpu",))
    record = kernel_report((), lowered).record()
    assert {(entry["kind"], entry["name"]): entry["flops"] for entry in record["launches"]} == {
        ("mosaic_tpu", "dew_gmm"): 3 * GMM / 2, ("mosaic_tpu", "dew_tgmm"): 3 * GMM / 2}
    assert record["unsized"] == 0
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None
    assert (flops.model, flops.hardware, flops.unsized) == (2 * GMM, 3 * GMM, 0)


def _expert_layer_step(rows: int):
    """An expert layer's loss and its arguments over `rows` tokens, top-2 of 8 experts: its grouped GEMM
    launches' rows are the routed slots, two a token."""
    from dew.nn.moe import ExpertMLP

    experts = ExpertMLP(num_experts=8, hidden_features=128, out_features=64, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((rows, 64), jnp.bfloat16)
    indices = jnp.asarray(np.arange(rows * 2).reshape(rows, 2) % 8, jnp.int32)
    weights = jnp.full((rows, 2), 0.5, jnp.float32)
    variables = jax.eval_shape(lambda: experts.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype), weights,
                                                    indices))

    def loss(variables, x):
        return experts.apply(variables, x, weights, indices).astype(jnp.float32).sum()

    return loss, (variables, x)


def _norm_step(rows: int, width: int = 256, epilogue=None):
    """A residual stream's fused RMSNorm over `[2, rows / 2, width]`, its scale replicated, `epilogue` after
    it where given."""
    from dew.nn.kernels import norm_swiglu

    def portable(x, scale):
        wide = x.astype(jnp.float32)
        normed = wide * jax.lax.rsqrt(jnp.mean(wide * wide, -1, keepdims=True) + 1e-6) * scale
        return (normed if epilogue is None else epilogue(normed)).astype(x.dtype)

    def loss(x, scale):
        y = norm_swiglu.rms_norm(x, scale, 1e-6, jnp.bfloat16, offset=False, after_cast=False,
                                 portable=portable, epilogue=epilogue,
                                 axes=("activation_batch", "activation_length", "activation_embed"))
        return y.astype(jnp.float32).sum()

    return loss, (jax.ShapeDtypeStruct((2, rows // 2, width), jnp.bfloat16),
                  jax.ShapeDtypeStruct((width,), jnp.float32))


def _swiglu_step(rows: int, width: int = 512):
    """A feed-forward's fused SiLU product over `[2, rows / 2, width]`."""
    from dew.nn.kernels import norm_swiglu

    def loss(gate, up):
        def portable(gate, up):
            return (jax.nn.silu(gate.astype(jnp.float32)) * up).astype(gate.dtype)

        y = norm_swiglu.swiglu(gate, up, portable,
                               axes=("activation_batch", "activation_length", "activation_mlp"))
        return y.astype(jnp.float32).sum()

    shaped = jax.ShapeDtypeStruct((2, rows // 2, width), jnp.bfloat16)
    return loss, (shaped, shaped)


def _short_conv_step(rows: int):
    """A depthwise causal conv over `[2, rows / 2, 256]` with its taps and bias replicated."""
    from dew.nn.linear import causal_conv1d

    def loss(x, taps, bias):
        return causal_conv1d(x, taps, activation=True, bias=bias).astype(jnp.float32).sum()

    return loss, (jax.ShapeDtypeStruct((2, rows // 2, 256), jnp.bfloat16),
                  jax.ShapeDtypeStruct((256, 4), jnp.bfloat16), jax.ShapeDtypeStruct((256,), jnp.bfloat16))


def _selective_step(rows: int):
    """A bf16 Mamba layer over `[2, rows / 2, 64]`, one channel block of 128 wide, its scan the template's
    (`generation.chosen`): its scan runs per shard of rows, B and C every channel's (`manual_map`)."""
    from dew.nn.mixers.mamba import Mamba

    layer = Mamba(emb_features=64, intermediate_size=128, state_size=16, time_step_rank=8, chunk_size=32,
                  dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, rows // 2, 64), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    from dew.nn.kernels.generation import chosen

    def loss(variables, x):
        with chosen(selective_scan="mosaic_gpu"):
            return jnp.asarray(layer.apply(variables, x)).astype(jnp.float32).sum()

    return loss, (variables, x)


def _attention_step(rows: int):
    """Causal attention over `[2, rows / 2, 8 heads, 128]` bf16 through the attention template, the kernel
    its generation's launch is."""
    from dew.nn.attention import attention_kernel

    shape = jax.ShapeDtypeStruct((2, rows // 2, 8, 128), jnp.bfloat16)

    def loss(query, key, value):
        return attention_kernel(query, key, value, causal=True, implementation="template").astype(
            jnp.float32).sum()

    return loss, (shape, shape, shape)


PER_SHARD_STEPS = {"expert layer": _expert_layer_step, "rms norm": _norm_step, "swiglu": _swiglu_step,
                   "short conv": _short_conv_step, "selective scan": _selective_step,
                   "attention": _attention_step}
"""Each op whose kernels run per shard (row 1923; testing.md, Scenarios), its step at a number of rows. Each
lane adds its ops here."""


PER_SHARD_KERNELS = {"selective scan": ("selective_scan",), "packed recurrence": ("recurrence", "short_conv")}
"""The name prefixes of an op's own kernels, where its step launches others too (a layer's projections, the
GEMM's)."""


def _own_launches(lowered: jax.stages.Lowered, prefixes: tuple[str, ...] = ("",)) -> list:
    """The Pallas launches of `lowered` (`kernel_calls`, each a compile compiles) whose kernel's name starts
    with one of an op's `prefixes` (`PER_SHARD_KERNELS`): its own, a layer's projections' (the GEMM's)
    apart."""
    from dew.nn.kernels.lowered import kernel_calls

    return [call for call in kernel_calls(lowered, unrun=True)
            if call.kind in ("triton", "mosaic_gpu") and call.name.startswith(prefixes)]


def _kernel_launches(loss, args, generation: str, devices: int,
                     prefixes: tuple[str, ...]) -> tuple[list, list]:
    """An op's own launches (`_own_launches`) of `loss`'s value and gradient lowered for `generation`'s GPU
    on an abstract mesh of `devices` that splits the rows, and the program's operations (`_operations`)."""
    from jax.sharding import AbstractMesh, AxisType

    mesh = gpu_mesh(AbstractMesh((devices,), ("data",), axis_types=(AxisType.Auto,)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(jax.value_and_grad(loss, argnums=tuple(range(len(args))))).trace(*args).lower(
            lowering_platforms=("cuda",))
    return _own_launches(lowered, prefixes), _operations(lowered)


@pytest.mark.parametrize(("generation", "op"),
                         [(generation, op) for generation in ("sm80", "sm90") for op in PER_SHARD_STEPS])
def test_every_kernel_launch_takes_its_own_devices_rows_on_a_two_device_mesh(generation, op):
    """Row 1923: an op's forward and backward, lowered for the GPU on an abstract two-device mesh
    that splits its rows, launches the kernels it launches on one device, each reading fewer elements than
    there (its device's rows, its replicated parameters whole), never the whole batch; and the program's
    only collective is the reduction of its replicated parameters' gradients over the data axis."""
    loss, args = PER_SHARD_STEPS[op](384)
    prefix = PER_SHARD_KERNELS.get(op, ("",))
    whole, _ = _kernel_launches(loss, args, generation, 1, prefix)
    split, operations = _kernel_launches(loss, args, generation, 2, prefix)

    def elements(call) -> int:
        return sum(math.prod(shape) for shape in call.operands)

    pairs = list(zip(split, whole, strict=True)) if len(split) == len(whole) else []
    assert whole and pairs, (op, [call.name for call in whole], [call.name for call in split])
    assert all(elements(on_two) < elements(on_one) for on_two, on_one in pairs), (
        op, [(elements(on_two), elements(on_one)) for on_two, on_one in pairs])
    assert {_collective(name) for name, *_ in operations if _collective(name)} <= {"all-reduce"}


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_fused_epilogues_intermediates_never_reach_global_memory(generation):
    """Row 1705: a grouped product's consumers fused into its epilogue (`fuser.fuse` over
    `fused_gemm.product` in fp32: a SiLU of the scaled product plus a residual, cast to bf16), lowered for the
    GPU, write only their bf16 result: the one launch's result is the consumers' bf16 `[rows, N]` output, no
    operation of the program reads or writes an fp32 `[rows, N]` value (the product's accumulator or
    anything the consumers compute from it), and compiled for the GPU its temporaries hold less than one
    such value, so none is ever stored to global memory."""
    import kernel_compile
    from jax.experimental.pallas import fuser
    from jax.sharding import AbstractMesh, AxisType

    from dew.nn.kernels import fused_gemm
    from dew.telemetry.instrumentation import custom_call_kind

    rows, depth, width = 384, 128, 256

    def fused(x, w, sizes, residual):
        product = fused_gemm.product(x, w, sizes, out_dtype=jnp.float32)
        return (jax.nn.silu(product * 2) + residual.astype(jnp.float32)).astype(jnp.bfloat16)

    args = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((2, depth, width), jnp.bfloat16), jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((rows, width), jnp.bfloat16))
    mesh = gpu_mesh(AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(fuser.fuse(fused)).trace(*args).lower(lowering_platforms=("cuda",))
    calls = custom_calls(lowered)
    launches = [call for call in calls if custom_call_kind(call.target) in ("triton", "mosaic_gpu")]
    assert len(launches) == 1, [call.target for call in calls]
    operations = _operations(lowered)
    results = [results for _, target, _, results in operations if target == launches[0].target]
    assert results == [(((rows, width), "bf16"),)], results
    wide = ((rows, width), "f32")
    assert not any(wide in operands + results for _, _, operands, results in operations)
    memory = kernel_compile.lowered_for(fuser.fuse(fused), args, generation).compile().memory_analysis()
    assert memory is not None and memory.temp_size_in_bytes < rows * width * 4, memory


def _mamba1_lowered(generation_name: str, layers: int = 1):
    """`layers` bf16 Mamba layers of one shape in series, forward and backward, their selective scans the
    template's where its selector takes the call (`recurrence_selective.SELECTIVE`, the template chosen),
    lowered for `generation_name` after its launches are settled as the trainer settles a step's
    (`tuning_run.tune`)."""
    from dew.nn.kernels import tuning_run
    from dew.nn.kernels.generation import chosen
    from dew.nn.mixers.mamba import Mamba

    layer = Mamba(emb_features=64, intermediate_size=256, state_size=16, time_step_rank=8, chunk_size=32,
                  dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x):
        for _ in range(layers):
            x = layer.apply(variables, x)
        return jnp.asarray(x).astype(jnp.float32).sum()

    def lower():
        return jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=('cuda',))

    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation_name)
    with assumed(generation_name), jax.sharding.use_abstract_mesh(mesh), chosen(selective_scan="mosaic_gpu"):
        return tuning_run.tune(lower)


@pytest.mark.parametrize(("step", "kind"), [(lambda rows: _norm_step(rows, 2048), "triton"),
                                            (lambda rows: _swiglu_step(rows, 2048), "mosaic_gpu")],
                         ids=["norm", "swiglu"])
def test_two_layers_of_a_row_kernel_lower_its_launches_once(step, kind):
    """Two same-shape layers of a fused row op, forward and backward, lowered for an H100 at a width whose
    tiles are whole, each on its launch (a plain norm's one wide row a program on Triton's masked launch,
    `norm_swiglu._row_warps`; SwiGLU's on Mosaic GPU's warpgroups): as many as one layer's, which both layers
    call (`tuning.lowered_once`)."""
    loss, args = step(384)

    def launched(layers: int) -> list:
        def stacked(*operands):
            return sum(loss(*(operand * (layer + 1) for operand in operands)) for layer in range(layers))
        return _kernel_launches(stacked, args, "sm90", 1, ("rms_norm", "swiglu"))[0]

    one = launched(1)
    assert any(call.kind == kind for call in one) and len(launched(2)) == len(one), one


def test_a_norm_then_an_activation_lowers_its_reverse_inside_a_steps_gradient():
    """A norm with ELU after it, its forward and its reverse lowered for an H100 inside a step's gradient: the
    reverse launch's trace runs within the step's own backward pass, where a pullback of the activation
    did not trace."""
    loss, args = _norm_step(384, 2048, jax.nn.elu)
    assert _kernel_launches(loss, args, "sm90", 1, ("rms_norm",))[0]


def test_two_mamba_layers_lower_the_template_scans_launches_once():
    """Two Mamba layers of one shape, forward and backward, lowered for an H100: each of the selective
    template's launches is one Mosaic GPU call in the lowered program, which both layers call
    (`tuning.lowered_once`), as many as one layer's. Built in each call, a model's layers' identical
    launches were each traced and lowered again (row 2969). The selective template's alone: the second
    layer's input projection takes its input's gradient, which the first's has none of, its own launch."""
    from dew.nn.kernels.lowered import kernel_calls

    def launches(layers: int) -> int:
        # Every lowered call, a function no run reaches too (`unrun`): the code lowered, each once.
        return len([call for call in kernel_calls(_mamba1_lowered("sm90", layers), unrun=True)
                    if call.kind == "mosaic_gpu" and call.name.startswith("selective_scan")])

    one = launches(1)
    assert one > 0 and launches(2) == one


Shapes = set[tuple[int, ...]]


def _packed_step(rows: int, devices: int) -> tuple[jax.stages.Lowered, Shapes]:
    """A bf16 gated delta net's forward and gradient over `rows` rows of 128 tokens, each three packed
    documents, its token coordinates built in the step as a trainer builds them once a batch
    (`dew.layout.coordinates`), lowered for an assumed H100 over an abstract mesh of `devices` splitting its
    rows (the recurrence template takes the H100's training cell), and its parameters' shapes."""
    from jax.sharding import AbstractMesh, AxisType

    from dew.layout import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.linear import GatedDeltaNet

    layer = GatedDeltaNet(256, 1, 2, 128, 128, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((rows, 128, 256), jnp.bfloat16)
    segments = np.repeat(np.searchsorted([40, 100], np.arange(128), side="right")[None] + 1, rows, axis=0)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x, segments):
        metadata = AttentionMetadata(coordinates=coordinates(segments=segments, max_segments=3))
        return jnp.asarray(layer.apply(variables, x, MixerCall(metadata=metadata))).astype(jnp.float32).sum()

    device = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90").abstract_device
    mesh = AbstractMesh((devices,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)
    given = jax.ShapeDtypeStruct(segments.shape, jnp.int32)
    with assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        traced = jax.jit(jax.value_and_grad(loss)).trace(variables, x, given)
    shapes = {_squeezed(leaf.shape) for leaf in jax.tree.leaves(variables)}
    return traced.lower(lowering_platforms=("cuda",)), shapes


Operation = tuple[str, str, tuple, tuple]
"""A lowered operation: its name, its callee or custom call's target, and its operands' and results'
`(shape, element type)`."""


def _operations(lowered: jax.stages.Lowered) -> list[Operation]:
    """Every operation of a lowered program in program order (its StableHLO module's walk, as
    `dew.nn.kernels.lowered.triton_calls` reads it)."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import typed

    found: list[Operation] = []

    def visit(operation: ir.Operation) -> ir.WalkResult:
        attributes = operation.attributes
        target = ""
        if "call_target_name" in attributes:
            target = ir.StringAttr(attributes["call_target_name"]).value
        elif "callee" in attributes:
            target = attributes["callee"].value
        found.append((operation.name, target, typed(operation.operands), typed(operation.results)))
        return ir.WalkResult.ADVANCE

    module = lowered.compiler_ir(dialect="stablehlo")
    assert module is not None
    with module.context:
        module.operation.walk(visit, ir.WalkOrder.PRE_ORDER)
    return found


def _collective(name: str) -> str | None:
    """The collective a lowered operation `name` is (`instrumentation.collective`, its StableHLO dialect's
    name in HLO's spelling), None for any other."""
    return instrumentation.collective(name.removeprefix("stablehlo.").replace("_", "-"))


def _squeezed(shape) -> tuple[int, ...]:
    """`shape` without its unit dimensions: a gradient's sum may reduce a parameter reshaped so (the short
    conv's `[512, 1, 4]` weight as `[512, 4]`)."""
    return tuple(size for size in shape if size != 1)


GATED_DELTA_NET = (256, 1, 2, 128, 128)
"""`_gated_delta_net`'s layer: 256 features, one key head and two value heads of 128."""


def _gated_delta_net(policy):
    """A bf16 gated delta net's loss, its variables and its input, the loss under the remat rung `policy`
    (`decoder_block.RematPolicy`'s `save`; None, none)."""
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.linear import GatedDeltaNet

    layer = GatedDeltaNet(*GATED_DELTA_NET, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, 128, GATED_DELTA_NET[0]), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x):
        return jnp.asarray(layer.apply(variables, x)).astype(jnp.float32).sum()

    if policy is not None:
        loss = jax.checkpoint(loss, policy=RematPolicy(save=policy).checkpoint_policy())
    return loss, variables, x


def _template_launches(policy) -> int:
    """The recurrence template's launches in a bf16 gated delta net's forward and gradient
    (`_gated_delta_net`), lowered for an assumed H100 (whose training cell the template takes), the loss
    under the remat rung `policy`."""
    loss, variables, x = _gated_delta_net(policy)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=("cuda",))
    return len(_own_launches(lowered, ("recurrence",)))


def test_a_remat_rung_keeping_the_delta_rules_residuals_runs_the_templates_forward_once():
    """A gated delta net under a remat rung that saves its delta rule's names (`DELTA_RULE_RESIDUALS`: its
    output and the template's inverse and memory, named as the port names its own) runs the template's
    forward launches once, as the layer without remat does, where the rung that saves nothing ('full')
    replays them in the backward: a Qwen3.5-4B training step at 4x6,144 tokens a device under 'full' ran
    each GDN layer's forward twice, 63.6 ms of its 1.6 s on an H100 (row 2023)."""
    from dew.nn.residuals import DELTA_RULE_RESIDUALS

    unrematted, saved, full = (_template_launches(policy) for policy in (None, DELTA_RULE_RESIDUALS, ()))
    assert unrematted == saved < full, (unrematted, saved, full)


def test_a_packed_recurrence_runs_on_each_devices_own_rows():
    """A packed gated delta net on a mesh splitting its rows runs on each device's rows, as its lowered GPU
    program states it: lowered for an H100 over two devices and two rows, its recurrence template's Mosaic
    GPU calls are one device's over one row, operand for operand (`recurrence_chunk.template_rule`, a
    per-shard map); no scan (a cumsum, a reduce window) runs along the batch's flattened tokens, whose split
    over a mesh XLA's GPU partitioner expands into a loop a token (the packed documents' offsets come from
    the batch's `Coordinates.firsts`, a sort of each row's slots); and its only collectives are its
    parameters' gradients' sums. On the whole batch every device of a 2xH100 FSDP run ran the
    template on the global rows, and each layer's offsets took 97 loops of a token an iteration (row 1897,
    CONTRIBUTING's multi-device lowering). The final executable's loops need a GPU's compile; this proves
    their cause absent from the program it compiles."""
    (sharded, parameters), (local, _) = _packed_step(rows=2, devices=2), _packed_step(rows=1, devices=1)
    operations = _operations(sharded)

    def recurrences(lowered) -> list:
        # The recurrence's own Mosaic GPU launches, each its operands' and results' shapes and types: its
        # projections' (the GEMM's) run on XLA's mesh, not a map's.
        return [call.signature for call in _own_launches(lowered, PER_SHARD_KERNELS["packed recurrence"])
                if call.kind == "mosaic_gpu"]

    calls = recurrences(sharded)
    assert calls and calls == recurrences(local)
    scanned = [operands for name, target, operands, _ in operations
               if name == "stablehlo.reduce_window" or (name == "func.call" and target.startswith("cumsum"))]
    assert scanned and all(2 * 128 not in shape for operand in scanned for shape, _ in operand), scanned
    reduced = {_squeezed(shape) for name, _, _, results in operations if _collective(name)
               for shape, _ in results}
    assert reduced <= parameters, (reduced, parameters)


def _split_delta_forward(length: int, devices: int) -> jax.stages.Lowered:
    """A bf16 gated delta net's forward over one row of `length` tokens, lowered for an assumed H100 over an
    abstract mesh whose sequence axis splits it `devices` ways."""
    from jax.sharding import AbstractMesh, AxisType

    from dew.nn.linear import GatedDeltaNet

    layer = GatedDeltaNet(256, 1, 2, 128, 128, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((1, length, 256), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))
    device = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90").abstract_device
    mesh = AbstractMesh((devices,), ("sequence",), axis_types=(AxisType.Auto,), abstract_device=device)
    with assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        return jax.jit(layer.apply).trace(variables, x).lower(lowering_platforms=("cuda",))


def test_a_gated_delta_net_split_over_the_sequence_runs_each_devices_own_slice():
    """A gated delta net on a mesh splitting its sequence runs the recurrence on each device's slice, as its
    lowered H100 program states it: over two devices and 384 tokens, every kernel call of the layer over one
    device's 192 tokens is among its calls, operand for operand, but the conv's, which reads its three-token
    halo too, beside its slice's summary (the rule's write from zero, its transfer chained in XLA,
    `recurrence_chunk.transferred`), where the rule ran the whole sequence on
    every device before (row 1437); and its collectives are the halo's and the summaries' gathers alone, no
    activation reduced (`recurrence_chunk.entering_memory`, `linear.sequence_conv`). Its projections (the
    GEMM's) run on XLA's mesh, not a map's."""
    def kernels(lowered: jax.stages.Lowered) -> list[tuple]:
        # The layer's own launches, each the arrays it reads (`_own_launches`).
        return [call.signature[0] for call in _own_launches(lowered, PER_SHARD_KERNELS["packed recurrence"])]

    sharded = _split_delta_forward(384, 2)
    operations = _operations(sharded)
    calls, local = kernels(sharded), kernels(_split_delta_forward(192, 1))
    convolved = [(((1, 195, 512), dtype), *rest) for (shape, dtype), *rest in local if shape == (1, 192, 512)]
    assert convolved and all(call in calls for call in convolved), (calls, local)
    assert all(call in calls for call in local if call[0][0] != (1, 192, 512)), (calls, local)
    collectives = {_collective(name) for name, *_ in operations if _collective(name)}
    assert collectives <= {"all-gather", "collective-permute"}, collectives


def test_a_gpu_the_table_does_not_name_keeps_the_resources_its_device_reports():
    """A CUDA device of a generation no row names (a B200, sm100) takes its multiprocessors and its
    block's shared memory from the device, and Hopper's warpgroup MMA from its capability, 9.0 alone,
    so a launch sized by them sizes itself rather than taking a default for want of a row."""
    blackwell = runtime_facts(GpuTarget("sm100", "NVIDIA B200", host_links={}), SimpleNamespace(
        compute_capability="10.0", core_count=148, shared_memory_per_block_optin=232448, local_hardware_id=0,
        device_kind="NVIDIA B200"))
    hopper = runtime_facts(GpuTarget("sm90", "NVIDIA H100 80GB HBM3", host_links={}), SimpleNamespace(
        compute_capability="9.0", core_count=132, shared_memory_per_block_optin=232448, local_hardware_id=0,
        device_kind="NVIDIA H100 80GB HBM3"))
    assert (blackwell.multiprocessors, blackwell.shared_limit, blackwell.wgmma) == (148, 232448, False)
    assert (hopper.multiprocessors, hopper.shared_limit, hopper.wgmma) == (132, 232448, True)


def test_a_parts_gpu_facts_are_the_facts_its_kernels_read():
    """`dew.gpu_facts` reads the target Dew's kernels resolve, for a named part (by generation, device kind or
    alias alike) and for this process's device within `assumed`; its peaks read-only, a part Dew knows
    nothing of and a process whose device is no GPU refused."""
    import dew
    from dew.nn.kernels import generation, targets

    target = generation.gpu_target("sm90")
    facts = dew.gpu_facts("sm90")
    assert facts == dew.gpu_facts(target.device_kind)
    assert dew.gpu_facts("sm80") == dew.gpu_facts("a100")
    assert (facts.multiprocessors, facts.clock_hz, facts.memory_bandwidth, facts.l2_bytes,
            facts.shared_per_block, facts.registers, facts.instruction_families) == (
        target.multiprocessors, target.clock_hz, target.memory_bandwidth, target.l2_bytes,
        targets.shared_budget(target), target.multiprocessor.registers, ("wgmma", "mma.sync"))
    with generation.assumed("sm80"):
        assert dew.gpu_facts() == dew.gpu_facts("sm80")
    with pytest.raises(TypeError):
        facts.dense_peaks["bf16"] = 0.0
    with pytest.raises(ValueError):
        dew.gpu_facts("not a gpu")
    with pytest.raises(ValueError):
        dew.gpu_facts()


def test_a_block_chooses_its_ops_kernels_over_a_layers_own():
    """`dew.kernels.use`, the public kernel choice: an RMSNorm layer naming XLA's norm runs it; within a block
    choosing the Pallas norm (beside a nested block choosing another op's), the block's choice holds over the
    layer's, so a row past the Pallas norm's 8192-feature register tile is refused (`KernelRefused`, its op
    and kernel the block's) rather than run on XLA's in silence; past the block the layer's own runs again;
    a block naming no op Dew dispatches is refused."""
    import dew
    from dew.nn.norms import RMSNorm

    x = jnp.ones((2, 16384), jnp.float32)
    norm = RMSNorm(implementation="xla")
    params = norm.init(jax.random.key(0), x)
    before = norm.apply(params, x)
    with (dew.kernels.use(rms_norm="pallas"), dew.kernels.use(attention="xla"),
          pytest.raises(dew.kernels.KernelRefused) as refused):
        norm.apply(params, x)
    assert (refused.value.choice, refused.value.kernel) == ("rms_norm", "pallas")
    np.testing.assert_array_equal(norm.apply(params, x), before)
    with pytest.raises(ValueError), dew.kernels.use(rms_nrom="pallas"):
        pass


def a_gpu_reports_its_block_and_multiprocessors_whether_or_not_a_row_names_it():
    """The default device's shared memory a block and multiprocessors come from JAX's device: a bare
    target of its generation, holding none of the table's resources, takes the same ones the
    default device's target reports, and the row's own where the table records them."""
    device = jax.devices()[0]
    named = gpu_target()
    bare = runtime_facts(GpuTarget(device_generation(), device.device_kind, host_links={}), device)
    assert bare.shared_limit is not None and bare.multiprocessors == device.core_count
    assert (bare.shared_limit, bare.multiprocessors, bare.wgmma) == (
        named.shared_limit, named.multiprocessors, named.wgmma)
    row = TARGETS.get(device_generation())
    if row is not None and row.shared_limit is not None:
        assert named.shared_limit == row.shared_limit


def a_gpu_reports_its_clock_and_memory_bandwidth_from_its_driver():
    """The default device's multiprocessor clock and memory bandwidth, which JAX's device does not
    carry, come from the CUDA driver at the device's own ordinal (`local_hardware_id`, which a process
    seeing a subset of the GPUs numbers from zero): positive, and a GPU's bandwidth between that of the
    slowest and the fastest memory Dew's targets name."""
    target = gpu_target()
    assert target.clock_hz > 1e8
    rows = [row.memory_bandwidth for row in TARGETS.values() if row.memory_bandwidth]
    assert min(rows) / 2 < target.memory_bandwidth < 2 * max(rows)


def test_a_call_reads_its_facts_from_the_devices_its_context_places_it_on():
    """The devices a call's target and generation are read from (`generation.placed_devices`, the first of
    them its target's) are the ones its context places it on: a set mesh's own, in its order, or the
    default device, never the process's first where the call runs on another (row 8990: a call placed on a
    second local GPU read the first's instruction family and resources)."""
    from dew.nn.kernels import generation

    devices = jax.local_devices()
    with jax.set_mesh(Mesh(np.asarray(devices[2:4]), ("x",))):
        assert generation.placed_devices() == devices[2:4]
    with jax.default_device(devices[1]):
        assert generation.placed_devices() == [devices[1]]


def _named(choice: str) -> str | None:
    """The kernel a `kernel_choices` block in effect names for `choice`, None where none does."""
    from dew import _cache

    return dict(_cache.KERNEL_CHOICES.value).get(choice)


def test_a_blocked_prefix_scan_keeps_cumsums_dtype_and_infinities():
    """A blocked running sum sums in `cumsum`'s dtype throughout, so a requested int8 wraps as `cumsum`'s
    does and a bool counts in the default integer; a running maximum or minimum of infinities is
    infinite, as numpy's is."""
    import jax.numpy as jnp

    from dew.layout import prefix_max, prefix_min, prefix_sum

    wrapped = prefix_sum(np.full((1, 200), 1, np.int8), dtype=jnp.int8)
    expected = jnp.cumsum(jnp.full((1, 200), 1, jnp.int8), axis=1, dtype=jnp.int8)
    np.testing.assert_array_equal(wrapped, expected)
    assert wrapped.dtype == jnp.int8
    counted = prefix_sum(np.ones((1, 130), bool))
    assert counted.dtype == jnp.cumsum(jnp.ones((1, 130), bool), axis=1).dtype and int(counted[0, -1]) == 130
    lows, highs = np.full((1, 130), -np.inf, np.float32), np.full((1, 130), np.inf, np.float32)
    np.testing.assert_array_equal(prefix_max(lows), lows)
    np.testing.assert_array_equal(prefix_min(highs), highs)
    np.testing.assert_array_equal(prefix_min(highs, reverse=True), highs)


def test_a_batchs_token_layout_split_over_its_tokens_compiles_no_loop_a_token():
    """The token layout a step builds from a packed, padded batch (its documents' starts, each token's
    rank in its document and in its row, the layers' counted places, block numbers and ends, and learned
    positions' places), compiled by XLA's CUDA pipeline for two H100s with the batch's token axis split
    between them (`compile_only_gpus`, no GPU attached), runs no loop: a running scan along a split axis
    became a loop of one iteration a token in XLA's GPU partitioner, a 2xH100 training step's tenfold
    slowdown (ledger 1905); each runs in blocks no mesh splits (`dew.layout.prefix_sum`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.decision.model import key_runs
    from dew.layout import coordinates, real_places
    from dew.nn.inputs import counted_places, numbered_blocks
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.visibility import block_ends

    def layout(segments, valid):
        tokens = coordinates(segments=segments, valid=valid, max_segments=4)
        return (tokens.positions, tokens.starts, real_places(valid), counted_places(segments, valid, None),
                numbered_blocks(tokens, segments.shape, 16), block_ends(segments),
                key_runs(jnp.minimum(segments, 2), segments, 2))

    mesh = Mesh(np.array(compile_only_gpus("sm90", 2)), ("sequence",))
    split = NamedSharding(mesh, PartitionSpec(None, "sequence"))
    shapes = (jax.ShapeDtypeStruct((4, 8192), jnp.int32, sharding=split),
              jax.ShapeDtypeStruct((4, 8192), jnp.bool_, sharding=split))
    from dew.telemetry.instrumentation import hlo_instructions

    compiled = jax.jit(layout, in_shardings=(split, split)).lower(*shapes).compile()
    program = hlo_instructions(compiled)
    loops = [name for name, instruction in program.items() if instruction.op == "while"]
    assert not loops, loops


@pytest.mark.mesh(devices=4)
def test_a_packed_batchs_coordinates_in_a_step_over_an_explicit_sequence_split_are_its_hosts():
    """A packed, padded batch's token coordinates (`coordinates`), built in a step whose rows an Explicit data
    axis splits and whose tokens an Explicit sequence axis splits, are those its host builds (`xp=np`): its
    documents' starts across gaps and a shard's cut, each token's rank in its document and the documents'
    first slots, laid as its fields lie, its segments or its validity alone split; a shared vector of places
    given kept as it is; its firsts again from its starts (`Coordinates.along_tokens`), and a prefix run's
    blocks of its documents (`prefix_groups`), of their first places or their prompts, alike (row 17734: the
    starts' gather along the split row was refused, and in every reader of a row's documents beside it)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.layout import coordinates, prefix_groups

    places = np.arange(32)
    packed = (~np.isin(places, [5, 6, 14, 15, 30, 31]), np.repeat([1, 1, 2, 3], [5, 11, 8, 8]))
    across = (~((places >= 8) & (places < 16)), np.repeat([1, 2], [20, 12]))
    valid = np.stack([packed[0], across[0]] * 2)
    segments = np.stack([packed[1], across[1]] * 2).astype(np.int32)
    roles = np.where(places % 7 == 3, 2, 1)[None].repeat(4, 0).astype(np.int32)
    host = coordinates(segments=segments, valid=valid, max_segments=4, xp=np)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    split, rows = (NamedSharding(mesh, PartitionSpec("data", "sequence")),
                   NamedSharding(mesh, PartitionSpec("data", None)))

    def traced(function, *fields):
        with jax.set_mesh(mesh):
            return jax.jit(function)(*(jax.device_put(field, placed) for field, placed in fields))

    for laid in ((split, split), (rows, split)):
        built = traced(lambda segments, valid: coordinates(segments=segments, valid=valid, max_segments=4),
                       *zip((segments, valid), laid, strict=True))
        for name in ("positions", "segments", "valid", "starts", "firsts"):
            np.testing.assert_array_equal(np.asarray(getattr(built, name)), getattr(host, name), err_msg=name)
        assert built.starts.sharding.spec == split.spec, (laid, built.starts.sharding)
        again = traced(lambda segments, valid: coordinates(segments=segments, valid=valid, max_segments=4)
                       .along_tokens(lambda field: field).firsts, *zip((segments, valid), laid, strict=True))
        np.testing.assert_array_equal(np.asarray(again), host.firsts)
    shared = (places.astype(np.int32), NamedSharding(mesh, PartitionSpec()))
    given = traced(lambda segments, valid, shared: coordinates(segments=segments, valid=valid,
                                                               positions=shared).positions,
                   (segments, split), (valid, split), shared)
    np.testing.assert_array_equal(np.asarray(given), places)

    def blocks(prefix):
        return traced(lambda documents, real, roles: prefix_groups(documents, real, prefix, roles=roles,
                                                                  assistant=2),
                      (segments, split), (valid, split), (roles, split))

    for prefix in (2, "prompt"):
        np.testing.assert_array_equal(np.asarray(blocks(prefix)), prefix_groups(
            segments, valid, prefix, roles=roles, assistant=2, xp=np), err_msg=str(prefix))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("mask", ["gapped, split alike", "gapped, whole along its row", "right padded"])
def test_a_held_convolution_over_an_explicit_sequence_split_is_its_whole_rows_laid_as_they_lie(mask):
    """A causal convolution of rows behind a held history (`held_conv1d`): rows whose real tokens hold gaps
    (their real tokens gathered to the front by their order, `dew.layout.valid_order`, and back by their
    rank), their mask split as the tokens are or whole along its row, or rows whose real tokens come first
    (`right_padded`, convolved as they stand), in a step whose rows an Explicit data axis splits and whose
    tokens an Explicit sequence axis splits: its outputs, the history it leaves and its inputs' gradient are
    the unsplit call's, its outputs laid as its inputs lie (row 17787: the order sorted a split row, a row
    gathered back from its whole convolution came back unsplit, and a right-padded row's history was read
    off a split stream)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.linear import held_conv1d

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 32, 8)).astype(np.float32)
    kernel = rng.normal(size=(8, 4)).astype(np.float32)
    places = np.arange(32)
    padded = mask == "right padded"
    valid = (places[None, :] < np.array([32, 28, 20, 9])[:, None] if padded else
             np.stack([~np.isin(places, [3, 4, 17, 30])] * 2 + [~np.isin(places, [8, 9, 10, 11, 12])] * 2))

    def convolved(x, valid):
        def loss(x):
            return jnp.sum(held_conv1d(x, jnp.asarray(kernel), valid, right_padded=padded)[0] ** 2)

        out, history = held_conv1d(x, jnp.asarray(kernel), valid, right_padded=padded)
        return out, history, jax.grad(loss)(x)

    whole = jax.jit(convolved)(x, valid)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    split = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    rows = NamedSharding(mesh, PartitionSpec("data", None))
    masked = rows if mask == "gapped, whole along its row" else split
    with jax.set_mesh(mesh):
        taken = jax.jit(convolved)(jax.device_put(x, split), jax.device_put(valid, masked))
    for name, one, other in zip(("outputs", "history", "gradient"), taken, whole, strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other), err_msg=name)
    assert taken[0].sharding.spec == PartitionSpec("data", "sequence", None), taken[0].sharding


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("split", ["every operand", "its layout beside whole activations",
                                   "its fork table alone"])
@pytest.mark.parametrize("mask", ["gapped", "right padded"])
def test_a_forked_convolution_over_an_explicit_sequence_split_is_its_whole_rows_laid_as_they_lie(mask, split):
    """A causal convolution over documents one continues another of (`forked_conv`, `dew.layout.Forks`),
    rows whose real tokens hold gaps (gathered to the front by their order and back by their rank) or come
    first (`right_padded`, convolved as they stand), in a step whose Explicit data and sequence axes split
    its activations and its layout by rows and tokens, its layout alone beside whole activations, or its
    fork table alone along its documents: its outputs and its inputs' gradient are the unsplit call's, within
    the bound two fp32 sums of their products differ by, its outputs laid as its inputs lie (row 17787's
    review: a right-padded fork padded its split row, and a layout or fork table split beside whole
    activations was read as unsplit)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from reference_error import assert_fp32_reduction_bound

    from dew.layout import Coordinates, Forks
    from dew.nn.linear import forked_conv

    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 32, 8)).astype(np.float32)
    kernel = jnp.asarray(rng.normal(size=(8, 4)).astype(np.float32))
    places = np.broadcast_to(np.arange(32), (4, 32))
    padded = mask == "right padded"
    segments = (np.where(places < 12, 1, np.where(places < 24, 2, 0)) if padded
                else np.where(places < 16, 1, 2)).astype(np.int32)
    valid = segments > 0 if padded else ~np.isin(places, [3, 4, 20, 27])
    parents = np.asarray([[0, 1]] * 4, np.int32)
    depth, held = Forks.depth_of(parents), Forks.held_of(parents)

    def convolved(x, weights, segments, valid, parents):
        laid = Coordinates(segments=segments, valid=valid, forks=Forks(parents, depth=depth, held=held),
                           max_segments=2, right_padded=padded)

        def conv(taps, x):
            return forked_conv(x, taps, laid, activation=False)

        def weighed(taps, weights):
            return jax.grad(lambda x: jnp.sum(conv(taps, x) * weights))(x)

        # Linear taps: each output and each input's gradient one sum of products, their magnitudes the same
        # sums' of the products' absolute values (`assert_fp32_reduction_bound`).
        return (conv(kernel, x), conv(jnp.abs(kernel), jnp.abs(x)), weighed(kernel, weights),
                weighed(jnp.abs(kernel), jnp.abs(weights)))

    weights = rng.normal(size=x.shape).astype(np.float32)
    whole = jax.jit(convolved)(x, weights, segments, valid, parents)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    rows, apart = NamedSharding(mesh, PartitionSpec("data", "sequence")), NamedSharding(mesh, PartitionSpec())
    table = NamedSharding(mesh, PartitionSpec(None, "sequence"))
    laid = {"every operand": (rows, rows, apart), "its layout beside whole activations": (apart, rows, apart),
            "its fork table alone": (apart, apart, table)}[split]
    with jax.set_mesh(mesh):
        given = jax.device_put(x, laid[0])
        fields = (jax.device_put(field, laid[1]) for field in (segments, valid))
        taken = jax.jit(convolved)(given, jax.device_put(weights, laid[0]), *fields,
                                   jax.device_put(parents, laid[2]))
    # The partitioner sums the products in its own order: within two fp32 reductions' bound, an output of its
    # taps, an input's gradient of its own document's taps and its child's history's.
    taps = kernel.shape[1]
    assert_fp32_reduction_bound(taken[0], whole[0], whole[1], terms=taps)
    assert_fp32_reduction_bound(taken[2], whole[2], whole[3], terms=2 * taps)
    assert taken[0].sharding.is_equivalent_to(given.sharding, 3), (taken[0].sharding, given.sharding)


@pytest.mark.mesh(devices=4)
def test_an_engram_lookback_of_gapped_rows_over_an_explicit_sequence_split_is_their_whole_rows():
    """Engram's look-back over rows whose real tokens hold gaps, its positions one `[S]` vector the rows
    share (a cached call's `Coordinates.positions`), in a step whose rows an Explicit data axis splits and
    whose tokens an Explicit sequence axis splits: each token's ids, which of them are blocked, and the
    history it leaves are the unsplit call's, its ids laid as its tokens lie (row 17787's review: the shared
    vector was read along a second axis it has none of)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.engram import _lookback

    rng = np.random.default_rng(0)
    compressed = rng.integers(0, 50, size=(4, 32)).astype(np.int32)
    places = np.arange(32)
    valid = np.stack([~np.isin(places, [3, 4, 17, 30])] * 2 + [~np.isin(places, [8, 9, 10, 11, 12])] * 2)

    def looked(compressed, valid, positions):
        return _lookback(compressed, valid, positions, 3)

    whole = jax.jit(looked)(compressed, valid, places.astype(np.int32))
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    split = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    with jax.set_mesh(mesh):
        shared = jax.device_put(places.astype(np.int32), NamedSharding(mesh, PartitionSpec("sequence")))
        taken = jax.jit(looked)(jax.device_put(compressed, split), jax.device_put(valid, split), shared)
    for name, one, other in zip(("ids", "blocked", "history"), taken, whole, strict=True):
        np.testing.assert_array_equal(np.asarray(one), np.asarray(other), err_msg=name)
    assert taken[0].sharding.spec == PartitionSpec("data", "sequence", None), taken[0].sharding


def _topology_trainer(topology: str, checkpoints=None):
    """A tiny Llama's language-model trainer over the TPU `topology`'s compile-only devices
    (`compile_only_tpus`), its state sharded whole over them."""
    import optax

    from dew.nn.backbones import CausalTransformer
    from dew.nn.kernels.generation import compile_only_tpus
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer

    devices = compile_only_tpus(topology)
    model = CausalTransformer(vocab_size=256, num_layers=2, num_heads=4, emb_features=128, mlp_features=256,
                              dtype=jnp.bfloat16)
    return Trainer(LMObjective(model, 64), optax.adamw(1e-4), key=jax.random.key(0),
                   mesh=MeshSpec(fsdp=len(devices)).build(devices), checkpoints=checkpoints,
                   advanced=TrainerAdvanced(layout=Layout(min_shard=1)))


def _topology_ahead(topology: str):
    """`_topology_trainer`'s first step compiled ahead for `topology` here (`compile_ahead`)."""
    from dew.training.ahead import compile_ahead

    trainer = _topology_trainer(topology)
    return compile_ahead(trainer, {"text": np.zeros((trainer.device_mesh.devices.size, 65), np.int32)})


@pytest.mark.usefixtures("libtpu_shared")
def test_a_step_compiles_ahead_here_for_a_tpu_topology_and_states_each_devices_memory(tmp_path):
    """A run's step compiles ahead on this CPU host for a TPU topology it is not running on, its mesh
    built over the topology's devices (`compile_only_tpus`, `jax.experimental.topologies`), as MaxText's
    train_compile compiles, through the plan a run takes (`compile_ahead`, `Trainer._compiled_plan`):
    each device's memory is XLA's own for that TPU, and a topology of more devices holds less of the
    sharded state on each. It saves as any step compiled ahead does (`AheadOfTime`), loads back as the
    same program, and runs on that many TPUs of its chip alone (ledger 2551)."""
    from dew.training.ahead import AheadOfTime

    small, large = (_topology_ahead(name) for name in ("v5e:2x2", "v5e:4x4"))
    for ahead, count in ((small, 4), (large, 16)):
        assert (ahead.generation, ahead.devices) == ("v5e", count) and ahead.plan is not None
        assert ahead.argument_bytes > 0 and ahead.temp_bytes > 0
    assert large.argument_bytes < small.argument_bytes
    small.save(tmp_path / "step.dew-aot")
    loaded = AheadOfTime.load(tmp_path / "step.dew-aot")
    assert loaded.program == small.program
    with pytest.raises(ValueError):
        loaded.loaded()


class _Placed:
    """A reader of token rows that keeps its place (`get_state`) and has no `close`, noting in `read`
    each place it reads a batch at."""

    def __init__(self, read: list[int]):
        self.at, self.read = 0, read

    def __iter__(self):
        return self

    def __next__(self):
        self.read.append(self.at)
        self.at += 1
        return {"text": np.full((4, 65), self.at % 256, np.int32)}

    def get_state(self):
        return json.dumps(self.at).encode()

    def set_state(self, state):
        self.at = json.loads(state)


@pytest.mark.mesh(devices=4)
@pytest.mark.usefixtures("libtpu_shared")
def test_a_resumed_run_compiles_ahead_for_a_tpu_topology_where_its_checkpoint_left_it(tmp_path):
    """A run trained a step here and compiled ahead for a TPU topology from its checkpoint
    (`AheadTarget.compiled`) compiles the step its resume takes: its stream, a reader with no `close`,
    reads its first batch from the checkpoint's position, not the start, at the rung its checkpoint
    records, and nothing is placed on the topology's devices (train 325's review of ledger 2551)."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.nn.backbones import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, Trainer
    from dew.training.targets import AheadTarget

    read: list[int] = []
    data = Loader(train=lambda partition: _Placed(read), val=None, batch=4, records=None)
    model = CausalTransformer(vocab_size=256, num_layers=2, num_heads=4, emb_features=128, mlp_features=256,
                              dtype=jnp.bfloat16)
    here = Trainer(LMObjective(model, 64), optax.adamw(1e-4), key=jax.random.key(0),
                   mesh=Mesh(np.asarray(jax.devices()[:4]), ("fsdp",)),
                   advanced=TrainerAdvanced(layout=Layout(min_shard=1)),
                   checkpoints=Checkpoints(str(tmp_path / "run")))
    here.fit(data, steps=1, checkpoint_every=1)
    assert read[0] == 0
    read.clear()
    target = AheadTarget("v5e:2x2", 4, str(tmp_path / "step.dew-aot"))
    resumed = _topology_trainer("v5e:2x2", checkpoints=Checkpoints(str(tmp_path / "run")))
    ended = target.compiled(resumed, data, steps=2)
    assert read and read[0] == 1
    assert ended.ahead.plan is not None and ended.ahead.devices == 4


@pytest.mark.usefixtures("libtpu_shared")
def test_a_topology_compile_writes_the_persistent_cache_and_compiles_again_past_its_entry(
        tmp_path, monkeypatch):
    """A TPU topology's compile ahead with the persistent cache on writes its executable's entry, keyed by
    the topology, for a process of its devices to read, and a second compile ahead of the same step in this
    process compiles again past it: a compile-only client reads no entry back, as it has no device to load
    one onto (Dew's JAX build, post75), where reading one failed ("PjRtCompiler must be constructed with a
    Client") and each compile ahead ran with the cache turned off."""
    from jax.experimental.compilation_cache import compilation_cache

    from dew._cache import enable_compilation_cache
    from dew.training.ahead import compile_ahead

    monkeypatch.setenv("XLA_FLAGS", os.environ.get("XLA_FLAGS", ""))
    settings = ("jax_compilation_cache_dir", "jax_enable_compilation_cache",
                "jax_persistent_cache_min_compile_time_secs", "jax_persistent_cache_min_entry_size_bytes")
    previous = {name: getattr(jax.config, name) for name in settings}
    try:
        jax.config.update("jax_enable_compilation_cache", val=True)
        enable_compilation_cache(str(tmp_path / "cache"))
        compilation_cache.reset_cache()
        trainer = _topology_trainer("v5e:2x2")
        rows = np.zeros((trainer.device_mesh.devices.size, 65), np.int32)
        before = set((tmp_path / "cache").iterdir())
        assert compile_ahead(trainer, {"text": rows}).executable
        written = set((tmp_path / "cache").iterdir()) - before
        assert written
        assert compile_ahead(trainer, {"text": rows}).executable
    finally:
        for name, value in previous.items():
            jax.config.update(name, val=value)
        compilation_cache.reset_cache()
