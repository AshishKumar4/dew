"""A training step lowered for a CUDA GPU on a host without one (`dew.training._lowering`)."""

import dataclasses
import functools
import json
import logging
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.sharding import Mesh

from dew.nn.kernels.generation import (
    PALLAS_CHOICES,
    TARGETS,
    GpuTarget,
    Route,
    architecture,
    assumed,
    chosen as kernel_choices,
    chosen_kernel,
    device_generation,
    family,
    fp8_tensor_cores,
    gpu_mesh,
    gpu_target,
    route,
    routes,
    runtime_facts,
    triton_runs,
)
from dew.nn.kernels.lowered import custom_calls, triton_kernels
from dew.nn.kernels.selection import Refusal
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.telemetry import instrumentation
from dew.training import TrainerAdvanced
from dew.training._lowering import KernelReport, kernel_report

ROOT = Path(__file__).resolve().parents[1]


def test_a_kernel_report_keeps_distinct_refusals_with_the_same_message():
    first = Route("ssd", "xla", "pallas", Refusal("width", "unsupported", "workspace"),
                  "sm90", "training", forced="pallas")
    second = Route("ssd", "xla", "pallas", Refusal("dtype", "unsupported", "arithmetic"),
                   "sm90", "training")
    counted = {}
    for entry in KernelReport((first, second, first), ()).record()["routes"]:
        count = entry.pop("count")
        entry["refusal"] = Refusal(**entry["refusal"])
        counted[Route(**entry)] = count
    assert counted == {first: 2, second: 1}


def _doubled(x):
    """A Pallas kernel that interprets wherever Dew's kernels do (`triton_runs`)."""
    def kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] * 2

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                          interpret=not triton_runs(), name="doubled")(x)


def test_a_kernel_traced_for_an_assumed_gpu_lowers_to_a_named_triton_call():
    """Traced under an assumed A100 on that GPU's mesh, a kernel lowers on any host to one Triton call,
    by its name; traced for a CPU it interprets, and calls none."""
    x = jax.ShapeDtypeStruct((64,), jnp.float32)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), 'sm80')
    with assumed('sm80'), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(_doubled).trace(x).lower(lowering_platforms=('cuda',))
    assert triton_kernels(lowered) == {"doubled": 1}
    with jax.default_device(jax.devices('cpu')[0]):
        assert triton_kernels(jax.jit(_doubled).lower(x)) == {}


# The Triton kernels each Pallas kernel a selector can take lowers to, by their `pallas_call` names,
# and the probe that runs them: an expert layer's forward and backward (`_experts_lowered`), a
# Mamba-2 layer's (`_mamba2_lowered`), or a model step ("step").
FAMILIES = {
    ('grouped_matmul', 'pallas'): ("experts", {"pallas_triton_ragged_dot", "tgmm_ragged_dot"}),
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
def test_a_kernel_behind_a_loop_of_no_trips_is_compiled_and_launches_none(generation):
    """A grouped GEMM's forward in a while loop of no trips, its counter counting from 0 while below 0: the
    template's kernels, lowered once in a function of their own (`tuning.lowered_once`), which JAX lowers
    and compiles, so the compile gate's inventory holds them (`kernel_calls(..., unrun=True)`), and which
    launch none, so the kernel report and the FLOP count leave them out alike, the step's Triton kernel its
    one launch (2958's review: a kernel of no runs once turned a live kernel's stated FLOPs unknown)."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.lowered import kernel_calls
    from dew.telemetry.instrumentation import hlo_flops

    def step(x, w, sizes):
        def body(carry):
            trip, total = carry
            product = gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()
            return trip + 1, total + product

        _, total = jax.lax.while_loop(lambda carry: carry[0] < 0, body, (jnp.int32(0), jnp.float32(0)))
        return total, _doubled(x)

    x, w = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)
    with (assumed(generation), jax.sharding.use_abstract_mesh(mesh), kernel_choices(grouped_matmul="mosaic"),
          routes() as found):
        lowered = jax.jit(step).trace(x, w, sizes).lower(lowering_platforms=("cuda",))
    assert any(call.kind == "mosaic_gpu" for call in kernel_calls(lowered, unrun=True))
    assert not any(call.kind == "mosaic_gpu" for call in kernel_calls(lowered))
    record = kernel_report(found, lowered).record()
    assert not templated_calls(record)
    assert triton_kernels(lowered) == {"doubled": 1}
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None and flops.hardware == 0
    assert record["unsized"] == flops.unsized


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_conditional_launches_its_branch_of_the_most_stated_flops(generation):
    """A grouped GEMM's forward in nested conditionals, a branch of one call beside one of two conditionals
    whose branches make two and three, each call the one function its kernels lower once in
    (`tuning.lowered_once`): the kernel report counts the branch of the most stated FLOPs alone, three
    calls of one call's launches, and the FLOP count of the same program counts the same, as a run takes
    one branch of each (the scaled attention forward's kernels beside the common ones,
    `attention_algebra.may_scale`); a branch holding a conditional its trace decided is charged that
    conditional's selected arm, not its largest (row 13714)."""
    from dew.nn.kernels import gemm
    from dew.telemetry.instrumentation import hlo_flops

    def calls(x, w, sizes, count):
        return sum(gemm.gemm(x * (index + 1), w, sizes, out_dtype=jnp.bfloat16).astype(jnp.float32).sum()
                   for index in range(count))

    def nested(outer: int, first: int, second: int):
        # A conditional of `outer` calls beside one choosing `first` calls or `second` by its `inner`.
        def step(x, w, sizes, taken, inner):
            return jax.lax.cond(taken, lambda: calls(x, w, sizes, outer), lambda: jax.lax.cond(
                inner, lambda: calls(x, w, sizes, first), lambda: calls(x, w, sizes, second)))

        return step

    x, w = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    sizes, flag = jax.ShapeDtypeStruct((2,), jnp.int32), jax.ShapeDtypeStruct((), jnp.bool_)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)

    def lowered_report(fn, *shapes):
        with (assumed(generation), jax.sharding.use_abstract_mesh(mesh),
              kernel_choices(grouped_matmul="mosaic"), routes() as found):
            lowered = jax.jit(fn).trace(*shapes).lower(lowering_platforms=("cuda",))
        return lowered, kernel_report(found, lowered).record()

    lowered, record = lowered_report(nested(1, 2, 3), x, w, sizes, flag, flag)
    _, alone = lowered_report(lambda x, w, sizes: calls(x, w, sizes, 1), x, w, sizes)
    once = templated_calls(alone)
    assert once and templated_calls(record) == {name: 3 * count for name, count in once.items()}
    templated = [entry for entry in record["launches"] if entry["kind"] == "mosaic_gpu"]
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None and flops.hardware == sum(entry["flops"] for entry in templated) > 0
    # A conditional its trace decided, both its arms lowered, charged its selected arm alone: beside a branch
    # of two calls, a branch deciding against five for one is the smaller, so the two are counted.
    decided = False
    _, record = lowered_report(functools.partial(nested(2, 5, 1), inner=decided), x, w, sizes, flag)
    assert templated_calls(record) == {name: 2 * count for name, count in once.items()}


@pytest.mark.parametrize(("start", "bound", "step", "bits", "signed", "trips"), [
    (0, 12, 1, 32, True, 12), (0, 12, 5, 32, True, 3), (4, 2, 1, 32, True, 0), (0, 12, 0, 32, True, math.inf),
    (0, 127, 1, 8, True, 127), (0, 128, 1, 8, True, math.inf), (0, 128, 1, 8, False, 128),
    (250, 260, 3, 8, False, math.inf)])
def test_a_counted_loops_trips_are_one_rule_for_an_executable_and_a_lowered_program(start, bound, step, bits,
                                                                                    signed, trips):
    """The trips of a loop counting an integer from `start` by `step` below `bound`, by the one rule both an
    executable's loop and a lowered program's are read by (`instrumentation.counted_trips`, row 2945): the
    ceiling of the span over the step, none for a bound below the start, and infinite for a step that is not
    positive or a last step its counter's type cannot hold (signed or not), which a wrapped counter need
    never reach."""
    from dew.telemetry.instrumentation import counted_trips

    assert counted_trips(start, bound, step, bits, signed=signed) == trips


def test_a_call_that_runs_none_adds_none_however_often_its_caller_runs():
    """A function's runs from the entry (`instrumentation.call_weights`) take nothing from a call that runs
    none: one in a loop of no trips inside a function of unknown runs (a loop of no static count around
    it), so a kernel the entry also calls once runs once, known, not unknown (row 2933's review)."""
    from dew.telemetry.instrumentation import call_weights

    weights = call_weights({"main": {"f": math.inf, "k": 1.0}, "f": {"k": 0.0}, "k": {}}, "main")
    assert weights == {"main": 1.0, "f": math.inf, "k": 1.0}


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


def test_a_cutlass_grouped_gemm_is_sized_by_its_shapes_and_an_unknown_call_is_unsized():
    """dew_cutlass's grouped GEMMs, lowered for the GPU, count each token row's product once in the FLOP
    count and in the kernel report; a custom call nothing sizes counts as an unsized launch in both."""
    from dew.telemetry.instrumentation import hlo_flops

    # The wheel's two targets as it states them: the grouped GEMM, then its weight gradient.
    forward, weights = pytest.importorskip("dew_cutlass").TARGETS
    tokens, kernel = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 64),
                                                                                          jnp.bfloat16)
    cotangent, sizes = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16), jax.ShapeDtypeStruct((2,), jnp.int32)

    def step(tokens, kernel, cotangent, sizes):
        out = jax.ffi.ffi_call(forward, jax.ShapeDtypeStruct((256, 64), jnp.bfloat16))(
            tokens, kernel, sizes, transpose_w=False)
        gradient = jax.ffi.ffi_call(weights, jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16))(
            tokens, cotangent, sizes)
        unknown = jax.ffi.ffi_call("an_unknown_kernel", jax.ShapeDtypeStruct((256, 64), jnp.bfloat16))(out)
        return unknown, gradient

    lowered = jax.jit(step).trace(tokens, kernel, cotangent, sizes).lower(lowering_platforms=("cuda",))
    record = kernel_report((), lowered).record()
    assert {(entry["kind"], entry["name"]): entry["calls"] for entry in record["launches"]} == {
        (None, "an_unknown_kernel"): 1, ("grouped_gemm", forward): 1, ("grouped_gemm", weights): 1}
    assert record["unsized"] == 1
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None
    assert (flops.hardware, flops.unsized) == (2 * 2 * 256 * 128 * 64, 1)


def test_a_tpu_grouped_gemm_states_its_cost_to_the_flop_count():
    """The grouped GEMM's two launches on a TPU core (the template's, on the MXU's bundle), lowered for a TPU
    on this CPU, state the work their walks emit (row 14181: 256 rows in two groups at 128-row tiles,
    three tiles where the data puts the groups' boundary within one, its 1.5x the products'), which the
    kernel report and the FLOP count both read, and declare the model's apart, its products' exactly."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling
    from dew.telemetry.instrumentation import hlo_flops

    tiles = tiling.Tiles(128, 128, 128, 2, 1, family='mxu')
    lhs, rhs = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128),
                                                                                    jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)

    def step(lhs, rhs, sizes):
        out = mosaic_gpu.gmm(lhs, rhs, sizes, tiles=tiles, transpose_rhs=False, out_dtype=jnp.bfloat16,
                             multiprocessors=1)
        return out, mosaic_gpu.tgmm(lhs, out, sizes, tiles=tiles, out_dtype=jnp.bfloat16, multiprocessors=1)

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


def test_a_tpu_launch_declares_the_models_share_of_its_work():
    """A launch on a TPU core (the MXU bundle's) declares the model's share of the work its cost states, as a
    GPU family's does (`mosaic.checked`'s frontend attribute): lowered for a TPU on this CPU, its kernel call
    and the FLOP count read the model's 123 of its stated 1,000, not its hardware's (a grouped product's
    padded tiles no model work; row 14181's GEMM launches stating their walks)."""
    from jax.experimental.pallas import tpu as pltpu

    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import bundles
    from dew.telemetry.instrumentation import hlo_flops

    row = jax.ShapeDtypeStruct((8, 128), jnp.float32)

    def step(x):
        launch = bundles.named("mxu", jnp.bfloat16, None).kernel(
            lambda x_ref, out_ref: pltpu.sync_copy(x_ref, out_ref), out_type=(row,), grid=(1,),
            grid_names=("i",), consumers=1, interpret=False,
            cost=pl.CostEstimate(flops=1000, transcendentals=0, bytes_accessed=8192), model_flops=123)
        return launch(x)

    device = jax.sharding.AbstractDevice(device_kind=TARGETS["v5e"].device_kind, num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,),
                                     abstract_device=device)
    with assumed("v5e"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(step).trace(row).lower(lowering_platforms=("tpu",))
    assert [(call.kind, call.model_flops, call.flops) for call in kernel_calls(lowered)] == [
        ("mosaic_tpu", 123, 1000)]
    flops = hlo_flops(lowered.as_text(dialect="hlo"))
    assert flops is not None and (flops.model, flops.hardware) == (123, 1000)


def test_every_pallas_kernel_a_measured_cell_runs_has_a_lowering_probe():
    """A Pallas kernel a selector's measured cell runs on some GPU (`Op.declared`) is one this file lowers
    for that GPU on a CPU: a new cell needs its kernels in FAMILIES, so no Triton lowering first runs in a
    GPU session's compile."""
    from dew.nn.kernels import grouped_matmul, norm_swiglu

    named = {(op.choice, kernel.name) for op in (norm_swiglu.NORM, norm_swiglu.SWIGLU, grouped_matmul.GROUPED)
             for kernel, _ in op.declared.values() if kernel.name in PALLAS_CHOICES}
    assert named <= set(FAMILIES), sorted(named - set(FAMILIES))


@pytest.mark.parametrize("generation", ["sm80", "sm120"])
def test_the_compensated_norm_vjp_lowers_for_both_gpu_generations(generation):
    """Explicit Pallas checks the candidate even before that generation opts in.

    The reverse pass's compensated sums and their rounded assembly must lower
    too; interpreting on CPU cannot expose broken multi-result GPU assembly.
    """
    from dew.nn.norms import rms_normalized

    def forward_backward(x, scale, seed):
        def norm(x, scale):
            return rms_normalized(x, scale, 1e-5, jnp.bfloat16, scale_offset=True,
                                   scale_after_cast=True, fp32_statistics=True, implementation='pallas')
        y, backward = jax.vjp(norm, x, scale)
        return y, *backward(seed)

    x = jax.ShapeDtypeStruct((32, 17), jnp.bfloat16)
    scale = jax.ShapeDtypeStruct((17,), jnp.float32)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(forward_backward).trace(x, scale, x).lower(lowering_platforms=('cuda',))


def _step_lowered(generation: str | GpuTarget):
    """A bf16 Qwen 3.5 hybrid's language-model training step (tests/fixtures/hf/qwen35-tiny: three gated
    delta net layers and one attention layer, its delta nets' heads 32 wide, a power of two as a real
    model's and the short conv's kernels take), lowered for `generation` from abstract state as
    tools/kernel_picks.py lowers one (`TrainerAdvanced(lower_for=...)`): the `Lowered` its dry run raises."""
    import optax

    from dew.interop.hf_decoders import translate_config
    from dew.nn.backbones import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer
    from dew.training._lowering import Lowered

    config = json.loads((ROOT / "tests" / "fixtures" / "hf" / "qwen35-tiny" / "config.json").read_text())
    fields = translate_config({**config.get("text_config", config), "linear_key_head_dim": 32,
                               "linear_value_head_dim": 32})
    model = CausalTransformer(**{**fields, "dtype": jnp.bfloat16})
    trainer = Trainer(LMObjective(model, 128), optax.adamw(1e-4), key=jax.random.key(0),
                      advanced=TrainerAdvanced(lower_for=generation))
    state = jax.eval_shape(trainer.initial_state, trainer.objective.initializer, trainer.key)
    with pytest.raises(Lowered) as lowered:
        # A row for each of the host's devices, which the trainer's data axis splits.
        trainer.compile(state, {"text": jax.ShapeDtypeStruct((jax.device_count(), 129), jnp.int32)})
    return lowered.value


@pytest.mark.parametrize("generation", GPUS)
def test_a_hybrid_language_model_step_lowers_for_every_gpu(generation):
    """A Qwen 3.5 hybrid's training step, its gated delta nets, attention, norms and SwiGLU, lowers on this
    CPU for every GPU Dew's sessions take (`GPUS`): its dry run raises the `Lowered` program."""
    _step_lowered(generation)


def test_a_step_lowered_for_a_gpus_own_sku_traces_its_launches_for_that_model():
    """`lower_for` given a GPU's own target (`gpu_target` of a GH200, as tools/kernel_picks.py gives its
    attached GPU's) lowers the step for that SKU, not its generation's canonical GPU (an H100): the
    `Lowered` names its generation, and each launch traced for it is that model's (`tuning.seen`'s
    placements, `tuning._mesh_kind`), so the tuner measures it on that GPU and stores it under its kind."""
    from dew.nn.kernels import tuning

    gh200 = gpu_target("NVIDIA GH200 480GB")
    with tuning.seen() as traced:
        lowered = _step_lowered(gh200)
    assert lowered.generation == "sm90" and traced
    assert {tuning._mesh_kind(observed.placed) for observed in traced} == {gh200.device_kind}


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_scanned_stacks_kernel_report_counts_every_layers_launches_as_the_flop_count_does(generation):
    """A bf16 language model of two like layers, its stack scanned (`generation.chosen(layer_scan="scanned")`,
    as host and bank layouts require) or unrolled (`layer_scan="plain"`), its training step lowered for the
    GPU through `lower_for` (`--trainer.lower-for`'s dry run): its kernel report counts each kernel's
    launches and FLOPs alike both ways, every layer's, and as the FLOP count of the same program counts
    them (row 2933: a scan's body once, its kernels at half)."""
    import optax

    from dew.nn.backbones import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_flops
    from dew.training import Trainer
    from dew.training._lowering import Lowered

    def reported(scanned: bool) -> tuple[dict, object]:
        from model_support import stacked

        model = CausalTransformer(vocab_size=256, emb_features=128, num_layers=2, num_heads=2,
                                  mlp_features=256, max_seq_len=128, dtype=jnp.bfloat16)
        with stacked(scanned):
            trainer = Trainer(LMObjective(model, 128), optax.adamw(1e-4), key=jax.random.key(0),
                              advanced=TrainerAdvanced(lower_for=generation))
            state = jax.eval_shape(trainer.initial_state, trainer.objective.initializer, trainer.key)
            with pytest.raises(Lowered) as lowered:
                trainer.compile(state, {"text": jax.ShapeDtypeStruct((jax.device_count(), 129), jnp.int32)})
        return lowered.value.kernels.record(), hlo_flops(lowered.value.lowered.as_text(dialect="hlo"))

    (scanned, counted), (unrolled, alike) = reported(scanned=True), reported(scanned=False)

    def launches(record) -> dict[str, tuple]:
        return {entry["name"]: (entry["calls"], entry["flops"]) for entry in record["launches"]}

    assert launches(scanned) and launches(scanned) == launches(unrolled)
    # The FLOP count sizes the launches the report states and leaves out the ones it leaves unsized, so
    # both count every layer's: the same FLOPs and the same unsized launches scanned as unrolled.
    assert counted is not None and alike is not None
    assert (counted.hardware, counted.unsized) == (alike.hardware, alike.unsized)
    assert scanned["unsized"] == unrolled["unsized"] == counted.unsized


@pytest.mark.mesh(devices=2)
def test_a_decoders_residual_norms_run_the_fused_kernel_on_a_data_parallel_step():
    """A bf16 decoder whose layers norm each branch's output (`sandwich_norms`) and whose stack ends in its
    final norm, its training step lowered for an H100 over two devices' automatic data axis with the fused
    norm chosen (`dew.kernels.use`): every residual-shaped norm names its input's axes
    (`decoder_block.residual_normed`), so each runs on its shard's rows and the step lowers with the norm's
    kernels, where an unplaced call on an automatic axis is refused the kernel (row 822)."""
    import optax

    import dew
    from dew.nn.backbones import CausalTransformer
    from dew.nn.kernels.templates import assembled
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer
    from dew.training._lowering import Lowered

    model = CausalTransformer(vocab_size=256, emb_features=128, num_layers=2, num_heads=2, mlp_features=256,
                              max_seq_len=128, dtype=jnp.bfloat16, sandwich_norms=True)
    trainer = Trainer(LMObjective(model, 128), optax.adamw(1e-4), key=jax.random.key(0),
                      advanced=TrainerAdvanced(lower_for="sm90"))
    state = jax.eval_shape(trainer.initial_state, trainer.objective.initializer, trainer.key)
    with dew.kernels.use(rms_norm="pallas"), pytest.raises(Lowered) as lowered:
        trainer.compile(state, {"text": jax.ShapeDtypeStruct((jax.device_count(), 129), jnp.int32)})
    # Each kernel's name less its launch's digest (`report.named`).
    kernels = {assembled.kernel_of(name)[0] for name in triton_kernels(lowered.value.lowered)}
    assert {"rms_norm_forward", "rms_norm_backward"} <= kernels


def test_a_full_remat_runs_check_lowers_its_step_at_each_modules_whole_recomputation():
    """A run of a full-remat fit policy lowered for a GPU it lacks (`LowerFor`) lowers the step its
    search would compile, each module at the top of its ladder (`FitPolicy.remat`), not the configured
    rung (review of row 11934)."""
    import optax

    from dew.nn.backbones import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.objectives.lm import LMObjective
    from dew.training import Trainer
    from dew.training._lowering import Lowered

    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=16)
    trainer = Trainer(LMObjective(model, 16), optax.sgd(1e-2), key=jax.random.key(0),
                      advanced=TrainerAdvanced(lower_for="sm90"),
                      split=1, remat="full")
    state = jax.eval_shape(trainer.initial_state, trainer.objective.initializer, trainer.key)
    with pytest.raises(Lowered):
        trainer.compile(state, {"text": jax.ShapeDtypeStruct((jax.device_count(), 17), jnp.int32)})
    assert trainer.objective.model.remat == REMAT_POLICIES["full"]


@pytest.mark.parametrize("bound", [None, 64], ids=["undeclared", "declared"])
def test_a_packed_delta_net_lowers_for_an_a100_whatever_documents_its_rows_declare(bound):
    """A bf16 gated delta net over packed rows of 128 tokens in 8 documents, their bound undeclared
    (so the row's length, 128, far more than its two chunks) or declared at 64: its forward and backward
    lower for an A100 on this CPU, whatever the bound."""
    from dew.batch import coordinates
    from dew.nn.inputs import AttentionMetadata, MixerCall
    from dew.nn.linear import GatedDeltaNet

    layer = GatedDeltaNet(emb_features=64, num_k_heads=2, num_v_heads=2, head_k_dim=32, head_v_dim=32,
                          dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 128, 64), jnp.bfloat16)
    segments = jnp.asarray(np.repeat(np.arange(1, 9), 16)[None].repeat(2, 0), jnp.int32)
    call = MixerCall(AttentionMetadata(coordinates=coordinates(segments=segments, max_segments=bound)))
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(0), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x):
        return layer.apply(variables, x, call).astype(jnp.float32).sum()

    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), "sm80")
    with assumed("sm80"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=('cuda',))


def _experts_lowered(generation: str, implementation: str):
    """An expert layer's bf16 forward and backward, as a MoE step runs them, lowered for `generation`."""
    from dew.nn.moe import ExpertMLP

    experts = ExpertMLP(num_experts=8, hidden_features=128, out_features=64, implementation=implementation,
                        dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((256, 64), jnp.bfloat16)
    indices = jnp.asarray(np.arange(512).reshape(256, 2) % 8, jnp.int32)
    weights = jnp.full((256, 2), 0.5, jnp.float32)
    variables = jax.eval_shape(lambda: experts.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype), weights,
                                                    indices))

    def loss(variables, x):
        return experts.apply(variables, x, weights, indices).astype(jnp.float32).sum()

    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        return jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=('cuda',))



@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_kernel_launches_only_where_every_axis_of_its_mesh_is_manual(generation):
    """Row 1923: the toolkit's launch point refuses, as it traces, a kernel under a mesh axis larger than
    one device that XLA's partitioner would split around it (`sharding.per_shard`); inside a `shard_map`
    holding that axis manual, each device's launch reads its own rows and lowers."""
    from jax.sharding import AbstractMesh, AxisType, PartitionSpec

    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates.gemm import mosaic_gpu

    x, w = jax.ShapeDtypeStruct((512, 128), jnp.bfloat16), jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((2,), jnp.int32)
    with assumed(generation):
        target = gpu_target(generation)
        launch = grouped_matmul.MosaicGmm()
        bound = launch.bind(x, w, sizes, interpret=False, out_dtype="bfloat16", trans_rhs=False)
        tile = launch.derived(bound, target)

    def launched(x, w, sizes):
        return mosaic_gpu.gmm(x, w, sizes, tiles=tile, transpose_rhs=False, out_dtype=jnp.bfloat16,
                              multiprocessors=target.multiprocessors)

    mesh = gpu_mesh(AbstractMesh((2,), ("data",), axis_types=(AxisType.Auto,)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        with pytest.raises(ValueError):
            jax.jit(launched).trace(x, w, sizes)
        per_device = jax.shard_map(launched, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec(),
                                                                  PartitionSpec()),
                                   out_specs=PartitionSpec("data"), check_vma=False)
        jax.jit(per_device).trace(x, w, sizes).lower(lowering_platforms=("cuda",))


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


def _norm_step(rows: int):
    """A residual stream's fused RMSNorm over `[2, rows / 2, 256]`, its scale replicated."""
    from dew.nn.kernels import norm_swiglu

    def portable(x, scale):
        wide = x.astype(jnp.float32)
        return (wide * jax.lax.rsqrt(jnp.mean(wide * wide, -1, keepdims=True) + 1e-6) * scale).astype(x.dtype)

    def loss(x, scale):
        y = norm_swiglu.rms_norm(x, scale, 1e-6, jnp.bfloat16, offset=False, after_cast=False,
                                 portable=portable,
                                 axes=("activation_batch", "activation_length", "activation_embed"))
        return y.astype(jnp.float32).sum()

    return loss, (jax.ShapeDtypeStruct((2, rows // 2, 256), jnp.bfloat16),
                  jax.ShapeDtypeStruct((256,), jnp.float32))


def _swiglu_step(rows: int):
    """A feed-forward's fused SiLU product over `[2, rows / 2, 512]`."""
    from dew.nn.kernels import norm_swiglu

    def loss(gate, up):
        def portable(gate, up):
            return (jax.nn.silu(gate.astype(jnp.float32)) * up).astype(gate.dtype)

        y = norm_swiglu.swiglu(gate, up, portable,
                               axes=("activation_batch", "activation_length", "activation_mlp"))
        return y.astype(jnp.float32).sum()

    shaped = jax.ShapeDtypeStruct((2, rows // 2, 512), jnp.bfloat16)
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
"""Each op whose kernels run per shard (row 1923, bible §7), its step at a number of rows. Each lane adds its
ops here."""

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
    """Bible §7, row 1923: an op's forward and backward, lowered for the GPU on an abstract two-device mesh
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
def test_a_per_group_bias_reaches_its_launch_at_its_groups_extent(generation):
    """Row 3963 (kernel-templates.md §3, Appendix C row 10): a grouped product's bias of each group's own,
    `[G, N]` on the axes `('groups', 'columns')`, lowered for the GPU, reaches the product's launch as
    `[G, N]`: the launch reads no `[rows, N]` operand, the buffer of each row's bias the epilogue's fusion
    exists to remove."""
    from dew.nn.kernels import gemm
    from dew.telemetry.instrumentation import custom_call_kind

    rows, depth, width, groups = 384, 128, 256, 4

    def biased(x, w, sizes, b):
        return gemm.gemm(x, w, sizes,
                         epilogue=Hook(lambda acc, bias: acc + bias, (Side(b, ("groups", "columns")),)),
                         out_dtype=jnp.bfloat16)

    args = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((groups, depth, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((groups,), jnp.int32), jax.ShapeDtypeStruct((groups, width), jnp.float32))
    from jax.sharding import AbstractMesh, AxisType

    mesh = gpu_mesh(AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(biased).trace(*args).lower(lowering_platforms=("cuda",))
    launches = [call.operands for call in custom_calls(lowered)
                if custom_call_kind(call.target) in ("triton", "mosaic_gpu")]
    assert launches
    assert all((rows, width) not in operands for operands in launches), launches


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_fused_epilogues_intermediates_never_reach_global_memory(generation):
    """Row 1705: a grouped product's consumers fused into its epilogue (`fuser.fuse` over
    `fused_gemm.fusible_gemm`: a SiLU of the scaled product plus a residual, cast to bf16), lowered for the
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
        product = fused_gemm.fusible_gemm(x, w, sizes)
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


@pytest.mark.parametrize("generation", GPUS)
def test_an_expert_layer_lowers_for_every_gpu(generation):
    """An expert layer's bf16 forward and backward under 'auto', its grouped matmul and SiLU product as
    the generation's cells run them, lowers on this CPU for every GPU a row names, and the A100's and the
    G4's."""
    _experts_lowered(generation, 'auto')


def _mamba2_lowered(generation: str):
    """A bf16 Mamba-2 layer's forward and backward, as a hybrid's step runs them, lowered for
    `generation` after its launches are settled as the trainer settles a step's (`tuning.tune`, which
    lowers it with every launch's description and reads them back)."""
    from dew.nn.kernels import tuning
    from dew.nn.mixers.mamba2 import Mamba2

    layer = Mamba2(emb_features=128, num_heads=4, head_dim=64, state_size=64, chunk_size=64,
                   dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x):
        return jnp.asarray(layer.apply(variables, x)).astype(jnp.float32).sum()

    def lower():
        return jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=('cuda',))

    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ('data',)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        return tuning.tune(lower)


def _mamba1_lowered(generation_name: str, layers: int = 1):
    """`layers` bf16 Mamba layers of one shape in series, forward and backward, their selective scans the
    template's where its selector takes the call (`recurrence_chunk.SELECTIVE`, the template chosen), lowered
    for `generation_name` after its launches are settled as the trainer settles a step's (`tuning.tune`)."""
    from dew.nn.kernels import tuning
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
        return tuning.tune(lower)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_a_mamba_layer_lowers_its_template_scan_for_each_gpu_it_takes(generation_name):
    """A Mamba layer, its selective scan the template's and its launches settled as the trainer settles
    them, lowers on this CPU for each GPU the template takes it on (an A100's and an H100's), forward and
    backward each a Mosaic GPU launch."""
    from dew.nn.kernels.lowered import kernel_calls

    names = {call.name for call in kernel_calls(_mamba1_lowered(generation_name))
             if call.kind == "mosaic_gpu"}
    assert {"selective_scan", "selective_scan_backward"} <= names, names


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


@pytest.mark.parametrize("generation", GPUS)
def test_a_mamba2_layer_lowers_for_every_gpu(generation):
    """A Mamba-2 layer, its launches settled as the trainer settles them, lowers on this CPU for every GPU
    a row names, and the A100's and the G4's, its scan, short conv and unweighted norm included."""
    _mamba2_lowered(generation)


def test_a_mamba2_layer_lowers_its_ssd_scan_on_each_shard_of_a_tpu_mesh():
    """On a TPU mesh splitting its rows, a Mamba-2 layer's Pallas scan lowers to Mosaic on each shard
    (`manual_map`), as Mosaic needs: lowered for an assumed TPU v5p on an abstract two-device mesh,
    forward and backward, each scan's custom call holds one row of the two, at the layer's widths."""
    from jax.sharding import AbstractDevice, AbstractMesh, AxisType

    from dew.nn.mixers.mamba2 import Mamba2

    layer = Mamba2(emb_features=128, num_heads=4, head_dim=64, state_size=64, chunk_size=64,
                   dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 128, 128), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    def loss(variables, x):
        return jnp.asarray(layer.apply(variables, x)).astype(jnp.float32).sum()

    device = AbstractDevice(device_kind=TARGETS["v5p"].device_kind, num_cores=None, platform="tpu")
    mesh = AbstractMesh((2,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)
    with assumed("v5p"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=("tpu",))
    calls = [call for call in custom_calls(lowered) if call.target == "tpu_custom_call"]
    assert len(calls) == 2, calls
    for call in calls:
        assert {(1, 128, 4, 64), (1, 4, 128, 64)} & {*call.operands, *call.results}, call


Shapes = set[tuple[int, ...]]


def _packed_step(rows: int, devices: int) -> tuple[jax.stages.Lowered, Shapes]:
    """A bf16 gated delta net's forward and gradient over `rows` rows of 128 tokens, each three packed
    documents, its token coordinates built in the step as a trainer builds them once a batch
    (`dew.batch.coordinates`), lowered for an assumed H100 over an abstract mesh of `devices` splitting its
    rows (the recurrence template takes the H100's training cell), and its parameters' shapes."""
    from jax.sharding import AbstractMesh, AxisType

    from dew.batch import coordinates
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


def test_a_remat_rung_keeping_a_gated_delta_nets_output_keeps_one_array_of_it():
    """A gated delta net on the template under the rung that keeps its scan's output and its conv's beside
    the projections (`minimal_with_scan_and_conv`) keeps one array of its output's size: the output its
    gated norm reads, named as the recurrence's (`residuals.recurrence_output`), the norm formed again in
    XLA for the out projection's pullback. With the norm in its training forward's output launch, the rung
    kept the normed output beside it, and Qwen3.5-4B's two-device step held 3.42 GiB more a GPU (row 14433:
    temporaries 27,406,687,488 -> 31,079,039,232 bytes, a second such array a layer and each layer's launch
    output live to the step's peak)."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    loss, variables, x = _gated_delta_net(REMAT_POLICIES['minimal_with_scan_and_conv'].save)
    _, _, heads, _, width = GATED_DELTA_NET
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        # The pullback's residuals, its leaves, as the step keeps them for its backward.
        kept = jax.tree.leaves(jax.eval_shape(lambda *operands: jax.vjp(loss, *operands)[1], variables, x))
    shapes = [leaf.shape for leaf in kept]
    assert shapes.count((*x.shape[:2], heads, width)) == 1, shapes


def test_a_packed_recurrence_runs_on_each_devices_own_rows():
    """A packed gated delta net on a mesh splitting its rows runs on each device's rows, as its lowered GPU
    program states it: lowered for an H100 over two devices and two rows, its recurrence template's Mosaic
    GPU calls are one device's over one row, operand for operand (`recurrence_chunk.template_rule`, a
    per-shard map); no scan (a cumsum, a reduce window) runs along the batch's flattened tokens, whose split
    over a mesh XLA's GPU partitioner expands into a loop a token (the packed documents' offsets come from
    the batch's `Coordinates.firsts`, a sort of each row's slots); and its only collectives are its
    parameters' gradients' sums. On the whole batch every device of a 2xH100 FSDP run ran the
    template on the global rows, and each layer's offsets took 97 loops of a token an iteration (row 1897,
    bible 7's multi-device lowering). The final executable's loops need a GPU's compile; this proves their
    cause absent from the program it compiles."""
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
    activation reduced (`recurrence_chunk.entering_memory`, `linear.sequence_conv`)."""
    def kernels(operations: list[Operation]) -> list[tuple]:
        return [(target, operands) for name, target, operands, _ in operations
                if name == "stablehlo.custom_call"]

    operations = _operations(_split_delta_forward(384, 2))
    calls, local = kernels(operations), kernels(_operations(_split_delta_forward(192, 1)))
    convolved = [(target, (((1, 195, 512), dtype), *rest)) for target, ((shape, dtype), *rest) in local
                 if shape == (1, 192, 512)]
    assert convolved and all(call in calls for call in convolved), (calls, local)
    assert all(call in calls for call in local if call[1][0][0] != (1, 192, 512)), (calls, local)
    collectives = {_collective(name) for name, *_ in operations if _collective(name)}
    assert collectives <= {"all-gather", "collective-permute"}, collectives


def _ssd_forward(generation: str, rows: int, devices: int) -> jax.stages.Lowered:
    """A bf16 Mamba-2 layer's forward over `rows` rows of 128 tokens, its scan on the recurrence template
    (`SCAN`'s 'mosaic_gpu', named: a declared cell may give the port the generation's forward), lowered for
    an assumed `generation` over an abstract mesh of `devices` splitting its rows."""
    from jax.sharding import AbstractMesh, AxisType

    from dew.nn.mixers.mamba2 import Mamba2

    layer = Mamba2(emb_features=128, num_heads=4, head_dim=64, state_size=64, chunk_size=64,
                   dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((rows, 128, 128), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))
    device = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation).abstract_device
    mesh = AbstractMesh((devices,), ("data",), axis_types=(AxisType.Auto,), abstract_device=device)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh), kernel_choices(ssd="mosaic_gpu"):
        return jax.jit(layer.apply).trace(variables, x).lower(lowering_platforms=("cuda",))


def test_a_mamba2_forward_runs_its_template_scan_on_each_devices_own_rows():
    """A Mamba-2 layer's forward on a mesh splitting its rows runs the recurrence template's scan on each
    device's rows (`SCAN`'s template, `recurrence_chunk.template_rule`, a per-shard map), as its lowered H100
    program states it: lowered over two devices and two rows, its Mosaic GPU calls are one device's over one
    row, operand for operand, and it holds no collective (bible 7's multi-device lowering, row 1963). An
    A100's template refuses this scan: no config of mma.sync's fits it."""
    def launches(lowered) -> list:
        # Its Mosaic GPU launches, each its operands' and results' shapes and types (`KernelCall.signature`).
        return [call.signature for call in _own_launches(lowered) if call.kind == "mosaic_gpu"]

    sharded = _ssd_forward("sm90", rows=2, devices=2)
    calls = launches(sharded)
    assert calls and calls == launches(_ssd_forward("sm90", rows=1, devices=1))
    assert not [name for name, *_ in _operations(sharded) if _collective(name)]


@pytest.mark.parametrize("generation, cores", [
    ("sm80", False), ("sm86", False), ("sm89", True), ("sm90", True), ("sm100", True), ("sm120", True),
    ("v6e", False), ("cpu", False)])
def test_fp8_tensor_cores_are_a_fact_of_the_compute_capability(generation, cores):
    """Capability 8.9 and later multiplies FP8 (its architecture states an 8-bit rate), whether or not the
    target table names the generation."""
    assert fp8_tensor_cores(generation) is cores


@pytest.mark.parametrize("generation, claimed", [
    ("sm75", None), ("sm80", "mma.sync"), ("sm86", "mma.sync"), ("sm87", "mma.sync"),
    ("sm89", "mma.sync"), ("sm90", "wgmma"), ("sm100", "tcgen05"), ("sm103", "tcgen05"),
    ("sm110", "tcgen05"), ("sm120", "mma.sync"), ("sm121", "mma.sync"), ("sm130", "mma.sync"),
    ("sm91", "mma.sync"), ("sm70", None), ("sm60", None), ("v5e", "tpu"), ("cpu", None)])
def test_a_generations_instruction_family_is_its_compute_capabilitys(generation, claimed):
    """The family a template's mainloop claims comes from the compute capability alone, a GPU the table
    names or not (sm87, sm110 and sm121 it does not; an NVIDIA GPU past every rule, sm130 or sm91, mma.sync,
    which every NVIDIA GPU from Ampere issues); a Turing GPU (no bf16 MMA), one before it or a CPU is in
    none."""
    assert family(generation) == claimed


def test_an_unseen_member_of_a_family_takes_its_familys_facts_and_its_own_device_attributes():
    """A Blackwell GPU no row names (sm110) takes the family's facts: its tensor rates and tensor memory are
    tcgen05's."""
    target = GpuTarget("sm110", "an unseen Blackwell", 227 * 1024, multiprocessors=20, clock_hz=1.5e9,
                       memory_bandwidth=273e9, host_links={})
    blackwell = architecture("sm100")
    assert blackwell is not None
    assert (target.tensor_rates, target.tmem_columns, target.wgmma) == (blackwell.tensor_rates, 512, False)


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


def test_a_compile_only_gpu_states_its_facts_and_asks_the_driver_nothing():
    """A compile-only GPU's target takes the multiprocessors and shared memory its topology states, and asks
    the CUDA driver nothing (`runtime_facts`'s `read`), which on a host whose GPUs are hidden has no device
    to answer (rows 6717, 7924)."""
    from dew.nn.kernels.generation import compile_only_gpus

    def driver(ordinal, attribute):
        raise RuntimeError(f"the driver was asked attribute {attribute} of GPU {ordinal}")

    device = compile_only_gpus("sm90", multiprocessors=114)[0]
    target = runtime_facts(GpuTarget("sm90", device.device_kind, host_links={}), device, read=driver)
    assert (target.multiprocessors, target.shared_limit) == (114, device.shared_memory_per_block_optin)


def test_a_gpu_target_takes_the_clocks_bandwidth_and_l2_its_driver_reports():
    """A real device's target takes its multiprocessor clock, its memory bandwidth (twice the memory clock
    times the bus's bytes) and its L2 cache from the CUDA driver's attributes, read at the driver's
    boundary (`read`, `dew._devices.gpu_attribute`'s signature); where no driver loads (`read` gives
    None), the table's stay."""
    from dew._devices import CLOCK_RATE, GLOBAL_MEMORY_BUS_WIDTH, L2_CACHE_SIZE, MEMORY_CLOCK_RATE
    reported = {CLOCK_RATE: 1_755_000, MEMORY_CLOCK_RATE: 2_619_000, GLOBAL_MEMORY_BUS_WIDTH: 5120,
                L2_CACHE_SIZE: 52_428_800}
    device = SimpleNamespace(compute_capability="9.0", core_count=132, shared_memory_per_block_optin=232448,
                             local_hardware_id=3, device_kind="NVIDIA H100 80GB HBM3")
    table = GpuTarget("sm90", "NVIDIA H100 80GB HBM3", clock_hz=1830e6, memory_bandwidth=3350e9,
                      l2_bytes=50 * 2 ** 20, host_links={})
    driven = runtime_facts(table, device, read=lambda ordinal, attribute: reported[attribute])
    assert (driven.clock_hz, driven.memory_bandwidth, driven.l2_bytes) == (
        1_755_000e3, 2 * 2_619_000e3 * 5120 / 8, 52_428_800)
    undriven = runtime_facts(table, device, read=lambda ordinal, attribute: None)
    assert (undriven.clock_hz, undriven.memory_bandwidth, undriven.l2_bytes) == (1830e6, 3350e9, 50 * 2 ** 20)


def test_a_parts_gpu_facts_are_the_facts_its_kernels_read():
    """`dew.gpu_facts` reads the target Dew's kernels resolve, for a named part (by generation, device kind or
    alias alike) and for this process's device within `assumed`; its peaks read-only, a part Dew knows
    nothing of and a process whose device is no GPU refused."""
    import dew
    from dew.nn.kernels import generation

    target = generation.gpu_target("sm90")
    facts = dew.gpu_facts("sm90")
    assert facts == dew.gpu_facts(target.device_kind)
    assert dew.gpu_facts("sm80") == dew.gpu_facts("a100")
    assert (facts.multiprocessors, facts.clock_hz, facts.memory_bandwidth, facts.l2_bytes,
            facts.shared_per_block, facts.registers, facts.instruction_families) == (
        target.multiprocessors, target.clock_hz, target.memory_bandwidth, target.l2_bytes,
        generation.shared_budget(target), target.multiprocessor.registers, ("wgmma", "mma.sync"))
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


def each_process_reads_the_facts_of_the_gpu_it_sees(tmp_path):
    """Two processes, each seeing one GPU (`CUDA_VISIBLE_DEVICES`): the second's device is global id 1
    and its own ordinal 0, and each process's kernel target holds the CUDA driver's clock, bandwidth and
    multiprocessors for that GPU, the same in both, as GPUs of one kind give."""
    from process_support import ProcessGroup, coordinator_port, report_of, start_process

    worker = Path(__file__).with_name("device_facts_worker.py")
    coordinator = f"127.0.0.1:{coordinator_port()}"
    outs = [tmp_path / f"process{rank}.json" for rank in range(2)]
    # The test's own two GPUs, as the run allotted them, one to each process, which allocates on demand
    # beside this process's preallocation.
    visible = [str(device.local_hardware_id) for device in jax.local_devices()[:2]]
    allotted = os.environ.get("CUDA_VISIBLE_DEVICES")
    if allotted:
        visible = [allotted.split(",")[int(ordinal)] for ordinal in visible]
    with ProcessGroup() as pool:
        for rank, out in enumerate(outs):
            pool.running.append(start_process(
                [sys.executable, str(worker), str(rank), coordinator, str(out)], devices=1,
                environment={"JAX_PLATFORMS": "cuda", "CUDA_VISIBLE_DEVICES": visible[rank],
                             "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}))
        reports = [report_of(process, out, timeout=300, pool=pool.running)
                   for process, out in zip(pool.running, outs, strict=True)]
    placed = [(report["processes"], report["id"], report["ordinal"]) for report in reports]
    assert placed == [(2, 0, 0), (2, 1, 0)]
    for report in reports:
        assert report["clock_hz"] == report["driver_clock_hz"]
        assert report["memory_bandwidth"] == report["driver_bandwidth"]
        assert report["multiprocessors"] == report["driver_multiprocessors"]
    assert reports[0]["clock_hz"] == reports[1]["clock_hz"]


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


def test_an_assumed_gpus_target_reads_no_device_of_a_compile_only_placement():
    """Within `generation.assumed`, a call placed on compile-only GPUs (their abstract mesh, which a CPU
    process lowers a GPU's program under) takes the assumed generation's target, reading no device of that
    placement, which this process has none of (row 8990's placed device read outside `assumed` alone)."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus

    mesh = Mesh(np.asarray(compile_only_gpus("sm90", 1)), ("x",))
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        assert generation.gpu_target().generation == "sm90"


def test_a_run_over_gpus_of_two_kinds_is_refused():
    """Each process's kernel choices read its first GPU's facts and must agree with every other's, so a
    run whose processes' first GPUs are of two kinds is refused; first GPUs of one kind pass, whatever
    else a process holds."""
    from dew.nn.kernels.generation import _one_kind

    def gpu(identifier, process, kind):
        return SimpleNamespace(id=identifier, process_index=process, device_kind=kind)

    h100, a100 = "NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB"
    _one_kind([gpu(0, 0, h100), gpu(1, 1, h100)])
    # One process's second GPU of another kind reads no facts.
    _one_kind([gpu(0, 0, h100), gpu(1, 0, a100), gpu(2, 1, h100), gpu(3, 1, a100)])
    with pytest.raises(ValueError):
        _one_kind([gpu(0, 0, h100), gpu(1, 1, a100)])


def _named(choice: str) -> str | None:
    """The kernel a `kernel_choices` block in effect names for `choice`, None where none does."""
    from dew import _cache

    return dict(_cache.KERNEL_CHOICES.value).get(choice)


def test_chosen_kernels_keep_other_choices_and_restore_them_after_an_exception():
    with assumed("sm80"):
        with kernel_choices(attention="xla", ssd="pallas"):
            assert _named("attention") == "xla"
            with pytest.raises(RuntimeError), kernel_choices(attention="flash"):
                assert _named("attention") == "flash"
                assert _named("ssd") == "pallas"
                raise RuntimeError("the comparison ended")
            assert _named("attention") == "xla"
        assert _named("attention") is None


def test_a_function_jitted_before_a_choice_traces_again_within_it():
    from dew.nn.kernels.generation import Choice

    @jax.jit
    def ported(x):
        return x + (chosen_kernel(Choice.NARROW_COPIES, "off") == "on")

    x = jnp.zeros((), jnp.int32)
    with kernel_choices(narrow_copies="off"):
        assert ported(x) == 0
        with kernel_choices(narrow_copies="on"):
            assert ported(x) == 1
        assert ported(x) == 0


def test_a_choice_no_dispatch_reads_is_refused_by_name():
    with pytest.raises(ValueError), kernel_choices(gated_delta="fla"):
        pass


def test_a_route_records_the_targets_decision_where_its_dispatch_reports_it():
    """`route` records a dispatch's decision in every `routes` block open, an inner block's in the
    outer's too, as the target decides it: its generation within `assumed`, the kernel `chosen` prefers
    (else the one it ran), a refusal's stable code and the row that tracks it, and the reporting
    function."""
    def dispatch(kernel, refusal=None):
        return route("ssd", kernel=kernel, refusal=refusal)

    with assumed("sm90"), routes() as outer:
        assert dispatch("pallas").kernel == "pallas"
        head_dim = Refusal("head_dim", "a 320-wide head", "inherent")
        with kernel_choices(ssd="pallas"), routes() as inner:
            dispatch("xla", head_dim)
    test = test_a_route_records_the_targets_decision_where_its_dispatch_reports_it
    site = f"{__name__}:{test.__qualname__}.<locals>.dispatch"
    assert inner == [Route("ssd", "xla", "pallas", head_dim, "sm90", site)]
    assert outer == [Route("ssd", "pallas", "pallas", None, "sm90", site), *inner]


def test_a_route_off_its_preferred_kernel_is_logged_once_at_info_and_one_on_it_not_at_all():
    """A dispatch off the kernel it prefers is its own choice, logged once a process at INFO for each kernel
    and refusal, naming both (`route`); a dispatch that runs its preferred kernel logs nothing, so a run's
    console shows neither."""
    from dew.nn.kernels import generation

    logger, records = logging.getLogger(generation.__name__), []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append((record.levelno, record.args[:3]))

    capture, level = Capture(), logger.level
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)
    try:
        off = Refusal("head_dim", "this test's own 300-wide head", "inherent")
        for _ in range(2):
            route("ssd", kernel="xla", preferred="pallas", refusal=off)
        route("ssd", kernel="pallas", preferred="pallas")
    finally:
        logger.removeHandler(capture)
        logger.setLevel(level)
    assert records == [(logging.INFO, ("ssd", "xla", "pallas"))]


def test_a_function_traced_before_a_routes_block_reports_its_routes_within_it():
    """A jitted function traced and cached before a `routes` block, warm in an inner jit too, reports
    its routes again in each block: every block is a fresh collection JAX keys its traces on."""
    @jax.jit
    def inner(x):
        route("ssd", kernel="xla")
        return x + 1

    @jax.jit
    def outer(x):
        return inner(x) * 2

    x = jnp.zeros(3)
    jax.block_until_ready(outer(x))
    for _ in range(2):
        with routes() as found:
            jax.block_until_ready(outer(x))
        assert [found_route.choice for found_route in found] == ["ssd"]


@pytest.mark.parametrize("scan", ["sum", "max", "min"])
def test_a_blocked_prefix_scan_is_the_running_scan(scan):
    """`prefix_sum`, `prefix_max` and `prefix_min` (forward and from the end) are numpy's running sum,
    maximum and minimum, integer for integer, along either axis, over lengths short of one block, short of
    whole blocks and of whole ones (`SCAN_BLOCKS`)."""
    from dew.batch import SCAN_BLOCKS, prefix_max, prefix_min, prefix_sum

    rng = np.random.default_rng(0)
    for length in (5, SCAN_BLOCKS * 3 + 7, SCAN_BLOCKS * 8):
        for axis in (0, 1):
            values = rng.integers(-50, 50, (3, length) if axis else (length, 3)).astype(np.int32)
            if scan == "sum":
                np.testing.assert_array_equal(prefix_sum(values, axis), np.cumsum(values, axis))
            elif scan == "max":
                np.testing.assert_array_equal(prefix_max(values, axis), np.maximum.accumulate(values, axis))
            else:
                np.testing.assert_array_equal(prefix_min(values, axis), np.minimum.accumulate(values, axis))
                reversed_min = np.flip(np.minimum.accumulate(np.flip(values, axis), axis), axis)
                np.testing.assert_array_equal(prefix_min(values, axis, reverse=True), reversed_min)
    empty = np.zeros((2, 0), np.int32)
    for scanned in (prefix_sum(empty), prefix_max(empty), prefix_min(empty), prefix_min(empty, reverse=True)):
        assert scanned.shape == (2, 0)


def test_a_blocked_prefix_scan_keeps_cumsums_dtype_and_infinities():
    """A blocked running sum sums in `cumsum`'s dtype throughout, so a requested int8 wraps as `cumsum`'s
    does and a bool counts in the default integer; a running maximum or minimum of infinities is
    infinite, as numpy's is."""
    import jax.numpy as jnp

    from dew.batch import prefix_max, prefix_min, prefix_sum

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
    slowdown (ledger 1905); each runs in blocks no mesh splits (`dew.batch.prefix_sum`)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.batch import coordinates, real_places
    from dew.decision.model import key_runs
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


# ------------------------------------------------------------------ a TPU topology, compiled ahead here


def test_a_tpu_build_is_refused_on_as_many_chips_of_its_kind_laid_out_otherwise():
    """A build target of a v5e 2x2 slice's chips (`BuildTarget.of`) admits that slice's own devices and
    refuses four v5e chips laid out otherwise, the second half of a 2x4 slice, naming the chips; a GPU's
    or a CPU's target states none (row 9064: a same-kind, same-count TPU mismatch reached the backend's
    deserialization)."""
    from dew.training.ahead import BuildTarget, compile_only_tpus

    square = compile_only_tpus("v5e:2x2")
    rows = [device for device in compile_only_tpus("v5e:2x4") if device.coords[1] >= 2]
    assert len(rows) == len(square)
    built = BuildTarget.of(square)
    assert not built.differences(BuildTarget.of(square))
    other = BuildTarget.of(rows)
    assert other.chips != built.chips and built.differences(other)
    assert not dataclasses.replace(built, chips=None).differences(other)
    assert BuildTarget.of(jax.devices("cpu")).chips is None


def _topology_trainer(topology: str, checkpoints=None):
    """A tiny Llama's language-model trainer over the TPU `topology`'s compile-only devices
    (`compile_only_tpus`), its state sharded whole over them."""
    import optax

    from dew.nn.backbones import CausalTransformer
    from dew.objectives.lm import LMObjective
    from dew.training import Layout, MeshSpec, Trainer
    from dew.training.ahead import compile_only_tpus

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


def test_a_kernel_report_states_the_share_of_its_launches_tile_grids_their_tails_pad():
    """Each kernel of a step's report states `padded`, the share of its launches' tile grids outside
    their operands (`KernelOp.padded`, row 2772), over its calls: a dense product's rows by its
    `block_m` and columns by its `block_n`, a kernel gradient's its kernel's, an attention's queries by
    its keys each to its blocks; None for a grouped call, whose groups' rows a step routes, and for a
    call no launch traced."""
    import tokamax

    from dew.nn.kernels import grouped_launch, grouped_triton
    from dew.nn.kernels.lowered import KernelCall
    from dew.nn.kernels.templates import assembled, attention_mosaic, attention_mosaic_program, report

    def spec(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    gemm, tile = grouped_triton.Gmm(), grouped_launch.Tile(128, 256, 64, 4, 3)
    dense = tokamax.BoundArguments(gemm, {"tokens": spec(200, 64), "kernel": spec(1, 64, 300),
                                          "trans_rhs": False, "dense": True})
    assert gemm.padded(dense, tile) == 1 - 200 * 300 / (256 * 512)
    grouped = tokamax.BoundArguments(gemm, {**dense.arguments, "dense": False})
    assert gemm.padded(grouped, tile) is None
    # A kernel gradient's grid is its kernel's, the tokens' width by the cotangent's.
    gradient = grouped_triton.Tgmm()
    weights = tokamax.BoundArguments(gradient, {"tokens": spec(200, 64), "cotangent": spec(200, 300),
                                                "dense": True})
    assert gradient.padded(weights, tile) == 1 - 64 * 300 / (128 * 512)
    attention = attention_mosaic.MosaicForward()
    tiles = attention_mosaic_program.Tiles(block_q=64, block_k=128, stages=2, consumers=2, family="wgmma")
    scores = tokamax.BoundArguments(attention, {"query": spec(1, 100, 2, 64), "key": spec(1, 200, 2, 64)})
    assert attention.padded(scores, tiles) == 1 - 100 * 200 / (128 * 256)

    def call(op, arguments, config) -> KernelCall:
        with report.launching(op, arguments, config):
            return KernelCall("mosaic_gpu", f"{type(op).__name__}", b"", "c", None, report.launch_digest())

    # A Triton kernel states no launch of its call; its name carries the launch that traced it.
    with report.launching(gemm, dense, tile):
        named = assembled.launch_name("gmm_triton", report.launch_digest())
    triton = KernelCall("triton", named, b"", "c", None)
    calls = ((call(gemm, dense, tile), 3.0), (call(attention, scores, tiles), 1.0),
             (call(gemm, grouped, tile), 2.0), (KernelCall("triton", "plain", b"", "c", None), 1.0),
             (triton, 1.0))
    padded = {entry["name"]: entry["padded"] for entry in KernelReport((), calls).record()["launches"]}
    assert padded == {"Gmm": None, "MosaicForward": 1 - 100 * 200 / (128 * 256), "plain": None,
                      triton.name: 1 - 200 * 300 / (256 * 512)}
    dense_only = {entry["name"]: entry["padded"]
                  for entry in KernelReport((), calls[:2]).record()["launches"]}
    assert dense_only["Gmm"] == 1 - 200 * 300 / (256 * 512)


@pytest.mark.mesh(devices=2)
def test_a_program_begun_meshless_on_a_mesh_traces_on_that_mesh_alone():
    """Within a shard_map's body over a two-device mesh's manual axis, a program begun under
    `programs.meshless(mesh)` (certification's launch program on its device's one-device mesh, rows 6791,
    6593) traces on `mesh` alone: its abstract mesh `mesh`'s, the body's axis unbound in it; begun under
    `meshless()`, on no mesh."""
    from jax.sharding import PartitionSpec

    from dew.nn.programs import meshless

    outer = Mesh(np.array(jax.devices()[:2]), ("data",))
    inner = Mesh(np.array(jax.devices()[:1]), ("launch",))
    seen = {}

    def body(rows):
        for name, given in (("on its mesh", inner), ("on none", None)):
            with meshless(given):
                seen[name] = jax.sharding.get_abstract_mesh()
                with pytest.raises(NameError):
                    jax.lax.axis_size("data")
        return rows

    jax.jit(jax.shard_map(body, mesh=outer, in_specs=PartitionSpec("data"),
                          out_specs=PartitionSpec("data"))).trace(jnp.zeros(2))
    assert seen["on its mesh"] == inner.abstract_mesh and seen["on none"].empty, seen
