"""A training step lowered for a CUDA GPU on a host without one (`dew.training._lowering`)."""


import json
import math
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from dew.nn.kernels.generation import assumed, device_generation, gpu_mesh, gpu_target, routes, runtime_facts
from dew.nn.kernels.targets import TARGETS, GpuTarget
from dew.telemetry import instrumentation
from dew.training import TrainerAdvanced
from dew.training._lowering import kernel_report


def test_a_compiled_programs_seconds_take_its_kernels_at_their_work_and_each_loop_at_its_trips():
    """A dense projection compiled for a GPU, one kernel's launch: its seconds as its compiled module states
    its work (`repricing.compiled_seconds`) are no less than its product takes at the GPU's peak, nor than
    its weights take to read (`instrumentation.traffic`); and looped four times, in either branch of a
    conditional, its launch counts at each trip of the loop, the costlier branch once a trip (row 21183: the
    uncompiled program's roofline, XLA's analysis of it, counted a loop's body once, whatever its trips)."""
    from kernel_compile import lowered_for

    from dew.nn.dense import Dense
    from dew.training.repricing import compiled_seconds

    layer = Dense(1024, use_bias=False, dtype=jnp.bfloat16, param_dtype=jnp.bfloat16)

    def looped(params, x):
        def either(x, _):
            return jax.lax.cond(x[0, 0] > 0, lambda x: layer.apply(params, x),
                                lambda x: layer.apply(params, 2 * x), x), None

        return jax.lax.scan(either, x, length=4)[0]

    target = gpu_target("sm90")

    def seconds(function, rows: int) -> float:
        x = jax.ShapeDtypeStruct((rows, 1024), jnp.bfloat16)
        params = jax.eval_shape(layer.init, jax.random.key(0), x)
        taken = compiled_seconds(lowered_for(function, (params, x), "sm90").compile(), target)
        assert taken is not None
        return taken

    many, few = 1 << 16, 64
    product = 2 * many * 1024 * 1024 / target.bf16_peak
    assert product <= seconds(layer.apply, many) < 2 * product
    assert 4 * product <= seconds(looped, many) < 8 * product
    assert seconds(layer.apply, few) >= 2 * 1024 * 1024 / target.memory_rate


@pytest.mark.mesh(devices=2)
def test_a_programs_exchanges_are_each_of_its_collectives_once_each_priced_on_its_links():
    """A step over two devices that gathers its sharded weight, sends its rows to each other device and sums
    its result over both: what one call exchanges (`instrumentation.exchanged`) is the weight's gather, read
    as a weight's, and every other collective once, the all-to-all and the all-reduce, each its result's
    bytes and its two devices' group (row 21332: an expert dispatch's all-to-all was priced as none). Each
    is priced on the links its group crosses, a run what a device sends the others as its kind sends it, or
    the result its device writes, the longer (`repricing.priced_exchanges`, one range for the floor and the
    estimate, row 21333); one a plan states no kind or groups of unbounded at most."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.telemetry.instrumentation import Exchange, entry_weights, exchanged
    from dew.training.repricing import crossings, priced_exchanges

    mesh = jax.make_mesh((2,), ("x",), devices=jax.devices()[:2])

    def step(w, x):
        y = x @ jax.lax.all_gather(w, "x", tiled=True)
        return jax.lax.psum(jax.lax.all_to_all(y, "x", 0, 0, tiled=True), "x")

    mapped = jax.jit(jax.shard_map(step, mesh=mesh, in_specs=(P("x"), P("x")), out_specs=P()))
    rows = NamedSharding(mesh, P("x"))
    compiled = mapped.lower(jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=rows),
                            jax.ShapeDtypeStruct((8, 8), jnp.float32, sharding=rows)).compile()
    read = exchanged(compiled, entry_weights(compiled, [True, False]))
    assert read is not None and [each.bytes for each in read.gathers] == [8 * 16 * 4], read
    assert sorted((each.kind, each.bytes, each.groups) for each in read.others) == [
        ("all-reduce", 4 * 16 * 4, ((0, 1),)), ("all-to-all", 4 * 16 * 4, ((0, 1),))], read.others
    # On one link of 256 bytes a second, unbounded memory: the gather sends half its 512 bytes, the
    # all-to-all half its 256 and the all-reduce both halves of its 256.
    exposed, hideable = priced_exchanges(crossings([*read.gathers, *read.others], mesh), mesh,
                                         {"x": 256.0}, math.inf)
    assert exposed[0] + hideable[0] == exposed[1] + hideable[1] == (256 + 128 + 256) / 256
    # A device writing 64 bytes a second takes longer than the link; a plan's exchange of unstated kind
    # and groups none at fewest and unbounded at most.
    planned = Exchange("exchange", 64, (0.0, math.inf), hidden=False, groups=None)
    assert priced_exchanges(crossings([*read.others, planned], mesh), mesh, {"x": 256.0}, 64.0) == (
        (8.0, math.inf), (0.0, 0.0))


@pytest.mark.mesh(devices=2)
def test_an_update_prices_every_programs_exchanges_at_the_calls_a_batch_makes_of_it():
    """A step over two devices whose microbatch gathers a sharded weight and whose commit sums what it took
    over both, a batch calling the one twice and the other once (`repricing.scheduled`): its update as staged
    (`repricing.staged`) holds the commit's all-reduce beside the microbatch's gather, each at its runs a
    microbatch, the commit's half of one (row 21446: what the microbatch's program alone exchanges was
    priced, a commit's sums none)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.training.repricing import staged

    mesh = jax.make_mesh((2,), ("x",), devices=jax.devices()[:2])
    rows = NamedSharding(mesh, P("x"))
    microbatch = jax.jit(jax.shard_map(lambda w, x: x @ jax.lax.all_gather(w, "x", tiled=True), mesh=mesh,
                                       in_specs=(P("x"), P("x")), out_specs=P("x"))).lower(
        jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=rows),
        jax.ShapeDtypeStruct((8, 8), jnp.float32, sharding=rows)).compile()
    commit = jax.jit(jax.shard_map(lambda summed: jax.lax.psum(summed, "x"), mesh=mesh, in_specs=P("x"),
                                   out_specs=P())).lower(
        jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=rows)).compile()
    update = staged([(microbatch, 2.0), (commit, 1.0)], gpu_target("sm90"), mesh)
    assert update is not None
    assert sorted((each.kind, each.runs) for each, _ in update.crossings) == [
        ("all-gather", (1.0, 1.0)), ("all-reduce", (0.5, 0.5))], update.crossings


def test_a_count_whose_read_failed_is_let_go_alone_and_a_traffic_asked_apart_lives_on():
    """A program whose first read of its module fails, as a plugin's can, while its count reads it, and a
    reprice asks its traffic meanwhile, read apart (`instrumentation.traffic`): the count fails and is let
    go, so a later ask counts it again; the traffic, held apart, is read and kept (row 21183: the traffic
    shared the count's entry, which its failure left holding the failed count for every later ask)."""
    import itertools
    import threading

    compiled = jax.jit(lambda x: x @ x).lower(jax.ShapeDtypeStruct((64, 64), jnp.float32)).compile()
    reading, asked = threading.Event(), threading.Event()

    class Unready(type(compiled)):
        """`compiled`, its first read of its placements, once `reading`, held till `asked` and then failed."""

        def __init__(self):  # Not the stage's own: `compiled`'s, every field it holds read as it is.
            for owner in type(compiled).__mro__:
                for name in getattr(owner, "__slots__", ()):
                    if name != "__weakref__" and hasattr(compiled, name):
                        object.__setattr__(self, name, getattr(compiled, name))
            self.__dict__.update(getattr(compiled, "__dict__", {}))
            self.reads = itertools.count()

        @property
        def input_shardings(self):
            if next(self.reads) == 0:
                reading.set()
                asked.wait(60)
                raise RuntimeError("the plugin has not stated its module yet")
            return compiled.input_shardings

    unready = Unready()
    count = instrumentation.counting(unready)
    assert reading.wait(60)
    moved = instrumentation.traffic(unready)
    asked.set()
    assert isinstance(count.exception(timeout=60), RuntimeError)
    assert moved.result(timeout=60) >= 2 * 64 * 64 * 4 and instrumentation.traffic(unready) is moved
    again = instrumentation.counting(unready)
    assert again is not count and again.result(timeout=60) == instrumentation.counting(compiled).result()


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
    stated = [entry for entry in kernel_report(found, lowered).record()["candidates"]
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


@pytest.mark.parametrize("explicit", [False, True], ids=["unnamed", "named on Rime"])
def test_a_compiled_gemm_reports_the_kernel_that_ran_its_rime_candidate(explicit):
    """A plain bf16 product traced for a B300 (sm103), planned on Rime: its lowering's report holds Rime's
    GEMM as a candidate, never a launch, and its compiled report each launch by what ran it, tagged with the
    composite it was planned as: Rime's own where its executable carries Rime's kernel, else the kernel XLA
    ran in Rime's place, which an unnamed product on a B300 is (XLA's GEMM fusion or cuBLAS's: XLA's Rime
    pass leaves it to XLA after partitioning). Its lowering's report named that launch Rime's (row 21016)."""
    from kernel_compile import lowered_for, native_kernels

    from dew._rime import composites
    from dew.nn.kernels import assembled
    from dew.training._lowering import realized

    def product(x, w):
        return composites.gemm(x, w, output_dtype=jnp.bfloat16, explicit=explicit)

    with routes() as found:
        lowered = lowered_for(product, (jax.ShapeDtypeStruct((512, 512), jnp.bfloat16),) * 2, "sm103")
    candidates = kernel_report(found, lowered)
    assert [(entry["kind"], entry["planned"]) for entry in candidates.record()["candidates"]] == [
        ("rime", "rime.gemm")]
    compiled = lowered.compile()
    launches = realized(candidates, compiled).record()["launches"]
    planned = {entry["kind"] for entry in launches if entry["planned"] == "rime.gemm"}
    ran_rime = bool(native_kernels(assembled.binaries(compiled)))
    assert planned and ("rime" in planned) == ran_rime, (launches, ran_rime)
    assert ran_rime == explicit, launches


class _Moduleless(jax.stages.Compiled):
    """A compiled program no module of which a count can read, placed on `platform`: Rime's plan (its
    plugin's, `dew.telemetry.hlo.rime_compiled`), its cost stated; or a compile-only executable holding no
    runtime one (`dew.telemetry.hlo.compiled_modules`)."""

    def __init__(self, platform: str):
        self.placed = (SimpleNamespace(device_set=[SimpleNamespace(platform=platform)]),)

    @property
    def input_shardings(self):
        return self.placed

    @property
    def output_shardings(self):
        return ()

    def cost_analysis(self):
        return {"hardware_flops": 64.0, "bounded_flops": 0.0, "unsized_launches": 0.0}

    def runtime_executable(self):
        return None


@pytest.mark.parametrize("platform", ["rime_cuda", "cpu"], ids=["rime plan", "compile-only"])
def test_a_program_no_module_states_leaves_its_launches_unread_and_its_candidates_standing(platform):
    """A program whose launches no module states, Rime's plan or an executable holding no module, has them
    unread (None), not none launched (row 21189: read as an empty tuple, a run's report said it launched
    nothing in place of its lowering's candidates): a step of it reports none (`LaunchedStep.report`), and
    a lowering's report of it stays its candidates (`realized`)."""
    from dew.training._lowering import LaunchedStep, realized

    program = _Moduleless(platform)
    assert instrumentation.launching(program).result() is None
    assert LaunchedStep((), (("step", instrumentation.launching(program)),)).report() is None
    candidates = kernel_report(())
    assert realized(candidates, program) is candidates and not candidates.launched


def test_a_steps_report_holds_the_launches_of_every_program_its_plan_dispatches():
    """A step's report holds the launches of each program its plan holds by its role (`Planned.inventory`:
    the step, its prepare, its sampled step, its commit), here one matmul of its own shape each (row 21195:
    the step's program alone was read, its companions' launches left out of what the run records); a host
    step's, which plans none, its one program's."""
    from dew.training._lowering import launched_step

    shapes = {"step": (16, 32, 8), "prepare": (24, 16, 40), "commit": (8, 48, 24)}
    programs = {role: jax.jit(jnp.matmul).lower(jax.ShapeDtypeStruct((m, k), jnp.float32),
                                                jax.ShapeDtypeStruct((k, n), jnp.float32)).compile()
                for role, (m, k, n) in shapes.items()}
    planned = SimpleNamespace(candidate=SimpleNamespace(kernels=SimpleNamespace(routes=())),
                              inventory=lambda: tuple(programs.items()))

    def launched(report) -> tuple[int, float]:
        """The calls and FLOPs a report's launches hold."""
        launches = report.record()["launches"]
        return sum(each["calls"] for each in launches), sum(each["flops"] for each in launches)

    assert launched(launched_step(planned, programs["step"]).report()) == (
        len(shapes), sum(2.0 * m * k * n for m, k, n in shapes.values()))
    assert launched(launched_step(None, programs["step"]).report()) == (1, 2.0 * 16 * 32 * 8)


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
                  jax.ShapeDtypeStruct((256, 1, 4), jnp.bfloat16), jax.ShapeDtypeStruct((256,), jnp.bfloat16))


def _selective_step(rows: int):
    """A bf16 Mamba layer over `[2, rows / 2, 64]`, one channel block of 128 wide, its scan Rime's walk
    (`generation.chosen`): its scan runs per shard of rows, B and C every channel's (`manual_map`)."""
    from dew.nn.mixers.mamba import Mamba

    layer = Mamba(emb_features=64, intermediate_size=128, state_size=16, time_step_rank=8, chunk_size=32,
                  dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, rows // 2, 64), jnp.bfloat16)
    variables = jax.eval_shape(lambda: layer.init(jax.random.key(1), jnp.zeros(x.shape, x.dtype)))

    from dew.nn.kernels.generation import chosen

    def loss(variables, x):
        with chosen(selective_scan="rime"):
            return jnp.asarray(layer.apply(variables, x)).astype(jnp.float32).sum()

    return loss, (variables, x)


PER_SHARD_STEPS = {"expert layer": _expert_layer_step, "rms norm": _norm_step, "swiglu": _swiglu_step,
                   "short conv": _short_conv_step, "selective scan": _selective_step}
"""Each op whose kernels run per shard (row 1923; testing.md, Scenarios), its step at a number of rows. Each
lane adds its ops here."""


PER_SHARD_KERNELS = {"selective scan": ("selective_scan",),
                     "packed recurrence": ("recurrence", "depthwise_conv1d"), "expert layer": ("grouped_",)}
"""The name prefixes of an op's own kernels, where its step launches others too (a layer's projections, the
GEMM's; an expert layer's combine of its routes, the routed sum's own selector's, which weighs a device's
tokens: an H100's 384 fill Rime's one block a token in three waves of its 132 multiprocessors, a split's 192
in two at 1.4 times their stream, which XLA's sum takes, `routed._preferred`)."""


def _own_launches(lowered: jax.stages.Lowered, prefixes: tuple[str, ...] = ("",)) -> list:
    """The Pallas launches of `lowered` (`kernel_calls`, each a compile compiles) whose kernel's name starts
    with one of an op's `prefixes` (`PER_SHARD_KERNELS`): its own, a layer's projections' (the GEMM's)
    apart."""
    from dew.nn.kernels.lowered import kernel_calls

    return [call for call in kernel_calls(lowered, unrun=True)
            if call.kind in ("triton", "mosaic_gpu", "rime") and call.name.startswith(prefixes)]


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
def test_an_epilogues_intermediates_never_reach_global_memory(generation):
    """Row 1705: a grouped product's consumers in its epilogue (`gemm.gemm`'s: a SiLU of the scaled fp32
    product plus a residual side, cast to bf16), lowered for the GPU, write only their bf16 result: the one
    launch's result is the consumers' bf16 `[rows, N]` output, no operation the program runs reads or writes
    an fp32 `[rows, N]` value (the product's accumulator or anything the consumers compute from it), and
    compiled for the GPU its temporaries hold less than one such value, so none is ever stored to global
    memory."""
    import kernel_compile
    from jax.sharding import AbstractMesh, AxisType

    from dew.nn.kernels import gemm
    from dew.nn.kernels.hooks import Hook, Side
    from dew.nn.kernels.lowered import kernel_calls

    rows, depth, width = 384, 128, 256

    def consumers(acc, residual):
        return (jax.nn.silu(acc * 2) + residual.astype(jnp.float32)).astype(jnp.bfloat16)

    def fused(x, w, sizes, residual):
        return gemm.gemm(x, w, sizes, out_dtype=jnp.bfloat16,
                         epilogue=Hook(consumers, (Side(residual, ("rows", "columns")),)))

    args = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((2, depth, width), jnp.bfloat16), jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((rows, width), jnp.bfloat16))
    mesh = gpu_mesh(AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,)), generation)
    with assumed(generation), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(fused).trace(*args).lower(lowering_platforms=("cuda",))
    (launch,) = kernel_calls(lowered)
    assert launch.signature[1] == (((rows, width), "bf16"),), launch
    wide = ((rows, width), "f32")
    assert not any(wide in operands + results for _, _, operands, results in _operations(lowered))
    memory = kernel_compile.lowered_for(fused, args, generation).compile().memory_analysis()
    assert memory is not None and memory.temp_size_in_bytes < rows * width * 4, memory


def test_a_norm_then_an_activation_lowers_its_reverse_inside_a_steps_gradient():
    """A norm with SiLU after it, its forward and its reverse lowered for an H100 inside a step's gradient:
    Rime's launches each way, the activation's program in the forward and its slope's in the reverse
    (`rows_dispatch.epilogue_programs`), the reverse traced within the step's own backward pass."""
    loss, args = _norm_step(384, 2048, jax.nn.silu)
    launched = _kernel_launches(loss, args, "sm90", 1, ("row_norm",))[0]
    assert {call.name for call in launched} == {"row_norm_fwd", "row_norm_bwd"}, launched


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
    """Every operation a lowered program runs: its StableHLO entry's walk and each function it calls, once,
    as `dew.nn.kernels.lowered.kernel_calls` reads them, a Rime launch one operation (its composite: never
    the decomposition its kernel replaces)."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import typed

    found: list[Operation] = []
    pending = ["main"]

    def visit(operation: ir.Operation) -> ir.WalkResult:
        attributes = operation.attributes
        target = ""
        if "call_target_name" in attributes:
            target = ir.StringAttr(attributes["call_target_name"]).value
        elif "callee" in attributes:
            target = attributes["callee"].value
            pending.append(target)
        found.append((operation.name, target, typed(operation.operands), typed(operation.results)))
        return ir.WalkResult.ADVANCE

    module = lowered.compiler_ir(dialect="stablehlo")
    assert module is not None
    with module.context:
        functions = {ir.StringAttr(op.attributes["sym_name"]).value: op for op in module.body.operations
                     if op.operation.name == "func.func"}
        walked: set[str] = set()
        while pending:
            if (name := pending.pop(0)) not in walked:
                walked.add(name)
                functions[name].operation.walk(visit, ir.WalkOrder.PRE_ORDER)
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


def _rule_launches(policy) -> int:
    """The recurrence's own launches (Rime's chunked launches) in a bf16 gated delta net's forward and
    gradient (`_gated_delta_net`), lowered for an assumed H100, the loss under the remat rung `policy`."""
    loss, variables, x = _gated_delta_net(policy)
    mesh = gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        lowered = jax.jit(jax.value_and_grad(loss)).trace(variables, x).lower(lowering_platforms=("cuda",))
    return len(_own_launches(lowered, ("recurrence",)))


def test_a_remat_rung_keeping_the_delta_rules_residuals_runs_its_forward_once():
    """A gated delta net under a remat rung that saves its delta rule's names (`DELTA_RULE_RESIDUALS`: its
    output and the rule's memory, named as the port names its own) runs the rule's forward launches once, as
    the layer without remat does, where the rung that saves nothing ('full') replays them in the backward: a
    Qwen3.5-4B training step at 4x6,144 tokens a device under 'full' ran each GDN layer's forward twice,
    63.6 ms of its 1.6 s on an H100 (row 2023)."""
    from dew.nn.residuals import DELTA_RULE_RESIDUALS

    unrematted, saved, full = (_rule_launches(policy) for policy in (None, DELTA_RULE_RESIDUALS, ()))
    assert unrematted == saved < full, (unrematted, saved, full)


def test_a_packed_recurrence_runs_on_each_devices_own_rows():
    """A packed gated delta net on a mesh splitting its rows runs on each device's rows, as its lowered GPU
    program states it: lowered for an H100 over two devices and two rows, its recurrence's Rime launches are
    one device's over one row, operand for operand (`recurrence_chunk.rime_rule`, a per-shard map); no scan
    (a cumsum, a reduce window) runs along the batch's flattened tokens, whose split over a mesh XLA's GPU
    partitioner expands into a loop a token (the packed documents' offsets come from the batch's
    `Coordinates.firsts`, a sort of each row's slots); and its only collectives are its parameters'
    gradients' sums. On the whole batch every device of a 2xH100 FSDP run ran the recurrence on the global
    rows, and each layer's offsets took 97 loops of a token an iteration (row 1897,
    CONTRIBUTING's multi-device lowering). The final executable's loops need a GPU's compile; this proves
    their cause absent from the program it compiles."""
    (sharded, parameters), (local, _) = _packed_step(rows=2, devices=2), _packed_step(rows=1, devices=1)
    operations = _operations(sharded)

    def recurrences(lowered) -> list:
        # The recurrence's own Rime launches, each its operands' and results' shapes and types: its
        # projections' (the GEMM's) run on XLA's mesh, not a map's.
        return [call.signature for call in _own_launches(lowered, PER_SHARD_KERNELS["packed recurrence"])
                if call.kind == "rime"]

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
    lowered H100 program states it: over two devices and 384 tokens, each of the layer's kernels launches as
    it does over one device's 192 tokens alone, operand for operand: the conv once, reading its three-token
    halo beside its slice (`linear.sequence_conv`); the rule's WY form and states' walk twice, its summary's
    run from zero and its slice's own, each walk entering a memory `[B, Hv, Dk, Dv]` fp32 beside its
    operands (the summary's zero, the slice's the memory the summaries chain: their transfers chained in XLA,
    `recurrence_chunk.transferred`); and its output once, the slice's, the summary's read by nothing. The
    rule ran the whole sequence on every device before (row 1437); a kernel falling back to XLA leaves its
    launches out. Its collectives are the halo's and the
    summaries' gathers alone, no activation reduced (`recurrence_chunk.entering_memory`); its projections
    (the GEMM's) run on XLA's mesh, not a map's."""
    from collections import Counter

    def launched(lowered: jax.stages.Lowered) -> dict[str, Counter]:
        # The layer's own launches by kernel, each the arrays it reads (`_own_launches`).
        reads: dict[str, Counter] = {}
        for call in _own_launches(lowered, PER_SHARD_KERNELS["packed recurrence"]):
            reads.setdefault(call.name, Counter())[call.signature[0]] += 1
        return reads

    # The layer's memory, its two value heads' 128 x 128, in fp32.
    memory = ((1, 2, 128, 128), "f32")

    def split(name: str, read: tuple, times: int) -> Counter:
        if name.startswith("depthwise_conv1d"):
            (shape, dtype), *rest = read
            return Counter({(((shape[0], shape[1] + 3, *shape[2:]), dtype), *rest): times})
        if name == "recurrence_chunk_o":
            return Counter({read: times})
        if name == "recurrence_chunk_h":
            read = (*read, memory)
        return Counter({read: 2 * times})

    sharded = _split_delta_forward(384, 2)
    calls, local = launched(sharded), launched(_split_delta_forward(192, 1))
    rule = {"recurrence_chunk_wu", "recurrence_chunk_h", "recurrence_chunk_o"}
    assert calls.keys() == local.keys() and rule < local.keys(), (calls, local)
    for name, reads in local.items():
        assert calls[name] == sum((split(name, read, times) for read, times in reads.items()), Counter()), (
            name, calls[name], reads)
    collectives = {_collective(name) for name, *_ in _operations(sharded) if _collective(name)}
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
    choosing Rime's norm (beside a nested block choosing another op's), the block's choice holds over the
    layer's, so a host targeting no Rime GPU is refused it (`KernelRefused`, its op and kernel the block's)
    rather than run on XLA's in silence; past the block the layer's own runs again; a block naming no op Dew
    dispatches is refused."""
    import dew
    from dew.nn.norms import RMSNorm

    x = jnp.ones((2, 16384), jnp.float32)
    norm = RMSNorm(implementation="xla")
    params = norm.init(jax.random.key(0), x)
    before = norm.apply(params, x)
    with (dew.kernels.use(rms_norm="rime"), dew.kernels.use(attention="xla"),
          pytest.raises(dew.kernels.KernelRefused) as refused):
        norm.apply(params, x)
    assert (refused.value.choice, refused.value.kernel) == ("rms_norm", "rime")
    np.testing.assert_array_equal(norm.apply(params, x), before)
    with pytest.raises(ValueError), dew.kernels.use(rms_nrom="rime"):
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


def test_a_blocked_prefix_scan_keeps_cumsums_dtype_and_infinities():
    """A blocked running sum sums in `cumsum`'s dtype throughout, so a requested int8 wraps as `cumsum`'s
    does and a bool counts in the default integer; a running maximum or minimum of infinities is
    infinite, as numpy's is. Over any length it builds no array past its slots' pairs, a block of them at
    most: cut into 64 blocks whatever its length, a decoding step's one token of each row built a 64 x 64
    triangle a row to count itself."""
    import jax.numpy as jnp

    from dew.layout import prefix_max, prefix_min, prefix_sum
    from dew.nn import programs

    rng = np.random.default_rng(3)
    for length in (1, 5, 63, 64, 65, 130):
        x = rng.integers(-9, 9, size=(4, length), dtype=np.int32)
        for prefix, whole in ((prefix_sum, np.cumsum), (prefix_max, np.maximum.accumulate),
                              (prefix_min, np.minimum.accumulate)):
            np.testing.assert_array_equal(prefix(x), whole(x, axis=1))
            most = max(math.prod(programs.shape_of(out)) for equation in programs.equations(
                jax.make_jaxpr(prefix)(x).jaxpr) for out in equation.outvars)
            assert most <= 4 * length * min(length, 64), (prefix.__name__, length, most)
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


def _assert_shards(actual, expected, name: str):
    """Verify `actual` matches `expected` whole and on every addressable physical shard."""
    np.testing.assert_array_equal(np.asarray(actual), expected, err_msg=name)
    for shard in actual.addressable_shards:
        np.testing.assert_array_equal(np.asarray(shard.data), expected[shard.index], err_msg=name)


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
    rows_spec = [
        (~np.isin(places, [5, 6, 14, 15, 30, 31]), np.repeat([1, 2, 3], [16, 8, 8]), [3, 18, 26]),
        (~((places >= 8) & (places < 16)), np.repeat([1, 2], [20, 12]), [17, 25]),
        (~np.isin(places, [2, 13, 16, 17, 29]), np.repeat([1, 2, 3], [10, 14, 8]), [6, 14, 28]),
        (~np.isin(places, [0, 1, 15, 16, 22, 23]), np.repeat([1, 2, 3, 0], [12, 8, 6, 6]), [9, 19, 24]),
    ]
    valid = np.stack([mask for mask, _, _ in rows_spec])
    segments = np.stack([segs for _, segs, _ in rows_spec]).astype(np.int32)
    roles = np.stack([np.where(np.isin(places, marks), 2, 1) for _, _, marks in rows_spec]).astype(np.int32)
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
            _assert_shards(getattr(built, name), getattr(host, name), name)
        assert built.starts.sharding.spec == split.spec, (laid, built.starts.sharding)
        again = traced(lambda segments, valid: coordinates(segments=segments, valid=valid, max_segments=4)
                       .along_tokens(lambda field: field).firsts, *zip((segments, valid), laid, strict=True))
        _assert_shards(again, host.firsts, "again")
    shared = (places.astype(np.int32), NamedSharding(mesh, PartitionSpec()))
    given = traced(lambda segments, valid, shared: coordinates(segments=segments, valid=valid,
                                                               positions=shared).positions,
                   (segments, split), (valid, split), shared)
    _assert_shards(given, places, "given")

    def blocks(prefix):
        return traced(lambda documents, real, roles: prefix_groups(documents, real, prefix, roles=roles,
                                                                  assistant=2),
                      (segments, split), (valid, split), (roles, split))

    for prefix in (2, "prompt"):
        _assert_shards(blocks(prefix), prefix_groups(
            segments, valid, prefix, roles=roles, assistant=2, xp=np), str(prefix))


@pytest.mark.mesh(devices=4)
def test_a_packed_three_way_explicit_sequence_model_without_positions_matches_whole_rows():
    """A packed batch with `segment_ids` and no precomputed `positions` on a 3-way Explicit sequence mesh
    (length 3072, where `SCAN_BLOCKS = 64` is not divisible by 3): blocked prefix scans (`coordinates`,
    `prefix_groups`, `prefix_min`) and a packed `CausalTransformer` forward match whole rows with zero
    per-token `while` loops in compiled GPU HLO."""
    from flax import linen as nn
    from jax.sharding import AxisType, NamedSharding, PartitionSpec
    from reference_error import assert_fp32_reduction_bound

    from dew.layout import coordinates, prefix_groups, prefix_min
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    length = 3072
    places = np.arange(length)
    segments = np.stack([
        np.repeat([1, 2, 3, 4, 0], [900, 500, 900, 700, 72]),
        np.repeat([1, 2, 3, 0], [1100, 1000, 800, 172]),
    ]).astype(np.int32)
    valid = np.stack([
        ~np.isin(places, [100, 1023, 1024, 2047, 2048, 2999]),
        ~np.isin(places, [0, 512, 1024, 1500, 2048, 2899]),
    ])
    roles = np.stack([
        np.where(np.isin(places, [120, 1050, 1600, 2500]), 2, 1),
        np.where(np.isin(places, [300, 1300, 2200]), 2, 1),
    ]).astype(np.int32)
    rng = np.random.default_rng(7)
    tokens = rng.integers(1, 32, size=(2, length), dtype=np.int32)

    host = coordinates(segments=segments, valid=valid, max_segments=5, xp=np)
    host_prompt = prefix_groups(segments, valid, "prompt", roles=roles, assistant=2, xp=np)
    host_fixed = prefix_groups(segments, valid, 17, xp=np)
    host_rmin = prefix_min(segments, axis=1, reverse=True, xp=np)

    mesh = MeshSpec(sequence=3, explicit=("sequence",)).build(jax.devices()[:3])
    split = NamedSharding(mesh, PartitionSpec(None, "sequence"))
    with jax.set_mesh(mesh):
        s_seg, s_val, s_rol = (jax.device_put(a, split) for a in (segments, valid, roles))
        built = jax.jit(lambda s, v: coordinates(segments=s, valid=v, max_segments=5))(s_seg, s_val)
        got_prompt = jax.jit(lambda s, v, r: prefix_groups(s, v, "prompt", roles=r, assistant=2))(
            s_seg, s_val, s_rol)
        got_fixed = jax.jit(lambda s, v: prefix_groups(s, v, 17))(s_seg, s_val)
        got_rmin = jax.jit(lambda s: prefix_min(s, axis=1, reverse=True))(s_seg)
    for name in ("positions", "starts", "firsts"):
        _assert_shards(getattr(built, name), getattr(host, name), name)
    assert built.positions.sharding.spec == split.spec, built.positions.sharding
    _assert_shards(got_prompt, host_prompt, "prompt")
    _assert_shards(got_fixed, host_fixed, "fixed")
    _assert_shards(got_rmin, host_rmin, "rmin")

    # Zero per-token while loops in compiled 3-way Explicit GPU HLO.
    gpu_mesh = Mesh(np.array(compile_only_gpus("sm90", 3)), ("sequence",), axis_types=(AxisType.Explicit,))
    gpu_split = NamedSharding(gpu_mesh, PartitionSpec(None, "sequence"))
    gpu_args = (jax.ShapeDtypeStruct((2, length), jnp.int32, sharding=gpu_split),
                jax.ShapeDtypeStruct((2, length), jnp.bool_, sharding=gpu_split),
                jax.ShapeDtypeStruct((2, length), jnp.int32, sharding=gpu_split))
    with jax.set_mesh(gpu_mesh):
        compiled = jax.jit(
            lambda s, v, r: (coordinates(segments=s, valid=v, max_segments=5).positions,
                             prefix_groups(s, v, "prompt", roles=r, assistant=2))
        ).lower(*gpu_args).compile()
    loops = [name for name, inst in hlo_instructions(compiled).items() if inst.op == "while"]
    assert not loops, loops

    # Packed CausalTransformer with segment_ids, distinct prefix boundaries, and no precomputed positions.
    model = CausalTransformer(vocab_size=32, num_layers=1, num_heads=2, emb_features=16, mlp_features=32,
                              max_seq_len=length, dtype=jnp.float32)
    variables = model.init(jax.random.key(0), tokens[:, :12], train=False)

    def forward(params, toks, segs, mask, blocks, pos=None):
        return model.apply(params, toks, train=False, positions=pos, segment_ids=segs,
                           attention_mask=mask, block_groups=blocks)

    whole = np.asarray(jax.jit(forward)(variables, tokens, segments, valid, host_prompt))
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        replicated = NamedSharding(mesh, PartitionSpec())
        s_vars = jax.device_put(variables, replicated)
        s_tok = jax.device_put(tokens, split)
        s_blk = jax.device_put(host_prompt, split)
        s_pos = jax.device_put(host.positions, split)
        sharded = jax.jit(forward)(s_vars, s_tok, s_seg, s_val, s_blk)
        sharded_given = jax.jit(forward)(s_vars, s_tok, s_seg, s_val, s_blk, s_pos)
    assert sharded.sharding.spec == PartitionSpec(None, "sequence", None), sharded.sharding
    _assert_shards(sharded, np.asarray(sharded_given), "logits vs given positions")
    for shard in sharded.addressable_shards:
        ref = whole[shard.index]
        assert_fp32_reduction_bound(shard.data, ref, np.maximum(np.abs(ref), 1.0), terms=length)


@pytest.mark.mesh(devices=8)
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
    kernel = rng.normal(size=(8, 1, 4)).astype(np.float32)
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


@pytest.mark.mesh(devices=8)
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
    kernel = jnp.asarray(rng.normal(size=(8, 1, 4)).astype(np.float32))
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
    taps = kernel.shape[-1]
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
        _assert_shards(one, np.asarray(other), name)
    assert taken[0].sharding.spec == PartitionSpec("data", "sequence", None), taken[0].sharding


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("split", ["every operand", "its layout beside whole tokens",
                                   "its fork table alone"])
def test_forked_engram_hashes_over_an_explicit_sequence_split_match_whole_rows(split):
    """Public `EngramHashes` over forked `Coordinates` (`Forks`) with distinct documents, holes, and parent
    trees across both data shards of a 2x2 Explicit `(data, sequence)` mesh: its hashes match whole rows on
    every physical shard and keep the tokens' Explicit placement."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.layout import Coordinates, Forks
    from dew.nn.engram import Engram, EngramHashes

    rng = np.random.default_rng(11)
    tokens = rng.integers(1, 64, size=(4, 32), dtype=np.int32)
    places = np.arange(32)
    segments = np.stack([
        np.repeat([1, 2, 3], [12, 10, 10]),
        np.repeat([1, 2, 3, 0], [10, 8, 10, 4]),
        np.repeat([1, 2, 3], [14, 9, 9]),
        np.repeat([1, 2, 3, 0], [8, 12, 8, 4]),
    ]).astype(np.int32)
    valid = np.stack([
        ~np.isin(places, [3, 15, 16, 29]),
        ~np.isin(places, [1, 14, 17, 25]),
        ~np.isin(places, [6, 15, 20, 31]),
        ~np.isin(places, [0, 12, 16, 26]),
    ])
    parents = np.asarray([[0, 1, 1, 2], [0, 1, 2, 0], [0, 0, 1, 3], [0, 1, 0, 2]], np.int32)
    depth, held = Forks.depth_of(parents), Forks.held_of(parents)
    spec = Engram(layer_ids=(0,), num_embeddings=(), max_ngram_size=3, vocab_size=64, n_heads=2,
                  head_dim=8, compressed_vocab_size=32, stop_token_id=7)
    module = EngramHashes(spec, vocab_size=64)
    variables = module.init(jax.random.key(0), tokens, None, decode=False)

    def hashed(params, toks, segs, mask, pars):
        laid = Coordinates(segments=segs, valid=mask, forks=Forks(pars, depth=depth, held=held),
                           max_segments=4)
        return module.apply(params, toks, laid, decode=False)

    whole = jax.jit(hashed)(variables, tokens, segments, valid, parents)
    mesh = jax.make_mesh((2, 2), ("data", "sequence"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    rows = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    apart = NamedSharding(mesh, PartitionSpec())
    table = NamedSharding(mesh, PartitionSpec("data", "sequence"))
    placed = {
        "every operand": (rows, rows, apart),
        "its layout beside whole tokens": (apart, rows, apart),
        "its fork table alone": (apart, apart, table),
    }[split]
    with jax.set_mesh(mesh):
        given = jax.device_put(tokens, placed[0])
        taken = jax.jit(hashed)(jax.device_put(variables, apart), given,
                                jax.device_put(segments, placed[1]),
                                jax.device_put(valid, placed[1]), jax.device_put(parents, placed[2]))
    _assert_shards(taken, np.asarray(whole), split)
    assert taken.sharding.is_equivalent_to(given.sharding, 4), (taken.sharding, given.sharding)


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(
    ("parts", "rows", "split_ids", "feature_split"),
    [(1, 32, False, False), (2, 32, False, False), (2, 32, True, False), (1, 31, True, True)],
    ids=["replicated ids, parts=1", "replicated ids, parts=2", "split ids, parts=2",
         "disjoint sequence ids and fsdp feature bank"],
)
def test_ple_layer_with_explicit_vocab_sharded_table_matches_whole_rows(parts, rows, split_ids,
                                                                        feature_split):
    """Public `PLELayer` (`ShardedTable` -> `Embedded` through `blocks.table_rows`) forward and gradients
    under Explicit `fsdp` vocab/feature splits with replicated or Explicit `sequence`-split IDs: matches
    whole-row output and gradients, preserves disjoint ID and payload Explicit placements in `rows_taken`,
    and keeps `_taken_apart` bounded row `psum` for large Explicit FSDP-vocab tables with replicated IDs."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec
    from reference_error import assert_fp32_reduction_bound

    from dew.mesh import DEFAULT_RULES
    from dew.nn.engram import PLELayer
    from dew.nn.sharding import rows_taken
    from dew.training import MeshSpec

    rng = np.random.default_rng(17835 + parts + rows)
    streams = rng.normal(size=(2, 16, 2, 16)).astype(np.float32)
    hash_ids = rng.integers(0, rows, size=(2, 16, 2), dtype=np.int32)
    layer = PLELayer(rows=rows, head_dim=8, hc_mult=2, emb_features=16, norm_eps=1e-6,
                     kernel_size=3, dilation=1, parts=parts, dtype=jnp.float32)
    variables = nn.unbox(layer.init(jax.random.key(0), streams, hash_ids))

    def run(params, x, ids):
        out = layer.apply(params, x, ids)
        return jnp.sum(out * out), out

    (_, whole_out), whole_grads = jax.jit(jax.value_and_grad(run, has_aux=True))(variables, streams, hash_ids)
    mesh = (MeshSpec(fsdp=2, sequence=2, explicit=("fsdp", "sequence")).build(jax.devices()[:4])
            if split_ids else MeshSpec(fsdp=2, explicit=("fsdp",)).build(jax.devices()[:2]))
    embed_spec = (PartitionSpec(None, None, "fsdp") if feature_split
                  else PartitionSpec("fsdp", None, None) if parts > 1
                  else PartitionSpec(None, "fsdp", None))
    replicated = NamedSharding(mesh, PartitionSpec())
    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        placed_vars = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jax.device_put(
                leaf, NamedSharding(mesh, embed_spec) if path[-1].key == "embedding" else replicated),
            variables,
        )
        embed_param = placed_vars["params"]["shards"]["embed"]["embedding"]
        assert "fsdp" in embed_param.sharding.spec, embed_param.sharding
        id_spec = PartitionSpec(None, "sequence", None) if split_ids else PartitionSpec()
        stream_spec = PartitionSpec(None, "sequence", None, None) if split_ids else PartitionSpec()
        s_x = jax.device_put(streams, NamedSharding(mesh, stream_spec))
        s_ids = jax.device_put(hash_ids, NamedSharding(mesh, id_spec))
        if feature_split:
            flat_bank = embed_param.reshape(rows, 8)
            gathered = jax.jit(rows_taken)(flat_bank, s_ids)
            assert gathered.sharding.spec == PartitionSpec(None, "sequence", None, "fsdp"), gathered.sharding
        (_, got_out), got_grads = jax.jit(jax.value_and_grad(run, has_aux=True))(placed_vars, s_x, s_ids)

    got_embed_grad = got_grads["params"]["shards"]["embed"]["embedding"]
    assert got_embed_grad.sharding.spec == embed_param.sharding.spec, (
        got_embed_grad.sharding, embed_param.sharding)
    ref_out = np.asarray(whole_out)
    for shard in got_out.addressable_shards:
        ref = ref_out[shard.index]
        assert_fp32_reduction_bound(shard.data, ref, np.maximum(np.abs(ref), 1.0), terms=64)
    for (_, got), (_, ref) in zip(
        jax.tree_util.tree_flatten_with_path(got_grads["params"])[0],
        jax.tree_util.tree_flatten_with_path(whole_grads["params"])[0], strict=True,
    ):
        ref_arr = np.asarray(ref)
        assert_fp32_reduction_bound(got, ref_arr, np.maximum(np.abs(ref_arr), 1.0), terms=128)

    if parts == 1 and not split_ids:
        _check_explicit_vocab_taken_apart(rng)
        _check_hybrid_and_sm103_table_lookups(rng)


def _check_explicit_vocab_taken_apart(rng) -> None:
    """Large Explicit FSDP-vocab `blocks.table_rows` keeps bounded `_taken_apart` `shard_map` traffic for
    both replicated IDs and disjoint Explicit `sequence`-sharded IDs (forward and backward)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec
    from reference_error import assert_fp32_reduction_bound

    from dew.mesh import DEFAULT_RULES
    from dew.nn import blocks, programs
    from dew.training import MeshSpec

    def big_loss(tbl, ids, w):
        y = blocks.table_rows(tbl, ids, jnp.float32)
        return jnp.sum(y * w), y

    for mesh_spec, dev_count, id_spec, out_spec in (
        (MeshSpec(fsdp=4, explicit=("fsdp",)), 4, PartitionSpec(), PartitionSpec(None, None, None)),
        (MeshSpec(fsdp=4, sequence=2, explicit=("fsdp", "sequence")), 8,
         PartitionSpec(None, "sequence"), PartitionSpec(None, "sequence", None)),
    ):
        mesh = mesh_spec.build(jax.devices()[:dev_count])
        big_table = rng.normal(size=(64, 8)).astype(np.float32)
        big_ids = rng.integers(0, 64, size=(4, 12), dtype=np.int32)
        big_w = rng.normal(size=(4, 12, 8)).astype(np.float32)
        (_, ref_y), ref_g = jax.jit(jax.value_and_grad(big_loss, has_aux=True))(big_table, big_ids, big_w)
        with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            sh_table = jax.device_put(big_table, NamedSharding(mesh, PartitionSpec("fsdp", None)))
            sh_ids = jax.device_put(big_ids, NamedSharding(mesh, id_spec))
            sh_w = jax.device_put(big_w, NamedSharding(mesh, out_spec))
            traced = jax.make_jaxpr(lambda t, i: blocks.table_rows(t, i, jnp.float32))(sh_table, sh_ids)
            assert any(eq.primitive.name == "shard_map" for eq in programs.equations(traced.jaxpr)), (
                id_spec, traced.jaxpr)
            (_, got_y), got_g = jax.jit(jax.value_and_grad(big_loss, has_aux=True))(sh_table, sh_ids, sh_w)
        assert got_y.sharding.spec == out_spec, (id_spec, got_y.sharding)
        assert got_g.sharding.spec == PartitionSpec("fsdp", None), (id_spec, got_g.sharding)
        assert_fp32_reduction_bound(got_y, np.asarray(ref_y), np.maximum(np.abs(ref_y), 1.0), terms=8)
        assert_fp32_reduction_bound(got_g, np.asarray(ref_g), np.maximum(np.abs(ref_g), 1.0), terms=64)

    # Meshless `table_rows` (outside `jax.set_mesh`) with replicated IDs and an Explicit vocab-sharded
    # table resolves the operand mesh for both small (gather) and large (bounded `_taken_apart`) lookups
    # so forward, pullback, and collective pricing agree (row 17931).
    fsdp4 = MeshSpec(fsdp=4, explicit=("fsdp",)).build(jax.devices()[:4])
    sh_tbl = jax.device_put(rng.normal(size=(64, 8)).astype(np.float32),
                            NamedSharding(fsdp4, PartitionSpec("fsdp", None)))
    for ids_shape, expect_shard_map in (((2, 2), False), ((4, 12), True)):
        raw_ids = rng.integers(0, 64, size=ids_shape, dtype=np.int32)
        raw_w = rng.normal(size=(*ids_shape, 8)).astype(np.float32)
        (_, ref_y), ref_g = jax.jit(jax.value_and_grad(big_loss, has_aux=True))(
            np.asarray(sh_tbl), raw_ids, raw_w)
        rep_ids = jax.device_put(raw_ids, NamedSharding(fsdp4, PartitionSpec()))
        rep_w = jax.device_put(raw_w, NamedSharding(fsdp4, PartitionSpec()))
        traced = jax.make_jaxpr(lambda t, i: blocks.table_rows(t, i, jnp.float32))(sh_tbl, rep_ids)
        has_map = any(eq.primitive.name == "shard_map" for eq in programs.equations(traced.jaxpr))
        assert has_map is expect_shard_map, (ids_shape, has_map, traced.jaxpr)
        (_, got_y), got_g = jax.jit(jax.value_and_grad(big_loss, has_aux=True))(sh_tbl, rep_ids, rep_w)
        assert got_y.sharding.spec == PartitionSpec(None, None, None), got_y.sharding
        assert got_g.sharding.spec == PartitionSpec("fsdp", None), got_g.sharding
        assert_fp32_reduction_bound(got_y, np.asarray(ref_y), np.maximum(np.abs(ref_y), 1.0), terms=8)
        assert_fp32_reduction_bound(got_g, np.asarray(ref_g), np.maximum(np.abs(ref_g), 1.0), terms=64)
        # Closed-over concrete Explicit table captured inside meshless jit/eval_shape (must use abstract
        # mesh context while staging, never `jax.set_mesh`, row 17931).
        from jax.core import ShapedArray

        closed_traced = jax.make_jaxpr(lambda i: blocks.table_rows(sh_tbl, i, jnp.float32))(rep_ids)
        out_aval = closed_traced.out_avals[0]
        assert isinstance(out_aval, ShapedArray)
        assert out_aval.sharding.spec == PartitionSpec(None, None, None), out_aval
        assert (any(eq.primitive.name == "shard_map" for eq in programs.equations(closed_traced.jaxpr))
                is expect_shard_map)
        closed_shape = jax.eval_shape(lambda i: blocks.table_rows(sh_tbl, i, jnp.float32), rep_ids)
        assert closed_shape.shape == (*ids_shape, 8) and closed_shape.dtype == jnp.float32
        closed_y = jax.jit(lambda i: blocks.table_rows(sh_tbl, i, jnp.float32))(rep_ids)
        assert closed_y.sharding.spec == PartitionSpec(None, None, None), closed_y.sharding
        assert_fp32_reduction_bound(closed_y, np.asarray(ref_y), np.maximum(np.abs(ref_y), 1.0), terms=8)
        # Eager transform (`jax.vmap`) over a closed-over concrete Explicit table: `trace_state_clean()` is
        # False even though `staged()` is False, so `typed_mesh` must use abstract context, never `set_mesh`.
        vmapped_y = jax.vmap(lambda i: blocks.table_rows(sh_tbl, i, jnp.float32))(rep_ids)
        assert_fp32_reduction_bound(vmapped_y, np.asarray(ref_y), np.maximum(np.abs(ref_y), 1.0), terms=8)


def _check_hybrid_and_sm103_table_lookups(rng) -> None:
    """Verify hybrid Explicit+Auto remaining-capacity placement (where each axis divides global size alone
    but their product does not) and compiled Blackwell `sm103` HLO for bounded forward/backward `table_rows`
    and full `PLELayer` feature-to-head remap without full-table or full-feature all-gathers."""
    import math

    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for
    from reference_error import assert_fp32_reduction_bound

    from dew.mesh import DEFAULT_RULES
    from dew.nn import blocks
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    def lookup_loss(tbl, ids, w, dtype=jnp.bfloat16):
        y = blocks.table_rows(tbl, ids, dtype)
        return jnp.sum(y.astype(jnp.float32) * w.astype(jnp.float32)), y

    # Hybrid 8-device mesh (Auto fsdp=4, Explicit tensor=2): 44 divides 4 and 2 individually, not 8.
    hyb_mesh = MeshSpec(fsdp=4, tensor=2, explicit=("tensor",)).build(jax.devices()[:8])
    h_tbl = rng.normal(size=(64, 8)).astype(np.float32)
    h_ids = rng.integers(0, 64, size=(44,), dtype=np.int32)
    h_w = rng.normal(size=(44, 8)).astype(np.float32)
    (_, hyb_ref_y), hyb_ref_g = jax.jit(
        jax.value_and_grad(lambda t, i, w: lookup_loss(t, i, w, jnp.float32), has_aux=True)
    )(h_tbl, h_ids, h_w)
    with jax.set_mesh(hyb_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        sh_t = jax.device_put(h_tbl, NamedSharding(hyb_mesh, PartitionSpec("fsdp", None)))
        sh_i = jax.device_put(h_ids, NamedSharding(hyb_mesh, PartitionSpec("tensor")))
        sh_w = jax.device_put(h_w, NamedSharding(hyb_mesh, PartitionSpec("tensor", None)))
        assert blocks._rows_placed(sh_i, ()) == PartitionSpec("tensor")
        # Table rows 44 typed P("tensor", None) must not append Auto fsdp=4 (44 % 8 != 0).
        odd_tbl = jax.device_put(h_tbl[:44], NamedSharding(hyb_mesh, PartitionSpec("tensor", None)))
        assert blocks._table_axes(odd_tbl)[0] == ("tensor",)
        (_, hyb_y), hyb_g = jax.jit(
            jax.value_and_grad(lambda t, i, w: lookup_loss(t, i, w, jnp.float32), has_aux=True)
        )(sh_t, sh_i, sh_w)
    assert hyb_y.sharding.spec == PartitionSpec("tensor", None), hyb_y.sharding
    assert_fp32_reduction_bound(hyb_y, np.asarray(hyb_ref_y), np.maximum(np.abs(hyb_ref_y), 1.0), terms=8)
    assert_fp32_reduction_bound(hyb_g, np.asarray(hyb_ref_g), np.maximum(np.abs(hyb_ref_g), 1.0), terms=64)

    # 16x sm103 hybrid mesh (Auto data=2, Auto fsdp=4, Explicit tensor=2): 24578 divides data=2 and tensor=2
    # individually but not 4, with 32K table on fsdp=4 meeting the bounded lookup rule.
    from jax.sharding import AxisType

    hyb16 = jax.sharding.Mesh(
        np.asarray(compile_only_gpus("sm103", 16)).reshape(2, 4, 2), ("data", "fsdp", "tensor"),
        axis_types=(AxisType.Auto, AxisType.Auto, AxisType.Explicit),
    )
    with compiling_for("sm103", hyb16), jax.set_mesh(hyb16), nn.logical_axis_rules(DEFAULT_RULES):
        h16_t = jax.ShapeDtypeStruct((32768, 256), jnp.bfloat16,
                                     sharding=NamedSharding(hyb16, PartitionSpec("fsdp", None)))
        h16_i = jax.ShapeDtypeStruct((24578,), jnp.int32,
                                     sharding=NamedSharding(hyb16, PartitionSpec("tensor")))
        h16_w = jax.ShapeDtypeStruct((24578, 256), jnp.bfloat16,
                                     sharding=NamedSharding(hyb16, PartitionSpec("tensor", None)))
        h16_exec = jax.jit(jax.value_and_grad(lookup_loss, has_aux=True)).trace(
            h16_t, h16_i, h16_w).lower().compile()
    h16_ags = [shape for inst in hlo_instructions(h16_exec).values()
               if inst.op in ("all-gather", "all-gather-start") for shape in inst.shapes]
    assert all(math.prod(shape) < 32768 * 256 for shape in h16_ags), h16_ags

    # Production 8x sm103 Explicit (fsdp=4, sequence=2) bounded lookup forward + backward HLO:
    # zero full-table all-gather; backward gradient reduction stays on the bounded (8192, 256) shard.
    b8 = MeshSpec(fsdp=4, sequence=2, explicit=("fsdp", "sequence")).build(compile_only_gpus("sm103", 8))
    with compiling_for("sm103", b8), jax.set_mesh(b8), nn.logical_axis_rules(DEFAULT_RULES):
        b8_t = jax.ShapeDtypeStruct((32768, 256), jnp.bfloat16,
                                    sharding=NamedSharding(b8, PartitionSpec("fsdp", None)))
        b8_i = jax.ShapeDtypeStruct((2, 8192), jnp.int32,
                                    sharding=NamedSharding(b8, PartitionSpec(None, "sequence")))
        b8_w = jax.ShapeDtypeStruct((2, 8192, 256), jnp.bfloat16,
                                    sharding=NamedSharding(b8, PartitionSpec(None, "sequence", None)))
        b8_exec = jax.jit(jax.value_and_grad(lookup_loss, has_aux=True)).trace(
            b8_t, b8_i, b8_w).lower().compile()
    b8_insts = list(hlo_instructions(b8_exec).values())
    b8_ags = [shape for inst in b8_insts if inst.op in ("all-gather", "all-gather-start")
              for shape in inst.shapes]
    b8_reds = [shape for inst in b8_insts
               if inst.op in ("all-reduce", "all-reduce-start", "reduce-scatter", "reduce-scatter-start")
               for shape in inst.shapes]
    assert all(math.prod(shape) < 32768 * 256 for shape in b8_ags), b8_ags
    assert (8192, 256) in b8_reds and (32768, 256) not in b8_reds, b8_reds
    _check_sm103_ple_remap()


def _check_sm103_ple_remap() -> None:
    """Production 4x sm103 Explicit (fsdp=2, sequence=2) full `PLELayer` forward + backward HLO:
    feature-to-head remap keeps flattened lookup sharded `(2, 128, 128)` with zero full-feature all-gather."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.engram import PLELayer
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import MeshSpec

    b4 = MeshSpec(fsdp=2, sequence=2, explicit=("fsdp", "sequence")).build(compile_only_gpus("sm103", 4))
    ple_prod = PLELayer(rows=1024, head_dim=128, hc_mult=2, emb_features=256, norm_eps=1e-6,
                        kernel_size=3, dilation=1, parts=1, dtype=jnp.bfloat16)
    s_spec = jax.ShapeDtypeStruct((2, 256, 2, 256), jnp.bfloat16)
    i_spec = jax.ShapeDtypeStruct((2, 256, 2), jnp.int32)
    prod_vars = nn.unbox(jax.eval_shape(ple_prod.init, jax.random.key(0), s_spec, i_spec))

    def ple_spec(path, leaf):
        name = path[-1].key
        parent = path[-2].key if len(path) >= 2 else ""
        if name == "embedding":
            spec = PartitionSpec(None, None, "fsdp")
        elif name == "kernel" and parent in ("key_proj", "value_proj"):
            spec = PartitionSpec("fsdp", None)
        else:
            spec = PartitionSpec()
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(b4, spec))

    with compiling_for("sm103", b4), jax.set_mesh(b4), nn.logical_axis_rules(DEFAULT_RULES):
        p4_vars = jax.tree_util.tree_map_with_path(ple_spec, prod_vars)
        p4_x = jax.ShapeDtypeStruct(s_spec.shape, s_spec.dtype,
                                    sharding=NamedSharding(b4, PartitionSpec(None, "sequence", None, None)))
        p4_i = jax.ShapeDtypeStruct(i_spec.shape, i_spec.dtype,
                                    sharding=NamedSharding(b4, PartitionSpec(None, "sequence", None)))
        def ple_loss(p, x, ids):
            out = ple_prod.apply(p, x, ids)
            assert isinstance(out, jax.Array)
            return jnp.sum(out.astype(jnp.float32))

        p4_exec = jax.jit(jax.value_and_grad(ple_loss)).trace(p4_vars, p4_x, p4_i).lower().compile()
    p4_insts = list(hlo_instructions(p4_exec).values())
    assert any(inst.op in ("all-to-all", "all-to-all-start") for inst in p4_insts), [
        inst.op for inst in p4_insts if "all-" in inst.op or "reduce-" in inst.op]
    p4_ags = [shape for inst in p4_insts if inst.op in ("all-gather", "all-gather-start")
              for shape in inst.shapes]
    assert all(shape not in ((2, 128, 256), (2, 128, 2, 128)) for shape in p4_ags), p4_ags
    # Unpacked `key_proj` (512) + `value_proj` (256) concatenate into one 768-wide GEMM and one `fsdp`
    # `all-reduce` over `(2, 128, 768)` instead of two separate collectives over `(2, 128, 512)` and
    # `(2, 128, 256)`.
    ar_shapes = [tuple(shape) for inst in p4_insts if inst.op in ("all-reduce", "all-reduce-start")
                 for shape in inst.shapes]
    assert (2, 128, 768) in ar_shapes, ar_shapes
    assert (2, 128, 512) not in ar_shapes and (2, 128, 256) not in ar_shapes, ar_shapes


def test_ple_layer_concatenates_kv_with_parity_and_preserves_lora():
    """`PLELayer` concatenates unpacked `(key_proj, value_proj)` matching packed `kv_proj` outputs and
    gradients, and keeps a nonzero `LoRA` adapter on `value_proj` active (matching `Adapter.merge`)."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.nn.engram import PLELayer

    rng = np.random.default_rng(20922)
    ids_s = jnp.asarray(rng.integers(0, 32, size=(2, 6, 2), dtype=np.int32))
    ple = PLELayer(rows=32, head_dim=8, hc_mult=2, emb_features=16, norm_eps=1e-6,
                   kernel_size=3, dilation=1, parts=1, dtype=jnp.bfloat16)
    s_p = jnp.asarray(rng.normal(size=(2, 6, 2, 16)).astype(np.float32), jnp.bfloat16)
    v_p = nn.unbox(ple.init(jax.random.key(2), s_p, ids_s))
    packed_params = dict(v_p["params"])
    k_ker = packed_params.pop("key_proj")["kernel"]
    v_ker = packed_params.pop("value_proj")["kernel"]
    packed_params["kv_proj"] = {"kernel": jnp.concatenate([k_ker, v_ker], axis=-1)}
    v_packed = {**v_p, "params": packed_params}

    def ple_loss(module, p, x):
        out = module.apply(p, x, ids_s)
        assert isinstance(out, jax.Array)
        return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

    (got_u, _), g_u = jax.value_and_grad(
        lambda p, x: ple_loss(ple, p, x), argnums=(0, 1), has_aux=True)(v_p, s_p)
    (got_p, _), g_p = jax.value_and_grad(
        lambda p, x: ple_loss(ple, p, x), argnums=(0, 1), has_aux=True)(v_packed, s_p)
    assert_rows_near(np.asarray([[got_u]], np.float64), np.asarray([[got_p]], np.float64),
                     "PLELayer concat vs packed loss", scaled=1e-5)
    assert_rows_near(np.asarray(g_u[1], np.float64).reshape(-1, 16),
                     np.asarray(g_p[1], np.float64).reshape(-1, 16),
                     "PLELayer concat vs packed dx", scaled=1e-4)

    # Join-eligible BF16 `PLELayer` with `LoRA` on `value_proj`: `lora_B=0` matches unadapted output/dx,
    # nonzero `lora_B` changes output and gets nonzero `lora_B` gradients (proving the join stays off).
    adapted_bf16 = LoRA(rank=2, modules=("value_proj",)).apply(ple, v_p, key=jax.random.key(3))
    (_, out_bf16_base), _ = jax.value_and_grad(
        lambda p, x: ple_loss(ple, p, x), argnums=1, has_aux=True)(v_p, s_p)
    (_, out_bf16_zero), (g_bf16_zero, dx_bf16_zero) = jax.value_and_grad(
        lambda p, x: ple_loss(adapted_bf16.model, p, x), argnums=(0, 1), has_aux=True)(
            adapted_bf16.variables, s_p)
    assert_rows_near(np.asarray(out_bf16_zero, np.float64).reshape(-1, 16),
                     np.asarray(out_bf16_base, np.float64).reshape(-1, 16),
                     "PLELayer BF16 LoRA zero vs unadapted", scaled=1e-5)
    assert_rows_near(np.asarray(dx_bf16_zero, np.float64).reshape(-1, 16),
                     np.asarray(g_u[1], np.float64).reshape(-1, 16),
                     "PLELayer BF16 LoRA zero dx vs unadapted", scaled=1e-4)
    assert np.any(np.asarray(g_bf16_zero["params"]["value_proj"]["lora_B"]) != 0)
    bf16_params = {k: dict(v) for k, v in adapted_bf16.variables["params"].items()}
    bf16_b = bf16_params["value_proj"]["lora_B"]
    bf16_params["value_proj"]["lora_B"] = jnp.asarray(
        rng.normal(size=bf16_b.shape).astype(np.float32), bf16_b.dtype)
    adapted_bf16_nz = {**adapted_bf16.variables, "params": bf16_params}
    (_, out_bf16_nz), (g_bf16_nz, _) = jax.value_and_grad(
        lambda p, x: ple_loss(adapted_bf16.model, p, x), argnums=(0, 1), has_aux=True)(
            adapted_bf16_nz, s_p)
    assert not np.array_equal(np.asarray(out_bf16_nz), np.asarray(out_bf16_zero))
    assert np.any(np.asarray(g_bf16_nz["params"]["value_proj"]["lora_B"]) != 0)

    # Exact FP32 `LoRA` vs `Adapter.merge` forward and gradient parity on `value_proj`.
    ple_f32 = PLELayer(rows=32, head_dim=8, hc_mult=2, emb_features=16, norm_eps=1e-6,
                       kernel_size=3, dilation=1, parts=1, dtype=jnp.float32)
    s_f32 = jnp.asarray(s_p, jnp.float32)
    v_f32 = nn.unbox(ple_f32.init(jax.random.key(2), s_f32, ids_s))
    adapted = LoRA(rank=2, modules=("value_proj",)).apply(ple_f32, v_f32, key=jax.random.key(3))
    lora_params = {k: dict(v) for k, v in adapted.variables["params"].items()}
    lora_b = lora_params["value_proj"]["lora_B"]
    lora_params["value_proj"]["lora_B"] = jnp.asarray(
        rng.normal(size=lora_b.shape).astype(np.float32), lora_b.dtype)
    adapted_vars = {**adapted.variables, "params": lora_params}
    merged_vars = adapted.merge(adapted_vars)
    (_, out_lora), dx_lora = jax.value_and_grad(
        lambda p, x: ple_loss(adapted.model, p, x), argnums=1, has_aux=True)(adapted_vars, s_f32)
    (_, out_merged), dx_merged = jax.value_and_grad(
        lambda p, x: ple_loss(ple_f32, p, x), argnums=1, has_aux=True)(merged_vars, s_f32)
    assert_rows_near(np.asarray(out_lora, np.float64).reshape(-1, 16),
                     np.asarray(out_merged, np.float64).reshape(-1, 16),
                     "PLELayer LoRA vs merged output", scaled=1e-5)
    assert_rows_near(np.asarray(dx_lora, np.float64).reshape(-1, 16),
                     np.asarray(dx_merged, np.float64).reshape(-1, 16),
                     "PLELayer LoRA vs merged dx", scaled=1e-5)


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
