# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Dew: ported from tests/peak_live_test.py, read as Dew's own
# (the JAX fork's audit of 2026-11-26, its C01/C02).
"""A compile's buffers read from its buffer assignment (`dew.training.live_buffers`): those live at each
allocation's peak and each over its heap simulation, each by what made it, the `checkpoint_name` its value
carries and its dimensions' provenance among the call's arguments; on every backend whose compile states an
assignment (XLA:CPU's, and XLA:GPU's, tests/test_gpu_live_buffers.py)."""


import jax
import jax.numpy as jnp
from cold_compiles import uncached

from dew.nn.kernels import generation
from dew.telemetry import hlo
from dew.telemetry.instrumentation import hlo_module, kernel_launch
from dew.training.live_buffers import assignment_of


def _launch_intervals(fn, specs, **chosen) -> list:
    """The buffers `fn`'s Mosaic GPU and Rime launches make, compiled for a compile-only H100 with `chosen`
    named (`LiveInterval`s)."""
    from kernel_compile import lowered_for

    with generation.chosen(**chosen), uncached():
        compiled = lowered_for(fn, specs, "sm90").compile()
    intervals = assignment_of(compiled).intervals()
    assert intervals is not None
    module = hlo.walk(hlo_module(compiled))
    launches = {instruction.name for computation in module.computations
                for instruction in computation.instructions if instruction.opcode == "custom-call"
                and kernel_launch(instruction.custom_call_target)}
    made = [interval for interval in intervals if interval.instruction in launches]
    assert made, sorted(launches)
    return made


def _launched(fn, specs, rows: frozenset[tuple[int, int]]) -> list[tuple[tuple[int, ...], bool | None]]:
    """Each buffer of `fn`'s launches (`_launch_intervals`), its shape and whether it scales with `rows`."""
    return [(tuple(interval.shape), interval.scales(rows)) for interval in _launch_intervals(fn, specs)]


def test_a_rime_launchs_buffers_scale_with_the_rows_as_its_kernels_contract_states():
    """Each buffer a Rime launch makes (`__rime$kernel`, a composite Rime's lowering takes) scales with the
    step's rows as its kernel's contract states its outputs' dimensions (Rime's output dims, which `_emit`
    states on the launch): a SwiGLU's output with them; a weighted RMSNorm backward's input gradient with
    them, its weight's partial sums, bounded by the target's persistent CTA count however many rows it reads,
    not, as a finer split keeps them. The composite alone states them, no operation of its decomposition.
    Lowered for a CPU, which inlines the decomposition, no op states the composite's dimensions."""
    import rime as _rime

    from dew._rime.composites import common as rime_common, rows as rime_rows

    rows_spec = jax.ShapeDtypeStruct((4096, 512), jnp.bfloat16)

    def gated(gate, up):
        (out,) = jax.tree.leaves(rime_rows.swiglu(gate, up, layout="apart"))
        return jnp.sum(out.astype(jnp.float32), axis=-1)

    assert _launched(gated, (rows_spec, rows_spec), frozenset({(0, 0), (1, 0)})) == [((4096, 512), True)]

    def normed(x, dy, stat, weight):
        dx, partials = rime_rows.row_norm_bwd(x, dy, stat, weight=weight)
        return jnp.sum(dx.astype(jnp.float32), axis=-1), jnp.sum(partials, axis=-1)

    specs = (rows_spec, rows_spec, jax.ShapeDtypeStruct((4096,), jnp.float32),
             jax.ShapeDtypeStruct((512,), jnp.bfloat16))
    found = dict(_launched(normed, specs, frozenset({(0, 0), (1, 0), (2, 0)})))
    expected_groups = _rime.codegen_plan_row_launch(
        "sm_90a", "bf16", width_hint=512, staged_rows_count=1, gated=False, rows=4096, weight_period=1,
    )["persistent_ctas"]
    assert isinstance(expected_groups, int) and expected_groups > 0
    assert found[(4096, 512)] is True and found[(expected_groups, 512)] is not True, found
    # Same-SM targets with distinct SM counts (132 vs 114 SMs on H100) get distinct persistent CTA counts
    # in ambient lowering and same-SM `planned`, while unrelated `planned("sm_103a")` uses catalog facts.
    h100_114 = generation.gpu_target("sm90").replace(multiprocessors=114)
    expected_114 = _rime.codegen_plan_row_launch(
        "sm_90a", "bf16", width_hint=512, staged_rows_count=1, gated=False, rows=4096,
        weight_period=1, sm_count=114,
    )["persistent_ctas"]
    assert isinstance(expected_114, int) and 0 < expected_114 < expected_groups, (
        expected_114, expected_groups)
    with generation.assumed(h100_114):
        _, dw_114 = jax.eval_shape(lambda a, b, s, w: rime_rows.row_norm_bwd(a, b, s, weight=w), *specs)
        assert dw_114.shape == (expected_114, 512), dw_114.shape
        with rime_common.planned("sm_90a") as same_verdicts:
            _, dw_planned_same = jax.eval_shape(
                lambda a, b, s, w: rime_rows.row_norm_bwd(a, b, s, weight=w), *specs)
            assert dw_planned_same.shape == (expected_114, 512), dw_planned_same.shape
        assert same_verdicts == [("rime.row_norm_bwd", None)], same_verdicts
        with rime_common.planned("sm_103a") as b300_verdicts:
            _, dw_planned_b300 = jax.eval_shape(
                lambda a, b, s, w: rime_rows.row_norm_bwd(a, b, s, weight=w), *specs)
            expected_b300 = _rime.codegen_plan_row_launch(
                "sm_103a", "bf16", width_hint=512, staged_rows_count=1, gated=False, rows=4096,
                weight_period=1,
            )["persistent_ctas"]
            assert isinstance(expected_b300, int) and expected_b300 != expected_114
            assert dw_planned_b300.shape == (expected_b300, 512), dw_planned_b300.shape
        assert b300_verdicts == [("rime.row_norm_bwd", None)], b300_verdicts
    # Admission (`composite_plan`) and sizing share target-fact selection: a 32 KiB SMEM H100 declines
    # dim=8 Sinkhorn backward on `sm_90a` while an unrelated `sm_103a` probe admits under catalog facts.
    sink_spec = jax.ShapeDtypeStruct((64, 64), jnp.float32)
    with generation.assumed(h100_114.replace(shared_limit=32768)):
        assert rime_common.declined(
            "sm_90a", lambda a, b: rime_rows.sinkhorn(a, b, dim=8, iters=20, backward=True),
            sink_spec, sink_spec) is not None
        assert rime_common.declined(
            "sm_103a", lambda a, b: rime_rows.sinkhorn(a, b, dim=8, iters=20, backward=True),
            sink_spec, sink_spec) is None
    # Unsupported row-planner target (`sm_110a`) returns a typed decline instead of raising ValueError
    # before admission, so automatic RMSNorm selection cleanly falls back to XLA (row 20480).
    from dew.nn.kernels import norm_swiglu

    sm110_plan = _rime.codegen_plan_row_launch(
        "sm_110a", "bf16", width_hint=512, staged_rows_count=1, gated=False, rows=1024, weight_period=1)
    assert sm110_plan["admitted"] is False and sm110_plan.get("reason"), sm110_plan
    with generation.assumed("sm110"):
        assert rime_common.declined(
            "sm_110a", lambda a, b, s, w: rime_rows.row_norm_bwd(a, b, s, weight=w), *specs) is not None
        assert norm_swiglu.rms_kernel(
            "auto", rows_spec, specs[3], jnp.bfloat16, fp32_statistics=True) == "xla"
    # The composite states them, and no operation of the decomposition beside it.
    from jax.extend.mlir import ir
    from kernel_compile import lowered_for

    def operations(block):
        for each in block.operations:
            yield each.operation
            for region in each.operation.regions:
                for inner in region.blocks:
                    yield from operations(inner)

    def states(operation) -> bool:
        attributes = operation.attributes
        return "mhlo.frontend_attributes" in attributes and any(
            named.name == "output_dims" for named in ir.DictAttr(attributes["mhlo.frontend_attributes"]))

    module = lowered_for(normed, specs, "sm90").compiler_ir("stablehlo")
    stated = [operation.name for operation in operations(module.body) if states(operation)]
    assert stated and set(stated) == {"stablehlo.composite"}, stated
    inlined = hlo.walk(hlo_module(jax.jit(gated).lower(rows_spec, rows_spec).compile()))
    assert not [instruction.name for computation in inlined.computations
                for instruction in computation.instructions
                if "output_dims" in instruction.frontend_attributes.map]
    # Portable CPU / non-native dtypes (including float64 under x64) reduce cleanly to `weight_period` groups.
    with jax.enable_x64(new_val=True):
        f64_x = jax.ShapeDtypeStruct((16, 8), jnp.float64)
        f64_stat = jax.ShapeDtypeStruct((16,), jnp.float32)
        f64_w = jax.ShapeDtypeStruct((8,), jnp.float64)
        dx64, dw64 = jax.eval_shape(lambda a, b, s, w: rime_rows.row_norm_bwd(a, b, s, weight=w),
                                    f64_x, f64_x, f64_stat, f64_w)
        assert dx64.shape == (16, 8) and dw64.shape == (1, 8), (dx64.shape, dw64.shape)


def test_a_rime_plan_reads_its_peak_and_what_dropping_a_residual_frees_as_xla_s_assignment_does():
    """A plan Rime's plugin states of a step (`RimePlan`, `rime.memory_plan`'s, read by attribute as Rime
    types it, here built as its records): a forward's product `h`, named
    and read past the backward's start, a scan's stack it writes a row a turn, the backward's gradient beside
    a library call's scratch, the step's output, and a value Rime's fusion made anew, of no name. Its peak is
    the step holding the most temporaries, with every output and parameter, the scratch a workspace, the
    reservation's rest unattributed; its profile
    (`LiveProfile.of`) reads `h` a residual its forward last reads at step 1 (each step named by what it
    makes), the stack one, and what recomputing `h` frees of the peak, its bytes, as a buffer assignment of
    XLA's reads them."""
    from rime import MemoryPlan

    from dew.training.live_buffers import RimePlan
    from dew.training.memory import LiveProfile

    def read_of(plan) -> RimePlan:
        """The plan its records state, as Rime checks and types it (`MemoryPlan.from_records`)."""
        return RimePlan(MemoryPlan.from_records(plan))

    def tensor(kind, size, first, last, name="", names=(), number=None, shape=(4, 4), *, host=False):
        life = {"first": first, "last": last, "name": name, "source": None, "names": list(names)}
        return {"bytes": size, "shape": list(shape), "dtype": "f32", "kind": kind, "number": number,
                "memory_space": "pinned_host" if host else "device",
                "in_workspace": not host and kind in ("temporary", "workspace"),
                **life, "lifetimes": [] if first is None else [life]}

    forward, backward = "jit(step)/jvp(loss)", "jit(step)/transpose(jvp(loss))"
    tensors = [tensor("parameter", 64, 0, 7, number=0), tensor("parameter", 32, 0, 4, number=1, shape=(8,)),
               tensor("temporary", 256, 0, 9, f"{forward}/dot_general", ("h",), shape=(8, 8)),
               tensor("temporary", 128, 1, 1, f"{forward}/tanh"),
               tensor("temporary", 512, 7, 9, f"{backward}/dot_general"),
               tensor("workspace", 1024, 7, 7, f"{backward}/dot_general", shape=(1024,)),
               tensor("output", 64, 9, 10, f"{backward}/reduce_sum", number=0),
               tensor("temporary", 96, 2, 9, f"{forward}/while/body/dynamic_update_slice", ("stack",)),
               tensor("temporary", 8, 0, 0, None),
               # An input the compile keeps that no step reads (`keep_unused`): Rime states no steps of it.
               tensor("parameter", 16, None, None, number=2),
               # Both passes read h through a view. A slice of an entry argument shares its storage too.
               tensor("temporary", 128, 1, 9, shape=(4, 8)),
               tensor("temporary", 32, 7, 7, shape=(2, 4)),
               tensor("temporary", 4096, 0, 7, f"{forward}/q_proj", ("q_proj",), host=True),
               tensor("temporary", 512, 10, 10, f"{backward}/add"),
               tensor("output", 64, 15, 15, f"{backward}/reduce_sum", number=1)]
    for index, each in enumerate(tensors):
        each["storage"] = index
    tensors[10]["storage"], tensors[11]["storage"] = 2, 0
    for each in tensors:
        for life in each["lifetimes"]:
            life.update(storage=each["storage"], complete=True)
    # Two independent scans reuse slot 7. The second stack is not live at the first peak.
    first = tensors[7]["lifetimes"][0]
    second = {**first, "first": 11, "last": 15, "names": ["later"]}
    tensors[7].update(last=15, lifetimes=[first, second])

    def step(kind, reads, writes, *, data=None, fills=()):
        name = next((tensors[i]["name"] for i in writes if tensors[i]["name"]), None)
        return {"kind": kind, "name": name, "reads": reads, "writes": writes,
                "write_names": [None if tensors[i]["kind"] == "workspace" else tensors[i]["name"]
                                for i in writes],
                "data_reads": reads if data is None else data, "fills": fills}

    steps = [step("kernel", [0, 1], [2, 8, 12]), step("kernel", [10], [3]),
             step("copy", [], [7], fills=[7]), step("loop_start", [7, 1], [], data=[]),
             step("kernel", [1, 7], [7], data=[1], fills=[7]), step("loop_end", [], [7]),
             step("loop_start", [10, 7, 11, 12], [], data=[]),
             step("library", [10, 7, 11, 12], [4, 5]), step("loop_end", [], [4]),
             step("kernel", [4, 10, 7], [6]), step("kernel", [6], [13]),
             step("copy", [], [7], fills=[7]), step("loop_start", [7], [], data=[]),
             step("kernel", [7], [7], data=[], fills=[7]), step("loop_end", [], [7]),
             step("kernel", [7], [14])]
    plan = {"format": 1, "temporary_bytes": 2048, "tensors": tensors, "steps": steps,
            "loops": [{"start": 3, "end": 5, "stacked": [7], "stack_lifetimes": [{**first}]},
                      {"start": 6, "end": 8, "stacked": [], "stack_lifetimes": []},
                      {"start": 12, "end": 14, "stacked": [7], "stack_lifetimes": [{**second}]}]}
    read = read_of(plan)

    live, allocation = read.peak()
    assert sorted((buffer.instruction, buffer.kind, buffer.role) for buffer in live) == sorted([
        ("tensor 2", "temporary", ""), ("tensor 4", "temporary", ""), ("tensor 5", "temporary", "workspace"),
        ("tensor 7", "temporary", ""), ("tensor 6", "output", ""), ("tensor 0", "parameter", ""),
        ("tensor 1", "parameter", ""), ("tensor 9", "parameter", ""), ("tensor 14", "output", "")])
    assert {9, 12}.isdisjoint(interval.buffer for interval in read.intervals())
    assert allocation == {"allocated": 2048, "arrays": 1888, "tables": 0, "no_peak": 0, "unattributed": 160}

    profile = LiveProfile.of(read.intervals(), frozenset({(1, 0)}))
    held = {buffer.buffer: buffer for buffer in profile.held}
    assert held[2].residual and held[2].until == 2 and not held[3].residual
    assert {b.names: (b.stack, b.start, b.end) for b in profile.held if b.storage == 7} == {
        ("stack",): ((0, 0), 2, 10), ("later",): ((2, 0), 11, 16)}
    assert held[2].scaled is None and held[8].op_name == ""
    assert profile.most == 1888
    assert profile.frees(lambda op_name, names: "h" in names) == 256
    assert profile.frees(lambda op_name, names: "stack" in names) == 96
    assert profile.frees(lambda op_name, names: "later" in names) == 0
    # A partially rewritten stack retains the incoming allocation, as does
    # a fused consumer with a forward result alongside the backward's.
    plan["loops"][0]["stack_lifetimes"][0]["complete"] = False
    partial = LiveProfile.of(read_of(plan).intervals(), frozenset())
    assert partial.frees(lambda op_name, names: "stack" in names) == 0
    plan["loops"][0]["stack_lifetimes"][0]["complete"] = True
    tensors[3]["lifetimes"].append({**tensors[3]["lifetimes"][0], "first": 7, "last": 7})
    steps[7]["writes"].append(3)
    steps[7]["write_names"].append(tensors[3]["name"])
    joined = LiveProfile.of(read_of(plan).intervals(), frozenset())
    assert joined.most == 1888 + 128
    assert joined.frees(lambda op_name, names: "stack" in names) == 0


def test_a_wrapped_computation_reads_a_parameter_its_async_caller_states_no_operand_for_as_unknown():
    """An async op whose wrapped computation declares a parameter the op states no operand for, as TPU's
    compiled modules hold, is read with that parameter's provenance unknown and what descends from it unknown
    too; a compile-time out-of-memory report read it and failed (`KeyError: 0`)."""
    from dew.training.live_buffers import provenance

    def shaped(*dims, element=11, tuple_shapes=()):
        return hlo.message_class("xla.ShapeProto")(element_type=element, dimensions=list(dims),
                                                   tuple_shapes=list(tuple_shapes))

    def instruction(number, opcode, shape, *, operands=(), called=(), parameter=0):
        return hlo.message_class("xla.HloInstructionProto")(
            id=number, name=f"{opcode}.{number}", opcode=opcode, shape=shape, operand_ids=list(operands),
            called_computation_ids=list(called), parameter_number=parameter)

    rows = shaped(4)
    wrapped = hlo.Computation(1, "wrapped", 11, (instruction(10, "parameter", rows),
                                                  instruction(11, "negate", rows, operands=(10,))))
    started = shaped(element=13, tuple_shapes=(shaped(element=13), rows, shaped(element=8)))
    entry = hlo.Computation(0, "main", 3, (instruction(1, "parameter", rows),
                                           instruction(2, "async-start", started, called=(1,)),
                                           instruction(3, "async-done", rows, operands=(2,))))
    # A module of these protos, read by its computations alone: the bindings' module beside it none of theirs.
    unread = hlo.module_from_text("HloModule unread\n\nENTRY main {\n  ROOT p = f32[4] parameter(0)\n}\n")
    module = hlo.Module("main", (wrapped, entry), 0, "main", {}, None, unread)
    found = provenance(module)
    assert found[1] == (frozenset({(0, 0)}),)
    assert found[11] == found[3] == (None,)
