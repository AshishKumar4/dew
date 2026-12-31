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
import types
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from cold_compiles import uncached
from generation_support import COMPILES_ON_CPU
from jax import ad_checkpoint
from jax._src.ad_checkpoint import checkpoint_key
from live_buffers_support import empty_assignment, module_bytes, scanned_hidden

from dew.nn.kernels import generation
from dew.telemetry import hlo
from dew.telemetry.instrumentation import hlo_module, kernel_launch
from dew.training.live_buffers import assignment_of
from dew.training.memory import LiveSet


def test_an_assignment_of_no_buffer_states_no_live_set():
    """A compile XLA stopped before optimizing, its entry arguments alone over its memory limit, states an
    assignment of its arguments' allocations and no buffer: it states no live set, not an empty one."""
    assignment: Any = empty_assignment()
    allocation = assignment.buffer_allocations.add()
    allocation.index, allocation.size = 0, 256 * 256 * 4
    allocation.is_entry_computation_parameter, allocation.parameter_number = True, 0
    module = hlo.module_from_text(
        "HloModule stopped\n\nENTRY main {\n  ROOT p0 = f32[256,256]{1,0} parameter(0)\n}\n")

    class Stopped:
        input_shardings = output_shardings = ()

        def memory_analysis(self):
            return types.SimpleNamespace(serialized_buffer_assignment_proto=assignment.SerializeToString())

        def entry_arguments(self):
            return None

        def runtime_executable(self):
            return self

        def hlo_modules(self):
            return [module]

    assert assignment_of(Stopped()) is None


def test_a_module_read_an_instruction_at_a_time_states_what_its_whole_serialization_does(monkeypatch):
    """A compiled module is read through XLA's bindings an instruction at a time (`hlo.walk`), never
    serialized whole, which a large program's module passes the 2 GiB one protobuf holds (rows 16549,
    16947): a module no reader may serialize whole still states its live set and instructions.
    Its computations, roots, entry, schedule and the parameters its outputs alias read as its
    whole serialization states them, each instruction after its operands and each computation after those
    it calls."""
    from dew.runtime_calls import libraries
    from dew.telemetry.instrumentation import hlo_instructions

    def step(state, rows):
        def body(carry, row):
            carry = carry + ad_checkpoint.checkpoint_name(jnp.tanh(row @ carry), "mixed")
            return carry, carry.sum()

        return jax.lax.scan(body, state, rows)

    with uncached():
        compiled = jax.jit(step, donate_argnums=0).lower(
            jax.ShapeDtypeStruct((8, 8), jnp.float32), jax.ShapeDtypeStruct((4, 8, 8), jnp.float32)).compile()
    live, described = assignment_of(compiled).live(), hlo_instructions(compiled)
    runtime = jax.stages.Compiled.runtime_executable

    class Held:
        def __init__(self, held):
            self.held = held

        def __getattr__(self, name):
            return getattr(self.held, name)

    class Unserialized(Held):
        """A module that refuses to serialize whole, as one past 2 GiB does."""

        def as_serialized_hlo_module_proto(self, *_, **__):
            raise AssertionError("a reader serialized a compiled module whole")

    class Executable(Held):
        def hlo_modules(self):
            return [Unserialized(each) for each in self.held.hlo_modules()]

    monkeypatch.setattr(jax.stages.Compiled, "runtime_executable", lambda self: Executable(runtime(self)))
    assert live and assignment_of(compiled).live() == live
    assert hlo_instructions(compiled) == described
    assert not libraries(compiled).at_run
    monkeypatch.undo()

    (module,) = hlo.compiled_modules(compiled)
    whole: Any = hlo.message_class("xla.HloModuleProto").FromString(module.as_serialized_hlo_module_proto())
    walked = hlo.walk(module)

    def read(computations) -> dict[str, tuple[str, dict[str, tuple]]]:
        names = {each.id: each.name for each in computations}
        held = {}
        for computation in computations:
            ops = {each.id: each.name for each in computation.instructions}
            held[computation.name] = (ops[computation.root_id], {
                each.name: (each.opcode, [ops[operand] for operand in each.operand_ids],
                            [names[called] for called in each.called_computation_ids])
                for each in computation.instructions})
        return held

    assert read(walked.computations) == read(whole.computations)
    assert walked.entry_computation_name == whole.entry_computation_name
    named = {each.id: each.name for computation in whole.computations for each in computation.instructions}
    # Its schedule, each live computation's sequence: the whole serialization's holds a dead one's too.
    ordered = {next(each.name for each in whole.computations if each.id == number):
               tuple(named[each] for each in sequence.instruction_ids)
               for number, sequence in whole.schedule.sequences.items()}
    scheduled = hlo.scheduled(walked)
    assert walked.entry_computation_name in scheduled and scheduled.items() <= ordered.items(), scheduled
    aliases = [(entry.parameter_number, list(entry.output_shape_index))
               for entry in walked.input_output_alias.entries]
    assert aliases and aliases == [(entry.parameter_number, list(entry.output_shape_index))
                                   for entry in whole.input_output_alias.entries]
    walked_before: set[int] = set()
    for computation in walked.computations:
        made: set[int] = set()
        for each in computation.instructions:
            assert set(each.operand_ids) <= made and set(each.called_computation_ids) <= walked_before, (
                computation.name, each.name)
            made.add(each.id)
        walked_before.add(computation.id)


def test_a_residual_states_the_named_values_its_readers_make_inside_their_fusions():
    """A projection's output, unnamed, whose readers make a named value from it inside their fusions
    (`checkpoint_name`, as a short convolution XLA fuses into its projection's readers): its interval states
    that value's name, bytes and provenance (`LiveInterval.fused`), which no buffer of its own holds, so a
    rung saving the name and recomputing the projection is priced holding it (row 15547), whatever the
    reading fusion's own name (a named outer fusion the walk reads as a phase's op and enters no further).
    Compiled for a compile-only GPU, whose heap simulation states each buffer's interval: the value's rows
    are the call's first argument's leading axis."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus

    placed = NamedSharding(Mesh(compile_only_gpus("sm90", 1), ("x",)), PartitionSpec())
    rows = jax.ShapeDtypeStruct((512, 256), jnp.float32, sharding=placed)
    weight = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=placed)

    def read(rows, weight):
        # The named value read by one elementwise reader alone, which XLA fuses into the fusion making the
        # output: no buffer of its own.
        projected = rows @ weight
        return projected + ad_checkpoint.checkpoint_name(jnp.tanh(projected) * 3.0, "conv")

    with uncached():
        compiled = jax.jit(read).lower(rows, weight).compile()
    intervals = assignment_of(compiled).intervals()
    assert intervals is not None
    made = [value for interval in intervals for value in interval.fused]
    assert any(value.name == "conv" and value.bytes == 512 * 256 * 4 and value.dims is not None
               and (0, 0) in (value.dims[0] or ()) for value in made), [
        (interval.instruction, interval.op_name, interval.names, interval.fused) for interval in intervals]


@pytest.mark.parametrize("target", ["sm80", "sm90"])
def test_a_scans_stack_is_named_by_its_row_whichever_fusion_holds_the_precision_anchor_over_it(target):
    """A scan's stacked residual, live at its gradient's peak, is named by the row its body writes (row
    13304) on a GPU of either generation. An Ampere GPU's compile fuses the named tanh into its GEMM, and with
    it the reduce-precision JAX's remat writes over each residual's producer at its own precision, the
    fusion's root, which passes the named value on as it is (an A10's and an A100's peak read the stack
    unnamed). Compiled for compile-only GPUs, whose heap simulation states the peak."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    placed = NamedSharding(Mesh(generation.compile_only_gpus(target, 1), ("x",)), PartitionSpec())
    rows = jax.ShapeDtypeStruct((16, 512, 256), jnp.float32, sharding=placed)
    weight = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=placed)
    with uncached():
        compiled = jax.jit(jax.grad(scanned_hidden, argnums=1)).lower(rows, weight).compile()
        live = assignment_of(compiled).live()
    assert live is not None
    stacked = [buffer for buffer in live if buffer.shape == (16, 512, 256) and buffer.kind != "parameter"]
    assert stacked and all(buffer.names == ("hidden",) for buffer in stacked), live


def test_routed_rows_sorted_and_summed_on_a_gpu_scale_with_the_rows():
    """Rows routed by a sort of their keys (an expert dispatch's argsort, which XLA's GPU compile makes a CUB
    sort custom call) and summed cumulatively (a gated delta net's cumulative decay, a `scan`) keep the rows
    they descend from: no buffer of the step's leaves unknown whether a microbatch's rows scale it, where
    those two read as unknown and every routed projection behind them did too (a looped hybrid's experts'
    buffers, most of its unknown bytes, which a fit search's forecast priced as freed). Compiled for a
    compile-only GPU, whose heap simulation states each buffer's interval."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from dew.nn.kernels.generation import compile_only_gpus

    placed = NamedSharding(Mesh(compile_only_gpus("sm90", 1), ("x",)), PartitionSpec())
    rows = jax.ShapeDtypeStruct((65536, 64), jnp.float32, sharding=placed)
    keys = jax.ShapeDtypeStruct((65536,), jnp.float32, sharding=placed)
    weight = jax.ShapeDtypeStruct((64, 64), jnp.float32, sharding=placed)

    def routed(rows, keys, weight):
        order = jnp.argsort(keys)
        projected = jnp.tanh(rows[order] @ weight)
        return jnp.cumsum(projected, axis=0) @ weight.T

    with uncached():
        compiled = jax.jit(routed).lower(rows, keys, weight).compile()
    intervals = assignment_of(compiled).intervals()
    assert intervals is not None
    scaled = frozenset({(0, 0), (1, 0)})
    unknown = [(interval.instruction, interval.op_name, interval.shape, interval.dims)
               for interval in intervals if interval.kind != "parameter" and interval.scales(scaled) is None]
    assert not unknown, unknown


def test_a_gather_through_a_generated_table_keeps_the_rows_its_caller_states():
    """A gather through a slot table its program generates (an expert dispatch's slots, an iota's, whose
    count its trace computed from the rows) leaves its slots' extent unknown, unless its caller states their
    rows as a launch states its outputs' (`output_dims`, through `set_xla_metadata`): then it reads as
    stated, its slots the rows of the call it serves where it states "rows" (`STATED_ROWS`, a grouped call's
    side taken to its rows, which no operand of the gather carries), which the step's rows hold. One stated
    unknown (an output's null), or stated at another rank than the gather's, is read as any gather."""
    from live_buffers_support import descended

    from dew.training.live_buffers import STATED_ROWS

    def gathered(stated: str | None) -> tuple:
        attributes = "" if stated is None else f", frontend_attributes={{output_dims=\"{stated}\"}}"
        return descended(
            "HloModule m, entry_computation_layout={(f32[8,4]{1,0})->f32[16,4]{1,0}}\n\n"
            "ENTRY e {\n"
            "  rows = f32[8,4]{1,0} parameter(0)\n"
            "  slots = s32[16,1]{1,0} iota(), iota_dimension=0\n"
            "  ROOT g = f32[16,4]{1,0} gather(rows, slots), offset_dims={1}, collapsed_slice_dims={0},\n"
            "    start_index_map={0}, index_vector_dim=1, slice_sizes={1,4}" + attributes + "\n"
            "}\n")["g"]

    assert gathered(None) == (None, frozenset({(0, 1)}))
    assert gathered("[null]") == gathered("[[[[0,0]]]]") == (None, frozenset({(0, 1)}))
    assert gathered("[[[[0,0]],[[0,1]]]]") == (frozenset({(0, 0)}), frozenset({(0, 1)}))
    assert gathered('[[\\"rows\\",[[0,1]]]]') == (frozenset({STATED_ROWS}), frozenset({(0, 1)}))


def test_a_loops_condition_reads_its_state_as_its_body_does():
    """A while loop's condition, whose parameter XLA may allocate apart from the loop's state (a ragged dot's
    groups loop on a GPU), reads that state as its body does: its parameter descends from the rows the state
    holds, where the condition was never read and every buffer of its own was unknown."""
    from live_buffers_support import descended

    found = descended(
        "HloModule m, entry_computation_layout={(f32[8,4]{1,0})->(s32[], f32[8,4]{1,0})}\n\n"
        "body {\n"
        "  p = (s32[], f32[8,4]{1,0}) parameter(0)\n"
        "  i = s32[] get-tuple-element(p), index=0\n"
        "  x = f32[8,4]{1,0} get-tuple-element(p), index=1\n"
        "  one = s32[] constant(1)\n"
        "  j = s32[] add(i, one)\n"
        "  y = f32[8,4]{1,0} add(x, x)\n"
        "  ROOT t = (s32[], f32[8,4]{1,0}) tuple(j, y)\n"
        "}\n\n"
        "cond {\n"
        "  state = (s32[], f32[8,4]{1,0}) parameter(0)\n"
        "  k = s32[] get-tuple-element(state), index=0\n"
        "  n = s32[] constant(3)\n"
        "  ROOT lt = pred[] compare(k, n), direction=LT\n"
        "}\n\n"
        "ENTRY e {\n"
        "  rows = f32[8,4]{1,0} parameter(0)\n"
        "  zero = s32[] constant(0)\n"
        "  init = (s32[], f32[8,4]{1,0}) tuple(zero, rows)\n"
        "  ROOT w = (s32[], f32[8,4]{1,0}) while(init), condition=cond, body=body\n"
        "}\n")
    assert found.get("state") == [(), (frozenset({(0, 0)}), frozenset({(0, 1)}))], found.get("state")


def test_a_value_named_past_a_nested_fusions_result_is_kept_inside():
    """Walk nested fusions through the output slot read by the caller, and a buffer XLA's own op made upstream
    to the named value it moves."""
    from live_buffers_support import instruction_ids, read

    def made(outer: str) -> set[str]:
        module = module_bytes(
            "HloModule m, entry_computation_layout={(f32[2]{0})->f32[2]{0}}\n\n"
            "inner {\n  p = f32[2]{0} parameter(0)\n  ROOT c = f32[2]{0} bitcast(p)\n}\n\n"
            "paired {\n  r = f32[2]{0} parameter(0)\n  s = f32[2]{0} parameter(1)\n"
            "  ROOT both = (f32[2]{0}, f32[2]{0}) tuple(r, s)\n}\n\n"
            f"outer {{\n  q = f32[2]{{0}} parameter(0)\n{outer}}}\n\n"
            "ENTRY e {\n  a = f32[2]{0} parameter(0)\n"
            '  ROOT f = f32[2]{0} fusion(a), kind=kCustom, calls=outer, metadata={op_name="jit(f)/g"}\n}\n')
        assignment = read(empty_assignment(), module)
        by_name = {op.name: op for op in assignment.instructions.values()}
        for name, key in (("m", "conv"), ("k", "other")):
            if name in by_name:
                by_name[name].frontend_attributes.map[checkpoint_key(0, key)] = ""
        return {value.name for value in assignment.made_within(by_name["q"].id)}

    # Past a nested fusion's single result.
    assert made("  i = f32[2]{0} fusion(q), kind=kLoop, calls=inner\n"
                "  m = f32[2]{0} exponential(i)\n"
                "  ROOT x = f32[2]{0} negate(m)\n") == {"conv"}
    # Past its tuple result's element the operand reaches, not another's (a constant's).
    assert made("  z = f32[2]{0} constant({0, 0})\n"
                "  i = (f32[2]{0}, f32[2]{0}) fusion(q, z), kind=kLoop, calls=paired\n"
                "  first = f32[2]{0} get-tuple-element(i), index=0\n"
                "  second = f32[2]{0} get-tuple-element(i), index=1\n"
                "  m = f32[2]{0} exponential(first)\n"
                "  k = f32[2]{0} exponential(second)\n"
                "  ROOT x = f32[2]{0} add(m, k)\n") == {"conv"}
    # The outer body's own result is its output's buffer.
    assert made("  i = f32[2]{0} fusion(q), kind=kLoop, calls=inner\n"
                "  ROOT m = f32[2]{0} exponential(i)\n") == set()
    # A copy XLA's layout assignment adds and a fusion transposing it state no op of JAX's: each is read as
    # the value it moves, its op name and checkpoint names, upstream through the copy and the fusion's
    # parameter (`Assignment.passed_on`; row 19633: a 35B hybrid's peak held 91 buffers of 2.02 GiB that no
    # op named, which no rung was priced to free).
    module = module_bytes(
        "HloModule m, entry_computation_layout={(f32[8,4]{1,0})->f32[4,8]{1,0}}\n\n"
        "laid {\n  q = f32[8,4]{0,1} parameter(0)\n"
        "  ROOT t = f32[4,8]{1,0} transpose(q), dimensions={1,0}\n}\n\n"
        "ENTRY e {\n  p = f32[8,4]{1,0} parameter(0)\n"
        '  h = f32[8,4]{1,0} tanh(p), metadata={op_name="jit(f)/jvp(layer)/tanh"}\n'
        "  c = f32[8,4]{0,1} copy(h)\n"
        "  ROOT f = f32[4,8]{1,0} fusion(c), kind=kLoop, calls=laid\n}\n")
    ids = instruction_ids(module)
    assignment: Any = empty_assignment()
    for index, name in enumerate(("c", "f")):
        allocation = assignment.buffer_allocations.add()
        allocation.index, allocation.size = index, 128
        buffer = assignment.logical_buffers.add()
        buffer.id, buffer.size, buffer.defined_at.instruction_id = index, 128, ids[name].id
    assigned = read(assignment, module)
    named = next(op for op in assigned.instructions.values() if op.name == "h")
    named.frontend_attributes.map[checkpoint_key(0, "hidden")] = ""
    read_as = [assigned.described(index, index) for index in (0, 1)]
    assert [(each["op_name"], each["names"]) for each in read_as if each is not None] == [
        ("jit(f)/jvp(layer)/tanh", ("hidden",))] * 2, read_as


def layered(rows, weights):
    """A stack of layers `weights` [layers, width, width] scanned over the batch `rows` [rows, width], each
    layer's named output "hidden" saved alone: its gradient's stack of those outputs, [layers, rows, width],
    is a loop state element its forward writes a layer's row into a step."""
    def body(hidden, weight):
        hidden = ad_checkpoint.checkpoint_name(jnp.tanh(hidden @ weight), "hidden")
        return hidden, None

    saved = jax.checkpoint(body, policy=jax.checkpoint_policies.save_only_these_names("hidden"))
    return jnp.sum(jax.lax.scan(saved, rows, weights)[0])


def test_a_scans_stack_of_the_batchs_rows_scales_with_them():
    """A broadcast initializes the stack, but each layer writes a batch-dependent value."""
    rows = jax.ShapeDtypeStruct((64, 128), jnp.float32)
    weights = jax.ShapeDtypeStruct((8, 128, 128), jnp.float32)
    with uncached():
        compiled = jax.jit(jax.grad(layered, argnums=1)).lower(rows, weights).compile()
    live = assignment_of(compiled).live()
    assert live is not None
    stacked = [buffer for buffer in live if buffer.shape == (8, 64, 128)]
    assert stacked and all((0, 0) in buffer.dims[1] for buffer in stacked), stacked
    held = LiveSet.of(compiled, frozenset({(0, 0)}))
    assert held is not None and held.scaled >= sum(buffer.bytes for buffer in stacked)
    arrays = sum(buffer.bytes for buffer in live if buffer.kind == "temporary")
    assert arrays == held.allocation["arrays"] and arrays > 0
    assert sum(held.allocation[key] for key in ("scaled", "fixed", "unknown")) == arrays
    assert held.allocation["scaled"] >= sum(x.bytes for x in stacked if x.kind == "temporary")
    assert held.allocation["allocated"] == compiled.memory_analysis().temp_size_in_bytes


def test_each_result_of_an_op_of_several_is_named_by_its_own_names():
    """A real sort's names stay on the values. Check independent call and cuBLAS tuple slots too."""
    from live_buffers_support import read

    from dew.training.live_buffers import _value_named

    def ordered(keys, table):
        k, v = jax.lax.sort_key_val(keys, jnp.arange(keys.size))
        v = ad_checkpoint.checkpoint_name(ad_checkpoint.checkpoint_name(v, "values"), "rows,cols")
        # A packed buffer is filled by generated indices at a capacity derived from token count.
        slots = jnp.arange(table.shape[0] * 2) // 2
        return k, v, table[v], table[slots]

    # Integer names are placed directly on sort results, with no floating-point precision anchor.
    x = jax.ShapeDtypeStruct((8,), jnp.int32)
    table = jax.ShapeDtypeStruct((16, 4), jnp.float32)
    lowered = jax.jit(ordered).lower(x, table).compiler_ir(dialect="hlo")
    assignment = read(empty_assignment(), lowered.as_serialized_hlo_module_proto())

    def names(loaded, instruction):
        return _value_named(instruction, loaded.instructions, loaded.computations)[0]

    projected = {op.tuple_index: names(assignment, op) for op in assignment.instructions.values()
                 if op.opcode == "get-tuple-element"}
    assert projected == {0: (), 1: ("rows,cols", "values")}
    # Expert dispatch gathers one row per sorted slot, even when the permutation starts as an iota.
    gathered = {op.shape.dimensions[0]: assignment.descended[op.id]
                for op in assignment.instructions.values() if op.opcode == "gather"}
    assert gathered[8] == ({(0, 0)}, {(1, 1)})
    assert gathered[32] == (None, {(1, 1)})

    module = module_bytes(
        "HloModule outputs\n\nmade {\n  x = f32[8]{0} parameter(0)\n  y = f32[8]{0} parameter(1)\n"
        "  ROOT both = (f32[8]{0}, f32[8]{0}) tuple(x, y)\n}\n\n"
        "ENTRY main {\n  k = f32[8]{0} parameter(0)\n  v = f32[8]{0} parameter(1)\n"
        "  called = (f32[8]{0}, f32[8]{0}) call(k, v), to_apply=made\n"
        "  first = f32[8]{0} get-tuple-element(called), index=0\n"
        "  second = f32[8]{0} get-tuple-element(called), index=1\n"
        '  gemm = (f32[8]{0}, f32[8]{0}, s8[16]{0}) custom-call(k, v), custom_call_target="__cublas$gemm"\n'
        "  product = f32[8]{0} get-tuple-element(gemm), index=0\n"
        "  aux = f32[8]{0} get-tuple-element(gemm), index=1\n"
        "  ROOT t = (f32[8]{0}, f32[8]{0}, f32[8]{0}, f32[8]{0}) tuple(first, second, product, aux)\n}\n")
    loaded = read(empty_assignment(), module)
    ops = {op.name: op for op in loaded.instructions.values()}
    for index, key in enumerate(("first", "second")):
        ops["called"].frontend_attributes.map[checkpoint_key(index, key)] = ""
    ops["gemm"].frontend_attributes.map[checkpoint_key(1, "aux")] = ""
    assert [names(loaded, ops[key]) for key in ("first", "second", "product", "aux")] == [
        ("first",), ("second",), (), ("aux",)]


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


def _kernels_unknown(fn, specs, rows: frozenset[tuple[int, int]], **chosen) -> list:
    """The buffers of `fn`'s launches (`_launch_intervals`) whose provenance leaves unknown whether they scale
    with `rows` (`LiveInterval.scales` None): each with its instruction, shape and dimensions."""
    return [(interval.instruction, interval.shape, interval.dims)
            for interval in _launch_intervals(fn, specs, **chosen) if interval.scales(rows) is None]


def _launched(fn, specs, rows: frozenset[tuple[int, int]]) -> list[tuple[tuple[int, ...], bool | None]]:
    """Each buffer of `fn`'s launches (`_launch_intervals`), its shape and whether it scales with `rows`."""
    return [(tuple(interval.shape), interval.scales(rows)) for interval in _launch_intervals(fn, specs)]


def test_a_kernels_in_place_and_stated_buffers_scale_with_the_rows_or_are_fixed():
    """Each buffer a Rime launch makes states whether it scales with the step's rows (row 16716): a causal
    attention step's (its forward's, its delta's and its backward's, as its decomposition makes them). None
    unknown, which a fit search reads as a microbatch's rows scaling it."""
    from dew.nn import attention

    spec = jax.ShapeDtypeStruct((2, 256, 4, 128), jnp.bfloat16)

    def attended(q, k, v, cotangent):
        out, pull = jax.vjp(lambda q, k, v: attention.scaled_dot_product_attention(
            q, k, v, implementation="rime", causal=True), q, k, v)
        return out, pull(cotangent)

    rows = frozenset({(0, 0), (1, 0), (2, 0), (3, 0)})
    assert _kernels_unknown(attended, (spec,) * 4, rows) == []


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


@COMPILES_ON_CPU
def test_a_product_fused_after_partitioning_states_its_work_and_its_output_axes():
    """An ordinary dot lowered without a composite gets both statements from Rime's HLO pass."""
    from kernel_compile import lowered_for

    from dew.telemetry.instrumentation import custom_call_kind, step_flops

    rows, depth, width = 128, 256, 256

    def project(x, weight, bias):
        product = jax.lax.dot(x, weight, preferred_element_type=jnp.float32)
        activation = jax.nn.silu(product + bias.astype(jnp.float32)).astype(jnp.bfloat16)
        return jnp.sum(activation.astype(jnp.float32), axis=-1)

    specs = [jax.ShapeDtypeStruct(shape, jnp.bfloat16)
             for shape in ((rows, depth), (depth, width), (width,))]
    with hlo.modules_held():
        compiled = lowered_for(project, specs, "sm103").compile()
        flops = step_flops(compiled)
        intervals = assignment_of(compiled).intervals()
        launches = {op.name for op in hlo.instructions(hlo_module(compiled))
                    if op.custom_call_target and custom_call_kind(op.custom_call_target) == "rime"}
    work = 2 * rows * depth * width
    assert flops is not None and flops.model == flops.hardware == work
    assert not flops.unsized and not flops.declined
    assert intervals is not None
    products = [held for held in intervals if held.instruction in launches and held.shape == (rows, width)]
    assert products and all(held.scales(frozenset({(0, 0)})) for held in products)


def test_a_launchs_stated_output_it_updates_in_place_is_what_it_states():
    """A launch's output it states (`output_dims`) and updates in place (a Rime launch's accumulator: its
    queries' gradient added into the zeros it is handed) is what it states, its rows the call's argument's,
    not the zeros' it starts from, whose own provenance is a constant's."""
    from live_buffers_support import descended

    found = descended(
        "HloModule m, entry_computation_layout={(f32[8,4]{1,0})->f32[8,4]{1,0}}\n\n"
        "ENTRY e {\n"
        "  p0 = f32[8,4]{1,0} parameter(0)\n"
        "  c = f32[] constant(0)\n"
        "  z = f32[8,4]{1,0} broadcast(c), dimensions={}\n"
        "  ROOT k = f32[8,4]{1,0} custom-call(p0, z), custom_call_target=\"__rime$kernel\",\n"
        "    output_to_operand_aliasing={{}: (1, {})},\n"
        "    frontend_attributes={output_dims=\"[[[[0,0],[1,0]],[[0,1],[1,1]]]]\"}\n"
        "}\n")
    assert found["k"] == (frozenset({(0, 0)}), frozenset({(0, 1)})), found


def test_a_cublas_call_an_inlined_composite_made_is_its_dots_whatever_the_composite_states():
    """A cuBLAS call XLA makes of a composite's decomposition it inlines carries the composite's frontend
    attributes, its `output_dims` among them, which state the composite's outputs: the call's provenance is
    its dot's all the same, its workspace's none's, whether they name an operand it lacks (the composite's
    third) or misplace the ones it has (row 20131: read as the call's own, they indexed past its operands)."""
    from live_buffers_support import descended

    numbers = ('backend_config={"gemm_backend_config":{"dot_dimension_numbers":{"lhs_contracting_dimensions":'
               '["1"],"rhs_contracting_dimensions":["0"],"lhs_batch_dimensions":[],"rhs_batch_dimensions":[]}}}')
    found = descended(
        "HloModule m, entry_computation_layout={(f32[8,4]{1,0}, f32[4,16]{1,0})->(f32[8,16]{1,0}, "
        "f32[8,16]{1,0})}\n\n"
        "ENTRY e {\n"
        "  p0 = f32[8,4]{1,0} parameter(0)\n"
        "  p1 = f32[4,16]{1,0} parameter(1)\n"
        '  past = (f32[8,16]{1,0}, s8[64]{0}) custom-call(p0, p1), custom_call_target="__cublas$gemm",\n'
        f"    {numbers}, frontend_attributes={{output_dims=\"[[[[2,0]],[[2,1]]]]\"}}\n"
        '  misplaced = (f32[8,16]{1,0}, s8[64]{0}) custom-call(p0, p1), custom_call_target="__cublas$gemm",\n'
        f"    {numbers}, frontend_attributes={{output_dims=\"[[[[1,1]],[[0,0]]]]\"}}\n"
        "  a = f32[8,16]{1,0} get-tuple-element(past), index=0\n"
        "  b = f32[8,16]{1,0} get-tuple-element(misplaced), index=0\n"
        "  ROOT t = (f32[8,16]{1,0}, f32[8,16]{1,0}) tuple(a, b)\n"
        "}\n")
    dot = (frozenset({(0, 0)}), frozenset({(1, 1)}))
    assert found["past"] == found["misplaced"] == [dot, (frozenset(),)], found


def test_a_lone_output_a_launch_updates_in_place_is_the_fill_it_updates():
    """A launch's one result aliased to a fill it adds into (a lone result, its alias's output index empty),
    stating no `output_dims`: its dimensions those the launch's `operand_dims` states the fill's (row 16716),
    its rows the call's argument's, its other axis opaque."""
    from live_buffers_support import descended

    found = descended(
        "HloModule m, entry_computation_layout={(f32[8,4]{1,0})->f32[8,4]{1,0}}\n\n"
        "ENTRY e {\n"
        "  p0 = f32[8,4]{1,0} parameter(0)\n"
        "  c = f32[] constant(0)\n"
        "  z = f32[8,4]{1,0} broadcast(c), dimensions={}\n"
        "  ROOT k = f32[8,4]{1,0} custom-call(p0, z), custom_call_target=\"mosaic_gpu_v2\",\n"
        "    output_to_operand_aliasing={{}: (1, {})},\n"
        "    frontend_attributes={operand_dims=\"[null,[[[0,0]],null]]\"}\n"
        "}\n")
    assert found["k"] == (frozenset({(0, 0)}), None), found


def test_a_steps_fit_places_each_of_its_outputs_in_a_granule_of_its_own():
    """A step's fit check places each output it writes over no donated argument in its allocator's granules
    (`CompiledMemory.placed`, read off its buffer assignment): a step of many scalar outputs holds a granule a
    scalar beside its temporaries, where XLA's output bytes count each scalar's four (row 8792)."""
    from dew.telemetry.instrumentation import compiled_memory
    from dew.telemetry.room import placed_beside

    count = 64
    with uncached():
        compiled = jax.jit(lambda x: tuple(x[index] * 2 for index in range(count))).lower(
            jax.ShapeDtypeStruct((count,), jnp.float32)).compile()
    stats = compiled_memory(compiled)
    # A GPU allocator's granule, 256 bytes (`instrumentation.GRANULE`).
    assert stats is not None and placed_beside(stats, 0) >= count * 256, stats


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


class _GatedNative:
    """Native HLO module proxy pausing inside `computations()` to witness single-flight `walked_module`."""

    def __init__(self, native, entered, duplicate, release, reads: list[int]) -> None:
        self._native = native
        self._entered = entered
        self._duplicate = duplicate
        self._release = release
        self._reads = reads

    def computations(self):
        self._reads[0] += 1
        if self._reads[0] >= 2:
            self._duplicate.set()
        self._entered.set()
        self._release.wait(timeout=10.0)
        return self._native.computations()

    def __getattr__(self, name: str):
        return getattr(self._native, name)


class _GatedCompiled(jax.stages.Compiled):
    """Compiled wrapper pausing inside `hlo_modules()` or `computations()` without patching `hlo`."""

    def __init__(self, inner: jax.stages.Compiled, *, entered, duplicate, release,
                 gate_walk: bool = False, fail_once: bool = False) -> None:
        import threading

        self._inner = inner
        self._entered = entered
        self._duplicate = duplicate
        self._release = release
        self._gate_walk = gate_walk
        self._fail_once = fail_once
        self.watch_second = threading.Event()
        self.second_joined = threading.Event()
        self.module_reads = 0
        self.walk_reads = [0]

    def __hash__(self) -> int:
        if self.watch_second.is_set():
            self.second_joined.set()
        return id(self)

    @property
    def input_shardings(self):
        return self._inner.input_shardings

    @property
    def output_shardings(self):
        return self._inner.output_shardings

    def runtime_executable(self):
        outer = self
        real_exe = self._inner.runtime_executable()
        assert real_exe is not None

        class _GatedExe:
            def hlo_modules(self):
                outer.module_reads += 1
                if not outer._gate_walk:
                    if outer.module_reads >= 2:
                        outer._duplicate.set()
                    outer._entered.set()
                    outer._release.wait(timeout=10.0)
                    if outer._fail_once and outer.module_reads == 1:
                        raise KeyboardInterrupt("simulated interrupt")
                mods = real_exe.hlo_modules()
                if not outer._gate_walk:
                    return mods
                return tuple(_GatedNative(mod, outer._entered, outer._duplicate, outer._release,
                                          outer.walk_reads)
                             for mod in mods)

        return _GatedExe()


def test_modules_held_coalesces_concurrent_reads_and_blocks_post_exit_writes():
    """Concurrent readers of one executable coalesce onto one `compiled_modules`/`walked_module` call,
    interrupts settle the shared `Produced` handle so waiters wake and later reads retry cleanly, and
    workers completing after `modules_held()` exits never repopulate the closed scope."""
    import concurrent.futures
    import contextvars
    import gc
    import threading
    import weakref

    compiled = jax.jit(lambda x: x * 2).lower(jnp.ones(4)).compile()

    def _run_concurrent(reader, *, gate_walk: bool) -> tuple:
        entered, duplicate, release, second_started = (threading.Event() for _ in range(4))
        gated = _GatedCompiled(compiled, entered=entered, duplicate=duplicate, release=release,
                               gate_walk=gate_walk)

        def second_call():
            second_started.set()
            return reader(gated)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first_fut = pool.submit(contextvars.copy_context().run, reader, gated)
            assert entered.wait(timeout=5.0)
            second_fut = pool.submit(contextvars.copy_context().run, second_call)
            assert second_started.wait(timeout=5.0)
            duplicate.wait(timeout=0.05)
            release.set()
            return gated, first_fut.result(), second_fut.result()

    with hlo.modules_held():
        mod_gated, m1, m2 = _run_concurrent(hlo.compiled_modules, gate_walk=False)
        assert m1 and m1 is m2 and mod_gated.module_reads == 1
        walk_gated, w1, w2 = _run_concurrent(hlo.walked_module, gate_walk=True)
        assert w1 is not None and w1 is w2 and walk_gated.walk_reads[0] == 1
        # Producer interrupt wakes waiting readers and clears in-flight state so a retry succeeds.
        f_en, f_dup, f_rel = (threading.Event() for _ in range(3))
        fail_gated = _GatedCompiled(compiled, entered=f_en, duplicate=f_dup, release=f_rel,
                                    gate_walk=False, fail_once=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(contextvars.copy_context().run, hlo.compiled_modules, fail_gated)
            assert f_en.wait(timeout=5.0)
            fail_gated.watch_second.set()
            f2 = pool.submit(contextvars.copy_context().run, hlo.compiled_modules, fail_gated)
            assert fail_gated.second_joined.wait(timeout=5.0)
            f_rel.set()
            with pytest.raises(KeyboardInterrupt):
                f1.result()
            with pytest.raises(KeyboardInterrupt):
                f2.result()
        assert hlo.compiled_modules(fail_gated) and fail_gated.module_reads == 2

    late_entered, late_dup, late_release = threading.Event(), threading.Event(), threading.Event()
    late_gated: _GatedCompiled | None = _GatedCompiled(
        compiled, entered=late_entered, duplicate=late_dup, release=late_release, gate_walk=True)
    late_mod_entered, late_mod_dup, late_mod_release = (
        threading.Event(), threading.Event(), threading.Event())
    late_mod_gated: _GatedCompiled | None = _GatedCompiled(
        compiled, entered=late_mod_entered, duplicate=late_mod_dup, release=late_mod_release, gate_walk=False)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        with hlo.modules_held():
            late_walk_ctx = contextvars.copy_context()
            late_mod_ctx = contextvars.copy_context()
            late_after_ctx = contextvars.copy_context()
            fut_late = pool.submit(late_walk_ctx.run, hlo.walked_module, late_gated)
            fut_late_mod = pool.submit(late_mod_ctx.run, hlo.compiled_modules, late_mod_gated)
            assert late_entered.wait(timeout=5.0) and late_mod_entered.wait(timeout=5.0)
        late_release.set()
        late_mod_release.set()
        late_walk, late_mods = fut_late.result(), fut_late_mod.result()
    assert late_walk is not None and late_mods
    late_walk_ref = weakref.ref(late_walk)
    late_exe_ref, late_mod_exe_ref = weakref.ref(late_gated), weakref.ref(late_mod_gated)
    del late_walk, late_mods, late_gated, late_mod_gated, fut_late, fut_late_mod
    gc.collect()
    assert late_walk_ref() is None and late_exe_ref() is None and late_mod_exe_ref() is None
    after_m1 = late_after_ctx.run(hlo.compiled_modules, compiled)
    after_m2 = late_after_ctx.run(hlo.compiled_modules, compiled)
    assert after_m1 and after_m1 is not after_m2
    after_w1 = late_after_ctx.run(hlo.walked_module, compiled)
    after_w2 = late_after_ctx.run(hlo.walked_module, compiled)
    assert after_w1 is not None and after_w2 is not None and after_w1 is not after_w2
