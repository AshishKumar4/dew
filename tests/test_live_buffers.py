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
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jax import ad_checkpoint
from live_buffers_support import (
    counted,
    descended,
    empty_assignment,
    held,
    instruction_ids,
    module_bytes,
    of,
    read,
    scanned_hidden,
)

from dew._cache import uncached
from dew.nn.kernels.generation import compile_only_gpus
from dew.telemetry import hlo
from dew.training.live_buffers import UNPLACED, LiveBuffer, LiveInterval, live_intervals, peak_live
from dew.training.memory import LiveProfile

FIXTURES = Path(__file__).parent / "fixtures" / "live_buffers"
"""The HLO modules these read, each as XLA's text writes it."""


def _step(x, w):
    return jnp.tanh(x @ w) @ w


def test_a_compiles_peak_holds_its_parameters_and_the_temporaries_it_reads_at_once():
    """tanh(x @ w) @ w: at the second product's peak, x's and w's buffers and the first product's tanh, one
    temporary of a 256 x 256 f32 tile, its rows x's and its columns w's, the temporaries no more than the
    compile's own count of them."""
    tile = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    compiled = jax.jit(_step).lower(tile, tile).compile()
    live = peak_live(compiled)
    assert live is not None
    parameters = [buffer for buffer in live if buffer.kind == "parameter"]
    stated = [(buffer.shape, buffer.dtype, buffer.bytes) for buffer in parameters]
    assert stated == [((256, 256), "f32", 256 * 256 * 4)] * 2
    temporaries = [buffer for buffer in live if buffer.kind == "temporary"]
    assert any(buffer.shape == (256, 256) and buffer.dtype == "f32"
               and buffer.dims == (of((0, 0)), of((1, 1))) for buffer in temporaries), live
    assert sum(buffer.bytes for buffer in temporaries) <= compiled.memory_analysis().temp_size_in_bytes


def test_an_assignment_of_no_buffer_states_no_live_set():
    """A compile XLA stopped before optimizing, its entry arguments alone over its memory limit, states an
    assignment of its arguments' allocations and no buffer: it states no live set, not an empty one."""
    assignment: Any = empty_assignment()
    allocation = assignment.buffer_allocations.add()
    allocation.index, allocation.size = 0, 256 * 256 * 4
    allocation.is_entry_computation_parameter, allocation.parameter_number = True, 0
    module = module_bytes(
        "HloModule stopped\n\nENTRY main {\n  ROOT p0 = f32[256,256]{1,0} parameter(0)\n}\n")

    class Stopped:
        def buffer_assignment(self):
            return assignment.SerializeToString()

        def entry_arguments(self):
            return None

        def runtime_executable(self):
            return self

        def hlo_modules(self):
            return [self]

        def as_serialized_hlo_module_proto(self):
            return module

    assert peak_live(Stopped()) is None
    assert live_intervals(Stopped()) is None


INTERVALS = (FIXTURES / "intervals.hlo").read_text()


def test_an_interval_shares_memory_only_with_a_buffer_still_live():
    """A heap simulation's events: an output in place over a live operand shares its memory; one placed
    where a freed buffer was is new memory again (XLA's FREE then SHARE_WITH); a heap's pages each hold their
    own buffers of one trace; an allocation simulated per computation has a trace each, positions from 0 in
    each; a share of a share, freed or not, lies in the first's memory; XLA's count of a peak charges a share
    of a live buffer nothing and a buffer of no bytes never. An allocation is complete where its every array
    is simulated: an array placed unsimulated leaves it incomplete, a tuple's index table placed past its
    heap (sm90's gemm fusions' tuples) does not."""
    module = module_bytes(INTERVALS)
    defined = instruction_ids(module)
    assignment: Any = empty_assignment()
    ids = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "p": 6, "z": 7, "t": 8}
    sizes = {"z": 0, "t": 16}
    for name, buffer in ids.items():
        logical = assignment.logical_buffers.add(id=buffer, size=sizes.get(name, 16))
        logical.defined_at.instruction_id = defined[name].id
    table = hlo.pool().FindEnumTypeByName("xla.PrimitiveType").values_by_name["TUPLE"].number
    # p is placed in the second page unsimulated, as XLA places a reused heap's; t, a tuple's index table,
    # in the first past its heap.
    for index, names in enumerate(("abzt", "cdep")):
        allocation = assignment.buffer_allocations.add(index=index, size=32)
        for name in names:
            allocation.assigned.add(logical_buffer_id=ids[name], size=sizes.get(name, 16),
                                    element_type=table if name == "t" else 0)
    alloc, free, share = 0, 1, 2
    events = [(alloc, "a", None), (alloc, "c", None), (free, "a", None), (share, "b", "a"), (share, "d", "c"),
              (free, "c", None), (free, "d", None), (share, "e", "d"), (free, "e", None), (free, "b", None),
              (alloc, "z", None), (free, "z", None)]
    for allocation, steps in ((0, events), (1, events), (0, [(alloc, "a", None), (free, "a", None)])):
        trace = assignment.heap_simulator_traces.add(buffer_allocation_index=allocation,
                                                     whole_module_simulation=steps is events)
        for kind, name, shared in steps:
            trace.events.add(kind=kind, buffer_id=ids[name],
                             share_with_canonical_id=ids[shared] if shared else 0)
    found = read(assignment, module).intervals()
    assert sorted((each.instruction, each.allocation, each.trace, each.start, each.end, each.storage)
                  for each in found) == [("a", 0, 0, 0, 2, 1), ("a", 0, 2, 0, 1, 1), ("b", 0, 0, 3, 9, 1),
                                         ("c", 1, 1, 1, 5, 3), ("d", 1, 1, 4, 6, 3), ("e", 1, 1, 7, 8, 3),
                                         ("z", 0, 0, 10, 11, 7)]
    assert {each.names for each in found if each.instruction == "a"} == {("first",)}
    assert {(each.trace, each.whole, each.complete) for each in found} == {(0, True, True), (1, True, False),
                                                                          (2, False, True)}
    page = [each for each in found if each.trace == 0]
    # b in a's freed memory holds it anew; d in c's live memory holds none.
    assert [held(page, at) for at in range(10)] == [16, 16, 0, 16, 16, 16, 16, 16, 16, 0]
    other = [each for each in found if each.trace == 1]
    assert [held(other, at) for at in range(10)] == [0, 16, 16, 16, 16, 16, 0, 16, 0, 0]
    assert {each.instruction for each in found if not each.charged} == {"d", "z"}
    assert [counted(other, at) for at in range(10)] == [0, 16, 16, 16, 16, 0, 0, 16, 0, 0]


FUSED = (FIXTURES / "fused.hlo").read_text()


def test_a_fusions_output_is_named_by_what_makes_it_where_it_has_no_name():
    """XLA's own fusions carry no op_name; each output of one is named by the instruction inside that makes
    it (a gemm's fusion, its cuBLAS call and its workspace); a fusion named itself keeps its own."""
    module = module_bytes(FUSED)
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=24)
    peak = assignment.peak_buffers.add(index=0)
    for buffer_id, (name, index) in enumerate((("f", [0]), ("f", [1]), ("g", []))):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=8)
        buffer.defined_at.instruction_id = defined[name].id
        buffer.defined_at.shape_index.extend(index)
        peak.logical_buffer_ids.append(buffer_id)
    assert [(each.op_name, each.names) for each in read(assignment, module).live()] == [
        ("jit(f)/neg", ()), ("jit(f)/exp", ("grown",)), ("jit(f)/own", ())]


def test_a_fusion_of_no_name_reads_a_value_as_each_op_its_computation_names():
    """A fusion carrying no op_name of its own reads its operand as each op its fused computation names
    (here a negate and an exponential), at its place in the trace, and a named fusion as itself: no read
    goes untold of its phase, which the forward's last read of a value is priced by (train 1406)."""
    module = module_bytes(FUSED)
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = defined["a"].id
    assert read(assignment, module).used(0, {("e", "f"): 1, ("e", "g"): 2}) == (
        (1, "jit(f)/exp"), (1, "jit(f)/neg"), (2, "jit(f)/own"))


def test_a_fusion_within_a_fusion_reads_a_value_as_the_ops_it_fuses():
    """A fusion of no name whose computation fuses another of no name (XLA's nested GEMM fusions) reads its
    operand as the ops the inner one names (review)."""
    module = module_bytes((FIXTURES / "nested.hlo").read_text())
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = defined["a"].id
    assert read(assignment, module).used(0, {("e", "f"): 1}) == ((1, "jit(f)/jvp(g)/neg"),)


@pytest.mark.parametrize(("operand", "expected"), [("x", ""), ("y", "jit(f)/transpose(jvp(g))/neg")])
def test_a_fusion_reads_each_operand_as_the_ops_reading_it(operand, expected):
    """A fusion of no name over two operands, a backward's named op reading the second alone and an unnamed
    product within reading both: the second reads as that op, and the first, which no named op reads, as
    a read no phase is told of, not as the backward's (train 1427)."""
    module = module_bytes((FIXTURES / "operands.hlo").read_text())
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = defined[operand].id
    assert read(assignment, module).used(0, {("e", "f"): 1}) == ((1, expected),)


@pytest.mark.parametrize(("fixture", "operand", "expected"), [
    ("converging", "a", ("jit(f)/sin", "jit(f)/transpose(jvp(g))/neg")),
    ("forwarded", "a", ("jit(f)/jvp(g)/exp",)),
    ("returned", "a", ("jit(f)/jvp(g)/exp",)),
    ("named_view", "a", ("jit(f)/jvp(g)/reshape", "jit(f)/transpose(jvp(g))/exp")),
    ("named_root", "a", ("jit(f)/transpose(jvp(g))/transpose",)),
    ("named_getter", "x", ("jit(f)/transpose(jvp(g))/get",)),
    ("named_getter", "y", ()),
    ("named_nested", "a", ("jit(f)/jvp(g)/reshape", "jit(f)/transpose(jvp(g))/exp")),
    ("slots", "x", ("jit(f)/sin",)),
    ("slots", "y", ("jit(f)/transpose(jvp(g))/neg",)),
], ids=["converging-views", "nested-result", "nested-parameter", "named-view", "named-root",
        "named-getter-slot-0", "named-getter-slot-1", "named-nested", "tuple-slot-0",
        "tuple-slot-1"])
def test_a_fusion_reads_a_value_as_the_ops_its_paths_reach(fixture, operand, expected):
    """A fusion of no name reads a value as the named ops each path from its operand slots reaches: one
    value reaching two slots, directly and through a view, as both slots' ops; a nested fusion returning
    it unchanged (a view of its parameter, or the parameter itself), as the op reading the nested result;
    one packed into a tuple, as the ops reading its own slot alone (train 1427's review); one through a view
    XLA kept a forward's name on, as that view and the backward op reading it (train 1437's P0); one a named
    view returns from the scheduled fusion, as that view's op alone, no read unknown besides, as is one a
    named getter of its slot returns, the other slot read by none (its review); one a nested fusion of a
    forward's name returns, as that name and the backward op reading its result (train 1444's P0)."""
    module = module_bytes((FIXTURES / f"{fixture}.hlo").read_text())
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = defined[operand].id
    assert read(assignment, module).used(0, {("e", "f"): 1}) == tuple((1, name) for name in expected)



@pytest.mark.parametrize(("scheduled", "at"), [(True, 0), (False, UNPLACED)],
                         ids=["scheduled", "unscheduled"])
def test_a_reader_the_trace_places_no_buffer_for_reads_through_it_only_where_it_passes_the_value_on(
        scheduled, at):
    """A value a view passes on to a backward's op that has an event, and a forward's op reads with none
    (its output past the simulated heap, as a live-out gradient's fusion writes): the view's reader reads it
    at its position, and the forward's op where its schedule runs it, just before the next op the trace
    places, or at no position stated where the module states no schedule; not as a view whose readers read
    it through it (train 1497's F2: its read dropped, the value read as the backward's alone)."""
    text = (FIXTURES / "unsimulated.hlo").read_text()
    if scheduled:
        text = text.replace("HloModule m,", "HloModule m, is_scheduled=true,")
    module = module_bytes(text)
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = instruction_ids(module, "e")["a"].id
    assert read(assignment, module).used(0, {("e", "f"): 1}) == tuple(sorted(
        ((at, "jit(f)/jvp(g)/neg"), (1, "jit(f)/transpose(jvp(g))/exp"))))


@pytest.mark.parametrize(("fixture", "reader"), [("freed_read", "jit(f)/jvp(g)/neg"),
                                                 ("copied_read", "jit(f)/jvp(g)/copy")],
                         ids=["negated", "copied"])
def test_a_read_its_schedule_places_after_its_operand_is_freed_is_held_to_the_free(fixture, reader):
    """A value its last reader, an op of no event (its output past the heap: a negation, a copy), reads
    before the trace frees it and the next op the trace places allocates: the read lies at the value's
    FREE, within its interval, where placed at that next op it fell past it and the value read as no
    forward's; a copy is that reader, not a view whose own readers' events, past the value's FREE, would
    read it (reviews of train 1497's F2)."""
    module = module_bytes((FIXTURES / f"{fixture}.hlo").read_text())
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    allocation = assignment.buffer_allocations.add(index=0, size=16)
    for buffer, name in enumerate(("a", "f" if fixture == "freed_read" else "b")):
        logical = assignment.logical_buffers.add(id=buffer, size=8)
        logical.defined_at.instruction_id = defined[name].id
        allocation.assigned.add(logical_buffer_id=buffer, size=8)
    trace = assignment.heap_simulator_traces.add(buffer_allocation_index=0, whole_module_simulation=True)
    later = "f" if fixture == "freed_read" else "b"
    for kind, buffer, name in ((0, 0, "a"), (1, 0, "a"), (0, 1, later)):
        trace.events.add(kind=kind, buffer_id=buffer, computation_name="e", instruction_name=name)
    (made,) = [each for each in read(assignment, module).intervals() if each.instruction == "a"]
    assert (made.start, made.end, made.uses) == (0, 1, ((1, reader),))


def test_a_forward_read_of_no_event_ahead_of_the_backward_holds_its_residual_through_it():
    """A forward's value, a forward's buffer made after it, then its read by a forward op of no event and by
    the backward's first op: the eventless read lies just before the backward's buffer, a forward's read,
    so a rung recomputing the value holds it through that read (`until` 2), where read at the backward's
    own position it was taken as the backward's and the value cut to its making (review of train 1497's
    F2)."""
    module = module_bytes((FIXTURES / "inferred_forward.hlo").read_text())
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    allocation = assignment.buffer_allocations.add(index=0, size=24)
    names = ("a", "x", "b")
    for buffer, name in enumerate(names):
        logical = assignment.logical_buffers.add(id=buffer, size=8)
        logical.defined_at.instruction_id = defined[name].id
        allocation.assigned.add(logical_buffer_id=buffer, size=8)
    trace = assignment.heap_simulator_traces.add(buffer_allocation_index=0, whole_module_simulation=True)
    # Each made in schedule order, then each freed: a, x and b all live at once.
    for kind in (0, 1):
        for buffer, name in enumerate(names):
            trace.events.add(kind=kind, buffer_id=buffer, computation_name="e", instruction_name=name)
    intervals = read(assignment, module).intervals()
    (made,) = [each for each in intervals if each.instruction == "a"]
    assert made.uses == ((1, "jit(f)/jvp(g)/neg"), (2, "jit(f)/transpose(jvp(g))/exp"))
    profile = LiveProfile.of(intervals, frozenset())
    assert profile is not None
    (held,) = [each for each in profile.held if each.buffer == made.buffer]
    assert held.residual and held.until == 2


def test_a_value_a_named_nested_fusion_returns_to_a_backward_is_a_residual():
    """A forward's value its scheduled fusion's backward op reads through a nested fusion of the forward's
    name, read off the compile's buffers, is a residual: live into the backward by that read, though freed
    as the backward's first buffer is made (train 1444's P0)."""
    module = module_bytes((FIXTURES / "named_nested.hlo").read_text())
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=8)
    buffer = assignment.logical_buffers.add(id=0, size=8)
    buffer.defined_at.instruction_id = instruction_ids(module, "e")["a"].id
    uses = read(assignment, module).used(0, {("e", "f"): 1})

    def interval(start, end, buffer, op_name, uses=()):
        return LiveInterval(bytes=8, shape=(2,), dtype="f32", kind="temporary", instruction=f"i{buffer}",
                            op_name=op_name, source="", allocation=0, trace=0, timeline=0, uses=uses,
                            whole=True, complete=True, start=start, end=end, buffer=buffer, storage=buffer,
                            charged=True)

    profile = LiveProfile.of((interval(0, 2, 0, "jit(f)/jvp(g)/sin", uses),
                              interval(2, 3, 1, "jit(f)/transpose(jvp(g))/exp")), frozenset())
    assert profile is not None
    assert [held.residual for held in profile.held] == [True, False]

GOTTEN = (FIXTURES / "gotten.hlo").read_text()


def test_a_fusion_output_a_named_getter_selects_keeps_the_getters_name():
    """A fusion's output its root selects through a get-tuple-element named by a checkpoint is named by that
    getter, though the unnamed tuple it reads is what makes it; its sibling, through an unnamed getter, takes
    no name, and each keeps the op_name of the instruction making it."""
    module = module_bytes(GOTTEN)
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=16)
    peak = assignment.peak_buffers.add(index=0)
    for buffer_id, index in enumerate(([0], [1])):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=8)
        buffer.defined_at.instruction_id = defined["f"].id
        buffer.defined_at.shape_index.extend(index)
        peak.logical_buffer_ids.append(buffer_id)
    assert [(each.op_name, each.names) for each in read(assignment, module).live()] == [
        ("jit(f)/neg", ()), ("jit(f)/exp", ("kept",))]


TUPLED = (FIXTURES / "tupled.hlo").read_text()


@pytest.mark.parametrize(("call", "solved"), [("pair", False), ("__cublas$triangularSolve", True)])
def test_a_tuple_makers_name_is_its_result_alone_not_its_workspace(call, solved):
    """Dew's decoder: a gemm fusion's root is its cuBLAS call, a tuple of its result and its 32 MiB
    workspace, named by the checkpoint its dot is in. The name is the result's alone (the call's first
    element); the workspace keeps the op_name and takes no name, and says so (its role), apart from an
    unnamed value, which a memory planner frees none of by recomputing (`dew.training.memory.LiveSet`). A
    triangular solve's call lays out its result and its temp bytes alike (`triangular_solve_rewriter.cc`); a
    call of a target the pinned XLA makes no cuBLAS call of names none of its tuple and states no scratch."""
    module = module_bytes(TUPLED.replace("CALL", call))
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=2 * 33554432 + 16)
    peak = assignment.peak_buffers.add(index=0)
    made = (("f", [0], 2097152), ("f", [1], 33554432), ("g", [0], 8), ("g", [1], 2))
    for buffer_id, (name, index, size) in enumerate(made):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=size)
        buffer.defined_at.instruction_id = defined[name].id
        buffer.defined_at.shape_index.extend(index)
        peak.logical_buffer_ids.append(buffer_id)
    live = read(assignment, module).live()
    assert [(each.shape, each.op_name, each.names, each.role) for each in live] == [
        ((8192, 64), "jit(f)/down_proj/dot_general", ("down_proj",), ""),
        ((33554432,), "jit(f)/down_proj/dot_general", (), "workspace"),
        ((2,), "jit(f)/pair", ("paired",) if solved else (), ""),
        ((2,), "jit(f)/pair", (), "workspace" if solved else "")]


DIRECT = (FIXTURES / "direct.hlo").read_text()


@pytest.mark.parametrize(("call", "named"), [("__cublas$lt$matmul", True), ("pair", False)])
def test_a_tuple_call_outside_a_fusion_names_its_result_alone(call, named):
    """A custom call the module's entry makes directly, not a fusion's root, defines its tuple's elements
    itself: its checkpoint name names a cuBLAS call's result alone, its scratch a workspace no name names,
    and an unknown call's elements none (train 1366's review F6)."""
    module = module_bytes(DIRECT.replace("CALL", call))
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=64 * 32 * 4 + 1024)
    peak = assignment.peak_buffers.add(index=0)
    for buffer_id, (index, size) in enumerate((([0], 64 * 32 * 4), ([1], 1024))):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=size)
        buffer.defined_at.instruction_id = defined["c"].id
        buffer.defined_at.shape_index.extend(index)
        peak.logical_buffer_ids.append(buffer_id)
    live = read(assignment, module).live()
    assert [(each.names, each.role) for each in live] == [
        (("down_proj",) if named else (), ""), ((), "workspace" if named else "")]


def _saved_hidden(step) -> tuple[LiveBuffer, ...]:
    """The buffers live at the peak of `step`'s weight gradient, checkpointed saving the "hidden" residual
    alone, over 2048 rows of 256."""
    saved = jax.checkpoint(step, policy=jax.checkpoint_policies.save_only_these_names("hidden"))
    rows = jax.ShapeDtypeStruct((2048, 256), jnp.float32)
    weight = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    live = peak_live(jax.jit(jax.grad(saved, argnums=1)).lower(rows, weight).compile())
    assert live is not None
    return live


def test_a_residual_a_policy_saves_is_named_by_its_checkpoint_name():
    """sin(tanh(x @ w))'s gradient in w under a policy saving the residual named "hidden" alone: the
    backward reads the saved tanh beside the cotangent it forms from it, the rows' widest buffers, so at its
    peak the residual is live, its buffer named as `checkpoint_name` named it; each parameter's buffer
    states its entry parameter's number."""
    def step(x, w):
        hidden = ad_checkpoint.checkpoint_name(jnp.tanh(x @ w), "hidden")
        return jnp.sum(jnp.sin(hidden))

    live = _saved_hidden(step)
    assert {buffer.names for buffer in live if buffer.names} == {("hidden",)}
    assert sorted(buffer.parameter for buffer in live if buffer.kind == "parameter") == [0, 1]


@pytest.mark.parametrize("generation", ["sm80", "sm90"])
def test_a_gpu_compiles_scan_stack_is_one_stack_in_each_buffer_holding_it(generation):
    """A scan saving its named residual, its gradient compiled anew by XLA:GPU for a compile-only device of
    `generation` (sm90's: the stack written by an async dynamic-update-slice fusion, its index table of a
    gemm fusion's tuple past the heap): every buffer holding the stack, the zeros, each step's write and the
    loop's value, is the one stack the loop writes alone, and every array of each allocation is simulated
    (rows 14089 and 14091's sm90 twins)."""
    devices = compile_only_gpus(generation, 1, 80 << 30)
    sharding = jax.sharding.NamedSharding(jax.sharding.Mesh(devices, ("x",)), jax.sharding.PartitionSpec())
    rows = jax.ShapeDtypeStruct((16, 512, 256), jnp.float32, sharding=sharding)
    weight = jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=sharding)
    with uncached():
        intervals = live_intervals(jax.jit(jax.grad(scanned_hidden, argnums=1)).lower(rows, weight).compile())
    assert intervals and all(each.complete for each in intervals)
    stacked = [each for each in intervals if each.shape == (16, 512, 256) and each.kind != "parameter"]
    assert len({each.instruction for each in stacked}) > 1
    assert len({each.stack for each in stacked}) == 1 and stacked[0].stack is not None


_LOOP = (FIXTURES / "loop.hlo").read_text()
"""A loop of seven state elements, `STEPS` its trip count (`_loop_names`)."""


_STATED = ('backend_config={"known_trip_count":{"n":"STEPS"},"known_init_step":{"init":"0","step":"1"},'
           '"known_induction_variable":{"tuple_index":"7"}}')
"""The loop's config in `_LOOP`, its trip count `STEPS`."""


def _loop_names(steps: int, config: str = _STATED) -> dict[str, tuple[str, ...]]:
    """The names `Assignment.live` gives each loop state element's buffer of `_LOOP` run for `steps` steps
    under `config`, by the instruction defining it, each buffer at the loop's output too and all live at one
    peak."""
    module = module_bytes(_LOOP.replace(_STATED, config).replace("STEPS", str(steps)))
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=512)
    peak = assignment.peak_buffers.add(index=0)
    for element, name in (*enumerate(("zeros", "ones", "populated", "filled", "spread", "blank", "tardy")),
                          (8, "viewed"), (9, "fused"), (10, "called")):
        buffer = assignment.logical_buffers.add(id=element, size=32)
        buffer.defined_at.instruction_id = defined[name].id
        alias = assignment.buffer_aliases.add(source_buffer_id=element)
        alias.location.instruction_id = defined["loop"].id
        alias.location.shape_index.append(element)
        peak.logical_buffer_ids.append(element)
    return {buffer.instruction: buffer.names for buffer in read(assignment, module).live()}


def test_a_stack_is_scoped_by_its_row_however_it_is_assigned():
    """A viewed stack's buffer, whether its initial broadcast's aliased to the loop's element or the loop's
    own element, is made by the row its body writes, in the row's rung scope, not by the broadcast or the
    loop (train 1474's P-F3)."""
    text = _LOOP.replace("STEPS", "4")
    module = module_bytes(text)
    defined = instruction_ids(module, "e")
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=32)
    peak = assignment.peak_buffers.add(index=0)
    buffer = assignment.logical_buffers.add(id=0, size=32)
    buffer.defined_at.instruction_id = defined["viewed"].id
    alias = assignment.buffer_aliases.add(source_buffer_id=0)
    alias.location.instruction_id = defined["loop"].id
    alias.location.shape_index.append(8)
    peak.logical_buffer_ids.append(0)
    [aliased] = read(assignment, module).live()
    assert (aliased.names, aliased.op_name) == (("viewed",), "jit(f)/jvp(g)/dew_rung/seen")
    assert _defined_at_loop(text, (8,)) == {("viewed",): "jit(f)/jvp(g)/dew_rung/seen"}


_VIEWED_OUTSIDE = (("  flat = f32[4,2]{1,0} parameter(0)\n  stack = f32[4,1,2]{2,1,0} bitcast(flat)",
                    "  stack = f32[4,1,2]{2,1,0} parameter(0)"),
                   ("fusion(flat, seen, i)", "fusion(wide, seen, i)"),
                   ("  stacked = ", "  wide = f32[4,1,2]{2,1,0} bitcast(flat)\n  stacked = "))
"""The fixture's viewed stack with its bitcast moved out of the write's fusion, into the loop's body."""


def _defined_at_loop(text: str, elements: tuple[int, ...]) -> dict[tuple[str, ...], str]:
    """The names and ops `Assignment.live` gives the buffers the loop of `text` itself defines at
    `elements`, all live at one peak."""
    module = module_bytes(text)
    loop = instruction_ids(module, "e")["loop"]
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=32 * len(elements))
    peak = assignment.peak_buffers.add(index=0)
    for buffer_id, element in enumerate(elements):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=32)
        buffer.defined_at.instruction_id = loop.id
        buffer.defined_at.shape_index.append(element)
        peak.logical_buffer_ids.append(buffer_id)
    return {buffer.names: buffer.op_name for buffer in read(assignment, module).live()}


@pytest.mark.parametrize("outside", [False, True], ids=["bitcast-in-fusion", "bitcast-in-body"])
def test_a_stack_defined_at_its_loop_is_named_by_the_row_its_body_writes(outside):
    """A scan's stack whose buffer the loop itself defines (its state past the loop, assigned apart from its
    initial element's) is named by the row its body writes, as an aliased one is, fused or viewed through
    bitcasts, in its write's fusion or in the loop's body, and made by the row's op (row 12463: a scanned
    decoder's stacks read unnamed at a cold 4B start's peak, and as the loop's op, outside every rung's
    scope)."""
    text = _LOOP.replace("STEPS", "4")
    for old, moved in _VIEWED_OUTSIDE if outside else ():
        assert old in text
        text = text.replace(old, moved)
    live = _defined_at_loop(text, (0, 8))
    assert sorted(live) == [("hidden",), ("viewed",)]
    # Its op the row's, in its rung's scope, not the loop's.
    assert live[("hidden",)] == "jit(f)/jvp(g)/dew_rung/hidden"


def test_a_stack_written_at_a_copy_of_its_counter_is_named_by_the_row_its_body_writes():
    """A scan's stack its body writes at a copy of the loop's counter, as XLA:GPU's scan writes its forward's
    stacks, is named and scoped by the row it writes, as one written at the counter itself is (a 4B start's
    26.7 GiB of them read unnamed, outside every rung's scope, so no remat was priced to free them)."""
    text = _LOOP.replace("STEPS", "4")
    written = "  written = f32[4,2]{1,0} fusion(stack, hidden, i)"
    assert written in text
    copied = "  copied = s32[] copy(i)\n" + written.replace("hidden, i)", "hidden, copied)")
    text = text.replace(written, copied)
    assert _defined_at_loop(text, (0,)) == {("hidden",): "jit(f)/jvp(g)/dew_rung/hidden"}


@pytest.mark.parametrize("view", ["bitcast", "fused-parameter", "getter"])
def test_a_value_its_maker_leaves_unnamed_is_named_by_the_views_that_move_no_byte(view):
    """A value an opaque call makes, which carries no checkpoint name, is named by the bitcast reading it or
    the fused parameter bound to it that carries one, as XLA names a 4B step's projections on their Mosaic
    and cuBLAS calls' readers alone: read unnamed, a rung keeping them was priced to drop them."""
    named = 'frontend_attributes={checkpoint_name="q_proj"}'
    reader = {"bitcast": f"  ROOT viewed = f32[8]{{0}} bitcast(made), {named}",
              "fused-parameter": "  ROOT viewed = f32[2,4]{1,0} fusion(made), kind=kLoop, calls=negated",
              "getter": f"  ROOT viewed = f32[2,4]{{1,0}} get-tuple-element(made), index=0, {named}"}[view]
    text = "\n".join((
        "HloModule m",
        "",
        "negated {",
        '  bound = f32[2,4]{1,0} parameter(0), frontend_attributes={checkpoint_name="q_proj"}',
        "  ROOT out = f32[2,4]{1,0} negate(bound)",
        "}",
        "",
        "ENTRY e {",
        "  x = f32[2,4]{1,0} parameter(0)",
        ('  made = (f32[2,4]{1,0}, s8[16]{0}) custom-call(x), custom_call_target="opaque", '
         if view == "getter" else '  made = f32[2,4]{1,0} custom-call(x), custom_call_target="opaque", ')
        + 'metadata={op_name="jit(f)/dew_rung/made"}',
        reader,
        "}"))
    module = module_bytes(text)
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=32)
    peak = assignment.peak_buffers.add(index=0)
    buffer = assignment.logical_buffers.add(id=0, size=32)
    buffer.defined_at.instruction_id = instruction_ids(module, "e")["made"].id
    if view == "getter":
        buffer.defined_at.shape_index.append(0)
    peak.logical_buffer_ids.append(0)
    [made] = read(assignment, module).live()
    assert (made.names, made.op_name) == (("q_proj",), "jit(f)/dew_rung/made")


def test_a_stack_written_from_a_kept_call_is_named_by_its_nearest_name_and_made_by_its_scoped_producer():
    """A scan's stack the loop defines, its row a call XLA kept returning a call that names it ("outer")
    around a producer naming it otherwise ("inner"), is named by the nearest name, and made by the first op
    stating one, the producer's in its rung's scope, where the calls state none (review of row 12463)."""
    nested = "\n".join((
        "inner_calling {",
        '  ROOT value = f32[2]{0} constant({13, 14}), frontend_attributes={checkpoint_name="inner"}, '
        'metadata={op_name="jit(f)/jvp(g)/dew_rung/inner"}',
        "}",
        "",
        "calling {",
        '  value = f32[2]{0} call(), to_apply=inner_calling, frontend_attributes={checkpoint_name="outer"}',
        "  ROOT both = (f32[2]{0}) tuple(value)",
        "}"))
    text = _LOOP.replace("STEPS", "4")
    start = text.index("calling {")
    text = text[:start] + nested + text[text.index("\n}\n", start) + 2:]
    assert _defined_at_loop(text, (10,)) == {("outer",): "jit(f)/jvp(g)/dew_rung/inner"}


@pytest.mark.parametrize(("steps", "affine", "expected"),
                         [(4, True, ("next",)), (0, True, ()), (4, False, ("next",))],
                         ids=["runs", "runs-no-step", "runs-no-affine-counter"])
def test_a_loops_result_is_named_by_its_body_only_where_the_loop_runs(steps, affine, expected):
    """A loop's result element whose body names the value it returns is that name's where its loop is
    stated to run, whether or not XLA states its counter's start and stride (its annotator's count of a
    counter from -1), and none where it runs no step, its initial value held (review of row 12463)."""
    named = '  next = s32[] add(i, one), frontend_attributes={checkpoint_name="next"}'
    text = _LOOP.replace("STEPS", str(steps)).replace("  next = s32[] add(i, one)", named)
    if not affine:
        stated = '"known_init_step":{"init":"0","step":"1"},'
        assert stated in text
        text = text.replace(stated, "")
    assert list(_defined_at_loop(text, (7,))) == [expected]


def test_a_loops_state_is_named_only_by_a_scans_whole_stack():
    """A scan's stack, which the loop's steps fill a row each, forwards or backwards, fused or through an
    async fusion, is named by the row it writes (row 13304); a populated matrix whose one row each step
    overwrites is not, nor a filled one written at one row, nor a square turned by a bitcast to another
    layout and a copy back before each write, nor one written at the counter passed through any op (a
    bitcast to a signed type of its width may take it negative), nor a stack whose loop runs fewer steps
    than its rows, nor one of a loop whose config states no trip count; one whose row a fusion writes into
    the stack viewed through bitcasts, as XLA lays a scanned decoder's stacks, is, as is one whose row a
    fusion or a call XLA kept makes, by its maker's name (row 12463)."""
    assert _loop_names(4) == {"zeros": ("hidden",), "ones": ("late",), "populated": (), "filled": (),
                              "spread": (), "blank": (), "tardy": ("deep",), "viewed": ("viewed",),
                              "fused": ("fused",), "called": ("called",)}
    assert _loop_names(2) == {"zeros": (), "ones": (), "populated": (), "filled": (), "spread": (),
                              "blank": (), "tardy": (), "viewed": (), "fused": (), "called": ()}
    # A config XLA's parser holds as an opaque string states no trip count: no stack is named by it.
    assert _loop_names(4, 'backend_config="opaque"') == _loop_names(2)
    assert _loop_names(4, 'backend_config="\\377"') == _loop_names(2)


_ELEMENTS = (*enumerate(("zeros", "ones", "populated", "filled", "spread", "blank", "tardy")), (8, "viewed"),
             (9, "fused"), (10, "called"), (0, "written"), (6, "ended"), (8, "stacked"))
"""Each loop state element of `_LOOP` by an instruction holding its value: the initial element's, or the
body's write into it."""


def _loop_stacks(text: str, elements=_ELEMENTS) -> dict[str, tuple[str, int | None]]:
    """The name and stack `Assignment.live` reads each buffer of `elements` (each a loop state element, or
    several read in order, and an instruction defining a value) of loop module `text` as, by the instruction
    defining it, each aliased to the loop's elements, as XLA's alias analysis holds a loop state's values,
    all live at one peak; a stack by its state element, not the loop's id."""
    module = module_bytes(text)
    defined = {**instruction_ids(module, "body"), **instruction_ids(module, "e")}
    loop = defined["loop"]
    assignment: Any = empty_assignment()
    assignment.buffer_allocations.add(index=0, size=32 * len(elements))
    peak = assignment.peak_buffers.add(index=0)
    for buffer_id, (element, name) in enumerate(elements):
        buffer = assignment.logical_buffers.add(id=buffer_id, size=32)
        buffer.defined_at.instruction_id = defined[name].id
        for each in (element,) if isinstance(element, int) else element:
            alias = assignment.buffer_aliases.add(source_buffer_id=buffer_id)
            alias.location.instruction_id = loop.id
            alias.location.shape_index.append(each)
        peak.logical_buffer_ids.append(buffer_id)
    found = {}
    for buffer in read(assignment, module).live():
        assert buffer.stack is None or buffer.stack[0] == loop.id
        stack = None if buffer.stack is None else buffer.stack[1]
        found[buffer.instruction] = (",".join(buffer.names), stack)
    return found


def test_each_buffer_of_a_stack_its_loop_writes_alone_is_that_stack():
    """A scan's stack is one stack in each buffer holding its values, the zeros before the loop and each
    step's write into them, fused, viewed through bitcasts or run asynchronously (row 12463: a cold 4B
    start's forward held 167 GiB of its stacks' in-loop values, read as no stack, so no remat was priced to
    free them); an element the loop does not write a row a step (overwritten in place, written at a fixed
    row, laid out anew, written at a counter through another op) is none."""
    assert _loop_stacks(_LOOP.replace("STEPS", "4")) == {
        "zeros": ("hidden", 0), "ones": ("late", 1), "populated": ("", None), "filled": ("", None),
        "spread": ("", None), "blank": ("", None), "tardy": ("deep", 6), "viewed": ("viewed", 8),
        "fused": ("fused", 9), "called": ("called", 10), "written": ("hidden", 0), "ended": ("deep", 6),
        "stacked": ("viewed", 8)}


@pytest.mark.parametrize(("where", "read"), [
    ("  over = ", "  peek = f32[1,2]{1,0} dynamic-slice(stack, i, zero), dynamic_slice_sizes={1,2}\n"),
    ("  late = ", "  peek = f32[4,2]{1,0} negate(written)\n"),
    ("  bound = ", ("  first = f32[4,2]{1,0} get-tuple-element(state), index=0\n"
                    "  peek = f32[4,2]{1,0} negate(first)\n")),
], ids=["body-reads-the-stack", "body-reads-its-write", "condition-reads-the-stack"])
def test_a_stack_its_loop_reads_besides_writing_it_is_none(where, read):
    """A loop's element whose rows its body or its condition reads, the state or the step's write into
    it, is needed by the loop's own steps: none of its buffers is a stack a step that saves no row builds
    none of, though it is named by the row it writes all the same."""
    text = _LOOP.replace("STEPS", "4")
    assert where in text
    found = _loop_stacks(text.replace(where, read + where, 1))
    assert (found["zeros"], found["written"]) == (("hidden", None), ("hidden", None))
    assert found["ones"] == ("late", 1)


def test_a_value_aliased_to_a_stack_but_none_of_its_own_is_no_stack():
    """XLA's alias set of a loop's stack can hold a value that is none of the loop's own (a conditional
    returning the stack from one branch and another array from the other): only the stack's own values, its
    zeros, the loop's phis and output and each step's write, are the stack; another is none, whatever its
    alias set (review of row 12463)."""
    found = _loop_stacks(_LOOP.replace("STEPS", "4"), ((0, "zeros"), (0, "fused"), (0, "written")))
    assert (found["zeros"][1], found["written"][1], found["fused"][1]) == (0, 0, None)


def test_a_stack_is_read_as_the_loop_element_its_value_is_whatever_element_is_read_first():
    """A loop's write aliased first to another stack's element and then to its own is its own stack's,
    named as its own row: an alias set can hold two loops' stacks (a conditional returning one scan's
    from one branch and another's from the other; review of row 12463)."""
    found = _loop_stacks(_LOOP.replace("STEPS", "4"), (((1, 0), "written"), ((0, 1), "reversed")))
    assert (found["written"], found["reversed"]) == (("hidden", 0), ("late", 1))


def test_a_stack_whose_zeros_another_op_reads_is_none():
    """A scan's stack whose zeros another op reads besides its loop (a metric of the broadcast) is needed
    past its loop's own reads: none of its buffers is a stack (review of row 12463)."""
    text = _LOOP.replace("STEPS", "4")
    assert "  unit = f32[] constant(1)\n" in text
    found = _loop_stacks(text.replace("  unit = f32[] constant(1)\n",
                                      "  unit = f32[] constant(1)\n  side = f32[4,2]{1,0} negate(zeros)\n"))
    assert (found["zeros"], found["written"]) == (("hidden", None), ("hidden", None))
    assert found["ones"] == ("late", 1)


def test_a_stack_whose_zeros_producer_another_op_reads_whole_is_none():
    """A scan's stack whose zeros are one output of a producer of several, another op reading that
    producer's tuple whole (a call taking it), may be read past its loop's own reads: none of its buffers is
    a stack (review of row 12463)."""
    text = _LOOP.replace("STEPS", "4")
    zeros = "  zeros = f32[4,2]{1,0} broadcast(a), dimensions={}\n"
    assert zeros in text
    paired = ("  pair = (f32[4,2]{1,0}, f32[4,2]{1,0}) fusion(a), kind=kLoop, calls=paired\n"
              "  zeros = f32[4,2]{1,0} get-tuple-element(pair), index=0\n")
    producer = ("paired {\n  value = f32[] parameter(0)\n"
                "  spread = f32[4,2]{1,0} broadcast(value), dimensions={}\n"
                "  ROOT both = (f32[4,2]{1,0}, f32[4,2]{1,0}) tuple(spread, spread)\n}\n\nENTRY e {")
    alone = text.replace(zeros, paired).replace("ENTRY e {", producer)
    assert _loop_stacks(alone, ((0, "zeros"), (0, "written")))["written"] == ("hidden", 0)
    whole = alone.replace(paired, paired + "  read = (f32[4,2]{1,0}, f32[4,2]{1,0}) copy(pair)\n")
    assert _loop_stacks(whole, ((0, "zeros"), (0, "written")))["written"] == ("hidden", None)


def test_a_stack_whose_async_write_passes_it_on_besides_is_none():
    """A stack an async call writes, whose start's operands another op reads through its output besides
    the call's own done, is read past its write: none of its buffers is a stack (review of row 12463)."""
    text = _LOOP.replace("STEPS", "4")
    begun = "  ended = f32[4,2]{1,0} async-done(begun)\n"
    assert begun in text
    found = _loop_stacks(text.replace(begun, begun + (
        "  operands = (f32[4,2]{1,0}, f32[2]{0}, s32[]) get-tuple-element(begun), index=0\n"
        "  peeked = f32[4,2]{1,0} get-tuple-element(operands), index=0\n")))
    assert (found["tardy"], found["ended"]) == (("deep", None), ("deep", None))
    assert found["zeros"] == ("hidden", 0)


def test_a_residual_named_through_reshapes_names_the_buffer_they_bitcast():
    """The saved residual is named after two reshapes, which XLA may fold into a bitcast of the tanh's
    buffer, the reshapes that carried the name gone (row 12898): the tanh's own op is named through them,
    so the buffer live at the gradient's peak is named, once, however XLA lays the reshapes out."""
    def step(x, w):
        hidden = jnp.tanh(x @ w).reshape(2048, 16, 16).reshape(2048 * 16, 16)
        return jnp.sum(jnp.sin(ad_checkpoint.checkpoint_name(hidden, "hidden")))

    live = _saved_hidden(step)
    assert {buffer.names for buffer in live if buffer.names} == {("hidden",)}


def test_a_dot_keeps_its_batch_and_free_dimensions_and_drops_the_contracted():
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[4,8,16] parameter(0)
        w = f32[4,16,32] parameter(1)
        ROOT d = f32[4,8,32] dot(x, w), lhs_batch_dims={0}, rhs_batch_dims={0},
            lhs_contracting_dims={2}, rhs_contracting_dims={1}
      }""")
    assert found["d"] == (of((0, 0), (1, 0)), of((0, 1)), of((1, 2)))


def test_each_elementwise_opcode_keeps_its_operands_dimensions():
    """By HLO's own opcode names (a softmax's "exponential", not "exp"): a name the reader does not know
    leaves every value computed from it unknown."""
    unary = ("exponential", "exponential-minus-one", "log-plus-one", "cosine", "sine", "tanh", "logistic",
             "rsqrt", "sqrt", "negate")
    lines = "\n".join(f"        unary{i} = f32[4,8] {opcode}(x)" for i, opcode in enumerate(unary))
    found = descended(f"""
      HloModule m
      ENTRY e {{
        x = f32[4,8] parameter(0)
{lines}
        held = (f32[4,8]) tuple(unary0)
        barrier = (f32[4,8]) opt-barrier(held)
        b = f32[4,8] get-tuple-element(barrier), index=0
        ROOT out = f32[4,8] add(b, unary{len(unary) - 1})
      }}""")
    for i in range(len(unary)):
        assert found[f"unary{i}"] == (of((0, 0)), of((0, 1))), unary[i]
    assert found["out"] == (of((0, 0)), of((0, 1)))


def test_a_reshape_merges_and_splits_and_a_size_one_dimension_descends_from_none():
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[6,4,5] parameter(0)
        merged = f32[24,5] reshape(x)
        ROOT split = f32[2,3,1,20] reshape(merged)
      }""")
    assert found["merged"] == (of((0, 0), (0, 1)), of((0, 2)))
    assert found["split"] == (of((0, 0), (0, 1)), of((0, 0), (0, 1)), of(), of((0, 0), (0, 1), (0, 2)))


def test_broadcast_transpose_and_reduce_place_and_drop_dimensions():
    found = descended("""
      HloModule m
      add {
        a = f32[] parameter(0)
        b = f32[] parameter(1)
        ROOT s = f32[] add(a, b)
      }
      ENTRY e {
        x = f32[8,16] parameter(0)
        wide = f32[3,8,16] broadcast(x), dimensions={1,2}
        t = f32[16,3,8] transpose(wide), dimensions={2,0,1}
        zero = f32[] constant(0)
        ROOT r = f32[16,8] reduce(t, zero), dimensions={1}, to_apply=add
      }""")
    assert found["wide"] == (of(), of((0, 0)), of((0, 1)))
    assert found["t"] == (of((0, 1)), of(), of((0, 0)))
    assert found["r"] == (of((0, 1)), of((0, 0)))


def test_a_weight_gradient_descends_from_no_row_of_the_batch_it_reads():
    """The gradient of sum((x @ w) ** 2) by w: x's rows contracted away."""
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[64,512] parameter(0)
        w = f32[512,256] parameter(1)
        y = f32[64,256] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={0}
        two = f32[] constant(2)
        twos = f32[64,256] broadcast(two), dimensions={}
        g = f32[64,256] multiply(y, twos)
        ROOT dw = f32[512,256] dot(x, g), lhs_contracting_dims={0}, rhs_contracting_dims={0}
      }""")
    assert found["y"] == (of((0, 0)), of((1, 1)))
    assert found["dw"] == (of((0, 1)), of((1, 1)))


def test_a_while_loop_carries_what_its_body_adds_to_a_fixed_point():
    """The body adds the transpose of its square carry into it, so after a pass each dimension descends from
    both of the carry's axes."""
    found = descended("""
      HloModule m
      body {
        p = (s32[], f32[8,8]) parameter(0)
        i = s32[] get-tuple-element(p), index=0
        c = f32[8,8] get-tuple-element(p), index=1
        t = f32[8,8] transpose(c), dimensions={1,0}
        n = f32[8,8] add(c, t)
        one = s32[] constant(1)
        j = s32[] add(i, one)
        ROOT out = (s32[], f32[8,8]) tuple(j, n)
      }
      cond {
        p = (s32[], f32[8,8]) parameter(0)
        i = s32[] get-tuple-element(p), index=0
        k = s32[] constant(4)
        ROOT less = pred[] compare(i, k), direction=LT
      }
      ENTRY e {
        x = f32[8,8] parameter(0)
        zero = s32[] constant(0)
        init = (s32[], f32[8,8]) tuple(zero, x)
        loop = (s32[], f32[8,8]) while(init), condition=cond, body=body
        ROOT result = f32[8,8] get-tuple-element(loop), index=1
      }""")
    both = of((0, 0), (0, 1))
    assert found["result"] == (both, both)
    assert found["n"] == (both, both)


@pytest.mark.parametrize(("text", "name", "dims"), [
    ("""
      HloModule m
      fused {
        a = f32[8,4] parameter(0)
        ROOT t = f32[4,8] transpose(a), dimensions={1,0}
      }
      ENTRY e {
        x = f32[8,4] parameter(0)
        ROOT f = f32[4,8] fusion(x), kind=kLoop, calls=fused
      }""", "f", ((0, 1), (0, 0))),
    ("""
      HloModule m
      ENTRY e {
        table = f32[100,32] parameter(0)
        ids = s32[16,1] parameter(1)
        ROOT rows = f32[16,32] gather(table, ids), offset_dims={1},
            collapsed_slice_dims={0}, start_index_map={0}, index_vector_dim=1,
            slice_sizes={1,32}
      }""", "rows", ((1, 0), (0, 1)))], ids=["fusion", "gather"])
def test_a_fusion_and_a_gather_read_their_operands_dimensions(text, name, dims):
    """A fusion reads its operands' dimensions through its body; a gather takes its batch from its indices
    and its offsets from its operand."""
    assert descended(text)[name] == tuple(of(dim) for dim in dims)


def test_a_custom_call_states_its_dimensions_or_they_are_unknown():
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[8,16] parameter(0)
        stated = f32[16,8] custom-call(x), custom_call_target="kernel",
            frontend_attributes={output_dims="[[[[0,1]],[[0,0]]]]"}
        ROOT unstated = f32[8,16] custom-call(stated), custom_call_target="other"
      }""")
    assert found["stated"] == (of((0, 1)), of((0, 0)))
    assert found["unstated"] == (None, None)


def test_a_custom_calls_aliased_output_is_its_operands_and_a_null_output_unknown():
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[8,16] parameter(0)
        acc = f32[4] parameter(1)
        called = (f32[16,8], f32[4], f32[32], f32[2]) custom-call(x, acc),
            custom_call_target="kernel",
            output_to_operand_aliasing={{1}: (1, {})},
            frontend_attributes={output_dims="[[[[0,1]],[[0,0]]], null]"}
        ROOT unstated = f32[8,16] custom-call(x), custom_call_target="kernel",
            frontend_attributes={output_dims="[null]"}
      }""")
    assert found["called"] == [(of((0, 1)), of((0, 0))), (of((1, 0)),), (None,), (None,)]
    assert found["unstated"] == (None, None)


def test_iota_and_constants_descend_from_none():
    found = descended("""
      HloModule m
      ENTRY e {
        x = f32[8] parameter(0)
        i = f32[8] iota(), iota_dimension=0
        ROOT s = f32[8] add(x, i)
      }""")
    assert found["i"] == (of(),)
    assert found["s"] == (of((0, 0)),)


def test_dimensions_name_the_calls_arguments_past_the_ones_it_drops():
    """The first argument unused, so pruned from the module: x is the call's argument 1 though it is the
    module's parameter 0."""
    def f(unused, x):
        del unused
        return jnp.tanh(x).sum(axis=1)

    rows = jax.ShapeDtypeStruct((24, 40), jnp.float32)
    live = peak_live(jax.jit(f).lower(rows, rows).compile())
    assert live is not None
    (parameter,) = (buffer for buffer in live if buffer.kind == "parameter")
    assert parameter.dims == (of((1, 0)), of((1, 1)))
    assert any(buffer.dims == (of((1, 0)),) for buffer in live if buffer.kind != "parameter"), live


def test_an_ordered_effects_token_is_no_argument():
    """An ordered callback's token comes first among the module's parameters: x is still the call's
    argument 0."""
    def f(x):
        jax.debug.callback(lambda: None, ordered=True)
        return jnp.tanh(x).sum(axis=1)

    rows = jax.ShapeDtypeStruct((24, 40), jnp.float32)
    live = peak_live(jax.jit(f).lower(rows).compile())
    assert live is not None
    assert (of((0, 0)), of((0, 1))) in [buffer.dims for buffer in live if buffer.kind == "parameter"]
    assert any(buffer.dims == (of((0, 0)),) for buffer in live if buffer.kind != "parameter"), live


def test_each_live_buffer_states_which_dimensions_hold_the_batchs_rows():
    """A step over 64 rows of 512 features: every live dimension of 64 descends from the rows of x (the call's
    argument 2, axis 0) and no other does, the weight gradients among them reading x but holding none of its
    rows."""
    def loss(ws, x):
        for w in ws:
            x = jnp.tanh(x @ w)
        return jnp.sum(x * x)

    w, x = jax.ShapeDtypeStruct((512, 512), jnp.float32), jax.ShapeDtypeStruct((64, 512), jnp.float32)
    live = peak_live(jax.jit(jax.grad(loss)).lower([w, w], x).compile())
    assert live is not None
    rows = (2, 0)
    for buffer in live:
        assert len(buffer.dims) == len(buffer.shape)
        for size, dimension in zip(buffer.shape, buffer.dims, strict=True):
            assert dimension is not None, buffer
            assert (rows in dimension) == (size == 64), buffer
