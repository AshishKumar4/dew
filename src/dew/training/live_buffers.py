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
# Modified by Dew: ported from jax/_src/peak_live.py, read as Dew's own
# (the JAX fork's audit of 2026-11-26, its C01/C02).
"""The buffers a compile holds: those live at the peak of each of its allocations (`peak_live`), and each over
the part of a heap simulation's schedule it lives in (`live_intervals`), each with what made it, the
`checkpoint_name` its value carries and its dimensions' provenance among the call's arguments.

XLA's buffer assignment names them (`BufferAssignmentProto`, its `peak_buffers` and `heap_simulator_traces`);
the compile states its assignment in its memory analysis (XLA:CPU's, and the CUDA plugin's, which serves its
executables' metadata), read here through XLA's own schema (`dew.telemetry.hlo`) beside the compiled module
its buffers are defined in, decoded once (`Assignment`). Rime's PJRT plugin states its compile's memory plan
instead (`rime.plan`), each tensor its memory over one order of steps, read as XLA's (`RimePlan`). What a
buffer is, its name and its provenance, is Dew's reading of that dataflow: a memory planner's policy
(`dew.training.memory.LiveSet`), which JAX states none of.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypedDict

import jax
import jax.numpy as jnp
import rime as _rime
from jax._src import ad_checkpoint

from dew._pool import RIME_PLATFORMS
from dew.nn.kernels.outputs import OUTPUT_DIMS
from dew.telemetry import hlo
from dew.telemetry.instrumentation import array_bytes, call_scratch, element_type, kernel_launch, xla_gemm

if TYPE_CHECKING:
    from rime._rime import RematSpanDict


@dataclasses.dataclass(frozen=True)
class LiveBuffer:
    """A buffer live at the peak of its allocation.

    `bytes` is its size in the buffer assignment, as XLA allocates it; `shape` its dimensions as compiled (a
    device's, after partitioning); `dtype` its element type's XLA name (`f32`, `bf16`); `kind` its
    allocation's: `parameter` (an entry parameter's, aliased with an output or not), `output` or `temporary`.
    `instruction` names the instruction defining it, `op_name` that instruction's (JAX's name stack) and
    `source` its `file:line`. `names` are the `jax.ad_checkpoint.checkpoint_name` names of the value that
    instruction defines where it carries them (a fusion's, its maker's, `_maker`); for a while loop's state
    element an unnamed instruction's buffer holds (XLA's buffer aliases), the names of what the body writes
    into the whole of that element: a scan's stacked output, the residual each step writes a row of
    (`_loop_named`). `parameter` is the entry parameter's number, for a `parameter` buffer. `role` is what it
    is beyond a value the step could recompute: `workspace` for a library call's scratch and
    `inherited` for a scan that updates only part of an incoming stack. `dims` holds the (argument,
    axis) pairs it descends from, each argument by its flat index among the call's (`args_info`'s leaves),
    through the dimension maps of the ops that made it (`provenance`): empty where its size descends from
    none, None where an op on its path states no map (a custom call stating no `output_dims`). `stack` is,
    for a buffer of a scan's stack, the loop writing it and the state element it is (the while's instruction
    id and the element's index), where the loop writes the element a row a step and its body and condition
    read it nowhere else (`_stacked`): each buffer of the element's own values XLA's alias analysis holds
    together (`BufferAssignmentProto.buffer_aliases`), the zeros before the loop, the loop's state, each
    step's write and the loop's output, is that one stack, which a step that saves none of its rows never
    builds; None
    otherwise. `filling` says whether it is one of the values its loop fills the stack through, read by
    nothing but its loop (the zeros, the loop's state, each step's write), beside the loop's output, the
    value what reads the stack past the loop reads.
    """

    bytes: int
    shape: tuple[int, ...]
    dtype: str
    kind: str
    instruction: str
    op_name: str
    source: str
    names: tuple[str, ...] = ()
    parameter: int | None = None
    role: str = ""
    dims: tuple[frozenset[tuple[int, int]] | None, ...] = ()
    stack: tuple[int, int] | None = None
    filling: bool = False

    def scales(self, rows: frozenset[tuple[int, int]]) -> bool | None:
        """A known row dimension suffices even when a kernel leaves another dimension opaque."""
        if any(dimension and dimension & rows for dimension in self.dims):
            return True
        return None if None in self.dims else False


class Fused(NamedTuple):
    """A checkpoint-named value a fusion makes inside its body from a buffer it reads, which no buffer of its
    own holds (`Assignment.made_within`): its name, its bytes as XLA sizes them, the instruction making it
    (one value, however many buffers it reads) and its dimensions' provenance among the call's arguments
    (`provenance`; None where it is no array, or unknown)."""

    name: str
    bytes: int
    maker: str
    dims: tuple[frozenset[tuple[int, int]] | None, ...] | None


UNPLACED = -1
"""A use's position where its trace states none (`LiveInterval.uses`): a reader with no event and none
reading through it."""


@dataclasses.dataclass(frozen=True, kw_only=True)
class LiveInterval(LiveBuffer):
    """A buffer of a compile's allocation over the part of a heap simulation's schedule it lives in.

    Besides `LiveBuffer`'s: `allocation`, the buffer allocation it is assigned to; `trace`, the heap
    simulation that orders it (its index among the assignment's `heap_simulator_traces`): positions compare
    within one trace alone (an allocation simulated per computation has one each, their positions each from 0;
    the pages of one heap each a copy of its one trace, their positions alike). `timeline` is the first trace
    whose events its trace's repeat: a heap's pages share one, their buffers live together at each position,
    and traces of different timelines order their positions apart. `whole` says whether that
    simulation's schedule is the whole module's (XLA:GPU's), a while body's buffers within its loop's span, or
    one computation's. `complete` says whether every array buffer its allocation is assigned lies in one of
    its simulations (a tuple's index table, no array, aside): XLA places some in an allocation unsimulated
    (temporary heaps reused, or combined), so a planner needing all of an allocation's buffers over one
    schedule reads it first. `start` is its first
    position among that simulation's events, `end` the position after its last (the simulation's length for
    one never freed); `buffer` its logical buffer's id; `storage` the logical buffer whose memory it lies in,
    as first allocated: its own where it was allocated, else the one the buffer it shares lies in (XLA's
    `SHARE_WITH`: an in-place output over its operand, or memory reused once freed). The memory a trace
    occupies at a position is each storage some interval covering it lies in, once, at the most of their
    `bytes`. `charged` says whether XLA's count of the allocation's peak charges it, from its start to its end
    (`_charged`): in a complete allocation's one trace, the charged intervals covering its peak position are
    `peak_live`'s buffers of it. `bytes` is its slice of the allocation, as the assignment states it.
    """

    allocation: int
    trace: int
    timeline: int
    uses: tuple[tuple[int, str], ...] = ()
    """The positions of its trace by which each instruction reading the value it holds has run (its last
    event there), each with that instruction's `op_name`: what its value is read by and when, a tuple's
    element through the getter that takes it out, a view's readers through the view; `UNPLACED` where a
    reader's position is stated nowhere."""
    fused: tuple[Fused, ...] = ()
    """The checkpoint-named values the fusions reading it make from it in their bodies (`made_within`),
    sorted: a short convolution XLA fused into its projection's readers, forward and backward alike, values
    no buffer of their own holds here, each of which a rung that saves its name and recomputes this buffer
    makes and holds in its place (row 15547)."""
    whole: bool
    complete: bool
    start: int
    end: int
    buffer: int
    storage: int
    charged: bool


def _stated(executable: jax.stages.Compiled) -> tuple[bytes | None, Callable[[int], int | None] | None]:
    """`executable`'s serialized buffer assignment, None where the backend states none, and the call's
    argument each of its module's entry parameters holds (`Assignment`'s `argument`), None where it states
    no such map: JAX's `Compiled.buffer_assignment()` and `hlo.entry_arguments`."""
    arguments = hlo.entry_arguments(executable)
    if arguments is None:
        return executable.buffer_assignment(), None
    return executable.buffer_assignment(), lambda number: (
        arguments[number] if number < len(arguments) else None)


def assignment_of(executable: jax.stages.Compiled) -> Assignment | RimePlan | None:
    """`executable`'s buffer assignment read beside its compiled module, each decoded once, or its memory plan
    where Rime's PJRT plugin compiled it (`RimePlan`); None where the backend states no assignment (a plugin
    serving no executable metadata) or the compile holds no module (`hlo.compiled_modules`: no executable),
    or one of no buffer: a compile XLA stopped before optimizing, its entry arguments alone over its memory
    limit (`memory.LIMIT_EXIT`), whose allocations are its arguments' sizes and nothing it assigned."""
    if _rime_compiled(executable):
        return RimePlan.of(executable)
    assignment, argument = _stated(executable)
    if assignment is None or not (modules := hlo.compiled_modules(executable)):
        return None
    (module,) = modules
    read = Assignment(assignment, module, argument)
    return read if read.buffers else None


def _rime_compiled(executable: jax.stages.Compiled) -> bool:
    """Whether Rime's PJRT plugin compiled `executable` (`RIME_PLATFORMS`): by the devices its first
    sharding places it on, one program's platform."""
    shardings = jax.tree.leaves((executable.input_shardings, executable.output_shardings))
    return bool(shardings) and next(iter(shardings[0].device_set)).platform in RIME_PLATFORMS


class _Origin(TypedDict):
    name: str | None
    names: list[str]
    source: str | None


class _Lifetime(_Origin):
    """One value written into a storage slot, inclusive of its last use."""

    first: int
    last: int


class _StackLifetime(_Lifetime):
    storage: int
    complete: bool


class _PlannedTensor(_Origin):
    """A tensor of a Rime memory plan (`rime.plan`, format 1), as `RimePlan` reads it."""

    bytes: int
    shape: list[int]
    dtype: str
    kind: str
    number: int | None
    storage: int
    memory_space: str
    in_workspace: bool
    lifetimes: list[_Lifetime]


class _PlannedStep(TypedDict):
    """A Rime step's own producer name and data operands. Structural loop
    summaries, barriers and fill destinations are absent from data reads."""

    data_reads: list[int]
    writes: list[int]
    write_names: list[str | None]


class _PlannedLoop(TypedDict):
    """A loop of a Rime memory plan: its first and last steps and the state tensors it writes a row a turn."""

    stack_lifetimes: list[_StackLifetime]


class _Plan(TypedDict):
    """A Rime memory plan (`rime.plan`, format 1): its temporaries' reservation, steps, tensors and loops."""

    format: int
    temporary_bytes: int
    steps: list[_PlannedStep]
    tensors: list[_PlannedTensor]
    loops: list[_PlannedLoop]


class _Described(TypedDict):
    """`LiveBuffer`'s fields of a planned tensor (`RimePlan.described`)."""

    bytes: int
    shape: tuple[int, ...]
    dtype: str
    kind: str
    instruction: str
    op_name: str
    source: str
    names: tuple[str, ...]
    parameter: int | None
    role: str
    dims: tuple[None, ...]
    stack: tuple[int, int] | None


class RimePlan:
    """A compile of Rime's PJRT plugin read as `Assignment` reads XLA's (`assignment_of`): its memory plan
    (`rime.plan`, read off the executable Rime serializes), each tensor one memory over one flat order of
    steps, a loop's body inline: its bytes, shape, dtype, kind (`parameter` and `output` with the entry
    parameter's and output's number, `temporary`, `workspace` for a library call's scratch), the first and
    last step it lives in, the name stack of the op making it (none for a value Rime's fusion made anew), its
    `checkpoint_name` names and its source;
    each step's reads and writes (a kernel's results, then its scratch); each loop's stacks, a state tensor
    it writes a row a turn; and the temporaries' whole reservation. A view reads its backing tensor, whose
    lifetime Rime extends through every use of the view. Count that storage once. Its dimensions'
    provenance it states none of (`LiveBuffer.dims`: each None), so no buffer of it scales with a
    microbatch's rows by what made it."""

    def __init__(self, plan: _Plan):
        tensors = plan["tensors"]
        self.reserved: int = plan["temporary_bytes"]
        # Views have no allocation of their own. An offloaded residual can be
        # live across the whole backward without occupying device workspace.
        self.buffers = {index: t for index, t in enumerate(tensors)
                        if t["storage"] == index and t["memory_space"] == "device"
                        and (t["in_workspace"] or t["kind"] in ("parameter", "output"))}
        # A later scan can reuse the storage of an earlier one. The stack
        # and producer both belong to the version of the value in that slot.
        self.spans = [(index, life) for index, t in self.buffers.items() for life in t["lifetimes"]]
        self.stacks: dict[tuple[int, int, int], tuple[int, int]] = {}
        self.inherited: set[tuple[int, int, int]] = set()
        for loop, held in enumerate(plan["loops"]):
            for element, life in enumerate(held["stack_lifetimes"]):
                key = life["storage"], life["first"], life["last"]
                if life["complete"]:
                    self.stacks[key] = loop, element
                else:
                    self.inherited.add(key)
        self.readers: dict[int, list[tuple[int, str]]] = {}
        for position, step in enumerate(plan["steps"]):
            # A fused launch can mix forward and reverse consumers. Every
            # result matters, even an unnamed one. Library scratch is no result.
            names = {name or "" for written, name in zip(step["writes"], step["write_names"], strict=True)
                     if tensors[written]["kind"] != "workspace"}
            uses = [(position, name) for name in names or {""}]
            for operand in step["data_reads"]:
                self.readers.setdefault(tensors[operand]["storage"], []).extend(uses)

    @staticmethod
    def of(executable: jax.stages.Compiled) -> RimePlan | None:
        """The plan of `executable` (`rime.plan` of its serialization, as Rime's plugin writes it, a
        compile-only executable's too); None for one of no tensor."""
        from dew.communicators import loaded_program

        native = executable.runtime_executable()
        if native is None:
            return None
        # Rime reads IFRT's binary, without the Python pickle and argument trees
        # jax.experimental.serialize_executable adds for a load in another process.
        serialized = (native.serialize() if loaded_program(executable) is None
                      else native.client.serialize_executable(native))
        read = RimePlan(json.loads(_rime.plan(serialized)))
        return read if read.buffers else None

    def described(self, index: int, life: _Lifetime | None = None) -> _Described:
        """`LiveBuffer`'s fields of tensor `index`: a library call's scratch a temporary of the role
        `workspace`, which a recomputation frees none of."""
        tensor = self.buffers[index]
        origin = life if life is not None else tensor
        kind, role = ("temporary", "workspace") if tensor["kind"] == "workspace" else (tensor["kind"], "")
        stack = None
        if life is not None:
            key = index, life["first"], life["last"]
            if key in self.inherited:
                role = "inherited"
            else:
                stack = self.stacks.get(key)
        return {"bytes": tensor["bytes"], "shape": tuple(tensor["shape"]), "dtype": tensor["dtype"],
                "kind": kind, "instruction": f"tensor {index}", "op_name": origin["name"] or "",
                "source": origin["source"] or "", "names": tuple(origin["names"]),
                "parameter": tensor["number"] if kind == "parameter" else None, "role": role,
                "dims": (None,) * len(tensor["shape"]), "stack": stack}

    def live(self) -> tuple[LiveBuffer, ...]:
        """The tensors at the temporaries' peak (`peak`)."""
        return self.peak()[0]

    def peak(self) -> tuple[tuple[LiveBuffer, ...], dict[str, int]]:
        """The temporaries live at the first step holding the most of them, with every output and parameter,
        each in a memory of its own as XLA's are in allocations of their own; the reservation they lie in,
        past their peak's arrays its unattributed rest (`Assignment.peak`'s fields)."""
        spans: list[RematSpanDict] = [
            {"storage_group": index, "start": life["first"], "end": life["last"] + 1,
             "bytes": self.buffers[index]["bytes"]}
            for index, life in self.spans if self.buffers[index]["in_workspace"]]
        peak = _rime.remat_evaluate_schedule_peak(spans, [], [])
        most, at = peak["peak_bytes"], peak["peak_time"]
        active = {index: life for index, life in self.spans if life["first"] <= at <= life["last"]}
        live = tuple(LiveBuffer(**self.described(index, active.get(index)))
                     for index, tensor in self.buffers.items()
                     if not tensor["in_workspace"] or index in active)
        return (live,
                {"allocated": self.reserved, "arrays": most, "tables": 0, "no_peak": 0,
                 "unattributed": self.reserved - most})

    def intervals(self) -> tuple[LiveInterval, ...]:
        """Each version of a backing tensor and the steps that read it through any view."""
        return tuple(LiveInterval(
            **self.described(index, life), allocation=0, trace=0, timeline=0, whole=True, complete=True,
            start=life["first"], end=life["last"] + 1, buffer=index, storage=index, charged=True,
            uses=tuple((at, name) for at, name in self.readers.get(index, ())
                       if life["first"] <= at <= life["last"]))
            for index, life in self.spans)


def peak_live(executable: jax.stages.Compiled) -> tuple[LiveBuffer, ...] | None:
    """The buffers live at the peak of each of `executable`'s allocations (`Assignment.live`), whether its
    compile ran whole or stopped after buffer assignment (`xla_gpu_experimental_early_exit`); None where the
    backend states no assignment."""
    read = assignment_of(executable)
    return None if read is None else read.live()


def live_intervals(executable: jax.stages.Compiled) -> tuple[LiveInterval, ...] | None:
    """Each buffer of `executable`'s allocations over the part of a heap simulation's schedule it lives in
    (`Assignment.intervals`); None where the backend states no assignment."""
    read = assignment_of(executable)
    return None if read is None else read.intervals()


class Assignment:
    """Decode the buffer assignment and read the HLO module (`hlo.walk`) once. The optional parameter map
    restores call positions after pruning, constant hoisting and token insertion."""

    def __init__(self, assignment: bytes, module: hlo.NativeModule | hlo.Module | bytes,
                 argument: Callable[[int], int | None] | None = None):
        self.proto: Any = hlo.message_class("xla.BufferAssignmentProto").FromString(assignment)
        compiled = hlo.walk(module)
        self.instructions = {instruction.id: instruction for computation in compiled.computations
                             for instruction in computation.instructions}
        self.computations = {computation.id: computation for computation in compiled.computations}
        self.computation_of = {instruction.id: computation.name for computation in compiled.computations
                               for instruction in computation.instructions}
        # Each computation's instructions in the order the module's schedule runs them, where it states one.
        self.sequences = [list(order) for order in compiled.schedule.values()]
        # Where each instruction runs in a trace (`scheduled`), built for the trace last read and kept.
        self.placing: tuple[Mapping[tuple[str, str], int], dict[int, int]] | None = None
        self.descended = provenance(compiled, argument)
        # Each instruction's users with the operand slot each reads it in (`readers`), built where an interval
        # or a loop's stack is read.
        self.uses: dict[int, list[tuple[Any, int]]] | None = None
        # Each computation's parameter ids by number (`parameter`), built where a fusion is walked into.
        self.bound: dict[tuple[int, int], int] | None = None
        # Each fused computation's fusion by the computation's name (`fused_by`), built where a fused
        # parameter is walked out of.
        self.fusions: dict[str, Any] | None = None
        # The named values each fusion parameter's body makes from it (`made_within`), each read once.
        self.within: dict[int, frozenset[Fused]] = {}
        # Each instruction's computation's root (`roots`), built where a fusion's body is read.
        self.rooted: dict[int, int] | None = None
        # Each loop element's reading (`_Loops`), built where a buffer is described and kept.
        self.loops: _Loops | None = None
        self.types = hlo.pool().FindEnumTypeByName("xla.PrimitiveType")
        self.buffers = {buffer.id: buffer for buffer in self.proto.logical_buffers}
        # Each logical buffer's other positions, as XLA's must-alias analysis states them: a loop state's
        # buffer's among them, at the while's output (`_alias_sets`).
        self.aliases = _alias_sets(self.proto)
        self.kinds = {allocation.index: _kind(allocation) for allocation in self.proto.buffer_allocations}
        self.parameters = {allocation.index: allocation.parameter_number
                           for allocation in self.proto.buffer_allocations
                           if allocation.is_entry_computation_parameter}

    @functools.cached_property
    def slices(self) -> dict[int, dict[int, int]]:
        """Size of each logical buffer on each page of the allocation."""
        return {allocation.index: {part.logical_buffer_id: part.size for part in allocation.assigned}
                for allocation in self.proto.buffer_allocations}

    def live(self) -> tuple[LiveBuffer, ...]:
        """The typed arrays in each allocation's peak, excluding constants and thread locals."""
        return self.peak()[0]

    def peak(self) -> tuple[tuple[LiveBuffer, ...], dict[str, int]]:
        """Reconcile the compiler's temporary allocations with their named array peaks.

        A logical buffer may span several pages of a heap. Charge only its slice in this allocation.
        Space outside the named peaks is still reserved and supplies no evidence for a remat saving.
        """
        peaks = {row.index: row.logical_buffer_ids for row in self.proto.peak_buffers}
        live = []
        assigned = arrays = tuples = unreported = 0
        for allocation in self.proto.buffer_allocations:
            index = allocation.index
            if self.kinds[index] is None:
                continue
            temporary = self.kinds[index] == "temporary"
            ids = peaks.get(index, ())
            if temporary:
                assigned += allocation.size
                if not ids:
                    unreported += allocation.size
            if not ids:
                continue
            slices = self.slices[index]
            for buffer in ids:
                size = slices[buffer] if buffer in slices else self.buffers[buffer].size
                fields = self.described(buffer, index)
                if fields is None:
                    if temporary:
                        tuples += size
                else:
                    fields["bytes"] = size
                    live.append(LiveBuffer(**fields))
                    if temporary:
                        arrays += size
        return tuple(live), {"allocated": assigned, "arrays": arrays, "tables": tuples,
                             "no_peak": unreported, "unattributed": assigned - arrays - tuples - unreported}

    def intervals(self) -> tuple[LiveInterval, ...]:
        """Describe each allocated array over its interval in each heap trace. Individual allocations
        can have separate timelines. A partial simulation does not establish the whole peak."""
        event = hlo.pool().FindMessageTypeByName("xla.HeapSimulatorTrace.Event")
        kinds = {value.name: value.number for value in event.fields_by_name["kind"].enum_type.values}
        # A heap's pages each hold a copy of its one trace, of their own buffers, each its slice's size (as
        # XLA's own count of the peak reads it).
        assigned = self.slices
        traced: dict[int, set[int]] = {}
        for simulated in self.proto.heap_simulator_traces:
            traced.setdefault(simulated.buffer_allocation_index, set()).update(
                step.buffer_id for step in simulated.events)
        # A tuple's index table is no array (`described`), which XLA may place in an allocation past its
        # simulated heap (sm90's gemm fusions' tuples: rows 14089 and 14091's sm90 twins): an allocation is
        # complete where each array it is assigned is simulated.
        table = self.types.values_by_name["TUPLE"].number
        complete = {allocation.index: {each.logical_buffer_id for each in allocation.assigned
                                       if each.element_type != table}
                    <= traced.get(allocation.index, set()) for allocation in self.proto.buffer_allocations}
        found: list[LiveInterval] = []
        # A heap's pages each copy one trace's events: the first trace of each sequence of events names it.
        timelines: dict[tuple, int] = {}
        for trace, simulated in enumerate(self.proto.heap_simulator_traces):
            timeline = timelines.setdefault(tuple((step.kind, step.buffer_id, step.share_with_canonical_id)
                                                  for step in simulated.events), trace)
            # Each buffer's storage, as first allocated: a share names the buffer it shares, itself perhaps
            # sharing another's, freed or not.
            storages: dict[int, int] = {}
            opened: dict[int, int] = {}
            spans = []
            for position, step in enumerate(simulated.events):
                if step.kind == kinds["FREE"]:
                    spans.append((step.buffer_id, opened.pop(step.buffer_id), position))
                    continue
                shared: int = int(step.share_with_canonical_id)
                sharing = step.kind == kinds["SHARE_WITH"]
                storages[step.buffer_id] = storages.get(shared, shared) if sharing else int(step.buffer_id)
                opened[step.buffer_id] = position
            spans += [(buffer, start, len(simulated.events)) for buffer, start in opened.items()]
            # Where each instruction runs in this trace: its last output's placing (`ALLOC`, `SHARE_WITH`); a
            # `FREE` names the producer of the value dying, not the instruction running there.
            ran: dict[tuple[str, str], int] = {}
            for position, step in enumerate(simulated.events):
                if step.kind != kinds["FREE"]:
                    ran[(step.computation_name, step.instruction_name)] = position
            allocation = simulated.buffer_allocation_index
            sizes = assigned.get(allocation, {})
            charged = _charged(simulated.events, sizes, kinds)
            for buffer, start, end in spans:
                if buffer not in sizes or (described := self.described(buffer, allocation)) is None:
                    continue
                uses, fused = self.used(buffer, ran, end)
                found.append(LiveInterval(
                    **{**described, "bytes": sizes[buffer]}, allocation=allocation, trace=trace,
                    timeline=timeline, whole=simulated.whole_module_simulation, complete=complete[allocation],
                    start=start, end=end, buffer=buffer, storage=storages[buffer], charged=buffer in charged,
                    uses=uses, fused=fused))
        return tuple(found)

    def used(self, buffer_id: int, ran: Mapping[tuple[str, str], int], freed: int | None = None
             ) -> tuple[tuple[tuple[int, str], ...], tuple[Fused, ...]]:
        """Where in a trace (`ran`: each instruction's position in it) the instructions reading logical
        buffer `buffer_id`'s value run, with their `op_name`s: its defining instruction's readers, a tuple
        element's through the getter of its index, a view's through its readers; a reader the trace states
        no event of where its schedule runs it (`scheduled`), at most where the trace frees the value
        (`freed`, where given). A fusion of no op_name of its own reads it, at its own
        position, as the fused ops reading the operand slots it takes the value in: through views, tuple
        slots and nested fusions, a nested fusion's result its caller's where its root passes the value
        on; "" where a path reaches no name, a read no phase is told of (trains 1406 and 1427). Beside them,
        the checkpoint-named values each fusion reading it makes from it in its body (`LiveInterval.fused`),
        read of every fusion the walk meets, whatever its name or its place in the trace."""
        uses = self.readers()
        buffer = self.buffers[buffer_id]
        made = buffer.defined_at.instruction_id
        found: set[tuple[int, str]] = set()
        fused: set[Fused] = set()
        # Each state the value is at: an instruction whose result holds it, the index within that result,
        # and the fusions (outermost first) whose bodies it is in.
        reading = [(made, tuple(buffer.defined_at.shape_index), ())]
        seen: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
        while reading:
            state = reading.pop()
            if state in seen:
                continue
            seen.add(state)
            value, within, inside = state
            users = uses.get(value, ())
            if not users and value != made:
                found.update(self.left(value, within, inside, ran, reading))
            for user, slot in users:
                found.update(self.read_by(user, slot, within, inside, ran, reading, freed))
                if user.opcode == "fusion" and not within:
                    # What its body names of what it makes from the value (`made_within`), apart from where
                    # and as what phase the walk reads it.
                    fused |= self.made_within(self.parameter(user, slot))
        return tuple(sorted(found)), tuple(sorted(fused, key=lambda value: (value.name, value.maker)))

    def made_within(self, parameter: int) -> frozenset[Fused]:
        """The checkpoint-named values a fusion's body makes from its `parameter` (`Fused`): every op reading
        the parameter and what each of those makes, into the bodies of the fusions nested in it and back out
        of each through its result (its root, or the element of its root's tuple, read by the caller's
        readers of that result), that names what it makes and that its body keeps inside, no buffer holding
        it (`leaves`: what the outer body returns is its output's buffer, a value the profile reads
        already); read once (`within`)."""
        if parameter in self.within:
            return self.within[parameter]
        uses = self.readers()
        named: set[Fused] = set()
        seen: set[tuple[int, tuple[int, ...], tuple[int, ...]]] = set()
        # Each value reached: its instruction, the element of its result the value is (a nested fusion's
        # tuple result's), and the nested fusions (outermost first) whose bodies it is in.
        pending: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = [(parameter, (), ())]
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            value, index, inside = state
            root = self.instructions[self.roots()[value]]
            if inside and root.id == value:
                # Returned out of a nested body: read where the caller's result is.
                pending.append((inside[-1], index, inside[:-1]))
                continue
            for user, slot in uses.get(value, ()):
                if index and (user.opcode != "get-tuple-element" or user.tuple_index != index[0]):
                    continue
                held = _result_name(user, ())
                if held and not self.returned(user, inside):
                    dims = self.descended.get(user.id)
                    named.update(Fused(name, array_bytes(user.shape), user.name,
                                       dims if isinstance(dims, tuple) else None) for name in held)
                if user.opcode == "fusion":
                    pending.append((self.parameter(user, slot), (), (*inside, user.id)))
                elif inside and user.id == root.id and user.opcode == "tuple":
                    # Packed into a nested body's result: its caller's getter of that element reads it.
                    pending.append((inside[-1], (slot,), inside[:-1]))
                else:
                    pending.append((user.id, (), inside))
        self.within[parameter] = frozenset(named)
        return self.within[parameter]

    def returned(self, instruction, inside: tuple[int, ...]) -> bool:
        """Whether `instruction`'s value is what the outer body returns (`leaves`), through the nested
        fusions `inside` whose results it is (each nested body's root, or its root tuple's element, the
        caller's result in turn): its output's buffer, no value kept inside."""
        if not self.leaves(instruction):
            return False
        return not inside or self.returned(self.instructions[inside[-1]], inside[:-1])

    def leaves(self, instruction) -> bool:
        """Whether `instruction`'s value leaves the computation it is in as that computation's output: it is
        the root, or an element of the root's tuple."""
        root = self.instructions[self.roots()[instruction.id]]
        return root.id == instruction.id or (root.opcode == "tuple" and instruction.id in root.operand_ids)

    def roots(self) -> dict[int, int]:
        """Each instruction's computation's root, by instruction id, built once and kept."""
        if self.rooted is None:
            self.rooted = {instruction.id: computation.root_id for computation in self.computations.values()
                           for instruction in computation.instructions}
        return self.rooted

    def readers(self):
        """Each instruction's users across the module by its id, with the operand slot each reads it in,
        built once and kept."""
        if self.uses is None:
            self.uses = {}
            for instruction in self.instructions.values():
                for slot, operand in enumerate(instruction.operand_ids):
                    self.uses.setdefault(operand, []).append((instruction, slot))
        return self.uses

    def read_by(self, user, slot: int, within: tuple[int, ...], inside: tuple[int, ...],
                ran: Mapping[tuple[str, str], int], reading: list, freed: int | None = None
                ) -> list[tuple[int, str]]:
        """What `user`, reading the value at its operand `slot` (`within` its index there), reads it as,
        queuing on `reading` where it passes the value on (`used`); a reader of no event at most where the
        trace frees the value (`freed`)."""
        if within and user.opcode == "get-tuple-element":
            # A getter of the value's slot passes it on, of another reads none of it; a named one inside a
            # fusion a read of its own phase besides, as a named view is (train 1437's review).
            if user.tuple_index != within[0]:
                return []
            reading.append((user.id, within[1:], inside))
            named = inside and user.metadata.op_name
            return [(self.position(inside, ran), user.metadata.op_name)] if named else []
        packed = user.opcode == "tuple"
        if inside:
            # A view, a tuple or a nested fusion inside a fusion passes the value on whatever its name, its
            # readers reading it too: a named one is a read of its own phase besides (a bitcast XLA kept a
            # forward's name on, which feeds the backward's op; train 1437's P0).
            named = [(self.position(inside, ran), user.metadata.op_name)] if user.metadata.op_name else []
            if packed:
                # Packed at its slot: a getter of another reads none of it.
                reading.append((user.id, (slot, *within), inside))
            elif user.opcode in _VIEWS:
                reading.append((user.id, (), inside))
            elif user.opcode == "fusion":
                # Descended whatever its name, which reads nothing of the ops its body names (a forward's
                # name on a nested fusion returning a view to a backward's op; train 1444's P0).
                reading.append((self.parameter(user, slot), within, (*inside, user.id)))
            elif named:
                return named
            else:
                reading.append((user.id, (), inside))
            return named
        key = (self.computation_of[user.id], user.name)
        if key not in ran:
            # A reader the trace places no buffer for that passes the value on in place (a bitcast, a tuple
            # packing it at its slot, a barrier passing its tuple on): its readers read the value through it.
            # Any other, a copy writing past the heap among them, reads it where its schedule runs it, at
            # most where the trace frees the value, as a reader runs before its operand is freed
            # (`scheduled`; train 1497's F2: a gradient's fusion writing past the heap, followed as a view,
            # dropped its read; its review: placed past the value's free).
            if packed or user.opcode in ("bitcast", "bitcast-convert"):
                reading.append((user.id, (slot, *within) if packed else (), inside))
            elif user.opcode == "optimization-barrier":
                reading.append((user.id, within, inside))
            else:
                position = self.scheduled(user, ran)
                if freed is not None and position != UNPLACED:
                    position = min(position, freed)
                return [(position, user.metadata.op_name)]
            return []
        if user.metadata.op_name or user.opcode != "fusion":
            return [(ran[key], user.metadata.op_name)]
        reading.append((self.parameter(user, slot), within, (user.id,)))
        return []

    def scheduled(self, user, ran: Mapping[tuple[str, str], int]) -> int:
        """Where `user`, an op the trace `ran` places no buffer for (one writing past the simulated heap: a
        live-out gradient's fusion), runs: just before the next op its computation's schedule runs that the
        trace places, which it runs ahead of (a forward's read ahead of the backward's first buffer, read as
        the forward's; review of train 1497's F2); UNPLACED where the module states no schedule or no such op
        follows it."""
        if self.placing is None or self.placing[0] is not ran:
            placed: dict[int, int] = {}
            for sequence in self.sequences:
                following = UNPLACED
                for instruction_id in reversed(sequence):
                    key = (self.computation_of[instruction_id], self.instructions[instruction_id].name)
                    following = ran.get(key, following)
                    placed[instruction_id] = following
            self.placing = (ran, placed)
        following = self.placing[1].get(user.id, UNPLACED)
        return following if following == UNPLACED else following - 1

    def left(self, value: int, within: tuple[int, ...], inside: tuple[int, ...],
             ran: Mapping[tuple[str, str], int], reading: list) -> list[tuple[int, str]]:
        """Where the value a user of no users holds goes (`used`): out of a nested fusion its root returns
        it from, to its caller's users; out of a scheduled one's, or into an unnamed leaf, read by no phase
        told of (""), but for a named view or getter, the read its name already tells (`read_by`; train 1437's
        review); at the top, read where the trace places none (`UNPLACED`)."""
        if not inside:
            return [(UNPLACED, self.instructions[value].metadata.op_name)]
        caller = self.instructions[inside[-1]]
        if len(inside) > 1 and value == self.computations[caller.called_computation_ids[0]].root_id:
            # Returned (its own parameter, or a view of it): read where the caller's result is.
            reading.append((caller.id, within, inside[:-1]))
            return []
        if self.instructions[value].opcode == "parameter" or self.instructions[value].metadata.op_name:
            return []
        return [(self.position(inside, ran), "")]

    def position(self, inside: tuple[int, ...], ran: Mapping[tuple[str, str], int]) -> int:
        """The trace position of the scheduled fusion `inside` begins in."""
        outer = self.instructions[inside[0]]
        return ran[(self.computation_of[outer.id], outer.name)]

    def viewed_names(self, instruction, index: tuple[int, ...] = ()) -> tuple[str, ...]:
        """The checkpoint names the value `instruction` makes at `index` (its whole output, or one element of
        its tuple) carries on the views of it that move no byte, where its maker states none: the getter of
        that element, a bitcast reading the value, or the parameter a fusion or an async call binds it to,
        which XLA names as the value it binds, each view's own views in turn (a 4B step's projections, its
        Mosaic and cuBLAS calls' outputs, named on their getters, bitcasts and fused parameters alone: read
        unnamed, a rung keeping them priced to drop them). Every such name, joined: a value two views name
        otherwise is kept by a rung keeping either (`RecomputeStatement.drops`), so its bytes are never
        credited to a rung dropping only one of them; none where none names it."""
        names: set[str] = set()
        seen: set[int] = set()
        pending = [(instruction, tuple(index))]
        while pending:
            value, at = pending.pop()
            if value.id in seen and not at:
                continue
            seen.add(value.id)
            for reader, slot in self.readers().get(value.id, ()):
                if at:
                    getter = reader.opcode == "get-tuple-element" and (reader.tuple_index,) == at
                    view = reader if getter else None
                elif reader.opcode == "bitcast":
                    view = reader
                elif reader.opcode in ("fusion", "async-start"):
                    view = self.instructions[self.parameter(reader, slot)]
                else:
                    view = None
                if view is None:
                    continue
                names.update(_result_name(view, ()))
                pending.append((view, ()))
        return tuple(sorted(names))

    def passed_on(self, instruction, index: tuple[int, ...]) -> tuple[str, tuple[str, ...]]:
        """The op name and checkpoint names of the value `instruction` makes at `index` where XLA's own op
        made it, stating no name of JAX's (a copy, a layout's transpose or bitcast, an async copy's halves, a
        tuple's element, a fusion of them): the value it moves, followed upstream through each such op, a
        fusion's root to the parameter it binds and on to the fusion's operand, to the first maker stating
        an op name, its names beside it (dataflow, never a guess: row 19633's peak held 91 buffers of 2.02 GiB
        no name read). "" and none where the walk reaches an op making a value of its own unnamed."""
        at: tuple[int, ...] = tuple(index)
        value, seen = instruction, set()
        while (value.id, at) not in seen:
            seen.add((value.id, at))
            if value.metadata.op_name:
                return value.metadata.op_name, _result_name(value, at)
            moved = self.moved_from(value, at)
            if moved is None:
                return "", ()
            value, at = self.instructions[moved[0]], moved[1]
        return "", ()

    def moved_from(self, value, at: tuple[int, ...]) -> tuple[int, tuple[int, ...]] | None:
        """The id of the instruction whose value `value`'s output at `at` holds as it is, moved or laid out
        anew (`_VIEWS`, an async copy, a tuple's element, a fusion's root over its parameters), with its
        index there; None where `value` computes a value of its own."""
        operands = value.operand_ids
        if value.opcode in _VIEWS and not at:
            return operands[0], ()
        # An async copy's start holds its operand and its copy, its done the copy (`copy-start`, `copy-done`).
        if value.opcode == "copy-done" and not at:
            return operands[0], (0,)
        if value.opcode == "copy-start" and at in ((0,), (1,)):
            return operands[0], ()
        if value.opcode == "get-tuple-element":
            return operands[0], (value.tuple_index, *at)
        if value.opcode == "tuple" and at:
            return operands[at[0]], at[1:]
        if value.opcode == "parameter" and (fusion := self.fused_by(value)) is not None:
            return fusion.operand_ids[value.parameter_number], at
        if value.opcode == "fusion":
            return self.computations[value.called_computation_ids[0]].root_id, at
        return None

    def fused_by(self, parameter):
        """The fusion whose fused computation binds `parameter`, None for a parameter of any other
        computation (a loop's body, the entry): each fused computation's one fusion, indexed once and
        kept (`fusions`)."""
        if self.fusions is None:
            self.fusions = {self.computations[each.called_computation_ids[0]].name: each
                            for each in self.instructions.values() if each.opcode == "fusion"}
        return self.fusions.get(self.computation_of[parameter.id])

    def parameter(self, fusion, slot: int) -> int:
        """The id of `fusion`'s fused computation's parameter its operand `slot` binds, each computation's
        parameters indexed once and kept (`bound`)."""
        if self.bound is None:
            self.bound = {(computation.id, each.parameter_number): each.id
                          for computation in self.computations.values() for each in computation.instructions
                          if each.opcode == "parameter"}
        return self.bound[(fusion.called_computation_ids[0], slot)]

    def described(self, buffer_id: int, allocation: int) -> dict | None:
        """`LiveBuffer`'s fields of logical buffer `buffer_id` of `allocation`; None for a constant's or a
        thread-local allocation's, and for a tuple's index table, no array."""
        if (kind := self.kinds.get(allocation)) is None:
            return None
        buffer = self.buffers[buffer_id]
        instruction = self.instructions[buffer.defined_at.instruction_id]
        index: tuple[int, ...] = tuple(buffer.defined_at.shape_index)
        shape, dims = instruction.shape, self.descended.get(instruction.id)
        for position in index:
            shape = shape.tuple_shapes[position]
            dims = None if dims is None else dims[position]
        if shape.tuple_shapes:
            return None
        metadata = instruction.metadata
        own = _result_name(instruction, index)
        # A loop's state element: the row its body writes into it, named and scoped as that row, and the
        # stack it is where the loop writes it alone (`_Loops.row`).
        if self.loops is None:
            self.loops = _Loops(_Module(self.instructions, self.computations, self.readers()))
        # The positions the buffer must alias beside its own (`_alias_sets` holds its own among them): its
        # own is the state element `row` reads already, which read again as aliased skipped its loop's trip
        # check (train 1533's review).
        aliased = tuple(position for position in self.aliases.get(buffer.id, ())
                        if (position.instruction_id, tuple(position.shape_index)) != (instruction.id, index))
        # The buffer holds, over its life, each value its alias set states, so a dimension descends from
        # what any of them descends from: a scan's stack, assigned at the zeros its broadcast makes before the
        # loop, which descend from none, is its rows' (row 15374: a looped step's 44.69 GiB of stacks read
        # as scaling with no batch row, its next split forecast too fine by half).
        for position in aliased:
            dims = _union_dims(dims, _at(self.descended.get(position.instruction_id), position.shape_index))
        row = self.loops.row(instruction, index, aliased)
        named = own or (() if row is None else row.names)
        scoped = None if own else row
        made, within, passed, _ = _maker(instruction, index, self.instructions, self.computations)
        named = named or passed or _result_name(made, within)
        if not named and len(index) <= 1:
            named = self.viewed_names(instruction, index)
        # A stack's op is the row its loop writes, which its rung's scope names, however the stack is
        # assigned (row 12463: read as the loop's or its initializer's, a scanned decoder's stacks lay in no
        # rung's scope, so no remat was priced to drop them; train 1474's P-F3).
        op_name = ((scoped.scope if scoped is not None else "") or metadata.op_name or made.metadata.op_name)
        if not op_name:
            # XLA's own op, no name of JAX's: the value it moves, its maker's (`passed_on`, row 19633).
            op_name, carried = self.passed_on(instruction, index)
            named = named or carried
        return {"bytes": buffer.size, "shape": tuple(shape.dimensions),
                "dtype": element_type(shape), "kind": kind,
                "instruction": instruction.name, "op_name": op_name,
                "source": f"{metadata.source_file}:{metadata.source_line}",
                "names": named,
                "parameter": self.parameters.get(allocation),
                "role": _role(made, within),
                "dims": tuple(None for _ in shape.dimensions) if dims is None else tuple(dims),
                "stack": None if row is None else row.stack,
                "filling": row is not None and row.filling}


class _Position(Protocol):
    """A position a `BufferAssignmentProto` states a buffer at (`LogicalBufferProto.Location`): the
    instruction defining it and the index in its output."""

    instruction_id: int
    shape_index: Sequence[int]


def _alias_sets(proto) -> dict[int, tuple[_Position, ...]]:
    """Each logical buffer of a `BufferAssignmentProto`'s positions its must-alias set holds, by its id: the
    positions XLA states with a buffer (`buffer_aliases`) and the buffer's own, read by every buffer of the
    set, each defined at one of them, one tuple the set's every member shares (XLA states a set's positions
    once, under one source, rather than each pair of its members). XLA states a set under one of its buffers
    alone (JAX 0.12.1.post3's: a scan's stack listed under its step's write, none under the zeros before the
    loop or the loop's state, which then read no loop and no stack; row 14091's sm80 and sm90 twins)."""
    stated: dict[int, list[_Position]] = {}
    for alias in proto.buffer_aliases:
        stated.setdefault(alias.source_buffer_id, []).append(alias.location)
    buffers = {buffer.id: buffer for buffer in proto.logical_buffers}

    def at(location: _Position) -> tuple[int, tuple[int, ...]]:
        return location.instruction_id, tuple(location.shape_index)

    defined = {at(buffer.defined_at): buffer.id for buffer in proto.logical_buffers}
    sets: dict[int, tuple[_Position, ...]] = {}
    for source, locations in stated.items():
        held = [buffers[source].defined_at, *locations] if source in buffers else locations
        positions: dict[tuple[int, tuple[int, ...]], _Position] = {}
        for location in held:
            positions.setdefault(at(location), location)
        shared = tuple(positions.values())
        for member in {source, *(defined[key] for key in positions if key in defined)}:
            # A member another source's statement named too holds both sets' positions, its earlier first.
            earlier = sets.get(member, ())
            sets[member] = shared if not earlier else tuple(
                {at(location): location for location in (*earlier, *shared)}.values())
    return sets


def _charged(events, assigned: dict[int, int], kinds: dict[str, int]) -> set[int]:
    """The buffers of `assigned` (an allocation's, by id) XLA's count of its peak charges over a heap
    simulation's `events`, as it counts them (`ComputePeakMemoryLogicalBuffers`): each allocated one; each
    share whose canonical buffer has no other live instance then, instances counted by the canonical buffer
    it names, each freed one by the buffer it shared; one of no bytes never, as XLA's count names no buffer
    it adds nothing for."""
    instances: dict[int, int] = {}
    canonical: dict[int, int] = {}
    charged = set()
    for step in events:
        if step.buffer_id not in assigned:
            continue  # Another page's, which this allocation's count skips.
        if step.kind == kinds["ALLOC"]:
            instances[step.buffer_id] = 1
            if assigned[step.buffer_id] > 0:
                charged.add(step.buffer_id)
        elif step.kind == kinds["SHARE_WITH"]:
            shared = canonical[step.buffer_id] = int(step.share_with_canonical_id)
            instances[shared] = instances.get(shared, 0) + 1
            if instances[shared] == 1 and assigned[step.buffer_id] > 0:
                charged.add(step.buffer_id)
        else:
            owned: int = int(step.buffer_id)
            freed = canonical.get(owned, owned)
            instances[freed] = instances.get(freed, 0) - 1
    return charged


_VIEWS = frozenset({"bitcast", "bitcast-convert", "reshape", "copy", "transpose"})
"""The ops that pass a value on as it is, laid out or shaped anew: a read through one is its readers' read."""


def _maker(instruction, index: tuple[int, ...], instructions,
           computations):
    """What makes `instruction`'s output at shape `index`, and where in that maker's own output it is: inside
    a fusion, through its fused computation's tuples and get-tuple-elements to the instruction making it,
    the shape index carried along (XLA:GPU's own fusions carry no op_name of their own, the instruction they
    fuse does: a gemm's fusion, its cuBLAS call and the workspace it holds; a dynamic-slice fusion's root,
    `tuple(updated, get-tuple-element(cublas_call, workspace))`, XLA's
    `dynamic_slice_fusion_rewriter_v2.cc` `CreateFusionBody`); `instruction` itself at `index` for any
    other. Beside them, the names of the nearest instruction the walk passed that names the value it selects
    whole, that value's own where its maker's names its whole tuple, with that instruction (`_projected`),
    none and None where none does."""
    if instruction.opcode != "fusion":
        return instruction, index, (), None
    return _projected(instructions[computations[instruction.called_computation_ids[0]].root_id], index,
                      instructions, computations, entered=frozenset({"fusion"}))


def _projected(made, index: tuple[int, ...], instructions, computations, *, entered: frozenset[str]):
    """The instruction making element `index` of `made`'s output, through tuples, get-tuple-elements and the
    called computations of the ops `entered` names, with where in its own output the element is, and the
    names of the nearest instruction passed that names the value it selects whole with that instruction (a
    get-tuple-element's own, an entered call's or fusion's of the element it returns, `_result_name`: its
    output's, or that result's of several), none and None where none does (`_maker`'s, a stack's row's:
    `_value_named`)."""
    named: tuple[str, ...] = ()
    namer = None
    while True:
        if made.opcode in entered and made.called_computation_ids:
            # A call or fusion naming the value it returns, or the result selected, names that element whole:
            # read before its body, whose maker states no name of the call's.
            if namer is None and (found := _result_name(made, index)):
                named, namer = found, made
            made = instructions[computations[made.called_computation_ids[0]].root_id]
        elif made.opcode == "tuple" and index:
            made, index = instructions[made.operand_ids[index[0]]], index[1:]
        elif made.opcode == "get-tuple-element":
            if namer is None and not index and (found := _result_name(made, ())):
                named, namer = found, made
            made, index = instructions[made.operand_ids[0]], (made.tuple_index, *index)
        elif _anchored(made) and not _result_name(made, index):
            # JAX's anchor over a residual's producer passes its value on as it is: its operand's name.
            made = instructions[made.operand_ids[0]]
        else:
            return made, index, named, namer


def _anchored(made) -> bool:
    """Whether `made` is the reduce-precision JAX's remat writes over each residual's producer at its own
    type's whole precision (`jax._src.ad_checkpoint._insert_reduce_precision`: its exponent and mantissa
    bits the type's `finfo`), which passes that value on as it is. XLA fuses it into the producer's fusion,
    its root over the named value (an Ampere GPU's GEMM fusion of a scan's residual, its epilogue the named
    tanh): the value is its operand's, and so is the name."""
    return (made.opcode == "reduce-precision"
            and _precision(element_type(made.shape)) == (made.exponent_bits, made.mantissa_bits))


@functools.cache
def _precision(name: str) -> tuple[int, int] | None:
    """The exponent and mantissa bits of XLA's floating type `name` (`element_type`; its dtype's `finfo`:
    `f32`'s float32, `bf16`'s bfloat16, `f8e4m3fn`'s float8_e4m3fn), None for any other type."""
    floating = re.fullmatch(r"(b?)f(\d+)(\w*)", name)
    if floating is None:
        return None
    brain, bits, form = floating.groups()
    precision = jnp.finfo(jnp.dtype(f"{brain}float{bits}" + (f"_{form}" if form else "")))
    return precision.nexp, precision.nmant


def _cublas(maker) -> bool:
    """Whether `maker` is a custom call whose output is its result first and its scratch last (every cuBLAS
    call of the pinned XLA: `dew.telemetry.instrumentation.call_scratch`, the one record of what a call's
    target is), carrying the frontend attributes of the instruction it replaced."""
    return maker.opcode == "custom-call" and call_scratch(maker.custom_call_target)


def _result_name(maker, index: tuple[int, ...]) -> tuple[str, ...]:
    """The names JAX's frontend attributes give `maker`'s result `index`, one key a name (`checkpoint_key`),
    read back by JAX's own reader of them (`checkpoint_names`); none for a tuple that contains the result."""
    if len(index) > 1 or (not index and maker.shape.tuple_shapes):
        return ()
    return ad_checkpoint.checkpoint_names(maker.frontend_attributes.map, index[0] if index else 0)


def _role(maker, index: tuple[int, ...]) -> str:
    """What the element `index` of `maker`'s output is beyond its value: `workspace` for a cuBLAS call's last
    tuple element past its first, the scratch XLA's gemm rewriter appends after its result (and any
    auxiliary output); "" for any other."""
    last = len(maker.shape.tuple_shapes) - 1
    return "workspace" if _cublas(maker) and last > 0 and index == (last,) else ""


class _Module(NamedTuple):
    """A compiled module's instructions and computations by id, and each instruction's readers with the
    operand slot each reads it in (`Assignment.readers`): what a loop's state is read through."""

    instructions: Mapping[int, Any]
    computations: Mapping[int, Any]
    readers: Mapping[int, list[tuple[Any, int]]]


class _Row(NamedTuple):
    """The value a loop's body writes into a state element (`_Loops.row`): its checkpoint name and the op
    that names or makes it, the scope a remat rung reads it by, the stack the element is
    (`LiveBuffer.stack`) where the loop writes it a row a step and reads it nowhere else, and whether the
    buffer is one its loop fills it through (`LiveBuffer.filling`)."""

    names: tuple[str, ...]
    scope: str
    stack: tuple[int, int] | None
    filling: bool


class _Written(NamedTuple):
    """What a loop's body writes into a state element (`_loop_named`): the value, and, where it is the row
    of a scan's stack the loop fills alone (`_stacked`), the positions (an instruction's id and the index
    in its output) defining the stack's values its loop fills it through, read by nothing but the loop:
    the zeros it starts from, the body's and condition's state and each step's write; empty otherwise."""

    value: Any
    filling: frozenset[tuple[int, tuple[int, ...]]] = frozenset()


class _Loops:
    """A module's loop state elements as its buffers are read (`row`), each element's reading made once and
    kept: what its body writes into it (`_loop_named`), named and scoped (`_value_named`)."""

    def __init__(self, module: _Module):
        self.module = module
        self.written: dict[tuple[int, int, bool], tuple[_Written, tuple[str, ...], str] | None] = {}

    def row(self, instruction, index: tuple[int, ...], locations) -> _Row | None:
        """The row a loop's body writes into the state element a buffer holds, named and scoped as that row,
        with the stack the element is: the buffer defined at the loop itself (its state's value past the
        loop, which XLA assigns apart from its initial element's), where the loop is stated to run, or at an
        instruction one of the loop's elements aliases (its `locations`: a scan's stack broadcast before the
        loop, each step's write into it); None where it holds none (row 12463: a scanned decoder's stacks,
        read unnamed and in no rung's scope). Named as the first loop's element it is read as; a stack only
        of an element whose own value the buffer is (the loop's output, or a value it fills it through,
        `_Written.filling`), whichever of the loops its alias set holds that is: XLA's alias set can hold
        other values beside them (a conditional returning one scan's stack from one branch and another's,
        or another array, from the other; review of row 12463)."""
        loops = ([(instruction, index[0], True)] if instruction.opcode == "while" and len(index) == 1
                 else [])
        loops += [(self.module.instructions[location.instruction_id], location.shape_index[0], False)
                  for location in locations if len(location.shape_index) == 1]
        named: tuple[_Written, tuple[str, ...], str] | None = None
        for loop, element, ran in loops:
            if loop.opcode != "while" or (found := self.loop_named(loop, element, ran=ran)) is None:
                continue
            named = named or found
            written = found[0]
            output = loop.id == instruction.id and ran
            if written.filling and (output or (instruction.id, index) in written.filling):
                return _Row(found[1], found[2], (loop.id, element), filling=not output)
        return None if named is None else _Row(named[1], named[2], None, filling=False)

    def loop_named(self, loop, element: int, *, ran: bool) -> tuple[_Written, tuple[str, ...], str] | None:
        """`_loop_named`'s reading of `loop`'s `element`, with its value's name and scope (`_value_named`),
        made once; None where it reads none."""
        key = (loop.id, element, ran)
        if key not in self.written:
            written = _loop_named(loop, element, self.module, ran=ran)
            self.written[key] = None if written is None else (
                written, *_value_named(written.value, self.module.instructions, self.module.computations))
        return self.written[key]


def _loop_named(loop, element: int, module: _Module, *, ran: bool = False) -> _Written | None:
    """What while `loop`'s body writes into the whole of its state's `element`: the body's element where it
    is named (the state element is that value, filled through the values `_stacked` finds where it is a
    scan's stack); else the row a scan writes into its stacked output each step (`_stacked`); None for any
    other element, a write into part of a buffer naming none of it. With `ran`,
    for the loop's own result, the body's value where its annotation states it runs a step (`hlo.Trips`): a
    loop of no step holds its initial value (review of row 12463)."""
    trips = hlo.while_trips(loop.backend_config)
    if ran and (trips is None or trips.steps <= 0):
        return None
    # XLA's while names its body first, its condition second.
    root = module.instructions[module.computations[loop.called_computation_ids[0]].root_id]
    if root.opcode != "tuple" or element >= len(root.operand_ids):
        return None
    written = module.instructions[root.operand_ids[element]]
    stacked = None if trips is None else _stacked(loop, element, written, trips, module)
    if _result_name(written, ()):
        # A named write is the element's value, its name the row's; the stack it fills, where it is a scan's,
        # still filled through its loop's values (JAX 0.12.1.post3 names an anchored residual's producer, the
        # scan's own write into its stack: a stack's buffers read no stack, row 14091).
        return _Written(written, frozenset() if stacked is None else stacked.filling)
    return stacked


def _stacked(loop, element: int, written, trips: hlo.Trips, module: _Module) -> _Written | None:
    """The row a scan writes into its stacked output each step, state `element` of while `loop`, `written`
    the body's value for it: XLA keeps a loop's state in its initial elements' buffers, so a scan's stack is
    the buffer its broadcast fills, which carries no name, while each step's dynamic-update-slice writes the
    residual into it (row 13304: a scanned stack's residuals, gibibytes each, read unnamed at the step's
    peak). The update, where the loop provably writes every row of the element and nothing else: a broadcast
    fills the element at the loop's start; the body writes one whole row into the element's own state at the
    induction variable i or at n - 1 - i, itself, fused or not, run asynchronously or not (XLA:GPU's async
    fusion: an async-done of an async-start whose computation is the fusion); XLA's trip count annotation
    (WhileLoopBackendConfig) states i runs from 0 by 1 over n steps, n the stack's rows. Its values the loop
    fills it through (`_Written.filling`), where besides nothing reads them but the loop (`_written_alone`,
    `_started_alone`). None otherwise."""
    instructions, computations = module.instructions, module.computations
    # Each caller the write is made in, outermost first, with what its called computation holds: an
    # async-start's, then a fusion's.
    callers: list[tuple[Any, frozenset[int]]] = []
    # A bitcast moves no byte (XLA's, past layout assignment): the element is the write it views, a scanned
    # decoder's stack its fusion's update viewed as the state's shape (row 12463: a cold 4B start's 167 GiB of
    # stacked residuals read unnamed, no rung's recomputation priced to free them).
    put = _bitcast_of(written, instructions)
    # The positions the write's value is defined at on its way out: each async call's and fusion's, the
    # write's own.
    writes: set[tuple[int, tuple[int, ...]]] = {(put.id, ())}
    if put.opcode == "async-done":
        put = instructions[put.operand_ids[0]]
        if put.opcode != "async-start":
            return None
        writes.add((put.id, (1,)))
    while put.opcode in ("async-start", "fusion"):
        computation = computations[put.called_computation_ids[0]]
        callers.append((put, frozenset(instruction.id for instruction in computation.instructions)))
        put = instructions[computation.root_id]
        writes.add((put.id, ()))
    if put.opcode != "dynamic-update-slice" or not put.shape.dimensions:
        return None
    steps, counter = trips.steps, trips.counter
    if trips.init != 0 or trips.step != 1 or counter is None:
        return None
    # XLA's while names its body first; its one parameter is the loop's state.
    body = computations[loop.called_computation_ids[0]]
    [state_] = [instruction.id for instruction in body.instructions if instruction.opcode == "parameter"]

    def outside(instruction):
        # The body's instruction a called one is: each caller's parameter its operand, innermost first.
        for caller, called in reversed(callers):
            if instruction.opcode == "parameter" and instruction.id in called:
                instruction = instructions[caller.operand_ids[instruction.parameter_number]]
        return instruction

    def through(instruction, opcode: str):
        # The body's value `instruction` is, through each `opcode` in a caller or out of it.
        instruction = outside(instruction)
        while instruction.opcode == opcode:
            instruction = outside(instructions[instruction.operand_ids[0]])
        return instruction

    def state(instruction) -> int | None:
        # The body state's element `instruction` reads, if it reads one.
        if instruction.opcode != "get-tuple-element" or instruction.operand_ids[0] != state_:
            return None
        return instruction.tuple_index

    rows, *row = put.shape.dimensions
    update = instructions[put.operand_ids[1]]
    if (steps != rows or list(update.shape.dimensions) != [1, *row]
            # The element itself, viewed through bitcasts alone, never one laid out again: a copy moves its
            # elements (a square's transpose's copy back).
            or state(through(instructions[put.operand_ids[0]], "bitcast")) != element):
        return None
    # The row each step writes, its other starts clamped to 0 as it is whole: the counter itself, or a copy
    # of it (XLA:GPU's scan writes its forward's stacks at a copy of the counter: a 4B start's 26.7 GiB of
    # them read in no rung's scope, every remat priced to free nothing), never one passed through another op
    # (a bitcast to a signed type of its width takes a large count negative).
    index = through(instructions[put.operand_ids[2]], "copy")
    if index.opcode == "subtract":
        last = through(instructions[index.operand_ids[0]], "copy")
        if last.opcode != "constant" or _scalar(last) != rows - 1:
            return None
        index = through(instructions[index.operand_ids[1]], "copy")
    if state(index) != counter:
        return None
    initial = instructions[loop.operand_ids[0]]
    if initial.opcode != "tuple" or not _spread(instructions[initial.operand_ids[element]], instructions,
                                                computations):
        return None
    # What the row is, through the bitcasts, reshapes and copies on its way.
    row_value = _laid_out(outside(_laid_out(update, instructions)), instructions)
    zeros = _started_alone(loop, element, module)
    if zeros is None or not _written_alone(loop, element, written, put, module):
        return _Written(row_value)
    states = {(each.id, (element,)) for index in loop.called_computation_ids[:2]
              for each in computations[index].instructions if each.opcode == "parameter"}
    return _Written(row_value, frozenset({*writes, *states, zeros}))


def _started_alone(loop, element: int, module: _Module) -> tuple[int, tuple[int, ...]] | None:
    """The position defining the value while `loop`'s state `element` starts from (its initial tuple's
    element, through bitcasts; a getter's at its producer's output), where nothing but the loop reads it:
    its producer read through getters alone, each getter of that output and the value through its bitcasts
    read as the tuple's element alone, and the tuple by the loop alone. None where anything else reads it
    (a metric of the zeros, review of row 12463)."""
    initial = module.instructions[loop.operand_ids[0]]
    if [(reader.id, slot) for reader, slot in module.readers.get(initial.id, ())] != [(loop.id, 0)]:
        return None
    value = _bitcast_of(module.instructions[initial.operand_ids[element]], module.instructions)
    ends = {(initial.id, element)}
    if value.opcode != "get-tuple-element":
        return (value.id, ()) if _flows_to(value, ends, module, inward=False) else None
    # The producer's outputs read through getters alone: a reader of the whole tuple (a call taking it) may
    # read the zeros besides (review of row 12463).
    readers = [reader for reader, _ in module.readers.get(value.operand_ids[0], ())]
    if any(reader.opcode != "get-tuple-element" for reader in readers) or not all(
            _flows_to(getter, ends, module, inward=False)
            for getter in readers if getter.tuple_index == value.tuple_index):
        return None
    return value.operand_ids[0], (value.tuple_index,)


def _written_alone(loop, element: int, written, put, module: _Module) -> bool:
    """Whether while `loop` reads its state's `element` only to write it: in its body, the element's state
    reaches no reader but `put`'s target operand (`_stacked`'s dynamic-update-slice), through bitcasts and
    into the fusions and async calls passing it on as their parameters; `written`, the body's value for it,
    reaches none but the body's result at the element; its condition reads it nowhere. Then the loop's
    steps need none of the element's rows: a scan's stack, held for what reads it past the loop alone
    (row 12463: a scanned decoder's forward held 167 GiB of its stacks' in-loop values, which a step that
    saves none of their rows never builds)."""
    body, condition = (module.computations[index] for index in loop.called_computation_ids[:2])
    for computation, ends in ((body, {(put.id, 0)}), (condition, set())):
        # XLA's while body and condition each take the loop's state as their one parameter.
        [state] = [each for each in computation.instructions if each.opcode == "parameter"]
        for reader, _ in module.readers.get(state.id, ()):
            # The state read whole (a call taking the tuple) is read past any element's write.
            if reader.opcode != "get-tuple-element" or (reader.tuple_index == element
                                                         and not _flows_to(reader, ends, module)):
                return False
    # The write's own result, through the bitcasts viewing it, is the body's result at the element alone.
    return _flows_to(_bitcast_of(written, module.instructions), {(body.root_id, element)}, module,
                     inward=False)


def _flows_to(value, ends: set[tuple[int, int]], module: _Module, *, inward: bool = True) -> bool:
    """Whether every reader of `value` reads it as one of `ends` (an instruction's id and the operand slot
    it reads it in) or passes it on to one: through bitcasts, each moving no byte, and, `inward`, into the
    computation of a fusion or an async call taking it, as its parameter at its slot, which that
    computation returns nowhere (a fusion returning its operand passes it to what reads its result)."""
    passing = [value.id]
    seen: set[int] = set()
    returned: set[int] = set()
    while passing:
        if (at := passing.pop()) in seen:
            continue
        if at in returned:
            return False
        seen.add(at)
        for reader, slot in module.readers.get(at, ()):
            if (reader.id, slot) in ends:
                continue
            if reader.opcode == "bitcast":
                passing.append(reader.id)
            elif inward and reader.opcode in ("fusion", "async-start"):
                # An async call's operands are its start's output too: read through it by its own done
                # alone, no update between them (review of row 12463).
                if reader.opcode == "async-start" and [
                        user.opcode for user, _ in module.readers.get(reader.id, ())] != ["async-done"]:
                    return False
                called = module.computations[reader.called_computation_ids[0]]
                returned.add(called.root_id)
                passing.append(next(each.id for each in called.instructions
                                    if each.opcode == "parameter" and each.parameter_number == slot))
            else:
                return False
    return True


def _value_named(instruction, instructions, computations) -> tuple[tuple[str, ...], str]:
    """The checkpoint name of the value `instruction` makes, and the op that names or makes it: its own,
    else, through tuples, get-tuple-elements, the calls XLA kept and fusions, the nearest instruction
    naming the value whole, or its maker's own (`_projected`), as a buffer it defines is named (a scan's
    row a fusion or a jitted call makes, written into its stack: row 12463). The op is the first of them
    stating one, the instruction's, the naming one's, the maker's: the scope a remat rung reads it by."""
    made, within, passed, namer = _projected(instruction, (), instructions, computations,
                                             entered=frozenset({"fusion", "call"}))
    named = _result_name(instruction, ()) or passed or _result_name(made, within)
    ops = (instruction, *((namer,) if namer is not None else ()), made)
    return named, next((op.metadata.op_name for op in ops if op.metadata.op_name), "")


def _bitcast_of(instruction, instructions):
    """The value `instruction` views through its bitcasts, each moving no byte; `instruction` where it is
    none."""
    while instruction.opcode == "bitcast":
        instruction = instructions[instruction.operand_ids[0]]
    return instruction


def _laid_out(instruction, instructions):
    """The value `instruction` lays out again (a bitcast, a reshape, a copy, which keep its elements), through
    each; `instruction` where it is none."""
    while instruction.opcode in ("bitcast", "reshape", "copy"):
        instruction = instructions[instruction.operand_ids[0]]
    return instruction


def _spread(value, instructions, computations) -> bool:
    """Whether array `value` is one scalar broadcast, or a constant: a fusion's output or a multi-output
    fusion's element so made too."""
    value = _laid_out(value, instructions)
    element = None
    if value.opcode == "get-tuple-element":
        element, value = value.tuple_index, instructions[value.operand_ids[0]]
    if value.opcode == "fusion":
        value = instructions[computations[value.called_computation_ids[0]].root_id]
    if element is not None:
        if value.opcode != "tuple":
            return False
        value = instructions[value.operand_ids[element]]
    value = _laid_out(value, instructions)
    if value.opcode == "constant":
        return True
    return value.opcode == "broadcast" and not instructions[value.operand_ids[0]].shape.dimensions


def _scalar(constant) -> int | None:
    """Integer scalar `constant`'s value; None for any other."""
    literal = constant.literal
    for values in (literal.s32s, literal.s64s, literal.u32s, literal.u64s):
        if len(values) == 1:
            return int(values[0])
    return None


def _kind(allocation) -> str | None:
    """What `allocation` holds: an entry parameter's, an output's or temporaries; None for a constant's or a
    thread-local one."""
    if allocation.is_constant or allocation.is_thread_local:
        return None
    if allocation.is_entry_computation_parameter:
        return "parameter"
    return "output" if allocation.maybe_live_out else "temporary"


type Dims = tuple[frozenset[tuple[int, int]] | None, ...]
"""An array's provenance: for each of its dimensions the (argument, axis) pairs it descends from, empty where
its size descends from none (an iota's, a constant's, a closed-over constant's), None where no op on its path
states its dimensions (a custom call that states none)."""

_SAME_POSITIONS = frozenset((
    "abs", "acos", "acosh", "add", "and", "asin", "asinh", "atan2", "atanh", "bitcast-convert", "cbrt",
    "ceil", "clamp", "compare", "complex", "convert", "cosh", "cosine", "count-leading-zeros", "divide",
    "erf", "exp2",
    "exponential", "exponential-minus-one", "floor", "imag", "is-finite", "log", "log-plus-one", "log2",
    "logistic", "map", "maximum", "minimum", "mulhi", "multiply", "negate", "not", "or", "popcnt", "power",
    "real", "reduce-precision", "remainder", "round-nearest-afz", "round-nearest-even", "rsqrt", "select",
    "shift-left", "shift-right-arithmetic", "shift-right-logical", "sign", "sine", "sinh", "sqrt",
    "stochastic-convert", "subtract", "tan", "tanh", "xor", "copy", "reverse", "cholesky", "triangular-solve",
    "fft", "slice", "dynamic-slice", "pad", "dynamic-update-slice", "concatenate", "set-dimension-size",
    "add-dependency", "domain", "reduce-window", "select-and-scatter", "all-reduce", "all-reduce-start",
    "all-reduce-done", "all-gather", "reduce-scatter", "all-to-all", "collective-permute",
    "collective-broadcast",
))
"""Ops each of whose output dimensions descends from its array operands' dimensions at the same position
(every operand of the output's rank): those computing elementwise, slicing, padding, joining, reversing, or
exchanging an array across devices along a dimension it keeps."""

_DESCENDED_FROM_NONE = frozenset((
    "constant", "iota", "rng-bit-generator", "rng-get-and-update-state", "partition-id", "replica-id",
    "get-dimension-size", "after-all", "infeed", "recv", "recv-done", "rng",
))
"""Ops whose outputs' sizes descend from no parameter's axis."""


def provenance(module: hlo.Module, argument: Callable[[int], int | None] | None = None):
    """Each instruction's provenance in `module` (`hlo.walk`'s), by its id: an array's `Dims`, a tuple's a
    list of its elements'. Read through the dimension maps each op states (a dot's and a cuBLAS call's
    dimension numbers, a reduce's, broadcast's and transpose's dimensions, a reshape's and bitcast's merges, a
    gather's and a convolution's dimension numbers), into fusion, call and conditional bodies from their
    callers' operands, and over a while loop's body to a fixed point, a sort's and a scan's outputs their
    operands' positions; a custom call states its own in its `output_dims` frontend attribute (XLA's CUB sort
    read as a sort), else its dimensions are unknown. An instruction a computation called
    from several places reaches holds them all. `argument` maps an entry parameter to the call's argument it
    holds (`Assignment`)."""
    computations = {computation.id: computation for computation in module.computations}
    found: dict[int, Any] = {}

    def evaluate(computation, parameters):
        held: dict[int, Any] = {}
        shapes: dict[int, Any] = {}
        for instruction in computation.instructions:
            operands = [held[operand] for operand in instruction.operand_ids]
            operand_shapes = [shapes[operand] for operand in instruction.operand_ids]
            called = [computations[index] for index in instruction.called_computation_ids]
            value = _of(instruction, operands, operand_shapes, parameters, called, evaluate)
            held[instruction.id], shapes[instruction.id] = value, instruction.shape
            known = found.get(instruction.id)
            found[instruction.id] = value if known is None else _joined(known, value)
        return held[computation.root_id]

    entry = computations[module.entry_computation_id]
    evaluate(entry, {instruction.parameter_number: _parameter(
        instruction.parameter_number if argument is None else argument(instruction.parameter_number),
        instruction.shape, ()) for instruction in entry.instructions if instruction.opcode == "parameter"})
    return found


def _of(instruction, operands, operand_shapes, parameters,
        called, evaluate):
    """`instruction`'s provenance from its operands'."""
    opcode, shape = instruction.opcode, instruction.shape
    if opcode == "parameter":
        return parameters[instruction.parameter_number]
    if opcode in _DESCENDED_FROM_NONE:
        return _filled(shape, frozenset())
    if opcode == "tuple":
        return list(operands)
    if opcode in ("opt-barrier", "async-update"):
        return operands[0]
    if opcode == "get-tuple-element":
        return operands[0][instruction.tuple_index]
    if opcode in _SAME_POSITIONS:
        return _same_positions(shape, operands)
    if opcode in ("sort", "scatter", "scan"):
        return _reordered(opcode, shape, operands, operand_shapes)
    if opcode == "broadcast":
        dims: list[Any] = [frozenset()] * len(shape.dimensions)
        for axis, placed in enumerate(instruction.dimensions):
            dims[placed] = operands[0][axis]
        return tuple(dims)
    if opcode == "transpose":
        return tuple(operands[0][axis] for axis in instruction.dimensions)
    if opcode == "reshape":
        return _merged(operands[0], list(operand_shapes[0].dimensions), list(shape.dimensions))
    if opcode == "bitcast":
        return _bitcast(operands[0], operand_shapes[0], shape)
    if opcode == "dot":
        return _dot(operands[0], operands[1], instruction.dot_dimension_numbers)
    if opcode == "convolution":
        return _convolution(instruction, operands)
    if opcode == "reduce":
        return _reduced(instruction, operands, shape)
    if opcode == "gather":
        return _gathered(instruction, operands)
    if opcode in ("fusion", "call"):
        return evaluate(called[0], dict(enumerate(operands)))
    if opcode == "while":
        return _loop(operands[0], called, evaluate)
    if opcode == "conditional":
        joined = None
        for branch, operand in zip(called, operands[1:], strict=False):
            root = evaluate(branch, {0: operand})
            joined = root if joined is None else _joined(joined, root)
        return joined
    if opcode == "async-start":
        # ((its operands), (its wrapped computation's outputs), its context...).
        return [list(operands), evaluate(called[0], dict(enumerate(operands))),
                *(_filled(element, frozenset()) for element in shape.tuple_shapes[2:])]
    if opcode in ("all-gather-start", "collective-permute-start", "copy-start"):
        # (its operand, its output, its context...), the output its operand's.
        head = operands[0] if len(operands) == 1 else list(operands)
        return [head, head, *(_filled(element, frozenset()) for element in shape.tuple_shapes[2:])]
    if opcode in ("async-done", "all-gather-done", "collective-permute-done", "copy-done"):
        # The result lives in the start tuple, even when it is itself a tuple of arrays.
        return operands[0][1]
    if opcode == "custom-call":
        return _custom(instruction, operands, shape)
    return _filled(shape, None)


def _reordered(opcode, shape, operands, operand_shapes):
    """Scatter updates each destination independently. Sort permutes arrays of a common shape.
    An argsort's iota and every gather it indexes shrink with the keys. A scan's outputs keep their
    operands' positions (`_scanned`)."""
    if opcode == "scan":
        return _scanned(shape, operands, operand_shapes)
    if not shape.tuple_shapes:
        return operands[0]
    if opcode == "scatter":
        return list(operands[:len(shape.tuple_shapes)])
    return [_same_positions(shape.tuple_shapes[0], operands)] * len(shape.tuple_shapes)


def _scanned(shape, operands, operand_shapes):
    """A scan's provenance (a cumulative sum's): each output its operands' of its own shape at their positions
    (an output its input's, a carry its initial value's), unknown where no operand has its shape."""
    def alike(element):
        held = [operand for operand, given in zip(operands, operand_shapes, strict=True)
                if not given.tuple_shapes and list(given.dimensions) == list(element.dimensions)]
        return _same_positions(element, held) if held else _filled(element, None)

    if shape.tuple_shapes:
        return [alike(element) for element in shape.tuple_shapes]
    return alike(shape)


def _parameter(number: int | None, shape, index: tuple[int, ...]):
    """An entry parameter's provenance, numbered as the call's argument it is (`number`): each dimension its
    own axis; none for a parameter that is no argument (a closed-over constant, a token), whose sizes descend
    from none; an element of a tuple parameter by its index, which the pairs do not name, unknown."""
    if shape.tuple_shapes:
        return [_parameter(number, element, (*index, position))
                for position, element in enumerate(shape.tuple_shapes)]
    if number is None:
        return tuple(frozenset() for _ in shape.dimensions)
    if index:
        return tuple(None for _ in shape.dimensions)
    return tuple(frozenset({(number, axis)}) for axis in range(len(shape.dimensions)))


def _filled(shape, dimension: frozenset[tuple[int, int]] | None):
    """`shape`'s provenance with every dimension `dimension`."""
    if shape.tuple_shapes:
        return [_filled(element, dimension) for element in shape.tuple_shapes]
    return tuple(dimension for _ in shape.dimensions)


def _at(dims, index: Sequence[int]):
    """The provenance of the element at `index` of a value whose provenance is `dims` (a tuple's a list of its
    elements'), None where the value holds no such element."""
    for position in index:
        if not isinstance(dims, list) or position >= len(dims):
            return None
        dims = dims[position]
    return dims


def _union_dims(own, other):
    """An array's provenance `own` with another value of its buffer's, `other`, dimension by dimension; `own`
    as it is where `other` is no array of its rank (a view of another shape, a value not read)."""
    if not isinstance(own, tuple) or not isinstance(other, tuple) or len(own) != len(other):
        return own
    return tuple(_union(mine, theirs) for mine, theirs in zip(own, other, strict=True))


def _union(left: frozenset[tuple[int, int]] | None, right: frozenset[tuple[int, int]] | None
           ) -> frozenset[tuple[int, int]] | None:
    """Two dimensions' provenance together: unknown where either is."""
    return None if left is None or right is None else left | right


def _joined(left, right):
    """Two provenances of one shape together, dimension by dimension."""
    if isinstance(left, list) and isinstance(right, list):
        return [_joined(a, b) for a, b in zip(left, right, strict=True)]
    if isinstance(left, tuple) and isinstance(right, tuple) and len(left) == len(right):
        return tuple(_union(a, b) for a, b in zip(left, right, strict=True))
    raise ValueError(f"provenances of two shapes joined: {left!r}, {right!r}")


def _same_positions(shape, operands):
    """Each output dimension its operands' at its position: a tuple output's elements each their tuple
    operands' element, or the array operand at their index (a variadic collective's, reduce-window's)."""
    if shape.tuple_shapes:
        tuples = [operand for operand in operands if isinstance(operand, list)]
        return [_same_positions(element, [operand[index] for operand in tuples] if tuples
                                else [operands[index]]) for index, element in enumerate(shape.tuple_shapes)]
    rank = len(shape.dimensions)
    dims: list[Any] = [frozenset()] * rank
    for operand in operands:
        if isinstance(operand, tuple) and len(operand) == rank:
            dims = [_union(held, given) for held, given in zip(dims, operand, strict=True)]
    return tuple(dims)


def _merged(operand: Dims, sizes: list[int], merged: list[int]) -> Dims:
    """A reshape's provenance: each output dimension descends from each operand dimension whose span of the
    row-major index it overlaps (a dimension spans the strides from the product of the sizes after it to that
    times its own), so a merged dimension from all it merges and a split one's parts each from the one it
    splits; a dimension of size one spans none."""
    def spans(shape: list[int]) -> list[tuple[int, int]]:
        found, stride = [], 1
        for size in reversed(shape):
            found.append((stride, stride * size))
            stride *= size
        return list(reversed(found))

    given = spans(sizes)
    dims = []
    for low, high in spans(merged):
        descended: frozenset[tuple[int, int]] | None = frozenset()
        for axis, (start, end) in enumerate(given):
            if max(low, start) < min(high, end):
                descended = _union(descended, operand[axis])
        dims.append(descended)
    return tuple(dims)


def _bitcast(operand: Dims, operand_shape, shape) -> Dims:
    """A bitcast's provenance: a reshape of the dimensions as laid out, major to minor (its layout's), so a
    bitcast that transposes is read as one."""
    if (list(operand_shape.dimensions) == list(shape.dimensions)
            and list(operand_shape.layout.minor_to_major) == list(shape.layout.minor_to_major)):
        return operand
    source, target = _major_to_minor(operand_shape), _major_to_minor(shape)
    sizes = [operand_shape.dimensions[axis] for axis in source]
    targets = [shape.dimensions[axis] for axis in target]
    laid = _merged(tuple(operand[axis] for axis in source), sizes, targets)
    dims: list[frozenset[tuple[int, int]] | None] = [frozenset()] * len(shape.dimensions)
    for position, axis in enumerate(target):
        dims[axis] = laid[position]
    return tuple(dims)


def _major_to_minor(shape) -> list[int]:
    order = list(shape.layout.minor_to_major)
    return list(reversed(order)) if order else list(range(len(shape.dimensions)))


def _dot(lhs: Dims, rhs: Dims, numbers) -> Dims:
    """A dot's provenance: its batch dimensions, then the left operand's free ones, then the right's, each
    from those it is made of."""
    lhs_batch, rhs_batch = list(numbers.lhs_batch_dimensions), list(numbers.rhs_batch_dimensions)
    lhs_kept = set(lhs_batch) | set(numbers.lhs_contracting_dimensions)
    rhs_kept = set(rhs_batch) | set(numbers.rhs_contracting_dimensions)
    return (*(_union(lhs[a], rhs[b]) for a, b in zip(lhs_batch, rhs_batch, strict=True)),
            *(lhs[axis] for axis in range(len(lhs)) if axis not in lhs_kept),
            *(rhs[axis] for axis in range(len(rhs)) if axis not in rhs_kept))


def _convolution(instruction, operands) -> Dims:
    """A convolution's provenance: its batch dimension the input's, its feature dimension the kernel's output
    feature (with the input's feature or batch dimension where it groups them), each spatial dimension the
    input's and the kernel's at its place."""
    numbers, (lhs, rhs) = instruction.convolution_dimension_numbers, operands[:2]
    rank = 2 + len(numbers.output_spatial_dimensions)
    dims: list[frozenset[tuple[int, int]] | None] = [frozenset()] * rank
    dims[numbers.output_batch_dimension] = lhs[numbers.input_batch_dimension]
    feature = rhs[numbers.kernel_output_feature_dimension]
    if instruction.feature_group_count > 1:
        feature = _union(feature, lhs[numbers.input_feature_dimension])
    if instruction.batch_group_count > 1:
        feature = _union(feature, lhs[numbers.input_batch_dimension])
    dims[numbers.output_feature_dimension] = feature
    for output, given, kernel in zip(numbers.output_spatial_dimensions, numbers.input_spatial_dimensions,
                                     numbers.kernel_spatial_dimensions, strict=True):
        dims[output] = _union(lhs[given], rhs[kernel])
    return tuple(dims)


def _reduced(instruction, operands, shape):
    """A reduce's provenance: each output its input's dimensions but those it reduces, in order."""
    inputs = operands[:len(operands) // 2]
    removed = set(instruction.dimensions)
    outputs = [tuple(dimension for axis, dimension in enumerate(operand) if axis not in removed)
               for operand in inputs]
    return outputs if shape.tuple_shapes else outputs[0]


def _gathered(instruction, operands) -> Dims:
    """A gather's provenance: its offset dimensions the operand's it keeps, in order; its batch dimensions the
    start indices', in order, with an operand batching dimension's beside its indices' own; or as its
    `output_dims` frontend attribute states it, as a custom call's (`_custom`): a gather through a slot
    table its program generates, whose rows its caller proves (an expert dispatch's routes). One stated
    unknown (null) states nothing, nor one of another rank than the gather XLA compiled (its own,
    canonicalized past what its caller stated, a unit index dimension added): it is read as any gather."""
    stated = json.loads(instruction.frontend_attributes.map.get(OUTPUT_DIMS) or "[null]")
    if stated and stated[0] is not None and len(stated[0]) == len(instruction.shape.dimensions):
        return _stated_dims(stated[0], operands)
    numbers, (operand, indices) = instruction.gather_dimension_numbers, operands[:2]
    offsets = list(numbers.offset_dims)
    dropped = set(numbers.collapsed_slice_dims) | set(numbers.operand_batching_dims)
    kept = [axis for axis in range(len(operand)) if axis not in dropped]
    batched = dict(zip(numbers.start_indices_batching_dims, numbers.operand_batching_dims, strict=True))
    # Packed calls index the tokens through a generated slot table. Its iotas carry no argument
    # dimensions even when the number of slots is computed from the indexed axis at trace time.
    # An empty index lineage therefore leaves that extent unknown. Only a proven row axis can
    # earn a rematerialization saving.
    generated = any(operand[axis] != frozenset() for axis in numbers.start_index_map)
    indexed = [axis for axis in range(len(indices)) if axis != numbers.index_vector_dim]
    rank = len(offsets) + len(indexed)
    dims: list[frozenset[tuple[int, int]] | None] = [frozenset()] * rank
    batch, offset = iter(indexed), iter(kept)
    for axis in range(rank):
        if axis in offsets:
            dims[axis] = operand[next(offset)]
        else:
            index = next(batch)
            dims[axis] = indices[index]
            if index in batched:
                dims[axis] = _union(dims[axis], operand[batched[index]])
            elif generated and not dims[axis]:
                dims[axis] = None
    return tuple(dims)


def _loop(initial, called, evaluate):
    """A while loop's provenance: its state's, its body's output joined into it until the body adds nothing
    (sets only grow, so it ends); its condition reads that state too, so its own buffers (its parameter, a
    view of the loop's state XLA allocates apart: a ragged dot's groups loop's) descend as the state does."""
    body, condition = called[0], called[1:]  # XLA's while names its body first, its condition second.
    state = initial
    while True:
        joined = _joined(state, evaluate(body, {0: state}))
        if joined == state:
            for reading in condition:
                evaluate(reading, {0: state})
            return state
        state = joined


_SORTS = frozenset(("xla.gpu.ext.cub_sort_keys", "xla.gpu.ext.cub_sort_pairs"))
"""XLA's GPU sorts as custom calls (CUB's radix sort, which a large `sort` becomes): its sorted keys, and
values where it sorts pairs, then its scratch."""


def _custom(instruction, operands, shape):
    """A custom call's provenance: a CUB sort's as a sort's (`_SORTS`); a cuBLAS call's from its dot's
    dimension numbers, its workspace's from none; a kernel launch's as its `output_dims` frontend attribute
    states it (one list an output, one entry a dimension, each a list of [operand, axis] pairs, empty for a
    size descending from none, null for one unknown; `dew.nn.kernels.outputs`, a Rime launch's its
    kernel contract's, including a launch fused after partitioning), one it updates in place among them;
    an output any other call updates in place and
    states none of, its operand's, as a launch's `operand_dims` attribute states that operand where it does
    (a buffer a launch fills, whose own provenance is a constant's); else unknown.
    A launch's attributes alone state its outputs (`kernel_launch`): a library call XLA makes of an inlined
    composite's decomposition carries the composite's, which name operands it may not have (row 20131). The
    stated outputs are the call's arrays in order, however its results nest: a launch beside its scratch
    returns `((results...), scratch)`, its results the first arrays."""
    target = instruction.custom_call_target
    if target in _SORTS:
        # Each sorted output its operands' positions, as a `sort`'s (`_reordered`); its trailing scratch
        # none's.
        elements = list(shape.tuple_shapes) if shape.tuple_shapes else [shape]
        outputs = [_same_positions(element, operands) if index < len(operands)
                   else _filled(element, frozenset()) for index, element in enumerate(elements)]
        return outputs if shape.tuple_shapes else outputs[0]
    if xla_gemm(target):
        # Its own provenance its dot's, an accumulator it updates in place and its workspace alike.
        config = json.loads(instruction.backend_config or "{}")
        numbers = config.get("gemm_backend_config", {}).get("dot_dimension_numbers")
        if numbers is None:
            return _filled(shape, None)
        product = _dot(operands[0], operands[1], _Numbers(numbers))
        if shape.tuple_shapes:
            return [product, *(_filled(element, frozenset()) for element in shape.tuple_shapes[1:])]
        return product
    attributes = instruction.frontend_attributes.map if kernel_launch(target) else {}
    stated, filled = attributes.get(OUTPUT_DIMS), attributes.get("operand_dims")
    # An output's alias by its place among the call's results: a lone result's index empty, its place first.
    aliased = {tuple(alias.output_shape_index) or (0,): alias.operand_index
               for alias in instruction.output_operand_aliasing}
    if not (stated or aliased):
        return _filled(shape, None)
    given = json.loads(stated) if stated else []
    fills = json.loads(filled) if filled else []
    arrays = itertools.count()

    def output(element, path: tuple[int, ...]):
        if element.tuple_shapes:
            return [output(inner, (*path, at)) for at, inner in enumerate(element.tuple_shapes)]
        index = next(arrays)
        if index < len(given) and given[index] is not None:
            # As the launch states it, one it updates in place among them: an accumulator's sums of what
            # it adds (a Rime launch's dQ into the zeros it is handed), whatever buffer they start from.
            return _stated_dims(given[index], operands)
        if (path or (0,)) in aliased:
            # An operand updated in place (a ref a kernel adds into): its own, as its fill states it.
            operand = aliased[path or (0,)]
            fill = fills[operand] if operand < len(fills) else None
            return operands[operand] if fill is None else _stated_dims(fill, operands)
        # Stated unknown (null), or past the outputs stated (a kernel's scratch): unknown.
        return _filled(element, None)

    return output(shape, ())


STATED_ROWS = (-1, 0)
"""The dimension a stated value's axis names as the rows of the call it serves (`OUTPUT_DIMS`' "rows"):
of no argument the walk reads, a row of the step's whatever argument its rows came from, which every set of
the step's row dimensions holds (`dew.training.planning.batch_rows`). A grouped call's side taken to its
rows through a slot table its program generates (`axes.at_rows`) states its rows so."""


def _stated_dims(entries: list, operands) -> tuple[frozenset[tuple[int, int]] | None, ...]:
    """A stated value's dimensions (`_custom`), each as its [operand, axis] pairs descend, the step's rows
    where "rows" (`STATED_ROWS`), None where null."""
    return tuple(None if entry is None else frozenset({STATED_ROWS}) if entry == "rows"
                 else _from_operands(entry, operands) for entry in entries)


def _from_operands(entry: list[list[int]], operands) -> frozenset[tuple[int, int]] | None:
    descended: frozenset[tuple[int, int]] | None = frozenset()
    for operand, axis in entry:
        descended = _union(descended, operands[operand][axis])
    return descended


class _Numbers:
    """A dot's dimension numbers as a cuBLAS call's backend config states them (JSON: lists of strings), read
    as `DotDimensionNumbers` is."""

    def __init__(self, numbers: dict[str, list[str]]):
        for name in ("lhs_contracting_dimensions", "rhs_contracting_dimensions", "lhs_batch_dimensions",
                     "rhs_batch_dimensions"):
            setattr(self, name, [int(axis) for axis in numbers.get(name, [])])
