"""What a Mosaic GPU kernel's lowered module states that only the tests read: its launch walked thread by
thread (`mosaic_launch`: its grid, its scratch, each thread's barrier waits and tensor-core commits), the
commits a thread passes its own waits by (`unsynced_commits`, the race row 5671 wedged a B200 by) and a
grid's order within CUDA's (`mosaic_grid`): the compile gates' and the kernel tests' reads beside
`dew.nn.kernels.lowered`'s calls."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax.experimental.mosaic.gpu as mgpu
from jax._src.lib.mlir.dialects import gpu, nvvm
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.extend.mlir import ir

from dew.nn.kernels.lowered import _functions, _result_of


BARRIER_WAIT = "nvvm.mbarrier.try_wait.parity"
"""A thread's wait at a barrier's phase in a Mosaic GPU kernel's module (`BarrierRef.wait_parity`)."""


TENSOR_CORE_COMMIT = "llvm.nvvm.tcgen05.commit"
"""The LLVM intrinsics a tensor-core commit arrives at a barrier by (`llvm.call_intrinsic`'s `intrin`):
`.cg1` and `.cg2`, multicast or not."""


_WAIT_PTX = "mbarrier.try_wait.parity.shared::cta.b64 $0, [$1], $2, $3;"


def _waits_at(operation: ir.Operation) -> bool:
    """BarrierRef.wait_parity emits either NVVM or convergent inline PTX. The PTX predicate
    is the result ($0), so the shared address ($1) is still input zero."""
    return operation.name == BARRIER_WAIT or (
        operation.name == "llvm.inline_asm"
        and ir.StringAttr(operation.attributes["asm_string"]).value == _WAIT_PTX)


def _commit(operation: ir.Operation) -> tuple[ir.Value, ir.Value | None] | None:
    """The barrier address and optional issuing predicate of Mosaic's tensor-core commit."""
    if (operation.name == "llvm.call_intrinsic"
            and ir.StringAttr(operation.attributes["intrin"]).value.startswith(TENSOR_CORE_COMMIT)):
        return operation.operands[0], None
    if operation.name == "llvm.inline_asm":
        # Mosaic appends a predicate after the address and optional multicast mask.
        ptx = ir.StringAttr(operation.attributes["asm_string"]).value
        prefix, _, instruction = ptx.partition(" ") if ptx.startswith("@$") else ("", "", ptx)
        if instruction.startswith("tcgen05.commit.cta_group::"):
            return operation.operands[0], operation.operands[-1] if prefix else None
    return None


def unsynced_commits(module: bytes) -> list[str]:
    """Each tensor-core commit that can pass another warp's wait on the same barrier."""
    return mosaic_launch(module).unsynced


def mosaic_grid(module: bytes) -> tuple[int, int, int]:
    """The blocks one Mosaic module launches along CUDA's x, y and z: its `gpu.launch`'s grid, the constants
    Mosaic GPU builds its launch with (`mosaic.gpu.core._launch`), as CUDA takes them
    (`launches.CUDA_GRID`)."""
    kernel = mgpu.deserialized(module)
    with kernel.context:
        launches: list[gpu.LaunchOp] = []

        def inspect(op):
            if op.name == "gpu.launch":
                launches.append(op.opview)
            return ir.WalkResult.ADVANCE

        for function in _functions(kernel).values():
            function.walk(inspect, ir.WalkOrder.PRE_ORDER)
        if len(launches) != 1:
            raise ValueError(f"a Mosaic module of {len(launches)} launches, not one")
        (launch,) = launches
        x, y, z = (_value(size, None) for size in (launch.gridSizeX, launch.gridSizeY, launch.gridSizeZ))
    if x is None or y is None or z is None:
        raise ValueError(f"a Mosaic launch of no constant grid: {(x, y, z)}")
    return x, y, z


class MosaicLaunch(NamedTuple):
    """What one Mosaic module states of its launch (`mosaic_launch`)."""

    allocated: int | None
    """The dynamic shared memory its launch allocates, None where it states no constant size."""
    unsynced: list[str]
    """Each tensor-core commit that can pass another warp's wait on its barrier."""
    scratch: int | None
    """The shared memory scratch a Pallas lowering estimated it allocates (`mosaic_gpu.smem_scratch_bytes`),
    barriers apart; None where its module states none (a kernel built without Pallas)."""
    columns: int | None
    """The tensor memory columns that estimate allocates, its collective scratch's beside its own
    (`mosaic_gpu.tmem_scratch_cols`, `mosaic_gpu.tmem_collective_scratch_cols`); None where it states none."""


def _stated_scratch(kernel: ir.Module) -> tuple[int | None, int | None]:
    """The shared memory bytes and tensor memory columns a Pallas lowering states `kernel`'s scratch at, as
    integers on its module (`mgpu.core.SCRATCH_ATTRS`, which its compiled kernel's record keeps), each None
    where the module states none."""
    attributes = kernel.operation.attributes
    stated = {name: ir.IntegerAttr(attributes[f"mosaic_gpu.{name}"]).value
              for name in mgpu.core.SCRATCH_ATTRS if f"mosaic_gpu.{name}" in attributes}
    columns = (stated["tmem_scratch_cols"] + stated["tmem_collective_scratch_cols"]
               if {"tmem_scratch_cols", "tmem_collective_scratch_cols"} <= stated.keys() else None)
    return stated.get("smem_scratch_bytes"), columns


def mosaic_launch(module: bytes) -> MosaicLaunch:
    """Read the typed launch allocation, the scratch its lowering states and the commit hazards from one
    Mosaic module. An array scratch estimate excludes the allocation for barriers. A tensor-core commit can
    pass a wait when the warpgroup does not synchronize after waiting. Check each warp's own
    paths, including conditional arms, loop back edges and callee arguments."""
    kernel = mgpu.deserialized(module)
    found: list[str] = []
    with kernel.context:
        scratch, columns = _stated_scratch(kernel)
        functions = _functions(kernel)
        launches: list[tuple[str, gpu.LaunchOp]] = []
        commits = False
        # Every value a warp's walk reads by its thread (`_Walk`'s: a branch's selector, a loop's bounds, a
        # barrier's thread count and id, a commit's predicate), its walk decided by those values alone.
        decided: list[ir.Value] = []

        def inspect(name, op):
            nonlocal commits
            kind = op.name
            if kind == "gpu.launch":
                launches.append((name, op.opview))
            elif kind in ("scf.if", "scf.index_switch"):
                decided.append(op.operands[0])
            elif kind == "scf.for":
                decided.extend(op.operands[:2])
            elif kind == nvvm.BarrierOp.OPERATION_NAME:
                view = op.opview
                decided.extend(each for each in (view.numberOfThreads, view.barrierId) if each is not None)
            elif (commit := _commit(op)) is not None:
                commits = True
                if commit[1] is not None:
                    decided.append(commit[1])
            return ir.WalkResult.ADVANCE

        for name, function in functions.items():
            function.walk(lambda op, name=name: inspect(name, op), ir.WalkOrder.PRE_ORDER)
        allocated = None
        if len(launches) == 1 and (size := launches[0][1].dynamicSharedMemorySize) is not None:
            allocated = _value(size, None)
        if not commits:
            return MosaicLaunch(allocated, [], scratch, columns)
        for name, launch in launches:
            sizes = [_value(size, None)
                     for size in (launch.blockSizeX, launch.blockSizeY, launch.blockSizeZ)]
            block = tuple(size for size in sizes if size is not None)
            if len(block) != len(sizes):
                raise ValueError(f"{name}'s block states no constant size")
            # One walk for each warp whose thread decides every value its walk reads alike, and whose
            # warpgroup is the same (`_Walk.syncs` reads it): the warps of a role walk its paths once.
            walks, walked, deciding = [], {}, list(dict.fromkeys(decided))
            for first in range(0, math.prod(block), mgpu_utils.WARP_SIZE):
                thread = _Thread(first, block)
                decides = (first // mgpu_utils.WARPGROUP_SIZE, *(_value(value, thread) for value in deciding))
                if (walk := walked.get(decides)) is None:
                    walk = walked[decides] = _Walk(functions, thread)
                    walk.region(launch.regions[0], frozenset())
                walks.append(walk)
            for warp, walk in enumerate(walks):
                # A barrier another warp of its warpgroup waits at too, whose wait the commit may pass.
                lead = warp - warp % mgpu_utils.WARPS_IN_WARPGROUP
                shared = set().union(*(other.waits for at, other in enumerate(
                    walks[lead:lead + mgpu_utils.WARPS_IN_WARPGROUP], lead) if at != warp))
                found += [f"{name}, warp {warp}: a tensor-core commit arrives at barrier {barrier} after "
                          f"its wait there, which another warp of its warpgroup waits at too, with no "
                          f"warpgroup sync between"
                          for barrier in sorted(walk.unsynced, key=str)
                          if any(_aliases(barrier, each) for each in shared)]
    return MosaicLaunch(allocated, found, scratch, columns)


@dataclass(frozen=True)
class _Thread:
    """A thread of a launch: its index (`index`, along x, the block's threads numbered as Mosaic's warps and
    warpgroups are) and the block's sizes (`block`, x, y, z)."""

    index: int
    block: tuple[int, ...]


@dataclass
class _Walk:
    """One warp's walk of a kernel for `unsynced_commits`, from its first lane, `thread`: each barrier it
    waits at (`waits`), and each it commits at after a wait at it with no sync between (`unsynced`), a
    barrier its allocation and slot (`_barrier`); a callee's barrier arguments read as its caller's
    (`arguments`)."""

    functions: dict[str, ir.Operation]
    thread: _Thread
    waits: set = dataclasses.field(default_factory=set)
    unsynced: set = dataclasses.field(default_factory=set)
    arguments: dict = dataclasses.field(default_factory=dict)

    def region(self, body: ir.Region, waited: frozenset) -> frozenset:
        """The barriers waited at past `body` and no sync, from `waited` at its entry: along its blocks'
        successor edges where it has several (a block's entry the union of its predecessors' exits), the
        union of its exits'."""
        blocks = list(body.blocks)
        if not blocks:
            # An absent region (an `scf.if`'s else): its exit is its entry.
            return waited
        if len(blocks) == 1:
            return self.block(blocks[0], waited)
        entries: dict[int, frozenset] = {0: waited}
        exits = frozenset()
        pending = [0]
        while pending:
            index = pending.pop()
            left = self.block(blocks[index], entries[index])
            terminator = blocks[index].operations[-1].operation
            successors = list(terminator.successors)
            if not successors:
                exits |= left
            for successor, passed in zip(successors, _edge_operands(terminator), strict=True):
                at = next(place for place, each in enumerate(blocks) if each == successor)
                # A successor's arguments are what each edge into it passes, merged at a join.
                bound = False
                for argument, value in zip(successor.arguments, passed, strict=True):
                    incoming = self.arguments.setdefault(argument, set())
                    bound |= value not in incoming
                    incoming.add(value)
                if at not in entries or not left <= entries[at] or bound:
                    entries[at] = entries.get(at, frozenset()) | left
                    pending.append(at)
        return exits

    def block(self, block: ir.Block, waited: frozenset) -> frozenset:
        for inner in block.operations:
            waited = self.operation(inner.operation, waited)
        return waited

    def operation(self, operation: ir.Operation, waited: frozenset) -> frozenset:
        """The barriers waited at past `operation` and no sync, from `waited` before it."""
        name = operation.name
        if name not in _WALKED:
            # No wait, sync, commit, call, loop or branch: its regions', where it holds any.
            regions = operation.regions
            if not len(regions):
                return waited
            return frozenset().union(waited, *(self.region(each, waited) for each in regions))
        if _waits_at(operation):
            self.waits.add(barrier := _barrier(operation.operands[0], self.arguments))
            return waited | {barrier}
        if self.syncs(operation):
            return frozenset()
        if (commit := _commit(operation)) is not None:
            address, predicate = commit
            if predicate is None or _value(predicate, self.thread) != 0:
                barrier = _barrier(address, self.arguments)
                if any(_aliases(barrier, each) for each in waited):
                    self.unsynced.add(barrier)
            return waited
        if name == "func.call":
            callee = ir.FlatSymbolRefAttr(operation.attributes["callee"]).value
            if (called := self.functions.get(callee)) is None:
                return waited
            bound = {argument: {value}
                     for argument, value in zip(called.regions[0].blocks[0].arguments, operation.operands,
                                                strict=True)}
            self.arguments.update(bound)
            try:
                return self.region(called.regions[0], waited)
            finally:
                for argument in bound:
                    del self.arguments[argument]
        if name in ("scf.for", "scf.while"):
            # A loop's turn starts where the last left it (a while's condition, then its body): to the fixed
            # point, none run too. A for loop leaves from its head, past its last turn where constants make
            # it turn at least once; a while loop past its condition.
            entry = waited
            while True:
                turned = entry
                for each in operation.regions:
                    turned = self.region(each, turned)
                if (entry | turned) == entry:
                    break
                entry |= turned
            if name == "scf.while":
                return self.region(operation.regions[0], entry)
            return turned if self.turns(operation) else entry
        if name in ("scf.if", "scf.index_switch"):
            return frozenset().union(*(self.region(each, waited) for each in self.taken(operation)))
        return frozenset().union(waited, *(self.region(each, waited) for each in operation.regions))

    def turns(self, loop: ir.Operation) -> bool:
        """Whether an `scf.for` turns at least once: its bounds constants (`_value`), its lower below its
        upper."""
        lower, upper = (_value(bound, self.thread) for bound in loop.operands[:2])
        return lower is not None and upper is not None and lower < upper

    def syncs(self, operation: ir.Operation) -> bool:
        """Whether `operation` syncs every warp of the walk's warpgroup: the block's barrier (`gpu.barrier`,
        an `nvvm.barrier` of no thread count) or the warpgroup's own (`mgpu_utils.warpgroup_barrier`,
        `mgpu_utils.WARPGROUP_SIZE` threads); a barrier of fewer threads (a warp's) or another warpgroup's
        syncs none of its other warps."""
        if operation.name == "gpu.barrier":
            return True
        # The name first: an operation's view is built only for a barrier.
        if operation.name != nvvm.BarrierOp.OPERATION_NAME:
            return False
        if not isinstance(view := operation.opview, nvvm.BarrierOp):
            return False
        if view.numberOfThreads is None:
            return True
        if view.barrierId is None:
            # Barrier 0, the block's own, of fewer threads than the block: no warpgroup's rendezvous.
            return False
        threads, barrier = _value(view.numberOfThreads, self.thread), _value(view.barrierId, self.thread)
        group = self.thread.index // mgpu_utils.WARPGROUP_SIZE
        return threads == mgpu_utils.WARPGROUP_SIZE and barrier == group + 1

    def taken(self, branch: ir.Operation) -> list[ir.Region]:
        """The regions of `branch` the walk's thread can take: the one its value selects where the thread's
        index alone decides it (`_value`), every one otherwise (an absent else among them)."""
        selector = _value(branch.operands[0], self.thread)
        if branch.name == "scf.if":
            then, otherwise = branch.regions
            return [otherwise] if selector == 0 else [then] if selector is not None else [then, otherwise]
        default, *cases = branch.regions
        if selector is None:
            return [default, *cases]
        values = list(ir.DenseI64ArrayAttr(branch.attributes["cases"]))
        return [cases[values.index(selector)] if selector in values else default]


_WALKED = frozenset({BARRIER_WAIT, "llvm.inline_asm", "llvm.call_intrinsic", "gpu.barrier",
                     nvvm.BarrierOp.OPERATION_NAME, "func.call", "scf.for", "scf.while", "scf.if",
                     "scf.index_switch"})
"""The operations a warp's walk reads beyond their regions (`_Walk.operation`): a wait (`_waits_at`), a sync
(`_Walk.syncs`), a commit (`_commit`), a call, a loop or a branch."""


_INTEGER_OPS: dict[str, Callable[[int, int], int]] = {
    "arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b, "arith.muli": lambda a, b: a * b,
    "arith.divui": lambda a, b: a // b, "arith.divsi": lambda a, b: int(a / b),
    "arith.remui": lambda a, b: a % b,
    "arith.remsi": lambda a, b: int(math.fmod(a, b)), "arith.andi": lambda a, b: a & b,
    "arith.ori": lambda a, b: a | b, "arith.xori": lambda a, b: a ^ b, "arith.shli": lambda a, b: a << b,
    "arith.shrui": lambda a, b: a >> b, "arith.maxsi": max, "arith.minsi": min, "arith.maxui": max,
    "arith.minui": min}


_COMPARISONS = [lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a < b, lambda a, b: a <= b,
                lambda a, b: a > b, lambda a, b: a >= b, lambda a, b: a < b, lambda a, b: a <= b,
                lambda a, b: a > b, lambda a, b: a >= b]
"""`arith.cmpi`'s predicates in their order (eq, ne, slt, sle, sgt, sge, ult, ule, ugt, uge)."""


def _value(value: ir.Value, thread: _Thread | None) -> int | None:
    """`value` where the constants and `thread`'s index and block (`gpu.thread_id`, `gpu.block_dim`) alone
    make it, through integer arithmetic, casts and a lane shuffle (`nvvm.shfl.sync`, the first lane's own
    value); None where anything else enters it."""
    if (operation := _result_of(value)) is None:
        return None
    name = operation.name
    if name == "arith.constant":
        constant = operation.attributes["value"]
        return constant.value if isinstance(constant, ir.IntegerAttr) else None
    if name in ("gpu.thread_id", "gpu.block_dim"):
        if thread is None:
            return None
        along = "xyz".index(str(operation.attributes["dimension"])[-2])
        return thread.block[along] if name == "gpu.block_dim" else thread.index if along == 0 else 0
    if name in ("arith.index_cast", "arith.index_castui", "arith.extui", "arith.extsi", "arith.trunci"):
        return _value(operation.operands[0], thread)
    if name == "nvvm.shfl.sync":
        return _value(operation.operands[1], thread)
    if name in _INTEGER_OPS or name == "arith.cmpi":
        a, b = (_value(operand, thread) for operand in operation.operands)
        if a is None or b is None:
            return None
        if name == "arith.cmpi":
            return int(_COMPARISONS[ir.IntegerAttr(operation.attributes["predicate"]).value](a, b))
        return _INTEGER_OPS[name](a, b)
    if name == "arith.select":
        chosen = _value(operation.operands[0], thread)
        return None if chosen is None else _value(operation.operands[1 if chosen else 2], thread)
    return None


def _barrier(value: ir.Value, arguments: dict, seen: frozenset = frozenset()
             ) -> tuple[frozenset, int | None]:
    """The barrier a barrier operand addresses: the arrays it may be one of, each the byte offset in the
    kernel's dynamic shared memory of the view its address is computed from (through a cast's, pointer
    arithmetic's or struct field's first operand; a block's or callee's argument, each value passed to it,
    `arguments`), else the operand's own text; and its slot in them, the index its address takes
    (`llvm.getelementptr`'s) where constants give it alike on every path, 0 where it takes none, None where
    a run's value does (`_aliases`)."""
    slot: int | None = 0
    while True:
        if (operation := _result_of(value)) is None:
            if value in seen:
                # A loop's argument fed by itself: what its other edges pass, at a slot a run's value moves.
                return frozenset(), None
            if not (incoming := arguments.get(value)):
                return frozenset({str(value)}), slot
            found = [_barrier(each, arguments, seen | {value}) for each in incoming]
            slots = {each_slot for _, each_slot in found}
            joined = slots.pop() if len(slots) == 1 else None
            return (frozenset().union(*(arrays for arrays, _ in found)),
                    None if joined is None or slot is None else slot + joined)
        if operation.name == "llvm.getelementptr":
            index = _gep_index(operation)
            slot = None if index is None or slot is None else slot + index
        if operation.name == "memref.view" and (
                (memory := _result_of(operation.operands[0])) is not None
                and memory.name == "gpu.dynamic_shared_memory"
                and (offset := _result_of(operation.operands[1])) is not None):
            return frozenset({ir.IntegerAttr(offset.attributes["value"]).value}), slot
        if not operation.operands:
            return frozenset({str(value)}), slot
        value = operation.operands[0]


def _edge_operands(terminator: ir.Operation) -> list[list[ir.Value]]:
    """What a branch passes each of its successors' arguments: its trailing operands, in its successors'
    order, as many each as its block takes (`cf.br`, `cf.cond_br`, `llvm.br`, `llvm.cond_br`)."""
    counts = [len(successor.arguments) for successor in terminator.successors]
    operands = list(terminator.operands)
    passed = operands[len(operands) - sum(counts):]
    edges, start = [], 0
    for count in counts:
        edges.append(passed[start:start + count])
        start += count
    return edges


DYNAMIC_INDEX = -2**31
"""`llvm.getelementptr`'s `rawConstantIndices` entry for an index an operand gives."""


def _gep_index(operation: ir.Operation) -> int | None:
    """A one-index `llvm.getelementptr`'s index: its constant, or its operand's where constants make it
    (`_value`); None for another or for a run's value."""
    raw = list(ir.DenseI32ArrayAttr(operation.attributes["rawConstantIndices"]))
    if len(raw) != 1:
        return None
    return _value(operation.operands[1], None) if raw[0] == DYNAMIC_INDEX else raw[0]


def _aliases(one: tuple, other: tuple) -> bool:
    """Whether two barriers (`_barrier`) may be one: an array both may be of, and one slot unless constants
    give each another."""
    return bool(one[0] & other[0]) and (one[1] is None or other[1] is None or one[1] == other[1])
