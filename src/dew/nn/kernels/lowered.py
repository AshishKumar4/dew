"""The kernel calls a lowered program makes, read from its StableHLO: each custom call, each kernel launch it
expands into (Pallas-Triton's and Mosaic GPU's, with the config each states), and how many times each runs
per program call, every enclosing loop counted. The kernels layer's reader of its launches, read by the kernel
reports (`templates.report`), the compile gates and the training lowering (`dew.training._lowering`)."""

from __future__ import annotations

import dataclasses
import json
import math
from collections import Counter
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.experimental.mosaic.gpu as mgpu
from jax._src.lib.mlir.dialects import gpu, nvvm
from jax.experimental.mosaic.gpu import utils as mgpu_utils
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import stablehlo

from dew.nn.kernels.templates import compiling, kernel_names
from dew.telemetry.instrumentation import (
    BOUNDED,
    LAUNCH,
    MODEL_FLOPS,
    call_weights,
    counted_trips,
    custom_call_kind,
)

if TYPE_CHECKING:
    from dew.nn.kernels.templates import assembled

Typed = tuple[tuple[int, ...], str]
"""An array as a kernel call reads or returns it: its shape and its element type."""


@dataclass(frozen=True)
class KernelCall:
    """One kernel call of a lowered program: its `kind` (`instrumentation.custom_call_kind`: a Pallas
    kernel's compiler, 'triton', 'mosaic_gpu' or 'mosaic_tpu', a library's 'gemm', 'convolution' or
    'attention', or None for a call nothing sizes), its kernel's `name` (Triton's config names it, a
    Mosaic TPU call's `kernel_name`, a Mosaic GPU call's location, the name-stack entry its `mpmd_map`
    lowers under, its kernel's hash where its location names none; any other call's target), a Pallas
    kernel's IR as Pallas serialized it (Triton IR or Mosaic's module bytecode), its `config` (Triton's
    warps and stages, a Mosaic GPU kernel's hash), its kernel's stated FLOPs (its cost estimate) or None,
    and the digest its kernel's name (a Mosaic GPU call's location) carries: its kernel's identity within
    the launch that traced it (`launch_names.named`), or None."""

    kind: str | None
    name: str
    ir: bytes
    config: str
    flops: float | None
    launch: str | None = None
    model_flops: float | None = None
    """The model's share of `flops` a Mosaic GPU kernel declares (`instrumentation.MODEL_FLOPS`, its launch's
    `model_flops`), None where it declares none."""
    signature: tuple[tuple[Typed, ...], tuple[Typed, ...]] = ((), ())
    """The arrays the call reads and returns (`typed`), each as its shape and element type as its program
    reads them: a device's shard's where the call runs per shard (within a `shard_map`), the whole array's
    otherwise; what a device's call is, operand for operand and result for result."""
    bounded: bool = False
    """Whether a Pallas kernel declares the work it states the most its data takes, not its count
    (`instrumentation.BOUNDED`, its launch's `bounded`: a grouped GEMM's)."""
    caller: str | None = None
    """The launch that traced a Mosaic GPU kernel, as its call's caller states it
    (`launch_names.launch_declared`), beside its name, or an FFI kernel, as its call's frontend attribute
    states it (`instrumentation.LAUNCH`); None where its call states none."""

    @property
    def operands(self) -> tuple[tuple[int, ...], ...]:
        """The shapes of the arrays the call reads (`signature`'s)."""
        return tuple(shape for shape, _ in self.signature[0])

    @property
    def launched(self) -> str | None:
        """The digest of the launch that traced the call's kernel: its caller's, else its name's, which is its
        launch's where the launch states no kernel's part (`launch_names.named`; a Triton kernel's name
        whole)."""
        return self.caller or self.launch or kernel_names.kernel_of(self.name)[1]


@dataclass(frozen=True)
class CustomCall:
    """One custom call of a lowered program: its target, the shapes of the arrays it reads and writes, and
    the element types of those it reads (MLIR's spelling, `i32`, `bf16`)."""

    target: str
    operands: tuple[tuple[int, ...], ...]
    results: tuple[tuple[int, ...], ...]
    operand_types: tuple[str, ...] = ()


def _functions(module: ir.Module) -> dict[str, ir.Operation]:
    return {ir.StringAttr(op.attributes["sym_name"]).value: op.operation
            for op in module.body.operations if op.operation.name == "func.func"}


def _read[T](lowered: jax.stages.Lowered, read: Callable[[ir.Operation], T | None], *,
             unrun: bool = False, every_branch: bool = False, weighted: bool = True,
             calls_only: bool = False) -> list[tuple[T, float]]:
    """Visit an operation once, at its first call in lowering order. Callers that only
    inspect the compiled inventory need neither branch costs nor execution counts."""
    module = lowered.compiler_ir(dialect="stablehlo")
    assert module is not None, "a lowered program always has its StableHLO module"
    with module.context:
        functions = _functions(module)
        walks = _Functions(functions, calls_only, weighted, every_branch)
        for name in functions:
            walks.function(name)
        runs = call_weights(walks.callees, "main") if weighted else {}
        found: list[tuple[T, float]] = []

        def visit(name: str) -> None:
            steps = walks.steps.pop(name, ())
            times = runs[name] if weighted else 1.0
            if not times and not unrun:
                return
            for operation, count, callee in steps:
                if (made := read(operation)) is not None:
                    found.append((made, times * count if times and count else 0.0))
                if callee in walks.steps:
                    visit(callee)

        visit("main")
        for name in tuple(walks.steps):
            if name in walks.steps:
                visit(name)
        return found


class _Functions:
    """One StableHLO traversal. Record local multiplicities before propagating caller counts.
    Each function's cost is available to an enclosing conditional as soon as its body returns."""

    def __init__(self, functions, calls_only, weighted, every_branch):
        self.functions = functions
        self.calls_only = calls_only
        self.weighted = weighted
        self.every_branch = every_branch
        self.steps: dict[str, list] = {}
        self.flops: dict[str, float] = {}
        self.callees: dict[str, dict[str, float]] = {}

    def function(self, name: str) -> float:
        if name not in self.flops:
            self.flops[name] = 0.0
            steps = self.steps[name] = []
            self.flops[name] = self._visit(self.functions[name], steps, 1.0)
            if self.weighted:
                calls = self.callees[name] = {}
                for _, count, callee in steps:
                    if callee is not None:
                        calls[callee] = calls.get(callee, 0.0) + count
        return self.flops[name]

    def _visit(self, op: ir.Operation, steps: list, count: float) -> float:
        name = op.name
        callee = ir.FlatSymbolRefAttr(op.attributes["callee"]).value if name == "func.call" else None
        if not self.calls_only or callee is not None or name == "stablehlo.custom_call":
            steps.append((op, count, callee))
        if len(op.regions) == 0:
            if not self.weighted or self.every_branch:
                return 0.0
            if callee is not None and callee in self.functions:
                return self.function(callee)
            if name == "stablehlo.custom_call":
                target = ir.StringAttr(op.attributes["call_target_name"]).value
                kind = custom_call_kind(target)
                if kind in ("mosaic_gpu", "triton"):
                    return stated_flops(ir.DictAttr(op.attributes["mhlo.backend_config"])) or 0.0
                if kind == "mosaic_tpu":
                    return _tpu_config(op.attributes).get("cost_estimate", {}).get("flops") or 0.0
            return 0.0

        branch = self.weighted and name in ("stablehlo.case", "stablehlo.if") and len(op.regions) > 1
        costs, starts = [], []
        for index, region in enumerate(op.regions):
            starts.append(len(steps))
            factor = _trips(op) if self.weighted and name == "stablehlo.while" and index == 1 else 1.0
            within = count * factor if count and factor else 0.0
            cost = sum(self._visit(inner.operation, steps, within)
                       for block in region.blocks for inner in block.operations)
            costs.append(cost * factor if cost and factor else 0.0)
        if branch:
            chosen = _selected(op)
            if chosen is None and not self.every_branch:
                chosen = costs.index(max(costs))
            if chosen is not None:
                # A conditional can lower both arms even when its selector is a constant.
                starts.append(len(steps))
                for index, start in enumerate(starts[:-1]):
                    if index != chosen:
                        for i in range(start, starts[index + 1]):
                            inner, _, called = steps[i]
                            steps[i] = inner, 0.0, called
                return costs[chosen]
        return sum(costs)


def _selected(conditional: ir.Operation) -> int | None:
    """A constant selector picks just one branch, including when querying possible reach."""
    held = _constant(conditional.operands[0])
    if held is None:
        return None
    if conditional.name == "stablehlo.if":
        return 0 if held else 1
    return held if 0 <= held < len(conditional.regions) else len(conditional.regions) - 1


def _trips(loop: ir.Operation) -> float:
    """The trip count of a `stablehlo.while` that counts one integer it carries from a constant start, by a
    constant positive step, while below a constant bound (the loop `scan` and `fori_loop` with static bounds
    lower to), by the rule `instrumentation.counted_trips` reads an executable's loop by; where that bound is
    one side of an `and`, at most its trips, a bound as a branch's every side is counted; none where its
    condition is a constant false. Infinite for any other loop."""
    condition, body = (region.blocks[0] for region in loop.regions)
    if _constant(_terminator(condition).operands[0]) == 0:
        return 0.0
    root = _result_of(_terminator(condition).operands[0])
    sides = ([_result_of(side) for side in root.operands] if root is not None and root.name == "stablehlo.and"
             else [root])
    return min((_compared_trips(loop, body, compare) for compare in sides), default=math.inf)


def _compared_trips(loop: ir.Operation, body: ir.Block, compare: ir.Operation | None) -> float:
    """`_trips` of `loop` by `compare`, its condition's counted bound, or infinite where it is none."""
    if compare is None or compare.name != "stablehlo.compare" or stablehlo.ComparisonDirectionAttr(
            compare.attributes["comparison_direction"]).value != "LT":
        return math.inf
    counter, bound = (operand.maybe_downcast() for operand in compare.operands)
    if not isinstance(counter, ir.BlockArgument):
        return math.inf
    index, limit = counter.arg_number, _constant(bound)
    start = _constant(loop.operands[index].maybe_downcast())
    stepped = _result_of(_terminator(body).operands[index])
    step = None
    if stepped is not None and stepped.name == "stablehlo.add":
        sides = [operand.maybe_downcast() for operand in stepped.operands]
        if any(isinstance(side, ir.BlockArgument) and side.arg_number == index and side.owner == body
               for side in sides):
            step = next((value for value in map(_constant, sides) if value is not None), None)
    kind = ir.RankedTensorType(counter.type).element_type.maybe_downcast()
    if limit is None or start is None or step is None or not isinstance(kind, ir.IntegerType):
        return math.inf
    # A compare states its type's signedness; one that states none (or NOTYPE) compares as its operands'
    # type is, an unsigned integer's unsigned and a signless or signed one's signed.
    stated = "compare_type" in compare.attributes and stablehlo.ComparisonTypeAttr(
        compare.attributes["compare_type"]).value
    unsigned = stated == "UNSIGNED" or (stated in (False, "NOTYPE") and kind.is_unsigned)
    return counted_trips(start, limit, step, kind.width, signed=not unsigned)


def _terminator(block: ir.Block) -> ir.Operation:
    """The last operation of `block`, its terminator (a region's `stablehlo.return`)."""
    return list(block.operations)[-1].operation


def _result_of(value: ir.Value) -> ir.Operation | None:
    """The operation `value` is a result of; None where it is a block's argument."""
    value = value.maybe_downcast()
    return value.owner.operation if isinstance(value, ir.OpResult) else None


def _constant(value: ir.Value) -> int | None:
    """The integer a scalar `stablehlo.constant` holds where `value` is its result; None otherwise."""
    made = _result_of(value)
    if made is None or made.name != "stablehlo.constant":
        return None
    held = made.attributes["value"].maybe_downcast()
    if not isinstance(held, ir.DenseIntElementsAttr) or not held.is_splat:
        return None
    return ir.IntegerAttr(held.get_splat_value()).value


def _read_calls[T](lowered: jax.stages.Lowered, read: Callable[[str, ir.Operation], T | None], *,
                   unrun: bool = False, every_branch: bool = False, weighted: bool = True
                   ) -> list[tuple[T, float]]:
    """What `read` makes of each custom call a lowered program makes, given its target and its
    operation, in the order JAX lowered them, each once with the times it runs (`_read`, `unrun` its):
    the calls it makes something of."""
    def call(operation: ir.Operation) -> T | None:
        if operation.name != "stablehlo.custom_call":
            return None
        return read(ir.StringAttr(operation.attributes["call_target_name"]).value, operation)

    return _read(lowered, call, unrun=unrun, every_branch=every_branch, weighted=weighted, calls_only=True)


def read_operations[T](lowered: jax.stages.Lowered, read: Callable[[ir.Operation], T | None]) -> list[T]:
    """What `read` makes of each operation it makes something of in a lowered program's StableHLO module,
    every region's (an unreached function's too), each once, in the order JAX lowered them (`_read`)."""
    return [made for made, _ in _read(lowered, read, unrun=True, weighted=False)]


def frontend_attributes(operation: ir.Operation) -> dict[str, str]:
    """An operation's frontend attributes (`mhlo.frontend_attributes`), each its string."""
    return _frontend(operation.attributes)


def operations(lowered: jax.stages.Lowered) -> list[str]:
    """The name of every operation a lowered program's StableHLO module holds, as lowered (`_read`), each once
    (a collective a `shard_map` body issues among them, `stablehlo.all_gather`)."""
    return [name for name, _ in _read(lowered, lambda operation: operation.name)]


def typed(values) -> tuple[Typed, ...]:
    """Each ranked tensor of `values`, a lowered operation's operands or results, in order, as its shape and
    element type (MLIR's spelling, `bf16`): every reader of a lowered call's arrays reads them here."""
    ranked = [kind for kind in (value.type for value in values) if isinstance(kind, ir.RankedTensorType)]
    return tuple((tuple(kind.shape), str(kind.element_type)) for kind in ranked)


def custom_calls(lowered: jax.stages.Lowered) -> list[CustomCall]:
    """Every custom call a lowered program makes, as lowered (`_read`), each once."""
    def call(target: str, operation: ir.Operation) -> CustomCall:
        reads, returns = typed(operation.operands), typed(operation.results)
        return CustomCall(target, tuple(shape for shape, _ in reads), tuple(shape for shape, _ in returns),
                          tuple(kind for _, kind in reads))

    return [found for found, _ in _read_calls(lowered, call)]


def kernel_calls(lowered: jax.stages.Lowered, *, unrun: bool = False) -> list[KernelCall]:
    """Every kernel call a lowered program makes, as lowered (`_read`), each lowering once (`kernel_launches`
    with the times each runs): each custom call but those that run no matmul
    (`instrumentation.custom_call_kind`), the launches one dispatch expands into, forward and backward,
    which only the lowered program shows (a dispatch's `generation.Route` holds its decision alone); with
    `unrun`, also those no run reaches, which JAX compiles all the same."""
    return [call for call, _ in _read_calls(lowered, kernel_call, unrun=unrun, weighted=not unrun)]


def kernel_launches(lowered: jax.stages.Lowered, *, unrun: bool = False) -> list[tuple[KernelCall, float]]:
    """Each of `kernel_calls`, once, with the times it runs a call of the program (`_read`): from every
    layer that calls a kernel lowered once, and every trip of a loop around it; infinite where a loop
    around it states no static count."""
    return _read_calls(lowered, kernel_call, unrun=unrun)


def reached_calls(lowered: jax.stages.Lowered) -> list[KernelCall]:
    """The kernel calls some run of a lowered program may make (`_read` with `every_branch`): each in a
    function a call reaches, every branch of a conditional alike (no reading of the program decides which a
    run takes), none behind a loop of no trips, which JAX still lowers."""
    return [call for call, times in _read_calls(lowered, kernel_call, every_branch=True) if times > 0]


def kernel_call(target: str, operation: ir.Operation) -> KernelCall | None:
    """The `KernelCall` of a custom call `operation` to `target`, None for one that runs no matmul
    (`instrumentation.custom_call_kind`): `kernel_calls`' each, and each a compile compiles alone
    (`compiled_alone`)."""
    kind = custom_call_kind(target)
    if kind == "no_matmul":
        return None
    return dataclasses.replace(_kernel_call(kind, target, operation),
                               signature=(typed(operation.operands), typed(operation.results)))


def stated_flops(config: ir.DictAttr) -> float | None:
    """The FLOPs a GPU Pallas call's backend config states (`cost_estimate_json`: Mosaic GPU's, and Triton's
    as the fork lowers it), None where it states none; read without copying the GPU module or decoding its
    launch name."""
    if "cost_estimate_json" not in config:
        return None
    return json.loads(ir.StringAttr(config["cost_estimate_json"]).value).get("flops")


def _tpu_config(attributes) -> dict:
    return json.loads(ir.StringAttr(attributes["backend_config"]).value)["custom_call_config"]


def _kernel_call(kind: str | None, target: str, operation: ir.Operation) -> KernelCall:
    """The `KernelCall` of a custom call `operation` of `kind` to `target`."""
    attributes = operation.attributes
    metadata = _frontend(attributes)
    if kind == "triton":
        # Its estimate as the fork's Pallas-Triton lowering states it, Mosaic GPU's way (`_stated_flops`).
        config = ir.DictAttr(attributes["mhlo.backend_config"])
        return KernelCall(kind, ir.StringAttr(config["name"]).value, ir.StringAttr(config["ir"]).value_bytes,
                          f"warps={ir.IntegerAttr(config['num_warps']).value} "
                          f"stages={ir.IntegerAttr(config['num_stages']).value}", stated_flops(config),
                          model_flops=_model_flops(metadata))
    if kind == "mosaic_gpu":
        config = ir.DictAttr(attributes["mhlo.backend_config"])
        hashed = ir.StringAttr(config["kernel_hash"]).value_bytes.hex()[:16]
        named = _kernel_name(operation.location)
        # A call whose location names no kernel is named by its kernel's hash, apart from every other.
        return KernelCall(kind, named[0] if named else hashed, ir.StringAttr(config["module"]).value_bytes,
                          hashed, stated_flops(config), named[1] if named else None, _model_flops(metadata),
                          bounded=metadata.get(BOUNDED) == "1", caller=metadata.get(LAUNCH))
    if kind == "mosaic_tpu":
        config = _tpu_config(attributes)
        return KernelCall(kind, ir.StringAttr(attributes["kernel_name"]).value, config["body"].encode(), "",
                          config.get("cost_estimate", {}).get("flops"), None, _model_flops(metadata),
                          bounded=metadata.get(BOUNDED) == "1")
    # Another's (an FFI kernel's) launch its frontend attribute's (`instrumentation.LAUNCH`).
    return KernelCall(kind, target, b"", "", None, caller=metadata.get(LAUNCH))


def _frontend(attributes) -> dict[str, str]:
    """A call's frontend attributes, each its string."""
    if "mhlo.frontend_attributes" not in attributes:
        return {}
    return {named.name: ir.StringAttr(named.attr).value
            for named in ir.DictAttr(attributes["mhlo.frontend_attributes"])}


def _model_flops(attributes) -> float | None:
    """The model's FLOPs a call's frontend attributes declare (`instrumentation.MODEL_FLOPS`), None where
    they declare none."""
    declared = attributes.get(MODEL_FLOPS)
    return None if declared is None else float(declared)


def _kernel_name(location: ir.Location) -> tuple[str, str | None] | None:
    """A Mosaic GPU call's kernel name and the launch it carries (`kernel_names.kernel_of`): its location's
    name stack (`_named`) ends `<kernel>/mpmd_map`; None where its location carries no name."""
    named = _named(location)
    if named is None:
        return None
    stack = named.split("/")
    # Less the launch the kernel's name carries (`launch_names.named`), so a kernel reads as itself in every
    # call.
    return kernel_names.kernel_of(stack[-2] if len(stack) > 1 and stack[-1] == "mpmd_map" else stack[-1])[:2]


def _named(location: ir.Location) -> str | None:
    """The name a location carries, as JAX lowers an equation's (`mlir._source_info_to_location`): a name
    location's own (its name stack), its child's where it is an equation's primitive label (`<primitive>:`,
    which JAX wraps the name stack in), a call site's callee's, or a fused location's first part that
    carries one; None where it carries none."""
    if location.typeid == ir.NameLoc.static_typeid:
        named = ir.NameLoc(location)
        if named.name_str.endswith(":") and named.child_loc.typeid == ir.NameLoc.static_typeid:
            return _named(named.child_loc)
        return named.name_str
    if location.typeid == ir.CallSiteLoc.static_typeid:
        return _named(ir.CallSiteLoc(location).callee)
    if location.typeid == ir.FusedLoc.static_typeid:
        # Its parts are locations, which the bindings' stubs type as objects.
        parts = (part for part in ir.FusedLoc(location).locations if isinstance(part, ir.Location))
        return next(filter(None, map(_named, parts)), None)
    return None


def triton_calls(lowered: jax.stages.Lowered) -> list[KernelCall]:
    """The Pallas-Triton calls of `kernel_calls`."""
    return [call for call in kernel_calls(lowered) if call.kind == "triton"]


def triton_kernels(lowered: jax.stages.Lowered) -> dict[str, int]:
    """The Pallas-Triton kernels a lowered program calls (`triton_calls`), by name, with the call sites
    of each."""
    return dict(sorted(Counter(call.name for call in triton_calls(lowered)).items()))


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


class KernelsOfOneName(ValueError):
    """Two kernels of one name and launch (`kernel_bodies`), whose evidence would be one's."""


def kernel_bodies(calls: Iterable[KernelCall]) -> dict[str, KernelCall]:
    """Each kernel call by its kernel's name and launch (`launch_name`), the key every record of a kernel's
    evidence reads (its module, binary, PTX and register model): two calls of one name and launch whose
    kernels differ (`_kernel`) raise, as each record would hold one kernel's evidence for both.
    Dew names a kernel where it launches it (`named`: the name it is given, its launch's digest beside), so
    two forms of one launch given one name share it whatever their kernels; each form must be named apart
    where Dew names it, and this refuses one that is not."""
    found: dict[str, KernelCall] = {}
    for call in calls:
        name = kernel_names.launch_name(call.name, call.launch)
        if _kernel(found.setdefault(name, call)) != _kernel(call):
            raise KernelsOfOneName(f"{name} names two kernels: its evidence would be one's")
    return found


def kernel_callers(calls: Iterable[KernelCall]) -> dict[str, dict[str, str]]:
    """Each Mosaic body's calling launches and their module hashes, in program order.
    A binary shared by several callers must be checked against every caller's model."""
    owners: dict[str, dict[str, str]] = {}
    for call in calls:
        if call.kind == "mosaic_gpu" and call.caller is not None:
            name = kernel_names.launch_name(call.name, call.launch)
            owners.setdefault(name, {})[call.caller] = call.config
    return owners


def _kernel(call: KernelCall) -> Hashable:
    """A call's kernel as its compiler tells kernels apart: a Mosaic GPU kernel's hash (`KernelCall.config`,
    which Mosaic takes of its module without debug information), any other's IR and config."""
    return call.config if call.kind == "mosaic_gpu" else (call.ir, call.config)


TRITON_TARGET = "__gpu$xla.gpu.triton"
"""The custom call target of a Pallas-Triton kernel, whose backend config names it."""
MOSAIC_CALL = kernel_names.MOSAIC_TARGET.decode()
"""The custom call target of a Mosaic GPU kernel (`MOSAIC_TARGET`), as a lowered module names it."""


@dataclasses.dataclass(frozen=True)
class Alone:
    """A kernel call compiled in a module of its own (`compiled_alone`): the binaries its executable carries
    (`binaries`' reading), or the error XLA raised of it."""
    binaries: tuple[assembled.Binary, ...] = ()
    error: Exception | None = None


def compiled_alone(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
                   wanted: Callable[[KernelCall], bool]) -> dict[str, Alone] | None:
    """Each Pallas-Triton and Mosaic GPU kernel call of `lowered` that `wanted` takes, compiled alone, by its
    kernel's name: the call cloned into a module of its own, every attribute kept but the program's
    shardings (operand aliasing and side effects kept), its operands and results the module's parameters
    and results, compiled by `lowered`'s backend for one of its devices (a compile-only device's too) under
    the program's compile options (its lowering's and `options`), so its binary is the one the program's
    compile makes: a kernel's code compiles apart from the program around it. None where a wanted call reads
    its program's devices, which no module of one device holds."""
    import jaxlib.xla_client as xla_client
    from jax._src import compiler
    from jax._src.interpreters import pxla
    from jax._src.lib.mlir.dialects import func

    # The compile's own backend, devices and options: a jit's lowering holds them (`pxla.MeshComputation`);
    # `Lowered` states none of them.
    lowering = lowered._lowering
    if not isinstance(lowering, pxla.MeshComputation) or lowering._device_list is None:
        raise TypeError(f"kernels are compiled alone from a jit's lowering over its devices, not "
                        f"{type(lowering).__name__}")
    backend, device = lowering.compile_args["backend"], next(iter(lowering._device_list))
    overrides = compiling.overrides(lowered, options)
    module = lowering.stablehlo()
    operations: dict[KernelCall, ir.Operation] = {}

    def select(operation):
        # Unlike a launch report, clone indices follow definition order, independent of calls.
        if operation.name == "stablehlo.custom_call":
            target = ir.StringAttr(operation.attributes["call_target_name"]).value
            if target in (TRITON_TARGET, MOSAIC_CALL):
                called = kernel_call(target, operation)
                if called is not None and wanted(called):
                    operations.setdefault(called, operation)
        return ir.WalkResult.ADVANCE

    with module.context:
        module.operation.walk(select, ir.WalkOrder.PRE_ORDER)
    # A Mosaic name identifies one body. XLA assigns Triton indices only at compile time,
    # so clone each distinct call here even when several shapes share the same name.
    bodies = kernel_bodies(call for call in operations if call.kind == "mosaic_gpu")
    bodies.update({f"triton:{i}:{call.name}": call for i, call in enumerate(operations)
                   if call.kind == "triton"})
    calls = {name: operations[call] for name, call in bodies.items()}
    for call in calls.values():
        config = ir.DictAttr(call.attributes["mhlo.backend_config"])
        if "xla_replica_ids" in config or ("uses_xla_collective_metadata" in config
                                           and ir.BoolAttr(config["uses_xla_collective_metadata"]).value):
            return None
    # Clone in the owning context. Once detached, the modules can compile independently.
    modules = {}
    for name, call in calls.items():
        with module.context, ir.Location.unknown():
            alone = ir.Module.create()
            alone.operation.attributes["sym_name"] = ir.StringAttr.get("alone")
            with ir.InsertionPoint(alone.body):
                kind = ir.FunctionType.get([value.type for value in call.operands],
                                           [value.type for value in call.results])
                entry = func.FuncOp("main", kind)
                entry.attributes["sym_visibility"] = ir.StringAttr.get("public")
                block = entry.add_entry_block()
                with ir.InsertionPoint(block):
                    clone = call.clone()
                    for index, argument in enumerate(block.arguments):
                        clone.operands[index] = argument
                    # A sharding names the program's mesh, which the module alone holds none of.
                    held = [clone.attributes[index].name for index in range(len(clone.attributes))]
                    for attribute in [name for name in held if name.startswith("sdy.")]:
                        del clone.attributes[attribute]
                    func.ReturnOp(clone.results)
        modules[name] = alone

    from dew.nn.kernels.templates import assembled

    def compile_one(name: str) -> Alone:
        built = compiler.get_compile_options(num_replicas=1, num_partitions=1, device_assignment=(device,),
                                             env_options_overrides=overrides, backend=backend)
        try:
            with compiling._COMPILE_SLOTS.held(background=False):
                executable = compiler.backend_compile_and_load(
                    backend, modules[name], xla_client.DeviceList((device,)), built, [])
        except jax.errors.JaxRuntimeError as error:
            return Alone(error=error)
        return Alone(tuple(dataclasses.replace(binary, caller=bodies[name].caller)
                           for binary in assembled.carried(executable, spills=True)))

    return dict(zip(modules, compiling.independent(tuple(modules), compile_one), strict=True))
