"""The kernel calls a lowered program makes, read from its StableHLO: each custom call, each kernel launch it
expands into (Pallas-Triton's and Mosaic GPU's, with the config each states), and how many times each runs
per program call, every enclosing loop counted. The kernels layer's reader of its launches, read by the kernel
reports (`report`), the compile gates and the training lowering (`dew.training._lowering`)."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
from jax._src.core import ShapedArray
from jax._src.named_sharding import UnspecifiedValue
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import sdy, stablehlo
from jax.extend.mlir.passmanager import PassManager
from jax.sharding import NamedSharding, PartitionSpec, Sharding

from dew.nn.kernels import compiling, kernel_names
from dew.telemetry.instrumentation import (
    BOUNDED,
    HARDWARE_FLOPS,
    LAUNCH,
    MODEL_FLOPS,
    RIME_COMPOSITES,
    UNSIZED,
    Launched,
    call_weights,
    counted_trips,
    custom_call_kind,
)

if TYPE_CHECKING:
    from dew.nn.kernels import assembled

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
    """The launch named by the call's frontend attribute (`instrumentation.LAUNCH`), if present."""
    planned: str | None = None
    """The Rime composite the call was planned as (`rime.gemm`): a lowering's composite its own, and a
    compiled program's call, Rime's launch of it or what ran it in Rime's place (`compiled_launches`,
    `instrumentation.RIME_COMPOSITES`); None for any other call."""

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
        callee = (ir.FlatSymbolRefAttr(op.attributes["callee"]).value if name == "func.call"
                  else ir.FlatSymbolRefAttr(op.attributes["decomposition"]).value
                  if name == "stablehlo.composite" and rime_launch(op) is None else None)
        if (not self.calls_only or callee is not None or name == "stablehlo.custom_call"
                or rime_launch(op) is not None):
            steps.append((op, count, callee))
        if len(op.regions) == 0:
            if not self.weighted or self.every_branch:
                return 0.0
            if callee is not None and callee in self.functions:
                return self.function(callee)
            if name == "stablehlo.custom_call":
                target = ir.StringAttr(op.attributes["call_target_name"]).value
                kind = custom_call_kind(target)
                if kind == "triton":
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
        if operation.name == "stablehlo.custom_call":
            return read(ir.StringAttr(operation.attributes["call_target_name"]).value, operation)
        launch = rime_launch(operation)
        return None if launch is None else read(launch, operation)

    return _read(lowered, call, unrun=unrun, every_branch=every_branch, weighted=weighted, calls_only=True)


def rime_launch(operation: ir.Operation) -> str | None:
    """The name of the Rime launch `operation` is (a `rime.*` `stablehlo.composite` lowered by
    `librime_xla` to its kernel's custom call), None for any other operation."""
    if operation.name != "stablehlo.composite":
        return None
    name = ir.StringAttr(operation.attributes["name"]).value
    return name if name.startswith(RIME_COMPOSITES) else None


def read_operations[T](lowered: jax.stages.Lowered, read: Callable[[ir.Operation], T | None]) -> list[T]:
    """What `read` makes of each operation it makes something of in a lowered program's StableHLO module,
    every region's (an unreached function's too), each once, in the order JAX lowered them (`_read`)."""
    return [made for made, _ in _read(lowered, read, unrun=True, weighted=False)]


def reached_operations[T](lowered: jax.stages.Lowered, read: Callable[[ir.Operation], T | None]) -> list[T]:
    """What `read` makes of each operation some run of a lowered program may make (`_read` with
    `every_branch`, as `reached_calls` reads its kernel calls): none of a Rime launch's decomposition, which
    no call reaches, the launch running in its place, nor of a function no call reaches."""
    return [made for made, times in _read(lowered, read, every_branch=True) if times > 0]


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


def laid_results(lowered: jax.stages.Lowered) -> tuple[Sharding | UnspecifiedValue, ...] | None:
    """Where the results of `lowered`, a program over a mesh, lie, in the order its function returns them
    (a cell it writes back is none of them): each array where its jit states, else where Shardy's propagation
    lays it over the program's StableHLO, the pass XLA's own compile lays it by, run here alone, so a target
    this host is not needs no compiler of its own; a token, which lies nowhere, as it is. None where its jit
    states every array, or no mesh places the program."""
    args = lowered._lowering.compile_args
    stated, avals, written = args["out_shardings"], args["global_out_avals"], args.get("mut")
    mesh = next((placed.mesh for placed in (*args["in_shardings"], *stated)
                 if isinstance(placed, NamedSharding)), None)
    unsaid = [isinstance(placed, UnspecifiedValue) and isinstance(aval, ShapedArray)
              for placed, aval in zip(stated, avals, strict=True)]
    if mesh is None or not any(unsaid):
        return None
    module = lowered.compiler_ir(dialect="stablehlo")
    assert module is not None, "a lowered program always has its StableHLO module"
    with module.context, ir.Location.unknown():
        propagated = module.operation.clone()
        PassManager.parse("builtin.module(sdy-propagation-pipeline)").run(propagated)
        main = next(op.operation for op in propagated.regions[0].blocks[0].operations
                    if op.operation.name == "func.func"
                    and ir.StringAttr(op.attributes["sym_name"]).value == "main")
        found = [_split(ir.DictAttr(marks)) for marks in ir.ArrayAttr(main.attributes["res_attrs"])]

    def laid(aval: ShapedArray, split: tuple) -> NamedSharding:
        # A key's data has axes past the key's own.
        return NamedSharding(mesh, PartitionSpec(*split[:aval.ndim]), memory_kind=(
            "pinned_host" if aval.memory_space is jax.memory.Space.Host else None))

    # A program's ordering tokens come before its results.
    return tuple(laid(aval, split) if open_ else placed for at, (placed, aval, open_, split) in enumerate(
        zip(stated, avals, unsaid, found[len(found) - len(stated):], strict=True))
        if written is None or written.out_mut[at] is None)


def _split(marks: ir.DictAttr) -> tuple[tuple[str, ...], ...]:
    """The mesh axes that split each dimension of an array a program returns, by its `marks` (`sdy.sharding`),
    none where Shardy marked none: each axis whole, as its pipeline gathers a split by part of one where a
    program returns it, which no `PartitionSpec` names, and XLA's compile with it."""
    if "sdy.sharding" not in marks:
        return ()
    return tuple(tuple(sdy.AxisRefAttr(axis).name for axis in sdy.DimensionShardingAttr(dimension).axes)
                 for dimension in sdy.TensorShardingAttr(marks["sdy.sharding"]).dimension_shardings)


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
    return [call for call, _ in _read_calls(lowered, _reader(lowered), unrun=unrun, weighted=not unrun)]


def kernel_launches(lowered: jax.stages.Lowered, *, unrun: bool = False) -> list[tuple[KernelCall, float]]:
    """Each of `kernel_calls`, once, with the times it runs a call of the program (`_read`): from every
    layer that calls a kernel lowered once, and every trip of a loop around it; infinite where a loop
    around it states no static count."""
    return _read_calls(lowered, _reader(lowered), unrun=unrun)


def reached_calls(lowered: jax.stages.Lowered) -> list[KernelCall]:
    """The kernel calls some run of a lowered program may make (`_read` with `every_branch`): each in a
    function a call reaches, every branch of a conditional alike (no reading of the program decides which a
    run takes), none behind a loop of no trips, which JAX still lowers."""
    return [call for call, times in _read_calls(lowered, _reader(lowered), every_branch=True) if times > 0]


def _reader(lowered):
    return functools.partial(kernel_call, callers=kernel_names.callers(lowered))


def kernel_call(target: str, operation: ir.Operation, *, callers: dict) -> KernelCall | None:
    """The `KernelCall` of a custom call or `rime.*` composite `operation` to `target`, None for one that
    runs no matmul (`instrumentation.custom_call_kind`): `kernel_calls`' each, and each a compile compiles
    alone (`compiled_alone`)."""
    if rime_launch(operation) is not None:
        attrs = (str(operation.attributes["composite_attributes"])
                 if "composite_attributes" in operation.attributes else "{}")
        metadata = _frontend(operation.attributes)
        hardware, model = _rime_work(metadata)
        return KernelCall(
            kind="rime",
            name=target.removeprefix("rime."),
            ir=b"",
            config=attrs,
            flops=hardware,
            model_flops=model,
            bounded=metadata.get(BOUNDED) == "1",
            signature=(typed(operation.operands), typed(operation.results)),
            planned=target,
        )
    kind = custom_call_kind(target)
    if kind == "no_matmul":
        return None
    call = _kernel_call(kind, target, operation)
    caller = kernel_names.caller(operation.location, callers) if callers and kind == "triton" else call.caller
    return dataclasses.replace(call, caller=caller,
                               signature=(typed(operation.operands), typed(operation.results)))


def stated_cost(config: ir.DictAttr) -> dict[str, float]:
    """The cost a GPU Pallas call's backend config states (`cost_estimate_json`: Mosaic GPU's, and Triton's
    as the fork lowers it), its `pl.CostEstimate`'s fields by name, empty where it states none; read without
    copying the GPU module or decoding its launch name."""
    if "cost_estimate_json" not in config:
        return {}
    return json.loads(ir.StringAttr(config["cost_estimate_json"]).value)


def stated_flops(config: ir.DictAttr) -> float | None:
    """The FLOPs a GPU Pallas call's backend config states (`stated_cost`), None where it states none."""
    return stated_cost(config).get("flops")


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
                          _triton_settings(config), stated_flops(config), model_flops=_model_flops(metadata))
    if kind == "rime":
        config = str(attributes["backend_config"]) if "backend_config" in attributes else ""
        hardware, model = _rime_work(metadata)
        return KernelCall("rime", target, b"", config, hardware, model_flops=model,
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


def _rime_work(attributes) -> tuple[float | None, float | None]:
    """The hardware's and the model's FLOPs a Rime launch's frontend attributes state (`instrumentation.
    HARDWARE_FLOPS` and `MODEL_FLOPS`, its composite's `Work`), None where it states none or declares its
    work unsized (`instrumentation.UNSIZED`)."""
    if MODEL_FLOPS not in attributes or attributes.get(UNSIZED) == "1":
        return None, None
    return float(attributes[HARDWARE_FLOPS]), float(attributes[MODEL_FLOPS])


def _triton_settings(config: ir.DictAttr) -> str:
    """A Pallas-Triton call's settings as its backend config states them, its warps and pipeline stages."""
    return (f"warps={ir.IntegerAttr(config['num_warps']).value} "
            f"stages={ir.IntegerAttr(config['num_stages']).value}")


def compiled_launches(launched: Iterable[Launched]) -> list[tuple[KernelCall, float]]:
    """Each kernel a compiled program launches, as `kernel_launches` holds a lowered one's, with the times one
    call of it runs each: what its executable's module runs (`instrumentation.launched_calls`, or its FLOP
    count's read of them, `instrumentation.launching`), each call named by what ran it (`_compiled_call`)."""
    return [(_compiled_call(each), each.runs) for each in launched]


def _compiled_call(launched: Launched) -> KernelCall:
    """The `KernelCall` of a compiled module's launch (`compiled_launches`): a Pallas-Triton kernel named and
    set as its lowering states it (its backend config, an attribute dictionary as XLA keeps it); Rime's by the
    composite it was planned as, else, fused after partitioning, by its plan's family, its config the
    arithmetic its plan issues; any other by its target, XLA's own matmul by its emitter."""
    planned = launched.planned
    if launched.kind == "triton":
        with ir.Context():
            config = ir.DictAttr(ir.Attribute.parse(launched.config))
            name, settings = ir.StringAttr(config["name"]).value, _triton_settings(config)
    elif launched.kind == "rime":
        name = (planned or launched.family or launched.target).removeprefix("rime.")
        settings = " ".join(part for part in (launched.family, launched.arithmetic) if part)
    else:
        name, settings = launched.target, ""
    return KernelCall(launched.kind, name, b"", settings, launched.flops, model_flops=launched.model_flops,
                      bounded=launched.bounded, caller=launched.caller, planned=planned)


def triton_calls(lowered: jax.stages.Lowered) -> list[KernelCall]:
    """The Pallas-Triton calls of `kernel_calls`."""
    return [call for call in kernel_calls(lowered) if call.kind == "triton"]


def triton_kernels(lowered: jax.stages.Lowered) -> dict[str, int]:
    """The Pallas-Triton kernels a lowered program calls (`triton_calls`), by name, with the call sites
    of each."""
    return dict(sorted(Counter(call.name for call in triton_calls(lowered)).items()))


TRITON_TARGET = "__gpu$xla.gpu.triton"
"""The custom call target of a Pallas-Triton kernel, whose backend config names it."""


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
    read = _reader(lowered)

    def select(operation):
        # Unlike a launch report, clone indices follow definition order, independent of calls.
        if operation.name == "stablehlo.custom_call":
            target = ir.StringAttr(operation.attributes["call_target_name"]).value
            if target == TRITON_TARGET:
                called = read(target, operation)
                if called is not None and wanted(called):
                    operations.setdefault(called, operation)
        return ir.WalkResult.ADVANCE

    with module.context:
        module.operation.walk(select, ir.WalkOrder.PRE_ORDER)
    # XLA assigns indices at compile time. Preserve each distinct call sharing a kernel name.
    bodies = {f"triton:{i}:{call.name}": call for i, call in enumerate(operations)}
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

    from dew.nn.kernels import admission, assembled

    def compile_one(name: str) -> Alone:
        built = compiler.get_compile_options(num_replicas=1, num_partitions=1, device_assignment=(device,),
                                             env_options_overrides=overrides, backend=backend)
        try:
            with admission.compile_slots().held():
                executable = compiler.backend_compile_and_load(
                    backend, modules[name], xla_client.DeviceList((device,)), built, [])
        except jax.errors.JaxRuntimeError as error:
            return Alone(error=error)
        return Alone(tuple(dataclasses.replace(binary, caller=bodies[name].caller)
                           for binary in assembled.carried(executable, bodies[name].name, spills=True)))

    return dict(zip(modules, compiling.independent(tuple(modules), compile_one), strict=True))
