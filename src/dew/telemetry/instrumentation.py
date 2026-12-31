"""Step FLOP measurement, MFU accounting and the persistent compilation cache's counts; the programs a jitted
function needs (`Compiles`) and the processes held to loaded programs (`executable_only`) are
`dew.telemetry.compiles`'.

The FLOP count is read off the optimized HLO, not out of XLA's
`cost_analysis()`. Cost analysis reports only the operations the compiler can
see arithmetic in, and a GPU backend hands its matmuls and convolutions to
cuBLAS and cuDNN custom calls, whose arithmetic it cannot see. Measured on
this repo's own benchmarks, that omitted 22.5x of the UNet step and 2.37x of
the small language-model step, and it moved between identical recompiles as
the compiler picked a visible Triton dot or an opaque cuBLAS call for the same
matmul (docs/research/benchmark-parity.md:5-9,93-102).
"""

import contextvars
import functools
import importlib
import importlib.util
import json
import logging
import math
import re
import threading
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, Protocol

import jax
import numpy as np

from dew._coordination import Produced, begun_behind
from dew._interrupts import interrupts_held
from dew.telemetry import hlo
from dew.telemetry.compiles import (
    compilation_cache_counts as compilation_cache_counts,
    count_compilation_cache as count_compilation_cache,
)
from dew.telemetry.trace import collective

# A multiply-add is two FLOPs.
_MAC = 2
_INTEGER_TYPE = re.compile(r'([su])(8|16|32|64)$')
"""An integer element type's sign and width, as HLO names its types (`s32`, `u8`)."""
_BITS = re.compile(r'(\d+)')

# The one instruction a row of XProf's hlo_stats displays (`hlo_op_expression`, cut short): XProf's display of
# it, no module, so read for its opcode and custom-call target alone (`reported_instruction`).
_REPORTED = re.compile(r'^\s*(?:ROOT\s+)?%?[\w.\-]+\s+=\s+.*?\s(?P<op>[a-z][a-z0-9\-]*)\(')
_REPORTED_TARGET = re.compile(r'custom_call_target="([^"]+)"')


def element_type(shape) -> str:
    """An array shape's element type as HLO names it (`f32`, `bf16`, `pred`), read off XLA's schema's
    own enum (`xla.PrimitiveType`); empty for a tuple's."""
    return '' if shape.tuple_shapes else hlo.element_types()[shape.element_type]


def _arrays(shape) -> tuple[tuple[str, tuple[int, ...], int], ...]:
    """Each array a result holds, a tuple's every element in order: its element type (`element_type`), its
    dimensions and its bytes as XLA sizes them (`_bytes`, its layout's element size where it packs one)."""
    if shape.tuple_shapes:
        return tuple(array for element in shape.tuple_shapes for array in _arrays(element))
    element, dims = element_type(shape), tuple(shape.dimensions)
    return ((element, dims, _bytes(element, dims, shape.layout.element_size_in_bits)),)


def _bytes(element: str, dims: tuple[int, ...], bits: int = 0) -> int:
    """The bytes an array of `element` type (`_element`) and `dims` holds as XLA sizes it
    (`ShapeUtil::ByteSizeOfElements`): `bits` an element where its layout packs one, else its type's width
    rounded up to whole bytes (`pred` and `s4` one byte each), by its elements, rounded up."""
    width = 1 if element == 'pred' else int(next(iter(_BITS.findall(element)), 0))
    return -(-(bits or -(-width // 8) * 8) * math.prod(dims) // 8)


def array_bytes(shape) -> int:
    """The bytes a result of `shape` (an HLO `ShapeProto`) holds, every array of it as XLA sizes it
    (`_arrays`)."""
    return sum(size for _, _, size in _arrays(shape))


def _first_dims(shape) -> tuple[int, ...]:
    """The dimensions of the first array a result holds (`_arrays`' first), none sized."""
    while shape.tuple_shapes:
        shape = shape.tuple_shapes[0]
    return tuple(shape.dimensions)


class Attention(Protocol):
    """What a fused attention's call states of its operands, as a FlashAttention wheel's targets state it
    (`dew_flash_attn.TARGETS`): where its query sits among them (a backward's first is the output's
    gradient), whether it runs the backward, and whether its sequences lie between cumulative offsets
    given at run time (`packed`), whose pairs no shape states."""

    @property
    def query(self) -> int: ...

    @property
    def backward(self) -> bool: ...

    @property
    def packed(self) -> bool: ...


@dataclass(frozen=True)
class _Fused:
    """cuDNN's fused attention, as XLA calls it: its query, key and value first, batched `[B, S, H, D]`."""

    backward: bool
    query: int = 0
    packed: bool = False


@dataclass(frozen=True)
class _Call:
    """What one custom-call target computes (`custom_call_kind`; None for a call nothing here sizes), with
    the facts its readers need: a fused attention's operands, a cuDNN convolution's direction (`forward`,
    `input`, `filter`: which gradient, if any, it computes), and whether its output is a tuple of its
    result first and its scratch last (`scratched`: a cuBLAS call's, `call_scratch`)."""

    kind: str | None
    attention: Attention | None = None
    direction: str = "forward"
    scratched: bool = False


_RIME_KERNEL = "__rime$kernel"
"""The custom call XLA emits for both planned composites and regions Rime fuses after partitioning."""

_XLA_CALLS: dict[str, _Call] = {
    _RIME_KERNEL: _Call("rime"),
    **{target: _Call("gemm", scratched=True) for target in (
        "__cublas$gemm", "__cublas$lt$matmul", "__cublas$lt$matmul$f8", "__cublas$lt$matmul$mx")},
    # cuBLAS calls nothing here sizes, each its result and its scratch (the triangular solve's temp bytes,
    # `triangular_solve_rewriter.cc`).
    **{target: _Call(None, scratched=True) for target in (
        "__cublas$lt$groupedMatmul", "__cublas$triangularSolve")},
    **{target: _Call("convolution", direction=direction) for target, direction in (
        ("__cudnn$convForward", "forward"), ("__cudnn$convBiasActivationForward", "forward"),
        ("__cudnn$convForwardGraph", "forward"), ("__cudnn$convBackwardInput", "input"),
        ("__cudnn$convBackwardFilter", "filter"))},
    **{target: _Call("attention", _Fused(backward)) for target, backward in (
        ("__cudnn$fmhaSoftmax", False), ("__cudnn$fmhaSoftmaxF8", False),
        ("__cudnn$fmhaSoftmaxDropout", False),
        ("__cudnn$fmhaScaleBiasSoftmax", False), ("__cudnn$fmhaScaleBiasSoftmaxDropout", False),
        ("__cudnn$fmhaSoftmaxBackward", True), ("__cudnn$fmhaSoftmaxBackwardF8", True),
        ("__cudnn$fmhaSoftmaxDropoutBackward", True), ("__cudnn$fmhaScaleBiasSoftmaxBackward", True),
        ("__cudnn$fmhaScaleBiasSoftmaxDropoutBackward", True))},
    **{target: _Call("no_matmul") for target in (
        "__cudnn$norm", "__cudnn$convReorderFilter", "__cudnn$convReorderFilterAndBias",
        "xla.gpu.ext.cub_sort_unassigned_scratch_size", "xla.gpu.ext.cub_sort_pairs",
        "xla.gpu.ext.cub_sort_keys", "xla.gpu.ext.cub_scan_unassigned_scratch_size", "xla.gpu.ext.cub_scan",
        "Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape", "annotate_device_placement",
        "MoveToHost", "MoveToDevice", "PinToDevice", "TopK",
        "xla.sdy.FuncResultSharding", "xla.sdy.ShardingGroup", "xla.sdy.PropagationBarrier",
        "xla.sdy.GlobalToLocalShape", "xla.sdy.LocalToGlobalShape")},
}
"""The custom-call targets XLA states, each by what it computes. XLA names them in C++ alone, so they are
read from its source at d867969800d4 (the revision jaxlib 0.12.0.1 builds): xla/service/gpu/cublas_cudnn.h's
cuBLAS, cuDNN and CUB targets, xla/service/memory_annotations.h's placements,
xla/service/spmd/shardy/constants.h's sharding marks and Shardy's round trip, xla/service/topk_rewriter.cc's
"TopK". JAX's own targets JAX states (`jax.extend.custom_call_targets`), which `_calls` reads. A target
whose kind is None, a cuBLAS triangular solve or grouped matmul, or that this table and its owners'
(`_calls`) do not hold, cuDNN's block-scaled dot among them, is one nothing here sizes. A fused attention's
backward reads its query first; an F8 attention's form is its own target."""


@functools.cache
def _calls() -> dict[str, _Call]:
    """Every custom-call target this count knows, by what it computes: XLA's (`_XLA_CALLS`), JAX's as
    JAX states them (`jax.extend.custom_call_targets`: its Pallas kernels', its random bits', its
    callbacks' and `lax.empty`'s) and those of Dew's kernel wheel where installed, stating its own
    (`dew_flash_attn.TARGETS`); a wheel this process lacks states none, and its calls go unsized."""
    from jax.extend import custom_call_targets as jax_targets

    calls = {**_XLA_CALLS, jax_targets.TRITON: _Call("triton"), jax_targets.MOSAIC_GPU: _Call("mosaic_gpu"),
             jax_targets.TPU_CUSTOM_CALL: _Call("mosaic_tpu"),
             **{target: _Call("no_matmul") for target in (
                 jax_targets.ALLOCATE_BUFFER, *jax_targets.THREEFRY2X32.values(),
                 *jax_targets.PYTHON_CALLBACK.values(), *jax_targets.BUFFER_CALLBACK.values())}}
    if importlib.util.find_spec("dew_flash_attn") is not None:
        targets: Mapping[str, Attention] = importlib.import_module("dew_flash_attn").TARGETS
        calls.update({target: _Call("packed_attention" if stated.packed else "attention", stated)
                      for target, stated in targets.items()})
    return calls


PALLAS = ("triton", "mosaic_gpu", "mosaic_tpu")
"""The kinds of custom call a Pallas kernel lowers to, whose work is the cost the kernel states."""


def kernel_launch(target: str) -> bool:
    """Whether `target` is a kernel launch's (a Pallas kernel's or Rime's, `custom_call_kind`): the custom
    calls whose frontend attributes state their own outputs (`outputs.OUTPUT_DIMS`). A library
    call XLA makes of a composite's decomposition it inlines (a cuBLAS GEMM) carries the composite's
    attributes too, which state the composite's outputs, none of its own."""
    return custom_call_kind(target) in (*PALLAS, "rime")


@dataclass(frozen=True)
class _Convolution:
    """A convolution's dimension numbers and window as XLA's schema states them, an HLO convolution's and a
    cuDNN convolution call's alike: where its input's and its output's features lie, its window's size and
    its input (base) dilation along each spatial axis, and its feature groups."""

    input_features: int
    output_features: int
    window: tuple[int, ...]
    dilation: tuple[int, ...]
    groups: int


class Traced(str):
    """An instruction's traced name as text, `op_name source_file:line` (the op name alone where its
    metadata states no source), with its parts as its metadata held them: `op_name` and `frame`
    (`source_file:line`, empty for none), which the text, either part of which may hold a space, cannot
    give back."""

    op_name: str
    frame: str

    def __new__(cls, op_name: str, frame: str):
        text = super().__new__(cls, f"{op_name} {frame}" if frame else op_name)
        text.op_name, text.frame = op_name, frame
        return text


@dataclass(frozen=True)
class _Instruction:
    """The parts of one HLO instruction the counts read, as XLA's schema states them
    (`dew.telemetry.hlo.Instruction`)."""

    op: str
    dims: tuple[int, ...]
    """Its result's dimensions: a tuple's first array's."""
    operands: tuple[str, ...]
    called: tuple[str, ...] = ()
    """The computations it calls, in XLA's order: a while loop's body then its condition, a fusion's body,
    a conditional's branches."""
    target: str = ''
    """A custom call's target, empty for any other op."""
    config: str = ''
    """Its backend config as it is stored: a library call's JSON, a while loop's trip count, a kernel's
    stated cost and attributes."""
    frontend: Mapping[str, str] = field(default_factory=dict)
    """Its frontend attributes (`MODEL_FLOPS`)."""
    contracting: tuple[int, ...] = ()
    """A dot's left operand's contracting dimensions."""
    convolution: _Convolution | None = None
    direction: str = ''
    """A compare's direction (`LT`)."""
    tuple_index: int = 0
    """The element a get-tuple-element reads."""
    parameter: int = 0
    """A parameter's number."""
    recomputed: bool = False
    """Whether it recomputes the forward: JAX's remat names its recomputation
    `rematted_computation`, and XLA's own rematerialization clones an
    instruction as `<name>.remat`."""
    traced: tuple[Traced, ...] = ()
    """Its metadata's `op_name source_file:line` (`Traced`), one a distinct metadata: a module repeats
    each a great many times."""
    buffers: tuple[int, ...] = ()
    """A collective's or a custom call's result, each array's bytes (`_arrays`); empty for any other op."""
    shapes: tuple[tuple[int, ...], ...] = ()
    """A collective's or a custom call's result, each array's dimensions, as `buffers` sizes them; empty
    for any other op."""
    groups: tuple[tuple[int, ...], ...] = ()
    """A collective's device groups (`hlo.collective_groups`); empty for any other op."""
    arrays: tuple[str, ...] = ()
    """A collective's or a custom call's result, each array's element type, as `shapes` holds its
    dimensions: a cuBLAS call's `s8` workspace beside its product; empty for any other op."""


@dataclass
class _Computation:
    """One HLO computation: its instructions by name, their result shapes and
    element types, its root, and the value of each integer scalar constant it
    defines."""

    instructions: MutableMapping[str, _Instruction] = field(default_factory=dict)
    shapes: MutableMapping[str, tuple[int, ...]] = field(default_factory=dict)
    elements: MutableMapping[str, str] = field(default_factory=dict)
    root: str | None = None
    constants: MutableMapping[str, int] = field(default_factory=dict)
    counted: tuple[str, ...] | None = None
    """The instructions a count reads (`_counted`): every one where None, a module read whole."""
    whole: bool = True
    """Whether it holds every instruction, which a lean read's does once a count looked past it."""

    def counts(self) -> Iterable[_Instruction]:
        """The instructions a count reads of it (`counted`)."""
        if self.counted is None:
            return self.instructions.values()
        return (self.instructions[name] for name in self.counted)


def hlo_module(source: str | Iterable[str] | jax.stages.Compiled):
    """The HLO module `source` holds: a compiled executable's optimized one (its first, as JAX's own
    `Compiled.as_text` prints it), or one written as text (an XLA dump, whole or as its lines; a module a
    test writes), read by XLA's own parser (`dew.telemetry.hlo.module_from_text`). None for an executable
    that holds no module (`hlo.compiled_modules`)."""
    if isinstance(source, jax.stages.Compiled):
        modules = hlo.compiled_modules(source)
        return modules[0] if modules else None
    return hlo.module_from_text(source if isinstance(source, str) else '\n'.join(source))


type _Source = str | Iterable[str] | bytes | hlo.Module | hlo.NativeModule | jax.stages.Compiled
"""A module as a count or a description reads it (`_read`): an executable's or a text's (`hlo_module`), a
module read (`hlo.walk`), XLA's bindings' (`hlo.native_module`), or its serialization (`HloModuleProto`
bytes, as a record keeps it)."""


def _held_module(source: _Source) -> bytes | hlo.Module | hlo.NativeModule | None:
    """The module `source` holds: a text's or an executable's as `hlo_module` reads it, any other as it is;
    None for an executable that holds no module."""
    if isinstance(source, str | jax.stages.Compiled) or (isinstance(source, Iterable)
                                                         and not isinstance(source, bytes)):
        return hlo_module(source)
    return source


def _native_held(source: _Source) -> hlo.NativeModule | None:
    """The module `source` holds (`_held_module`) as XLA's bindings hold it (`hlo.native_module`)."""
    held = _held_module(source)
    return None if held is None else hlo.native_module(held)


def _walked(source: _Source) -> hlo.Module | None:
    """The module `source` holds (`_held_module`), read (`hlo.walk`, or `hlo.walked_module` for a compiled
    executable so `modules_held` reuses the single active decoded module)."""
    if isinstance(source, jax.stages.Compiled):
        return hlo.walked_module(source)
    held = _held_module(source)
    return None if held is None else hlo.walk(held)


DECLINED = "rime.declined"
"""The frontend attribute of a compiled module that XLA's Rime pass writes of each launch it declined after
partitioning (`declined_launches`): a JSON list, each launch's composite's `name` and the decline's
`reason`; none where it declined none, or where the pass did not run."""


def declined_launches(source: str | hlo.Module | hlo.NativeModule | jax.stages.Compiled
                      ) -> tuple[dict[str, str], ...]:
    """Each launch a compiled module planned that XLA's Rime pass declined after partitioning, its composite
    inlined in its place and its decomposition run (`DECLINED`, row 20259): by its composite's name and why.
    The module records these even when XLA's inliner leaves no attribute on an instruction."""
    if isinstance(source, jax.stages.Compiled):
        modules = hlo.compiled_modules(source)
    else:
        modules = (hlo.module_from_text(source) if isinstance(source, str) else hlo.native_module(source),)
    return tuple(launch for module in modules if (stated := module.frontend_attributes.get(DECLINED))
                 for launch in json.loads(stated))


def _integer(literal, element: str) -> int | None:
    """The integer a scalar constant of `element` type holds (`xla.LiteralProto`), None for any other."""
    kind = _INTEGER_TYPE.match(element)
    if kind is None:
        return None
    sign, bits = kind.groups()
    values = getattr(literal, f'{sign}{bits}s')
    if isinstance(values, bytes):
        values = np.frombuffer(values, f"<{'i' if sign == 's' else 'u'}{int(bits) // 8}").tolist()
    return int(values[0]) if len(values) == 1 else None


def _traced(names: dict[tuple[str, str, int], Traced], metadata) -> tuple[Traced]:
    """An instruction's `metadata` as its traced name, one `Traced` a distinct metadata (`names`, keyed by
    its raw fields, so one already made is found without making another): a module repeats each a great
    many times."""
    key = (metadata.op_name, metadata.source_file, metadata.source_line)
    found = names.get(key)
    if found is None:
        frame = f"{metadata.source_file}:{metadata.source_line}" if metadata.source_file else ""
        found = names[key] = Traced(metadata.op_name, frame)
    return (found,)


def _read(source: _Source, *, described: bool = True) -> tuple[dict[str, _Computation], str | None]:
    """The module's computations, and the name of its entry computation (`hlo_module`), each instruction
    read through XLA's own schema (`dew.telemetry.hlo.instructions`), keeping the facts the counts read: of
    its metadata, which is most of a module, only its traced name. No computations for an executable that
    holds no module. A count alone (`described` False, `hlo_flops`) reads none of what describes an
    instruction beside its work: no traced name, no result's buffers, groups or types, and a backend
    config and frontend attributes only where it reads them (a custom call's, a loop's), which a module of
    many fusions reads again for each of its instructions (row 13739: 286,407 instructions, 10 s a
    count); and of each computation it keeps only what it counts (`_counted`). A module read (`hlo.walk`),
    or its serialization (`HloModuleProto` bytes, as a record keeps it), is read as it is."""
    if not described:
        return _counted(source)
    module = _walked(source)
    return ({}, None) if module is None else _described(module, hlo.instructions(module))


def _described(module: hlo.Module, instructions: Iterable[hlo.Instruction]
               ) -> tuple[dict[str, _Computation], str | None]:
    """`module`'s computations and its entry computation's name (`_read`), read from its `instructions`
    (`hlo.instructions`), which a reader of more than the counts walks once beside them
    (`gathered_weights`)."""
    computations: dict[str, _Computation] = {}
    names: dict[tuple[str, str, int], Traced] = {}
    entry = None
    moving: set[tuple[str, str]] = set()
    for read in instructions:
        computation = computations.setdefault(read.computation, _Computation())
        if read.entry:
            entry = read.computation
        if _held(computation, read, names, described=True):
            moving.add((read.computation, read.name))
    for (name, instruction), groups in hlo.collective_groups(module, moving).items():
        held = computations[name].instructions
        held[instruction] = replace(held[instruction], groups=groups)
    return computations, entry


def _held(computation: _Computation, read: hlo.Instruction, names: dict[tuple[str, str, int], Traced], *,
          described: bool) -> bool:
    """`read` held in `computation` as the counts read it (`_read`): its `_Instruction`, its result's first
    array's dimensions and element type, whether it is the computation's root and the value of an integer
    scalar constant; whether a description sizes it as a collective, whose groups it reads after."""
    proto = read.proto
    moved = described and collective(read.opcode) is not None
    sized = moved or read.opcode == 'custom-call'
    # A count reads the first result array's dimensions and its element type alone (`_first_dims`), but a
    # custom call's every array (`_arrays`: its launch's bytes, `_module_traffic`); a description sizes a
    # collective's too.
    arrays = _arrays(proto.shape) if sized else ()
    dims = arrays[0][1] if arrays else _first_dims(proto.shape)
    element = element_type(proto.shape)
    computation.shapes[read.name] = dims
    computation.elements[read.name] = element
    metadata = proto.metadata
    # A count's own reads (a custom call's, a loop's), and a launch report's (`_launches`): a fusion's
    # emitter, and the traced name of a launch and of a matmul, the composite it was planned as (`_planned`).
    launching = read.opcode in ('custom-call', 'fusion', *_MATMULS)
    traced = _traced(names, metadata) if (described or launching) and metadata.op_name else ()
    configured = described or read.opcode in ('custom-call', 'while', 'fusion')
    convolution = None
    if proto.HasField('convolution_dimension_numbers'):
        numbers = proto.convolution_dimension_numbers
        dimensions = proto.window.dimensions
        convolution = _Convolution(numbers.input_feature_dimension, numbers.output_feature_dimension,
                                   tuple(each.size for each in dimensions),
                                   tuple(each.base_dilation or 1 for each in dimensions),
                                   proto.feature_group_count or 1)
    computation.instructions[read.name] = _Instruction(
        read.opcode, dims, read.operands, read.called, read.custom_call_target or '',
        proto.backend_config.decode('latin-1') if configured else '',
        dict(proto.frontend_attributes.map) if configured else {},
        tuple(proto.dot_dimension_numbers.lhs_contracting_dimensions), convolution,
        proto.comparison_direction, proto.tuple_index, proto.parameter_number,
        ('.remat' in read.name or '.remat' in read.computation
         or 'rematted_computation' in metadata.op_name), traced,
        tuple(size for _, _, size in arrays) if sized else (),
        tuple(each for _, each, _ in arrays) if sized else (),
        (), tuple(each for each, _, _ in arrays) if sized else ())
    if read.root:
        computation.root = read.name
    if read.opcode == 'constant' and not dims:
        value = _integer(proto.literal, element)
        if value is not None:
            computation.constants[read.name] = value
    return moved


_MATMULS = ('dot', 'convolution')
"""The instructions XLA runs a matmul of its own in, its work its operands' shapes state (`_matmul_flops`)."""

_COUNTED_OPS = frozenset({*_MATMULS, 'custom-call'})
"""The instructions whose own work a count sizes (`_instruction_flops`): every other instruction's is none
but the computations it calls."""


def _counted(source: _Source) -> tuple[dict[str, _Computation], str | None]:
    """`_read`'s computations for a count alone: of each computation, its matmuls, convolutions and custom
    calls (`_COUNTED_OPS`) and every instruction that calls a computation, each beside its operands' shapes
    and element types, and its root, which is all a count reads of it (`_inclusive`, `_module_traffic`;
    `counted`), read a computation at a time, no other instruction decoded (`hlo.working`). A count that
    looks past them (a loop's counter its condition compares, `_counted_trips`) reads the computation whole
    first (`_Held`). A step's module is most of its instructions elementwise, which a count held each of,
    its walk a sort of them and their release seconds of a cold start (12 s of a 233,000-instruction
    step's)."""
    module = _native_held(source)
    if module is None:
        return {}, None
    names = {computation.unique_id: computation.name for computation in module.computations()}
    computations: dict[str, _Computation] = {}
    for native in module.computations():
        computation = _Computation(whole=False)
        # Held weakly, so the computation and the mappings filling it make no cycle that keeps the module.
        whole = functools.partial(_read_whole, weakref.ref(computation), native, names)
        shapes, elements = _Held[tuple[int, ...]](whole), _Held[str](whole)
        computation.instructions, computation.shapes = _Held(whole), shapes
        computation.elements, computation.constants = elements, _Held(whole)
        root = native.root_instruction().name
        counted = []
        for proto, operands in hlo.working(native, counted_opcodes=_COUNTED_OPS, seen=shapes.held):
            _held(computation, _instruction(native.name, root, proto, tuple(name for name, _ in operands),
                                            names), {}, described=False)
            # An operand's facts as an eager read holds them, where no kept instruction set them itself.
            for name, shape in operands:
                if shape is not None and name not in shapes.held:
                    shapes[name] = _first_dims(shape)
                    elements[name] = element_type(shape)
            counted.append(proto.name)
        computation.root = root
        computation.counted = tuple(counted)
        computations[native.name] = computation
    return computations, module.entry_computation().name


def _instruction(computation: str, root: str, proto, operands: tuple[str, ...], names: Mapping[int, str]
                 ) -> hlo.Instruction:
    """`proto`, an instruction over `operands` of `computation`, whose root is `root`, as `hlo.instructions`
    reads it: the computations it calls by their `names`."""
    return hlo.Instruction(
        computation, proto.name, proto.opcode,
        proto.custom_call_target if proto.opcode == 'custom-call' else None, operands,
        tuple(names[called] for called in proto.called_computation_ids),
        root=proto.name == root, entry=False, proto=proto)


def _read_whole(held: weakref.ref[_Computation], native: hlo.NativeComputation, names: Mapping[int, str]
                ) -> None:
    """Every instruction of `native` held in its computation (`_held`), once: a lean read's computation
    (`_counted`) that a count looked past."""
    computation = held()
    if computation is None or computation.whole:
        return
    computation.whole = True
    read = hlo.computation_held(native)
    by_id = {proto.id: proto for proto in read.instructions}
    root = by_id[read.root_id].name
    for proto in read.instructions:
        operands = tuple(by_id[operand].name for operand in proto.operand_ids)
        _held(computation, _instruction(read.name, root, proto, operands, names), {}, described=False)


class _Held[Value](MutableMapping[str, Value]):
    """A lean read's mapping of its computation's instructions' facts by name (`_counted`): those it kept,
    and on a name it did not, or a reader of every name (`__iter__`, `__len__`: `items`, `values`, `len`),
    the computation read whole (`fill`) before it answers. The count's own reads (`_Computation.counted`, by
    the names it kept) never fill it."""

    def __init__(self, fill: Callable[[], None]):
        self.held: dict[str, Value] = {}
        self.fill = fill

    def __getitem__(self, name: str) -> Value:
        if name not in self.held:
            self.fill()
        return self.held[name]

    def __setitem__(self, name: str, value: Value) -> None:
        self.held[name] = value

    def __delitem__(self, name: str) -> None:
        del self.held[name]

    def __iter__(self) -> Iterator[str]:
        self.fill()
        return iter(self.held)

    def __len__(self) -> int:
        self.fill()
        return len(self.held)


def _dot_flops(instruction: _Instruction, shapes: Mapping[str, tuple[int, ...]],
               contracting: tuple[int, ...]) -> float | None:
    """Every output element costs one multiply-add per contracted element; None where the module states
    no shape for its first operand."""
    lhs = shapes.get(instruction.operands[0]) if instruction.operands else None
    if lhs is None:
        return None
    contracted = math.prod(lhs[axis] for axis in contracting if axis < len(lhs))
    return _MAC * math.prod(instruction.dims) * contracted


def _convolution_flops(instruction: _Instruction,
                       shapes: Mapping[str, tuple[int, ...]]) -> float | None:
    """Output elements times the kernel window times the input features; None where the module states
    no shape for its input.

    Dividing by the input dilation counts a strided convolution's gradient at
    the multiply-adds its forward pass costs: the dilated positions are zeros,
    and no kernel multiplies them.
    """
    lhs = shapes.get(instruction.operands[0]) if instruction.operands else None
    convolution = instruction.convolution
    if lhs is None or convolution is None:
        return None
    macs = (math.prod(instruction.dims) * math.prod(convolution.window) * lhs[convolution.input_features]
            / convolution.groups / math.prod(convolution.dilation))
    return _MAC * macs


def _cudnn_convolution_flops(direction: str, instruction: _Instruction,
                             shapes: Mapping[str, tuple[int, ...]]) -> float | None:
    """A cuDNN convolution call computing `direction` (`_Call.direction`), at the multiply-adds of its
    forward shape; None where the module states no shape for an operand it reads.

    XLA keeps the forward convolution's window and dimension numbers on all three
    kinds, so each reduces to the same product `B Ho Wo O Kh Kw I / groups`
    read off whichever operand holds each factor: the forward call takes the
    input and the filter, the input-gradient call the output gradient and the
    filter, the filter-gradient call the input and the output gradient.
    """
    lhs = shapes.get(instruction.operands[0]) if instruction.operands else None
    rhs = shapes.get(instruction.operands[1]) if len(instruction.operands) > 1 else None
    convolution = instruction.convolution
    if lhs is None or rhs is None or convolution is None:
        return None
    kernel = math.prod(convolution.window)
    dims = instruction.dims
    if direction == 'input':
        macs = math.prod(lhs) * kernel * dims[convolution.input_features]
    elif direction == 'filter':
        macs = math.prod(dims) * math.prod(rhs) / rhs[convolution.output_features]
    else:
        macs = math.prod(dims) * kernel * lhs[convolution.input_features]
    return _MAC * macs / convolution.groups


_CAUSAL = re.compile(r'is_causal = true')
_SIDES = re.compile(r'window_size_(left|right) = (-?\d+)')
_CUDNN_CAUSAL = ("CAUSAL", "PADDING_CAUSAL")
"""cuDNN's causal masks (`xla.gpu.CudnnfMHABackendConfig.mask_type`): the one alone, and with padding."""


def _window(attention: Attention, config: str) -> tuple[int, int]:
    """The keys left and right of its own that a query of a fused attention's call reaches (-1 unbounded),
    as its config states them. cuDNN's (`_Fused`) is its JSON backend config: an executable's module
    writes it as XLA prints a proto for people (`ProtoToHumanReadableJson`, spaced), a module written as
    text as it was written; its `cudnn_fmha_backend_config` states a `mask_type` and a
    `sliding_window_length` of the window's left side and the query's own key (0 none). dew_flash_attn's is
    its FFI call's attributes, an MLIR dictionary no schema of XLA's decodes: `is_causal` and
    `window_size_left`/`_right`."""
    if isinstance(attention, _Fused):
        # A call that states no config states no mask.
        cudnn = (json.loads(config) if config else {}).get("cudnn_fmha_backend_config") or {}
        causal = cudnn.get("mask_type") in _CUDNN_CAUSAL
        sliding = int(cudnn.get("sliding_window_length") or 0)
        return (sliding - 1 if sliding else -1), (0 if causal else -1)
    causal = bool(_CAUSAL.search(config))
    sides = {side: int(size) for side, size in _SIDES.findall(config)}
    return sides.get('left', -1), 0 if causal else sides.get('right', -1)


def _reached(queries: int, keys: int, window: tuple[int, int], first: int, reads: int | None) -> int:
    """How many (query, key) pairs a fused attention computes: each query row
    reaches the keys its call's mask leaves it, under a causal mask the keys up
    to its own position (the first query's own key `first`: FlashAttention aligns
    the last query to the last key, Rime the first to the first) and within a
    sliding window the ones it spans, left of the query and right of it
    (`window`, `_window`'s), at most `reads` of them where given (a selection's
    budget, QSA's)."""
    left, right = window
    diagonal = np.arange(queries) + first
    low = np.maximum(diagonal - left, 0) if left >= 0 else np.zeros(queries, np.int64)
    high = np.minimum(diagonal + right, keys - 1) if right >= 0 else np.full(queries, keys - 1)
    reached = np.clip(high - low + 1, 0, None)
    return int((reached if reads is None else np.minimum(reached, reads)).sum())


def _fused_attention_flops(instruction: _Instruction, shapes: Mapping[str, tuple[int, ...]],
                           attention: Attention) -> tuple[float, float] | None:
    """A fused-attention call (cuDNN's or dew_flash_attn's) as its target states its operands
    (`Attention`), from the query, key and value it is given, the operands at its `query` and the two
    after it, and the pairs of them its mask computes (`attention_work`); None where they are not batched
    `[batch, sequence, heads, width]` arrays the module states.

    The kernel keeps the scores off memory, so nothing in the module states
    its arithmetic; the operands do. They are `[batch, sequence, heads, width]`
    (checked against the calls XLA emits for `jax.nn.dot_product_attention`,
    including grouped-query and cross attention, where the key carries its own
    head count and sequence, and against dew_flash_attn's), the last query
    aligned to the last key.
    """
    query = attention.query
    if len(instruction.operands) < query + 3:
        return None
    queries, key, value = (shapes.get(instruction.operands[query + offset]) for offset in range(3))
    if queries is None or key is None or value is None:
        return None
    if any(len(each) != 4 for each in (queries, key, value)):
        return None
    batch, length, heads, width = queries
    return attention_work(length, key[1], _window(attention, instruction.config), first=key[1] - length,
                          reads=None, rows=batch * heads, width=width, value=value[3],
                          backward=attention.backward, keys_too=True)


def attention_work(queries: int, keys: int, window: tuple[int, int], *, first: int, reads: int | None,
                   rows: int, width: int, value: int, backward: bool, keys_too: bool) -> tuple[float, float]:
    """A fused attention's work, the model's and the hardware's, over `rows` rows (its batch's times its query
    heads) of `queries` queries and `keys` keys, the first query's own key `first`, each query reaching the
    keys `window` leaves it, at most `reads` of them where given (`_window`'s, `_reached`): a cuDNN,
    FlashAttention or Rime launch counted alike.

    The forward's `Q K^T` costs one multiply-add per pair, head and query width,
    and its `P V` one per pair, head and value width (`value`), which a model
    may set apart (MiMo's 192 and 128). The backward runs each product's two
    transposes: dP and dV at the value's width, dQ and dK at the query's; one
    of the queries' gradient alone (`keys_too` False) runs dP and dQ. A causal
    mask leaves the kernels about half the square, which is what they compute:
    on an H100, FlashAttention-3's causal call at 2 x 16 heads x 4096 x 128
    counted the whole square, twice its work, before this read the mask. The
    model's work and the hardware's: the backward recomputes the scores it kept
    off memory, one `Q K^T` more at the query's width, the hardware's alone."""
    pairs = _MAC * rows * _reached(queries, keys, window, first, reads)
    if not backward:
        model = pairs * (width + value)
        return model, model
    model = (2 if keys_too else 1) * pairs * (width + value)
    return model, model + pairs * width


def call_scratch(target: str) -> bool:
    """Whether a custom call of `target` outputs a tuple of its result first and its scratch last (every
    cuBLAS call of the pinned XLA: the gemm rewriter's workspace, the triangular solve's temp bytes), the
    call carrying the frontend attributes of the instruction it replaced (`_Call.scratched`). Read off
    XLA's own targets (`_XLA_CALLS`), which no optional wheel's discovery is needed for."""
    call = _XLA_CALLS.get(target)
    return call is not None and call.scratched


def xla_gemm(target: str) -> bool:
    """Whether `target` is one of XLA's cuBLAS GEMMs, whose backend config states its dot's dimension
    numbers (`gemm_backend_config.dot_dimension_numbers`), read off XLA's own targets (`_XLA_CALLS`)."""
    call = _XLA_CALLS.get(target)
    return call is not None and call.kind == "gemm"


def custom_call_kind(target: str) -> str | None:
    """What a custom call computes, by its target (`_calls`, each name read from the owner that states
    it): cuBLAS's GEMMs ('gemm'), cuDNN's convolutions ('convolution'), the fused attentions of cuDNN and
    dew_flash_attn ('attention', and 'packed_attention' for a call over sequences between offsets given
    at run time, whose work no shape states), the kernels
    Pallas lowers to (`PALLAS`), and the calls that run no matmul (sharding and placement marks, host
    copies and callbacks, random bits, sorts, scans and top-k: 'no_matmul'); None for any other, whose
    work nothing here sizes (`sizes`). The FLOP count, the kernel report (`dew.training._lowering`) and
    tools/attribute_step.py read custom calls through this one table."""
    call = _calls().get(target)
    return None if call is None else call.kind


@dataclass(frozen=True)
class HloInstruction:
    """One instruction of an optimized HLO module, as a profile attributes it."""

    op: str
    target: str
    """A custom call's target, empty for any other op."""
    operands: tuple[str, ...]
    """The names of the instructions it reads."""
    fused: frozenset[str]
    """The ops of the computations it calls, theirs included: a fusion's body."""
    recomputed: bool
    traced: frozenset[Traced]
    """Where JAX traced it and what it fused: `op_name source_file:line` (`Traced`, its parts kept) of
    its own metadata and of each op in the computations it calls. A
    multi-output fusion carries none of its own, its ops do."""
    reads: frozenset[str]
    """The traced names of the parameters it reads, through bitcasts, copies
    and tuple elements: a jitted step's own are its arguments' paths, such
    as `current.opt_state[0].mu['head']`."""
    flops: float | None
    """The matmul and convolution work of one call, a fusion's included, as
    the step's count (`hlo_flops`) counts it; None where any of it is unsized
    (`StepFlops.unsized`)."""
    runs: float
    """Its calls per call of the module, as `hlo_flops` weighs them: a loop
    body's trip count, every branch of a conditional once."""
    buffers: tuple[int, ...]
    """A collective's or a custom call's result, each array's bytes: an async pair's `-done` holds
    what moved, its `-start` what it read as well. Empty for any other op."""
    shapes: tuple[tuple[int, ...], ...]
    """A collective's or a custom call's result, each array's dimensions, as `buffers` sizes them."""
    groups: tuple[tuple[int, ...], ...]
    """A collective's device groups, each the positions in the module's device assignment that
    take part together; empty where every device does, and for any other op (`_groups`)."""
    element: str
    """Its result's element type as HLO names it (`f32`, `bf16`); empty where its result is a tuple."""
    dims: tuple[int, ...]
    """Its result's dimensions: a tuple's first array's."""
    arrays: tuple[str, ...] = ()
    """A collective's or a custom call's result, each array's element type, as `shapes` holds its
    dimensions: a cuBLAS call's `s8` workspace beside its product."""
    family: str | None = None
    """A native Rime launch's operation family, decoded from its installed kernel plan."""
    arithmetic: str | None = None
    """Product arithmetic issued by the kernel, where its plan or typed operands establish it."""
    model_flops: float | None = None
    """Model work of one invocation, excluding recomputation. None for unsized or bounded work."""
    bounded: bool = False
    """The hardware FLOPs are an upper bound, as for a group of rows of data-dependent size."""


class _RimePlan(NamedTuple):
    """What a launch of Rime's kernel says of its installed plan (`rime.describe_custom_call_attributes`)."""

    family: str
    arithmetic: str | None
    fused: bool | None
    """Whether it computes more than its product; None where the plan states neither."""


_UNPLANNED = _RimePlan("rime", None, None)
"""A launch of Rime's kernel whose config states no plan: its family Rime's alone, its arithmetic and its
fusion unread, the launch explicitly unpriced (`_issue`)."""


def _rime_plan(op: _Instruction) -> _RimePlan | None:
    """The installed kernel plan a launch of Rime's kernel states (`_RimePlan`), `_UNPLANNED` where its
    config states none; None for any other instruction."""
    if op.target != _RIME_KERNEL:
        return None
    import rime

    try:
        config = json.loads(op.config or "{}")
    except json.JSONDecodeError:
        # A truncated profile has no trustworthy plan. Keep the launch explicitly unpriced.
        return _UNPLANNED
    call = config.get("custom_call_backend_config") if isinstance(config, dict) else None
    attrs = call.get("attributes") if isinstance(call, dict) else None
    plan = rime.describe_custom_call_attributes(attrs) if isinstance(attrs, str) else None
    return _UNPLANNED if plan is None else _RimePlan(plan["family"], plan["arithmetic"], plan["fused"])


def _issue(op: _Instruction, elements: Mapping[str, str], plan: _RimePlan | None
           ) -> tuple[str | None, str | None]:
    """Identify the product actually issued, a Rime launch's by its `plan` (`_rime_plan`). A quantized weight
    can be decoded before multiplication."""
    if plan is not None:
        return plan.family, plan.arithmetic
    if op.op not in ("dot", "convolution") and not (
            op.target and custom_call_kind(op.target) in ("gemm", "convolution", "attention")):
        return None, None
    # A library product's result and workspace types do not determine its input precision.
    # In particular an f32 input alone says nothing about TF32 versus IEEE multiplication.
    types = {"bf16": "bf16", "f16": "fp16", "f8e4m3fn": "fp8", "f8e5m2": "fp8"}
    modes = {types.get(elements.get(name, "")) for name in op.operands[:2]}
    return None, modes.pop() if len(op.operands) >= 2 and len(modes) == 1 else None


class Reported(NamedTuple):
    """What a row of XProf's hlo_stats displays of its instruction (`reported_instruction`)."""

    op: str
    target: str
    """A custom call's target, empty for any other op."""


def reported_instruction(expression: str) -> Reported | None:
    """The opcode and custom-call target of the one instruction `expression` displays, as a row of XProf's
    hlo_stats holds it (`hlo_op_expression`, cut short): XProf's display, no module XLA's parser reads, for
    a row whose module was not given (`hlo_instructions` reads one that was); None where it displays
    none."""
    found = _REPORTED.match(expression)
    if found is None:
        return None
    target = _REPORTED_TARGET.search(expression) if found.group('op') == 'custom-call' else None
    return Reported(found.group('op'), target.group(1) if target else '')


def hlo_instructions(source: str | Iterable[str] | bytes | hlo.Module | jax.stages.Compiled
                     ) -> dict[str, HloInstruction]:
    """Every instruction of the module `source` holds (`hlo_module`: a compiled executable's, or an XLA dump's
    after-optimizations HLO, whole or as its lines) by name, read as the FLOP count reads it
    (`hlo_flops`). Each computation's body is gathered once, so the fusions that call one share its
    sets."""
    computations, entry = _read(source)
    weights = {} if entry is None else _weights(computations, entry)

    class Body(NamedTuple):
        ops: frozenset[str]
        traces: frozenset[Traced]
        flops: float | None
        bounded: bool

    bodies: dict[str, Body] = {}

    def fused(name: str, seen: frozenset[str] = frozenset()) -> Body:
        if name in bodies:
            return bodies[name]
        computation = computations.get(name)
        if computation is None or name in seen:
            return Body(frozenset(), frozenset(), 0.0, bounded=False)
        ops = {instruction.op for instruction in computation.instructions.values()}
        names = {each for instruction in computation.instructions.values() for each in instruction.traced}
        work = [_instruction_flops(op, computation.shapes) for op in computation.instructions.values()]
        flops = _summed(map(_hardware, work))
        bounded = any(part.bounded for part in work if part is not None)
        for instruction in computation.instructions.values():
            for called in instruction.called:
                inner_ops, inner_names, inner_flops, bound = fused(called, seen | {name})
                ops |= inner_ops
                names |= inner_names
                flops = _summed((flops, inner_flops))
                bounded |= bound
        bodies[name] = Body(frozenset(ops), frozenset(names), flops, bounded)
        return bodies[name]

    def parameters(computation: _Computation, operand: str) -> frozenset[str]:
        instruction = computation.instructions.get(operand)
        if instruction is None:
            return frozenset()
        if instruction.op == 'parameter':
            return frozenset(instruction.traced)
        if instruction.op in ('bitcast', 'copy', 'get-tuple-element'):
            return frozenset().union(*(parameters(computation, each) for each in instruction.operands))
        return frozenset()

    found = {}
    for called_as, computation in computations.items():
        for name, instruction in computation.instructions.items():
            calls = instruction.called if instruction.op == 'fusion' else ()
            called = [fused(each) for each in calls]
            ops = called[0].ops if len(called) == 1 else frozenset().union(*(body.ops for body in called))
            names = frozenset(instruction.traced).union(*(body.traces for body in called))
            reads = frozenset().union(*(parameters(computation, each) for each in instruction.operands))
            work = _instruction_flops(instruction, computation.shapes)
            flops = _summed([_hardware(work), *(body.flops for body in called)])
            bounded = (work is not None and work.bounded) or any(body.bounded for body in called)
            family, arithmetic = _issue(instruction, computation.elements, _rime_plan(instruction))
            model = None if work is None or work.bounded or called else (
                0.0 if instruction.recomputed else work.model)
            found[name] = HloInstruction(instruction.op, instruction.target,
                                         tuple(instruction.operands), ops, instruction.recomputed, names,
                                         reads, flops, weights.get(called_as, 0.0), instruction.buffers,
                                         instruction.shapes, instruction.groups, computation.elements[name],
                                         instruction.dims, instruction.arrays, family, arithmetic,
                                         model, bounded)
    computations.clear()
    return found


class _Work(NamedTuple):
    """One instruction's multiply-add work (`_instruction_flops`): the model's, the hardware's, and whether
    the hardware's is the most its data takes, not its count (a kernel declaring `BOUNDED`: a grouped GEMM's,
    whose groups' sizes are data)."""
    model: float
    hardware: float
    bounded: bool = False


def _hardware(flops: _Work | None) -> float | None:
    """The hardware's share of an instruction's work (`_instruction_flops`), None where it is unsized."""
    return None if flops is None else flops.hardware


def _summed(parts: Iterable[float | None]) -> float | None:
    """The sum of `parts`, None where any is: work one part leaves unsized leaves the whole unsized."""
    parts = list(parts)
    return None if any(part is None for part in parts) else sum(part for part in parts if part is not None)


def _instruction_flops(instruction: _Instruction, shapes: Mapping[str, tuple[int, ...]]) -> _Work | None:
    """The multiply-add work of one instruction, the model's and the hardware's (a kernel's recomputed
    products the hardware's alone), zero for anything that runs no matmul, and None for one whose work the
    count cannot size (`sizes`): a custom call nothing here knows (`custom_call_kind`), a Pallas kernel that
    states no cost or its common walk's alone (`UNSIZED`), an attention over sequences its shapes do not
    state, or a matmul whose operands the module states no shape for. Missing work stays missing, never
    counted as zero.

    Only the matmuls and convolutions count. Everything the compiler leaves
    elementwise (the optimizer, the EMA, normalization, the softmax, the loss
    reductions) is memory-bound work that a FLOP utilisation figure is not
    about, which is the convention this repo's benchmarks state
    (docs/research/benchmark-parity.md:44-48).
    """
    if instruction.op != 'custom-call':
        flops = _matmul_flops(instruction, shapes)
        return None if flops is None else _Work(flops, flops)
    call = _calls().get(instruction.target)
    if call is None:
        return None
    if call.kind in PALLAS:
        # A Pallas kernel's work is the hardware's it states, the model's share where it declares one
        # (`MODEL_FLOPS`), at most its data's where it declares its statement the most (`BOUNDED`), and
        # unsized where it declares it its common walk's alone (`UNSIZED`).
        hardware = _stated_flops(instruction.config, call.kind)
        if hardware is None or instruction.frontend.get(UNSIZED) == "1":
            return None
        declared = instruction.frontend.get(MODEL_FLOPS)
        return _Work(hardware if declared is None else float(declared), hardware,
                     instruction.frontend.get(BOUNDED) == "1")
    if call.kind == 'rime':
        # Both composites and fused HLO regions state their model and hardware work on the launch.
        # A bound applies to both. An unsized launch leaves both unknown.
        declared = instruction.frontend.get(MODEL_FLOPS)
        if declared is None or instruction.frontend.get(UNSIZED) == "1":
            return None
        return _Work(float(declared), float(instruction.frontend[HARDWARE_FLOPS]),
                     instruction.frontend.get(BOUNDED) == "1")
    if call.kind == 'no_matmul':
        return _Work(0.0, 0.0)
    if call.kind == 'attention' and call.attention is not None:
        found = _fused_attention_flops(instruction, shapes, call.attention)
        return None if found is None else _Work(*found)
    flops = _library_flops(call, instruction, shapes)
    return None if flops is None else _Work(flops, flops)


LAUNCH = "dew_launch"
"""The frontend attribute an FFI kernel's call carries its launch's digest by (`launch_names.launch_digest`),
whose target names no launch (`lowered.KernelCall.launched`)."""

MODEL_FLOPS = "dew_model_flops"
"""The frontend attribute a kernel's launch declares the model's share of the work it states by (`declared`):
the rest its own recomputation (attention's scores)."""

HARDWARE_FLOPS = "dew_hardware_flops"
"""The frontend attribute a launch that states no cost estimate (a Rime launch, `dew._rime.composites.common.
Work`) declares the hardware's work by: the model's (`MODEL_FLOPS`) and what it recomputes (attention's
scores)."""

BOUNDED = "dew_bounded"
"""The frontend attribute ("1") a kernel's launch declares where the work it states is the most its data
takes, not its count (a grouped GEMM's, whose groups' sizes are data, `mosaic.model_declared`): its hardware
FLOPs counted as a bound's (`StepFlops.bounded`, row 14274)."""

RIME_COMPOSITES = "rime."
"""What a Rime composite's name begins with (`rime.gemm`, `lowered.rime_launch`), its launch traced within a
scope of that name (`dew._rime.composites.common._emitted`): the traced name XLA keeps on whatever runs it
after partitioning, Rime's launch (`__rime$kernel`) or, where Rime leaves the composite to XLA, the library
call or the fusion its decomposition compiles to (a cuBLAS GEMM), from which a compiled launch's composite is
read (`_planned`). Where JAX traced it is its traced name without those scopes (`traced_site`)."""

_COMPOSITE_SCOPE = re.compile(rf"(?:\w+\()*({re.escape(RIME_COMPOSITES)}\w+)\)*")
"""A Rime composite's scope, one part of a traced name (`RIME_COMPOSITES`), bare or under a transformation's
(`jvp(rime.gemm)`, as JAX names a scope it transforms), the composite's name its group."""


def _composite_scopes(op_name: str) -> list[str]:
    """The Rime composites whose scopes the traced name `op_name` holds (`_COMPOSITE_SCOPE`), outermost
    first."""
    return [found[1] for part in op_name.split("/") if (found := _COMPOSITE_SCOPE.fullmatch(part))]


def traced_site(op_name: str) -> str:
    """Where JAX traced an operation of the traced name `op_name`, whichever Rime composite it was traced
    within: its name without the composites' scopes (`_COMPOSITE_SCOPE`), as JAX named it before a launch was
    traced in one."""
    return "/".join(part for part in op_name.split("/") if not _COMPOSITE_SCOPE.fullmatch(part))


UNSIZED = "dew_unsized"
"""The frontend attribute ("1") a kernel's launch declares where the work it states is its common walk's
alone, its data deciding what else it walks (a chained launch's bounded walk, which walks again the rare
tiles a running sum flagged, `cost.Stated.common`): XLA's scheduler reads that common walk, and Dew's FLOP
count leaves its work unsized (`StepFlops.unsized`), never counted as exact (row 15428)."""


def _matmul_flops(instruction: _Instruction, shapes: Mapping[str, tuple[int, ...]]) -> float | None:
    """A `dot`'s or a `convolution`'s multiply-add work, None where the module states too little to size
    it; zero for any other instruction but a custom call (`_instruction_flops`)."""
    if instruction.op == 'dot':
        return _dot_flops(instruction, shapes, instruction.contracting)
    if instruction.op == 'convolution':
        return _convolution_flops(instruction, shapes)
    return 0.0


def _library_flops(call: _Call, instruction: _Instruction,
                   shapes: Mapping[str, tuple[int, ...]]) -> float | None:
    """A GEMM library call's multiply-add work, a cuBLAS GEMM's, a cuDNN convolution's or a grouped GEMM's;
    None for any other call, and where the module states too little to size it."""
    if call.kind == 'gemm':
        # cuBLAS's call states its dot's dimension numbers in its JSON config (`xla.gpu.GemmBackendConfig`).
        numbers = json.loads(instruction.config or '{}').get('gemm_backend_config', {}).get(
            'dot_dimension_numbers', {})
        return _dot_flops(instruction, shapes,
                          tuple(int(axis) for axis in numbers.get('lhs_contracting_dimensions', ())))
    if call.kind == 'convolution':
        return _cudnn_convolution_flops(call.direction, instruction, shapes)
    return None


def _stated_cost(config: str, kind: str) -> Mapping[str, float]:
    """The cost a Pallas kernel's call of `kind` states in its backend config as stored, by its
    `pl.CostEstimate`'s fields, empty where it states none: Mosaic TPU's JSON (`custom_call_config`'s
    `cost_estimate`), or a GPU kind's attribute dictionary as XLA prints it, read as the lowered call's
    (`lowered.stated_cost`)."""
    if kind == 'mosaic_tpu':
        return json.loads(config)['custom_call_config'].get('cost_estimate', {})
    from jax.extend.mlir import ir

    from dew.nn.kernels import lowered

    with ir.Context():
        return lowered.stated_cost(ir.DictAttr(ir.Attribute.parse(config)))


def _stated_flops(config: str, kind: str) -> float | None:
    """The FLOPs a Pallas kernel's call of `kind` states (`_stated_cost`), None where it states none."""
    flops = _stated_cost(config, kind).get('flops')
    return None if flops is None else float(flops)


def sizes(kind: str | None, stated: float | None) -> bool:
    """Whether the FLOP count sizes the work of a launch of `kind` (`custom_call_kind`, or XLA's own matmul,
    `XLA`) whose kernel states `stated` FLOPs: a library's GEMM, convolution or batched attention by its
    shapes, a Pallas kernel by the cost it states, a Rime launch by the work its composite states
    (`MODEL_FLOPS`), XLA's matmul by its operands' shapes where the module states them, a call that runs no
    matmul as none; never a packed attention, whose sequences its shapes do not state, nor a call nothing here
    knows."""
    return (kind in ("gemm", "convolution", "attention", "no_matmul")
            or (kind in (*PALLAS, "rime", XLA) and stated is not None))


XLA = "xla"
"""The kind of a launch XLA's own emitters make of a matmul (`launched_calls`): a fusion holding one (a GPU's
Triton GEMM, `__triton_gemm`, or cuDNN's, `__cudnn$fusion`), or a `dot` or a `convolution` it runs alone."""


class Launched(NamedTuple):
    """One kernel a compiled module launches (`launched_calls`)."""

    kind: str | None
    """What it computes (`custom_call_kind`), or `XLA` for XLA's own matmul."""
    target: str
    """Its custom call's target, or XLA's emitter (`_emitter`): a fusion's kind, else its op."""
    config: str
    """Its backend config as stored: a Pallas kernel's name and settings among it."""
    flops: float | None
    """The hardware's work of one launch (`_instruction_flops`), None where the count cannot size it."""
    model_flops: float | None
    """The model's share of `flops`, its recomputation none of it; None where `flops` is."""
    bounded: bool
    planned: str | None
    """The Rime composite it was planned as (`_planned`): Rime's launch of it, or what ran it in its place."""
    family: str | None
    """A Rime launch's family as its installed plan states it (`_issue`), None for any other."""
    arithmetic: str | None
    """The product arithmetic it issues, where its plan or its operands' types state it (`_issue`)."""
    caller: str | None
    """The launch its frontend attributes name (`LAUNCH`)."""
    runs: float
    """The times one call of the module runs it: a loop's body its trips, a conditional's branches once."""
    site: str | None = None
    """Where JAX traced it, below the function compiled, whichever composite it was traced within
    (`traced_site`); None where its traced name is unread."""
    reads: tuple[str, ...] = ()
    """The element type of each array it reads (`bf16`, `s32`), in the order it reads them: a launch's
    operands are arrays, as JAX traces the composite or the product it runs, of arrays alone."""
    writes: tuple[str, ...] = ()
    """The element type of each array its custom call writes; none for XLA's own matmul."""
    fused: bool | None = None
    """Whether a Rime launch's installed plan says it computes more than its product (`_rime_plan`); None
    for any other launch, or one whose plan states neither."""


def launched_calls(source: _Source) -> list[Launched]:
    """Each kernel the compiled module `source` holds launches (`_module_launches`), read as the FLOP count
    reads it (`_read` for a count alone): what a step runs, where a lowering states only what it may (a Rime
    composite XLA's Rime pass leaves to a cuBLAS GEMM after partitioning). Its FLOP count's own read where a
    run counts it (`launching`)."""
    return _module_launches(*_read(source, described=False))


def _module_launches(computations: dict[str, _Computation], entry: str | None) -> list[Launched]:
    """`launched_calls` of a module read for a count (`_counted`): each custom call that runs a matmul
    (`custom_call_kind`) wherever it lies, a library call XLA wraps in a fusion of its own among them, and
    apart from them each matmul XLA runs itself (`XLA`): a fusion holding one, or a `dot` or a `convolution`
    no fusion holds, the work of the fusion's matmuls its own; none a run never reaches."""
    if entry is None:
        return []
    weights = _weights(computations, entry)
    fused = _within_fusions(computations)
    found = []
    for name, computation in computations.items():
        if not (runs := weights.get(name, 0.0)):
            continue
        for each in computation.counts():
            if each.op == 'custom-call':
                kind = custom_call_kind(each.target)
                if kind != 'no_matmul':
                    found.append(_launch(kind, each.target, each, ((each, computation),), runs,
                                         computation.elements))
            elif name not in fused and (matmuls := (((each, computation),) if each.op in _MATMULS
                                                    else _fused_matmuls(each.called, computations)
                                                    if each.op == 'fusion' else ())):
                found.append(_launch(XLA, _emitter(each), each, matmuls, runs, computation.elements))
    return found


def _within_fusions(computations: dict[str, _Computation]) -> set[str]:
    """Every computation a fusion runs, its body and what its body calls: none launches but a custom call."""
    pending = [called for computation in computations.values() for each in computation.counts()
               if each.op == 'fusion' for called in each.called]
    within: set[str] = set()
    while pending:
        if (name := pending.pop()) not in within and name in computations:
            within.add(name)
            pending.extend(called for each in computations[name].counts() for called in each.called)
    return within


def _fused_matmuls(called: Sequence[str], computations: dict[str, _Computation]
                   ) -> tuple[tuple[_Instruction, _Computation], ...]:
    """The matmuls XLA runs within the computations a fusion calls (its body, and what that calls), each with
    the computation that holds it; none within a custom call's own."""
    found = []
    for name in called:
        if (computation := computations.get(name)) is None:
            continue
        for each in computation.counts():
            if each.op in _MATMULS:
                found.append((each, computation))
            elif each.op != 'custom-call':
                found.extend(_fused_matmuls(each.called, computations))
    return tuple(found)


def _emitter(instruction: _Instruction) -> str:
    """What emits XLA's matmul `instruction` (`launched_calls`): a fusion's kind as XLA:GPU states it in its
    backend config, a JSON object (`fusion_backend_config.kind`: `__triton_gemm`, `__cudnn$fusion`), else the
    instruction's op (a CPU's fusion, a `dot`)."""
    if instruction.op == 'fusion' and instruction.config.startswith('{'):
        stated = json.loads(instruction.config).get('fusion_backend_config', {}).get('kind')
        if stated:
            return stated
    return instruction.op


def _launch(kind: str | None, target: str, launching: _Instruction,
            work: Sequence[tuple[_Instruction, _Computation]], runs: float, elements: Mapping[str, str]
            ) -> Launched:
    """The `Launched` of `launching`, of `kind` and `target`, whose work is that of `work`'s instructions
    (its own, or a fusion's matmuls), the model's none of a recomputation's; planned as the composite its own
    traced name or its matmuls' names (`_planned`)."""
    counted = [(_instruction_flops(each, computation.shapes), each.recomputed or launching.recomputed)
               for each, computation in work]
    hardware = _summed(_hardware(flops) for flops, _ in counted)
    model = None if hardware is None else sum(
        0.0 if recomputed else flops.model for flops, recomputed in counted if flops is not None)
    plan = _rime_plan(launching)
    family, arithmetic = _issue(launching, elements, plan)
    return Launched(kind, target, launching.config if launching.op == 'custom-call' else '', hardware, model,
                    any(flops is not None and flops.bounded for flops, _ in counted),
                    _planned((launching, *(each for each, _ in work))), family, arithmetic,
                    launching.frontend.get(LAUNCH), runs,
                    traced_site(launching.traced[0].op_name).partition("/")[2] if launching.traced else None,
                    tuple(elements[each] for each in launching.operands), launching.arrays,
                    None if plan is None else plan.fused)


def _planned(instructions: Iterable[_Instruction]) -> str | None:
    """The Rime composite the first of `instructions` traced within one was planned as (`RIME_COMPOSITES`):
    the innermost composite's scope its traced name holds; None where none holds one."""
    for each in instructions:
        for traced in each.traced:
            if scopes := _composite_scopes(traced.op_name):
                return scopes[-1]
    return None


def _call_counts(instruction: _Instruction, caller: _Computation,
                 computations: dict[str, _Computation]) -> dict[str, float]:
    """The computations this instruction runs, and how often it runs each.

    A loop body runs once per iteration. The CPU backend states the count as
    `known_trip_count`; a v6e executable states none, so a loop without it is
    read off its counter (`_counted_trips`). A loop whose count neither gives
    becomes infinite, and the caller then reports no count. A conditional
    runs one of its branches, so counting every branch bounds it.
    """
    counts = dict.fromkeys(instruction.called, 1.0)
    if instruction.op == 'while':
        stated = hlo.while_trips(instruction.config)
        counts[_body(instruction)] = (float(stated.steps) if stated is not None
                                      else _counted_trips(instruction, caller, computations))
    return counts


def _bounded_calls(instruction: _Instruction, computations: dict[str, _Computation]) -> frozenset[str]:
    """The computations `instruction` runs a number of times that is a stated bound, not its count: a
    loop's body whose condition is a counted bound beside another predicate (`_counted_trips`), which runs
    at most those trips; none for a loop XLA states the trips of, or one its counter alone ends."""
    if instruction.op != 'while' or hlo.while_trips(instruction.config) is not None:
        return frozenset()
    root = _root_term(instruction, computations)
    return frozenset({_body(instruction)}) if root is not None and root[0] == 'and' else frozenset()


def _root_term(loop: _Instruction, computations: dict[str, _Computation]) -> tuple | None:
    """A loop's condition's root as a term (`_term`), None where it has none."""
    condition = computations.get(loop.called[1])
    return None if condition is None else _term(condition, condition.root, computations)


def _counted_trips(loop: _Instruction, caller: _Computation,
                   computations: dict[str, _Computation]) -> float:
    """The trip count of a loop that counts one integer tuple element from a
    constant start, by a constant positive step, while it is below a constant
    bound: the loop every `fori_loop` and `scan` with static bounds lowers
    to, and the form XLA's own trip-count analysis reads; where that bound is
    one side of an `and`, at most its trips, a bound as every branch of a
    conditional counted is (a loop of at most one trip, the attention guards').
    Its condition and step are read through copies and through the fusions an
    executable wraps them in (`_term`). Infinite for any other loop, and for
    one whose last step overflows the counter's type, since a wrapped counter
    need never reach the bound."""
    body = computations.get(_body(loop))
    root = _root_term(loop, computations)
    if root is None or body is None or not loop.operands:
        return math.inf
    sides = root[2] if root[0] == 'and' else (root,)
    return min((_compared_trips(loop, caller, body, side, computations) for side in sides),
               default=math.inf)


def _compared_trips(loop: _Instruction, caller: _Computation, body: _Computation, compare: tuple | None,
                    computations: dict[str, _Computation]) -> float:
    """`_counted_trips` of `loop` by `compare` (a `_term`), its condition's counted bound, or infinite
    where it is none."""
    if compare is None or compare[0] != 'compare' or compare[1] != 'LT' or len(compare[2]) != 2:
        return math.inf
    counter, bound = compare[2]
    if counter is None or counter[0] != 'element' or bound is None or bound[0] != 'constant':
        return math.inf
    kind = _INTEGER_TYPE.match(counter[2])
    start = _constant(caller, _tuple_element(caller, loop.operands[0], counter[1]))
    step = _step(_term(body, _tuple_element(body, body.root, counter[1]), computations), counter[1])
    if kind is None or start is None or step is None:
        return math.inf
    return counted_trips(start, bound[1], step, int(kind.group(2)), signed=kind.group(1) == 's')


def _term(computation: _Computation, name: str | None, computations: dict[str, _Computation],
          bound: tuple = ()) -> tuple | None:
    """The expression that makes `name` in `computation`, through copies and through a fusion of
    elementwise ops over its operands (an executable's loop condition and counter step): `('element',
    index, type)` for an element of the computation's tuple parameter, `('constant', value)` for an
    integer constant, `(op, direction, operands)` for any other instruction (a compare's direction), its
    operands each such a term; a fused computation's parameters bound to its fusion's operands (`bound`).
    None where it is none of these."""
    made = _source(computation, name)
    if made is None:
        return None
    if made.op == 'parameter' and bound:
        # A fused computation's parameter, bound to its fusion's operand of its number.
        return bound[made.parameter] if made.parameter < len(bound) else None
    value = _constant(computation, made_name := _origin(computation, name))
    if value is not None:
        return ('constant', value)
    index = _element_index(computation, made_name)
    if index is not None:
        return ('element', index, computation.elements.get(made_name, ''))
    operands = tuple(_term(computation, operand, computations, bound) for operand in made.operands)
    if made.op == 'fusion':
        fused = computations.get(made.called[0])
        return None if fused is None else _term(fused, fused.root, computations, operands)
    return (made.op, made.direction, operands)


def _step(stepped: tuple | None, index: int) -> int | None:
    """The constant a loop's body adds to its counter, element `index` of its parameter, to make the term
    `stepped`, or None where it adds none."""
    if stepped is None or stepped[0] != 'add' or len(stepped[2]) != 2:
        return None
    for counter, step in (stepped[2], stepped[2][::-1]):
        if counter is not None and counter[0] == 'element' and counter[1] == index and step is not None \
                and step[0] == 'constant':
            return step[1]
    return None


def counted_trips(start: int, bound: int, step: int, bits: int, *, signed: bool) -> float:
    """The trips of a loop that counts an integer of `bits` bits (`signed` or not) from `start` by `step`
    while it is below `bound`: the one rule an executable's loop (`_counted_trips`) and a lowered program's
    (`dew.nn.kernels.lowered._trips`) are both read by. Infinite for a step that is not positive, and for a
    last step that overflows the counter's type, since a wrapped counter need never reach the bound."""
    if step <= 0:
        return math.inf
    trips = max(0, -(-(bound - start) // step))
    if start + trips * step > (1 << (bits - signed)) - 1:
        return math.inf
    return float(trips)


def _body(loop: _Instruction) -> str:
    """A while loop's body, the first computation it calls (XLA's `kBodyComputationIndex`; its condition
    the second, `kConditionComputationIndex`, xla/hlo/ir/hlo_instruction.h)."""
    return loop.called[0]


def _origin(computation: _Computation, name: str | None) -> str:
    """The name of the instruction `name` copies, through any chain of copies."""
    name = name or ''
    while name in computation.instructions and computation.instructions[name].op == 'copy':
        name = computation.instructions[name].operands[0]
    return name


def _source(computation: _Computation, name: str | None) -> _Instruction | None:
    """The instruction `name` copies, through any chain of copies."""
    return computation.instructions.get(_origin(computation, name))


def _constant(computation: _Computation, name: str | None) -> int | None:
    """The integer scalar constant `name` holds, through copies, or None."""
    return computation.constants.get(_origin(computation, name))


def _element_index(computation: _Computation, name: str | None) -> int | None:
    """Which element of the computation's tuple parameter `name` reads, or None."""
    read = _source(computation, name)
    if read is None or read.op != 'get-tuple-element' or not read.operands:
        return None
    tuple_ = computation.instructions.get(read.operands[0])
    return read.tuple_index if tuple_ is not None and tuple_.op == 'parameter' else None


def _tuple_element(computation: _Computation, name: str | None, index: int) -> str | None:
    """The operand at `index` of the tuple `name` builds, or None."""
    built = _source(computation, name)
    if built is None or built.op != 'tuple' or index >= len(built.operands):
        return None
    return built.operands[index]


def _weights(computations: dict[str, _Computation], entry: str) -> dict[str, float]:
    """How many times each computation runs per call of the entry computation (`call_weights`)."""
    return call_weights({name: _merged_call_counts(computation, computations)
                         for name, computation in computations.items()}, entry)


def call_weights(calls: Mapping[str, Mapping[str, float]], entry: str) -> dict[str, float]:
    """How many times each function of a program runs per call of its `entry`, given how often each runs
    each function it calls (`calls`), an HLO computation's or a StableHLO function's alike.

    Neither recurses, so the call graph is a DAG and one pass in topological order gives every function
    the sum of its callers' counts. Anything the entry cannot reach keeps a count of zero.
    """
    callers = dict.fromkeys(calls, 0)
    for callees in calls.values():
        for callee in callees:
            if callee in callers:
                callers[callee] += 1
    weights = dict.fromkeys(calls, 0.0)
    weights[entry] = 1.0
    ready = [name for name, count in callers.items() if count == 0]
    while ready:
        name = ready.pop()
        for callee, times in calls[name].items():
            if callee not in weights:
                continue
            # A call that runs none adds none: a function that runs none, however many times its loops
            # would, or a call in a loop of no trips, however often its caller runs.
            weights[callee] += weights[name] * times if weights[name] and times else 0.0
            callers[callee] -= 1
            if callers[callee] == 0:
                ready.append(callee)
    return weights


def _branches(instruction: _Instruction) -> list[str]:
    """The computations a conditional `instruction` runs one of, its branches; none for another
    instruction."""
    return list(instruction.called) if instruction.op == 'conditional' else []


def _merged_call_counts(computation: _Computation,
                        computations: dict[str, _Computation]) -> dict[str, float]:
    """Per call of this computation, how often each computation it names runs: of the instructions a count
    reads of it (`counts`), every one that calls a computation among them, so a lean read's is read no
    further."""
    merged: dict[str, float] = {}
    for instruction in computation.counts():
        for name, times in _call_counts(instruction, computation, computations).items():
            merged[name] = merged.get(name, 0.0) + times
    return merged


BOUND_MARKS = {"": "", "_lower_bound": "≥", "_upper_bound": "≤", "_estimate": "≈"}
"""Each name a count's figures end with (`StepFlops.bound`), in its order, and the mark a figure so named is
shown with: the value itself, at least, at most or about it."""


@dataclass(frozen=True)
class StepFlops:
    """One step's FLOPs: the `model`'s, the forward a remat recomputes counted
    once, and the `hardware`'s, every matmul the device runs. MFU is read off
    the first and HFU off the second (PaLM's distinction). `unsized` counts
    the instructions the step runs whose work neither holds (`_instruction_flops`):
    a Pallas kernel that states no cost (JAX's Triton lowering drops the
    kernel's `CostEstimate`; Mosaic's keep theirs) or its common walk's alone
    (`UNSIZED`: a chained launch's replay), an attention over
    sequences its shapes do not state (`packed_attention`), or a call nothing
    here knows, so where any runs both are lower bounds. `bounded` is the
    hardware FLOPs counted at a stated bound rather than their count: a loop's
    (a counted bound beside a predicate, `_counted_trips`: a walk over the
    segments its data holds, at most its bound's), or a kernel's that declares
    its statement the most its data takes (`BOUNDED`: a grouped GEMM's), so
    where any is, both are upper bounds (`bound`). `declined` counts the
    launches its programs planned that XLA's Rime pass declined after
    partitioning (`declined_launches`), once per site per program invocation."""

    model: float
    hardware: float
    unsized: float = 0.0
    bounded: float = 0.0
    declined: float = 0.0

    def __add__(self, other: "StepFlops") -> "StepFlops":
        return StepFlops(self.model + other.model, self.hardware + other.hardware,
                         self.unsized + other.unsized, self.bounded + other.bounded,
                         self.declined + other.declined)

    def __rmul__(self, calls: float) -> "StepFlops":
        """The FLOPs of `calls` such calls (a step split into microbatches, a loop's trips)."""
        return StepFlops(calls * self.model, calls * self.hardware, calls * self.unsized,
                         calls * self.bounded, calls * self.declined)

    @property
    def bound(self) -> str:
        """What the counts are, as a reported figure's name ends: `_lower_bound` where a launch's work went
        uncounted (`unsized`), `_upper_bound` where a loop was counted at its stated bound (`bounded`),
        `_estimate` where both (neither bound), else nothing (the step's own count)."""
        return tuple(BOUND_MARKS)[bool(self.unsized) + 2 * bool(self.bounded)]

    def utilizations(self, steps: int, step_time: float, peak: float | None) -> dict[str, float]:
        """The interval's HLO utilizations of `steps` steps of `step_time` seconds each, of `peak`
        (`model_flops_utilization`): train/hfu off `hardware` and train/hlo_flops_util off `model`,
        each named by what the counts are (`bound`), beside train/unsized_kernels, the launches a step,
        where any launch's work went uncounted, and train/declined_launches, the launches its programs
        planned that XLA's Rime pass declined (`declined`), where any is."""
        bound = self.bound
        scalars = {_logged_name(name, bound): utilization
                   for name, counted in (("hlo_flops_util", self.model), ("hfu", self.hardware))
                   if (utilization := model_flops_utilization(counted / steps, step_time, peak))
                   is not None}
        if self.unsized:
            scalars["train/unsized_kernels"] = self.unsized / steps
        if self.declined:
            scalars["train/declined_launches"] = self.declined / steps
        return scalars


NO_FLOPS = StepFlops(0.0, 0.0)
"""The FLOPs of no step, where an interval's sum starts."""


def logged_utilization(scalars: Mapping[str, float], name: str) -> tuple[float, str] | None:
    """Utilization `name` (`hfu`, `hlo_flops_util`) of an interval's logged `scalars` (`train/...`), under
    whichever name its count's bound gave it (`StepFlops.utilizations`), with that bound (`BOUND_MARKS`);
    None where the interval logged none."""
    return next(((scalars[_logged_name(name, bound)], bound) for bound in BOUND_MARKS
                 if _logged_name(name, bound) in scalars), None)


def _logged_name(name: str, bound: str) -> str:
    """The name an interval logs utilization `name` under (`StepFlops.utilizations`), read back by
    `logged_utilization`: its count's bound its suffix (`StepFlops.bound`)."""
    return f"train/{name}{bound}"


class CompiledMemory(NamedTuple):
    """A compiled step's memory as XLA analyses it (`Compiled.memory_analysis`), each in bytes: its
    arguments', its outputs', the outputs aliasing a donated argument, its temporaries' and its code's."""

    argument: int
    output: int
    alias: int
    temp: int
    generated_code: int
    live: int | None = None
    """The most its buffers hold at once over its schedule, as XLA's heap simulation states it
    (`peak_memory_in_bytes`): its arguments and the values live beside them, where `temp` is the one
    allocation its temporaries are packed into, that packing's room included. None where the backend states
    none (a TPU's, an older plugin's), never zero."""
    stopped: bool = False
    """Whether its compile stopped past the memory limit it compiled under (`stopped_at_memory_limit`,
    `dew.training.memory.LIMIT_EXIT`): after buffer assignment, its memory stated whole, or before optimizing
    where its arguments alone are over the limit, its arguments alone stated; an executable that runs
    nowhere, loaded or compiled ahead alike."""
    placed: int | None = None
    """The bytes the allocations it places its outputs in take, each a granule of the allocator's (`GRANULE`):
    every allocation its buffer assignment holds live out but an entry argument's (a donated one it writes
    over), a constant's or a thread-local one (`placed_outputs`); None where it states no assignment, its
    outputs then read as `output` less `alias`."""

    @property
    def summed(self) -> int:
        """The bytes one device holds while the program runs, as XLA sums them (its memory limit's sum,
        `dew.training.memory.LIMIT_EXIT`): its arguments, its outputs not written over them and its
        temporaries; native workspaces (cuBLAS, cuDNN, a kernel's scratch) lie outside it."""
        return self.argument + self.output - self.alias + self.temp


_ANALYSED: weakref.WeakKeyDictionary[jax.stages.Compiled, CompiledMemory | None] = (
    weakref.WeakKeyDictionary())

GRANULE = 256
"""The bytes a GPU's allocator (XLA's BFC) rounds each allocation up to."""


def placed_outputs(stated: bytes | None) -> int | None:
    """The bytes the allocations a program places its outputs in take (`CompiledMemory.placed`), each rounded
    up to the allocator's granule (`GRANULE`), as its buffer assignment `stated` states them (its memory
    analysis's, an `xla.BufferAssignmentProto` of no module's size limit); None where it states none. XLA's
    output bytes count each output's own size and none of the granules a step of many small outputs (its
    scalars, its norms' gradients) is placed in."""
    if not stated:
        return None
    assignment: Any = hlo.message_class("xla.BufferAssignmentProto").FromString(stated)
    return sum(-(-allocation.size // GRANULE) * GRANULE for allocation in assignment.buffer_allocations
               if allocation.maybe_live_out and not (allocation.is_entry_computation_parameter
                                                     or allocation.is_constant or allocation.is_thread_local))


def compiled_memory(executable: jax.stages.Compiled) -> CompiledMemory | None:
    """`executable`'s memory as XLA analyses it, None where its backend states none, read once an
    executable: the planner's probe and forecast, the step's headroom and the run's record
    (`dew.training.memory`), a step compiled ahead, and a GPU program's admission to the host's
    communicators (`dew.communicators`, its code's bytes) each read one compiled step, and each read walked
    its program again (0.2 to 0.5 s of a CPU U-Net step's, row 3763)."""
    if executable not in _ANALYSED:
        stats = hlo.memory_analysis(executable)
        _ANALYSED[executable] = None if stats is None else CompiledMemory(
            int(stats.argument_size_in_bytes), int(stats.output_size_in_bytes),
            int(stats.alias_size_in_bytes), int(stats.temp_size_in_bytes),
            int(stats.generated_code_size_in_bytes),
            int(stats.peak_memory_in_bytes) or None, bool(stats.stopped_at_memory_limit),
            placed_outputs(stats.serialized_buffer_assignment_proto))
    return _ANALYSED[executable]


def step_flops(compiled: jax.stages.Compiled) -> StepFlops | None:
    """FLOPs for one call of an executable that is already compiled.

    Every matmul and convolution in the optimized module counts once per time
    the module runs it, whether it is a `dot`, a `convolution`, or one of the
    cuBLAS, cuDNN convolution and cuDNN fused-attention custom calls a GPU
    backend hands them to. Backward passes count because they are in there.
    The forward a remat recomputes counts once in `model` and twice in
    `hardware`, because the card runs it twice. None comes back when the
    module contains a loop whose length neither XLA states nor its counter
    gives, since the count would then be the body's, not the run's. The count `counting` begins, waited for.
    """
    return counting(compiled).result()


def counting(compiled: jax.stages.Compiled) -> Produced[StepFlops | None]:
    """`step_flops(compiled)` counted on a thread of its own, begun at the first ask and held once an
    executable, as `compiled_memory` reads its analysis: a trainer's refits read their kept step's (PF03: its
    module walked again at each fit). A run's plan begins its step's as it takes the plan, and what reads the
    count waits for it there (a log's MFU, the plan's record, a package compiled ahead), so the first steps
    run beside it (a 40-layer hybrid MoE's step module: 21 s of its cold start)."""
    return _count(compiled)[0].flops


def launching(compiled: jax.stages.Compiled) -> Produced[tuple[Launched, ...] | None]:
    """The kernels `compiled` launches (`launched_calls`), read by its FLOP count's own read of its module
    (`counting`), begun as that is: the one read of a step's module the count makes serves both, none on the
    thread that compiled it. None where no module states them, which leaves them unread, not none: Rime's
    plan (`hlo.rime_compiled`), or an executable holding no module (`hlo.compiled_modules`)."""
    return _count(compiled)[0].launches


def traffic(compiled: jax.stages.Compiled) -> Produced[float | None]:
    """The bytes one call of `compiled` moves through its devices' memory, as its compiled module states
    them (`_module_traffic`: each kernel's operands and results, a loop's body at its trips) or Rime's plan
    of it (`rime_traffic`), read by its FLOP count's own read of its module where asked before that began
    (`counting`; ask this first to share it), else by a read of its own: asked by a reprice of the program
    alone (`dew.training.repricing.compiled_seconds`), so no count of a step no reprice prices reads it.
    Held apart from the count, each let go of alone where its read fails (`_failed`). None where neither
    states them (an executable holding no module) or a loop's trips are unread."""
    moved = _count(compiled, moved=True)[1]
    assert moved is not None, "a count asked for its traffic reads it"
    return moved


class _Count(NamedTuple):
    """What one read of a compiled module gives of its count (`_count_into`): its FLOPs and its launches."""

    flops: Produced[StepFlops | None]
    launches: Produced[tuple[Launched, ...] | None]


def _count(compiled: jax.stages.Compiled, *, moved: bool = False
           ) -> tuple[_Count, Produced[float | None] | None]:
    """`compiled`'s count (`counting`, `launching`) and, where `moved` asks it or another ask began it, its
    traffic (`traffic`), each begun at its first ask on a thread of its own, one read of its module serving
    both where both are begun at once; a traffic asked of a count already begun is read apart."""
    # Held, its count begun, or neither: an interrupt landing between would leave a held count nothing
    # ends, which every later ask waits on.
    with interrupts_held():
        with _COUNTING:
            counted, carried = _COUNTED.get(compiled), _MOVED.get(compiled)
            if counted is not None and (carried is not None or not moved):
                return counted, carried
            # Running as its readers take it, so none cancels the count the others wait for.
            held = _COUNTED[compiled] = _Count(Produced(), Produced()) if counted is None else counted
            owed = carried
            if moved and carried is None:
                owed = _MOVED[compiled] = Produced()
            # What this read makes: the count where none was held, the traffic where none was.
            reading = (None if counted is not None else held, None if owed is carried else owed)
            for each in (*(reading[0] or ()), *(() if reading[1] is None else (reading[1],))):
                each.set_running_or_notify_cancel()
        # In the asker's context, so a count asked within `hlo.modules_held` reads the modules its other
        # readers read; behind the asker as a compile is, which the process's end waits for, as it waits for
        # what the count's end writes (a plan's record of it).
        context = contextvars.copy_context()

        def count() -> None:
            context.run(_count_into, compiled, *reading)

        try:
            begun_behind(count, name="dew-step-flops", waiting=_waiting)
        except BaseException as failed:
            # Held already, so an asker beside this one waits on it: failed, not left pending for ever.
            _failed(compiled, *reading, failed)
            raise
    return held, owed


def _waiting() -> None:
    logging.getLogger(__name__).info("the process's end waits for a step's FLOP count")


def _count_into(compiled: jax.stages.Compiled, held: _Count | None, owed: Produced[float | None] | None
                ) -> None:
    """Into `held`, where given, `compiled`'s count (`hlo_flops`) and its launches (`launched_calls`), and
    into `owed`, where given, the bytes its kernels move (`_module_traffic`), from one read of its module,
    or the error that ended it (`_failed`). Rime's plan, of which no module is: its plugin's count
    (`rime_flops`) and its plan's traffic (`rime_traffic`); an executable holding no module, neither.
    Launches and traffic no module states are unread (None), which no reader takes for none."""
    try:
        launches: tuple[Launched, ...] | None = None
        flops: StepFlops | None = None
        moved: float | None = None
        if hlo.rime_compiled(compiled):
            flops = None if held is None else rime_flops(compiled)
            moved = None if owed is None else rime_traffic(compiled)
        elif (module := _native_held(compiled)) is not None:
            read = _read(module, described=False)
            if held is not None:
                flops, launches = _module_flops(module, *read), tuple(_module_launches(*read))
            moved = None if owed is None else _module_traffic(*read)
    except BaseException as failed:
        _failed(compiled, held, owed, failed)
    else:
        if held is not None:
            held.flops.set_result(flops)
            held.launches.set_result(launches)
        if owed is not None:
            owed.set_result(moved)


def _failed(compiled: jax.stages.Compiled, held: _Count | None, owed: Produced[float | None] | None,
            failed: BaseException) -> None:
    """`held`, `compiled`'s count, and `owed`, its traffic, each where its read was, ended by `failed`, and
    each let go of where it is still the one held: the error's traceback holds `compiled`, which its weak
    key would then never free, and a later ask reads again; a count or a traffic another read holds is
    that read's, and stays. Ended past `_COUNTING`, as its count's are (`_count_into`): a future runs its
    readers' callbacks as it ends, and one asking for a count takes `_COUNTING` again."""
    with _COUNTING:
        if held is not None and _COUNTED.get(compiled) is held:
            del _COUNTED[compiled]
        if owed is not None and _MOVED.get(compiled) is owed:
            del _MOVED[compiled]
    for each in (*(() if held is None else held), *(() if owed is None else (owed,))):
        each.set_exception(failed)


def rime_traffic(compiled: jax.stages.Compiled) -> float | None:
    """The bytes one call of a Rime compile moves through its devices' memory, as its plan states each
    step's tensors (`rime.memory_plan`): every tensor a step reads and every result it writes, a library
    call's scratch none; each loop's body once, its plan stating no loop's turns, as XLA's own estimate of
    a program reads it: an estimate, which no bound takes. None for a plan of no step."""
    import rime

    plan = rime.memory_plan(compiled)
    tensors = plan.tensors
    moved = sum(tensors[each].bytes for step in plan.steps for each in (*step.reads, *step.writes)
                if tensors[each].kind != "workspace")
    return float(moved) if plan.steps else None


def _module_traffic(computations: dict[str, _Computation], entry: str | None) -> float | None:
    """The bytes one call of a module read for a count (`_read`) moves through its devices' memory: each
    kernel it launches (a fusion, a custom call, a matmul no fusion holds), its operands read and its result
    written whole, as many times as its computation runs (a loop's body its trips), of each conditional's
    branches the one that moves the most, which is the one a run of it takes at most, as the count takes its
    FLOPs (`_inclusive`); none within a fusion, whose kernel is the fusion's. An estimate of a compiled
    program's traffic, as its partitioned module states it (`dew.training.repricing.compiled_seconds`): an
    operand or a result that is a tuple beside its first array, and a kernel of another kind (a copy, a
    collective), move none here. None for a module of no entry computation or a loop of unread trips."""
    if entry is None:
        return None

    @functools.cache
    def moved(name: str) -> float:
        computation, total = computations[name], 0.0
        counted = computation.instructions if computation.counted is None else computation.counted
        for held in counted:
            each = computation.instructions[held]
            if each.op in _KERNELS:
                written = sum(each.buffers) if each.buffers else _named_bytes(computation, held)
                total += written + sum(_named_bytes(computation, operand) for operand in each.operands)
                continue
            branches = _branches(each)
            for callee, times in _call_counts(each, computation, computations).items():
                if callee in computations and times and callee not in branches:
                    total += times * moved(callee)
            total += max((moved(branch) for branch in branches if branch in computations), default=0.0)
        return total

    total = moved(entry)
    return total if math.isfinite(total) else None


_KERNELS = frozenset({"fusion", "custom-call", *_MATMULS})
"""The instructions a traffic count reads as the kernels a module launches (`_module_traffic`)."""


def _named_bytes(computation: _Computation, name: str) -> int:
    """The bytes the first array of `computation`'s value `name` holds, as a count's read sizes it
    (`_bytes`); none for a tuple's."""
    return _bytes(computation.elements.get(name, ""), computation.shapes.get(name, ()))


_COUNTED: weakref.WeakKeyDictionary[jax.stages.Compiled, _Count] = weakref.WeakKeyDictionary()
_MOVED: weakref.WeakKeyDictionary[jax.stages.Compiled, Produced[float | None]] = weakref.WeakKeyDictionary()
_COUNTING = threading.Lock()


@dataclass(frozen=True)
class CountedFlops:
    """The FLOPs of `calls` calls of a step's program as its count gives them once done (`counting`): a run's
    steps hold these, and an interval sums them as it logs (`summed_flops`), so no step waits for a count;
    with `bounded`, the program's hardware work the bound of its calls' (`StepFlops.bounded`: a step at its
    pass count's cap, `dew.training.compiler.DrawingStep`)."""

    count: Produced[StepFlops | None]
    calls: int = 1
    bounded: bool = False

    def result(self) -> StepFlops | None:
        """These calls' FLOPs, their count waited for; None where it counted none."""
        flops = self.count.result()
        if flops is None:
            return None
        flops = self.calls * flops
        return replace(flops, bounded=flops.hardware) if self.bounded else flops


def summed_flops(counted: Mapping[CountedFlops, int] | None) -> StepFlops | None:
    """The FLOPs of steps that ran each of `counted`'s programs that many times, each count waited for: none
    where a step's work is unknown (`counted` None) or any program counted none."""
    if counted is None:
        return None
    total = NO_FLOPS
    for flops, steps in counted.items():
        each = flops.result()
        if each is None:
            return None
        total = total + steps * each
    return total


def compiled_flops(compiled: jax.stages.Compiled) -> float | None:
    """The hardware FLOPs of one call of a compiled executable (`step_flops`)."""
    flops = step_flops(compiled)
    return None if flops is None else flops.hardware


BACKWARD = "transpose(jvp("
"""What a backward's op names hold (`weight_gathers`): JAX traces a gradient under its forward's transpose, a
remat's recompute of the forward among it."""


_CARRIES = frozenset({"bitcast", "bitcast-convert", "convert", "copy", "reshape", "transpose", "slice",
                      "dynamic-slice", "optimization-barrier"})
"""The ops a weight reaches a gather through, read by their first operand (`weight_gathers`): a view, a
copy, a cast, a slice of it, a dynamic slice's array (its indices beside it)."""


type Origins = Callable[[int, int | None], bool | None]
"""Whether a computation's parameter, by its number and its tuple element (None for the whole parameter),
holds a model's variables (`weight_gathers`): True, False, or None where its origin is unknown."""


def entry_weights(compiled: jax.stages.Compiled, leaves: Sequence[bool | None]) -> Origins:
    """The origins of `compiled`'s entry parameters (`Origins`), from whether each leaf of the arguments it
    was traced over, in their order (its `in_tree`), is a model's variable (`leaves`): each parameter's the
    argument's it holds (`hlo.entry_arguments`), none a model's where it holds no argument (an effect's
    token, a constant JAX hoisted). Every parameter's origin unknown (None) where the executable states no
    such map or `leaves` is not one per argument."""
    arguments = hlo.entry_arguments(compiled)
    if arguments is None or len(leaves) != compiled.in_tree.num_leaves:
        return lambda number, element: None

    def origin(number: int, element: int | None) -> bool | None:
        if element is not None or not 0 <= number < len(arguments):
            return None  # A tuple's element: the map counts no tupled entry.
        argument = arguments[number]
        return False if argument is None else leaves[argument]

    return origin


def _reads_arguments(computations: Mapping[str, _Computation], computation: _Computation, name: str,
                     bound: Origins, element: int | None = None) -> bool | None:
    """Whether `name` in `computation` (its parameters' origins `bound`: the module's own at its entry
    computation, its caller's operands' in a callee) reads a model's variables alone, `element` of it where
    it is a tuple: through the ops that carry a weight (`_CARRIES`), a tuple's element, a concatenation of
    weights, or a fusion's or a call's root through its parameters (`weight_gathers`); False where it reads
    anything else, None where it reads variables and arguments of unknown origin alone."""
    instruction = computation.instructions.get(name)
    if instruction is None:
        return False
    op, operands = instruction.op, instruction.operands
    if op == "parameter":
        return bound(instruction.parameter, element)
    if op == "tuple" and element is not None:
        return _reads_arguments(computations, computation, operands[element], bound)
    if op == "get-tuple-element":
        return _reads_arguments(computations, computation, operands[0], bound, instruction.tuple_index)
    if op in _CARRIES and operands:
        return _reads_arguments(computations, computation, operands[0], bound,
                                element if op == "optimization-barrier" else None)
    if op == "concatenate":
        read = [_reads_arguments(computations, computation, each, bound) for each in operands]
        return False if False in read else None if None in read else True
    if (op == "call" or (op == "fusion" and element is None)) and instruction.called:
        body = computations[instruction.called[0]]
        return body.root is not None and _reads_arguments(
            computations, body, body.root, _bound(computations, computation, operands, bound), element)
    return False


def _bound(computations: Mapping[str, _Computation], computation: _Computation, operands: tuple[str, ...],
           bound: Origins) -> Origins:
    """A callee's parameters' origins, each its operand's in its caller `computation` (`_reads_arguments`)."""
    return lambda number, element: number < len(operands) and _reads_arguments(
        computations, computation, operands[number], bound, element)


def _users(computation: _Computation) -> dict[str, list[_Instruction]]:
    """Each value of `computation`'s instructions that read it, by its name."""
    held: dict[str, list[_Instruction]] = {}
    for instruction in computation.instructions.values():
        for operand in instruction.operands:
            held.setdefault(operand, []).append(instruction)
    return held


def weight_gathers(source: str | Iterable[str] | jax.stages.Compiled, weights: Origins
                   ) -> dict[str, float] | None:
    """The bytes one call of an optimized module (`hlo_module`) all-gathers of a model's variables among its
    arguments (a step's weights, gathered whole from their shards, as fully sharded data parallelism gathers
    them), in its forward and in its backward (`BACKWARD` in the op names: a gradient's, and a remat's
    recompute of the forward): `{"forward": bytes, "backward": bytes, "unknown": bytes}`, read in its entry
    computation, which one call runs once, and the computations it runs there (a fusion's, a generic async
    op's). Which entry parameters hold variables is `weights`' to say (`entry_weights`: the step's own
    arguments, never read off a dtype or a name). A gather's operand is a variable's where it reads
    variables alone, through the ops that carry a weight (`_CARRIES`, a tuple's element, a concatenation of
    weights, a fusion's root through its parameters); a gather of anything else (an activation, a loop's
    carry, a batch's input, the optimizer's state) counts in none. Each operand's bytes are its gathered
    result's, in the phase its own op names say: a gather of one operand by its own names, a combined
    gather's each by the names of the tuple element that reads its result; `unknown` where none says (XLA's
    combiner joins gathers of both phases under one name) or the operand's origin is unknown, which a
    reader takes as unread, never as none. A gather in a loop counts once a trip (`gathered_weights`); one
    whose runs its module bounds but does not state (a loop's trips bounded or unstated, a conditional's
    branch) counts once, `unknown`. None for a module of no entry computation."""
    gathered = gathered_weights(source, weights)
    if gathered is None:
        return None
    found = {"forward": 0.0, "backward": 0.0, "unknown": 0.0}
    for each in gathered:
        fewest, most = each.runs
        found[each.phase if fewest == most else "unknown"] += each.bytes * (fewest if fewest == most else 1.0)
    return found


class WeightGather(NamedTuple):
    """One weight operand an optimized module all-gathers (`gathered_weights`): its phase (`forward`,
    `backward`, or `unknown`, `weight_gathers`'), its gathered bytes a run, the fewest and most runs one call
    makes of it (its loops' trips, as stated or counted; a loop bounded by its counter beside another
    predicate, or a conditional's branch, at fewest none; a loop whose trips are unread at most infinitely
    many), whether the launches its schedule places between its start and completion may hide it
    (`collective_overlap`: an asynchronous gather with a launch between; neither one run as one op nor one
    completed as it starts), and its device groups (`hlo.collective_groups`, every device where it states
    none)."""

    phase: str
    bytes: int
    runs: tuple[float, float]
    hidden: bool
    groups: tuple[tuple[int, ...], ...]

    @property
    def kind(self) -> str:
        """The collective it is (`trace.COLLECTIVES`), as an `Exchange` states its own."""
        return "all-gather"


class Exchange(NamedTuple):
    """One collective a call of a compiled program runs that is no weight's gather (`exchanged`): an expert
    dispatch's ragged or dense all-to-all, a gradient's reduce-scatter or all-reduce, a permute, an
    activation's gather; its kind (`trace.COLLECTIVES`), the bytes of its result a device holds a run (an
    async pair's completion's), its fewest and most runs, whether its schedule may hide it, and its device
    groups, every device's where it states none (`WeightGather`'s alike). An exchange a plan states with no
    kind, runs or groups (Rime's, `_rime_exchanged`) states its kind `exchange`, unbounded runs and groups
    None: priced at most as unbounded, and none of what a bound reads."""

    kind: str
    bytes: int
    runs: tuple[float, float]
    hidden: bool
    groups: tuple[tuple[int, ...], ...] | None


class Exchanged(NamedTuple):
    """What one call of a compiled program exchanges between its devices (`exchanged`): its weights'
    gathers (`gathers`), every other collective (`others`) and the gathers of operands whose origin is
    unknown (`unweighed`, phase `unknown`: a weight's or not, which an estimate of its exchanges prices and
    a bound of its weights' reads none of; row 21453), each counted once."""

    gathers: list[WeightGather]
    others: list[Exchange]
    unweighed: list[WeightGather]


def gathered_weights(source: str | Iterable[str] | jax.stages.Compiled, weights: Origins
                     ) -> list[WeightGather] | None:
    """Each weight operand one call of an optimized module all-gathers (`WeightGather`, `weight_gathers`,
    `exchanged`'s gathers). None for a module of no entry computation."""
    read = exchanged(source, weights)
    return None if read is None else [*read.gathers, *read.unweighed]


def exchanged(source: str | Iterable[str] | jax.stages.Compiled, weights: Origins) -> Exchanged | None:
    """Every collective one call of an optimized module runs (`Exchanged`), each weight operand a gather
    reads a `WeightGather` and every other an `Exchange` (row 21332: an expert's ragged all-to-all was
    priced as none): read in its entry computation and every computation it runs there, a fusion's, a
    call's, a generic async op's, a conditional's branches (each bound to its own operand) and a loop's
    body, whose parameter's elements the loop carries unchanged hold what its operand's do (`_looped`), each
    collective of a body run as many times as its loops' trips (`_call_counts`, `_bounded_calls`), each
    hidden where its schedule starts it apart from its completion with a launch between (`_in_flight`):
    the module read and its instructions walked once for all. A Rime compile, which holds no module, its
    plan's (`_rime_exchanged`). None for a module of no entry computation."""
    if isinstance(source, jax.stages.Compiled) and hlo.rime_compiled(source):
        return _rime_exchanged(source)
    module = _walked(source)
    if module is None:
        return None
    instructions = list(hlo.instructions(module))
    computations, entry = _described(module, instructions)
    if entry is None:
        return None
    hidden = {(each.computation, each.name) for each in _in_flight(instructions, hlo.scheduled(module))
              if each.asynchronous and each.launches}
    found: list[WeightGather] = []
    unweighed: list[WeightGather] = []
    others: list[Exchange] = []

    def phase(names: tuple[str, ...]) -> str:
        return "backward" if any(BACKWARD in each for each in names) else "forward"

    def counted(computation: _Computation, operands: tuple[str, ...], bound: Origins, gathered: _Instruction,
                elements: list[_Instruction], named: tuple[str, ...], told: tuple) -> None:
        """Each weight operand of a gather (its `operands`, read in `computation` under `bound`) counted at
        the bytes of the instruction holding its gathered arrays (`gathered`), in its phase: one operand's
        by the gather's `named`, a combined gather's each by its tuple element's (`elements`); one of
        unknown origin in neither. `told`: its runs, whether it may be hidden and its groups."""
        for index, (operand, size) in enumerate(zip(operands, gathered.buffers, strict=False)):
            weighed = _reads_arguments(computations, computation, operand, bound)
            if weighed is None:  # Of unknown origin: no weight's for certain, which a floor reads none of.
                unweighed.append(WeightGather("unknown", size, *told))
                continue
            if weighed is False:  # An activation's gather, or another value's: an exchange of its own.
                others.append(Exchange("all-gather", size, *told))
                continue
            said = [user.traced for user in elements if user.tuple_index == index and user.traced]
            found.append(WeightGather(phase(named) if len(operands) == 1
                                      else phase(said[0]) if said else "unknown", size, *told))

    def walk(name: str, bound: Origins, runs: tuple[float, float]) -> None:
        computation = computations[name]
        read = _users(computation)
        # An asynchronous op's result is its `-done`'s, whose tuple elements read it.
        done = {instruction.operands[0]: each for each, instruction in computation.instructions.items()
                if instruction.op.endswith("-done") and instruction.operands}

        def elements(each: str) -> list[_Instruction]:
            return [user for user in read.get(done.get(each, each), ()) if user.op == "get-tuple-element"]

        for each, instruction in computation.instructions.items():
            if instruction.op in ("all-gather", "all-gather-start"):
                landed = computation.instructions[done.get(each, each)]
                counted(computation, instruction.operands, bound, landed, elements(each), instruction.traced,
                        (runs, (name, each) in hidden, instruction.groups))
            elif instruction.op == "async-start" and instruction.called:
                # A generic async op over a computation holding the gather (XLA's async wrapping of a
                # collective): the gather's operands are the start's, its result the wrapped root's.
                body = computations[instruction.called[0]]
                wrapped = body.instructions.get(body.root) if body.root is not None else None
                if wrapped is not None and wrapped.op == "all-gather":
                    inner = _bound(computations, computation, instruction.operands, bound)
                    told = (runs, (name, each) in hidden, wrapped.groups)
                    counted(body, wrapped.operands, inner, wrapped, elements(each),
                            instruction.traced or wrapped.traced, told)
                elif wrapped is not None and (kind := collective(wrapped.op)) is not None:
                    others.append(Exchange(kind, sum(wrapped.buffers), runs, (name, each) in hidden,
                                           wrapped.groups))
            elif (kind := collective(instruction.op)) is not None and not instruction.op.endswith("-done"):
                # Any other collective, at its completion's result where it runs as an async pair.
                landed = computation.instructions[done.get(each, each)]
                others.append(Exchange(kind, sum(landed.buffers), runs, (name, each) in hidden,
                                       instruction.groups))
            elif instruction.op in ("fusion", "call") and instruction.called:
                # A fusion that gathers (XLA's collective fusion), or a called computation: its gathers'
                # operands its own.
                walk(instruction.called[0], _bound(computations, computation, instruction.operands, bound),
                     runs)
            elif instruction.op == "conditional" and instruction.called:
                # Each branch at most as often as the conditional runs, at fewest never; its parameter its
                # own operand, past the predicate.
                for number, branch in enumerate(instruction.called, 1):
                    walk(branch, _bound(computations, computation, instruction.operands[number:number + 1],
                                        bound), (0.0, runs[1]))
            elif instruction.op == "while" and instruction.called:
                body = _body(instruction)
                trips = _call_counts(instruction, computation, computations)[body]
                exact = math.isfinite(trips) and body not in _bounded_calls(instruction, computations)
                walk(body, _looped(computations, computation, instruction, bound),
                     (_times(runs[0], trips if exact else 0.0), _times(runs[1], trips)))

    walk(entry, weights, (1.0, 1.0))
    return Exchanged(found, others, unweighed)


def _rime_exchanged(compiled: jax.stages.Compiled) -> Exchanged:
    """What a Rime compile exchanges, as its plan states it (`rime.memory_plan`): each exchange step's
    results' bytes, its kind, its runs and its device groups unstated, which no reading of its operands or
    its loops stands in for (an exchange reading a weight is not thereby a gather), so no weight gather is
    read and each is an `Exchange` of kind `exchange`, unbounded at most and none of a bound (row 21328)."""
    import rime

    plan = rime.memory_plan(compiled)
    tensors = plan.tensors
    others = [Exchange("exchange", sum(tensors[each].bytes for each in step.writes), (0.0, math.inf),
                       hidden=False, groups=None) for step in plan.steps if step.kind == "exchange"]
    return Exchanged([], others, [])


def _times(runs: float, trips: float) -> float:
    """`runs` times `trips`, none where either is (an infinite count of none none)."""
    return 0.0 if runs == 0.0 or trips == 0.0 else runs * trips


def _looped(computations: Mapping[str, _Computation], caller: _Computation, loop: _Instruction,
            bound: Origins) -> Origins:
    """A loop's body's parameter's origins (`_reads_arguments`): each element of the state it carries
    unchanged from trip to trip (its root's element its parameter's own, through a copy or a view), its
    operand's in `caller`, as every trip reads it; every other element's none, a value the trips make."""
    body = computations[_body(loop)]
    entering = _bound(computations, caller, loop.operands, bound)
    root = body.instructions.get(body.root) if body.root is not None else None

    def kept(element: int) -> bool:
        if root is None or root.op != "tuple" or element >= len(root.operands):
            return False
        instruction = body.instructions.get(root.operands[element])
        while instruction is not None and instruction.op in ("bitcast", "copy") and instruction.operands:
            instruction = body.instructions.get(instruction.operands[0])
        if instruction is None or instruction.op != "get-tuple-element":
            return False
        held = body.instructions.get(instruction.operands[0])
        return held is not None and held.op == "parameter" and instruction.tuple_index == element

    return lambda number, element: element is not None and kept(element) and entering(number, element)


class Overlap(NamedTuple):
    """A collective and the launches scheduled between its start and completion in one computation.
    The schedule shows opportunities for overlap. A device trace measures what actually overlaps."""

    kind: str
    computation: str
    name: str
    traced: frozenset[Traced]
    bytes: int
    asynchronous: bool
    kernels: int
    work: float | None
    buffers: tuple[int, ...] = ()

    @property
    def overlapped(self) -> bool:
        return self.kernels > 0


_UNLAUNCHED = frozenset({"parameter", "constant", "get-tuple-element", "tuple", "bitcast", "after-all",
                         "partition-id", "replica-id", "opt-barrier"})


def _launches(op: str) -> bool:
    """Whether a scheduled op of opcode `op` (`_opcodes`) launches work a collective in flight may overlap:
    none of the ops that launch nothing (`_UNLAUNCHED`), another collective or an async op's half."""
    return op not in _UNLAUNCHED and collective(op) is None and not op.endswith(("-start", "-done"))


class _InFlight(NamedTuple):
    """A collective a module's schedule runs (`_in_flight`): its computation, its name, its kind
    (`trace.COLLECTIVES`), whether it runs as a start and a completion, the name of the instruction holding
    its result (a generic async pair's wrapped root, a native pair's completion, one op's itself) and the
    launches its schedule places between its start and its completion (`_launches`), none for one op."""

    computation: str
    name: str
    kind: str
    asynchronous: bool
    held: str
    launches: list[str]


def _in_flight(instructions: Sequence[hlo.Instruction], schedule: Mapping[str, Sequence[str]]
               ) -> Iterator[_InFlight]:
    """Each collective a module's `schedule` runs (`hlo.scheduled`) outside a generic async op's wrapped
    computation (`_InFlight`), read from its `instructions` (`hlo.instructions`), each op as it runs
    (`_opcodes`: a generic async op's its wrapped op's)."""
    from dew.telemetry.benchmark import _opcodes

    ops = _opcodes(instructions)
    operands = {op.name: op.operands for op in instructions}
    roots = {op.computation: op.name for op in instructions if op.root}
    wrapped = {op.name: roots[body] for op in instructions if op.opcode == "async-start"
               for body in op.called}
    for computation, order in schedule.items():
        if roots.get(computation) in wrapped.values():
            continue
        ends = {operand: index for index, name in enumerate(order) if ops[name].endswith("-done")
                for operand in operands[name]}
        for index, name in enumerate(order):
            op = ops[name]
            kind = collective(op)
            if kind is None or op.endswith("-done"):
                continue
            end = ends.get(name, index)
            yield _InFlight(computation, name, kind, op.endswith("-start"), wrapped.get(name, order[end]),
                            [other for other in order[index + 1:end] if _launches(ops[other])])


def collective_overlap(source: str | Iterable[str] | jax.stages.Compiled) -> tuple[Overlap, ...]:
    """Read the scheduled collectives of an executable once each (`_in_flight`). The called root of a
    generic async pair identifies its operation and result buffers. Native pairs report sizes at
    completion."""
    parsed = hlo_module(source)
    if parsed is None:
        return ()
    module = hlo.walk(parsed)
    described = hlo_instructions(module)
    found = []
    for each in _in_flight(list(hlo.instructions(module)), hlo.scheduled(module)):
        work = [described[other].flops for other in each.launches]
        completed = described[each.held]
        found.append(Overlap(each.kind, each.computation, each.name,
                             described[each.name].traced | completed.traced, sum(completed.buffers),
                             each.asynchronous, len(work), _summed(work), completed.buffers))
    return tuple(found)


RIME_FLOPS = ("hardware_flops", "bounded_flops", "unsized_launches")
"""The FLOPs Rime's PJRT plugin states of every program it compiles, in its cost analysis (`rime_flops`)."""


def rime_flops(compiled: jax.stages.Compiled) -> StepFlops:
    """One call's FLOPs as Rime's PJRT plugin states them of its plan, which no HLO module is
    (`cost_analysis`, `RIME_FLOPS`): every product its launches run (`hardware_flops`), those counted at a
    stated bound (`bounded_flops`) and the launches whose work it could not size (`unsized_launches`), with
    the model's share of them (`model_flops`) where the program states which products a remat recomputes.
    Where it does not, the model's FLOPs are the hardware's at most: counted so and bounded, as the names
    its utilizations are logged by say (`StepFlops.bound`), never guessed."""
    cost = compiled.cost_analysis()
    assert cost is not None, "Rime's plugin states the cost of every program it compiles"
    hardware, bounded, unsized = (float(cost[key]) for key in RIME_FLOPS)
    model = cost.get("model_flops")
    if model is None:
        return StepFlops(hardware, hardware, unsized, hardware)
    return StepFlops(float(model), hardware, unsized, bounded)


def hlo_flops(source: str | jax.stages.Compiled) -> StepFlops | None:
    """Matmul and convolution FLOPs of one call of an optimized HLO module (`hlo_module`: a compiled
    executable's, or one written as text), read and weighted once: the forward a remat recomputes counted
    once in `model` and each time it runs in `hardware`, each Pallas kernel at the cost
    it states, the model's share of it where it declares one (`MODEL_FLOPS`),
    beside the custom calls it runs whose work neither counts
    (`StepFlops.unsized`, `sizes`) and the launches XLA's Rime pass declined (`declined_launches`)."""
    module = _native_held(source)
    return None if module is None else _module_flops(module, *_read(module, described=False))


def _module_flops(module: hlo.NativeModule, computations: dict[str, _Computation], entry: str | None
                  ) -> StepFlops | None:
    """`hlo_flops` of `module`, read for a count alone (`_read`, `computations` and `entry`)."""
    declines = declined_launches(module)
    if declines:
        logging.getLogger(__name__).warning(
            "XLA inlined composites declined after partitioning: %s", declines)
    if entry is None:
        return None
    found = _inclusive(entry, computations, {})
    if declines:
        found = replace(found, declined=float(len(declines)))
    totals = (found.model, found.hardware, found.unsized, found.bounded)
    return found if all(math.isfinite(total) for total in totals) else None


def _inclusive(name: str, computations: dict[str, _Computation], memo: dict[str, StepFlops]) -> StepFlops:
    """The FLOPs of one call of computation `name` with every computation it runs (`hlo_flops`): its own
    instructions', each computation it calls times the calls (`_call_counts`, a loop's body its trips), and
    of each conditional's branches the one of the most hardware FLOPs, the most a run of it takes: a
    conditional runs one branch, where every branch summed counted a rare walk's kernel beside the common
    one's (a scaled walk's)."""
    if name in memo:
        return memo[name]
    computation = computations[name]
    counted = [(_instruction_flops(instruction, computation.shapes), instruction.recomputed)
               for instruction in computation.counts()]
    sized = [(flops, recomputed) for flops, recomputed in counted if flops is not None]
    total = StepFlops(sum(flops.model for flops, recomputed in sized if not recomputed),
                      sum(flops.hardware for flops, _ in sized), float(len(counted) - len(sized)),
                      sum(flops.hardware for flops, _ in sized if flops.bounded))
    for instruction in computation.counts():
        branches = _branches(instruction)
        stated = _bounded_calls(instruction, computations)
        for callee, times in _call_counts(instruction, computation, computations).items():
            if callee in computations and times and callee not in branches:
                called = _inclusive(callee, computations, memo)
                # A call that runs none adds none, however many times its loop would.
                if called != NO_FLOPS:
                    made = times * called
                    # A loop counted at its stated bound: all its work an upper bound's.
                    total = total + (replace(made, bounded=made.hardware) if callee in stated
                                     else made)
        ran = [_inclusive(branch, computations, memo) for branch in branches if branch in computations]
        if ran:
            total = total + max(ran, key=lambda flops: (flops.hardware, flops.model, flops.unsized))
    memo[name] = total
    return total


def model_flops_utilization(
    flops_per_step: float | None, step_time: float, peak: float | None
) -> float | None:
    """Fraction of one device's dense `peak` achieved by its executable, None
    where the device states no peak.

    The optimized module is the program one device runs under SPMD, so its
    shapes are per-device and the denominator is one device's peak rather
    than the mesh's.
    """
    if not flops_per_step or step_time <= 0 or peak is None:
        return None
    return flops_per_step / step_time / peak
