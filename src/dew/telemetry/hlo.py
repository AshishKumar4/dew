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
# Modified by Dew: ported from jax/_src/hlo_reader.py, read as Dew's own
# (the JAX fork's audit of 2026-11-26, its C03).
"""A compiled HLO module read through XLA's own schema: walked an instruction at a time (`walk`, its
instructions `instructions`), and its serialized records (a buffer assignment) as XLA's messages
(`message_class`).

The schema is XLA's hlo.proto and what it imports, at the XLA commit `XLA_COMMIT` names, held as one
serialized FileDescriptorSet beside this module (`xla_protos.binpb`, written by tools/xla_protos.py) in a
descriptor pool of its own (`pool`): another library's copy of these files (xla/xla_data.proto) in protobuf's
default pool does not meet it. A module is read through XLA's bindings, each instruction its own small
`xla.HloInstructionProto`, never serialized whole: a large program's module (its kernels' configs) passes the
2 GiB one protobuf holds. Protobuf is imported on first use.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import importlib
import importlib.resources
import itertools
import json
import logging
import re
import threading
import weakref
from collections.abc import (
    Callable,
    Container,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Set as AbstractSet,
)
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import jax

from dew import _cache
from dew._coordination import Produced
from dew._devices import RIME_PLATFORMS
from dew._interrupts import interrupts_held, interrupts_held_but
from dew._records import scoped

if TYPE_CHECKING:
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message import Message

_log = logging.getLogger(__name__)

XLA_COMMIT = "97b8433b3ed82b78b742f751d2c7f510e5d78d25"
"""The openxla/xla commit whose xla/xla_data.proto, xla/service/metrics.proto and xla/service/hlo.proto
`xla_protos.binpb` describes (tools/xla_protos.py): the one the pinned jaxlib was built from, which a pin's
change regenerates it at."""


class NativeInstruction(Protocol):
    """An instruction of a module XLA's bindings hold (`jaxlib._hlo.HloInstruction`), read by its proto."""

    @property
    def name(self) -> str: ...

    def as_serialized_proto(self) -> bytes: ...


class NativeComputation(Protocol):
    """A computation of a module XLA's bindings hold (`jaxlib._hlo.HloComputation`)."""

    @property
    def name(self) -> str: ...

    @property
    def unique_id(self) -> int: ...

    def instructions(self) -> Sequence[NativeInstruction]: ...

    def root_instruction(self) -> NativeInstruction: ...


class NativeModule(Protocol):
    """An HLO module XLA's bindings hold (`jaxlib._hlo.HloModule`: a compiled executable's `hlo_modules()`,
    `module_from_text`'s), read a computation and an instruction at a time (`walk`); serialized whole only
    where a text wrote it (`module_from_text`)."""

    @property
    def name(self) -> str: ...

    @property
    def frontend_attributes(self) -> Mapping[str, str]: ...

    def as_serialized_hlo_module_proto(self) -> bytes: ...

    def computations(self) -> Sequence[NativeComputation]: ...

    def entry_computation(self) -> NativeComputation: ...


class Instruction(NamedTuple):
    """An instruction of a module (`instructions`): the computation holding it, its name and opcode, its
    custom-call target (None where it is no custom call), its operands and the computations it calls (a
    fusion's, a while loop's body and condition, a conditional's branches, a call's), each by name, whether
    it is its computation's root and whether its computation is the module's entry, and the instruction as
    XLA's schema holds it (`proto`, an `xla.HloInstructionProto`: its shape, dimension numbers and backend
    config, which the fields above do not name)."""

    computation: str
    name: str
    opcode: str
    custom_call_target: str | None
    operands: tuple[str, ...]
    called: tuple[str, ...]
    root: bool
    entry: bool
    proto: Any
    """An `xla.HloInstructionProto`, a message class `pool` makes, which no static type names."""


class Trips(NamedTuple):
    """XLA's trip count annotation of a while loop (`while_trips`, its `WhileLoopBackendConfig`): its steps,
    and where XLA states them (its annotator's affine loops alone), its counter's start and stride and the
    state element holding the counter."""

    steps: int
    init: int | None
    step: int | None
    counter: int | None


def while_trips(config: str | bytes) -> Trips | None:
    """A while loop's trip count annotation, as its backend config states it (`Trips`): None where it states
    none, a config XLA's parser held as an opaque string or one of no count. Its counter's fields None where
    XLA states none (its annotator's count of a loop whose counter is no affine one: a counter from -1); a
    field missing within a stated one is 0, which Proto3's JSON leaves out (a loop of no step states `{}`)."""
    known = None
    with contextlib.suppress(ValueError):  # JSON's, or bytes no text decodes
        known = json.loads(config or "{}")
    if not isinstance(known, dict) or "known_trip_count" not in known:
        return None
    start, counter = known.get("known_init_step"), known.get("known_induction_variable")
    return Trips(int(known["known_trip_count"].get("n", 0)),
                 None if start is None else int(start.get("init", 0)),
                 None if start is None else int(start.get("step", 0)),
                 None if counter is None else int(counter.get("tuple_index", 0)))


class Schema(NamedTuple):
    """A protobuf schema read as a program runs (`schema`): its descriptor pool, and the class of each message
    it declares by its full name."""

    pool: DescriptorPool
    classes: Mapping[str, type[Message]]


def schema(files: Sequence[bytes]) -> Schema:
    """The schema `files` declare, each a serialized `FileDescriptorProto`, in order: one for every caller
    asking by the same files, the first's, made in a descriptor pool of its own with the class of every
    message they declare, nested ones among them, all held for the process's life. Protobuf's upb binding
    holds a message class in a weak cache alone, and a collection clears a class nothing else holds before it
    frees it (`PyUpb_MessageMeta_Clear` drops its descriptor, the cache keeps the class till its dealloc): a
    reader on another thread then takes the class from that cache cleared and faults on its first attribute
    (row 20783: a FLOP count's thread read a shape whose class the main thread's collection had cleared, in
    `PyUpb_Descriptor_GetDef`). Made under a lock, so callers asking at once share one schema, not one each
    with every other's classes let go."""
    key = tuple(files)
    # Taken with interrupts held (`dew._interrupts.interrupts_held`): from Python 3.14 one landing as the
    # lock is taken, before its block's exit is armed, would leave it taken, and every later count and
    # compile reading a module waiting for ever (row 20832).
    with interrupts_held(), _SCHEMAS_HELD:
        if (held := _SCHEMAS.get(key)) is None:
            held = _SCHEMAS[key] = _made(key)
    return held


def _made(files: tuple[bytes, ...]) -> Schema:
    """`schema`'s pool of `files` and the class of every message they declare: every message's descriptor
    read first, nested ones among them, then each class made by the message metaclass alone and held as it
    is made. `GetMessageClass` would also make the class of each field's message and let it go, a class
    nothing holds until its own turn, which a collection meanwhile could clear (row 20783's review)."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message

    held = descriptor_pool.DescriptorPool()
    pending = [each for file in files for each in held.AddSerializedFile(file).message_types_by_name.values()]
    declared = []
    while pending:
        declared.append(described := pending.pop())
        pending.extend(described.nested_types)
    # The implementation's own metaclass of generated messages (upb's `MessageMeta`), a generated class's.
    made = type(descriptor_pb2.FileDescriptorProto)
    classes: dict[str, type[Message]] = {}
    for described in declared:
        classes[described.full_name] = made(described.name, (message.Message,),
                                            {"DESCRIPTOR": described, "__module__": None})
    return Schema(held, classes)


_SCHEMAS: dict[tuple[bytes, ...], Schema] = {}
"""Each schema made (`schema`), by the files it declares."""
_SCHEMAS_HELD = threading.Lock()


@functools.cache
def _xla() -> Schema:
    """XLA's schema (`XLA_COMMIT`), its classes held (`schema`)."""
    from google.protobuf import descriptor_pb2

    described = importlib.resources.files(__package__).joinpath("xla_protos.binpb").read_bytes()
    files = descriptor_pb2.FileDescriptorSet.FromString(described).file
    return schema([each.SerializeToString() for each in files])


def pool() -> DescriptorPool:
    """XLA's schema (`XLA_COMMIT`) in a descriptor pool of its own."""
    return _xla().pool


def message_class(name: str) -> type[Message]:
    """The message class of XLA's message `name` (`xla.BufferAssignmentProto`), from `pool`."""
    return _xla().classes[name]


@functools.cache
def element_types() -> Mapping[int, str]:
    """XLA's element types (`xla.PrimitiveType`) by their numbers, each named as HLO names it (`f32`, `bf16`,
    `pred`): read once, where a reader of each instruction's shape read the enum's descriptors anew."""
    return {each.number: each.name.lower() for each in pool().FindEnumTypeByName("xla.PrimitiveType").values}


_LEXED_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
"""A frontend attribute's key XLA's HLO parser reads (hlo_lexer.cc: an identifier followed by `=`)."""

_ENCODED_KEY = "dew-key-"
"""The prefix of a key `module_from_text` writes for one XLA's parser cannot read, its UTF-8 bytes in hex."""

_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.S)
"""A quoted string, its escapes within it."""

_COMMENT = re.compile(r"/\*.*?\*/|//[^\n\r]*", re.S)
"""An HLO comment, which XLA's lexer skips between any two tokens: `/*...*/`, or `//` to its line's end."""

_SKIPPED_OR_ATTRIBUTES = re.compile(
    rf"{_STRING.pattern}|{_COMMENT.pattern}|(?<![\w.\-])frontend_attributes=", re.S)
"""A quoted string or a comment, skipped whole, or a frontend attribute map's name, lexed with its `=` (no
space between, as XLA's lexer reads an attribute's name)."""
_PAST_KEY = re.compile(r"[}\n]")


def module_from_text(text: str) -> NativeModule:
    """The HLO module `text` writes (an XLA dump file, a test's module), parsed by XLA's own HLO parser, which
    `instructions` reads as it reads a compiled one.

    XLA's printer writes a frontend attribute's key as it is, but its parser reads only a key `_LEXED_KEY`
    matches, so a module whose keys hold another character (`a/b`) reads back from no text XLA writes of it
    (JAX's own checkpoint names are keys it reads, `checkpoint_key`). Each such key
    is parsed as `_ENCODED_KEY` and its bytes in hex (`_readable_keys`), and the parsed module is given its
    own keys back through its proto (the text's own module, serialized whole as only a module a text holds
    is), so a reader finds the names its program stated."""
    # jaxlib's binding of XLA's parser (`jaxlib._hlo`), which no typed module states.
    native = importlib.import_module("jaxlib._hlo")
    readable, written = _readable_keys(text)
    module = native.hlo_module_from_text(readable)
    if not written:
        return module
    proto: Any = message_class("xla.HloModuleProto").FromString(module.as_serialized_hlo_module_proto())
    instructions = (instruction.frontend_attributes
                    for computation in proto.computations for instruction in computation.instructions)
    for attributes in itertools.chain((proto.frontend_attributes,), instructions):
        held = attributes.map
        # Only a key the scan wrote is restored. Every one is taken out before any is given back: a key
        # restored may itself begin with the prefix (one written so), and so be another's encoding held.
        encodings = [key for key in held if key in written]
        restored = {bytes.fromhex(key[len(_ENCODED_KEY):]).decode(): held[key] for key in encodings}
        for key in encodings:
            del held[key]
        for key, value in restored.items():
            held[key] = value
    return native.XlaComputation(proto.SerializeToString()).get_hlo_module()


def _readable_keys(text: str) -> tuple[str, set[str]]:
    """`text` with each key of its frontend attributes (`frontend_attributes={key="value",key={...}}`, the
    module's and its instructions') that XLA's parser cannot read written `_ENCODED_KEY` and its UTF-8 bytes
    in hex, as is a key already so prefixed; all else, a quoted string's and a comment's contents among it,
    as it is. And the keys so written. Whitespace and comments are passed between tokens as XLA's lexer
    passes them. A key the lexer reads ends at its `=`, as XLA's parser reads it, whatever follows; another
    at the first `=` a value follows, as XLA's printer writes it. Where an attribute is not one the parser
    would read, the rest is left as it is."""
    pieces: list[str] = []
    kept = 0
    written: set[str] = set()
    found = _SKIPPED_OR_ATTRIBUTES.search(text)
    while found is not None:
        at = found.end()
        if found.group() == "frontend_attributes=" and text.startswith("{", brace := _past_space(text, at)):
            at = brace + 1
            while (at := _past_space(text, at)) < len(text) and text[at] != "}":
                lexed = _LEXED_KEY.match(text, at)
                if lexed is not None and text.startswith("=", lexed.end()):
                    end = lexed.end()
                elif (end := _key_end(text, at)) is None:
                    break
                key = text[at:end]
                if not _LEXED_KEY.fullmatch(key) or key.startswith(_ENCODED_KEY):
                    encoding = _ENCODED_KEY + key.encode().hex()
                    pieces += [text[kept:at], encoding]
                    kept = end
                    written.add(encoding)
                value = _past_space(text, end + 1)
                if not text.startswith(('"', "{"), value):
                    break
                at = _past_space(text, _value_end(text, value))
                if not text.startswith(",", at):
                    break
                at += 1
        found = _SKIPPED_OR_ATTRIBUTES.search(text, at)
    return "".join([*pieces, text[kept:]]), written


def _key_end(text: str, at: int) -> int | None:
    """The `=` ending the key at `at` that XLA's lexer cannot read: the first a value follows (past whitespace
    and comments), within the key's line and its map; None where there is none."""
    equals = text.find("=", at)
    while equals >= 0 and _PAST_KEY.search(text, at, equals) is None:
        if text.startswith(('"', "{"), _past_space(text, equals + 1)):
            return equals
        equals = text.find("=", equals + 1)
    return None


def _past_space(text: str, at: int) -> int:
    """The index of the first character of `text` at or past `at` neither whitespace nor in a comment
    (`_COMMENT`), as XLA's lexer passes them between tokens."""
    while at < len(text):
        if text[at].isspace():
            at += 1
        elif (comment := _COMMENT.match(text, at)) is not None:
            at = comment.end()
        else:
            break
    return at


def _value_end(text: str, start: int) -> int:
    """The index past the frontend attribute value `text` holds at `start`: a quoted string (its escapes
    skipped) or a JSON dict (its strings skipped, its braces counted)."""
    if text.startswith('"', start):
        string = _STRING.match(text, start)
        return len(text) if string is None else string.end()
    depth, at = 0, start
    while at < len(text):
        if text[at] == '"':
            string = _STRING.match(text, at)
            at = len(text) if string is None else string.end()
            continue
        depth += {"{": 1, "}": -1}.get(text[at], 0)
        at += 1
        if depth == 0:
            break
    return at


class Computation(NamedTuple):
    """A computation of a module (`walk`), as XLA's schema states one (`xla.HloComputationProto`'s fields):
    its id, the one its callers' `called_computation_ids` name it by, its name, its root's id and its
    instructions, each an `xla.HloInstructionProto`, each after its operands and control predecessors."""

    id: int
    name: str
    root_id: int
    instructions: tuple[Any, ...]


@dataclasses.dataclass(frozen=True, eq=False)
class Module:
    """An HLO module read through XLA's bindings an instruction at a time (`walk`), never serialized whole,
    as its schema states one (`xla.HloModuleProto`'s fields): its name, its computations, each after those it
    calls, its entry computation's id and name, each scheduled computation's instructions by id in the order
    XLA's schedule runs them (`schedule`, by computation id: none for a module XLA did not schedule), which
    entry parameters its outputs alias (`input_output_alias`, an `xla.HloInputOutputAliasProto`); and the
    bindings' module it was read from (`native`), which also holds the module's own frontend attributes."""

    name: str
    computations: tuple[Computation, ...]
    entry_computation_id: int
    entry_computation_name: str
    schedule: Mapping[int, tuple[int, ...]]
    input_output_alias: Any
    native: NativeModule


def walk(module: NativeModule | Module | bytes) -> Module:
    """`module` read (`Module`): a compiled executable's (`compiled_modules`), `module_from_text`'s, or a
    serialization (`native_module`); one read already is itself. Each instruction is its own proto, so a
    module past the 2 GiB one protobuf holds (a large program's kernels' configs) reads as any other. An
    executable's module's schedule is one XLA verified: a sequence for each live computation no fusion calls
    (`make_nonfusion_computations`)."""
    if isinstance(module, Module):
        return module
    native: Any = native_module(module)
    computations = [held._replace(instructions=tuple(_after_their_own(
        list(held.instructions), lambda each: each.id,
        lambda each: (*each.operand_ids, *each.control_predecessor_ids))))
        for held in computations_held(native)]
    ids = {each.name: each.id for computation in computations for each in computation.instructions}
    entry = native.entry_computation()
    # A computation no instruction calls is dead, which XLA's schedule verifier leaves unscheduled: it holds
    # no sequence to read.
    called = {entry.unique_id, *(number for computation in computations for each in computation.instructions
                                 for number in each.called_computation_ids)}
    schedule = native.schedule()
    sequences = {} if schedule is None else {
        computation.unique_id: tuple(ids[each.name] for each in schedule.sequence(computation))
        for computation in native.make_nonfusion_computations() if computation.unique_id in called}
    calls = _after_their_own(computations, lambda each: each.id, lambda each: (
        number for instruction in each.instructions for number in instruction.called_computation_ids))
    return Module(native.name, tuple(calls), entry.unique_id, entry.name, sequences,
                  message_class("xla.HloInputOutputAliasProto").FromString(
                      native.input_output_alias_proto()),
                  native)


def computations_held(module: NativeModule | Module | bytes) -> tuple[Computation, ...]:
    """`module`'s computations, each with its instructions, in the order XLA's bindings hold them: what a
    reader that follows operands by their ids alone needs, without the sort `walk` pays for its post order
    (most of the time a server's start spent reading its steps)."""
    if isinstance(module, Module):
        return module.computations
    return tuple(computation_held(computation) for computation in native_module(module).computations())


def computation_held(computation: NativeComputation) -> Computation:
    """One computation of a module as XLA's bindings hold it (`computations_held`'s), its instructions each
    decoded through XLA's schema: what a reader keeping little of each reads it by, a computation at a
    time, and again where it looks past what it kept (`dew.telemetry.instrumentation._read`'s count)."""
    decoded = message_class("xla.HloInstructionProto").FromString
    protos: tuple[Any, ...] = tuple(decoded(instruction.as_serialized_proto())
                                    for instruction in computation.instructions())
    root = computation.root_instruction().name
    root_id = next(each.id for each in protos if each.name == root)
    return Computation(computation.unique_id, computation.name, root_id, protos)


_PLAIN = (
    "Abs", "Add", "AfterAll", "AllGather", "AllGatherDone", "AllGatherStart", "AllToAll", "And",
    "Bitcast", "BitcastConvert", "Broadcast", "Ceil", "Clamp", "CollectivePermute",
    "CollectivePermuteDone", "CollectivePermuteStart", "Compare", "Concatenate", "Constant", "Convert",
    "Copy", "CopyDone", "CopyStart", "Cos", "Divide", "Domain", "DynamicSlice", "DynamicUpdateSlice",
    "Erf", "Exp", "Floor", "Gather", "GetTupleElement", "Iota", "IsFinite", "Log", "Logistic",
    "Maximum", "Minimum", "Multiply", "Negate", "Not", "OptimizationBarrier", "Or", "Pad", "Parameter",
    "PartitionId", "Power", "RaggedAllToAll", "Recv", "RecvDone", "ReducePrecision", "ReplicaId",
    "Reshape", "Reverse", "Rng", "RngBitGenerator", "Rsqrt", "Select", "Send", "SendDone", "ShiftLeft",
    "ShiftRightArithmetic", "ShiftRightLogical", "Sign", "Sin", "Slice", "Sqrt", "Subtract", "Tan",
    "Tanh", "Transpose", "Tuple", "Xor")
"""The opcodes, as XLA's bindings name them, whose instructions call no computation and run no product: most
of a module's, which a count of its work reads no further (`working`)."""


@functools.cache
def _plain() -> frozenset[Hashable]:
    """`_PLAIN` as the opcodes an instruction of XLA's bindings states."""
    opcodes = importlib.import_module("jaxlib._hlo").HloOpcode
    return frozenset(found for name in _PLAIN if (found := getattr(opcodes, f"k{name}", None)) is not None)


class Working(NamedTuple):
    """An instruction `working` decodes, as XLA's schema states it (`xla.HloInstructionProto`), with its
    operands by name and shape (`xla.ShapeProto`, None when already present in `seen`)."""

    proto: Any
    operands: tuple[tuple[str, Any], ...]


def working(computation: NativeComputation, *, counted_opcodes: AbstractSet[str] | None = None,
            seen: Container[str] | None = None) -> Iterator[Working]:
    """Each instruction of `computation` that may call a computation or run a product, decoded through XLA's
    schema (`Working`). The rest, by their opcode alone (`_PLAIN`), are not decoded: a step's module is most
    of them. When `counted_opcodes` is supplied, instructions neither in `counted_opcodes` nor calling a
    subcomputation are skipped before decoding any operand shapes; operands already in `seen` omit shape
    decoding."""
    decoded = message_class("xla.HloInstructionProto").FromString
    shaped, plain = message_class("xla.ShapeProto").FromString, _plain()
    native: Any = computation
    for instruction in native.instructions():
        if instruction.opcode in plain:
            continue
        proto: Any = decoded(instruction.as_serialized_proto())
        if (counted_opcodes is not None and proto.opcode not in counted_opcodes
                and not proto.called_computation_ids):
            continue
        yield Working(proto, tuple(
            (operand.name, None if seen is not None and operand.name in seen
             else shaped(operand.shape.to_serialized_proto()))
            for operand in instruction.operands()))


def custom_calls(module: NativeModule, classify: Callable[[str], str | None]
                 ) -> Iterator[tuple[str, str, str, bytes]]:
    """Classified calls in all computations, with target, first operand type and backend config.

    Only the requested targets need operands. Read their individual shape protos using XLA's
    schema, which includes subbyte types missing from the Python PrimitiveType binding.
    """
    from .instrumentation import element_type

    native: Any = module
    custom = importlib.import_module("jaxlib._hlo").HloOpcode.kCustomCall
    decode = message_class("xla.HloInstructionProto").FromString
    shape = message_class("xla.ShapeProto").FromString
    for computation in native.computations():
        for instruction in computation.instructions():
            if instruction.opcode != custom:
                continue
            proto: Any = decode(instruction.as_serialized_proto())
            target = proto.custom_call_target
            if (family := classify(target)) is None:
                continue
            operands = instruction.operands()
            dtype = element_type(shape(operands[0].shape.to_serialized_proto())) if operands else ""
            yield family, target, dtype, proto.backend_config


def native_module(module: NativeModule | Module | bytes) -> NativeModule:
    """`module` as XLA's bindings hold it: a read one's (`Module.native`), and a serialization (an
    `xla.HloModuleProto`'s bytes, as a record keeps it) read as XLA reads it
    (`XlaComputation.get_hlo_module`)."""
    if isinstance(module, Module):
        return module.native
    if isinstance(module, bytes):
        return importlib.import_module("jaxlib._hlo").XlaComputation(module).get_hlo_module()
    return module


def _after_their_own[T](unordered: list[T], key: Callable[[T], Hashable],
                        needs: Callable[[T], Iterable[Hashable]]) -> list[T]:
    """`unordered` each after those among them it `needs` (by `key`), in their own order otherwise: XLA's
    post order (`MakeInstructionPostOrder`, `MakeComputationPostOrder`) where they were held so, as a module
    read whole holds them; a module its compile still holds keeps each instruction where a pass added it."""
    by_key = {key(each): each for each in unordered}
    placed: set[Hashable] = set()
    ordered: list[T] = []
    for first in unordered:
        stack = [(first, False)]
        while stack:
            each, ready = stack.pop()
            if key(each) in placed:
                continue
            if ready:
                placed.add(key(each))
                ordered.append(each)
                continue
            stack.append((each, True))
            stack.extend((by_key[need], False) for need in reversed(tuple(needs(each)))
                         if need in by_key and need not in placed)
    return ordered


class Collective(NamedTuple):
    """A collective instruction of a module (`collectives`): its opcode as XLA prints it
    (`dew.telemetry.trace.COLLECTIVES`, or an async half of one), and its device groups as XLA's own reader
    states them: each group the positions in the module's device assignment that take part together, however
    its schema writes them (listed, an iota, over a mesh's axes: `HloInstruction.replica_groups`), a
    collective-permute's pairs a group each (`source_target_pairs`), none where every device takes part."""

    op: str
    groups: tuple[tuple[int, ...], ...]


@functools.cache
def _collective_opcodes() -> Mapping[Hashable, str]:
    """The opcodes XLA's bindings state (`HloOpcode`) of each collective `trace.COLLECTIVES` names and of its
    async halves, each to its name as XLA prints it (`kAllReduceStart`, `all-reduce-start`)."""
    from dew.telemetry.trace import COLLECTIVES

    opcodes = importlib.import_module("jaxlib._hlo").HloOpcode
    printed = (f"{op}{half}" for op in COLLECTIVES for half in ("", "-start", "-done"))
    return {found: name for name in printed
            if (found := getattr(opcodes, "k" + name.title().replace("-", ""), None)) is not None}


def collectives(module: NativeModule | Module | bytes) -> dict[tuple[str, str], Collective]:
    """Each collective instruction of `module` (`native_module`'s), those a generic async op's computation
    wraps among them, by its computation's name and its own (`Collective`): read by its opcode and groups
    alone, no instruction decoded, what an admission of a program's communicators reads of a module and a
    description of its collectives adds to their decoded instructions."""
    native: Any = native_module(module)
    named = _collective_opcodes()
    return {(computation.name, instruction.name): Collective(named[instruction.opcode], tuple(map(
        tuple, instruction.source_target_pairs() or instruction.replica_groups() or ())))
        for computation in native.computations() for instruction in computation.instructions()
        if instruction.opcode in named}


def scheduled(module: NativeModule | Module | bytes) -> dict[str, tuple[str, ...]]:
    """Each computation of `module` (`walk`'s), by name, its instructions' names in the order XLA's schedule
    runs them: a compiled executable's module, which XLA scheduled; none for a module it did not (a
    lowering's)."""
    walked = walk(module)
    names = {each.id: each.name for computation in walked.computations for each in computation.instructions}
    computations = {computation.id: computation.name for computation in walked.computations}
    return {computations[number]: tuple(names[each] for each in order)
            for number, order in walked.schedule.items()}


def compiled_modules(compiled: jax.stages.Compiled) -> tuple[NativeModule, ...]:
    """The optimized HLO modules of `compiled`'s executable, none where its compile holds no executable (a
    compile-only one's) or Rime compiled it (`rime_compiled`): every reader's, of a program of any size
    (`walk`). Each read takes them from XLA's client, which hands a module copy of its own to each (a PJRT
    plugin's executable deserializes it), so none is kept beside an executable that lives on; within
    `modules_held`, a program's are read once."""
    def read_modules() -> tuple[NativeModule, ...]:
        executable = compiled.runtime_executable()
        return () if executable is None or rime_compiled(compiled) else tuple(executable.hlo_modules())

    held = _HELD_MODULES.get()
    return read_modules() if held is None else held.cached(held.modules, compiled, read_modules)


def walked_module(compiled: jax.stages.Compiled) -> Module | None:
    """`compiled`'s first optimized HLO module decoded via `walk`, or None where it holds none
    (`compiled_modules`). Within `modules_held`, shares any in-flight decode across concurrent readers and
    retains at most one decoded `Module` at a time (evicted on next candidate or scope exit) so adjacent
    readers of one step (`live_buffers.assignment_of`, `instrumentation.gathered_weights`) decode once
    without holding one proto graph per kept candidate."""
    modules = compiled_modules(compiled)
    if not modules:
        return None
    native = modules[0]
    held = _HELD_MODULES.get()
    return walk(native) if held is None else held.walked(compiled, native)


class MemoryStats(Protocol):
    """XLA's memory analysis of a compiled program (JAX's `Compiled.memory_analysis`, jaxlib's
    `CompiledMemoryStats`), as its readers read it."""

    argument_size_in_bytes: int
    output_size_in_bytes: int
    alias_size_in_bytes: int
    temp_size_in_bytes: int
    generated_code_size_in_bytes: int
    peak_memory_in_bytes: int
    stopped_at_memory_limit: bool
    serialized_buffer_assignment_proto: bytes


def memory_analysis(compiled: jax.stages.Compiled) -> MemoryStats | None:
    """`compiled`'s memory as XLA analyses it (JAX's `Compiled.memory_analysis`), None where its backend
    states none: within `modules_held`, read once a program, however many of its readers ask (its sizes,
    its outputs' placement, its buffers' walk), as each read serializes its buffer assignment anew."""
    held = _HELD_MODULES.get()
    return (compiled.memory_analysis() if held is None
            else held.cached(held.memory, compiled, compiled.memory_analysis))


def buffer_assignment(compiled: jax.stages.Compiled) -> bytes | None:
    """`compiled`'s buffer assignment as its memory analysis states it (`memory_analysis`; JAX's
    `Compiled.buffer_assignment`), a serialized `xla.BufferAssignmentProto`; None where it states none."""
    analysis = memory_analysis(compiled)
    return None if analysis is None else analysis.serialized_buffer_assignment_proto or None


class _FieldCache[T]:
    """Per-executable cache with single-flight coalescing under its owning `_HeldReads` lock."""

    __slots__ = ("entries", "inflight")

    def __init__(self) -> None:
        self.entries: weakref.WeakKeyDictionary[jax.stages.Compiled, T] = weakref.WeakKeyDictionary()
        self.inflight: weakref.WeakKeyDictionary[jax.stages.Compiled, Produced[T]] = (
            weakref.WeakKeyDictionary())

    def detach(self) -> tuple[weakref.WeakKeyDictionary[jax.stages.Compiled, T],
                              weakref.WeakKeyDictionary[jax.stages.Compiled, Produced[T]]]:
        prior = (self.entries, self.inflight)
        self.entries = weakref.WeakKeyDictionary()
        self.inflight = weakref.WeakKeyDictionary()
        return prior


class _HeldReads:
    """Thread-safe per-plan read cache for `modules_held`, coalescing concurrent per-executable reads
    through `Produced`, holding at most one decoded `Module` at a time, and blocking late publication."""

    __slots__ = ("closed", "entry_arguments", "last_walk", "lock", "memory", "modules", "walk_inflight")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.closed = False
        self.modules: _FieldCache[tuple[NativeModule, ...]] = _FieldCache()
        self.memory: _FieldCache[MemoryStats | None] = _FieldCache()
        self.entry_arguments: _FieldCache[tuple[int | None, ...] | None] = _FieldCache()
        self.last_walk: tuple[weakref.ref[jax.stages.Compiled], Module] | None = None
        self.walk_inflight: weakref.WeakKeyDictionary[jax.stages.Compiled, Produced[Module]] = (
            weakref.WeakKeyDictionary())

    def _single_flight[T](
        self,
        inflight: weakref.WeakKeyDictionary[jax.stages.Compiled, Produced[T]],
        compiled: jax.stages.Compiled,
        lookup: Callable[[], tuple[tuple[T] | None, jax.stages.Compiled | None]],
        compute: Callable[[], T],
        store: Callable[[T], tuple[weakref.ref[jax.stages.Compiled], Module] | None],
    ) -> T:
        """Read `compiled` once per open scope under `interrupts_held_but`, coalescing concurrent misses
        through `Produced` and settling every published handle on success, failure, or SIGINT."""
        future: Produced[T] | None = None
        hit: tuple[T] | None = None
        prior_owner: jax.stages.Compiled | None = None
        with interrupts_held_but() as let:
            owner = False
            with self.lock:
                if not self.closed:
                    hit, prior_owner = lookup()
                    if hit is None:
                        future = inflight.get(compiled)
                        if future is None:
                            future = Produced[T].started()
                            inflight[compiled] = future
                            owner = True
            del prior_owner
            if owner:
                assert future is not None
                prior_walk: tuple[weakref.ref[jax.stages.Compiled], Module] | None = None
                try:
                    computed = let(compute)
                except BaseException as err:
                    with self.lock:
                        if not self.closed and inflight.get(compiled) is future:
                            del inflight[compiled]
                    future.set_exception(err)
                    raise
                with self.lock:
                    if not self.closed:
                        prior_walk = store(computed)
                        if inflight.get(compiled) is future:
                            del inflight[compiled]
                del prior_walk
                future.set_result(computed)
                return computed
        if hit is not None:
            return hit[0]
        if future is None:
            return compute()
        return future.result()

    def cached[T](self, cache: _FieldCache[T], compiled: jax.stages.Compiled, compute: Callable[[], T]) -> T:
        """Read `compiled` once per open scope, coalescing concurrent misses and refusing late writes."""
        def lookup() -> tuple[tuple[T] | None, jax.stages.Compiled | None]:
            return ((cache.entries[compiled],), None) if compiled in cache.entries else (None, None)

        def store(computed: T) -> tuple[weakref.ref[jax.stages.Compiled], Module] | None:
            cache.entries[compiled] = computed
            return None

        return self._single_flight(cache.inflight, compiled, lookup, compute, store)

    def walked(self, compiled: jax.stages.Compiled, native: NativeModule) -> Module:
        """Decode `native` once across concurrent readers of `compiled`, keeping only the newest walk."""
        def lookup() -> tuple[tuple[Module] | None, jax.stages.Compiled | None]:
            if self.last_walk is None:
                return None, None
            held_owner = self.last_walk[0]()
            return ((self.last_walk[1],), held_owner) if held_owner is compiled else (None, held_owner)

        def store(decoded: Module) -> tuple[weakref.ref[jax.stages.Compiled], Module] | None:
            prior = self.last_walk
            self.last_walk = (weakref.ref(compiled), decoded)
            return prior

        return self._single_flight(self.walk_inflight, compiled, lookup, lambda: walk(native), store)

    def clear(self) -> None:
        """Close the scope and detach cached entries and decoded modules, dropping refs outside the lock."""
        with interrupts_held(), self.lock:
            self.closed = True
            prior_walk = self.last_walk
            self.last_walk = None
            prior_walks = self.walk_inflight
            self.walk_inflight = weakref.WeakKeyDictionary()
            prior_caches = (self.modules.detach(), self.memory.detach(), self.entry_arguments.detach())
        del prior_walk, prior_walks, prior_caches


_HELD_MODULES: contextvars.ContextVar[_HeldReads | None] = _cache.untraced(
    contextvars.ContextVar("dew_held_modules", default=None))


@contextlib.contextmanager
def modules_held() -> Iterator[None]:
    """Within the block, each compiled program's modules, memory analysis, and entry-argument map are read
    once (`compiled_modules`, `memory_analysis`, `entry_arguments`), and the most recently walked module is
    reused across adjacent readers (`walked_module`), all cleared synchronously past the outermost block.
    Held by the program's weak key under a lock so probes drop with their reads and async FLOP readers never
    race or repopulate a closed scope."""
    if _HELD_MODULES.get() is not None:
        yield
        return
    held = _HeldReads()
    with scoped(_HELD_MODULES, held):
        try:
            yield
        finally:
            held.clear()


def rime_compiled(compiled: jax.stages.Compiled) -> bool:
    """Whether Rime's PJRT plugin compiled `compiled` (`RIME_PLATFORMS`): to a plan of its own, of which no
    HLO module is. Read off the devices its first sharding places it on, one program's platform, attached or
    compile-only (`compile_only_gpus`): a program compiled ahead for Rime's GPUs on a host that has none is
    Rime's too."""
    shardings = jax.tree.leaves((compiled.input_shardings, compiled.output_shardings))
    return bool(shardings) and next(iter(shardings[0].device_set)).platform in RIME_PLATFORMS


def entry_arguments(compiled: jax.stages.Compiled) -> tuple[int | None, ...] | None:
    """For each entry parameter of `compiled`'s module, by its number, the flat index among the call's
    arguments of the one it holds, None for one holding none (an effect's token, a constant JAX hoisted, a
    mutable array's state): JAX's `Compiled.entry_arguments`, which counts the module's entry parameters in
    the module itself. Cached per executable within `modules_held`. None where the executable states no such
    map: its entry takes its arguments as one tuple (a TPU's call of many), which the map does not count, or
    Rime compiled it (`rime_compiled`), to a plan of which no module is."""
    def read_arguments() -> tuple[int | None, ...] | None:
        if rime_compiled(compiled):
            return None
        try:
            return compiled.entry_arguments()
        except ValueError as unmapped:
            # Its entry parameters are not its tokens, kept arguments and mutables.
            _log.debug("a program's entry parameters map to none of its arguments: %s", str(unmapped))
            return None

    held = _HELD_MODULES.get()
    return read_arguments() if held is None else held.cached(held.entry_arguments, compiled, read_arguments)


def instructions(module: NativeModule | Module | bytes) -> Iterator[Instruction]:
    """Each instruction of `module` (`walk`'s), computation by computation, each after those it calls."""
    walked = walk(module)
    names = {computation.id: computation.name for computation in walked.computations}
    for computation in walked.computations:
        operands = {instruction.id: instruction.name for instruction in computation.instructions}
        entry = computation.id == walked.entry_computation_id
        for instruction in computation.instructions:
            yield Instruction(
                computation.name, instruction.name, instruction.opcode,
                instruction.custom_call_target if instruction.opcode == "custom-call" else None,
                tuple(operands[operand] for operand in instruction.operand_ids),
                tuple(names[called] for called in instruction.called_computation_ids),
                instruction.id == computation.root_id, entry, instruction)
