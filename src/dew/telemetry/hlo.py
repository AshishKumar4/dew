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
"""A compiled HLO module read through XLA's own schema: its instructions (`instructions`), and its serialized
records (a module, a buffer assignment) as XLA's messages (`message_class`).

The schema is XLA's hlo.proto and what it imports, at the XLA commit `XLA_COMMIT` names, held as one
serialized FileDescriptorSet beside this module (`xla_protos.binpb`, written by tools/xla_protos.py) in a
descriptor pool of its own (`pool`): another library's copy of these files (xla/xla_data.proto) in protobuf's
default pool does not meet it. A module is decoded once per read; protobuf is imported on first use.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.resources
import itertools
import json
import logging
import re
import weakref
from collections.abc import Callable, Iterator, Set as AbstractSet
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

import jax

if TYPE_CHECKING:
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message import Message

_log = logging.getLogger(__name__)

XLA_COMMIT = "97b8433b3ed82b78b742f751d2c7f510e5d78d25"
"""The openxla/xla commit whose xla/xla_data.proto, xla/service/metrics.proto and xla/service/hlo.proto
`xla_protos.binpb` describes (tools/xla_protos.py): the one the pinned jaxlib was built from, which a pin's
change regenerates it at."""


class HloModule(Protocol):
    """An HLO module as XLA's bindings hold one (a compiled executable's `hlo_modules()`, a lowering's
    `compiler_ir("hlo")`, `module_from_text`'s)."""

    def as_serialized_hlo_module_proto(self) -> bytes: ...


class NativeModule(HloModule, Protocol):
    """An HLO module XLA's bindings hold natively (a compiled executable's `hlo_modules()`,
    `module_from_text`'s), which names itself; a lowering's `XlaComputation` names itself by a method."""

    @property
    def name(self) -> str: ...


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


@functools.cache
def pool() -> DescriptorPool:
    """XLA's schema (`XLA_COMMIT`) in a descriptor pool of its own."""
    from google.protobuf import descriptor_pb2, descriptor_pool

    held = descriptor_pool.DescriptorPool()
    described = importlib.resources.files(__package__).joinpath("xla_protos.binpb").read_bytes()
    for file in descriptor_pb2.FileDescriptorSet.FromString(described).file:
        held.Add(file)
    return held


@functools.cache
def message_class(name: str) -> type[Message]:
    """The message class of XLA's message `name` (`xla.BufferAssignmentProto`), from `pool`."""
    from google.protobuf import message_factory

    return message_factory.GetMessageClass(pool().FindMessageTypeByName(name))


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
    own keys back through its proto, so a reader finds the names its program stated."""
    # jaxlib's binding of XLA's parser (`jaxlib._hlo`), which no typed module states.
    native = importlib.import_module("jaxlib._hlo")
    readable, written = _readable_keys(text)
    module = native.hlo_module_from_text(readable)
    if not written:
        return module
    proto: Any = module_proto(module)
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


def collective_groups(module: NativeModule | bytes, collectives: AbstractSet[tuple[str, str]]
                      ) -> dict[tuple[str, str], tuple[tuple[int, ...], ...]]:
    """The device groups of `collectives` (each by its computation's name and its own) in `module`, as XLA's
    own reader states them: each group the positions in the module's device assignment that take part
    together, however its schema writes them (listed, an iota, over a mesh's axes:
    `HloInstruction.replica_groups`), a collective-permute's pairs a group each (`source_target_pairs`), none
    where every device takes part. A serialization (an `xla.HloModuleProto`'s bytes) is read as XLA reads
    it (`XlaComputation.get_hlo_module`)."""
    if not collectives:
        return {}
    native: Any = (importlib.import_module("jaxlib._hlo").XlaComputation(module).get_hlo_module()
                   if isinstance(module, bytes) else module)
    within = {computation for computation, _ in collectives}
    found = {}
    for computation in native.computations():
        if computation.name not in within:
            continue
        for instruction in computation.instructions():
            if (key := (computation.name, instruction.name)) in collectives:
                read = instruction.source_target_pairs() or instruction.replica_groups() or ()
                found[key] = tuple(map(tuple, read))
    return found


def scheduled(module: HloModule | bytes) -> dict[str, tuple[str, ...]]:
    """Each computation of `module`, by name, its instructions' names in the order XLA's schedule runs them
    (`xla.HloModuleProto.schedule`): a compiled executable's module, which XLA scheduled; none for a module it
    did not (a lowering's), whose schedule holds no sequence."""
    proto: Any = module_proto(module)
    named = {computation.id: (computation.name, {instruction.id: instruction.name
                                                 for instruction in computation.instructions})
             for computation in proto.computations}
    return {named[number][0]: tuple(named[number][1][each] for each in sequence.instruction_ids)
            for number, sequence in proto.schedule.sequences.items() if number in named}


_BEYOND_SERIALIZATION = "supported protobuff size of 2 GiB"
"""What XLA's PJRT C API says, as a `RESOURCE_EXHAUSTED` error, of an executable's optimized program beyond
the 2 GiB protobuf serializes (`PJRT_Executable_OptimizedProgram`, spelt as XLA spells it)."""


def compiled_modules(compiled: jax.stages.Compiled) -> list[NativeModule] | None:
    """The optimized HLO modules of `compiled`'s executable, none where its compile holds no executable;
    None where its program is beyond the 2 GiB protobuf serializes, which a PJRT plugin's client (a GPU's,
    a TPU's) copies each module through: a large model's step, which no reader of its module reads."""
    executable = compiled.runtime_executable()
    return [] if executable is None else _serialized(compiled, executable.hlo_modules)


def entry_arguments(compiled: jax.stages.Compiled) -> tuple[int | None, ...] | None:
    """For each entry parameter of `compiled`'s module, by its number, the flat index among the call's
    arguments of the one it holds, None for one holding none (an effect's token, a constant JAX hoisted, a
    mutable array's state): JAX's `Compiled.entry_arguments`, which reads its module. None where the
    executable states no such map, its module goes unread (`compiled_modules`), or its entry takes its
    arguments as one tuple (a TPU's call of many), which the map does not count."""
    try:
        return _serialized(compiled, compiled.entry_arguments)
    except ValueError as unmapped:  # Its entry parameters are not its tokens, kept arguments and mutables.
        _log.debug("a program's entry parameters map to none of its arguments: %s", unmapped)
        return None


def _serialized[T](compiled: jax.stages.Compiled, read: Callable[[], T]) -> T | None:
    """`read()`, a read of `compiled`'s module; None where its program is beyond what XLA serializes, each
    tried once (`_UNSERIALIZED`)."""
    if compiled in _UNSERIALIZED:
        return None
    try:
        return read()
    except jax.errors.JaxRuntimeError as error:
        if error.error_code_string != "RESOURCE_EXHAUSTED" or _BEYOND_SERIALIZATION not in str(error):
            raise
        _unread_module()
        _UNSERIALIZED.add(compiled)
        return None


_UNSERIALIZED: weakref.WeakSet[jax.stages.Compiled] = weakref.WeakSet()
"""The programs whose module is beyond what XLA serializes, each tried once (`compiled_modules`): a try
serializes it whole before it is refused."""


@functools.cache
def _unread_module() -> None:
    """Says, once a process, that a compiled program's module is beyond what XLA serializes to read."""
    _log.warning("a compiled program is beyond the 2 GiB XLA serializes its module in: its live buffers, "
                 "collectives and kernels' reads go unread from its module")


def module_proto(module: HloModule | bytes) -> Message:
    """`module` as XLA's `xla.HloModuleProto`, decoded once: an HLO module (a compiled executable's
    `hlo_modules()`, a lowering's `compiler_ir("hlo")`, `module_from_text`'s) or its serialization."""
    serialized = module if isinstance(module, bytes) else module.as_serialized_hlo_module_proto()
    return message_class("xla.HloModuleProto").FromString(serialized)


def instructions(module: HloModule | bytes) -> Iterator[Instruction]:
    """Each instruction of `module` (`module_proto`'s), computation by computation in the module's order."""
    proto: Any = module_proto(module)
    names = {computation.id: computation.name for computation in proto.computations}
    for computation in proto.computations:
        operands = {instruction.id: instruction.name for instruction in computation.instructions}
        entry = computation.id == proto.entry_computation_id
        for instruction in computation.instructions:
            yield Instruction(
                computation.name, instruction.name, instruction.opcode,
                instruction.custom_call_target if instruction.opcode == "custom-call" else None,
                tuple(operands[operand] for operand in instruction.operand_ids),
                tuple(names[called] for called in instruction.called_computation_ids),
                instruction.id == computation.root_id, entry, instruction)
