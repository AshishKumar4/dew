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

import functools
import importlib
import importlib.resources
from collections.abc import Iterator, Set as AbstractSet
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

if TYPE_CHECKING:
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.message import Message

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


def module_from_text(text: str) -> NativeModule:
    """The HLO module `text` writes (an XLA dump file, a test's module), parsed by XLA's own HLO parser, which
    `instructions` reads as it reads a compiled one."""
    # jaxlib's binding of XLA's parser (`jaxlib._hlo`), which no typed module states.
    return importlib.import_module("jaxlib._hlo").hlo_module_from_text(text)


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
