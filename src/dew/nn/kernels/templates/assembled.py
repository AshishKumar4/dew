"""What a compiled program's kernels assembled to, read from the executable's thunks: each Mosaic GPU
and Pallas-Triton kernel's binary (`binaries`), its registers, stack frame, spills, shared memory and
ptxas's notes (`Binary`), and the thunks and custom kernels a run launches. A kernel's name carries the
launch that traced it (`LAUNCH_SUFFIX`, `launch_names.named`), so a binary names its launch and config.
Certification and the compile gate read them (`report.certified`, tests/kernel_compile.py)."""

import dataclasses
import math
from collections.abc import Callable, Collection, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

import jax
import rime as _rime
from google.protobuf import empty_pb2
from google.protobuf.message import DecodeError
from google.protobuf.unknown_fields import UnknownFieldSet
from jax.extend import mosaic_gpu as mosaic_gpu_records

from dew.nn.kernels.templates.kernel_names import LAUNCH_SUFFIX, MOSAIC_TARGET, kernel_of, launch_name
from dew.nn.kernels.templates.sass import (
    moves_of,
    reconfigured,
    roles_moved,
    sass_findings_of,
    sass_listing,
    spilled_roles,
    uses_tmem,
)

if TYPE_CHECKING:
    from dew.nn.kernels.templates.refusals import Launch

MOSAIC_BINARY = 8
"""The direct gpu_binary field of jaxlib/mosaic/gpu/mosaic_gpu.proto's MosaicGpuKernelProto."""
SERIALIZED = frozenset({*(f"C751{digit}" for digit in range(6)), "C7519", "C7520"})
"""The codes of ptxas's notes (`AssemblerNote`) of a kernel's warpgroup MMAs serialized, each product waited
for before the next issues (C7520 a warpgroup arrive ptxas inserted in a divergent path, as a branch on a
verdict held lane by lane puts one, row 10151): a kernel so noted is refused as a spilling one
(`Binary.refused`) and fails the compile gate (tests/kernel_compile.py)."""
IGNORED_RAISE = "C7507"
"""ptxas's note of a kernel's setmaxnreg ignored, its warp roles' paths rejoining after the split and its
threads left at the entry's registers (row 4071): the compile gate fails a derived kernel for it, a fault of
the template's structure; a run does not refuse it, as a role short of registers spills, which
`Binary.refused` reads."""
CUSTOM_KERNEL_THUNK = 36
"""The `ThunkProto` field of a custom kernel's thunk, a Pallas-Triton launch's (`CustomKernelThunkProto`): its
kernel (3, `CustomKernelProto`), whose loader spec (2) holds its cubin (2, `CudaCubinProto`; 1) and which
states the dynamic shared memory its launch asks for: in its spec (7, `GpuKernelSpecProto`; its
`scratch_bytes`, 4) where it states one, as JAX 0.12.2.post17's XLA does, else beside it (6,
`shared_memory_bytes`, deprecated)."""
ELF = b"\x7fELF"
"""A cubin's first bytes."""


@dataclasses.dataclass(frozen=True)
class AssemblerNote:
    """A note ptxas made of a loss of performance in a kernel's assembly, as it states it: its code (`C7512`,
    a warpgroup MMA serialized for want of registers) and its message."""
    code: str
    message: str


def spilled_bytes(frame: int, spilled: int | None) -> int:
    """A kernel's spilled bytes: ptxas's measure (`spilled`), else its `frame`, which bounds it (row 9649)."""
    return frame if spilled is None else spilled


def refuses(spilled: int, codes: Collection[str]) -> bool:
    """Whether a kernel spilling `spilled` bytes (`Binary.spills`), noting `codes` (its record's
    `assembler_notes`), is refused for its config: it spills, or its warpgroup MMAs were serialized
    (`SERIALIZED`). Certification's verdict (`Binary.refused`) and the compile gate's alike."""
    return bool(spilled) or bool(SERIALIZED & set(codes))

@dataclasses.dataclass(frozen=True)
class BlockNeed:
    """What a kernel's launch asked of a block past its GPU's, where XLA refused the launch compiled alone for
    it (`compiling.resources_asked`): the resource as XLA names it ('SHARED_MEMORY_BYTES',
    'TENSOR_MEMORY_COLUMNS') and its figure."""

    resource: str
    asked: int

    UNITS: ClassVar[Mapping[str, str]] = MappingProxyType({
        "SHARED_MEMORY_BYTES": "shared bytes", "TENSOR_MEMORY_COLUMNS": "tensor memory columns"})

    def __str__(self) -> str:
        return f"{self.asked} {self.UNITS.get(self.resource, self.resource)}"


@dataclasses.dataclass(frozen=True)
class Binary:
    """A Mosaic GPU or Pallas-Triton kernel's binary as its executable carries it (`binaries`): its name less
    the launch it carries (`LAUNCH_SUFFIX`) and that launch's digest (`named`), its registers and its stack
    frame's bytes (spills and locals) a thread (`.nv.info` `EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`), the
    dynamic shared memory its launch asks for (a Mosaic kernel proto's `smem_bytes`, a custom kernel's
    `shared_memory_bytes`), None where its proto states none, and, read `decoded`, the SASS rules its machine
    code breaks (`sass_findings_of`), None where no disassembler read it."""
    kernel: str
    launch: str | None
    registers: int
    frame: int
    kind: str
    shared: int | None = None
    sass: tuple[str, ...] | None = ()
    caller: str | None = None
    """The launch that called it, as a program's calls state it (`report._shared`: each Mosaic GPU call of its
    name names its launch, `KernelCall.caller`); None as its executable carries it."""
    notes: tuple["AssemblerNote", ...] = ()
    """What ptxas noted of a loss of performance as it assembled it, in its order (its record's
    `assembler_notes`, a Mosaic GPU kernel's); none where its call states none (a Pallas-Triton kernel's)."""
    spilled_in: tuple[str, ...] | None = ()
    """The roles whose code its spill stands in (`spilled_roles`: `PRODUCER`, `CONSUMERS`), read `decoded` or
    for its `spills` (`binaries`, certification's); empty where it spills none; None where not read, no
    disassembler listed it (`disassembler`), or it moves to a count its schedule states no role of."""
    threads: int | None = None
    """Its threads a block, as its `.nv.info` states them (`EIATTR_MAX_THREADS`, its PTX's `.maxntid`);
    None where it states none."""
    decreased: int | None = None
    raised: int | None = None
    """The registers its lowered warpgroup (its producer's) moves to and its raised roles raise to at most, as
    its machine code reconfigures them (`reconfigured`), each move named by the role its schedule moves to its
    count (`sass.roles_moved`), or, with none, by its way (USETMAXREG's deallocation and allocation, its PTX's
    `setmaxnreg.dec` and `.inc`); None where it moves none of them, or no disassembler read it."""
    moved: tuple[int, ...] | None = None
    """Every count its machine code moves a warp's registers to, either way (`moves_of`), in its order: a
    lowered warpgroup raised past the entry share among them; None where no disassembler read it."""
    uses_tmem: bool | None = None
    """Whether its decoded SASS issues Blackwell tensor-memory ops (`sass.uses_tmem`); None undecoded."""
    index: str | None = None
    """XLA uniquification suffix (`__1`) where a second cubin shares `(kernel, launch)`; None otherwise."""
    spilled: int | None = None
    """The bytes ptxas spilled for it (its record's `spilled_bytes`); None where its record states none."""
    blocked: BlockNeed | None = None
    """What its launch asked of a block past its GPU's, where XLA refused the launch compiled alone for it
    (`report.certified`: a Pallas-Triton kernel's, Triton's own figure, which XLA's refusal names); None where
    it compiled. A verdict stored before it named the resource reads as its shared bytes (`stored`)."""
    modelled: int | None = None
    """Registers a consumer thread holds per the model of the launch that traced it
    (`report.RegisterModel.registers`), read at certification so a refusal read back from a stored verdict
    states it as the certification's own (`refusals.Miss.modelled`); None where the launch stated none or no
    certification read it."""

    spills = property(lambda self: spilled_bytes(self.frame, self.spilled))
    """The bytes it spills a thread (`spilled_bytes`)."""

    @property
    def traced(self) -> str:
        """The kernel name in the program, before XLA assigns distinct Triton entry points."""
        return launch_name(self.kernel, self.launch)

    @property
    def entry(self) -> str:
        """A binary's key within its compiler's inventory."""
        return launch_name(self.kernel, self.launch, self.index if self.kind == "triton" else None)

    @property
    def launched(self) -> str | None:
        """The digest of the launch that traced it: its caller's, else its name's, which is its launch's where
        the launch states no kernel's part (`named`)."""
        return self.caller or self.launch

    @property
    def refused(self) -> bool:
        """Whether its config is refused for it: its block past the GPU's (`blocked`), or `refuses`."""
        return self.blocked is not None or refuses(self.spills, [note.code for note in self.notes])

    def with_model(self, traced: "Callable[[str], Launch | None]") -> "Binary":
        """This binary with the registers its launch's model stated for its kernel (`modelled`), where
        `traced` (`refusals.traced`) knows the launch, else as its record kept them: certification keeps them
        in the verdict it stores, so a refusal read from a warm store states what a cold one's does."""
        stated = None if (owner := self.launched) is None else traced(owner)
        model = None if stated is None else stated.kernels.get(self.kernel)
        return self if model is None else dataclasses.replace(self, modelled=model.registers)


def stored(binary: Binary) -> Binary:
    """`binary` as a stored verdict holds it (`verdict_store`): one stored before its refusal named the
    resource, its `blocked` the shared bytes its launch asked, read as that need."""
    if isinstance(binary.blocked, int):
        return dataclasses.replace(binary, blocked=BlockNeed("SHARED_MEMORY_BYTES", binary.blocked))
    return binary


def binaries(executable: jax.stages.Compiled, *, decoded: bool = False, spills: bool = False,
             named: Collection[str] = ()) -> list[Binary]:
    """Read cubins from the executable, including cache hits. Decode SASS on demand, or just the
    spilling roles needed to select a replacement configuration. Unmarked Triton kernels without
    `LAUNCH_SUFFIX` are included only when their base name is listed in `named`."""
    return decoded_entries(carried_entries(executable_thunks(executable), named=named),
                           decoded=decoded, spills=spills)


def executable_thunks(executable: jax.stages.Compiled) -> list[tuple[str, bytes]]:
    """Every thunk `executable` calls, by its kernel's name, with its serialized proto, read one at a time
    from the executable it holds (`carried_thunks`): never through its serialized form, which protobuf
    cannot hold past 2 GiB (row 16009: a 2.28 GiB program's kernels unread)."""
    runtime = executable.runtime_executable()
    if runtime is None:
        raise ValueError("a compiled program with no runtime executable carries no kernel binaries to read")
    return runtime.carried_thunks()


def carried_entries(thunks: list[tuple[str, bytes]], *,
                    named: Collection[str] = ()) -> list[tuple[Binary, bytes]]:
    """Every Mosaic GPU and Pallas-Triton kernel binary in `thunks` (`executable_thunks`) undecoded, paired
    with its raw cubin ELF, so a caller decodes the same extracted payloads (`decoded_entry`) without
    re-serializing or re-parsing thunks. Unmarked Triton kernels without `LAUNCH_SUFFIX` are kept only when
    their base name appears in `named`."""
    found: list[tuple[Binary, bytes]] = []
    for name, proto in thunks:
        fields = proto_fields(proto)
        if MOSAIC_TARGET in proto or ELF in proto:
            found.extend(_mosaic_entries(proto, fields))
        if ((kernel := _custom_kernel(name, fields)) is not None
                and (kernel[0].startswith("rime_") or LAUNCH_SUFFIX.search(kernel[0])
                     or kernel_of(kernel[0])[0] in named)):
            name, elf, shared = kernel
            kind = "rime" if name.startswith("rime_") else "triton"
            found.append((dataclasses.replace(binary_of(name, elf, kind=kind), shared=shared), elf))
    return found


def _sass_fields(elf: bytes, *, spilling: int, decoded: bool, spills: bool, registers: int, traced: str,
                 listing: str | None = None) -> dict:
    """SASS-derived fields for a cubin (`decoded_entry`, `binary_of`) of the kernel `traced`
    (`launch_name`'s) launching at `registers` a thread, reusing `listing` where given: its roles named by
    the counts its schedule moves them to (`roles_moved`)."""
    if listing is None:
        listing = sass_listing(elf) if decoded or (spills and spilling) else None
    moves = roles_moved(traced)
    decreased, raised = (None, None) if listing is None else reconfigured(listing, moves)
    return {
        "sass": (None if listing is None else sass_findings_of(listing, registers)) if decoded else (),
        "spilled_in": (None if listing is None else spilled_roles(listing, moves)) if spilling else (),
        "decreased": decreased,
        "raised": raised,
        "moved": None if listing is None else moves_of(listing),
        "uses_tmem": None if listing is None else uses_tmem(listing),
    }


def decoded_entry(binary: Binary, elf: bytes, *, decoded: bool = True, spills: bool = False) -> Binary:
    """`binary` decoded from its cubin `elf` (`_sass_fields`), preserving its metadata (`shared`, `caller`,
    `notes`, `spilled`) without re-parsing ELF headers or thunk protos."""
    return dataclasses.replace(binary, **_sass_fields(elf, spilling=binary.spills, decoded=decoded,
                                                      spills=spills, registers=binary.registers,
                                                      traced=launch_name(binary.kernel, binary.launch)))


def decoded_entries(entries: list[tuple[Binary, bytes]], *, decoded: bool,
                    spills: bool = False) -> list[Binary]:
    """Finish `carried_entries` into `Binary` records, decoding cubins only when requested."""
    return [decoded_entry(binary, elf, decoded=decoded, spills=spills)
            if decoded or (spills and binary.spills) else binary for binary, elf in entries]


def carried(executable, decoded: bool = False, spills: bool = False) -> list[Binary]:
    """`binaries`' reading of an executable jaxlib compiled (a kernel's compiled alone,
    `lowered.compiled_alone`), its thunks read one at a time (`carried_thunks`)."""
    return decoded_entries(carried_entries(executable.carried_thunks()), decoded=decoded, spills=spills)


def launched_kernels(thunks: list[tuple[str, bytes]]) -> list[tuple[str, int]]:
    """Each custom kernel's name and shared bytes, including XLA's own launches."""
    return [(kernel[0], kernel[2]) for name, proto in thunks
            if (kernel := _custom_kernel(name, proto_fields(proto))) is not None]


def _custom_kernel(name: str, fields: dict[int, list]) -> tuple[str, bytes, int] | None:
    """Read the loader's kernel name and cubin together. The name can be absent on the thunk
    itself. The launch spec holds scratch bytes, formerly on the kernel (field 6)."""
    kernels = [kernel for thunk in fields.get(CUSTOM_KERNEL_THUNK, [])
               for kernel in proto_fields(thunk).get(3, [])]
    if len(kernels) != 1:
        return None
    kernel = proto_fields(kernels[0])
    loaders = [proto_fields(spec) for spec in kernel.get(2, [])]
    cubins = [elf for loader in loaders for cubin in loader.get(2, [])
              for elf in proto_fields(cubin).get(1, [])]
    if len(cubins) != 1 or cubins[0][:4] != ELF:
        return None
    names = [label for loader in loaders for label in loader.get(4, [])]
    if len(names) == 1 and isinstance(names[0], bytes):
        name = names[0].decode() or name
    stated = [proto_fields(spec).get(4, [0])[0] for spec in kernel.get(7, [])]
    return name, cubins[0], stated[0] if stated else kernel.get(6, [0])[0]


def proto_fields(message: bytes) -> dict[int, list]:
    """A serialized proto's fields by number, each its values (a varint's int, a length-delimited field's
    bytes), read without its schema; none where `message` parses as no proto. Dew's one reader of XLA's
    serialized protos: a thunk's (`_custom_kernel`, `_mosaic_entries`) and a GPU topology's
    (`dew.training.ahead.topology_memory`)."""
    parsed = empty_pb2.Empty()
    try:
        parsed.ParseFromString(message)
    except DecodeError:
        return {}
    fields: dict[int, list] = {}
    for field in UnknownFieldSet(parsed):
        fields.setdefault(field.field_number, []).append(field.data)
    return fields


def _mosaic_entries(proto: bytes, fields: dict[int, list]) -> list[tuple[Binary, bytes]]:
    """Read only kernel payloads through the native schema. Enclosing thunk messages can hold
    arbitrary bytes where that schema expects UTF-8. Count every named call, even a missing binary."""
    kernels = []

    def visit(message: bytes, parts: dict[int, list]) -> int:
        binaries = parts.get(MOSAIC_BINARY)
        if (binaries and isinstance(binaries[-1], bytes) and binaries[-1].startswith(ELF)
                and (record := mosaic_gpu_records.kernel_record(message)) is not None):
            elf = record["gpu_binary"]
            kernel = binary_of(record["kernel_name"], elf, spilled=record["spilled_bytes"])
            notes = tuple(AssemblerNote(*note) for note in record["assembler_notes"])
            kernels.append((dataclasses.replace(kernel, shared=record["smem_bytes"], notes=notes), elf))
            return 0
        calls = 0
        for values in parts.values():
            for value in values:
                if value == MOSAIC_TARGET:
                    calls += 1
                elif isinstance(value, bytes) and (MOSAIC_TARGET in value or ELF in value):
                    calls += visit(value, proto_fields(value))
        return calls

    calls = visit(proto, fields)
    if len(kernels) != calls:
        raise ValueError(f"a thunk names {calls} Mosaic GPU calls but carries {len(kernels)} kernel binaries")
    return kernels


def binary_of(function: str, elf: bytes, decoded: bool = False, spills: bool = False, *,
            kind: str = "mosaic_gpu", spilled: int | None = None, listing: str | None = None) -> Binary:
    """The `Binary` of the kernel `function` from its cubin `elf` and ptxas's `spilled` bytes: its `.nv.info`
    registers, frame and threads (parsed by `_rime.inspect_cubin_bytes`; a Mosaic module compiles one
    kernel function), `decoded` its SASS findings (`sass_findings_of`), and its register reconfiguration
    (`reconfigured`) and, where it spills, the roles its spill stands in (`spilled_roles`) wherever its one
    listing is read (`sass_listing`: `decoded`, or `spills` where it spills) or given (`listing`, nvdisasm's
    of `elf`)."""
    kernels = _rime.inspect_cubin_bytes(elf)["kernels"]
    reg_entries = [entry for entry in kernels if entry["has_regcount"]]
    if not reg_entries:
        raise ValueError(f"the binary of {function} states no registers")
    registers = max(entry["registers"] for entry in reg_entries)
    frame = max((entry["frame_bytes"] for entry in kernels), default=0)
    threads: int | None = None
    for entry in kernels:
        max_threads = entry["max_threads"]
        if max_threads is not None:
            threads = math.prod(max_threads)
    kernel, launch, index = kernel_of(function)
    fields = _sass_fields(elf, spilling=spilled_bytes(frame, spilled), decoded=decoded, spills=spills,
                          registers=registers, traced=launch_name(kernel, launch),
                          listing=listing)
    return Binary(kernel, launch, registers, frame, kind=kind,
                  threads=threads, index=index, spilled=spilled, **fields)
