"""Read the Rime and Triton binaries, registers, stack frames and shared memory from XLA thunks."""

import dataclasses
import math
from collections.abc import Collection, Iterator, Mapping
from types import MappingProxyType
from typing import ClassVar

import jax
import rime as _rime
from google.protobuf import empty_pb2
from google.protobuf.message import DecodeError
from google.protobuf.unknown_fields import UnknownFieldSet

from dew.nn.kernels.kernel_names import LAUNCH_SUFFIX, kernel_of, launch_name
from dew.nn.kernels.sass import (
    moves_of,
    reconfigured,
    roles_moved,
    sass_findings_of,
    sass_listing,
    spilled_roles,
    uses_tmem,
)

CUSTOM_KERNEL_THUNK = 36
"""ThunkProto.custom_kernel_thunk. The kernel carries both its loader and launch spec."""
ELF = b"\x7fELF"
"""A cubin's first bytes."""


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
    """One Rime or Triton executable entry. The cubin's .nv.info section gives its registers and
    per-thread stack frame in bytes (spills and locals). The launch supplies dynamic shared memory
    and block dimensions. SASS findings require disassembly."""
    kernel: str
    launch: str | None
    registers: int
    frame: int
    kind: str
    shared: int | None = None
    sass: tuple[str, ...] | None = ()
    caller: str | None = None
    """The launch that called it when multiple sites share an executable entry."""
    spilled_in: tuple[str, ...] | None = ()
    """The roles whose code its spill stands in (`spilled_roles`: `PRODUCER`, `CONSUMERS`), read `decoded` or
    for its `spills` (`binaries`, certification's); empty where it spills none; None where not read, no
    disassembler listed it (`disassembler`), or it moves to a count its schedule states no role of."""
    threads: int | None = None
    """Threads per block from the executable's launch dimensions. A standalone cubin has only
    its declared limit (`.nv.info`'s `EIATTR_MAX_THREADS`), if supplied."""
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
    blocked: BlockNeed | None = None
    """What the block requested when XLA rejected a standalone Triton launch before assembly."""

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
        """A launch needs another configuration if it exceeds a block limit or uses the stack."""
        return self.blocked is not None or self.frame != 0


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
    """Every Rime and Pallas-Triton kernel binary in `thunks` (`executable_thunks`) undecoded, paired
    with its raw cubin ELF, so a caller decodes the same extracted payloads (`decoded_entry`) without
    re-serializing or re-parsing thunks. Unmarked Triton kernels without `LAUNCH_SUFFIX` are kept only when
    their base name appears in `named`."""
    found: list[tuple[Binary, bytes]] = []
    for name, elf, shared, dimensions in _custom_kernels(thunks):
        rime = name.startswith("rime_")
        if rime or LAUNCH_SUFFIX.search(name) or kernel_of(name)[0] in named:
            binary = binary_of(name, elf, kind="rime" if rime else "triton")
            threads = _launch_threads(dimensions)
            found.append((dataclasses.replace(binary, shared=shared, threads=threads), elf))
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
    """Add SASS data without parsing the cubin headers or thunk proto a second time."""
    return dataclasses.replace(binary, **_sass_fields(elf, spilling=binary.frame, decoded=decoded,
                                                      spills=spills, registers=binary.registers,
                                                      traced=launch_name(binary.kernel, binary.launch)))


def decoded_entries(entries: list[tuple[Binary, bytes]], *, decoded: bool,
                    spills: bool = False) -> list[Binary]:
    """Finish `carried_entries` into `Binary` records, decoding cubins only when requested."""
    return [decoded_entry(binary, elf, decoded=decoded, spills=spills)
            if decoded or (spills and binary.frame) else binary for binary, elf in entries]


def carried(executable, name: str, *, spills: bool = False) -> list[Binary]:
    """`binaries`' reading of an executable jaxlib compiled (a kernel's compiled alone,
    `lowered.compiled_alone`), its thunks read one at a time (`carried_thunks`)."""
    entries = carried_entries(executable.carried_thunks(), named=(name,))
    if not any(binary.traced == name for binary, _ in entries):
        raise ValueError(f"no binary of standalone kernel {name}")
    return decoded_entries(entries, decoded=False, spills=spills)


def launched_kernels(thunks: list[tuple[str, bytes]]) -> list[tuple[str, int]]:
    """Each custom kernel's name and shared bytes, including XLA's own launches."""
    return [(name, shared) for name, _, shared, _ in _custom_kernels(thunks)]


def _launch_threads(dimensions: bytes) -> int:
    """LaunchDimensionsProto.thread_counts_per_block (2), ThreadDimProto.coordinates (1), Dim3DProto."""
    counts, = proto_fields(dimensions)[2]
    coordinates, = proto_fields(counts)[1]
    extents = proto_fields(coordinates)
    return math.prod(extents[axis][0] for axis in (1, 2, 3))


def _custom_kernels(thunks: list[tuple[str, bytes]]) -> Iterator[tuple[str, bytes, int, bytes]]:
    """Read the symbol and cubin together from KernelLoaderSpecProto. GpuKernelSpecProto
    supplies the optional scratch allocation and the dimensions of this particular launch."""
    for _, proto in thunks:
        fields = proto_fields(proto)
        if CUSTOM_KERNEL_THUNK not in fields:
            continue
        thunk = proto_fields(fields[CUSTOM_KERNEL_THUNK][0])
        kernel = proto_fields(thunk[3][0])
        loader = proto_fields(kernel[2][0])
        if 2 not in loader:  # PTX and in-process symbols have no cubin to inspect.
            continue
        elf = proto_fields(loader[2][0])[1][0]
        if elf.startswith(ELF):
            spec = proto_fields(kernel[7][0])
            yield loader[4][0].decode(), elf, spec.get(4, [0])[0], spec[2][0]


def proto_fields(message: bytes) -> dict[int, list]:
    """A serialized proto's fields by number, each its values (a varint's int, a length-delimited field's
    bytes), read without its schema; none where `message` parses as no proto. Dew's one reader of XLA's
    serialized protos: a thunk's (`_custom_kernels`) and a GPU topology's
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


def binary_of(function: str, elf: bytes, decoded: bool = False, spills: bool = False, *,
              kind: str = "triton", listing: str | None = None) -> Binary:
    """Read register use, stack frames and thread limits from the cubin. A supplied disassembly
    can also identify register moves, spilling roles and SASS findings."""
    kernels = _rime.inspect_cubin_bytes(elf)["kernels"]
    reg_entries = [entry for entry in kernels if entry["has_regcount"]]
    if not reg_entries:
        raise ValueError(f"the binary of {function} states no registers")
    registers = max(entry["registers"] for entry in reg_entries)
    frame = max(entry["frame_bytes"] for entry in kernels)
    threads: int | None = None
    for entry in kernels:
        max_threads = entry["max_threads"]
        if max_threads is not None:
            threads = math.prod(max_threads)
    kernel, launch, index = kernel_of(function)
    fields = _sass_fields(elf, spilling=frame, decoded=decoded, spills=spills,
                          registers=registers, traced=launch_name(kernel, launch),
                          listing=listing)
    return Binary(kernel, launch, registers, frame, kind=kind, threads=threads, index=index, **fields)
