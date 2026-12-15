"""A kernel's machine code as nvdisasm lists it (`assembled.binaries` reads it where it decodes a binary): the
disassembler, a cubin's listing, the roles a spill stands in, the registers its roles reconfigure to, whether
it issues tensor-memory ops, and what it breaks of the SASS rules."""

import bisect
import collections
import functools
import hashlib
import importlib.util
import logging
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Collection, Mapping
from pathlib import Path

_log = logging.getLogger(__name__)

_LISTINGS: collections.OrderedDict[tuple[Path, bytes], str] = collections.OrderedDict()
_LISTINGS_LOCK = threading.Lock()
_MAX_LISTINGS = 512


_RELEASE = re.compile(r"\bV(\d+(?:\.\d+)+)\b")


@functools.cache
def disassembler() -> Path | None:
    """NVIDIA's nvdisasm, which the SASS rules read a kernel's machine code through (`sass_listing`): the
    newest release among an nvdisasm wheel's (`nvidia/cu13/bin`, which the `ci` extra installs in every lock
    the suite runs on), JAX's CUDA directory's and the PATH's, which reads every architecture an older one
    does (a host's older toolkit on the PATH reads no Blackwell Ultra cubin), passing over one that states
    no release (logged); None where none is installed, a user's install among them. Where every one
    installed fails to state its release, the first's failure is raised."""
    from jax._src.lib import cuda_path

    spec = importlib.util.find_spec("nvidia")
    roots = [Path(root) for root in (spec.submodule_search_locations or ())] if spec else []
    found = [*(tool for root in roots for tool in sorted(root.glob("*/bin/nvdisasm"))),
             *([Path(cuda_path) / "bin" / "nvdisasm"] if cuda_path else []),
             *([Path(path)] if (path := shutil.which("nvdisasm")) else [])]
    released: dict[Path, tuple[int, ...]] = {}
    failed: list[Exception] = []
    for tool in dict.fromkeys(tool.resolve() for tool in found if tool.is_file()):
        try:
            released[tool] = _release(tool)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            _log.warning("the SASS rules pass over %s, which states no release: %s", tool, error)
            failed.append(error)
    if failed and not released:
        raise failed[0]
    return max(released, key=released.__getitem__, default=None)


def _release(tool: Path) -> tuple[int, ...]:
    """The CUDA release `tool` states itself of (`--version`'s `V13.4.92`); a ValueError where it runs
    stating none."""
    stated = subprocess.run([str(tool), "--version"], capture_output=True, text=True, timeout=60,
                            check=True).stdout
    if (release := _RELEASE.search(stated)) is None:
        raise ValueError(f"{tool} --version states no CUDA release: {stated.strip()!r}")
    return tuple(map(int, release[1].split(".")))


def sass_listing(elf: bytes) -> str | None:
    """nvdisasm's listing of the machine code of the cubin `elf` without dataflow analysis (`--no-dataflow`),
    memoized per process by cubin digest; None where no disassembler is installed (`disassembler`). One that
    cannot read it raises (`subprocess.CalledProcessError`): every lock installs a release that reads every
    architecture Dew compiles for (the `ci` extra's, the `cuda13` extra's), a host's older one passed over."""
    tool = disassembler()
    if tool is None:
        return None
    key = (tool, hashlib.blake2b(elf, digest_size=16).digest())
    with _LISTINGS_LOCK:
        if key in _LISTINGS:
            _LISTINGS.move_to_end(key)
            return _LISTINGS[key]
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cubin:
        cubin.write(elf)
        cubin.flush()
        listing = subprocess.run([str(tool), "-c", "--no-dataflow", cubin.name], capture_output=True,
                                 text=True, check=True).stdout
    with _LISTINGS_LOCK:
        _LISTINGS[key] = listing
        _LISTINGS.move_to_end(key)
        while len(_LISTINGS) > _MAX_LISTINGS:
            _LISTINGS.popitem(last=False)
    return listing


PRODUCER, CONSUMERS = "producer", "consumers"
"""A warpgroup-specialized kernel's roles, as its SASS places them (`spilled_roles`): its lowered
warpgroup's (its producer's, its issuer's and its other warp roles') and its raised roles' (its consumers', a
correction's, a dQ reader's)."""

type RoleMoves = Mapping[int, frozenset[str]]
"""The roles a kernel moves its warps' registers to each count for (`moved_roles`), by the count: what names
the role whose code follows each of its moves, which no longer goes one way a role (a lowered warpgroup's
issuer raised past its entry share, a dQ reader lowered below it; `handoffs.Schedule.run`)."""

_MOVED: dict[str, dict[int, frozenset[str]]] = {}
_MOVED_LOCK = threading.Lock()


def moved_roles(kernel: str, moves: Mapping[int, Collection[str]]) -> None:
    """Record that the kernel `kernel` (its traced name, `assembled.launch_name`'s) moves its warps' registers
    to each count of `moves` for its roles there, as its schedule traced them (`handoffs.Schedule.run`); a
    count moved to for two roles is either's (two traces of one name joined alike)."""
    with _MOVED_LOCK:
        held = _MOVED.setdefault(kernel, {})
        for count, roles in moves.items():
            held[count] = held.get(count, frozenset()) | frozenset(roles)


def roles_moved(kernel: str) -> RoleMoves | None:
    """The roles the kernel `kernel` moves its registers for, by count (`moved_roles`); None where this
    process traced none of its schedule's moves."""
    with _MOVED_LOCK:
        held = _MOVED.get(kernel)
        return None if held is None else dict(held)


_SPILL_OPS = ("USETMAXREG", "STL", "LDL")
_TMEM_OPS = ("LDTM", "STTM", "UTC")


def spilled_roles(listing: str, moves: RoleMoves | None = None) -> tuple[str, ...] | None:
    """The roles whose code a kernel's spill stands in, from nvdisasm's `listing`: each local-memory store
    and load (STL, LDL) the role of the last setmaxnreg before it, ptxas laying each role's branch out after
    its own, named by the count it moves to among its schedule's `moves` (`roles_moved`); one before any, a
    prologue's, no role's (row 6744: a B200's decayed keys spilled after its producer's drop to the least, an
    H100's output walk between the consumers' raise and the producer's drop). None where a move's count is
    none of `moves`. A kernel no schedule of this process states (`moves` None) moves its producer down and
    its consumers up (`USETMAXREG.DEALLOC`, `TRY_ALLOC`), which name its roles."""
    if "USETMAXREG" not in listing or ("STL" not in listing and "LDL" not in listing):
        return ()
    roles: set[str] = set()
    role: frozenset[str] = frozenset()
    for line in listing.splitlines():
        if not any(op in line for op in _SPILL_OPS) or not (found := _INSTRUCTION.search(line)):
            continue
        opcode = _parsed(found.group(2))[0]
        if opcode.startswith("USETMAXREG"):
            if (moved := _moved_for(line, moves)) is None:
                return None
            role = moved
        elif opcode.split(".")[0] in ("STL", "LDL"):
            roles |= role
    return tuple(sorted(roles))


def _moved_for(line: str, moves: RoleMoves | None) -> frozenset[str] | None:
    """The roles a listing's register move (a USETMAXREG `line`) is for: those its schedule moves to its
    count for (`moves`), else, with no schedule's, the producer's for a drop and the consumers' for a raise;
    None for a count `moves` holds none of."""
    if moves is None:
        return frozenset({PRODUCER if ".DEALLOC" in line else CONSUMERS})
    found = _RECONFIGURED.search(line)
    return None if found is None else moves.get(int(found.group(2), 0))


_RECONFIGURED = re.compile(r"\bUSETMAXREG\.(DEALLOC|ALLOC|TRY_ALLOC)\S*\s+(?:UP\d+,\s*)?(0x[0-9a-f]+|\d+)")


def moves_of(listing: str) -> tuple[int, ...]:
    """Every count nvdisasm's `listing` moves a warp's registers to (USETMAXREG: its PTX's setmaxnreg), in
    its order, whichever way."""
    return tuple(int(count, 0) for _, count in _RECONFIGURED.findall(listing))


def uses_tmem(listing: str) -> bool:
    """Whether nvdisasm's `listing` issues Blackwell tensor-memory ops (`LDTM`, `STTM`, `UTC*`)."""
    if not any(op in listing for op in _TMEM_OPS):
        return False
    return any(_parsed(found.group(2))[0].split(".")[0].startswith(_TMEM_OPS)
               for line in listing.splitlines()
               if any(op in line for op in _TMEM_OPS) and (found := _INSTRUCTION.search(line)))


def reconfigured(listing: str, moves: RoleMoves | None = None) -> tuple[int | None, int | None]:
    """The registers a kernel's machine code (nvdisasm's `listing`) moves its lowered warpgroup to and raises
    its consumers to: by its schedule's `moves` (`roles_moved`), its producer's count and its raised roles'
    most; with none, its first USETMAXREG deallocation's and allocation's (a try's too) counts, as its PTX's
    `setmaxnreg.dec` and `.inc` state them. None for one it makes none of."""
    if "USETMAXREG" not in listing:
        return None, None
    found: dict[str, int] = {}
    for kind, count in _RECONFIGURED.findall(listing):
        moved = int(count, 0)
        if moves is None:
            found.setdefault("dec" if kind == "DEALLOC" else "inc", moved)
            continue
        roles = moves.get(moved, frozenset())
        if PRODUCER in roles:
            found.setdefault("dec", moved)
        if CONSUMERS in roles:
            found["inc"] = max(found.get("inc", 0), moved)
    return found.get("dec"), found.get("inc")


_INSTRUCTION = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
WARPGROUP_MMAS = frozenset({"HGMMA", "QGMMA", "IGMMA"})
"""Hopper's warpgroup MMA opcodes, by their operands: 16-bit floats, 8-bit floats (fp8) and integers."""


def _dead_mma(instruction: str) -> bool:
    """Whether a SASS instruction is a warpgroup MMA writing no register (its destination RZ): what ptxas
    leaves of a kernel's MMAs whose results it found dead, the products never read (row 4346: ptxas 12.9 folds
    an integer op on an accumulator through its value before the MMA, so a negated product read stores
    -0.0). Read from the instruction's opcode and first operand, a predicate guard aside."""
    words = instruction.split()
    if words and words[0].startswith("@"):
        words = words[1:]
    return len(words) > 1 and words[0].split(".")[0] in WARPGROUP_MMAS and words[1].rstrip(",") == "RZ"
_LABEL = re.compile(r"^\s*(\.L_\w+):")
_WATERFALL = re.compile(r"\bBRA\.U\.ANY\s+`?\(?(\.L_\w+)\)?`?")
_BRANCH = re.compile(r"\bBRA(?:\.\S+)?\s+`?\(?(\.L_\w+)\)?`?")
_REGISTER = re.compile(r"R(\d+)")
REGISTER_A = 4
"""The registers a thread holds a warpgroup MMA's register operand A in (its 64-row fragment's: eight 16-bit
values, or sixteen 8-bit)."""


def _parsed(instruction: str) -> tuple[str, list[str]]:
    """A SASS instruction's opcode and its operands, its predicate (`@P0`) apart."""
    words = instruction.split()
    if words and words[0].startswith("@"):
        words = words[1:]
    return (words[0] if words else ""), " ".join(words[1:]).split(", ")


def _written(opcode: str, operands: list[str]) -> set[int]:
    """The registers a SASS instruction writes: its destination, the first operand, and the ones after it
    that its width takes (a 128-bit load's or a four-matrix `LDSM`'s four, a 64-bit one's, a two-matrix
    `LDSM`'s or a `.WIDE` product's two)."""
    if not (target := _REGISTER.fullmatch(operands[0])):
        return set()
    matrices = opcode.startswith("LDSM")
    pair = ".64" in opcode or ".WIDE" in opcode or opcode.startswith("CS2R") or (matrices and ".2" in opcode)
    count = 4 if ".128" in opcode or (matrices and ".4" in opcode) else 2 if pair else 1
    return set(range(int(target.group(1)), int(target.group(1)) + count))


def _predicated(instruction: str) -> bool:
    """Whether a SASS instruction runs under a predicate other than the always-true one (`@P0`, `@!P1`;
    not `@PT`)."""
    first = instruction.split(maxsplit=1)[0] if instruction.strip() else ""
    return first.startswith("@") and first.lstrip("@!") != "PT"


def _reused_register_a(instructions: list[str], labels: dict[str, int]) -> int:
    """The writes in a loop (a backward branch's body, walked over two trips) to the registers of a warpgroup
    MMA's register operand A whose group is still pending: PTX leaves an operand A read until a
    `wgmma.wait_group` retires its group (PTX ISA, "wgmma.mma_async"), so a write before it is undefined
    behaviour, the product reading whichever value its warp reached (row 5416: a prologue's next step
    rewrote A under `wait_group 1`, its forward differing run to run on a GH200). A predicated wait
    (`@P0 WARPGROUP.DEPBAR.LE`) retires nothing on the walk, which takes no predicate as known."""
    # The places of the warpgroup MMAs, so a loop holding none is passed over unparsed.
    mma_at = [i for i, text in enumerate(instructions) if any(op in text for op in WARPGROUP_MMAS)]
    reused = 0
    for at, text in enumerate(instructions):
        if "BRA" not in text:
            continue
        head = labels.get(branch.group(1)) if (branch := _BRANCH.search(text)) else None
        if head is None or head > at:
            continue
        pos = bisect.bisect_left(mma_at, head)
        if pos >= len(mma_at) or mma_at[pos] > at:
            continue
        body = [(*_parsed(instruction), instruction) for instruction in instructions[head:at + 1]]
        if not any(opcode.split(".")[0] in WARPGROUP_MMAS for opcode, _, _ in body):
            continue
        committed: list[set[int]] = []
        issuing: set[int] = set()
        live: set[int] = set()
        for _ in range(2):
            for opcode, operands, instruction in body:
                if opcode.split(".")[0] in WARPGROUP_MMAS:
                    if len(operands) > 1 and (left := _REGISTER.fullmatch(operands[1])):
                        regs = range(int(left.group(1)), int(left.group(1)) + REGISTER_A)
                        issuing.update(regs)
                        live.update(regs)
                    if "gsb0" in instruction:
                        committed.append(issuing)
                        issuing = set()
                elif opcode == "WARPGROUP.DEPBAR.LE" and not _predicated(instruction):
                    pending = int(operands[-1], 0)
                    committed = committed[len(committed) - pending:] if pending else []
                    live = set().union(issuing, *committed)
                elif live:
                    reused += bool(_written(opcode, operands) & live)
    return reused


def moved_against(listing: str, registers: int) -> tuple[str, ...]:
    """Each setmaxnreg of nvdisasm's `listing` that moves a warp's registers against the `registers` a thread
    of its kernel launches with: an allocation (USETMAXREG's ALLOC or TRY_ALLOC, PTX's `setmaxnreg.inc`) to
    fewer, or a deallocation (`.dec`) to more, which PTX leaves undefined (ISA 9.7.21.5): a warp whose raise
    asks below its count may spin in its try for registers no warp gives back. Each warp of a template's
    kernel moves once, from the entry (`handoffs.Schedule.run`), so its launch's count is each move's
    start."""
    moves = ((kind, int(count, 0)) for kind, count in _RECONFIGURED.findall(listing))
    return tuple(f"a setmaxnreg.{'dec' if kind == 'DEALLOC' else 'inc'} to {count} registers from the "
                 f"{registers} a thread launches with" for kind, count in moves
                 if (count > registers if kind == "DEALLOC" else count < registers))


def sass_findings_of(listing: str, registers: int | None = None) -> tuple[str, ...]:
    """What nvdisasm's `listing` of a kernel breaks of the kernel challenge's SASS rules (row 4071, its
    harness/ptxas checks; notes/ptxas-re.md §2): an elect waterfall (a backward BRA.U.ANY) holding an R2UR, a
    copy issued lane by lane because ptxas could not prove its operand uniform; a warpgroup MMA writing
    no register (`_dead_mma`), a product ptxas dropped as never read (row 4346); a loop writing a
    pending warpgroup MMA's register operand A (`_reused_register_a`, row 5416); and, where the `registers`
    a thread launches with are given, a setmaxnreg moving against them (`moved_against`)."""
    moved = () if registers is None else moved_against(listing, registers)
    has_waterfall = "BRA.U.ANY" in listing and "R2UR" in listing
    has_wgmma = any(op in listing for op in WARPGROUP_MMAS)
    if not has_waterfall and not has_wgmma:
        return moved
    instructions, labels, pending = [], {}, []
    for line in listing.splitlines():
        if label := _LABEL.match(line):
            pending.append(label.group(1))
        elif found := _INSTRUCTION.search(line):
            labels.update(dict.fromkeys(pending, len(instructions)))
            pending = []
            instructions.append(" ".join(found.group(2).split()))
    serialized = 0
    if has_waterfall:
        for at, text in enumerate(instructions):
            if "BRA.U.ANY" not in text:
                continue
            head = labels.get(branch.group(1)) if (branch := _WATERFALL.search(text)) else None
            if head is not None and head <= at:
                serialized += any("R2UR" in held for held in instructions[head:at + 1])
    dead = sum(1 for text in instructions if _dead_mma(text)) if has_wgmma else 0
    reused = _reused_register_a(instructions, labels) if has_wgmma else 0
    found = []
    if serialized:
        found.append(f"{serialized} elect waterfall holding an R2UR, a copy issued lane by lane")
    if dead:
        found.append(f"{dead} warpgroup MMA writing no register, its products dropped as never read")
    if reused:
        found.append(f"{reused} write to a warpgroup MMA's register operand A before its group retired")
    return (*moved, *found)
