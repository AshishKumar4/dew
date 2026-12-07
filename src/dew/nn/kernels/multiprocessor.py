"""A CUDA multiprocessor's facts as Dew's kernels meet them (`targets.Architecture.multiprocessor`): its
resources (`Multiprocessor`), the range `setmaxnreg` moves a thread's registers in (`RegisterRaises`), and
the instructions its warps issue for a Mosaic GPU kernel's control primitives (`Control`); each
architecture's values in `generation`'s table."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class RegisterRaises:
    """The register counts a warpgroup's `setmaxnreg` moves a thread's allocation to: from `lowest` to
    `highest` in steps of `step` (PTX ISA, "setmaxnreg": a count in 24 to 256, a multiple of 8, on sm_90a,
    sm_100f and sm_120f)."""

    lowest: int
    highest: int
    step: int

    def below(self, registers: int) -> int:
        """The most a `setmaxnreg` moves a thread to at or below `registers`: a program's entry share, a
        thread's 255 at two warpgroups, is no step (row 6783)."""
        return min(registers, self.highest) // self.step * self.step


SETMAXNREG = RegisterRaises(24, 256, 8)
"""`setmaxnreg`'s range on every architecture that takes it (PTX ISA, "setmaxnreg")."""


@dataclasses.dataclass(frozen=True)
class Control:
    """The instructions a warp issues for each control primitive of a Mosaic GPU kernel beside its arithmetic,
    as its lowering emits them on an architecture (`Architecture.control`, read primitive by primitive from
    executed SASS, each loop's instructions one address group of its execution count): what a walk issues to
    wait, arrive, copy and issue its products, which no unit's rate prices and each takes an issue slot
    (`templates.emission`'s count, `cost.Work.control`). Each a warp's instructions an issue of its
    primitive:
    `wait` a barrier wait's (its try-wait and its branch, `SYNCS.PHASECHK.TRANS64.TRYWAIT`, `BRA`), and a
    `turn` beside it where its barrier is a ring's slot a walk's counter picks (the slot's address and its
    parity: integer and uniform-datapath arithmetic of no other primitive in the loop's group); `arrival` a
    barrier arrival's (`SYNCS.ARRIVE`); `retire` a warpgroup product's wait or its accumulator's read
    (`WARPGROUP.DEPBAR`); `product` a warpgroup product's call or its accumulator's store
    (`WARPGROUP.ARRIVE`); `descriptor` the shared-memory descriptor a call forms of each operand a ring's slot
    holds (`USHF.R.U64`, `ULOP3.LUT`, `UMOV`, `UIADD3`, `UIADD3.X`; one of an operand a walk holds whole is
    formed once, outside its loop) and `advance` its step to each of the call's further instructions
    (`UIADD3.64`), `wide` the no-ops after a 256-column call (`NOP`); `load_coordinates` the per-load
    instructions of the tiled TMA coordinate workaround, not the shared lane ID or descriptor setup
    (`transfer_work.issued`); `commit` a fence of shared memory's writes before
    an asynchronous read (`MEMBAR`, `FENCE.VIEW.ASYNC.S`); and `trip` a loop's trip (its back-edge branch)."""

    wait: float
    turn: float
    arrival: float
    retire: float
    product: float
    descriptor: float
    advance: float
    wide: float
    load_coordinates: float
    commit: float
    trip: float


@dataclasses.dataclass(frozen=True)
class Multiprocessor:
    """A CUDA multiprocessor's resources, which the templates' register and resource models read
    (`templates.resources`, `templates.cost`) and a compile ahead's target describes (`target_config`): the
    most threads and blocks resident at once (`resident_threads`, `resident_blocks`), its 32-bit `registers`,
    the most a thread holds (`thread_registers`), a block's limits (`block_registers`, `block_threads`,
    `block_shared`, the static shared memory a block declares without opting in), the threads of a warp
    (`warp_threads`), the allocator's `register_step` a thread (256 a warp), the shared memory the driver
    reserves for each resident block (`reserved_shared`), the bytes its shared memory serves a clock
    (`shared_bytes_per_clock`), the threads' instructions its warp schedulers issue a clock
    (`issue_per_clock`: four schedulers, each one warp's instruction a clock, CUDA C++ Programming Guide 12.6
    §16.6.1 to §16.8.1 for compute capabilities 7.x to 9.0; 10.x and 12.x, which no edition of it describes,
    taken alike), the clocks between one warp's issues in a walk (`issue_interval`: its instructions'
    dependent latency over a walk's mix, so `issue_interval` warps a scheduler keep it issuing; measured, None
    where not), how far the warps of programs resident beside each other hide each other's issue intervals
    (`resident_issue_share`: the share of another resident program's warps that count as a program's own in
    hiding its intervals, 1 where they hide them as its own do, the default where unmeasured; calibrated at
    two resident programs, each further program counted at the same share, a linear approximation), and the
    range its warpgroups' `setmaxnreg` moves a thread's registers in
    (`register_raises`, None before Hopper). The defaults are the facts every CUDA compute capability from 7.5
    to 12.x shares (CUDA C++ Programming Guide §5.1, Tables 33 and 34; 128 bytes a clock measured 126 to 128
    on an A100 and an H800, Luo et al. 2025, "Dissecting the NVIDIA Hopper Architecture through
    Microbenchmarking", Table 3) and setmaxnreg's range, which a target of no architecture (the CPU
    interpreting a launch) reads too, under which every family's launch interprets."""

    resident_threads: int = 1536
    resident_blocks: int = 16
    registers: int = 64 * 1024
    thread_registers: int = 255
    block_registers: int = 64 * 1024
    block_threads: int = 1024
    block_shared: int = 48 * 1024
    warp_threads: int = 32
    register_step: int = 8
    reserved_shared: int = 1024
    shared_bytes_per_clock: int = 128
    issue_per_clock: int = 4 * 32
    issue_interval: float | None = None
    resident_issue_share: float = 1.0
    register_raises: RegisterRaises | None = SETMAXNREG

    def raises(self) -> RegisterRaises:
        """The range setmaxnreg moves a thread's registers in (`register_raises`); a multiprocessor before
        Hopper's takes none, which no family raising its consumers runs on."""
        if self.register_raises is None:
            raise ValueError("this multiprocessor takes no setmaxnreg: a family raising its consumers' "
                             "registers runs on Hopper's and Blackwell's")
        return self.register_raises
