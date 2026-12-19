"""A warpgroup's scan of a first-order linear recurrence over a block of positions (design §6's toolkit): each
position's state `h_t = a_t h_{t-1} + b_t` from its decays `a` and writes `b` and the state carried into
the block, its 128 threads each holding consecutive positions (`blocked`), as cub's BlockScan holds a
thread's items. A thread scans its own positions in registers, its warp's 32 threads their aggregates by
shuffles, and the warpgroup's four warps theirs through shared memory (`scratch`), the pairs `(a, b)`
combined as `(a1, b1) then (a2, b2) = (a1 a2, a2 b1 + b2)`; `reverse` scans from the last position, each
state `h_t = a_t h_{t+1} + b_t`. A chunked recurrence's backward walks its chunks on it (Mamba's selective
scan's, mamba_ssm's selective_scan_bwd_kernel.cuh, a BlockScan a state forward and a reverse one back).
Interpreted, the scan is XLA's (`lax.associative_scan`)."""

import dataclasses
import functools
import operator
from collections.abc import Callable, Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src.lib.mlir.dialects import math as mlir_math, nvvm
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax.experimental.mosaic.gpu import fragmented_array as fa, utils
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.extend.mlir import ir
from jax.extend.mlir.dialects import arith, memref, scf, vector

from dew.nn import precision
from dew.nn.kernels.templates import native

THREADS = utils.WARPGROUP_SIZE
"""A warpgroup's threads, a block's positions spread over them."""

WARP = utils.WARP_SIZE
"""A warp's threads, whose aggregates a shuffle combines."""


def blocked(positions: int) -> plgpu_core.SomeLayout:
    """The layout a block of `positions` takes for its scan: each of the warpgroup's threads its
    `positions // THREADS` consecutive positions, the first thread's the first."""
    if positions % THREADS:
        raise ValueError(f"a block of {positions} positions spreads unevenly over {THREADS} threads")
    return plgpu.Layout.WG_STRIDED((positions,), vec_size=positions // THREADS)


def owned_store(ref, value) -> None:
    """`value` stored at `ref`, each thread's positions its own (its layout's): positions no other thread of
    the launch reads, a launch's output or the scratch a thread alone reads back, so the store waits on no
    warpgroup barrier (`unsafe_no_auto_barrier`). With Pallas's barriers before and after each store, a
    walk's every token synchronised its warps twice, and the short conv's forward moved 1.15 TB/s of a
    B300's 8."""
    plgpu.store(ref, value, optimized=False, unsafe_no_auto_barrier=True)


def release_states(a, b, entering, exchanged, *, interpret):
    """mamba_ssm's float2 block scan (SSMScanOp under cub's BlockScan): each position's state from its decay
    `a`, write `b` and the state `entering` the block, every thread's running pairs held in its registers
    across the warp exchange, as cub's thread_data, the next pair taking the place of the decay and write it
    reads."""
    if interpret:
        return _interpreted(a, b, entering, reverse=False, exclusive=False)[0]
    layout, scalar = blocked(a.size), plgpu.Layout.WG_SPLAT(())
    return plgpu.inline_mgpu(arg_types=(layout, layout, scalar, plgpu.RefType()),
                             return_type=plgpu.ShapeDtypeStruct(a.shape, a.dtype, layout=layout))(
                                 Released())(a, b, entering, exchanged)


@dataclasses.dataclass(frozen=True)
class Released:
    """`release_states`' body (`plgpu.inline_mgpu`'s): a thread's running pairs, the warpgroup's prefix
    through `scratch`, and each position's state past the state `h` entering the block. A form of its own
    type, so a launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, aa, bb, h, scratch):
        del ctx
        av, bv = aa.registers.flat[0], bb.registers.flat[0]
        count = ir.VectorType(av.type).shape[0]
        f32 = ir.F32Type.get()
        identity = arith.constant(f32, 1.), arith.constant(f32, 0.)
        running, pairs = identity, []
        for i in range(count):
            running = _pair(running, (vector.extract(av, [], [i]), vector.extract(bv, [], [i])))
            pairs.append(running)
        prefix, _, _ = _warpgroup_prefix(running, scratch, combine=_pair, identity=identity, settled=True)
        before = _fused(prefix[0], h.registers.flat[0], prefix[1])
        regs = aa.registers.copy()
        regs.flat[0] = vector.from_elements(av.type, [_fused(left, before, right) for left, right in pairs])
        return fa.FragmentedArray(_registers=regs, _layout=aa.layout, _is_signed=None)


def scratch():
    """The shared memory a scan's warps exchange their aggregates through: a decay and a write each warp."""
    return plgpu.SMEM((2, THREADS // WARP), jnp.float32)


QUADS = THREADS // (THREADS // WARP)
"""The sums a warpgroup's threads total at once (`StagedTotals`): a quad of lanes a sum, a warp's aggregate
of it a lane's."""


def together_scratch(count: int):
    """The shared memory `summed_together`'s warps exchange `count` sums' aggregates through, a warp's
    each."""
    return plgpu.SMEM((count, THREADS // WARP), jnp.float32)


def ranked_scratch(bits: int):
    """The shared memory `ranked`'s warps exchange their counts through: a decision's `2^bits - 1`
    candidates' counts two to a word (`_count_words`) a warp, two decisions' apart (`Ranked.parity`), so one
    barrier a decision orders its writes before its reads and the next decision's writes after them."""
    return plgpu.SMEM((2, _count_words(bits), THREADS // WARP), jnp.int32)


def _count_words(bits: int) -> int:
    """The 32-bit words a decision's `2^bits - 1` candidates' counts take, two 16-bit counts a word."""
    return (1 << bits) // 2


@dataclasses.dataclass(frozen=True)
class Ranked:
    """One decision of a row's rank search (`ranked`): `bits` bits of a bound from bit `shift`, its `2^bits -
    1` candidates `base ^ (v << shift)` (v from 1, each bit not yet decided a zero of `base`, so the xor sets
    it) counted together, of keys at or above each (the row's k-th largest key, `base` its threshold so
    far). `parity` the scratch row it exchanges through (`ranked_scratch`), the decisions' alternately. A
    form of its own type, keyed by its fields (`kept_lowerings`)."""

    shift: int
    bits: int
    parity: int

    @property
    def offsets(self) -> tuple[int, ...]:
        """Each candidate's offset from `base` as a signed 32-bit integer (a sign bit set wraps)."""
        return tuple(int(np.array(v << self.shift, np.uint32).view(np.int32))
                     for v in range(1, 1 << self.bits))

    def __call__(self, ctx, held, base, bound, exchanged):
        del ctx
        return _ranked(held, base, bound, exchanged, self)


def ranked(held: jax.Array, base: jax.Array, bound: jax.Array, exchanged, decision: Ranked, *,
           interpret: bool = False) -> jax.Array:
    """How many of `decision`'s candidates meet `bound` (the row's count of keys at or above one reaching
    it), int32 `[T]` in `blocked(T)`'s layout, every position the same: `held` the row's int32 keys, `base`
    and `bound` each a value every position holds. Each thread counts its own positions against every
    candidate in its registers, its warp's by its hardware reduction (`redux.sync`), and the four warps'
    through `exchanged` (`ranked_scratch`) across one barrier (`counted`'s counts): a decision of `bits` bits,
    against a barrier and an exchange each bit (`summed`'s)."""
    if interpret:
        met = [jnp.sum(held >= base ^ offset) >= bound[0] for offset in decision.offsets]
        return jnp.full(held.shape, sum(m.astype(jnp.int32) for m in met), jnp.int32)
    layout = blocked(held.shape[0])
    found: Callable[..., jax.Array] = plgpu.inline_mgpu(
        arg_types=(layout, layout, layout, plgpu.RefType()),
        return_type=plgpu.ShapeDtypeStruct(held.shape, jnp.dtype(jnp.int32), layout=layout),
    )(decision)
    return found(held, base, bound, exchanged)


def counted(held: jax.Array, base: jax.Array, exchanged, decision: Ranked, *,
            interpret: bool = False) -> tuple[jax.Array, ...]:
    """The keys of `held` at or above each of `decision`'s candidates `base ^ (v << shift)`, v from 1, each an
    int32 scalar every thread holds: `ranked`'s counts before its bound, of a block's keys, which a row
    walked in blocks sums over them before its decision (`rows.map_row_tiles`). `held` the block's int32 keys
    `[T]` in `blocked(T)`'s layout, `base` a value every position holds; its warps' counts exchanged through
    `exchanged` (`ranked_scratch`) at `decision`'s parity, which successive calls alternate."""
    if interpret:
        return tuple(jnp.sum(held >= base ^ offset, dtype=jnp.int32) for offset in decision.offsets)
    layout, scalar = blocked(held.shape[0]), plgpu.Layout.WG_SPLAT(())
    found: Callable[..., tuple[jax.Array, ...]] = plgpu.inline_mgpu(
        arg_types=(layout, layout, plgpu.RefType()),
        return_type=tuple(plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.int32), layout=scalar)
                          for _ in decision.offsets),
    )(Counted(decision))
    return found(held, base, exchanged)


@dataclasses.dataclass(frozen=True)
class Counted:
    """`counted`'s body (`plgpu.inline_mgpu`'s): its decision's counts (`_counts`), each a scalar. A form of
    its own type, keyed by its fields (`kept_lowerings`)."""

    decision: Ranked

    def __call__(self, ctx, held, base, exchanged):
        del ctx
        return tuple(fa.FragmentedArray.splat(count, (), is_signed=True)
                     for count in _counts(held, base, exchanged, self.decision))


def _ranked(held: fa.FragmentedArray, base: fa.FragmentedArray, bound: fa.FragmentedArray, exchanged,
            decision: Ranked):
    """`ranked` in Mosaic GPU's terms: the candidates whose count (`_counts`) reaches `bound`."""
    i32 = ir.IntegerType.get_signless(32)
    [keys] = held.registers.flat
    limit = vector.extract(bound.registers.flat[0], [], [0])
    met = native.i32(0)
    for reaching in _counts(held, base, exchanged, decision):
        met = arith.addi(met, arith.extui(i32, arith.cmpi(arith.CmpIPredicate.sge, reaching, limit)))
    spread = vector.broadcast(ir.VectorType(keys.type), met)
    return fa.FragmentedArray(_registers=np.array([spread], dtype=object).reshape(held.registers.shape),
                              _layout=held.layout, _is_signed=True)


def _counts(held: fa.FragmentedArray, base: fa.FragmentedArray, exchanged,
            decision: Ranked) -> list[ir.Value]:
    """The warpgroup's count of `held`'s keys at or above each of `decision`'s candidates, an i32 each every
    thread holds, v from 1. A candidate `base ^ (v << shift)` is `base + (v << shift)`, its bits below
    `shift + bits` `base`'s zeros: a key at or above `base` meets it where `(key - base) >> shift`, unsigned
    (past `2^bits - 1` where its bits above are past `base`'s), is `v` or more. Each thread adds each of its
    keys' candidates met, a byte a candidate, as one 64-bit thermometer (`v` bytes of ones from the lowest);
    its warp sums the bytes two to a word by its hardware reduction (`redux.sync`, one instruction a word
    where a butterfly shuffles five times), and the four warps' through `exchanged` (`ranked_scratch`) across
    one barrier. Its keys compared signed: their difference is their offset order's (the sign bit flipped),
    so no flipped copy of the row's keys is held across decisions."""
    i32, i64 = ir.IntegerType.get_signless(32), ir.IntegerType.get_signless(64)
    [keys] = held.registers.flat
    count = ir.VectorType(keys.type).shape[0]
    candidates = (1 << decision.bits) - 1
    # A thread's count of a candidate's keys a byte of its thermometers' sum; a block's a 16-bit half word.
    assert count < 256 and candidates < 8 and count * THREADS < 1 << 16, (count, decision.bits)

    origin = vector.extract(base.registers.flat[0], [], [0])
    ones = arith.constant(i64, sum(1 << (8 * at) for at in range(candidates)))
    summed = arith.constant(i64, 0)
    for i in range(count):
        key = vector.extract(keys, [], [i])
        met = arith.minui(arith.shrui(arith.subi(key, origin), native.i32(decision.shift)),
                          native.i32(candidates))
        met = arith.select(arith.cmpi(arith.CmpIPredicate.sge, key, origin), met, native.i32(0))
        # `met` bytes of ones: the thermometer of `candidates` ones less its top `candidates - met` bytes.
        unmet = arith.extui(i64, arith.shli(arith.subi(native.i32(candidates), met), native.i32(3)))
        summed = arith.addi(summed, arith.shrui(ones, unmet))

    # Its candidates' counts two to a word, 16 bits each: a warpgroup's 128 threads' bytes sum within them.
    def byte(at: int) -> ir.Value:
        shifted = arith.shrui(summed, arith.constant(i64, 8 * at))
        return arith.trunci(i32, arith.andi(shifted, arith.constant(i64, 0xFF)))

    words = [arith.ori(byte(2 * word), arith.shli(byte(2 * word + 1), native.i32(16)))
             for word in range(_count_words(decision.bits))]
    warp = arith.divui(native.warpgroup_thread(), native.i32(WARP))
    for slot, word in enumerate(words):
        total = utils.redux(word, native.i32(-1), fa.ReductionKind.ADD)
        # Every lane of a warp holds its total; one of them writes it, the word's one writer.
        with utils.single_thread(utils.ThreadSubset.WARP):
            memref.store(total, exchanged, native.indexed(decision.parity, slot, warp))
    utils.warpgroup_barrier()
    reached = []
    for slot in range(len(words)):
        total = memref.load(exchanged, native.indexed(decision.parity, slot, 0))
        for other in range(1, THREADS // WARP):
            total = arith.addi(total, memref.load(exchanged, native.indexed(decision.parity, slot, other)))
        reached.extend(arith.andi(arith.shrui(total, native.i32(16 * half)), native.i32(0xFFFF))
                       for half in range(2) if 2 * slot + half + 1 <= candidates)
    return reached


def log_scratch():
    """The shared memory `log_states`'s warps exchange their aggregates through: a compensated
    log-decay pair `(hi, lo)` and a two-bucket write `(small, big)` each warp."""
    return plgpu.SMEM((4, THREADS // WARP), jnp.float32)

def checkpoint(states, at: int, destination, *, interpret: bool):
    """Store one intermediate state of a release-sized forward chunk for a smaller backward block.
    Only the lane owning that token writes; no broadcast of the value is required."""
    if interpret:
        destination[()] = states[at]
        return
    plgpu.inline_mgpu(arg_types=(blocked(states.shape[0]), plgpu.RefType()), return_type=())(
        Checkpointed(at, states.shape[0] // THREADS))(states, destination)


@dataclasses.dataclass(frozen=True)
class Checkpointed:
    """`checkpoint`'s body (`plgpu.inline_mgpu`'s): the lane owning state `at` (each thread holding
    `per_thread` of them) storing it to its ref. A form of its own type, so a launch holding it is keyed by
    its fields (`kept_lowerings`), not its identity."""

    at: int
    per_thread: int

    def __call__(self, ctx, values, ref) -> None:
        del ctx
        thread = native.warpgroup_thread()
        owner, pos = divmod(self.at, self.per_thread)
        with utils.when(arith.cmpi(arith.CmpIPredicate.eq, thread, arith.constant(thread.type, owner))):
            memref.store(vector.extract(values.registers.flat[0], [], [pos]), ref, [])


def linear_scan(decays: jax.Array, writes: jax.Array, carried: jax.Array, exchanged, *,
                reverse: bool = False, exclusive: bool = False,
                interpret: bool = False) -> tuple[jax.Array, jax.Array]:
    """`(states, last)`: each position's state of the recurrence `h_t = a_t h_{t-1} + b_t` over `decays`
    `a` and `writes` `b`, fp32 `[T]` in `blocked(T)`'s layout, from `carried`, the state before the first
    position, an fp32 scalar; `last`, the state past the block, a scalar too.
    `reverse` runs from the last position, `h_t = a_t h_{t+1} + b_t`; `exclusive` gives each position the
    state before it in the scan's order (`h_{t-1}`, or `h_{t+1}` reversed) rather than its own. `exchanged`
    is `scratch()`'s, which the warpgroup's threads meet on (a barrier) before and after they read it."""
    if interpret:
        return _interpreted(decays, writes, carried, reverse, exclusive)
    positions = decays.shape[0]
    layout, scalar = blocked(positions), plgpu.Layout.WG_SPLAT(())
    scanned: Callable[..., tuple[jax.Array, jax.Array]] = plgpu.inline_mgpu(
        arg_types=(layout, layout, scalar, plgpu.RefType()),
        return_type=(plgpu.ShapeDtypeStruct((positions,), jnp.dtype(jnp.float32), layout=layout),
                     plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.float32), layout=scalar)),
    )(Scanned(reverse, exclusive))
    return scanned(decays, writes, carried, exchanged)


@dataclasses.dataclass(frozen=True)
class Scanned:
    """`linear_scan`'s body (`plgpu.inline_mgpu`'s, `_scanned`), its direction and its exclusion its
    fields. A form of its own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not
    its identity."""

    reverse: bool
    exclusive: bool

    def __call__(self, ctx, a, b, h, ref):
        del ctx
        return _scanned(a, b, h, ref, self.reverse, self.exclusive)


def log_states(log_decays, writes, carried, exchanged, *, final_ref=None, exclusive=False, interpret=False):
    """Range-safe forward `linear_scan`'s states over per-token natural `log_decays` `g` (`a_t = exp(g_t)`):
    tracks compensated log decays `(g_hi, g_lo)` and a two-bucket write `(small, big)` scaled by `2^-16`
    above `2^110` so neither deep decays (`exp(-128)`) nor large cancelling writes (`-2^127 + 2^127 +
    2^127`) underflow or overflow across the block (row 7878). Where `final_ref` is given, the last thread
    stores the state past the block in that shared scalar, which the caller synchronizes on once before any
    thread reads it (`mosaic.synced`), not once per state dimension."""
    if interpret:
        states, last = _log_interpreted(log_decays, writes, carried, exclusive)
        if final_ref is not None:
            final_ref[()] = last
        return states
    positions = log_decays.shape[0]
    layout, scalar = blocked(positions), plgpu.Layout.WG_SPLAT(())
    refs = () if final_ref is None else (final_ref,)
    args = (layout, layout, scalar, plgpu.RefType(), *(plgpu.RefType() for _ in refs))
    returned = plgpu.ShapeDtypeStruct((positions,), jnp.dtype(jnp.float32), layout=layout)
    outlined = plgpu.inline_mgpu(arg_types=args, return_type=returned)(LogScanned(exclusive))
    return outlined(log_decays, writes, carried, exchanged, *refs)


@dataclasses.dataclass(frozen=True)
class LogScanned:
    """`log_states`' body (`plgpu.inline_mgpu`'s, `_log_scanned`), its exclusion its field, the shared
    scalar the state past the block is stored in its last operand where given. A form of its own type, so a
    launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    exclusive: bool

    def __call__(self, ctx, g, b, h, scratch, *dest):
        del ctx
        return _log_scanned(g, b, h, scratch, self.exclusive, last_to=dest)


BANKS = 32
"""Shared memory's banks, a 4-byte word each (`Multiprocessor.shared_bytes_per_clock`'s 128 bytes a
clock)."""
LINE = 128
"""An L1 cache line's bytes, four of global memory's 32-byte sectors (the CUDA C++ Best Practices Guide,
coalesced access to global memory): a warp whose threads' bytes fill a line in order takes its four sectors
and wastes none."""


def striped(positions: int) -> plgpu_core.SomeLayout:
    """The layout a block of `positions` takes across the threads: position `t + 128 i` thread `t`'s `i`-th,
    a warp's threads adjacent at each step, as a coalesced global access takes them."""
    return plgpu.Layout.WG_STRIDED((positions,), vec_size=1)


def exchange_scratch(positions: int):
    """The shared memory `to_striped` takes for a block of `positions`: a word each and one more each
    `BANKS`, so no two threads of a warp store or load the same bank at once (cub's padded BlockExchange)."""
    return plgpu.SMEM((positions + positions // BANKS,), jnp.float32)


def to_striped(values: jax.Array, staged) -> jax.Array:
    """`values`, fp32 `[T]` in `blocked(T)`'s layout, in `striped(T)`'s through `staged`
    (`exchange_scratch`): a thread's positions stored a word at a time, each `BANKS` words one more apart,
    and read back across the threads; unpadded, a thread's 64 bytes stored at once conflicted on 70% of
    an H100's shared stores (mamba1-scan-h100-7d3152837's ncu, 252M of 360M wavefronts)."""
    positions = values.shape[0]
    moved: Callable[..., jax.Array] = plgpu.inline_mgpu(
        arg_types=(blocked(positions), plgpu.RefType()),
        return_type=plgpu.ShapeDtypeStruct((positions,), jnp.dtype(jnp.float32), layout=striped(positions)),
    )(Striped())
    return moved(values, staged)


@dataclasses.dataclass(frozen=True)
class Striped:
    """`to_striped`'s body (`plgpu.inline_mgpu`'s, `_to_striped`). A form of its own type, so a launch
    holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, x, ref):
        del ctx
        return _to_striped(x, ref)


def _to_striped(x: fa.FragmentedArray, staged):
    """`to_striped` in Mosaic GPU's terms."""
    index = ir.IndexType.get()
    [vec] = x.registers.flat
    count = ir.VectorType(vec.type).shape[0]
    thread = arith.index_cast(index, native.warpgroup_thread())

    def padded(position):
        return arith.addi(position, arith.divui(position, arith.constant(index, BANKS)))

    first = arith.muli(thread, arith.constant(index, count))
    for i in range(count):
        position = arith.addi(first, arith.constant(index, i))
        memref.store(vector.extract(vec, [], [i]), staged, [padded(position)])
    utils.warpgroup_barrier()
    element = ir.VectorType.get((1,), ir.F32Type.get())
    registers = []
    for i in range(count):
        position = arith.addi(thread, arith.constant(index, i * THREADS))
        registers.append(vector.from_elements(element, [memref.load(staged, [padded(position)])]))
    utils.warpgroup_barrier()
    layout = fa.WGStridedFragLayout(shape=x.shape, vec_size=1)
    return fa.FragmentedArray(_registers=np.array(registers, dtype=object), _layout=layout, _is_signed=None)


def compensated_columns(pairs, running) -> None:
    """Each column of `pairs`, a plain fp32 shared tile `(2, rows, THREADS)` of compensated terms (each
    position's `(hi, lo)`), replaced by its running compensated sum down the rows
    (`precision.compensated_add`'s arithmetic: the his' TwoSum, then the pair's own over the dropped part and
    both los), from each column's running pair in `running` `(2, THREADS)` and left there for the next rows
    (a chunk's rows taken a block at a time, the sum's order its rows' own), a column a thread in its own
    registers, its loads and stores its own words (no two of a warp's in one bank), and the warpgroup met
    once when done. The terms staged, and the threads met, before: a Pallas store a row at a time met the
    warpgroup at each, much of a running prefix's warp time an emulated GH200's. Additions alone, so no
    multiply contracts into them."""
    plgpu.inline_mgpu(arg_types=(plgpu.RefType(),) * 2, return_type=())(CompensatedColumns())(pairs, running)


@dataclasses.dataclass(frozen=True)
class CompensatedColumns:
    """`compensated_columns`' body (`plgpu.inline_mgpu`'s, `_compensated_columns`). A form of its own type,
    so a launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, pairs, running) -> None:
        del ctx
        _compensated_columns(pairs, running)


def suffix_columns(terms) -> None:
    """Each column of `terms`, a plain fp32 shared tile `(rows + 1, columns)`, its rows' terms and then its
    starting sum, replaced row by row by its suffix sum, row `r` the start plus rows `r` to the last
    (`compensated_columns`' arithmetic, `_column_sums`: each term joined to a running compensated pair,
    `precision.renormalized_sum`, its rounded sum stored), a column a thread of the first `columns` (at most
    `THREADS`), its loads and stores its own words, and the warpgroup met once when done. Additions alone, so
    no multiply contracts into them."""
    assert terms.shape[1] <= THREADS, "a column a thread"
    plgpu.inline_mgpu(arg_types=(plgpu.RefType(),), return_type=())(SuffixColumns())(terms)


@dataclasses.dataclass(frozen=True)
class SuffixColumns:
    """`suffix_columns`' body (`plgpu.inline_mgpu`'s, `_suffix_columns`). A form of its own type, so a
    launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, ref) -> None:
        del ctx
        _suffix_columns(ref)


def _suffix_columns(ref) -> None:
    """`suffix_columns` in Mosaic GPU's terms."""
    index, i32, f32 = ir.IndexType.get(), ir.IntegerType.get_signless(32), ir.F32Type.get()
    rows, columns = (dim - extra for dim, extra in zip(ir.MemRefType(ref.type).shape, (1, 0), strict=True))
    thread = native.warpgroup_thread()
    column = arith.index_cast(index, thread)
    zero = native.Word(arith.constant(f32, 0.0))

    def at(row: int) -> list:
        return [arith.constant(index, row), column]

    with utils.when(arith.cmpi(arith.CmpIPredicate.ult, thread, arith.constant(i32, columns))):
        _column_sums(reversed(range(rows)), lambda row: (native.Word(memref.load(ref, at(row))), zero),
                     lambda row, pair: memref.store(pair[0].value, ref, at(row)),
                     (native.Word(memref.load(ref, at(rows))), zero))
    utils.warpgroup_barrier()


def _column_sums(rows, term, store, pair):
    """A thread's column's running compensated sum: `pair` joined to each of `rows`' terms (`term(row)`, a
    `(hi, lo)` of words) in their order by `precision.renormalized_sum`, each sum handed to `store(row,
    sum)`, the last returned: the running prefix's (`compensated_columns`, its terms pairs, both halves
    stored) and the decay gradient's suffix sums (`suffix_columns`, its terms one word, the sums' rounded
    halves stored, from the last row)."""
    for row in rows:
        pair = precision.renormalized_sum(pair, term(row))
        store(row, pair)
    return pair


def zeroed_columns(running) -> None:
    """Each column's running pair in `running`, a plain fp32 shared tile `(2, THREADS)`, set to zero, a column
    a thread in its own words (`compensated_columns`' starting pairs), the warpgroup met once when done."""
    plgpu.inline_mgpu(arg_types=(plgpu.RefType(),), return_type=())(ZeroedColumns())(running)


@dataclasses.dataclass(frozen=True)
class ZeroedColumns:
    """`zeroed_columns`' body (`plgpu.inline_mgpu`'s, `_zeroed_columns`). A form of its own type, so a
    launch holding it is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, ref) -> None:
        del ctx
        _zeroed_columns(ref)


def _zeroed_columns(running) -> None:
    """`zeroed_columns` in Mosaic GPU's terms."""
    index = ir.IndexType.get()
    column = arith.index_cast(index, native.warpgroup_thread())
    zero = arith.constant(ir.F32Type.get(), 0.0)
    for half in (0, 1):
        memref.store(zero, running, [arith.constant(index, half), column])
    utils.warpgroup_barrier()


def _compensated_columns(ref, running) -> None:
    """`compensated_columns` in Mosaic GPU's terms, each row's pair joined by `precision.renormalized_sum`,
    the arithmetic the interpreted scan's `compensated_add` runs."""
    index = ir.IndexType.get()
    rows = ir.MemRefType(ref.type).shape[1]
    column = arith.index_cast(index, native.warpgroup_thread())
    halves = [arith.constant(index, half) for half in (0, 1)]

    def pair_at(source, at: list) -> tuple[native.Word, native.Word]:
        hi, lo = (native.Word(memref.load(source, [half, *at])) for half in halves)
        return hi, lo

    def stored(target, at: list, pair) -> None:
        for half, value in zip(halves, pair, strict=True):
            memref.store(value.value, target, [half, *at])

    def at(row: int) -> list:
        return [arith.constant(index, row), column]

    pair = _column_sums(range(rows), lambda row: pair_at(ref, at(row)),
                        lambda row, pair: stored(ref, at(row), pair), pair_at(running, [column]))
    stored(running, [column], pair)
    utils.warpgroup_barrier()


def summed(values: jax.Array, exchanged, *, interpret: bool = False) -> jax.Array:
    """The sum of `values`, fp32 `[T]` in `blocked(T)`'s layout, a scalar (`FragmentedArray.reduce`), its
    warps' aggregates through `exchanged` (`scratch()`'s)."""
    positions = values.shape[0]
    if interpret:
        return _tree_summed(values)
    total: Callable[..., jax.Array] = plgpu.inline_mgpu(
        arg_types=(blocked(positions), plgpu.RefType()),
        return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.float32), layout=plgpu.Layout.WG_SPLAT(())),
    )(Summed())
    return total(values, exchanged)


@dataclasses.dataclass(frozen=True)
class Summed:
    """`summed`'s body (`plgpu.inline_mgpu`'s, `_summed`). A form of its own type, so a launch holding it
    is keyed by its fields (`kept_lowerings`), not its identity."""

    def __call__(self, ctx, x, ref):
        del ctx
        return _summed(x, ref)


def _stage_warps(values: Iterable[jax.Array], exchanged) -> int:
    """Stage each of `values` (fp32 `[T]`s in `blocked(T)`'s layout, taken one at a time) as its warps' sums
    at its row of `exchanged` (`together_scratch`), with no barrier; returns how many sums were staged."""
    count = 0
    for slot, value in enumerate(values):
        plgpu.inline_mgpu(arg_types=(blocked(value.shape[0]), plgpu.RefType()), return_type=())(
            WarpStaged(slot))(value, exchanged)
        count = slot + 1
    return count


def summed_together(values: Iterable[jax.Array], exchanged, *, interpret: bool = False
                    ) -> tuple[jax.Array, ...]:
    """The sums of each of `values` (fp32 `[T]`s in `blocked(T)`'s layout, taken one at a time: a generator's
    each staged before the next is made, none held beside the others), scalars, through one exchange: each
    warp's sum of each staged at its row of `exchanged` (`together_scratch`) as it is made, with no
    barrier, then the sums' totals (`StagedTotals`: a quad of lanes a sum, its warps' aggregates `(w0 + w1)
    + (w2 + w3)`, three barriers whatever their count). `summed` takes a barrier pair a sum: a row's every
    sum (an anchored read's two a source) three together. Interpreted, each in `summed`'s order
    (`_tree_summed`), the order the kernel sums in."""
    if interpret:
        return tuple(_tree_summed(each) for each in values)
    count = _stage_warps(values, exchanged)
    if not count:
        return ()
    scalar = plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.float32), layout=plgpu.Layout.WG_SPLAT(()))
    totals: Callable[..., tuple[jax.Array, ...]] = plgpu.inline_mgpu(
        arg_types=(plgpu.RefType(),), return_type=tuple(scalar for _ in range(count)))(StagedTotals(count))
    return totals(exchanged)


def store_summed_together(values: Iterable[jax.Array], exchanged, dest, row, tile, *,
                          interpret: bool = False) -> None:
    """`summed_together` writing each total straight to `dest[row, tile, slot]` (`StagedStored`): two
    barriers whatever their count and O(1) live registers per thread (each quad's first lane writes its sum
    directly to `dest` instead of broadcasting all `count` totals into every thread's registers)."""
    if interpret:
        for slot, value in enumerate(values):
            dest[row, tile, slot] = _tree_summed(value)
        return
    count = _stage_warps(values, exchanged)
    if not count:
        return
    scalar = plgpu.Layout.WG_SPLAT(())
    plgpu.inline_mgpu(arg_types=(plgpu.RefType(), plgpu.RefType(), scalar, scalar), return_type=())(
        StagedStored(count))(exchanged, dest, jnp.asarray(row, jnp.int32), jnp.asarray(tile, jnp.int32))


def _quad_totals(exchanged, count: int, dest, indices: Callable[[ir.Value], list[ir.Value]]) -> None:
    """One barrier past every warp's staging; each of `count` sums totalled by a quad of lanes, `QUADS` sums
    a round (each lane loading one warp's aggregate, the quad's butterfly adding `(w0 + w1) + (w2 + w3)`,
    its first lane storing the total to `dest` at `indices(slot)`). A partial last round's inactive quads
    take zeros through the butterfly and skip both the load and the store."""
    quads = THREADS // WARP
    utils.warpgroup_barrier()
    thread = native.warpgroup_thread()
    warp, first = arith.remui(thread, native.i32(quads)), arith.divui(thread, native.i32(quads))
    rounds, rest = divmod(count, QUADS)
    f32 = ir.F32Type.get()
    for round_ in range(rounds + bool(rest)):
        slot = arith.addi(first, native.i32(round_ * QUADS))
        lead = arith.cmpi(arith.CmpIPredicate.eq, warp, native.i32(0))
        if round_ < rounds:
            total = memref.load(exchanged, native.indexed(slot, warp))
        else:
            # A part round: a quad of a sum loads its aggregates, one past them zeros.
            active = arith.cmpi(arith.CmpIPredicate.ult, first, native.i32(rest))
            loaded = scf.IfOp(active, [f32], has_else=True)
            with ir.InsertionPoint(loaded.then_block):
                scf.YieldOp([memref.load(exchanged, native.indexed(slot, warp))])
            with ir.InsertionPoint(loaded.regions[1].blocks[0]):
                scf.YieldOp([arith.constant(f32, 0.0)])
            total = loaded.result
            lead = arith.andi(lead, active)
        total = arith.addf(total, utils.shfl_bfly(total, 1))
        total = arith.addf(total, utils.shfl_bfly(total, 2))
        branch = scf.IfOp(lead)
        with ir.InsertionPoint(branch.then_block):
            memref.store(total, dest, indices(slot))
            scf.YieldOp([])


@dataclasses.dataclass(frozen=True)
class WarpStaged:
    """`summed_together`'s staging of one sum (`plgpu.inline_mgpu`'s): each thread's positions summed in
    turn, its warp's lanes by their butterfly (`utils.warp_tree_reduce`), the warp's sum stored at its row
    `slot` of the exchange by one of its lanes (every lane holds it), with no barrier."""

    slot: int

    def __call__(self, ctx, array, exchanged) -> None:
        del ctx
        [held] = array.registers.flat
        own = vector.extract(held, [], [0])
        for position in range(1, ir.VectorType(held.type).shape[0]):
            own = arith.addf(own, vector.extract(held, [], [position]))
        warp = arith.divui(native.warpgroup_thread(), native.i32(WARP))
        total = utils.warp_tree_reduce(own, arith.addf, WARP)
        with utils.single_thread(utils.ThreadSubset.WARP):
            memref.store(total, exchanged, native.indexed(self.slot, warp))


@dataclasses.dataclass(frozen=True)
class StagedTotals:
    """`summed_together`'s totals of its `count` staged sums (`plgpu.inline_mgpu`'s): `_quad_totals` writes
    each total over its first warp's aggregate in `exchanged`, one barrier past the totals, each read once by
    every thread, and one barrier before the exchange is staged again."""

    count: int

    def __call__(self, ctx, exchanged) -> tuple[fa.FragmentedArray, ...]:
        del ctx
        _quad_totals(exchanged, self.count, exchanged, lambda slot: native.indexed(slot, native.i32(0)))
        utils.warpgroup_barrier()
        totals = tuple(fa.FragmentedArray.splat(memref.load(exchanged, native.indexed(slot, 0)), (),
                                                is_signed=None) for slot in range(self.count))
        utils.warpgroup_barrier()
        return totals


@dataclasses.dataclass(frozen=True)
class StagedStored:
    """`store_summed_together`'s totals of its `count` staged sums (`plgpu.inline_mgpu`'s): `_quad_totals`
    stores each total directly to `dest[row, tile, slot]`, followed by one barrier before `exchanged` is
    staged again (two barriers total, zero extra live scalar registers)."""

    count: int

    def __call__(self, ctx, exchanged, dest, row, tile) -> None:
        del ctx
        row_i, tile_i = row.registers.item(), tile.registers.item()
        _quad_totals(exchanged, self.count, dest, lambda slot: native.indexed(row_i, tile_i, slot))
        utils.warpgroup_barrier()


def grouped_summed(values: jax.Array, group: int, *, interpret: bool = False) -> jax.Array:
    """Each position's group's sum, fp32 `[T]` in `blocked(T)`'s layout: positions `group` consecutive
    threads hold (`group` a power of two, a warp's at most) summed apart, a thread's own positions in its
    registers and its group's by butterfly shuffles (`utils.warp_tree_reduce`), every position of a group
    its group's sum (a short conv's heads, a vector of channels a thread)."""
    positions = values.shape[0]
    if interpret:
        span = positions // THREADS * group
        return jnp.repeat(values.reshape(-1, span).sum(axis=1), span)
    layout = blocked(positions)
    total: Callable[..., jax.Array] = plgpu.inline_mgpu(
        arg_types=(layout,), return_type=plgpu.ShapeDtypeStruct((positions,), jnp.dtype(jnp.float32),
                                                                layout=layout),
    )(GroupedSummed(group))
    return total(values)


@dataclasses.dataclass(frozen=True)
class GroupedSummed:
    """`grouped_summed`'s body (`plgpu.inline_mgpu`'s, `_grouped_summed`), its group's threads its field. A
    form of its own type, so a launch holding it is keyed by its fields (`kept_lowerings`), not its
    identity."""

    group: int

    def __call__(self, ctx, x):
        del ctx
        return _grouped_summed(x, self.group)


def _grouped_summed(x: fa.FragmentedArray, group: int):
    """`grouped_summed` in Mosaic GPU's terms."""
    [vec] = x.registers.flat
    count = ir.VectorType(vec.type).shape[0]
    own = vector.extract(vec, [], [0])
    for i in range(1, count):
        own = arith.addf(own, vector.extract(vec, [], [i]))
    total = utils.warp_tree_reduce(own, arith.addf, group)
    spread = vector.broadcast(vec.type, total)
    return fa.FragmentedArray(_registers=np.array([spread], dtype=object).reshape(x.registers.shape),
                              _layout=x.layout, _is_signed=None)


def inverse_norm(values: jax.Array, eps: float, exchanged, *, group: int | None = None,
                 interpret: bool = False) -> jax.Array:
    """`1 / sqrt(sum(values^2) + eps)` of a block's `values` (`summed`'s), the l2 norm's scale, its root and
    quotient each rounded once (rsqrt's approximation is 2 ulp off): the decode step's queries and keys
    and the short conv's heads alike; with a `group`, each group's of threads apart (`grouped_summed`)."""
    if group is not None:
        return 1.0 / jnp.sqrt(grouped_summed(values * values, group, interpret=interpret) + eps)
    return 1.0 / jnp.sqrt(summed(values * values, exchanged, interpret=interpret) + eps)


def _tree_summed(values: jax.Array) -> jax.Array:
    """`summed` interpreted in the order the kernel reduces (`_summed`, Mosaic GPU's
    `FragmentedArray.reduce`): each thread's positions in turn (its one register, `blocked`'s vector), a
    warp's lanes by its butterfly from stride 1 up (each lane with its neighbour first), then the warps'
    aggregates in pairs, `(w0 + w1) + (w2 + w3)`. XLA's own reduction of a block summed its positions in
    order, a thousand roundings where the kernel takes a few dozen: the selective scan's skip gradient, its
    every token's product exact, 1.501 times the portable scan's distance from float64 once the portable math
    summed its skip blocked (`precision.broadcast_summed`, JAX 0.12.1.post6 pin's 5d53963ac7)."""
    held = values.reshape(THREADS, -1)
    lanes = functools.reduce(operator.add, (held[:, i] for i in range(held.shape[1])))
    lanes = lanes.reshape(THREADS // WARP, WARP)
    while lanes.shape[1] > 1:
        lanes = lanes[:, 0::2] + lanes[:, 1::2]
    warps = lanes[:, 0]
    return (warps[0] + warps[1]) + (warps[2] + warps[3])


def _summed(x: fa.FragmentedArray, exchanged):
    """`summed` in Mosaic GPU's terms: the array's own reduction, its warps' aggregates through a row of
    `exchanged`."""
    return x.reduce("add", 0, utils.memref_slice(exchanged, 0))


def _interpreted(decays, writes, carried, reverse: bool, exclusive: bool):
    """`linear_scan`'s states by XLA's associative scan."""
    def combined(first, then):
        return first[0] * then[0], then[0] * first[1] + then[1]

    a, b = lax.associative_scan(combined, (decays, writes), reverse=reverse)
    states = a * carried + b
    last = states[0] if reverse else states[-1]
    if exclusive:
        # Each position's state the one before it in the scan's order, the carried state's at its first.
        before = jnp.reshape(carried, (1,)).astype(states.dtype)
        states = (jnp.concatenate([states[1:], before]) if reverse
                  else jnp.concatenate([before, states[:-1]]))
    return states, last


def _fused(x, y, z):
    """`x y + z` rounded once (`math.fma`, the hardware's FFMA): the scan's every join and apply, where a
    multiply rounded apart from its add issued two instructions (an A100's selective backward's multiplies
    and adds apart outnumbering mamba_ssm's, its fused ones fewer)."""
    return mlir_math.fma(x, y, z)


def _pair(first, then):
    """Two pairs `(a, b)` combined, `first`'s positions before `then`'s in the scan's order."""
    return arith.mulf(first[0], then[0]), _fused(then[0], first[1], then[1])


def _shuffled(pair, distance: int, reverse: bool):
    """`pair` from the lane `distance` before this one in the scan's order (its own where none is)."""
    i32 = ir.IntegerType.get_signless(32)
    # A shuffle down clamps at the warp's last lane, one up at its first (CUDA's __shfl_down_sync's and
    # __shfl_up_sync's operands at a warp's width).
    kind, clamp = (nvvm.ShflKind.down, WARP - 1) if reverse else (nvvm.ShflKind.up, 0)
    mask, offset, bound = (arith.constant(i32, value) for value in (0xFFFFFFFF, distance, clamp))
    return tuple(nvvm.shfl_sync(mask, value, offset, bound, kind) for value in pair)


def _warpgroup_prefix(thread_total: tuple, exchanged, *, combine, identity: tuple, reverse: bool = False,
                      rebase=None, cross=None, settled: bool = False):
    """Shared warpgroup-wide exclusive prefix exchange over `thread_total` (warp shuffles + shared-memory
    warp exchange across 4 warps). Returns `(before_thread, whole_block, thread)`."""
    i32, index = ir.IntegerType.get_signless(32), ir.IndexType.get()
    thread = native.warpgroup_thread()
    lane = arith.remui(thread, arith.constant(i32, WARP))
    order_lane = arith.subi(arith.constant(i32, WARP - 1), lane) if reverse else lane
    warp_total = thread_total
    for distance in (1, 2, 4, 8, 16):
        before = _shuffled(warp_total, distance, reverse=reverse)
        has = arith.cmpi(arith.CmpIPredicate.uge, order_lane, arith.constant(i32, distance))
        joined = combine(before, warp_total)
        warp_total = tuple(arith.select(has, j, w) for j, w in zip(joined, warp_total, strict=True))
    shifted = _shuffled(warp_total, 1, reverse=reverse)
    first_lane = arith.cmpi(arith.CmpIPredicate.eq, order_lane, arith.constant(i32, 0))
    within = tuple(arith.select(first_lane, ident, s) for ident, s in zip(identity, shifted, strict=True))
    warp = arith.divui(thread, arith.constant(i32, WARP))
    warps = THREADS // WARP
    order_warp = arith.subi(arith.constant(i32, warps - 1), warp) if reverse else warp
    # In the dedicated float2 path the preceding state's exchange ends with the read barrier.
    if not settled:
        utils.warpgroup_barrier()
    last_lane = arith.cmpi(arith.CmpIPredicate.eq, order_lane, arith.constant(i32, WARP - 1))
    column = arith.index_cast(index, order_warp)
    with utils.when(last_lane):
        for row, value in enumerate(warp_total if rebase is None else rebase(warp_total)):
            memref.store(value, exchanged, [arith.constant(index, row), column])
    utils.warpgroup_barrier()
    before_warp, total = identity, identity
    width = len(identity)
    # The warps' summaries joined in the scan's order, each onto the prefix of those before it: a regrouping
    # (w0 + (w1 + w2), two shuffles) lost a write cancellation leaves to the warps after it, which the joined
    # small bucket's one rounding drops (+2^26, -2^26 and +1 a warp apart summed to 0).
    for w in range(warps):
        aggregate = tuple(memref.load(exchanged, [arith.constant(index, row), arith.constant(index, w)])
                          for row in range(width))
        earlier = arith.cmpi(arith.CmpIPredicate.ult, arith.constant(i32, w), order_warp)
        joined = (combine if cross is None else cross)(before_warp, aggregate)
        before_warp = tuple(arith.select(earlier, j, p) for j, p in zip(joined, before_warp, strict=True))
        total = (combine if cross is None else cross)(total, aggregate)
    utils.warpgroup_barrier()
    across = combine if cross is None else cross
    return across(before_warp, within if rebase is None else rebase(within)), total, thread


def _scanned(a: fa.FragmentedArray, b: fa.FragmentedArray, carried: fa.FragmentedArray, exchanged,
             reverse: bool, exclusive: bool):
    """`linear_scan` in Mosaic GPU's terms: a thread's positions in its registers, its warp's by shuffles,
    the warpgroup's warps through `exchanged`."""
    f32 = ir.F32Type.get()
    [a_vector], [b_vector] = a.registers.flat, b.registers.flat
    count = ir.VectorType(a_vector.type).shape[0]
    order = range(count - 1, -1, -1) if reverse else range(count)
    one, zero = arith.constant(f32, 1.0), arith.constant(f32, 0.0)

    def element(vec, i):
        return vector.extract(vec, [], [i])

    running, pairs = (one, zero), {}
    for i in order:
        through = _pair(running, (element(a_vector, i), element(b_vector, i)))
        pairs[i] = running if exclusive else through
        running = through
    prefix, total, _ = _warpgroup_prefix(running, exchanged, combine=_pair, identity=(one, zero),
                                         reverse=reverse)
    [h] = carried.registers.flat
    entering = _fused(prefix[0], h, prefix[1])
    states = [_fused(pairs[i][0], entering, pairs[i][1]) for i in range(count)]
    registers = a.registers.copy()
    registers.flat[0] = vector.from_elements(a_vector.type, states)
    last = _fused(total[0], h, total[1])
    return (fa.FragmentedArray(_registers=registers, _layout=a.layout, _is_signed=None),
            fa.FragmentedArray.splat(last, ()))


_LOG_DEEP = -80.0
_LOG_CUTOFF = -220.0
_LOG_FLOOR = -1e9
_BIG_THRESHOLD = float(np.float32(2.0 ** 110))
_BIG_SCALED = float(np.float32(2.0 ** 94))
_BIG_DOWN = float(np.float32(2.0 ** -16))
_BIG_UP = float(np.float32(2.0 ** 16))


def _split_big_jax(value: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Split `value` into `(small, big * 2^-16)` so up to 2048 writes of `+-FLT_MAX` never overflow."""
    is_big = jnp.abs(value) > jnp.float32(_BIG_THRESHOLD)
    return (jnp.where(is_big, jnp.float32(0.0), value),
            jnp.where(is_big, value * jnp.float32(_BIG_DOWN), jnp.float32(0.0)))


def _normalize_pair_jax(small: jax.Array, big: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Keep `(small, big * 2^-16)` canonical (`small == 0` or `big == 0`, `|small| <= 2^110`) so opposing
    buckets cancel immediately instead of hiding a cancellation from later writes."""
    zero = jnp.float32(0.0)
    big_active = jnp.abs(big) > jnp.float32(_BIG_SCALED)
    scaled = big + small * jnp.float32(_BIG_DOWN)
    scaled_stays = jnp.abs(scaled) > jnp.float32(_BIG_SCALED)
    plain = small + big * jnp.float32(_BIG_UP)
    plain_big = jnp.abs(plain) > jnp.float32(_BIG_THRESHOLD)
    s_big = jnp.where(scaled_stays, zero, scaled * jnp.float32(_BIG_UP))
    b_big = jnp.where(scaled_stays, scaled, zero)
    s_plain = jnp.where(plain_big, zero, plain)
    b_plain = jnp.where(plain_big, plain * jnp.float32(_BIG_DOWN), zero)
    return jnp.where(big_active, s_big, s_plain), jnp.where(big_active, b_big, b_plain)


def _recombine_jax(small: jax.Array, big: jax.Array) -> jax.Array:
    """Read the canonical live state (at most one bucket is nonzero)."""
    return small + big * jnp.float32(_BIG_UP)


def _log_add_jax(first: tuple[jax.Array, jax.Array], then: tuple[jax.Array, jax.Array]):
    """Knuth TwoSum of two compensated log-decay pairs `(hi, lo)`, clamped at `_LOG_FLOOR`."""
    total = first[0] + then[0]
    delta = total - first[0]
    err = (first[0] - (total - delta)) + (then[0] - delta)
    lo = first[1] + then[1] + err
    at_floor = total <= _LOG_FLOOR
    return jnp.where(at_floor, jnp.float32(_LOG_FLOOR), total), jnp.where(at_floor, jnp.float32(0.0), lo)


def _log_apply_pair_jax(small: jax.Array, big: jax.Array, log_d: tuple[jax.Array, jax.Array],
                        add_s: jax.Array, add_b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Range-safe `(small, big) * exp(g_hi + g_lo) + (add_s, add_b)` sharing one `exp`."""
    g_hi, g_lo = log_d
    deep = g_hi < _LOG_DEEP
    cut = g_hi <= _LOG_CUTOFF
    arg = jnp.where(deep, g_hi * jnp.float32(0.25), g_hi)
    s = jnp.exp(jnp.where(cut, jnp.float32(0.0), arg))
    s_part = jnp.where(deep, (((small * s) * s) * s) * s, small * s)
    b_deep = ((((big * s) * s) * jnp.float32(_BIG_UP)) * s) * s
    b_plain = big * s
    s_part = jnp.where(deep, s_part + b_deep, s_part)
    s_out = jnp.where(cut, add_s, (s_part + s_part * g_lo) + add_s)
    b_out = jnp.where(cut | deep, add_b, (b_plain + b_plain * g_lo) + add_b)
    # An affine prefix has no entering state yet. Keep the two scales separate until it does.
    return s_out, b_out


def _warp_write_jax(s, b):
    """Rebase the two warp-summary buckets with an error-free sum. Keep the low word in
    unscaled coordinates: unlike live-state rounding it can still meet an opposing carry.
    """
    down = s * jnp.float32(_BIG_DOWN)
    total = b + down
    delta = total - b
    residual = ((b - (total - delta)) + (down - delta)) * jnp.float32(_BIG_UP)
    can_scale = (b != 0) & (down * jnp.float32(_BIG_UP) == s)
    return jnp.where(can_scale, residual, s), jnp.where(can_scale, total, b)


def _log_interpreted(log_decays: jax.Array, writes: jax.Array, carried: jax.Array, exclusive: bool):
    """Range-safe forward scan in XLA matching `_log_scanned`'s thread-prefix and sequential replay."""
    g = jnp.where(log_decays <= _LOG_FLOOR, jnp.float32(_LOG_FLOOR), log_decays)
    positions = g.shape[0]
    count = positions // THREADS
    g_t = g.reshape(THREADS, count)
    w_s, w_b = _split_big_jax(writes.reshape(THREADS, count))
    zero_t = jnp.zeros((THREADS,), jnp.float32)

    def combined(first, then):
        g_sum = _log_add_jax(first[0], then[0])
        s_out, b_out = _log_apply_pair_jax(first[1], first[2], then[0], then[1], then[2])
        return g_sum, s_out, b_out

    g_hi, g_lo, s_run, h_run = zero_t, zero_t, zero_t, zero_t
    for i in range(count):
        (g_hi, g_lo), s_run, h_run = combined(((g_hi, g_lo), s_run, h_run),
                                              ((g_t[:, i], zero_t), w_s[:, i], w_b[:, i]))
    per_warp = jax.tree.map(lambda x: x.reshape(-1, WARP), ((g_hi, g_lo), s_run, h_run))
    inside = lax.associative_scan(combined, per_warp, axis=1)
    within = jax.tree.map(lambda x: jnp.pad(x[:, :-1], ((0, 0), (1, 0))), inside)

    def rebased(summary):
        logs, s, b = summary
        return logs, *_warp_write_jax(s, b)

    totals = jax.tree.map(lambda x: x[:, -1], inside)
    zero = jnp.zeros((), jnp.float32)

    def across(first, then):
        # Retain the roundoff of adding the *two high words*, not just of re-bucketing their sum.
        s, b = _log_apply_pair_jax(first[1], first[2], then[0], zero, zero)
        total = b + then[2]
        delta = total - b
        error = (b - (total - delta)) + (then[2] - delta)
        small = (s + then[1]) + error * jnp.float32(_BIG_UP)
        return rebased((_log_add_jax(first[0], then[0]), small, total))

    def crossing(prefix, warp):
        # The warps joined in order, as the kernel's `_warpgroup_prefix` joins them.
        return across(prefix, rebased(warp)), prefix

    _, before = lax.scan(crossing, ((zero, zero), zero, zero), totals)
    whole = across(jax.tree.map(lambda x: x[:, None], before), rebased(within))
    (ex_hi, ex_lo), ex_s, ex_b = jax.tree.map(jnp.ravel, whole)
    h0_s, h0_b = _split_big_jax(jnp.broadcast_to(jnp.asarray(carried, jnp.float32), (THREADS,)))
    s_state, h_state = _normalize_pair_jax(*_log_apply_pair_jax(h0_s, h0_b, (ex_hi, ex_lo), ex_s, ex_b))
    steps = []
    for i in range(count):
        if exclusive:
            steps.append(_recombine_jax(s_state, h_state))
        s_state, h_state = _normalize_pair_jax(*_log_apply_pair_jax(
            s_state, h_state, (g_t[:, i], zero_t), w_s[:, i], w_b[:, i]))
        if not exclusive:
            steps.append(_recombine_jax(s_state, h_state))
    states = jnp.stack(steps, axis=1).reshape(positions)
    last = _recombine_jax(s_state[-1], h_state[-1]) if exclusive else states[-1]
    return states, last


def _split_big_mlir(value):
    """Split `value` into `(small, big * 2^-16)` in Mosaic GPU MLIR."""
    f32 = ir.F32Type.get()
    zero = arith.constant(f32, 0.0)
    is_big = arith.cmpf(arith.CmpFPredicate.OGT, mlir_math.absf(value), arith.constant(f32, _BIG_THRESHOLD))
    down = arith.mulf(value, arith.constant(f32, _BIG_DOWN))
    return arith.select(is_big, zero, value), arith.select(is_big, down, zero)


def _normalize_pair_mlir(small, big):
    """Keep `(small, big * 2^-16)` canonical in Mosaic GPU MLIR (`_normalize_pair_jax`)."""
    f32 = ir.F32Type.get()
    zero = arith.constant(f32, 0.0)
    up, down = arith.constant(f32, _BIG_UP), arith.constant(f32, _BIG_DOWN)
    t_big, t_small = arith.constant(f32, _BIG_SCALED), arith.constant(f32, _BIG_THRESHOLD)
    big_active = arith.cmpf(arith.CmpFPredicate.OGT, mlir_math.absf(big), t_big)
    scaled = arith.addf(big, arith.mulf(small, down))
    scaled_stays = arith.cmpf(arith.CmpFPredicate.OGT, mlir_math.absf(scaled), t_big)
    plain = arith.addf(small, arith.mulf(big, up))
    plain_big = arith.cmpf(arith.CmpFPredicate.OGT, mlir_math.absf(plain), t_small)
    s_big = arith.select(scaled_stays, zero, arith.mulf(scaled, up))
    b_big = arith.select(scaled_stays, scaled, zero)
    s_plain = arith.select(plain_big, zero, plain)
    b_plain = arith.select(plain_big, arith.mulf(plain, down), zero)
    return arith.select(big_active, s_big, s_plain), arith.select(big_active, b_big, b_plain)


def _recombine_mlir(small, big):
    """Read the canonical live state in Mosaic GPU MLIR."""
    return arith.addf(small, arith.mulf(big, arith.constant(ir.F32Type.get(), _BIG_UP)))


def _log_add_mlir(a_hi, a_lo, b_hi, b_lo):
    """Knuth TwoSum of two compensated log-decay pairs in Mosaic GPU MLIR, clamped at `_LOG_FLOOR`."""
    f32 = ir.F32Type.get()
    floor = arith.constant(f32, _LOG_FLOOR)
    zero = arith.constant(f32, 0.0)
    total = arith.addf(a_hi, b_hi)
    delta = arith.subf(total, a_hi)
    err = arith.addf(arith.subf(a_hi, arith.subf(total, delta)), arith.subf(b_hi, delta))
    lo = arith.addf(arith.addf(a_lo, b_lo), err)
    at_floor = arith.cmpf(arith.CmpFPredicate.OLE, total, floor)
    return arith.select(at_floor, floor, total), arith.select(at_floor, zero, lo)


def _log_apply_pair_mlir(small, big, g_hi, g_lo, add_s, add_b):
    """Range-safe `(small, big) * exp(g_hi + g_lo) + (add_s, add_b)` in Mosaic GPU MLIR."""
    f32 = ir.F32Type.get()
    is_deep = arith.cmpf(arith.CmpFPredicate.OLT, g_hi, arith.constant(f32, _LOG_DEEP))
    is_cut = arith.cmpf(arith.CmpFPredicate.OLE, g_hi, arith.constant(f32, _LOG_CUTOFF))
    arg = arith.select(is_deep, arith.mulf(g_hi, arith.constant(f32, 0.25)), g_hi)
    s = mlir_math.exp(arith.select(is_cut, arith.constant(f32, 0.0), arg))
    s1 = arith.mulf(small, s)
    s4 = arith.mulf(arith.mulf(arith.mulf(s1, s), s), s)
    b1 = arith.mulf(big, s)
    b2 = arith.mulf(b1, s)
    b_up = arith.mulf(b2, arith.constant(f32, _BIG_UP))
    b4 = arith.mulf(arith.mulf(b_up, s), s)
    s_part = arith.select(is_deep, arith.addf(s4, b4), s1)
    s_out = arith.select(is_cut, add_s, arith.addf(_fused(s_part, g_lo, s_part), add_s))
    b_out = arith.select(arith.ori(is_cut, is_deep), add_b, arith.addf(_fused(b1, g_lo, b1), add_b))
    return s_out, b_out


def _log_pair(first, then):
    """Combine `(g_hi, g_lo, small, big)` 4-tuples in scan order (`first` before `then`)."""
    g_hi, g_lo = _log_add_mlir(first[0], first[1], then[0], then[1])
    s_out, b_out = _log_apply_pair_mlir(first[2], first[3], then[0], then[1], then[2], then[3])
    return g_hi, g_lo, s_out, b_out


def _warp_write_mlir(summary):
    hi, lo, small, big = summary
    f32 = ir.F32Type.get()
    up, down = arith.constant(f32, _BIG_UP), arith.constant(f32, _BIG_DOWN)
    scaled = arith.mulf(small, down)
    total = arith.addf(big, scaled)
    delta = arith.subf(total, big)
    error = arith.addf(arith.subf(big, arith.subf(total, delta)), arith.subf(scaled, delta))
    exact = arith.andi(arith.cmpf(arith.CmpFPredicate.ONE, big, arith.constant(f32, 0.)),
                       arith.cmpf(arith.CmpFPredicate.OEQ, arith.mulf(scaled, up), small))
    return hi, lo, arith.select(exact, arith.mulf(error, up), small), arith.select(exact, total, big)


def _cross_warp_pair(first, then):
    f32 = ir.F32Type.get()
    zero = arith.constant(f32, 0.)
    s, b = _log_apply_pair_mlir(first[2], first[3], then[0], then[1], zero, zero)
    total = arith.addf(b, then[3])
    delta = arith.subf(total, b)
    error = arith.addf(arith.subf(b, arith.subf(total, delta)), arith.subf(then[3], delta))
    small = _fused(error, arith.constant(f32, _BIG_UP), arith.addf(s, then[2]))
    return _warp_write_mlir((*_log_add_mlir(first[0], first[1], then[0], then[1]), small, total))


def _log_scanned(g: fa.FragmentedArray, b: fa.FragmentedArray, carried: fa.FragmentedArray, exchanged,
                 exclusive: bool, *, last_to=()):
    """`log_states` in Mosaic GPU's terms: sums compensated log decays and two-bucket writes across
    `_warpgroup_prefix` and steps each thread's own positions in the same range-safe two-bucket arithmetic."""
    f32, i32 = ir.F32Type.get(), ir.IntegerType.get_signless(32)
    [g_vector], [b_vector] = g.registers.flat, b.registers.flat
    count = ir.VectorType(g_vector.type).shape[0]
    zero = arith.constant(f32, 0.0)
    floor = arith.constant(f32, _LOG_FLOOR)

    def element(vec, i):
        return vector.extract(vec, [], [i])

    def clamped_log(g_i):
        at_floor = arith.cmpf(arith.CmpFPredicate.OLE, g_i, floor)
        return arith.select(at_floor, floor, g_i)

    def token_step(s_cur, h_cur, g_i, b_i):
        b_s, b_h = _split_big_mlir(b_i)
        return _normalize_pair_mlir(*_log_apply_pair_mlir(s_cur, h_cur, clamped_log(g_i), zero, b_s, b_h))

    g_hi, g_lo, s_run, h_run = zero, zero, zero, zero
    for i in range(count):
        g_eff = clamped_log(element(g_vector, i))
        b_s, b_h = _split_big_mlir(element(b_vector, i))
        g_hi, g_lo, s_run, h_run = _log_pair((g_hi, g_lo, s_run, h_run), (g_eff, zero, b_s, b_h))
    prefix, _, thread = _warpgroup_prefix((g_hi, g_lo, s_run, h_run), exchanged, combine=_log_pair,
                                          identity=(zero, zero, zero, zero), rebase=_warp_write_mlir,
                                          cross=_cross_warp_pair)
    [h0] = carried.registers.flat
    h0_s, h0_b = _split_big_mlir(h0)
    s_state, h_state = _normalize_pair_mlir(*_log_apply_pair_mlir(h0_s, h0_b, *prefix))
    states = []
    for i in range(count):
        if exclusive:
            states.append(_recombine_mlir(s_state, h_state))
        s_state, h_state = token_step(s_state, h_state, element(g_vector, i), element(b_vector, i))
        if not exclusive:
            states.append(_recombine_mlir(s_state, h_state))
    registers = g.registers.copy()
    registers.flat[0] = vector.from_elements(g_vector.type, states)
    scanned = fa.FragmentedArray(_registers=registers, _layout=g.layout, _is_signed=None)
    if not last_to:
        return scanned
    final_state = _recombine_mlir(s_state, h_state) if exclusive else states[-1]
    last_thread = arith.cmpi(arith.CmpIPredicate.eq, thread, arith.constant(i32, THREADS - 1))
    with utils.when(last_thread):
        memref.store(final_state, last_to[0], [])
    return scanned
