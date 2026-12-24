"""Whether a compiled program fits its devices: the bytes it places, as its executable states them
(`admission`), against what each device's allocator has free, as XLA's pool hands it out (`spare_bytes`). A
training step's fit (`dew.training.memory`) and an admission's to a server (`dew.inference.serving`) read the
one arithmetic."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from dew._devices import gpu_free_bytes, is_gpu
from dew.telemetry.instrumentation import CompiledMemory


def admission(stats: CompiledMemory, held: int = 0, built: int = 0) -> tuple[int, int, int]:
    """A compiled program's terms as the allocator admits it (`admitted`): its resident bytes, its argument
    bytes less the `built` bytes of them its first call builds in place; the bytes placed beside its
    temporaries (`placed_beside`: its outputs that write over no donated argument and the `held` bytes kept
    outside it); and its temporaries, one allocation. A step's fit
    (`dew.training.memory.step_headroom`) and a GPU part's need (tests/model_flows.py's `need`)
    read it alike."""
    return stats.argument - built, placed_beside(stats, held), stats.temp


def placed_beside(stats: CompiledMemory, held: int) -> int:
    """The bytes a step's fit check places beside its temporaries (`dew.training.memory.step_headroom`): the
    allocations of its outputs that write over no donated argument, each in the allocator's granules
    (`CompiledMemory.placed`; their bytes, XLA's output less its aliased bytes, where the executable states no
    assignment), and the `held` bytes the loop keeps outside the step (copies, accumulators, a state the
    devices hold none of yet), what a refusal states beside them (`Probe.beside`)."""
    return (stats.output - stats.alias if stats.placed is None else stats.placed) + held


def workspace_share(headroom: int | None, terms: tuple[int, int, int] | None) -> float | None:
    """The share of what a compiled program places (`admission`'s bytes beside its temporaries, and those)
    that its devices have room for, from its `headroom` (`spare_bytes`): 1 where all of it, or where no device
    states its memory; None where a program short of room states none of its own."""
    if headroom is None or headroom >= 0:
        return 1.0
    moving = 0 if terms is None else terms[1] + terms[2]
    return max(0.0, (moving + headroom) / moving) if moving > 0 else None


def spare_bytes(devices: Sequence, memory: Sequence[Mapping[str, int]], beside: int,
                temporaries: int, *, placed: bool = True, ceiling: bool = False,
                grows: Sequence[int | None] | None = None) -> int | None:
    """The bytes the tightest of `devices` has to spare for a compiled program at a fixed reading of their
    allocators, `memory` (`dew._devices.device_memory`), None where one states none: the least, over
    `devices`, of two margins. XLA takes a step's temporaries in one allocation, after the bytes placed
    beside them (the outputs no donated argument holds, and what the loop keeps that the allocators do not
    hold yet: the batches, and a step's copies and window where no search built them, `Building.fits`), so
    the temporaries need one free block that large once those are placed wherever they may land
    (`placeable_beside`); with the temporaries they need the free bytes in all (`available`). A search that
    builds what its step builds before it runs reads where those landed (copies built after a reading took
    the one block the temporaries were admitted to by it). Where the state is not `placed` yet, placing it
    reshapes the blocks, so the free bytes in all judge the temporaries too. What a device holds for its
    programs' temporaries (`reserved`) they take first. What each device's pool can
    still take (`unclaimed`) is asked of its driver, but where the caller read it with `memory` (`grows`)."""
    if not stated(memory):
        return None
    if grows is None:
        grows = [None if ceiling else unclaimed(device, held)
                 for device, held in zip(devices, memory, strict=True)]
    margins = []
    for held, free in zip(memory, grows, strict=True):
        block = placeable_beside(held, free, beside) if placed else available(held, free)
        past = max(temporaries - reserved(held), 0)
        margins.append(min(block - past, available(held, free) - beside - past))
    return min(margins)


def stated(memory: Sequence[Mapping[str, int]]) -> bool:
    """Whether every device's `memory` (`device_memory`) states its limit and its use, which a fit check
    reads; a CPU's states none, so no step's headroom on it is known ahead of its run."""
    return all('bytes_limit' in m and 'bytes_in_use' in m for m in memory)


def reserved(memory: Mapping[str, int]) -> int:
    """The bytes a device holds for the temporaries of the programs it has loaded (`bytes_reserved`), beside
    those in use: under Rime's plugin one workspace, as large as the most any of them needs, that each takes
    its own from as it runs, one at a time. No array is placed there. None where its allocator states none,
    as XLA's pool, which takes a program's temporaries as it runs it."""
    return memory.get('bytes_reserved', 0)


def available(memory: Mapping[str, int], unclaimed: int | None = None) -> int:
    """Return the bytes a device's allocator can give in all, given the `memory` it reports: its free
    bytes but those it holds for its programs (`reserved`), those its pool holds free and those it can still
    take (`placeable`'s growth), in whatever blocks. A state the devices do not hold yet is judged by them
    (`Stepping.unplaced`): where it lands reshapes the free blocks, which the allocator's reading once it is
    placed says."""
    free = memory['bytes_limit'] - memory['bytes_in_use'] - reserved(memory)
    if 'pool_bytes' not in memory or unclaimed is None:
        return free
    return min(free, memory['pool_bytes'] - memory['bytes_in_use'] + unclaimed)


def unclaimed(device, memory: Mapping[str, int]) -> int | None:
    """Return the bytes free on a GPU whose pool grows (`gpu_free_bytes`), or None for any other device.

    That is the most a new region of the pool can take, whichever plugin runs the GPU: a limit read as it
    opened says nothing of what another process, or this one's other plugin, has taken since.
    """
    grows = memory.get('pool_bytes', memory['bytes_limit']) < memory['bytes_limit']
    return gpu_free_bytes(device.local_hardware_id) if grows and is_gpu(device.platform) else None


BFC_SPLIT = 128 << 20
"""The bytes past a request a BFC pool's free chunk must leave for the pool to split it, where it is under
twice the request (openxla/xla's tsl/framework/bfc_allocator.cc, `max_internal_fragmentation_bytes_`'s
default): a chunk short of both is handed out whole."""


def _splits(block: int, request: int) -> bool:
    """Whether a BFC pool gives a `request` its own bytes alone of the free `block` it takes it from, leaving
    the rest free, or hands it the whole block (`BFC_SPLIT`)."""
    return 2 * request <= block or block - request >= BFC_SPLIT


def _in_blocks(memory: Mapping[str, int]) -> bool:
    """Whether an allocator's free bytes lie in blocks, as XLA's BFC pool's do, which states its size and its
    largest free block. Of any other its free bytes are all there is to read: one that states no pool (a
    TPU's, cuda_async), or its pool and no block of it (CUDA's own pool under Rime's plugin, whose driver
    remaps what it holds free, and may still refuse an allocation they would hold: a refusal the caller
    meets)."""
    return 'pool_bytes' in memory and 'largest_free_block_bytes' in memory


def placeable_beside(memory: Mapping[str, int], unclaimed: int | None, beside: int) -> int:
    """The largest allocation a device can satisfy, its `memory` read, once `beside` bytes more are placed
    wherever its allocator may put them, a BFC pool's rules bounding where (`placeable`, none beside). A BFC
    pool takes each request from the smallest free chunk that holds it, and splits that chunk where it is
    at least twice the request or leaves `BFC_SPLIT` past it, else hands it out whole. Where the largest
    free block `L` is at least twice the bytes `B` beside, or leaves `BFC_SPLIT` past them, every request
    finds what `L` still holds twice its size or that much past it: each taken from `L` is charged its own
    bytes, `L - B` at least stays, and none grows the pool, whose growth `G` stays a block it can still
    give: `max(L - B, G)`. Otherwise one may take `L` whole (a chunk under twice a request charged under
    twice it) and grow the pool by regions it sizes apart from them, each a chunk charged as any other;
    what the growth leaves, `G - 2B` at least, lies in at most the last region's rest and the growth past
    it, so half of it is one block: `(G - 2B) / 2`. `B` is what the pool charges, each request rounded up to
    its allocation unit (`dew.distributed.placement.allocated_bytes`, as a step's held bytes count them)."""
    if not _in_blocks(memory):
        return available(memory, unclaimed) - beside
    free = memory['bytes_limit'] - memory['bytes_in_use'] - reserved(memory)
    largest = memory['largest_free_block_bytes']
    growth = memory['bytes_limit'] - memory['pool_bytes']
    if unclaimed is not None:
        growth = min(growth, unclaimed)
    if _splits(largest, beside):
        return min(free - beside, max(largest - beside, growth))
    return min(free - 2 * beside, (growth - min(2 * beside, growth)) // 2)


def placeable(memory: Mapping[str, int], unclaimed: int | None = None) -> int:
    """Return the largest allocation a device can satisfy, given the `memory` its allocator reports.

    That is the most a step's temporaries, and every buffer next to them, can
    take from one block (`Device.memory_stats`).

    XLA's GPU pool, its BFC allocator, reports its size (pool_bytes) and its
    largest free block. A pool that grows (XLA_PYTHON_CLIENT_PREALLOCATE=false) can
    also take a new block from the part of its limit it has not taken yet, up to
    the GPU's `unclaimed` free bytes. Of any other allocator its free bytes are
    all there is to read (`_in_blocks`).
    """
    return placeable_beside(memory, unclaimed, 0)


def placeable_in_turn(memory: Mapping[str, int], unclaimed: int | None, requests: Iterable[int]) -> bool:
    """Whether a device gives each of `requests`, its `memory` read, one after another: each from its largest
    free block while that holds it, less by the request or gone whole (`_splits`), else from the growth of its
    pool, or the free bytes of an allocator of no blocks, beside those that took of it before
    (`placeable_beside`). One the pool finds a smaller block for leaves the largest at least as large. Each is
    what the pool charges it (`dew.distributed.placement.allocated_bytes`)."""
    beside = 0
    largest, elsewhere = ((memory['largest_free_block_bytes'], {**memory, 'largest_free_block_bytes': 0})
                          if _in_blocks(memory) else (0, memory))
    for request in requests:
        if request <= largest:
            largest = largest - request if _splits(largest, request) else 0
        elif request <= placeable_beside(elsewhere, unclaimed, beside):
            beside += request
        else:
            return False
    return True
