"""Issue and multicast traffic of a global/shared copy, as Mosaic GPU lowers it on Hopper, and the ring slot
it lands in; a thread's shared-memory reads and writes, cp.async groups waited together, and TMA stores
waited on."""

import dataclasses
import functools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence

import jax
import numpy as np
from jax._src import core as jax_core
from jax._src.pallas import core as pallas_core
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.state import indexing, primitives as state, types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu.launch_context import CopyPartition, OOBFillMode

from dew.nn.kernels import multiprocessor
from dew.nn.kernels.templates.cost import Chain, Unpriced, Work, stored_bytes

ACCESSES = frozenset({state.get_p, gpu.load_p, state.swap_p, gpu.store_p})
"""A thread's reads of a ref into registers and its writes of one from them (`accessed`)."""

ACCESS_BYTES = 16
"""The most bytes one thread's shared-memory instruction moves: `ld.shared.v4`'s, `ldmatrix.x4`'s four
registers, `st.shared.v4`'s."""


@dataclasses.dataclass
class StoreGroups:
    """A warpgroup's TMA stores from shared to device memory in flight: each committed group's bytes in
    commit order, whether it reduces into its destination and the work the warpgroup issued since its commit
    (`groups`, `tailed`), and the bytes its stores since its last commit hold (`open`, `reduced`). A wait for
    all but its newest `n` groups (`plgpu.wait_smem_to_gmem`) waits out the rest on its path, each as its
    count prices it past the work issued since (`after`'s `waited`), whole or for their shared-memory reads
    alone alike (an H100 waits both out in one step)."""

    groups: list[tuple[float, bool, Work | None]] = dataclasses.field(default_factory=list)
    open: float = 0.0
    reduced: bool = False

    def stored(self, equation, copied: float) -> None:
        """A store's `copied` bytes held in its group (none where its predicate skips it, `emission`'s copy),
        its group closed where it commits one."""
        self.open += copied
        self.reduced |= equation.params.get("reduction_op") is not None
        if equation.params["commit_group"]:
            self.closed()

    def closed(self) -> None:
        # Its tail starts past the work of the equation closing it (the store's own copy, a commit).
        self.groups.append((self.open, self.reduced, None))
        self.open, self.reduced = 0.0, False

    def tailed(self, work: Work) -> None:
        """`work` issued past every group in flight, a group's own closing equation's none."""
        if self.groups:
            self.groups = [(held, reduced, Work() if tail is None else tail.then(work))
                           for held, reduced, tail in self.groups]

    def after(self, equation, waited: Callable[[float, bool, Work | None], Chain]) -> Chain | None:
        """The stores `equation` waits out, None where none: a commit's group closed; a wait's groups past its
        newest `n` drained, each as `waited(bytes, reduced, issued since its commit)` prices it."""
        if equation.primitive is gpu.commit_group_p:
            self.closed()
        if equation.primitive is not gpu.wait_smem_to_gmem_p:
            return None
        drained = self.groups[:max(0, len(self.groups) - equation.params["n"])]
        self.groups = self.groups[len(drained):]
        # A group of no bytes (its stores' predicates skipping them) waits out nothing.
        chains = [waited(held, reduced, tail) for held, reduced, tail in drained if held]
        return functools.reduce(Chain.then, chains) if chains else None

    def copied(self) -> "StoreGroups":
        """Its stores in flight, held apart: a conditional arm's start (`emission._Counting.cond`), a scan's
        count replayed (`scan_counts`)."""
        return StoreGroups(list(self.groups), self.open, self.reduced)

    def state(self) -> tuple:
        """Its stores in flight as a key states them (`scan_counts.key`): each group's bytes, reduction and
        work since its commit, and its open group's."""
        return tuple(self.groups), self.open, self.reduced

    @classmethod
    def joined(cls, arms: Sequence["StoreGroups"]) -> "StoreGroups":
        """A conditional's arms' stores in flight past it, oldest first as each arm holds them: each group the
        most bytes of any arm holding one there, reducing where any arm's does, past the work every arm
        holding one issued since alike (none where they differ), so a wait after it waits out the most any
        arm left (an arm storing a grouped GEMM's chunk under its own predicate, `stores.store_rows`, drained
        after it, `stores.staged`)."""
        held = max((len(arm.groups) for arm in arms), default=0)
        groups = []
        for at in range(held):
            holding = [arm.groups[at] for arm in arms if at < len(arm.groups)]
            tail = holding[0][2]
            groups.append((max(stored for stored, _, _ in holding), any(reduced for _, reduced, _ in holding),
                           tail if all(each == tail for _, _, each in holding) else Work()))
        return cls(groups, max((arm.open for arm in arms), default=0.0), any(arm.reduced for arm in arms))


def unreffed(aval) -> jax_core.ShapedArray:
    """A ref's value's aval (`AbstractRef.inner_aval`), a value's its own: an array's, shaped."""
    found = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else aval
    if not isinstance(found, jax_core.ShapedArray):
        raise Unpriced(f"a product or copy of no array: {found}")
    return found


@functools.lru_cache(maxsize=4096)
def transformed(aval, tree, leaves: tuple) -> jax_core.ShapedArray:
    """A ref's aval through its transforms (`tree` of `leaves`' avals, which alone decide it: walked once for
    them, as a count reads a product or copy at each place, trip and arm), applied in order by JAX's walk
    (`state_types.transform_type`), a ref union's member taken from the union first (`ExtractAliasedRef`)."""
    transforms = () if tree is None else tuple(jax.tree.unflatten(tree, leaves))
    if transforms and isinstance(transforms[0], pallas_core.ExtractAliasedRef):
        aval, transforms = transforms[0].transform_type(aval), transforms[1:]
    shaped = unreffed(aval)
    return unreffed(state_types.transform_type(transforms, shaped)) if transforms else shaped


def copied_bytes(equation) -> int:
    """A copy's bytes between memories: its shared-memory side's, as its transforms slice it; the operands
    after its source and destination are its barrier (`has_barrier`), then its source's and its destination's
    transforms' leaves."""
    params, avals = equation.params, tuple(variable.aval for variable in equation.invars)
    at = 2 + bool(params.get("has_barrier"))
    sources = params["src_transforms_treedef"].num_leaves
    leaves = {"src": avals[at:at + sources],
              "dst": avals[at + sources:at + sources + params["dst_transforms_treedef"].num_leaves]}
    side = "dst" if equation.primitive is gpu.copy_gmem_to_smem_p else "src"
    shaped = transformed(avals[side == "dst"], params[f"{side}_transforms_treedef"], leaves[side])
    return stored_bytes(shaped.shape, shaped.dtype)


def smem_to_tmem_bytes(equation) -> int:
    """A copy into tensor memory's shared-memory read bytes (`emission._TO_TENSOR_MEMORY`): its SMEM source's,
    as its transforms slice it (`smem_tree` leaves after `(smem_ref, tmem_ref)`, rows 9106, 9476)."""
    params, avals = equation.params, tuple(variable.aval for variable in equation.invars)
    smem_tree = params["smem_tree"]
    shaped = transformed(avals[0], smem_tree, avals[2:2 + smem_tree.num_leaves])
    return stored_bytes(shaped.shape, shaped.dtype)


def staged(ref: jax_core.Var) -> bool:
    """Whether `ref` is a ref in a block's shared memory (a GPU's `plgpu.SMEM`, a scratch's or a ring's)."""
    aval = ref.aval
    return isinstance(aval, state_types.AbstractRef) and aval.memory_space == gpu_core.SMEM


def accessed(equation, threads: int, used: Sequence[bool]) -> Work:
    """A read of a ref in shared memory into registers or a write out of them (`ACCESSES`), a swap both where
    the program reads its old value (`used`: whether past it each output is read; `ref[...] = value` reads
    it nowhere), over `threads` threads: each value's bytes through shared memory (an mma.sync operand's
    fragments as ldmatrix reads them, a relay's or an epilogue's stores), and each thread's instructions,
    `ACCESS_BYTES` of its share of a value at most an instruction (`Work.control`). A tensor core's reads of
    its operands are its products' own."""
    reading = equation.primitive in (state.get_p, gpu.load_p)
    moved = (*equation.outvars,) if reading else (equation.invars[1], *(
        var for var, read in zip(equation.outvars, used, strict=True) if read))
    sizes = [math.prod(var.aval.shape) * var.aval.dtype.itemsize for var in moved]
    return Work(shared_bytes=sum(sizes),
                control=sum(threads * math.ceil(size / threads / ACCESS_BYTES) for size in sizes))


def joined_groups(held: Chain | None, depth: int, copied: float) -> Chain:
    """The cp.async groups `held` (none where None) and one more, of `copied` bytes into a ring of `depth`
    slots, as one wait drains them: issued one after another, one copy's latency and their bytes, through
    the shallower ring; waited whole at one slot."""
    if held is not None:
        copied += held.copy_bytes + held.whole_copy_bytes
        depth = min(depth, held.stages)
    return (Chain(copies=1, copy_bytes=copied, stages=depth) if depth > 1
            else Chain(whole_copies=1, whole_copy_bytes=copied))


def multicast(equation, cluster: Mapping[str, int]) -> int:
    """The CTAs a copy into shared memory is multicast among: a collective load not partitioned (a ring's
    `multicast`, or one its leader tracks replicated), each CTA along its `collective_axes` loading its share
    of the block into every one's shared memory, as Mosaic GPU's launch context splits it
    (`LaunchContext._prepare_tma`), along the axes a count's `cluster` holds; 1 for any other copy (a
    partitioned one's destination each CTA's own part; a replicated one is multicast)."""
    params = equation.params
    if (equation.primitive is not gpu.copy_gmem_to_smem_p
            or isinstance(params.get("leader_tracked"), CopyPartition.PARTITIONED)):
        return 1
    axes = params.get("collective_axes") or ()
    return math.prod(cluster.get(axis, 1) for axis in ((axes,) if isinstance(axes, str) else axes))


def issued(equation, control: multiprocessor.Control, sharers: int, *, skipped: bool) -> float:
    """Attributable issue instructions per warp, not time on the copy engine. A multicast still issues
    one transfer per CTA. A store's implicit commit is unconditional; a separately committed group pays
    at its commit primitive. A load's expected-byte arrival is distinct from the consumer's wait.

    Only an ordinary tensor load adds the fork's opaque zero to its coordinates. Zero-fill or multicast
    rules out its contiguous bulk shortcut. Other OOB modes may or may not take that shortcut after
    layout inference; don't assign them tensor-coordinate work without proof. Gather and im2col have
    their own lowering, not that sequence. The actual descriptor, coordinate moves, issuing predicate,
    multicast mask and inferred synchronizations may be formed or shared after the jaxpr.
    """
    params = equation.params
    if equation.primitive is gpu.copy_smem_to_gmem_p:
        return int(not skipped) + int(params["commit_group"])
    if not params["has_barrier"]:
        return 0.0
    # A user predicate gates the transfer and its arrival, not the convergent opaque-zero asm.
    # A branch around the primitive instead never visits this site on the role that skips it.
    instructions = 0.0 if skipped else 1 + control.arrival
    if params["oob_mode"] not in (None, OOBFillMode.ZEROS) and sharers == 1:
        return instructions
    tree = params["src_transforms_treedef"]
    transforms = tree.unflatten(equation.invars[3:3 + tree.num_leaves])
    if all(isinstance(t, indexing.NDIndexer) and not t.int_indexer_shape for t in transforms):
        instructions += control.load_coordinates
    return instructions


def ring_depth(barrier: jax_core.Var) -> int:
    """The stages of the ring a copy lands in: the barriers of the array it arrives on (`barrier`, one a slot
    of a ring's), whose S - 1 slots ahead hide what of its copy a step outlasts; one where it arrives on a
    barrier of its own, a copy waited whole (`Chain.whole_copies`). Priced with none, every waited copy a ring
    hid read as waited whole (row 4123)."""
    return max(1, math.prod(getattr(barrier.aval, "shape", ()) or (1,)))


def ring_slots(equation) -> int:
    """The stages of the ring a copy into shared memory with no barrier lands in (cp.async, an sm80 walk's,
    `mosaic_sm80._ring`), `slot_ring` of its destination."""
    params = equation.params
    tree = params["dst_transforms_treedef"]
    start = 2 + params["src_transforms_treedef"].num_leaves
    return slot_ring(equation.invars[1].aval, tree.unflatten(equation.invars[start:start + tree.num_leaves]))


def slot_ring(destination, transforms: Sequence) -> int:
    """The stages of the ring a copy's `destination` (a shared-memory ref's aval) seen through `transforms`
    names one slot of: its leading axis where its first index takes one slot of it (a ring's `at[slot]`, past
    its staging's tiling and swizzle, which leave that axis), whose S - 1 slots ahead hide what of its copy a
    step outlasts; one for any other destination, a copy waited whole (`Chain.whole_copies`)."""
    first = next((transform for transform in transforms if isinstance(transform, indexing.NDIndexer)), None)
    if first is None or isinstance(first.indices[0], pl.Slice):
        return 1
    return max(1, destination.shape[0])


def slot(leaves: Sequence) -> tuple:
    """The slot of a barrier array a copy lands on or a wait reads, as its transforms' leaves name it (each
    primitive's own, its predicate or phase none of them): each a literal's value (a captured 0-d array's as
    the number it holds) or the variable it reads, so a copy and a wait on one slot name it alike, a step's
    own slot (`i % S`) and the one it prefetches (`(i + 1) % S`) apart, each computed once."""
    return tuple(_literal(leaf.val) if isinstance(leaf, jax_core.Literal) else leaf for leaf in leaves)


def _literal(value) -> Hashable:
    """A literal index as a slot names it: the number a 0-d one holds (a captured NumPy scalar array, which
    hashes as none), an array's numbers in order."""
    held = np.asarray(value)
    return held.item() if held.ndim == 0 else tuple(held.ravel().tolist())


CLUSTER_ANSWER = 16
"""The bytes of a cluster launch control's answer (`plgpu.try_cluster_cancel`'s, which its query reads)."""

ACROSS_CLUSTER = frozenset({gpu.async_store_smem_p, gpu.try_cluster_cancel_p, gpu.query_cluster_cancel_p})
"""Shared memory written or read across a cluster: a store of registers into a peer's shared memory, its bytes
arriving at the peer's barrier (distributed shared memory), and the cluster launch control's ask, its answer
landing at the asker's barrier, and its read of that answer (`plgpu.dynamic_scheduling_loop`'s)."""

ARRIVING = frozenset({gpu.barrier_arrive_p, gpu.barrier_arrive_and_wait_p, gpu.async_store_smem_p,
                      gpu.try_cluster_cancel_p})
"""The steps that arrive at a barrier as they issue: an arrival, a peer store at its peer's barrier, and a
cluster launch control ask at its own."""


def across_cluster(equation, place: Callable, cluster: Mapping) -> Work:
    """The shared-memory bytes a warpgroup's step across a cluster moves (`ACROSS_CLUSTER`), at its `place`
    along each axis in a launch of `cluster`: a peer store its value's; a query its answer's read; an ask its
    answer's one write into its CTA, which only the first warpgroup along the ask's collective thread axes
    expects (the others arrive alone, as `plgpu.try_cluster_cancel` lowers)."""
    if equation.primitive is gpu.async_store_smem_p:
        aval = equation.invars[0].aval
        return Work(shared_bytes=math.prod(aval.shape) * np.dtype(aval.dtype).itemsize)
    if equation.primitive is gpu.query_cluster_cancel_p:
        return Work(shared_bytes=CLUSTER_ANSWER)
    threads = [axis for axis in equation.params["collective_axes"] if axis not in cluster]
    first = all(place(axis) in (0, None) for axis in threads)
    return Work(shared_bytes=CLUSTER_ANSWER if first else 0)
