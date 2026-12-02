"""Issue and multicast traffic of a global/shared copy, as Mosaic GPU lowers it on Hopper, and the ring slot
it lands in."""

import math
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import primitives as gpu
from jax._src.state import indexing
from jax.experimental.mosaic.gpu.launch_context import CopyPartition, OOBFillMode

from dew.nn.kernels import multiprocessor


def multicast(equation, cluster: Mapping[str, int]) -> int:
    """The CTAs a copy into shared memory is multicast among: a collective load not partitioned (a ring's
    `multicast`, or one its leader tracks replicated), each CTA along its `collective_axes` loading its share
    of the block into every one's shared memory, as Mosaic GPU's launch context splits it
    (`LaunchContext._prepare_tma`), along the axes a count's `cluster` holds; 1 for any other copy (a
    partitioned one's destination each CTA's own part; the review of K01-88: a replicated one is
    multicast)."""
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


def fragments_read(equation, layout) -> int:
    """The bytes a load of an mma.sync operand's fragments (`plgpu.load` from shared memory into `MMALayouts`'
    left or right layout, `layout` its value's) reads from shared memory: its value's, once for each warp
    holding a copy of it (`Replicated` among the layout's warps: a right operand's every warp along its rows,
    a left's every warp along its columns); none for any other load. A warpgroup's products count their
    operands' reads themselves (`_product`); mma.sync's read registers, their loads uncounted, so an A100's
    forward at 64 rows priced its K and V tiles' reads, four warps' each step, as free as at 128 rows, whose
    each fragment two of a warp's products take (both 0.883 ms at d64 full where 128 rows ran 7% faster,
    M-NA-87, FS-A100-PRICE2)."""
    import jax.experimental.mosaic.gpu as mgpu
    from jax._src.pallas.mosaic_gpu import core as gpu_core

    ref, value = equation.invars[0].aval, equation.outvars[0].aval
    if getattr(ref, "memory_space", None) != gpu_core.SMEM or not hasattr(layout, "warp_dims"):
        return 0
    operands = {getattr(mgpu.MMALayouts(value.dtype, m_warps=warps), side)
                for warps in (1, 2, 4) for side in ("lhs", "rhs")}
    if layout not in operands:
        return 0
    copies = math.prod(dim.times for dim in (*layout.warp_dims, *layout.lane_dims) if hasattr(dim, "times"))
    return math.prod(value.shape) * value.dtype.itemsize * copies
