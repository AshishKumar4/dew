"""Issue and multicast traffic of a global/shared copy, as Mosaic GPU lowers it on Hopper."""

import math
from collections.abc import Mapping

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
