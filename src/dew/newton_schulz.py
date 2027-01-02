"""Muon's Newton-Schulz orthogonalization (`dew.optim`'s Muon and M3 iterate through it): optax's iteration
over each update's matrices as they are stored (`newton_schulz`, `as_matrices`), a head's alone where a run
names its width (`headed`), each update's stack spread whole across the mesh's devices and walked in place a
chunk of matrices at a time (`orthogonalized`), in the run's numerics or a stated dot algorithm
(`ns_operands`), at Jordan's coefficients or Polar Express's (`polar_express`)."""

import contextlib
import contextvars
import functools
import inspect
import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax

from dew import _cache
from dew._records import scoped
from dew.mesh import DATA_AXIS, DILOCO_AXIS, STAGE_AXIS, spec_axes
from dew.nn.precision import configured_precision, iteration_dtype

Preconditioning = Literal["frobenius", "spectral", "aol", "schatten"]
"""How optax's Newton-Schulz scales a matrix before it iterates (`optax.contrib.muon`'s `preconditioning`)."""


NEWTON_SCHULZ = tuple(inspect.signature(optax.contrib.scale_by_muon).parameters["ns_coeffs"].default)
"""Muon's quintic Newton-Schulz coefficients, Jordan's (modded-nanogpt): optax's default, read off its public
`optax.contrib.scale_by_muon`'s signature."""


POLAR_EXPRESS_TABLE = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375))
"""Polar Express's quintic per iteration (arXiv 2505.16932, Appendix A's `coeffs_list`), designed for
singular values in [1e-3, 1], before its safety factor."""


_FIRST_STEP_EPS = 1e-8
"""The clamp optax's AOL and Schatten first steps take on their rescaling: their own default, which optax's
iterators call them at, whatever the transform's `eps` (optax 0.2.8)."""


def polar_express(steps: int, safety: float = 1.01) -> tuple[tuple[float, float, float], ...]:
    """Polar Express's coefficients for `steps` iterations as its code applies them (arXiv 2505.16932,
    Appendix A): each but the last triple's polynomial taken at `x / safety`, `(a / s, b / s^3, c / s^5)`,
    the first's again for its input's own scaling, `X / (safety * ||X||_F)`, which optax's iteration, over
    `X / ||X||_F`, then reproduces; the table's first `steps`, its last repeated past it."""
    def scaled(triple, by):
        a, b, c = triple
        return a / by, b / by ** 3, c / by ** 5
    table = [scaled(triple, safety) if index < len(POLAR_EXPRESS_TABLE) - 1 else triple
             for index, triple in enumerate(POLAR_EXPRESS_TABLE)]
    table[0] = scaled(table[0], safety)
    return tuple(table[:steps] + [table[-1]] * (steps - len(table)))


_RELEASED: contextvars.ContextVar[int | None] = _cache.outside_launch(
    contextvars.ContextVar("dew_newton_schulz_group", default=None))
"""The stacks of one shape a plan has `orthogonalized` join at a time where the run states none
(`released`), as a step's settings carry it (`dew.training._candidates.StepSettings.ns_group`): None joins
them all. A context every trace reads, so a trace kept outside the compile point keys on it
(`dew.nn.kernels.options.trace_context`)."""

class JoinedSet(NamedTuple):
    """The stacks of one matrix shape and dtype an iteration traced, as a release parts them (`joining`): what
    a device holds at most at once of their joined copies (`joined_bytes`) where they join `group` at a time,
    for each group from one to all of them, priced off the very cut and kinds the iteration runs
    (`spread_stacks`, `_spread_orthogonalized`'s even, uneven and alone)."""

    held_at: tuple[int, ...]

    @property
    def stacks(self) -> int:
        """The stacks of the shape: the most a group joins."""
        return len(self.held_at)

    def held(self, group: int | None) -> int:
        """What a device holds at most at once of the joined copies where `group` join at a time (all where
        None or more)."""
        return self.held_at[min(group or self.stacks, self.stacks) - 1]


_JOINED: contextvars.ContextVar[list[JoinedSet] | None] = _cache.untraced(
    contextvars.ContextVar("dew_newton_schulz_joined", default=None))
"""Where a trace within `joining` notes the sets of stacks it joined, which a release could part
(`joining`)."""


@contextlib.contextmanager
def spread_on(placement) -> Iterator[None]:
    """Within the block, `orthogonalized` spreads its updates as the mesh's links decide, `placement` the
    tree of `NamedSharding`s its updates lie as (the native commit's gradient placement,
    `dew.training.transaction.Transaction.placed`): where the replicas of a replica axis (`REPLICA_AXES`)
    sit on hosts apart (`crosses_granules`) and no update lies over that axis, so every replica holds each
    alike, each replica iterates every update alike, spread over its other axes, and no matrix crosses the
    slow network; else every set spreads as without it. A spread across hosts sends each device a share of
    its replicas' matrices over the hosts' network, against the products a device's spread computes twice
    (row 15427); within a host the exchange is the cheaper. Each update's placement also tells the spread
    which updates every device holds whole (`UPDATE_SPLITS`), whose joined results it gathers once. None
    places nothing, as no block does."""
    from dew.distributed.placement import crosses_granules

    placed = [(jax.tree_util.keystr(path), sharding)
              for path, sharding in jax.tree_util.tree_flatten_with_path(placement)[0]
              if isinstance(sharding, jax.sharding.NamedSharding)]
    mesh = placed[0][1].mesh if placed else None
    splits = frozenset((path, frozenset(spec_axes(sharding.spec))) for path, sharding in placed)
    held = set().union(*(axes for _, axes in splits))
    apart = () if not isinstance(mesh, jax.sharding.Mesh) else tuple(
        axis for axis in REPLICA_AXES
        if axis in mesh.axis_names and axis not in held and crosses_granules(mesh, (axis,)))
    with _cache.REPLICAS_APART(new_value=apart), _cache.UPDATE_SPLITS(new_value=splits):
        yield


def released(group: int | None) -> contextlib.AbstractContextManager[None]:
    """Within the block, an `orthogonalized` whose run states no group joins `group` stacks of one shape at
    a time, all where None: a plan's release of the joined stacks' copies
    (`dew.training.planning.FitSearch`)."""
    return scoped(_RELEASED, group)


@contextlib.contextmanager
def joining() -> Iterator[list[JoinedSet]]:
    """Within the block, a list of the sets of two or more stacks of one shape each iteration traced joined
    where its run states no group (`spread_stacks`, `JoinedSet`), read off the program the step traced: a
    step whose updates join none asks no release (`released(1)`), and what they hold orders where one asks
    it and how many stacks it joins at a time (`dew.training.planning.Parting`)."""
    joined: list[JoinedSet] = []
    with scoped(_JOINED, joined):
        yield joined


def joined_held[T](trace: Callable[[], T]) -> tuple[T, tuple[JoinedSet, ...]]:
    """`trace()`'s result, and the Newton-Schulz stacks it joined, a set each of every iteration it traced
    (each of a run's Muon transforms, a param group's its own; `JoinedSet`): none where it joined none, or
    traced nothing anew (JAX's trace cache)."""
    with joining() as joined:
        traced = trace()
    return traced, tuple(joined)


def muon_leaf(node) -> bool:
    """A leaf of a tree of Muon's dimension numbers: a parameter's, or None for AdamW's."""
    return node is None or isinstance(node, optax.contrib.MuonDimensionNumbers)


def headed(stack: jax.Array, width: int | None) -> tuple[jax.Array, Callable[[jax.Array], jax.Array]]:
    """`stack`, `[batch, reduction, output]`, as one matrix a head where `width` is given, its output side
    `width` wide heads, `[batch * heads, reduction, width]`, and the reshape back; else as it is."""
    if width is None:
        return stack, lambda matrices: matrices
    batch, reduction, output = stack.shape
    count = _heads(output, width)
    heads = jnp.transpose(stack.reshape(batch, reduction, count, width), (0, 2, 1, 3))
    return heads.reshape(batch * count, reduction, width), lambda matrices: jnp.transpose(
        matrices.reshape(batch, output // width, reduction, width), (0, 2, 1, 3)).reshape(stack.shape)


def _heads(output: int, width: int) -> int:
    count, leftover = divmod(output, width)
    if leftover:
        raise ValueError(f"an output side of {output} is no stack of heads {width} wide (`per_head`)")
    return count


# `_axes`, `fans` and `as_matrices` port optax v0.2.8's `_normalize_axes`, `_get_shape_products` and
# `_compute_muon_reshape` (optax/contrib/_muon.py at commit 107e9ad20ca62bcbee1a8c016daab71c690a678c,
# Copyright 2025 DeepMind Technologies Limited), which optax does not export, licensed under the Apache
# License 2.0: see licenses/optax-LICENSE. Deleted once optax exports the reshape, or its public Muon takes
# an orthogonalizer of its own, which Dew's spread Newton-Schulz then is.
def _axes(x: jax.Array, numbers: optax.contrib.MuonDimensionNumbers
          ) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """`numbers`' reduction axes and output axes of `x`, each counted from its first."""
    def counted(axes: Sequence[int] | int) -> tuple[int, ...]:
        return tuple(axis % x.ndim for axis in ((axes,) if isinstance(axes, int) else axes))
    return counted(numbers.reduction_axis), counted(numbers.output_axis)


def matrix_layout(x, numbers: optax.contrib.MuonDimensionNumbers, width: int | None = None):
    """Axis order and [batch, reduction, output] shape shared by placement and FLOP accounting."""
    if x.ndim < 2:
        raise ValueError(f"Muon orthogonalizes matrices, and a leaf of rank {x.ndim} holds none")
    reduction, output = _axes(x, numbers)
    if set(reduction) & set(output):
        raise ValueError(f"{numbers} reads axes {sorted(set(reduction) & set(output))} of a leaf of shape "
                         f"{x.shape} as both reduction and output axes")
    batch = tuple(sorted(set(range(x.ndim)) - set(reduction) - set(output)))
    order = batch + reduction + output
    count, rows, cols = (math.prod(x.shape[axis] for axis in axes) for axes in (batch, reduction, output))
    if width is not None:
        count, cols = count * _heads(cols, width), width
    return order, (count, rows, cols)


def as_matrices(x: jax.Array, numbers: optax.contrib.MuonDimensionNumbers
                ) -> tuple[jax.Array, Callable[[jax.Array], jax.Array]]:
    """Optax's matrix view of this tensor and its inverse."""
    order, flat = matrix_layout(x, numbers)
    laid = tuple(x.shape[axis] for axis in order)
    back = tuple(sorted(range(x.ndim), key=order.__getitem__))
    return x.transpose(order).reshape(flat), lambda matrices: matrices.reshape(laid).transpose(back)


def orthogonalized(updates: optax.Updates, numbers, coeffs, steps: int, eps: float,
                   preconditioning: Preconditioning = "frobenius",
                   algorithm: jax.lax.DotAlgorithmPreset | None = None, widths=None,
                   group: int | None = None) -> optax.Updates:
    """Send whole matrices to devices for Newton-Schulz and move them back once, following Moonlight
    (arXiv 2502.16982, §3). A stated group bounds the number of stacks joined in one batched
    operation. Otherwise the planner can split a group to reduce memory. Preserve explicit input
    shardings on return."""
    mesh = jax.sharding.get_abstract_mesh()
    # A run's own group stands; else the plan's (`released`), whose joins a trace notes (`joining`).
    stated, group = group is not None, _RELEASED.get() if group is None else group
    # The mesh axes each update's placement splits, where the step's placement states it (`spread_on`).
    known = dict(_cache.UPDATE_SPLITS.value)
    splits = [known.get(jax.tree_util.keystr(path))
              for path, _ in jax.tree_util.tree_flatten_with_path(updates)[0]]
    spread = functools.partial(_spread_orthogonalized, numbers=numbers, coeffs=coeffs, steps=steps, eps=eps,
                               preconditioning=preconditioning, algorithm=algorithm, group=group,
                               stated=stated, splits=splits,
                               widths=jax.tree.map(lambda _: None, updates) if widths is None else widths)
    if mesh.empty or not mesh.explicit_axes:
        return spread(updates)
    places = jax.tree.map(lambda leaf: jax.typeof(leaf).sharding.spec, updates)
    with_auto = jax.sharding.auto_axes(axes=mesh.explicit_axes, out_sharding=places)
    return with_auto(spread)(updates)


REPLICA_AXES = (DILOCO_AXIS, DATA_AXIS)
"""The mesh's axes of whole model replicas, across hosts where a pool spans them (`MeshSpec.replicas`): a
stack spread over the mesh keeps each replica's own matrices on that replica (`_spread_orthogonalized`), so
its spread moves matrices within a replica alone."""


def _spread_orthogonalized(updates, *, numbers, coeffs, steps: int, eps: float,
                           algorithm: jax.lax.DotAlgorithmPreset | None, widths,
                           preconditioning: Preconditioning, group: int | None,
                           stated: bool, splits: Sequence[frozenset[str] | None]) -> optax.Updates:
    """Spread groups within each model replica when a network boundary separates them.
    If replica axes split the matrices, preserve that split. Replicated weights may otherwise use
    the whole host. Each device's shard_map body iterates its own matrices: a set's stacks whose
    matrices its devices divide where they lie, each device joining its own shares (`_in_place`),
    and the rest joined whole and padded (`_joined`), their result gathered once where every device
    holds each of them whole (`splits`: each update's placement's axes, None where unknown)."""
    mesh = jax.sharding.get_abstract_mesh()
    axes = () if mesh.empty else tuple(axis for axis in mesh.auto_axes
                                       if mesh.shape[axis] > 1 and axis != STAGE_AXIS)
    outer = tuple(axis for axis in axes if axis in REPLICA_AXES)
    replicas = math.prod(mesh.shape[axis] for axis in outer)
    inner = tuple(axis for axis in axes if axis not in outer)
    # The replica axes this trace spreads over whose replicas sit on hosts apart (`spread_on`): a replica axis
    # a caller's `shard_map` made manual (DiLoCo's) is none of this trace's.
    distant = set(_cache.REPLICAS_APART.value) & set(axes)

    def placed(parts: Sequence[jax.Array]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The replica axes `parts` lie over and the axes each replica's matrices spread over: where replicas
        sit on hosts apart, which hold every update alike (`spread_on`), every axis but theirs, those
        replicas computing it alike; else the replicas' own split where they divide every stack's first
        axis, every axis where they do not."""
        if distant:
            return (), tuple(axis for axis in axes if axis not in distant)
        lying = outer if all(not part.shape[0] % replicas for part in parts) else ()
        return lying, inner if lying else axes

    solved = functools.partial(_solved, coeffs=coeffs, steps=steps, eps=eps,
                               preconditioning=preconditioning, algorithm=algorithm)
    leaves, structure = jax.tree.flatten(updates)
    stacks = []
    for leaf, shape, width in zip(leaves, jax.tree.leaves(numbers, is_leaf=muon_leaf),
                                  jax.tree.leaves(widths, is_leaf=lambda node: node is None), strict=True):
        matrices, back = as_matrices(leaf, shape)
        heads, apart = headed(matrices, width)
        stacks.append((heads, lambda done, back=back, apart=apart: back(apart(done))))
    done: list[jax.Array | None] = [None] * len(leaves)
    heads = [stack for stack, _ in stacks]
    rate, launch = _join_clock()

    def cut(members: Sequence[int]) -> _Cut:
        # A set's spread and kinds, which its iteration runs and a release prices (`JoinedSet`).
        lying, over = placed([heads[index] for index in members])
        apart, within = (math.prod(mesh.shape[axis] for axis in named) for named in (lying, over))
        work = ns_operands(heads[members[0]].dtype, preconditioning, algorithm)
        moved = moved_in(heads[members[0]].dtype, work)
        even = [index for index in members if not heads[index].shape[0] // apart % within]
        # A stack whose matrices its devices divide and whose share is worth more than a join saves
        # (`_joins`) iterates where it lies alone; the rest of them join.
        alone = [index for index in even
                 if not _joins(math.prod(heads[index].shape) * moved.itemsize, apart * within, steps,
                               rate=rate, launch=launch)]
        return _Cut(lying, over, apart, within, work, moved, alone,
                    [index for index in even if index not in alone],
                    [index for index in members if heads[index].shape[0] // apart % within])

    joined = None if stated else _JOINED.get()
    if joined is not None:
        # Each shape's stacks priced at every group as its iteration would cut and spread them.
        for alike in spread_stacks(heads, None):
            shape = [heads[at] for at in alike]
            held_at = tuple(joined_held_at(heads, [cut([alike[index] for index in part])
                                                   for part in spread_stacks(shape, size)])
                            for size in range(1, len(alike) + 1))
            if any(held_at):
                joined.append(JoinedSet(held_at))
    for members in spread_stacks(heads, group):
        parts = [heads[index] for index in members]
        if algorithm is not None and jnp.iscomplexobj(parts[0]):
            raise ValueError(f"ns_precision={algorithm.name} states real products, which a complex update's "
                             f"Newton-Schulz cannot take: state none, so it multiplies in complex64")
        lying, over, apart, within, _, moved, alone, even, uneven = cut(members)
        # Keep a replica axis even for one replica: joining and slicing along the matrix axis leaves every
        # replica's matrices in place. Each moves in the dtype it iterates in where that is the narrower
        # (`moved_in`): a float32 update spread over eight H100s at fsdp 8 moved its matrices in float32 to
        # an iteration in bfloat16.
        mine = {index: heads[index].reshape(apart, -1, *heads[index].shape[1:]).astype(moved)
                for index in members}
        spec = jax.sharding.PartitionSpec(lying or None, over or None)
        for together in [[index] for index in alone] + ([even] if even else []):
            for index, orthogonal in zip(together, _in_place([mine[index] for index in together], spec, axes,
                                                             solved), strict=True):
                done[index] = stacks[index][1](orthogonal.reshape(stacks[index][0].shape).astype(
                    stacks[index][0].dtype))
        if uneven:
            whole = bool(over) and all((split := splits[index]) is not None and not split & set(over)
                                       for index in uneven)
            orthogonal = _joined([mine[index] for index in uneven], spec, axes, within, solved,
                                 over if whole else ())
            starts = itertools.accumulate((mine[index].shape[1] for index in uneven), initial=0)
            for index, (start, end) in zip(uneven, itertools.pairwise(starts), strict=True):
                part = orthogonal[:, start:end].reshape(stacks[index][0].shape)
                done[index] = stacks[index][1](part.astype(stacks[index][0].dtype))
    return jax.tree.unflatten(structure, done)


def _solved(share: jax.Array, *, coeffs, steps: int, eps: float, preconditioning: Preconditioning,
            algorithm: jax.lax.DotAlgorithmPreset | None) -> jax.Array:
    """`share`'s matrices, its last two axes, orthogonalized as one stack, so each product batches over one
    axis, as optax's do, in the numerics `ns_operands` states."""
    work = ns_operands(share.dtype, preconditioning, algorithm)
    flat = share.reshape(-1, *share.shape[-2:]).astype(work)
    with configured_precision(algorithm):
        done = newton_schulz(flat, coeffs, steps, eps, preconditioning)
    return done.astype(share.dtype).reshape(share.shape)


def _in_place(mine: Sequence[jax.Array], spec: jax.sharding.PartitionSpec, axes: tuple[str, ...],
              solved: Callable[[jax.Array], jax.Array]) -> tuple[jax.Array, ...]:
    """`mine`, each `[replicas, matrices, rows, columns]` whose matrices the devices of `spec`'s second
    entry divide, orthogonalized where each device's share of them lies: it joins its own shares, iterates
    them as one stack and parts them back, so a stack laid out as `spec` splits it (an expert bank over its
    experts' axis) moves no matrix."""
    def own(*shares: jax.Array) -> tuple[jax.Array, ...]:
        if len(shares) == 1:
            return (solved(shares[0]),)
        done = solved(jnp.concatenate(shares, axis=1))
        starts = itertools.accumulate((share.shape[1] for share in shares), initial=0)
        return tuple(done[:, start:end] for start, end in itertools.pairwise(starts))

    if axes:
        own = jax.shard_map(own, in_specs=(spec,) * len(mine), out_specs=(spec,) * len(mine),
                            axis_names=set(axes), check_vma=False)
    return own(*mine)


def _joined(mine: Sequence[jax.Array], spec: jax.sharding.PartitionSpec, axes: tuple[str, ...], within: int,
            solved: Callable[[jax.Array], jax.Array], gathered: tuple[str, ...]) -> jax.Array:
    """`mine`, each `[replicas, matrices, rows, columns]`, joined into one stack, padded with zero matrices to
    a multiple of the `within` devices of `spec`'s second entry and split across them, orthogonalized, its
    padding cut. Where every device holds each of `mine` whole (`gathered`, the axes it spreads over), each
    device joins and pads them where they lie, iterates its own share and gathers the result in one
    collective, so each is then sliced where it lies: none moves alone, on its way in or out."""
    if gathered and axes:
        whole = jax.sharding.PartitionSpec(spec[0])

        def own(*parts: jax.Array) -> jax.Array:
            joined = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=1)
            padded = _padded(joined, within)
            shares = padded.reshape(joined.shape[0], within, -1, *joined.shape[2:])
            share = jax.lax.dynamic_slice_in_dim(shares, jax.lax.axis_index(gathered), 1, axis=1)
            done = jax.lax.all_gather(solved(share), gathered, axis=1, tiled=True).reshape(padded.shape)
            return done[:, :joined.shape[1]]

        return jax.shard_map(own, in_specs=(whole,) * len(mine), out_specs=whole, axis_names=set(axes),
                             check_vma=False)(*mine)
    joined = mine[0] if len(mine) == 1 else jnp.concatenate(mine, axis=1)
    padded = _padded(joined, within)
    shared = padded.reshape(joined.shape[0], within, -1, *joined.shape[2:])
    iterate = solved if not axes else jax.shard_map(solved, in_specs=spec, out_specs=spec,
                                                    axis_names=set(axes), check_vma=False)
    done = iterate(shared).reshape(padded.shape)
    return done if padded is joined else done[:, :joined.shape[1]]


class _Cut(NamedTuple):
    """A set of stacks as `_spread_orthogonalized` spreads it: the replica axes it lies over and the axes each
    replica's matrices spread over, their devices' counts, the dtypes it iterates and moves in
    (`ns_operands`, `moved_in`), and its stacks that iterate where they lie alone, that join where they lie
    (their matrices divided by the devices, `_in_place`) and that join whole and padded (`_joined`)."""

    lying: tuple[str, ...]
    over: tuple[str, ...]
    apart: int
    within: int
    work: jnp.dtype
    moved: jnp.dtype
    alone: list[int]
    even: list[int]
    uneven: list[int]


def joined_held_at(heads: Sequence[jax.Array], cuts: Sequence[_Cut]) -> int:
    """What a device holds at most at once of the joined copies of the sets `cuts` spread `heads` in: each
    kind of a set that joins two or more stacks, its share of their matrices on the devices they spread over,
    each matrix as joined (`matrix_bytes`); 0 where none joins."""
    return max((-(-sum(heads[index].shape[0] for index in kind) // (part.apart * part.within))
                * matrix_bytes(heads[kind[0]], part.work)
                for part in cuts for kind in (part.even, part.uneven) if len(kind) > 1), default=0)


def _join_clock() -> tuple[float | None, float | None]:
    """Current GPU target's memory bandwidth and per-launch overhead seconds (`launch_seconds`, falling back
    to `fixed_seconds` or `step_seconds / 4` on GPUs whose catalog states clocked step latency without a
    separate launch capture, e.g. `sm80`/`sm103`)."""
    from dew.nn.kernels.generation import gpu_target

    target = gpu_target()
    launch = (target.launch_seconds or target.fixed_seconds
              or (None if target.step_seconds is None else target.step_seconds / 4))
    return target.memory_rate, launch


def _joins(nbytes: int, devices: int, steps: int, *,
           rate: float | None = None, launch: float | None = None) -> bool:
    """Whether a stack of `nbytes` as it moves (`moved_in`), spread over `devices`, joins the other stacks
    of its set (`_in_place`): where copying a device's share of it into the joined stack, written and read
    once at the device's stream rate (`GpuTarget.memory_rate`), costs no more than the launches its own
    iteration adds, its three products a step for `steps` steps at the device's launch seconds
    (`newton_schulz_flops`' products, `_join_clock`); always where the device states neither.
    A large stack (an expert bank on one GPU) iterates alone, its products full without another's."""
    if rate is None and launch is None:
        rate, launch = _join_clock()
    share = nbytes // devices
    return rate is None or launch is None or 2 * share / rate <= 3 * steps * launch


def _padded(joined: jax.Array, within: int) -> jax.Array:
    """`joined`, `[replicas, matrices, rows, columns]`, its matrices padded with zeros to a multiple of
    `within`."""
    count = joined.shape[1]
    return joined if not count % within else jnp.pad(joined, ((0, 0), (0, -count % within), (0, 0), (0, 0)))


def spread_stacks(stacks: Sequence[jax.Array | jax.ShapeDtypeStruct], group: int | None) -> list[list[int]]:
    """The stacks `orthogonalized` iterates as one, by their places in `stacks`: those of one matrix shape and
    dtype together, `group` of them at a time (all where None). A set's stacks whose matrices the devices it
    spreads over divide are joined on each device, its own shares of them (a copy), where they lie, but one
    whose share is worth more than the launches a join saves, which iterates alone (`_joins`); the
    rest are joined into one stack (a copy) and padded with zero matrices to a multiple of those devices.
    Every product of a set's joined stacks is one batched product: the fewer sets, the fewer and larger the
    products and the more the copies hold (row 5669)."""
    if group is not None and group < 1:
        raise ValueError(f"Muon groups at least one stack, got {group}")
    if group == 1:
        return [[index] for index in range(len(stacks))]
    alike: dict[tuple[tuple[int, ...], str], list[int]] = {}
    for index, stack in enumerate(stacks):
        alike.setdefault((tuple(stack.shape[1:]), str(stack.dtype)), []).append(index)
    return [members[start:start + (group or len(members))] for members in alike.values()
            for start in range(0, len(members), group or len(members))]


def moved_in(dtype, work) -> jnp.dtype:
    """The dtype a stack of `dtype` iterated in `work` (`ns_operands`) moves, joins and returns in across its
    spread (`_spread_orthogonalized`): `work` where it is the narrower, the cast before the moves leaving
    every matrix bitwise as the iteration's own cast after them (an elementwise cast commutes with a move
    and with zero padding), else its own."""
    return jnp.dtype(work) if jnp.dtype(work).itemsize < jnp.dtype(dtype).itemsize else jnp.dtype(dtype)


def joined_bytes(stacks: Sequence[jax.Array | jax.ShapeDtypeStruct], devices: int, work) -> int:
    """The most bytes one of `devices` holds at once of the iteration of `stacks`, of one matrix shape and
    dtype, joined into one (`spread_stacks`) and iterated in `work` (`ns_operands`): its share of the
    padded joined stack's matrices, each held as the joined copy, its padding and its result in the dtype
    they move in (`moved_in`), as the operand, the iterate and its product in `work`, and as three
    Gram-side squares (the Gram product, its square and the polynomial) of its shorter side in `work`.
    Each value counted once, by its logical size: an estimate, which orders a plan's release
    (`dew.training.planning.Parting`) and rules none out, as XLA's buffers can hold more (a spectral
    preconditioning's SVD writes its whole U and V under NVIDIA's Jacobi lowering, eighty times this count
    on two 2 x 1024 float32 stacks; layout copies; a portable SYRK's wider intermediates)."""
    return -(-sum(stack.shape[0] for stack in stacks) // devices) * matrix_bytes(stacks[0], work)


def matrix_bytes(stack: jax.Array | jax.ShapeDtypeStruct, work) -> int:
    """The bytes one matrix of `stack` holds joined and iterated in `work` (`joined_bytes`): its joined copy,
    its padding and its result in the dtype they move in, its operand, iterate and product in `work`, and
    three Gram-side squares of its shorter side in `work`."""
    rows, columns = stack.shape[1:]
    side, wide = min(rows, columns), jnp.dtype(work).itemsize
    return rows * columns * (3 * moved_in(stack.dtype, work).itemsize + 3 * wide) + 3 * side * side * wide


def iterations(table: tuple[int, ...], steps: int) -> int:
    """The iterations a Newton-Schulz table of shape `table` runs (`newton_schulz`): one triple's `steps`
    times, a schedule's rows once each."""
    return steps if len(table) == 1 else table[0]


def newton_schulz_flops(matrices: int, rows: int, columns: int, steps: int) -> float:
    """The FLOPs of `steps` iterations of `newton_schulz` over `matrices` matrices of `rows` by `columns`, its
    products' (each multiply and add two): of a short side m and a long side n, the Gram product `2 m² n`, its
    square `2 m³` and the polynomial applied to the iterate `2 m² n` an iteration."""
    short, long = sorted((rows, columns))
    return float(matrices * steps * (4 * short * short * long + 2 * short ** 3))


def newton_schulz(x: jax.Array, coeffs, steps: int, eps: float,
                  preconditioning: Preconditioning = "frobenius") -> jax.Array:
    """optax's Newton-Schulz (`orthogonalize_via_newton_schulz`, optax 0.2.8) of each of `x`'s matrices, its
    last two axes, as they are stored: optax transposes a matrix taller than it is wide, iterates, and
    transposes back, which, since a step satisfies f(X) = f(Xᵀ)ᵀ (optax's own note), is the iteration with
    its Gram product taken on the shorter side, `X Xᴴ` or `Xᴴ X`, and the polynomial applied from that side,
    `B X` or `X B`: so the products contract the stored layout, and no matrix is transposed. Its
    preconditioning optax's: the Frobenius or spectral norm, or the AOL or Schatten-4 rescaling of the first
    step; `coeffs` one triple, `steps` times, or a schedule of them, rounded to the iteration's dtype as optax
    rounds them: constants of the program where the caller's are (`dew.optim.scale_by_muon`'s, not its
    state's), which a product's scaling may fold into (with them read from the state at run time, the
    scalings ran as passes of their own, row 5669). A step is one product applied,
    `(a I + b A + c A²) X`: the iterate's own term added to the polynomial on the Gram side, the short one,
    where `a X + B X` summed after the product read and wrote the whole stack once more (row 5669). A
    Frobenius first step of a stack more than twice as long as it is short, in a dtype of fp32's exponent
    range, never writes `X / (||X|| + eps)`: the scaled iterate's Gram is X's times the scale's square and its
    step X's product times the scale, both taken on the Gram's side, where the division read and wrote the
    whole stack once more."""
    # The kernels' products load where an update orthogonalizes, not with the optimizer (row 5556).
    from dew.nn.kernels.gemm import batched_product
    from dew.nn.kernels.symmetric import symmetric_gram, symmetric_polynomial

    rows, columns = x.shape[-2:]
    tall = rows > columns
    last = x.ndim - 1

    def gram(matrices: jax.Array, conjugate: bool = True) -> jax.Array:
        return symmetric_gram(matrices, transpose=tall, conjugate=conjugate)

    def applied(polynomial: jax.Array, matrices: jax.Array) -> jax.Array:
        return batched_product(matrices, polynomial, (last, last - 1)) if tall else batched_product(
            polynomial, matrices, (last, last - 1))

    def stepped(matrices: jax.Array, a: jax.Array, triple: jax.Array) -> jax.Array:
        # One product (the docstring's): the iterate's term on the Gram side.
        # `a` is a Gram, symmetric by construction (the AOL scale kept bitwise symmetric, row 12024).
        return applied(symmetric_polynomial(a, triple), matrices)

    def base(matrices: jax.Array, triple: jax.Array) -> jax.Array:
        return stepped(matrices, gram(matrices), triple)

    def aol(matrices: jax.Array, triple: jax.Array) -> jax.Array:
        a = gram(matrices)
        scale = jax.lax.rsqrt(jnp.clip(jnp.abs(a).sum(axis=-1), min=_FIRST_STEP_EPS))
        side = scale[..., None, :] if tall else scale[..., :, None]
        # Symmetric outer scale keeps `a` bitwise symmetric for native SYRK upper-triangle mirror (row 12024).
        return stepped(matrices * side, a * (scale[..., :, None] * scale[..., None, :]), triple)
    def schatten(matrices: jax.Array, triple: jax.Array) -> jax.Array:
        a = gram(matrices, conjugate=False)
        scale = jax.lax.rsqrt(jnp.clip(jnp.linalg.norm(a, axis=(-2, -1), keepdims=True), min=_FIRST_STEP_EPS))
        return stepped(matrices * scale, a * scale ** 2, triple)

    def frobenius(matrices: jax.Array, triple: jax.Array) -> jax.Array:
        # Derive ||X||_F = sqrt(trace(X X^H)) from the Gram's diagonal (O(m) scalars via pure reshape
        # + strided slice so stage-local `_row_form` verifies M3/Muon row-by-row without `gather`).
        a = gram(matrices)
        wide = jnp.promote_types(a.dtype, jnp.float32)
        side = a.shape[-1]
        diag = jnp.real(a.reshape(*a.shape[:-2], side * side)[..., ::side + 1]).astype(wide)
        norm = jnp.sqrt(jnp.maximum(jnp.sum(diag, axis=-1), 0.0))[..., None, None]
        scale = (1 / (norm + eps)).astype(a.dtype)
        polynomial = symmetric_polynomial(a * scale ** 2, triple)
        return applied(polynomial * scale, matrices)

    # A dtype of fp32's exponent range holds an unnormalized Gram and its scale's square without
    # overflow/underflow (fp16's overflows at a norm of 0.004 and flushes a small Gram's entries),
    # eliminating both the full-stack Frobenius norm sweep and `X / norm` materialization.
    folded = steps > 0 and jnp.finfo(x.dtype).maxexp >= jnp.finfo(jnp.float32).maxexp
    firsts = {"frobenius": frobenius if folded else base, "spectral": base, "aol": aol, "schatten": schatten}
    if preconditioning not in firsts:
        raise ValueError(f"Muon's preconditioning is one of {sorted(firsts)}, got {preconditioning!r}")
    if preconditioning == "frobenius" and not folded:
        x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)
    elif preconditioning == "spectral":
        x = x / (jnp.linalg.norm(x, ord=2, axis=(-2, -1), keepdims=True) + eps)
    table = jnp.asarray(coeffs).astype(x.dtype)
    triples = [table if table.ndim == 1 else table[index] for index in range(iterations(table.shape, steps))]
    for index, triple in enumerate(triples):
        x = (firsts[preconditioning] if index == 0 else base)(x, triple)
    return x


def dot_algorithm(named: jax.lax.DotAlgorithmPreset | str | None) -> jax.lax.DotAlgorithmPreset | None:
    """A dot algorithm as a record or a flag names it (`Numerics.matmul`'s vocabulary), or None."""
    return jax.lax.DotAlgorithmPreset[named] if isinstance(named, str) else named


def ns_operands(dtype, preconditioning: Preconditioning = "frobenius",
                algorithm: jax.lax.DotAlgorithmPreset | None = None) -> jnp.dtype:
    """The dtype Muon's Newton-Schulz takes its operands in: an `algorithm`'s own, where one states the
    iteration's products (`BF16_BF16_F32`'s bfloat16, `TF32_TF32_F32`'s and `F32_F32_F32`'s float32, which a
    platform that has not the algorithm refuses in JAX's own words, and a complex update, whose products no
    real algorithm holds, refuses by name); else the run's numerics' (`dew.nn.kernels.generation.numerics`),
    each product at its precision (`Numerics.matmul`), as `dew.nn.precision.iteration_dtype` declares it:
    in its fast forms bfloat16 for a 16-bit compute dtype (16-mixed's float16 among them), as Jordan's Muon
    (modded-nanogpt) and Moonlight (arXiv 2502.16982) iterate, and the compute dtype otherwise; at least
    float32 of it in its accurate ones, TF32 products on a GPU
    at the default precision and IEEE float32 under the accurate preset (`precision="accurate"`);
    complex64 for a complex update, or its own complex128; and at least float32 of the iteration's dtype for
    a spectral preconditioning, whose norm is an SVD of at least float32 operands (a float64 run's in
    float64).

    The fast forms' bfloat16, where optax iterates in its momentum's own float32: the quintic brings the
    singular values only near one, roughly within 0.7 to 1.2 (optax `orthogonalize_via_newton_schulz`), far
    coarser than bfloat16's rounding. A Qwen3.5-4B decision fine-tune on one H100 (node job LR-h100-muon-2752c
    at 699d038ca, 8192 tokens a step) stepped in 844 ms with its iteration in bfloat16 (`BF16_BF16_F32`), 1287
    ms at TF32 (`TF32_TF32_F32`) and 4641 ms at IEEE float32 (`F32_F32_F32`), against AdamW's 495 ms, its loss
    at each of 30 steps within 0.07 of the float32 iteration's (0.02 on average). Accumulated, its update's
    microbatch takes 860 ms against 516 and the others about AdamW's: an update of 65,536 tokens 9.4% over
    AdamW's and one of 262,144 2.5% (`dew.optim.muon`; ledger 2685, 2752)."""
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return jnp.promote_types(dtype, jnp.complex64)
    if preconditioning == "spectral":
        return jnp.promote_types(iteration_dtype(), jnp.float32)
    if algorithm is not None and algorithm.supported_lhs_types:
        return jnp.dtype(algorithm.supported_lhs_types[0])
    return iteration_dtype()


__all__ = ["NEWTON_SCHULZ", "POLAR_EXPRESS_TABLE", "Preconditioning", "joined_bytes", "newton_schulz",
           "newton_schulz_flops", "ns_operands", "orthogonalized", "polar_express", "spread_stacks"]
