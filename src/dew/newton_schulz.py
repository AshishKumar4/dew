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
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dew import _cache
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


_RELEASED: contextvars.ContextVar[int | None] = contextvars.ContextVar("dew_newton_schulz_group",
                                                                       default=None)
"""The stacks of one shape a plan has `orthogonalized` join at a time where the run states none
(`released`), as a step's settings carry it (`dew.training._candidates.StepSettings.ns_group`): None joins
them all. A context every trace reads, so a trace kept outside the compile point keys on it
(`dew.nn.kernels.options.trace_context`)."""

_JOINED: contextvars.ContextVar[list[int] | None] = _cache.untraced(
    contextvars.ContextVar("dew_newton_schulz_joined", default=None))
"""Where a trace within `joining` notes the bytes a device's share of the stacks it joined, which a release
could part, holds at most at once (`joining`)."""


@contextlib.contextmanager
def spread_on(placement) -> Iterator[None]:
    """Within the block, `orthogonalized` spreads its updates as the mesh's links decide, `placement` the
    tree of `NamedSharding`s its updates lie as (the native commit's gradient placement,
    `dew.training.transaction.Transaction.placed`): where the replicas of a replica axis (`REPLICA_AXES`)
    sit on hosts apart (`crosses_granules`) and no update lies over that axis, so every replica holds each
    alike, each replica iterates every update alike, spread over its other axes, and no matrix crosses the
    slow network; else every set spreads as without it. A two-host 9B's update would send each device about
    half its replicas' matrices over the hosts' network, against the products a device's spread computes
    twice (row 15427); within a host the exchange is the cheaper. None places nothing, as no block does."""
    from dew.distributed.placement import crosses_granules

    shardings = [sharding for sharding in jax.tree.leaves(placement)
                 if isinstance(sharding, jax.sharding.NamedSharding)]
    mesh = shardings[0].mesh if shardings else None
    held = set().union(*(spec_axes(sharding.spec) for sharding in shardings))
    apart = () if not isinstance(mesh, jax.sharding.Mesh) else tuple(
        axis for axis in REPLICA_AXES
        if axis in mesh.axis_names and axis not in held and crosses_granules(mesh, (axis,)))
    with _cache.REPLICAS_APART(new_value=apart):
        yield


@contextlib.contextmanager
def released(group: int | None) -> Iterator[None]:
    """Within the block, an `orthogonalized` whose run states no group joins `group` stacks of one shape at
    a time, all where None: a plan's release of the joined stacks' copies
    (`dew.training.planning.FitSearch`)."""
    token = _RELEASED.set(group)
    try:
        yield
    finally:
        _RELEASED.reset(token)


@contextlib.contextmanager
def joining() -> Iterator[list[int]]:
    """Within the block, a list holding, for each iteration traced that joined two or more stacks of one
    shape where its run states no group (`spread_stacks`), what a device's share of its joined sets holds
    at once by count (`joined_bytes`), read off the program the step traced: a step whose updates join none
    asks no release (`released(1)`), and the count orders where one asks it
    (`dew.training.planning.Parting`)."""
    joined: list[int] = []
    token = _JOINED.set(joined)
    try:
        yield joined
    finally:
        _JOINED.reset(token)


def joined_held[T](trace: Callable[[], T]) -> tuple[T, int]:
    """`trace()`'s result, and what the Newton-Schulz stacks it joined hold at once by count, summed over
    every iteration it traced (each of a run's Muon transforms, a param group's its own; `joined_bytes`):
    0 where it joined none, or traced nothing anew (JAX's trace cache)."""
    with joining() as joined:
        traced = trace()
    return traced, sum(joined)


def muon_leaf(node) -> bool:
    """A leaf of a tree of Muon's dimension numbers: a parameter's, or None for AdamW's."""
    return node is None or isinstance(node, optax.contrib.MuonDimensionNumbers)


def headed(stack: jax.Array, width: int | None) -> tuple[jax.Array, Callable[[jax.Array], jax.Array]]:
    """`stack`, `[batch, reduction, output]`, as one matrix a head where `width` is given, its output side
    `width` wide heads, `[batch * heads, reduction, width]`, and the reshape back; else as it is."""
    if width is None:
        return stack, lambda matrices: matrices
    batch, reduction, output = stack.shape
    if output % width:
        raise ValueError(f"an output side of {output} is no stack of heads {width} wide (`per_head`)")
    heads = jnp.transpose(stack.reshape(batch, reduction, output // width, width), (0, 2, 1, 3))
    return heads.reshape(batch * (output // width), reduction, width), lambda matrices: jnp.transpose(
        matrices.reshape(batch, output // width, reduction, width), (0, 2, 1, 3)).reshape(stack.shape)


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


def fans(x: jax.Array, numbers: optax.contrib.MuonDimensionNumbers) -> tuple[int, int]:
    """The fan in and fan out of each of `x`'s matrices (`as_matrices`): its reduction axes' sizes' product
    and its output axes'."""
    reduction, output = _axes(x, numbers)
    return math.prod(x.shape[axis] for axis in reduction), math.prod(x.shape[axis] for axis in output)


def as_matrices(x: jax.Array, numbers: optax.contrib.MuonDimensionNumbers
                ) -> tuple[jax.Array, Callable[[jax.Array], jax.Array]]:
    """`x` as a stack of its matrices, `[batch, reduction, output]`, and the reshape back: optax's layout for
    its Newton-Schulz (optax 0.2.8's `_compute_muon_reshape`, which it does not export), the axes `numbers`
    names neither reduction nor output the batch's, in order."""
    if x.ndim < 2:
        raise ValueError(f"Muon orthogonalizes matrices, and a leaf of rank {x.ndim} holds none")
    reduction, output = _axes(x, numbers)
    if set(reduction) & set(output):
        raise ValueError(f"{numbers} reads axes {sorted(set(reduction) & set(output))} of a leaf of shape "
                         f"{x.shape} as both reduction and output axes")
    batch = tuple(sorted(set(range(x.ndim)) - set(reduction) - set(output)))
    order = batch + reduction + output
    laid = tuple(x.shape[axis] for axis in order)
    flat = tuple(math.prod(x.shape[axis] for axis in axes) for axes in (batch, reduction, output))
    back = tuple(sorted(range(x.ndim), key=order.__getitem__))
    return x.transpose(order).reshape(flat), lambda matrices: matrices.reshape(laid).transpose(back)


def orthogonalized(updates: optax.Updates, numbers, coeffs, steps: int, eps: float,
                   preconditioning: Preconditioning = "frobenius",
                   algorithm: jax.lax.DotAlgorithmPreset | None = None, widths=None,
                   group: int | None = None) -> optax.Updates:
    """Each update `numbers` makes a stack of matrices of (`as_matrices`) orthogonalized by optax's
    Newton-Schulz on the matrices as they are stored (`newton_schulz`), in the run's numerics or `algorithm`
    (`ns_operands`), as Moonlight distributes it (arXiv 2502.16982, 3): each stack spread across the mesh's
    devices whole, each device iterating its own share, and handed back as the update lies. A matrix split
    across devices would exchange partial products at each of the iteration's products; spread whole, a
    step moves each matrix twice, there and back. The stacks of one shape are joined `group` at a time, all
    where None (`spread_stacks`), and padded so no device idles on a remainder: on a GH200 a 4B decision
    step's update ran its 222 TFLOP of products as 31 joined stacks at 0.74 of peak and as 317 stacks one at
    a time (`group=1`) at 0.58, 82 ms a step slower, where the joined copies held 11.3 GB more at the step's
    peak (row 5669); a run states its `group` (`OptimConfig`'s `ns_group`), else its plan does, joining
    them all unless the step fits only one at a time (`released`, row 5889). On a mesh
    with Explicit axes the spreading runs with them Auto (`jax.sharding.auto_axes`), where a constraint may
    name them and a split stack slices, each update leaving where it came; on one device, or none in
    context, each stack iterates whole. A tree of head `widths` (`head_widths`) splits an update's output
    side into heads, each one matrix."""
    mesh = jax.sharding.get_abstract_mesh()
    # A run's own group stands; else the plan's (`released`), whose joins a trace notes (`joining`).
    stated, group = group is not None, _RELEASED.get() if group is None else group
    spread = functools.partial(_spread_orthogonalized, numbers=numbers, coeffs=coeffs, steps=steps, eps=eps,
                               preconditioning=preconditioning, algorithm=algorithm, group=group,
                               stated=stated,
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
                           stated: bool) -> optax.Updates:
    """`orthogonalized`'s iteration over the mesh's Auto axes but a pipeline's stages: each replica's matrices
    (`REPLICA_AXES`, as a stack's first axis lies over them) joined, padded and split across that replica's
    devices, every other axis, each device iterating its own share within a `jax.shard_map`, so the
    iteration exchanges nothing and no matrix leaves its replica. A set whose stacks the replicas do not
    divide, which every replica holds alike (a layer's own matrix, replicated over the data axis as fully
    sharded data parallelism holds it), is spread over every device where the replicas share a host's links,
    and where they sit on hosts apart (`spread_on`) is iterated whole by each replica, spread over its other
    axes: no matrix moves across the hosts, whose replicas compute it alike, where the spread exchanged each
    device's share across them (an all-gather within each fsdp group and an all-to-all and permutes between
    the replicas, 4.8 MB a device of a 1.8 MB update over data 2 x fsdp 4, against 1.2 MB over fsdp 8;
    row 15427). Over a two-host pool's data 2 x fsdp 8, stacks joined and padded
    across the replicas were replicated on every device of both hosts (XLA's involuntary full
    rematerialization of a 9B's [28, 512, 4096], 235 MB a device, 2026-12-02), and a narrow iteration's
    polynomial, mapped over the batch (`symmetric_polynomial`), gathered each step's Gram products across them
    (tests/test_muon_spread.py). The stacks of one shape are joined `group` at a time (`spread_stacks`), a
    join of two or more where the run `stated` no group noted for a plan's release (`joining`)."""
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

    def iterated(mine: jax.Array, lying: tuple[str, ...], over: tuple[str, ...]) -> jax.Array:
        """`mine`, `[replicas, matrices, rows, columns]`, each of the replicas `lying` makes its matrices
        (one, every replica's alike, where `lying` is none), orthogonalized: each replica's padded and split
        across the devices of the axes `over`."""
        if algorithm is not None and jnp.iscomplexobj(mine):
            raise ValueError(f"ns_precision={algorithm.name} states real products, which a complex update's "
                             f"Newton-Schulz cannot take: state none, so it multiplies in complex64")
        within = math.prod(mesh.shape[axis] for axis in over)
        work = ns_operands(mine.dtype, preconditioning, algorithm)
        count = mine.shape[1]
        padded = mine if not count % within else jnp.pad(mine, ((0, 0), (0, -count % within), (0, 0), (0, 0)))
        shared = padded.reshape(mine.shape[0], within, -1, *mine.shape[2:])

        def own(share: jax.Array) -> jax.Array:
            # A device's share as one stack, so each product batches over one axis, as optax's do.
            flat = share.reshape(-1, *share.shape[3:]).astype(work)
            with configured_precision(algorithm):
                done = newton_schulz(flat, coeffs, steps, eps, preconditioning)
            return done.astype(mine.dtype).reshape(share.shape)

        if axes:
            spec = jax.sharding.PartitionSpec(lying or None, over or None)
            own = jax.shard_map(own, in_specs=spec, out_specs=spec, axis_names=set(axes), check_vma=False)
        done = own(shared).reshape(padded.shape)
        return done if padded is mine else done[:, :count]

    leaves, structure = jax.tree.flatten(updates)
    stacks = []
    for leaf, shape, width in zip(leaves, jax.tree.leaves(numbers, is_leaf=muon_leaf),
                                  jax.tree.leaves(widths, is_leaf=lambda node: node is None), strict=True):
        matrices, back = as_matrices(leaf, shape)
        heads, apart = headed(matrices, width)
        stacks.append((heads, lambda done, back=back, apart=apart: back(apart(done))))
    done: list[jax.Array | None] = [None] * len(leaves)
    sets = spread_stacks([stack for stack, _ in stacks], group)
    joined = None if stated else _JOINED.get()
    sizes: list[int] = []
    for members in sets:
        parts = [stacks[index][0] for index in members]
        lying, over = placed(parts)
        if joined is not None and len(members) > 1:
            # A joined set's share a device of the devices it spreads over: its replicas' and theirs.
            sizes.append(joined_bytes(parts, math.prod(mesh.shape[axis] for axis in (*lying, *over)),
                                      ns_operands(parts[0].dtype, preconditioning, algorithm)))
        apart = math.prod(mesh.shape[axis] for axis in lying)
        starts = np.cumsum([0, *(part.shape[0] // apart for part in parts)])
        if apart == 1:
            # One replica's stacks joined along their first axis, as a stack of layers is read row by row
            # (a stage-local run's update, `dew.training.stages`), and cut back along it.
            whole = parts[0] if len(parts) == 1 else jnp.concatenate(parts)
            orthogonal = iterated(whole.reshape(1, *whole.shape), lying, over).reshape(whole.shape)
            taken = [orthogonal[start:end] for start, end in itertools.pairwise(starts)]
        else:
            # Each replica's own matrices joined beside each other (`[replicas, matrices]`), so the join
            # moves none across replicas.
            mine = [part.reshape(apart, -1, *part.shape[1:]) for part in parts]
            orthogonal = iterated(jnp.concatenate(mine, axis=1), lying, over)
            taken = [orthogonal[:, start:end].reshape(part.shape)
                     for part, start, end in zip(parts, starts[:-1], starts[1:], strict=True)]
        for index, matrices in zip(members, taken, strict=True):
            done[index] = stacks[index][1](matrices)
    if joined is not None and sizes:
        joined.append(sum(sizes))
    return jax.tree.unflatten(structure, done)


def spread_stacks(stacks: Sequence[jax.Array | jax.ShapeDtypeStruct], group: int | None) -> list[list[int]]:
    """The stacks `orthogonalized` iterates as one, by their places in `stacks`: those of one matrix shape and
    dtype together, `group` of them at a time (all where None), each set joined into one stack (a copy) and
    padded with zero matrices to a multiple of the devices it spreads over, a set of one its devices divide
    iterated as it lies. Every product of a set is one batched product: the fewer sets, the fewer and larger
    the products and the more the copies hold (row 5669)."""
    if group is not None and group < 1:
        raise ValueError(f"Muon groups at least one stack, got {group}")
    alike: dict[tuple[tuple[int, ...], str], list[int]] = {}
    for index, stack in enumerate(stacks):
        alike.setdefault((tuple(stack.shape[1:]), str(stack.dtype)), []).append(index)
    return [members[start:start + (group or len(members))] for members in alike.values()
            for start in range(0, len(members), group or len(members))]


def joined_bytes(stacks: Sequence[jax.Array | jax.ShapeDtypeStruct], devices: int, work) -> int:
    """The most bytes one of `devices` holds at once of the iteration of `stacks`, of one matrix shape and
    dtype, joined into one (`spread_stacks`) and iterated in `work` (`ns_operands`): its share of the
    padded joined stack's matrices, each held as the joined copy, its padding and its result in the stacks'
    dtype, as the operand, the iterate and its product in `work`, and as three Gram-side squares (the Gram
    product, its square and the polynomial) of its shorter side in `work`. Each value counted once, by its
    logical size: an estimate, which orders a plan's release (`dew.training.planning.Parting`) and rules
    none out, as XLA's buffers can hold more (a spectral preconditioning's SVD writes its whole U and V
    under NVIDIA's Jacobi lowering, eighty times this count on two 2 x 1024 float32 stacks; layout copies;
    a portable SYRK's wider intermediates)."""
    matrices = sum(stack.shape[0] for stack in stacks)
    rows, columns = stacks[0].shape[1:]
    side, wide = min(rows, columns), jnp.dtype(work).itemsize
    each = rows * columns * (3 * jnp.dtype(stacks[0].dtype).itemsize + 3 * wide) + 3 * side * side * wide
    return -(-(matrices + -matrices % devices) // devices) * each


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
    scalings ran as passes of their own, 50 ms of row 5669's step). A step is one product applied,
    `(a I + b A + c A²) X`: the iterate's own term added to the polynomial on the Gram side, the short one,
    where `a X + B X` summed after the product read and wrote the whole stack once more (row 5669: on a
    GH200 the 4B's stacks' Newton-Schulz 330.5 to 305.9 ms, its decision step at four rows 3,768 to
    3,753 ms, its peak 84.5 to 84.7 GB)."""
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
        return applied(symmetric_polynomial(a, triple, symmetric=True), matrices)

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

    firsts = {"frobenius": base, "spectral": base, "aol": aol, "schatten": schatten}
    if preconditioning not in firsts:
        raise ValueError(f"Muon's preconditioning is one of {sorted(firsts)}, got {preconditioning!r}")
    if preconditioning == "frobenius":
        x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + eps)
    elif preconditioning == "spectral":
        x = x / (jnp.linalg.norm(x, ord=2, axis=(-2, -1), keepdims=True) + eps)
    table = jnp.asarray(coeffs).astype(x.dtype)
    triples = [table] * steps if table.ndim == 1 else [table[index] for index in range(table.shape[0])]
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
