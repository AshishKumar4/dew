"""The compute copies of the parameters the forward reads narrower than it stores them.

A model that computes in bf16 over fp32 parameters casts each weight to
bf16 where it reads it, every step: on CUDA a kernel of its own per read
that reads four bytes and writes two. Instead the update writes each such
weight's bf16 copy once, as it commits (`TrainState.compute`), and the
forward is handed the copies beside the parameters (`COPIES`, a tree of the
parameters' paths): each read the model makes through its narrowing cast
(`dew.nn.copies.compute_read`, under `NARROW_READ`) takes the copy's value
and the cast's derivative. So the step differentiates the fp32 masters
alone, as it does without copies, and its arithmetic is the cast's bit for
bit: each read's cotangent crosses devices in the compute dtype (the gathered
copy's reduce-scatter) and is widened where it is read, and every sum of
them, over a weight's several reads (a tied table's lookup and head), a
loop's passes, a window's microbatches and the commit, is fp32. A weight one
narrowing read reads once (`Reads.once`: a scanned stack's layer each its
slice), in a window of one microbatch under no loss scale, is differentiated
at its copy instead (`at_copies`): its one read's cotangent is its gradient,
in the compute dtype, as exact as its widening, and the update widens it in
each of its reads (an optimizer that widens each gradient itself,
`dew.optim.widens`, in its own reads; any other as the step hands it over,
`dew.training.transaction._handed`). Widened at the read, a gradient the
update reads more than once was a second copy of its weight in fp32 from the
backward to the update (an expert bank's, read by the norm, the clip and
Muon's stack), and a scanned stack's, its rows written whole in fp32 as the
scan formed them, was a second stack of its weights in fp32.

Which weights: the trainable parameters some of whose reads in the loss are
that cast, all to one dtype (`program_reads`' `casts`,
`dew.nn.programs.narrowed_reads`), followed through calls, loops, branches,
per-shard maps and custom derivatives' primals (an expert bank's dispatch);
their other reads read the master as they do without copies (a tied table's
lookup gathers its fp32 rows, their cotangents summed in fp32). A parameter its
forward reads as stored alone (a norm's scale, a bias, a router's gate, a
Mamba layer's `A_log`, `dt_bias` and convolution) has none. The plan decides
what is held, never what is computed: a read with no copy beside it casts as
before.

A looped block's matrices a window hands whole to each device
(`HandedCopies`) are handed as their copies, stacked, at their paths in
`COPIES`, and differentiated at a port of the master's dtype beside them
(`GATHERED_COPY`), whose cotangent is each device's fp32 partial sum the
commit reduces once.

Where: on every GPU, where XLA runs each such cast as a kernel of its own
apart from the matmul; `chosen(narrow_copies='off')` turns them off for a
run that measures them costing more than they save (docs/performance.md).
A TPU fuses the cast into the matmul, so the copy there only adds writes.
"""

import math
from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
from jax.extend import core

from dew.batch import FROZEN, Variables, merge, select, under_roots
from dew.nn.kernels.options import OuterProgram, owned_program
from dew.nn.programs import mixed_reads, narrowed_reads, pruned, readers
from dew.nn.protocols import COPIES, COPIES_SCOPE, GATHERED_COPY, NARROW_READ
from dew.nn.residuals import GATHERED_WEIGHTS
from dew.nn.sharding import handed_layout, manual_map, reordered_placement, spec_partitions


class Reads(NamedTuple):
    """How a program reads the leaves of a tree it takes first (`program_reads`), each by its path: those
    some of whose reads are a model's narrowing reads (`read_through`), all to one narrower float dtype,
    with that dtype (`casts`), every one it reads at all (`read`), and, where asked, those a value of its
    other inputs meets outside a product (`mixed`, `programs.mixed_reads`: a Mamba layer's `A_log` decaying
    each step of its rows), in its live equations alone; and of the casts, those each of whose elements one
    narrowing read reads once (`once`, `programs.narrowed_reads`' `once`), whose gradient a step takes at its
    copy (`at_copies`)."""

    casts: dict[tuple[str, ...], jnp.dtype]
    read: frozenset[tuple[str, ...]]
    mixed: frozenset[tuple[str, ...]] = frozenset()
    once: frozenset[tuple[str, ...]] = frozenset()


def program_reads(closed: core.Jaxpr, tree: Variables, within: tuple[str, ...] = (), *,
                  mixed: bool = False) -> Reads:
    """Index live uses of weights under the mapping `within`. JAX removes dead selectors but
    preserves effectful reads. Non-dictionary leaves cannot receive a copied overlay."""
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    live = pruned(closed.jaxpr)
    held = [(tuple(key.key for key in path)[len(within):], leaf, var)
            for (path, leaf), var in zip(leaves, live.invars[:len(leaves)], strict=True)
            if under_roots(path, (within,))
            and all(isinstance(key, jax.tree_util.DictKey) for key in path)]
    matrices = [var for _, _, var in held]
    reads = narrowed_reads(live, matrices, taken=read_through, at_master=_gathered)
    narrowed = dict(zip((path for path, _, _ in held), reads, strict=True))
    casts = {path: read.dtype for path, read in narrowed.items() if read.dtype is not None}
    used = readers(live)
    met = mixed_reads(live, matrices, live.invars[len(leaves):]) if mixed else [False] * len(held)
    return Reads(casts, frozenset(path for path, _, var in held if var in used),
                 frozenset(path for (path, _, _), mixes in zip(held, met, strict=True) if mixes),
                 frozenset(path for path, read in narrowed.items() if read.dtype is not None and read.once))


def read_through(cast: core.JaxprEqn) -> bool:
    """Whether `cast`, a narrowing conversion of a parameter, is a model's narrowing read of it, the one
    place that read takes a compute copy where the forward is handed one (`dew.nn.copies.read_narrow`,
    under `NARROW_READ`, one of the scopes its name stack holds): a cast anywhere else takes none, so no copy
    is held that no read takes."""
    return any(scope.name == NARROW_READ for scope in cast.source_info.name_stack.stack)


def _gathered(cast: core.JaxprEqn) -> bool:
    """A gathered master narrows once on the wire. Its transpose reduces
    every reader's partials in the master dtype (`sharding.narrowly`).
    """
    return any(scope.name == GATHERED_WEIGHTS for scope in cast.source_info.name_stack.stack)


def narrowed(variables: Variables, paths: dict[tuple[str, ...], jnp.dtype]) -> Variables:
    """The `params` leaves at `paths` cast to their dtypes, nested as in
    `variables` (`compute`'s tree)."""
    chosen = select(variables, lambda path: path[0] == "params" and path[1:] in paths)
    with jax.named_scope(COPIES_SCOPE):
        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf.astype(paths[tuple(key.key for key in path)[1:]]), chosen)


class HandedCopies(NamedTuple):
    """A looped block's matrices a window holds a whole copy of on each device of `axes` (the step's gathered
    axes of more than one device, `sharding.stacked_axes`, in `mesh`'s order) by their `paths` under `params`
    (`loop_gathering.summed_reads`'): made once a window (`forward_copies`), their gradients each device's
    partial sum until its commit reduces them (`dew.training.folded_partials`). `per_path` records
    subsets of `axes` for leaves whose exchange-owned axes stay split in place; `released` records
    storage-only axes gathered once at handoff and sliced back at commit."""

    paths: tuple[tuple[str, ...], ...]
    axes: tuple[str, ...]
    mesh: jax.sharding.Mesh
    per_path: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()
    released: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()

    def axes_for(self, path: tuple[str, ...]) -> tuple[str, ...]:
        """Stacking axes for `path` (`self.axes` unless `per_path` narrows it)."""
        for entry_path, entry_axes in self.per_path:
            if entry_path == path:
                return entry_axes
        return self.axes

    def released_for(self, path: tuple[str, ...]) -> tuple[str, ...]:
        """Storage-only axes materialized once at handoff and restored at commit for `path`."""
        for entry_path, entry_axes in self.released:
            if entry_path == path:
                return entry_axes
        return ()

    def apart(self, whole: frozenset[tuple[str, ...]]) -> Self | None:
        """The copies but those of `whole`, matrices no handed copy can serve: those the loss reads beside
        its rows outside a product (`Reads.mixed`: a Mamba layer's `A_log`), which a handed copy, typed
        reduced, cannot meet, and those the step's projection computes anew (`projected_anew`), of whose
        stored value a stack would be: the gathered region reads them whole, as it reads every matrix
        where none is handed. None where none is left."""
        paths = tuple(path for path in self.paths if path not in whole)
        per_path = tuple((path, entry) for path, entry in self.per_path if path not in whole)
        released = tuple((path, entry) for path, entry in self.released if path not in whole)
        return self._replace(paths=paths, per_path=per_path, released=released) if paths else None


def dict_keys(path) -> tuple[str, ...]:
    """A tree path's dictionary keys, a box's attribute among them dropped: a leaf's path under `params`."""
    return tuple(str(key.key) for key in path if isinstance(key, jax.tree_util.DictKey))


def projected_anew(objective, params: Variables) -> frozenset[tuple[str, ...]]:
    """The trained parameters a step's projection computes anew before its forward reads them
    (`Objective.projected`, `updated=False`: an AltUp layer's clamped prediction coefficients, an
    objective's own constraint), by path under `params`, read off its trace: a copy of the stored value,
    or a window's stack of it, would hand the forward the unprojected one, so they are planned none, and
    each read casts the projected value."""
    closed, out = jax.make_jaxpr(lambda params: objective.projected(params, updated=False),
                                 return_shape=True)(params)
    given = dict(zip((dict_keys(path) for path, _ in jax.tree_util.tree_leaves_with_path(params)),
                     closed.jaxpr.invars, strict=True))
    made = zip((dict_keys(path) for path, _ in jax.tree_util.tree_leaves_with_path(out)),
               closed.jaxpr.outvars, strict=True)
    return frozenset(path for path, var in made if var is not given.get(path))


def stored_root(variables: Variables, within: Variables) -> tuple[str, ...] | None:
    """Where `within`, a part of the variables `variables` (an objective's looped decoder's,
    `Objective.looped`: a decision objective's backbone), is stored among them: its dictionary keys in the
    first collection of trained parameters and their frozen base it holds (a head-only run's backbone is
    frozen whole), () where it is all of them; None where it holds neither or its part lies at no place or
    two (a rebuilt tree, an alias), so no one place is its."""
    collection = next((name for name in ("params", FROZEN) if name in within), None)
    if collection is None:
        return None
    part = within[collection]
    roots = [dict_keys(path) for path, tree in jax.tree_util.tree_leaves_with_path(
        variables.get(collection, {}), is_leaf=lambda tree: tree is part) if tree is part]
    return roots[0] if len(roots) == 1 else None


def _lead_axes(sharding, mesh: jax.sharding.Mesh, lead_size: int) -> tuple[str, ...] | None:
    """Leading stacking axes carried by `sharding` on `mesh` when its product matches `lead_size`."""
    from dew.mesh import mesh_axes

    if not isinstance(sharding, jax.sharding.NamedSharding) or sharding.mesh != mesh:
        return None
    parts = spec_partitions(sharding.spec)
    if not parts or parts[0] is None:
        return None
    cand = mesh_axes(parts[0])
    return cand if math.prod(mesh.shape[a] for a in cand) == lead_size else None


def _released_axes(sharding, param_spec: jax.sharding.PartitionSpec | None,
                   mesh: jax.sharding.Mesh, leaf_axes: tuple[str, ...]) -> tuple[str, ...]:
    """Storage axes present on `param_spec` that `sharding` dropped past its leading stack dim."""
    from dew.mesh import spec_axes

    if param_spec is None or not isinstance(sharding, jax.sharding.NamedSharding) or sharding.mesh != mesh:
        return ()
    trailing = spec_axes(jax.sharding.PartitionSpec(*spec_partitions(sharding.spec)[1:]))
    drop = spec_axes(param_spec) - set(leaf_axes) - trailing
    return tuple(a for a in mesh.axis_names if a in drop and mesh.shape[a] > 1)


def handed_shardings(mesh: jax.sharding.Mesh, handed: Variables | None, param_shardings: Variables,
                     rules) -> tuple[Variables | None, tuple[str, ...]]:
    """Placements for `compute[GATHERED_COPY]` and its stacking axes, retaining non-stacked parameter axes
    (row 17651) and honoring per-leaf non-exchange stacking subsets and released storage axes."""
    from dew.mesh import FSDP_AXIS
    from dew.nn.backbones.loop_gathering import gathered_axes, stream_axes
    from dew.nn.sharding import handed_spec, stacked_axes

    default_axes = stacked_axes(mesh, gathered_axes(stream_axes(rules)))
    if handed is None:
        return None, default_axes
    fsdp = stacked_axes(mesh, (FSDP_AXIS,))
    leaves = jax.tree.leaves(handed)
    found_axes: set[str] = set()
    for leaf in leaves:
        if (cand := _lead_axes(getattr(leaf, "sharding", None), mesh, leaf.shape[0])) is not None:
            found_axes.update(cand)
    axes = tuple(a for a in mesh.axis_names if a in found_axes) if found_axes else default_axes
    if (not found_axes and leaves and math.prod(mesh.shape[a] for a in axes) != leaves[0].shape[0]
            and math.prod(mesh.shape[a] for a in fsdp) == leaves[0].shape[0]):
        axes = fsdp
    by_path = {dict_keys(path): sh for path, sh in jax.tree_util.tree_leaves_with_path(param_shardings)}

    def leaf_sharding(path, leaf):
        leaf_sh = getattr(leaf, "sharding", None)
        leaf_axes = _lead_axes(leaf_sh, mesh, leaf.shape[0])
        if leaf_axes is None:
            leaf_axes = (axes if math.prod(mesh.shape[a] for a in axes) == leaf.shape[0]
                         else fsdp if math.prod(mesh.shape[a] for a in fsdp) == leaf.shape[0] else axes)
        key = dict_keys(path)
        param_sh = by_path.get(key)
        rel = _released_axes(leaf_sh, param_sh.spec, mesh, leaf_axes) if param_sh is not None else ()
        return jax.sharding.NamedSharding(
            mesh,
            handed_spec(param_sh.spec, leaf.ndim - 1, leaf_axes, rel)
            if param_sh is not None else jax.sharding.PartitionSpec(leaf_axes),
            memory_kind=(param_sh.memory_kind if param_sh is not None else None),
        )

    return jax.tree_util.tree_map_with_path(leaf_sharding, handed), axes


def handed_gradient_shardings(mesh: jax.sharding.Mesh, param_shardings, gradient, params,
                              axes: tuple[str, ...], *, copies: Variables | None = None):
    """Placements for accumulated gradients, stacking handed-copy partials over each leaf's stacking axes
    while retaining every non-stacked/non-released parameter axis (rows 17651, 21799, 21802)."""
    from dew.mesh import spec_axes
    from dew.nn.sharding import handed_spec

    if gradient is None:
        return None
    copy_specs = ({dict_keys(path): sh for path, sh in jax.tree_util.tree_leaves_with_path(copies)}
                  if copies is not None else {})

    def placed(path, spec, held, param):
        if held.ndim != param.ndim + 1:
            return spec
        key = dict_keys(path)
        copy_sh = copy_specs.get(key)
        held_sh = getattr(held, "sharding", None)
        if (leaf_axes := _lead_axes(copy_sh, mesh, held.shape[0])) is not None:
            rel = _released_axes(copy_sh, spec.spec, mesh, leaf_axes)
        elif (leaf_axes := _lead_axes(held_sh, mesh, held.shape[0])) is not None:
            rel = _released_axes(held_sh, spec.spec, mesh, leaf_axes)
        else:
            non_split = tuple(a for a in axes if a not in spec_axes(spec.spec))
            leaf_axes = (
                axes if math.prod(mesh.shape[a] for a in axes) == held.shape[0]
                else non_split if non_split and math.prod(mesh.shape[a] for a in non_split) == held.shape[0]
                else axes)
            rel = ()
        return jax.sharding.NamedSharding(mesh, handed_spec(spec.spec, param.ndim, leaf_axes, rel),
                                          memory_kind=spec.memory_kind)

    return jax.tree_util.tree_map_with_path(placed, param_shardings, gradient, params)


def _handed_over(entries: list[tuple[tuple[str, ...], jax.sharding.PartitionSpec]],
                 mesh: jax.sharding.Mesh,
                 param_specs: dict[tuple[str, ...], jax.sharding.PartitionSpec] | None = None
                 ) -> HandedCopies:
    """`HandedCopies` from `(path, spec)` entries, recording per-leaf stacking subsets and released axes."""
    from dew.mesh import spec_axes

    leads: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    released: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen: set[str] = set()
    for path, spec in entries:
        parts = spec_partitions(spec)
        lead = parts[0] if parts else None
        leaf_axes = (lead,) if isinstance(lead, str) else tuple(lead or ())
        leads.append((path, leaf_axes))
        seen.update(leaf_axes)
        if param_specs is not None and (p_spec := param_specs.get(path)) is not None:
            trailing = spec_axes(jax.sharding.PartitionSpec(*parts[1:]))
            drop = spec_axes(p_spec) - set(leaf_axes) - trailing
            if leaf_rel := tuple(a for a in mesh.axis_names if a in drop and mesh.shape[a] > 1):
                released.append((path, leaf_rel))
    axes = tuple(a for a in mesh.axis_names if a in seen)
    per_path = tuple((path, leaf_axes) for path, leaf_axes in leads if leaf_axes != axes)
    return HandedCopies(tuple(path for path, _ in leads), axes, mesh, per_path, tuple(released))


def stacked_in(gradient: Variables | None, params: Variables) -> HandedCopies | None:
    """The copies a window's gradient sums stack (`HandedCopies`), read off its own sums: those of one more
    dimension than their matrix, a device's partial sum each, over the axes that dimension lies on; None
    where it stacks none. The copies the window was laid out for, whichever step's they were (a step's own
    are `handed_in`'s)."""
    if gradient is None:
        return None
    stacked = [(dict_keys(path), held) for (path, held), matrix in zip(
        jax.tree_util.tree_leaves_with_path(gradient), jax.tree.leaves(params), strict=True)
        if held.ndim == matrix.ndim + 1]
    if not stacked:
        return None
    param_specs = {
        dict_keys(path): sh.spec
        for path, matrix in jax.tree_util.tree_leaves_with_path(params)
        if isinstance(sh := getattr(matrix, "sharding", None), jax.sharding.NamedSharding)
    }
    return _handed_over([(path, held.sharding.spec) for path, held in stacked], stacked[0][1].sharding.mesh,
                        param_specs)


def handed_in(placement: Variables | None, params: Variables | None = None) -> HandedCopies | None:
    """The handed copies a state's compute holds (`forward_copies`' `GATHERED_COPY`), read off its placement
    (a step's `Placement.compute`, a `NamedSharding` a leaf, the traced arrays' types carrying none on Auto
    axes): their paths, and the axes their stack lies over (its leading axis's) on the placement's mesh;
    None where it holds none."""
    held = {} if placement is None else placement.get(GATHERED_COPY, {})
    leaves = jax.tree_util.tree_leaves_with_path(held)
    if not leaves:
        return None
    param_specs = None if params is None else {
        dict_keys(path): sh.spec if isinstance(sh, jax.sharding.NamedSharding) else sh.sharding.spec
        for path, sh in jax.tree_util.tree_leaves_with_path(params)
        if isinstance(sh, jax.sharding.NamedSharding)
        or isinstance(getattr(sh, "sharding", None), jax.sharding.NamedSharding)
    }
    return _handed_over([(dict_keys(path), sh.spec) for path, sh in leaves], leaves[0][1].mesh, param_specs)


def forward_copies(variables: Variables, copies: dict[tuple[str, ...], jnp.dtype],
                   handed: HandedCopies | None) -> Variables:
    """What a state holds beside its parameters for its forward (its `compute`): the copies `copies` plans
    (`narrowed`) and, where a window hands its looped block's matrices (`handed`), each one's stacked copy
    as the step reads it (its compute copy where it holds one), `GATHERED_COPY`'s, at its path
    (`loop_gathering.handed_copy`)."""
    from dew.nn.backbones.loop_gathering import handed_copies

    paths = frozenset(() if handed is None else handed.paths)
    # A handed matrix's forward reads its stack alone (`forward_variables`), made from its copy, which the
    # state holds no longer: each is held once, as the step reads it.
    own = {path: dtype for path, dtype in copies.items() if path not in paths}
    narrow = narrowed(variables, own) if own else {}
    if handed is None:
        return narrow
    cast = {path: dtype for path, dtype in copies.items() if path in paths}
    params = merge(variables["params"], narrowed(variables, cast)["params"]) if cast else variables["params"]
    block = handed_copies(params, handed.axes, handed.mesh, lambda path, _: path in paths, scope=("params",),
                          per_path=handed.axes_for if handed.per_path else None,
                          released_for=handed.released_for if handed.released else None)
    return {**narrow, GATHERED_COPY: block}


def forward_variables(variables: Variables, compute: Variables | None) -> Variables:
    """The variables the forward reads: the parameters as they are, beside their compute copies at their
    paths (`COPIES`), each read through `compute_read`; where a window hands its looped block's matrices,
    their stacked copies at those paths in place of the parameters' own, and the port each is differentiated
    at (`GATHERED_COPY`): the handed copy in its master's dtype, whose value no read takes (each takes its
    copy's) and whose cotangent is each device's partial sum of the block's reads, in fp32. A parameter the
    step's projection computes anew holds no copy (`projected_anew`), so the projected value is read."""
    if compute is None:
        return variables
    copies, handed = compute.get("params", {}), compute.get(GATHERED_COPY)
    if not handed:
        return {**variables, COPIES: copies}
    masters = _by_path(variables["params"])
    port = jax.tree_util.tree_map_with_path(lambda path, copy: copy.astype(masters[dict_keys(path)].dtype),
                                            handed)
    return {**variables, COPIES: merge(copies, handed), GATHERED_COPY: port}


def _by_path(tree: Variables) -> dict[tuple[str, ...], jax.Array]:
    """`tree`'s leaves by their dictionary keys (`dict_keys`)."""
    return {dict_keys(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}


def narrow_copies(state) -> bool:
    """Whether a step the trainer composes over `state` holds compute copies, of the parameters each of whose
    reads is a narrowing one (`Reads.casts`): on every GPU but one whose row measured them off, for a state
    that trains parameters. They are read off the loss its first attempt reads as the trainer traced it for
    its shapes (`state_reads`; `dew.training.transaction.traced_loss`: its update a window of microbatches,
    each step read in its split, its committed updates among its inputs, the state's variables its first
    inputs), in place of a trace of its own: a trace of a Qwen3.5-4B step's loss is seconds of its compile
    (row 4260). A frozen collection beside the parameters takes none and keeps none from them (row 16704)."""
    from dew.nn.kernels.generation import Choice, backend, chosen_kernel

    return (chosen_kernel(Choice.NARROW_COPIES, 'on' if backend() == 'gpu' else 'off') == 'on'
            and bool(state.variables.get("params")))


def state_reads(state, traced: core.Jaxpr, *, mixed: bool = False) -> Reads:
    """How `traced`, a step's loss whose first inputs are `state`'s variables, reads its parameters
    (`program_reads` under `params`): once, for its narrow copies and, `mixed`, for those its window holds."""
    variables = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), state.variables)
    return program_reads(traced, variables, ("params",), mixed=mixed)


def held_copies(compute: Variables | None) -> dict[tuple[str, ...], jnp.dtype]:
    """The narrow copies a state's `compute` holds (`narrowed`'s tree, its `params`; a looped block's handed
    copies beside them are no narrow copies), by path under `params`, each its dtype: the plan of the program
    that made them, none for a state that holds none."""
    if compute is None:
        return {}
    return {tuple(key.key for key in path)[1:]: jnp.dtype(leaf.dtype)
            for path, leaf in jax.tree_util.tree_flatten_with_path({"params": compute.get("params", {})})[0]}


def holds_copies(compute: Variables | None, copies: dict[tuple[str, ...], jnp.dtype],
                 handed: Variables | None = None) -> bool:
    """Whether a state's `compute` holds the narrow copies `copies` plans (`held_copies`) and the handed
    copies `handed` lays out (a step's `GATHERED_COPY` tree, of arrays or shapes; none where None), path by
    path, of their shapes and dtypes: a step reads the state with its own, made where it does not
    (`dew.training.compiler.StepCompiler.runner`), and a plan's fit counts them built where it does not
    (`dew.training._candidates`)."""
    def laid(tree: Variables | None) -> dict:
        return {dict_keys(path): (tuple(leaf.shape), jnp.dtype(leaf.dtype))
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree or {})}

    # A handed matrix's copy is its stack alone (`forward_copies`).
    stacked = laid(handed)
    return (held_copies(compute) == {path: jnp.dtype(dtype) for path, dtype in copies.items()
                                     if path not in stacked}
            and laid((compute or {}).get(GATHERED_COPY)) == stacked)


def at_copies(once: frozenset[tuple[str, ...]], copies: dict[tuple[str, ...], jnp.dtype], *, window: int,
              scaled: bool, apart: bool) -> frozenset[tuple[str, ...]]:
    """The parameters whose gradient a step takes at their compute copies, in the copy's dtype: of those it
    holds a copy of (`copies`), the ones one narrowing read reads once (`once`, `Reads.once`), so that read's
    cotangent is the whole gradient, as exact as its widening; in a window of one microbatch, which sums no
    gradients and pools none apart (`apart`), under no loss scale, whose division would round it. Every
    optimizer reads them widened as before: one that widens each gradient itself (`dew.optim.widens`) in
    its reads, any other, a caller's own optax transformation among them, in its parameter's dtype as the
    step hands it over (`dew.training.transaction._handed`), the same values. Their gradient is held in the
    compute dtype from the backward to the update, where in fp32 it was a second copy of the parameter's
    width (a B300's reduce-scattered expert bank: 128 MiB a bank a layer on each device), and a scanned
    stack's rows were written whole in fp32 (a routed decoder's expert banks, which update after the
    backward: twice its gradients' bytes a layer)."""
    if window != 1 or scaled or apart:
        return frozenset()
    return frozenset(path for path in once if path in copies)


def narrowing(copies: dict[tuple[str, ...], jnp.dtype], out_shardings, handed: HandedCopies | None = None
              ) -> OuterProgram:
    """The program a step's state runs to make what it holds for its forward (`forward_copies`: its
    narrowed copies of its weights and a window's handed copies), placed by `out_shardings`, compiled
    through Dew's compile point: the one program a run's first step runs and a run compiled ahead compiles
    for it (`dew.training.ahead.started`)."""
    return owned_program(lambda variables: forward_copies(variables, copies, handed),
                         out_shardings=out_shardings)


def with_partials(gradient: Variables, partials: Variables, handed: HandedCopies, placed: Variables
                  ) -> Variables:
    """Pool a copy's partials at the matrix's full path under the objective's parameters.
    A use outside the loop, such as a tied readout, contributes its own gradient too. Add each
    shard once across replicas, so `folded_partials` reduces both contributions at commit: into
    its own window of the device's copy alone, the rest of the copy as it was (no value the copy's
    size made beside it: three expert stacks' zeros, write and select cost a step 26.4 GB)."""
    stacked = {dict_keys(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(partials)}

    def joined(path, own: jax.Array, sharding: jax.sharding.NamedSharding) -> jax.Array:
        stack = stacked.get(dict_keys(path))
        if stack is None:
            return own
        key = dict_keys(path)
        layout = handed_layout(sharding.spec, own.ndim, handed.axes_for(key), handed.released_for(key))

        def added(local: jax.Array, shard: jax.Array) -> jax.Array:
            # The shard's window of the device's copy (`local`, the stack's one place): each dimension
            # split by `handed.axes` at the device's index along those axes; non-handed shards match in place.
            starts: list[int | jax.Array] = [0] * (shard.ndim + 1)
            for dim, axes in layout.handed_splits:
                if axes:
                    starts[dim + 1] = jax.lax.axis_index(axes) * shard.shape[dim]
            share = shard.astype(local.dtype)[None]
            if layout.replicas:
                # The first replica of the shard adds it; every other adds nothing.
                share = jnp.where(jax.lax.axis_index(layout.replicas) == 0, share, jnp.zeros_like(share))
            window = jax.lax.dynamic_slice(local, starts, share.shape)
            return jax.lax.dynamic_update_slice(local, window + share, starts)
        return manual_map(added, in_specs=(layout.stack, layout.inserted), out_specs=layout.stack)(
            stack, reordered_placement(own, sharding.spec, layout.inserted))
    return jax.tree_util.tree_map_with_path(joined, gradient, placed)


def folded_partials(gradient: Variables, handed: HandedCopies, placed: Variables) -> Variables:
    """`gradient` with each of `handed`'s stacked partial sums (`with_partials`) reduced once to its
    parameter's placement (`placed`'s), in one explicit program over the stack's axes (`manual_map`, which
    places each operand as its spec does where the mesh's axes are Explicit): each that splits a
    dimension of the parameter, in the order the placement splits it, reduce-scatters each device's partial
    onto its shard, and those that split none (the replicas') sum what is left."""
    paths = frozenset(handed.paths)

    def folded(path, grad: jax.Array, sharding: jax.sharding.NamedSharding) -> jax.Array:
        if dict_keys(path) not in paths:
            return grad
        key = dict_keys(path)
        leaf_axes, leaf_released = handed.axes_for(key), handed.released_for(key)
        layout = handed_layout(sharding.spec, grad.ndim - 1, leaf_axes, leaf_released)

        def reduced(local: jax.Array, _axes=leaf_axes, _rel=leaf_released) -> jax.Array:
            whole = local[0]
            for dim, axes in layout.splits:
                for axis in axes:
                    if axis in _axes:
                        whole = jax.lax.psum_scatter(whole, axis, scatter_dimension=dim, tiled=True)
                    elif axis in _rel:
                        size = whole.shape[dim] // jax.lax.axis_size(axis)
                        whole = jax.lax.dynamic_slice_in_dim(
                            whole, jax.lax.axis_index(axis) * size, size, axis=dim)
            return jax.lax.psum(whole, layout.replicas) if layout.replicas else whole
        folded_out = manual_map(reduced, in_specs=layout.stack, out_specs=layout.aligned)(grad)
        return reordered_placement(folded_out, layout.aligned, sharding.spec)
    return jax.tree_util.tree_map_with_path(folded, gradient, placed)
