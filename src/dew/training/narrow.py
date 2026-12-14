"""The narrow copies of the parameters the forward reads.

A model that computes in bf16 over fp32 parameters casts each weight to
bf16 in the forward, every step: on CUDA a kernel of its own per weight
that reads four bytes and writes two, and in the backward a second that
widens the weight's bf16 gradient to fp32 before the optimizer reads it.
Instead the update writes each such weight's bf16 copy (`TrainState.compute`)
from the new fp32 value, the forward reads the copy, and the gradient
reaches the update in bf16, which widens it as it reads it. The copy is the
cast the forward made, so the forward and the gradient are bitwise the
same; the update's fused arithmetic rounds otherwise (an fp32 multiply-add
contracted or not), every accumulation still fp32.

Which weights: the parameters whose one use in the loss is that cast
(`program_reads`' `casts`: `dew.nn.programs.narrow_reads`, read `alone`). A
weight used twice, as a tied embedding's table is, sums its cotangents where
it is used; read through a bf16 copy those sums would be bf16 where they are
fp32 now, so such a weight keeps its fp32 read. A call the loss passes the
weight into unchanged (`pjit`, a rematerialized region, a scan over stacked
layers) is followed, and so is the stack a scanned run builds of its layers'
weights, whose cast is the stack of their casts; any other use, a custom
VJP's primal included, keeps it.

A step that pools several microbatches into one update, by accumulation or
a batch read in parts, reads one set of copies through its window and
rewrites them as it commits. Each microbatch's gradient is widened as it is
pooled, so the window sums in fp32 as it does without copies.

Where: on every GPU, where XLA runs each such cast as a kernel of its own
apart from the matmul; `chosen(narrow_copies='off')` turns them off for a
run that measures them costing more than they save (docs/performance.md).
A TPU fuses the cast into the matmul, so the copy there only adds writes.
The gradients are the cast's on split meshes as partitioned for the CPU
(tests/test_narrow.py); a multi-GPU run over NCCL has not been measured, so
its first should compare a few steps against copies off.
"""

from typing import NamedTuple, Self

import jax
import jax.numpy as jnp
from jax._src.interpreters import partial_eval
from jax.extend import core

from dew.batch import FROZEN, Variables, merge, select, under_roots
from dew.nn.kernels.options import OuterProgram, owned_program
from dew.nn.programs import mixed_reads, narrow_reads, readers
from dew.nn.protocols import COPIES_SCOPE, GATHERED_COPY


class Reads(NamedTuple):
    """How a program reads the leaves of a tree it takes first (`program_reads`), each by its path: those
    whose one use is a cast to a narrower float dtype, with that dtype (`casts`), every one it reads at
    all (`read`), and, where asked, those a value of its other inputs meets outside a product (`mixed`,
    `programs.mixed_reads`: a Mamba layer's `A_log` decaying each step of its rows), in its live equations
    alone."""

    casts: dict[tuple[str, ...], jnp.dtype]
    read: frozenset[tuple[str, ...]]
    mixed: frozenset[tuple[str, ...]] = frozenset()


def program_reads(closed: core.Jaxpr, tree: Variables, within: tuple[str, ...] = (), *,
                  mixed: bool = False) -> Reads:
    """Index live uses of weights under the mapping `within`. JAX removes dead selectors but
    preserves effectful reads. Non-dictionary leaves cannot receive a copied overlay."""
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    live, _ = partial_eval.dce_jaxpr(closed.jaxpr, used_outputs=[True] * len(closed.jaxpr.outvars),
                                     instantiate=True)
    held = [(tuple(key.key for key in path)[len(within):], leaf, var)
            for (path, leaf), var in zip(leaves, live.invars[:len(leaves)], strict=True)
            if under_roots(path, (within,))
            and all(isinstance(key, jax.tree_util.DictKey) for key in path)]
    matrices = [var for _, _, var in held]
    dtypes = narrow_reads(live, matrices, alone=True)
    casts = {path: dtype for (path, _, _), dtype in zip(held, dtypes, strict=True) if dtype is not None}
    used = readers(live)
    met = mixed_reads(live, matrices, live.invars[len(leaves):]) if mixed else [False] * len(held)
    return Reads(casts, frozenset(path for path, _, var in held if var in used),
                 frozenset(path for (path, _, _), mixes in zip(held, met, strict=True) if mixes))


def narrowed(variables: Variables, paths: dict[tuple[str, ...], jnp.dtype]) -> Variables:
    """The `params` leaves at `paths` cast to their dtypes, nested as in
    `variables` (`compute`'s tree)."""
    chosen = select(variables, lambda path: path[0] == "params" and path[1:] in paths)
    with jax.named_scope(COPIES_SCOPE):
        return jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf.astype(paths[tuple(key.key for key in path)[1:]]), chosen)


class HandedCopies(NamedTuple):
    """A looped block's matrices a window holds a whole copy of on each device of `axes` (the step's
    gathered axes of more than one device, `sharding.stacked_axes`, in `mesh`'s order) by their `paths`
    under `params` (`looping.summed_reads`'): made once a window (`forward_copies`), their gradients each
    device's partial sum until its commit reduces them (`dew.training.transaction.folded_partials`)."""

    paths: tuple[tuple[str, ...], ...]
    axes: tuple[str, ...]
    mesh: jax.sharding.Mesh

    def apart(self, mixed: frozenset[tuple[str, ...]]) -> Self | None:
        """The copies but those of `mixed`, matrices the loss reads beside its rows outside a product
        (`Reads.mixed`: a Mamba layer's `A_log`), which a handed copy, typed reduced, cannot meet: the
        gathered region reads them whole, as it reads every matrix where none is handed. None where none
        is left."""
        paths = tuple(path for path in self.paths if path not in mixed)
        return self._replace(paths=paths) if paths else None


def dict_keys(path) -> tuple[str, ...]:
    """A tree path's dictionary keys, a box's attribute among them dropped: a leaf's path under `params`."""
    return tuple(str(key.key) for key in path if isinstance(key, jax.tree_util.DictKey))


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


def handed_in(placement: Variables | None) -> HandedCopies | None:
    """The handed copies a state's compute holds (`forward_copies`' `GATHERED_COPY`), read off its placement
    (a step's `Placement.compute`, a `NamedSharding` a leaf, the traced arrays' types carrying none on Auto
    axes): their paths, and the axes their stack lies over (its leading axis's) on the placement's mesh;
    None where it holds none."""
    held = {} if placement is None else placement.get(GATHERED_COPY, {})
    leaves = jax.tree_util.tree_leaves_with_path(held)
    if not leaves:
        return None
    sharding = leaves[0][1]
    lead = sharding.spec[0] if len(sharding.spec) else None
    return HandedCopies(tuple(dict_keys(path) for path, _ in leaves),
                        (lead,) if isinstance(lead, str) else tuple(lead or ()), sharding.mesh)


def forward_copies(variables: Variables, copies: dict[tuple[str, ...], jnp.dtype],
                   handed: HandedCopies | None) -> Variables:
    """What a state holds beside its parameters for its forward (its `compute`): the narrow copies
    `copies` plans (`narrowed`) and, where a window hands its looped block's matrices (`handed`), each one's
    stacked copy as the step reads it (its narrow copy where it holds one), `GATHERED_COPY`'s, at its path
    (`looping.handed_copy`)."""
    from dew.nn.backbones.looping import handed_copies

    narrow = narrowed(variables, copies) if copies else {}
    if handed is None:
        return narrow
    paths = frozenset(handed.paths)
    params = forward_variables(variables, narrow)["params"]
    block = handed_copies(params, handed.axes, handed.mesh, lambda path, _: path in paths)
    return {**narrow, GATHERED_COPY: block}


def forward_variables(variables: Variables, compute: Variables | None) -> Variables:
    """The variables the forward reads: the narrow copies in place of their parameters."""
    return variables if compute is None else merge(variables, compute)


def narrow_copies(state) -> bool:
    """Whether a step the trainer composes over `state` reads narrow copies, of the parameters whose one use
    is a narrowing cast (`Reads.casts`): on every GPU but one whose row measured them off, for a state that
    trains parameters, a frozen collection beside them read as it is (row 16704: a frozen table or encoder
    took every parameter's copies away). They are read off the loss its first attempt reads as the trainer
    traced it for its shapes (`state_reads`; `dew.training.transaction.traced_loss`: its update a window of
    microbatches, each step read in its split, its committed updates among its inputs, the state's
    variables its first inputs), in place of a trace of its own, so a parameter the step computes on before
    its cast (a DEX lambda's anneal) is not copied: a trace of a Qwen3.5-4B step's loss is seconds of its
    compile (row 4260)."""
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

    return (held_copies(compute) == {path: jnp.dtype(dtype) for path, dtype in copies.items()}
            and laid((compute or {}).get(GATHERED_COPY)) == laid(handed))


def narrowing(copies: dict[tuple[str, ...], jnp.dtype], out_shardings, handed: HandedCopies | None = None
              ) -> OuterProgram:
    """The program a step's state runs to make what it holds for its forward (`forward_copies`: its
    narrowed copies of its weights and a window's handed copies), placed by `out_shardings`, compiled
    through Dew's compile point: the one program a run's first step runs and a run compiled ahead compiles
    for it (`dew.training.ahead.started`)."""
    return owned_program(lambda variables: forward_copies(variables, copies, handed),
                         out_shardings=out_shardings)
