"""A run's variables read onto the host and placed from there (`Checkpoints.variables`' `on_host`,
`Checkpoints.placed`): Orbax's numpy restore, no JAX device holding them on the way."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import numpy as np

from dew.batch import PARAMETER_ROOTS, Variables
from dew.checkpoints._state_trees import _held_apart, _item_metadata, parameter_dtype, parameter_paths
from dew.nn import sharding

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints


def host_variables(checkpoints: Checkpoints, step: int, template: Mapping[str, Variables],
                   unread: tuple[tuple[str, ...], ...], *, param_dtype: jax.typing.DTypeLike | None,
                   parameter_roots: tuple[tuple[str, ...], ...]) -> Variables:
    """The variables `template` names at persistent `step` (`variables`' `on_host`, `template` its stored
    shapes, `unread` left out of it), each leaf read by Orbax straight into a NumPy array, no JAX device
    holding it on the way: the step's own leaves as its files hold them, an average stored as byte planes
    turned back into the one it holds (`Checkpoints._host_restored`), and the part of each collection the
    step records in the store that `template` names (`Checkpoints._with_frozen`). Each floating leaf under
    `parameter_roots` is cast on the host from its stored dtype to `param_dtype` where one is given, every
    other leaf held in the dtype this process holds it in, as the placed read's (`parameter_dtype`); a
    CPU-owned run's banks are spread over their layers' rows once cast, as the placed read selects its
    parameters by the stored banks' paths."""
    from dew.batch import FROZEN, merge, without
    from dew.inference.banks import spread

    target = parameter_dtype(param_dtype)
    snapshot = checkpoints._step_metadata(step, local=False)
    metadata = dict(_item_metadata(snapshot))
    frozen = (snapshot.custom_metadata or {}).get('frozen') or {}
    # The step's own leaves the template asks, as its files hold them, the store's collections apart.
    files = {name: without(dict(metadata[name]), unread) for name in template}
    _held_apart(files, frozen)
    held = _held_apart({name: dict(tree) for name, tree in template.items()}, frozen)
    asked = jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype), files)
    restored = checkpoints._host_restored(step, snapshot, metadata, local=False, asked=asked)
    # Each tree the template asks, one whose every leaf the store holds or `unread` names among them.
    restored = checkpoints._with_frozen({name: restored.get(name, {}) for name in template}, frozen, held,
                                        on_host=True)
    cast = set() if target is None else parameter_paths(template["variables"], parameter_roots)
    restored = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf.astype(target if path[1:] in cast
                                       else jax.dtypes.canonicalize_dtype(leaf.dtype), copy=False), restored)
    restored = {name: {**tree, FROZEN: spread(tree[FROZEN])} if FROZEN in tree else tree
                for name, tree in restored.items()}
    params = restored.pop("variables")
    return merge(params, restored["ema"]) if "ema" in restored else params


def placed(checkpoints: Checkpoints, step: int | str | None, tree: Variables, *, mesh=None, layout=None,
           param_dtype: jax.typing.DTypeLike | None = None,
           parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS) -> Variables:
    """`tree`, host arrays of `step`'s variables (`variables(on_host=True)`'s), placed onto `layout`
    over `mesh` as `variables` places a read of them, under the run's boxed axes the step records
    (`_boxed`): each floating leaf under `parameter_roots` cast to `param_dtype` on the host where one
    is given (`parameter_dtype`), then each process putting its own shards of it on its devices
    (`place_leaf`), no other device holding it on the way. A run that reads its weights once onto the host
    places a narrow copy of them from those values."""
    from dew.distributed.host import place_leaf
    from dew.distributed.placement import (
        Layout as DefaultLayout,
        MeshSpec as DefaultMesh,
        device_mesh as resolve_mesh,
    )

    target = parameter_dtype(param_dtype)
    step = checkpoints.pinned(step)
    device_mesh = resolve_mesh(DefaultMesh() if mesh is None else mesh)
    chosen_layout = DefaultLayout() if layout is None else layout
    held = jax.tree.map(np.asarray, dict(tree))
    cast = set() if target is None else parameter_paths(held, parameter_roots)
    held = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf.astype(target, copy=False) if path in cast else leaf, held)
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), held)
    with sharding.boxed(checkpoints._boxed(step)):
        placement = chosen_layout.shardings(device_mesh, shapes)
        chosen_layout.check(shapes, placement, device_mesh)
    return jax.tree.map(place_leaf, held, placement)
