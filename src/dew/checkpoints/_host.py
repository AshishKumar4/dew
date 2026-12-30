"""A run's variables read onto the host and placed from there (`Checkpoints.variables`' `on_host`,
`Checkpoints.placed`): Orbax's numpy restore, no JAX device holding them on the way."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import numpy as np
import orbax.checkpoint as ocp

from dew.batch import PARAMETER_ROOTS, Variables
from dew.checkpoints._state_trees import (
    _held_apart,
    _item_metadata,
    parameter_paths,
    parameter_storage,
    stored_shapes,
)
from dew.distributed.held_rows import NO_TABLES, HeldRows

if TYPE_CHECKING:
    from dew._coordination import Admitted
    from dew.checkpoints import Checkpoints
    from dew.distributed.host import HostPlacement
    from dew.interop.weights import Storage


def host_devices() -> list:
    """This process's first CPU device, which a read onto the host restores onto (`Checkpoints.variables`'
    `on_host`); refused where the process opened no CPU backend."""
    try:
        return jax.local_devices(backend="cpu")[:1]
    except RuntimeError as error:
        raise ValueError("a read onto the host restores onto this process's CPU device, and it opened none; "
                         "launch with JAX_PLATFORMS=cuda,cpu (or your accelerator,cpu) before JAX "
                         "initializes, or load onto the accelerator") from error


def host_read(*, from_local: bool) -> ocp.ArrayRestoreArgs:
    """How a leaf that no template places is read. It is typed as a host array, so Orbax reads no sharding
    file and warns about none. A local checkpoint knows device arrays only, so its leaves land on one of this
    process's devices and come home from there."""
    if from_local:
        return ocp.ArrayRestoreArgs(sharding=jax.sharding.make_single_device_sharding(jax.local_devices()[0]))
    return ocp.ArrayRestoreArgs(restore_type=np.ndarray)


def host_fields(fields, *, local: bool) -> tuple[dict, dict]:
    """Read a saved cursor or split at its stored shape, independent of the resume template."""
    template = stored_shapes(fields)
    host = host_read(from_local=local)
    return template, jax.tree.map(lambda _: host, template)


def host_variables(checkpoints: Checkpoints, step: int, template: Mapping[str, Variables],
                   unread: tuple[tuple[str, ...], ...], admitted: Admitted, *,
                   param_dtype: jax.typing.DTypeLike | Storage | None,
                   parameter_roots: tuple[tuple[str, ...], ...]) -> Variables:
    """The variables `template` names at persistent `step` (`variables`' `on_host`, `template` its stored
    shapes, `unread` left out of it), each leaf read by Orbax straight into a NumPy array, no JAX device
    holding it on the way: the step's own leaves as its files hold them, an average stored as byte planes
    turned back into the one it holds (`Checkpoints._host_restored`), and the part of each collection the
    step records in the store that `template` names (`Checkpoints._with_frozen`). Each floating leaf under
    `parameter_roots` is cast on the host from its stored dtype to the storage `param_dtype` names where one
    is given (`dew.interop.weights.Storage`, as the placed read types it), every other leaf held in the
    dtype this process holds it in; a
    CPU-owned run's banks are spread over their layers' rows once cast, as the placed read selects its
    parameters by the stored banks' paths."""
    from dew.batch import FROZEN, merge, without
    from dew.inference.banks import spread

    storage = parameter_storage(param_dtype)
    snapshot = checkpoints._step_metadata(step, local=False)
    metadata = dict(_item_metadata(snapshot))
    frozen = (snapshot.custom_metadata or {}).get('frozen') or {}
    # The step's own leaves the template asks, as its files hold them, the store's collections apart.
    files = {name: without(dict(metadata[name]), unread) for name in template if name in metadata}
    _held_apart(files, frozen)
    held = _held_apart({name: dict(tree) for name, tree in template.items()}, frozen)
    asked = stored_shapes(files)
    # Each host table read as the step holds it, digested and handed back at its own rows (row 19475).
    tables = HeldRows.recorded((snapshot.custom_metadata or {}).get('held'))
    with NO_TABLES.reading(tables):
        restored = (checkpoints._host_restored(step, snapshot, metadata, admitted, local=False, asked=asked)
                    if jax.tree.leaves(asked) else {})
        # Each tree the template asks, one whose every leaf the store holds or `unread` names among them.
        asked_trees = {name: restored.get(name, {}) for name in template}
        restored = tables.trimmed(checkpoints._with_frozen(
            asked_trees, snapshot.custom_metadata or {}, held, admitted, on_host=True))
    cast = set() if storage is None else parameter_paths(template["variables"], parameter_roots)
    restored = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf.astype(jax.dtypes.canonicalize_dtype(
            storage.leaf(path[1:], np.dtype(leaf.dtype)) if storage is not None and path[1:] in cast
            else leaf.dtype), copy=False),
        restored)
    restored = {name: {**tree, FROZEN: spread(tree[FROZEN])} if FROZEN in tree else tree
                for name, tree in restored.items()}
    params = restored.pop("variables")
    return merge(params, restored["ema"]) if "ema" in restored else params


def placement(checkpoints: Checkpoints, step: int | str | None, *, mesh=None, layout=None,
              unread: tuple[tuple[str, ...], ...] = (), kept: Variables | None = None) -> HostPlacement:
    """Where `variables` places `step`'s variables, the subtrees at `unread`'s paths left out
    (`dew.distributed.host.HostPlacement`): onto `layout` over `mesh`, else the one a default `MeshSpec`
    builds, each leaf at the step's own path and collection under the run's boxed axes the step records,
    resolved off the step once as its placed read resolves it, checked over the leaves `kept` names where
    given (`Checkpoints._read_placement`)."""
    from dew.batch import without
    from dew.distributed.host import HostPlacement
    from dew.distributed.placement import Layout, MeshSpec as DefaultMesh, device_mesh as resolve_mesh

    step = checkpoints.pinned(step)
    device_mesh = resolve_mesh(DefaultMesh() if mesh is None else mesh)
    chosen = Layout() if layout is None else layout
    template = {"variables": without(checkpoints.stored(step)["variables"], unread)}
    return HostPlacement(device_mesh, chosen, checkpoints._read_placement(step, template, device_mesh, chosen,
                                                                          kept)["variables"])


def placed(checkpoints: Checkpoints, step: int | str | None, tree: Variables, *, mesh=None, layout=None,
           param_dtype: jax.typing.DTypeLike | Storage | None = None,
           parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS) -> Variables:
    """`tree`, host arrays of `step`'s variables (`variables(on_host=True)`'s), placed where `variables`
    places a read of them (`placement`): the placement chosen and checked for each leaf at the dtype it is
    placed in, before any leaf moves; then each floating leaf under `parameter_roots` cast on the host to
    the storage `param_dtype` names where one is given (`dew.interop.weights.Storage`) as it is placed, a
    leaf at a time, `tree` kept as it is, each process putting its own shards of it on its devices, no
    other device holding it on the way."""
    storage = parameter_storage(param_dtype)
    held = jax.tree.map(np.asarray, dict(tree))
    cast = set() if storage is None else parameter_paths(held, parameter_roots)

    def dtype(path, stored: np.dtype) -> np.dtype:
        return storage.leaf(path, stored) if storage is not None and path in cast else stored

    return placement(checkpoints, step, mesh=mesh, layout=layout, kept=held).place(held, dtypes=dtype,
                                                                                   in_place=True)
