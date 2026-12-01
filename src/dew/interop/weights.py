"""Checkpoint precision, native tensor layouts and reversible source names."""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Container, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

from dew import _records
from dew.batch import FROZEN, unboxed
from dew.interop.unread import Stored, equal, held, valued
from dew.nn.sharding import abstract
from dew.registry import dtype_name, resolve_dtype, storage_name

if TYPE_CHECKING:
    from flax import linen as nn
    from jax.typing import DTypeLike

    from dew.interop.streaming import LazyTree, SourceLeaf, WeightLayout

type Tree[LeafT] = dict[str, LeafT | Tree[LeafT]]
type ParamTree = Tree[np.ndarray]
type TensorPath = Callable[[str], tuple[str, ...] | None]


def in_params(path: TensorPath) -> TensorPath:
    """`path`, whose leaves are parameters, rooted at `params`."""
    def rooted(name: str) -> tuple[str, ...] | None:
        leaf = path(name)
        return None if leaf is None else ("params", *leaf)
    return rooted


def check_shapes[PathT](loaded: Iterable[tuple[PathT, tuple[int, ...]]],
                        expected: Mapping[PathT, tuple[int, ...]]) -> None:
    """Check every supplied shape against its native slot, including multiple source aliases.
    Missing, unexpected and mismatched entries are reported together before parameters are read."""
    seen: set[PathT] = set()
    mismatched = []
    for path, shape in loaded:
        seen.add(path)
        if path in expected and shape != expected[path]:
            mismatched.append(f"{path} is {shape}, the module takes {expected[path]}")
    missing = sorted(set(expected) - seen, key=str)
    unexpected = sorted(seen - set(expected), key=str)
    if missing or unexpected or mismatched:
        raise ValueError(
            f"the checkpoint does not fit the model: missing {missing}, "
            f"unexpected {unexpected}, mismatched {sorted(mismatched)}")


def check_tree(variables: Mapping[str, object], module: nn.Module, *inputs) -> Mapping[str, object]:
    """Check every collection against the module's abstract initialization, without another
    copy of its parameters, and return that draw, its parameters boxed with the axes the module
    declares (`dew.nn.sharding.boxed_axes` reads them). Inputs may be arrays or
    jax.ShapeDtypeStruct values."""
    def shapes(tree) -> dict[str, tuple[int, ...]]:
        return {jax.tree_util.keystr(path, simple=True, separator="."): np.shape(leaf)
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}

    # A module's draw boxes the parameters it declares the axes of; their shapes are their values'.
    drawn = abstract(module.init, jax.random.key(0), *inputs)
    check_shapes(shapes(unboxed(dict(variables))).items(), shapes(unboxed(drawn)))
    return drawn


AUTO = "auto"
"""The param_dtype that stores a checkpoint's parameters in its own dtype."""


def declared_dtype(config: Mapping[str, object], tensors: Mapping[str, Stored]) -> str:
    """The compute dtype a checkpoint declares, which its packed FP8 or FP4
    payloads decode to under param_dtype 'auto': config.json's `dtype`
    (`torch_dtype` before transformers 5.0), else the dtype of the first
    floating tensor (transformers' `_get_dtype`, modeling_utils.py, 5.16.1).
    """
    stated = config.get("dtype", config.get("torch_dtype"))
    if stated is not None:
        storage = dtype_name(resolve_dtype(_records.text(stated, "dtype")))
        if storage is None:
            raise ValueError(f"dtype={stated!r} names no floating parameter storage")
        return storage
    for tensor in tensors.values():
        name = storage_name(tensor.dtype)
        if name is not None:
            return name
    raise ValueError("param_dtype 'auto' found neither a stated dtype nor a floating tensor a config "
                     "names (`dew.registry.DtypeName`) in the checkpoint")


def checkpoint_dtype(stored: np.dtype, param_dtype: DTypeLike = "float32", *,
                     path: tuple[str, ...] = ()) -> np.dtype:
    """Floating payloads use parameter storage, or under `AUTO` keep the dtype
    each was stored in; integer and boolean state keeps its dtype. Constants
    stay fp32, and a head's bias is held at fp32 at least: never narrower,
    and float64 under float64 storage, as a float64 twin's gradient of it is
    (`dew.interop.verify.gradients_mapped`). A lightning indexer's head weights
    (`weights_proj`) stay fp32 where the storage is fp16, as V3.2's, A.X-K2's
    and V4's references keep them in a float16 load (`_keep_in_fp32_modules`,
    which transformers honours at float16 alone, modeling_utils.py:3826-3830)."""
    if path and path[0] == 'constants':
        param_dtype = 'float32'
    biased = bool(path) and path[0] == 'params' and path[-1] == 'head_bias'
    if str(param_dtype) == AUTO:
        floating = jnp.issubdtype(stored, jnp.floating)
        return np.promote_types(stored, np.float32) if biased and floating else stored
    dtype = resolve_dtype(param_dtype)
    if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(f"param_dtype {param_dtype!r} must name floating parameter storage")
    if biased:
        dtype = np.promote_types(dtype, np.float32)
    if np.dtype(dtype) == np.float16 and path and path[0] == 'params' and tuple(path[-2:]) == (
            'weights_proj', 'kernel'):
        dtype = jnp.float32
    return np.dtype(dtype) if jnp.issubdtype(stored, jnp.floating) else stored


@dataclasses.dataclass(frozen=True)
class Storage:
    """The dtype a load holds each floating parameter in, from the dtype it was stored in and its path:
    at `param_dtype` by `checkpoint_dtype`'s rule, None keeping each as stored; then, where `decoding`
    names a compute dtype, as decoding reads it (`decoding_storage`): one stored wider than `decoding`
    narrowed to it, but for those `checkpoint_dtype` keeps in fp32. A frozen leaf takes its parameter's
    path. A run's restore types its leaves by it (`dew.checkpoints.Checkpoints.materialized`), so a task's
    load reads each leaf at the dtype it serves in and never holds the wider one on its devices (row
    14338). Each is held as the dtype it resolves to, a name or a dtype alike (a float8 one a config names
    none of among them): a record names its dtypes where it is written, not here."""

    param_dtype: np.dtype | None = None
    decoding: np.dtype | None = None

    def __call__(self, stored: np.dtype, path: tuple[str, ...]) -> np.dtype:
        # A frozen leaf (`dew.batch.freeze`) is read by the path `thaw` moves it to.
        path = ("params", *path[1:]) if path[:1] == (FROZEN,) else path
        held = np.dtype(stored if self.param_dtype is None else checkpoint_dtype(stored, self.param_dtype,
                                                                                 path=path))
        if self.decoding is None or held.itemsize <= jnp.dtype(self.decoding).itemsize:
            return held
        return checkpoint_dtype(held, self.decoding, path=path)

    @classmethod
    def asked(cls, param_dtype: DTypeLike | Storage | None) -> Storage | None:
        """The storage a load's `param_dtype` asks: a dtype's by `checkpoint_dtype`'s rule, a storage
        itself; None, each leaf as stored."""
        return (param_dtype if isinstance(param_dtype, Storage)
                else None if param_dtype is None else cls(np.dtype(resolve_dtype(param_dtype))))

    def leaf(self, path: tuple[jax.tree_util.KeyEntry, ...], stored: np.dtype) -> np.dtype:
        """The dtype the floating parameter at tree `path` (its collection first) is held in."""
        return self(stored, tuple(jax.tree_util.keystr((key,), simple=True) for key in path))

    @classmethod
    def decoded(cls, model: nn.Module, param_dtype: np.dtype | None = None) -> Storage:
        """The storage `model` decodes from, a load's at `param_dtype` read as `model` computes
        (`decoding_storage`); a model that declares no compute dtype reads its weights as they are."""
        compute = getattr(model, "dtype", None)
        return cls(param_dtype, None if compute is None else np.dtype(resolve_dtype(compute)))


def decoding_storage(model: nn.Module, variables: Mapping) -> Mapping:
    """`variables` stored as decoding reads them (`Storage.decoded`): each floating parameter
    stored wider than `model`'s compute dtype cast to it, but for those
    `checkpoint_dtype` keeps in fp32, as a checkpoint loaded at that storage
    holds them, and as HF's `torch_dtype` and vLLM's `dtype` store a model.
    Other collections, and a model that declares no compute dtype, keep
    theirs, and so do the layers a `SafetensorsBanks` streams, which read at
    the storage its own `param_dtype` states. A caller casts before its
    program, not inside it, so the program is the one a load at that storage
    runs."""
    storage = Storage.decoded(model)
    if storage.decoding is None:
        return variables

    def stored(path: tuple[jax.tree_util.KeyEntry, ...], leaf):
        dtype = np.dtype(leaf.dtype)
        if jax.tree_util.keystr(path[:1], simple=True) != "params" or not jnp.issubdtype(dtype, jnp.floating):
            return leaf
        target = storage.leaf(path, dtype)
        return leaf if target == dtype else leaf.astype(target)

    return jax.tree_util.tree_map_with_path(stored, variables)


def checkpoint_array(tensor: Stored, param_dtype: str = "float32") -> Stored:
    """Cast a stored floating array directly, without an FP32 intermediate."""
    leaf = held(tensor)
    return leaf.astype(checkpoint_dtype(leaf.dtype, param_dtype), copy=False)


def indexed_path(tokens: Iterable[str], *, indexed: Container[str] | None = None) -> tuple[str, ...]:
    """A source tensor name's dotted tokens as Linen's path: each numeric token joins the token before it
    (`down_blocks.0` → `down_blocks_0`) where that token, as folded so far, is one of `indexed` (any token,
    where None; none, where empty). Unrestricted, consecutive digits all join it (`a.0.1` → `a_0_1`);
    with `indexed`, the second joins only where the folded token (`a_0`) is itself in it. A leading
    numeric token, or one after a token `indexed` leaves out, stays its own."""
    path: list[str] = []
    for token in tokens:
        if token.isdigit() and path and (indexed is None or path[-1] in indexed):
            path[-1] = f"{path[-1]}_{token}"
        else:
            path.append(token)
    return tuple(path)


def insert[LeafT](tree: Tree[LeafT], path: tuple[str, ...], leaf: LeafT, name: str) -> None:
    """Bind a leaf, refusing paths through leaves and unequal duplicate tensors.

    Lazy leaves cannot be compared without a read; source aliases must be
    checked before inserting them.
    """
    node = tree
    for key in path[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"{name} crosses the tensor already at {key!r}")
        node = child
    held = node.setdefault(path[-1], leaf)
    if held is not leaf and not (isinstance(held, np.ndarray) and isinstance(leaf, np.ndarray)
                                 and np.array_equal(held, leaf)):
        raise ValueError(f"{name} lands on {'/'.join(path)}, which another tensor already fills")


def source_alias(tensors: Mapping[str, Stored], owners: dict[tuple[str, ...], str],
                 path: tuple[str, ...], name: str) -> None:
    """Compare source aliases before casting, since unequal values can round alike."""
    previous = owners.setdefault(path, name)
    if previous != name and not equal(tensors[previous], tensors[name]):
        raise ValueError(f"Two different source tensors {previous!r} and {name!r} map to {path}")


_TILE = 64
"""The side of the squares `swapped` copies: a 64x64 block of float32 is
16 KiB, so a block and its transpose stay in a core's cache."""


def swapped(values: np.ndarray) -> np.ndarray:
    """`values` with its last two axes swapped, C-ordered.

    numpy copies a whole transposed matrix with one strided pass, which
    misses the cache on every element: 0.39 GiB/s for a 10240x4096 float32
    kernel, where a contiguous copy runs at 9.7. Square tiles small enough
    for the cache copy at 3.5 GiB/s."""
    *lead, rows, columns = values.shape
    if values.size == 0:
        return np.empty((*lead, columns, rows), values.dtype)
    flat = np.ascontiguousarray(values).reshape(-1, rows, columns)
    out = np.empty((flat.shape[0], columns, rows), values.dtype)
    for row in range(0, rows, _TILE):
        for column in range(0, columns, _TILE):
            out[:, column:column + _TILE, row:row + _TILE] = (
                flat[:, row:row + _TILE, column:column + _TILE].swapaxes(-1, -2))
    return out.reshape(*lead, columns, rows)


def _copy(stored: Stored, dtype: np.dtype, order: tuple[int, ...] | None) -> Stored:
    """Cast in contiguous source order before copying the native layout, a
    swap of the last two axes (every linear kernel) in tiles (`swapped`)."""
    leaf = stored.astype(dtype, copy=False)
    if order is None:
        return leaf
    if not valued(leaf):
        return leaf.transpose(order)
    if order == (*range(leaf.ndim - 2), leaf.ndim - 1, leaf.ndim - 2):
        return swapped(leaf)
    return np.ascontiguousarray(leaf.transpose(order))


def _leaves[LeafT](tensors: Mapping[str, Stored], path_of: TensorPath, param_dtype: str,
                   read: Callable[[Stored, np.dtype, tuple[int, ...] | None], LeafT]
                   ) -> Iterator[tuple[str, tuple[str, ...], LeafT, tuple[int, ...] | None]]:
    """Choose native paths, layout and precision for an eager or mapped reader.

    Frozen constants stay FP32 independently of parameter precision.
    """
    for name, tensor in tensors.items():
        path = path_of(name)
        if path is None:
            continue
        stored = held(tensor)
        order, transpose = orders(path, stored.ndim)
        dtype = checkpoint_dtype(stored.dtype, param_dtype, path=path)
        yield name, path, read(stored, dtype, order), transpose


def orders(path: tuple[str, ...], rank: int) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """The axis order a stored tensor of `rank` reads into its leaf at `path` by, and
    the order that writes the leaf back: a kernel's `[out, in, ...]` read as
    `[..., in, out]`; None for any other leaf."""
    if path[-1] != "kernel":
        return None, None
    order = (*range(2, rank), 1, 0)
    return order, tuple(int(axis) for axis in np.argsort(order))


def native_shape(path: tuple[str, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """The native shape at `path` under the same source-axis permutation the parameter reader uses."""
    order, _ = orders(path, len(shape))
    return shape if order is None else tuple(shape[axis] for axis in order)


def stored_shape(path: tuple[str, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """The shape of the source tensor a leaf of `shape` at `path` is read from (`orders`' inverse):
    a kernel's axes as the source stores them, any other leaf's as they are."""
    order, _ = orders(path, len(shape))
    return tuple(shape) if order is None else tuple(shape[order.index(axis)] for axis in range(len(shape)))


def native_layouts(variables: Mapping[str, Mapping[str, object]], name_of: Callable[[tuple[str, ...]], str],
                   path_of: TensorPath) -> tuple[WeightLayout, ...]:
    """The layouts that write every leaf of `variables` (its collections) back as the source tensor
    `name_of` names it from its path, for a tree built natively rather than read; `path_of`, the
    reader's own map, places each name, and a name it does not place back at its leaf is refused."""
    shapes = {}
    for collection, tree in variables.items():
        for path, leaf in flatten_dict(dict(tree)).items():
            name = name_of((collection, *path))
            if path_of(name) != (collection, *path) or not isinstance(leaf, (np.ndarray, jax.Array)):
                raise ValueError(f"{name} reads into {path_of(name)}, not an array at ({collection}, "
                                 f"{', '.join(path)})")
            shapes[name] = stored_shape(path, leaf.shape)
    return source_layouts("", shapes, path_of, ())


def source_layouts(component: str, shapes: Mapping[str, tuple[int, ...]], path_of: TensorPath,
                   prefix: tuple[str, ...]) -> tuple[WeightLayout, ...]:
    """`record_layouts`' layouts, from the stored tensors' shapes alone: each
    tensor's leaf under `prefix` and the transpose that writes it back, named under
    `component` (as stored where it is empty), for a tree bound from saved variables
    rather than read (`components.bind_component`)."""
    return tuple(_layout(component, name, shape, path, prefix)
                 for name, shape in shapes.items() if (path := path_of(name)) is not None)


def _layout(component: str, name: str, shape: tuple[int, ...], path: tuple[str, ...],
            prefix: tuple[str, ...]) -> WeightLayout:
    """The layout that writes the leaf at `prefix + path` back as the `shape`d tensor `name`."""
    from dew.interop.streaming import WeightLayout

    return WeightLayout(f"{component}/{name}" if component else name, ((*prefix, *path),), tuple(shape),
                        orders(path, len(shape))[1])


def translate_parameters[A: (np.ndarray, Stored)](tensors: Mapping[str, A], path_of: TensorPath,
                                                  param_dtype: str = "float32") -> Tree[A]:
    """Read host-built parameters without creating deferred placement recipes.

    Repeated paths compare at their storage precision.
    """
    return placed(tensors, path_of, param_dtype)[0]


def placed[A: (np.ndarray, Stored)](tensors: Mapping[str, A], path_of: TensorPath,
                                    param_dtype: str = "float32") -> tuple[Tree[A], tuple[WeightLayout, ...]]:
    """`translate_parameters`' tree, with the layout that writes each tensor it placed back
    under its own name from its path in that tree; a tensor `path_of` leaves out has none.
    It is `record_layouts`' binding pass (`_bound`) with each tensor read whole, under no
    component."""
    return _bound("", tensors, path_of, (), param_dtype, _copy)


def _bound[LeafT](component: str, tensors: Mapping[str, Stored], path_of: TensorPath,
                  prefix: tuple[str, ...], param_dtype: str,
                  read: Callable[[Stored, np.dtype, tuple[int, ...] | None], LeafT]
                  ) -> tuple[dict, tuple[WeightLayout, ...]]:
    """The one binding pass, eager (`placed`) or mapped (`record_layouts`): each tensor
    `path_of` places, read by `read` into its leaf, source aliases sharing the leaf of the
    first (`_aliased`), and the layout that writes each back from the path it was read at,
    under `component` and `prefix` (`_layout`); `path_of` is asked once a tensor."""
    parameters: dict = {}
    layouts = []
    owners, locate = _aliased(tensors, path_of)
    for name, path, leaf, _ in _leaves(tensors, locate, param_dtype, read):
        if owners[path] == name:
            insert(parameters, path, leaf, name)
        layouts.append(_layout(component, name, np.shape(tensors[name]), path, prefix))
    return parameters, tuple(layouts)


def _aliased(tensors: Mapping[str, Stored], path_of: TensorPath
             ) -> tuple[dict[tuple[str, ...], str], TensorPath]:
    """The first tensor each path holds, filled as the returned `path_of` is asked, which
    compares each later alias with it before any cast (`source_alias`)."""
    owners: dict[tuple[str, ...], str] = {}

    def locate(name: str) -> tuple[str, ...] | None:
        path = path_of(name)
        if path is not None:
            source_alias(tensors, owners, path, name)
        return path

    return owners, locate


def nested(layouts: tuple[WeightLayout, ...], depth: int, *keys: str) -> tuple[WeightLayout, ...]:
    """`layouts` read from a tree that holds theirs under `keys`, after the first `depth` keys
    of each path: a component's `params` in its variables, or a component inside its model's
    collections."""
    return tuple(dataclasses.replace(layout, paths=tuple((*path[:depth], *keys, *path[depth:])
                                                          for path in layout.paths))
                 for layout in layouts)


def record_layouts(component: str, tensors: Mapping[str, Stored], path_of: TensorPath,
                   prefix: tuple[str, ...], *, param_dtype: str = "float32", lazy: bool = False
                   ) -> tuple[LazyTree, tuple[WeightLayout, ...]]:
    """Bind native leaves and the layouts that rebuild every source tensor.

    Equal source aliases share a leaf and keep separate export names. With
    `lazy`, linear kernels and untransposed tensors stay `SourceLeaf` recipes;
    each placement reads and casts only its shard. Scoring state can request
    FP32 separately from parameters.
    """
    from dew.interop.streaming import SourceLeaf, materialize

    def mapped(stored: Stored, dtype: np.dtype, order: tuple[int, ...] | None) -> Stored | SourceLeaf:
        return (_copy(stored, dtype, order) if order is not None and stored.ndim != 2
                else SourceLeaf((stored,), dtype, transposed=order is not None))

    parameters, layouts = _bound(component, tensors, path_of, prefix, param_dtype, mapped)
    return (parameters if lazy else materialize(parameters)), layouts
