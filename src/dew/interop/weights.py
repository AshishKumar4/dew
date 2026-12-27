"""Checkpoint precision, native tensor layouts and reversible source names."""
from __future__ import annotations

import dataclasses
from collections.abc import Callable, Container, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cgroups, _records
from dew.batch import FROZEN, Variables, unboxed
from dew.interop.unread import Stored, equal, held, valued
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


def check_tree(variables: Mapping[str, object], drawn: Mapping[str, object]) -> None:
    """Check every collection against the module's abstract draw, ignoring its logical axis boxes."""
    def shapes(tree) -> dict[str, tuple[int, ...]]:
        return {jax.tree_util.keystr(path, simple=True, separator="."): np.shape(leaf)
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree)}

    check_shapes(shapes(unboxed(dict(variables))).items(), shapes(unboxed(drawn)))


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


def preserved_fp32_path(path: tuple[str, ...]) -> bool:
    """Whether floating storage at `path` (collection first) must stay at least fp32: constants,
    head bias, LoopRes+ read/memory scopes (`pass_rules.read_scope`), per-pass router deltas, and
    recurrent decay/dt parameters (`A_log`, `dt_bias`)."""
    from dew.nn.pass_rules import read_scope

    return bool(path) and (path[0] == "constants" or (
        path[0] in ("params", FROZEN) and (
            any(read_scope(scope) for scope in path[1:])
            or path[-1] in ("head_bias", "pass_delta", "router_pass_delta", "A_log", "dt_bias"))))


def checkpoint_dtype(stored: np.dtype, param_dtype: DTypeLike = "float32", *,
                     path: tuple[str, ...] = ()) -> np.dtype:
    """Floating payloads use parameter storage, or under `AUTO` keep the dtype
    each was stored in; integer and boolean state keeps its dtype. Constants,
    LoopRes+ auxiliary parameters, per-pass router deltas, recurrent `A_log`/`dt_bias`,
    and a head's bias stay at fp32 at least: never narrower, and float64 under float64
    storage, as a float64 twin's gradient of it is (`dew.interop.verify.gradients_mapped`).
    A lightning indexer's head weights (`weights_proj`) stay fp32 where the storage is
    fp16, as V3.2's, A.X-K2's and V4's references keep them in a float16 load
    (`_keep_in_fp32_modules`, which transformers honours at float16 alone,
    modeling_utils.py:3826-3830)."""
    if path and path[0] == 'constants':
        param_dtype = 'float32'
    preserved = preserved_fp32_path(path)
    if str(param_dtype) == AUTO:
        floating = jnp.issubdtype(stored, jnp.floating)
        return np.promote_types(stored, np.float32) if preserved and floating else stored
    dtype = resolve_dtype(param_dtype)
    if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError(f"param_dtype {param_dtype!r} must name floating parameter storage")
    if preserved:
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


def decodes_products(model, variables: Variables) -> bool:
    """Whether the model needs dense parameters in place of its packed products."""
    from dew.nn.dense import QUANTIZATION
    from dew.nn.kernels.formats import PACKED_BANKS

    if QUANTIZATION not in variables or Storage.decoded(model).decoding in (None, np.dtype(jnp.bfloat16)):
        return False
    return any(isinstance(leaf, PACKED_BANKS) for leaf in jax.tree.leaves(
        variables[QUANTIZATION], is_leaf=lambda node: isinstance(node, PACKED_BANKS)))


def for_products(model, variables: Variables, param_dtype=None, *, deferred: bool = False) -> Variables:
    """Restore a packed bank as a dense parameter when a saved model's
    chosen compute dtype cannot use a bfloat16 product. Decode on the
    device holding each plane or on the host for a host-only read.
    """
    from dew.nn.host_memory import fetched, placed_like
    from dew.nn.kernels.formats import PACKED_BANKS, placement_leaf
    from dew.quantization import PackedDecode, _decoded_matrices, packed_values

    if not decodes_products(model, variables):
        return variables
    storage = Storage.asked(param_dtype) or Storage()
    memo: list = []

    def decoded(path, bank):
        dtype = storage(np.dtype(np.float32), ("params", *path))
        first = placement_leaf(bank)
        if isinstance(first, jax.ShapeDtypeStruct):
            return jax.ShapeDtypeStruct(bank.shape, dtype)
        if deferred:
            from dew.nn.backbones.layer_names import StoredRow

            return StoredRow(PackedDecode(bank, memo), (), dtype)
        if isinstance(first, np.ndarray):
            return np.asarray(PackedDecode(bank, memo), dtype=dtype)
        # The matrix is depth-major, its words width-major. Keep the decoded axes and
        # restore the host selection of any of the packed parameter's planes.
        return placed_like(bank, packed_values(fetched(bank)).astype(dtype))

    return _decoded_matrices(variables, PACKED_BANKS, decoded)


def decoding_storage(model: nn.Module, variables: Mapping) -> Mapping:
    """`variables` stored as decoding reads them (`Storage.decoded`): each floating parameter
    stored wider than `model`'s compute dtype cast to it, but for those
    `checkpoint_dtype` keeps in fp32, as a checkpoint loaded at that storage
    holds them, and as HF's `torch_dtype` and vLLM's `dtype` store a model.
    Other collections, and a model that declares no compute dtype, keep
    theirs, and so do the layers a `SafetensorsBanks` streams, which read at
    the storage its own `param_dtype` states. A caller casts before its
    program, not inside it, so the program is the one a load at that storage
    runs. Leaves on the devices cast in one program of Dew's (`_cast`), which a
    run compiles ahead with the programs that read them (a preview's,
    `options.collecting`, their shapes cast as shapes), so its call compiles
    nothing; host leaves cast on the host."""
    storage = Storage.decoded(model)
    if storage.decoding is None:
        return variables

    def target(path: tuple[jax.tree_util.KeyEntry, ...], leaf) -> str | None:
        dtype = np.dtype(leaf.dtype)
        if jax.tree_util.keystr(path[:1], simple=True) != "params" or not jnp.issubdtype(dtype, jnp.floating):
            return None
        cast = storage.leaf(path, dtype)
        return None if cast == dtype else np.dtype(cast).name

    paths, tree = jax.tree_util.tree_flatten_with_path(variables)
    leaves = [leaf for _, leaf in paths]
    targets = [target(path, leaf) for path, leaf in paths]
    on_devices = [at for at, (leaf, cast) in enumerate(zip(leaves, targets, strict=True))
                  if cast is not None and isinstance(leaf, jax.Array | jax.ShapeDtypeStruct)
                  and (leaf.sharding is None or leaf.sharding.memory_kind in (None, "device"))]
    if on_devices:
        from dew.nn.kernels.options import program

        # Each cast where its leaf lies, nothing resharded.
        held_leaves = tuple(leaves[at] for at in on_devices)
        cast = program(_cast, static_argnames=("dtypes",),
                       out_shardings=tuple(leaf.sharding for leaf in held_leaves))(
            held_leaves, dtypes=tuple(targets[at] for at in on_devices))
        leaves = [*leaves]
        for at, leaf in zip(on_devices, cast, strict=True):
            leaves[at] = leaf
    held = set(on_devices)
    return jax.tree.unflatten(tree, [leaf if cast is None or at in held else leaf.astype(cast)
                                     for at, (leaf, cast) in enumerate(zip(leaves, targets, strict=True))])


def _cast(leaves: tuple[jax.Array, ...], dtypes: tuple[str, ...]) -> tuple[jax.Array, ...]:
    """`leaves` each cast to its dtype in `dtypes` (`decoding_storage`'s on the devices)."""
    return tuple(leaf.astype(dtype) for leaf, dtype in zip(leaves, dtypes, strict=True))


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


def swapped(values: np.ndarray, dtype: np.dtype | None = None, out: np.ndarray | None = None) -> np.ndarray:
    """Swap the last two axes into a contiguous destination, `out` where given. Cast in cache-sized tiles so
    loading a narrower projection needs no second full matrix, even for a strided shard."""
    *lead, rows, columns = values.shape
    if out is None:
        out = np.empty((*lead, columns, rows), values.dtype if dtype is None else dtype)
    for row in range(0, rows, _TILE):
        for column in range(0, columns, _TILE):
            tile = values[..., row:row + _TILE, column:column + _TILE]
            out[..., column:column + _TILE, row:row + _TILE] = tile.swapaxes(-1, -2)
    return out


def across(work: Callable[[int], np.ndarray | None], count: int) -> None:
    """`work` of each index under `count`, on as many threads as this process may use CPUs: NumPy's loops, and
    the casts ml_dtypes registers with it, run outside the interpreter lock. A failure raises here, the
    first by index, once the threads have ended."""
    threads = min(count, _cgroups.usable_cpus())
    if threads <= 1:
        for index in range(count):
            work(index)
        return
    with ThreadPoolExecutor(threads, thread_name_prefix="dew-weights") as pool:
        for _ in pool.map(work, range(count)):
            pass


def copied(stored: Stored, dtype: np.dtype, order: tuple[int, ...] | None) -> Stored:
    """Read directly into the native layout and dtype, tiling linear kernels."""
    if order is None:
        return stored.astype(dtype, copy=False)
    if not valued(stored):
        return stored.transpose(order).astype(dtype)
    if order == (*range(stored.ndim - 2), stored.ndim - 1, stored.ndim - 2):
        return swapped(stored, dtype)
    return np.ascontiguousarray(stored.transpose(order), dtype=dtype)


def orders(path: tuple[str, ...], rank: int) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """The axis order a stored tensor of `rank` reads into its leaf at `path` by, and
    the order that writes the leaf back: a kernel's `[out, in, ...]` read as
    `[..., in, out]`; None for any other leaf."""
    if path[-1] != "kernel":
        return None, None
    order = (*range(2, rank), 1, 0)
    return order, tuple(order.index(axis) for axis in range(len(order)))


def native_shape(path: tuple[str, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """The native shape at `path` under the same source-axis permutation the parameter reader uses."""
    order, _ = orders(path, len(shape))
    return shape if order is None else tuple(shape[axis] for axis in order)


def stored_shape(path: tuple[str, ...], shape: tuple[int, ...]) -> tuple[int, ...]:
    """The shape of the source tensor a leaf of `shape` at `path` is read from (`orders`' inverse):
    a kernel's axes as the source stores them, any other leaf's as they are."""
    _, inverse = orders(path, len(shape))
    return tuple(shape) if inverse is None else tuple(shape[axis] for axis in inverse)


def source_layouts(component: str, shapes: Mapping[str, tuple[int, ...]], path_of: TensorPath,
                   prefix: tuple[str, ...]) -> tuple[WeightLayout, ...]:
    """`record_layouts`' layouts, from the stored tensors' shapes alone: each
    tensor's leaf under `prefix` and the transpose that writes it back, named under
    `component` (as stored where it is empty), for a tree bound from saved variables
    rather than read (`components.bind_component`)."""
    return tuple(_binding(component, name, shape, path, prefix)[1]
                 for name, shape in shapes.items() if (path := path_of(name)) is not None)


def _binding(component: str, name: str, shape: tuple[int, ...], path: tuple[str, ...],
             prefix: tuple[str, ...], *, kept: bool = False,
             folded: bool = False) -> tuple[tuple[int, ...] | None, WeightLayout]:
    """The tensor's read order and the layout that writes it back, for payload and header reads alike."""
    from dew.interop.streaming import WeightLayout

    order, inverse = (None, None) if kept else orders(path, 2 if folded else len(shape))
    return order, WeightLayout(f"{component}/{name}" if component else name, ((*prefix, *path),),
                               tuple(shape), inverse)


def placed[A: (np.ndarray, Stored)](tensors: Mapping[str, A], path_of: TensorPath,
                                    param_dtype: str = "float32", *, kept: Container[str] = (),
                                    folded: Container[str] = ()) -> tuple[Tree[A], tuple[WeightLayout, ...]]:
    """Host-built parameters, read with no deferred placement recipe (repeated paths compare at
    their storage precision), and the layout that writes each tensor placed back under its own
    name from its path in that tree. A kept kernel already has its native orientation.
    Folded kernels flatten their input axes and folded tables flatten their row axes."""
    return _bound("", tensors, path_of, (), param_dtype, copied, kept=kept, folded=folded)


def _bound[LeafT](component: str, tensors: Mapping[str, Stored], path_of: TensorPath,
                  prefix: tuple[str, ...], param_dtype: str,
                  read: Callable[[Stored, np.dtype, tuple[int, ...] | None], LeafT], *,
                  kept: Container[str] = (), folded: Container[str] = ()
                  ) -> tuple[dict, tuple[WeightLayout, ...]]:
    """Bind each native leaf once. Equal source aliases keep their own export layouts."""
    parameters: dict = {}
    layouts = []
    owners: dict[tuple[str, ...], str] = {}
    for name, tensor in tensors.items():
        path = path_of(name)
        if path is None:
            continue
        source_alias(tensors, owners, path, name)
        stored = held(tensor)
        order, layout = _binding(component, name, stored.shape, path, prefix,
                                 kept=name in kept, folded=name in folded)
        if owners[path] == name:
            if name in folded:
                stored = (stored.reshape(stored.shape[0], -1) if path[-1] == "kernel"
                          else stored.reshape(-1, stored.shape[-1]))
            dtype = checkpoint_dtype(stored.dtype, param_dtype, path=path)
            insert(parameters, path, read(stored, dtype, order), name)
        layouts.append(layout)
    return parameters, tuple(layouts)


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
        return (copied(stored, dtype, order) if order is not None and stored.ndim != 2
                else SourceLeaf((stored,), dtype, transposed=order is not None))

    parameters, layouts = _bound(component, tensors, path_of, prefix, param_dtype, mapped)
    return (parameters if lazy else materialize(parameters)), layouts
