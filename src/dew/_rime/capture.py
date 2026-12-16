"""Two-phase `O(V + E + B)` post-JAX-transform `ClosedJaxpr` -> Rust `RegionBuilder` capture.

Zero top-level JAX/NumPy imports; consumes `NodeKind` numeric tags from Rust `_rime.CANON_NODE_KINDS`.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import math
import struct
import sys
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import _rime

if TYPE_CHECKING:
    from jax._src import core as jax_core

CANON_VERSION: int = _rime.CANON_VERSION
CanonSession = _rime.CanonSession
RegionBuilder = _rime.RegionBuilder
blake3_array_fingerprint = _rime.blake3_array_fingerprint
blake3_domain_bytes = _rime.blake3_domain_bytes
fresh_local_exec_key = _rime.fresh_local_exec_key

_NAN_BITS: bytes = b"\x00\x00\x00\x00\x00\x00\xf8\x7f"

# NodeKind discriminants exported once by Rust `rime_canon::graph::NodeKind::ALL_TAGS`.
_NK = _rime.CANON_NODE_KINDS
(
    _NK_NULL,
    _NK_BOOL,
    _NK_INT,
    _NK_FLOAT,
    _NK_COMPLEX,
    _NK_STR,
    _NK_BYTES,
    _NK_DTYPE,
    _NK_NDARRAY,
    _NK_JAX_ARRAY,
    _NK_SEQUENCE,
    _NK_SET,
    _NK_MAP,
    _NK_MAP_ENTRY,
    _NK_RECORD,
    _NK_NAMED_FIELD,
    _NK_NAMED,
    _NK_CLASS,
    _NK_PARTIAL,
    _NK_NATIVE,
    _NK_OBJECT,
    _NK_FORMAT,
    _NK_LAYOUT_AUTO,
    _NK_DEVICE,
    _NK_DEVICE_SHARDING,
    _NK_TREE_NODE,
    _NK_TREE_LEAF,
    _NK_UNORDERED_SET,
    _NK_UNORDERED_MAP,
) = (
    _NK[name]
    for name in (
        "NULL",
        "BOOL",
        "INT",
        "FLOAT_BITS",
        "COMPLEX_BITS",
        "STR",
        "BYTES",
        "DTYPE",
        "ND_ARRAY",
        "JAX_ARRAY",
        "SEQUENCE",
        "SET",
        "MAP",
        "MAP_ENTRY",
        "RECORD",
        "NAMED_FIELD",
        "NAMED",
        "CLASS",
        "PARTIAL",
        "NATIVE",
        "OBJECT",
        "FORMAT",
        "LAYOUT_AUTO",
        "DEVICE",
        "DEVICE_SHARDING",
        "TREE_NODE",
        "TREE_LEAF",
        "UNORDERED_SET",
        "UNORDERED_MAP",
    )
)


@dataclasses.dataclass(frozen=True)
class CapturedRegion:
    """Post-JAX-transform Region DAG capture retaining exact replay boundaries, opaque parameter
    instances, portability status, and single-pass `CanonSession` bulk-finalization stats."""

    builder: RegionBuilder
    root_region_id: int
    semantic_key: str
    replay_boundaries: tuple[jax_core.JaxprEqn, ...]
    opaque_params: tuple
    portable: bool
    param_canon_stats: Mapping[str, int] = dataclasses.field(default_factory=dict)
    python_objects_visited: int = 0


def _opaque_kind_for(primitive_name: str) -> int | None:
    return {
        "pjit": 0,
        "jit": 0,
        "custom_vjp_call": 1,
        "custom_vjp_call_jaxpr": 1,
        "custom_jvp_call": 2,
        "remat2": 3,
        "checkpoint": 3,
        "scan": 4,
        "cond": 5,
        "while": 6,
        "dew_marked_call": 7,
        "ffi_call": 8,
    }.get(primitive_name)


def _opt_enum_str(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        return f"{type(value).__qualname__}:{value.name}"
    return str(value)


_AxisToken = tuple[str, str | int]
_ConstToken = tuple[str, str | int, bool]


def _write_framed(buf: bytearray, tag: bytes, payload: bytes) -> None:
    buf.extend(tag)
    buf.extend(struct.pack("<I", len(payload)))
    buf.extend(payload)


def _scalar_const_memo_tag(value, nid: int) -> tuple:
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        return ("float", struct.pack("<d", value) if not math.isnan(value) else _NAN_BITS)
    if type(value) is str:
        return ("str", value)
    if isinstance(value, bytes):
        return ("bytes", value)
    return ("nid", nid)


@dataclasses.dataclass(frozen=True)
class _ScannedAval:
    dtype: str
    shape: tuple[int, ...]
    weak_type: bool
    mesh_axes: tuple[tuple[_AxisToken, int, int | None], ...]
    partition_spec: tuple[tuple[_AxisToken, ...], ...]
    spec_unreduced: tuple[_AxisToken, ...]
    spec_reduced: tuple[_AxisToken, ...]
    spec_unreduced_kind: str | None
    memory_kind: str | None
    memory_space: str | None
    layout_nid: int | None
    varying_axes: tuple[_AxisToken, ...]
    manual_unreduced: tuple[_AxisToken, ...]
    manual_reduced: tuple[_AxisToken, ...]
    manual_unreduced_kind: str | None


_ParamEntry = tuple[str, bytes, int | tuple[int, ...]]


@dataclasses.dataclass(frozen=True)
class _ScannedEqn:
    prim_name: str
    in_atoms: tuple[tuple[str, int, _ConstToken | None], ...]
    out_vars: tuple[int, ...]
    param_entries: tuple[_ParamEntry, ...]
    subregion_slots: tuple[int, ...]
    effects: tuple[str, ...]
    boundary_kind: int | None
    boundary_replay_slot: int | None


@dataclasses.dataclass(frozen=True)
class _ScannedRegion:
    var_aval_slots: tuple[int, ...]
    constvars: tuple[tuple[int, _ConstToken, int], ...]
    invars: tuple[int, ...]
    out_atoms: tuple[tuple[str, int, _ConstToken | None], ...]
    eqns: tuple[_ScannedEqn, ...]
    effects: tuple[str, ...]


class _RegionEncoder:
    """Two-phase `O(V + E + B)` encoder from post-JAX-transform `ClosedJaxpr` to Rust `RegionBuilder`.

    Phase 1 scans all regions, avals, constants, and structured equation parameters into ONE shared
    `CanonSession` DAG/SCC arena (zero per-parameter finalization calls, zero recursive Python tree
    serialization), then bulk-finalizes ALL parameter roots in ONE `O(V + E + B)` Rust pass via
    `CanonSession.finalize_many_digest_bytes`.
    Phase 2 materializes resolved avals, typed injective mesh/partition/manual axis names, replay
    boundaries, and bottom-up regions into `RegionBuilder`.
    """

    def __init__(self) -> None:
        self.builder = RegionBuilder()
        self.aval_slot_map: dict[_ScannedAval, int] = {}
        self._scanned_avals: list[_ScannedAval] = []
        self._scanned_regions: list[_ScannedRegion] = []
        self.region_memo: dict[tuple[int, tuple], int] = {}
        self.replay_boundaries: list[jax_core.JaxprEqn] = []
        self.opaque_params: list = []
        self._opaque_slots: dict[int, int] = {}
        self._keepalive: list = []
        self._session_nonce: int = fresh_local_exec_key()
        self.portable: bool = True
        self._param_session = CanonSession()
        self._param_pending: list[tuple[int, object]] = []
        self._needed_param_roots: list[int] = []
        self.param_canon_stats: Mapping[str, int] = {}
        self.python_objects_visited: int = 0

    def _intern_opaque(self, opaque) -> bytes:
        """Assigns a session-unique local slot to an opaque object, retaining a strong reference
        and marking the capture nonportable so distinct same-type instances never collide."""
        self.portable = False
        oid = id(opaque)
        slot = self._opaque_slots.get(oid)
        if slot is None:
            slot = len(self.opaque_params)
            self._opaque_slots[oid] = slot
            self.opaque_params.append(opaque)
        kind = type(opaque)
        return f"{self._session_nonce}:{slot}:{kind.__module__}.{kind.__qualname__}".encode()

    def _intern_param(self, target) -> int:
        node_id, inserted = self._param_session.intern_or_alloc(id(target), 0, _NK_NULL, b"")
        if inserted:
            self._keepalive.append(target)
            self._param_pending.append((node_id, target))
        return node_id

    def _need_param_root(self, target) -> int:
        node_id = self._intern_param(target)
        self._needed_param_roots.append(node_id)
        return node_id

    def _encode_axis_token(self, axis) -> _AxisToken:
        """Encodes any hashable JAX axis name injectively without collapsing types
        (`int(1)` vs `str('1')` vs `bool(True)`)."""
        if type(axis) is bool:
            return ("s", "b:1" if axis else "b:0")
        if type(axis) is int:
            return ("s", f"i:{axis}")
        if type(axis) is str:
            return ("s", f"s:{axis}")
        if isinstance(axis, bytes):
            return ("s", f"y:{axis.hex()}")
        return ("p", self._need_param_root(axis))

    def _resolve_axis_token(self, tok: _AxisToken, digest_by_root: Mapping[int, bytes]) -> str:
        kind, payload = tok
        if kind == "s":
            assert isinstance(payload, str)
            return payload
        assert isinstance(payload, int)
        return f"c:{digest_by_root[payload].hex()}"

    def _array_fingerprint_bytes(self, array_like) -> tuple[int, bytes] | None:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(array_like, jax.Array):
            if not array_like.is_fully_addressable:
                return _NK_OBJECT, self._intern_opaque(array_like)
            if jnp.issubdtype(array_like.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(array_like)))
                dtype_name = f"prng_key:{array_like.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(array_like))
                dtype_name = str(contiguous.dtype)
            fp = blake3_array_fingerprint(
                dtype_name, [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            return _NK_JAX_ARRAY, fp.encode()
        if isinstance(array_like, np.ndarray | np.generic):
            if isinstance(array_like, np.ndarray) and array_like.dtype.hasobject:
                return _NK_OBJECT, self._intern_opaque(array_like)
            contiguous = np.ascontiguousarray(np.asarray(array_like))
            fp = blake3_array_fingerprint(
                str(contiguous.dtype), [int(dim) for dim in contiguous.shape], contiguous.tobytes()
            )
            return _NK_NDARRAY, fp.encode()
        return None

    def _leaf_meta(self, cur) -> tuple[int, bytes] | None:
        import numpy as np

        if cur is None:
            return _NK_NULL, b""
        if type(cur) is bool:
            return _NK_BOOL, b"\x01" if cur else b"\x00"
        if type(cur) is int:
            return _NK_INT, str(cur).encode()
        if type(cur) is float:
            bits = struct.pack("<d", cur) if not math.isnan(cur) else _NAN_BITS
            return _NK_FLOAT, bits
        if type(cur) is complex:
            re_b = struct.pack("<d", cur.real) if not math.isnan(cur.real) else _NAN_BITS
            im_b = struct.pack("<d", cur.imag) if not math.isnan(cur.imag) else _NAN_BITS
            return _NK_COMPLEX, re_b + im_b
        if type(cur) is str:
            return _NK_STR, cur.encode()
        if isinstance(cur, bytes | bytearray):
            return _NK_BYTES, bytes(cur)
        if isinstance(cur, np.dtype):
            return _NK_DTYPE, str(cur).encode()
        if isinstance(cur, enum.Enum):
            tag = f"enum:{type(cur).__module__}.{type(cur).__qualname__}:{cur.name}"
            return _NK_NAMED, tag.encode()
        if isinstance(cur, type):
            return _NK_CLASS, f"{cur.__module__}.{cur.__qualname__}".encode()
        return self._array_fingerprint_bytes(cur)

    @staticmethod
    def _typed_scalar_le_bytes(value: float | complex, dtype) -> bytes:
        import numpy as np

        scalar = np.asarray(value, dtype=np.dtype(dtype))
        if scalar.dtype.byteorder == ">" or (scalar.dtype.byteorder == "=" and sys.byteorder == "big"):
            scalar = scalar.byteswap()
        return scalar.tobytes()

    def _jax_flattree_or_literal_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        from jax._src import flattree, literals

        if isinstance(cur, flattree.FTTuple):
            return _NK_RECORD, b"jax:FTTuple", [self._intern_param(e) for e in cur.elts]
        if isinstance(cur, flattree.FTSingleton):
            return _NK_RECORD, b"jax:FTSingleton", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTStatic):
            return _NK_RECORD, b"jax:FTStatic", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTFiltered):
            return _NK_RECORD, b"jax:FTFiltered", [self._intern_param(cur.val)]
        if isinstance(cur, flattree.FTDict):
            return _NK_RECORD, b"jax:FTDict", [
                self._intern_param(cur.keys),
                self._intern_param(cur._vals),
            ]
        if isinstance(cur, flattree.FTPyTree):
            return _NK_RECORD, b"jax:FTPyTree", [
                self._intern_param(cur.tree),
                self._intern_param(tuple(cur.vals)),
            ]
        if isinstance(cur, literals.TypedInt):
            return _NK_RECORD, b"jax:TypedInt", [
                self._intern_param(int(cur)),
                self._intern_param(cur.dtype),
            ]
        if isinstance(cur, literals.TypedFloat):
            return _NK_RECORD, b"jax:TypedFloat", [
                self._intern_param(self._typed_scalar_le_bytes(float(cur), cur.dtype)),
                self._intern_param(cur.dtype),
            ]
        if isinstance(cur, literals.TypedComplex):
            return _NK_RECORD, b"jax:TypedComplex", [
                self._intern_param(self._typed_scalar_le_bytes(complex(cur), cur.dtype)),
                self._intern_param(cur.dtype),
            ]
        kind = type(cur)
        if kind.__module__ in ("jax._src.flattree", "jax._src.util") and kind.__name__ in (
            "Either",
            "Left",
            "Right",
        ):
            if cur.is_left:
                return _NK_RECORD, b"jax:Either.Left", [self._intern_param(cur.from_left())]
            return _NK_RECORD, b"jax:Either.Right", [self._intern_param(cur.from_right())]
        return None

    def _jax_structural_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        import jax
        from jax._src import core as jax_core
        from jax._src.named_sharding import UNSPECIFIED
        from jax.core import ShapedArray
        from jax.experimental.layout import Format, Layout
        from jax.sharding import AbstractMesh, ManualAxisType, Mesh, NamedSharding, PartitionSpec

        from dew._rime import facts as rime_facts

        if cur is UNSPECIFIED:
            return _NK_NATIVE, b"jax:UNSPECIFIED", []
        if isinstance(cur, ManualAxisType):
            children = [
                self._intern_param(cur.varying),
                self._intern_param(cur.unreduced),
                self._intern_param(cur.reduced),
                self._intern_param(cur.unreduced_kind),
            ]
            return _NK_RECORD, b"jax:ManualAxisType", children
        if isinstance(cur, PartitionSpec):
            children = [
                self._intern_param(cur.partitions),
                self._intern_param(cur.unreduced),
                self._intern_param(cur.reduced),
                self._intern_param(cur.unreduced_kind),
            ]
            return _NK_RECORD, b"jax:PartitionSpec", children
        if cur is Layout.AUTO:
            return _NK_LAYOUT_AUTO, b"auto", []
        if isinstance(cur, Layout):
            children = [
                self._intern_param(cur.major_to_minor),
                self._intern_param(cur.tiling),
                self._intern_param(cur.sub_byte_element_size_in_bits),
            ]
            return _NK_RECORD, b"jax:Layout", children
        if isinstance(cur, Format):
            return _NK_FORMAT, b"jax:Format", [
                self._intern_param(cur.layout),
                self._intern_param(cur.sharding),
            ]
        if isinstance(cur, NamedSharding):
            children = [
                self._intern_param(cur.mesh),
                self._intern_param(cur.spec),
                self._intern_param(cur.memory_kind),
            ]
            return _NK_DEVICE_SHARDING, b"jax:NamedSharding", children
        if isinstance(cur, Mesh):
            sizes_node = self._param_session.alloc_node(_NK_SEQUENCE, b"mesh_sizes")
            size_children = [
                self._param_session.alloc_node(_NK_INT, str(int(cur.shape[name])).encode())
                for name in cur.axis_names
            ]
            self._param_session.set_children(sizes_node, size_children)
            children = [
                self._intern_param(cur.axis_names),
                self._intern_param(cur.axis_types),
                sizes_node,
            ]
            return _NK_DEVICE, b"jax:Mesh", children
        if isinstance(cur, AbstractMesh):
            children = [
                self._intern_param(cur.axis_sizes),
                self._intern_param(cur.axis_names),
                self._intern_param(cur.axis_types),
            ]
            return _NK_DEVICE, b"jax:AbstractMesh", children
        if isinstance(cur, ShapedArray):
            manual = cur.manual_axis_type
            manual_tuple = (
                None
                if manual is None
                else (manual.varying, manual.unreduced, manual.reduced, manual.unreduced_kind)
            )
            children = [
                self._intern_param(str(cur.dtype)),
                self._intern_param(tuple(int(d) for d in cur.shape)),
                self._intern_param(bool(cur.weak_type)),
                self._intern_param(cur.sharding),
                self._intern_param(cur.memory_space),
                self._intern_param(cur.layout),
                self._intern_param(manual_tuple),
            ]
            return _NK_RECORD, b"jax:ShapedArray", children
        if isinstance(cur, jax.tree_util.PyTreeDef):
            node = cur.node_data()
            if node is None:
                return _NK_TREE_LEAF, b"leaf", []
            node_kind, aux = node
            tag = f"{node_kind.__module__}.{node_kind.__qualname__}".encode()
            children = [self._intern_param(aux), *(self._intern_param(ch) for ch in cur.children())]
            return _NK_TREE_NODE, tag, children
        if isinstance(cur, jax.lax.DotAlgorithm):
            fields = (
                cur.lhs_precision_type,
                cur.rhs_precision_type,
                cur.accumulation_type,
                cur.lhs_component_count,
                cur.rhs_component_count,
                cur.num_primitive_operations,
                cur.allow_imprecise_accumulation,
            )
            return _NK_RECORD, b"jax:DotAlgorithm", [self._intern_param(part) for part in fields]
        if isinstance(cur, jax_core.Jaxpr):
            sub_slot = self._scan_jaxpr(cur.jaxpr, cur.consts)
            return _NK_NATIVE, f"jax:ClosedJaxpr:{sub_slot}".encode(), []
        if isinstance(cur, rime_facts.VALUE_TYPES):
            _, args = cur.__reduce__()
            tag = f"rime:{type(cur).__qualname__}".encode()
            return _NK_RECORD, tag, [self._intern_param(args)]
        return self._jax_flattree_or_literal_meta(cur)

    def _container_meta(self, cur) -> tuple[int, bytes, list[int]] | None:
        import jax

        if isinstance(cur, functools.partial):
            kind = type(cur)
            if kind not in (functools.partial, jax.tree_util.Partial):
                # Subclasses (including dataclass subclasses of Partial) may carry C-backed
                # or custom callable state; never let them fall through to dataclass reflection.
                return None
            tag = f"{kind.__module__}.{kind.__qualname__}".encode()
            children = [
                self._intern_param(cur.func),
                self._intern_param(cur.args),
                self._intern_param(cur.keywords),
            ]
            extra = cur.__dict__
            if extra:
                extra_nodes: list[int] = []
                for attr_name, attr_val in sorted(extra.items()):
                    fn_id = self._param_session.alloc_node(_NK_NAMED_FIELD, str(attr_name).encode())
                    self._param_session.set_children(fn_id, [self._intern_param(attr_val)])
                    extra_nodes.append(fn_id)
                attrs_node = self._param_session.alloc_node(_NK_RECORD, b"partial_attrs")
                self._param_session.set_children(attrs_node, extra_nodes)
                children.append(attrs_node)
            return _NK_PARTIAL, tag, children
        if isinstance(cur, tuple):
            kind = type(cur)
            tag = b"tuple" if kind is tuple else f"nt:{kind.__module__}.{kind.__qualname__}".encode()
            return _NK_SEQUENCE, tag, [self._intern_param(element) for element in cur]
        if isinstance(cur, list):
            return _NK_SEQUENCE, b"list", [self._intern_param(element) for element in cur]
        if isinstance(cur, set | frozenset):
            # Capture unordered members ONCE in the single arena; Rust `rime-canon` orders them
            # canonically from cached bottom-up Merkle digests with zero re-traversal.
            tag = b"frozenset" if isinstance(cur, frozenset) else b"set"
            return _NK_UNORDERED_SET, tag, [self._intern_param(element) for element in cur]
        if isinstance(cur, Mapping):
            kind = type(cur)
            tag = f"map:{kind.__module__}.{kind.__qualname__}".encode()
            entries: list[int] = []
            for key, entry_value in cur.items():
                entry_id = self._param_session.alloc_node(_NK_MAP_ENTRY, b"")
                self._param_session.set_children(
                    entry_id, [self._intern_param(key), self._intern_param(entry_value)]
                )
                entries.append(entry_id)
            return _NK_UNORDERED_MAP, tag, entries
        if (
            dataclasses.is_dataclass(cur)
            and not isinstance(cur, type)
            and all(base is object or dataclasses.is_dataclass(base) for base in type(cur).__mro__)
        ):
            kind = type(cur)
            tag = f"dc:{kind.__module__}.{kind.__qualname__}".encode()
            field_nodes: list[int] = []
            for field in dataclasses.fields(cur):
                fn_id = self._param_session.alloc_node(_NK_NAMED_FIELD, field.name.encode())
                self._param_session.set_children(fn_id, [self._intern_param(getattr(cur, field.name))])
                field_nodes.append(fn_id)
            return _NK_RECORD, tag, field_nodes
        return None

    def _drain_param_worklist(self) -> None:
        while self._param_pending:
            node_id, cur = self._param_pending.pop()
            self.python_objects_visited += 1
            leaf = self._leaf_meta(cur)
            if leaf is not None:
                kind_code, payload = leaf
                self._param_session.set_node_meta(node_id, kind_code, payload)
                self._param_session.set_children(node_id, [])
                continue
            # Check JAX structural types BEFORE container check (e.g., PartitionSpec vs tuple).
            structured = self._jax_structural_meta(cur) or self._container_meta(cur)
            if structured is not None:
                kind_code, payload, children = structured
                self._param_session.set_node_meta(node_id, kind_code, payload)
                self._param_session.set_children(node_id, children)
                continue
            self._param_session.set_node_meta(node_id, _NK_OBJECT, self._intern_opaque(cur))
            self._param_session.set_children(node_id, [])

    def _scan_const(self, value) -> tuple[_ConstToken, tuple]:
        import jax
        import jax.numpy as jnp
        import numpy as np

        if isinstance(value, jax.Array) and not value.is_fully_addressable:
            opaque_tag = self._intern_opaque(value)
            shape = [int(dim) for dim in value.shape]
            digest = blake3_domain_bytes(
                "dew.const.unaddressable.v1",
                f"{value.dtype}:{shape}:".encode() + opaque_tag,
            )
            return ("d", digest, False), ("d", digest, False)
        if isinstance(value, jax.Array | np.ndarray | np.generic):
            if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
                contiguous = np.ascontiguousarray(np.asarray(jax.random.key_data(value)))
                dtype_name = f"prng_key:{value.dtype}"
            else:
                contiguous = np.ascontiguousarray(np.asarray(value))
                dtype_name = str(contiguous.dtype)
            digest = blake3_array_fingerprint(
                dtype_name,
                [int(dim) for dim in contiguous.shape],
                contiguous.tobytes(),
            )
            return ("d", digest, True), ("d", digest, True)
        nid = self._need_param_root(value)
        return ("p", nid, True), _scalar_const_memo_tag(value, nid)

    def _record_aval(self, aval: jax_core.AbstractValue) -> int:
        from jax.core import ShapedArray
        from jax.sharding import NamedSharding

        mesh_axes: list[tuple[_AxisToken, int, int | None]] = []
        partition_spec: list[tuple[_AxisToken, ...]] = []
        spec_unreduced: list[_AxisToken] = []
        spec_reduced: list[_AxisToken] = []
        spec_unreduced_kind: str | None = None
        memory_kind: str | None = None
        memory_space: str | None = None
        layout_nid: int | None = None
        varying_axes: list[_AxisToken] = []
        manual_unreduced: list[_AxisToken] = []
        manual_reduced: list[_AxisToken] = []
        manual_unreduced_kind: str | None = None

        if isinstance(aval, ShapedArray):
            dtype = str(aval.dtype)
            shape = tuple(int(dim) for dim in aval.shape)
            weak_type = bool(aval.weak_type)
            if isinstance(aval.sharding, NamedSharding):
                mesh = aval.sharding.mesh
                axis_types = mesh.axis_types
                axis_sizes = tuple(int(s) for s in mesh.axis_sizes)
                for pos, name in enumerate(mesh.axis_names):
                    raw_type = str(axis_types[pos]).lower() if pos < len(axis_types) else "auto"
                    mode = 2 if "manual" in raw_type else (1 if "explicit" in raw_type else 0)
                    size = int(axis_sizes[pos]) if pos < len(axis_sizes) else None
                    mesh_axes.append((self._encode_axis_token(name), mode, size))
                spec = aval.sharding.spec
                for dim in spec.partitions:
                    if dim is None:
                        partition_spec.append(())
                    elif isinstance(dim, tuple):
                        partition_spec.append(tuple(self._encode_axis_token(ax) for ax in dim))
                    else:
                        partition_spec.append((self._encode_axis_token(dim),))
                spec_unreduced = [self._encode_axis_token(ax) for ax in spec.unreduced]
                spec_reduced = [self._encode_axis_token(ax) for ax in spec.reduced]
                spec_unreduced_kind = _opt_enum_str(spec.unreduced_kind)
                memory_kind = aval.sharding.memory_kind
            memory_space = _opt_enum_str(aval.memory_space)
            if aval.layout is not None:
                layout_nid = self._need_param_root(aval.layout)
            manual = aval.manual_axis_type
            if manual is not None:
                varying_axes = [self._encode_axis_token(ax) for ax in manual.varying]
                manual_unreduced = [self._encode_axis_token(ax) for ax in manual.unreduced]
                manual_reduced = [self._encode_axis_token(ax) for ax in manual.reduced]
                manual_unreduced_kind = _opt_enum_str(manual.unreduced_kind)
        else:
            dtype = type(aval).__name__
            shape = ()
            weak_type = False

        scanned = _ScannedAval(
            dtype=dtype,
            shape=shape,
            weak_type=weak_type,
            mesh_axes=tuple(mesh_axes),
            partition_spec=tuple(partition_spec),
            spec_unreduced=tuple(spec_unreduced),
            spec_reduced=tuple(spec_reduced),
            spec_unreduced_kind=spec_unreduced_kind,
            memory_kind=memory_kind,
            memory_space=memory_space,
            layout_nid=layout_nid,
            varying_axes=tuple(varying_axes),
            manual_unreduced=tuple(manual_unreduced),
            manual_reduced=tuple(manual_reduced),
            manual_unreduced_kind=manual_unreduced_kind,
        )
        slot = self.aval_slot_map.get(scanned)
        if slot is None:
            slot = len(self._scanned_avals)
            self.aval_slot_map[scanned] = slot
            self._scanned_avals.append(scanned)
        return slot

    def _scan_var(self, local_vars: dict[int, int], var_aval_slots: list[int], var: jax_core.Var) -> int:
        key = id(var)
        local_vid = local_vars.get(key)
        if local_vid is None:
            local_vid = len(var_aval_slots)
            local_vars[key] = local_vid
            var_aval_slots.append(self._record_aval(var.aval))
        return local_vid

    def _scan_atom(
        self,
        local_vars: dict[int, int],
        var_aval_slots: list[int],
        atom: jax_core.Atom,
    ) -> tuple[str, int, _ConstToken | None]:
        from jax._src import core as jax_core

        if isinstance(atom, jax_core.Var):
            return ("var", self._scan_var(local_vars, var_aval_slots, atom), None)
        aval_slot = self._record_aval(atom.aval)
        const_tok, _ = self._scan_const(atom.val)
        return ("lit", aval_slot, const_tok)

    @staticmethod
    def _scan_effects(local_vars: Mapping[int, int], effects) -> tuple[str, ...]:
        from jax._src import effects as jax_effects

        if not effects:
            return ()
        encoded: list[str] = []
        for eff in effects:
            if isinstance(eff, jax_effects.JaxprInputEffect):
                place = local_vars.get(id(eff.input))
                if place is not None:
                    encoded.append(f"in:{type(eff).__module__}.{type(eff).__qualname__}:{place}")
                    continue
            encoded.append(f"raw:{type(eff).__module__}.{type(eff).__qualname__}:{eff}")
        encoded.sort()
        return tuple(encoded)

    def _scan_jaxpr(self, jaxpr: jax_core.Jaxpr, consts: Sequence) -> int:
        from jax._src import core as jax_core

        const_tokens: list[_ConstToken] = []
        memo_parts: list[tuple] = []
        for cval in consts:
            ctok, mpart = self._scan_const(cval)
            const_tokens.append(ctok)
            memo_parts.append(mpart)
        memo_key = (id(jaxpr), tuple(memo_parts))
        cached_slot = self.region_memo.get(memo_key)
        if cached_slot is not None:
            return cached_slot
        self._keepalive.append(jaxpr)

        local_vars: dict[int, int] = {}
        var_aval_slots: list[int] = []
        constvars: list[tuple[int, _ConstToken, int]] = []
        for slot, (cvar, ctok) in enumerate(zip(jaxpr.constvars, const_tokens, strict=True)):
            local_vid = self._scan_var(local_vars, var_aval_slots, cvar)
            constvars.append((local_vid, ctok, slot))

        invars = tuple(self._scan_var(local_vars, var_aval_slots, var) for var in jaxpr.invars)
        scanned_eqns: list[_ScannedEqn] = []
        for eqn in jaxpr.eqns:
            prim_name = eqn.primitive.name
            subregion_slots: list[int] = []
            param_entries: list[_ParamEntry] = []
            for pname, pval in sorted(eqn.params.items()):
                pname_bytes = pname.encode()
                if isinstance(pval, jax_core.Jaxpr):
                    sub_idx = len(subregion_slots)
                    subregion_slots.append(self._scan_jaxpr(pval.jaxpr, pval.consts))
                    param_entries.append(("R", pname_bytes, sub_idx))
                elif (
                    isinstance(pval, tuple | list)
                    and len(pval) > 0
                    and all(isinstance(branch, jax_core.Jaxpr) for branch in pval)
                ):
                    branch_slots: list[int] = []
                    for branch in pval:
                        branch_slots.append(len(subregion_slots))
                        subregion_slots.append(self._scan_jaxpr(branch.jaxpr, branch.consts))
                    param_entries.append(("B", pname_bytes, tuple(branch_slots)))
                else:
                    param_entries.append(("P", pname_bytes, self._need_param_root(pval)))

            eqn_effects = self._scan_effects(local_vars, eqn.effects)
            okind = _opaque_kind_for(prim_name)
            replay_slot: int | None = None
            if okind is not None:
                replay_slot = len(self.replay_boundaries)
                self.replay_boundaries.append(eqn)

            in_atoms = tuple(self._scan_atom(local_vars, var_aval_slots, atom) for atom in eqn.invars)
            out_vars = tuple(self._scan_var(local_vars, var_aval_slots, var) for var in eqn.outvars)
            scanned_eqns.append(
                _ScannedEqn(
                    prim_name=prim_name,
                    in_atoms=in_atoms,
                    out_vars=out_vars,
                    param_entries=tuple(param_entries),
                    subregion_slots=tuple(subregion_slots),
                    effects=eqn_effects,
                    boundary_kind=okind,
                    boundary_replay_slot=replay_slot,
                )
            )

        out_atoms = tuple(self._scan_atom(local_vars, var_aval_slots, atom) for atom in jaxpr.outvars)
        region_effects = self._scan_effects(local_vars, jaxpr.effects)
        region_slot = len(self._scanned_regions)
        self._scanned_regions.append(
            _ScannedRegion(
                var_aval_slots=tuple(var_aval_slots),
                constvars=tuple(constvars),
                invars=invars,
                out_atoms=out_atoms,
                eqns=tuple(scanned_eqns),
                effects=region_effects,
            )
        )
        self.region_memo[memo_key] = region_slot
        return region_slot

    def _resolve_const(self, ctok: _ConstToken, digest_by_root: Mapping[int, bytes]) -> tuple[str, bool]:
        kind, payload, addressable = ctok
        if kind == "d":
            assert isinstance(payload, str)
            return payload, addressable
        assert isinstance(payload, int)
        return blake3_domain_bytes("dew.const.scalar.v1", digest_by_root[payload]), addressable

    def _finalize_param_roots(self) -> dict[int, bytes]:
        self._drain_param_worklist()
        # Preserve exact deterministic program-occurrence order (never arena allocation order!).
        ordered_roots = list(dict.fromkeys(self._needed_param_roots))
        if not ordered_roots:
            self.param_canon_stats = {
                "version": CANON_VERSION,
                "nodes_visited": 0,
                "edges_visited": 0,
                "acyclic_nodes": 0,
                "cyclic_nodes": 0,
                "encoded_bytes": 0,
                "sort_comparisons": 0,
                "unordered_cyclic_tie": 0,
            }
            return {}
        digests, stats = self._param_session.finalize_many_digest_bytes(ordered_roots)
        self.param_canon_stats = dict(stats)
        if stats.get("unordered_cyclic_tie", 0):
            # Never promote arbitrary iteration order into a portable key when cyclic unordered
            # keys tie structurally: keep execution strictly local via the session nonce.
            self.portable = False
            nonce_bytes = struct.pack("<Q", self._session_nonce)
            return {
                root: bytes.fromhex(blake3_domain_bytes("dew.canon.local_tie.v4", nonce_bytes + digest))
                for root, digest in zip(ordered_roots, digests, strict=True)
            }
        return dict(zip(ordered_roots, digests, strict=True))

    def _materialize_avals(self, digest_by_root: Mapping[int, bytes]) -> list[int]:
        resolved_aval_cache: dict[tuple, int] = {}
        aval_slot_to_id: list[int] = []
        for av in self._scanned_avals:
            mesh_axes = [
                (self._resolve_axis_token(tok, digest_by_root), mode, size)
                for tok, mode, size in av.mesh_axes
            ]
            partition_spec = [
                [self._resolve_axis_token(tok, digest_by_root) for tok in dim]
                for dim in av.partition_spec
            ]
            spec_unreduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.spec_unreduced
            )
            spec_reduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.spec_reduced
            )
            varying_axes = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.varying_axes
            )
            manual_unreduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.manual_unreduced
            )
            manual_reduced = sorted(
                self._resolve_axis_token(tok, digest_by_root) for tok in av.manual_reduced
            )
            layout_bytes = b"" if av.layout_nid is None else digest_by_root[av.layout_nid]
            aval_key = (
                av.dtype,
                av.shape,
                av.weak_type,
                tuple(mesh_axes),
                tuple(tuple(d) for d in partition_spec),
                tuple(spec_unreduced),
                tuple(spec_reduced),
                av.spec_unreduced_kind,
                av.memory_kind,
                av.memory_space,
                layout_bytes,
                tuple(varying_axes),
                tuple(manual_unreduced),
                tuple(manual_reduced),
                av.manual_unreduced_kind,
            )
            rust_aval_id = resolved_aval_cache.get(aval_key)
            if rust_aval_id is None:
                rust_aval_id = self.builder.add_aval(
                    av.dtype,
                    list(av.shape),
                    av.weak_type,
                    mesh_axes,
                    partition_spec,
                    varying_axes,
                    av.memory_kind,
                    spec_unreduced,
                    spec_reduced,
                    av.spec_unreduced_kind,
                    av.memory_space,
                    layout_bytes,
                    manual_unreduced,
                    manual_reduced,
                    av.manual_unreduced_kind,
                )
                resolved_aval_cache[aval_key] = rust_aval_id
            aval_slot_to_id.append(rust_aval_id)
        return aval_slot_to_id

    @staticmethod
    def _encode_eqn_params(
        param_entries: tuple[_ParamEntry, ...],
        digest_by_root: Mapping[int, bytes],
    ) -> str:
        scalar_params = bytearray()
        for tag, pname_bytes, payload in param_entries:
            if tag == "R":
                assert isinstance(payload, int)
                _write_framed(scalar_params, b"R", pname_bytes + struct.pack("<I", payload))
            elif tag == "B":
                assert isinstance(payload, tuple)
                encoded_slots = pname_bytes + b":" + b",".join(str(slot).encode() for slot in payload)
                _write_framed(scalar_params, b"B", encoded_slots)
            else:
                assert isinstance(payload, int)
                _write_framed(scalar_params, b"K", pname_bytes)
                _write_framed(scalar_params, b"V", digest_by_root[payload])
        return blake3_domain_bytes("dew.eqn.params.v1", bytes(scalar_params))

    def _resolve_atoms(
        self,
        atoms: tuple[tuple[str, int, _ConstToken | None], ...],
        local_var_ids: list[int],
        aval_slot_to_id: list[int],
        digest_by_root: Mapping[int, bytes],
    ) -> list[tuple[str, int, str | None]]:
        resolved: list[tuple[str, int, str | None]] = []
        for kind, slot_ref, ctok in atoms:
            if kind == "var":
                resolved.append(("var", local_var_ids[slot_ref], None))
            else:
                assert ctok is not None
                ldig, _ = self._resolve_const(ctok, digest_by_root)
                resolved.append(("lit", aval_slot_to_id[slot_ref], ldig))
        return resolved

    def _materialize_regions(
        self,
        aval_slot_to_id: list[int],
        digest_by_root: Mapping[int, bytes],
    ) -> list[int]:
        region_slot_to_id: list[int] = []
        for reg in self._scanned_regions:
            local_var_ids = [self.builder.add_var(aval_slot_to_id[slot]) for slot in reg.var_aval_slots]
            constvars: list[tuple[int, str, bool, int]] = []
            for local_vid, ctok, slot in reg.constvars:
                cdigest, addressable = self._resolve_const(ctok, digest_by_root)
                constvars.append((local_var_ids[local_vid], cdigest, addressable, slot))
            invars = [local_var_ids[var_slot] for var_slot in reg.invars]

            eqns_encoded = []
            for eqn in reg.eqns:
                params_digest = self._encode_eqn_params(eqn.param_entries, digest_by_root)
                boundary_id: int | None = None
                if eqn.boundary_kind is not None and eqn.boundary_replay_slot is not None:
                    boundary_id = self.builder.add_boundary(
                        eqn.boundary_kind, eqn.prim_name, params_digest, eqn.boundary_replay_slot
                    )
                in_atoms = self._resolve_atoms(eqn.in_atoms, local_var_ids, aval_slot_to_id, digest_by_root)
                out_vars = [local_var_ids[var_slot] for var_slot in eqn.out_vars]
                subregions = [region_slot_to_id[sub_slot] for sub_slot in eqn.subregion_slots]
                eqns_encoded.append(
                    (
                        eqn.prim_name,
                        in_atoms,
                        out_vars,
                        params_digest,
                        list(eqn.effects),
                        subregions,
                        boundary_id,
                    )
                )

            out_atoms = self._resolve_atoms(reg.out_atoms, local_var_ids, aval_slot_to_id, digest_by_root)
            region_id = self.builder.add_region(
                constvars, invars, out_atoms, eqns_encoded, list(reg.effects)
            )
            region_slot_to_id.append(region_id)
        return region_slot_to_id

    def finalize_into_builder(self, root_slot: int) -> int:
        """Runs ONE bulk `CanonSession.finalize_many_digest_bytes` pass across all captured params
        and materializes resolved avals, boundaries, and regions into `self.builder`."""
        digest_by_root = self._finalize_param_roots()
        aval_slot_to_id = self._materialize_avals(digest_by_root)
        region_slot_to_id = self._materialize_regions(aval_slot_to_id, digest_by_root)
        return region_slot_to_id[root_slot]


def capture_closed_jaxpr(
    closed: jax_core.Jaxpr,
    *,
    numerics_policy: str = "default",
    unsized_mesh: bool = True,
) -> CapturedRegion:
    """Captures a post-JAX-transform `ClosedJaxpr` directly into Rust `RegionBuilder` (arena-indexed
    typed Region DAG) in `O(V + E + B)` and returns a `CapturedRegion` retaining the exact replay
    boundary table, opaque parameter table, portability status, and single-pass canonicalization stats.

    Preserves closed constant bindings, effects, nested `Manual`/`Explicit`/`Auto` mesh axes with
    injective typed axis identities, full placement/layout/memory-space/manual-axis identity, and
    opaque call/AD boundaries without StableHLO round-tripping.
    """
    encoder = _RegionEncoder()
    root_slot = encoder._scan_jaxpr(closed.jaxpr, closed.consts)
    root_id = encoder.finalize_into_builder(root_slot)
    sem_key = encoder.builder.semantic_key(root_id, numerics_policy, unsized_mesh)
    return CapturedRegion(
        builder=encoder.builder,
        root_region_id=root_id,
        semantic_key=sem_key,
        replay_boundaries=tuple(encoder.replay_boundaries),
        opaque_params=tuple(encoder.opaque_params),
        portable=encoder.portable,
        param_canon_stats=encoder.param_canon_stats,
        python_objects_visited=encoder.python_objects_visited,
    )
