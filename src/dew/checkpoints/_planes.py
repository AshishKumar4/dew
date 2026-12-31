"""Lossless ZipNN-style float-plane checkpoint codec over standard TensorStore Zarr arrays (row 17534).

Large (`>= min_bytes`) `bfloat16`, `float16`, and `float32` tensors rotate their IEEE-754 bit patterns
left by 1 bit (`rotl1`, placing the 8-bit exponent cleanly in one byte and the sign beside the top
mantissa bits), then store the exponent plane with fast Zstd and adaptively bypass Zstd (`compressor: null`)
on incompressible mantissa planes. Small tensors and non-float tensors use the configured Orbax fallback
codec. All plane descriptors for a step live in one `_planes` JSON manifest beside `_sharding`; legacy
Orbax checkpoints without `_planes` read unchanged through Orbax's standard `ArrayHandler`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import dataclasses
import hashlib
import json
import math
from collections.abc import Coroutine, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tensorstore as ts
import zstandard as zstd
from etils import epath
from orbax.checkpoint._src.asyncio_utils import run_sync
from orbax.checkpoint._src.serialization import limits
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, CompressionSpec

from dew._records import scoped
from dew.distributed.regions import bounds

if TYPE_CHECKING:
    from jaxlib._jax import Device

PLANES_MANIFEST = "_planes"
"""Step-level JSON manifest beside `_sharding` mapping URL-safe base64 array names to plane descriptors."""

PLANE_NAMESPACE = "__dew_planes__"
"""Dedicated internal TensorStore namespace holding `PlaneCodec` sub-arrays, avoiding collisions with
ordinary sibling mapping leaves such as `weights/exp` beside `weights`."""

PLANE_DTYPES = (np.dtype(jnp.bfloat16), np.dtype(jnp.float16), np.dtype(jnp.float32))
"""IEEE-754 floating dtypes eligible for lossless `rotl1` exponent-plane splitting."""

_DEFAULT_FALLBACK: CompressionSpec = BloscCompression(
    cname="zstd", clevel=1, shuffle=BloscShuffle.BITSHUFFLE)


@dataclasses.dataclass(frozen=True)
class PlaneCodec:
    """Lossless exponent-plane + adaptive mantissa-bypass codec for Dew checkpoints (`Checkpoints.codec`)."""

    level: int = 1
    min_bytes: int = 65536
    sample_bytes: int = 65536
    compress_threshold: float = 0.95
    fallback: CompressionSpec = _DEFAULT_FALLBACK


def eligible_plane_array(value, codec: PlaneCodec | None) -> bool:
    """Whether `value` uses `PlaneCodec`: a JAX array of an eligible float dtype at or above `min_bytes`."""
    if codec is None or not isinstance(value, jax.Array) or not jnp.issubdtype(value.dtype, jnp.floating):
        return False
    return (np.dtype(value.dtype) in PLANE_DTYPES
            and int(value.size) * int(value.dtype.itemsize) >= codec.min_bytes)


def split_planes(array: np.ndarray) -> tuple[tuple[str, np.ndarray], ...]:
    """Rotate `array`'s IEEE-754 bits left by 1 (little-endian canonical) and split into byte/word planes."""
    dtype = np.dtype(array.dtype)
    if dtype.itemsize == 2:
        rot = np.ascontiguousarray(array).view(np.uint16).astype(np.dtype("<u2"), copy=True)
        hi = rot >> np.uint16(15)
        rot <<= np.uint16(1)
        rot |= hi
        bv = rot.view(np.uint8).reshape(*rot.shape, 2)
        return (("exp", np.ascontiguousarray(bv[..., 1])), ("mant", np.ascontiguousarray(bv[..., 0])))
    if dtype.itemsize == 4:
        rot = np.ascontiguousarray(array).view(np.uint32).astype(np.dtype("<u4"), copy=True)
        hi = rot >> np.uint32(31)
        rot <<= np.uint32(1)
        rot |= hi
        bv = rot.view(np.uint8).reshape(*rot.shape, 4)
        lo = rot.view(np.dtype("<u2")).reshape(*rot.shape, 2)[..., 0]
        return (("exp", np.ascontiguousarray(bv[..., 3])),
                ("hi", np.ascontiguousarray(bv[..., 2])),
                ("lo", np.ascontiguousarray(lo)))
    raise ValueError(f"PlaneCodec only supports 16-bit and 32-bit floats, got {dtype}")


def join_planes(planes: Mapping[str, np.ndarray], dtype: np.dtype) -> np.ndarray:
    """Exact inverse of `split_planes` using one single output buffer and in-place right rotation."""
    dtype = np.dtype(dtype)
    if dtype.itemsize == 2:
        exp, mant = planes["exp"], planes["mant"]
        out = np.empty(exp.shape, dtype=np.dtype("<u2"))
        bv = out.view(np.uint8).reshape(*exp.shape, 2)
        bv[..., 1] = exp
        bv[..., 0] = mant
        low = out << np.uint16(15)
        out >>= np.uint16(1)
        out |= low
        return out.astype(np.uint16, copy=False).view(dtype)
    if dtype.itemsize == 4:
        exp, hi, lo = planes["exp"], planes["hi"], planes["lo"]
        out = np.empty(exp.shape, dtype=np.dtype("<u4"))
        bv = out.view(np.uint8).reshape(*exp.shape, 4)
        bv[..., 3] = exp
        bv[..., 2] = hi
        out.view(np.dtype("<u2")).reshape(*exp.shape, 2)[..., 0] = lo
        low = out << np.uint32(31)
        out >>= np.uint32(1)
        out |= low
        return out.astype(np.uint32, copy=False).view(dtype)
    raise ValueError(f"PlaneCodec only supports 16-bit and 32-bit floats, got {dtype}")


def plane_names_for(dtype: np.dtype) -> tuple[str, ...]:
    """Ordered plane names stored for `dtype`."""
    return ("exp", "mant") if np.dtype(dtype).itemsize == 2 else ("exp", "hi", "lo")


def plane_dtype_for(name: str) -> np.dtype:
    """Storage dtype of plane `name`."""
    return np.dtype("<u2") if name == "lo" else np.dtype("uint8")


def sample_compressible(plane: np.ndarray, codec: PlaneCodec) -> bool:
    """Fast Zstd-1 compressibility check on the leading `codec.sample_bytes` of `plane`."""
    raw = np.ascontiguousarray(plane).view(np.uint8).ravel()
    sample = raw[:min(codec.sample_bytes, raw.size)].tobytes()
    if not sample:
        return False
    compressed = zstd.ZstdCompressor(level=1).compress(sample)
    return len(compressed) < codec.compress_threshold * len(sample)


DEVICE_MEMORY = (None, "device")
"""The memory kinds of a device's own memory, where its programs read and write; any other (`pinned_host`,
`unpinned_host`) is the host's (`on_host_memory`)."""


def on_host_memory(array: jax.Array | np.ndarray) -> bool:
    """Whether `array` lies in host memory: a host array, or a device's array in a host memory space (an
    optimizer state or EMA copy a host layout keeps in `pinned_host`), which no device computation may read:
    a GPU's compiler refuses a program whose operand or result lies there unstated (E1200,
    `CompileTimeHostOffloadOutputLocationMismatch`)."""
    return not isinstance(array, jax.Array) or array.sharding.memory_kind not in DEVICE_MEMORY


def host_values(shard: jax.Array | np.ndarray, index: tuple[slice, ...] | None = None) -> np.ndarray:
    """`shard[index]` (whole where None), one device's array or a host one, as a host array: sliced on its
    device first where it lies there, so only those elements cross its link; where it lies in host memory
    (`on_host_memory`), read where it lies and sliced on the host, no device program over it."""
    if on_host_memory(shard):
        held = np.asarray(shard)
        return held if index is None else held[index]
    return np.asarray(jax.device_get(shard if index is None else shard[index]))


def decide_compress_device(value: jax.Array, codec: PlaneCodec, *,
                           replica_id: int | None = None) -> dict[str, bool]:
    """Choose Zstd vs raw per plane by transferring only a bounded `sample_bytes` prefix from one shard, read
    where it lies (`host_values`)."""
    pnames = plane_names_for(value.dtype)
    shard = next((s for s in value.addressable_shards
                  if replica_id is None or s.replica_id == replica_id), None)
    if shard is None or shard.data.size == 0:
        return dict.fromkeys(pnames, True)
    count = min(max(1, codec.sample_bytes // max(1, np.dtype(value.dtype).itemsize)), int(shard.data.size))
    prefix = (host_values(shard.data).reshape(-1)[:count] if on_host_memory(shard.data)
              else host_values(shard.data.reshape(-1), (slice(0, count),)))
    return {name: sample_compressible(plane, codec) for name, plane in split_planes(prefix)}


def dtype_from_name(name: str) -> np.dtype:
    """Parse a serialized NumPy/JAX float dtype name, including `bfloat16`."""
    return np.dtype(jnp.bfloat16) if name == "bfloat16" else np.dtype(name)


def manifest_key(name: str) -> str:
    """URL-safe base64 key under which `name` is stored in `_planes` and `_sharding`."""
    return base64.urlsafe_b64encode(name.encode()).decode()


def manifest_name(key: str) -> str:
    """The logical array name a `_planes` or `_sharding` key stores (`manifest_key`'s inverse)."""
    return base64.urlsafe_b64decode(key.encode("ascii")).decode("utf-8")


def plane_store_prefix(name: str) -> str:
    """Internal TensorStore namespace prefix for `PlaneCodec` sub-arrays of logical array `name`."""
    return f"{PLANE_NAMESPACE}/{manifest_key(name)}"


def plane_storage_name(name: str, plane: str, desc: Mapping[str, object] | None = None) -> str:
    """Shared TensorStore path for `plane` of logical array `name` across write, metadata, and restore
    (preserving legacy unnamespaced `zipnn_v1` checkpoints whose descriptor omits `'prefix'`)."""
    if desc is None:
        return f"{plane_store_prefix(name)}/{plane}"
    prefix = desc.get("prefix")
    return f"{prefix}/{plane}" if isinstance(prefix, str) else f"{name}/{plane}"


def frozen_store_key(digest: str, value, codec: CompressionSpec | PlaneCodec) -> str:
    """`FROZEN_STORE` entry name separating plane-encoded collections from stock-Orbax ones while
    preserving content deduplication within each storage format."""
    if isinstance(codec, PlaneCodec) and any(
            eligible_plane_array(leaf, codec) for leaf in jax.tree.leaves(value)):
        return f"{digest}-planes"
    return digest


def _manifest_kvstore(param: ocp.type_handlers.ParamInfo, filename: str) -> dict:
    return ocp.type_handlers.get_json_tspec_read(
        param.replace(name=filename), use_ocdbt=False)["kvstore"]


class CorruptPlanesManifest(ValueError):
    """Raised when a checkpoint's `_planes` manifest exists on disk but cannot be parsed or validated."""


def _parse_plane_desc(
    key: str, desc: object,
) -> tuple[np.dtype, tuple[int, ...], tuple[str, ...]]:
    """Validate one `_planes` manifest descriptor and return `(dtype, shape, plane_names)`."""
    if not isinstance(desc, Mapping) or desc.get("format") != "zipnn_v1":
        raise CorruptPlanesManifest(
            f"invalid _planes manifest entry for {key!r}: unsupported or corrupt format")
    for req in ("dtype", "shape", "planes", "compressed"):
        if req not in desc:
            raise CorruptPlanesManifest(
                f"invalid _planes manifest entry for {key!r}: missing {req!r}")
    try:
        dtype = dtype_from_name(str(desc["dtype"]))
        expected_planes = plane_names_for(dtype)
    except (TypeError, ValueError) as err:
        raise CorruptPlanesManifest(
            f"invalid _planes manifest dtype for {key!r}: {desc['dtype']!r}") from err
    raw_planes = desc["planes"]
    if (not isinstance(raw_planes, Sequence) or isinstance(raw_planes, str | bytes)
            or tuple(str(p) for p in raw_planes) != expected_planes):
        raise CorruptPlanesManifest(
            f"invalid _planes manifest planes for {key!r}: {raw_planes!r}, expected {expected_planes!r}")
    raw_shape = desc["shape"]
    if (not isinstance(raw_shape, Sequence) or isinstance(raw_shape, str | bytes)
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in raw_shape)):
        raise CorruptPlanesManifest(f"invalid _planes manifest shape for {key!r}: {raw_shape!r}")
    if not isinstance(desc["compressed"], Mapping):
        raise CorruptPlanesManifest(f"invalid _planes manifest compressed map for {key!r}")
    return dtype, tuple(int(dim) for dim in raw_shape), expected_planes


def _validate_planes_manifest(parsed: Mapping[str, object]) -> Mapping[str, object]:
    """Validate `_planes` manifest version and per-entry schema so corruption never falls back silently."""
    out: dict[str, object] = {}
    for key, desc in parsed.items():
        _parse_plane_desc(str(key), desc)
        assert isinstance(desc, Mapping)
        out[str(key)] = desc
    return out


async def read_json_manifest(param: ocp.type_handlers.ParamInfo, filename: str, *,
                             validate_planes: bool = False) -> Mapping[str, object]:
    """Read a step-level JSON object (`_planes` or `_sharding`), returning `{}` only when the file is absent
    and propagating `CorruptPlanesManifest` (for `_planes`) or I/O/JSON errors when present."""
    parent = param.parent_dir if param.parent_dir is not None else (
        None if param.path is None else param.path.parent)
    if parent is not None and not (epath.Path(parent) / filename).exists():
        return {}
    try:
        store = await ts.open(
            {"driver": "json", "kvstore": _manifest_kvstore(param, filename)},
            open=True, context=param.ts_context)
        raw = await store.read()
    except FileNotFoundError:
        return {}
    except Exception as err:
        if validate_planes:
            raise CorruptPlanesManifest(f"unreadable {filename} manifest: {err}") from err
        raise
    try:
        unwrapped = raw.item() if isinstance(raw, np.ndarray) else raw
        parsed = json.loads(unwrapped) if isinstance(unwrapped, str) else unwrapped
        if not isinstance(parsed, Mapping):
            raise ValueError(f"{filename} manifest must be a JSON object, got {type(parsed).__name__}")
        return _validate_planes_manifest(parsed) if validate_planes else dict(parsed)
    except CorruptPlanesManifest:
        raise
    except Exception as err:
        if validate_planes:
            raise CorruptPlanesManifest(f"corrupt {filename} manifest: {err}") from err
        raise


async def write_planes_manifest(entries: Sequence[tuple[ocp.type_handlers.ParamInfo, dict]]) -> None:
    """Write every plane-encoded array's descriptor into the step's `_planes` manifest atomically."""
    if not entries:
        return
    transaction = ts.Transaction()
    for param, desc in entries:
        await param.await_path_creation()
        spec = {"driver": "json", "json_pointer": "/" + manifest_key(param.name),
                "kvstore": _manifest_kvstore(param, PLANES_MANIFEST)}
        store = await ts.open(spec, open=True, context=param.ts_context)
        await store.with_transaction(transaction).write(np.array(desc, dtype=object))
    await transaction.commit_async()


def _set_plane_compressor(spec: dict, compressed: bool, level: int) -> None:
    """Configure Zstd or raw storage on a Zarr2 or Zarr3 TensorStore write spec."""
    if spec.get("driver") == "zarr3":
        existing = list(spec.get("metadata", {}).get("codecs", []))
        base = [c for c in existing if c.get("name") == "bytes"] or [{"name": "bytes"}]
        spec["metadata"]["codecs"] = [*base, *([{"name": "zstd", "configuration": {"level": level}}]
                                               if compressed else [])]
    else:
        spec["metadata"]["compressor"] = {"id": "zstd", "level": level} if compressed else None


def _limiter_cap(limiter, fallback_bytes: int | None) -> int:
    """In-flight byte ceiling of Orbax's `LimitInFlightBytes` (or `fallback_bytes`, 0 if unbounded)."""
    for attr in ("max_bytes", "_max_bytes"):
        limit = getattr(limiter, attr, None)
        if isinstance(limit, int) and limit > 0:
            return limit
    return int(fallback_bytes) if fallback_bytes is not None and fallback_bytes > 0 else 0


@contextlib.asynccontextmanager
async def _reserved_bytes(limiter, needed: int, fallback_bytes: int | None = None):
    """Reserve `needed` bytes (clamped to the limiter's max ceiling) on Orbax's `ParamInfo.byte_limiter`."""
    if limiter is None:
        yield
        return
    cap = _limiter_cap(limiter, fallback_bytes)
    ceiling = max(1, cap - 1) if cap > 0 else 0
    charge = max(1, min(int(needed), ceiling) if ceiling > 0 else int(needed))
    await limiter.wait_for_bytes(charge)
    try:
        yield
    finally:
        await limiter.release_bytes(charge)


def _slice_chunks(
    global_index: tuple[slice, ...], global_shape: tuple[int, ...], itemsize: int, max_raw_bytes: int,
) -> list[tuple[tuple[slice, ...], tuple[slice, ...], int]]:
    """Split a shard slice into contiguous sub-chunks whose raw size fits within `max_raw_bytes`."""
    region = bounds(global_index, global_shape)
    shape = tuple(stop - start for start, stop in region)
    total_bytes = math.prod(shape) * itemsize
    full_local = tuple(slice(0, dim) for dim in shape)
    if max_raw_bytes <= 0 or total_bytes <= max_raw_bytes or not shape or total_bytes == 0:
        return [(global_index, full_local, total_bytes)]
    split_axis = 0
    for axis, dim in enumerate(shape):
        if dim > 1 and (total_bytes // dim) <= max_raw_bytes:
            split_axis = axis
            break
    else:
        split_axis = max(range(len(shape)), key=lambda ax: shape[ax])
    unit_bytes = max(1, total_bytes // max(1, shape[split_axis]))
    step = max(1, max_raw_bytes // unit_bytes)
    start0, _ = region[split_axis]
    out: list[tuple[tuple[slice, ...], tuple[slice, ...], int]] = []
    for offset in range(0, shape[split_axis], step):
        width = min(step, shape[split_axis] - offset)
        g_idx = tuple(
            slice(start0 + offset, start0 + offset + width) if ax == split_axis else s
            for ax, s in enumerate(global_index))
        l_idx = tuple(
            slice(offset, offset + width) if ax == split_axis else s
            for ax, s in enumerate(full_local))
        out.append((g_idx, l_idx, width * unit_bytes))
    return out


class _LocalByteLimiter:
    """Event-loop-local byte limiter used by background plane-write commits so they never share
    `ParamInfo.byte_limiter`'s `asyncio.Condition` across separate event loops."""

    def __init__(self, max_bytes: int):
        self.max_bytes = max(1, int(max_bytes))
        self._available = self.max_bytes
        self._cond = asyncio.Condition()

    async def wait_for_bytes(self, requested: int) -> None:
        need = min(max(1, int(requested)), self.max_bytes)
        async with self._cond:
            await self._cond.wait_for(lambda: self._available >= need)
            self._available -= need

    async def release_bytes(self, requested: int) -> None:
        need = min(max(1, int(requested)), self.max_bytes)
        async with self._cond:
            self._available = min(self.max_bytes, self._available + need)
            self._cond.notify_all()


@dataclasses.dataclass(frozen=True)
class PlaneWriteEntry:
    """One plane-encoded tensor write scheduled chunk-by-chunk under a bounded byte budget."""

    shards: tuple[tuple[tuple[slice, ...], jax.Array | np.ndarray], ...]
    """Each shard's global index and its values: a device's array, or a host one where a replica split took a
    part of a shard in host memory on the host (`submesh._replica_plane_shards`)."""
    shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    dtype: np.dtype
    param: ocp.type_handlers.ParamInfo
    arg: ocp.SaveArgs
    compress_map: Mapping[str, bool]
    write_meta: bool


async def _commit_transaction(transaction: ts.Transaction) -> None:
    await transaction.commit_async()


async def _open_plane_stores(
    entry: PlaneWriteEntry, codec: PlaneCodec, *, ocdbt: bool, proc: int | None,
    transaction: ts.Transaction | None,
) -> dict[str, ts.TensorStore]:
    pnames = plane_names_for(entry.dtype)

    async def open_plane(pname: str):
        pdt = plane_dtype_for(pname)
        spec = ocp.type_handlers.get_json_tspec_write(
            entry.param.replace(name=plane_storage_name(entry.param.name, pname)), use_ocdbt=ocdbt,
            global_shape=entry.shape, local_shape=entry.shard_shape,
            dtype=pdt, process_index=proc, arg=entry.arg)
        _set_plane_compressor(spec, bool(entry.compress_map[pname]), codec.level)
        # The metadata's writer creates it; every other process writes its chunks under the same spec, reading
        # none, as Orbax's own write does: the writer may not have committed it yet, and an OCDBT process's
        # store holds its own writes alone until the step's stores merge. Stated as `ts.open`'s arguments,
        # which replace every open mode the spec itself states.
        if entry.write_meta:
            return await ts.open(spec, open=True, create=True, context=entry.param.ts_context,
                                 transaction=transaction)
        return await ts.open(spec, open=True, assume_metadata=True, context=entry.param.ts_context,
                             transaction=transaction)

    return dict(zip(pnames, await asyncio.gather(*(open_plane(p) for p in pnames)), strict=True))


async def write_plane_arrays(
    entries: Sequence[PlaneWriteEntry],
    codec: PlaneCodec,
    *,
    concurrent_bytes: int | None = None,
    stock_bytes: int = 0,
) -> Coroutine[None, None, None] | None:
    """Complete donation-safe D2H handoff before `serialize` returns, sharing the item's single byte
    budget with concurrent stock-Orbax writes (`stock_bytes` + plane snapshots + scratch <= cap; rows
    19134, 19136)."""
    if not entries:
        return None
    ocdbt = bool(entries[0].param.is_ocdbt_checkpoint)
    proc = jax.process_index() if ocdbt else None
    limiter = entries[0].param.byte_limiter
    cap = _limiter_cap(limiter, concurrent_bytes)
    total_raw = sum(int(shard.size) * int(entry.dtype.itemsize)
                    for entry in entries for _, shard in entry.shards)
    # Run background splitting/compression only when stock writes + plane snapshots + working scratch fit
    # strictly inside the shared `cap` together; otherwise stream chunks under `ParamInfo.byte_limiter`
    # on the `serialize` loop and release before stock writes run.
    available = max(0, cap - stock_bytes) if cap > 0 else 0
    if cap == 0 or (available > total_raw and total_raw <= max(1, available // 2)):
        hosted_entries: list[tuple[PlaneWriteEntry, list[tuple[tuple[slice, ...], np.ndarray]]]] = []
        for entry in entries:
            await entry.param.await_path_creation()
            copied = [
                (g_idx, await asyncio.to_thread(host_values, shard_arr))
                for g_idx, shard_arr in entry.shards
            ]
            hosted_entries.append((entry, copied))

        async def background_write_and_commit() -> None:
            transaction = ts.Transaction(atomic=True) if ocdbt else None
            scratch_cap = max(1, available - total_raw) if cap > 0 else 0
            bg_limiter = _LocalByteLimiter(scratch_cap) if scratch_cap > 0 else None
            # Host slice already resides in memory; `split_planes` needs 3x additional working bytes.
            max_raw = max(1, (scratch_cap - 1) // 3) if scratch_cap > 1 else 0

            async def write_hosted(entry: PlaneWriteEntry,
                                   slices: list[tuple[tuple[slice, ...], np.ndarray]]) -> None:
                if not entry.write_meta and not slices:
                    return
                stores = await _open_plane_stores(
                    entry, codec, ocdbt=ocdbt, proc=proc, transaction=transaction)
                pnames = plane_names_for(entry.dtype)
                itemsize = int(entry.dtype.itemsize)

                async def write_chunk(raw_arr: np.ndarray, g_idx: tuple[slice, ...],
                                      l_idx: tuple[slice, ...], chunk_bytes: int) -> None:
                    async with _reserved_bytes(bg_limiter, 3 * chunk_bytes, scratch_cap):
                        planes = dict(await asyncio.to_thread(split_planes, raw_arr[l_idx]))
                        await asyncio.gather(*(stores[p][g_idx].write(planes[p]) for p in pnames))
                        planes.clear()

                tasks = [
                    write_chunk(raw_arr, g_idx, l_idx, chunk_bytes)
                    for global_index, raw_arr in slices
                    for g_idx, l_idx, chunk_bytes in _slice_chunks(
                        global_index, entry.shape, itemsize, max_raw)
                ]
                if tasks:
                    await asyncio.gather(*tasks)
                slices.clear()

            await asyncio.gather(*(write_hosted(e, s) for e, s in hosted_entries))
            if transaction is not None:
                await transaction.commit_async()

        return background_write_and_commit()

    # Tight concurrency budget: stream chunks directly on the `serialize` loop under `ParamInfo.byte_limiter`.
    transaction = ts.Transaction(atomic=True) if ocdbt else None

    async def write_one(entry: PlaneWriteEntry) -> None:
        param = entry.param
        await param.await_path_creation()
        if not entry.write_meta and not entry.shards:
            return
        stores = await _open_plane_stores(entry, codec, ocdbt=ocdbt, proc=proc, transaction=transaction)
        pnames = plane_names_for(entry.dtype)
        entry_cap = _limiter_cap(param.byte_limiter, concurrent_bytes)
        max_raw = max(1, (entry_cap - 1) // 4) if entry_cap > 1 else 0
        itemsize = int(entry.dtype.itemsize)

        async def write_chunk(shard_arr: jax.Array | np.ndarray, g_idx: tuple[slice, ...],
                              l_idx: tuple[slice, ...], chunk_bytes: int) -> None:
            async with _reserved_bytes(param.byte_limiter, 4 * chunk_bytes, concurrent_bytes):
                raw_chunk = await asyncio.to_thread(host_values, shard_arr, l_idx)
                planes = dict(await asyncio.to_thread(split_planes, raw_chunk))
                del raw_chunk
                await asyncio.gather(*(stores[pname][g_idx].write(planes[pname]) for pname in pnames))
                planes.clear()

        chunk_tasks = [
            write_chunk(shard_arr, g_idx, l_idx, chunk_bytes)
            for global_index, shard_arr in entry.shards
            for g_idx, l_idx, chunk_bytes in _slice_chunks(global_index, entry.shape, itemsize, max_raw)
        ]
        if chunk_tasks:
            await asyncio.gather(*chunk_tasks)

    await asyncio.gather(*(write_one(entry) for entry in entries))
    return None if transaction is None else _commit_transaction(transaction)


OpenedPlanes = tuple[tuple[int, ...], np.dtype, tuple[str, ...], dict[str, ts.TensorStore]]

OPENED: contextvars.ContextVar[dict[tuple[str, str], OpenedPlanes] | None] = contextvars.ContextVar(
    "dew_opened_planes", default=None)
"""The plane-coded items the reads of one stored generation of a step opened and validated, by item directory
and name (`reading`): one descriptor each, which the step's metadata and its restore's reads take
(`open_validated_plane_stores`), where `Checkpoints._step_metadata` keeps one (row 19692)."""


def reading(opened: dict[tuple[str, str], OpenedPlanes] | None) -> contextlib.AbstractContextManager[None]:
    """Within the block, each plane item opened once into `opened` and read from it after (`OPENED`)."""
    return scoped(OPENED, opened)


async def open_validated_plane_stores(
    param: ocp.type_handlers.ParamInfo, desc: Mapping[str, object],
) -> OpenedPlanes:
    """Open every TensorStore plane for `param` and verify all sibling planes exist, match their expected
    plane dtype, share one authoritative Zarr domain shape, and match `desc['shape']`: once for the reads in
    context (`reading`), which take the one descriptor after."""
    held = OPENED.get()
    key = (str(param.parent_dir), param.name)
    if held is not None and key in held:
        return held[key]
    dtype, manifest_shape, pnames = _parse_plane_desc(param.name, desc)
    ocdbt = bool(param.is_ocdbt_checkpoint)

    async def open_plane(pname: str):
        spec = ocp.type_handlers.get_json_tspec_read(
            param.replace(name=plane_storage_name(param.name, pname, desc)), use_ocdbt=ocdbt)
        try:
            return await ts.open(spec, open=True, context=param.ts_context)
        except Exception as err:
            raise CorruptPlanesManifest(
                f"plane {pname!r} for {param.name!r} could not be opened: {err}") from err

    stores = dict(zip(pnames, await asyncio.gather(*(open_plane(p) for p in pnames)), strict=True))
    domain_shape: tuple[int, ...] | None = None
    for pname, store in stores.items():
        actual_shape = tuple(int(dim) for dim in store.shape)
        actual_dtype = np.dtype(store.dtype.numpy_dtype)
        expected_dtype = plane_dtype_for(pname)
        if actual_dtype != expected_dtype:
            raise CorruptPlanesManifest(
                f"plane {pname!r} for {param.name!r} has dtype {actual_dtype}, expected {expected_dtype}")
        if domain_shape is None:
            domain_shape = actual_shape
        elif actual_shape != domain_shape:
            raise CorruptPlanesManifest(
                f"sibling planes for {param.name!r} disagree on shape: "
                f"{pnames[0]}={domain_shape}, {pname}={actual_shape}")
    assert domain_shape is not None
    if domain_shape != manifest_shape:
        raise CorruptPlanesManifest(
            f"_planes manifest shape {manifest_shape} for {param.name!r} disagrees with stored "
            f"plane domain {domain_shape}")
    if held is not None:
        held[key] = (domain_shape, dtype, pnames, stores)
    return domain_shape, dtype, pnames, stores


def _manifested(root: epath.Path) -> list[epath.Path]:
    """A step directory `root`'s item directories (and `root` itself) that hold a `_planes` manifest."""
    if not root.exists():
        return []
    return [sub for sub in (root, *(entry for entry in root.iterdir() if entry.is_dir()))
            if (sub / PLANES_MANIFEST).exists()]


@dataclasses.dataclass(frozen=True)
class _PlaneRead:
    """A plane-encoded array opened for reading (`_opened_read`): its stored domain, dtype and planes
    (`open_validated_plane_stores`), the dtype a read returns, and the limiter each decode reserves its host
    bytes on (Orbax's `ParamInfo.byte_limiter`) with that limiter's ceiling (`cap`, 0 where unbounded)."""

    shape: tuple[int, ...]
    dtype: np.dtype
    names: tuple[str, ...]
    stores: Mapping[str, ts.TensorStore]
    out_dtype: np.dtype
    limiter: limits.ByteLimiter | None
    cap: int
    concurrent_bytes: int | None

    def need(self, raw: int) -> int:
        """The host bytes a decode of `raw` stored bytes holds at its peak: its planes and their join, and
        the output it casts to where that is another dtype (row 19134)."""
        cast = raw * self.out_dtype.itemsize // self.dtype.itemsize if self.out_dtype != self.dtype else 0
        return 3 * raw + cast

    def whole(self, raw: int) -> bool:
        """Whether one reservation holds a decode of `raw` stored bytes whole."""
        return self.cap == 0 or self.need(raw) <= self.cap

    def reserved(self, raw: int) -> contextlib.AbstractAsyncContextManager[None]:
        """One atomic, non-nested reservation of a decode of `raw` stored bytes (`_reserved_bytes`)."""
        return _reserved_bytes(self.limiter, self.need(raw), self.concurrent_bytes)

    def chunks(self, index: tuple[slice, ...]) -> list[tuple[tuple[slice, ...], tuple[slice, ...], int]]:
        """`index` cut into contiguous pieces each of whose decodes the limiter's ceiling holds."""
        itemsize = self.dtype.itemsize
        per_raw = self.need(itemsize)
        return _slice_chunks(index, self.shape, itemsize, max(1, self.cap * itemsize // per_raw))

    async def decoded(self, index: tuple[slice, ...]) -> np.ndarray:
        """The array's values at `index`: each plane read, joined, and cast to the read's dtype."""
        raw = dict(zip(self.names, await asyncio.gather(*(self.stores[p][index].read() for p in self.names)),
                       strict=True))
        joined = await asyncio.to_thread(join_planes, raw, self.dtype)
        raw.clear()
        return joined if self.out_dtype == self.dtype else joined.astype(self.out_dtype)


async def _opened_read(param: ocp.type_handlers.ParamInfo, desc: Mapping[str, object],
                       target_dtype: np.dtype | None, concurrent_bytes: int | None,
                       opened: OpenedPlanes | None) -> _PlaneRead:
    """`param`'s planes opened and validated (`open_validated_plane_stores`, or `opened` where the caller
    already did), as a read of them in `target_dtype` (the stored dtype where None) takes them."""
    shape, dtype, names, stores = await open_validated_plane_stores(param, desc) if opened is None else opened
    limiter = param.byte_limiter
    return _PlaneRead(shape, dtype, names, stores, dtype if target_dtype is None else np.dtype(target_dtype),
                      limiter, _limiter_cap(limiter, concurrent_bytes), concurrent_bytes)


async def read_plane_slice(
    param: ocp.type_handlers.ParamInfo, desc: Mapping[str, object],
    slices: Sequence[tuple[slice, ...]] | None = None, *,
    target_dtype: np.dtype | None = None,
    concurrent_bytes: int | None = None,
    opened: OpenedPlanes | None = None,
) -> list[np.ndarray]:
    """Read index slices (or the full array when `slices is None`) from a plane-encoded array under Orbax's
    `ParamInfo.byte_limiter`: one atomic non-nested reservation for the whole read where the limiter's
    ceiling holds it, else one per chunk, so concurrent shards never deadlock (row 19134)."""
    read = await _opened_read(param, desc, target_dtype, concurrent_bytes, opened)
    asked = [tuple(slice(0, dim) for dim in read.shape)] if slices is None else list(slices)
    shapes = [tuple(stop - start for start, stop in bounds(index, read.shape)) for index in asked]
    total = sum(math.prod(shape) for shape in shapes) * read.dtype.itemsize
    if read.whole(total):
        async with read.reserved(total):
            return [await read.decoded(index) for index in asked]
    pieces = []
    for index, shape in zip(asked, shapes, strict=True):
        out = np.empty(shape, dtype=read.out_dtype)
        for g_idx, l_idx, raw_bytes in read.chunks(index):
            async with read.reserved(raw_bytes):
                out[l_idx] = await read.decoded(g_idx)
        pieces.append(out)
    return pieces


async def place_plane_slice(
    param: ocp.type_handlers.ParamInfo,
    desc: Mapping[str, object],
    shard_slices: tuple[slice, ...],
    devices: Sequence[Device],
    *,
    memory_kind: str | None,
    target_dtype: np.dtype | None = None,
    concurrent_bytes: int | None = None,
    opened: OpenedPlanes | None = None,
) -> dict[Device, jax.Array]:
    """Read and place one shard slice onto `devices` under a single atomic non-nested `byte_limiter`
    reservation held until H2D transfer completes (`block_until_ready`). Oversized shards stage directly to
    device in bounded host tiles and concatenate on device so host memory never exceeds `cap` (row 19134);
    one placed in host memory (`memory_kind`) is gathered there, its own tiles decoded under `cap`."""
    from jax.sharding import make_single_device_sharding

    read = await _opened_read(param, desc, target_dtype, concurrent_bytes, opened)
    shard_shape = tuple(stop - start for start, stop in bounds(shard_slices, read.shape))
    shardings = {dev: make_single_device_sharding(dev, memory_kind=memory_kind) for dev in devices}

    async def put_ready(piece: np.ndarray) -> dict[Device, jax.Array]:
        placed = {dev: jax.device_put(piece, sh) for dev, sh in shardings.items()}
        await asyncio.to_thread(lambda: jax.block_until_ready(list(placed.values())))
        return placed

    shard_raw = math.prod(shard_shape) * read.dtype.itemsize
    if read.whole(shard_raw):
        async with read.reserved(shard_raw):
            return await put_ready(await read.decoded(shard_slices))

    chunks = read.chunks(shard_slices)
    if memory_kind not in DEVICE_MEMORY:
        # Oversized shard placed in host memory: its tiles gathered on the host, where it lies, and put once
        # (no device program may concatenate tiles in host memory, `on_host_memory`), under one reservation
        # its whole charge clamps to the limiter's ceiling: no other read stages beside its gathered copy, and
        # its tiles decode within it until the copy lands.
        async with read.reserved(shard_raw):
            whole = np.empty(shard_shape, dtype=read.out_dtype)
            for g_idx, l_idx, _ in chunks:
                whole[l_idx] = await read.decoded(g_idx)
            return await put_ready(whole)
    # Oversized shard: stage bounded host tiles directly to device and concatenate on device.
    split_axis = next((ax for ax, s in enumerate(chunks[0][1])
                       if (s.stop or 0) - (s.start or 0) < shard_shape[ax]), 0)
    dev_tiles: dict[Device, list[jax.Array]] = {dev: [] for dev in devices}
    for g_idx, _, raw_bytes in chunks:
        async with read.reserved(raw_bytes):
            placed_tile = await put_ready(await read.decoded(g_idx))
        for dev, device_array in placed_tile.items():
            dev_tiles[dev].append(device_array)
    return {
        dev: tiles[0] if len(tiles) == 1 else jax.device_put(
            jnp.concatenate(tiles, axis=split_axis), shardings[dev])
        for dev, tiles in dev_tiles.items()
    }


def validate_step_planes(root: epath.Path, *, use_zarr3: bool) -> None:
    """Check every `_planes` manifest under the step directory `root` against its item's stored plane domains
    (`open_validated_plane_stores`), raising `CorruptPlanesManifest` where one disagrees: each surviving
    holder's copy of a local step, under one agreement before any restores from its own (row 19321); a read
    of one copy validates its items as its metadata opens them (row 19176). Dew's items are OCDBT stores,
    Zarr 3 where `use_zarr3` (the local tier's)."""
    directories = _manifested(root)
    if directories:
        run_sync(_validated_directories(directories, use_zarr3))


def step_generation(root: epath.Path) -> str:
    """The stored generation of the step directory `root`: a digest of every file its items' metadata reads,
    which is every file beside their array data (an OCDBT store's `d`): Orbax's tree and sharding records,
    each `_planes` manifest, and each OCDBT manifest, which every write of an array commits anew. A read of
    the step's metadata, its planes validated, holds while this does (`Checkpoints._step_metadata`)."""
    digest = hashlib.blake2b(digest_size=16)

    def walk(directory: epath.Path, depth: int) -> None:
        for entry in sorted(directory.iterdir(), key=lambda held: held.name):
            if entry.is_dir():
                if depth and entry.name != "d":
                    walk(entry, depth - 1)
            else:
                digest.update(f"{entry.relative_to(root)}\0".encode())
                digest.update(entry.read_bytes())

    if root.exists():
        walk(root, 2)
    return digest.hexdigest()


async def _validated_directories(directories: Sequence[epath.Path], use_zarr3: bool) -> None:
    """`validate_step_planes` over `directories`, items' directories each holding a `_planes` manifest."""
    context = ts.Context({"cache_pool#ocdbt": {"total_bytes_limit": 0}})

    def info(directory: epath.Path, name: str) -> ocp.type_handlers.ParamInfo:
        return ocp.type_handlers.ParamInfo(name=name, parent_dir=directory, ts_context=context,
                                           is_ocdbt_checkpoint=True, use_zarr3=use_zarr3)

    manifests = await asyncio.gather(*(
        read_json_manifest(info(directory, ""), PLANES_MANIFEST, validate_planes=True)
        for directory in directories))
    checks = []
    for directory, manifest in zip(directories, manifests, strict=True):
        for key, desc in manifest.items():
            assert isinstance(desc, Mapping)
            checks.append(open_validated_plane_stores(info(directory, manifest_name(key)), desc))
    await asyncio.gather(*checks)
