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
import dataclasses
import json
import math
from collections.abc import Coroutine, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tensorstore as ts
import zstandard as zstd
from etils import epath
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, CompressionSpec

PLANES_MANIFEST = "_planes"
"""Step-level JSON manifest beside `_sharding` mapping URL-safe base64 array names to plane descriptors."""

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


def decide_compress(array, codec: PlaneCodec) -> dict[str, bool]:
    """Choose Zstd vs raw per plane from a bounded prefix sample of `array`'s first hosted slice."""
    pnames = plane_names_for(array.dtype)
    if not array.slices:
        return dict.fromkeys(pnames, True)
    first = np.ascontiguousarray(array.slices[0][1]).ravel()
    elem_cap = max(1, codec.sample_bytes // max(1, np.dtype(array.dtype).itemsize))
    prefix = first[:min(elem_cap, first.size)]
    return {name: sample_compressible(plane, codec) for name, plane in split_planes(prefix)}


def decide_compress_device(value: jax.Array, codec: PlaneCodec, *,
                           replica_id: int | None = None) -> dict[str, bool]:
    """Choose Zstd vs raw per plane by transferring only a bounded `sample_bytes` prefix from one shard."""
    pnames = plane_names_for(value.dtype)
    shard = next((s for s in value.addressable_shards
                  if replica_id is None or s.replica_id == replica_id), None)
    if shard is None or shard.data.size == 0:
        return dict.fromkeys(pnames, True)
    elem_cap = max(1, codec.sample_bytes // max(1, np.dtype(value.dtype).itemsize))
    flat = shard.data.reshape(-1)
    prefix = np.asarray(jax.device_get(flat[:min(elem_cap, int(flat.size))]))
    return {name: sample_compressible(plane, codec) for name, plane in split_planes(prefix)}


def dtype_from_name(name: str) -> np.dtype:
    """Parse a serialized NumPy/JAX float dtype name, including `bfloat16`."""
    return np.dtype(jnp.bfloat16) if name == "bfloat16" else np.dtype(name)


def manifest_key(name: str) -> str:
    """URL-safe base64 key under which `name` is stored in `_planes` and `_sharding`."""
    return base64.urlsafe_b64encode(name.encode()).decode()


def _manifest_kvstore(param: ocp.type_handlers.ParamInfo, filename: str) -> dict:
    return ocp.type_handlers.get_json_tspec_read(
        param.replace(name=filename), use_ocdbt=False)["kvstore"]


class CorruptPlanesManifest(ValueError):
    """Raised when a checkpoint's `_planes` manifest exists on disk but cannot be parsed or validated."""


def _validate_planes_manifest(parsed: Mapping[str, object]) -> Mapping[str, object]:
    """Validate `_planes` manifest version and per-entry schema so corruption never falls back silently."""
    out: dict[str, object] = {}
    for key, desc in parsed.items():
        if not isinstance(desc, Mapping) or desc.get("format") != "zipnn_v1":
            raise CorruptPlanesManifest(
                f"invalid _planes manifest entry for {key!r}: unsupported or corrupt format")
        for req in ("dtype", "shape", "planes", "compressed"):
            if req not in desc:
                raise CorruptPlanesManifest(
                    f"invalid _planes manifest entry for {key!r}: missing {req!r}")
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
    """Maximum in-flight byte ceiling of Orbax's `LimitInFlightBytes` (or `fallback_bytes`, 0 if unbounded)."""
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


def _slice_bounds(index: tuple[slice, ...], global_shape: tuple[int, ...]
                  ) -> tuple[tuple[int, int], ...]:
    return tuple((s.indices(dim)[0], s.indices(dim)[1])
                 for s, dim in zip(index, global_shape, strict=True))


def _slice_chunks(
    global_index: tuple[slice, ...], global_shape: tuple[int, ...], itemsize: int, max_raw_bytes: int,
) -> list[tuple[tuple[slice, ...], tuple[slice, ...], int]]:
    """Split a shard slice into contiguous sub-chunks whose raw size fits within `max_raw_bytes`."""
    bounds = _slice_bounds(global_index, global_shape)
    shape = tuple(stop - start for start, stop in bounds)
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
    start0, stop0 = bounds[split_axis]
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


@dataclasses.dataclass(frozen=True)
class PlaneWriteEntry:
    """One plane-encoded tensor write scheduled chunk-by-chunk under Orbax's single-loop `byte_limiter`."""

    shards: tuple[tuple[tuple[slice, ...], jax.Array], ...]
    shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    dtype: np.dtype
    param: ocp.type_handlers.ParamInfo
    arg: ocp.SaveArgs
    compress_map: Mapping[str, bool]
    write_meta: bool


async def _commit_transaction(transaction: ts.Transaction) -> None:
    await transaction.commit_async()


async def write_plane_arrays(
    entries: Sequence[PlaneWriteEntry],
    codec: PlaneCodec,
    *,
    concurrent_bytes: int | None = None,
) -> Coroutine[None, None, None] | None:
    """Transfer, rotate/split, and stage every plane-encoded shard chunk-by-chunk on the `serialize` loop
    under Orbax's `ParamInfo.byte_limiter` (bounding raw + rotation scratch + plane buffers to `3x` chunk
    size and completing all D2H copies before `async_save` returns so subsequent donated steps never race
    live buffers). Returns an async transaction commit coroutine when OCDBT is active."""
    if not entries:
        return None
    ocdbt = bool(entries[0].param.is_ocdbt_checkpoint)
    transaction = ts.Transaction(atomic=True) if ocdbt else None
    proc = jax.process_index() if ocdbt else None

    async def write_one(entry: PlaneWriteEntry) -> None:
        param = entry.param
        await param.await_path_creation()
        if not entry.write_meta and not entry.shards:
            return
        pnames = plane_names_for(entry.dtype)

        async def open_plane(pname: str):
            pdt = plane_dtype_for(pname)
            spec = ocp.type_handlers.get_json_tspec_write(
                param.replace(name=f"{param.name}/{pname}"), use_ocdbt=ocdbt,
                global_shape=entry.shape, local_shape=entry.shard_shape,
                dtype=pdt, process_index=proc, arg=entry.arg)
            _set_plane_compressor(spec, bool(entry.compress_map[pname]), codec.level)
            if entry.write_meta:
                return await ts.open(spec, create=True, open=True, context=param.ts_context,
                                     transaction=transaction)
            spec["assume_metadata"] = True
            return await ts.open(spec, open=True, context=param.ts_context, transaction=transaction)

        stores = dict(zip(pnames, await asyncio.gather(*(open_plane(p) for p in pnames)), strict=True))
        limiter = param.byte_limiter
        cap = _limiter_cap(limiter, concurrent_bytes)
        max_raw = max(1, (cap - 1) // 3) if cap > 1 else 0
        itemsize = int(entry.dtype.itemsize)

        async def write_chunk(shard_arr: jax.Array, g_idx: tuple[slice, ...], l_idx: tuple[slice, ...],
                              chunk_bytes: int) -> None:
            # Reserve 3x chunk bytes: raw host chunk + `rotl1` rotation scratch + output byte planes.
            async with _reserved_bytes(limiter, 3 * chunk_bytes, concurrent_bytes):
                raw_chunk = await asyncio.to_thread(
                    lambda arr=shard_arr, sl=l_idx: np.asarray(jax.device_get(arr[sl])))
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


async def read_plane_slice(
    param: ocp.type_handlers.ParamInfo, desc: Mapping[str, object],
    slices: Sequence[tuple[slice, ...]] | None = None, *,
    target_dtype: np.dtype | None = None,
    concurrent_bytes: int | None = None,
) -> list[np.ndarray]:
    """Read index slices (or the full array when `slices is None`) from a plane-encoded array under
    Orbax's restore `ParamInfo.byte_limiter`, bounding planes + joined buffer + optional cast."""
    ocdbt = bool(param.is_ocdbt_checkpoint)
    planes_field = desc["planes"]
    assert isinstance(planes_field, Sequence) and not isinstance(planes_field, str)
    pnames = tuple(str(p) for p in planes_field)
    dtype = dtype_from_name(str(desc["dtype"]))
    out_dtype = dtype if target_dtype is None else np.dtype(target_dtype)
    casting = out_dtype != dtype
    shape_field = desc["shape"]
    assert isinstance(shape_field, Sequence) and not isinstance(shape_field, str)
    global_shape = tuple(int(dim) for dim in shape_field)

    async def open_plane(pname: str):
        spec = ocp.type_handlers.get_json_tspec_read(
            param.replace(name=f"{param.name}/{pname}"), use_ocdbt=ocdbt)
        return await ts.open(spec, open=True, context=param.ts_context)

    stores = dict(zip(pnames, await asyncio.gather(*(open_plane(p) for p in pnames)), strict=True))
    limiter = param.byte_limiter
    cap = _limiter_cap(limiter, concurrent_bytes)
    multiplier = 3 if casting else 2
    max_raw = max(1, (cap - 1) // multiplier) if cap > 1 else 0
    itemsize = int(dtype.itemsize)
    req_slices = [tuple(slice(0, dim) for dim in global_shape)] if slices is None else list(slices)

    async def read_one(index: tuple[slice, ...]) -> np.ndarray:
        bounds = _slice_bounds(index, global_shape)
        slice_shape = tuple(stop - start for start, stop in bounds)
        chunks = _slice_chunks(index, global_shape, itemsize, max_raw)
        if len(chunks) == 1:
            g_idx, _, raw_bytes = chunks[0]
            need = 2 * raw_bytes + (math.prod(slice_shape) * int(out_dtype.itemsize) if casting else 0)
            async with _reserved_bytes(limiter, need, concurrent_bytes):
                raw = dict(zip(pnames, await asyncio.gather(*(stores[p][g_idx].read() for p in pnames)),
                               strict=True))
                joined = await asyncio.to_thread(join_planes, raw, dtype)
                raw.clear()
                return joined.astype(out_dtype) if casting else joined
        out = np.empty(slice_shape, dtype=out_dtype)
        for g_idx, l_idx, raw_bytes in chunks:
            need = 2 * raw_bytes + (raw_bytes * int(out_dtype.itemsize) // max(1, itemsize)
                                    if casting else 0)
            async with _reserved_bytes(limiter, need, concurrent_bytes):
                raw = dict(zip(pnames, await asyncio.gather(*(stores[p][g_idx].read() for p in pnames)),
                               strict=True))
                joined = await asyncio.to_thread(join_planes, raw, dtype)
                raw.clear()
                out[l_idx] = joined.astype(out_dtype) if casting else joined
        return out

    return list(await asyncio.gather(*(read_one(index) for index in req_slices)))
