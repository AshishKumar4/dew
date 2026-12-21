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
import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tensorstore as ts
import zstandard as zstd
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


def dtype_from_name(name: str) -> np.dtype:
    """Parse a serialized NumPy/JAX float dtype name, including `bfloat16`."""
    return np.dtype(jnp.bfloat16) if name == "bfloat16" else np.dtype(name)


def manifest_key(name: str) -> str:
    """URL-safe base64 key under which `name` is stored in `_planes` and `_sharding`."""
    return base64.urlsafe_b64encode(name.encode()).decode()


def _manifest_kvstore(param: ocp.type_handlers.ParamInfo, filename: str) -> dict:
    return ocp.type_handlers.get_json_tspec_read(
        param.replace(name=filename), use_ocdbt=False)["kvstore"]


async def read_json_manifest(param: ocp.type_handlers.ParamInfo, filename: str) -> Mapping[str, object]:
    """Read a step-level JSON object (`_planes` or `_sharding`), returning `{}` when absent."""
    try:
        store = await ts.open(
            {"driver": "json", "kvstore": _manifest_kvstore(param, filename)},
            open=True, context=param.ts_context)
        raw = await store.read()
        unwrapped = raw.item() if isinstance(raw, np.ndarray) else raw
        parsed = json.loads(unwrapped) if isinstance(unwrapped, str) else unwrapped
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    except (ValueError, FileNotFoundError, OSError):
        return {}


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


def _split_slices(slices: Sequence[tuple[tuple[slice, ...], np.ndarray]]
                  ) -> list[tuple[tuple[slice, ...], dict[str, np.ndarray]]]:
    return [(index, dict(split_planes(piece))) for index, piece in slices]


class _HostedArray(Protocol):
    @property
    def dtype(self) -> np.dtype: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def shard_shape(self) -> tuple[int, ...]: ...
    @property
    def slices(self) -> Sequence[tuple[tuple[slice, ...], np.ndarray]]: ...


async def write_plane_arrays(
    entries: Sequence[
        tuple[_HostedArray, ocp.type_handlers.ParamInfo, ocp.SaveArgs, Mapping[str, bool], bool]
    ],
    codec: PlaneCodec,
) -> None:
    """Write every plane-encoded array's Zarr planes atomically using background threads for `rotl1`."""
    if not entries:
        return
    ocdbt = bool(entries[0][1].is_ocdbt_checkpoint)
    transaction = ts.Transaction(atomic=True) if ocdbt else None
    proc = jax.process_index() if ocdbt else None

    async def write_one(array, param: ocp.type_handlers.ParamInfo, arg: ocp.SaveArgs,
                        compress_map: Mapping[str, bool], write_meta: bool) -> None:
        await param.await_path_creation()
        if not write_meta and not array.slices:
            return
        pnames = plane_names_for(array.dtype)
        split_slices = await asyncio.to_thread(_split_slices, array.slices) if array.slices else []

        async def write_plane(pname: str) -> None:
            pdt = plane_dtype_for(pname)
            spec = ocp.type_handlers.get_json_tspec_write(
                param.replace(name=f"{param.name}/{pname}"), use_ocdbt=ocdbt,
                global_shape=array.shape, local_shape=array.shard_shape,
                dtype=pdt, process_index=proc, arg=arg)
            _set_plane_compressor(spec, bool(compress_map[pname]), codec.level)
            if write_meta:
                store = await ts.open(spec, create=True, open=True, context=param.ts_context,
                                      transaction=transaction)
            else:
                spec["assume_metadata"] = True
                store = await ts.open(spec, open=True, context=param.ts_context, transaction=transaction)
            if split_slices:
                await asyncio.gather(*(
                    store[index].write(planes[pname], can_reference_source_data_indefinitely=True)
                    for index, planes in split_slices))

        await asyncio.gather(*(write_plane(pname) for pname in pnames))

    await asyncio.gather(*(write_one(*entry) for entry in entries))
    if transaction is not None:
        await transaction.commit_async()


async def read_plane_slice(param: ocp.type_handlers.ParamInfo, desc: Mapping[str, object],
                           slices: Sequence[tuple[slice, ...]] | None = None) -> list[np.ndarray]:
    """Read index slices (or the full array when `slices is None`) from a plane-encoded array."""
    ocdbt = bool(param.is_ocdbt_checkpoint)
    planes_field = desc["planes"]
    assert isinstance(planes_field, Sequence) and not isinstance(planes_field, str)
    pnames = tuple(str(p) for p in planes_field)
    dtype = dtype_from_name(str(desc["dtype"]))

    async def open_plane(pname: str):
        spec = ocp.type_handlers.get_json_tspec_read(
            param.replace(name=f"{param.name}/{pname}"), use_ocdbt=ocdbt)
        return await ts.open(spec, open=True, context=param.ts_context)

    stores = dict(zip(pnames, await asyncio.gather(*(open_plane(p) for p in pnames)), strict=True))
    if slices is None:
        raw = dict(zip(pnames, await asyncio.gather(*(stores[p].read() for p in pnames)), strict=True))
        return [await asyncio.to_thread(join_planes, raw, dtype)]

    async def read_one(index: tuple[slice, ...]) -> np.ndarray:
        raw = dict(zip(pnames, await asyncio.gather(*(stores[p][index].read() for p in pnames)),
                       strict=True))
        return await asyncio.to_thread(join_planes, raw, dtype)

    return list(await asyncio.gather(*(read_one(index) for index in slices)))
