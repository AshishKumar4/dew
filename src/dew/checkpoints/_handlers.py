"""How every save of Dew's checkpoints writes through Orbax: its type handlers (`_types`, Dew's own jax.Array
handler, `dew.checkpoints.submesh`), the codec each array is stored in (`CODEC`), the PyTree handler that
takes both (`_handler`) and the local tier's ordered directory creation (`ORDERED_DIRECTORIES`)."""

from __future__ import annotations

import asyncio

import jax
import numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint._src.handlers.pytree_checkpoint_handler import DEFAULT_CONCURRENT_GB
from orbax.checkpoint._src.serialization.types import CompressionSpec, ZstdCompression
from orbax.checkpoint.checkpoint_manager import AsyncOptions

from dew.checkpoints._planes import _DEFAULT_FALLBACK, PlaneCodec, validate_item_planes_async
from dew.checkpoints.submesh import PlaneNumpyArrays, SubmeshArrays

BLOSC_CODEC: CompressionSpec = _DEFAULT_FALLBACK
"""Stock-Orbax Blosc Zstd-1 BITSHUFFLE codec readable directly by plain Orbax without Dew."""


def codec_for(name: str) -> CompressionSpec | PlaneCodec:
    """Resolve a configured checkpoint codec name (`'plane'`/`'planes'`, `'blosc'`, or `'zstd'`) to its
    `Checkpoints.codec` (row 19138)."""
    if name in ("plane", "planes"):
        return CODEC
    if name == "blosc":
        return BLOSC_CODEC
    if name == "zstd":
        return ZstdCompression()
    raise ValueError(f"checkpoint_codec must be 'plane', 'blosc', or 'zstd', got {name!r}")

REPLICA_SLICE_BYTES = 1 << 20
"""The least a replica writes of an array whose copies the save's devices hold (Orbax's
`min_slice_bytes_for_replica_parallel`); a smaller one is written whole by one replica. Orbax's standard
handler cuts every replicated array across its replicas however small, a slice program each, which made a
run's saves several times slower than slices of at least 1 MiB (row 3512)."""


def _types(plane_codec: PlaneCodec | None = None,
           *, concurrent_bytes: int | None = None) -> ocp.type_handlers.TypeHandlerRegistry:
    """Orbax's standard type handlers (`supported_types`), its jax.Array handler cutting no replica's
    slice below `REPLICA_SLICE_BYTES`. Built through Orbax's public API, that handler keeps no array
    metadata store, by which alone Orbax types a key it reads, so a step records each key's
    implementation itself (`key_record`), which a restore types the key's data by (`_keyed`)."""
    arrays = SubmeshArrays(min_slice_bytes_for_replica_parallel=REPLICA_SLICE_BYTES,
                           plane_codec=plane_codec, concurrent_bytes=concurrent_bytes)
    host_arrays = PlaneNumpyArrays(concurrent_bytes=concurrent_bytes)
    return ocp.type_handlers.create_type_handler_registry(*(
        (kind, arrays if kind is jax.Array else host_arrays if kind is np.ndarray
         else ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))


def _local_types(codec: CompressionSpec | PlaneCodec) -> ocp.type_handlers.TypeHandlerRegistry:
    """Type handler registry for process-local checkpoint managers."""
    pcodec = codec if isinstance(codec, PlaneCodec) else None
    budget = DEFAULT_CONCURRENT_GB * 10**9
    return ocp.type_handlers.create_type_handler_registry(
        (jax.Array, SubmeshArrays(primary_host=None, replica_id=None,
                                  use_replica_parallel=False, plane_codec=pcodec,
                                  concurrent_bytes=budget)),
        (np.ndarray, PlaneNumpyArrays(concurrent_bytes=budget)))


CODEC: CompressionSpec | PlaneCodec = PlaneCodec()
"""Default lossless codec for Dew checkpoints (`Checkpoints.codec`, row 17534): ZipNN-style `rotl1`
exponent-plane Zstd-1 with adaptive mantissa bypass for `>= 64 KiB` `bf16`/`fp16`/`fp32` arrays, falling
back to Blosc Zstd-1 BITSHUFFLE for smaller and non-float arrays. Legacy Zstd and Blosc checkpoints read
transparently as written."""


class _PlanePyTreeHandler(ocp.PyTreeCheckpointHandler):
    """Orbax `PyTreeCheckpointHandler` that validates any `_planes` manifest against authoritative
    TensorStore plane domains inside `metadata()` using the handler's own Zarr/OCDBT format even when
    Orbax's cached `_METADATA` JSON exists on disk (row 19176)."""

    def __init__(self, *, plane_use_ocdbt: bool = True, plane_use_zarr3: bool = False, **kwargs):
        super().__init__(**kwargs)
        self._plane_use_ocdbt = plane_use_ocdbt
        self._plane_use_zarr3 = plane_use_zarr3

    def metadata(self, directory):
        meta = super().metadata(directory)
        asyncio.run(validate_item_planes_async(
            directory, use_ocdbt=self._plane_use_ocdbt, use_zarr3=self._plane_use_zarr3))
        return meta


def _handler(codec: CompressionSpec | PlaneCodec = CODEC, **options) -> ocp.PyTreeCheckpointHandler:
    """Orbax's pytree handler as every save of Dew's takes it: its arrays stored in `codec`, moving its
    arrays to pinned host memory with an explicit copy before it reads them."""
    plane_codec = codec if isinstance(codec, PlaneCodec) else None
    orbax_codec = codec.fallback if isinstance(codec, PlaneCodec) else codec
    # The bytes in flight Orbax's own handler gives the implementation it builds, which one handed to it is
    # given too: the implementation alone leaves them unbounded.
    budget = DEFAULT_CONCURRENT_GB * 10**9
    use_ocdbt = bool(options.get("use_ocdbt", True))
    use_zarr3 = bool(options.get("use_zarr3", False))
    options = {"enable_pinned_host_transfer": True,
               "type_handler_registry": _types(plane_codec=plane_codec, concurrent_bytes=budget), **options}
    return _PlanePyTreeHandler(
        plane_use_ocdbt=use_ocdbt, plane_use_zarr3=use_zarr3,
        **options,
        handler_impl=ocp.BasePyTreeCheckpointHandler(
            compression_spec=orbax_codec, save_concurrent_bytes=budget, restore_concurrent_bytes=budget,
            **options))


ORDERED_DIRECTORIES = AsyncOptions(create_directories_asynchronously=False)
"""A local save creates its step's tmp directory, then its items', before it returns.

orbax 0.12.4 creates them by default in background threads that wait on
signals keyed by the save's operation id alone (google/orbax#3621), so in a
pool another process's "directories created" can release this process's
item writer early. Its `parents=True` mkdir then creates the step's
directory, and the step's own `exist_ok=False` mkdir raises FileExistsError
(a CI shard's pool hung on it). Two-process local runs on two cores raised
it in 13 of 53 with the threads unordered and in 0 of 70 with them in
order. In order, a save call on local disk took 14.0 ms against 6.9.

Only the local manager, whose processes each write a directory of their
own, takes it. The persistent manager's primary creates one shared
directory, and its signal is meant to release every process's writer, so
a key shared across processes is the design there; its saves keep
creating directories in the background, which matters on GCS, where a
synchronous mkdir chain costs far more than on local disk."""
