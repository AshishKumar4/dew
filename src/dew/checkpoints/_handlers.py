"""How every save of Dew's checkpoints writes through Orbax: its type handlers (`_types`, Dew's own jax.Array
handler, `dew.checkpoints.submesh`), the codec each array is stored in (`CODEC`), the PyTree handler that
takes both (`_handler`) and the local tier's ordered directory creation (`ORDERED_DIRECTORIES`)."""

from __future__ import annotations

import jax
import orbax.checkpoint as ocp
from orbax.checkpoint._src.handlers.pytree_checkpoint_handler import DEFAULT_CONCURRENT_GB
from orbax.checkpoint._src.serialization.types import BloscCompression, BloscShuffle, CompressionSpec
from orbax.checkpoint.checkpoint_manager import AsyncOptions

from dew.checkpoints.submesh import SubmeshArrays


REPLICA_SLICE_BYTES = 1 << 20
"""The least a replica writes of an array whose copies the save's devices hold (Orbax's
`min_slice_bytes_for_replica_parallel`); a smaller one is written whole by one replica. Orbax's standard
handler cuts every replicated array across its replicas however small, a slice program each, which made a
run's saves several times slower than slices of at least 1 MiB (row 3512)."""


def _types() -> ocp.type_handlers.TypeHandlerRegistry:
    """Orbax's standard type handlers (`supported_types`), its jax.Array handler cutting no replica's
    slice below `REPLICA_SLICE_BYTES`. Built through Orbax's public API, that handler keeps no array
    metadata store, by which alone Orbax types a key it reads, so a step records each key's
    implementation itself (`key_record`), which a restore types the key's data by (`_keyed`)."""
    arrays = SubmeshArrays(min_slice_bytes_for_replica_parallel=REPLICA_SLICE_BYTES)
    return ocp.type_handlers.create_type_handler_registry(*(
        (kind, arrays if kind is jax.Array else ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))


CODEC: CompressionSpec = BloscCompression(cname="zstd", clevel=5, shuffle=BloscShuffle.SHUFFLE)
"""The codec each array a save writes is stored in (`Checkpoints.codec`): zstd at level 5 over its values'
bytes shuffled into planes, each byte of a value beside the same byte of the others (blosc's byte shuffle,
a standard zarr codec, which TensorStore and Orbax read alone). A float's exponent byte holds few values, so
its plane takes few bytes: measured over trained GPT-2 small masters and AdamW and Muon moments in FP32,
12.1-18.1% of their bytes saved where zstd over the values saves 6.8-9.3%, and over SmolLM2-135M's trained
BF16 weights and BF16 moments 28.4-38.2% where zstd saves 19.9-26.2%; cross-array or dictionary-coded zstd
saved no more than 0.4 points over zstd per array. A checkpoint written under another codec reads as it was
written: each array's zarr metadata names its own. Orbax 0.12.13 states its compression specs in
`orbax.checkpoint._src.serialization.types` alone, which its handlers take (`_handler`), and its default
bytes in flight in its PyTree handler's module alone."""


def _handler(codec: CompressionSpec = CODEC, **options) -> ocp.PyTreeCheckpointHandler:
    """Orbax's pytree handler as every save of Dew's takes it: its arrays stored in `codec`, which
    Orbax's own handler takes through the implementation it is handed (`handler_impl`, whose spec each
    array's `ParamInfo` carries into its write, `SubmeshArrays`' own included), moving its arrays to pinned
    host memory with an explicit copy before it reads them, on every backend whose devices have that memory
    (a CPU's do, as a GPU's), which Orbax leaves to GPUs by default. Its implicit read instead would be
    refused under a steady state's transfer guard (tests/steady_state.py), which Dew's JAX build holds
    a CPU array's reads to as a GPU's. Its types are Dew's (`_types`) where `options` name none."""
    options = {"enable_pinned_host_transfer": True, "type_handler_registry": _types(), **options}
    # The bytes in flight Orbax's own handler gives the implementation it builds, which one handed to it is
    # given too: the implementation alone leaves them unbounded.
    budget = DEFAULT_CONCURRENT_GB * 10**9
    return ocp.PyTreeCheckpointHandler(**options, handler_impl=ocp.BasePyTreeCheckpointHandler(
        compression_spec=codec, save_concurrent_bytes=budget, restore_concurrent_bytes=budget, **options))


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
