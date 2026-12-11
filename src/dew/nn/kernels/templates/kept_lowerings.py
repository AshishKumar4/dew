"""Dew's Mosaic GPU lowerings kept for every process (`MosaicLowerings`, the provider JAX's lowering asks,
`dew._cache.keep_lowerings`): each by its full key (`lowering_key`), its kernel's identity as its launch named
it (`report.kernel_identity`), what the lowering is given and reads, and the installed JAX (`_builds`)."""

import dataclasses
import hashlib
import json
import logging
import os

import jax
from jax.core import ShapedArray

from dew import _builds, _files
from dew._records import JSON

_log = logging.getLogger(__name__)


_LOWERING_EVENTS = "/dew/mosaic_gpu/lowerings/"
"""The prefix of the events `MosaicLowerings` records in JAX's monitoring: `hit`, `miss` and `unkeyed`."""


def install(directory: str) -> None:
    """Give JAX the provider for this process's current cache directory."""
    from jax._src.pallas.mosaic_gpu import lowering_provider

    lowering_provider.set_provider(MosaicLowerings(directory))


class MosaicLowerings:
    """The Mosaic GPU lowerings of Dew's kernels kept in `directory` for every process, as JAX's lowering
    provider asks for and hands them (`jax._src.pallas.mosaic_gpu.lowering_provider`), each by its full key
    (`lowering_key`). A kernel no launch named alone is lowered as it is with none kept. An entry holds its
    artifact's digest, which a read checks: one of other bytes (torn, of another version) reads as none,
    and the lowering then made is published over whatever holds its name by then (`_files.write_atomically`),
    never removed, so a reader repairing it never removes another's repair."""

    def __init__(self, directory: str) -> None:
        self.directory = directory

    def lookup(self, request) -> bytes | None:
        if (key := lowering_key(request)) is None:
            jax.monitoring.record_event(_LOWERING_EVENTS + "unkeyed")
            return None
        try:
            with open(self._path(key), "rb") as entry:
                held = entry.read()
        except OSError:
            held = b""
        digest, artifact = held[:32], held[32:]
        if len(digest) == 32 and hashlib.sha256(artifact).digest() == digest:
            jax.monitoring.record_event(_LOWERING_EVENTS + "hit")
            return artifact
        jax.monitoring.record_event(_LOWERING_EVENTS + "miss")
        return None

    def store(self, request, artifact: bytes) -> None:
        if (key := lowering_key(request)) is None:
            return
        path = self._path(key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Its digest checked as it is read: published with no flush to the disk (`_files.replacing`).
            _files.write_atomically(path, hashlib.sha256(artifact).digest() + artifact, durable=False)
        except OSError as unwritten:
            _log.debug("the lowering of %s is kept by no process: %s", request.name, unwritten)

    def _path(self, key: str) -> str:
        return os.path.join(self.directory, key[:2], key)


def lowering_key(request) -> str | None:
    """The full key of the Mosaic GPU lowering `request` asks for (`MosaicLowerings`): its kernel's identity
    (`report.kernel_identity`: the launch that named it, all its body is traced from and Dew's code it
    runs), what the lowering is given (each field of the request but its body, which the identity holds: its
    operands' and results' types, its compiler parameters and meshes, the serialization mode JAX
    0.12.2.post18 states) and reads of the process (`request.inputs`: the GPU it targets, its shared memory,
    topology and NVSHMEM), and the installed JAX, jaxlib and CUDA plugins (`dew._builds.installation`). None
    where no process may serve it: a kernel no launch named alone, an installation of no identity, a value
    given of no exact form (`_typed`)."""
    from dew.nn.kernels.templates import report

    identity, installed = report.kernel_identity(request.name), _builds.installation()
    if identity is None or installed is None:
        return None
    try:
        given, read = ({field.name: _typed(getattr(stated, field.name))
                        for field in dataclasses.fields(stated) if field.name not in ("jaxpr", "inputs")}
                       for stated in (request, request.inputs))
    except TypeError as unstated:
        _log.debug("the lowering of %s is kept by no process: %s", request.name, unstated)
        return None
    keyed = ["mosaic gpu lowering", installed, identity, given, read]
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def _typed(value) -> JSON:
    """`value`, given to or read by a Mosaic GPU lowering, as JSON states it exactly (`tuning.encoded`): an
    abstract value by its shape, dtype, weak type, sharding, manual axes (those it varies, is unreduced and
    reduced over, each sorted, and the kind of its unreduced) and memory space, a mesh by its axes, their
    types and its devices. Raises TypeError for a value of no exact form."""
    from dew.nn.kernels import tuning

    if isinstance(value, tuple | list):
        return [_typed(part) for part in value]
    if isinstance(value, ShapedArray):
        manual = value.manual_axis_type
        axes: list[JSON] = [[str(axis) for axis in sorted(map(str, each))]
                            for each in (manual.varying, manual.unreduced, manual.reduced)]
        axes.append(repr(manual.unreduced_kind))
        aval: list[JSON] = [[int(size) for size in value.shape], str(value.dtype), bool(value.weak_type),
                            repr(value.sharding), axes, repr(value.memory_space)]
        return {"aval": aval}
    if isinstance(value, jax.sharding.Mesh | jax.sharding.AbstractMesh):
        shape: list[JSON] = [[str(name), int(size)] for name, size in value.shape.items()]
        types: list[JSON] = [str(each) for each in value.axis_types]
        if isinstance(value, jax.sharding.Mesh):
            return {"mesh": [shape, types, value.device_ids.tolist()]}
        device = value.abstract_device
        held: JSON = None if device is None else [device.platform, device.device_kind, device.num_cores,
                                                  device.compute_capability]
        return {"abstract mesh": [shape, types, held]}
    return tuning.encoded(value)
