"""Dew's Mosaic GPU lowerings kept for every process (`MosaicLowerings`, the provider JAX's lowering asks,
`dew._cache.keep_lowerings`): each by its full key (`lowering_key`), its kernel's identity as its launch named
it (`report.kernel_identity`), what the lowering is given and reads, and the installed JAX (`_builds`)."""

import dataclasses
import hashlib
import inspect
import json
import logging
import os
import weakref
from collections.abc import Callable, Hashable

import jax
from jax.core import ShapedArray

from dew import _builds, _files
from dew._records import JSON

_log = logging.getLogger(__name__)


_LOWERING_EVENTS = "/dew/mosaic_gpu/lowerings/"
"""The prefix of the events `MosaicLowerings` records in JAX's monitoring: `hit`, `miss` and `unkeyed`."""


def install(directory: str, *, identity: Callable[[str], str | None]) -> None:
    """Give JAX the provider for this process's current cache directory."""
    from jax._src.pallas.mosaic_gpu import lowering_provider

    lowering_provider.set_provider(MosaicLowerings(directory, identity))


def _operand(value) -> Hashable:
    """The Pallas-specific parts of a kernel's structural key. Effects refer to operand indices,
    never to the process's effect objects. Unknown parameters keep a kernel local."""
    from jax._src.named_sharding import UNSPECIFIED
    from jax._src.pallas import core as pallas
    from jax._src.pallas.mosaic_gpu import core as gpu
    from jax._src.state import types as state

    from dew.algebra import terms
    from dew.nn import derivative_kinds as marks

    def structural(fields):
        return terms.opaque(terms.parameter_key(fields), resolve=_operand)

    if value is UNSPECIFIED:
        return ()
    if type(value) in (marks.TileVisit, marks.Streamed, marks.Rare, marks.Issued,
                       gpu.MemoryEffect, gpu.PdlEffect, gpu._WGMMAPipelineEffect):
        return ()
    if type(value) in (state.ReadEffect, state.WriteEffect, state.AccumEffect):
        # The owning equation records the operand positions below in canonical order.
        return ()
    if type(value) is pallas.AbstractRefUnion:
        return structural((value.refs, value.kind))
    if type(value) in (state.AbstractRef, gpu.WGMMAAbstractAccumulatorRef, gpu.AbstractTMEMRef):
        placement = (value.layout, value.collective) if isinstance(value, gpu.AbstractTMEMRef) else ()
        return structural((value.inner_aval, value.memory_space, value.kind, placement))
    if isinstance(value, jax.tree_util.PyTreeDef):
        node = value.node_data()
        if node is None:
            return ()
        kind, metadata = node
        if kind.__module__.partition(".")[0] in ("builtins", "jax", "dew"):
            return (kind.__module__, kind.__qualname__, structural(metadata),
                    tuple(_operand(child) for child in value.children()))
    raise TypeError(f"no persistent kernel representation for {type(value)}")


_PROGRAMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def hooked_program(body) -> tuple[str, bool]:
    """The actual program beside the launch's fixed-tile key. An identity-only parameter or
    callback can still have a display name, but authorizes no lowering or emission reuse."""
    if (found := _PROGRAMS.get(body)) is not None:
        return found
    key, portable = _hook_key(body)
    found = hashlib.sha256(repr(key).encode()).hexdigest(), portable
    if portable:
        _PROGRAMS[body] = found
    return found


def owned_body(template):
    """Give a costed launch its own body without hashing an unchanged hooked program twice."""
    body = template.with_consts(template.consts)
    if (held := _PROGRAMS.get(template)) is not None:
        _PROGRAMS[body] = held
    return body


def _hook_key(body) -> tuple[Hashable, bool]:
    from jax._src.pallas.mosaic_gpu import primitives
    from jax._src.state import types as state

    from dew.algebra import terms
    from dew.nn import programs

    key = terms.parameter_key(body)
    accesses = []
    for position, eqn in enumerate(programs.equations(body)):
        if eqn.primitive in programs.HOST_CALLS:
            return terms.opaque(key), False
        if refs := [eff for eff in eqn.effects if isinstance(eff, state.RefEffect)]:
            # JAX stores a ref effect's input as a Var, even though the primitive states an
            # operand number. Recover the number before sorting the unordered effect set.
            slots = {id(var): at for at, var in enumerate(eqn.invars)}
            if any(id(eff.input) not in slots for eff in refs):
                return terms.opaque(key), False
            accesses.extend(sorted((position, type(eff).__name__, slots[id(eff.input)]) for eff in refs))
        if eqn.primitive is primitives.inline_mgpu_p and not _portable_inline(eqn.params["mgpu_fn"]):
            return terms.opaque(key), False
    try:
        return (terms.opaque(key, resolve=_operand), tuple(accesses)), True
    except TypeError as unknown:
        _log.debug("A hook's kernel is local: %s", unknown)
        return terms.opaque(key), False


def _portable_inline(fn) -> bool:
    """An inline function runs after tracing. Accept a declared frozen form, including a
    register operation defined directly in the module whose code is in the lowering key."""
    from dew import _code
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import inline_forms

    if type(fn) is inline_forms.RegisterForm:
        operation = fn.body
        return (inspect.isfunction(operation) and operation.__module__ == inline_forms.__name__
                and vars(inline_forms).get(operation.__name__) is operation
                and not (operation.__closure__ or operation.__defaults__ or operation.__kwdefaults__))
    params = vars(type(fn)).get("__dataclass_params__")
    return bool(params is not None and params.frozen and _code.provenance([fn])
                and _code.states_its_code([fn]) and tuning.holdable(fn))


class MosaicLowerings:
    """The Mosaic GPU lowerings of Dew's kernels kept in `directory` for every process, as JAX's lowering
    provider asks for and hands them (`jax._src.pallas.mosaic_gpu.lowering_provider`), each by its full key
    (`lowering_key`). A kernel no launch named alone is lowered as it is with none kept. An entry holds its
    artifact's digest, which a read checks: one of other bytes (torn, of another version) reads as none,
    and the lowering then made is published over whatever holds its name by then (`_files.write_atomically`),
    never removed, so a reader repairing it never removes another's repair."""

    def __init__(self, directory: str, identity: Callable[[str], str | None]) -> None:
        self.directory = directory
        self.identity = identity

    def lookup(self, request) -> bytes | None:
        if (key := lowering_key(request, self.identity(request.name))) is None:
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
        if (key := lowering_key(request, self.identity(request.name))) is None:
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


def lowering_key(request, identity: str | None) -> str | None:
    """The full key of the Mosaic GPU lowering `request` asks for (`MosaicLowerings`): its kernel's identity
    (`report.kernel_identity`: the launch that named it, all its body is traced from and Dew's code it
    runs), what the lowering is given (each field of the request but its body, which the identity holds: its
    operands' and results' types, its compiler parameters and meshes, the serialization mode JAX
    0.12.2.post18 states) and reads of the process (`request.inputs`: the GPU it targets, its shared memory,
    topology and NVSHMEM), and the installed JAX, jaxlib and CUDA plugins (`dew._builds.installation`). None
    where no process may serve it: a kernel no launch named alone, an installation of no identity, a value
    given of no exact form (`_typed`)."""
    installed = _builds.installation()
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


def _typed(value) -> JSON | Hashable:
    """Key a lowering's types as its traced hook does, with sizes and target devices.
    Local identities cannot name a lowering for a different process."""
    from dew.algebra import terms
    from dew.nn.kernels import tuning

    if isinstance(value, tuple | list):
        return tuple(_typed(part) for part in value)
    if isinstance(value, ShapedArray | jax.sharding.Mesh | jax.sharding.AbstractMesh):
        # Algebra intentionally shares operand types across device kinds. The generated
        # module also depends on the device in the operand's abstract mesh.
        given = (value, value.sharding.mesh.abstract_device) if isinstance(value, ShapedArray) else value
        if (key := terms.plain_key(given, sized=True)) is None:
            raise TypeError(f"{type(value).__name__} has process-local placement")
        return key
    return tuning.encoded(value)
