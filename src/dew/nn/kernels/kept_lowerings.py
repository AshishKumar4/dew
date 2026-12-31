"""Triton lowerings shared across programs and processes. A key identifies the installation,
the kernel's traced body, its target and the block mapping passed to JAX.
"""

import collections
import contextlib
import contextvars
import dataclasses
import hashlib
import json
import logging
import os
import threading
import weakref
from collections.abc import Callable, Hashable, Iterator, Sequence
from typing import NamedTuple

import jax
import rime as _rime
from jax.core import ShapedArray

from dew import _builds, _cache, _files, _keys
from dew._interrupts import interrupts_held
from dew._records import JSON

_log = logging.getLogger(__name__)


_EVENTS = "/dew/triton/lowerings/"
CALLER: contextvars.ContextVar[str | None] = _cache.untraced(
    contextvars.ContextVar("local_triton_caller", default=None))
"""The full caller name before projection into the common program symbol."""


_INSTALLED: list["PallasLowerings"] = []
"""The provider `install` gave JAX last, which lowerings made by another process of this one's are held by
(`received`)."""

_HELD: list["PallasLowerings"] = []
"""The provider a lowering worker gives JAX's lowerings while it lowers a launch (`holding`), which an install
meanwhile leaves them: the launch's trace installs its process's own at its first kernel
(`dew._cache.keep_lowerings`), which took every lowering the worker made from it, none sent back."""

_HOLDING = threading.Lock()
"""`_HELD`'s guard, held as a provider is given or installed, so none is given past a hold."""


def install(directory: str | None, *, identity: Callable[[str], str | None]) -> None:
    """Keep a worker's provider active across installations of the process cache."""
    from jax._src.pallas.triton import lowering_provider

    provider = PallasLowerings(directory, identity)
    with _HOLDING:
        _INSTALLED[:] = [provider]
        if not _HELD:
            lowering_provider.set_provider(provider)


@contextlib.contextmanager
def holding(provider: "PallasLowerings") -> Iterator[None]:
    """Direct Triton requests to the worker, restoring the latest installed provider on exit."""
    from jax._src.pallas.triton import lowering_provider

    with _HOLDING:
        _HELD.append(provider)
        previous = lowering_provider.set_provider(provider)
    try:
        yield
    finally:
        with _HOLDING:
            _HELD.remove(provider)
            lowering_provider.set_provider(_HELD[-1] if _HELD else _INSTALLED[0] if _INSTALLED else previous)


def installed_directory() -> str | None:
    """The directory the provider `install` gave JAX last keeps lowerings in; None where it keeps none."""
    return _INSTALLED[0].directory if _INSTALLED else None


def received(made: "tuple[Made, ...]", taken: tuple[str, ...]) -> None:
    """Hold each lowering a lowering worker `made` (`lowering_workers`) as this process's own provider holds
    one it lowered (`PallasLowerings.kept`), so this process asking it by the same key reads it; `taken`, the
    keys of those it read where this process's directory held them."""
    for each in made:
        _INSTALLED[0].kept(each.key, each.artifact)
    if _LEDGERS:
        _noted("made", *(each.key for each in made))
        _noted("taken", *taken)


class Ledger(NamedTuple):
    """While a block watches (`watched`), by key: each kernel lowering workers made for this process (`made`)
    and each they read where its directory held it (`taken`), each key this process read a kernel under
    (`read`) and each it lowered and kept itself (`kept`); so which worker kernels it took is read by key,
    never by counts of requests and kernels alike (a certification's check of its workers)."""

    made: set[str]
    taken: set[str]
    read: set[str]
    kept: set[str]


_LEDGERS: list[Ledger] = []
_WATCHING = threading.Lock()


@contextlib.contextmanager
def watched() -> Iterator[Ledger]:
    """Within the block, each kernel a worker made and each key read (`Ledger`), on every thread."""
    ledger = Ledger(set(), set(), set(), set())
    with _WATCHING:
        _LEDGERS.append(ledger)
    try:
        yield ledger
    finally:
        with _WATCHING:
            _LEDGERS.remove(ledger)


def _noted(part: str, *keys: str) -> None:
    """`keys` noted in `part` of each ledger a block watches with (`watched`): its callers ask only where one
    watches (`_LEDGERS`), so a lookup's hit, every lowering's, takes no lock and makes nothing where none
    does."""
    with _WATCHING:
        for ledger in _LEDGERS:
            getattr(ledger, part).update(keys)


@dataclasses.dataclass(frozen=True)
class Made:
    """A lowering another process made and kept (a lowering worker's, `lowering_workers`): its full key
    (`Keyed.key`), its artifact, its kernel's name and the digest of each part of its key (`Keyed.parts`),
    which a request of this process missing it is told apart from (`SHIPPED`)."""

    key: str
    artifact: bytes
    name: str
    parts: dict[str, str]


SHIPPED: contextvars.ContextVar[dict[str, dict[str, str]] | None] = _cache.untraced(contextvars.ContextVar(
    "shipped_lowerings", default=None))
"""Within a certification's lowering of a launch a lowering worker lowered (`lowering_workers.awaited`), each
kernel it lowered by name, beside the digest of each part of its key: a kernel this process then misses is
lowered twice, reported with the parts its two keys differ in (`PallasLowerings._unshared`). Read by no
trace (`dew._cache.untraced`): the certification's trace keys and names its kernels as with no worker."""


_DOMAIN = "dew.kept.v1"
"""The domain a kept lowering's keys are digested in (`rime.canonical_parameter_key`, `rime.plain_key`)."""


def _operand(value):
    """The Pallas-specific parts of a kernel's structural key, as Rime's walk resolves a value it holds no
    rule for (`rime.canonical_parameter_key`'s `resolve`): plain parts it walks in turn, resolving theirs
    here again. Effects refer to operand indices, never to the process's effect objects. Unknown parameters
    keep a kernel local (`TypeError`, its key's opaque part)."""
    from jax._src import config as jax_config, flattree, linear_util
    from jax._src.named_sharding import UNSPECIFIED
    from jax._src.pallas import core as pallas
    from jax._src.state import types as state

    from dew.nn import derivative_kinds as marks
    from dew.nn.kernels import options

    if value is UNSPECIFIED or options.unconfigured(value):
        # An equation traced under tokamax's unset configuration (its `user_context`) as under none.
        return ()
    if value is jax_config.config_ext.unset:
        # A config an equation's context holds unset (`_keys.context_key`), as a price states it.
        return ("jax unset",)
    if isinstance(value, flattree.FlatTree):
        # A flat tree a loop states its operands' parts by (a scan's `ft_in`: its constants', carry's and
        # scanned inputs' counts, as `None`s): its case and the fields that case holds, each part's own.
        return (type(value).__name__, _flat_fields(value))
    # Parameter keys already distinguish a mark or effect by its class, including subclasses.
    if isinstance(value, marks.Algebra):
        return ()
    if isinstance(value, (state.ReadEffect, state.WriteEffect, state.AccumEffect)):
        # The owning equation records the operand positions below in canonical order.
        return ()
    if type(value) is linear_util.WrappedFun:
        # A custom derivative's rule (`custom_jvp_call`'s `jvp_jaxpr_fun`, `custom_vjp_call`'s `bwd`: a gated
        # delta rule's softplus, `jnp.logaddexp`'s), which a kernel's body lowered or counted never reads: its
        # body is lowered, not differentiated.
        return ("derivative rule",)
    if type(value) is pallas.AbstractRefUnion:
        return (value.refs, value.kind)
    if type(value) is state.AbstractRef:
        return (value.inner_aval, value.memory_space, value.kind)
    if isinstance(value, jax.tree_util.PyTreeDef):
        node = value.node_data()
        if node is None:
            return ()
        kind, metadata = node
        if kind.__module__.partition(".")[0] in ("builtins", "jax", "dew"):
            return kind.__module__, kind.__qualname__, metadata, tuple(value.children())
    raise TypeError(f"no persistent kernel representation for {type(value)}", value)


_FLAT_FIELDS = {"FTTuple": ("elts",), "FTDict": ("keys", "_vals"), "FTPyTree": ("xs", "_tree"),
                "FTSingleton": ("val",), "FTStatic": ("val",), "FTFiltered": ("val",)}
"""The fields that state each case of JAX's flat trees (`jax._src.flattree`), as its own equality reads them:
neither a static value's hash (an identity's, where it has none) nor a cached length."""


def _flat_fields(value) -> tuple:
    """A flat tree's own fields (`_FLAT_FIELDS`), by name; a case stating none of them is no key
    (`TypeError`)."""
    names = _FLAT_FIELDS.get(type(value).__name__)
    if names is None:
        raise TypeError(f"no persistent kernel representation for {type(value)}", value)
    return tuple((name, getattr(value, name)) for name in names)


_PROGRAMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_PROGRAMS_LOCK = threading.Lock()


def hooked_program(body) -> tuple[str, bool]:
    """The actual program beside the launch's fixed-tile key. An identity-only parameter or
    callback can still have a display name, but authorizes no lowering or emission reuse. Held by its body
    either way: a local one's identities are its body's, alive while it is (each naming of its kernel
    rekeyed it). Its values by their types but their placements (unplaced, unsized): a body runs on each
    device whatever mesh its values' types name, and a lowering worker typing a carried literal under no mesh
    named a fused epilogue's kernel apart from its parent's, which typed it under its manual one."""

    with interrupts_held(), _PROGRAMS_LOCK:
        found = _PROGRAMS.get(body)
    if found is None:
        found = _hook_key(body)
        with interrupts_held(), _PROGRAMS_LOCK:
            _PROGRAMS[body] = found
    digest, opaque = found
    if not opaque:
        return digest, True
    # Its parts held by identity named by it, each held here while the body is (`_PROGRAMS`), so no other
    # body's parts take their ids: a local kernel never shares another's lowering in this process. A body
    # held whole (`_local`) is named by its own id, read here alone: the entry holds it weakly, never in
    # its value, so it and its constants go with their last user.
    ids = [id(body) if part is _WHOLE else id(part) for part in opaque]
    return hashlib.sha256(f"{digest} {ids}".encode()).hexdigest(), False


def _hook_key(body) -> tuple[str, Sequence[object]]:
    """`body`'s digest on Rime's canonical walk (`rime.canonical_parameter_key`), unsized and unplaced, beside
    the parts it holds by identity (none where the key is portable, each held here so no other takes its
    id): a body that calls the host or reads a ref none of its operands is held by identity whole."""
    from jax._src.interpreters import partial_eval
    from jax._src.state import types as state

    from dew.nn import programs

    # Each high-level operation (`hijax.HiPrim`: `generation.linear_map`'s, an MX decode's) expanded at its
    # call site as JAX lowers it (`partial_eval.lower_jaxpr2`): the program the kernel's lowering runs, which
    # the walk below checks and keys whole; its derivative and transpose rules, which no lowered body reads,
    # stated by none (row 17655).
    body = partial_eval.lower_jaxpr2(body) if body.is_high else body
    accesses = []
    for position, eqn in enumerate(programs.equations(body, distinct=True)):
        if eqn.primitive in programs.HOST_CALLS:
            return _local(body, "it calls the host", eqn)
        if refs := [eff for eff in eqn.effects if isinstance(eff, state.RefEffect)]:
            # JAX stores a ref effect's input as a Var, even though the primitive states an
            # operand number. Recover the number before sorting the unordered effect set.
            slots = {id(var): at for at, var in enumerate(eqn.invars)}
            if any(id(eff.input) not in slots for eff in refs):
                return _local(body, "a ref it reads or writes is none of its operands", eqn)
            accesses.extend(sorted((position, type(eff).__name__, slots[id(eff.input)]) for eff in refs))
    digest, opaque = _rime.canonical_parameter_key((body, tuple(accesses)), domain=_DOMAIN, sized=False,
                                                   placed=False, own=False, resolve=_operand)
    if opaque and _log.isEnabledFor(logging.DEBUG):
        _log.debug("A hook's kernel is local: %s held at %s", type(opaque[0]).__name__,
                   _held_at(body, opaque[0]))
    return digest, opaque


_WHOLE = object()
"""A local body's marker among its parts (`_local`): the body itself by identity, which `hooked_program`
names by the id of the body it is asked of, so no entry's value holds its own key."""


def _local(body, why: str, eqn) -> tuple[str, Sequence[object]]:
    """`_hook_key`'s key of a body no process keys, its parts and itself held by identity (`_WHOLE`), logged
    with why and the equation that makes it so."""
    _log.debug("A hook's kernel is local: %s (%s, %s)", why, eqn.primitive.name, eqn.source_info.name_stack)
    digest, opaque = _rime.canonical_parameter_key(body, domain=_DOMAIN, sized=False, placed=False,
                                                   own=False)
    return digest, (*opaque, _WHOLE)


def _held_at(body, value) -> str:
    """Where in `body` a value no key states is held, for the log of its refusal: the first equation's
    primitive and parameter whose leaves hold it, or whose context's configs do."""
    from dew.nn import programs

    for eqn in programs.equations(body, distinct=True):
        for name, param in eqn.params.items():
            if any(leaf is value for leaf in jax.tree.leaves(param)):
                return f"{eqn.primitive.name}.{name}"
        if any(config is value for config in _keys.equation_configs(eqn.ctx).values()):
            return f"{eqn.primitive.name} (its context)"
    return "no equation's parameter leaves or context"


HELD_BYTES = 256 << 20
"""The lowered artifacts' bytes a provider holds in memory (`PallasLowerings.held`), the least recently
asked for let go past them, its directory keeping each."""


class _Missed(threading.local):
    """A thread's request last missed and its key (`PallasLowerings.looked`), none at first."""

    held: tuple = (None, None)


class PallasLowerings:
    """The Pallas lowerings of Dew's kernels it holds (`held`) and keeps in `directory` for every process
    (none where None), each by its full key (`Keyed`). A kernel no launch named alone is kept by its own
    body where every process states it (`body_identity`), else lowered as it is with none kept. An entry
    holds its artifact's digest, which a read checks: one of other bytes (torn, of another version) reads as
    none, and the lowering then made is published over whatever holds its name by then
    (`_files.write_atomically`), never removed, so a reader repairing it never removes another's repair."""

    def __init__(self, directory: str | None, identity: Callable[[str], str | None]) -> None:
        from dew.nn.kernels import options

        self.directory = directory
        self.identity = identity
        # The lowerings it made or read, by full key, the most recently asked for within `HELD_BYTES`: a
        # kernel lowered by one program (a certification's) and asked for by another (its step's) read here,
        # no file read nor lowering again; all dropped at `release`, as the programs they were lowered for.
        self.held: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._bytes = 0
        self._holding = threading.Lock()
        # The request this thread last missed and its key (`looked`), which the lowering JAX then makes on
        # this thread hands back (`store`): its key read once.
        self._missed = _Missed()
        options.held_until_release(self)

    def released(self) -> None:
        """Drop the lowerings it holds (`dew.release`): its directory's stay."""
        with self._holding:
            self.held.clear()
            self._bytes = 0

    def _asked(self, key: str) -> bytes | None:
        """The artifact held under `key`, now the most recently asked for; None where none is."""
        with self._holding:
            if (artifact := self.held.get(key)) is not None:
                self.held.move_to_end(key)
            return artifact

    def _hold(self, key: str, artifact: bytes) -> None:
        """`artifact` held under `key`, the least recently asked let go past `HELD_BYTES` (a planner lowering
        candidate after candidate holds what its candidates share, not every kernel each lowered); one past
        the budget alone held by its directory only."""
        if len(artifact) > HELD_BYTES:
            return
        with self._holding:
            if (before := self.held.pop(key, None)) is not None:
                self._bytes -= len(before)
            self.held[key] = artifact
            self._bytes += len(artifact)
            while self._bytes > HELD_BYTES:
                self._bytes -= len(self.held.popitem(last=False)[1])

    def identity_of(self, request) -> str | None:
        """The identity of the kernel `request` asks a lowering of: as the launch that named it states it
        (`identity`, by its name), none where that launch named kernels of other inputs alike; a kernel no
        launch named (a free-standing `pallas_call`, a row map traced outside any launch), its own body's
        (`body_identity`)."""
        from dew.nn.kernels import kernel_names, refusals

        caller = CALLER.get()
        name = caller or request.name
        if (named := self.identity(name)) is not None:
            return named
        with refusals.guarded():
            if kernel_names.launched(name):
                return None
        body = body_identity(request)
        return _key([caller, body]) if caller and body is not None else body

    def keyed(self, request) -> "Keyed | None":
        """`request`'s full key read once (`Keyed`): its kernel's identity (`identity_of`) and what the
        lowering is given and reads (`_keyed`); None where it keys none. A request this thread missed last
        (`looked`), handed back with its lowering (`store`), keeps the key its miss read."""
        missed, keyed = self._missed.held
        if missed is request:
            self._missed.held = None, None
            return keyed
        keyed = _keyed(request, self.identity_of(request))
        if keyed is None:
            return None
        caller = CALLER.get()
        return Keyed(_key(keyed), keyed, caller is not None and self.identity(caller) is None)

    def lookup(self, request) -> bytes | None:
        return self.looked(request, self.keyed(request))

    def looked(self, request, keyed: "Keyed | None") -> bytes | None:
        """`lookup` of `request` by its key read once (`keyed`), which a caller reporting it reads too."""
        if keyed is None:
            jax.monitoring.record_event(_EVENTS + "unkeyed")
            return None
        key = keyed.key
        artifact = self._asked(key)
        if artifact is None and not keyed.local and (artifact := self._read(key)) is not None:
            self._hold(key, artifact)
        if artifact is not None:
            jax.monitoring.record_event(_EVENTS + "hit")
            if _LEDGERS:
                _noted("read", key)
            return artifact
        jax.monitoring.record_event(_EVENTS + "miss")
        self._missed.held = request, keyed
        self._said("missed", request, keyed)
        if (shipped := SHIPPED.get()) is not None:
            self._unshared(request, shipped, keyed)
        return None

    def _read(self, key: str) -> bytes | None:
        """The artifact kept under `key` in the directory, None where none is or its digest fails."""
        if self.directory is None:
            return None
        try:
            with open(os.path.join(self.directory, key[:2], key), "rb") as entry:
                held = entry.read()
        except OSError:
            held = b""  # None kept, or unreadable: lowered afresh and kept over it.
        digest, artifact = held[:32], held[32:]
        return artifact if len(digest) == 32 and hashlib.sha256(artifact).digest() == digest else None

    def _said(self, what: str, request, keyed: "Keyed") -> None:
        """A lowering missed or kept, logged with a digest of each part of its key, so a reader of two
        programs' logs finds the part a kernel's two requests differ in (a step missing what its
        certification kept)."""
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("%s the lowering of %s: %s", what, request.name, keyed.parts())

    def _unshared(self, request, shipped: dict[str, dict[str, str]], keyed: "Keyed") -> None:
        """A kernel this process lowers again although a lowering worker lowered its launch (`SHIPPED`), told
        loudly with the parts of its key the worker's differs in: a state the worker's trace missed."""
        jax.monitoring.record_event(_EVENTS + "unshared")
        mine, theirs = keyed.parts(), shipped.get(request.name)
        differing = (f"no kernel of that name (it lowered {sorted(shipped)})" if theirs is None else
                     sorted(part for part in {*mine, *theirs} if mine.get(part) != theirs.get(part)))
        _log.warning("the lowering of %s is made again although a lowering worker lowered its launch: its "
                     "key differs in %s", request.name, differing)

    def store(self, request, artifact: bytes) -> None:
        if (keyed := self.keyed(request)) is None:
            return
        if keyed.local:
            self._hold(keyed.key, artifact)
        else:
            self.kept(keyed.key, artifact)
        self._said("kept", request, keyed)
        if _LEDGERS:
            _noted("kept", keyed.key)

    def kept(self, key: str, artifact: bytes) -> None:
        """`artifact`, a lowering made under `key` here or by another process (`received`), held and kept in
        the directory for every process."""
        self._hold(key, artifact)
        if self.directory is None:
            return
        path = os.path.join(self.directory, key[:2], key)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            # Its digest checked as it is read: published with no flush to the disk (`_files.replacing`).
            _files.write_atomically(path, hashlib.sha256(artifact).digest() + artifact, durable=False)
        except OSError as unwritten:
            _log.debug("the lowering kept as %s is kept by no process: %s", key, str(unwritten))


def body_identity(request) -> str | None:
    """The identity of a kernel no launch named alone, by the body its lowering is asked of: its program
    (`hooked_program`: the equations, parameters and ordered accesses) where
    every process states it alike, beside the code of Dew's that lowers its primitives (`launches`' rules);
    None where its body holds a value no process states."""
    from dew import _code

    program, portable = hooked_program(request.jaxpr)
    if not portable:
        return None
    return hashlib.sha256(json.dumps([program, _code.code_digest(_LOWERING_RULES)]).encode()).hexdigest()


_LOWERING_RULES = "dew.nn.kernels.launches"
"""Dew's primitive lowerings run by Pallas Triton (`launches._register_triton`)."""


class Keyed(NamedTuple):
    """A lowering request's full key as its provider reads it once (`PallasLowerings.keyed`): its digest
    (`key`) and what it digests (`_keyed`: its kind, the installation, its kernel's identity, what the
    lowering is given and reads)."""

    key: str
    keyed: list
    local: bool = False

    def parts(self) -> dict[str, str]:
        """A digest of each part of the key, so the logs of two processes, or a lowering worker's lowering
        and this process's request (`PallasLowerings._unshared`), tell the part two keys of one kernel
        differ in."""
        _, installed, identity, given = self.keyed
        parts = {"installed": installed, "identity": identity, **given}
        return {part: _key([value])[:10] for part, value in sorted(parts.items())}


def _keyed(request, identity: str | None) -> list | None:
    """What the full key of the lowering `request` asks for digests (`Keyed`): the
    installed JAX, jaxlib and CUDA plugins (`dew._builds.installation`), its kernel's `identity` (the launch's
    that named it, `launch_names.kernel_identity`, or its body's, `body_identity`), what the lowering is given
    and what it reads of the process (`_given`), each by name. None where no process may serve it: a kernel of
    no identity, an installation of no identity, a value given of no exact form (`_typed`)."""
    installed = _builds.installation()
    if identity is None:
        _log.debug("the lowering of %s is kept by no process: no launch named it alone, nor does its body "
                   "state it", request.name)
        return None
    if installed is None:
        return None
    try:
        given = _given(request)
    except TypeError as unstated:
        _log.debug("the lowering of %s is kept by no process: %s", request.name, str(unstated))
        return None
    return ["triton lowering", installed, identity, given]


def _given(request) -> dict:
    """Key the lowering by the target and every block and index map the grid consumes."""
    mapping = request.grid_mapping
    blocks = [(str(block.block_shape), str(block.block_aval), _typed(block.array_aval),
               _index_map(block.index_map_jaxpr), str(block.pipeline_mode))
              for block in mapping.block_mappings]
    return {"name": request.name, "platform": request.platform,
            "compute_capability": request.compute_capability, "grid": _typed(mapping.grid),
            "mapped": _mapped(mapping), "blocks": _typed(blocks)}


def _mapped(mapping) -> str:
    """What a Triton grid's index maps take beside the grid (its `GridMapping`'s): its axes' names, its
    index operands, inputs and outputs counted, its vmapped dimensions, its scratch and the index maps' own
    operand types; a grid computing its indices or its environment (a callable no process states) refuses
    (`TypeError`), its lowering kept by none."""
    if mapping.get_grid_indices is not None or mapping.local_grid_env is not None:
        raise TypeError("a grid that computes its indices or its environment states no key")
    return json.dumps([str(mapping.grid_names), mapping.num_index_operands, mapping.num_inputs,
                       mapping.num_outputs, str(mapping.vmapped_dims), _typed(list(mapping.index_map_avals)),
                       _typed(list(mapping.scratch_avals)), str(mapping.index_map_tree)])


def _index_map(closed) -> str:
    """A block's index map (its closed jaxpr) as a key states it: its program (`hooked_program`, its literals
    by value). One closing over constants, or holding a value no process states alike, refuses
    (`TypeError`), its lowering kept by none."""
    program, portable = hooked_program(closed.jaxpr)
    if closed.consts or not portable:
        raise TypeError("a block's index map holds a value no process states")
    return program


def _key(keyed: list) -> str:
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def _typed(value) -> JSON | Hashable:
    """Key a lowering's types as its traced hook does, with sizes and target devices.
    Local identities cannot name a lowering for a different process."""
    from dew._rime import facts as _rime_facts
    from dew.nn.kernels import value_json

    if (handle := _rime_facts.target_handle_of(value)) is not None:
        return handle.semantic_key()
    if isinstance(value, tuple | list):
        return tuple(_typed(part) for part in value)
    if isinstance(value, ShapedArray):
        # An operand's type as its kernel's module reads it (unplaced, as a held hook body's): its
        # shape, dtype, weak type, memory space and layout, never the mesh around its launch (a worker's own
        # `('launch',)` and its program's `('fsdp', 'tensor')`: every grouped GEMM and split decode attention
        # keyed apart, lowered again on the tracing thread, row 17284), nor the device it names (`_given`). A
        # launch reading its mesh states it apart (its request's own meshes).
        typed = _rime.plain_key(value, domain=_DOMAIN, sized=True, placed=False)
        if typed is None:
            raise TypeError("ShapedArray has process-local placement")
        return typed
    if isinstance(value, jax.sharding.Mesh | jax.sharding.AbstractMesh):
        if (key := _rime.plain_key(value, domain=_DOMAIN, sized=True)) is None:
            raise TypeError(f"{type(value).__name__} has process-local placement")
        return key
    return value_json.encoded(value)
