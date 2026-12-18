"""Dew's Pallas lowerings kept for every process, Mosaic GPU's and Pallas Triton's (`PallasLowerings`, the
provider each of JAX's lowerings asks, `dew._cache.keep_lowerings`): each by its full key (`Keyed`),
its kernel's identity as its launch named it (`launch_names.kernel_identity`), what the lowering is given and
reads, and the installed JAX (`_builds`)."""

import collections
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import importlib
import inspect
import json
import logging
import os
import sys
import threading
import types
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import NamedTuple

import jax
from jax.core import ShapedArray

from dew import _builds, _cache, _files, _records
from dew._records import JSON

_log = logging.getLogger(__name__)


_EVENTS = {"mosaic gpu lowering": "/dew/mosaic_gpu/lowerings/", "triton lowering": "/dew/triton/lowerings/"}
"""The prefix of the events `PallasLowerings` records in JAX's monitoring for a lowering of each kind
(`_kind`): `hit`, `miss`, `unkeyed`, and `unshared`, a miss of a kernel whose launch a lowering worker lowered
(`SHIPPED`)."""

_INSTALLED: list["PallasLowerings"] = []
"""The provider `install` gave JAX last, which lowerings made by another process of this one's are held by
(`received`)."""

_PROVIDERS = {"mosaic gpu lowering": "jax._src.pallas.mosaic_gpu.lowering_provider",
              "triton lowering": "jax._src.pallas.triton.lowering_provider"}
"""The module of each JAX lowering that asks a provider, by the kind of lowering it asks for (`_kind`): Pallas
Triton's from JAX 0.12.2.post23 (its fork's `pallas-triton-lowering-provider`)."""


def _kind(request) -> str:
    """The kind of lowering `request` asks for, by the provider module that made it (`_PROVIDERS`)."""
    return next(kind for kind, module in _PROVIDERS.items() if type(request).__module__ == module)


_HELD: list["PallasLowerings"] = []
"""The provider a lowering worker gives JAX's lowerings while it lowers a launch (`holding`), which an install
meanwhile leaves them: the launch's trace installs its process's own at its first kernel
(`dew._cache.keep_lowerings`), which took every lowering the worker made from it, none sent back."""

_HOLDING = threading.Lock()
"""`_HELD`'s guard, held as a provider is given or installed, so none is given past a hold."""


def _asking() -> tuple:
    """The modules of JAX's lowerings that ask a provider (`_PROVIDERS`): Mosaic GPU's and Pallas Triton's."""
    return tuple(importlib.import_module(module) for module in _PROVIDERS.values())


def install(directory: str | None, *, identity: Callable[[str], str | None]) -> None:
    """Give each of JAX's lowerings that asks one (`_PROVIDERS`) the provider for this process's current cache
    directory, or its memory alone where none is named (`dew._cache.lowering_store`, the one registration):
    one, its lowerings of every kind held alike, past a lowering worker's hold (`holding`)."""
    provider = PallasLowerings(directory, identity)
    with _HOLDING:
        _INSTALLED[:] = [provider]
        for asking in _asking():
            asking.set_provider(_HELD[-1] if _HELD else provider)


@contextlib.contextmanager
def holding(provider: "PallasLowerings") -> Iterator[None]:
    """Within the block, each of JAX's lowerings that asks one (`_PROVIDERS`: Mosaic GPU's and Pallas
    Triton's) asks `provider` (a lowering worker's), whatever this process installs meanwhile (`install`);
    after it, the provider installed last, or the one given before where none is. Held for Mosaic GPU's alone,
    a worker's Triton lowerings asked its process's own provider, which sent none back, and its parent lowered
    each again (a cold MLA step's row norms, forward and backward)."""
    asked = _asking()
    with _HOLDING:
        _HELD.append(provider)
        previous = [asking.set_provider(provider) for asking in asked]
    try:
        yield
    finally:
        with _HOLDING:
            _HELD.remove(provider)
            for asking, before in zip(asked, previous, strict=True):
                asking.set_provider(_HELD[-1] if _HELD else _INSTALLED[0] if _INSTALLED else before)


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


def _operand(value) -> Hashable:
    """The Pallas-specific parts of a kernel's structural key. Effects refer to operand indices,
    never to the process's effect objects. Unknown parameters keep a kernel local."""
    from jax._src import config as jax_config, flattree, linear_util
    from jax._src.named_sharding import UNSPECIFIED
    from jax._src.pallas import core as pallas
    from jax._src.pallas.mosaic_gpu import core as gpu
    from jax._src.state import types as state

    from dew.algebra import terms
    from dew.nn import derivative_kinds as marks
    from dew.nn.kernels import options

    def structural(fields):
        return terms.opaque(terms.parameter_key(fields), resolve=_operand)

    if value is UNSPECIFIED or options.unconfigured(value):
        # An equation traced under tokamax's unset configuration (its `user_context`) as under none.
        return ()
    if value is jax_config.config_ext.unset:
        # A config an equation's context holds unset (`terms.context_key`), as a price states it.
        return ("jax unset",)
    if isinstance(value, flattree.FlatTree):
        # A flat tree a loop states its operands' parts by (a scan's `ft_in`: its constants', carry's and
        # scanned inputs' counts, as `None`s): its case and the fields that case holds, each part's own.
        return structural((type(value).__name__, _flat_fields(value)))
    if type(value) in (marks.TileVisit, marks.Streamed, marks.Rare, marks.Issued, marks.Taken,
                       gpu.MemoryEffect, gpu.PdlEffect, gpu._WGMMAPipelineEffect):
        return ()
    if type(value) in (state.ReadEffect, state.WriteEffect, state.AccumEffect):
        # The owning equation records the operand positions below in canonical order.
        return ()
    if (expansion := (_EXPANSIONS.get() or {}).get(id(value))) is not None:
        # A high-level operation (`hijax.HiPrim`: `generation.linear_map`'s, an MX decode's) by the program
        # it lowers as (`_expand`); its derivative and transpose its own rules, which a lowered body never
        # reads, nor the functions they close over (row 17655).
        return ("expanded", structural(expansion))
    if type(value) is linear_util.WrappedFun:
        # A custom derivative's rule (`custom_jvp_call`'s `jvp_jaxpr_fun`, `custom_vjp_call`'s `bwd`: a gated
        # delta rule's softplus, `jnp.logaddexp`'s), which a kernel's body lowered or counted never reads: its
        # body is lowered, not differentiated.
        return ("derivative rule",)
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
    # A mesh axis named by an identity alone (`plgpu.warp_map`'s warps, a vmapped kernel's new grid
    # dimension: `object()`), stated by the slot its program binds it at, so its uses read it there and two
    # such axes stay two; any other bare object no key states.
    slot = (_AXES.get() or {}).get(id(value)) if type(value) is object else None
    if slot is not None:
        return ("axis", slot)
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


def hooked_program(body) -> tuple[str, bool]:
    """The actual program beside the launch's fixed-tile key. An identity-only parameter or
    callback can still have a display name, but authorizes no lowering or emission reuse. Held by its body
    either way: a local one's identities are its body's, alive while it is (each naming of its kernel
    rekeyed it). Its values by their types but their placements (`terms.unplaced`): a body runs on each
    device whatever mesh its values' types name, and a lowering worker typing a carried literal under no mesh
    named a fused epilogue's kernel apart from its parent's, which typed it under its manual one."""
    from dew.algebra import terms

    if (found := _PROGRAMS.get(body)) is None:
        with terms.unplaced():
            key, portable = _hook_key(body)
        found = _PROGRAMS[body] = hashlib.sha256(repr(key).encode()).hexdigest(), portable
    return found


def owned_body(template):
    """Give a costed launch its own body without hashing an unchanged hooked program twice: a portable one's
    key is its program's, which the copy shares; a local one's its own objects', which it does not."""
    body = template.with_consts(template.consts)
    if (held := _PROGRAMS.get(template)) is not None and held[1]:
        _PROGRAMS[body] = held
    return body


def _hook_key(body) -> tuple[Hashable, bool]:
    from jax._src.pallas.mosaic_gpu import primitives
    from jax._src.state import types as state

    from dew.algebra import terms
    from dew.nn import programs

    key = terms.parameter_key(body)
    # One walk of each program within the body, however many equations call it (the key states the calls):
    # its accesses, and each mesh axis named by a bare object it binds, by the slot it binds it at (`_AXES`).
    accesses, axes, inlined, expansions = [], {}, [], {}
    for position, eqn in enumerate(programs.equations(body, distinct=True)):
        _bind_axes(eqn, axes)
        _expand(eqn, expansions)
        if eqn.primitive in programs.HOST_CALLS:
            return _local(key, "it calls the host", eqn)
        if refs := [eff for eff in eqn.effects if isinstance(eff, state.RefEffect)]:
            # JAX stores a ref effect's input as a Var, even though the primitive states an
            # operand number. Recover the number before sorting the unordered effect set.
            slots = {id(var): at for at, var in enumerate(eqn.invars)}
            if any(id(eff.input) not in slots for eff in refs):
                return _local(key, "a ref it reads or writes is none of its operands", eqn)
            accesses.extend(sorted((position, type(eff).__name__, slots[id(eff.input)]) for eff in refs))
        if eqn.primitive is primitives.inline_mgpu_p:
            inlined.append(eqn)
    try:
        with _records.scoped(_AXES, axes), _records.scoped(_EXPANSIONS, expansions):
            # Each inline body by what it runs as its kernel lowers, which its equation's key names alone.
            bodies = []
            for eqn in inlined:
                if (found := _inline_key(eqn.params["mgpu_fn"])) is None:
                    unkept = _named(eqn.params["mgpu_fn"])
                    return _local(key, f"an inline Mosaic GPU function no key states, {unkept}", eqn)
                bodies.append(found)
            return (terms.opaque(key, resolve=_operand), tuple(accesses), tuple(bodies)), True
    except TypeError as unknown:
        if _log.isEnabledFor(logging.DEBUG):
            _log.debug("A hook's kernel is local: %s, held at %s", unknown.args[0],
                       _held_at(body, unknown.args[-1]))
        return terms.opaque(key), False


def _named(fn) -> str:
    """`fn`'s module and qualified name, its form's body's for a `inline_forms.RegisterForm`, a callable
    object's type's."""
    from dew.nn.kernels.templates import inline_forms

    named = fn.body if isinstance(fn, inline_forms.RegisterForm) else fn
    held = named if inspect.isfunction(named) else type(named)
    return f"{held.__module__}.{held.__qualname__}"


def _local(key, why: str, eqn) -> tuple[Hashable, bool]:
    """`_hook_key`'s key of a body no process keys, logged with why and the equation that makes it so."""
    from dew.algebra import terms

    _log.debug("A hook's kernel is local: %s (%s, %s)", why, eqn.primitive.name, eqn.source_info.name_stack)
    return terms.opaque(key), False


_AXES: contextvars.ContextVar[dict[int, int] | None] = _cache.outside_pricing(
    contextvars.ContextVar("hooked_axes", default=None))
"""The mesh axes a hook's body binds by a bare object, by its identity, as `_hook_key` states them: each
numbered in the order its programs bind them, the slot every use of it (an `axis_index`) is stated by."""


def _bind_axes(eqn, axes: dict[int, int]) -> None:
    """Each mesh axis `eqn` binds by a bare object (a field of an `mpmd_map`'s mesh, or an element of one),
    numbered in `axes` by its identity in the order bound, past those bound before."""
    for mesh in eqn.params.get("meshes", ()):
        for field in dataclasses.fields(mesh):
            value = getattr(mesh, field.name)
            for name in value if isinstance(value, tuple) else (value,):
                if type(name) is object:
                    axes.setdefault(id(name), len(axes))


_EXPANSIONS: contextvars.ContextVar[dict[int, object] | None] = _cache.outside_pricing(
    contextvars.ContextVar("hooked_expansions", default=None))
"""The high-level operations a hook's body binds (`hijax.HiPrim`, a `call_hi_primitive`'s), by their
identity, each the program it lowers as (`programs.high_expansion`), as `_hook_key` states them."""


def _expand(eqn, expansions: dict[int, object]) -> None:
    """The high-level operation `eqn` binds, if any, its program as it lowers (`programs.high_expansion`) in
    `expansions` by the operation's identity, and each such one that program binds, at any depth."""
    from dew.nn import programs

    if (expansion := programs.high_expansion(eqn)) is None:
        return
    for value in eqn.params.values():
        expansions.setdefault(id(value), expansion)
    for inner in programs.equations(expansion, distinct=True):
        _expand(inner, expansions)


def _held_at(body, value) -> str:
    """Where in `body` a value no key states is held, for the log of its refusal: the first equation's
    primitive and parameter whose leaves hold it, or whose context's configs do."""
    from dew.algebra import terms
    from dew.nn import programs

    for eqn in programs.equations(body, distinct=True):
        for name, param in eqn.params.items():
            if any(leaf is value for leaf in jax.tree.leaves(param)):
                return f"{eqn.primitive.name}.{name}"
        if any(config is value for config in terms.equation_configs(eqn.ctx).values()):
            return f"{eqn.primitive.name} (its context)"
    return "no equation's parameter leaves or context"


def _inline_key(fn) -> Hashable | None:
    """What an inline body (`plgpu.inline_mgpu`'s function, run as its kernel lowers) runs, which its
    equation's key states by its name alone (`terms.parameter_key`, a function's by its qualified name): the
    digest of the code of Dew's it can reach (`_code.reached`) and the values it holds (`_held_key`: a
    frozen form's fields, a function's closure cells and defaults); None where it reaches code no module of
    Dew's states nor reaches any of Dew's; a function or form of a user's own module it holds raises
    (`TypeError`, as a value no key states does, `_operand`): its code neither Dew's digest nor a library's
    release states, and its name and held values alone named one program for two of its bodies."""
    from dew import _code

    modules, unread = _code.reached([fn])
    ours = sorted(module for module in modules if module.partition(".")[0] in _code.PACKAGES)
    if unread or not ours:
        return None
    return _code.code_digest(*ours), _held_key(fn, set())


def _stated_code(module: str | None) -> bool:
    """Whether a key states the code of module `module`: Dew's (its digest, `_code.code_digest`) or a
    library's release (the installation, `_builds.installation`); none of a user's own module (`own_source`),
    of the script a process runs, nor of a module no import names."""
    from dew._sources import own_source

    return (module is not None and module != "__main__" and module in sys.modules
            and not own_source(module))


def _held_key(value, seen: set[int]) -> Hashable:
    """`value` as `_inline_key` states it: a function by its qualified name and the values its closure's
    cells and its defaults hold, a partial by its function and arguments, a bound method by its function and
    receiver, a frozen dataclass by its type and fields, a tuple, list, set or mapping by its members, each
    so in turn (a function or form held again by its name alone, `seen`), so a function reached through any
    of them is one held directly; any other value by its structural key (`_operand`'s, which refuses,
    `TypeError`, what it cannot identify: a mutable value among them). A function, a form or any value of a
    module whose code no key states (`_stated_code`: a user's own) raises `TypeError` wherever it is held."""
    from dew.algebra import terms

    # Every value's class first, a wrapper's or a container's among them: a user's subclass of one (a
    # partial whose own `__call__` runs) is the user's code, which the walk below would key by its parts.
    kind = value if isinstance(value, type) else type(value)
    if not _stated_code(kind.__module__):
        raise TypeError(f"a value of a user's own code, {kind.__module__}.{kind.__qualname__}", value)
    if isinstance(value, _WALKED) or dataclasses.is_dataclass(value):
        if id(value) in seen:
            return ("held", type(value).__qualname__)
        seen = seen | {id(value)}
    if isinstance(value, types.FunctionType):
        if not _stated_code(value.__module__):
            raise TypeError(f"a function of a user's own code, {value.__module__}.{value.__qualname__}",
                            value)
        cells = tuple(_EMPTY if cell == _UNFILLED else cell.cell_contents for cell in value.__closure__ or ())
        named = tuple(sorted((value.__kwdefaults__ or {}).items()))
        return ("function", value.__module__, value.__qualname__, _held_key(cells, seen),
                _held_key(value.__defaults__ or (), seen), _held_key(named, seen))
    if isinstance(value, functools.partial):
        return ("partial", _held_key(value.func, seen), _held_key(value.args, seen),
                _held_key(tuple(sorted(value.keywords.items())), seen))
    if isinstance(value, types.MethodType):
        return ("method", _held_key(value.__func__, seen), _held_key(value.__self__, seen))
    if isinstance(value, tuple):
        return tuple(_held_key(each, seen) for each in value)
    if isinstance(value, list):
        return ("list", tuple(_held_key(each, seen) for each in value))
    if isinstance(value, Mapping):
        return ("mapping", tuple(sorted(((_held_key(key, seen), _held_key(entry, seen))
                                         for key, entry in value.items()), key=repr)))
    if isinstance(value, set | frozenset):
        return (type(value).__name__, tuple(sorted((_held_key(each, seen) for each in value), key=repr)))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if not (params := vars(type(value)).get("__dataclass_params__")) or not params.frozen:
            raise TypeError(f"a mutable {type(value)} no key states", value)
        return (type(value).__module__, type(value).__qualname__,
                tuple(_held_key(getattr(value, field.name), seen) for field in dataclasses.fields(value)))
    return terms.opaque(terms.parameter_key(value), resolve=_operand)


_WALKED = (types.FunctionType, types.MethodType, functools.partial, tuple, list, set, frozenset, Mapping)
"""What `_held_key` walks into, each a part of its walk's path (`seen`)."""


_UNFILLED = types.CellType()
"""A closure cell no value fills yet, which a cell its function has yet to fill equals."""

_EMPTY = ("empty cell",)
"""Such a cell as `_held_key` states it."""


HELD_BYTES = 256 << 20
"""The lowered artifacts' bytes a provider holds in memory (`PallasLowerings.held`), the least recently
asked for let go past them, its directory keeping each."""


class _Missed(threading.local):
    """A thread's request last missed and its key (`PallasLowerings.looked`), none at first."""

    held: tuple = (None, None)


class PallasLowerings:
    """The Pallas lowerings of Dew's kernels it holds (`held`) and keeps in `directory` for every process
    (none where None), as JAX's lowering providers ask for and hand them (`_PROVIDERS`: Mosaic GPU's and
    Pallas Triton's), each by its full key (`Keyed`). A kernel no launch named alone is kept by its own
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
        from dew.nn.kernels.templates import kernel_names, refusals

        if (named := self.identity(request.name)) is not None:
            return named
        with refusals._GUARD:
            launched = kernel_names.launched(request.name)
        return None if launched else body_identity(request)

    def keyed(self, request) -> "Keyed | None":
        """`request`'s full key read once (`Keyed`): its kernel's identity (`identity_of`) and what the
        lowering is given and reads (`_keyed`); None where it keys none. A request this thread missed last
        (`looked`), handed back with its lowering (`store`), keeps the key its miss read."""
        missed, keyed = self._missed.held
        if missed is request:
            self._missed.held = None, None
            return keyed
        keyed = _keyed(request, self.identity_of(request))
        return None if keyed is None else Keyed(_key(keyed), keyed)

    def lookup(self, request) -> bytes | None:
        return self.looked(request, self.keyed(request))

    def looked(self, request, keyed: "Keyed | None") -> bytes | None:
        """`lookup` of `request` by its key read once (`keyed`), which a caller reporting it reads too."""
        events = _EVENTS[_kind(request)]
        if keyed is None:
            jax.monitoring.record_event(events + "unkeyed")
            return None
        key = keyed.key
        if (artifact := self._asked(key)) is None and (artifact := self._read(key)) is not None:
            self._hold(key, artifact)
        if artifact is not None:
            jax.monitoring.record_event(events + "hit")
            if _LEDGERS:
                _noted("read", key)
            return artifact
        jax.monitoring.record_event(events + "miss")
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
        jax.monitoring.record_event(_EVENTS[_kind(request)] + "unshared")
        mine, theirs = keyed.parts(), shipped.get(request.name)
        differing = (f"no kernel of that name (it lowered {sorted(shipped)})" if theirs is None else
                     sorted(part for part in {*mine, *theirs} if mine.get(part) != theirs.get(part)))
        _log.warning("the lowering of %s is made again although a lowering worker lowered its launch: its "
                     "key differs in %s", request.name, differing)

    def store(self, request, artifact: bytes) -> None:
        if (keyed := self.keyed(request)) is None:
            return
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
            _log.debug("the lowering kept as %s is kept by no process: %s", key, unwritten)


def body_identity(request) -> str | None:
    """The identity of a kernel no launch named alone, by the body its lowering is asked of: its program
    (`hooked_program`: its equations, their parameters and the code of Dew's each inline body runs) where
    every process states it alike, beside the code of Dew's that lowers its primitives (`launches`' rules);
    None where its body holds a value no process states."""
    from dew import _code

    program, portable = hooked_program(request.jaxpr)
    if not portable:
        return None
    return hashlib.sha256(json.dumps([program, _code.code_digest(_LOWERING_RULES)]).encode()).hexdigest()


_LOWERING_RULES = "dew.nn.kernels.launches"
"""The module whose rules lower Dew's own primitives within a kernel's body (`launches.triton_rules`,
`launches.mosaic_gpu_rules`): code a body's lowering runs that the body names only by its primitives."""


class Keyed(NamedTuple):
    """A lowering request's full key as its provider reads it once (`PallasLowerings.keyed`): its digest
    (`key`) and what it digests (`_keyed`: its kind, the installation, its kernel's identity, what the
    lowering is given and reads)."""

    key: str
    keyed: list

    def parts(self) -> dict[str, str]:
        """A digest of each part of the key, so the logs of two processes, or a lowering worker's lowering
        and this process's request (`PallasLowerings._unshared`), tell the part two keys of one kernel
        differ in."""
        _, installed, identity, given, read = self.keyed
        parts = {"installed": installed, "identity": identity, **given,
                 **{f"read.{field}": value for field, value in read.items()}}
        return {part: _key([value])[:10] for part, value in sorted(parts.items())}


def _keyed(request, identity: str | None) -> list | None:
    """What the full key of the lowering `request` asks for digests (`Keyed`): its kind (`_kind`), the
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
        given, read = _given(request)
    except TypeError as unstated:
        _log.debug("the lowering of %s is kept by no process: %s", request.name, unstated)
        return None
    return [_kind(request), installed, identity, given, read]


def _given(request) -> tuple[dict, dict]:
    """What a lowering is given beside its body, which its identity holds, and what it reads of the process,
    each by name (`_typed`). A Mosaic GPU lowering's: each field of its request (its operands' and results'
    types, its compiler parameters and meshes, the serialization mode JAX 0.12.2.post18 states) and of its
    inputs (the GPU it targets, its shared memory, topology and NVSHMEM). A Pallas Triton lowering's: the
    platform and compute capability it lowers for, its grid and what the grid's index maps take (`_mapped`),
    and each block's shape, the array it walks and the index map it is read at (`_index_map`), which its
    kernel embeds as offsets; it reads nothing of the process. Either beside the devices its operands' types
    are placed on (`_devices`)."""
    if _kind(request) == "triton lowering":
        mapping = request.grid_mapping
        blocks = [(str(block.block_shape), str(block.block_aval), _typed(block.array_aval),
                   _index_map(block.index_map_jaxpr), str(block.pipeline_mode))
                  for block in mapping.block_mappings]
        return ({"name": request.name, "platform": request.platform,
                 "compute_capability": request.compute_capability, "grid": _typed(mapping.grid),
                 "mapped": _mapped(mapping), "blocks": _typed(blocks),
                 "operand devices": _devices([block.array_aval for block in mapping.block_mappings])}, {})
    fields = [{field.name: getattr(stated, field.name) for field in dataclasses.fields(stated)
               if field.name not in ("jaxpr", "inputs")} for stated in (request, request.inputs)]
    given, read = ({name: _typed(value) for name, value in stated.items()} for stated in fields)
    return {**given, "operand devices": _devices(fields[0].values())}, read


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


def _devices(values) -> tuple:
    """The devices the abstract meshes of the operand types among `values` hold, each once: where a
    lowering's operands are, which its module reads (the GPU and its multiprocessors), keyed once for its
    request (`_given`) and never an operand's own. An operand made outside its launch's mesh (a grouped
    GEMM's constant group table) holds none, which a lowering worker placing every operand on its mesh holds
    as its others do: keyed apart, every grouped GEMM's lowering was made again on the tracing thread (row
    17284)."""
    from dew.algebra import terms

    found = set()
    pending = list(values)
    while pending:
        value = pending.pop()
        if isinstance(value, tuple | list):
            pending.extend(value)
        elif isinstance(value, ShapedArray) and (device := value.sharding.mesh.abstract_device) is not None:
            if (key := terms.plain_key(device, sized=True)) is None:
                raise TypeError("ShapedArray has process-local placement")
            found.add(key)
    return tuple(sorted(found, key=repr))


def _key(keyed: list) -> str:
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


def _typed(value) -> JSON | Hashable:
    """Key a lowering's types as its traced hook does, with sizes and target devices.
    Local identities cannot name a lowering for a different process."""
    from dew.algebra import terms
    from dew.nn.kernels import tuning

    if isinstance(value, tuple | list):
        return tuple(_typed(part) for part in value)
    if isinstance(value, ShapedArray):
        # An operand's type as its kernel's module reads it (`terms.unplaced`, as a held hook body's): its
        # shape, dtype, weak type, memory space and layout, never the mesh around its launch (a worker's own
        # `('launch',)` and its program's `('fsdp', 'tensor')`: every grouped GEMM and split decode attention
        # keyed apart, lowered again on the tracing thread, row 17284), whose device its request keys once
        # (`_devices`). A launch reading its mesh states it apart (its request's own meshes).
        with terms.unplaced():
            typed = terms.plain_key(value, sized=True)
        if typed is None:
            raise TypeError("ShapedArray has process-local placement")
        return typed
    if isinstance(value, jax.sharding.Mesh | jax.sharding.AbstractMesh):
        if (key := terms.plain_key(value, sized=True)) is None:
            raise TypeError(f"{type(value).__name__} has process-local placement")
        return key
    return tuning.encoded(value)
