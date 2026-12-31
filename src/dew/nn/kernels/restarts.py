"""A program's trace kept for the next process that calls it (`Restart`): the program as JAX exports it
(`jax.export`: its StableHLO, its types, placements and effects), with the facts its trace read and the
launches its compiles refused, held in JAX's persistent compilation cache under its size limit, beside the
executables. A process that comes to the same call runs the exported program, tracing and rewriting nothing.

The process that traces a program compiles it through the exported call too, so the cache holds the executable
of the very module the next process lowers: compiled as traced, the first restart would compile it again. So
which programs are kept is said where each is made (`options.program`'s `restarted`), never by where or how
fast a call of it is traced: a call that took one form here and the other there would miss its executable."""

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import logging
import os
import types
import weakref
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, runtime_checkable

import filelock
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax._src import checkify, compilation_cache, compiler, distributed, mesh as mesh_lib
from jax.extend import core as jax_core
from jax.extend.backend import get_backend, get_default_device

from dew import _builds, _cache, _code, _facts, _records, _stated
from dew._coordination import PARTICIPANTS
from dew._facts import Facts
from dew._files import is_uri
from dew._pool import XLA_GPU_PLATFORMS
from dew._stated import HeldTraceback, Unestablished
from dew.nn.kernels import refusals
from dew.telemetry.compiles import Took

from . import generation, value_json

if TYPE_CHECKING:
    from .options import OuterProgram

_log = logging.getLogger("dew.kernels")

type Refusals = Sequence[tuple[str, Hashable, frozenset]]
"""Configs refused, each by its launch and with its kernels (`refusals.refusal_snapshot`)."""

_REFUSALS = f"{refusals.refusals_of.__module__}.{refusals.refusals_of.__qualname__}"
"""The fact a trace reads of a launch's refusals, which a record hands on where it holds (`Restart._held`)."""


@functools.cache
def _releases() -> list[_records.JSON] | None:
    """The build of JAX and the release of each package Dew runs on, whose code a trace runs beside Dew's own;
    None where JAX's code is no installed build's (`dew._builds.installation`), which nothing states."""
    if (installation := _builds.installation()) is None:
        return None
    held: list[_records.JSON] = [["jax", installation]]
    for name in sorted(_stated.dependencies()):
        try:
            held.append([name, importlib.metadata.version(name)])
        except importlib.metadata.PackageNotFoundError:
            # An extra's, not installed here.
            continue
    return held


def _digest(*parts: _records.JSON) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _parts(held: value_json.Rebuilt) -> tuple:
    """The tuple `held` is: a question or answer of a fact's as `_facts` holds it, or one a record holds."""
    assert isinstance(held, tuple)
    return held


def _asks(name: str, question: _records.JSON) -> Callable[[], Hashable]:
    """What asks the declared fact `name` (`_facts.traced_fact`) `question` again, as `_facts` holds it."""
    module, _, reader = name.rpartition(".")
    asked = getattr(importlib.import_module(module), reader).__wrapped__
    given, named = _parts(value_json.decoded(question))
    return lambda: _facts.stated(asked(*given, **dict(named)))


@runtime_checkable
class _Kept(Protocol):
    """Where JAX keeps its executables (its `CacheInterface`), as it is read and written here."""

    @property
    def path(self) -> os.PathLike[str]: ...

    def get(self, key: str) -> bytes | None: ...

    def replace(self, key: str, value: bytes) -> None: ...


def kept_here() -> _Kept | None:
    """Where JAX keeps its executables, None where it keeps none here, or lets none of them be replaced (its
    check of their contents, `jax_compilation_cache_check_contents`; a jax before Dew's 0.12.2.post41, which
    the machines whose pin is older run), as a process says once: its restarts trace again."""
    backend = get_backend()
    held = compilation_cache._get_cache(backend) if compilation_cache.is_cache_used(backend) else None
    if held is None or isinstance(held, _Kept):
        return held
    _told_unkept(type(held).__name__)
    return None


@functools.cache
def _told_unkept(cache: str) -> None:
    _log.warning("nothing is kept for a restart: JAX's compilation cache here (%s) replaces no entry in "
                 "place, which Dew's jax does from 0.12.2.post41", cache)


_UNRAISED: dict[tuple[int, ...], Exception] = {}
"""By the processes of a pool, the last failure of this one's cache in work they do together, which they are
still to raise together (`_failed`)."""

def _agreeing(processes: tuple[int, ...]) -> bool:
    """Whether `processes`, those a call runs over, agree their cache reads, as they do JAX's own
    (`jax_agree_cache_reads_between_hosts`): those of a call over several."""
    return (len(processes) > 1 and generation.assumption() is None
            and jax.config.jax_agree_cache_reads_between_hosts
            and distributed.global_state.client is not None)


def _failed(called: str, doing: str, failure: Exception, processes: tuple[int, ...]) -> None:
    """A cache that fails is JAX's to raise or warn of. Where the `processes` whose work it failed in agree
    their reads, one that raised alone would leave the rest waiting for its next vote: the next they cast
    raises it on every one (`Restart._agreed`)."""
    raises = compiler._should_raise_persistent_cache_error(failure)
    if raises and not _agreeing(processes):
        raise failure
    _log.warning("%s cannot be %s a restart: %s", called, doing, str(failure))
    if raises:
        # Without its frames, which hold the call's arguments, a server's weights among them.
        _UNRAISED[processes] = failure.with_traceback(None)


def _whole(held: bytes | None) -> bytes | None:
    """What `put_entry` framed as `held`; None where it is none, or a part of one, which a machine that
    stopped as it was written leaves."""
    digest, _, whole = (held or b"").partition(b"\n")
    return whole if hashlib.sha256(whole).hexdigest().encode() == digest else None


def entry(kept: _Kept | None, name: str, *, called: str, processes: tuple[int, ...] = ()) -> bytes | None:
    """What `put_entry` kept of `called`, the work of `processes` (this one's alone where it names none), by
    `name`; None for nothing."""
    if kept is None:
        return None
    try:
        return _whole(kept.get(name))
    except Exception as failure:
        _failed(called, "read for", failure, processes)
        return None


def put_entry(kept: _Kept | None, name: str, whole: bytes, *, called: str, processes: tuple[int, ...] = ()
              ) -> None:
    """Keep `whole`, what a restart reads of `called` (`entry`), in place of what is kept by it, which stays
    until `whole` is there: where the cache refuses it, as larger than itself, and where its write fails."""
    if kept is None:
        return
    try:
        _replace(kept, name, whole)
    except Exception as failure:
        _failed(called, "kept for", failure, processes)


def _replace(kept: _Kept, name: str, whole: bytes) -> None:
    kept.replace(name, hashlib.sha256(whole).hexdigest().encode() + b"\n" + whole)


def _alone(kept: _Kept) -> contextlib.AbstractContextManager:
    """A block that one process or thread is in at a time, of all that merge an entry of `kept`'s: under a
    lock file of its directory, which each user it is shared with may take. JAX locks a cache it bounds, each
    read and each write by itself, and no other. A bucket holds no lock file: of two that merge there at once,
    the last one's entry stands, and what it holds none of is traced and kept again."""
    where = os.fspath(kept.path)
    return contextlib.nullcontext() if is_uri(where) else filelock.FileLock(
        os.path.join(where, ".dew-restarts.lock"), mode=0o666)


def merge_entry(kept: _Kept | None, name: str, merged: Callable[[bytes | None], bytes | None], *, called: str,
                processes: tuple[int, ...] = ()) -> None:
    """Keep what `merged` makes of what is kept by `name` (`entry`, None for nothing) in its place, as
    `put_entry` does, or leave that where it makes None: no other merges between the read and the write
    (`_alone`), so none loses what another kept."""
    if kept is None:
        return
    try:
        with _alone(kept):
            if (whole := merged(_whole(kept.get(name)))) is not None:
                _replace(kept, name, whole)
    except Exception as failure:
        _failed(called, "kept for", failure, processes)


def _refused(launch: str) -> frozenset:
    """Each config `launch` is refused here, with its kernels (`refusals.refusals_of`)."""
    return inspect.unwrap(refusals.refusals_of)(launch)


def _configs(written: _records.JSON) -> frozenset:
    """`_refused`'s, as a record holds it."""
    held = value_json.decoded(written)
    assert isinstance(held, frozenset)
    return held


def _asked(reads: Facts) -> Iterator[tuple[str, Hashable, Hashable]]:
    """Each fact of `reads`, as a trace recorded it: its name, its question and its answer."""
    for key, (_, answer) in reads.items():
        name, question = _parts(key)
        yield name, question, answer


def _answered(name: str, answer: Hashable, processes: tuple[int, ...]) -> _records.JSON:
    """What the fact `name` answers, as each of the `processes` a program runs over states it, or one alone
    of itself."""
    return _stated.stated(answer, f"what {name} answers", installed=True, here=len(processes) == 1)


def facts_told(reads: Facts, processes: tuple[int, ...]) -> list[_records.JSON]:
    """The facts a trace of a program over `processes` `reads`, as a record holds them for another process to
    ask again (`moved_fact`), but the configs its launches were refused. TypeError or `Unestablished` where
    no record holds one, and where the trace read what no fact states (`_facts.reusable`)."""
    if not _facts.reusable(reads):
        raise Unestablished("its trace read what no fact states (a provider stating none of its dispatch)")
    return sorted(([name, value_json.encoded(question), _answered(name, answer, processes)]
                   for name, question, answer in _asked(reads) if name != _REFUSALS), key=json.dumps)


def moved_fact(processes: tuple[int, ...]
               ) -> Callable[[Iterable[tuple[str, _records.JSON, _records.JSON]]], str | None]:
    """The first fact a record of a program over `processes` holds (`facts_told`) that answers another way
    here than it did there, by its name, None where each holds; one asked by several records is asked once.
    `Unestablished` where one answers what no process states."""
    @functools.cache
    def answer(name: str, question: str) -> _records.JSON:
        return _answered(name, _asks(name, json.loads(question))(), processes)

    def moved(facts: Iterable[tuple[str, _records.JSON, _records.JSON]]) -> str | None:
        return next((name for name, question, answered in facts
                     if answer(name, json.dumps(question)) != answered), None)
    return moved


def _written(tree) -> _records.JSON:
    """`tree` (a `PyTreeDef`) as a record holds it: a leaf, None; an empty node of None, nothing; any other
    node, its class and static data (`value_json.encoded`) and its children."""
    if (node := tree.node_data()) is None:
        return None
    kind, static = node
    if kind is types.NoneType:
        return []
    return [value_json.encoded(kind), value_json.encoded(static),
            [_written(child) for child in tree.children()]]


def _rebuilt(written: _records.JSON):
    """The tree `_written` wrote."""
    if not written:
        return jax.tree.structure(0 if written is None else None)
    assert isinstance(written, list)
    kind, static, children = written
    assert isinstance(children, list)
    node = value_json.decoded(kind), value_json.decoded(static)
    return jax.tree_util.PyTreeDef.from_node_data_and_children(
        jax.tree_util.default_registry, node, [_rebuilt(child) for child in children])


def _filed(tree) -> _records.JSON:
    """`tree` written (`_written`), or TypeError where another process would rebuild another."""
    written = _written(tree)
    try:
        same = _rebuilt(written) == tree
    except ValueError as refused:
        raise TypeError(f"no file holds its results' tree: {refused}") from refused
    if not same:
        raise TypeError(f"no file holds its results' tree, {tree}")
    return written


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class _Checks:
    """A program's checks (a `checkify.Error`) as its record holds them: the flag, code and values of each
    kind of error, and as text which kinds they are and what each check says. The Python frames a check was
    raised from, which no file holds, are left out (`HeldTraceback`)."""

    held: tuple[list, list, list]
    said: str

    def tree_flatten(self):
        return (self.held,), self.said

    @classmethod
    def tree_unflatten(cls, said, children):
        (held,) = children
        return cls(held, said)

    @staticmethod
    def of(error: checkify.Error) -> "_Checks":
        kinds, checks = sorted(error._pred), []
        for code, tree in sorted(error._metadata.items()):
            check = tree.unflatten(range(tree.num_leaves))
            if type(check) is not checkify.FailedCheckError:
                raise TypeError(f"a {type(check).__name__}, whose text names the operation it met")
            checks.append([int(code), check.fmt_string, value_json.encoded((check.args, check.kwargs))])
        said = [[value_json.encoded((kind.error_type, kind.shape_dtypes)) for kind in kinds], checks]
        return _Checks(([error._pred[kind] for kind in kinds], [error._code[kind] for kind in kinds],
                        [error._payload[kind] for kind in kinds]), json.dumps(said))

    def error(self) -> checkify.Error:
        kinds, checks = json.loads(self.said)
        kinds = [checkify.ErrorEffect(*_parts(value_json.decoded(kind))) for kind in kinds]
        said = {}
        for code, text, values in checks:
            args, kwargs = _parts(value_json.decoded(values))
            check = checkify.FailedCheckError(HeldTraceback(()), text, *args, **kwargs)
            said[code] = jax.tree.structure(check)
        flags, codes, payloads = (dict(zip(kinds, part, strict=True)) for part in self.held)
        return checkify.Error(flags, codes, said, payloads)


def _checks_held(returned):
    """What a program `returned`, its checks as its record holds them (`_Checks`)."""
    return jax.tree.map(lambda each: _Checks.of(each) if isinstance(each, checkify.Error) else each, returned,
                        is_leaf=lambda each: isinstance(each, checkify.Error))


def _checks_read(held):
    """`_checks_held`'s as the program returns it."""
    return jax.tree.map(lambda each: each.error() if isinstance(each, _Checks) else each, held,
                        is_leaf=lambda each: isinstance(each, _Checks))


_APART = frozenset({"jax_compilation_cache_dir", "jax_cuda_visible_devices", "jax_rocm_visible_devices",
                    "jax_oneapi_visible_devices"})
"""JAX's settings no program reads and a run's processes may each hold their own of: where executables are
kept, and which devices a process sees, which a call's own placement states."""


def _context() -> list:
    """What a trace here reads of its thread (`options.trace_context`), as every process states it: every
    setting of JAX's but `_APART`, those it keys no trace on among them (a lowering reads some); the states
    JAX and Dew key a trace on, each by its name (`_cache.Carried.traced`), but the count of picks changed,
    which no other process shares (`tuning.picks_held` says which are held); a judge's; the mesh; the
    parameters' placement; and every context variable set, by its name. Those read only as facts are no
    part of it (`trace_context`'s `facts_apart`, `_cache.fact_contexts`): a record holds the facts its trace
    read for the next process to ask again (`facts_told`), so a program reading none of a server's
    workspace (`_cache.WORKSPACE`, its pool's room in each process) holds under every one."""
    from .options import trace_context

    _, mesh, placement, variables, *rest = trace_context(facts_apart=True)
    settings = {name: value for name, value in jax.config.values.items() if name not in _APART}
    return [settings, _cache.carried().traced(_cache.KERNEL_TUNES, *_cache.fact_contexts()), mesh,
            placement, [(variable.name, held) for variable, held in variables], rest]


def surroundings(devices: Sequence) -> str | None:
    """What a trace here reads past what its caller states, as every process states it: its thread's
    (`_context`), Dew's whole package, the releases it runs on, and the target its programs on `devices`
    derive for and the XLA flags deciding what they compute, read of this process's own of them
    (`generation.own_device`, `target_key`, `target_flags`; rows 21744, 21769, 21791); None where no
    statement names some of it."""
    if (releases := _releases()) is None:
        return None
    try:
        held = _stated.stated(_context(), "what a trace reads of its process", installed=True, own=False)
    except Unestablished as unstated:
        _log.info("what is traced here is traced again by each process: %s", str(unstated))
        return None
    own = generation.own_device(devices)
    return _digest(held, _code.whole_digest(), releases, generation.target_key(own),
                   " ".join(generation.target_flags(device=own)))


_ARGUMENTS: dict[tuple[int, bool], tuple[weakref.ref, _records.JSON]] = {}
"""Each static argument's statement (`_argument`) by its object's id, while the object lives."""


def _argument(held: _cache.Same, *, here: bool) -> _records.JSON:
    """A static argument stated, a module once while it lives: every step of a server hands its program the
    one model."""
    at = (id(held.value), here)
    if (kept := _ARGUMENTS.get(at)) is not None and kept[0]() is held.value:
        return kept[1]
    statement = _stated.stated(held.value, "a static argument", installed=True, own=False, here=here)
    if isinstance(held.value, nn.Module):
        _ARGUMENTS[at] = (weakref.ref(held.value, lambda _: _ARGUMENTS.pop(at, None)), statement)
    return statement


def _static(program: "OuterProgram", args: tuple, kwargs: dict, *, here: bool) -> _records.JSON:
    """A call's program and static arguments, stated."""
    numbers, *_ = program._arguments(args, kwargs)
    return _stated.stated([program, [_argument(_cache.Same(args[at]), here=here) for at in sorted(numbers)], {
        name: _argument(_cache.Same(value), here=here)
        for name, value in kwargs.items() if name in program.names}],
                          f"a call of {program.called}", installed=True, own=False, here=here)


def place(program: "OuterProgram", args: tuple, kwargs: dict, *, measured: bool) -> "Restart":
    """Where a call of `program` is kept for the next process, under what its trace is keyed by here
    (`OuterProgram.key_of`) and the code that traces it: Dew's whole package and the releases it runs on. A
    call on this process's own devices is one with another process's on its own, as each process of a run may
    serve by itself. Unnamed (`Restart.key`), and lowered as it is traced, where a value of the call's is the
    user's own code, or one no statement names; for one that a mesh over several places and nothing of its
    own does, which names no process it runs on; and where JAX reads a program's executables over several
    processes unagreed. Named and kept nowhere (`Restart.kept`) where JAX keeps no executables here either,
    in a run that `measured` the launches of its traces, and for another target than this process's own
    (`generation.assumption`: a build compiled ahead for it), which lowers through the export that target's
    process lowers, so the program a file hands it is the very module it looks for."""
    from .options import compiler_policy, unlaid

    _, dynamic, named = program._arguments(args, kwargs)
    leaves, structure = jax.tree.flatten((dynamic, named))
    # Where jit places an array no device commits, whichever holds it now.
    given = [None if isinstance(leaf, jax.Array) and not leaf.committed else getattr(leaf, "sharding", None)
             for leaf in leaves]
    devices = [device for held in jax.tree.leaves(
        [given, [unlaid(program.arguments.get(name)) for name in ("in_shardings", "out_shardings")]])
        if isinstance(held, jax.sharding.Sharding) for device in held.device_set]
    around = mesh_lib.get_concrete_mesh()
    unplaced = not devices and not around.empty and around.is_multi_process
    first = devices[0] if devices else get_default_device()
    # The device the key's target is this process's own of them, as each process's key reads its own.
    own = generation.own_device(devices or [first])
    processes = tuple(sorted({device.process_index for device in devices or [first]}))
    alone = len(processes) == 1
    alike: list[_records.JSON] = [program.called, *processes, *sorted({device.id for device in devices}), [
        [str(leaf.dtype), *leaf.shape] for leaf in map(jax.typeof, leaves)]]
    if not alone:
        with contextlib.suppress(Unestablished):
            alike.append(_static(program, args, kwargs, here=False))
    restart = Restart(program, args, kwargs, processes, _exported_on(first), _digest(alike))
    if unplaced or not (alone or _agreeing(processes)) or (releases := _releases()) is None:
        return restart
    try:
        call = _stated.stated(
            [_static(program, args, kwargs, here=alone), structure,
             [[jax.typeof(leaf), sharding] for leaf, sharding in zip(leaves, given, strict=True)],
             _context(), compiler_policy(program.options), () if alone else processes, first.device_kind],
            f"a call of {program.called}", installed=True, own=False, here=alone)
    except Unestablished as unstated:
        # Its text alone: a log that keeps its records would keep the failure's frames, and the call's arrays.
        _log.info("%s is traced again by each process: %s", program.called, str(unstated))
        return restart
    return dataclasses.replace(
        restart, kept=None if measured or generation.assumption() is not None else kept_here(),
        key=_digest(call, _code.whole_digest(), releases, generation.target_key(own),
                    " ".join(generation.target_flags(device=own))))


def _exported_on(device) -> str:
    """The platform JAX's export names `device`'s by: this process's own backend's as JAX exports it
    (`default_export_platform`), and a compile-only GPU's CUDA, the topology every one is
    (`generation.compile_only_gpus`), whose devices say `gpu`, a name JAX lowers for only where its backend
    is present."""
    if device.platform == jax.default_backend():
        return jax.export.default_export_platform()
    return "cuda" if device.platform in XLA_GPU_PLATFORMS else device.platform


class _Held(NamedTuple):
    """A program JAX exported, `written`, and what its record says of it (`Restart._keep`). One entry of the
    cache holds every one of a call (`within`, `beside`), which it evicts whole: no record outlives what
    finds it."""

    record: dict[str, Any]
    written: bytes

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.record, sort_keys=True).encode() + self.written).hexdigest()

    @classmethod
    def within(cls, whole: bytes | None) -> list["_Held"]:
        """Those an entry holds, `whole`, in their order; none where nothing is kept."""
        if whole is None:
            return []
        head, _, programs = whole.partition(b"\n")
        written = io.BytesIO(programs)
        return [cls(record, written.read(size)) for record, size in json.loads(head)]

    def beside(self, whole: bytes | None) -> bytes | None:
        """The entry `whole` with this one first, and without those it stands for; None where one there stands
        for it."""
        held: list[_Held] = [self]
        for each in self.within(whole):
            if each.stands_for(self):
                return None
            if not any(kept.stands_for(each) for kept in held):
                held.append(each)
        head = json.dumps([[each.record, len(each.written)] for each in held]).encode()
        return b"\n".join([head, b"".join(each.written for each in held)])

    def stands_for(self, other: "_Held") -> bool:
        """Whether it holds wherever `other` does (`Restart._held`): its facts the same, and each of its
        launches one of `other`'s, refused no config there that it was not here."""
        refused = dict(other.record["refused"])
        return self.record["facts"] == other.record["facts"] and all(
            launch in refused and _configs(refused[launch]) <= _configs(configs)
            for launch, configs in self.record["refused"])


@dataclasses.dataclass
class Restart:
    """One call of a program (`place`), `kept` where JAX keeps its executables, by `key`: in one entry
    (`name`), each program a process traced of it, with the questions its trace asked of the process and
    their answers (`_facts.traced_fact`). One with a key compiles through its export (`lowered`), kept or
    not: a file of programs made where JAX's cache was off (`dew.training.ahead.keeping`) holds the module a
    process beside a cache looks for. No function it hands JAX closes over it: JAX's caches keep those, and
    with it a server's weights past their release."""

    program: "OuterProgram"
    args: tuple
    kwargs: dict
    processes: tuple[int, ...]
    """The processes it runs over, which trace it together or not at all (`found`)."""
    platform: str
    """The platform its devices are, as JAX's export names it."""
    alike: str
    """What each of its processes names it by as they agree, whatever else each would key it by."""
    kept: _Kept | None = None
    key: str = ""
    kind: str = "program"
    """What is kept: the program a call runs, or the shapes of its results alone (`shapes`)."""
    exported: list[tuple[jax.stages.Lowered, jax.export.Exported, _records.JSON]] = dataclasses.field(
        default_factory=list)
    """Each lowering made here through an exported call (`lowered`), the program it calls and its results'
    tree."""
    made: Took | None = None
    """What making the program took the process that kept it, once read here (`found`)."""

    @property
    def name(self) -> str:
        """The entry of JAX's cache the call is kept in."""
        return f"dew-{self.kind}-{self.key}"

    @property
    def together(self) -> tuple[int, ...]:
        """The processes whose work the call is, which raise a failure of its cache together (`_failed`):
        those it runs over, or whose work the block it is in is (`within`). Outside one, a call on this
        process's own devices is its own, but shapes, which name no device, are the work of every process of
        the run, as a model loaded over its mesh reads them."""
        if len(self.processes) > 1:
            return self.processes
        return PARTICIPANTS.get() or (
            tuple(range(jax.process_count())) if self.kind == "shapes" else self.processes)

    def _held(self) -> _Held | None:
        """What is kept of the call where each fact its trace read answers here as it did there, and no
        launch of it is refused here a config it was not there; nothing in a block that collects what traces
        decide (`generation.routes`), which hears it of a trace alone."""
        if _cache.KERNEL_ROUTES.value:
            return None

        moved = moved_fact(self.processes)
        # Each program traced of the call, by the facts its trace read, the latest first.
        for held in _Held.within(entry(self.kept, self.name, called=self.program.called,
                                       processes=self.together)):
            try:
                if (moved(held.record["facts"]) is None
                        and all(_refused(launch) <= _configs(refused)
                                for launch, refused in held.record["refused"])):
                    return held
            except Unestablished as unstated:
                # A fact answers here what no process states: no record kept under another answer is this
                # one's.
                _log.info("%s is traced again by each process: %s", self.program.called, str(unstated))
        return None

    def _agreed(self, held: _Held | None) -> bool:
        """Whether each process of a program over several holds the one record this one does: JAX's own vote
        on such a program's cache read (`jax._src.compiler._Agreement`), each stating what it holds, or that
        it holds none (it measures, or its cache fails). Where one of them has no name for the call, none
        does: each lowers the program as it traced it, so all compile one module. Where the cache of one
        failed since their last vote in a way JAX raises (`_failed`), all of them raise: they vote again on
        that alone, once they are not all named, so no process waits for one that raised."""
        failure = _UNRAISED.pop(self.processes, None)
        state = distributed.global_state
        agreement = compiler._Agreement(
            state.client, state.process_id, self.processes, self.alike, compiler._occurrences)
        vote = agreement.holding(self.program.called, "trace", None if held is None else held.digest,
                                 "named" if self.key and failure is None else None, held is not None)
        if not vote.shared:
            if not agreement.holding(self.program.called, "trace-read", "read", None, failure is None).read:
                raise failure or RuntimeError(
                    f"another of processes {list(self.processes)} could not read what is kept of "
                    f"{self.program.called} for a restart, and raises it as JAX is asked to "
                    "(jax_raise_persistent_cache_errors)")
            self.kept, self.key = None, ""
        return vote.read

    def found(self) -> tuple[jax.stages.Lowered, tuple, Facts] | None:
        """The call's program as an earlier process traced it: lowered, the launches refused here, those its
        own were refused as it was traced among them, and the facts it read; None where none is kept, or
        where one of its processes holds another or none."""
        if (held := self.read()) is None:
            return None
        # Each config its own launches were refused as it was traced, of the same kernels on the same device.
        refusals.refuse([(launch, *entry) for launch, refused in held.record["refused"]
                         for entry in _configs(refused) - _refused(launch)])
        exported = jax.export.deserialize(bytearray(held.written))
        lowered = self._called(exported, _rebuilt(held.record["tree"]))
        _log.info("%s runs as an earlier process traced it", self.program.called)
        self.made = Took(*held.record["took"])
        asked = [*((name, question) for name, question, _ in held.record["facts"]),
                 *((_REFUSALS, value_json.encoded(((launch,), ()))) for launch, _ in held.record["refused"])]
        return lowered, refusals._snapshot(), {
            (name, value_json.decoded(question)): (_asks(name, question), _asks(name, question)())
            for name, question in asked}

    def read(self) -> _Held | None:
        """What is kept of the call, by every one of its processes alike; None where none is, or where one of
        them holds another or none."""
        held = self._held()
        return held if not _agreeing(self.processes) or self._agreed(held) else None

    def shapes[Tree](self, evaluated: Callable[[], Tree]) -> Tree:
        """The shapes `evaluated` states of the call's results, as an earlier process kept them where one did:
        an abstract evaluation, which traces as much as a program and compiles none."""
        kept = dataclasses.replace(self, kind="shapes")
        if (held := kept._held()) is not None:
            return _rebuilt(held.record["tree"]).unflatten(
                [jax.ShapeDtypeStruct(shape, jnp.dtype(dtype), weak_type=weak)
                 for shape, dtype, weak in held.record["types"]])
        with _facts.recording() as reads:
            shapes = evaluated()
        leaves, tree = jax.tree.flatten(shapes)
        if all(isinstance(leaf.dtype, np.dtype) for leaf in leaves):
            # No launch's refused configs change what a program returns.
            kept._keep((), reads, lambda: _filed(tree), b"", types=[
                [[*leaf.shape], str(leaf.dtype), leaf.weak_type] for leaf in leaves])
        return shapes

    def lowered(self, traced: jax.stages.Traced) -> jax.stages.Lowered:
        """`traced`, this call's trace, lowered through the program the next process calls; as it is where the
        call has no name (`key`), or JAX exports no such program or would write a result without what its type
        says of a Python scalar's (`weak_type`)."""
        # Made here, whatever an earlier process's program it was to run in place of took.
        self.made = None
        if not self.key or any(leaf.weak_type for leaf in jax.tree.leaves(traced.out_info)):
            return traced.lower()
        outputs, split = jax.tree.structure(traced.out_info), self.program._arguments
        run = jax_core.jaxpr_as_fun(traced.jaxpr)

        def program(*args, **kwargs):
            _, dynamic, named = split(args, kwargs)
            return jax.tree.leaves(_checks_held(outputs.unflatten(run(*jax.tree.leaves((dynamic, named))))))

        try:
            tree = jax.tree.structure(_checks_held(outputs.unflatten(range(outputs.num_leaves))))
            filed = _filed(tree)
            # Its kernels' custom calls are this release's own, which the key holds.
            unchecked = [jax.export.DisabledSafetyCheck.custom_call("ALL")]
            exported = jax.export.export(
                self.program.jitted(program, exported=True), platforms=(self.platform,),
                disabled_checks=unchecked)(*self.args, **self.kwargs)
            # Its arguments by their places alone: the next process holds their tree.
            exported = dataclasses.replace(
                exported, in_tree=jax.tree.structure(((0,) * exported.in_tree.num_leaves, {})))
            # Called as the next process reads it, so both lower one module.
            exported = jax.export.deserialize(exported.serialize())
        except (NotImplementedError, TypeError) as unwritten:
            _log.info("%s is traced again by each process: %s", self.program.called, str(unwritten))
            return traced.lower()
        self.exported.append((self._called(exported, tree), exported, filed))
        return self.exported[-1][0]

    def keep(self, accepted: jax.stages.Lowered, refused: Refusals, reads: Facts, took: Took) -> None:
        """Keep the program `accepted` calls, the lowering its compile took, for the next process, with the
        facts its trace `reads`, of the launches `refused` as it was traced, its own, and what making it
        `took` (`dew.telemetry.compiles.made`)."""
        for lowered, exported, tree in self.exported:
            if lowered is accepted:
                self._keep(refused, reads, lambda tree=tree: tree, bytes(exported.serialize()), took=took)

    def _keep(self, refused: Refusals, reads: Facts, tree: Callable[[], _records.JSON], written: bytes, *,
              types: Sequence[_records.JSON] = (), took: Sequence[float] = ()) -> None:
        """Keep what a trace of the call's that `reads` under `refused` made: its results' `tree` and the
        program `written`, with what making it `took`, or their `types` alone."""
        # The first process doing this work writes it. The pool's coordinator may own no device here.
        if self.kept is None or jax.process_index() != self.together[0]:
            return
        try:
            told = facts_told(reads, self.processes)
            launches = sorted(_parts(question)[0][0] for name, question, _ in _asked(reads)
                              if name == _REFUSALS)
            record = {"facts": told, "refused": [
                [launch, value_json.encoded(frozenset((config, kernels) for of, config, kernels in refused
                                                  if of == launch))] for launch in launches],
                      "tree": tree(), "types": [*types], "took": [*took]}
        except (TypeError, Unestablished) as unstated:
            _log.info("%s is traced again by each process: %s", self.program.called, str(unstated))
            return
        # As the next process reads it: a tuple a list.
        made = _Held(json.loads(json.dumps(record)), written)
        merge_entry(self.kept, self.name, made.beside, called=self.program.called, processes=self.together)

    def _called(self, exported: jax.export.Exported, tree) -> jax.stages.Lowered:
        """The call lowered through `exported`, whose results are `tree`'s leaves, under the program's own
        jit's arguments: its static arguments, the buffers it gives, its layouts and placements, its compiler
        options."""
        split = self.program._arguments

        def called(*args, **kwargs):
            _, dynamic, named = split(args, kwargs)
            return _checks_read(tree.unflatten(exported.call(*jax.tree.leaves((dynamic, named)))))

        return self.program.jitted(
            called, gpu=self.platform in XLA_GPU_PLATFORMS
        ).lower(*self.args, **self.kwargs)
