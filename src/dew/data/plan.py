"""Execution identities and the order a saved record count names."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import platform
import re
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import jax
import numpy as np

from dew import _checkout, _sources
from dew._canonical import Graph, canonical, parts
from dew._hashing import array_header
from dew._position import PER_SHARE, STAGES, PlanChanged, unplaced
from dew._records import (
    ADDED,
    JSON,
    MOVED_PATHS,
    earlier_described_fields,
    earlier_spelled,
    json_value,
    listed,
    record,
)
from dew._stated import Unestablished, stated
from dew.data.compilation import checkout_now
from dew.data.sources.codec import content_fingerprint

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.batch import Batch
    from dew.data.pipeline import HostStep, Stage

_RESUMED = ("resume with the Dew that wrote it, or go on from its weights as a new run that reads its data "
            "afresh: `--pretrained <run directory>` on the command line or in run.json, or its state "
            "restored (`Checkpoints.restore`) and given to `fit(state=)`")
"""How a run whose saved data position this Dew cannot read goes on: every such refusal names both routes
(row 3534)."""

RELAXED = "--trainer.data-resume relaxed continues from the checkpoint with a fresh data read"
REBUILD = "build its chain as it was"
RECORD = "resume it from its record, which holds the chain it read (`dew train <run directory>/run.json`)"
SCHEDULE = "read its mix unseeded, in the schedule it saved (`mix(..., seed=None)`)"
"""The routes a run whose chain changed since it saved its position takes (`PlanOrderChanged.routes`):
built as it was; resumed from a record that holds its chain (`RunConfig.train` names it where the saved
run's record does); a mix saved before its order was seeded read in that schedule (rows 3870, 3881), which
a layer above spells as its own API reads it (`PlanOrderChanged.routed`, a decision mixture's)."""


def _absent(value: JSON | None) -> str:
    return "absent" if value is None else repr(value)


DataResume = Literal["relaxed", "exact"]
"""How a resume treats its data (`dew.training.TrainerConfig.data_resume`, docs/design/data.md): relaxed
reads on at the saved position where the plan makes the same rows, a source or step of no identity taken as
unchanged, and starts the data again where it differs, naming what differs (`PlanChanged`); exact refuses
any difference, and a source or step it cannot check."""


def _former_steps(raw: Mapping[str, object], saved: Mapping[str, object]) -> list[tuple[str, str, str]]:
    """Name, normalized config and prior config, in the order the saved manifest attests."""
    before, after = (record(plan["manifest"], "saved manifest") for plan in (raw, saved))
    entries = [(str(b["name"]), str(b["config"]), str(a["config"])) for field in ("ran", "steps")
               for a, b in zip(_identities(before.get(field, [])),
                               _identities(after.get(field, [])), strict=True)]
    changed = {(n, config) for n, config, old in entries if config != old and "jax.numpy." in old}
    return [entry for entry in entries if entry[:2] in changed]


def _former_member(member: Mapping[str, object], digest: str,
                   spellings: Sequence[tuple[str, str, str]]) -> bool:
    """Verify the complete live member at spellings attested in the saved manifest's order."""
    steps = _identities(member["steps"])
    named = {(name, config) for name, config, _ in spellings}
    places = [(i, str(s["name"]), str(s["config"])) for i, s in enumerate(steps)
              if (str(s["name"]), str(s["config"])) in named]
    if not places:
        return False
    # Equal canonical steps can have different historical spellings, within or between members.
    # Check only sequences seen in the manifest, never a product of hypothetical substitutions.
    for start in range(len(spellings) - len(places) + 1):
        old = spellings[start:start + len(places)]
        if all((name, config) == pair[:2] for (_, name, config), pair in zip(places, old, strict=True)):
            for (i, _, _), (_, _, written) in zip(places, old, strict=True):
                steps[i]["config"] = written
            if described_fingerprint({**member, "steps": steps}) == digest:
                return True
    return False


def _dtype_class(named: str) -> dict[str, JSON] | None:
    """Dtype of an exported JAX scalar class; ordinary classes carrying a dtype remain classes."""
    if named.startswith("jax.numpy."):
        scalar = vars(jax.numpy).get(named.removeprefix("jax.numpy."))
        dtype = getattr(scalar, "dtype", None)
        if isinstance(scalar, type(jax.numpy.float32)) and isinstance(dtype, np.dtype):
            return {"dtype": str(dtype)}
    return None


def _earlier_fields(value: JSON, made: Mapping[int, int] = types.MappingProxyType({})) -> JSON:
    return earlier_described_fields(value, scalar_class=("jax.numpy.", _dtype_class), spelled=MOVED_PATHS.get,
                                    made=made)


def _read_saved(saved: Mapping[str, object],
                made: Mapping[int, int] = types.MappingProxyType({})) -> Mapping[str, object]:
    """A saved data plan in the shapes Dew describes now: its classes by the paths they have now
    (`MOVED_PATHS`, row 5996), their descriptions without the fields their classes lost since
    (`earlier_described_fields`, row 11938)."""
    return record(_earlier_fields(json_value(saved, "saved data plan"), made), "saved data plan")


class PlanOrderChanged(PlanChanged):
    """A saved data position's plan whose order is not the chain's now: each path of the order `changed`
    (`selection_seed`, `phases[1].selection_seed`), its saved value and its value now (None where one holds
    none), and the `routes` its run goes on by (`REBUILD`, `RECORD`, `SCHEDULE`), a mix saved unseeded and
    seeded now, nothing else changed, naming `SCHEDULE`."""

    def __init__(self, changed: Mapping[str, tuple[JSON | None, JSON | None]], routes: tuple[str, ...]):
        self.changed, self.routes = dict(changed), routes
        keys = "; ".join(f"{key}: {_absent(before)} -> {_absent(now)}"
                         for key, (before, now) in changed.items())
        super().__init__(tuple(f"order.{key}" for key in changed),
                         f"saved data plan order changed ({keys}); {', or '.join(routes)}; {RELAXED}")

    @classmethod
    def between(cls, saved: Mapping[str, object], now: Mapping[str, object]) -> PlanOrderChanged:
        """The refusal of a position saved under order `saved`, read under `now`, as the check compares
        them (`unplaced`, `Plan.check`): each path whose value differs, a mix's corpora, a phase's and a
        mix of mixes' members by their places (row 3914)."""
        changed = dict(_differing(unplaced(json_value(saved, "saved order")),
                                  unplaced(json_value(now, "order"))))
        # Mixes saved unseeded and seeded now, and nothing else, read as they were saved unseeded again;
        # another seed, or a seed beside another change, as built.
        unseeded = bool(changed) and all(path.rpartition(".")[2] == "selection_seed" and before is None
                                         for path, (before, _) in changed.items())
        return cls(changed, (*((SCHEDULE,) if unseeded else ()), REBUILD))

    def routed(self, *, recorded: bool, unseeded: str = SCHEDULE) -> PlanOrderChanged:
        """This refusal with the record route first where the saved run's record holds its chain, and the
        schedule's route as the run's own layer spells it (`unseeded`)."""
        routes = tuple(unseeded if route == SCHEDULE else route for route in self.routes)
        return PlanOrderChanged(self.changed, ((RECORD,) if recorded else ()) + routes)

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.changed, self.routes)


def _differing(saved: dict[str, JSON] | list[JSON] | str | int | float | bool | None,
               now: dict[str, JSON] | list[JSON] | str | int | float | bool | None,
               path: str = "") -> Iterator[tuple[str, tuple[JSON, JSON]]]:
    """Each path at which `now` differs from `saved`, with both values there (None where one holds none):
    into the records and lists of equal length both hold, a record's field by its name and a list's entry
    by its place."""
    if isinstance(saved, dict) and isinstance(now, dict):
        for name in sorted(set(saved) | set(now)):
            yield from _differing(saved.get(name), now.get(name), f"{path}.{name}" if path else name)
    elif isinstance(saved, list) and isinstance(now, list) and len(saved) == len(now):
        for index, (before, after) in enumerate(zip(saved, now, strict=True)):
            yield from _differing(before, after, f"{path}[{index}]")
    elif saved != now:
        yield path, (saved, now)


def _canonical(value: JSON | Mapping[str, object]) -> bytes:
    return _written(json_value(value, "data plan")).encode()


def _written(value: JSON) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Digest(Protocol):
    """A running hash, as `hashlib`'s are."""

    def update(self, chunk: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


def array_digest(dtype: np.dtype, shape: Sequence[int]) -> Digest:
    """The digest an array of `dtype` and `shape` is fingerprinted by, its header taken
    (`dew._hashing.array_header`, which tells apart dtypes of one byte layout): its elements' bytes
    follow in C order, whole (`fingerprint`) or page by page as a published plan writes them
    (`generation._write_plan`), to the same hash."""
    return hashlib.sha256(array_header(dtype, shape))


def fingerprint(value: JSON | Mapping[str, object] | np.ndarray) -> str:
    """Hash order metadata, including an array's shape and dtype."""
    if isinstance(value, np.ndarray):
        digest = array_digest(value.dtype, value.shape)
        if value.dtype.hasobject:
            digest.update(_canonical(value.tolist()))
        else:
            digest.update(np.ascontiguousarray(value).tobytes())
        return digest.hexdigest()
    return hashlib.sha256(_canonical(value)).hexdigest()


def described_fingerprint(value: JSON | Mapping[str, object]) -> str:
    """`fingerprint` of `value`, a mix member's record, each moved class its typed parts name by the path an
    earlier Dew wrote (`dew._records.earlier_spelled`), so a digest a position saved before it moved is this
    one (a member's record holds no tokenizer part, its steps' dependencies spelled either way); its stores'
    own facts as they are (`dew._records.STORE_FACTS`)."""
    return fingerprint(earlier_spelled(json_value(value, "data plan"), tokenizers=False))


_TOKENIZERS_EARLIER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "dew.data.plan._TOKENIZERS_EARLIER", default=False)
"""Whether a plan's digests of its parts (`Plan.parts`) spell each moved tokenizer class as an earlier Dew
wrote it (`tokenizers_as_earlier`); as it is otherwise."""


@contextlib.contextmanager
def tokenizers_as_earlier() -> Iterator[None]:
    """A plan's digests within spelling its moved tokenizers' classes by the paths they had before they
    moved: the form a position saved before then holds, where one saved since holds them as they are, the
    form Dew writes. A finished phase's identity a position saved (`StepPhases`), its manifest's tokenizers'
    digest among its parts, is the plan's in either form (`published`; row 17465: a tokenizer's digest read
    in the first form alone refused a position saved in the second)."""
    token = _TOKENIZERS_EARLIER.set(True)
    try:
        yield
    finally:
        _TOKENIZERS_EARLIER.reset(token)


def tokenizers_in_force() -> bool:
    """Whether the published form in force spells moved tokenizers as before they moved
    (`tokenizers_as_earlier`)."""
    return _TOKENIZERS_EARLIER.get()


PUBLISHED_FORMS: tuple[Callable[[], contextlib.AbstractContextManager[None]], ...] = (
    contextlib.nullcontext, tokenizers_as_earlier)
"""Each form a saved plan's digests were published in, the one Dew writes first (`tokenizers_as_earlier`)."""


def published[T](computed: Callable[[], T]) -> Iterator[T]:
    """`computed()`, a plan's digests or what holds them, in each form they were published in
    (`PUBLISHED_FORMS`), the one Dew writes first, each computed as it is asked: what a saved digest is
    compared with, an earlier form computed only where none before it matched."""
    for form in PUBLISHED_FORMS:
        with form():
            value = computed()
        yield value


def identified(value: dict[str, JSON] | list[JSON] | str | int | float | bool | None) -> bool:
    """Whether a source snapshot states the content of every store in it: a store that holds no
    version of its own (a Grain dataset, an iterator, a torch dataset) states it by the name it was
    given, and one given none can't say a later run reads the same records."""
    if isinstance(value, dict):
        identity = value.get("identity")
        if value.get("identity_required") is True and not (isinstance(identity, str) and identity):
            return False
        return all(identified(child) for child in value.values())
    if isinstance(value, list):
        return all(identified(child) for child in value)
    return True


def callable_name(step: Callable[..., Batch]) -> str:
    """`step`'s qualified name, `module.qualname`: a function's or a bound method's own, else its
    type's, as a batch encoder names the reader it runs. A step's identity (`StepIdentity.of`) names
    a bound method by its type, as plans have always written it; only a function is named by its
    own name there."""
    kind = step if inspect.isfunction(step) or inspect.ismethod(step) else type(step)
    return f"{kind.__module__}.{kind.__qualname__}"


def reader_name(reader: Callable[..., Batch], declared: str | None) -> str | None:
    """What the reader a batch encoder runs computes, as the encoder's identity states it: `declared`
    where the encoder is given it, else a module function's qualified name (`callable_name`), or a
    configured object's method's, whose object's dependencies the encoder's identity records
    (`_dependencies`). Any other reader, a partial, a lambda, a function defined in another, another
    object's method or callable, computes what its binding says, which no name holds: None, an encoder
    of it a step of no stable identity (`StepIdentity.of`), which trains as any step does and which an
    exact resume or a cache refuses until the encoder is given what it computes (`declared`)."""
    if declared is not None:
        return declared
    named = inspect.isfunction(reader) and "<" not in reader.__qualname__
    if named or (inspect.ismethod(reader) and isinstance(reader.__self__, _Dependencies)):
        return callable_name(reader)
    return None


@dataclasses.dataclass(frozen=True)
class StepIdentity:
    """What a step computes (`semantic`), and the bytes of each external
    module its code comes from (`modules`): its own, then those of the
    factory that configured it. `code` places among `modules` those of a
    function outside Dew that declares no identity, which state nothing of
    what it computes but its code (`Plan.check`); no record holds it."""

    name: str
    config: str
    exact: bool
    modules: tuple[str, ...] = ()
    declared: str | None = None
    dependencies: Mapping[str, object] = dataclasses.field(default_factory=dict)
    code: tuple[int, ...] = ()
    held: tuple[str, ...] = ()
    """The digests of the code of each external callable object it runs that declares no identity, its own
    and its fields' (`_held_code`, `_code_digest`), which `Manifest.code` compares beside `code`'s; no
    record holds it."""

    @classmethod
    def of(cls, step: object, identity: str | None = None, *, cache: bool = False) -> StepIdentity:
        """`step`'s identity, refused where a cache keys it (`cache`) and
        cannot (`keyable`): its configuration described once, field by field (`structured`)."""
        function = inspect.isfunction(step)
        kind = step if function else type(step)
        module = kind.__module__
        name = f"{module}.{kind.__qualname__}"
        frozen = _sources.generated_instance(step)
        # A step that declares its identity and states none (a batch encoder of a reader no name holds,
        # `reader_name`) computes what no record holds.
        owner = step if not identity and isinstance(step, _DeclaredIdentity) else None
        declared = identity or (owner.identity if owner is not None else None)
        config = declared or (repr(step) if frozen else name)
        # A function made inside another is its code and reads (`dew._stated.stated`); a class made inside one
        # stays refused there.
        unstable = any(marker in name or marker in config for marker in ("<lambda>", " at 0x"))
        # Every external step that declares no identity is held by its code: the files of the external
        # code it runs, its own class's or function's and every function its fields hold (`_held_code`); a
        # part that runs code no file holds (a partial, a callable that is no dataclass, a lambda) leaves it
        # inexact, which an exact resume refuses (data.md §10).
        held, holdable = ([], True) if declared else _held_code(step, set())
        # Each held class or function, a function step itself among them, by the code its methods or body
        # reach (`_code_digest`), where that reaches what no statement holds (`Unestablished`) leaving the
        # step inexact.
        reached = [_code_digest(holder) for holder in dict.fromkeys(held)]
        digests = [digest for digest in reached if isinstance(digest, str)]
        holdable = holdable and len(digests) == len(reached)
        exact = bool(declared) or (not (identity is None and owner is not None) and not unstable and holdable
                                   and (frozen or function))
        external = not module.startswith("dew.")
        path = (_sources.source_file(kind) if external and module != "builtins"
                and not inspect.isbuiltin(step) else None)
        modules = (hashlib.sha256(path.read_bytes()).hexdigest(),) if path is not None else ()
        dependencies = (step.dependencies() if isinstance(step, _Dependencies) else
                        _dependencies(step) if frozen else {})
        if frozen:
            # A generated instance (a dataclass's, an attrs class's) by its fields, never its repr, which
            # elides a long array's middle.
            config = json.dumps(structured(step), sort_keys=True)
        else:
            config = re.sub(r" at 0x[0-9a-fA-F]+", "", config)
        code = (0,) if function and declared is None and modules else ()
        named = cls(name, config, exact, modules, declared, dependencies, code,
                    tuple(digests))
        if cache and not named.keyable(function=function, external=external):
            raise ValueError(f"cache prefix step {name} needs identity='name@version'")
        return named

    def record(self) -> dict[str, JSON]:
        """The identity as a manifest records it: every field but `code`, which its modules' places say."""
        return {field.name: json_value(getattr(self, field.name), field.name)
                for field in dataclasses.fields(self) if field.name not in ("code", "held")}

    def composed(self, factory: StepIdentity, config: str) -> StepIdentity:
        """This step's identity as the `Configured` stage `factory` resolved it, under `config`: the
        factory's modules after its own, and their places of code (`code`) with them."""
        return dataclasses.replace(
            self, config=config, modules=(*self.modules, *factory.modules),
            code=(*self.code, *(len(self.modules) + place for place in factory.code)),
            held=(*self.held, *factory.held))

    def keyable(self, *, function: bool, external: bool) -> bool:
        """Whether a cache can key what the step computes: a stable identity,
        declared wherever the step is a function or its code is outside Dew,
        which Dew's revision does not name."""
        return self.exact and not ((external or function) and self.declared is None)

    def semantic(self) -> dict[str, JSON]:
        """What the step computes, on any host: its identity without its
        modules' bytes, which only a manifest's environment records."""
        return {name: value for name, value in self.record().items() if name != "modules"}


def _code_digest(holder: Callable | type) -> str | Unestablished:
    """The digest of the code `holder`, a function or a class of the user's (`_held`), runs, as the one
    statement of a user's code states it (`dew._stated.stated`, which a traced program's identity reads
    too): its body, or its methods and its bases' (an inherited `__call__` among them), with what they read,
    so a helper they call that changes changes it, and an edit to its module that nothing reached touches
    leaves it as it was (row 5862); where that reaches a value no statement holds, the refusal
    (`Unestablished`)."""
    try:
        reached = stated(holder, f"the data step code {holder.__module__}.{holder.__qualname__}")
    except Unestablished as refusal:
        return refusal
    return hashlib.sha256(json.dumps(reached, sort_keys=True).encode()).hexdigest()


def _held(holder: Callable | type) -> tuple[list[Callable | type], bool]:
    """`holder`, a function or a class a step runs, as `_held_code` holds it: by its own code where it is the
    user's (`dew._sources.own_source`), by nothing where Dew's, the standard library's or an installed
    distribution's (the environment versions it), and refused where it is the user's with no file to hold
    (a notebook's, a REPL's)."""
    module = holder.__module__
    if module.startswith("dew.") or module == "builtins":
        return [], True
    if module != "__main__" and not _sources.own_source(module):
        return [], True
    return ([holder], True) if _sources.source_file(holder) is not None else ([], False)


def _held_code(value, seen: set[int]) -> tuple[list[Callable | type], bool]:
    """The user's code `value`, a step or a part of one, runs where it declares no identity, each function or
    class whose code it is (`_held`, `_code_digest`), and whether every part of it that runs code is held
    so: a function, a class a field holds (which the step calls), a dataclass by its own class and its
    fields, a bound method by its function and its object, a `functools.partial` by its function and
    arguments, a wrapped function by what it wraps, a container by its entries. A lambda, and an object of
    the user's own class that is no dataclass, callable or not, whose state no description holds, are not
    (`StepIdentity`'s rule: every external step is held by its code, declares an identity or is refused)."""
    if id(value) in seen or inspect.isbuiltin(value):
        return [], True
    seen.add(id(value))
    if isinstance(value, _DeclaredIdentity) and value.identity:
        return [], True
    if isinstance(value, type):
        return _held(value)
    if inspect.isfunction(value):
        if "<lambda>" in value.__qualname__:
            return [], False
        # A function made inside another is what its code closes over, whosever module made it: held by its
        # statement, its cells among it (`_code_digest`, `dew._stated.stated`), where a library's or Dew's,
        # held by nothing as its environment versions it, would state no closure.
        return ([value], True) if "<locals>" in value.__qualname__ else _held(value)
    if inspect.ismethod(value):
        function, held = _held_code(value.__func__, seen)
        owner, also = _held_code(value.__self__, seen)
        return [*function, *owner], held and also
    if _sources.generated_instance(value):
        # A dataclass's or an attrs class's instance (`dew._sources.generated`), its fields' code with its
        # class's.
        files, holdable = _held(type(value))
        for name in _sources.field_names(type(value)):
            more, held = _held_code(getattr(value, name, None), seen)
            files, holdable = [*files, *more], holdable and held
        return files, holdable
    if isinstance(value, _Dependencies | Enum):
        # A configured object a step calls (a tokenizer) is what its dependencies state, an enum member
        # by its name (`structured`).
        return [], True
    if isinstance(value, functools.partial):
        found = [_held_code(part, seen) for part in (value.func, value.args, value.keywords)]
        return [place for files, _ in found for place in files], all(held for _, held in found)
    if isinstance(value, list | tuple | Mapping):
        entries = value.values() if isinstance(value, Mapping) else value
        found = [_held_code(entry, seen) for entry in entries]
        return [place for files, _ in found for place in files], all(held for _, held in found)
    if isinstance(value, _sources.Wrapping):
        # A wrapped function (`jax.jit`'s, `functools.wraps`') runs the code it wraps.
        return _held_code(value.__wrapped__, seen)
    files, holdable = _held(type(value))
    # An object of the user's own class that is no dataclass: its rows follow state no description holds.
    return [], not files and holdable


@runtime_checkable
class _DeclaredIdentity(Protocol):
    identity: str | None


@runtime_checkable
class _Dependencies(Protocol):
    def dependencies(self) -> Mapping[str, object]: ...


def _dependencies(step) -> Mapping[str, object]:
    """What the configured objects a generated step's fields hold compute from (`dependencies`), by field."""
    dependencies: dict[str, Mapping[str, object]] = {}
    for name in _sources.field_names(type(step)):
        value = getattr(step, name, None)
        # A step that calls a configured object's method (`InputSpec.tokenize`) computes what that
        # object's configuration says.
        if inspect.ismethod(value):
            value = value.__self__
        if isinstance(value, _Dependencies):
            dependencies[name] = value.dependencies()
        elif _sources.generated_instance(value):
            nested = _dependencies(value)
            if nested:
                dependencies[name] = nested
    return dependencies


BALANCE_SHARES = "balance_shares"
"""The derived fact a read balancing among microbatches (`WorkBalance.split`) states the count of shares it
was read over by, as its order deals a step's rows by share (`dew.data.compile._training_plan`; row 17560):
a plan states it since; a position a Dew saved before states it where the checkpoint holding it does
(`dew.data.balance.shares_held`) or a share's topology, and is refused where nothing does (`Plan.check`)."""

RAMP_STEPS = "ramp_steps"
"""The derived fact a training read whose balance deals by no rule states the steps its batch ramp takes by,
each its batch from a record (`dew.data.compile._training_plan`; row 17581); a read of no ramp states none. A
position saved under no ramp resumes under one only as the plan's change, and one a Dew saved before plans
stated it, whose ramp nothing it holds states, alike: its steps unproven, a relaxed resume starts the data
again and an exact one is refused (`Plan.check`; row 17581's review: an 8-to-32 ramp's position at record 8
resumed under 8, 16, 24 and 32)."""

RAMP_STATED = "ramp_stated"
"""Marker written on a current training plan record (`Plan.record`, `dew.data.compile._training_plan`) to
distinguish a known-unramped cursor (absent `RAMP_STEPS` because `batch_ramp=None`) from a legacy
pre-`RAMP_STEPS` cursor with unknown ramp provenance, without affecting `Plan.parts()` or `Plan.identity()`
(row 17941)."""

IDENTITY = "structured"
"""The `identity` rule a plan records (`StepIdentity`, `structured`): each step's configuration described by
its structure; a behaviour change of it is a new value (docs/design/data.md, the rules)."""


def structured(value) -> JSON:
    """`value`, a step or any part of one, described by its structure, the one description a plan records:
    a dataclass or attrs instance by its class and each field that decides its equality
    (`_sources.decides`: all but `compare=False` or `eq=False`, an added one where set,
    `dew._records.ADDED`), whatever it computes from beside (`dependencies`, which its
    identity records apart), another configured object by what it computes, a container entry by entry (a
    mapping's in its order), an array by its fingerprint, a callable by its own identity (`StepIdentity`), a
    scalar as JSON holds it, and anything else by its text, without addresses. Each part is described once,
    and one met again, within itself too, is a reference to the first (`dew._canonical.canonical`)."""
    walk = _Described()
    return canonical(walk.of(value), walk.graph)


_SHARES_UNSTATED: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "dew.data.plan._SHARES_UNSTATED", default=None)
"""The count of shares a plan describes itself without (`shares_unstated`), None for none."""


@contextlib.contextmanager
def shares_unstated(count: int | None):
    """Within, a plan states its identity (`Plan.identity`) as a Dew before plans stated a balance's count of
    shares stated it: its derived facts without `BALANCE_SHARES` where that count is `count`, the count a
    checkpoint proves its position was read over (`dew.data.balance.shares_held`), and with it where it is
    another, so only that count reads alike (row 17627); None, as this Dew states it."""
    token = _SHARES_UNSTATED.set(None if count is None else str(count))
    try:
        yield
    finally:
        _SHARES_UNSTATED.reset(token)


def shares_unstated_in_force() -> str | None:
    """The count of shares plans describe themselves without now (`shares_unstated`), None for none."""
    return _SHARES_UNSTATED.get()


def _stated_fields(value) -> list[str]:
    """The fields of `value`, a generated class's instance, its description states: every field its instances
    hold (`_sources.instance_fields`, a base's for an undecorated subclass) that decides their equality
    (`_sources.decides`: all but `compare=False`, attrs' `eq=False`), an added one where set
    (`dew._records.ADDED`)."""
    return [field.name for field in _sources.instance_fields(type(value))
            if _sources.decides(field) and not (_added(field) and getattr(value, field.name, None)
                                                == field.default)]


def _added(field: _sources.GeneratedField) -> bool:
    """Whether `field` was added to its class after records of it were written (`dew._records.ADDED`), so
    an identity states it only where it is set, an earlier identity unchanged."""
    metadata = dict(field.parts).get("metadata")
    return isinstance(metadata, Mapping) and bool(metadata.get(ADDED))


def by_content(value) -> bool:
    """Whether `structured`'s description of `value` is its alone, so an equal description shows a later
    run reads the same value (row 5754): every part described by content and no two values of one
    description, not a part described by its text, a function that declares no identity a cache keys
    (`StepIdentity.keyable`), a list (described as a tuple is), a mapping keyed by other than text, or a
    NumPy scalar (described as its Python value is)."""
    walk = _Described()
    return walk.by_content(walk.of(value))


class _Described:
    """One description's graph (`structured`, `by_content`): each value a node once
    (`dew._canonical.Graph`), however many parts reach it, and whether each node is described by its own
    content (its parts aside, which are nodes of their own)."""

    def __init__(self) -> None:
        self.graph = Graph()
        self.own: list[bool] = []

    def of(self, value) -> JSON:
        """`value`'s description: a scalar's itself, any other value's its node."""
        if value is None or type(value) in (bool, int, str, float):
            return _described(self, value)[0]

        def made() -> JSON:
            number = len(self.own)
            self.own.append(True)
            described, self.own[number] = _described(self, value)
            return described

        return self.graph.node(id(value), made)

    def by_content(self, root: JSON) -> bool:
        """Whether `root`'s description is its alone: every node it reaches described by its own content."""
        reached, pending = set(), list(parts([root]))
        while pending:
            if (node := pending.pop()) in reached:
                continue
            reached.add(node)
            pending.extend(parts(self.graph.templates[node]))
        return all(self.own[node] for node in reached)


def _described(walk: _Described, value) -> tuple[JSON, bool]:
    """`structured`'s description of `value`, each part it holds described by `walk`, and whether it is
    described by its own content (`by_content`, its parts aside)."""
    generated = _sources.generated_instance(value)
    if generated:
        kind = type(value)
        described: dict[str, JSON] = {"class": f"{kind.__module__}.{kind.__qualname__}"}
        for field in _stated_fields(value):
            described[field] = walk.of(getattr(value, field, None))
        return described, True
    if isinstance(value, _Dependencies):
        return json_value(value.dependencies(), type(value).__qualname__), True
    match value:
        case None | bool() | int() | str():
            return value, True
        case float():
            return (value if np.isfinite(value) else {"float": value.hex()}), True
        case Enum():
            return {"enum": f"{type(value).__module__}.{type(value).__qualname__}", "name": value.name}, True
        case list() | tuple():
            return [walk.of(entry) for entry in value], isinstance(value, tuple)
        case Mapping():
            # In its order, which a reader of it may take (a chat template's labels, rendered in turn).
            return ({"mapping": [[name if isinstance(name, str) else repr(name), walk.of(entry)]
                                 for name, entry in value.items()]},
                    all(isinstance(name, str) for name in value))
        case jax.Array() if jax.numpy.issubdtype(value.dtype, jax.dtypes.prng_key):
            # A typed PRNG key (a transform's seed field), which NumPy cannot read: its key data's bits and
            # its key type, its implementation stated by its parts (`dew._stated`), as a trace closing over
            # it states it (`terms.held_bits`).
            from dew.algebra import terms  # read where called, as `dew._stated` reads it

            dtype, bits = terms.held_bits(value)
            return {
                "array": content_fingerprint(bits).hex(),
                "key": stated(dtype, "a step's key type"),
            }, True
        case np.ndarray() | jax.Array():
            return {"array": content_fingerprint(np.asarray(value)).hex()}, True
        case np.generic():
            return walk.of(value.item()), False
        case np.dtype():
            return {"dtype": str(value)}, True
    if isinstance(value, type):
        named = f"{value.__module__}.{value.__qualname__}"
        return _dtype_class(named) or {"class": named}, True
    if inspect.ismethod(value):
        # A bound method computes what its object's configuration says.
        return {"method": callable_name(value), "of": walk.of(value.__self__)}, True
    if inspect.isfunction(value):
        identity = StepIdentity.of(value)
        return {"function": identity.semantic()}, identity.keyable(
            function=True, external=not value.__module__.startswith("dew."))
    if inspect.isbuiltin(value):
        return {"function": f"{value.__module__}.{value.__qualname__}"}, True
    return {"text": re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))}, False


@dataclasses.dataclass(frozen=True)
class Environment:
    """The code and machine a manifest was made under, as it and a checkpoint step record them field by
    field (`running_environment`, `Manifest.of`): this process's (`now`), or, unstated, none read."""

    revision: str = "unversioned"
    lock: str = ""
    python: str = ""
    platform: str = ""
    clean: bool = True

    @classmethod
    def now(cls) -> Environment:
        (revision, clean), lock = checkout_now(), _locked()
        return cls(revision, lock, platform.python_version(), platform.platform(), clean)


_ENVIRONMENT = tuple(field.name for field in dataclasses.fields(Environment))


def _changed(saved: Mapping[str, object], current: Mapping[str, object]) -> tuple[str, ...]:
    """The fields of a saved record that `current` does not repeat."""
    return tuple(name for name in sorted(set(saved) | set(current)) if saved.get(name) != current.get(name))


def _identities(value: object) -> list[dict[str, JSON]]:
    if not isinstance(value, list):
        raise ValueError(f"{value!r}: a manifest's steps are a list of step identities")
    return [{name: json_value(entry, name) for name, entry in record(step, "step").items()} for step in value]


def _changed_config(saved: Mapping[str, object], steps: Sequence[StepIdentity]) -> str:
    """Explain the first changed step configuration, without interpreting a declared identity as JSON."""
    before = record(saved["manifest"], "saved data manifest")
    for i, (old, step) in enumerate(zip(_identities(before["steps"]), steps, strict=False)):
        left, right = old.get("config"), step.config
        if old.get("name") != step.name or left == right:
            continue
        if (isinstance(left, str) and left.startswith("{") and left != old.get("declared")
                and right.startswith("{") and right != step.declared):
            changes = _differing(json.loads(left), json.loads(right), f"steps[{i}].config")
            return "; ".join(f"{path}: {_absent(held)} -> {_absent(now)}" for path, (held, now) in changes)
    return ""


def _semantic(recorded: Mapping[str, object]) -> dict[str, JSON]:
    """What the rows a manifest's record (`Manifest.record`) names are, on
    any host: the pinned sources, each step's identity and dependencies
    (`StepIdentity.semantic`), the tokenizers and the fill."""
    recorded = record(_earlier_fields(json_value(recorded, "generation dependency")), "generation dependency")
    return {
        name: [{key: entry for key, entry in step.items() if key != "modules"} for step in _identities(value)]
        if name == "steps" else json_value(value, name)
        for name, value in recorded.items()
        if name not in (*_ENVIRONMENT, "ran")
    }



def environment_changes(wrote: Mapping[str, object]) -> tuple[str, ...]:
    """The fields of the code and machine that wrote a data position (`running_environment`'s, as a
    checkpoint step records them) that this process does not repeat, warned of once: none decides the rows a
    run reads on to (row 5862)."""
    changes = _changed(wrote, running_environment())
    if changes:
        _log.warning("data environment changed under an unchanged plan: %s", ", ".join(changes))
    return changes


def running_environment() -> dict[str, JSON]:
    """The code and machine this process runs (`Manifest`'s environment fields): Dew's revision and whether
    its checkout is clean, its lock, the interpreter and the platform. A checkpoint step records it beside
    its data position (`dew.checkpoints`), which holds what decides the rows alone, and a resume warns where
    it changed (row 5862)."""
    return dataclasses.asdict(Environment.now())


@functools.cache
def _locked() -> str:
    """The fingerprint of the checkout's lock files and installed distributions, read once a process:
    it parses every installed distribution's metadata, most of a second, which no compilation
    changes."""
    locked = [_checkout.ROOT / name for name in ("pyproject.toml", "uv.lock", "constraints.txt")]
    # Each distribution's metadata parsed once, its name and version read from it: `Distribution.version`
    # and each `metadata` read parse it again (row 12475: 1,416 parses a process).
    dependencies = {
        metadata["Name"]: metadata["Version"]
        for metadata in (distribution.metadata for distribution in importlib.metadata.distributions())
        if metadata["Name"]
    }
    return fingerprint(
        {
            "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in locked
                      if path.is_file()},
            "installed": dependencies,
        }
    )


@dataclasses.dataclass(frozen=True)
class Manifest:
    """The dependency manifest shared by an execution plan and its cache.

    `ran` are the steps a memory read already ran into a source it holds.
    That source's snapshot names them by what they compute, so the semantic
    record leaves them out and the environment takes their modules. They are
    steps of the plan all the same, so the manifest is exact only when they
    are as well as its own."""

    source: Mapping[str, object]
    steps: tuple[StepIdentity, ...] = ()
    ran: tuple[StepIdentity, ...] = ()
    tokenizer: Mapping[str, object] = dataclasses.field(default_factory=dict)
    fill: Mapping[str, object] = dataclasses.field(default_factory=dict)
    codec: int = 1
    schema: int = 1
    environment: Environment = dataclasses.field(default_factory=Environment)
    """The code and machine it was made under, which its record holds field by field beside its own."""
    made: Mapping[int, int] = dataclasses.field(default_factory=dict)
    """The stores of `source` Dew's memory reads made (`dew.data.sources.base.materialized`), by their place
    among its stores' facts, each the memory reads around the store's own facts: what this process's sources
    are, which no record holds, so a plan's reader reads those stores' facts as Dew wrote them, the steps
    they ran a plan's (`dew._records.earlier_described_fields`' `made`), and every other store's as
    written whatever keys it holds (row 17385)."""

    @property
    def clean(self) -> bool:
        """Whether the checkout it was made under was clean (`DependencyManifest`)."""
        return self.environment.clean

    @classmethod
    def of(
        cls,
        source: Mapping[str, object],
        steps: Sequence[StepIdentity],
        *,
        ran: Sequence[StepIdentity] = (),
        fill: Mapping[str, object] | None = None,
        made: Mapping[int, int] | None = None,
    ) -> Manifest:
        """The manifest of `source` through `steps`, under this process's code and machine
        (`running_environment`)."""
        return cls(
            source,
            tuple(steps),
            tuple(ran),
            fill={} if fill is None else fill,
            tokenizer={
                f"{index}/{step.name}": step.dependencies
                for index, step in enumerate(steps)
                if step.dependencies
            },
            environment=Environment.now(),
            made={} if made is None else made,
        )

    def record(self) -> dict[str, JSON]:
        """The manifest as a plan or a cache's key records it, each step's identity as `StepIdentity.record`
        does, and its environment's fields beside its own."""
        return {**self._fields(), "steps": [step.record() for step in self.steps],
                "ran": [step.record() for step in self.ran], **dataclasses.asdict(self.environment)}

    def _fields(self) -> dict[str, JSON]:
        return {field.name: json_value(getattr(self, field.name), field.name)
                for field in dataclasses.fields(self)
                if field.name not in ("steps", "ran", "environment", "made")}

    def semantic(self) -> dict[str, JSON]:
        return {**self._fields(), "steps": [step.semantic() for step in self.steps]}

    def code(self) -> list[list[JSON]]:
        """What decides a step's rows that its identity does not state: each step's module digests at its
        own code's places (`StepIdentity.code`), a function outside Dew that declares no identity being what
        its code computes, a step that declares one none; the steps a memory read ran, then the plan's
        (row 5862)."""
        return [[step.modules[place] for place in step.code] for step in (*self.ran, *self.steps)]

    def held(self) -> list[list[str]]:
        """The digests of the user's code each step runs beside its own module's (`StepIdentity.held`), the
        steps a memory read ran, then the plan's, which an exact resume compares (`Plan.check`)."""
        return [list(step.held) for step in (*self.ran, *self.steps)]

    @property
    def canonical(self) -> bytes:
        return _canonical(self.record())

    @property
    def key(self) -> str:
        return hashlib.sha256(self.canonical).hexdigest()

    @property
    def exact(self) -> bool:
        """Whether a later run can tell it makes these rows again: every step has a stable identity
        and every store states its content (`identified`)."""
        return all(step.exact for step in (*self.ran, *self.steps)) and identified(
            json_value(self.source, "source"))


def _digests(value: dict[str, JSON] | list[JSON] | str | int | float | bool | None) -> JSON:
    """`value` as digests short enough to read beside another process's: a
    mapping's values each apart, a list's entries one by one."""
    if isinstance(value, dict):
        return {name: _digests(entry) for name, entry in value.items()}
    if isinstance(value, list):
        return [fingerprint(entry)[:12] for entry in value]
    return fingerprint(value)[:12]


def same_order(saved: str, current: str) -> bool:
    """Whether two orders, as a saved position and a stream state them in JSON, are one order:
    compared without their sources' descriptions, which name where a host mounted them, as a
    pool compares its processes' orders (`Plan.identity`)."""
    if saved == current:
        return True
    earlier = _earlier_fields(json.loads(saved))
    return unplaced(earlier) == unplaced(json.loads(current))


def described(order) -> JSON:
    """`order`, an analysis's (`dew.data.analysis._analyzed`), as JSON: each of its stages, the stage the
    analysis read, described by its structure (`structured`), every other entry as JSON holds it. A position
    names its order so (`dew.data.dataset.GlobalStream`), and a plan compares orders so, where its record
    holds each stage at the step of its manifest that describes it (`referenced`)."""
    match order:
        case Mapping():
            return {name: [structured(stage) for stage in part]
                    if name == "stages" and isinstance(part, list | tuple) else described(part)
                    for name, part in order.items()}
        case list() | tuple():
            return [described(part) for part in order]
    return json_value(order, "order")


def referenced(order: JSON, steps: Sequence[Mapping[str, JSON]]) -> JSON:
    """`order`, as `described` gives it, with each stage that a step of `steps` describes (a manifest's
    steps, as its record lists them) held by that step's place among them, so a plan records each stage's
    description once, in its manifest. The stages are found in the order the manifest lists
    their steps, a mix's or phases' corpora before the chain that reads them (`dew.data.analysis._steps`),
    each the first step past the one before it whose configuration describes it; a stage no step describes,
    one a memory read ran, which the snapshot of the source it made names, is held as described."""
    configurations = [step.get("config") for step in steps]
    found = 0

    def placed(part: JSON) -> JSON:
        nonlocal found
        match part:
            case list():
                return [placed(entry) for entry in part]
            case dict():
                # Its corpora's orders first, whose steps the manifest lists before its own stages'.
                held = {name: placed(entry) for name, entry in part.items() if name != "stages"}
                match part.get("stages"):
                    case list(stages):
                        places: list[JSON] = []
                        for stage in stages:
                            text = json.dumps(stage, sort_keys=True)
                            at = next((place for place in range(found, len(configurations))
                                       if configurations[place] == text), None)
                            places.append(stage if at is None else at)
                            found = found if at is None else at + 1
                        held["stages"] = places
                return {name: held[name] for name in part}
        return part

    return placed(order)


def described_order(plan: Mapping[str, object]) -> JSON:
    """A saved plan's record's (`Plan.record`) order, each stage described by its step's configuration as its
    manifest holds it (`_resolved`): what a reader of a position's stages reads (`dew.data.balance`)."""
    manifest = record(plan.get("manifest", {}), "saved data manifest")
    return _resolved(json_value(plan.get("order"), "saved order"), _identities(manifest.get("steps", [])))


def _resolved(order: JSON, steps: Sequence[Mapping[str, JSON]]) -> JSON:
    """`order` as a plan's record holds it (`referenced`), each stage held by its step's place described
    again by that step's configuration: the order `described` gives, which a plan compares."""
    match order:
        case list():
            return [_resolved(entry, steps) for entry in order]
        case {"stages": list(stages)}:
            return {name: [_described_at(stage, steps) for stage in stages] if name == "stages"
                    else _resolved(entry, steps) for name, entry in order.items()}
        case {"stages": stages}:
            raise ValueError(f"{stages!r}: a saved order's stages are a list")
        case dict():
            return {name: _resolved(entry, steps) for name, entry in order.items()}
    return order


def _described_at(stage: JSON, steps: Sequence[Mapping[str, JSON]]) -> JSON:
    """An order's stage as its record holds it, described: the configuration of the step at its place
    where it is one (`referenced`), else as held."""
    place = _place(stage)
    if place is None:
        return stage
    match steps[place].get("config") if 0 <= place < len(steps) else None:
        case str(configuration):
            return json_value(json.loads(configuration), "saved stage")
    raise ValueError(f"a saved order's stage is step {place}, which its manifest's {len(steps)} steps do "
                     "not describe")


def _place(stage: JSON) -> int | None:
    """The place among its manifest's steps an order's stage is held by (`referenced`), None where it is held
    described."""
    match stage:
        case bool():
            return None
        case int(place):
            return place
    return None


COUNTERS = 3
"""The format of a per-share position's counters (`dew.data.readers`): each corpus's and member's
delivered examples and valid target tokens (rows 3312, 4119), which every plan this Dew reads saved."""


def grown_limits(saved: dict[str, JSON] | list[JSON] | str | int | float | bool | None,
                 current: dict[str, JSON] | list[JSON] | str | int | float | bool | None
                 ) -> frozenset[int] | None:
    """The places among the run's own chain's stages (its order's `stages`, as `described` gives them) of
    each limit the order `current` sets higher than `saved` does, where `current` is `saved` but for them;
    None where it differs otherwise. Only the run's own chain's limit grows (never a mixed corpus's or a
    phase's, which the mixture's own stages read after it), and only where nothing after it but a batch
    reads the records it holds, as the examples clock's bound (`dew.data.bounds._bounded`) of a chain that
    neither packs nor windows: its first records are the saved one's, read further, where a repeat, a
    shuffle, a split, a pack or windows after it would read them anew (row 2649)."""
    if not (isinstance(saved, dict) and isinstance(current, dict)) or saved.keys() != current.keys():
        return frozenset() if saved == current else None
    if any(saved[name] != current[name] for name in saved if name != "stages"):
        return None
    before, after = saved.get("stages"), current.get("stages")
    if not (isinstance(before, list) and isinstance(after, list)) or len(before) != len(after):
        return frozenset() if before == after else None
    found = set()
    for at, (held, now) in enumerate(zip(before, after, strict=True)):
        if held == now:
            continue
        count, grown = _limit_count(held), _limit_count(now)
        if (count is None or grown is None or grown < count
                or not all(_is_stage(stage, "BatchStage") for stage in before[at + 1:])):
            return None
        found.add(at)
    return frozenset(found)


def _limit_count(stage: JSON) -> int | None:
    """The count of an order's limit, as `described` gives it; None for any other stage."""
    match stage:
        case {"class": "dew.data.pipeline.Limit", "count": int(count), "passes": None}:
            return count
    return None


def _is_stage(stage: JSON, kind: str) -> bool:
    """Whether an order's stage, as `described` gives it, is of the stage class `kind`."""
    match stage:
        case {"class": str(named)}:
            return named == f"dew.data.pipeline.{kind}"
    return False


def _held_steps(order: JSON, places: frozenset[int]) -> frozenset[int]:
    """The steps a plan's record holds the run's own chain's stages at `places` by (`referenced`)."""
    match order:
        case {"stages": list(stages)}:
            return frozenset(place for at, stage in enumerate(stages)
                             if at in places and (place := _place(stage)) is not None)
    return frozenset()


def _differing_steps(saved: Sequence[Mapping[str, JSON]], current: Sequence[Mapping[str, JSON]]
                     ) -> frozenset[int] | None:
    """The places of the steps `current` holds otherwise than `saved`, None where they are not as many."""
    if len(saved) != len(current):
        return None
    return frozenset(at for at, (before, after) in enumerate(zip(saved, current, strict=True))
                     if before != after)


PLAN_VERSION = 19
"""The plan version this Dew records and reads: each step's configuration described once, by its structure
(`structured`), in its manifest, each stage of its order held by the place of the step that describes it
(`referenced`), a store's order of lengths (`Source.lengths`) among its derived facts only where a step of
its pipeline packs by them (`dew.data.compile._derived`), and the code of steps outside Dew (`_code_digest`)
and typed PRNG key implementations stated by Rime's versioned canonical digest (`canon:v4:...`,
`dew._stated.stated`). A run saved under another version resumes with the Dew that wrote it, or goes on from
its weights as a new run that reads its data afresh."""


def saved_identity(identity: str) -> str:
    """A plan's identity (`Plan.identity`) a position saved (a phases' position's finished phases,
    `dew.data.dataset.StepPhases`), as this Dew states it: a class an earlier Dew kept elsewhere, where its
    order's descriptions name it, by the path it has now (`dew._records.earlier_described_fields`), its
    parts' digests hashing the path it had (`fingerprint`)."""
    order, separator, parts = identity.rpartition(" under plan ")
    try:
        held = json.loads(parts) if separator else None
    except json.JSONDecodeError:
        return identity
    if not isinstance(held, dict):
        return identity
    stages = json.loads(order)
    if (moved := earlier_described_fields(stages, spelled=MOVED_PATHS.get)) != stages:
        order = json.dumps(moved, sort_keys=True)
    return f"{order}{separator}{parts}"


def read_by(version: JSON) -> int:
    """The version a run or a position saved under `version` reads by, this Dew's, refused where it is another
    (`PLAN_VERSION`): what a run asks before its data compiles (`dew.config.RunConfig.compiled`) and a saved
    plan's comparison first (`Plan.check`), the one place a version is refused."""
    if version != PLAN_VERSION:
        raise PlanChanged(("version",), f"this Dew reads data plans by version {PLAN_VERSION}, not "
                                        f"{version!r}: {_RESUMED}")
    return PLAN_VERSION


def staged_by(rule: str | None) -> None:
    """Refuse a position of a run an earlier Dew staged, which names no rule its phases were staged by, or
    another than this Dew's (`dew._position.STAGES`), in every position it has saved since, whatever its plan
    version: that Dew began a stage only at a phase of other batch or device steps (row 15638), so the run
    neither steps nor pools its updates here as it did."""
    if rule != STAGES:
        raise PlanChanged(("stages",), "an earlier Dew staged this run's phases, beginning a stage only "
                                       "where their batch or device steps changed, and this Dew begins one at "
                                       f"every phase: {_RESUMED}")


def streams_parquet(source: JSON) -> bool:
    """Whether `source`, a store's fingerprint as a plan records it (`Manifest.semantic`'s `source`), names
    a Parquet store at any depth (a selection's, a concatenation's part, a mixture's corpus): the stores
    a stream reads by its files as its shards."""
    match source:
        case list():
            return any(map(streams_parquet, source))
        case dict():
            return source.get("store") == "parquet" or any(map(streams_parquet, source.values()))
        case _:
            return False


WINDOWS = "pass-remainder"
"""How a window shuffle a read draws by index over an order that ends windows each pass
(`dew.data.ordering.PassWindows`): in windows of its own, the last holding the pass's remainder. Taken only
where the window does not divide the order, which Grain's window shuffle draws alike."""

LOWERED = ("windows", "completion")
"""The rules a read's lowering takes as it makes its datasets (`dew.data.lowering._Build.noted`): how a window
shuffle by index windows each pass (`WINDOWS`), and how a reorder holds the counts of its examples where it
holds them otherwise than a Dew before it did (`dew.data.completion.HOLDING`). A reader names them in the
positions it saves and compares them as it restores one (`lowered_alike`), on the read it makes there."""


def plan_alike(plan: Plan, saved: Mapping[str, object], resume: DataResume, noted: Mapping[str, str]) -> bool:
    """Whether `plan` makes again the rows a saved plan `saved` made (`Plan.check`), the rules its lowering
    takes (`noted`, `LOWERED`) among them, without restoring a reader: a restart's carry of the phases it
    finished (row 19276), which its position's admission then reads once."""
    try:
        plan.check(saved, resume=resume)
    except PlanChanged:
        return False
    return not lowered_differing(saved, noted)


def lowered_differing(saved: Mapping[str, object], noted: Mapping[str, str]) -> list[str]:
    """The rules a read's lowering takes (`LOWERED`) a saved plan states otherwise than the read's own
    (`noted`)."""
    held = record(saved.get("rules", {}), "saved data plan rules")
    return [name for name in LOWERED if held.get(name) != noted.get(name)]


def lowered_alike(saved: Mapping[str, object], noted: Mapping[str, str]) -> None:
    """Refuse a saved plan whose rules a read's lowering takes (`LOWERED`) are not those this read's lowered
    datasets took (`noted`), naming each: its rows come next otherwise."""
    held = record(saved.get("rules", {}), "saved data plan rules")
    differ = lowered_differing(saved, noted)
    if differ:
        read = "; ".join(f"{name} {held.get(name)!r} where this read takes {noted.get(name)!r}"
                         for name in differ)
        raise PlanChanged(tuple(f"rules.{name}" for name in differ),
                          f"the saved data position read by other rules ({read}), which decide other rows "
                          f"next (docs/design/data.md, the rules): {_RESUMED}")


def lowered(plan: Mapping[str, object], noted: Mapping[str, str]) -> Mapping[str, object]:
    """`plan`, a reader's plan record, naming the rules its lowered datasets took (`noted`, `LOWERED`)."""
    if not noted:
        return plan
    return {**plan, "rules": {**record(plan.get("rules", {}), "data plan rules"), **noted}}


@dataclasses.dataclass(frozen=True)
class Plan:
    """Order-defining fields checked before a restored iterator opens readers, recorded under this Dew's
    version (`PLAN_VERSION`), a position saved under another refused."""

    lowering: Literal["global", "per-share"]
    manifest: Manifest
    order: Mapping[str, object]
    derived: Mapping[str, str] = dataclasses.field(default_factory=dict)
    topology: Mapping[str, object] = dataclasses.field(default_factory=dict)
    rejections: Literal["drop", "mask"] = "drop"
    cache: tuple[str, ...] = ()
    volatile: bool = False
    members: Mapping[str, str] = dataclasses.field(default_factory=dict)
    """A mixture's members, each what it reads and runs as one digest under its key, and its own
    stages under the empty key (`dew.data.analysis._member_manifests`): what a streamed mix's
    resume reads of a member that joined or left (`check`)."""
    rules: Mapping[str, str] = dataclasses.field(default_factory=dict)
    """The rules deciding which rows come next that its read reads by, by name, each its owner's value
    (`dew.data.lowering._Build.rules`, and `grain` for a per-share read's Grain-owned state,
    `dew.data.readers.GRAIN`), compared by name where a position resumes (`check`)."""
    member_records: Callable[[], Mapping[str, Mapping[str, object]]] | None = dataclasses.field(
        default=None, compare=False, repr=False, kw_only=True)
    ramp_stated: bool = dataclasses.field(default=False, compare=False, repr=False, kw_only=True)
    """Whether this training plan already states its ramp provenance (`RAMP_STEPS` when ramped, known-unramped
    when absent), recorded in `record()` without altering `parts()` or `identity()` (row 17941)."""

    def record(self) -> dict[str, JSON]:
        """The plan as a position holds it, its order's stages held by their steps' places in its manifest
        (`referenced`)."""
        manifest = self.manifest.semantic()
        return {
            "rules": dict(self.rules),
            "version": PLAN_VERSION,
            "lowering": self.lowering,
            "manifest": manifest,
            "code": json_value(self.manifest.code(), "code"),
            "reached": json_value(self.manifest.held(), "reached"),
            "order": referenced(self.spelled_order(), _identities(manifest["steps"])),
            **({RAMP_STATED: True} if self.ramp_stated else {}),
            **self._facts(self.topology),
        }

    def _facts(self, topology: Mapping[str, object]) -> dict[str, JSON]:
        unstated = shares_unstated_in_force()
        derived = {name: value for name, value in self.derived.items()
                   if not (name == BALANCE_SHARES and value == unstated)}
        return {"derived": json_value(derived, "derived"), "topology": json_value(topology, "topology"),
                "rejections": self.rejections, "cache": list(self.cache), "volatile": self.volatile,
                "members": json_value(self.members, "members"), "exact": self.manifest.exact}

    def with_balance_dealing(self, dealing: str) -> Plan:
        """This plan recording `dealing` under `rules['balance']` when it balances rows (row 19267)."""
        from dew.data.pipeline import WorkBalance

        current = self.rules.get("balance")
        if current not in (WorkBalance.DEALING, WorkBalance.LEGACY_DEALING) or current == dealing:
            return self
        return dataclasses.replace(self, rules={**self.rules, "balance": dealing})

    def identity(self) -> str:
        """What every process of a pool reads, which the pool agrees before any
        reads: the order, as a reader can follow it, then the rest of the plan
        as its parts' digests (`parts`), so a pool that disagrees is shown
        which part differs. The order's sources are named by the manifest's
        content, not by their descriptions: hosts that mount one dataset at
        different paths read the same records."""
        order = unplaced(self.spelled_order())
        return f"{json.dumps(order, sort_keys=True)} under plan {json.dumps(self.parts(), sort_keys=True)}"

    def spelled_order(self) -> JSON:
        """The order as a position names it and a plan compares it (`described`): its stages, each the stage
        object the analysis read, described by its structure (`structured`)."""
        return described(self.order)

    def parts(self) -> dict[str, JSON]:
        """A digest of each part of the plan but its order, its environment, its format's version and the
        share this process reads, which only the position it saves keeps: the manifest's parts each apart,
        and a list's entries, such as each source's content and each step's identity, one by one."""
        topology = {name: value for name, value in self.topology.items() if name != "share"}
        recorded: dict[str, JSON] = {"rules": dict(self.rules), "lowering": self.lowering,
                                     **self._facts(topology)}
        # Each manifest part read under its key as an earlier Dew spelled its moved classes, then digested.
        tokenizers = _TOKENIZERS_EARLIER.get()
        return {**{name: _digests(value) for name, value in recorded.items()},
                **{f"manifest {name}": _digests(earlier_spelled(value, name, self.manifest.made,
                                                                tokenizers=tokenizers))
                   for name, value in self.manifest.semantic().items()}}

    def check(
        self, saved: Mapping[str, object], *, resume: DataResume = "exact"
    ) -> tuple[str, ...]:
        """Refuse a saved plan whose rows this plan does not make again: another version (`PLAN_VERSION`),
        another order, derived order fact, per-share topology or semantic manifest (`Manifest.semantic`), or,
        resumed exactly, a step outside Dew whose code changed and that declares no identity
        (`Manifest.code`), the changed code and members returned. The code and machine that wrote a position
        are the checkpoint step's (`running_environment`), warned of where they changed
        (`environment_changes`)."""
        read_by(json_value(saved.get("version"), "the saved plan's version"))
        # Its rules first, and what else differs beside them, named together (`PlanChanged.differs`).
        rules = None
        try:
            self._rules_alike(record(saved.get("rules", {}), "saved data plan rules"))
        except PlanChanged as differ:
            rules = differ
        try:
            changes = self._compared(saved, resume)
        except PlanChanged as other:
            # A member or cache digest can be the first mismatch even when its step is what changed.
            if not isinstance(other, PlanOrderChanged) and any(
                    name in ("manifest.steps", "cache", "members") or name.startswith("members.")
                    for name in other.differs):
                detail = _changed_config(_read_saved(saved, self.manifest.made),
                                         self.manifest.steps)
                if detail:
                    differs = (rules.differs if rules else ()) + other.differs
                    reason = f"{rules}; {other}" if rules else str(other)
                    raise PlanChanged(differs, f"{reason}; {detail}; {RELAXED}") from other
            if rules is None:
                raise
            raise PlanChanged(rules.differs + other.differs, f"{rules}; {other}") from other
        if rules is not None:
            raise rules
        return changes

    def _compared(self, saved: Mapping[str, object], resume: DataResume) -> tuple[str, ...]:
        """`check` of all but the version and the rules, the changed code and members returned; the
        saved plan's classes by the paths they have now (`MOVED_PATHS`, row 5996)."""
        raw_saved = saved
        saved = _read_saved(saved, self.manifest.made)
        if (not self.manifest.exact or not saved.get("exact", False)) and resume != "relaxed":
            raise PlanChanged(
                ("exact",),
                "data plan contains a step without stable identity or a store given no name "
                "(from_grain(..., identity=), from_iter(..., identity=)), which an exact resume cannot "
                "check; name it, or resume relaxed (`data_resume='relaxed'`)")
        manifest = record(saved.get("manifest"), "saved data manifest")
        semantic = self.manifest.semantic()
        saved_steps = _identities(manifest.get("steps", []))
        # The saved order described, as this plan's is (`spelled_order`).
        saved_order = _resolved(json_value(saved.get("order"), "saved order"), saved_steps)
        order = self.spelled_order()
        edited = self._edited_members(saved, saved_order, raw_saved)
        # A mix whose members changed is compared member by member (`_edited_members`): each kept
        # member's order, sources, steps, facts and caches are its digest's, and the rest is the
        # mixture's.
        fields: dict[str, JSON] = {"lowering": self.lowering, "rejections": self.rejections,
                                   "volatile": self.volatile}
        if edited is None:
            fields["cache"] = list(self.cache)
        for name, value in fields.items():
            if value != saved.get(name):
                raise PlanChanged((name,), f"saved data plan {name} changed: "
                                           f"{saved.get(name)!r} -> {value!r}")
        # An order is the same wherever its sources are mounted (`same_order`), or reads on past a bound
        # it grows (`grown_limits`).
        grown = grown_limits(unplaced(saved_order), unplaced(order)) if edited is None else frozenset()
        if grown is None:
            raise PlanOrderChanged.between(record(saved_order, "saved order"), record(order, "order"))
        previous = record(saved.get("derived", {}), "saved derived order")
        for name in sorted(set(previous) | set(self.derived)) if edited is None else ():
            if name == BALANCE_SHARES and name not in previous:
                # Saved before plans stated it: a share's own topology states the count, which its
                # comparison holds; else the checkpoint holding it does (`dew.data.balance.shares_held`), or
                # nothing does, and the rows it dealt are unknown (row 17627).
                if "shares" not in record(saved.get("topology", {}), "saved data plan topology"):
                    raise PlanChanged((f"derived.{name}",), (
                        "the saved data position states no count of shares its balance dealt a step's rows "
                        "among microbatches over (WorkBalance.split), and nothing it was read from states "
                        "one: resume it from the checkpoint holding it, or relaxed, which starts the data "
                        "again"))
            elif previous.get(name) != self.derived.get(name):
                raise PlanChanged((f"derived.{name}",), f"saved data plan derived order {name} changed")
        if self.lowering == "per-share":
            topology = record(json_value(self.topology, "data plan topology"), "data plan topology")
            saved_topology = record(saved.get("topology", {}), "saved data plan topology")
            # The workers each corpus read in (`pools`): a corpus an edited mix keeps reads in as many.
            pools = record(topology.get("pools", {}), "data plan pools")
            saved_pools = record(saved_topology.get("pools", {}), "saved data plan pools")
            compared = set(pools) & set(saved_pools) if edited is not None else set(pools) | set(saved_pools)
            # The shares and row shards an earlier Dew's balance dealt over (`balance`), which binds no
            # position: every one a run saves ends a step its balance dealt, its rows one set over any.
            apart = ("pools", "balance")
            if ({name: value for name, value in topology.items() if name not in apart}
                    != {name: value for name, value in saved_topology.items() if name not in apart}
                    or any(pools.get(name) != saved_pools.get(name) for name in compared)):
                raise PlanChanged(("topology",), f"saved per-share data plan topology changed (shares, "
                                                 f"workers or cycle length): {PER_SHARE}")
        changed = _changed(manifest, semantic)
        if edited is not None:
            changed = tuple(name for name in changed if name not in ("source", "steps", "tokenizer"))
        elif "steps" in changed and grown:
            current_steps = _identities(semantic["steps"])
            bounds = (_held_steps(referenced(saved_order, saved_steps), grown)
                      & _held_steps(referenced(order, current_steps), grown))
            differing = _differing_steps(saved_steps, current_steps)
            if differing is not None and differing <= bounds:
                changed = tuple(name for name in changed if name != "steps")
        if changed:
            raise PlanChanged(
                tuple(f"manifest.{name}" for name in changed),
                f"saved data plan {', '.join(changed)} changed, so the records the saved position counts "
                "are not this run's; resume with the sources, steps and tokenizers that wrote it"
            )
        code = self._changed_code(saved, resume) if edited is None else ()
        self._volatility_admitted(resume)
        if edited:
            _log.warning("resuming a mixture whose members changed: %s", ", ".join(edited))
        return code + (edited or ())

    def _changed_code(self, saved: Mapping[str, object], resume: DataResume) -> tuple[str, ...]:
        """Unversioned external steps whose code changed: each step's own (`Manifest.code`), or what it
        reaches (`Manifest.held`)."""
        steps = (*self.manifest.ran, *self.manifest.steps)
        apart: dict[str, None] = {}
        for name, now in (("code", self.manifest.code()), ("reached", self.manifest.held())):
            before = listed(saved.get(name), f"saved data {name}", read=json_value, what="each step's code")
            apart.update(dict.fromkeys(step.name for step, was, held in zip(steps, before, now, strict=False)
                                       if was != held))
        changed = tuple(f"code.{name}" for name in apart)
        if changed and resume != "relaxed":
            raise PlanChanged(
                changed,
                f"the code of data step {', '.join(apart)} changed since the position was saved, "
                "and it declares no identity saying it computes the same; declare one "
                "(identity='name@version') to resume exactly, or resume relaxed (`data_resume='relaxed'`)")
        return changed

    def _volatility_admitted(self, resume: DataResume) -> None:
        """Refuse an exact resume of volatile data, warn of a relaxed one: a volatile step's fetched outcomes
        may differ on a second read, and with them the row read next at the saved offset, which no exact
        resume can then promise (row 9012)."""
        if self.volatile and resume != "relaxed":
            raise PlanChanged(("volatile",), "the data reads a volatile step (volatile=True), whose fetched "
                              "outcomes may differ from the saved run's, so an exact resume cannot promise "
                              "the rows that come next: snapshot(url) the data and train from the sealed "
                              "generation, or resume relaxed (`data_resume='relaxed'`)")
        if self.volatile:
            _log.warning("resuming volatile data; fetched outcomes may differ")

    def _rules_alike(self, saved: Mapping[str, object]) -> None:
        """Refuse a saved plan that read by a rule (`rules`) whose value is not this Dew's, naming the rule:
        its rows come next by another rule than this read's. Grain's, whose iterator state a reader
        compares itself (`dew.data.readers._PerShare.set_state`), and those a reader's lowering takes
        (`LOWERED`, `lowered_alike`), which it compares once it is lowered, are not compared here.
        Saved `WorkBalance.LEGACY_DEALING` (`'row-shard-strata'`) plans are admitted so readers replay them
        in their original dealing order (row 19267)."""
        from dew.data.pipeline import WorkBalance

        def differs(name: str) -> bool:
            s_val, c_val = saved.get(name), self.rules.get(name)
            if s_val == c_val:
                return False
            return not (name == "balance" and c_val == WorkBalance.DEALING
                        and s_val == WorkBalance.LEGACY_DEALING)

        differ = [name for name in sorted((set(saved) | set(self.rules)) - {"grain", *LOWERED})
                  if differs(name)]
        if differ:
            # Every rule that differs, named at once (the restart's record names each).
            read = "; ".join(f"{name} {saved.get(name)!r} where this Dew reads by {self.rules.get(name)!r}"
                             for name in differ)
            raise PlanChanged(tuple(f"rules.{name}" for name in differ),
                              f"the saved data position read by other rules ({read}), which decide other "
                              f"rows next (docs/design/data.md, the rules): {_RESUMED}")

    def _edited_members(self, saved: Mapping[str, object], order: JSON, raw: Mapping[str, object]
                        ) -> tuple[str, ...] | None:
        """How a streamed mix's members changed from `saved`'s, its order `order` (described), which a
        resume takes: members that
        joined, which start, members that left, which are dropped, and weights that changed; None
        where the members and weights are as they were, or the plan keeps no members by key
        (`dew.data.compile._member_manifests`), whose order is compared whole. Refused where a
        member kept by both changed what it reads or makes, or where the mixture's own stages, the
        compile's host steps or the rest of the order changed."""
        members = record(saved.get("members", {}), "saved members")
        before = {name: str(value) for name, value in members.items()}
        if self.lowering != "per-share" or not before or not self.members:
            return None
        if (self.member_records is not None and before != self.members
                and (former := _former_steps(raw, saved))):
            current = self.member_records()
            for key in self.members.keys() & before.keys():
                if self.members[key] != before[key] and _former_member(current[key], before[key], former):
                    before[key] = self.members[key]
        match order:
            case {"weights": weights} if before != self.members or weights != self.order.get("weights"):
                pass
            case _:
                return None
        if before.get("") != self.members.get(""):
            raise PlanChanged(("members",), "saved data plan mixture stages changed")
        kept = (set(before) & set(self.members)) - {""}
        for key in sorted(kept):
            if before[key] != self.members[key]:
                raise PlanChanged((f"members.{key}",),
                                  f"saved data plan member {key} changed what it reads or runs")
        mixture = ("corpora", "members", "weights")
        spelled_order = json_value(self.spelled_order(), "order")
        if not isinstance(spelled_order, dict):
            raise TypeError("a plan's order is a record of its fields")
        current = {name: value for name, value in spelled_order.items() if name not in mixture}
        before_order = {name: value for name, value in order.items() if name not in mixture}
        if unplaced(before_order) != unplaced(current):
            raise PlanOrderChanged.between(before_order, current)
        return (*(f"member {key} joined" for key in sorted(set(self.members) - set(before))),
                *(f"member {key} left" for key in sorted(set(before) - set(self.members))),
                *(("weights changed",) if order.get("weights") != self.order.get("weights") else ()))

