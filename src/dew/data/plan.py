"""Execution identities and the order a saved record count names."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import operator
import platform
import re
import types
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, runtime_checkable

import jax
import numpy as np

from dew import _checkout, _sources
from dew._annotations import NO_STEPS, Receiver, Rows, mapping_orders, rows_of
from dew._canonical import Graph, canonical
from dew._hashing import array_header
from dew._position import PER_SHARE, STAGES, PlanChanged, unplaced
from dew._records import ADDED, JSON, MOVED_PATHS, earlier_described_fields, json_value, listed, record
from dew._stated import Left, Unestablished, called_on, config_key, imported_code, stated
from dew.data.compilation import checkout_now, once
from dew.data.pipeline import WorkBalance

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.batch import Batch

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
            if fingerprint({**member, "steps": steps}) == digest:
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
    (`_Described`). Any other reader, a partial, a lambda, a function defined in another, another
    object's method or callable, computes what its binding says, which no name holds: None, an encoder
    of it a step of no stable identity (`StepIdentity.of`), which trains as any step does and which an
    exact resume or a cache refuses until the encoder is given what it computes (`declared`)."""
    if declared is not None:
        return declared
    named = inspect.isfunction(reader) and "<" not in reader.__qualname__
    if named or (inspect.ismethod(reader) and isinstance(reader.__self__, _Dependencies)):
        return callable_name(reader)
    return None


class Annotated(NamedTuple):
    """What the code of a step, or of a value it holds, reads of annotations: `stated` whole, as an exact
    resume compares it, and with its mappings in order and its sets, which a process's string hashing
    orders, in none (`agreed`), as the processes of a pool do."""

    stated: str
    agreed: str


class Imported(NamedTuple):
    """The user's modules that the code of a step, or of a value it holds, imports as it runs
    (`dew._stated.imported_code`), read without running them: what their files say (`code`), what stands in
    the loaded ones that no file proves (`standing`), and whether `held` states each of those modules already
    (`attested`)."""

    code: str
    standing: str
    attested: bool

    @property
    def stated(self) -> JSON:
        return [self.code, self.standing]


def _files(imported: JSON) -> JSON:
    """What a recorded `StepIdentity.imported`, a step's or a mix member's steps', says of the files alone
    (`Imported.code`)."""
    if not isinstance(imported, list):
        return imported
    return imported[0] if imported and isinstance(imported[0], str) else [*map(_files, imported)]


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
    and its fields' (`_Described.hold`, `_Described.code`), which `Manifest.code` compares beside `code`'s; no
    record holds it."""
    annotated: tuple[Annotated, ...] = ()
    """What that code reads of annotations (`typing.get_type_hints(RowSchema)`), each read as it answers,
    beside `held`, which holds none of it, so a position saved before Dew recorded them is told from one that
    did (`Plan.check`); no record holds it."""
    imported: tuple[Imported, ...] = ()
    """The code of the user's modules that code imports as it runs, or reads through a package of no file
    (`__init__.py`), beside `held` too; no record holds it."""
    refusals: tuple[str, ...] = ()
    """Why code it runs has no statement, where some has none; no record holds it."""

    @classmethod
    def of(cls, step, identity: str | None = None, *, cache: bool = False, handed: int | None = None
           ) -> StepIdentity:
        """`step`'s identity, refused where a cache keys it (`cache`) and
        cannot (`keyable`): its configuration described once, field by field (`structured`); `handed` as many
        values as its read calls it with (`dew.data.pipeline.Runs`), None for one other code calls. One
        compilation makes it once (`once`): a plan names a mix's steps in its manifest, by their members and
        in its order, and what a step reads of annotations is asked once, so all hold one answer."""
        return _made(step, identity, (cls, cache, handed))

    @classmethod
    def _of(cls, step, identity: str | None, *, cache: bool, handed: int | None) -> StepIdentity:
        function = inspect.isfunction(step)
        kind = step if function else type(step)
        module = kind.__module__
        name = f"{module}.{kind.__qualname__}"
        frozen = _sources.generated_instance(step)
        # A step that declares its identity and states none (a batch encoder of a reader no name holds,
        # `reader_name`) computes what no record holds.
        owner = step if not identity and isinstance(step, _DeclaredIdentity) else None
        declared = identity or (owner.identity if owner is not None else None)
        walk = _Described()
        if frozen:
            config = json.dumps(canonical(walk.of(step), walk.graph), sort_keys=True)
        else:
            config = declared or name
            if function and not declared:
                walk.hold(step)
            if isinstance(step, _Dependencies):
                walk.dependencies[id(step)] = step.dependencies()
        dependencies = walk.dependencies.get(id(step), {})
        # A declared identity takes responsibility for the code. Otherwise each reached
        # definition and the values it reads must be statable before an exact resume.
        held = [] if declared else [walk.code(holder, NO_STEPS if holder is not kind else rows_of(
            holder, handed, None if function else step)) for holder in walk.held]
        exact = bool(declared) or (owner is None and (frozen or function) and walk.exact)
        external = not module.startswith("dew.")
        path = (_sources.source_file(kind) if external and module != "builtins"
                and not inspect.isbuiltin(step) else None)
        modules = (hashlib.sha256(path.read_bytes()).hexdigest(),) if path is not None else ()
        code = (0,) if function and declared is None and modules else ()
        named = cls(name, config, exact, modules, declared, dependencies, code,
                    tuple(digest for digest in held if digest is not None),
                    () if declared else tuple(walk.annotated), () if declared else tuple(walk.imported),
                    () if declared else tuple(walk.refusals))
        if cache and not named.keyable(function=function, external=external):
            raise ValueError(f"cache prefix step {name} needs identity='name@version'")
        return named

    def record(self) -> dict[str, JSON]:
        """The identity as a manifest records it: every field but `code`, which its modules' places say, and
        what no record holds."""
        apart = ("code", "held", "annotated", "imported", "refusals")
        return {field.name: json_value(getattr(self, field.name), field.name)
                for field in dataclasses.fields(self) if field.name not in apart}

    def composed(self, factory: StepIdentity, config: str) -> StepIdentity:
        """This step's identity as the `Configured` stage `factory` resolved it, under `config`: the
        factory's modules after its own, and their places of code (`code`) with them."""
        return dataclasses.replace(
            self, config=config, exact=self.exact and factory.exact,
            modules=(*self.modules, *factory.modules),
            code=(*self.code, *(len(self.modules) + place for place in factory.code)),
            held=(*self.held, *factory.held), annotated=(*self.annotated, *factory.annotated),
            imported=(*self.imported, *factory.imported),
            refusals=(*self.refusals, *factory.refusals))

    def keyable(self, *, function: bool, external: bool) -> bool:
        """Whether a cache can key what the step computes: a stable identity,
        declared wherever the step is a function or its code is outside Dew,
        which Dew's revision does not name."""
        return self.exact and not ((external or function) and self.declared is None)

    def semantic(self) -> dict[str, JSON]:
        """What the step computes, on any host: its identity without its
        modules' bytes, which only a manifest's environment records."""
        return {name: value for name, value in self.record().items() if name != "modules"}


def _hashed(statement: str) -> str:
    return hashlib.sha256(json.dumps(statement, sort_keys=True).encode()).hexdigest()


@runtime_checkable
class _DeclaredIdentity(Protocol):
    identity: str | None


@runtime_checkable
class _Dependencies(Protocol):
    def dependencies(self) -> Mapping[str, object]: ...


RAMP_STEPS = "ramp_steps"
"""The derived fact a training read whose balance deals by no rule states the steps its batch ramp takes by,
each its batch from a record (`dew.data.compile._training_plan`; row 17581); a read of no ramp states none. A
position saved under no ramp resumes under one only as the plan's change, and one a Dew saved before plans
stated it, whose ramp nothing it holds states, alike: its steps unproven, a relaxed resume starts the data
again and an exact one is refused (`Plan.check`; row 17581's review: an 8-to-32 ramp's position at record 8
resumed under 8, 16, 24 and 32)."""

IDENTITY = "typed-fields"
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


@once
def _made(step, identity: str | None, how: tuple[type[StepIdentity], bool, int | None]) -> StepIdentity:
    kind, cache, handed = how
    return kind._of(step, identity, cache=cache, handed=handed)


def by_content(value) -> bool:
    """Whether a cache can distinguish this configuration, including its callable bindings."""
    walk = _Described()
    walk.of(value)
    return walk.exact and walk.keyable


class _Described:
    """One graph of deciding fields for configuration, code and dependencies. A back edge
    names its node without visiting the fields or resolving the dependencies again."""

    def __init__(self) -> None:
        self.graph = Graph()
        self.held: dict[Callable | type, dict[Receiver | None, None]] = {}
        """The code reached, each a function's beside what it is called on where it is a method's."""
        self.dependencies: dict[int, Mapping[str, object]] = {}
        self.exact = self.keyable = True
        self.annotated: list[Annotated] = []
        self.imported: list[Imported] = []
        self.refusals: list[str] = []

    def code(self, holder: Callable | type, rows: Rows) -> str | None:
        """The digest of the code `holder`, a function or class of the user's, runs: its body, or its methods
        and its bases' (an inherited `__call__` among them), with what they read, so a helper they call that
        changes changes it, and an edit to its module that nothing reached touches leaves it as it was (row
        5862); what it reads of annotations kept beside (`annotated`), the data step's own by what its
        parameters take of its read (`rows`, `dew._annotations.rows_of`), a method's by what it is called
        on. None, and nothing exact, where that reaches a value no statement holds."""
        at = f"the data step code {holder.__module__}.{holder.__qualname__}"
        reached, *_ = [self._stated(holder, at, rows, receiver) for receiver in self.held[holder]]
        return None if reached is None else _hashed(reached)

    def _stated(self, value, at: str, rows: Rows, receiver: Receiver | None = None) -> str | None:
        """`value`, a user's code or a value that holds some, as the one statement of it states it
        (`dew._stated.stated`, which a traced program's identity reads too), without what that code reads of
        annotations, as every position records it, which is kept beside (`annotated`), as the code of the
        user's modules it imports is (`imported`). None where it has no statement, and nothing exact where it,
        or what it reads of annotations, has none."""
        left: Left = {}
        try:
            code = stated(value, at, placed=False, left=left, rows=rows, receiver=receiver)
        except Unestablished as refusal:
            self._refused(refusal)
            return None
        try:
            importing = [found for found in left.values() if found.imports]
            modules = imported_code([each for found in importing for each in found.imports],
                                    frozenset[str]().union(*(found.names for found in importing)), at,
                                    placed=False)
        except Unestablished as refusal:
            self._refused(refusal)
        else:
            if modules.code or modules.standing:
                whole = frozenset[str]().union(*(found.whole for found in importing))
                self.imported.append(Imported(
                    fingerprint(json_value(modules.code, "imported code")),
                    fingerprint(json_value(modules.standing, "standing values")),
                    {*modules.code, *(name.rpartition(".")[0] for name in modules.standing)} <= whole))
        reading = [found for found in left.values() if found.reads or found.unknown is not None]
        if reading:
            try:
                read = tuple((found.function, *found.answered(at)) for found in reading)
                self.annotated.append(Annotated(
                    _hashed(stated(read, at, placed=False)),
                    config_key("dew.data.annotations.v1", (read, tuple(mapping_orders(read))), at,
                               placed=False)))
            except Unestablished as refusal:
                self._refused(refusal)
        return code

    def _refused(self, refusal: Unestablished) -> None:
        self.exact = False
        self.refusals.append(str(refusal))

    def hold(self, holder: Callable | type, receiver: Receiver | None = None) -> None:
        """Code reached outside the versioned environment, including a local function's closure, and what a
        method is called on, or a class's instance (`receiver`, `dew._stated.called_on`)."""
        if inspect.isfunction(holder):
            if "<lambda>" in holder.__qualname__:
                self.exact = False
                return
            if "<locals>" in holder.__qualname__:
                self.held.setdefault(holder, {})[receiver] = None
                return
        module = holder.__module__
        if not module.startswith("dew.") and module != "builtins" and (
                module == "__main__" or _sources.own_source(module)):
            if _sources.source_file(holder) is None:
                self.exact = False
            else:
                self.held.setdefault(holder, {})[receiver] = None

    def of(self, value) -> JSON:
        if value is None or type(value) in (bool, int, str):
            return value
        if type(value) is float:
            return value if np.isfinite(value) else {"float": value.hex()}
        return self.graph.node(id(value), lambda: self._node(value))

    def _node(self, value) -> JSON:
        nested = {}

        def part(name: str, child) -> JSON:
            described = self.of(child)
            if dependencies := self.dependencies.get(id(child)):
                nested[name] = dependencies
            return described

        described = self._describe(value, part)
        if nested:
            self.dependencies.setdefault(id(value), nested)
        return described

    def _describe(self, value, part) -> JSON:
        kind = type(value)
        if isinstance(value, type):
            self.hold(value)
            named = f"{value.__module__}.{value.__qualname__}"
            return _dtype_class(named) or {"class": named}
        if isinstance(value, _Dependencies):
            self.dependencies[id(value)] = value.dependencies()
        if _sources.generated_instance(value):
            described: dict[str, JSON] = {"class": f"{kind.__module__}.{kind.__qualname__}"}
            if isinstance(value, _DeclaredIdentity) and value.identity:
                # A batch function can declare its code even when its containing
                # stage has no declaration. Its deciding fields still bind the rows.
                described["identity"] = value.identity
            else:
                receiver = called_on(value)
                self.hold(kind, receiver if receiver.fields.held else None)
            for name in _stated_fields(value):
                described[name] = part(name, getattr(value, name, None))
            return described
        if isinstance(value, _Dependencies):
            return json_value(self.dependencies[id(value)], kind.__qualname__)
        if isinstance(value, Enum):
            self.hold(kind)
            return {"enum": f"{kind.__module__}.{kind.__qualname__}", "name": value.name}
        if isinstance(value, list | tuple | Mapping):
            # A named tuple exposes fields and a defaultdict can supply absent labels.
            # Include the concrete container and both halves of each ordered entry.
            container: dict[str, JSON] = {}
            if kind not in (dict, list, tuple):
                container["type"] = part("type", kind)
            if isinstance(value, Mapping):
                container["mapping"] = [[part(f"key{i}", key), part(str(i), child)]
                                        for i, (key, child) in enumerate(value.items())]
            else:
                sequence = "list" if isinstance(value, list) else "tuple"
                container[sequence] = [part(str(i), child) for i, child in enumerate(value)]
            if isinstance(value, defaultdict):
                container["factory"] = part("factory", value.default_factory)
            return container
        if isinstance(value, np.dtype):
            return {"dtype": str(value)}
        if inspect.ismethod(value) or inspect.isbuiltin(value) or inspect.ismethodwrapper(value):
            if inspect.ismethod(value):
                self.hold(value.__func__, called_on(value.__self__, value.__func__))
                name = callable_name(value)
            elif value.__self__ is None or isinstance(value.__self__, types.ModuleType):
                return {"function": f"{value.__module__}.{value.__qualname__}"}
            else:
                name = value.__qualname__
            owner = self.of(value.__self__)
            if dependencies := self.dependencies.get(id(value.__self__)):
                self.dependencies[id(value)] = dependencies
            return {"method": name, "of": owner}
        if inspect.isfunction(value):
            identity = StepIdentity.of(value)
            self.exact &= identity.exact
            self.keyable &= identity.declared is not None
            if identity.declared is None:
                self.hold(value)
            return {"function": identity.semantic()}
        if isinstance(value, functools.partial):
            return {"partial": part("partial", value.func), "args": part("args", value.args),
                    "kwargs": part("kwargs", value.keywords)}
        if isinstance(value, operator.itemgetter | operator.attrgetter | operator.methodcaller):
            return {"operator": part("arguments", value.__reduce__())}
        if isinstance(value, _DeclaredIdentity) and value.identity:
            return {"identity": value.identity}
        # Scalars, arrays and wrapped functions have the same semantic form here
        # as in a closure. A value with no such form cannot certify exact resume.
        reached = self._stated(value, "a data step field", NO_STEPS)
        return ({"text": re.sub(r" at 0x[0-9a-fA-F]+", "", repr(value))} if reached is None
                else {"stated": reached})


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

    def annotated(self) -> list[list[Annotated]]:
        """What that code reads of annotations (`StepIdentity.annotated`), step by step alike."""
        return [list(step.annotated) for step in (*self.ran, *self.steps)]

    def imported(self) -> list[list[JSON]]:
        """The modules that code imports (`StepIdentity.imported`), step by step alike."""
        return [[each.stated for each in step.imported] for step in (*self.ran, *self.steps)]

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


PLAN_VERSION = 20
"""The plan version this Dew records and reads: each step's configuration described once, by its structure
(`structured`), in its manifest, each stage of its order held by the place of the step that describes it
(`referenced`), a store's order of lengths (`Source.lengths`) among its derived facts only where a step of
its pipeline packs by them (`dew.data.compile._derived`), and the code of steps outside Dew
(`_Described.code`)
and typed PRNG key implementations stated by Rime's versioned canonical digest (`canon:v4:...`,
`dew._stated.stated`). A run saved under another version resumes with the Dew that wrote it, or goes on from
its weights as a new run that reads its data afresh."""


def saved_identity(identity: str) -> str:
    """A plan's identity (`Plan.identity`) a position saved (a phases' position's finished phases,
    `dew.data.dataset.StepPhases`), as this Dew states it: a class an earlier Dew kept elsewhere, where its
    order's descriptions name it, by the path it has now (`dew._records.earlier_described_fields`), its
    parts' digests hashing the path it had (`fingerprint`), and none of the rules a plan is identified
    without (`SINCE`), which the first Dew to record one identified it by."""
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
    rules = record(held.get("rules", {}), "a saved identity's rules")
    if rules.keys() & set(SINCE):
        kept = {name: rule for name, rule in rules.items() if name not in SINCE}
        parts = json.dumps({**held, "rules": kept}, sort_keys=True)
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
                                       "where their batch or device steps changed, and this Dew begins one "
                                       f"at every phase: {_RESUMED}")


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

PASSES = "after-shuffle"
"""How a training read cut per share repeats an order that repeats nowhere where it begins with a whole
shuffle (`dew.data.analysis._Lowering.passes_at`): past that shuffle, each pass drawing each of the share's
rows once in an order of its own. A Dew before it repeated the share under the shuffle, which drew its rows
with replacement, and a read restored to a position that Dew saved, which names none, reads on so (`SINCE`).
Taken only where such a shuffle stands."""

STREAM_PASSES = "own-epoch"
"""How a repeat of a stream reads the indexed rows under it (`dew.data.passes.Passes`): each pass its own
pass of them, as a repeat of those rows reads them, a shuffle's draws and a random step's anew, rows that
never end read on where the last pass left them (`dew.data.mixing.ENDLESS`), where every other step restarts
each pass as it started the first (a pack ends each pass with what it holds). A Dew
before it replayed the first pass's draws in every pass, and a read restored to a position that Dew saved,
which names none, reads on so (`SINCE`). Taken wherever a stream is repeated. A random step over the stream
itself draws each pass anew only by `STREAM_DRAWS`."""

STREAM_DRAWS = "pass-counted"
"""How a random step draws over a stream a repeat reads each pass of as its own (`STREAM_PASSES`): from the
rows it drew for in every pass before (`dew.data.passes.Drawn`), as a read of indexed rows and the read's own
repeat draw, so each pass draws anew. A Dew before it drew each pass's rows as its first pass drew them, and
a read restored to a position that Dew saved, which names none, reads on so (`SINCE`; row 21652). Taken
wherever a random step draws over a stream."""

NATIVE_DRAWS = "pass-counted"
"""How a random step a program's own Grain step makes (`Pipeline.grain`) draws over a stream a repeat reads
each pass of as its own: from the rows it drew for in every pass before (`dew.data.passes.Drawn`), wherever
among that step's datasets it draws, as `STREAM_DRAWS` has Dew's own random steps draw, and every random
step's draws carried on where an elastic order opens its stream afresh each pass
(`dew.data.elastic_order._StreamOrder`). A Dew before it drew each pass's rows as its first pass drew them,
and a read restored to a position that Dew saved, which names none, reads on so (`SINCE`; row 21676). Taken
wherever a program's Grain step makes a stream, and wherever an elastic order reads one."""

NATIVE_PASSES = "own-pass"
"""How a program's own Grain step reads each pass a repeat reads as its own: its input, opened afresh within
it (a program's lazy iterator), draws on from the counts the rewind handed it (`dew.data.passes.Drawn`, row
21691), and each of Grain's conversions of indexed rows within it reads them a pass at a time, as Dew's own
read of indexed rows does (`dew.data.passes.passing`, row 21695). A Dew before it opened each afresh and read
each pass's conversion from its first row, so each pass drew as the first, and a read restored to a position
that Dew saved, which names none, reads on so (`SINCE`). Taken wherever a program's Grain step makes a
stream."""

DRAW_RULES: Mapping[str, str] = {"stream_draws": STREAM_DRAWS, "native_draws": NATIVE_DRAWS,
                                 "native_passes": NATIVE_PASSES}
"""Each rule of how a random step draws over a stream past a repeat's pass, by its name."""

LOWERED = ("windows", "completion", "passes", "stream_passes", "stream_draws", "native_draws",
           "native_passes")
"""The rules a read's lowering takes as it makes its datasets (`dew.data.lowering._Build.noted`): how a window
shuffle by index windows each pass (`WINDOWS`), how a reorder holds the counts of its examples where it
holds them otherwise than a Dew before it did (`dew.data.completion.HOLDING`), where a read cut per share
repeats past its whole shuffle (`PASSES`), how a repeat of a stream reads its passes (`STREAM_PASSES`), and
how a random step over a stream draws each pass (`STREAM_DRAWS`, `NATIVE_DRAWS`, `NATIVE_PASSES`). A reader
names them in the positions it saves and compares them as it restores one (`lowered_alike`), on the read it
makes there."""


def lowered_alike(saved: Mapping[str, object], noted: Mapping[str, str]) -> None:
    """Refuse a saved plan whose rules a read's lowering takes (`LOWERED`) are not those this read's lowered
    datasets took (`noted`), naming each: its rows come next otherwise."""
    held = record(saved.get("rules", {}), "saved data plan rules")
    differ = [name for name in LOWERED if held.get(name) != noted.get(name)]
    if differ:
        read = "; ".join(f"{name} {held.get(name)!r} where this read takes {noted.get(name)!r}"
                         for name in differ)
        raise PlanChanged(tuple(f"rules.{name}" for name in differ),
                          f"the saved data position read by other rules ({read}), which decide other rows "
                          f"next (docs/design/data.md, the rules): {_RESUMED}")


def lowered(plan: Mapping[str, object], noted: Mapping[str, str], unnamed: frozenset[str] = frozenset()
            ) -> Mapping[str, object]:
    """`plan`, a reader's plan record, naming the rules its lowered datasets took (`noted`, `LOWERED`), none
    of those the position it was restored to names none of, and the earlier values it names (`unnamed`)."""
    if not (noted or unnamed):
        return plan
    rules = record(plan.get("rules", {}), "data plan rules")
    named = {name: value for name, values in EARLIER.items() for value in values
             if earlier(name, value) in unnamed}
    held = {name: rule for name, rule in rules.items() if name not in unnamed and name not in named}
    return {**plan, "rules": {**held, **named, **noted}}


SINCE = ("balance_work", "balance_fields", "passes", "stream_passes", "stream_draws", "native_draws",
         "native_passes")
"""The rules a position names only since Dew came to record them, each a way of reading beside an earlier one
a read still takes: a balance's work of the windows a step lays out (`dew.data.pipeline.WorkBalance.LAID`),
the name a balance reads its field by (`dew.data.pipeline.WorkBalance.CARRIED`), where a read cut per
share repeats past its whole shuffle (`PASSES`), how a repeat of a stream reads its passes
(`STREAM_PASSES`), and how a random step over a stream draws each pass (`STREAM_DRAWS`, `NATIVE_DRAWS`). A
read restored to a position naming none (`unnamed`) reads on to its end as the Dew that saved it did, and
saves positions that name none; one naming another way is refused as any rule's is. A plan is identified
without them (`Plan.parts`), as a saved run's finished phases were before Dew recorded them."""


EARLIER: Mapping[str, tuple[str, ...]] = {
    "balance_fields": (WorkBalance.ARRIVING, WorkBalance.PROJECTED, WorkBalance.LAYOUTS)}
"""Values a rule held under an earlier Dew whose reading this Dew still takes: a read restored to a position
naming one reads on by it, as that Dew read, to its end, and names it in the positions it saves; this Dew's
plan states its own value (`dew.data.pipeline.WorkBalance.ARRIVING`, `PROJECTED` and `LAYOUTS` beside
`CARRIED`)."""


def earlier(name: str, value: str) -> str:
    """How `unnamed` holds rule `name` a position names by `value`, an earlier one (`EARLIER`)."""
    return f"{name}={value}"


def unnamed(saved: Mapping[str, object] | None) -> frozenset[str]:
    """The rules (`SINCE`) `saved`, a saved plan, names none of, and each it names by an earlier value
    (`EARLIER`, as `earlier` holds it); none where a position holds no plan."""
    if saved is None:
        return frozenset()
    held = record(saved.get("rules", {}), "saved data plan rules")
    return frozenset({*(name for name in SINCE if name not in held),
                      *(earlier(name, value) for name, values in EARLIER.items()
                        if isinstance(value := held.get(name), str) and value in values)})


def _block_starts(lengths: Sequence[int | None], pinned: Sequence[int | None], end: int) -> list[int | None]:
    """Where each of the blocks laid one after another over `end` places starts: where it is `pinned`, past
    the block before it, or before the block after it, by the `lengths` that are known; None where none of
    them says."""
    starts = list(pinned)
    at: int | None = 0
    for place, length in enumerate(lengths):
        starts[place] = at if starts[place] is None else starts[place]
        at = None if (start := starts[place]) is None or length is None else start + length
    at = end
    for place, length in reversed(list(enumerate(lengths))):
        if starts[place] is None and at is not None and length is not None:
            starts[place] = at - length
        at = starts[place]
    return starts


def _referenced_places(order: JSON) -> Iterator[int]:
    """The places of its manifest's steps that `order`, as a plan's record holds it (`referenced`), holds its
    stages by, its corpora's first."""
    match order:
        case list():
            for entry in order:
                yield from _referenced_places(entry)
        case dict():
            for name, entry in order.items():
                if name != "stages":
                    yield from _referenced_places(entry)
            stages = order.get("stages")
            for stage in stages if isinstance(stages, list) else ():
                if (place := _place(stage)) is not None:
                    yield place


def _computes(step: Mapping[str, JSON]) -> str:
    """What a step computes, as a manifest records it: its identity but its modules' bytes."""
    return json.dumps({name: value for name, value in step.items() if name != "modules"}, sort_keys=True)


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
    member_steps: Mapping[str, tuple[StepIdentity, ...]] = dataclasses.field(
        default_factory=dict, compare=False, repr=False, kw_only=True)
    """Each member's steps, by its key as `members` holds it, whose code its digest there states by their own
    modules' bytes alone (`_code`)."""

    def record(self) -> dict[str, JSON]:
        """The plan as a position holds it, its order's stages held by their steps' places in its manifest
        (`referenced`)."""
        manifest = self.manifest.semantic()
        return {
            "rules": dict(self.rules),
            "version": PLAN_VERSION,
            "lowering": self.lowering,
            "manifest": manifest,
            **self._saved_code(),
            "order": referenced(self.spelled_order(), _identities(manifest["steps"])),
            **self._facts(self.topology),
        }

    def _saved_code(self) -> dict[str, JSON]:
        """`_code` as a position records it: the modules its steps import (`imported`) among it where any
        imports one, so a plan of none is saved as it was before Dew recorded them."""
        imports = any(map(any, self.manifest.imported()))
        return {part: held for part, held in self._code().items() if part != "imported" or imports}

    def _code(self) -> dict[str, JSON]:
        """What decides its steps' rows that their identities do not state: each one's own code
        (`Manifest.code`), the code it `reached`, what that reads of annotations (`annotated`) and the modules
        it imports (`imported`), step by step; of a mix that keeps its members by key, those three once, by
        member, so an unchanged mix and one whose members changed are compared alike."""
        if not self.member_steps:
            return self._listed_code()
        return {"code": [*self.manifest.code()],
                "reached": {key: [[*step.held] for step in steps]
                            for key, steps in self.member_steps.items()},
                "annotated": {key: [[each.stated for each in step.annotated] for step in steps]
                              for key, steps in self.member_steps.items()},
                "imported": {key: [[each.stated for each in step.imported] for step in steps]
                             for key, steps in self.member_steps.items()}}

    def _listed_code(self) -> dict[str, JSON]:
        """`_code`, each a list of the manifest's steps' alike."""
        return {"code": [*self.manifest.code()], "reached": [[*held] for held in self.manifest.held()],
                "annotated": [[each.stated for each in step] for step in self.manifest.annotated()],
                "imported": [[*step] for step in self.manifest.imported()]}

    def _facts(self, topology: Mapping[str, object]) -> dict[str, JSON]:
        return {"derived": json_value(self.derived, "derived"), "topology": json_value(topology, "topology"),
                "rejections": self.rejections, "cache": list(self.cache), "volatile": self.volatile,
                "members": json_value(self.members, "members"), "exact": self.manifest.exact}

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
        and a list's entries, such as each source's content and each step's identity, one by one. The rules a
        read restored to an earlier position goes on without are no part of it (`SINCE`). What its steps' code
        reads of annotations is among them where any reads some, and the modules it imports where
        any imports one: a plan of none is identified as it was before Dew recorded them, as a saved run's
        finished phases are (`dew.data.dataset.StepPhases`)."""
        topology = {name: value for name, value in self.topology.items() if name != "share"}
        rules: dict[str, JSON] = {name: rule for name, rule in self.rules.items() if name not in SINCE}
        recorded: dict[str, JSON] = {"rules": rules, "lowering": self.lowering, **self._facts(topology)}
        parts = {**{name: _digests(value) for name, value in recorded.items()},
                 **{f"manifest {name}": _digests(value)
                    for name, value in self.manifest.semantic().items()}}
        annotated = [[each.agreed[-12:] for each in step] for step in self.manifest.annotated()]
        imported = [[each.code[-12:] + each.standing[-12:] for each in step.imported]
                    for step in (*self.manifest.ran, *self.manifest.steps)]
        return {**parts, **{part: json_value(held, part) for part, held in (
            ("annotated", annotated), ("imported", imported)) if any(held)}}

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
            refusals = [refusal for step in (*self.manifest.ran, *self.manifest.steps)
                        for refusal in step.refusals]
            raise PlanChanged(
                ("exact",),
                "data plan contains a step without stable identity or a store given no name "
                "(from_grain(..., identity=), from_iter(..., identity=)), which an exact resume cannot "
                f"check{f' ({'; '.join(refusals)})' if refusals else ''}; name it (a step "
                "identity='name@version'), or resume relaxed (`data_resume='relaxed'`)")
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
            if previous.get(name) != self.derived.get(name):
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
        code = self._changed_code(saved, resume, edited=edited is not None)
        self._volatility_admitted(resume)
        if edited:
            _log.warning("resuming a mixture whose members changed: %s", ", ".join(edited))
        return code + (edited or ())

    def _changed_code(self, saved: Mapping[str, object], resume: DataResume, *, edited: bool
                      ) -> tuple[str, ...]:
        """Unversioned external steps whose code changed since `saved`: each step's own (`Manifest.code`),
        what it reaches (`Manifest.held`), what that reads of annotations (`Manifest.annotated`) or the
        modules it imports (`Manifest.imported`), which a position saved before Dew recorded either cannot
        say, but of a module `held` states whole (`Imported.attested`); of a mix, the members it keeps,
        whether its members or weights were `edited` or not."""
        changed: dict[str, dict[str, None]] = {
            "code": {}, "annotations": {}, "unrecorded": {}, "imports": {}, "standing": {}, "unattested": {}}

        def compared(name: str, was: Mapping[str, JSON], now: Mapping[str, JSON],
                     steps: Sequence[StepIdentity]) -> None:
            if any(part in was and was[part] != now[part] for part in ("code", "reached") if part in now):
                changed["code"][name] = None
            read = now["annotated"]
            if "annotated" in was and was["annotated"] != read:
                changed["annotations"][name] = None
            elif "annotated" not in was and isinstance(read, list) and any(read):
                changed["unrecorded"][name] = None
            if "imported" in was and was["imported"] != now["imported"]:
                changed["standing" if _files(was["imported"]) == _files(now["imported"]) else "imports"][
                    name] = None
            elif "imported" not in was and not all(each.attested for step in steps for each in step.imported):
                changed["unattested"][name] = None

        parts = {part: json_value(saved[part], f"saved data {part}")
                 for part in ("code", "reached", "annotated", "imported") if part in saved}
        members = {part: record(held, f"saved data {part}") for part, held in parts.items()
                   if isinstance(held, dict)}
        if members or edited:
            now = {part: record(held, part) for part, held in self._code().items() if part != "code"}
            if not members:
                members = {"reached": self._reached_by_member(saved)}
            for key in sorted(self.member_steps.keys() & members["reached"].keys()):
                compared(f"member {key}" if key else "mixture",
                         {part: json_value(held.get(key), part) for part, held in members.items()},
                         {part: json_value(held[key], part) for part, held in now.items()},
                         self.member_steps[key])
        else:
            listed_now = {part: listed(held, part, read=json_value, what="each step's code")
                          for part, held in self._listed_code().items()}
            before = {part: listed(held, f"saved data {part}", read=json_value, what="each step's code")
                      for part, held in parts.items()}
            for at, step in enumerate((*self.manifest.ran, *self.manifest.steps)):
                compared(step.name, {part: held[at] for part, held in before.items() if at < len(held)},
                         {part: held[at] for part, held in listed_now.items()}, (step,))
        found = tuple(f"{kind}.{name}" for kind, names in changed.items() for name in names)
        if found and resume != "relaxed":
            told = {"code": "the code of data step {} changed since the position was saved",
                    "annotations": "the annotations the code of data step {} reads changed since the "
                                   "position was saved",
                    "unrecorded": "the position was saved before Dew recorded the annotations the code of "
                                  "data step {} reads, so whether they changed is not known",
                    "imports": "a module the code of data step {} imports changed since the position was "
                               "saved",
                    "standing": "what a loaded module that the code of data step {} imports holds beyond "
                                "what its file says is not what it was when the position was saved: a "
                                "program set it, or the module was loaded in one process and not in the "
                                "other",
                    "unattested": "the position was saved before Dew recorded the modules the code of data "
                                  "step {} imports, so whether they changed is not known"}
            why = "; ".join(told[kind].format(", ".join(names)) for kind, names in changed.items() if names)
            raise PlanChanged(
                found,
                f"{why}, and it declares no identity saying it computes the same; declare one "
                "(identity='name@version') to resume exactly, or resume relaxed (`data_resume='relaxed'`)")
        return found

    def _reached_by_member(self, saved: Mapping[str, object]) -> dict[str, JSON]:
        """The code each step of each member this mix keeps reached, of a position an earlier Dew of this
        version saved, which held each step's by its place alone: the steps a memory read ran, then the
        plan's own, each the members' in their order and then the mixture's. A member's lie where its order
        names one of them (`referenced`), or beside those of a member that is placed so, however many of its
        first a read had run; where neither says, wherever its steps are, if they reached one code there.
        None where that does not tell which were its own, which is a change: another member's, through a
        closure of the same step over another value (`make_offset(1)` and `make_offset(2)`), were taken for
        them (row 20954)."""
        # Imported here: the analysis that keys a mixture's members (`_member_keys`) imports this module.
        from dew.data.analysis import _member_keys

        def order_of(order: Mapping[str, object]) -> dict[str, JSON]:
            names = listed(order.get("members", []), "a mixture's members", read=json_value, what="a name")
            corpora = listed(order.get("corpora", []), "a mixture's orders", read=json_value, what="an order")
            return dict(zip(_member_keys([str(name) for name in names]), corpora, strict=True))

        steps = _identities(record(saved.get("manifest"), "saved data manifest").get("steps", []))
        reached = listed(saved.get("reached"), "saved data reached", read=json_value, what="each step's code")
        own, ran = [_computes(step) for step in steps], len(reached) - len(steps)
        if ran < 0:
            raise ValueError(f"a saved position holds the code of {len(reached)} steps, and its manifest's "
                             f"are {len(steps)}")
        saved_orders = order_of(record(saved.get("order"), "saved order"))
        orders = order_of(record(json_value(self.spelled_order(), "order"), "order"))
        blocks = (*saved_orders, "")
        pinned: list[int | None] = []
        fits: list[list[tuple[int, int]]] = []
        for key in blocks:
            # Where its first step lies among the plan's own, by the place its order names one of them at.
            computes = [_computes(step.semantic()) for step in self.member_steps.get(key, ())]
            there = next(_referenced_places(saved_orders.get(key)), None) if computes and key else None
            here = None if there is None else next(_referenced_places(referenced(orders[key], [
                {name: json_value(value, name) for name, value in step.semantic().items()}
                for step in self.member_steps[key]])), None)
            first = None if there is None or here is None else there - here
            # Each count of its first steps a read may have run, with each place the rest lie at.
            most = min(len(computes) if here is None else here, ran) if key else 0
            pinned.append(first)
            fits.append([(count, at) for count in range(most + 1)
                         for at in (range(len(own) - len(computes) + count + 1) if first is None else
                                    [first + count])
                         if at >= 0 and own[at:at + len(computes) - count] == computes[count:]])
        counts = [counted.pop() if key in self.member_steps
                  and len(counted := {count for count, _ in fit}) == 1 else None
                  for key, fit in zip(blocks, fits, strict=True)]
        ran_at = _block_starts(counts, [None] * len(blocks), ran)
        own_at = _block_starts(
            [None if count is None else len(self.member_steps[key]) - count
             for key, count in zip(blocks, counts, strict=True)],
            [None if first is None or count is None else first + count
             for first, count in zip(pinned, counts, strict=True)], len(own))
        found: dict[str, JSON] = {}
        for key, fit, before, after in zip(blocks, fits, ran_at, own_at, strict=True):
            if key not in self.member_steps:
                continue
            codes = [[*reached[start:start + count],
                      *reached[ran + at:ran + at + len(self.member_steps[key]) - count]]
                     for count, at in fit if after is None or at == after
                     for start in (range(ran - count + 1) if before is None else [before])]
            found[key] = codes[0] if codes and all(code == codes[0] for code in codes) else None
        return found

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
        compares itself (`dew.data.readers._PerShare.set_state`), those a reader's lowering takes
        (`LOWERED`, `lowered_alike`), which it compares once it is lowered, and those `saved` was written
        before Dew recorded (`SINCE`), which the reader reads on without, or names by an earlier value it
        reads on by (`EARLIER`), are not compared here."""
        apart = {"grain", *LOWERED, *(name for name in SINCE if name not in saved),
                 *(name for name, values in EARLIER.items() if saved.get(name) in values)}
        differ = [name for name in sorted((set(saved) | set(self.rules)) - apart)
                  if saved.get(name) != self.rules.get(name)]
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
            # Members read in another order are edited too: a tie in the deficit scheduler goes to the member
            # read first (docs/design/data.md, rejection and accounting).
            case {"weights": weights} if (before != self.members or weights != self.order.get("weights")
                                          or order.get("members") != self.order.get("members")):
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

