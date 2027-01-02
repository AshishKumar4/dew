"""A data step's identity (`dew.data.plan.StepIdentity`), which an exact resume holds: the code a step of the
user's own reaches where it declares no identity, and every value it holds."""

from __future__ import annotations

import dataclasses
import importlib.machinery
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from string import Template
from types import ModuleType
from uuid import uuid4

import numpy as np
import pytest
from reader_support import resumed_changes, saved_after_one
from saved_code import CONFIGURED, MEMBERS, SAVED, Members, mixed, shifting

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Configured, Pipeline
from dew.data.plan import PlanChanged
from dew.data.sources import Memory

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)
ROWS = Memory(tuple({"id": np.int32(index)} for index in range(8)))
"""Eight records a resumed function step reads."""


def read_step(step, *, read: str = "indexed", resume: str = "exact", identity: str | None = None,
              through: Callable[..., Pipeline] = Pipeline.map):
    pipeline = through(Pipeline(ROWS), step, **({} if identity is None else {"identity": identity}))
    return compile(pipeline.shuffle(0).repeat().batch(2), read=read, loading=READ,
                   resume=resume).train(DataPartition())


def refused(reader, state: bytes) -> bool:
    """Whether an exact `reader` refuses `state`."""
    try:
        return resumed_changes(reader, state) is None
    except ValueError:
        return True


# --- the code a step reaches ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Calling:
    """A step whose field holds a callable object, which it calls on each record."""

    shift: object

    def __call__(self, row):
        return self.shift(row)


@dataclasses.dataclass(frozen=True)
class Applying:
    """A step whose field holds a class, which it makes and calls on each record."""

    kind: type

    def __call__(self, row):
        return self.kind()(row)


@dataclasses.dataclass(frozen=True)
class Dispatch:
    steps: dict

    def __call__(self, row):
        return max(self.steps, key=self.steps.__getitem__)(row)


SHIFT = """import dataclasses


def shifted(row):
    return {**row, "id": row["id"] + $by}


def shifting(metadata):
    return shifted


@dataclasses.dataclass(frozen=True)
class Shifting:
    def __call__(self, row):
        return {**row, "id": row["id"] + $by}
"""
BASE_STEP = """import dataclasses


@dataclasses.dataclass(frozen=True)
class Step:
    def __call__(self, row):
        return {**row, "id": row["id"] + 1}
"""
CHILD_STEP = """import dataclasses

from $m0 import Step as Base


@dataclasses.dataclass(frozen=True)
class Step(Base):
    def __call__(self, row):
        return {**row, "id": row["id"] + $by}
"""
"""A step of a class whose base, of another of the user's modules, has its name."""

CYCLIC = {
    "mapping": """settings = {"delta": $delta}
settings["self"] = settings


def shifted(row):
    return {**row, "id": row["id"] + settings["delta"]}
""",
    "list": """CYCLE = [$delta]
CYCLE.append(CYCLE)


def shifted(row):
    return {**row, "id": row["id"] + CYCLE[0]}
""",
    "registry": """REGISTRY = {}


def shifted(row):
    return {**row, "id": row["id"] + REGISTRY["delta"]}


REGISTRY["step"] = shifted
REGISTRY["delta"] = $delta
""",
    "singleton": """import dataclasses


@dataclasses.dataclass(frozen=True)
class Config:
    delta: int = $delta


Config.DEFAULT = Config()


def shifted(row):
    return {**row, "id": row["id"] + Config.DEFAULT.delta}
"""}
"""A step's module whose global holds itself: a mapping one of whose values is the mapping, a list that holds
itself, a registry holding the step that reads it and a singleton its class holds."""

GENERATED = """import dataclasses
import typing
from typing import Annotated, ClassVar

import attrs


@dataclasses.dataclass(frozen=True, slots=True)
class Offset:
    by: int = $by
    __scale: int = $scale


@dataclasses.dataclass(frozen=True, slots=True)
class Base:
    over: int = 1


@dataclasses.dataclass(frozen=True, slots=True)
class Child(Base):
    over: int = $over


@dataclasses.dataclass(frozen=True$slots)
class Listed:
    values: list = dataclasses.field(default_factory=lambda: [$value])


@dataclasses.dataclass(frozen=True)
class Plain:
    by: int = 1
    scale: ClassVar[int] = 1


@attrs.define(frozen=True$attrs_eq)
class Ranged:
    span: int = $span
    marks: list = attrs.Factory(lambda: [$mark])
    scaled: int = attrs.field(default=1, converter=lambda value: value * $factor)


@attrs.define
class Hooked:
    scaled: int = attrs.field(default=1, on_setattr=lambda instance, attribute, value: value * $hook)


@attrs.define(on_setattr=lambda instance, attribute, value: value * $classhook)
class ClassHooked:
    scaled: int = 1


@attrs.define(frozen=True)
class Flagged:
    value: int = attrs.field(eq=$flag)
    other: int = 0


@attrs.define(frozen=True)
class Piped:
    value: int = attrs.field(default=1, converter=attrs.converters.pipe(
        attrs.Converter(lambda value: value * $pipe)))


@attrs.define(frozen=True)
class Holder:
    count: int = 1


@attrs.define
class Unset:
    late: int = attrs.field(init=False)


HELD = Unset()


@attrs.define(frozen=True, order=True)
class Keyed:
    value: int = attrs.field(eq=lambda value: value % $modulus, order=lambda value: value * $sign)
    checked: int = attrs.field(default=1, validator=attrs.validators.and_(
        attrs.validators.instance_of($kinds), attrs.validators.ge(0)))


@dataclasses.dataclass(frozen=True, eq=$eq)
class Compared:
    value: int = 1


@dataclasses.dataclass(frozen=True)
class Fielded:
    value: int = dataclasses.field(default=1, compare=$compare)
    other: int = 0


@dataclasses.dataclass(frozen=True)
class KeywordOnly:
    value: int = dataclasses.field(default=1, kw_only=$keyword)


@attrs.define(frozen=True)
class SelfMade:
    made: list = attrs.Factory(lambda *handed: [len(handed)], takes_self=$takes_self)


@attrs.define(frozen=True)
class Typed:
    value: $annotation = attrs.field(default=2, converter=attrs.Converter(
        lambda value, field: value * (2 if field.type is int else 3), takes_field=True))


@attrs.define(frozen=True)
class Aliased:
    value: int = attrs.field(default=1, alias="$alias")


@attrs.define
class Untouched:
    value: int = attrs.field(default=1, on_setattr=attrs.setters.NO_OP)


@dataclasses.dataclass(frozen=True)
class Shifting:
    held: object = Holder()

    def __call__(self, row):
        hooked, classhooked = Hooked(), ClassHooked()
        hooked.scaled = classhooked.scaled = 2
        total = (Offset().by * Offset()._Offset__scale + Child().over + int(Listed().values[0])
                 + Plain.by * Plain.scale + Ranged().span + Ranged().marks[0] + Ranged().scaled
                 + hooked.scaled + int(Keyed(1) == Keyed(3)) + int(Keyed(1) < Keyed(3)) + Keyed(1).checked
                 + classhooked.scaled + int(Flagged(1) == Flagged(3)) + int(HELD is not None)
                 + int(Compared() == Compared()) + int(Fielded(1) == Fielded(3)) + int(Ranged() == Ranged())
                 + Piped().value + self.held.count + len(KeywordOnly.__match_args__) + SelfMade().made[0]
                 + Typed().value + Aliased(**{Aliased.__attrs_attrs__[0].alias: 4}).value
                 + Untouched().value)
        return {**row, "id": row["id"] + total}
"""
"""A class step of the user's file building classes generators made, each with a default or a factory its
code reads: a slotted dataclass's field and its name-mangled field, a slotted child's override of its base's
default, a default factory, plain or slotted, a plain dataclass's default and class variable, an attrs class's
default, factory, converter, setter hook, eq and order keys and validators of attrs' own, and a field attrs'
setter leaves as it is (`attrs.setters.NO_OP`)."""

GENERATED_AT = {"by": 1, "scale": 1, "over": 20, "value": 3, "slots": "", "span": 2, "mark": 5, "factor": 7,
                "hook": 7, "modulus": 2, "sign": 1, "kinds": "int", "classhook": 7, "flag": "True",
                "eq": "True", "compare": "True", "pipe": 3, "attrs_eq": "", "keyword": "False",
                "takes_self": "False", "annotation": "list[Annotated[int, 'tag']] | None", "alias": "value"}

SCRIPTED = """import dataclasses

LEARNING_RATE = $rate


class Meta(type):
    scale = $scale


class Scaled(metaclass=Meta):
    pass


@dataclasses.dataclass(frozen=True)
class Settings:
    values: list = dataclasses.field(default_factory=lambda: [$value])


@dataclasses.dataclass(frozen=True)
class Stepping:
    def __call__(self, row):
        return {**row, "id": row["id"] + Settings().values[0] * Scaled.scale * $times}
"""
REACHING = """import dataclasses


def delta():
    return $by


def unread():
    return $other


@dataclasses.dataclass(frozen=True)
class Reaching:
    def __call__(self, row):
        return {**row, "id": row["id"] + delta()}
"""
CALLER = """import dataclasses

import grain.python as grain

from $m0 import Reaching, delta


@dataclasses.dataclass(frozen=True)
class Child(Reaching):
    pass


def shifted(row):
    return {**row, "id": row["id"] + delta()}


@dataclasses.dataclass(frozen=True)
class Shifting(grain.MapTransform):
    def map(self, element):
        return {**element, "id": element["id"] + delta()}
"""
"""A module of the user's whose steps run `REACHING`'s `delta`: a class inheriting its `__call__`, a function
calling it, and a Grain transform (`abc.ABC`'s) calling it."""


KINDS = """Kind = $kind
"""
SCHEMA = """import functools
import typing

from $m0 import Kind


class RowSchema:
    id: Kind


class Bare:
    pass


def refusing(format):
    raise AssertionError("asked for annotations no step reads")


class Reached:
    scale = 1
    size: int


Reached.__annotate__ = refusing


def shaped(id: Kind):
    raise NotImplementedError


@functools.wraps(shaped)
def wrapping(*given):
    return shaped(*given)


wrapping.__annotations__ = {"return": int}


class Kinded(type):
    id: int


$then
"""
CONVERTING = """import dataclasses
import inspect
import typing

import attrs

from $m1 import Bare, Kinded, Reached, RowSchema, shaped, wrapping


@dataclasses.dataclass(frozen=True)
class Times:
    by: dict

    def __call__(self, value):
        return value * self.by["id"]


TIMES = Times({"id": 1})


def converted(row, hints):
    return {**row, **{name: hint(row[name]) for name, hint in hints.items()}, "bare": Bare.__name__}


def hinted(row):
    return converted(row, typing.get_type_hints(RowSchema))


def defaulted(row, *, schema=RowSchema):
    # What a row holds is asked anything: it leads to no step.
    return converted({**row, "id": row["id"].__array__()}, typing.get_type_hints(schema))


def drawn(row, rng=None, schema=RowSchema, *, times=1):
    made = converted(row, typing.get_type_hints(schema))
    return made if times == 1 else drawn(made, rng, schema=schema, times=times - 1)


@dataclasses.dataclass(frozen=True)
class Taking:
    def __call__(self, row, schema=RowSchema):
        return converted(row, schema.__annotations__)


taking = Taking()


@dataclasses.dataclass(frozen=True)
class Cast:
    schema: type

    def __call__(self, row):
        return converted(row, self.hints())

    def hints(self):
        return typing.get_type_hints(self.schema)


@dataclasses.dataclass(frozen=True, slots=True)
class Slotted:
    cast: Cast

    def __call__(self, row):
        schema = self.cast.schema
        return converted(row, schema.__annotations__)


@dataclasses.dataclass(frozen=True)
class Paired:
    first: Cast
    second: Cast

    def __call__(self, row):
        return self.second({**row, "first": len(self.first.hints())})


@attrs.frozen
class Attributed:
    schema: type

    def __call__(self, row):
        return converted(row, typing.get_type_hints(self.schema))


cast, slotted, attributed = Cast(RowSchema), Slotted(Cast(RowSchema)), Attributed(RowSchema)
paired = Paired(Cast(Bare), Cast(RowSchema))


def casting(row):
    return cast(row)


def reaching(row):
    return converted(row, typing.get_type_hints(cast.schema))


def held(row):
    schema = RowSchema
    return converted(row, schema.__annotations__)


def asked(row):
    return converted(row, getattr(RowSchema, "__annotations__"))


def inspected(row):
    return converted(row, inspect.get_annotations(RowSchema, eval_str=True))


def computed(row):
    return converted(row, getattr(RowSchema, "_".join(("_", "annotations", "_"))))


def signed(row):
    takes = inspect.signature(shaped).parameters
    return converted(row, {name: each.annotation for name, each in takes.items()})


def unwrapped(row):
    return {**row, "id": inspect.signature(wrapping, follow_wrapped=False).return_annotation(row["id"])}


def specified(row):
    return {**row, "id": inspect.getfullargspec(wrapping).annotations["return"](row["id"])}


class Converter(metaclass=Kinded):
    id: str

    @classmethod
    def attribute(cls, row):
        return {**row, "id": cls.__class__.__annotations__["id"](row["id"])}

    @classmethod
    def call(cls, row):
        return {**row, "id": typing.get_type_hints(type(cls))["id"](row["id"])}

    def dispatched(self, row):
        return getattr(self, "".join(("attri", "bute")))(row)

    @classmethod
    def names(cls, row):
        return {**row, "id": getattr(getattr(cls, "__class__"), "__annotations__")["id"](row["id"])}


def stored(row):
    return {**row, "fields": len(vars(RowSchema)["__annotations__"])}


def scaled(row):
    scale = Reached.scale * vars(Reached)["scale"] * getattr(Reached, "scale")
    static = inspect.getattr_static(Reached, "__annotations__", None) is not None
    return {**row, "id": TIMES(row["id"]) * scale, "static": static}
"""
"""A module of the user's whose steps convert a row by the annotations of another module's class (`SCHEMA`),
each reading them its own way, by a name it computes among them, of a default its read hands nothing in place
of (`defaulted`, `drawn`, `taking`), or of a field a frozen instance holds (`cast`, one of two of its class
in `paired`, a slotted one's own in `slotted`, attrs' in `attributed`; from a function in `casting` and
`reaching`), or by a function's (`signed`) or a wrapper's own (`unwrapped`, `specified`), or by its class's
own class (`Converter`), the hint an alias a
third holds (`KINDS`), `then` what the class's module does to it once made; one (`stored`) that reads
those the class itself holds; and one (`scaled`) reaching a class whose annotations nothing may ask, by a
lookup that makes none among others, and calling an object no set holds."""
ASSIGNED = ("RowSchema.__annotations__ = {'id': float}", "RowSchema.__annotations__['id'] = float",
            "RowSchema.__annotations__.clear()")
READ_BEFORE = ("typing.get_type_hints(RowSchema), typing.get_type_hints(Bare)",
               "RowSchema.__annotations__, Bare.__annotations__")


@dataclasses.dataclass(frozen=True)
class Edited:
    """A step of the user's own files, their `sources` each a module a later one may import (`$m0`), its
    blanks as `at` fills them when a run saves; the edits that change what the step computes (`changes`), a
    class's attributes set as the process runs that do (`assigned`), and the edits of what it reaches none of
    (`keeps`); and what a relaxed resume `names` a change."""

    sources: tuple[str, ...]
    step: Callable[..., object]
    at: Mapping[str, object]
    changes: tuple[Mapping[str, object], ...] = ()
    keeps: tuple[Mapping[str, object], ...] = ()
    assigned: tuple[tuple[str, str, object], ...] = ()
    reads: tuple[str, ...] = ("indexed",)
    identity: str | None = None
    script: bool = False
    names: str = "code."
    through: Callable[..., Pipeline] = Pipeline.map


BOTH = ("indexed", "memory")
"""A plan names the step where a read runs it, and a memory read's rows the steps that made them."""
BY = {"at": {"by": 1}, "changes": ({"by": 10},)}
REACHED = {"at": {"by": 1, "other": 1}, "changes": ({"by": 10},), "keeps": ({"other": 10},)}
EDITED = {
    "a function": Edited((SHIFT,), lambda user: user.shifted, **BY, reads=BOTH),
    "a factory that configured a step": Edited(
        (SHIFT,), lambda user: Configured(user.shifting, needs=()), **BY, reads=BOTH),
    "a callable object": Edited((SHIFT,), lambda user: user.Shifting(), **BY, reads=BOTH),
    "an object a field holds": Edited((SHIFT,), lambda user: Calling(user.Shifting()), **BY, reads=BOTH),
    "a mapping key": Edited((SHIFT,), lambda user: Dispatch({user.shifted: 1}), **BY, reads=BOTH),
    "a class a field holds": Edited((SHIFT,), lambda user: Applying(user.Shifting), **BY, reads=BOTH),
    # What a function declares it computes is its identity, whatever its code (row 5862).
    "a function that declares its identity": Edited(
        (SHIFT,), lambda user: user.shifted, {"by": 1}, keeps=({"by": 10},), identity="shift@1"),
    # Keyed by name alone, the base's members replaced the child's.
    "a child of a base of its name": Edited((BASE_STEP, CHILD_STEP), lambda _, child: child.Step(), **BY),
    **{f"a {name} that holds itself": Edited(
        (source,), lambda user: user.shifted, {"delta": 1}, ({"delta": 10},), reads=BOTH)
       for name, source in CYCLIC.items()},
    "generated classes": Edited((GENERATED,), lambda user: user.Shifting(), GENERATED_AT, (
        {"by": 20}, {"scale": 30}, {"over": 300}, {"value": 55}, {"span": 200}, {"mark": 500}, {"factor": 70},
        {"hook": 70}, {"modulus": 20}, {"sign": -10}, {"kinds": "(int, float)"}, {"classhook": 70},
        {"flag": "False"}, {"eq": "False"}, {"compare": "False"}, {"pipe": 30}, {"attrs_eq": ", eq=False"},
        {"keyword": "True"}, {"takes_self": "True"}, {"annotation": "float"}, {"alias": "renamed"},
        {"annotation": "typing.List[Annotated[int, 'tag']] | None"}),
        assigned=(("Plain", "by", 10), ("Plain", "scale", 10))),
    "a slotted class's factory": Edited((GENERATED,), lambda user: user.Shifting(),
                                        {**GENERATED_AT, "slots": ", slots=True"}, ({"value": 55},)),
    # The script the process runs (`__main__`), whose other lines, a learning rate's, are no part of its step.
    "a script's class": Edited((SCRIPTED,), lambda user: user.Stepping(),
                               {"value": 3, "scale": 1, "rate": 1, "times": 1},
                               ({"times": 10}, {"value": 55}, {"scale": 10}), ({"rate": 2},), script=True),
    "a helper a method calls": Edited((REACHING,), lambda user: user.Reaching(), **REACHED),
    "a method inherited from another module": Edited(
        (REACHING, CALLER), lambda _, user: user.Child(), **REACHED),
    "a function calling another module's": Edited(
        (REACHING, CALLER), lambda _, user: user.shifted, **REACHED),
    "a Grain transform calling another module's": Edited(
        (REACHING, CALLER), lambda _, user: user.Shifting(), **REACHED),
    # The class's own code is as it was: its hint's alias, or the mapping Python keeps, is what changes, on
    # Python 3.12 and 3.14 alike (rows 20996, 21003, 20997). Reading them first changes nothing (row 20995).
    **{f"annotations a step has {name}": Edited(
        (KINDS, SCHEMA, CONVERTING), lambda *files, name=name: getattr(files[-1], name),
        {"kind": "int", "then": ""},
        ({"kind": "float"}, *({"then": then} for then in ASSIGNED)),
        tuple({"then": then} for then in READ_BEFORE), reads=BOTH, names="annotations.", through=through)
       for name, through in (*((name, Pipeline.map) for name in (
           "hinted", "held", "asked", "inspected", "computed", "defaulted", "taking", "cast", "slotted",
           "attributed", "paired", "casting", "reaching")), ("drawn", Pipeline.random_map))},
    "annotations a bound method's instance holds": Edited(
        (KINDS, SCHEMA, CONVERTING), lambda *files: Calling(files[-1].cast.__call__),
        {"kind": "int", "then": ""}, ({"kind": "float"},),
        tuple({"then": then} for then in READ_BEFORE), names="annotations."),
    "a function's signature": Edited((KINDS, SCHEMA, CONVERTING), lambda *files: files[-1].signed,
                                     {"kind": "int", "then": ""}, ({"kind": "float"},),
                                     tuple({"then": then} for then in ASSIGNED), names="annotations."),
    # Read as the call reads them: of a wrapper itself, not of what it wraps.
    **{f"a wrapper's annotations {name}": Edited(
        (KINDS, SCHEMA, CONVERTING), lambda *files, name=name: getattr(files[-1], name),
        {"kind": "int", "then": ""}, ({"then": "wrapping.__annotations__ = {'return': float}"},),
        ({"kind": "float"},), names="annotations.") for name in ("unwrapped", "specified")},
    # Of a class a method is called on, its class is its metaclass.
    **{f"a metaclass's annotations by {name}": Edited(
        (KINDS, SCHEMA, CONVERTING), lambda *files, name=name: Calling(getattr(files[-1].Converter(), name)),
        {"kind": "int", "then": ""}, ({"then": "Kinded.__annotations__ = {'id': float}"},),
        names="annotations.") for name in ("attribute", "call", "names", "dispatched")},
    # A class holds its hints itself as the strings its module writes, whatever they name.
    "annotations a class holds": Edited(
        (KINDS, "from __future__ import annotations\n" + SCHEMA, CONVERTING), lambda *files: files[-1].stored,
        {"kind": "int", "then": ""}, tuple({"then": then} for then in ASSIGNED),
        ({"kind": "float"}, *({"then": then} for then in READ_BEFORE)), names="annotations."),
    # A class reached for another reason is asked for none of its own.
    "a class it reads no annotations of": Edited(
        (KINDS, SCHEMA, CONVERTING), lambda *files: files[-1].scaled, {"kind": "int", "then": ""},
        ({"then": "Reached.scale = 10"},),
        ({"kind": "float"}, *({"then": then} for then in ASSIGNED)))}


@pytest.fixture
def written(tmp_path, monkeypatch) -> Callable[..., Callable[..., list[ModuleType]]]:
    """Writes sources as modules of the user's own: `written(sources)(blanks)` imports them, their blanks
    filled, and called again rewrites and reloads them."""
    monkeypatch.syspath_prepend(str(tmp_path))
    # A module rewritten within its clock's tick is read from its source, never from cached bytecode.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def writing(sources: tuple[str, ...]):
        names = {f"m{at}": f"user_{uuid4().hex}" for at in range(len(sources))}

        def fill(blanks: Mapping[str, object]) -> list[ModuleType]:
            for name, source in zip(names.values(), sources, strict=True):
                (tmp_path / f"{name}.py").write_text(Template(source).substitute(names, **blanks))
            return [importlib.reload(sys.modules[name]) if name in sys.modules
                    else importlib.import_module(name) for name in names.values()]
        return fill
    return writing


@pytest.mark.parametrize(("name", "read"), [(name, read) for name, edited in EDITED.items()
                                            for read in edited.reads])
def test_an_exact_resume_holds_the_code_a_users_step_reaches(name, read, written, monkeypatch):
    """A step of the user's own code that declares no identity is what the code it reaches computes: the
    function's or class's own, its bases', helpers' and factories', the globals it reads, one that holds
    itself stated finitely, what a generator (dataclasses, attrs) made its classes of, and what it reads of a
    class's annotations. Any of it changed, in its file or as the process runs, an exact resume is refused,
    and a relaxed one reads on, naming the code; unchanged, or with only what it reaches none of changed, it
    resumes exactly."""
    edited = EDITED[name]
    fill = written(edited.sources)
    modules = fill(edited.at)

    def reader(resume: str = "exact"):
        if edited.script:
            for held in vars(modules[-1]).values():
                if isinstance(held, type):
                    monkeypatch.setattr(held, "__module__", "__main__")
            monkeypatch.setitem(sys.modules, "__main__", modules[-1])
        return read_step(edited.step(*modules), read=read, resume=resume, identity=edited.identity,
                         through=edited.through)

    def missed() -> list[object]:
        """What a changed step's resume does amiss: an exact one taken, or a relaxed one, which reads on,
        naming anything but the code alone."""
        if not refused(reader(), state):
            return ["an exact resume was taken"]
        named = resumed_changes(reader("relaxed"), state)
        return [] if len(named) == 1 and named[0].startswith(edited.names) else [named]

    state = saved_after_one(reader)
    for kept in ({}, *edited.keeps):
        modules[:] = fill({**edited.at, **kept})
        assert resumed_changes(reader(), state) == (), kept
    unheld = []
    for change in edited.changes:
        modules[:] = fill({**edited.at, **change})
        unheld += [(change, amiss) for amiss in missed()]
    for owner, attribute, value in edited.assigned:
        modules[:] = fill(edited.at)
        monkeypatch.setattr(getattr(modules[-1], owner), attribute, value)
        unheld += [(owner, attribute, amiss) for amiss in missed()]
    assert not unheld


# --- the values a step holds ---------------------------------------------------------------


def saved_by_main(name: str) -> bytes:
    """The position `name` a main saved on this Python (`saved_code.SAVED`, `saved_jax_steps`)."""
    version = ".".join(map(str, sys.version_info[:2]))
    return (Path(__file__).parent / f"fixtures/positions/v20/{name}-{version}.position").read_bytes()


def refusal(reader, state: bytes) -> tuple[str, ...]:
    """What the resume of `state` by `reader`, then closed, names changed as it refuses it; none where it
    takes it."""
    try:
        reader.set_state(state)
    except PlanChanged as changed:
        return changed.differs
    finally:
        reader.close()
    return ()


BARE: Members = {**MEMBERS, "d": None, "e": shifting(4)}
KEPT = [*(("mixed", kept) for kept in ("abc", "a", "b", "c", "ac", "bc", "cba")),
        *(("mixed_bare", kept) for kept in ("abcde", "ab", "d", "cde", "ae")),
        *(("mixed_in_memory", kept) for kept in ("ab", "a", "b"))]
"""Each saved mix with the members it is resumed with, in the order they are read."""


@pytest.mark.parametrize("earlier", [True, False], ids=["an earlier Dew's", "this Dew's"])
@pytest.mark.parametrize(("name", "kept"), KEPT)
def test_a_mix_resumes_exactly_each_member_it_keeps_whose_code_is_as_it_was(name, kept, earlier):
    """A mix's position resumes exactly with any of its members gone, read in another order, or reweighted,
    where the steps of those it keeps reach the code they did, each through a closure of one step over its
    own value; and is refused, naming the member, where one's is another. So does one a main saved, which held
    each step's code by its place alone (rows 20836, 20954: a member's was not compared, then compared with
    the other members'): its members' repeats, which its order names, place their steps, or the members
    beside them do, whatever another's count is; and the steps a read ran as it measured them, which its
    manifest leaves out, come before the rest."""
    members = {"mixed": MEMBERS, "mixed_bare": BARE, "mixed_in_memory": CONFIGURED}[name]
    settings = {"repeated": name != "mixed_bare", "weights": [index + 1 for index in range(len(kept))],
                "read": "memory" if name == "mixed_in_memory" else "streamed"}
    state = saved_by_main(name) if earlier else saved_after_one(lambda: SAVED[name]().train(DataPartition()))

    def resumed(chosen: Members) -> tuple[str, ...]:
        return refusal(mixed(chosen, **settings).train(DataPartition()), state)

    held = {each: members[each] for each in kept}
    assert resumed(held) == ()
    for each, step in held.items():
        if step is not None and not isinstance(step, Configured):
            assert resumed({**held, each: shifting(9)}) == (f"code.member 0:name:{each}",)


if sys.version_info >= (3, 14):
    def test_a_step_asks_a_classs_own_annotation_provider_once(written, monkeypatch):
        """Python 3.14 makes a class's annotations as they are first read, by its provider, and keeps them: a
        step whose plan states them asks no provider a second time, however often it is stated and read."""
        (user,) = written(("""import sys
import typing


class RowSchema:
    pass


def once(format):
    # Counted off its code, which a count of its own would change.
    if hasattr(sys, "asked_for_annotations"):
        raise AssertionError("asked twice")
    sys.asked_for_annotations = True
    return {"id": int}


RowSchema.__annotate__ = once


def hinted(row):
    return {**row, **{name: hint(row[name]) for name, hint in typing.get_type_hints(RowSchema).items()}}
""",))({})
        monkeypatch.delattr(sys, "asked_for_annotations", raising=False)
        state = saved_after_one(lambda: read_step(user.hinted))
        assert resumed_changes(read_step(user.hinted), state) == ()
