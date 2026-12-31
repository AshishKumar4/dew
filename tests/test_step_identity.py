"""A data step's identity (`dew.data.plan.StepIdentity`), which an exact resume holds: the code a step of the
user's own reaches where it declares no identity, and every value it holds."""

from __future__ import annotations

import dataclasses
import importlib.machinery
import json
import operator
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from string import Template
from types import MethodType, ModuleType
from uuid import uuid4

import attrs
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import random as extended
from reader_support import resumed_changes, saved_after_one
from resumed_support import positioned
from saved_code import CONFIGURED, MEMBERS, SAVED, Members, mixed, shifting, typed_rows
from saved_jax_steps import Sign, drawing, drawn_rows

from dew import _sources
from dew._stated import Unestablished, stated
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Configured, Pipeline, mix
from dew.data.plan import PlanChanged, StepIdentity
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


IMPORTING = {
    "__init__": "base = $base\n",
    "deep": "by = $by\n",
    "helpers": """def scaled(value):
    from .deep import by
    return value * by


def raised(value):
    from .deep import by
    return value + by
""",
    "broken": "from a_module_nothing_installs import gone\nkind = $kind\n",
    "refused": "return $kind\n",
    "folder/leaf": "by = $by\n",
    "settled": "from .deep import by\n\n\ndef settled(value):\n    return value * by\n",
    "owning": """def getattr(row):
    return row["id"]


def vars(row):
    return {**row, "id": getattr(row) * $by}
""",
    "posing": """from builtins import staticmethod as static


class Reader:
    @static
    def read(subject, name):
        return getattr(subject, name)


def posed(self, name):
    return getattr(self, name)
""",
    "wrapping": "from .owning import vars\n\n\ndef wrapped(row):\n    return vars(row)\n",
    "stating": "from builtins import getattr as read\n\n\ndef stated(held):\n    return read(held, 'by')\n",
    "giving": "from operator import attrgetter as getattr\n",
    "taking": """from .giving import getattr


def taken(subject, name):
    found, _ = getattr(name, "by")(subject)
    return found
""",
    "aliasing": "class Reader:\n    from builtins import getattr as lookup\n",
    "declaring": """def reading(getattr):
    def read(subject, name):
        global getattr
        return getattr(subject, name)
    return read
""",
    "looking": "from . import deep\n\n\ndef looked(value, name):\n    return value * getattr(deep, name)\n",
    "tabled/__init__": "_EXPORTS = {}\n",
    "tabled/own": "by = $by\n",
    "holding": """from . import tabled
from .tabled import own


def held(value):
    return (tabled, value * own.by)[1]
""",
    "relaying": "by = __import__('folder.leaf', globals(), fromlist=('by',), level=1).by\n",
    "trying": "try:\n    from .faster import by\nexcept ImportError:\n    by = 2\n",
    "faster": "by = 2\n",
    "placing/__init__": "import pkgutil\n__path__ = pkgutil.extend_path(__path__, __name__)\n",
    "placing/own": "by = $by\n",
    "plugins": """import importlib


def load(name):
    return importlib.import_module(name)
""",
    "steps": """import importlib


class Registry:
    def import_module(self, name):
        return len(name)


registry = Registry()


def in_full(row):
    from $package.deep import by
    return {**row, "id": row["id"] * by}


def absolute(row):
    from $package.helpers import scaled
    return {**row, "id": scaled(row["id"])}


def dotted(row):
    import $package.helpers
    return {**row, "id": $package.helpers.scaled(row["id"])}


def relative(row):
    from .helpers import scaled
    return {**row, "id": scaled(row["id"])}


def beside(row):
    def within(value):
        from . import helpers
        return helpers.scaled(value)
    return {**row, "id": within(row["id"])}


def called(row):
    held = importlib.import_module("$package.helpers")
    return {**row, "id": held.scaled(row["id"])}


def built_in(row):
    held = __import__("helpers", globals(), fromlist=("scaled",), level=1)
    return {**row, "id": held.scaled(row["id"])}


def built_in_within(row):
    held = __import__("folder.leaf", globals(), level=1)
    return {**row, "id": row["id"] * held.leaf.by}


def through_one_built_in(row):
    from .relaying import by
    return {**row, "id": row["id"] * by}


def by_place(row):
    from . import deep
    return {**row, "id": row["id"] * deep.by}


def through_one_holding(row):
    from .holding import held
    return {**row, "id": held(row["id"])}


def through_one_unloaded(row):
    from .settled import settled
    return {**row, "id": settled(row["id"])}


def through_one_looking(row):
    from .looking import looked
    return {**row, "id": looked(row["id"], "".join(("b", "y")))}


def through_one_posing(row):
    from . import deep
    from .posing import posed
    return {**row, "id": row["id"] * posed(deep, "".join(("b", "y")))}


def through_ones_class(row):
    from . import deep
    from .posing import Reader
    return {**row, "id": row["id"] * Reader.read(deep, "".join(("b", "y")))}


def through_one_wrapping(row):
    from .wrapping import wrapped
    return wrapped(row)


def through_one_stating(row):
    from . import deep
    from .stating import stated
    return {**row, "id": row["id"] * stated(deep)}


def through_one_taking(row):
    from . import deep
    from .taking import taken
    return {**row, "id": row["id"] * taken(deep, "".join(("b", "y")))}


def through_an_alias(row):
    from . import deep
    from .aliasing import Reader
    return {**row, "id": row["id"] * Reader.lookup(deep, "".join(("b", "y")))}


def through_a_declared_global(row):
    from . import deep
    from .declaring import reading
    return {**row, "id": row["id"] * reading(None)(deep, "".join(("b", "y")))}


def through_one_of_its_own(row):
    from .owning import vars
    return vars(row)


def by_of(held):
    return held.by


def handing(row):
    from . import deep
    return {**row, "id": row["id"] * by_of(deep)}


def opaque(row):
    try:
        from .extension import by
    except ImportError:
        by = 2
    return {**row, "id": row["id"] * by}


def in_a_folder(row):
    from .folder.leaf import by
    return {**row, "id": row["id"] * by}


def through_one_trying(row):
    from .trying import by
    return {**row, "id": row["id"] * by}


def far(row):
    from .far import by
    return {**row, "id": row["id"] * by}


def falling_back(row):
    from .helpers import scaled
    try:
        from .broken import gone
    except ImportError:
        gone = abs
    return {**row, "id": gone(scaled(row["id"]))}


def refused_by_python(row):
    from .helpers import scaled
    try:
        from .refused import gone
    except SyntaxError:
        gone = abs
    return {**row, "id": gone(scaled(row["id"]))}


def lookalike(row):
    return {**row, "id": row["id"] + registry.import_module("$package.helpers")}


def computed(row):
    name = "helpers"
    return {**row, "id": importlib.import_module("$package." + name).scaled(row["id"])}


def computed_level(row):
    held = __import__("helpers", globals(), fromlist=("scaled",), level=len(row))
    return {**row, "id": held.scaled(row["id"])}


def placed(row):
    from .placing.own import by
    return {**row, "id": row["id"] * by}


def handed_on(row):
    (held,) = map(importlib.import_module, ["$package.helpers"])
    return {**row, "id": held.scaled(row["id"])}


def plugged(row):
    from .plugins import load
    return {**row, "id": load("$package.helpers").scaled(row["id"])}
""",
    "tops": """import $package.helpers


def topmost(row):
    return {**row, "id": $package.helpers.scaled(row["id"])}


def factored(row):
    return {**row, "id": row["id"] * $package.by}
""",
    "coercing": """scale = $by


def coerce(row, hints):
    return {name: value * scale for name, value in row.items() if name in hints}
""",
    "calling": """def coerce(row, hints):
    from .typed import Child, called_back
    return called_back(row, schema=Child) if "of" in row else row
""",
    "reading": """import typing


class Read:
    id: $note


def of_its_own(row):
    return {**row, "fields": len(typing.get_type_hints(Read))}
""",
    "asking": """import typing


def coerce(row, schema):
    return {**row, "fields": len(typing.get_type_hints(schema))}
""",
    "early": """from typing import get_type_hints as hints

from .typed import Schema

fields = len(hints(Schema))
""",
    "typed": """import typing


class Child:
    of: int


class Schema:
    id: $note


def coerced(row, *, schema=Schema):
    from .coercing import coerce
    return coerce(row, typing.get_type_hints(schema))


def called_back(row, *, schema=Schema):
    from .calling import coerce
    return coerce(row, typing.get_type_hints(schema))


def read_there(row):
    from .asking import coerce
    return coerce(row, Schema)


def read_early(row):
    from .early import fields
    return {**row, "fields": fields}


def reading_its_own(row):
    from .reading import of_its_own
    return of_its_own(row)
"""}
"""A package of the user's whose steps import its modules in their bodies, each its own way, but those of one
(`tops`), whose module does; some (`typed`) that read annotations beside what they import."""


@pytest.fixture
def importing(tmp_path, monkeypatch) -> Callable[..., Callable]:
    """A step of `IMPORTING` by name, as a process that has imported its module, and those `loaded` first,
    alone holds it: of a package with a `file` of its own (`__init__.py`), or of one with none, as the
    package `tabled` within it has, and with the `faster` module one of its modules tries, or without it."""
    package = f"user_{uuid4().hex}"
    for folder in ("folder", "placing", "tabled"):
        (tmp_path / package / folder).mkdir(parents=True)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def fresh(step: str, *loaded: str, file: bool = True, faster: bool = False, tabled: bool = True,
              **blanks: int | str) -> Callable:
        for name in [name for name in sys.modules if name.partition(".")[0] == package]:
            del sys.modules[name]
        for name, source in IMPORTING.items():
            path = tmp_path / package / f"{name}.py"
            path.unlink(missing_ok=True)
            if {"__init__": file, "faster": faster, "tabled/__init__": tabled}.get(name, True):
                path.write_text(Template(source).substitute(
                    {"package": package, "by": 2, "base": 1, "kind": 1, "note": "int", **blanks}))
        importlib.invalidate_caches()
        for name in loaded:
            importlib.import_module(f"{package}.{name}")
        module = next(name for name, source in IMPORTING.items() if f"def {step}(row" in source)
        return getattr(importlib.import_module(f"{package}.{module}"), step)
    return fresh


@pytest.mark.parametrize("file", [True, False], ids=["a package", "a package of no file"])
@pytest.mark.parametrize("step", ["in_full", "absolute", "dotted", "relative", "beside", "by_place", "called",
                                  "built_in", "built_in_within", "through_one_built_in", "in_a_folder",
                                  "through_one_trying", "through_one_of_its_own",
                                  "through_one_wrapping", "through_one_stating", "falling_back",
                                  "refused_by_python", "topmost"])
def test_an_exact_resume_holds_the_modules_a_step_imports_and_runs_none_to_say_so(step, file, importing):
    """A module of the user's that a step's body imports, by its full name, by its place in its package or by
    a call that names it, is code the step reaches, as what that module imports is, the package around it, and
    one whose import fails, in its code or before Python runs any, which the body falls back from: any of
    them changed, or put there since, an exact resume is refused and a kept program is another's. Stating
    them runs none, as their import may do anything, so whether something has loaded one that holds what its
    file says changes nothing, but for one the step names in full, whose whole its own statement holds. A
    package with no file of its own, whose name holds no code, is held by the modules the step reads through
    it."""
    def reader(*loaded: str, **blanks: int):
        return read_step(importing(step, *loaded, file=file, **blanks))

    state = saved_after_one(reader)
    assert resumed_changes(reader(), state) == ()
    if step not in ("in_full", "absolute", "dotted", "topmost"):
        assert resumed_changes(reader("helpers", "deep", "folder.leaf"), state) == ()
    assert refused(reader(by=3), state) == (step != "through_one_trying")
    assert refused(reader(faster=True), state) == (step == "through_one_trying")
    assert refused(reader(base=5), state) == file
    assert refused(reader(kind=5), state) == (step in ("falling_back", "refused_by_python"))
    kept, again, edited = (stated(importing(step, file=file, by=by, faster=by == 3), "a program")
                           for by in (2, 2, 3))
    assert kept == again != edited
    made = importing(step, file=file)
    before = set(sys.modules)
    StepIdentity.of(made)
    assert not {name for name in sys.modules.keys() - before if name.startswith("user_")}


def test_an_exact_resume_holds_that_a_module_a_step_tries_is_not_there(tmp_path, monkeypatch):
    """A module at the top that a step's body tries, falling back where there is none, is held as absent: once
    its file is there, the step computes something else, and an exact resume is refused."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    tried, user = f"user_{uuid4().hex}", f"user_{uuid4().hex}"
    (tmp_path / f"{user}.py").write_text(f"""def step(row):
    try:
        from {tried} import by
    except ImportError:
        by = 2
    return {{**row, "id": row["id"] * by}}
""")
    step = importlib.import_module(user).step
    state = saved_after_one(lambda: read_step(step))
    assert resumed_changes(read_step(step), state) == ()
    (tmp_path / f"{tried}.py").write_text("by = 3\n")
    importlib.invalidate_caches()
    assert refused(read_step(step), state)


def test_an_exact_resume_sees_a_package_lose_its_file_and_have_it_again(importing):
    """What a file's code imports is kept as long as the file holds the same bytes, and read again where a
    package it reads through has a file no more, or has one again, though the module that reads it is as it
    was: an exact resume is refused, and then taken, as one that kept nothing would be."""
    state = saved_after_one(lambda: read_step(importing("through_one_holding")))
    for tabled in (True, False, True):
        assert refused(read_step(importing("through_one_holding", tabled=tabled)), state) != tabled


def test_an_exact_resume_finds_a_module_where_its_loaded_package_says_it_lies(importing, tmp_path):
    """A package that something has loaded may have put its modules elsewhere as it ran (`__path__`): one a
    step imports is found there, as the import finds it, and held as any other."""
    (tmp_path / "elsewhere").mkdir()

    def reader(by: int):
        (tmp_path / "elsewhere" / "far.py").write_text(f"by = {by}\n")
        step = importing("far")
        package = sys.modules[step.__module__.partition(".")[0]]
        package.__path__ = [*package.__path__, str(tmp_path / "elsewhere")]
        return read_step(step)

    state = saved_after_one(lambda: reader(2))
    assert resumed_changes(reader(2), state) == ()
    assert refused(reader(3), state)


@pytest.mark.parametrize(("step", "loaded", "name", "values", "kinds"), [
    ("by_place", ["deep"], "by", (5, 6), ["standing"]),
    ("by_place", ["deep"], "by", (np.arange(2), np.arange(1, 3)), ["standing"]),
    ("relative", ["helpers"], "scaled", (abs, operator.neg), ["standing"]),
    ("relative", ["helpers"], "scaled", (abs, "raised"), ["standing"]),
    ("handing", ["deep"], "by", (5, 6), ["standing"]),
    ("through_one_unloaded", ["deep"], "by", (5, 6), ["standing"]),
    ("through_one_looking", ["deep", "looking"], "by", (5, 6), ["code", "standing"]),
    ("through_an_alias", ["deep", "aliasing"], "by", (5, 6), ["standing"]),
    ("factored", [], "by", (5, 6), ["standing"])],
    ids=["a value", "an array", "a function", "another function of the module", "a module handed on",
         "one an unloaded module imports", "one a loaded module looks up", "one a loaded class looks up",
         "a package of no file"])
def test_an_exact_resume_holds_what_a_program_sets_on_a_module_a_step_imports(
        step, loaded, name, values, kinds, importing):
    """What a program sets on a loaded module that a step imports by its place in its package, itself or
    through a module nothing has loaded, or on a package of no file, is nothing a file says: the step that
    reads it is held by it, whatever it is, and an exact resume with another, or with none set, is refused,
    naming that, not the files, which are as they were. A loaded module that looks one up by a name it
    computes is held whole too, as the step's code is."""
    def reader(*values):
        read = importing(step, *loaded, file=False)
        package = read.__module__.partition(".")[0]
        held = vars(sys.modules[".".join([package, *loaded[:1]])])
        for value in values:
            held[name] = held[value] if isinstance(value, str) else value
        return read_step(read)

    kept, other = values
    state = saved_after_one(lambda: reader(kept))
    assert resumed_changes(reader(kept), state) == ()
    assert [named.partition(".")[0] for named in refusal(reader(other), state)] == kinds
    assert refused(reader(), state)
    if isinstance(other, str):
        assert refused(reader(other), saved_after_one(reader))


def test_an_exact_resume_reads_annotations_past_a_helper_a_step_imports_by_its_place(importing):
    """A step whose parameter defaults to the schema it reads, and which imports a helper by its place in its
    package, is held by the schema's annotations and by the helper, whether or not something has loaded that:
    its file says it neither calls the step with another schema nor reads annotations itself (row 21116:
    every relative import was refused). One that reads those of a class of its own is held by them where
    something has loaded it."""
    def reader(step: str, *loaded: str, **blanks: int | str):
        return read_step(importing(step, *loaded, **blanks))

    state = saved_after_one(lambda: reader("coerced"))
    for loaded in ((), ("coercing",)):
        assert resumed_changes(reader("coerced", *loaded), state) == ()
        assert refused(reader("coerced", *loaded, note="float"), state)
        assert refused(reader("coerced", *loaded, by=3), state)
    state = saved_after_one(lambda: reader("reading_its_own", "reading"))
    assert resumed_changes(reader("reading_its_own", "reading"), state) == ()
    assert refused(reader("reading_its_own", "reading", note="float"), state)


@pytest.mark.parametrize(("step", "loaded"), [
    ("called_back", ()), ("called_back", ("calling",)), ("read_there", ()), ("read_there", ("asking",)),
    ("read_early", ()), ("through_one_looking", ()), ("through_one_posing", ()),
    ("through_one_posing", ("deep", "posing")), ("through_ones_class", ()),
    ("through_ones_class", ("deep", "posing")), ("through_an_alias", ()),
    ("through_one_taking", ()), ("through_a_declared_global", ()),
    ("through_a_declared_global", ("deep", "declaring"))])
def test_an_exact_resume_refuses_a_helper_that_reads_annotations_the_step_does_not_name(
        step, loaded, importing):
    """A helper a step imports by its place that calls it back with another schema, or reads the annotations
    of what it is handed, reads some that no statement of the step names, as one that nothing has loaded and
    that reads some as it is imported does, and one that looks an attribute up by a name it computes: an exact
    resume is refused."""
    state = saved_after_one(lambda: read_step(importing(step, *loaded)))
    assert refused(read_step(importing(step, *loaded)), state)


@pytest.mark.parametrize("step", ["computed", "computed_level", "handed_on", "plugged", "placed", "opaque"])
def test_an_exact_resume_refuses_a_step_that_imports_by_a_name_it_computes(step, importing, tmp_path):
    """No statement of a step says which module it imports by a name, or from a place, that it or a module it
    imports computes, a package that sets where its modules lie among them, nor what a module of no source
    imports: an exact resume of one is refused. A method of the user's own named as Python's is imports
    nothing."""
    package = importing(step).__module__.partition(".")[0]
    (tmp_path / package / f"extension{importlib.machinery.EXTENSION_SUFFIXES[0]}").write_bytes(b"no library")
    state = saved_after_one(lambda: read_step(importing(step)))
    assert refused(read_step(importing(step)), state)
    state = saved_after_one(lambda: read_step(importing("lookalike")))
    assert resumed_changes(read_step(importing("lookalike", by=3)), state) == ()


def test_a_position_saved_before_a_plan_held_imports_resumes_where_it_says_them(importing):
    """A position a Dew saved before a plan recorded the modules its steps import says of one only what the
    step's own code held: the whole of one something had loaded that the step names in full, so it resumes
    exactly, and nothing of the rest, so an exact resume is refused, naming that, and a relaxed one reads
    on."""
    def resumed(step: str, *loaded: str, resume: str = "exact") -> tuple[str, ...]:
        def reader(resume: str = "exact"):
            return read_step(importing(step, *loaded, file=False), resume=resume)

        position = json.loads(saved_after_one(reader))
        del position["dew_global_position"]["plan"]["imported"]
        earlier = json.dumps(position).encode()
        return refusal(reader(), earlier) if resume == "exact" else resumed_changes(reader(resume), earlier)

    assert resumed("in_full", "deep") == ()
    for step in ("in_full", "relative"):
        named = resumed(step)
        assert [name.partition(".")[0] for name in named] == ["unattested"]
        assert resumed(step, resume="relaxed") == named


STATED_IN_A_PROCESS = """import gc
import importlib
import json
import sys

sys.path.insert(0, sys.argv[1])
from dew.data.plan import StepIdentity

gc.disable()
step = importlib.import_module(sys.argv[2]).Shifting()
if sys.argv[3] == "2":
    gc.collect()
identity = StepIdentity.of(step)
print(json.dumps([identity.exact, identity.config, list(identity.held), list(identity.code)]))
"""
ANNOTATED = """import dataclasses
from typing import Annotated, Callable


def marker(value):
    return value


@dataclasses.dataclass(frozen=True)
class Shifting:
    by: Annotated[int, marker] = 1
    each: list[Annotated[int, marker]] = dataclasses.field(default_factory=list)
    then: Callable[[Annotated[int, marker]], int] | None = None

    def __call__(self, row):
        return {"x": row["x"] + self.by}
"""

@pytest.mark.parametrize("source", [GENERATED, ANNOTATED], ids=["generated", "annotated"])
def test_a_steps_dataclass_or_attrs_class_is_stated_alike_in_two_processes(tmp_path, source):
    """A step reaching generated or annotated classes is stated alike, exactly, by two fresh processes of
    different string hashing, so a position one saves resumes exactly in the other: hashable attrs classes,
    whose `__hash__` attrs writes with the process's salted string hash, and a dataclass whose fields'
    annotations hold `typing.Annotated` metadata, a function whose text is its address in a process, alone and
    inside a list and a callable's parameters (CROSS-AM-01). And whether or not the second process collected
    its garbage first, the class a slotted one was made again from among it: on Python 3.14 the scope of a
    slotted class's annotations was told by that class's namespace, which its collection empties."""
    name = f"stated_{uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(Template(source).substitute(GENERATED_AT))
    stated = []
    for seed in ("1", "2"):
        done = subprocess.run([sys.executable, "-c", STATED_IN_A_PROCESS, str(tmp_path), name, seed],
                              capture_output=True, text=True, check=False,
                              env={**os.environ, "PYTHONHASHSEED": seed, "JAX_PLATFORMS": "cpu"})
        assert done.returncode == 0, done.stderr[-3000:]
        stated.append(json.loads(done.stdout.strip().splitlines()[-1]))
    assert stated[0] == stated[1]
    assert stated[0][0] is True


def test_a_notebooks_step_compiles_and_reads_its_rows(monkeypatch):
    """A step of a notebook's own class, defined in a `__main__` with no file, has no code to hold: it
    compiles and reads, its plan inexact, which an exact resume refuses, and looks for no file."""
    monkeypatch.delattr(sys.modules["__main__"], "__file__", raising=False)
    monkeypatch.setattr(Picking, "__module__", "__main__")
    loader = compile(Pipeline(ROWS).map(Picking(len)).batch(2), read="indexed", loading=READ)
    with positioned(loader.train) as stream:
        assert len(next(stream)["id"]) == 2
    assert loader.plan is not None and not loader.plan.manifest.exact


# --- the values a step holds ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Picking:
    """A step whose field holds a callable of the standard library, whose code its version states."""

    get: object

    def __call__(self, row):
        return {**row, "id": self.get(row)}


@attrs.define(frozen=True, eq=False)
class Remap:
    table: np.ndarray

    def __call__(self, row):
        return {**row, "id": row["id"] + int(self.table[int(row["id"])])}


@attrs.define(frozen=True, eq=False)
class AttrsRemap:
    """`Remap` hiding its table from its repr, beside a field that decides no equality."""

    table: np.ndarray = attrs.field(repr=False)
    note: str = attrs.field(default="", eq=False)

    __call__ = Remap.__call__


@dataclasses.dataclass(frozen=True, eq=False)
class DataclassRemap:
    table: np.ndarray = dataclasses.field(repr=False)
    note: str = dataclasses.field(default="", compare=False)

    __call__ = Remap.__call__


class SubclassRemap(DataclassRemap):
    """Subclassed without a decorator: its instances hold their base's fields."""


@attrs.define(frozen=True, eq=False)
class AttrsRoute:
    handlers: dict

    def __call__(self, row):
        return row


@dataclasses.dataclass(frozen=True, eq=False)
class DataclassRoute:
    handlers: dict

    def __call__(self, row):
        return row


@dataclasses.dataclass(frozen=True)
class Keyed:
    """A transform holding a typed PRNG key as its seed."""

    key: jax.Array

    def __call__(self, row):
        return row


def routed(kind: type) -> object:
    """A step whose field holds a mapping that holds the step."""
    handlers: dict = {}
    handlers["fallback"] = kind(handlers)
    return handlers["fallback"]


def table(size: int = 8, *, changed: bool = False) -> np.ndarray:
    """A table of `size` entries, its middle one changed or not: past 1000, its repr elides that one."""
    held = np.arange(size)
    held[size // 2] = -1 if changed else held[size // 2]
    return held


def _bumped(ids):
    return ids + 1


BUMPED = jax.jit(_bumped)
"""A jitted function of this module's own, which a step's code reads."""


def shifted_by_key(key):
    """A step made inside a function: each id bumped (`BUMPED`) and shifted by a draw of its typed `key`,
    which its closure holds."""
    def shift(row):
        return {**row, "id": np.int32(BUMPED(row["id"]) + int(jax.random.randint(key, (), 0, 3)))}
    return shift


def library_scaled_by(factor: int):
    """A step made inside a function of a library's module (its `__module__` the standard library's
    `json`), multiplying each id by `factor`, which its closure holds."""
    def scale(row):
        return {**row, "id": row["id"] * factor}
    scale.__module__ = "json"
    return scale


def shifted_where_weak(value):
    """A step made inside a function: each id shifted by one where the array it closes over is weakly
    typed, as a trace that promotes by it computes otherwise."""
    def shift(row):
        return {**row, "id": np.int32(row["id"] + (1 if value.weak_type else 0))}
    return shift


def _flipped_bits(key, bit_width, shape):
    """Threefry's random bits, each flipped: an implementation of its own under the default tag."""
    return jnp.bitwise_not(extended.threefry_prng_impl.random_bits(key, bit_width, shape))


def tagged(*, flipped: bool):
    """A typed key of key data 0 under an implementation printing the default tag (`?`): threefry's, or
    threefry's with its random bits flipped."""
    threefry = extended.threefry_prng_impl
    impl = extended.define_prng_impl(key_shape=threefry.key_shape, seed=threefry.seed, split=threefry.split,
                                     random_bits=_flipped_bits if flipped else threefry.random_bits,
                                     fold_in=threefry.fold_in)
    return jax.random.wrap_key_data(jnp.zeros(threefry.key_shape, jnp.uint32), impl=impl)


def rbg(impl: str) -> jax.Array:
    """A key of one key data under `impl`."""
    return jax.random.wrap_key_data(jax.random.key_data(jax.random.key(0, impl="rbg")), impl=impl)


HELD = {
    "a standard library callable": lambda other: Picking(operator.itemgetter("id")),
    "a long array its repr elides": lambda other: Remap(table(2000, changed=other)),
    "an attrs instance of one": lambda other: Calling(Remap(table(2000, changed=other))),
    **{f"a field {kind.__name__} hides from its repr": lambda other, note="", kind=kind: kind(
        table(changed=other), note) for kind in (AttrsRemap, DataclassRemap, SubclassRemap)},
    "an attrs step its field leads back to": lambda other: routed(AttrsRoute),
    "a dataclass step its field leads back to": lambda other: routed(DataclassRoute),
    "a key its closure holds": lambda other: shifted_by_key(jax.random.key(int(other))),
    "a library function's closure": lambda other: library_scaled_by(4 if other else 3),
    # The arrays' bytes, dtype names and shardings alike, their weak types not (row 7903).
    "an array's weak type": lambda other: shifted_where_weak(jnp.asarray(1, jnp.int32 if other else None)),
    # Two implementations of one printed tag (row 7904).
    "a closed-over key's implementation": lambda other: shifted_by_key(tagged(flipped=other)),
    # A field's key went to `np.asarray`, which refused it before any plan was made (row 12998).
    "a key a field holds": lambda other: Keyed(jax.random.key(int(other))),
    "a field's key's implementation": lambda other: Keyed(rbg("unsafe_rbg" if other else "rbg"))}
"""Steps by what they hold: each as a run saved with it (`other` False), and holding another value."""
ONE_VALUE = {"a standard library callable", "an attrs step its field leads back to",
             "a dataclass step its field leads back to"}
"""Those holding one value, which has no other to refuse."""


@pytest.mark.mesh(devices=2)
def test_an_array_moves_to_another_device_without_changing_the_rows_it_selects():
    for make in (Keyed, shifted_by_key):
        first, second = (make(jax.device_put(jax.random.key(8), device)) for device in jax.devices()[:2])
        state = saved_after_one(lambda first=first: read_step(first))
        assert resumed_changes(read_step(second), state) == ()


@pytest.mark.parametrize("name", HELD)
def test_an_exact_resume_holds_every_value_a_step_holds_that_decides_what_it_makes(name):
    """A step is stated by every value it holds, in a field or a closure, that decides its equality, each
    array by its content, weak type and sharding and each key by its data and implementation: another value
    refuses an exact resume, however its repr or its bytes print it, and the same one, made again, resumes
    exactly, a field that decides no equality (a note, credentials) whatever it holds."""
    made = HELD[name]
    state = saved_after_one(lambda: read_step(made(other=False)))
    assert resumed_changes(read_step(made(other=False)), state) == ()
    if isinstance(made(other=False), AttrsRemap | DataclassRemap):
        assert resumed_changes(read_step(made(other=False, note="another")), state) == ()
    if name not in ONE_VALUE:
        assert refused(read_step(made(other=True)), state)


def test_a_change_in_the_policy_a_steps_function_is_jitted_under_refuses_exact_resume(monkeypatch):
    """A step whose code calls a jitted function is held by the policy it is jitted under too."""
    from jax.experimental import pjit

    def reader():
        return read_step(shifted_by_key(jax.random.key(0)))

    state = saved_after_one(reader)
    # pjit still reads the ambient resource environment, even with the same defaults as jit.
    with pytest.warns(DeprecationWarning):
        partitioned = pjit.pjit(_bumped)
    for policy in (partitioned, jax.jit(_bumped, inline=True)):
        monkeypatch.setattr(sys.modules[__name__], "BUMPED", policy)
        assert refused(reader(), state)


PROVIDERS = {
    "closure": ("def provided(schema):\n    def provide(format):\n        return dict(schema)\n\n"
                "    return provide\n"),
    "classdict": ("def provided(__classdict__):\n    def provide(format):\n"
                  "        return dict(__classdict__)\n\n    return provide\n"),
    "partial": ("import functools\n\n\ndef provide(schema, format):\n    return dict(schema)\n\n\n"
                "def provided(schema):\n    return functools.partial(provide, schema)\n"),
    "generated": ("def provided(schema):\n    scope = {'schema': schema, '__name__': __name__}\n"
                  "    exec('def provide(format):\\n    return dict(schema)\\n', scope)\n"
                  "    return scope['provide']\n"),
}
"""A module of a user's annotation providers, each made of a schema (`provided(SCHEMA)`): a closure over it by
any name, the compiler's own among them, a `functools.partial` of it, or a function the module generates
reading it, whose code no file holds (the review of row 21653's fix: read as Python's, it was dropped)."""


@pytest.mark.parametrize("form", PROVIDERS)
def test_a_step_reading_a_class_whose_annotations_a_users_provider_states_holds_that_providers_code(
        tmp_path, monkeypatch, form):
    """A step reading the annotations of a class whose provider a user set (`RowSchema.__annotate__ =
    provided(SCHEMA)`, a module of its own, a closure over its schema by any name, the compiler's own among
    them, or a `functools.partial` of it) holds the provider's code: editing what it gives (`str` to `int`)
    changes what the step reaches. On Python 3.14 the provider sits where the compiler's annotation scope
    does (`__annotate_func__`), which a step's identity leaves out as machinery; the user's stays (row
    20957: skipped by its slot, then by the name its closure reads; row 20989: as a dunder no user wrote,
    the user's provider was dropped, and a stale exact cursor accepted)."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def held(kind: str) -> tuple[str, ...]:
        (tmp_path / "row_schema_provider.py").write_text(f"{PROVIDERS[form]}\n\nSCHEMA = {{'x': {kind}}}\n")
        (tmp_path / "row_schema.py").write_text(
            "import typing\n\nfrom row_schema_provider import SCHEMA, provided\n\n\nclass RowSchema:\n"
            "    x: str\n\n\nRowSchema.__annotate__ = provided(SCHEMA)\n\n\n"
            "def parse(row):\n    return {name: hint(row[name])"
            " for name, hint in typing.get_type_hints(RowSchema).items()}\n")
        for module in ("row_schema", "row_schema_provider"):
            sys.modules.pop(module, None)
        importlib.invalidate_caches()
        return StepIdentity.of(importlib.import_module("row_schema").parse).held

    assert held("str") != held("int")


UNNAMED = """import dataclasses
import inspect
import typing


class RowSchema:
    id: int


def get_annotations(row):
    return {"__annotations__": row}


class Child:
    id: str
    of: int


def again(row, *, schema=RowSchema):
    made = {**row, "fields": len(typing.get_type_hints(schema))}
    return made if "fields" in row else again(made, schema=Child)


def lent(row, schema=RowSchema):
    return {**row, "fields": len(typing.get_type_hints(schema)) + sum(borrowing(row["id"] - 1))}


def borrowing(count):
    return [] if count < 0 else [lent({"id": 0}, Child)["fields"]]


def found(row, *, schema=RowSchema):
    made = {**row, "fields": len(typing.get_type_hints(schema))}
    return made if "fields" in row else globals()["found"](made, schema=OTHERS[bool(made)])


OTHERS = {True: Child}


@dataclasses.dataclass(frozen=True)
class Renewed:
    def __call__(self, row, schema=RowSchema):
        made = {**row, "fields": len(typing.get_type_hints(schema))}
        return made if "fields" in row else type(self).__call__(self, made, OTHERS[bool(made)])


@dataclasses.dataclass(frozen=True)
class Aliased:
    def __call__(self, row, schema=RowSchema):
        made = {**row, "fields": len(typing.get_type_hints(schema))}
        return made if "fields" in row else self.others(made, Child)

    others = __call__


@dataclasses.dataclass(frozen=True)
class Local:
    def __call__(self, row, schema=RowSchema):
        made = {**row, "fields": len(typing.get_type_hints(schema))}
        return made if "fields" in row else vars()["self"](made, Child)


@dataclasses.dataclass(frozen=True)
class Boxed:
    def __call__(self, row, schema=RowSchema):
        made = {**row, "fields": len(typing.get_type_hints(schema))}
        return made if "fields" in row else FINDS["names"]()["self"](made, Child)


@dataclasses.dataclass(frozen=True, slots=True)
class Delegating:
    __other: object = None

    def __call__(self, row, schema=RowSchema):
        made = {**row, "fields": len(typing.get_type_hints(schema))}
        return made if self.__other is None else self.__other(made, Child)


@dataclasses.dataclass(eq=False)
class Rebound:
    schema: type = RowSchema

    def __call__(self, row):
        return {**row, "fields": len(typing.get_type_hints(self.schema))}


@dataclasses.dataclass(frozen=True)
class Casting:
    schema: type = RowSchema

    def __call__(self, row):
        return {**row, "fields": len(typing.get_type_hints(self.schema))}


class Answering(Casting):
    @property
    def schema(self):
        raise AssertionError("a statement ran the step's own code")

    @schema.setter
    def schema(self, value):
        raise AssertionError("a statement ran the step's own code")


@dataclasses.dataclass(frozen=True)
class Undeciding:
    schema: type = dataclasses.field(default=RowSchema, compare=False)

    def __call__(self, row):
        return {**row, "fields": len(typing.get_type_hints(self.schema))}


class Opaque(Casting):
    @property
    def __dict__(self):
        raise AssertionError("a statement ran the step's own code")


rebound, undeciding, opaque = Rebound(), Undeciding(), Opaque()
FINDS = {"names": vars}
renewed, aliased, local, boxed = Renewed(), Aliased(), Local(), Boxed()
delegating = Delegating(Delegating())


def called(row):
    return {**row, "fields": len(typing.get_type_hints(type(row)))}


def passed(row):
    return {**row, "fields": len([*map(typing.get_type_hints, [RowSchema])])}


def looked(row):
    return {**row, "fields": len(vars(type(row)).get("__annotations__", ()))}


NAME = ("__annot", "ations__")
SCHEMAS = {"row": RowSchema}


def registered(row):
    return {**row, "fields": len(getattr(SCHEMAS["row" if row else "none"], "".join(NAME)))}


def taken(value, name):
    return getattr(value, name)


def helped(row):
    return {**row, "fields": len(taken(RowSchema, "".join(NAME)))}


def defaulted(row):
    schema = row.get("schema", RowSchema)
    return {**row, "fields": len(getattr(schema, "".join(NAME)))}


def statically(row):
    return {**row, "fields": int(inspect.getattr_static(RowSchema, "".join(NAME), None) is None)}


@dataclasses.dataclass(frozen=True)
class Choosing:
    kind: str = "row"

    def __call__(self, row):
        return {**row, "fields": len(getattr(SCHEMAS[self.kind], "".join(NAME)))}


@dataclasses.dataclass(frozen=True)
class Naming:
    by1: int = 1

    def __call__(self, row):
        return {**row, "id": row["id"] + sum(getattr(self, f"by{at}") for at in (1,))}


def free(schema, name):
    return getattr(schema, name)


class Owner:
    size: int = 1
    taking = free


def owned(value):
    return value * len(Owner().taking("".join(NAME)))


def both(value):
    return owned(value) * len(free(RowSchema, "".join(NAME)))


def reading(value):
    return {name: hint(value) for name, hint in typing.get_type_hints(RowSchema).items()}


class Kind(type):
    by: str


@dataclasses.dataclass(frozen=True)
class Options(metaclass=Kind):
    by: int = 1

    @classmethod
    def converting(called, value):
        return type(called).__annotations__["by"](value)


def scaling(options, value):
    return type(options).__annotations__["by"](value) * options.by


def adding(options, value):
    return type(options).__annotations__["by"](value) + options.by


def told(row):
    held = sum(getattr(row, name, 0) for name in row)
    return {**row, "fields": len(get_annotations(row)["__annotations__"]) + held + ("__annotations__" in row)}
"""


@pytest.mark.parametrize("step", [
    "called", "passed", "looked", "registered", "helped", "defaulted", "again", "lent", "found", "renewed",
    "aliased", "local", "boxed", "delegating", "rebound", "undeciding",
    "opaque",
    # Python 3.14's class holds what makes its annotations, which a lookup that makes none may find.
    *(["statically"] if sys.version_info >= (3, 14) else [])])
def test_a_step_reading_annotations_of_a_value_its_code_does_not_name_resumes_relaxed_alone(step, written):
    """A step that reads the annotations of what it computes, by any name for them or one it computes (from a
    registry, in a helper, or of what a row holds or a default for it), through a reader it hands on, or of a
    default of its own that the code it reaches calls it again without (by its name or another, its class, its
    module's or its code's own namespace, or another of its kind it holds), or of a field that may be set
    again, that decides nothing of what the step is, or whose instance's namespace its class answers for,
    which is not asked, names no class a plan could hold them of: an exact resume is refused, whether the
    class it is called again with changed or not, and a relaxed one, or a step that declares its identity,
    reads on."""
    (user,) = written((UNNAMED,))({})
    state = saved_after_one(lambda: read_step(getattr(user, step), resume="relaxed"))
    with pytest.raises(PlanChanged):
        resumed_changes(read_step(getattr(user, step)), state)
    user.Child.__annotations__["id"] = float
    with pytest.raises(PlanChanged):
        resumed_changes(read_step(getattr(user, step)), state)
    assert resumed_changes(read_step(getattr(user, step), resume="relaxed"), state) == ()
    declared = saved_after_one(lambda: read_step(getattr(user, step), identity="fields@1"))
    assert resumed_changes(read_step(getattr(user, step), identity="fields@1"), declared) == ()


def test_a_name_or_a_string_that_only_looks_like_an_annotation_read_leaves_a_step_exact(written):
    """A function of the user's own that shares a reader's name, the string `"__annotations__"`, and what a
    row's own names look up in it, or a step's in itself, read none a plan does not hold: the step resumes
    exactly."""
    (user,) = written((UNNAMED,))({})
    for step in (user.told, user.Naming()):
        state = saved_after_one(lambda step=step: read_step(step))
        assert resumed_changes(read_step(step), state) == ()


def test_a_programs_code_is_stated_with_the_annotations_it_reads_or_not_at_all(written):
    """A program's code, which names a step kept for the next start before anything is traced
    (`rungs.step_digest`), is stated with the annotations it reads, so an edit of them states it apart; one
    whose class it takes from a registry, by a name it computes, has no statement, and its step is traced
    anew. One that reads them of a frozen instance's field is stated by what the field holds, and one that a
    property answers for is no such field, and is not asked; and what its methods take from themselves by a
    name they compute leaves it a statement. A function bound by hand to a value whose class does not bind it
    so, a class method's among them, is stated by its own code, read on that value."""
    (user,) = written((UNNAMED,))({})
    reading = (user.reading, user.Casting(), user.Casting(user.Child))
    held = [stated(each, "a program") for each in reading]
    assert [stated(each, "a program") for each in reading] == held
    user.RowSchema.__annotations__["id"] = float
    after = [stated(each, "a program") for each in reading]
    assert [one == other for one, other in zip(after, held, strict=True)] == [False, False, True]
    # A function called on a class is stated by it, and called alone names no value it reads.
    answering = object.__new__(user.Answering)
    vars(answering)["schema"] = user.RowSchema
    assert _sources.frozen_fields(answering) == _sources.frozen_fields(user.opaque) == {}
    for step in (user.Choosing(), user.both):
        with pytest.raises(Unestablished):
            stated(step, "a program")
    for step in (user.Naming(), user.owned):
        assert stated(step, "a program") == stated(step, "a program")
    bound = [MethodType(function, user.Options())
             for function in (user.scaling, user.Options.converting.__func__)]
    before = [stated(each, "a program") for each in bound]
    user.Options.__annotations__["by"] = float
    after = [stated(each, "a program") for each in bound]
    user.scaling.__code__ = user.adding.__code__
    assert len({*before, *after, stated(bound[0], "a program")}) == 5


def saved_by_main(name: str) -> bytes:
    """The position `name` a main saved on this Python (`saved_code.SAVED`, `saved_jax_steps`)."""
    version = ".".join(map(str, sys.version_info[:2]))
    return (Path(__file__).parent / f"fixtures/positions/v20/{name}-{version}.position").read_bytes()


def plan_identity(reader) -> str:
    """The identity of the plan `reader`, then closed, reads (`Plan.identity`), which a pool agrees on."""
    try:
        return reader.identity()
    finally:
        reader.close()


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


def test_a_position_saved_before_a_plan_held_annotations_resumes_as_far_as_it_says():
    """A position a main saved before a plan recorded what a step reads of annotations says nothing of them:
    an exact resume of a step that reads some is refused, naming what is not known, not its code, which is
    as it was, and a relaxed one reads on."""
    state = saved_by_main("typed_rows")
    named = refusal(typed_rows().train(DataPartition()), state)
    assert [name.partition(".")[0] for name in named] == ["unrecorded"]
    assert resumed_changes(typed_rows("relaxed").train(DataPartition()), state) == named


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


MIXED_IN_A_PROCESS = """import sys
from pathlib import Path

import numpy as np
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline, mix
from dew.data.plan import PlanChanged
from dew.data.sources import Memory
from shifting_step import bumped

_, kept, resume, position = sys.argv
chains = [Pipeline(Memory(tuple({"id": np.int32(at)} for at in range(8)), identity=name)).named(name)
          .map(bumped).repeat() for name in kept]
reader = compile(mix(chains).batch(2), read="streamed", resume=resume, loading=Loading(
    workers=0, threads=1, read_buffer=0, worker_buffer=1)).train(DataPartition())
if Path(position).exists():
    try:
        reader.set_state(Path(position).read_bytes())
    except PlanChanged as changed:
        print("refused", *changed.differs)
        sys.exit()
print(*next(reader)["id"])
Path(position).write_bytes(reader.get_state())
"""


def test_a_mix_whose_steps_code_was_installed_since_it_was_saved_resumes_relaxed_alone(tmp_path):
    """A mix saved with its members' step in a checkout, then resumed with that step installed (its
    distribution's version states its code from there on, so its plan holds none) and a helper of it edited:
    what the position held of its code is gone from the plan, a change like any other, so an exact resume of
    the members it keeps is refused, naming each, and a relaxed one reads on (row 20912: a digest that was
    gone was passed over, and the edited rows were read)."""
    checkout, base = tmp_path / "checkout", tmp_path / "base"
    version = ".".join(map(str, sys.version_info[:2]))
    installed = base / f"lib/python{version}/site-packages"
    for place, by in ((checkout, 1), (installed, 10)):
        place.mkdir(parents=True)
        (place / "shifting_step.py").write_text(
            "from shifting_by import by\n\n\ndef bumped(row):\n    return {**row, 'id': row['id'] + by()}\n")
        (place / "shifting_by.py").write_text(f"def by():\n    return {by}\n")
    (declared := installed / "shifting-1.0.dist-info").mkdir()
    (declared / "METADATA").write_text("Metadata-Version: 2.1\nName: shifting\nVersion: 1.0\n")
    (declared / "top_level.txt").write_text("shifting_step\nshifting_by\n")
    (script := tmp_path / "mixed.py").write_text(MIXED_IN_A_PROCESS)
    position = tmp_path / "position"

    def ran(place: Path, kept: str, resume: str) -> str:
        path = os.pathsep.join((str(place), os.environ.get("PYTHONPATH", "")))
        return subprocess.run([sys.executable, str(script), kept, resume, str(position)], check=True,
                              capture_output=True, text=True, timeout=300, env={
                                  **os.environ, "PYTHONPATH": path, "PYTHONUSERBASE": str(base),
                                  "JAX_PLATFORMS": "cpu"}).stdout.strip()

    assert ran(checkout, "abc", "exact") == "1 1"
    assert ran(installed, "ab", "exact") == "refused code.member 0:name:a code.member 0:name:b"
    assert ran(installed, "ab", "relaxed") == "11 11"


def test_a_step_that_calls_a_jitted_function_resumes_exactly_from_a_position_an_earlier_dew_saved():
    """A step holding a random key, an array of JAX's and an enum, and calling a jitted function over them,
    resumes exactly from a position a main saved: its code states what that main stated. Another key or
    another member of the enum is another step, refused."""
    state = saved_by_main("drawn_rows")

    def resumed(step: Callable | None = None) -> tuple[str, ...]:
        return refusal(drawn_rows(step).train(DataPartition()), state)

    assert resumed() == ()
    assert resumed(drawing(seed=4)) and resumed(drawing(sign=Sign.DOWN))


def test_an_earlier_mixs_member_whose_steps_nothing_places_resumes_relaxed_alone():
    """Of a mix a main saved whose members repeat nothing, the one kept between others gone may have run the
    step of any of them, each a closure over another value: which was its own is not known, so an exact
    resume is refused, and a relaxed one reads on. This Dew's position says."""
    held = {"c": MEMBERS["c"]}
    for state, named in ((saved_by_main("mixed_bare"), ("code.member 0:name:c",)),
                         (saved_after_one(lambda: SAVED["mixed_bare"]().train(DataPartition())), ())):
        assert refusal(mixed(held, repeated=False).train(DataPartition()), state) == named
        # It had read a row of each of the first two members, and none of this one's.
        with positioned(mixed(held, repeated=False, resume="relaxed").train, state=state) as relaxed:
            assert list(next(relaxed)["id"]) == [203, 204]


@pytest.mark.parametrize("weights", [None, (1, 3)], ids=["the mix as it was", "its weights changed"])
def test_a_mix_that_keeps_a_member_holds_the_annotations_and_the_code_that_members_step_reaches(
        written, weights):
    """A streamed mix resumed with the members it had, or with other weights, whose kept member's step reads
    annotations that changed, or calls a helper in another module that did, is refused exactly, naming that
    member: each member's digest holds its own module's bytes alone, so a change of
    weights hid both. Unchanged, it resumes. A pool's processes, which agree what they read before any does
    (`Plan.identity`), are told apart by the annotations."""
    sources = (KINDS, SCHEMA, REACHING, "from $m2 import delta\n" + CONVERTING + """

def shifted(row):
    return bare({**row, "id": row["id"] + delta()})


def bare(row):
    return {**row, "bare": Bare.__name__}
""")
    at = {"kind": "int", "then": "", "by": 1, "other": 1}
    fill = written(sources)

    def reader(step: str, chosen=None, resume: str = "exact"):
        *_, user = fill(filled)
        members = [Pipeline(ROWS).named(name).map(made).repeat()
                   for name, made in (("left", getattr(user, step)), ("right", user.bare))]
        mixed = mix(members, **({} if chosen is None else {"weights": chosen}))
        return compile(mixed.batch(2), read="streamed", loading=READ, resume=resume).train(DataPartition())

    for step, change, kind in (("hinted", {"kind": "float"}, "annotations"), ("shifted", {"by": 10}, "code")):
        filled = dict(at)
        state = saved_after_one(lambda step=step: reader(step))
        identity = plan_identity(reader(step, weights))
        assert refusal(reader(step, weights), state) == ()
        filled = {**at, **change}
        if step == "hinted":
            assert plan_identity(reader(step, weights)) != identity
        (named,) = refusal(reader(step, weights), state)
        assert named == f"{kind}.member 0:name:left"
        assert refusal(reader(step, weights, "relaxed"), state) == ()


ORDERED = """import dataclasses
import typing


@dataclasses.dataclass(frozen=True)
class Options:
    given: dict


class RowSchema:
    id: typing.Annotated[int, Options($options)]
    size: int


$then
"""
FIRST = """from $m0 import RowSchema


def first(row):
    return {**row, "first": len(next(iter(RowSchema.__annotations__)))}
"""


def test_a_pools_processes_agree_on_the_order_their_annotations_are_in(written):
    """A step may compute by the order a class's annotations iterate in, or a mapping their metadata holds
    does (`next(iter(...))`), so processes that hold the same entries in another order read no one plan
    (`Plan.identity`, which a pool agrees before it reads). A set's order is each process's own, as its
    string hashing makes it, and tells none apart."""
    fill = written((ORDERED, FIRST))

    def identity(options: str, then: str = "") -> str:
        _, user = fill({"options": options, "then": then})
        return plan_identity(read_step(user.first))

    held = identity("{'a': 1, 'b': {0, 8}}")
    assert identity("{'a': 1, 'b': {0, 8}}") == held
    assert identity("{'a': 1, 'b': {8, 0}}") == held
    assert identity("{'b': {0, 8}, 'a': 1}") != held
    turned = "RowSchema.__annotations__ = dict(reversed(RowSchema.__annotations__.items()))"
    assert identity("{'a': 1, 'b': {0, 8}}", turned) != held
    # A container is its kind too, which a step may choose by.
    listed, paired = (identity("{}", f"RowSchema.__annotations__['size'] = {size}")
                      for size in ("[int]", "(int,)"))
    assert listed != paired


def test_a_mixs_plan_asks_what_a_members_step_reads_of_annotations_once(written):
    """A mix's plan names each step in its manifest and again under its member, and asks what the step reads
    of a class's annotations once, so both hold one answer, whatever a second would be."""
    (user,) = written(("""import sys

asked = []


class Asking(type):
    @property
    def __annotations__(cls):
        if sys._getframe(1).f_code.co_name != "first":
            asked.append(cls)
        return {"id": int}


class RowSchema(metaclass=Asking):
    pass


def first(row):
    return {**row, "first": len(RowSchema.__annotations__)}
""",))({})
    members = [Pipeline(ROWS).named(name).map(user.first).repeat() for name in ("left", "right")]
    compile(mix(members).batch(2), read="streamed", loading=READ)
    assert user.asked == [user.RowSchema]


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
