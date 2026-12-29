"""A data step's identity (`dew.data.plan.StepIdentity`), which an exact resume holds: the code a step of the
user's own reaches where it declares no identity, and every value it holds."""

from __future__ import annotations

import dataclasses
import importlib
import json
import operator
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from string import Template
from types import ModuleType
from uuid import uuid4

import attrs
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import random as extended
from reader_support import resumed_changes, saved_after_one
from resumed_support import positioned

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Configured, Pipeline
from dew.data.sources import Memory

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)
ROWS = Memory(tuple({"id": np.int32(index)} for index in range(8)))
"""Eight records a resumed function step reads."""


def read_step(step, *, read: str = "indexed", resume: str = "exact", identity: str | None = None):
    pipeline = Pipeline(ROWS).map(step, **({} if identity is None else {"identity": identity}))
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


@dataclasses.dataclass(frozen=True)
class Edited:
    """A step of the user's own files, their `sources` each a module a later one may import (`$m0`), its
    blanks as `at` fills them when a run saves; the edits that change what the step computes (`changes`), a
    class's attributes set as the process runs that do (`assigned`), and the edits of what it reaches none of
    (`keeps`)."""

    sources: tuple[str, ...]
    step: Callable[..., object]
    at: Mapping[str, object]
    changes: tuple[Mapping[str, object], ...] = ()
    keeps: tuple[Mapping[str, object], ...] = ()
    assigned: tuple[tuple[str, str, object], ...] = ()
    reads: tuple[str, ...] = ("indexed",)
    identity: str | None = None
    script: bool = False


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
        (REACHING, CALLER), lambda _, user: user.Shifting(), **REACHED)}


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
    itself stated finitely, and what a generator (dataclasses, attrs) made its classes of. Any of it changed,
    in its file or as the process runs, an exact resume is refused, and a relaxed one reads on, naming the
    code; unchanged, or with only what it reaches none of changed, it resumes exactly."""
    edited = EDITED[name]
    fill = written(edited.sources)
    modules = fill(edited.at)

    def reader(resume: str = "exact"):
        if edited.script:
            for held in vars(modules[-1]).values():
                if isinstance(held, type):
                    monkeypatch.setattr(held, "__module__", "__main__")
            monkeypatch.setitem(sys.modules, "__main__", modules[-1])
        return read_step(edited.step(*modules), read=read, resume=resume, identity=edited.identity)

    def changed() -> bool:
        """Whether an exact resume is refused and a relaxed one reads on, naming the code alone."""
        if not refused(reader(), state):
            return False
        (named,) = resumed_changes(reader("relaxed"), state)
        return named.startswith("code.")

    state = saved_after_one(reader)
    for kept in ({}, *edited.keeps):
        modules[:] = fill({**edited.at, **kept})
        assert resumed_changes(reader(), state) == (), kept
    unheld = []
    for change in edited.changes:
        modules[:] = fill({**edited.at, **change})
        unheld += [] if changed() else [change]
    for owner, attribute, value in edited.assigned:
        modules[:] = fill(edited.at)
        monkeypatch.setattr(getattr(modules[-1], owner), attribute, value)
        unheld += [] if changed() else [(owner, attribute)]
    assert not unheld


STATED_IN_A_PROCESS = """import importlib
import json
import sys

sys.path.insert(0, sys.argv[1])
from dew.data.plan import StepIdentity

identity = StepIdentity.of(importlib.import_module(sys.argv[2]).Shifting())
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
    inside a list and a callable's parameters (CROSS-AM-01)."""
    name = f"stated_{uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(Template(source).substitute(GENERATED_AT))
    stated = []
    for seed in ("1", "2"):
        done = subprocess.run([sys.executable, "-c", STATED_IN_A_PROCESS, str(tmp_path), name],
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
}
"""A module of a user's annotation providers, each made of a schema (`provided(SCHEMA)`): a closure over it by
any name, the compiler's own among them, or a `functools.partial` of it."""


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
    from dew.data.plan import StepIdentity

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
