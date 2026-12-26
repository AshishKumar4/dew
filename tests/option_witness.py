"""The option-witness gate (row 2285): each option a saved task is built with, derived from its type
(`alternatives`, `options_of`), passed through `dew train` to the task the run saves and witnessed there
(`witnessed_on`): held by the loaded task, or read by its answers to one request (`requested`)."""

import contextlib
import dataclasses
import inspect
import itertools
import types
import typing
from collections.abc import Mapping
from pathlib import Path

import jax
import numpy as np
from model_support import moved
from recording import finite
from run_kinds import (
    BESIDE,
    blocked,
    blockwise,
    decision,
    dreamed,
    jepa,
    lettered,
    lm,
    masked,
    merged,
    prefixed,
    requested,
    shared,
    trained_by_cli,
)

from dew import registry
from dew._cli.main import main
from dew._records import annotations_of
from dew.config import RunConfig
from dew.decision.layout import JOINT_ROW, QUESTION_ROW, Reads, RowSegment, SegmentLayout, built_in
from dew.registry import objectives


def members_of(annotation: type, base=None) -> list[object]:
    """The values of Dew's classes that are `annotation`s: every member of a registry kind
    (`registry.KINDS`) and every class its package exports (`dew.sampling`'s CFG, APG, ...) that derives
    from `annotation`, or, for a protocol, holds each method it declares, each built from its defaults,
    its required fields `base`'s of those names, the value a run saved, which one without them lacks. A
    protocol of a call alone (`dew.sampling.Strategy`) is held by a class its call's arguments bind to, not
    by every class called at all (a metric is no strategy: `_called_alike`)."""
    import importlib

    package = importlib.import_module(".".join(annotation.__module__.split(".")[:2]))
    found = [registry.imported(path) for kind in registry.KINDS for path in kind.paths.values()]
    found += [getattr(package, name) for name in getattr(package, "__all__", ())]
    declared = {name for name in vars(annotation) if not name.startswith("_")}
    protocol = registry.is_protocol(annotation)
    values = []
    for member in dict.fromkeys(found):
        if not isinstance(member, type):
            continue
        fits = member is not annotation and (
            all(callable(getattr(member, name, None)) for name in declared)
            and _called_alike(member, annotation) if protocol else issubclass(member, annotation))
        if not fits:
            continue
        required = [field.name for field in dataclasses.fields(member) if field.init and field.default
                    is dataclasses.MISSING and field.default_factory is dataclasses.MISSING] if (
            dataclasses.is_dataclass(member)) else []
        if not all(hasattr(base, name) for name in required):
            continue
        try:
            values.append(member(**{name: getattr(base, name) for name in required}))
        except (TypeError, ValueError):
            continue
    return values


def _called_alike(member: type, protocol: type) -> bool:
    """Whether `member`'s instances are called as `protocol` declares its call, where it declares one: a
    `__call__` of the class's own or a base's (a class's constructor is no call of its instances) that the
    call's positional arguments bind to (a parameter of its own with a default among them)."""
    import inspect

    declared = vars(protocol).get("__call__")
    if declared is None:
        return True
    called = next((vars(cls)["__call__"] for cls in member.__mro__
                   if cls is not object and "__call__" in vars(cls)), None)
    if called is None:
        return False
    positional = [parameter for parameter in inspect.signature(declared).parameters.values()
                  if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
    try:
        inspect.signature(called).bind(*(None for _ in positional))
    except (TypeError, ValueError):
        return False
    return True


WITNESSES = {Reads: (Reads((("row", "self", "causal"),)), Reads((("row", "self", "whole"),))),
             tuple[RowSegment, ...]: (built_in(None, "question_first"),)}
"""Values of Dew's classes that build from no defaults, and of tuples of them, each one a run here trains
with: a row's reads of its streams (`Reads`), here its one stream reading up to each token (a bidirectional
backbone's rows read so apart, a decision release's among them, which reads its rows whole unstated, so the
first value tried is one it answers apart by: row 20227, its whole reading tried first trained twice to no
change), or its whole document both ways; and a question layout's own row written as its segments
(`built_in`)."""


def members_built(member: type) -> list[object]:
    """`member` built from its defaults, where it has them, else its `WITNESSES`."""
    try:
        return [member()]
    except (TypeError, ValueError):
        return list(WITNESSES.get(member, ()))


def alternatives(annotation, base=None) -> list[object]:
    """The values `annotation` declares as alternatives, in its order: a literal's values, a flag's two, an
    optional's None and its member's (an optional number's beside the saved one), Dew's classes that are
    one (`members_of`), and a dataclass's instances: `base`, the value a run saved, with one of its fields
    changed to each of that field's alternatives, or, with no base, built over its fields' alternatives. A
    plain number or text declares none, nor a record (a union holding a mapping or a list), whose values
    are its writer's."""
    if isinstance(annotation, typing.TypeAliasType):
        return alternatives(annotation.__value__, base)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return alternatives(typing.get_args(annotation)[0], base)
    if origin is typing.Literal:
        return list(typing.get_args(annotation))
    if annotation is bool:
        return [False, True]
    if origin is tuple:
        return list(WITNESSES.get(annotation, ()))
    if origin in (types.UnionType, typing.Union):
        if record(annotation):
            return []
        members = typing.get_args(annotation)
        found = []
        for member in members:
            # A count's witnesses: one, two, where one is a block no wider than causal reading (a prefix
            # of one token), and one past the saved count, which a budget that one would cut to nothing
            # takes (a layout's option tokens); a number's, a half and twice the saved one.
            counts = [1, 2, *([base + 1] if type(base) is int else [])]
            numbers = [0.5, *([base * 2] if type(base) is float else [])]
            values = ([None] if member is type(None) else counts if member is int
                      else numbers if member is float else alternatives(member, base))
            if typing.get_origin(member) is tuple:
                values = [value for value in values if value != base]
            if dataclasses.is_dataclass(member) and not isinstance(base, member):
                values = [*members_built(member), *values]
            found += [value for value in values if value not in found]
        return found
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        if isinstance(base, annotation):
            # The saved value with one field changed, each field's alternatives in turn: the fields of
            # its own class, a subclass's beside the annotation's.
            saved = type(base)
            hints = annotations_of(saved)
            changed = []
            for name in (field.name for field in dataclasses.fields(saved) if field.init):
                for value in alternatives(hints[name], getattr(base, name)):
                    try:
                        changed.append(dataclasses.replace(base, **{name: value}))
                    except (TypeError, ValueError):
                        continue
            return [base, *(value for value in changed if value != base)]
        hints = annotations_of(annotation)
        fields = [field.name for field in dataclasses.fields(annotation) if field.init]
        declared = {name: alternatives(hints[name]) for name in fields}
        declared = {name: values for name, values in declared.items() if len(values) > 1}
        try:
            built = [annotation(**{name: values[index] for name, values in declared.items()})
                     for index in (0, 1)]
        except (TypeError, ValueError):
            return members_of(annotation, base)
        return list(built) if declared and built[0] != built[1] else []
    if isinstance(annotation, type) and annotation.__module__.startswith("dew."):
        return members_of(annotation, base)
    return []


def record(annotation) -> bool:
    """Whether `annotation` is a record's: a union holding a mapping or a list, whose values its writer's
    are."""
    if isinstance(annotation, typing.TypeAliasType):
        return record(annotation.__value__)
    if typing.get_origin(annotation) is typing.Annotated:
        return record(typing.get_args(annotation)[0])
    return typing.get_origin(annotation) in (types.UnionType, typing.Union) and any(
        typing.get_origin(member) in (dict, list, typing.Mapping) or member in (dict, list)
        for member in typing.get_args(annotation))


def dews(annotation) -> bool:
    """Whether `annotation` names one of Dew's types anywhere within it: alone, in a union, an alias or a
    container's arguments (a tuple of a layout's segments)."""
    if isinstance(annotation, typing.TypeAliasType):
        return dews(annotation.__value__)
    if isinstance(annotation, type) and typing.get_origin(annotation) is None:
        return annotation.__module__.startswith("dew.")
    return any(dews(argument) for argument in typing.get_args(annotation) if argument is not Ellipsis)


def bare(annotation):
    """`annotation` as a field of its type declares it: an alias's value, an annotated type's own, an
    optional's member."""
    if isinstance(annotation, typing.TypeAliasType):
        return bare(annotation.__value__)
    if typing.get_origin(annotation) is typing.Annotated:
        return bare(typing.get_args(annotation)[0])
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if typing.get_origin(annotation) in (types.UnionType, typing.Union) and len(members) == 1:
        return bare(members[0])
    return annotation


@dataclasses.dataclass(frozen=True)
class Reach:
    """Where `dew train` sets an option (`reach`): the run's field `path`, of type `annotation`, whose value
    is the option, or, where `builds`, a builder whose call makes it (a preset its process)."""

    path: str
    annotation: object
    builds: bool = False

    def made(self, value):
        """The option a value of this field gives the task."""
        return value() if self.builds and value is not None else value

    def makes(self, value) -> bool:
        """Whether a value of this field gives the task an option: a builder may refuse its own numbers."""
        try:
            self.made(value)
        except ValueError:
            return False
        return True


def builds(annotation, option) -> bool:
    """Whether a value of `annotation` is a builder whose call returns an `option` (a preset its process)."""
    members = [member for member in typing.get_args(bare(annotation)) or (bare(annotation),)
               if member is not type(None)]
    def made(member) -> set:
        returned = typing.get_type_hints(member.__call__).get("return") if callable(member) else None
        return set(typing.get_args(returned) or (returned,))
    return any(isinstance(member, type) and bare(option) in made(member) for member in members)


def holds(field, option) -> bool:
    """Whether a run's field of type `field` takes an option of type `option`: the same type, or a tuple
    whose items' kinds hold the option's items' (a run's row segments a question layout's)."""
    if field == option:
        return True
    if typing.get_origin(field) is not tuple or typing.get_origin(option) is not tuple:
        return False
    def kinds(annotation) -> set:
        item = typing.get_args(annotation)[0]
        item = item.__value__ if isinstance(item, typing.TypeAliasType) else item
        return set(typing.get_args(item) or (item,))
    return kinds(option) <= kinds(field)


CONFIG_MODULES = ("dew.config", "dew.decision.config")
"""The modules of a run's sections, whose fields reach a saved task's options (`reach`): a decision run's rows
and context among them (`RowBudgets`, `CrossContext`)."""


def reach(run: RunConfig, objective: str, name: str, annotation, argument: bool = True) -> Reach | None:
    """Where `dew train` sets a saved task's option `name` of `annotation`: a field of the run, or of a
    section it holds, declared of that type (a number or a text's of that name) or a builder of it
    (`builds`), else, with `argument`, its objective's argument of that name; None where it has none."""
    # A number's or a text's field is the option's by its name; any other type's, by its type.
    named = bare(annotation) in (int, float, str, bool)

    def paths(kind: type, prefix: str):
        hints = annotations_of(kind, include_extras=True)
        for field in dataclasses.fields(kind):
            hint = hints[field.name]
            # A section's field names its option by its path, its dots as underscores (a decision run's
            # `context.encoder`, the settings' `context_encoder`).
            if (name in (field.name, f"{prefix}{field.name}".replace(".", "_")) if named
                    else holds(bare(hint), bare(annotation))):
                yield Reach(prefix + field.name, hint)
            elif not named and builds(hint, annotation):
                yield Reach(prefix + field.name, hint, builds=True)
            # A section by its declared class, one a run holds unset among them (a decision run's context).
            elif (isinstance(section := bare(hint), type) and dataclasses.is_dataclass(section)
                  and section.__module__.startswith(CONFIG_MODULES)):
                yield from paths(section, f"{prefix}{field.name}.")
    found = next(paths(type(run), ""), None)
    if found is None and argument and name in inspect.signature(objectives[objective]).parameters:
        return Reach(f"objective.{name}", annotation)
    return found


@dataclasses.dataclass(frozen=True)
class Option:
    """An option a saved task is built with: its name in the settings, dotted where it is a field of one
    of theirs (`layout.reads`), its alternatives (`witnessed`), where `dew train` sets it (`reach`), None
    where nothing does, and the field that declares it."""

    name: str
    values: list[object]
    found: Reach | None
    field: dataclasses.Field


def unwitnessed(kind: type, options) -> list[str]:
    """The fields of `kind` of Dew's types (`dews`) that declare fewer than two alternatives, so no option
    of `options` witnesses them, none declared derived from the run nor a record, its writer's."""
    hints = annotations_of(kind)
    return [field.name for field in dataclasses.fields(kind) if field.name not in options
            and dews(hints[field.name]) and "derived" not in field.metadata and not record(hints[field.name])]


def options_of(run: RunConfig, objective: str, kind: type, base, prefix: str = "") -> list[Option]:
    """The options `base`, a `kind` a run saved, holds (`witnessed`), each where `dew train` sets it. A
    field its class declares derived is the run's, set by no objective argument, which the run fills
    (`ObjectiveConfig.build`); where its saved value is a dataclass the run builds from fields of its own
    (a decision run's layout from its budgets, `_budgeted`), its options are that value's fields', each
    reached as the run sets it. A field of Dew's types that no alternative witnesses fails."""
    hints = annotations_of(kind)
    fields = {field.name: field for field in dataclasses.fields(kind)}
    declared = witnessed(kind, base)
    missing = unwitnessed(kind, declared)
    assert not missing, f"{kind.__name__}'s {', '.join(missing)} declares no alternative to witness it by"
    found = []
    for name, values in declared.items():
        derived = "derived" in fields[name].metadata
        # An objective's argument of the name is the settings' own option, not a field of a value the run
        # builds (a decision objective's segments count, a layout's segments).
        path = reach(run, objective, name, hints[name], argument=not derived and not prefix)
        value = getattr(base, name)
        # A derived value the run builds is itself an option the run fills (`--head`'s labels), and its
        # fields are options of their own.
        found.append(Option(prefix + name, values, path, fields[name]))
        if path is None and derived and dataclasses.is_dataclass(value) and not isinstance(value, type):
            found += options_of(run, objective, type(value), value, f"{prefix}{name}.")
    return found


def held_at(value, name: str):
    """The option a dotted `name` names in `value`, a field of a field where it is dotted."""
    for part in name.split("."):
        value = getattr(value, part)
    return value


def replaced(value, name: str, option):
    """`value` with the option a dotted `name` names in it replaced by `option`."""
    head, _, rest = name.partition(".")
    inner = replaced(getattr(value, head), rest, option) if rest else option
    return dataclasses.replace(value, **{head: inner})


def flag(value, annotation) -> object:
    """`value` as a run's record holds it for a field of `annotation` (`RunConfig.override` sets it): a
    scalar as itself, a tuple as its list, anything else as its record."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, tuple) and all(isinstance(item, bool | int | float | str) for item in value):
        return list(value)
    return registry.to_record(value, bare(annotation))


class TaskRun(typing.NamedTuple):
    """A run whose saved task witnesses options (`TASK_RUNS`): its builder, its objective's name, the
    options it witnesses, all it holds where None, and its cell's name, its builder's where None (another
    cell of the builder's names its own)."""

    builder: typing.Callable
    objective: str
    options: tuple[str, ...] | None = None
    name: str | None = None

    @property
    def cell(self) -> str:
        """The name of the run's cell (`test_run_options.CELLS`)."""
        return self.name or self.builder.__name__


TASK_RUNS = {"TextSettings": (TaskRun(prefixed, "lm"),),
             "MaskedSettings": (TaskRun(masked, "masked_diffusion"), TaskRun(dreamed, "masked_diffusion")),
             "BlockSettings": (TaskRun(blockwise, "block_diffusion"),),
             "DecideSettings": (
                 TaskRun(decision, "decision", ("layout", "layout.head_max_len", "layout.option_text",
                                                "layout.option_tokens", "layout.order", "layout.parallel",
                                                "layout.reads", "options")),
                 TaskRun(decision, "decision", ("context_encoder", "layout.framing"), "beside"),
                 TaskRun(blocked, "decision", ("layout.blocks", "layout.segments", "layout.split",
                                               "specials")),
                 TaskRun(lettered, "decision", ("layout.form", "layout.labels")),
                 TaskRun(merged, "decision", ("layout.unit",)),
                 TaskRun(shared, "decision", ("layout.shared_state", "layout.siblings"))),
             "ModelSettings": (TaskRun(jepa, "jepa"),)}
"""The runs here of an objective that records each saved task's settings: a decision release's, which exports,
the same release's for the options a reader takes only beside others (`BESIDE`), each a run of its own, in a
cell apart so each cell fits its group (row 20227), a fresh head's over a backbone that reads blocks, a fresh
letter readout's, whose labels its layout takes, a fresh head's over a tokenizer that merges, whose unit a row
shows, and a letter readout's whose rows ask a request's questions over one state, each continuing it; a
masked run over a release, whose walk it takes; a JEPA encoder's, whose native release records no settings of
its own (`dew.inference.models.ModelSettings`)."""


def witnessed(settings: type, base=None) -> dict[str, list[object]]:
    """Each field of `settings` its record holds that declares alternatives (`alternatives`), with them:
    about `base`'s value of it, the settings a run saved, where given."""
    hints = annotations_of(settings)
    # A field its class's record holds none of (`metadata={"record": False}`) is no option a saved task
    # is built with: no save states it (a question layout's reading under an earlier data plan).
    # A segment layout's field only another form's row reads (`JOINT_ROW`, `QUESTION_ROW`) is none of the
    # options a saved task of this form is built with: it holds its default, the form refusing any other.
    other = (QUESTION_ROW if base.joint else JOINT_ROW) if isinstance(base, SegmentLayout) else None
    declared = {field.name: alternatives(hints[field.name], getattr(base, field.name, None))
                for field in dataclasses.fields(settings)
                if field.metadata.get("record", True) and not (other and field.metadata.get(other))}
    return {name: values for name, values in declared.items() if len(values) > 1}


SETTINGS = sorted({cls.settings for cls in (objectives[name] for name in objectives)
                   if cls.settings is not None}, key=lambda settings: settings.__name__)
"""Every settings type an objective saves its task with, each one witnessed (`witnessed_on`): one whose
options a saved value alone declares (a block process's) is collected too, and fails where none is."""


def held_by(task, depth: int = 3) -> dict[str, tuple[object, str]]:
    """Where the loaded `task` holds each of its values, by path: the object and its attribute's name, for
    its attributes, and theirs where they are Dew's objects or dataclasses (its model's fields), `depth`
    deep."""
    found, frontier = {}, [("", task)]
    for _ in range(depth):
        following = []
        for prefix, value in frontier:
            names = ([field.name for field in dataclasses.fields(value)] if dataclasses.is_dataclass(value)
                     else list(vars(value)) if type(value).__module__.startswith("dew.") else [])
            for name in names:
                inner = getattr(value, name, None)
                found[prefix + name] = (value, name)
                if dataclasses.is_dataclass(inner) or type(inner).__module__.startswith("dew."):
                    following.append((f"{prefix}{name}.", inner))
        frontier = following
    return found


def held(task) -> dict[str, object]:
    """What the loaded `task` holds, by path (`held_by`)."""
    return {path: getattr(holder, name, None) for path, (holder, name) in held_by(task).items()}


def answers(task) -> list[object]:
    """What one request of `task` answers (`requested`), each leaf a host value, in order: a result's real
    rows as a process reads them (`host`), not the padding rows a mesh's devices hold, which its placement
    alone decides."""
    from dew.diffusion.block import CanvasGeneration
    from dew.inference.images import Images
    from dew.sampling.text import Generation

    def leaves(value) -> list[object]:
        if isinstance(value, Generation | CanvasGeneration | Images):
            value = value.host()
        if isinstance(value, Mapping):
            return [leaf for name in sorted(value) for leaf in leaves(value[name])]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return [leaf for field in dataclasses.fields(value)
                    for leaf in leaves(getattr(value, field.name))]
        if isinstance(value, list | tuple):
            return [leaf for item in value for leaf in leaves(item)]
        # A generation's decoder, a callback each request builds anew, is how it reads, not what it answers.
        if callable(value):
            return []
        return [np.asarray(value) if isinstance(value, jax.Array | np.ndarray) else value]
    return leaves(requested(task))


def answered_alike(first: list[object], second: list[object]) -> bool:
    """Whether two requests' answers (`answers`) are one: each leaf equal, an array's in shape and in
    every entry, each number of either finite first (`recording.finite`); no request a test makes
    (`requested`) answers a number that is not."""
    for leaf in (*first, *second):
        assert finite(leaf), f"a request answers a number that is not finite: {leaf}"

    def alike(a, b) -> bool:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape
                    and np.array_equal(a, b))
        return bool(a == b)
    return len(first) == len(second) and all(alike(a, b) for a, b in zip(first, second, strict=True))


def saved_with(run: RunConfig, root: Path, name: str, settings: type, assigned: dict[str, str]):
    """The `settings` the task of `run` saves after one step of `dew train` with each `path=value` of
    `assigned` set (`trained_by_cli`), and the task loaded from them (`dew.pipeline`)."""
    import dew
    from dew.inference.tasks import SavedRun, saved_settings

    directory = trained_by_cli(run, root, name, assigned)
    return saved_settings(SavedRun.pinned(str(directory)).record, settings), dew.pipeline(str(directory))


def same(first, second) -> bool:
    """Whether two values are one option: of one type and one record (`registry.to_record`), as a run
    saves and reads them, where a schedule compares by its numbers, not its identity."""
    if type(first) is not type(second):
        return False
    try:
        return registry.to_record(first, type(first)) == registry.to_record(second, type(second))
    except (TypeError, ValueError):
        return bool(first == second)


def accepted(saved, name: str, value) -> bool:
    """Whether `saved` settings take `value` for the option `name` names beside the rest they hold."""
    try:
        replaced(saved, name, value)
    except (TypeError, ValueError):
        return False
    return True


class Witnessed(typing.NamedTuple):
    """What a run witnessed (`witnessed_on`): the options it set, why each it did not witness was not, whether
    it exported, and every option it holds."""

    options: dict[str, Option]
    failures: dict[str, str]
    exports: bool
    held: frozenset[str]


def witnessed_on(ran: TaskRun, settings: type, root: Path,
                 elsewhere: frozenset[str] = frozenset()) -> Witnessed:
    """The options of `settings` that `ran` witnesses (`options_of`, `TaskRun.options`), and why each it
    does not is not: one with no path its settings do not declare derived, or derived from data the run leaves
    unfilled; one no value of which trains, saves and is consumed by the loaded task: held where the run that
    sets none held another (`held`), and answered apart from the same task holding that again in its place,
    the consumer's work, not its record (`unread`); by a released task's export (`dew export`) reloaded as its
    users load one too. An option another run witnessed already (`elsewhere`) is not set again.

    One run of `dew train` sets as many options as it takes, since the loaded task is asked with each alone
    put back. An option its reader takes only beside others (`BESIDE`) has a run of its own, as has one whose
    value another there holds, which the task's fields would not tell apart. A run its reader refuses is
    halved, and an option not witnessed beside the others is set alone before it fails, each of its values in
    turn."""
    import dew
    from dew.objectives.base import ReleasedTask

    root.mkdir(parents=True)
    run = ran.builder(root, drawn=False)
    saved_task = objectives[ran.objective].saved_task
    base, task = saved_with(run, root, "unset", settings, {})
    before = held(task)
    exports = (saved_task is not None and issubclass(saved_task, ReleasedTask)
               and exported(root, "unset", task))
    every = {option.name: option for option in options_of(run, ran.objective, settings, base)}
    options = {name: option for name, option in every.items()
               if name not in elsewhere and (ran.options is None or name in ran.options)}
    failures = {}
    for name, option in options.items():
        if option.found is None and "derived" not in option.field.metadata:
            failures[name] = "it has no path"
        # A derived field the run fills, from its data or the option its declaration names (`--head`'s
        # labels): on one run at least, where it holds other than its default.
        elif (option.found is None and option.field.default is not dataclasses.MISSING
              and same(held_at(base, name), option.field.default)):
            failures[name] = "the run fills none"
    reaches = {name: option.found for name, option in options.items() if option.found is not None}
    # A builder's path is witnessed by its own alternatives, each the option its call makes; an option
    # set beside what its reader takes it with (`BESIDE`) is judged by the run alone.
    left = {name: [value for value in (alternatives(found.annotation) if found.builds
                                       else options[name].values)
                   if found.makes(value) and not same(found.made(value), held_at(base, name))
                   and (name in BESIDE or accepted(base, name, found.made(value)))]
            for name, found in reaches.items()}
    refused: dict[str, list[str]] = {name: [] for name in left}
    hints = annotations_of(type(run), include_extras=True)
    ran_as = itertools.count()

    def attempt(names: list[str]) -> None:
        """Set each of `names` to its next value in one run, and drop those it witnesses from `left`."""
        values = {name: left[name][0] for name in names}
        label = f"{names[0]}-{next(ran_as)}"
        flags = {path: flag(value, hints[path]) for name in names
                 for path, value in BESIDE.get(name, {}).items()}
        flags |= {reaches[name].path: flag(value, reaches[name].annotation) for name, value in values.items()}
        why = {}
        try:
            saved, task = saved_with(run, root, label, settings, flags)
        except ValueError as error:  # A reader refused it, which names what refused it.
            why = dict.fromkeys(names, str(error))
        else:
            asked = {"": Asked.of(task)}
            if exports and exported(root, label, task):
                asked["its export: "] = Asked.of(dew.pipeline(str(root / "exported" / label)))
            for name, value in values.items():
                option = reaches[name].made(value)
                if not same(held_at(saved, name), option):
                    why[name] = f"saved {held_at(saved, name)!r}"
                    continue
                for said, each in asked.items():
                    if (missed := unread(each, before, name, option)) is not None:
                        why[name] = said + missed
                        break
        for name in names:
            if name not in why:
                del left[name], refused[name]
        if len(names) == 1 and why:
            refused[names[0]].append(f"{left[names[0]].pop(0)!r}: {why[names[0]]}")
        elif len(why) == len(names):
            attempt(names[:len(names) // 2])
            attempt(names[len(names) // 2:])
        else:
            for name in why:
                attempt([name])

    while waiting := [name for name, values in left.items() if values]:
        first = waiting[0]
        together = [first]
        if first not in BESIDE:
            # Keep the option under test distinguishable from every other change. Two budgets
            # can share a training run by taking distinct cuts, and mutually exclusive options
            # get separate runs before a CLI call has to discover the conflict.
            combined = replaced(base, first, reaches[first].made(left[first][0]))
            for name in waiting[1:]:
                if name in BESIDE:
                    continue
                for index, candidate in enumerate(left[name]):
                    if any(same(candidate, left[other][0]) for other in together):
                        continue
                    try:
                        combined = replaced(combined, name, reaches[name].made(candidate))
                    except (TypeError, ValueError):
                        continue
                    left[name].insert(0, left[name].pop(index))
                    together.append(name)
                    break
        attempt(together)
    failures |= {name: f"no alternative witnesses it: {why or 'none to set'}"
                 for name, why in refused.items()}
    return Witnessed(options, failures, exports, frozenset(every))


def exported(root: Path, name: str, task) -> bool:
    """Whether `dew export` writes the run `name` under `root`, False where it refuses a model whose format
    holds no cross-attention layer its context reads through; any other failure is the export's own."""
    from dew.decision.task import Decide
    from dew.interop.layouts import CROSSING_UNWRITTEN, unwritten_extension

    if isinstance(task, Decide) and unwritten_extension(task.model.backbone) == CROSSING_UNWRITTEN:
        return False
    return main(["export", str(root / "runs" / name), str(root / "exported" / name)]) == 0


class Asked(typing.NamedTuple):
    """A loaded task with every weight drawn afresh (`model_support.moved`), so no part of the model answers
    every input alike as an untrained one may (a zero-initialized output layer, a run whose first step its
    warmup leaves unstepped); what it holds (`held`), and what one request of it answers (`answers`)."""

    task: object
    holds: dict[str, object]
    answered: list[object]

    @classmethod
    def of(cls, task) -> "Asked":
        drawn = dataclasses.replace(task, variables=moved(task.variables, jax.random.key(2639), 0.1))
        answered = answers(drawn)
        assert answered_alike(answered, answers(drawn)), "a request of one task answers apart twice"
        return cls(drawn, held(task), answered)


def unread(asked: Asked, before: dict[str, object], name: str, option) -> str | None:
    """Why the loaded task `asked` does not consume `option`, the option `name` it was set to, None where it
    does: it holds it nowhere it held another `before`, under the option's own name where any place has it, or
    a request of it answers as the same task does holding there what it held before: the same weights, the
    option alone apart, so what differs is the consumer's work with it, not its record."""
    places = [path for path, inner in asked.holds.items()
              if same(inner, option) and path in before and not same(before[path], inner)]
    own = name.rpartition(".")[2]
    places = [path for path in places if path.rpartition(".")[2] == own] or places
    if not places:
        return "the task loaded holds none set"
    # Swapped wherever a dataclass holds it, which rebuilds what the task derives from it; a copy an
    # object of another kind holds goes with the dataclass that made it.
    swapped = asked.task
    try:
        for path in places:
            with contextlib.suppress(TypeError):
                swapped = replaced(swapped, path, before[path])
        if swapped is asked.task:
            return "the task loaded holds it nowhere a swap reaches"
        alike = answered_alike(asked.answered, answers(swapped))
    except ValueError as error:  # What the task held before, beside the run's other options, refused.
        return f"the task refuses {[before[path] for path in places]} in its place: {error}"
    return None if not alike else f"a request of it answers as with {[before[path] for path in places]}"


def the_attention_forms_a_run_names_reach_its_step(tmp_path):
    """A GPU flow's cell (tests/test_gpu_training.py): the attention forms a run's numerics name on the
    record (`trainer.precision`, `Numerics.forms`) reach its step through the default route: a
    step in the accurate forms (the template's kernels) and one in the fast (the fast route's), the model's
    compute float32 in both, differentiate its batch apart, so the route reads the run's forms, not its
    record alone (ledger 2350). Each parameter's gradient summaries tell them apart where the loss cannot:
    one step from a fresh model scores every batch near the log of its vocabulary, Adam's first update is
    the rate times the gradient's sign, and the whole gradient's norm agreed to float32's last bit on an
    H100 while a third of the parameters' summaries parted (ledger 3153, TR-3153-forms-probe2). A CPU
    multiplies fp32 one way in both, so only a GPU tells them apart."""
    from dew.nn.numerics import Numerics
    from dew.training import Inspection, LocalTracker

    run = lm(tmp_path, drawn=False)
    watched = flag(Inspection(paths=("*",), targets=("grads",), every=1), Inspection)
    gradients = {}
    for forms in ("fast", "accurate"):
        trained = trained_by_cli(run, tmp_path, forms, {
            "trainer.precision": flag(Numerics(forms=forms), Numerics), "trainer.inspection": watched})
        gradients[forms] = {name: value for _, values in LocalTracker(trained / "tracking").scalars()
                            for name, value in values.items() if name.startswith("inspect/grads/")}
    assert gradients["fast"] and gradients["fast"].keys() == gradients["accurate"].keys()
    assert gradients["fast"] != gradients["accurate"]
