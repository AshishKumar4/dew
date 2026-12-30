"""What a member declares: a dataclass built from its fields (`record_class`, `constructor_fields`), a
function's or another class's parameters (`parameters`), each field's or parameter's annotation resolved
(`declared_type`, `parameter_type`), and its fields as one schema (`member_schema`), which the registry's
records and flags, a model's comparison and its configuration read, no default made (`member_fields` makes
them)."""

from __future__ import annotations

import dataclasses
import inspect
import sys
import types
import typing
import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING

from typing_extensions import Format, get_annotations

if TYPE_CHECKING:
    from dew.registry import Annotation, Configured


_DECLARED: weakref.WeakKeyDictionary[type, dict[str, Annotation]] = weakref.WeakKeyDictionary()
"""`declared_type`'s resolutions by class and field, which a record walk asks for every field it meets."""


def declared_type(member: type, field: str) -> Annotation:
    """Resolve one field's annotation, without evaluating unrelated ones, once a class and field
    (`_DECLARED`); one whose dependency is unavailable reads None afresh, as it may be defined later."""
    if field in (held := _DECLARED.setdefault(member, {})):
        return held[field]
    for owner in member.__mro__:
        annotations = get_annotations(owner, format=Format.FORWARDREF)
        if field not in annotations:
            continue
        selected = types.SimpleNamespace(__annotations__={field: annotations[field]})
        try:
            held[field] = typing.get_type_hints(
                selected, globalns=dict(vars(owner)),
                localns=vars(sys.modules[owner.__module__]))[field]
        except NameError:
            # Only this field's unavailable dependency leaves its value opaque.
            break
        return held[field]
    return None


type Parameters = dict[str, tuple[inspect.Parameter, Callable[..., Configured]]]


def parameters(member: type | Callable[..., Configured]) -> tuple[Parameters, bool]:
    """`member`'s named parameters, each with the function that declares it,
    and whether it takes any other keyword besides.

    A class's parameters are its constructor's, and a constructor that passes
    `**kwargs` on to its base's takes the base's too, as a few-step
    diffusion objective takes every `DiffusionObjective` argument. A subclass
    that names an argument again declares its own default for it."""
    owners = ([vars(owner)["__init__"] for owner in member.__mro__[:-1] if "__init__" in vars(owner)]
              if isinstance(member, type) else [member])
    named: Parameters = {}
    for owner in owners:
        held = list(inspect.signature(owner).parameters.values())[1 if isinstance(member, type) else 0:]
        for parameter in held:
            if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                named.setdefault(parameter.name, (parameter, owner))
        if not any(parameter.kind is parameter.VAR_KEYWORD for parameter in held):
            return named, False
    return named, bool(owners)


def parameter_type(function: Callable[..., Configured], name: str) -> Annotation:
    """Resolve the annotation of one parameter of `function`, or its return
    for `name="return"`, without evaluating the others. None where it has no
    annotation. An annotation naming what the function's module does not
    import at runtime raises, since a record cannot be read against it."""
    # A classmethod a record names, `Class.reader`, is a bound method; its
    # annotations and module are its function's.
    underlying = function.__func__ if isinstance(function, types.MethodType) else function
    if not isinstance(underlying, types.FunctionType):
        return None
    annotations = get_annotations(underlying, format=Format.FORWARDREF)
    if name not in annotations:
        return None
    selected = types.SimpleNamespace(__annotations__={name: annotations[name]})
    # The names the annotation was written among are its module's: a linen module's constructor is written
    # by Flax's dataclass transform, whose globals are Flax's own. Code made by exec names a module that may
    # not be loaded, and its globals are where it was written.
    module = sys.modules.get(underlying.__module__)
    namespace = underlying.__globals__ if module is None else vars(module)
    try:
        return typing.get_type_hints(selected, globalns=dict(namespace))[name]
    except NameError as error:
        raise ValueError(f"{function.__name__}'s annotation of {name} names what {underlying.__module__} "
                         f"does not import at runtime ({error}); a record is read against it, so "
                         f"import it there") from error


def record_class(member: Callable[..., Configured]) -> type | None:
    """`member` when it is a dataclass built from its fields, whose fields a
    record names; None for a function, a plain class, or a dataclass whose own
    constructor takes other arguments (a metric over its base's fields), each
    built from its parameters (`parameters`)."""
    if not (isinstance(member, type) and dataclasses.is_dataclass(member)):
        return None
    # The generated constructor takes the init fields, InitVars among them, in any order
    # keyword-only ones give it; a constructor of the class's own takes other names. The names
    # are read from its code (under any wrapper, as Flax wraps a module's), not its signature,
    # whose annotations may name a type not yet bound.
    constructor = inspect.unwrap(member.__init__)
    if not isinstance(constructor, types.FunctionType):
        return None
    code = constructor.__code__
    taken = set(code.co_varnames[1:code.co_argcount + code.co_kwonlyargcount])
    fields = {f.name for f in dataclasses.fields(member) if f.init}
    return member if fields <= taken <= set(member.__dataclass_fields__) else None


def constructor_fields(member: type) -> tuple[dataclasses.Field, ...]:
    """A dataclass's fields its constructor takes, a Flax module's `parent` and `name` aside: what
    rebuilding an instance under another class (a wrapper's, `wrapper_layers`) passes on."""
    return tuple(field for field in dataclasses.fields(member)
                 if field.init and field.name not in ("parent", "name"))


type MemberSchema = Mapping[str, tuple[Annotation, dataclasses.Field | inspect.Parameter]]
"""A member's fields as its records, flags and comparisons read them (`member_schema`): each one's annotation
by name, in order (None where its module cannot resolve it), and the field or argument that declares it, its
default and metadata (`dew._records.RUNS`) unmade."""


_SCHEMAS: weakref.WeakKeyDictionary[Callable[..., Configured], MemberSchema] = weakref.WeakKeyDictionary()
"""Each member's schema (`member_schema`), once its every annotation resolved."""


def member_schema(member: type | Callable[..., Configured]) -> MemberSchema:
    """`member`'s fields (`MemberSchema`): a dataclass's constructor's (`record_class`, a metric over its
    base's fields its constructor's), or the arguments a record of another member states, all but what the
    caller builds, the model first. Read once a member but where an annotation's module cannot resolve it
    yet (`declared_type`; row 21111: a comparison read each part's fields, its defaults made, for each)."""
    if (kept := _SCHEMAS.get(member)) is not None:
        return kept
    held, resolved = record_class(member), True
    declared: dict[str, tuple[Annotation, dataclasses.Field | inspect.Parameter]] = {}
    if held is not None:
        for field in constructor_fields(held):
            declared[field.name] = declared_type(held, field.name), field
            resolved = resolved and declared[field.name][0] is not None
    else:
        for name, (parameter, owner) in parameters(member)[0].items():
            if parameter.kind is parameter.POSITIONAL_OR_KEYWORD and parameter.default is parameter.empty:
                continue  # what the caller builds, the model first
            try:
                declared[name] = parameter_type(owner, name), parameter
            except ValueError:
                declared[name], resolved = (None, parameter), False
    schema = types.MappingProxyType(declared)
    if resolved:
        _SCHEMAS[member] = schema
    return schema


def member_fields(member: type | Callable[..., Configured]) -> Iterator[tuple[str, Configured, Annotation]]:
    """Each field `_member_flags` flags (`member_schema`): its name, its default, made (`dataclasses.MISSING`
    for none), and its annotation."""
    for name, (annotation, given) in member_schema(member).items():
        if isinstance(given, dataclasses.Field):
            default = given.default_factory() if callable(given.default_factory) else given.default
        else:
            default = dataclasses.MISSING if given.default is given.empty else given.default
        yield name, default, annotation
