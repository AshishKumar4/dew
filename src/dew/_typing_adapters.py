"""The providers `typing` makes around a class's annotations on Python 3.14, a named tuple's and a typed
dict's (`ADAPTERS`), read off classes it makes here, each way it makes one: around the annotation scope
Python 3.14 compiles a class body's annotations to (this module defers none of its annotations, so its class
bodies compile so), or around the annotations handed it as a dict (a functional definition, or a class body
under `from __future__ import annotations`)."""

import types
import typing


class _Named(typing.NamedTuple):
    field: int


class _Typed(typing.TypedDict):
    field: int


ADAPTERS = frozenset(
    provider.__code__ for made in (_Named, _Typed, typing.NamedTuple("Named", [("field", int)]),
                                   typing.TypedDict("Typed", {"field": int}))
    if isinstance(provider := getattr(made, "__annotate__", None), types.FunctionType))
"""The code of each provider `typing` makes, Python's machinery as Python 3.12's `__annotations__` dict is
(`dew._sources._compiled_annotations`): no other provider, whoever made it, is (the review of row 21653's
fix: any provider no file of the user's wrote read as Python's). None before Python 3.14, whose classes
hold no provider."""
