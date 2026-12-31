"""Classes `typing` and `typing_extensions` make, a named tuple and a typed dict each way each makes one
(`MADE`), whose providers of their annotations on Python 3.14 are the library's own (`dew._sources`): around
the annotation scope Python 3.14 compiles a class body's annotations to (this module defers none of its
annotations, so its class bodies compile so), or around the annotations handed it as a dict (a functional
definition, or a class body under `from __future__ import annotations`). `typing_extensions` makes its own
typed dicts, with a provider of its own, where it does not hand on typing's (row 21677)."""

import typing

import typing_extensions


class _Named(typing.NamedTuple):
    field: int


class _Typed(typing.TypedDict):
    field: int


class _ExtendedNamed(typing_extensions.NamedTuple):
    field: int


class _ExtendedTyped(typing_extensions.TypedDict):
    field: int


MADE: tuple[type, ...] = (
    _Named, _Typed, typing.NamedTuple("Named", [("field", int)]), typing.TypedDict("Typed", {"field": int}),
    _ExtendedNamed, _ExtendedTyped, typing_extensions.NamedTuple("Named", [("field", int)]),
    typing_extensions.TypedDict("Typed", {"field": int}))
"""The classes whose providers are the libraries' own (`dew._sources._ADAPTERS`)."""
