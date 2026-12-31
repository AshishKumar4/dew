"""Classes `typing` makes, a named tuple and a typed dict each way it makes one (`MADE`), whose providers
of their annotations on Python 3.14 are typing's own (`dew._sources`): around the annotation scope Python
3.14 compiles a class body's annotations to (this module defers none of its annotations, so its class bodies
compile so), or around the annotations handed it as a dict (a functional definition, or a class body under
`from __future__ import annotations`)."""

import typing


class _Named(typing.NamedTuple):
    field: int


class _Typed(typing.TypedDict):
    field: int


MADE: tuple[type, ...] = (_Named, _Typed, typing.NamedTuple("Named", [("field", int)]),
                          typing.TypedDict("Typed", {"field": int}))
"""The classes whose providers are typing's (`dew._sources._ADAPTERS`)."""
