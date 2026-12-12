"""Values shared within one data compilation, never across independent compilations."""

from __future__ import annotations

import contextvars
import dataclasses
import functools
from collections.abc import Callable
from typing import cast

from dew import _checkout


@dataclasses.dataclass
class _Compilation:
    checkout: tuple[str, bool] | None = None
    reads: dict[tuple[Callable, int], tuple[object, object]] = dataclasses.field(default_factory=dict)


_COMPILING: contextvars.ContextVar[_Compilation | None] = contextvars.ContextVar("dew_data_compiling",
                                                                                 default=None)


def compiling[**Arguments, Result](function: Callable[Arguments, Result]) -> Callable[Arguments, Result]:
    """`function`, an entry point of the compiler, run as one compilation: every manifest it makes
    names one reading of the checkout, and each source is fingerprinted once (`once`); a compilation
    inside it is part of it."""
    @functools.wraps(function)
    def compiled(*arguments: Arguments.args, **options: Arguments.kwargs) -> Result:
        if _COMPILING.get() is not None:
            return function(*arguments, **options)
        token = _COMPILING.set(_Compilation())
        try:
            return function(*arguments, **options)
        finally:
            _COMPILING.reset(token)

    return compiled


def within[Result](function: Callable[[], Result]) -> Callable[[], Result]:
    """`function`, run in the compilation it was made in, as a thread a compilation starts runs it
    (`compiling`): a pool's thread holds no compilation of its own."""
    context = contextvars.copy_context()
    return lambda: context.copy().run(function)


def once[Owner, Result](function: Callable[[Owner], Result]) -> Callable[[Owner], Result]:
    """Read an object's value once in this compilation. Keep the owner alive with the cached result."""
    @functools.wraps(function)
    def read(owner: Owner) -> Result:
        scope = _COMPILING.get()
        if scope is None:
            return function(owner)
        key = function, id(owner)
        held = scope.reads.get(key)
        if held is None:
            value = function(owner)
            scope.reads[key] = owner, value
            return value
        return cast(Result, held[1])

    return read


def checkout_now() -> tuple[str, bool]:
    """The checkout's revision and whether it is clean, read once a compilation (`compiling`)."""
    compilation = _COMPILING.get()
    if compilation is not None and compilation.checkout is not None:
        return compilation.checkout
    read = _checkout.revision() or "unversioned", _checkout.clean()
    if compilation is not None:
        compilation.checkout = read
    return read
