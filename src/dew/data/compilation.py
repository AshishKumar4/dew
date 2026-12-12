"""Values shared within one data compilation, never across independent compilations."""

from __future__ import annotations

import contextvars
import functools
from collections.abc import Callable

from dew import _checkout


def _by_owner[Owner, *Keys, Result](function: Callable[[Owner, *Keys], Result]
                                    ) -> Callable[[Owner, *Keys], Result]:
    readings: dict[int | tuple[object, ...], tuple[Owner, Result]] = {}

    def read(owner: Owner, *keys: *Keys) -> Result:
        key = (id(owner), *keys) if keys else id(owner)
        if key not in readings:
            readings[key] = owner, function(owner, *keys)
        return readings[key][1]

    return read


class _Compilation:
    def __init__(self):
        self.checkout: tuple[str, bool] | None = None
        self.reading = functools.cache(_by_owner)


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


def once[Owner, *Keys, Result](function: Callable[[Owner, *Keys], Result]
                              ) -> Callable[[Owner, *Keys], Result]:
    """One value per owner identity and immutable option tuple in the current compilation."""
    @functools.wraps(function)
    def read(owner: Owner, *keys: *Keys) -> Result:
        scope = _COMPILING.get()
        return function(owner, *keys) if scope is None else scope.reading(function)(owner, *keys)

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
