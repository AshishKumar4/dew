"""What the making of one kernel call reads once (`one_call`, `once_a_call`): its table, held while the call's
route is chosen, its config derived and its launch emitted, and let go with it."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import weakref
from collections.abc import Callable

from jax._src import config as jax_config

from dew import _cache, _records

_CALL_SCOPED: contextvars.ContextVar[dict | None] = _cache.untraced(
    contextvars.ContextVar("call_scoped", default=None))
"""What a kernel call's making has read once (`one_call`, `once_a_call`): a call's own, which no trace reads
to make its program (`_cache.untraced`), so no trace kept past the call is keyed by it."""


def one_call[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """`function`, a kernel call's whole making (route choice, config derivation and pricing, launch
    emission), within which one table holds what `once_a_call` builds: a hook a launch reads traced once
    across them, nothing of it held past the outermost call."""
    @functools.wraps(function)
    def within(*args: P.args, **kwargs: P.kwargs) -> R:
        outer = _CALL_SCOPED.get()
        with _records.scoped(_CALL_SCOPED, {} if outer is None else outer):
            return function(*args, **kwargs)

    return within


def call_apart() -> contextlib.AbstractContextManager[None]:
    """A kernel call's making (`one_call`) whose table is its own, whichever stands around it: a refused
    call's later requirements, which several threads may ask at once in that call's context
    (`selection.KernelRefused.refusals`), none reading a table another fills."""
    return _records.scoped(_CALL_SCOPED, {})


def once_a_call[R](held, key: tuple, build: Callable[[], R], *, recorded: bool = True) -> R:
    """`build()` once a kernel call's making (`one_call`) for the object `held` (a hook, or a prepared
    hook's source), its `key` and the trace's context (`jax_config.trace_context()`: the assumption and
    numerics a kernel is chosen in), a reference to `held` kept beside its result while the call lasts
    (`_referenced`), an entry whose referent is no longer `held` stale (its id another object's) and built
    again; outside a call `build()` each time. `key`, hashable, holds everything `build` reads besides
    `held` and the context: a key missing one replays a build made for another. A build that records nothing
    into a trace's collections (`recorded` False: a launch's identity) is held alike under each of them
    (`_unrecorded`), which a weighing makes anew for every call it weighs."""
    call = _CALL_SCOPED.get()
    if call is None:
        return build()
    context = jax_config.trace_context()
    place = (id(held), key, context if recorded else _unrecorded(context))
    found = call.get(place)
    if found is None or found[0]() is not held:
        found = call[place] = (_referenced(held), build())
    return found[1]


@functools.cache
def _recording_places() -> frozenset[int]:
    """Where JAX's trace context holds the collections a trace records into (`_cache.RECORDING`)."""
    places = set()
    for context in _cache.RECORDING:
        marker = object()
        with context(marker):
            places.add(next(at for at, value in enumerate(jax_config.trace_context()) if value is marker))
    return frozenset(places)


def _unrecorded(context: tuple) -> tuple:
    """`context` without the collections a trace records into, under any of which a program is the same."""
    places = _recording_places()
    return tuple(None if at in places else value for at, value in enumerate(context))


def _referenced[T](held: T) -> Callable[[], T | None]:
    """`held` as `once_a_call` keeps it: by a weak reference, so a call's table holds none of an inner trace's
    values past that trace (a launch's bound arguments, whose arrays are its tracers: a call outlasting the
    branch of a `lax.switch` it traced held them, which `jax.checking_leaks` reports)."""
    try:
        return weakref.ref(held)
    except TypeError:
        # A value no weak reference names (a tuple, a dict): held while the call lasts, so its id names no
        # other object's entry.
        return lambda: held
