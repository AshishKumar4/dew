"""Where a quantization's rules read a module: at the layers the model stores it at (`stored_rule`: a scanned
run's or a pipeline stage's layers, beneath the scope a module applied afresh is held at, `applied_at`),
and what they select of a decoder's layers, which run apart where it differs (`selected_at`), a fresh draw's
runs reading their first layer's (`drawn_alike`)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING

from dew import _cache

from .sharding import stored_paths

if TYPE_CHECKING:
    from dew.quantization import QuantizedTrace

_APPLIED_AT: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("dew_rules_applied_at",
                                                                             default=())


@contextlib.contextmanager
def applied_at(path: Sequence[str]) -> Iterator[None]:
    """Within the block, a module applied afresh (its own root: a layer's shape probe,
    `CausalTransformer.residual_dtype`) reads each rule beneath `path`, the scope its model holds it at, as
    its products there do (`stored_rule`): from its own root a rule naming the layer matched nothing."""
    token = _APPLIED_AT.set(tuple(path))
    try:
        yield
    finally:
        _APPLIED_AT.reset(token)


def selected_at(scope: Sequence[str], scopes: Iterable[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    """Which of `scopes`, the modules beneath the one at `scope` (each as its own suffix), the quantization
    the call runs under selects (`QUANTIZED_TRACE`'s policy, `Quantization.rule_for`): what a decoder's
    layer runs as beside its spec and its variables, so like layers a policy selects otherwise run apart
    (`CausalTransformer.scan_keys`, row 21832), one program running a run's. None selected without a
    policy naming its patterns."""
    trace: QuantizedTrace | None = _cache.QUANTIZED_TRACE.value
    policy = None if trace is None else trace.policy
    if policy is None:
        return ()
    return tuple(sorted(each for each in set(scopes) if policy.rule_for((*scope, *each)) is not None))


_DRAWING: contextvars.ContextVar[bool] = contextvars.ContextVar("dew_rules_drawing", default=False)


@contextlib.contextmanager
def drawn_alike() -> Iterator[None]:
    """Within the block, like layers draw their variables fresh under one scan (`decoder_stages`'
    initialization, `CausalTransformer.drawn_like`), whose forward keeps nothing a rule changes: no stored
    variable exists yet to select their rules by (`selected_at`), so a run of them reads its first layer's
    rule (`stored_rule`), where a call over variables runs layers selected otherwise apart."""
    token = _DRAWING.set(True)
    try:
        yield
    finally:
        _DRAWING.reset(token)


def stored_rule(index: Callable[[str], int | None], path: str,
                alike: Callable[[int, int], bool]) -> int | None:
    """The rule `index` gives the module at `path` as the model stores it (`sharding.stored_paths`, beneath
    the scope a module applied afresh is held at, `applied_at`): a scanned run's or a pipeline stage's its
    layers' rule, which their initialization quantized them by (rows 21804, 21830, 21831: a rule naming
    layers by index matched none of a run's, whose products then took none, a float product reading the
    banks stored quantized), the first of rules that quantize alike (`alike`, row 21832: each layer's own
    pattern of one recipe); a run whose layers read rules quantizing otherwise is refused, one program
    running them all, but in a fresh draw (`drawn_alike`)."""
    path = "/".join((*_APPLIED_AT.get(), *([path] if path else [])))
    first, *rest = (index("/".join(each)) for each in stored_paths(tuple(path.split("/")) if path else ()))
    if _DRAWING.get() or all(rule == first or (rule is not None and first is not None and alike(rule, first))
                             for rule in rest):
        return first
    raise ValueError(f"the layers of the scanned run at {path} read quantization rules that quantize "
                     f"otherwise ({', '.join(map(str, sorted({first, *rest}, key=str)))}), where one program "
                     "runs them all: select every layer of a run alike")
