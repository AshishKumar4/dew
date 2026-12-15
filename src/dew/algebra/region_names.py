"""The decision that left each product region the algebra pass weighed as written, named in its equations'
scope (`named_decisions`): a compiled program's op names carry a scope past every enclosing call, a span's
body traced under no scope of its caller's included, so a boundary fusion of XLA's in a compiled step (the
custom-call boundaries' census) is joined to the decision of the region it came from by its op name."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Collection, Hashable, Iterator, Sequence

from jax.extend import core as jcore

from dew import _cache
from dew.algebra.fusion import Index, Region, RegionDecision, decided

NAMED_DECISIONS = _cache.elided_at_default(contextvars.ContextVar("named_decisions", default=False))
"""Whether the pass keeps each equation of a product region it weighed and wrote not in a scope naming the
decision that left it (`named_decisions`); the trace context keys it, so a program traced under it is held
apart from one traced under none."""


@contextlib.contextmanager
def named_decisions() -> Iterator[None]:
    """Within the block, every equation of a product region the pass weighed and left as written (its region
    declined, or a smaller one taken without it) is kept in a name scope `region[<verdict>]` naming the
    decision that left it (`_verdict`): an XLA fusion whose root is one names the region's decision; one
    naming none no region the pass weighed held. Names alone change, which no fusion of XLA's reads."""
    token = NAMED_DECISIONS.set(True)
    try:
        yield
    finally:
        NAMED_DECISIONS.reset(token)


def declined(index: Index, products: Sequence[Region], held: Collection[int],
             base: tuple[Hashable, Hashable]) -> dict[int, jcore.JaxprEqn]:
    """Each equation of `products`' regions no written region holds (`held`), at its place, in a name scope
    naming the verdict of the first region holding it (`_verdict`): its whole region's decision, the one
    that left it as written."""
    named: dict[int, jcore.JaxprEqn] = {}
    for found in products:
        left = [place for place in found.replayed if place not in held and place not in named]
        if not left:
            continue
        scope = f"region[{_verdict(decided(index, found, _base=base))}]"
        for place in left:
            equation = index.jaxpr.eqns[place]
            source = equation.source_info
            renamed = source.replace(name_stack=source.name_stack.extend(scope))
            named[place] = equation.replace(source_info=renamed)
    return named


def _verdict(decision: RegionDecision) -> str:
    """Why `decision` leaves its region as written, as `fusion._takes` decides it: a kernel the call names
    refusing it (`named`); a whole step's A/B to decide (`step_ab`); the first of its launch, prologue and
    epilogue no kernel of Dew's takes, by its refusal's code (`launch.<code>`) or XLA's being chosen for it
    (`epilogue.xla`); its price (`dearer`); its launch's residency (`resident`); none (`unweighed`) where no
    analysis reached it."""
    found = decision.analysis
    if found is None:
        return "unweighed"
    if found.refused is not None:
        return "named"
    if decision.candidate is not None:
        return "step_ab"
    stages = {"launch": found.launch, "prologue": found.prologue, "epilogue": found.epilogue}
    for stage, route in stages.items():
        if route is not None and route.refusal is not None:
            return f"{stage}.{route.refusal.code}"
        if route is not None and route.kernel == "xla":
            return f"{stage}.xla"
    if not found.cheaper:
        return "dearer"
    return "resident" if not found.resident else "taken"
