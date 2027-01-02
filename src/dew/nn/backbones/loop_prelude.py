"""A looped decoder's prelude visits (`Loop.prelude`): each visit's span run lap by lap, a lap a damped step
of the span, `x + (F(x) - x) / laps` (`looping.damped`), each lap after the first reading and writing its
own cache and routing entries after the stack's own (`prelude_offset`), before every later pass's."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from flax import linen as nn

from .decoder_stack import WRITTEN, Loop, PassView


def prelude_offset(loop: Loop, layers: int, visit: int, lap: int) -> int:
    """Where lap `lap` (from 1, the first's own entries the stack's) of visit `visit` of `loop`'s prelude over
    a stack of `layers` keeps its span's entries (`PassView.offset`): after the stack's, each earlier visit's
    later laps', then this visit's earlier laps'."""
    earlier = sum((each.laps - 1) * (each.span[1] - each.span[0]) for each in loop.prelude[:visit])
    first, end = loop.prelude[visit].span
    return layers + earlier + (lap - 1) * (end - first)


def prelude_entries(loop: Loop, layers: int, runs: Sequence[tuple[int, int]]
                    ) -> list[tuple[int, int, int]]:
    """Each entry the prelude's later laps keep beyond the stack's own, as `looping.pass_entries` lists them
    over the stack's `runs`: `(stored first layer, first layer, count)`."""
    return [(prelude_offset(loop, layers, index, lap) + start - first, start, count)
            for index, ((first, end), laps) in enumerate(loop.prelude) for lap in range(1, laps)
            for start, count in runs if first <= start < end]


def prelude_layers(loop: Loop) -> list[int]:
    """The stack layer each entry the prelude's later laps keep runs, in their order (`prelude_offset`)."""
    return [layer for (first, end), laps in loop.prelude for _ in range(1, laps)
            for layer in range(first, end)]


def visited(model, x, span: tuple[int, int], part: Callable, **stack):
    """The layers `span` before `model`'s loop's first block run as `part` runs a span (`looping._part`), each
    of its prelude's visits within them lap by lap: a lap a damped step of the visit's span
    (`looping.damped`), each after the first over its own entries (`prelude_offset`) and its own routing
    entries where the call replays its routing (`LayerInputs.passed`)."""
    from .looping import damped

    loop, layers = model.loop, model.num_layers
    laps = {visit.span: (index, visit.laps) for index, visit in enumerate(loop.prelude)}
    for first, end in loop.parted(span):
        index, count = laps.get((first, end), (None, 1))
        for lap in range(count):
            if lap == 0:
                out = part(model, x, span=(first, end), **stack)
            else:
                assert index is not None, "a span run more than once is a visit's"
                offset = prelude_offset(loop, layers, index, lap)
                view = PassView(offset, first, end - first)
                layered = stack.get("per_layer_input")
                inputs = stack if layered is None or layered.experts is None else {
                    **stack, "per_layer_input": layered.passed(first, end - first, offset)}
                out = nn.map_variables(lambda module, x, inputs=inputs, span=(first, end): part(
                                           module, x, span=span, **inputs),
                                       mapped_collections=WRITTEN, trans_in_fn=view.inside,
                                       trans_out_fn=view.outside, mutable=True)(model, x)
            x = damped(x, out, count) if count > 1 else out
    return x
