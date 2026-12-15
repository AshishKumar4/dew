"""A value's statement as one canonical text of the graph its parts make (`Graph`, `canonical`): each value
met once, by its key, a part met again a reference to its node; written so equal parts, one value's or equal
values' alike, within cycles too, are written once, the first in full and each later one `{SAME: number}`,
its text as long as its distinct parts and equal in every process that holds an equal value. The walks of
`dew._stated` and `dew.data.plan` state a graph through it, where stating each path apart is exponential in
a graph's depth (a closure every layer of a model reads through two of its cells)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Hashable, Iterator, Sequence

from dew._records import JSON

SAME = "\u0000same"
"""The one key of a reference to an equal part a statement wrote earlier (`canonical`): no name a statement
writes, so no literal value it holds (a sequence `("same", 1)` among them) reads as a reference."""

PART = "\u0000part"
"""The one key of a part's place in its parent's template (`ref`): no name a statement writes."""


def ref(node: int) -> JSON:
    """Node `node`'s place in its parent's template, which `canonical` writes as the node."""
    return {PART: node}


def node_of(held: JSON) -> int | None:
    """The node `held` is the place of (`ref`), None for any other part of a template."""
    if isinstance(held, dict) and len(held) == 1 and isinstance(number := held.get(PART), int):
        return number
    return None


@dataclasses.dataclass
class Graph:
    """One statement's graph: each value met once by its key (its `id` and whatever else its statement
    reads), its node's number; each node's template (its statement, each part a `ref`) and what made it
    (`made`, a closure over its value, so no other value takes its `id` while the graph is built)."""

    index: dict[Hashable, int] = dataclasses.field(default_factory=dict)
    made: list[Callable[[], JSON]] = dataclasses.field(default_factory=list)
    templates: list[JSON] = dataclasses.field(default_factory=list)

    def node(self, key: Hashable, template: Callable[[], JSON]) -> JSON:
        """The place (`ref`) of the node `template` states: the node `key` names already, a part met again,
        its template in the making among them (a cycle); else a new one, its template made with this one
        in place."""
        if (found := self.index.get(key)) is not None:
            return ref(found)
        number = len(self.templates)
        self.index[key] = number
        self.made.append(template)
        self.templates.append(None)
        self.templates[number] = template()
        return ref(number)


def parts(template: JSON) -> Iterator[int]:
    """The nodes `template`'s parts name (`ref`), in the order its text writes them."""
    stack = [template]
    while stack:
        held = stack.pop()
        if (node := node_of(held)) is not None:
            yield node
        elif isinstance(held, list):
            stack.extend(reversed(held))
        elif isinstance(held, dict):
            stack.extend(reversed(list(held.values())))


def _label(template: JSON) -> str:
    """`template`'s text with each of its parts one place, whatever node it names."""
    def marked(held: JSON) -> JSON:
        if node_of(held) is not None:
            return ref(0)
        if isinstance(held, list):
            return [marked(each) for each in held]
        if isinstance(held, dict):
            return {name: marked(each) for name, each in held.items()}
        return held
    return json.dumps(marked(template))


def _classes(labels: list[str], edges: list[list[int]], roots: list[int]) -> dict[int, Hashable]:
    """Each node's class among those `roots` reach: one for nodes whose unfoldings are equal (the coarsest
    bisimulation of the labelled graph whose children are ordered), a class this call's alone, which only
    tells nodes apart. One walk (without recursion) classes each node whose unfolding is finite as it
    leaves it, by its label and its children's classes, each such signature one class (consed); a node
    that reaches a cycle (a child still on the walk's path, or one that reaches a cycle) is classed after,
    all at once, by Moore's refinement from their labels, a finite child by its class, so each class of
    infinite unfoldings is one whatever cycles hold it (`[b, a]` beside `a = [a, a]`)."""
    classes: dict[int, Hashable] = {}
    consed: dict[tuple[str, tuple[Hashable, ...]], int] = {}
    infinite: set[int] = set()
    on_path: set[int] = set()
    for root in roots:
        walk = [(root, 0)] if root not in classes and root not in infinite else []
        while walk:
            node, at = walk.pop()
            if at == 0:
                on_path.add(node)
            if at < len(edges[node]):
                walk.append((node, at + 1))
                child = edges[node][at]
                if child not in classes and child not in infinite and child not in on_path:
                    walk.append((child, 0))
                continue
            if any(child in infinite or child in on_path for child in edges[node]):
                infinite.add(node)
            else:
                signature = (labels[node], tuple(classes[child] for child in edges[node]))
                classes[node] = ("finite", consed.setdefault(signature, len(consed)))
            on_path.discard(node)
    kinds: dict[int, Hashable] = {node: labels[node] for node in infinite}
    count = len(set(kinds.values()))
    while True:
        refined = {node: (kinds[node], tuple(kinds[child] if child in infinite else classes[child]
                                             for child in edges[node])) for node in infinite}
        names: dict[tuple, int] = {}
        kinds = {node: names.setdefault(signature, len(names)) for node, signature in refined.items()}
        if len(names) == count:
            break
        count = len(names)
    classes.update((node, ("infinite", kind)) for node, kind in kinds.items())
    return classes


def canonical(root: JSON, graph: Graph) -> JSON:
    """`root` (a template whose parts are nodes of `graph`) written whole: each part by its template, a part
    whose class (`_classes`) was written already as `{SAME: number}`, its number the order in which the walk
    first entered its class, given as it enters, so a cycle refers back to where it began."""
    edges = [list(parts(template)) for template in graph.templates]
    labels = [_label(template) for template in graph.templates]
    classes = _classes(labels, edges, list(parts(root)))
    written: dict[Hashable, int] = {}

    def write(held: JSON) -> JSON:
        if (node := node_of(held)) is not None:
            kind = classes[node]
            if (number := written.get(kind)) is not None:
                return {SAME: number}
            written[kind] = len(written)
            return write(graph.templates[node])
        if isinstance(held, list):
            return [write(each) for each in held]
        if isinstance(held, dict):
            return {name: write(each) for name, each in held.items()}
        return held

    return write(root)


type Marker = Callable[[int], JSON]
"""What a part met again on its own path was written as before `canonical` (`whole`), given how many marked
parts up the path it stands."""


def whole(root: JSON, graph: Graph, markers: Sequence[tuple[Hashable, Marker | None]]) -> JSON:
    """`root` written whole, as statements and descriptions were before `canonical`: each part wherever it is
    met; a part with a marker (`markers`, by node: the value it is, a node's key less what its walk read
    beside it, and its marker) stands on the path of the parts written within it, and the same value met
    again on that path is its marker, given how many marked parts stand from it up the path; a part with
    none is written again within itself, down to a marked part met again, the one that walk cut its cycle at
    (one whose cycle holds no marked part, which that walk never ended, an empty reference)."""
    path: list[int] = []

    def write(held: JSON) -> JSON:
        if (node := node_of(held)) is not None:
            value, marker = markers[node]
            met = [at for at, above in enumerate(path) if markers[above][0] == value]
            if met:
                marked = [above for above in path[met[0]:] if markers[above][1] is not None]
                if marker is not None:
                    return marker(len(marked))
                if not marked:
                    return ["again", None, 0]
            path.append(node)
            try:
                return write(graph.templates[node])
            finally:
                path.pop()
        if isinstance(held, list):
            return [write(each) for each in held]
        if isinstance(held, dict):
            return {name: write(each) for name, each in held.items()}
        return held

    return write(root)
