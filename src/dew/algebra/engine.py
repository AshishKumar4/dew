"""The engine's e-graph bridge (docs/design/algebra.md §6.6): a region's terms and facts emitted once
(`dew._rime.pricing`), its saturation, `rime-facts` pricing, in-process HiGHS MILP/B&B extraction, and
`CheckedDag` validation executed natively in Rust (`_rime`, `rime-algebra`)."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import rime as _rime

from dew._rime import terms
from dew._rime.algebra import ArenaValue

if TYPE_CHECKING:
    from rime._rime import SaturationReportDict

    from dew.algebra import rules


@dataclasses.dataclass(frozen=True)
class Saturation:
    """The limits a region's saturation stops at, from its size (`limits`): nodes at `growth` per equation,
    iterations at `depth` per level of its longest chain of the language's equations, each at least one."""

    growth: int
    depth: int

    def __post_init__(self):
        if self.growth < 1 or self.depth < 1:
            raise ValueError(f"a saturation's limits are each at least one, not growth {self.growth} and "
                             f"depth {self.depth}: none would stop a region before its first iteration")

    def limits(self, region: terms.Region) -> tuple[int, int]:
        """The nodes and iterations `region` may take."""
        return self.sized(region.equations, region.depth)

    def sized(self, equations: int, depth: int) -> tuple[int, int]:
        """The nodes and iterations an input of `equations` equations whose longest chain is `depth` may
        take."""
        return self.growth * max(1, equations), self.depth * max(1, depth)


SATURATION = Saturation(growth=64, depth=4)
"""The engine's limits (§6.6)."""


@dataclasses.dataclass(frozen=True)
class AlgebraReport:
    """What one region's rewrite did: the equations it read, the sets admitted and the matches each fired,
    its limits, its iterations and nodes, whether a limit stopped it, the region's price before and after in
    seconds, the seconds this program's rewrite of it took, the roots whose cheaper form the program took
    (`spliced`), and whether an earlier window of its structure derived its forms (`reused`)."""

    equations: int
    admitted: tuple[str, ...]
    fired: Mapping[str, int]
    limits: tuple[int, int]
    iterations: int
    nodes: int
    limited: bool
    before: float | None
    after: float | None
    seconds: float
    spliced: int = 0
    reused: bool = False


def split_native_rulesets(
    admitted: Sequence[rules.Rules],
) -> tuple[list[str], list[tuple[str, _rime.RimeCompiledRuleset]]]:
    """Splits built-in Rust ruleset names from runtime-compiled `Rules.declared(...)` rulesets."""
    builtin: list[str] = []
    extra: list[tuple[str, _rime.RimeCompiledRuleset]] = []
    for group in admitted:
        if group.compiled is not None:
            extra.append((group.name, group.compiled))
        else:
            builtin.append(group.name)
    return builtin, extra


def report_from_rust(raw: SaturationReportDict, began: float, *, after: float | None = None) -> AlgebraReport:
    """The native saturation's observations with the measured elapsed time and extracted price."""
    return AlgebraReport(
        equations=raw["equations"],
        admitted=tuple(raw["admitted"]),
        fired=raw["fired"],
        limits=(raw["node_limit"], raw["iter_limit"]),
        iterations=raw["iterations"],
        nodes=raw["nodes"],
        limited=raw["limited"],
        before=None,
        after=after,
        seconds=time.perf_counter() - began,
    )


def extract_bundle_forms(node: ArenaValue) -> list[terms.Term]:
    """Unpacks a decoded `TermBundle` node into its ordered list of root `Term`s."""
    if not isinstance(node, terms.Term) or (args := terms.args_of(node, terms.Term.bundle)) is None:
        raise ValueError(f"extraction chose no bundle of the program's roots: {node}")
    elems = args[0]
    if not isinstance(elems, tuple):
        raise ValueError(f"malformed TermBundle children: {elems!r}")
    return list(elems)
