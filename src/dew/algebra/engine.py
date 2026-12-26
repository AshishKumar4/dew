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
from dew._rime.algebra import ArenaValue, TypedNodeEntry, TypedSeedEntry
from dew.algebra import rules
from dew.nn.kernels import targets

if TYPE_CHECKING:
    from rime._rime import NativeExtractedRegionDict, SaturationReportDict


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


def report_from_rust(
    raw: SaturationReportDict,
    began: float,
    *,
    before: float | None = None,
    after: float | None = None,
    admitted_all: Sequence[str] | None = None,
) -> AlgebraReport:
    """Converts a Rust `SaturationReport` dict into `AlgebraReport`."""
    fired_raw = {str(k): int(v) for k, v in raw["fired"].items()}
    if admitted_all is not None:
        fired = {**dict.fromkeys(admitted_all, 0), **fired_raw}
        admitted = tuple(fired)
    else:
        fired = fired_raw
        admitted = tuple(str(name) for name in raw["admitted"])
    return AlgebraReport(
        equations=int(raw["equations"]),
        admitted=admitted,
        fired=fired,
        limits=(int(raw["node_limit"]), int(raw["iter_limit"])),
        iterations=int(raw["iterations"]),
        nodes=int(raw["nodes"]),
        limited=bool(raw["limited"]),
        before=before,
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


def saturate_and_extract_native(
    nodes: Sequence[TypedNodeEntry],
    seeds: Sequence[TypedSeedEntry],
    roots: Sequence[tuple[str, int]],
    region: terms.Region,
    admitted: Sequence[rules.Rules],
    target: targets.GpuTarget,
    schedule: str,
    leaves_payload: Mapping[int, Mapping[str, object]],
    params_payload: Sequence[Mapping[str, object]],
    *,
    saturation: Saturation,
    root_name: str = "main",
    compute_before: bool = False,
    also_extract_stable: bool = False,
    exact: bool = False,
    exact_if_fired: str | None = None,
    checked: bool = False,
    exact_step_budget: int = 50_000,
    per_root_variants: int = 0,
    literals: Sequence[tuple[Sequence[int], str]] | None = None,
    expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
    oracle_options: Sequence[tuple[str, bool | int | float | str]] | None = None,
    verdict_writable_dir: str | None = None,
    verdict_fallback_dirs: Sequence[str] = (),
) -> NativeExtractedRegionDict:
    """Runs native Rust saturation and extraction for one typed region."""
    builtin, extra = split_native_rulesets(admitted)
    return _rime.native_algebra_saturate_and_extract(
        list(nodes),
        list(seeds),
        list(roots),
        region.equations,
        region.depth,
        builtin,
        target,
        schedule,
        leaves_payload,
        params_payload,
        growth=saturation.growth,
        iter_depth=saturation.depth,
        exact=exact,
        exact_if_fired=exact_if_fired,
        checked=checked,
        exact_step_budget=exact_step_budget,
        extra_rulesets=extra,
        root_name=root_name,
        compute_before=compute_before,
        also_extract_stable=also_extract_stable,
        per_root_variants=per_root_variants,
        literals=literals,
        expected_roots=expected_roots,
        oracle_options=oracle_options,
        verdict_writable_dir=verdict_writable_dir,
        verdict_fallback_dirs=list(verdict_fallback_dirs),
    )


