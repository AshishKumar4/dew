"""How tools/armada/ci.py's plan cuts a test file heavier than its target into groups (`weighed`): from
the cut armada measured its rows at (`measured_cut`), whose seconds past the file's recorded tests are
what each group of that cut paid besides them (`split`), else from an estimate of its seconds alone,
spread over its tests. The standard library alone, loaded by ci.py by its path: the runs of consecutive
tests a task cuts a file by are session.py's (`session.groups`), which ci.py hands each function that cuts
(`session`)."""

import math
import re
import statistics
from collections.abc import Collection, Mapping, Sequence
from typing import NamedTuple

CUT = re.compile(r"(\d+)/(\d+)")
"""A row's group that is one of a file's cut: `G/N`; a collection's, a site's judge's or a GPU lane's process
variant's is none (`measured_cut`)."""


def keep_limit(session, target: float) -> float:
    """Heaviest group weight a retained cut may hold: within `KEPT` of `target`, never past the wall
    budget (`WALL_CAP * WALL_FILL`)."""
    return min(session.KEPT * target, session.WALL_CAP * session.WALL_FILL)


def cut_setup(tests: list[float], seconds: float, cut: int, *,
              measured_tests: float | None = None) -> float:
    """Per-group setup seconds beyond recorded test work (`measured_tests`, else `sum(tests)`) for a file
    that took `seconds` across `cut` groups."""
    basis = sum(tests) if measured_tests is None else measured_tests
    return max(seconds - basis, 0.0) / cut


class ShardSample(NamedTuple):
    """One observed shard measurement paired with its optional recorded work basis, original member node
    IDs, deadline flag, and whether completion provenance is unknown (pre-v4 or rolled-back store)."""

    seconds: float
    basis: float | None = None
    members: frozenset[str] | None = None
    deadline: bool = False
    unproven: bool = False

    def is_proven_complete(self) -> bool:
        """Whether this shard positively proved completed execution (neither deadline nor unproven)."""
        return not self.deadline and not self.unproven

    def is_trusted_complete(self, cap: float) -> bool:
        """One completion-aware classification across setup, pace, and additive work: positively completed
        and within `cap`."""
        return self.is_proven_complete() and self.seconds <= cap

    def risk_seconds(self, limit: float) -> float | None:
        """One risk classification shared by group entry (`file_groups`), shard binding
        (`_observed_prior`), unrecorded splits (`_split_unrecorded`), and whole-file overlays
        (`weighed_groups`): returns `seconds` when tagged deadline or exceeding `limit`, else None."""
        return self.seconds if (self.deadline or self.seconds > limit) else None


def _resolve_risk_samples(
    samples: Sequence[ShardSample],
    limit: float,
    unit_nodes: list[frozenset[str]] | None,
) -> tuple[float | None, list[tuple[frozenset[str], float]]]:
    """Resolve every sample carrying `risk_seconds(limit)` via surviving `unit_nodes`: samples whose
    verified `members` are all timed localize to `(members, seconds)`; all others become file-scope
    `orphaned` risk."""
    orphaned: list[float] = []
    member_deadlines: list[tuple[frozenset[str], float]] = []
    timed_nodes = frozenset().union(*unit_nodes) if unit_nodes else frozenset()
    for sample in samples:
        if sample.risk_seconds(limit) is None:
            continue
        if sample.members and unit_nodes and sample.members <= timed_nodes:
            member_deadlines.append((sample.members, sample.seconds))
        else:
            orphaned.append(sample.seconds)
    return max(orphaned, default=None), member_deadlines


def _observed_prior(
    tests: list[float],
    raw_prior: list[range],
    setup: float,
    keep_limit: float,
    samples: Mapping[int, ShardSample] | None,
    unit_nodes: list[frozenset[str]] | None = None,
    extra_deadlines: Sequence[ShardSample] = (),
) -> tuple[list[range], list[float], list[float], list[tuple[range, float]],
           float | None, list[tuple[frozenset[str], float]]]:
    """Map prior `samples` and alternate-cut `extra_deadlines` onto current `raw_prior` ranges without
    guessing shifted deadline ownership or dropping untimed newly collected tests (rows 19072, 19081,
    19097): verified timed members localize via `_resolve_risk_samples`, unresolvable ones become
    file-scope `orphaned_deadline`, and only `is_trusted_complete(keep_limit)` shards bind positionally."""
    runs: list[range] = []
    est_weights: list[float] = []
    obs_weights: list[float] = []
    observed: list[tuple[range, float]] = []
    risk_pool = [*(samples.values() if samples else ()), *extra_deadlines]
    orphaned, member_deadlines = _resolve_risk_samples(risk_pool, keep_limit, unit_nodes)
    for index, run in enumerate(raw_prior, start=1):
        if not run:
            continue
        est = sum(tests[run.start:run.stop]) + setup
        runs.append(run)
        est_weights.append(est)
        sample = samples.get(index) if samples else None
        if sample is not None and sample.is_trusted_complete(keep_limit):
            observed.append((run, sample.seconds))
            obs_weights.append(max(est, sample.seconds))
        else:
            obs_weights.append(est)
    return runs, est_weights, obs_weights, observed, orphaned, member_deadlines


def _coarse_floor(run: range, observed: list[tuple[range, float]]) -> float:
    """Lower bound on a coarsened group `run` from any overlapping or contained observed prior shards."""
    contained = sum(obs for prior, obs in observed if run.start <= prior.start and prior.stop <= run.stop)
    overlapping = max(
        (obs for prior, obs in observed if run.start < prior.stop and prior.start < run.stop),
        default=0.0,
    )
    return max(contained, overlapping)


class CutGroup(NamedTuple):
    """One planned shard's additive work weight and optional non-additive unresolved over-cap observation
    carried when a finer recut splits an over-budget shard whose culprit node is unknown."""

    weight: float
    unresolved_deadline: float | None = None


class CutHistory(NamedTuple):
    """Indexed shard history of one file's row timings parsed once from `G/N` group names, carrying one
    typed `ShardSample` for the whole-file row, every split shard, and active newer deadlines."""

    whole: ShardSample | None
    complete: dict[int, dict[int, ShardSample]]
    partial: dict[int, dict[int, ShardSample]]
    active_deadlines: tuple[ShardSample, ...] = ()

    def best_complete(self) -> dict[int, ShardSample] | None:
        """The finest complete multi-shard cut present in `complete`, or None (row 19100)."""
        return self.complete[max(self.complete)] if self.complete else None

    def extra_deadlines_for(self, exclude_cut: int | None) -> tuple[ShardSample, ...]:
        """Tagged deadline `ShardSample`s (preserving verified `members`) from alternate multi-shard cuts
        (`count != exclude_cut`) plus active newer deadlines retained beside completed p90s."""
        alternate = tuple(
            sample
            for table in (self.complete, self.partial)
            for count, held in table.items()
            if count != exclude_cut
            for sample in held.values()
            if sample.deadline
        )
        return (*alternate, *self.active_deadlines)


class DeadlineObservation(NamedTuple):
    """Heavier observed multi-shard cut (`cut`, exact `samples`, and `heaviest` observed seconds)
    that an older baseline cut or whole-file timing must not mask."""

    cut: int
    samples: dict[int, ShardSample]
    heaviest: float


def multi_shard(group: str) -> tuple[int, int] | None:
    """Return `(index, total)` when `group` is a multi-shard cut (`G/N`, `N >= 2`), else None."""
    if (found := CUT.fullmatch(group)) and (total := int(found[2])) > 1:
        return int(found[1]), total
    return None


def history_from_samples(
    samples: Mapping[str, ShardSample],
    active_deadlines: Sequence[ShardSample] = (),
) -> CutHistory:
    """Index pre-decoded per-group `ShardSample` records into one `CutHistory` (ignoring collection,
    site-judge, and process-variant groups)."""
    whole = samples.get("")
    counts: dict[int, dict[int, ShardSample]] = {}
    for group, sample in samples.items():
        if parsed := multi_shard(group):
            idx, total = parsed
            counts.setdefault(total, {})[idx] = sample
    complete = {count: held for count, held in counts.items() if len(held) == count}
    partial = {count: held for count, held in counts.items() if len(held) < count}
    return CutHistory(whole, complete, partial, tuple(active_deadlines))


def history(
    groups: Mapping[str, float],
    members: Mapping[str, Collection[str]] | None = None,
    deadlines: Collection[str] = (),
    unproven: Collection[str] = (),
    active_deadlines: Sequence[ShardSample] = (),
) -> CutHistory:
    """Parse `groups`, optional per-group `members`, `deadlines`, `unproven`, and `active_deadlines`
    once into `CutHistory` (ignoring collection, site-judge, and variant rows)."""
    deadline_set = set(deadlines)
    unproven_set = set(unproven)
    decoded: dict[str, ShardSample] = {}
    for group, seconds in groups.items():
        raw_members = members.get(group) if members and multi_shard(group) else None
        kept_members = frozenset(str(m) for m in raw_members) if raw_members else None
        decoded[group] = ShardSample(
            seconds, None, kept_members, group in deadline_set, group in unproven_set,
        )
    return history_from_samples(decoded, active_deadlines)


def _split_unrecorded(seconds: float, target: float, cut: int, keep_limit: float,
                      samples: Mapping[int, ShardSample] | None, *,
                      trusted_total: float | None = None) -> list[CutGroup]:
    """Cut weights when no standing per-node durations exist (row 19108): unproven/deadline shards never
    supply sibling fill, independently verified `trusted_total` floors missing work, and untrusted
    over-cap/deadline risk attaches at file scope rather than pinning to an old numeric shard index."""
    if cut > 1 and samples:
        known = {idx: sample for idx, sample in samples.items() if 1 <= idx <= cut}
        if known:
            trusted = [s.seconds for s in known.values() if s.is_trusted_complete(keep_limit)]
            missing = cut - len(trusted)
            if trusted_total is not None and missing > 0 and trusted_total > sum(trusted):
                fill = (trusted_total - sum(trusted)) / missing
            elif trusted:
                fill = statistics.median(trusted)
            else:
                fill = target
            file_risk = max(
                (
                    s.seconds for s in known.values()
                    if not s.is_proven_complete() and s.risk_seconds(keep_limit) is not None
                ),
                default=None,
            )
            groups = [
                CutGroup(sample.seconds)
                if (sample := known.get(idx)) is not None and sample.is_proven_complete()
                else CutGroup(fill)
                for idx in range(1, cut + 1)
            ]
            return _with_orphan(groups, file_risk)
    count = max(math.ceil(seconds / target), 1)
    return [CutGroup(seconds / count)] * count


def baseline_setup(session, tests: list[float], seconds: float, cut: int, *,
                   limit: float | None = None, measured_tests: float | None = None,
                   samples: Mapping[int, ShardSample] | None = None,
                   raw_prior: list[range] | None = None,
                   fallback_setup: float | None = None,
                   allow_all_over: bool = False) -> float:
    """Reusable per-group setup derived strictly from matched `is_trusted_complete(cap)` shard observations
    whenever any shard is unproven, deadline-cut, or over-budget (rows 19073, 19083, 19099): never
    extrapolate reusable setup from deadline or unknown-completion wall time."""
    cap = session.WALL_CAP * session.WALL_FILL if limit is None else limit
    if cut > 1 and samples and any(not sample.is_trusted_complete(cap) for sample in samples.values()):
        prior = session.groups(tests, cut) if raw_prior is None else raw_prior
        normal = [
            (
                sample.seconds,
                sample.basis if sample.basis is not None else sum(tests[run.start:run.stop]),
            )
            for idx, run in enumerate(prior, start=1)
            if run and (sample := samples.get(idx)) is not None and sample.is_trusted_complete(cap)
        ]
        if normal:
            return max(sum(obs - work for obs, work in normal), 0.0) / len(normal)
        if (
            fallback_setup is not None
            or not allow_all_over
            or not all(sample.is_proven_complete() for sample in samples.values())
        ):
            return 0.0 if fallback_setup is None else fallback_setup
    return cut_setup(tests, seconds, cut, measured_tests=measured_tests)


def _apply_member_deadlines(
    runs: list[range],
    groups: list[CutGroup],
    unit_nodes: list[frozenset[str]] | None,
    member_deadlines: list[tuple[frozenset[str], float]],
) -> list[CutGroup]:
    """Attach exact surviving-member deadlines onto `runs`: full containment floors the single owning
    group's weight; split membership attaches non-additive `unresolved_deadline` to overlapping groups."""
    if not member_deadlines or not unit_nodes:
        return groups
    run_sets = [frozenset().union(*unit_nodes[run.start:run.stop]) for run in runs]
    weights = [g.weight for g in groups]
    unresolved = [g.unresolved_deadline for g in groups]
    for members, obs in member_deadlines:
        hit = [idx for idx, nodes in enumerate(run_sets) if nodes & members]
        if len(hit) == 1:
            weights[hit[0]] = max(weights[hit[0]], obs)
        elif len(hit) > 1:
            for idx in hit:
                unresolved[idx] = max(unresolved[idx] or 0.0, obs)
    return [CutGroup(w, u) for w, u in zip(weights, unresolved, strict=True)]


def _with_orphan(groups: list[CutGroup], orphaned_deadline: float | None) -> list[CutGroup]:
    """Attach a file-scope `orphaned_deadline` when a deletion shifted or emptied an over-budget shard."""
    if orphaned_deadline is None:
        return groups
    return [
        CutGroup(g.weight, max(g.unresolved_deadline or 0.0, orphaned_deadline))
        for g in groups
    ]


def _finer_groups(tests: list[float], runs: list[range], setup: float, keep_limit: float,
                  observed: list[tuple[range, float]],
                  orphaned_deadline: float | None = None,
                  unit_nodes: list[frozenset[str]] | None = None,
                  member_deadlines: Sequence[tuple[frozenset[str], float]] = ()) -> list[CutGroup]:
    """Build finer-recut groups preserving contained floors on additive weights and attaching non-additive
    `unresolved_deadline` provenance whenever an over-cap observed shard is split or orphaned."""
    kept_runs = [run for run in runs if run]
    groups: list[CutGroup] = []
    for run in kept_runs:
        est = sum(tests[run.start:run.stop]) + setup
        contained = sum(obs for prior, obs in observed if run.start <= prior.start and prior.stop <= run.stop)
        unresolved = max(
            (
                obs for prior, obs in observed
                if obs > keep_limit
                and run.start < prior.stop and prior.start < run.stop
                and not (run.start <= prior.start and prior.stop <= run.stop)
            ),
            default=None,
        )
        groups.append(CutGroup(max(est, contained), unresolved))
    groups = _apply_member_deadlines(kept_runs, groups, unit_nodes, list(member_deadlines))
    return _with_orphan(groups, orphaned_deadline)


def split_plan(session, tests: list[float], seconds: float, target: float, cut: int = 1, *,
               measured_tests: float | None = None,
               samples: Mapping[int, ShardSample] | None = None,
               unit_nodes: list[frozenset[str]] | None = None,
               fallback_setup: float | None = None,
               trusted_total: float | None = None,
               extra_deadlines: Sequence[ShardSample] = ()) -> list[CutGroup]:
    """The planned groups (`CutGroup`: additive weight plus optional non-additive `unresolved_deadline`
    provenance) for a file that took `seconds` as `cut` groups."""
    limit = keep_limit(session, target)
    test_total = sum(tests)
    if test_total <= 0:
        groups = _split_unrecorded(seconds, target, cut, limit, samples, trusted_total=trusted_total)
        extra_orphan = max((s.seconds for s in extra_deadlines), default=None)
        return _with_orphan(groups, extra_orphan)
    basis = test_total if measured_tests is None else measured_tests
    raw_prior = session.groups(tests, cut) if cut > 1 else []
    setup = baseline_setup(
        session, tests, seconds, cut, limit=limit,
        measured_tests=measured_tests, samples=samples,
        raw_prior=raw_prior, fallback_setup=fallback_setup,
        allow_all_over=(fallback_setup is None and samples is not None and len(samples) == cut),
    )
    all_proven = (
        not samples
        or (len(samples) == cut and all(sample.is_proven_complete() for sample in samples.values()))
    )
    if all_proven:
        total = (
            max(seconds, test_total + cut * setup)
            if measured_tests is not None and basis < test_total
            else seconds
        )
    else:
        total = test_total + cut * setup
    prior_runs, est_prior, obs_prior, observed, orphaned, member_deadlines = _observed_prior(
        tests, raw_prior, setup, limit, samples if cut > 1 else None,
        unit_nodes=unit_nodes, extra_deadlines=extra_deadlines,
    )
    needed = math.ceil(session.KEPT * total / target)
    if cut > 2 * needed:
        coarse_runs = [run for run in session.groups(tests, needed) if run]
        coarse_weights = [
            max(total * sum(tests[run.start:run.stop]) / test_total, _coarse_floor(run, observed))
            for run in coarse_runs
        ]
        if (coarse_weights and orphaned is None and not member_deadlines
                and (not observed or max(coarse_weights) <= limit)):
            return [CutGroup(weight) for weight in coarse_weights]
    if prior_runs and (max(obs_prior) <= limit or max(est_prior) <= limit):
        groups = _apply_member_deadlines(
            prior_runs, [CutGroup(weight) for weight in obs_prior], unit_nodes, member_deadlines,
        )
        return _with_orphan(groups, orphaned)
    room = min(max(target - setup, target / 2), max(session.WALL_CAP - setup, 0.0))
    count = len(session.starts(session.milliseconds(tests), round(room * 1000)))
    if prior_runs and count <= len(prior_runs):
        groups = _apply_member_deadlines(
            prior_runs, [CutGroup(weight) for weight in obs_prior], unit_nodes, member_deadlines,
        )
        return _with_orphan(groups, orphaned)
    return _finer_groups(
        tests, session.groups(tests, count), setup, limit, observed, orphaned,
        unit_nodes=unit_nodes, member_deadlines=member_deadlines,
    )


def split(session, tests: list[float], seconds: float, target: float, cut: int = 1, *,
          measured_tests: float | None = None,
          samples: Mapping[int, ShardSample] | None = None) -> list[float]:
    """The additive group weights of `split_plan`."""
    return [group.weight for group in split_plan(
        session, tests, seconds, target, cut,
        measured_tests=measured_tests, samples=samples,
    )]


def measured_rows(groups: Mapping[str, float] | CutHistory) -> list[float] | None:
    """The seconds of the rows a file's measure is taken from (`measured_cut`), by their `groups` or parsed
    `CutHistory`: each group's of `CutHistory.best_complete()`, in group order, else its whole row's, else
    None."""
    hist = groups if isinstance(groups, CutHistory) else history(groups)
    if (held := hist.best_complete()) is not None:
        return [held[index].seconds for index in sorted(held)]
    return [hist.whole.seconds] if hist.whole is not None else None


def measured_cut(groups: Mapping[str, float] | CutHistory) -> tuple[float, int] | None:
    """What a file took at the cut its rows name, and that cut's count, from its rows' seconds by their
    `groups` (ci.py's `measured_cut` reads them from armada's timings): its `measured_rows` summed."""
    rows = measured_rows(groups)
    return None if rows is None else (sum(rows), len(rows))


class Imputed(NamedTuple):
    """A file's estimated seconds where no run measured every group of one cut of it (`imputed_cut`, ci.py's
    `estimated`): the cut its estimate is of (None where it is its tests' record alone), how many of that
    cut's groups no run measured (each imputed), the heaviest measured group's seconds if any, and the
    known 1-indexed shard samples for that cut."""

    seconds: float
    cut: int | None
    imputed: int
    heaviest: float | None = None
    samples: Mapping[int, ShardSample] | None = None


def _imputed_for(session, count: int, held: Mapping[int, ShardSample], tests: list[float]) -> Imputed:
    recorded = [sum(tests[run.start:run.stop]) for run in session.groups(tests, count)] if tests else []
    wall_budget = session.WALL_CAP * session.WALL_FILL
    normal = {
        index: sample.seconds for index, sample in held.items() if sample.is_trusted_complete(wall_budget)
    }
    their = sum(recorded[index - 1] for index in normal) if recorded else 0.0
    pace = sum(normal.values()) / their if their > 0 else None
    middle = statistics.median(normal.values()) if normal else 0.0
    missing = count - len(held)
    # Build baseline total strictly from non-over-budget evidence so timeout observations never inflate
    # reusable setup projected onto siblings or finer cuts (while `heaviest` & `samples` retain them).
    baseline_parts = [
        normal[index] if index in normal else (
            recorded[index - 1] * pace if pace is not None
            else (recorded[index - 1] if recorded else middle)
        )
        for index in range(1, count + 1)
    ]
    return Imputed(
        sum(baseline_parts),
        count,
        missing,
        max(sample.seconds for sample in held.values()),
        dict(held) if count > 1 else None,
    )


def imputed_cut(session, groups: Mapping[str, float] | CutHistory, tests: list[float]) -> Imputed | None:
    """A file some groups of a cut of which armada measured, but no cut whole (`measured_rows` reads none), by
    its rows' seconds by their `groups` or parsed `CutHistory`: the cut most of whose groups have rows (the
    finer of two alike), each unmeasured group weighed from non-deadline sibling pace (or recorded tests when
    only deadline rows exist). None where no multi-shard cut has a row."""
    hist = groups if isinstance(groups, CutHistory) else history(groups)
    all_cuts = {**hist.complete, **hist.partial}
    if not all_cuts:
        return None
    count = max(all_cuts, key=lambda each: (len(all_cuts[each]), each))
    return _imputed_for(session, count, all_cuts[count], tests)


def deadline_observation(
    session,
    hist: CutHistory,
    *,
    heavier_than: float,
    exclude_cut: int | None = None,
    limit: float | None = None,
) -> DeadlineObservation | None:
    """From one parsed `CutHistory`, return the heaviest qualifying alternate multi-shard cut (other than
    `exclude_cut`) using the effective target `limit`: preserves any finer (or heavier) tagged deadline
    even when its seconds sit below an older completed cut's peak, as well as heavier/over-limit cuts."""
    eff_limit = session.WALL_CAP * session.WALL_FILL if limit is None else limit
    candidates: list[tuple[float, bool, int, dict[int, ShardSample]]] = []
    for table in (hist.complete, hist.partial):
        for count, held in table.items():
            if count == exclude_cut:
                continue
            peak = max(sample.seconds for sample in held.values())
            has_deadline = any(sample.deadline for sample in held.values())
            has_risk = any(sample.risk_seconds(eff_limit) is not None for sample in held.values())
            finer = exclude_cut is None or count > exclude_cut
            if (
                (has_deadline and (finer or peak > heavier_than))
                or (peak > heavier_than and (finer or has_risk))
                or (finer and has_risk and peak >= heavier_than)
            ):
                candidates.append((peak, has_deadline, count, held))
    if not candidates:
        return None
    heaviest, _, count, held = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    return DeadlineObservation(count, dict(held), heaviest)


def weighed_groups(session, tests: list[float], seconds: float, target: float,
                   measured: tuple[float, int] | None, *, measured_tests: float | None = None,
                   samples: Mapping[int, ShardSample] | None = None,
                   unit_nodes: list[frozenset[str]] | None = None,
                   fallback_setup: float | None = None,
                   whole_sample: ShardSample | None = None,
                   extra_deadlines: Sequence[ShardSample] = ()) -> list[CutGroup]:
    """The planned groups (`CutGroup`) the plan runs a file as, from its recorded `tests`. Any untrusted
    whole-file risk (`whole_sample`) applies across emitted groups, while alternate-cut tagged deadlines
    (`extra_deadlines`) resolve through `_resolve_risk_samples` so verified members stay localized."""
    limit = keep_limit(session, target)
    whole_risk = (
        whole_sample.risk_seconds(limit)
        if whole_sample is not None and not whole_sample.is_proven_complete()
        else None
    )
    trusted_whole = (
        whole_sample.seconds
        if whole_sample is not None and whole_sample.is_proven_complete()
        else None
    )
    if measured is not None and measured[1] > 1:
        groups = split_plan(
            session, tests, measured[0], target, measured[1],
            measured_tests=measured_tests, samples=samples,
            unit_nodes=unit_nodes, fallback_setup=fallback_setup,
            trusted_total=trusted_whole, extra_deadlines=extra_deadlines,
        )
        return _with_orphan(groups, whole_risk)
    seconds = seconds if measured is None else measured[0]
    total = sum(tests)
    if whole_sample is not None and not whole_sample.is_proven_complete():
        extra_orphan, extra_members = _resolve_risk_samples(extra_deadlines, limit, unit_nodes)
        overlay = max((val for val in (whole_risk, extra_orphan) if val is not None), default=None)
        if total <= 0:
            return [CutGroup(target if overlay is not None else seconds, overlay)]
        if len(tests) <= 1:
            return [CutGroup(total if overlay is not None else max(total, seconds), overlay)]
        count = max(len(session.starts(session.milliseconds(tests), round(target * 1000))), 2)
        runs = [run for run in session.groups(tests, count) if run]
        groups = [CutGroup(sum(tests[run.start:run.stop])) for run in runs]
        groups = _apply_member_deadlines(runs, groups, unit_nodes, extra_members)
        return _with_orphan(groups, overlay)
    groups = split_plan(
        session, [each * seconds / total for each in tests] if total > 0 else tests, seconds, target,
        unit_nodes=unit_nodes, extra_deadlines=extra_deadlines,
    )
    return _with_orphan(groups, whole_risk)


def weighed(session, tests: list[float], seconds: float, target: float,
            measured: tuple[float, int] | None, *, measured_tests: float | None = None,
            samples: Mapping[int, ShardSample] | None = None) -> list[float]:
    """The additive group weights of `weighed_groups`."""
    return [group.weight for group in weighed_groups(
        session, tests, seconds, target, measured,
        measured_tests=measured_tests, samples=samples,
    )]


def complete_rows(held_: list[dict], *, require_tests: bool = False) -> list[dict] | None:
    """One canonical complete-cut classifier (shared by `complete`, warm `verdicts.folded`, and cold
    `fold.entries`, row 19078): returns `held_` in group order iff every row is green (and carries
    `tests` when `require_tests=True`) and covers either the whole file (`""`) or exact `1/N..N/N`."""
    if not held_ or any(row["exitCode"] != 0 or (require_tests and "tests" not in row) for row in held_):
        return None
    groups = {row["name"].partition("#")[2]: row for row in held_}
    if set(groups) == {""}:
        return [groups[""]]
    matched = {CUT.fullmatch(group) for group in groups}
    counts = {int(each[2]) for each in matched if each}
    if None not in matched and len(counts) == 1 and len(groups) == (count := counts.pop()):
        return [groups[f"{group}/{count}"] for group in range(1, count + 1)]
    return None


def complete(rows: Mapping[str, list[dict]]) -> dict[str, list[dict]]:
    """Each test file main's CI ran whole or as every group of one cut, from its rows by file (ci.py's
    `verdict_rows`), every row green: its rows in group order (one, its whole row, where it ran whole)."""
    found: dict[str, list[dict]] = {}
    for name, held_ in rows.items():
        if (ordered := complete_rows(held_)) is not None:
            found[name] = ordered
    return found


def ran(rows: Mapping[str, list[dict]]) -> dict[str, list[float]]:
    """How main's CI ran each test file (`complete`): each group's seconds in order (one, its whole row's,
    where it ran whole); none where a row is red or a group is missing."""
    return {name: [row["seconds"] for row in held_] for name, held_ in complete(rows).items()}


def stale(session, own: dict[str, float], observed: dict[str, float], seconds: float, cut: int,
          target: float) -> bool:
    """Whether a file's record `own` no longer cuts it as it runs: its tests differ from those its rows
    `observed` (one added, removed or renamed); a file within `target` (it took `seconds`), or one with no
    tests to cut, is recorded past it, so the plan would split what runs whole; or, for a file past it (as
    `cut` groups), the groups the plan cuts from the record (`split`) run a group past `session.KEPT` of
    the target as its tests ran, setup included, and those it would cut from what they took run their
    heaviest shorter. A cut that fits is kept whatever its tests' times drift, as the plan keeps it, and so
    is one whose heaviest group no cut shortens (a test heavier than the budget, which runs alone either
    way): a fold rewrites a file only where its plan changes for the better, or where its tests together
    took more than `session.KEPT` times what its record sums or less than that sum over it, either past a
    quarter of `target`: the record is what the plan weighs each task by and the slow list reads, and one
    kept only because its cut still fits read a test of 15 s as 200 s (2026-11-16: test_moe_exchange.py's
    record summed 601 s against 213 s observed), while a light file's noise rewrites nothing."""
    if own.keys() != observed.keys():
        return True
    listed, ran_whole = sum(own.values()), sum(observed.values())
    if max(listed, ran_whole) > session.KEPT * min(listed, ran_whole) and max(listed, ran_whole) > target / 4:
        return True
    if seconds <= target or not own:
        return sum(own.values()) > target
    nodes = sorted(own)
    recorded = session.unit_seconds(nodes, [own[node] for node in nodes])
    ran = session.unit_seconds(nodes, [observed[node] for node in nodes])
    setup = cut_setup(ran, seconds, cut)

    def heaviest(weights: list[float]) -> float:
        count = len(split(session, weights, seconds, target, cut))
        return max(sum(ran[run.start:run.stop]) + setup for run in session.groups(weights, count) if run)

    return heaviest(recorded) > keep_limit(session, target) and heaviest(ran) < heaviest(recorded)
