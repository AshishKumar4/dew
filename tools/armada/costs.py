"""What a check-1 or `shards` site's map task costs (tools/armada/ci.py's `rate`, `site_costs`): its setup,
paid once a task, and each unit it draws after, as its map tasks' own records say (map_judge's
`record_units`, `before` and `draws`), else as armada's measures of its tasks' seconds tell them apart; and
a site's mark (`Mark`) and the map tasks its units are cut into by that cost (`cut_draws`). The standard
library alone, loaded by ci.py by its path."""

import collections
import dataclasses
import json
import re
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NotRequired, TypedDict

SITE_COSTS = ("setup", "weighed_setup", "unit", "weighed_unit", "lookups", "weighed_lookups", "cold_unit",
              "weighed_cold_unit")
"""What a site's judge times of its map tasks' records (ci.py's `site_costs`), each under the site's task
name and its word (`costed`): the seconds a task pays once whatever it draws (map_judge's `before`:
environment, imports, collection and compiles; and what its draws pay once, `timed`), and a unit's seconds
of their draws, of its unweighted check's and of its weighed check's apart, each the median of its tasks: a
weighed check compiles programs of its own, which its tasks alone pay (train dafff87f1:
test_chunk_adaptation's weighed task paid some 400 s its unweighted ones did not, planned by their 26 s setup
and run at 421 to 929 s); and the algebra's stored derivations a unit looked up, the most of its tasks', and
a unit's seconds where its draws derived them afresh, the slowest of those tasks' (`Cost.lookups`,
`Cost.cold`).
armada keeps them among the run's file timings, which the next plan reads (ci.py's `rate`)."""


JUDGED = "judged"
"""The word a site's judge reports its own seconds under (`costed`), beside its row's: its pooling and its
verdict, which a run of the site inline pays too (`inline_seconds`), apart from that run's own seconds, which
its row's name also times."""

INLINE = "inline"
"""The word a site's run inline reports its seconds under (`costed`, running.py's `judging`): what the whole
of its draws and its judgement took in one task, on the slowest class serving the sites (`on_slowest`), which
can only show a site too long to run so (`inline_seconds` qualifies one); a run that decided at its first look
drew neither its later seeds nor its weighed check."""


def costed(task: str, word: str) -> str:
    """The timing a site's judge reports its map tasks' `word` of `SITE_COSTS` (or `JUDGED`, `INLINE`) under,
    its site's task `task`."""
    return f"{task}.{word}"


SITE_TARGETS = 2
"""How many of the plan's targets (a row's seconds, .armada.json's) a site's map task may take by its measured
cost, the seconds of the CPU class most of its tasks ran on, and one drawing past its mark's declared count on
the slowest class serving them (ci.py's `cut_draws`, `slowest`). Every map task pays its site's setup again,
so cut down to one target, sites declared at 8 to 64 draws a task ran as 640 tasks of one or two draws: of the
suite's 167 check-1 task-hours 56 were their setups (2026-11-12, the run at ac69e5e9ede; by the 115 sites'
recorded costs, 11,436 map tasks and 483 h cut to one target, 4,647 and 327 h to four). A site's chain is its
longest map task and then its judge, which a train waits for: at four targets, 480 s of draws and a judge of
up to 320 s set the wall of every train past the 15-minute cap, whose bound for a row is 530 to 730 s
(2026-11-14: test_narrow's 955 s chain, test_parallelism_matrix's 915 s). Two targets of 240 s
held a chain within it; the setups they add fall in a pool that is not the limit (300 to 460 containers of
688). At the target of 480 s a map task is held by the wall cap's budget first (`ceiling`, 675 s)."""

COLD_SETUP_SHARE = 1 / 3
"""Minimum share of a map task's budget (`most`) reserved for unmeasured cold setup when expanding a
`cold_untold` site past its mark's declared count (225 s of a 675 s ceiling)."""

COLD_UNIT_FACTOR = 3.0
"""Conservative multiplier on warm per-unit draw seconds when expanding a `cold_untold` site past its mark's
declared count before any run observes its cold rate."""


def evenly(first: int, stop: int, each: int) -> list[tuple[int, int]]:
    """Units `first` to `stop` in tasks of `each`, the last of the rest."""
    return [(start, min(start + each, stop)) for start in range(first, stop, each)]


@dataclasses.dataclass(frozen=True)
class Cost:
    """What a site's map task takes: its setup, once a task (its environment, imports and compiles before its
    first draw), and each unit it draws after (2026-11-09: a task of one draw and one of two both took 516 s,
    so task seconds over units charged each draw the setup a task pays once)."""

    setup: float
    unit: float
    spans: tuple[tuple[int, int, float], ...] = ()
    """Each measured span's own seconds a unit (`timed`'s `span_word`), its start and stop: a site's units
    need not cost alike (row 8611: a rung walk's first three places took 192 s, the rest 54 to 83 s)."""
    told: bool = True
    """Whether a task of two units or more measured its unit's seconds (`recorded`, `fitted`): a task of one
    has no later draw, so what its first draw paid once (traces, lowerings, kernels' certification) reads
    as its unit's, and a cut by it is its mark's declared cut, neither finer nor coarser (`cut`)."""
    lookups: float = 0.0
    """The algebra's stored derivations a unit of its draws looked up, the most of its tasks' (map_judge's
    `stored_hits` and `stored_misses`): none for a site whose draws derive nothing the store holds. A change
    to the algebra's code keys every entry afresh (dew.algebra.stored's `key`), as does a node whose store
    holds none yet, so such a site's draws may run cold whatever its last run drew (`cold_untold`)."""
    cold: float | None = None
    """A unit's seconds where its draws derived the stored derivations afresh, most of their lookups missing
    the store (`timed`), the slowest of those tasks', kept from the run that told it (`kept_cold`); None where
    no run told it: every unit is priced at it at least (`unit_at`)."""
    store_observed: bool = True
    """Whether `lookups` and `cold` came from map tasks' own `SITE_COSTS` records (`recorded`) rather than a
    fallback fit over row durations alone (`fitted`): a row-only fit never observed whether draws read the
    algebra's store or ran cold, so expanding past `declared` uses the conservative cold bound (`cut`)."""

    @property
    def cold_untold(self) -> bool:
        """Whether its draws read the algebra's store (or never observed store telemetry) and no run told what
        they cost cold (`lookups`, `cold`, `store_observed`): expanding past `declared` prices setup at least
        at `COLD_SETUP_SHARE` of the budget and draws at `COLD_UNIT_FACTOR` times their warm rate (`cut`),
        and `inline_seconds` waits until a map+judge run records the site's actual store telemetry."""
        return not self.store_observed or (bool(self.lookups) and self.cold is None)

    def unit_at(self, index: int) -> float:
        """Unit `index`'s seconds: the slower of its measured span's and the site's unit (`unit`), so a span
        the last run measured warm prices no unit below what the site's runs, cold ones among them, paid a
        unit (`unit`, armada's slow side of its retained runs): a span's rate is one run's, its cut that
        run's (suite 175108Z: test_algebra_laws' backward units 27 to 67 cut by the last run's warm 15.3 to
        16.6 s a unit into one task of 674 s, which drew them cold at 22.9 s, 949 s, past the 15-minute
        rule); and never below what a unit cost cold (`cold`), its runs since warm ones (train 1633)."""
        own = next((rate for start, stop, rate in self.spans if start <= index < stop), self.unit)
        return max(own, self.unit, self.cold or 0.0)

    def seconds(self, start: int, stop: int) -> float:
        """A task's seconds drawing units `start` to `stop`."""
        return self.setup + sum(self.unit_at(index) for index in range(start, stop))

    def _fits(self, draws: float, count: int, declared: int, most: float, pace: float) -> bool:
        """Whether a task of `count` units drawing `draws` seconds fits `most`: within `declared` at the measured
        rate, past `declared` on the slowest serving class (`pace`), and when `cold_untold` under a conservative
        cold setup floor (`COLD_SETUP_SHARE`) and draw multiplier (`COLD_UNIT_FACTOR`)."""
        if count <= declared:
            return self.setup + draws <= most
        if not self.cold_untold:
            return self.setup + draws <= most / pace
        return max(pace * self.setup, most * COLD_SETUP_SHARE) + pace * COLD_UNIT_FACTOR * draws <= most

    def cut(self, first: int, stop: int, declared: int, most: float, least: int = 1, pace: float = 1.0
            ) -> list[tuple[int, int]]:
        """Units `first` to `stop` in tasks of at least `least` each (the last may be less), each as many as
        fit within `most` seconds by each unit's own seconds (`unit_at`), so a heavy span is a task alone and
        light ones merge; past its mark's `declared` count, as many as fit `most` on the slowest CPU class
        serving the tasks, which takes `pace` times the measured seconds (`slowest`), so a task drawn past
        its declared count lengthens no site's chain wherever it lands (train 1598: 158 sites' tasks held a
        fraction of what fit, recurrence_chunk's 4 seeds of 68, each paying its setup again; cut so, check
        1's draws took 8.2 fewer task-hours of 34.9 by its records, and on its tasks' own placements no
        site's chain grew, where filled by the common class's seconds alone chains of 843 to 1,033 s passed
        its 671 s). Where its setup alone fills `most`, the declared cut, as a finer task pays the setup
        again and a coarser one passes `most`; and where no task of two units or more measured a unit
        (`told`), the declared cut too: a cut of one unit a task measures no later draw, its first draw's
        once-paid seconds read as its unit's, and stays there (train 1598: test_attention_mosaic's hook
        site, declared 8 seeds a task, ran 128 tasks of one, 8.8 of check 1's 38 task-hours; one seed a task
        took 493 s, eight 515 s). A unit of a span measured past `most` is a task alone: its span's rate is
        its units' mean, which a heavy unit beside light ones hides, so a cut that moved one of them into a
        neighbour's task could swing back and forth past `most` run after run; alone, each is measured by
        itself next. A span whose two units fit `most` beside the setup holds no unit that heavy: past it
        only for its count, it is cut by its rate, never to units alone, which measure no later draw and
        would be cut at the declared again, swinging between the two. A `cold_untold` site cuts finer than
        `declared` where its measured rate says so, and expands past `declared` only while reserving at least
        `COLD_SETUP_SHARE` of `most` for cold setup plus `COLD_UNIT_FACTOR` times its warm draw seconds so
        small declared cuts do not multiply cold setup while cold algebra derivations stay within `most`."""
        if self.setup >= most or not self.told:
            return evenly(first, stop, declared)
        # A span past `most` whose two units do not fit beside the setup either (`min` of its count and two).
        alone = {index for start, stop_, rate in self.spans
                 if self.setup + rate * min(stop_ - start, 2) > most for index in range(start, stop_)}
        # Each unit's seconds once: a task grows a unit at a time, and each step weighs all its units again.
        rates = [self.unit_at(index) for index in range(first, stop)]
        spans, start = [], first
        while start < stop:
            end = start + 1
            while end < stop and (end - start < least or (
                    self._fits(sum(rates[start - first:end + 1 - first]), end + 1 - start, declared, most, pace)
                    and not {start, end} & alone)):
                end += 1
            spans.append((start, end))
            start = end
        return spans


def span_word(start: int, stop: int, *, weighed: bool) -> str:
    """The word a site's span's own unit seconds are timed under (`costed`, `timed`), its weighed check's
    apart from the rest's, as their medians are (`SITE_COSTS`): a mark whose weighed check moves takes no rate
    of a span the other stage measured."""
    return f"{'weighed_unit' if weighed else 'unit'}-{start}-{stop}"


def recorded(task: str, costs: Mapping[str, float], *, weighed: bool) -> Cost | None:
    """Site task `task`'s cost as its judge timed its map tasks' records (`SITE_COSTS` among `costs`, armada's
    file timings), its weighed check's units' or the rest's, with each span's own (`span_word`); None where
    it timed none."""
    # A weighed check's own setup, else (timed before its kind's own word was) the site's.
    setup = (weighed and costs.get(costed(task, "weighed_setup"))) or costs.get(costed(task, "setup"))
    unit = costs.get(costed(task, "weighed_unit" if weighed else "unit"))
    prefix = costed(task, span_word(0, 0, weighed=weighed)).removesuffix("0-0")
    spans = tuple(sorted((int(start), int(stop), rate) for key, rate in costs.items()
                         if key.startswith(prefix) for start, _, stop in [key[len(prefix):].partition("-")]))
    told = not spans or any(stop - start >= 2 for start, stop, _ in spans)
    lookups = costs.get(costed(task, "weighed_lookups" if weighed else "lookups"), 0.0)
    cold = costs.get(costed(task, "weighed_cold_unit" if weighed else "cold_unit"))
    return None if setup is None or unit is None else Cost(setup, unit, spans, told, lookups, cold)


def fitted(timed: Sequence[tuple[int, float]]) -> Cost | None:
    """A site's cost from armada's measures of its map tasks, each (units, seconds): tasks of two sizes or
    more tell its setup from its draws (a least-squares line of seconds over units, its setup and draws none
    below zero); tasks of one size alone no setup, their seconds all the draws'; None where none was
    measured."""
    if not timed:
        return None
    sizes, seconds = [count for count, _ in timed], [taken for _, taken in timed]
    if len(set(sizes)) < 2:
        return Cost(0.0, sum(seconds) / sum(sizes), told=sizes[0] >= 2, store_observed=False)
    unit, setup = statistics.linear_regression(sizes, seconds)
    if unit < 0:
        return Cost(statistics.fmean(seconds), 0.0, store_observed=False)
    # A line through the origin where the fit's setup falls below zero: no task pays less than its draws.
    return Cost(setup, unit, store_observed=False) if setup >= 0 else Cost(
        0.0, statistics.linear_regression(sizes, seconds, proportional=True).slope, store_observed=False)


class Drawn(TypedDict):
    """One label's record of a site's map task (map_judge's `record_units`): the plan's span its task draws
    (`task_start` to `task_stop`), the seconds from its process's start to its draws (`before`) and its draws'
    (`draws`); and, where its record says them, what its draws paid once: its first draw's seconds (`first`),
    the backend compiles JAX reported within that draw (`compiled`), and its weighed check's weighing
    (`weighing`); the CPU class its task ran on (`host`, tools/armada/host.py's `cpu_class`); and the
    algebra's stored derivations its draws read and derived afresh (`stored_hits`, `stored_misses`). A record
    written before these were kept holds none, and is read as its draws alone."""

    task_start: int
    task_stop: int
    before: float
    draws: float
    first: NotRequired[float]
    compiled: NotRequired[float]
    weighing: NotRequired[float]
    host: NotRequired[str]
    stored_hits: NotRequired[int]
    stored_misses: NotRequired[int]


def _once(records: Sequence[Drawn], units: int) -> float:
    """What a map task's draws paid once whatever they drew, of `records`, its labels', over `units` units:
    each label's weighing, and of its first draw what its later draws do not repeat. A task of two units or
    more measures a later draw (its draws past the first, over the units past the first), so its first
    draw's excess over one is paid once; a task of one unit has no later draw, and JAX's own account of
    the first one's backend compiles is what it paid once, the rest of it its one draw (an over-estimate of
    the draw where its traces and lowerings are long, never an under-estimate, and never a draw of no
    seconds: compiles reported at the whole draw or more tell nothing of it). Records that keep no first
    draw (`Drawn`) say nothing paid once: every second of their draws is a draw's, as before they did."""
    if not all("first" in record for record in records):
        return 0.0
    weighing = sum(record.get("weighing", 0.0) for record in records)
    drawing = sum(record["draws"] for record in records) - weighing
    first = sum(record.get("first", 0.0) for record in records)
    if units < 2:
        # Compiles reported at the whole draw or more (another thread's among them) leave no draw to tell.
        compiled = sum(record.get("compiled", 0.0) for record in records)
        return weighing + (compiled if compiled < first else 0.0)
    # Each label's first draw less one later draw of it; none where a later draw took longer than the first.
    return weighing + max(first - (drawing - first) / (units - 1), 0.0)


def timed(task: str, records: Sequence[Drawn], units: int) -> dict[str, float]:
    """`SITE_COSTS` of site task `task` from its map tasks' `records`, a label's each: of each map task (the
    plan's span it drew), what it paid once (its setup: all it paid outside its draws up to its last label's
    end, its imports, collection and every compile, a layout's between two labels' draws among them; and
    what its draws paid once, `_once`: a jit compiles at its first call, inside a site's first draw, which
    read as a draw's made each finer task pay it again, row 5492) and the rest of its labels' draws over
    its units; each the median of its tasks, those past `units` (its weighed check's) apart, its setup too;
    each span's
    own seconds a unit (`span_word`), which the plan cuts by unit (`Cost.cut`); and the seconds its tasks of
    each count of units took on each CPU class their records name (`took_word`), which the plan reads each
    class's pace by (`slowest`); the stored derivations a unit looked up, the most of its tasks', and a
    unit's seconds where its draws derived them afresh, most lookups missing, the slowest of those tasks'
    (`Cost.lookups`, `Cost.cold`). Nothing where no record is given."""
    spans: dict[tuple[int, int], list[Drawn]] = {}
    for record in records:
        spans.setdefault((record["task_start"], record["task_stop"]), []).append(record)
    if not spans:
        return {}
    setups, rates, own, took = {False: [], True: []}, {False: [], True: []}, {}, {}
    lookups, cold = {False: [], True: []}, {False: [], True: []}
    for (start, stop), held in spans.items():
        end, draws = max(record["before"] + record["draws"] for record in held), sum(
            record["draws"] for record in held)
        once = _once(held, stop - start)
        rate = (draws - once) / (stop - start)
        setups[start >= units].append(end - draws + once)
        rates[start >= units].append(rate)
        own[costed(task, span_word(start, stop, weighed=start >= units))] = rate
        # A task whose draws missed the store more often than they read it drew cold: entries keyed afresh,
        # some of them written by a task beside it on the node (a shared store) and read here.
        if all("stored_misses" in record for record in held):
            hits = sum(record.get("stored_hits", 0) for record in held)
            misses = sum(record.get("stored_misses", 0) for record in held)
            lookups[start >= units].append((hits + misses) / (stop - start))
            if misses > hits:
                cold[start >= units].append(rate)
        # A task's labels ran in its one process, on its one host.
        if (host := held[0].get("host")) is not None:
            word = costed(task, took_word(stop - start, host, weighed=start >= units))
            took.setdefault(word, []).append(end)
    found = {**own, **{word: statistics.median(ends) for word, ends in took.items()}}
    for (setup, unit, looked, fresh), weighed in ((("setup", "unit", "lookups", "cold_unit"), False),
                                                  (("weighed_setup", "weighed_unit", "weighed_lookups",
                                                    "weighed_cold_unit"), True)):
        if rates[weighed]:
            found[costed(task, setup)] = statistics.median(setups[weighed])
            found[costed(task, unit)] = statistics.median(rates[weighed])
        if any(lookups[weighed]):
            found[costed(task, looked)] = max(lookups[weighed])
        if cold[weighed]:
            found[costed(task, fresh)] = max(cold[weighed])
    return found


FILES = "/armada/files"
"""Where a task finds the small files armada gives every container of a run (armada's `{files}`), the timings
its plan read among them (`planned`)."""


def planned(files: Path, kind: str = "files") -> Mapping[str, float]:
    """The file timings (or with `kind` "rows", the row timings) the run's plan read (armada's `{timings}`,
    its estimates of the last runs) in the run's small files `files` (`FILES`); none where it holds none."""
    found = files / "timings.json"
    return json.loads(found.read_text()).get(kind, {}) if found.is_file() else {}


def seeded_judgement(task: str, row: str, files: Path) -> dict[str, float]:
    """Site task `task`'s judge's own seconds (`JUDGED`) from its row's (`row`), as the run's plan read them
    (`planned`), where the plan held no word of the judge's own: a judge from before the word timed itself
    under its row's name alone, which a run of the site inline then times too (running.py's `judging`), so
    the run that first replaces it says what it replaced, once; nothing otherwise."""
    if costed(task, JUDGED) in planned(files) or (seconds := planned(files, "rows").get(row)) is None:
        return {}
    return {costed(task, JUDGED): seconds}


def kept_told(task: str, found: Mapping[str, float], before: Mapping[str, float]) -> dict[str, float]:
    """`found`, site task `task`'s timings of its judge's records (`timed`), with the measured rate an earlier
    run told kept where these records tell none: for its unweighted check's units and its weighed check's
    apart, where every task of the kind drew one unit (a heavy site cut to units alone, `Cost.cut`), each
    span of two units or more the timings `before` hold (the plan's, armada's estimates of the last runs),
    reported again, as armada keeps only the timings a run reports. Reported so, the site's cost stays told
    and its units stay alone, where with no span of two its cost was untold and the next plan drew its
    declared count again, swinging between that cut and units alone (row 15204: four declared units of 150 s
    past a 10 s setup, a 610 s task and then four tasks of one, run after run). A site no earlier run told a
    rate of keeps its declared cut."""
    kept = dict(found)
    for weighed in (False, True):
        prefix = costed(task, span_word(0, 0, weighed=weighed)).removesuffix("0-0")

        def wide(timings: Mapping[str, float], prefix: str = prefix) -> dict[str, float]:
            return {key: rate for key, rate in timings.items() if key.startswith(prefix)
                    for start, _, stop in [key[len(prefix):].partition("-")] if int(stop) - int(start) >= 2}

        drawn = [key for key in found if key.startswith(prefix)]
        if drawn and not wide(found):
            kept.update(wide(before))
    return kept


def kept_cold(task: str, found: Mapping[str, float], before: Mapping[str, float]) -> dict[str, float]:
    """`found`, site task `task`'s timings of its judge's records (`timed`), with the cold rate an earlier run
    told kept where these records read the algebra's store and tell none (`Cost.cold`), its unweighted
    check's and its weighed check's apart, from the timings `before` (the plan's), reported again as armada
    keeps only the timings a run reports: a warm run after a cold one keeps what the next change to the
    algebra's code costs its draws (train 1633's plan held a warm rate alone, the cold run before it no
    longer). A site whose records read the store no more drops it."""
    kept = dict(found)
    for looked, fresh in (("lookups", "cold_unit"), ("weighed_lookups", "weighed_cold_unit")):
        word = costed(task, fresh)
        if costed(task, looked) in found and word not in found and word in before:
            kept[word] = before[word]
    return kept


def took_word(units: int, host: str, *, weighed: bool) -> str:
    """The word the seconds a site's map tasks of `units` units took on CPU class `host` are timed under
    (`costed`, `timed`), its weighed check's apart from the rest's, as their units cost their own."""
    return f"{'weighed_took' if weighed else 'took'}-{units}-{host}"


TOOK = re.compile(r"(?P<span>.+\.(?:weighed_)?took-\d+)-(?P<host>.+)")
"""A timing of `took_word`'s: the site's tasks of one count of units (`span`), and the class they ran on."""


def paces(timings: Mapping[str, float]) -> dict[str, float]:
    """How many times its measured seconds a site's map task takes on each CPU class that served the sites'
    map tasks, by their judges' timings (`took_word`, armada's file timings): each class's against the class
    that ran the most sites' tasks of a count, read off the timings and never named (1), whose seconds a
    site's medians are (`timed`), a site's tasks of one count of units against the same count's there, the
    median of those ratios its pace; a class no such count was timed on beside it is left out."""
    spans: dict[str, dict[str, float]] = {}
    for key, seconds in timings.items():
        if (found := TOOK.fullmatch(key)) is not None and seconds > 0:
            spans.setdefault(found["span"], {})[found["host"]] = seconds
    counts = collections.Counter(host for held in spans.values() for host in held)
    if not counts:
        return {}
    common = min(counts, key=lambda host: (-counts[host], host))
    return {common: 1.0, **{host: statistics.median(ratios) for host in counts if host != common
                            if (ratios := [held[host] / held[common] for held in spans.values()
                                           if {host, common} <= held.keys()])}}


def slowest(timings: Mapping[str, float]) -> float:
    """How many times its measured seconds a site's map task takes on the slowest CPU class that served the
    sites' map tasks (`paces`); 1 where no class ran slower or none beside it. A task drawing past its
    mark's declared count fits `SITE_TARGETS` on that class (`Cost.cut`): placed there it is no longer than a
    declared one on the common class (the slowest class's tasks have taken about twice the fastest's
    seconds)."""
    return max([1.0, *paces(timings).values()])


def on_slowest(seconds: float, host: str, timings: Mapping[str, float]) -> float:
    """`seconds` a task took on CPU class `host`, as the slowest class serving the sites' map tasks would take
    them (`slowest` over `host`'s own pace, `paces`), a class no site's tasks were timed on counted as the
    common one: what a run inline reports (running.py's `judging`), so a run on a fast class never clears a
    site a slower class runs past its cap (row 16571)."""
    by_host = paces(timings)
    return seconds * max([1.0, *by_host.values()]) / by_host.get(host, 1.0)


MAX_INPUTS = 1000
"""The most tasks' artifacts one armada job takes as its inputs (armada's MAX_INPUT_RUNS,
src/protocol.ts): armada cuts the judges of one environment and size into as many judges' jobs as keep
each within it (its `judgeChunks`), so a site's own map tasks, which one judge reads in one job, stay
within it (`refused_sites`)."""


@dataclasses.dataclass(frozen=True)
class Mark:
    """A site's mark (`invocation.SHARDS`): the units its map tasks together take, 0 to `units`, the most of
    them a map task takes until a task of two or more measures a unit's seconds (`per_task`, `Cost.told`), the
    line of its test's source that holds the mark, and the units a whole run of its test takes at least, over
    which its recorded seconds weigh one (`site_entries`): a check-1 site's declared seeds, of (1 + REDRAW)
    times as many its map tasks draw; a `shards` test's units, every one. A check-1 site's weighed check
    (`conditioning`) draws `weighed` units more, `units` to `units + weighed`, at most `weighed_per_task` a
    map task: its draws cost their own, apart from the unweighted check's."""

    units: int
    per_task: int
    line: int
    timed: int
    weighed: int = 0
    weighed_per_task: int = 0
    check1: bool = False
    """Whether it is a check-1 site's (`check1_shards`), whose draws hold a seed's errors each, rather than a
    `shards` test's units of its own work, which a run of every unit in one process might hold all at once."""
    looks: tuple[int, ...] = ()
    """A check-1 site's looks (src/dew/parity_stages.py's `looks` of its declared seeds): the counts its judge
    judges it at in turn, stopping at the first that decides, its last `units` (`waves_of`)."""


LATER_ROUNDS = 3
"""The most later waves a check-1 site's map tasks are cut into past its first (`waves_of`): each a round of
map tasks and a judgement again that a train's longest chain waits for, so a site of more looks than that
judges several of them in turn over one wave."""


def waves_of(mark: Mark, stop: int = 0) -> list[tuple[int, int]]:
    """A site's unweighted units by wave, each wave's map tasks drawn only where its judge asks for them past
    the waves before (armada's `later`, `wave_of`): a check-1 site's first to its first look, or to the look
    its judge last stopped at (`stop`, planning.py's `stopped_sites`), then each later look a wave, at most
    `LATER_ROUNDS` of them: past that, its declared seeds (`timed`) and its last look end waves, each wave
    else ending at its earliest looks, so a site never draws past its declared seeds before its judgement
    there asks it to, as check 1's two stages drew none (a 512-seed site undecided at 256 drew to 2,560 where
    its declared 512 decided it, test_loop's saturated gate); a `shards` test's units one wave. A wave ends at
    a look, so a judge's ask past its pool (`map_judge.ask_later`, to its next look) is the next wave's."""
    if not mark.looks:
        return [(0, mark.units)]
    first = next((look for look in mark.looks if look >= stop), mark.units)
    later = [look for look in mark.looks if look > first]
    if len(later) > LATER_ROUNDS:
        held = {look for look in (mark.timed, mark.units) if look in later}
        free = [look for look in later if look not in held][:LATER_ROUNDS - len(held)]
        later = sorted({*held, *free})
    ends = [first, *later]
    return list(zip([0, *ends[:-1]], ends, strict=True))


def wave_of(mark: Mark, start: int, stop: int = 0) -> int:
    """The wave (`waves_of`, `stop` its first's) of a map task drawing a site's units from `start`: 0 its
    first, which the plan draws at once; a weighed check's units the last wave's, which they join, as the
    check weighs only a site its last look leaves undecided."""
    waves = waves_of(mark, stop)
    return next((index for index, (first, end) in enumerate(waves) if first <= start < end), len(waves) - 1)


def inline_seconds(mark: Mark, rates: Mapping[bool, Cost | None], judged: float | None,
                   pace: float = 1.0) -> float | None:
    """The slow side of a check-1 site's whole run in one task, drawing and judging inline (planning.py's
    `site_entries`): its setup, once for each check it runs, and every unit of check 1's looks and of its
    weighed check, each at its measured seconds (`rates` by whether weighed, `Cost.unit_at`), on the slowest
    class serving the sites' tasks, `pace` times slower (`slowest`); and its judgement, as its judge measured
    it (`judged`). None where any of that is unknown: a rate a needed check has not told (`Cost.told`), its
    judgement unmeasured, a check whose draws read the algebra's store and no run told what they cost cold
    (`Cost.cold_untold`), or a mark that is no check-1 site's (`Mark.check1`)."""
    needed = [False, True] if mark.weighed else [False]
    if not mark.check1 or judged is None or any(
            (cost := rates[weighed]) is None or not cost.told or cost.cold_untold for weighed in needed):
        return None
    plain = rates[False]
    assert plain is not None
    seconds = plain.setup + sum(plain.unit_at(index) for index in range(mark.units))
    if mark.weighed and (weighed := rates[True]) is not None:
        seconds += weighed.setup + sum(weighed.unit_at(index)
                                       for index in range(mark.units, mark.units + mark.weighed))
    return seconds * pace + judged


def draws_of(mark: Mark, per_task: int | None = None, weighed_per_task: int | None = None
             ) -> list[tuple[int, int]]:
    """The units each map task of a site marked `mark` takes, at most its per_task each (`per_task` where
    given, as `cut_draws` cuts finer): together 0 to its units, every seed check 1's looks draw, or every unit
    of a `shards` test's work; each of a check-1 site's waves (`waves_of`, its first to its first look, the
    finest) in tasks of its own, every one past the first `later` (`site_entries`); and its weighed check's
    units past them (`Mark.weighed`), at most `weighed_per_task` a task, its last wave's."""
    each = per_task or mark.per_task
    spans = [(start, min(start + each, stop)) for first, stop in waves_of(mark)
             for start in range(first, stop, each)]
    if not mark.weighed:
        return spans
    end, weighed = mark.units + mark.weighed, weighed_per_task or mark.weighed_per_task
    return spans + [(start, min(start + weighed, end)) for start in range(mark.units, end, weighed)]


def cut_draws(mark: Mark, rates: Mapping[bool, Cost | None], target: float, pace: float = 1.0,
              ceiling: float | None = None, stop: int = 0) -> list[tuple[int, int]]:
    """The spans of a site's map tasks, each within one of its waves (`waves_of`, `stop` its first's end):
    its declared per_task each until its measured
    cost (`site_rate`, the unweighted check's and the weighed check's apart, `rates` by whether weighed) is
    told, then as many units as fit `SITE_TARGETS` of `target` past its setup by each unit's own measured
    seconds (`Cost.cut`), at least one, more or fewer than declared, those past it fitting on the slowest
    class serving the tasks, `pace` times slower (`slowest`), so no map task is the run's longest for
    its mark's cut (row 4376: a 64-seed shard ran 966 s where every other group took 256 s or less), a heavy
    span is a task alone and light ones merge (row 8611: a rung walk's first three places took 192 s and the
    rest 54 to 83 s, and a cut at their median rate was capped by hand), and none is cut down to one target,
    each task paying the site's setup again. Its tasks' spans are among what the cost measures, so a cut
    converges on the one that fills them. A cut that would pass what its judges' job takes (`MAX_INPUTS`, the
    two kinds' tasks together) keeps the finest within it, its tasks at least so many units each. No task
    fills more than `ceiling` seconds, where given (the wall cap's budget, planning.py's `wall_budget`)."""
    most = target * SITE_TARGETS if ceiling is None else min(target * SITE_TARGETS, ceiling)
    stages = [(start, end, False) for start, end in waves_of(mark, stop)]
    stages += [(mark.units, mark.units + mark.weighed, True)] if mark.weighed else []

    def spans(least: int) -> list[tuple[int, int]]:
        found = []
        for first, end, weighed in stages:
            declared = mark.weighed_per_task if weighed else mark.per_task
            cost = rates[weighed]
            found += (cost.cut(first, end, declared, most, min(least, declared), pace) if cost is not None
                      else evenly(first, end, declared))
        return found

    least = 1
    while len(found := spans(least)) > MAX_INPUTS and least < max(mark.per_task, mark.weighed_per_task):
        least += 1
    return found


def refused_sites(marked: Mapping[str, Mapping[str, Mark]]) -> str | None:
    """The refusal of the marks of `marked` (each test file's sites, `sites`) whose own map tasks pass what
    one judges' job takes (`MAX_INPUTS`), naming each one's line, or None where none does: its judge reads
    them all in one job, which armada would refuse after every map task ran, and the run would go ungraded;
    marks within it pass it together, armada cutting their judges into jobs. The plan raises it on the run
    that adds the mark, as its commit's own source refused (planning's `plan`, `session.Unplannable`)."""
    over = {(name, test): count for name, held in marked.items() for test, mark in held.items()
            if (count := len(draws_of(mark))) > MAX_INPUTS}
    if not over:
        return None
    each = "; ".join(f"{name}, line {marked[name][test].line}: {test}, {count} map tasks"
                     for (name, test), count in sorted(over.items()))
    return (f"a site marked check1_shards or shards plans more map tasks than the {MAX_INPUTS} tasks' "
            f"artifacts its judges' job takes; give a map task more units (per_task): {each}")
