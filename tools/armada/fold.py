"""How tools/armada/ci.py folds main's CI verdict into the durations record, a file at a time (`entries`):
what its rows took of its tests (`told`), what a red or cut-off one raises (`raised`), and its tests' peaks
(`peaks`). The standard library alone, loaded by ci.py by its path: ci.py hands each function the session
module it reads entries by (`session`) and what it read of the verdict and the checkout."""

from collections.abc import Callable, Mapping

Times = tuple[float, float | None]
"""A test's warm seconds and its cold ones, None where no cold run has timed it (`session.warm_cold`)."""


def raised(session, own: Mapping[str, Times], held: list[dict], marked: dict) -> dict[str, Times]:
    """What a file's red, cut-off or incomplete rows `held` time of its tests past its record `own`: each test
    a row timed past its record raises it, its cold seconds where it ran cold, and a test a row its task's
    deadline cut off finished (all but its last, which the deadline stopped, timed only as far as it ran) is
    taken where the record lacks it; the run counts as no green one, so nothing it timed lowers an entry or
    drops one. A test that grew past its record and makes its group outrun its deadline is timed so, or its
    group is cut by the old time every run and dies at it again (base/kernels' test_attention_mosaic_compile
    groups, recorded at about 100 s, ran 12 to 25 min). A site's entries stay as they are (ci.py's
    `site_entries`). A time a bad red run inflated (a hang) comes down once its file runs green, where it
    cuts it badly (`entries`)."""
    taken: dict[str, Times] = {}
    for row_ in held:
        if row_["exitCode"] == 0 and not evidence(row_):
            continue
        timed = list(row_.get("tests", {}).items())
        stopped = row_.get("kind") == "deadline"
        finished = {node for node, _ in (timed[:-1] if stopped else timed)}
        for node, seconds in timed:
            if session.site_name(node, marked) in marked:
                continue
            if node not in own:
                if stopped and node in finished:
                    taken[node] = (seconds, None)
                continue
            warm, cold = own[node]
            if node in row_.get("cold", ()):
                if seconds > (cold or 0.0):
                    taken[node] = (warm, seconds)
            elif seconds > warm:
                taken[node] = (seconds, cold)
    return taken


def evidence(row_: dict) -> bool:
    """Whether `row_` is planning evidence: a run this verdict made (no `cached` row, whose times an earlier
    fold took) of its tests packed as the plan packs them (no row armada ran alone after it failed beside
    other tasks, `aloneAfter`, on a container of its own), on a machine whose pace is known (none `unpaced`,
    verdicts.py's `evened`)."""
    return not row_.get("cached") and row_.get("aloneAfter") is None and not row_.get("unpaced")


def told(own: Mapping[str, Times], held: list[dict]) -> dict[str, Times]:
    """Each test of a whole green file's rows `held` by what they say it takes: a test that ran warm, its warm
    seconds, and one that ran cold, its cold ones (its warm ones too, where no warm run has timed it), each
    beside what the record `own` holds of the other; and as the record holds it, a test of a row that is no
    `evidence`."""
    found: dict[str, Times] = {}
    for row_ in held:
        for node, seconds in row_["tests"].items():
            warm, cold = own.get(node, (seconds, None))
            if not evidence(row_):
                found[node] = (warm, cold)
            elif node in row_.get("cold", ()):
                found[node] = (warm, seconds)
            else:
                found[node] = (seconds, cold)
    return found


def row_setup(row_: Mapping) -> float:
    """Inferred setup seconds for one row: its wall time past its tests' own."""
    work = sum(float(sec) for sec in row_.get("tests", {}).values())
    return max(float(row_.get("seconds", 0.0)) - work, 0.0)


def peaks(session, record: Mapping, kept: Mapping, rows: Mapping[str, list[dict]],
          owning: Callable[[str], str]) -> dict[str, tuple[int, str | None]]:
    """The peak of each test `kept`, and its scope, with main's CI's `rows` by file folded into the
    `record`'s: only uncached rows with explicit `peak_scope='task'` update peaks; the first trusted
    task-scoped measurement replaces any unscoped legacy peak directly (never certifying a retained unscoped
    value under hysteresis, row 19079), and legacy unscoped peaks above `LARGE_FROM` clear."""
    peaked: dict[str, tuple[int, str | None]] = {}
    for node, held in record.items():
        found = session.peak(held)
        if found is None:
            continue
        if session.peak_scoped(held):
            peaked[node] = (found, "task")
        elif found <= session.LARGE_FROM:
            peaked[node] = (found, None)
    for held in rows.values():
        for row_ in held:
            timed = row_.get("tests", {})
            if (measured := row_.get("peak")) is not None and not row_.get("cached") and (
                row_.get("peak_scope") == "task"
            ):
                for node in timed:
                    if node in kept:
                        prev_val, prev_scope = peaked.get(node, (None, None))
                        chosen = (
                            session.moved_peak(prev_val, int(measured))
                            if prev_scope == "task"
                            else int(measured)
                        )
                        peaked[node] = (chosen, "task")
                if not timed:
                    file = row_["name"].split(":", 1)[1].split("#", 1)[0]
                    for node in kept:
                        if owning(node) == file:
                            prev_val, prev_scope = peaked.get(node, (None, None))
                            chosen = (
                                max(prev_val, int(measured))
                                if prev_scope == "task" and prev_val is not None
                                else int(measured)
                            )
                            peaked[node] = (chosen, "task")
    return peaked


def entries(session, cuts, record: Mapping, rows: Mapping[str, list[dict]], marks: Mapping[str, dict],
            owning: Callable[[str], str], target: float) -> dict:
    """The durations `record`'s entries (`session.entry`) with main's CI's `rows` by file (each file's sites
    `marks`) folded in, a file at a time: one that ran whole and green takes what its rows say its tests take
    (`told`) where the record no longer cuts it as it runs (`cuts.stale`), and stays as it is where it does,
    however one test's time drifts, as a file cut otherwise runs again whatever its inputs (2026-12-25:
    37,384 of the 42,042 s a train of one small change ran); any other is raised alone (`raised`)."""
    kept, taken = dict(record), {}
    files: dict[str, list[str]] = {}
    for node in kept:
        files.setdefault(owning(node), []).append(node)
    for name, held in rows.items():
        own = {node: session.warm_cold(kept[node]) for node in files.get(name, ())
               if session.site_name(node, marks[name]) not in marks[name]}
        ordered = cuts.complete_rows(held)
        if ordered is None:
            taken.update(raised(session, own, held, marks[name]))
            continue
        found = told(own, held)
        listed, ran = ({node: max(warm, cold or 0.0) for node, (warm, cold) in times.items()}
                       for times in (own, found))
        took = sum(ran.values()) + sum(map(row_setup, ordered))
        if cuts.stale(session, listed, ran, took, len(ordered), target):
            taken.update(found)
            for node in own.keys() - found.keys():
                del kept[node]
    peaked = peaks(session, record, {**kept, **taken}, rows, owning)
    out: dict = {}
    for node in sorted({*kept, *taken}):
        warm, cold = taken.get(node) or session.warm_cold(kept[node])
        peak, scope = peaked.get(node, (None, None))
        out[node] = session.entry(warm, cold, peak, peak_scope=scope)
    return out
