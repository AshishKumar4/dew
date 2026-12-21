"""How tools/armada/ci.py folds main's CI verdict into the durations record's entries a test at a time
(`entries`), beside its fold of each file whole (ci.py's `folded`), and what a red or cut-off row raises
(`raised`). The standard library alone, loaded by ci.py by its path: ci.py hands each function the session
module it reads entries by (`session`) and what it read of the verdict and the checkout."""

from collections.abc import Callable, Mapping


def raised(session, record: Mapping[str, float], held: list[dict], marked: dict) -> dict[str, float]:
    """What a file's red, cut-off or incomplete rows `held` time of its tests, as ci.py's `folded` takes it:
    each test a row timed past its record raises it, and a test a row its task's deadline cut off finished
    (all but its last, which the deadline stopped, timed only as far as it ran) is taken where the record
    lacks it; the run counts as no green one, so nothing it timed lowers an entry or drops one. A test that
    grew past its record and makes its group outrun its deadline is timed so, or its group is cut by the old
    time every run and dies at it again (base/kernels' test_attention_mosaic_compile
    groups, recorded at about 100 s, ran 12 to 25 min). A site's entries stay as they are (ci.py's
    `site_entries`). A time a bad red run inflated (a hang) comes down where a green run of its test takes
    well under it (`entries`)."""
    taken: dict[str, float] = {}
    for row_ in held:
        timed = list(row_.get("tests", {}).items())
        stopped = row_.get("kind") == "deadline"
        finished = {node for node, _ in (timed[:-1] if stopped else timed)}
        for node, seconds in timed:
            if session.site_name(node, marked) in marked:
                continue
            grew = node in record and seconds > record[node]
            if grew or (node not in record and stopped and node in finished):
                taken[node] = round(seconds, 3)
    return taken


def evidence(row_: dict) -> bool:
    """Whether `row_` is planning evidence: a run this verdict made (no `cached` row, whose times an earlier
    fold took) of its tests packed as the plan packs them (no row armada ran alone after it failed beside
    other tasks, `aloneAfter`, on a container of its own)."""
    return not row_.get("cached") and row_.get("aloneAfter") is None


def lowered(session, warm: Mapping[str, float], rows: Mapping[str, list[dict]], marks: Mapping[str, dict],
            target: float) -> dict[str, float]:
    """The record's `warm` times, each lowered to the most its green rows took (`evidence`; `rows` by file
    as ci.py's `verdict_rows`, each file's sites `marks`) where it holds the test past that by `session.KEPT`
    and by over an eighth of the `target`: a warm run's time is its own and a cold run's bounds it from above,
    so a time a red, cut-off or contended run once raised comes down test by test, a test that compiles cold
    every run included, where the whole-file fold never finds its file stale (row 10776:
    test_compile_ahead's frontier test held 274.7 s against the 42 s each green run took); a site's entries
    stay as they are (`raised`). ci.py folds each file whole from what this returns, so one verdict folded
    again moves nothing: a lowered time is past no green run's by both bounds."""
    took: dict[str, float] = {}
    for name, held in rows.items():
        for row_ in held:
            if row_["exitCode"] == 0 and evidence(row_):
                for node, seconds in row_.get("tests", {}).items():
                    if node in warm and session.site_name(node, marks[name]) not in marks[name]:
                        took[node] = max(took.get(node, 0.0), seconds)
    return {node: took[node] if node in took and seconds > session.KEPT * took[node]
            and seconds - took[node] > target / 8 else seconds for node, seconds in warm.items()}


def _moved_cold(session, held: float | None, measured: float, target: float | None) -> float:
    """The cold time to record for a test whose recorded one is `held` (None: never timed cold) and whose
    newest green cold run took `measured`: taken on first observation, when `target` is absent, or when the
    time moved past `session.KEPT` and an eighth (down) or sixteenth (up) of `target`."""
    if held is None or target is None:
        return measured
    if measured > session.KEPT * held and measured - held > target / 16:
        return measured
    if held > session.KEPT * measured and held - measured > target / 8:
        return measured
    return held


def row_setup(row_: Mapping) -> float:
    """Inferred setup seconds for one row comparing attempt-matched wall and test work (row 19084)."""
    work = (
        float(row_["attempt_test_seconds"])
        if "attempt_test_seconds" in row_
        else sum(float(sec) for sec in row_.get("tests", {}).values())
    )
    return max(float(row_.get("seconds", 0.0)) - work, 0.0)


def measured_wall(row_: Mapping) -> float:
    """Effective full-row wall time combining all reported test durations with attempt-matched setup."""
    if "attempt_test_seconds" in row_:
        return sum(float(sec) for sec in row_.get("tests", {}).values()) + row_setup(row_)
    return float(row_.get("seconds", 0.0))


def _cold_cut_stale(session, cuts, kept: Mapping[str, float], cold: Mapping[str, float],
                    after: Mapping[str, float], file_green: Mapping[str, float],
                    complete_rows: list[dict] | None, target: float) -> bool:
    """Whether redistributing cold times inside a complete green file makes the current cut exceed its
    keep limit while recutting on the observed cold/mixed timings reduces the heaviest group. Preserves
    real per-group setup inferred from attempt-matched wall and test work (rows 19074, 19084)."""
    if not complete_rows:
        return False
    nodes = [node for row_ in complete_rows for node in row_.get("tests", {}) if node in kept]
    if not nodes:
        return False
    rec_costs = {node: max(kept[node], after.get(node, cold.get(node, 0.0))) for node in nodes}
    obs_costs = {node: max(kept[node], file_green.get(node, cold.get(node, 0.0))) for node in nodes}
    measured_setup = sum(row_setup(row_) for row_ in complete_rows) / len(complete_rows)
    took = sum(obs_costs.values()) + len(complete_rows) * measured_setup
    return bool(cuts.stale(session, rec_costs, obs_costs, took, len(complete_rows), target))


def entries(session, record: Mapping, kept: Mapping[str, float], rows: Mapping[str, list[dict]],
            owning: Callable[[str], str], target: float | None = None, cuts=None,
            complete_by_file: Mapping[str, list[dict]] | None = None) -> dict:
    """The durations `record`'s entries with main's CI verdict folded in (`session.entry`), from the warm
    times ci.py's folds `kept` of it (`lowered`, then each file whole) and the verdict's `rows` by file:

    - its cold time: updated on first observation, genuine per-test movement (`_moved_cold`), whole-file
      cold drift past `session.KEPT` and a quarter of `target`, or when observed cold/mixed timings make the
      current complete cut stale (`_cold_cut_stale`); a red or cut-off row raises it unconditionally;
    - its peak: only uncached rows with explicit `peak_scope='task'` update peaks; the first trusted
      task-scoped measurement replaces any unscoped legacy peak directly (never certifying a retained
      unscoped value under hysteresis, row 19079), and legacy unscoped peaks above `LARGE_FROM` clear."""
    cold = {node: found for node, held in record.items()
            if (found := session.warm_cold(held)[1]) is not None}
    peaks: dict[str, tuple[int, str | None]] = {}
    for node, held in record.items():
        found = session.peak(held)
        if found is None:
            continue
        if session.peak_scoped(held):
            peaks[node] = (found, "task")
        elif found <= session.LARGE_FROM:
            peaks[node] = (found, None)
    green_cold_by_file: dict[str, dict[str, float]] = {}
    red_cold: dict[str, float] = {}
    for name, held in rows.items():
        for row_ in held:
            timed = row_.get("tests", {})
            for node in row_.get("cold", ()):
                if node in kept and (seconds := timed.get(node)) is not None and not row_.get("cached"):
                    if row_["exitCode"] != 0:
                        red_cold[node] = max(red_cold.get(node, 0.0), seconds)
                    elif evidence(row_):
                        file_cold = green_cold_by_file.setdefault(name, {})
                        file_cold[node] = max(file_cold.get(node, 0.0), seconds)
            if (measured := row_.get("peak")) is not None and not row_.get("cached") and (
                row_.get("peak_scope") == "task"
            ):
                for node in timed:
                    if node in kept:
                        prev_val, prev_scope = peaks.get(node, (None, None))
                        chosen = (
                            session.moved_peak(prev_val, int(measured))
                            if prev_scope == "task"
                            else int(measured)
                        )
                        peaks[node] = (chosen, "task")
                if not timed:
                    file = row_["name"].split(":", 1)[1].split("#", 1)[0]
                    for node in kept:
                        if owning(node) == file:
                            prev_val, prev_scope = peaks.get(node, (None, None))
                            chosen = (
                                max(prev_val, int(measured))
                                if prev_scope == "task" and prev_val is not None
                                else int(measured)
                            )
                            peaks[node] = (chosen, "task")
    for name, file_green in green_cold_by_file.items():
        after = {node: _moved_cold(session, cold.get(node), seconds, target)
                 for node, seconds in file_green.items()}
        if target is not None:
            listed = sum(after.values())
            ran_cold = sum(file_green.values())
            if (max(listed, ran_cold) > session.KEPT * min(listed, ran_cold)
                    and max(listed, ran_cold) - min(listed, ran_cold) > target / 4):
                after = file_green
            elif cuts is not None and after != file_green:
                ordered = (
                    complete_by_file.get(name) if complete_by_file is not None
                    else cuts.complete_rows(rows[name], require_tests=True)
                )
                if _cold_cut_stale(session, cuts, kept, cold, after, file_green, ordered, target):
                    after = file_green
        cold.update(after)
    cold.update({node: max(cold.get(node, 0.0), seconds) for node, seconds in red_cold.items()})
    out: dict = {}
    for node, seconds in kept.items():
        peak_val, peak_sc = peaks.get(node, (None, None))
        out[node] = session.entry(seconds, cold.get(node), peak_val, peak_scope=peak_sc)
    return out
