"""Check 1's verdict on a site's draws, whichever process draws them (tests/reference_error.py's
`assert_as_exact`): each reference's staged judgement (`_verdicts`) by what the site's verdict reads beside
its draws (`Verdict`), logged a stage a judgement (STAGES_LOG), and a sharded test's judge's verdicts over its
map tasks' pooled records (`_judged_pooled`), from their manifests alone where the judge runs none of the
test's body (`judged_from_records`, tests/map_judge.py)."""

import dataclasses
import functools
import logging
import os
from collections.abc import Callable

from check1_wire import DRAWS, STAGES, judged
from map_judge import PoolRefused, ask_later, manifests, pool_records, pooled, pooled_units

from dew.parity import (
    NARROW_FACTORS,
    Finding,
    GateFailure,
    Inconclusive,
    _Draws,
    _exact,
    _judgement,
    _verdict,
    site_tails,
    staged_site,
    still_undecided,
)
from dew.parity_stages import looks

SWITCHED: list[dict] = []
"""The sites decided onto YNNPACK's fusions (`_ynn_decided`) since the last test's report took them: each its
label and XLA:CPU's refusal, which tests/conftest.py reports as the test's JUnit property `ynn_switched`."""


STAGES_LOG = STAGES
"""The environment variable (`check1_wire.STAGES`) naming a file each check-1 judgement appends its stage (1
where it stopped within its declared seeds, else 2), its look (the seeds it stopped at, `parity.looks`), its
verdict, its leaves of narrow rows (NARROW_FACTORS) and whether its reference equalled the truth on every
seed it evaluated (`exact`: a site that measures no rounding, or a truth that is its reference run again) to,
one JSON line (`_logged`): what a train reads every site's stage-two rate and stopping look from, every
attempt counted (a plan draws a site's first wave to its last stop), and which sites' local errors rest on
check 2."""


logger = logging.getLogger(__name__)


def stages_log() -> str | None:
    """The stages log's path (STAGES_LOG), read once a judgement, None where no log takes its lines."""
    return os.environ.get(STAGES_LOG)


def _logged(path: str | None, label: str, stage: int, verdict: str, narrow_leaves: list[str],
            ynn: str | None = None, exact: bool | None = None, look: int | None = None,
            looks: list[tuple[int, list[Finding]]] = (), drawn: int | None = None) -> None:
    """A judgement's line in the stages log at `path` (`stages_log`), none where None: its `look`, and the
    units of its site's plan it has `drawn` by then (`Verdict.offset`)."""
    if path:
        # Each look judged and what it left undecided (`staged_site`'s `looked`): a site's ratio and bound
        # look by look, which says why it stopped where it did.
        undecided = [{"look": at, "findings": [{"leaf": each.leaf, "rule": each.rule, "measure": each.measure,
                                                "message": each.message} for each in findings]}
                     for at, findings in looks]
        judged(path, label=label, stage=stage, look=look, verdict=verdict, narrow_leaves=narrow_leaves,
               ynn=ynn, exact=exact, looks=undecided, drawn=drawn)


def _with_mode(findings: list, refused: str | None) -> list:
    """`findings`, each naming its site's arms' YNNPACK mode where they were decided onto the fusions
    (`_ynn_decided`, `_mode_of`: XLA:CPU's refusal), so a failure says which code its arms ran."""
    if refused is None:
        return findings
    return [dataclasses.replace(finding, message=f"{finding.message} (both arms with YNNPACK's fusions: "
                                                 f"XLA:CPU refused one without, {refused!r})")
            for finding in findings]


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What a check-1 site's verdict reads beside its draws (`_verdicts`): its declared `seeds`, its
    `labels` (the site's own, then one against each further reference, `also`, then one against each of
    those its accuracy claim holds as written, in its draws' order), the `powers` of check 1's factors each
    is judged at (`staged_site`'s: one, or WRITTEN as written), whether a `library` arm stands in for the
    reference on some leaves, and the site's weighed check (`_deferred`) it `defers_to` where it stays
    undecided. A map task records it with its draws (`_recorded`), and the judge reads that record
    (`judged_from_records`): one object, whichever process judges."""

    seeds: int
    labels: tuple[str, ...]
    powers: tuple[int, ...]
    library: bool
    defers_to: str | None = None
    offset: int = 0
    """Where its units start in the plan's, a weighed check's past its unweighted one's (`record_units`)."""


def _narrow(draws: _Draws) -> list[str]:
    """The leaves of rows of one or two values (NARROW_FACTORS)."""
    return [name for name, width in zip(draws.names, draws.widths, strict=True) if width in NARROW_FACTORS]


def _verdicts(drawn_for, verdict: Verdict, narrow_leaves: list[str], mode: Callable[[], str | None], *,
              evaluated: int | None = None, at: tuple[int, ...] | None = None, asked=list,
              on: str = "") -> None:
    """The site's check 1 over its references' draws (`parity.staged_site`, `drawn_for(index)` the draws
    against reference `index`, judged under `verdict.labels[index]` from its declared seeds' looks, its
    factors to `verdict.powers[index]`), the site stopping at one look for every reference, so a comparison
    that would pass at an earlier look beside one needing a later has its added rows judged too (spec
    alignment, 9006); each reference's verdict logged (STAGES_LOG) with whether its reference equalled the
    truth on every seed evaluated, unknown (None) for the first where a `library` arm's error stands in for
    its reference's on some leaves, and the arms' YNNPACK mode (`mode`, read once they have run); a
    GateFailure where any leaf is over, else an Inconclusive where any is left unresolved. `evaluated`, the
    draws a judge's pool holds, every rule but the ratio's read over them all; `at`, the looks in place of
    the site's (`_passes_alone`); `asked`, the undecided findings a weighed check is to decide, read by
    their leaves' names under the verdict's labels; `on`, what ends its labels in the log alone, a host
    class's name, so its findings keep the names `asked` places them by."""
    overs, unresolveds = [], []
    # Each look's findings and each reference's exactness are the stages log's alone, read once: kept and
    # computed only where it takes them (`staged_site`'s `looked`).
    path = stages_log()
    looked: list[tuple[int, list[list[Finding]]]] | None = [] if path else None
    found, look, draws = staged_site([drawn_for(index) for index in range(len(verdict.labels))],
                                     verdict.seeds, verdict.labels, verdict.powers,
                                     deferring=verdict.defers_to is not None, evaluated=evaluated, at=at,
                                     looked=looked, asked=asked)
    stage = 2 if look > verdict.seeds else 1
    for index, (named, (over, unresolved)) in enumerate(zip(verdict.labels, found, strict=True)):
        if looked is not None:
            exact = None if verdict.library and not index else _exact(draws[index].theirs)
            _logged(path, f"{named}{on}", stage, _verdict(over, unresolved), narrow_leaves, mode(), exact,
                    look, [(at, findings[index]) for at, findings in looked], drawn=verdict.offset + look)
        overs += over
        unresolveds += unresolved
    if overs:
        raise GateFailure(_with_mode(overs + unresolveds, mode()))
    if unresolveds:
        raise Inconclusive(_with_mode(unresolveds, mode()))


def _pooled_draws(label: str, references: int, pieces: list | None = None):
    """A judge's draws (`pooled_units`, or `pieces` where read already) and the YNNPACK mode its map tasks ran
    the arms in, which must be
    one, as must, weighed, their classes' digest: `drawn_for(index)` over its map tasks' records of this
    site, `drawn(start, stop)` the pooled draws of those seeds, refused past the seeds the records hold
    from seed 0 on. Draws from map tasks on several host classes pool (`map_judge.host_class`): each draw
    holds both arms' errors from the float64 truth its own host computed, so a pool of classes judges Dew's
    arithmetic as one class's pool does when CI does not pin a CPU; the classes are logged."""
    pieces = pooled_units(label) if pieces is None else pieces
    held = pieces[-1][1]
    # A mode is whether XLA:CPU moved the arms onto YNNPACK's fusions, whatever words each host's refusal
    # took.
    refusals = [payload["refused"] for _, _, payload in pieces]
    if len({refusal is not None for refusal in refusals}) > 1:
        raise PoolRefused(f"{label}: the map tasks ran the arms in different modes: "
                          f"{sorted(set(map(str, refusals)))}", held)
    refused = next((refusal for refusal in refusals if refusal is not None), None)
    if len({payload.get("heavy") for _, _, payload in pieces}) > 1:
        raise PoolRefused(f"{label}: the map tasks weighed by different classes (`Conditioning.digest`)",
                          held)
    hosts = sorted({str(payload.get("host")) for _, _, payload in pieces})
    if len(hosts) > 1:
        logger.info("%s: its map tasks ran on %d host classes, %s, their draws pooled", label, len(hosts),
                    hosts)
    if refused is not None:
        SWITCHED.append({"label": label, "refused": refused})
    for start, stop, payload in pieces:
        if short := sorted({len(draws.mine) for draws in payload["draws"]} - {stop - start}):
            raise PoolRefused(f"{label}: the record of seeds {start} to {stop} holds {short} of them", start)
    pooled = [functools.reduce(_Draws.joined, (payload["draws"][index] for _, _, payload in pieces))
              for index in range(references)]

    def drawn_for(index: int):
        def drawn(start, stop):
            if stop > held:
                # A later look's seeds, drawn by later map tasks a judge asks for (`ask_later`).
                ask_later(label, held, stop)
                raise PoolRefused(f"{label}: its look draws seeds {start} to {stop}; the map tasks drew 0 "
                                  f"to {held} ({DRAWS} covers 0 to (1 + REDRAW) times the declared seeds)",
                                  held)
            return pooled[index].between(start, stop)
        return drawn
    return drawn_for, refused


def _judged_pooled(label: str, verdict: Verdict, asked=list) -> None:
    """A judge's verdict on site `label` (POOL): its map tasks' pooled draws (`_pooled_draws`) judged by
    `verdict`, the leaves of narrow rows read off its first draw. Where that verdict leaves a pool its map
    tasks drew on several host classes undecided (Inconclusive), each class is judged alone over its own
    draws (`_by_class`), and the site passes where every class resolves and passes: the check's draws are
    one arithmetic's, which a pool of classes is not (a site on par on each of two host classes alone can
    be Inconclusive pooled when scalar ulp-sized errors shift between classes). A class short of its stage's
    draws, or not passing alone, keeps the pooled verdict; a pooled decided failure (GateFailure) is the
    site's, never judged by class. `asked`, the undecided findings a weighed check is to decide, of the pool
    and of each class alike."""
    records = pool_records(label)
    assert records is not None, "a judge pools its map tasks' records (POOL)"
    if verdict.offset and not records:
        # A weighed check's draws, made once the site is left undecided at its last look (`costs.waves_of`).
        ask_later(label, 0, looks(verdict.seeds)[0])
    pieces, past = pooled(label, records)
    drawn_for, refused = _pooled_draws(label, len(verdict.labels), pieces)
    try:
        # Every draw its map tasks evaluated read by every rule but the ratio's, which reads its looks'. A
        # pool its own judgement fails fails as it is; one it passes, or leaves undecided, fails where a
        # range it read past does (`_hard_past`), a decided failure outranking an undecided pool.
        _verdicts(drawn_for, verdict, _narrow(drawn_for(0)(0, 1)), lambda: refused, evaluated=pieces[-1][1],
                  asked=asked)
    except Inconclusive:
        deferred = _hard_past(label, verdict, drawn_for, pieces[-1][1], past)
        classes = _by_class(label, len(verdict.labels), pieces)
        if len(classes) < 2 or not all(_passes_alone(host, drawn, held, verdict, refused, asked)
                                       for host, (drawn, held) in classes.items()):
            raise
        logger.info("%s: undecided pooled over host classes %s, each passing alone", label, sorted(classes))
    else:
        deferred = _hard_past(label, verdict, drawn_for, pieces[-1][1], past)
    if deferred:
        # A worst row the pool's own judgement would defer to the site's weighed check, read past it: the
        # site undecided, as that judgement leaves it, for the judge to weigh (`judged_from_records`, row
        # 15670).
        raise Inconclusive(_with_mode(deferred, refused))


def _hard_past(label: str, verdict: Verdict, drawn_for, held: int, past: list) -> list[Finding]:
    """The records a judge's pool read past (`map_judge.pooled`: a range drawn again, a cell's own map task's
    beside its site's later wave's, on another host class perhaps) held to check 1's hard rules beside the
    pool's own draws: every value finite, the worst row within its factor of the reference's, and each row of
    float64 zero within its factor of the reference's residue (`_judgement` over every draw supplied, the
    pool's to `held` and the records past, at the site's tails, `site_tails`), a GateFailure naming each
    leaf a rule fails (row 15551: a NaN, a wrong row or a residue on a range read past
    went unread). The ratio, each seed once, is the pool's own judgement's (`_verdicts`); a worst row one
    degree of freedom rules at a site that defers to its weighed check (`_judgement`'s `deferring`) is
    returned, left for that check as the pool's own judgement leaves it (row 15670)."""
    found, deferred = [], []
    for index, (named, power) in enumerate(zip(verdict.labels, verdict.powers, strict=True) if past else ()):
        every = functools.reduce(_Draws.joined, (payload["draws"][index] for _, _, payload in past),
                                 drawn_for(index)(0, held))
        # No leaf's ratio left to find: the pool's own judgement reads each seed's once.
        over, unresolved = _judgement(every, named, site_tails(verdict.seeds), power=power,
                                      deferring=verdict.defers_to is not None,
                                      ratios=dict.fromkeys(range(len(every.names))))
        found += over
        deferred += unresolved
    if found:
        raise GateFailure(found)
    return deferred


def _by_class(label: str, references: int, pieces: list) -> dict[str, tuple[Callable, int]]:
    """Site `label`'s draws by the host class its map tasks ran on (`map_judge.host_class`), from the pool's
    `pieces` (`pooled_units`, read once), each class's joined in seed order and read from its first as
    seed 0 on (`drawn_for(index)(start, stop)`, as `_pooled_draws`'), refused (PoolRefused) past the draws
    the class holds, beside that count; none where the pool holds one class, whose draws are the pool's."""
    classes: dict[str, list] = {}
    for _, _, payload in pieces:
        classes.setdefault(str(payload.get("host")), []).append(payload)
    if len(classes) < 2:
        return {}

    def read(host: str, payloads: list):
        joined = [functools.reduce(_Draws.joined, (payload["draws"][index] for payload in payloads))
                  for index in range(references)]
        held = len(joined[0].mine)

        def drawn_for(index: int):
            def drawn(start, stop):
                if stop > held:
                    raise PoolRefused(f"{label} on {host}: its stage draws seeds {start} to {stop}; the "
                                      f"class drew {held}", held)
                return joined[index].between(start, stop)
            return drawn
        return drawn_for, held
    return {host: read(host, payloads) for host, payloads in classes.items()}


def _passes_alone(host: str, drawn_for: Callable, held: int, verdict: Verdict, refused, asked=list) -> bool:
    """Whether one host class's draws (`_by_class`, `held` of them) pass `verdict`'s check on their own,
    every draw the class holds judged at one look (`staged_site`'s `at`), its stage lines named with the
    class (`_logged`): a class holding fewer than the site's declared seeds (`verdict.seeds`), or any draw
    left undecided past them, does not (row 15169: judged on its first stage's prefix, a class passed with a
    fault on a later draw of its own unread). `asked`, the undecided findings a weighed check is to decide:
    a class is held to no leaf its pool is not, and fails on any it finds over."""
    if held < verdict.seeds:
        return False
    try:
        # One look at every draw the class holds, its whole budget there.
        _verdicts(drawn_for, verdict, _narrow(drawn_for(0)(0, 1)), lambda: refused, at=(held,), asked=asked,
                  on=f" on {host}")
    except (GateFailure, Inconclusive, PoolRefused):
        return False
    return True


def judged_from_records(test: str) -> bool:
    """A judge's verdicts on `test` from its map tasks' records, none of its body run: each site their
    manifests name (`map_judge.manifests`), in the order the body reached them, judged by the verdict a map
    task recorded (`_judged_pooled`), a site that stays undecided judging the weighed check it defers to
    (`_deferred`), the first failure the test's. A missing record, a stage's seeds short, or another commit's
    is refused, naming it (`map_judge.pooled_units`). False, the body to run, where no map task wrote a
    manifest of `test`, a site it reached judges its own units (`map_judge.sharded`), or its body decides a
    site's verdict itself (`map_judge.judged_in_its_body`: a failure it expects)."""
    sites = manifests(test)
    if sites is None:
        return False
    verdicts = {label: verdict for label, verdict in sites if verdict is not None}
    if len(verdicts) < len(sites):
        return False
    deferred = {verdict.defers_to for verdict in verdicts.values()}
    for label, verdict in verdicts.items():
        if label in deferred:
            continue
        try:
            _judged_pooled(label, verdict)
        except Inconclusive as undecided:
            if verdict.defers_to is None:
                raise
            _judged_pooled(verdict.defers_to, verdicts[verdict.defers_to],
                           functools.partial(still_undecided, undecided.findings, label))
    return True
