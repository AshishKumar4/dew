"""Check 1's looks (`dew.parity`): the counts of seeds at which a site's draws are judged, from its floor to
(1 + REDRAW) times its declared seeds. Standard library alone, so a plan that shards the suite
(tools/armada/ci.py) reads it by its path without JAX."""

REDRAW = 4
"""A site's draws reach (1 + REDRAW) times its declared seeds at most (`staged_units`), its last look."""

FLOOR = 32
"""The fewest seeds check 1 stops at, where a site declares as many: min(FLOOR, declared) (BIBLE §7). Stopping
at fewer missed sparse large faults (Dew ten times off on a tenth of the draws) that the first stage at the
declared seeds caught; from FLOOR on, a replay of a suite's recorded draws passed no more faulted sites than
the declared seeds did (`looks`)."""

SIZING_FROM = 1 << 20
"""The first seed a sizing draws (`seeds_for`, paired or of the reference against itself): past every site's
verdict seeds and below every null run's (tools/gate_null_runs.py, from 2^16 runs of at least 80 seeds on), so
the count a site declares is fixed by draws its verdict never sees; a recording's pilots are recorded from it
(tools/block_override_reference.py, without JAX)."""


def looks(seeds: int) -> tuple[int, ...]:
    """The counts check 1 judges a site of `seeds` declared seeds at, in order (`dew.parity._staged`): from
    min(FLOOR, seeds), doubling, beside each multiple of `seeds` to its last look, `staged_units(seeds)`.
    Fixed before any draw, so a site spends its error budget over them equally; a plan cuts its later map
    tasks at them (tools/armada)."""
    most, count = staged_units(seeds), min(FLOOR, seeds)
    found = {seeds * multiple for multiple in range(1, 2 + REDRAW)}
    while count < most:
        found.add(count)
        count *= 2
    return tuple(sorted(found))


def staged_units(seeds: int) -> int:
    """The units check 1 draws at most at a site of `seeds` declared seeds (its last look): its seeds and
    REDRAW times as many further ones. A weighed check's (`conditioning=`) are its own declared seeds' so,
    drawn past these."""
    return (1 + REDRAW) * seeds
