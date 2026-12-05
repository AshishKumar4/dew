"""Check 1's looks (`dew.parity`): the counts of seeds at which a site's draws are judged, from its floor to
(1 + REDRAW) times its declared seeds. Standard library alone, so a plan that shards the suite
(tools/armada/ci.py) reads it by its path without JAX."""

REDRAW = 4
"""A site's draws reach (1 + REDRAW) times its declared seeds at most (`staged_units`), its last look."""

FLOOR = 64
"""The fewest seeds check 1 stops at before a site's declared ones, where it declares more (BIBLE §7): a site
of more than FLOOR declared seeds is first judged at FLOOR, and one of FLOOR or fewer at its declared seeds
and then at all its seeds, check 1's two stages as they were. Stopping at 32 missed sparse large faults (Dew
ten times off on a tenth of the draws) the declared seeds caught, on sites declaring 128 and 512, and a look
between a small site's declared seeds and its last passed one a site of 8 never shows; from 64, small sites
keeping their two looks and an earlier look deciding by its interval wholly to one side alone, no faulted
site passed that the two stages caught (a replay of a suite's 205 recorded sites, 2026-12-04,
docs/design/testing.md)."""

SIZING_FROM = 1 << 20
"""The first seed a sizing draws (`seeds_for`, paired or of the reference against itself): past every site's
verdict seeds and below every null run's (tools/gate_null_runs.py, from 2^16 runs of at least 80 seeds on), so
the count a site declares is fixed by draws its verdict never sees; a recording's pilots are recorded from it
(tools/block_override_reference.py, without JAX)."""


def looks(seeds: int) -> tuple[int, ...]:
    """The counts check 1 judges a site of `seeds` declared seeds at, in order (`dew.parity.staged_site`): a
    site of FLOOR seeds or fewer at `seeds` and at its last look, `staged_units(seeds)`, check 1's two stages;
    a larger one from FLOOR, doubling, beside each multiple of `seeds` to its last look, fixed before any
    draw, so it spends its error budget over them equally. A judge's ask for its next look's seeds
    (tests/map_judge.py's `ask_later`) releases every later map task its plan cut past its declared seeds
    (tools/armada), which it judges a look at a time."""
    most, count = staged_units(seeds), FLOOR
    if seeds <= FLOOR:
        return (seeds, most)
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
