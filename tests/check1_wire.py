"""Check 1's map and judge contract, the one owner of what a sharded site and the plan that shards it share
(tests/map_judge.py, tests/reference_error.py and tools/armada/ci.py, which loads this file by its path): the
environment that runs a site's test as a map task or as their judge; the units its stages draw are
`dew.parity_stages`'. Standard library alone, so the plan reads it without JAX."""

import json
import os

DRAWS = "DEW_CHECK1_DRAWS"
"""The environment variable that runs every sharded site as one map task: `start:stop`, the units the
task does (check 1's: its seeds), its records written to RECORDS (`map_judge.record_units`). The site
judges nothing there and passes once they are written."""

CELL = "DEW_CHECK1_CELL"
"""The cell of a sharded site (its test's parameter id) a map task draws alone, set where its split names that
cell (`<test>[<id>].draws-<start>-<stop>`, its file marking `<test>` the site): a cell its judge last stopped
past the site's other cells draws to its own look in the first wave by itself (tools/armada/planning.py's
`site_entries`). Its records say so (`map_judge.record_units`), and price no draw of the whole site
(run_keys.py's `site_records`)."""

RECORDS = "DEW_CHECK1_RECORDS"
"""The directory a map task (DRAWS) writes its records to, one file a site and range."""

POOL = "DEW_CHECK1_POOL"
"""The environment variable that runs every sharded site as the judge of its map tasks (DRAWS): a directory
whose tree holds their records. The site judges them pooled (`map_judge.pooled_units`), the same units by the
same rules as a site that does them itself, and refuses what the pool does not hold."""

LATER = "DEW_CHECK1_LATER"
"""A judge's file to write where its judgement needs the units its pool does not hold yet, from the first
it does not on (`map_judge.ask_later`), to its next look: the plan marks a check-1 site's map tasks past its
first wave later by their wave (tools/armada/costs.py's `waves_of`), each of which armada runs only where the
judge asks for it past the waves before, and the judge then judges again over every wave drawn."""

CENSUS = "DEW_GATE_CENSUS"
"""The environment variable whose being set runs check 1's arms with YNNPACK's fusions on (no WITHOUT_YNN,
`arm_forms.switched_off`), as CPU users compile them: the census (the plan's `--census`, the land
queue's census run), each red it finds filed and judged Dew's or XLA:CPU's (row 4471;
docs/design/testing.md, "the YNNPACK switch")."""

STAGES = "DEW_CHECK1_STAGES"
"""The file each judgement that completes is appended to (`judged`), its look among it, check 1's its stage
too (`check1_judge._logged`) and a sharded site's its units (`map_judge.sharded`): the latest is what the
plan's next first wave draws to (tools/armada's `stopped`)."""


def judged(path: str | None, **entry: object) -> None:
    """The running test's judgement appended to the log at `path` (STAGES), a line of JSON; none at None."""
    if path:
        site = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0]
        with open(path, "a", encoding="utf-8") as log:
            log.write(json.dumps({"site": site, **entry}) + "\n")


QUALIFY = "DEW_CHECK1_QUALIFY"
"""The environment variable that makes each check-1 site size itself before its verdict
(`reference_error._qualified`) and fail where the count it sizes is above the count it declares: a file,
to which each site appends what it sized, a line of JSON. A declared count is a fact of the site, of the
arithmetic at the commit that sized it and of the host level, so a head that changes how an arm rounds runs
the sites its diff reaches so (docs/design/testing.md, "a declared count")."""
