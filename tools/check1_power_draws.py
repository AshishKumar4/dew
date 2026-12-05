"""Check 1's power fixture (tests/test_check1_power.py): a suite's recorded draws of its check-1 sites, each
site's own reference's errors from float64 over the seeds its map tasks drew, for a test to plant the gate's
faults in and judge as check 1 does.

Read from a train's map-task records (`tests/map_judge.py`'s `record_units`), one directory a task as
`dewops.trainci.armada_cli artifacts` fetches them, and the train's plan of its sites: every `EVERY`th site in
the order of their keys, the first site its manifests name (by its test, then its label), its first
reference's Dew and reference log squared errors (`_Draws.mine`, `.theirs`, seed by leaf) over that site's
own records from seed 0 on, cut at (1 + REDRAW) times its declared seeds, its declared seeds and its
factors' power, written with `fetched_fixtures.save`. A plan's site may hold several tests' (a
parametrized test's cases) and a test several sites (a weighed check's beside its plain one), each its own
draws from seed 0: a verdict is read with its own site's draws alone.

Usage, from the checkout:
  python tools/check1_power_draws.py RECORDS PLAN [--every N] [--train ID] [--commit SHA]
RECORDS holds the records, PLAN the sites as JSON {site: [[start, stop, task], ...]}.
"""

import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "check1" / "power_draws.npz"
EVERY = 3
"""Every third site by key: a sample of the suite's sites whatever their file, small enough for the test to
judge each under every fault in minutes."""


def recorded(records: Path, tasks: list) -> tuple[int, int, np.ndarray, np.ndarray] | None:
    """The first site its tasks' manifests name (`manifested`: its test, then its label): its verdict's
    declared seeds and its first reference's power, and that reference's Dew and reference log squared errors
    (`_Draws.mine`, `.theirs`, seed by leaf) joined from seed 0 over that site's own records (`record_units`:
    its test and label its record's site); None where its tasks kept none from seed 0."""
    verdicts, parts = {}, {}
    for _, _, index in sorted(tasks):
        for path in sorted(glob.glob(str(records / str(index) / "*.pkl"))):
            with open(path, "rb") as file:
                record = pickle.load(file)
            if ".manifest." in path:
                for label, verdict in record["sites"]:
                    verdicts.setdefault(f"{record['test']}::{label}", verdict)
            elif isinstance(record.get("payload"), dict) and "draws" in record["payload"]:
                parts.setdefault(record["site"], []).append(
                    (record["start"], record["stop"], record["payload"]["draws"][0]))
    site = min((name for name in verdicts if name in parts), default=None)
    if site is None:
        return None
    verdict = verdicts[site]
    joined, reach = None, 0
    for start, stop, draws in sorted(parts[site], key=lambda part: part[0]):
        if start != reach:
            break
        joined = draws if joined is None else joined.joined(draws)
        reach = stop
    if joined is None:
        # Its records draw none from seed 0.
        return None
    return int(verdict.seeds), int(verdict.powers[0]), np.asarray(joined.mine), np.asarray(joined.theirs)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--every", type=int, default=EVERY)
    parser.add_argument("--train", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args(argv)
    sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]
    from fetched_fixtures import provenance, save

    from dew.parity_stages import staged_units

    sites = json.loads(args.plan.read_text())
    arrays, kept = {}, []
    for name in sorted(sites)[::args.every]:
        if (found := recorded(args.records, sites[name])) is None:
            continue
        seeds, power, mine, theirs = found
        upto = min(len(mine), staged_units(seeds))
        at = len(kept)
        arrays[f"{at}.mine"] = np.asarray(mine[:upto], np.float64)
        arrays[f"{at}.theirs"] = np.asarray(theirs[:upto], np.float64)
        arrays[f"{at}.declared"] = np.asarray(seeds)
        arrays[f"{at}.power"] = np.asarray(power)
        kept.append(name)
    arrays["sites"] = np.asarray(kept)
    arrays["provenance"] = provenance(
        "Dew's check-1 sites' recorded draws", args.commit, "armada CPU map tasks",
        "python tools/check1_power_draws.py RECORDS PLAN --train TRAIN --commit COMMIT", train=args.train,
        every=args.every)
    written = save(FIXTURE, arrays, reference="Dew's own check-1 draws", license="Apache-2.0")
    print(f"{len(kept)} sites, {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
