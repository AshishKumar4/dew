"""Check 1's power fixture (tests/test_check1_power.py): a suite's recorded draws of its check-1 sites, each
site's own reference's errors from float64 over the seeds its map tasks drew, for a test to plant the gate's
faults in and judge as check 1 does.

Read from a train's map-task records (`tests/map_judge.py`'s `record_units`), one directory a task as
`dewops.trainci.armada_cli artifacts` fetches them, and the train's plan of its sites: every `EVERY`th site in
the order of their keys, its first reference's Dew and reference log squared errors (`_Draws.mine`,
`.theirs`, seed by leaf) over its records from seed 0 on, cut at (1 + REDRAW) times its declared seeds, its
declared seeds and its factors' power, written with `fetched_fixtures.save`.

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


def recorded(records: Path, tasks: list) -> tuple[object, object] | tuple[None, None]:
    """A site's verdict and its first reference's draws joined from seed 0 over its tasks' records, None where
    its tasks kept none."""
    verdict, parts = None, []
    for _, _, index in sorted(tasks):
        for path in sorted(glob.glob(str(records / str(index) / "*.pkl"))):
            with open(path, "rb") as file:
                record = pickle.load(file)
            if ".manifest." in path:
                verdict = verdict or record["sites"][0][1]
            elif isinstance(record.get("payload"), dict) and "draws" in record["payload"]:
                parts.append((record["start"], record["stop"], record["payload"]["draws"][0]))
    if verdict is None or not parts:
        return None, None
    joined, reach = None, 0
    for start, stop, draws in sorted(parts, key=lambda part: part[0]):
        if start != reach:
            break
        joined = draws if joined is None else joined.joined(draws)
        reach = stop
    return verdict, joined


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
        verdict, draws = recorded(args.records, sites[name])
        if draws is None:
            continue
        upto = min(len(draws.mine), staged_units(verdict.seeds))
        at = len(kept)
        arrays[f"{at}.mine"] = np.asarray(draws.mine[:upto], np.float64)
        arrays[f"{at}.theirs"] = np.asarray(draws.theirs[:upto], np.float64)
        arrays[f"{at}.declared"] = np.asarray(verdict.seeds)
        arrays[f"{at}.power"] = np.asarray(verdict.powers[0])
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
