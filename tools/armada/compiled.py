"""The compiled programs GitHub's test shards keep from one train to the next.

A runner starts empty, so a shard compiled again every program the last train's shards had (37% of their CPU).
Now a shard (.github/workflows/train-gha.yml) starts from the programs kept for the machine it compiles for
(`target`), which it can only read (`lay`), and leaves those each of its bundles added and the names of those
read as an artifact (`hold`, `pack`). Once its commit is main, gha-compiled.yml finds what the runs that
tested it left (`left`) and joins them to the target's (`join`), so a commit that never lands leaves nothing
in them. The keys are JAX's own: a program that changed, or another jaxlib, flag or target, is another key, so
no lock names the caches (a third of its changes left JAX as it was), and what no shard reads any more is the
first to leave when a target outgrows its size.

JAX compresses each program alone; they are kept plain, as GitHub compresses a cache whole, where one
program's code is much another's. JAX also writes each in place: one a killed test left cut short does not
decompress, and is not packed."""

import argparse
import collections
import concurrent.futures
import importlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

ENTRY = "-cache"
"""The suffix of each program JAX's file cache holds."""
STORES = ("dew-derived", "dew-code")
"""The stores beside JAX's programs that hold what any host derives alike (`dew._cache.kept_beside`): the
algebra's derivations and the code's closures. A host's own readings, its links and rungs, are not kept."""
READ = "read.json"


def target() -> str:
    """The machine a test compiles its programs for on this host, as JAX's keys hold it: the fingerprint of
    the CPU and features XLA:CPU takes under the suite's settings (tests/lane_environment.py, of the checkout
    this runs in). GitHub gives a shard one of six CPUs. Kept by CPU, 27% of the shards' CPU went to
    compiling, four fifths of that in tests some CPU's shard had run within three trains and two fifths in
    tests its own had (41 trains to 2026-12-25)."""
    sys.path.insert(0, "tests")
    importlib.import_module("lane_environment").configure_lane(os.environ)
    import jax
    from jaxlib import xla_client

    return f"{xla_client.get_topology_for_devices(jax.devices('cpu')[:1]).fingerprint():016x}"


def entries(root: Path) -> Iterator[Path]:
    """Every kept file under `root`: JAX's programs and the `STORES`' files."""
    for path in root.rglob("*"):
        if path.is_file() and (path.name.endswith(ENTRY) or not {*path.parts}.isdisjoint(STORES)):
            yield path


def lay(kept: Path, root: Path, laid: Path) -> None:
    """Write the files `kept` holds into `root`, Dew's cache directory, each program compressed as JAX reads
    it, and list them in `laid`, each marked unread: an access time no later than its write's is what Linux
    moves at the next read (`relatime`)."""
    import zstandard

    def written(path: Path) -> str:
        name, content = path.relative_to(kept), path.read_bytes()
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zstandard.compress(content, 1) if name.name.endswith(ENTRY) else content)
        os.utime(target, ns=(0, target.stat().st_mtime_ns))
        return name.as_posix()

    with concurrent.futures.ThreadPoolExecutor() as pool:
        laid.write_text(json.dumps(list(pool.map(written, entries(kept)))))


def hold(root: Path, held: Path) -> None:
    """List in `held` what `root` holds as a bundle begins (`pack`)."""
    held.write_text(json.dumps([path.relative_to(root).as_posix() for path in entries(root)]))


def pack(root: Path, laid: Path, held: Path, archive: Path, verdicts: Path) -> None:
    """Write what one bundle added to `root` into `archive`, plain, and the names of what was read of the
    files `laid` before every bundle: all of them where the disk keeps no access times to tell. `held` names
    what `root` held as the bundle began, so what another left is never this one's, however that one ended:
    its tests red, its own packing cut short (row 19754). A bundle with a task its `verdicts` do not state
    green leaves no archive, as what it added may be why; one cut short as it packs leaves none either."""
    import zstandard

    tasks = [task for each in verdicts.glob("*.json") for task in json.loads(each.read_text()).values()]
    if not tasks or any(task.get("exit") != 0 for task in tasks):
        print("a bundle with a task that was not green leaves no programs")
        return
    started, before = set(json.loads(held.read_text())), json.loads(laid.read_text())
    added, partial = 0, archive.with_suffix(".partial")
    with tarfile.open(partial, "w") as packed:
        def add(name: str, content: bytes) -> None:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            packed.addfile(member, io.BytesIO(content))

        found = {path.relative_to(root).as_posix(): path for path in entries(root)}
        for name, path in found.items():
            if name in started:
                continue
            content = path.read_bytes()
            if path.name.endswith(ENTRY):
                try:
                    content = zstandard.decompress(content)
                except zstandard.ZstdError:
                    continue
            add(name, content)
            added += 1
        read = [name for name in before if name in found and found[name].stat().st_atime_ns]
        if before and not read:
            (probe := root / before[0]).read_bytes()
            read = [] if probe.stat().st_atime_ns else before
        add(READ, json.dumps(read).encode())
    partial.replace(archive)
    print(f"{len(read)} of the {len(before)} files laid were read, {added} added")


def join(kept: Path, archives: Sequence[Path], limit: int) -> int:
    """Add what shards packed to `kept`, and hold it to `limit` bytes, the longest unread leaving first: a
    file's write time is when a shard last wrote or read it. Returns the bytes it holds."""
    kept.mkdir(parents=True, exist_ok=True)
    now = time.time_ns()
    for archive in archives:
        with tarfile.open(archive) as packed:
            packed.extractall(kept, filter="data")
            named = [member.name for member in packed.getmembers()]
        for name in (*named, *json.loads((kept / READ).read_text())):
            if (path := kept / name).is_file():
                os.utime(path, ns=(now, now))
        (kept / READ).unlink()
    size = 0
    for path in sorted(entries(kept), key=lambda path: path.stat().st_mtime_ns, reverse=True):
        if size + path.stat().st_size > limit:
            path.unlink()
        else:
            size += path.stat().st_size
    return size


def asked(path: str, *flags: str) -> Any:
    """What GitHub answers `path` of this job's repository with."""
    asking = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", *flags]
    return json.loads(subprocess.run(asking, stdout=subprocess.PIPE, check=True).stdout)


def listed(path: str, name: str) -> list[dict[str, Any]]:
    """Every page of the listing `name` at `path`."""
    return [each for page in asked(path, "--paginate", "--slurp") for each in page[name]]


def left(landed: str) -> dict[str, list[int]]:
    """The archives of programs commit `landed`'s test shards left, by `target`: those named by that whole
    commit, of every run of main's own train workflow the repository's owner started for it, as the land queue
    does. A run's title is its starter's words, and one on another branch runs that branch's workflow: neither
    says what was tested (row 19604). Every such run counts, stopped or not: a commit run twice lands by
    either, and a bundle left its programs only once every task of it was green (`pack`; row 19712)."""
    found = collections.defaultdict(list)
    started = asked("actions/workflows/train-gha.yml/runs?event=workflow_dispatch&per_page=100")
    for run in started["workflow_runs"]:
        if (run["head_branch"] == "main" and run["actor"]["login"] == os.environ["GITHUB_REPOSITORY_OWNER"]
                and run["display_title"].startswith(f"train-gha shards {landed[:9]}")):
            for each in listed(f"actions/runs/{run['id']}/artifacts?per_page=100", "artifacts"):
                name = re.fullmatch(f"compiled-(.+)-{landed}-\\d+", each["name"])
                if name and not each["expired"]:
                    found[name[1]].append(each["id"])
    return found


def fetch(into: Path, archives: Sequence[int], landed: str) -> None:
    """Unpack each of `archives` (`left`'s) of commit `landed` into `into`. One GitHub no longer lists,
    expired or replaced since it did, is said and left out, its programs for the next train to compile; one
    it lists and does not give ends the job."""
    for archive in archives:
        zipped = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{archive}/zip"]
        got = subprocess.run(zipped, stdout=subprocess.PIPE, check=False)
        if got.returncode and not any(archive in kept for kept in left(landed).values()):
            print(f"::warning::archive {archive} went before it was fetched: its programs are compiled again")
            continue
        got.check_returncode()
        zipfile.ZipFile(io.BytesIO(got.stdout)).extractall(into / str(archive))


def landings(compiled_for: str, landed: str, ref: str) -> dict[str, list[int]]:
    """The caches `ref` keeps for the target `compiled_for`, by where commit `landed` stands to the landing
    each is of: "ahead" of it, "behind" it, "identical". Asked where it is acted on: a job run again keeps
    what the jobs before it answered, however many commits have landed since (row 19605)."""
    stands: dict[str, list[int]] = {"ahead": [], "behind": [], "identical": [], "diverged": []}
    kept = f"actions/caches?key=compiled-{compiled_for}-&ref={ref}&per_page=100"
    for cache in listed(kept, "actions_caches"):
        landing = cache["key"].rpartition("-")[2]
        stands[asked(f"compare/{landing}...{landed}?per_page=1")["status"]].append(cache["id"])
    return stands


def replace(compiled_for: str, landed: str, ref: str) -> None:
    """Delete the target `compiled_for`'s caches of the landings before `landed`, once `ref` keeps its own."""
    stands = landings(compiled_for, landed, ref)
    if stands["identical"]:
        for cache in stands["ahead"]:
            subprocess.run(["gh", "api", "--method", "DELETE",
                            f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/caches/{cache}"], check=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, places in (("lay", "kept root laid"), ("hold", "root held"),
                         ("pack", "root laid held archive verdicts"), ("join", "kept")):
        command = commands.add_parser(name)
        for place in places.split():
            command.add_argument(place, type=Path)
    commands.choices["join"].add_argument("limit", type=int)
    commands.choices["join"].add_argument("archives", type=Path, nargs="*")
    commands.add_parser("target")
    commands.add_parser("find")
    commands.add_parser("fetch").add_argument("into", type=Path)
    commands.choices["fetch"].add_argument("archives", type=int, nargs="*")
    for name in ("superseded", "replace"):
        commands.add_parser(name).add_argument("compiled_for")
    given = parser.parse_args(argv)
    match given.command:
        case "lay":
            lay(given.kept, given.root, given.laid)
        case "hold":
            hold(given.root, given.held)
        case "pack":
            pack(given.root, given.laid, given.held, given.archive, given.verdicts)
        case "target":
            print(target())
        case "find":
            kept = sorted(left(os.environ["GITHUB_SHA"]).items())
            print("left=" + json.dumps([{"target": compiled_for, "archives": " ".join(map(str, archives))}
                                        for compiled_for, archives in kept]))
        case "fetch":
            fetch(given.into, given.archives, os.environ["GITHUB_SHA"])
        case "superseded":
            later = landings(given.compiled_for, os.environ["GITHUB_SHA"], os.environ["GITHUB_REF"])["behind"]
            print(f"superseded={json.dumps(bool(later))}")
        case "replace":
            replace(given.compiled_for, os.environ["GITHUB_SHA"], os.environ["GITHUB_REF"])
        case _:
            print(f"{join(given.kept, given.archives, given.limit)} bytes kept")


if __name__ == "__main__":
    main()
