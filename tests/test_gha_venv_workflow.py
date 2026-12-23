"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

import base64
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
import zstandard
from tool_support import load

ROOT = Path(__file__).parents[1]


def laid(root: Path, files: dict[str, str]) -> None:
    """Each of `files` (its path under `root`, its text) written, its directories made."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_train_gha_prebuilt_venv_cache_install(tmp_path: Path) -> None:
    """The shared venv install step skips `install.sh` on exact same-root hits, reinstalls editable
    Dew + `followed.py` + checked-hash bytecode, and cleanly rebuilds on misses or relocated roots."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())
    warm = workflow["jobs"]["warm-cache"]
    for step_id in ("restore-venv-312", "restore-venv-314"):
        restore = next(s for s in warm["steps"] if s.get("id") == step_id)["with"]
        assert "restore-keys" not in restore, (step_id, restore)
    install_script = next(
        s["run"] for s in warm["steps"] if s.get("name") == "Populate trusted main caches"
    )

    repo = tmp_path / "venv-cache-repo"
    home = tmp_path / "venv-cache-home"
    home.mkdir()
    uv_bin = tmp_path / "uv-stub-bin"
    uv_bin.mkdir()
    log = tmp_path / "venv-install.log"
    (uv_bin / "uv").write_text('#!/bin/sh\necho "uv $VIRTUAL_ENV $*" >> "$TEST_LOG"\n')
    (uv_bin / "uv").chmod(0o755)
    laid(repo, {
        ".python-version": "3.12\n",
        "src/demo.py": "VALUE = 1\n",
        "tools/armada/install.sh": (
            '#!/bin/sh\nset -eu\n'
            'echo "install:$ARMADA_INSTALL_PYTHONS:$ARMADA_FIXTURES" >> "$TEST_LOG"\n'
            'for p in $ARMADA_INSTALL_PYTHONS; do\n'
            '  mkdir -p ".venv-$p/bin"\n'
            f'  ln -sf {sys.executable!r} ".venv-$p/bin/python"\n'
            'done\n'
        ),
        "tools/armada/followed.py": (
            'import os\nfrom pathlib import Path\n'
            'def installed():\n'
            '    with Path(os.environ["TEST_LOG"]).open("a") as fh:\n'
            '        fh.write("followed\\n")\n'
        ),
        "tools/fetched_fixtures.py": (
            'import os, sys\nfrom pathlib import Path\n'
            'with Path(os.environ["TEST_LOG"]).open("a") as fh:\n'
            '    fh.write("fixtures:" + " ".join(sys.argv[1:]) + "\\n")\n'
        ),
    })
    base_env = {
        **os.environ, "HOME": str(home), "PATH": f"{uv_bin}:{os.environ['PATH']}", "TEST_LOG": str(log),
    }

    def run_install(pythons: str, fixtures: str, *, hit_312: str = "", hit_314: str = "") -> list[str]:
        log.write_text("")
        subprocess.run(
            ["bash", "-c", install_script], cwd=repo, check=True,
            env={
                **base_env, "ARMADA_INSTALL_PYTHONS": pythons, "ARMADA_FIXTURES": fixtures,
                "HIT_312": hit_312, "HIT_314": hit_314,
            },
        )
        return log.read_text().splitlines()

    # 1. Cold miss builds 3.12 via install.sh, stamps root metadata, links .venv, and fetches absent.
    assert run_install("3.12", "absent") == ["install:3.12:skip", "fixtures:fetch --absent"]
    assert (repo / ".venv-3.12/.dew-venv-root").read_text() == f"{repo}\n{home}\n"
    assert (repo / ".venv").is_symlink() and os.readlink(repo / ".venv") == ".venv-3.12"

    # 2. Exact same-root hit skips install.sh, reinstalls editable Dew + followed + checked-hash pyc.
    shutil.rmtree(repo / "src/__pycache__", ignore_errors=True)
    hit_events = run_install("3.12", "skip", hit_312="true")
    assert hit_events == [
        f"uv {repo / '.venv-3.12'} pip install -q --compile-bytecode --no-deps -e .",
        "followed",
    ]
    assert list((repo / "src/__pycache__").glob("demo.*.pyc"))

    # 3. Relocated workspace (stale root) wipes stale venv and rebuilds via install.sh.
    (repo / ".venv-3.12/stale-marker").write_text("old\n")
    (repo / ".venv-3.12/.dew-venv-root").write_text("/other/workspace\n/other/home\n")
    assert run_install("3.12", "skip", hit_312="true") == ["install:3.12:skip"]
    assert not (repo / ".venv-3.12/stale-marker").exists()

    # 4. Mixed shard (3.12 hit, 3.14 miss): install.sh runs only for 3.14; 3.12 takes fast editable path.
    assert run_install("3.12 3.14", "absent", hit_312="true", hit_314="") == [
        "install:3.14:skip",
        f"uv {repo / '.venv-3.12'} pip install -q --compile-bytecode --no-deps -e .",
        "followed",
        "fixtures:fetch --absent",
    ]


def test_an_environment_mounted_from_its_image_is_the_one_it_was_made_of(tmp_path: Path) -> None:
    """train-gha.yml mounts what it made of an installed environment back where it was, uv's interpreter and
    the link naming it among it. A Python with no image, whose image will not mount, or was made in another
    directory, is left with nothing in its place, to be installed. The mounts are copies here, as a test runs
    without root."""
    jobs = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())["jobs"]
    scripts = {step["name"].split()[0]: step["run"] for step in jobs["warm-cache"]["steps"]
               if "environments" in step.get("name", "")}
    laid(tmp_path / "bin", {
        "mksquashfs": '#!/bin/bash\nset -e\n'
                      'image=$(printf "%s\\n" "$@" | grep "[.]sqfs$")\nmkdir "$image.d"\n'
                      'while [ "$1" != "$image" ]; do cp -a "$1" "$image.d/"; shift; done\n'
                      'tar -C "$image.d" -cf "$image" .\nrm -r "$image.d"\n',
        "sudo": '#!/bin/bash\nset -e\nfrom=${*: -2:1} onto=${*: -1}\ncase "$*" in\n'
                '  *squashfs*) tar -C "$onto" -xf "$from" ;;\n'
                '  *overlay*) lower=${from#lowerdir=}; cp -a "${lower%%,*}/." "$onto" ;;\n'
                '  *--bind*) cp -a "$from/." "$onto" ;;\nesac\n'})
    for stand_in in (tmp_path / "bin").iterdir():
        stand_in.chmod(0o755)
    repo, home = tmp_path / "repo", tmp_path / "home"
    pythons = home / ".local/share/uv/python"
    laid(repo, {".venv-3.12/bin/tool": "tool", ".venv-3.12/.dew-venv-root": f"{repo}\n{home}\n"})
    laid(pythons, {"cpython-3.12.16-linux/bin/python3.12": "python"})
    (pythons / "cpython-3.12-linux").symlink_to("cpython-3.12.16-linux")

    def run(step: str, pythons: str) -> str:
        env = {**os.environ, "HOME": str(home), "RUNNER_TEMP": str(tmp_path / "temp"), "PYTHONS": pythons,
               "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
        return subprocess.run(["bash", "-c", scripts[step]], cwd=repo, env=env, check=True,
                              capture_output=True, text=True).stdout

    def held() -> dict[str, str]:
        return {str(path): os.readlink(path) if path.is_symlink() else path.read_text()
                for root in (repo, pythons) for path in root.rglob("*")
                if path.is_symlink() or path.is_file()}

    installed = held()
    run("Make", "3.12")
    shutil.rmtree(repo / ".venv-3.12")
    shutil.rmtree(pythons)
    (home / ".cache/dew-env/3.13.sqfs").write_text("no image")
    assert run("Mount", "3.12 3.13 3.14").startswith("::warning::the environment of Python 3.13")
    assert held() == installed
    assert [path.name for path in repo.iterdir()] == [".venv-3.12"]
    laid(repo, {".venv-3.12/.dew-venv-root": f"{tmp_path}\n{home}\n"})
    (home / ".cache/dew-env/3.12.sqfs").unlink()
    run("Make", "3.12")
    for mounted in (repo / ".venv-3.12", pythons, tmp_path / "temp"):
        shutil.rmtree(mounted)
    assert run("Mount", "3.12").startswith("::warning::the environment of Python 3.12 was made in another")
    assert held() == {}


def test_each_bundle_is_run_by_one_runner_that_ends_it_in_time_and_the_rest_by_none(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    """Runners take a train's bundles by the steps of .github/actions/bundle, each its own and then the
    others', until none is left that ends in time: so one that starts early takes several and one that
    starts late none; no two run one, though GitHub takes a second claim on it as it took the first, its
    id often the lower; and one that could not be made is said, and left for the next. Where GitHub lists
    nothing no bundle is lost: a second claim runs it again."""
    shard_task, clock = load("shard_task", "tools/armada"), [0.0]
    artifacts, silent = tmp_path / "artifacts", tmp_path / "silent"
    artifacts.touch()
    given = {"mainline": "", "ends": 1000, "runners": 3, "shards": [
        {"id": number, "seconds": seconds, "tasks": [{"idx": number, "python": "3.12"}]}
        for number, seconds in enumerate((400, 400, 300, 200, 200, 100))]}
    # `gh api --paginate URL ...`: every artifact, or those of the name asked for.
    (tmp_path / "gh").write_text(
        f'#!/bin/sh\n[ ! -e "{silent}" ] || exit 1\ncase "$3" in\n'
        f"""*"&name="*) awk -F'\\t' -v name="${{3##*&name=}}" '$3 == name' "{artifacts}";;\n"""
        f'*) cat "{artifacts}";;\nesac\n')
    (tmp_path / "gh").chmod(0o755)
    payload = base64.b64encode(gzip.compress(json.dumps(given).encode())).decode()
    for name, value in (("PATH", f"{tmp_path}:{os.environ['PATH']}"), ("GITHUB_REPOSITORY", "o/dew"),
                        ("RUNNER_TEMP", str(tmp_path)), ("GITHUB_RUN_ID", "1"),
                        ("INPUT_SHARDS_JSON", payload)):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(shard_task.time, "time", lambda: clock[0])
    ran: dict[int, list[int]] = {number: [] for number in range(6)}

    def step(runner: int, now: float, *, broken: bool = False) -> int | None:
        """What one use of the action does at `now`: the bundle it runs, or none."""
        clock[0] = now
        temp = tmp_path / str(runner)
        temp.mkdir(exist_ok=True)
        monkeypatch.setenv("RUNNER_TEMP", str(temp))
        shard_task.main(["pick", str(runner), "taken-n-"])
        if not (number := capfd.readouterr().out.strip().removeprefix("bundle=")):
            return None
        claim = "" if broken else str(5000 - int(now))
        if claim:
            with artifacts.open("a") as made:
                made.write(f"{now:06}\t{claim}\ttaken-n-{number}\n")
        shard_task.main(["claim", "taken-n-", number, claim])
        told = capfd.readouterr()
        assert (told.out == "first=true\n") or f"taken-n-{number}" in told.err
        if told.out == "first=false\n":
            return None
        ran[int(number)].append(runner)
        return int(number)

    shard_task.main(["pythons"])
    assert capfd.readouterr().out == "3.12\n"
    assert [step(0, 100), step(1, 110), step(0, 500), step(1, 510)] == [0, 1, 3, 4]
    # Its own done, a runner takes one of a runner yet to start, whose own claim on it comes second.
    assert (step(0, 690), step(2, 695)) == (2, None)
    assert (step(1, 700, broken=True), step(0, 705), step(2, 710)) == (None, 5, None)
    assert [step(runner, 720) for runner in range(3)] == [None] * 3
    assert ran == {0: [0], 1: [1], 2: [0], 3: [0], 4: [1], 5: [0]} and step(0, 0) is None
    silent.touch()
    assert step(3, 0) == 3 and ran[3] == [0, 3]


def test_the_programs_a_landed_trains_shards_read_or_added_are_kept_for_the_next(tmp_path: Path) -> None:
    """A CPU class's kept programs (tools/armada/compiled.py) are laid as JAX reads them, and gain those
    each runner's green bundles added and its algebra's derivations, by the steps that leave and fetch them,
    each bundle's own archive: not a red one's between them, though the packing before it was cut short (row
    19754), a host's own readings nor a program a killed test left cut short; none before the bundle's
    verdicts are out, and all of a runner's at once as it ends, so none holds a verdict (row 19763); past
    their size they lose first what no shard has read or written for longest: a program an older train
    compiled and this one read outlives a later one nobody read."""
    compiled = load("compiled", "tools/armada")
    kept, day = tmp_path / ".cache/dew-programs", 86_400 * 10**9
    program = bytes(range(256))
    as_jax_writes = zstandard.compress(program)
    leaving = yaml.safe_load((ROOT / ".github/actions/bundle/action.yml").read_text())["runs"]["steps"]
    running = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())["jobs"]["shards-run"]
    keeping = yaml.safe_load((ROOT / ".github/workflows/gha-compiled.yml").read_text())["jobs"]["keep"]
    holding, packing = (step["run"] for step in leaving if step.get("id") in ("hold", "pack"))
    assert leaving[-1]["run"] == packing and leaving[-2]["with"]["name"].startswith("test-shard-")
    uploading = running["steps"][-1]
    assert uploading["with"]["name"].startswith("compiled-") and uploading["timeout-minutes"] <= 5
    [joining] = [step["run"] for step in keeping["steps"] if " join " in step.get("run", "")]

    def ran(script: str, home: Path, **given: str) -> None:
        subprocess.run(["bash", "-euc", script], check=True, cwd=ROOT if script is joining else home, env={
            **os.environ, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}", "HOME": str(home),
            "RUNNER_TEMP": str(home), **given})

    def written(root: Path, **files: bytes) -> None:
        for name, content in files.items():
            path = root / "python3.12" / name.replace("__", "/").replace("_", "-")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def held() -> set[str]:
        minor = kept / "python3.12"
        return {path.relative_to(minor).as_posix() for path in minor.rglob("*") if path.is_file()}

    written(kept, read_cache=program, unread_cache=program)
    for age, name in enumerate(("read", "unread"), 1):
        os.utime(kept / f"python3.12/{name}-cache", ns=(age * day, age * day))
    for number, added in enumerate((({"first_cache": as_jax_writes}, {"dew_links__host": b"host"}),
                                    ({"second_cache": as_jax_writes}, {"dew_derived__form": b"form",
                                                                       "killed_cache": as_jax_writes[:-8]}))):
        work = tmp_path / f"work-{number}"
        shard = work / ".cache/dew/xla"
        laid(work, {".venv/bin/python": f'#!/bin/sh\nexec "{sys.executable}" "$@"\n',
                    "workflow-tools/compiled.py": (ROOT / "tools/armada/compiled.py").read_text()})
        (work / ".venv/bin/python").chmod(0o755)
        compiled.lay(kept, shard, work / "laid.json")
        read = shard / "python3.12/read-cache"
        assert zstandard.decompress(read.read_bytes()) == program
        os.utime(read, ns=(3 * day, read.stat().st_mtime_ns))  # As a disk that keeps access times has it.
        cut, red = ({f"{name}_cache": as_jax_writes} for name in ("cut", "red"))
        for bundle, (code, programs) in enumerate(((0, added[0]), (None, cut), (1, red), (0, added[1]))):
            ran(holding, work, BUNDLE=str(bundle))
            written(shard, **programs)
            archive = work / f"programs/{bundle}.tar"
            if code is None:  # Green, and killed as it packs.
                laid(work, {f"{archive.relative_to(work).with_suffix('.partial')}": "cut short"})
            else:
                verdicts = json.dumps({"3": {"exit": 0}, "4": {"exit": code}})
                laid(work, {f"bundle-{bundle}/task.json": verdicts})
                ran(packing, work, BUNDLE=str(bundle))
            assert archive.is_file() == (code == 0)
        (left := tmp_path / f"left/{number}").mkdir(parents=True)
        for archive in glob.glob(uploading["with"]["path"].replace("${{ runner.temp }}", str(work))):
            shutil.copy(archive, left)
    whole = 4 * len(program) + len(b"form")
    ran(joining, tmp_path, KEPT_BYTES=str(whole))
    assert held() == {"read-cache", "unread-cache", "first-cache", "second-cache", "dew-derived/form"}
    assert (kept / "python3.12/first-cache").read_bytes() == program
    assert compiled.join(kept, [], whole - 1) == whole - len(program)
    assert held() == {"read-cache", "first-cache", "second-cache", "dew-derived/form"}


GH = """#!{python}
import json, pathlib, sys, zipfile
world, words = json.loads(pathlib.Path({world!r}).read_text()), sys.argv[1:]
if "DELETE" in words:
    with open({deleted!r}, "a") as log:
        print(words[-1].rpartition("/")[2], file=log)
else:
    path, _, query = words[1].removeprefix("repos/o/dew/").partition("?")
    answer = world[path]
    if key := dict(each.split("=") for each in query.split("&") if each).get("key"):
        answer = {{"actions_caches": [each for each in answer if each["key"].startswith(key)]}}
    if path.endswith("/zip"):
        with zipfile.ZipFile(sys.stdout.buffer, "w") as archive:
            archive.writestr("compiled.tar", answer)
    else:
        print(json.dumps([answer] if "--slurp" in words else answer))
"""


def test_programs_come_from_the_landed_commits_own_run_and_replace_only_earlier_landings(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A landed commit's programs are all those its shards left under its whole name, in every run of it,
    stopped or not, as a train takes a stopped run's finished shards (row 19712): never one's that only
    bears its title, another branch's workflow, another account's, another commit's of the same first nine
    digits (row 19604); and never one that has expired. Once kept they replace their class's caches of
    earlier landings and never a later landing's, after which an older one's job adds nothing (row
    19605)."""
    compiled, world, deleted = load("compiled", "tools/armada"), tmp_path / "world.json", tmp_path / "deleted"
    landed, first, second, later = "abcdef012" + "3" * 31, "1" * 40, "2" * 40, "4" * 40
    title = f"train-gha shards {landed[:9]}-shards-"
    ours = {"head_branch": "main", "conclusion": "cancelled", "actor": {"login": "o"}}
    runs = [{**ours, "head_branch": "ci/x"}, {**ours, "actor": {"login": "p"}}, ours, ours, ours]
    left, expired = {0: landed, 1: landed, 2: landed, 3: landed[:9] + "9" * 31, 4: landed}, {22}
    shards = ("compiled-A-1-{}-0", "compiled-A-1-{}-7", "compiled-B-{}-3")
    kept = {1: f"compiled-A-1-{second}", 2: f"compiled-A-1-{first}", 3: f"compiled-A-17-{first}",
            4: f"compiled-B-{later}", 5: f"compiled-B-{first}"}

    def told(caches: dict[int, str]) -> None:
        world.write_text(json.dumps({
            "actions/workflows/train-gha.yml/runs": {"workflow_runs": [
                {**ours, "id": 9, "display_title": "x"},
                *({**run, "id": number, "display_title": f"{title}{number}"}
                  for number, run in enumerate(runs))]},
            **{f"actions/runs/{run}/artifacts": {"artifacts": [{"name": "test-shard-x-0"}, *(
                {"name": name.format(left[run]), "id": 10 * run + at, "expired": 10 * run + at in expired}
                for at, name in enumerate(shards) if run in left and run + at != 2)]} for run in range(5)},
            **{f"actions/artifacts/{archive}/zip": str(archive) for archive in (21, 40)},
            "actions/caches": [{"id": number, "key": key} for number, key in caches.items()],
            **{f"compare/{each}...{landed}": {"status": stands} for each, stands in (
                (first, "ahead"), (second, "ahead"), (landed, "identical"), (later, "behind"))}}))

    def said(*words: str) -> list[str]:
        compiled.main(words)
        return capsys.readouterr().out.split("\n")[:-1]

    (tmp_path / "gh").write_text(GH.format(python=sys.executable, world=str(world), deleted=str(deleted)))
    (tmp_path / "gh").chmod(0o755)
    for name, value in (("PATH", f"{tmp_path}:{os.environ['PATH']}"), ("GITHUB_REPOSITORY", "o/dew"),
                        ("GITHUB_REPOSITORY_OWNER", "o"), ("GITHUB_SHA", landed), ("GITHUB_REF", "main")):
        monkeypatch.setenv(name, value)
    told(kept)
    assert said("find") == [
        'left=[{"class": "A-1", "archives": "21 40 41"}, {"class": "B", "archives": "42"}]']
    # One GitHub lists and does not give is no archive to go without; once it lists it no more, it is.
    with pytest.raises(subprocess.CalledProcessError):
        said("fetch", str(tmp_path / "left"), "21", "41")
    expired.add(41)
    told(kept)
    assert said("fetch", str(tmp_path / "left"), "21", "40", "41") == [
        "::warning::archive 41 went before it was fetched: its programs are compiled again"]
    assert {path.parent.name: path.read_text() for path in tmp_path.glob("left/*/compiled.tar")} == {
        "21": "21", "40": "40"}
    expired.clear()
    assert [said("superseded", each) for each in ("A-1", "B", "C")] == [
        ["superseded=false"], ["superseded=true"], ["superseded=false"]]
    said("replace", "A-1")
    assert not deleted.exists()
    told({**kept, 6: f"compiled-A-1-{landed}", 7: f"compiled-B-{landed}"})
    said("replace", "A-1")
    said("replace", "B")
    assert deleted.read_text().split() == ["1", "2", "5"]
    del left[2], left[4]
    told(kept)
    assert said("find") == ["left=[]"]
