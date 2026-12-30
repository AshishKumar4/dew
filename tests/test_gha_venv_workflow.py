"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

import base64
import datetime
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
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

    def beside_dew(events: list[str]) -> list[str]:
        """The events but those that install Dew into the restored 3.12 again, which are among them."""
        rest = [event for event in events if not event.startswith(f"uv {repo / '.venv-3.12'} ")]
        assert len(rest) < len(events), events
        return rest

    # 1. Cold miss builds 3.12 via install.sh, stamps root metadata, links .venv, and fetches absent.
    assert run_install("3.12", "absent") == ["install:3.12:skip", "fixtures:fetch --absent"]
    assert (repo / ".venv-3.12/.dew-venv-root").read_text() == f"{repo}\n{home}\n"
    assert (repo / ".venv").is_symlink() and os.readlink(repo / ".venv") == ".venv-3.12"

    # 2. Exact same-root hit skips install.sh, reinstalls editable Dew + followed + checked-hash pyc.
    shutil.rmtree(repo / "src/__pycache__", ignore_errors=True)
    hit_events = run_install("3.12", "skip", hit_312="true")
    assert beside_dew(hit_events) == ["followed"]
    assert list((repo / "src/__pycache__").glob("demo.*.pyc"))

    # 3. Relocated workspace (stale root) wipes stale venv and rebuilds via install.sh.
    (repo / ".venv-3.12/stale-marker").write_text("old\n")
    (repo / ".venv-3.12/.dew-venv-root").write_text("/other/workspace\n/other/home\n")
    assert run_install("3.12", "skip", hit_312="true") == ["install:3.12:skip"]
    assert not (repo / ".venv-3.12/stale-marker").exists()

    # 4. Mixed shard (3.12 hit, 3.14 miss): install.sh runs only for 3.14; 3.12 takes fast editable path.
    assert beside_dew(run_install("3.12 3.14", "absent", hit_312="true", hit_314="")) == [
        "install:3.14:skip", "followed", "fixtures:fetch --absent"]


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
    assert run("Mount", "3.12 3.13 3.14")  # Said, as is every environment left to be installed.
    assert held() == installed
    assert [path.name for path in repo.iterdir()] == [".venv-3.12"]
    laid(repo, {".venv-3.12/.dew-venv-root": f"{tmp_path}\n{home}\n"})
    (home / ".cache/dew-env/3.12.sqfs").unlink()
    run("Make", "3.12")
    for mounted in (repo / ".venv-3.12", pythons, tmp_path / "temp"):
        shutil.rmtree(mounted)
    assert run("Mount", "3.12")
    assert held() == {}


def said_at(seconds: float) -> str:
    """The time `seconds` from the epoch, as GitHub says it."""
    return f"{datetime.datetime.fromtimestamp(seconds, datetime.UTC):%Y-%m-%dT%H:%M:%SZ}"


def test_each_bundle_is_run_by_one_runner_that_ends_it_in_time_and_the_rest_by_none(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]) -> None:
    """Runners take a train's bundles by the steps of .github/actions/bundle, each its own and then the
    others', until none is left that ends in time: a bundle left over is one no runner could have ended, and
    a runner that starts late takes none; no two run one, though GitHub takes a second claim on it as it took
    the first, its id often the lower; and one that could not be made is said, and left for the next. Where
    GitHub lists nothing no bundle is lost: a second claim runs it again."""
    shard_task, clock = load("shard_task", "tools/armada"), [0.0]
    artifacts, silent = tmp_path / "artifacts", tmp_path / "silent"
    artifacts.touch()
    seconds = dict(enumerate((400, 400, 300, 200, 200, 100)))
    given = {"mainline": "", "ends": 1000, "runners": 3, "shards": [
        {"id": number, "seconds": took, "tasks": [{"idx": number, "python": "3.12"}]}
        for number, took in seconds.items()]}
    # The initial eligibility check has only the workflow payload and a runner clock.
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())
    setup = [step if step.get("id") == "room" else
             {"if": step.get("if", ""), "run": "echo reached >> setup"}
             for step in workflow["jobs"]["shards-run"]["steps"] if "contains(" not in step.get("if", "")]
    for left in (0, 250):
        window = {**given, "ends": time.time() + left}
        runner = tmp_path / f"window-{left}"
        runner.mkdir()
        acted(setup, {}, runner, {
            "PATH": os.environ["PATH"],
            "INPUT_SHARDS_JSON": base64.b64encode(gzip.compress(json.dumps(window).encode())).decode()})
        assert (runner / "setup").exists() == (left > 0)
    # `gh api --paginate URL ...`: every artifact, or those of the name asked for; no JAX release is built.
    (tmp_path / "gh").write_text(
        f'#!/bin/sh\n[ ! -e "{silent}" ] || exit 1\ncase "$3" in\n--jq);;\n'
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
                made.write(f"{said_at(now)}\t{claim}\ttaken-n-{number}\n")
        shard_task.main(["claim", "taken-n-", number, claim])
        told = capfd.readouterr()
        assert (told.out == "first=true\n") or f"taken-n-{number}" in told.err
        if told.out == "first=false\n":
            return None
        ran[int(number)].append(runner)
        return int(number)

    # A run of other runners than its bundles were cut for ends before it takes one.
    for numbers in ([], [0], [0, 1, 2, 3]):
        monkeypatch.setenv("INPUT_RUNNERS", json.dumps(numbers))
        with pytest.raises(SystemExit):
            shard_task.main(["pythons"])
    monkeypatch.setenv("INPUT_RUNNERS", "[0, 1, 2]")
    shard_task.main(["pythons"])
    assert capfd.readouterr().out == "3.12\n"
    # Each runner takes one as it is free and tries once more where it got none; a claim past 500 s cannot be
    # made, and the third runner starts too late for any.
    free, tries, broken, left = {0: 100, 1: 110, 2: 910}, dict.fromkeys(range(3), 2), 1, {}
    while free:
        runner = min(free, key=lambda each: free[each])
        now, lost = free[runner], broken and free[runner] >= 500
        broken -= bool(lost)
        if (number := step(runner, now, broken=bool(lost))) is not None:
            free[runner] += seconds[number]
            assert free[runner] <= 1000
            continue
        tries[runner] -= 1
        free[runner] += 5
        if not tries[runner]:
            left[runner] = free.pop(runner)
    assert not broken and max(map(len, ran.values())) == 1
    assert not any(2 in runners for runners in ran.values())
    assert sum(map(bool, ran.values())) >= 5
    assert all(now + seconds[number] > 1000 for number in ran if not ran[number] for now in left.values())
    silent.touch()
    taken = step(6, 0)
    assert taken is not None and len(ran[taken]) == 2


@pytest.mark.parametrize(("release", "owner", "claimed", "seconds", "takes"), [
    ("9", (100, 1), {1: 151}, {}, None),
    ("", (100, 1), {1: 151}, {}, 3),
    ("9", None, {1: 151}, {}, 3),
    ("9", (100, 0), {1: 151}, {}, 3),
    ("9", (100, 1), {5: 191}, {5: 650, 1: 100, 3: 100}, 1),
    ("9", (100, 1), {1: 101}, {1: 650, 3: 100}, None),
    ("9", (100, 1), {1: 101, 3: 199}, {1: 702, 3: 600, 5: 150}, 5),
    ("9", (100, 1), {}, {1: 702, 3: 100}, 3),
    ("9", (100, 2), {1: 151}, {}, 3),
    ("9", (-1800, 1), {1: 151}, {}, 3),
], ids=["waits", "none waits", "its owner ended", "its owner is starting, one of its own taken",
        "its owner is late", "its owner's turn was at one another took",
        "its owner is at its second, the first another's and too long as it picked",
        "its owner may be at one that nobody else could end now", "its owner's claim on it failed",
        "its owner's job ends first"])
def test_a_runner_done_with_its_own_leaves_another_its_bundle_and_a_waiting_release_the_machine(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], release: str,
        owner: tuple[float, int] | None, claimed: dict[int, float], seconds: dict[int, float],
        takes: int | None) -> None:
    """While a job of a JAX release waits for a runner, one that has run its own bundles takes no other's that
    the runner it was cut for is certain to take and to end in time, by the turns that one has begun: whoever
    claimed its bundles, it may still be starting, or at the longest of them; it takes one that nobody would,
    and any where no release waits. Runner 1's are 1 and 3, of 100 s each where not said; it is 200 s, and the
    train's time ends at 900."""
    shard_task = load("shard_task", "tools/armada")
    bundles = {0: 100, **(seconds or {1: 100, 3: 100})}
    given = {"ends": 900, "runners": 2,
             "shards": [{"id": number, "seconds": took, "tasks": []} for number, took in bundles.items()]}
    working = {0: (100, 2), **({1: owner} if owner else {})}
    laid(tmp_path / "said", {
        "artifacts": "".join(f"{said_at(at)}\t{number}\ttaken-n-{number}\n"
                             for number, at in {0: 121, **claimed}.items()),
        "releases": "7\n", "waiting": release and f"{release}\n",
        "runners": "".join(f"shards-run ({number})\t{said_at(began)}\t10\t{begun}\n"
                           for number, (began, begun) in working.items())})
    laid(tmp_path, {"gh": f"""#!/bin/sh
cd "{tmp_path / 'said'}"
case "$*" in
*/jax/actions/workflows/build-plugin.yml/runs*) cat releases ;;
*/jax/actions/runs/7/jobs*) cat waiting ;;
*/o/dew/actions/runs/1/jobs*) cat runners ;;
*/o/dew/actions/runs/1/artifacts*) cat artifacts ;;
*) exit 1 ;;
esac
"""})
    (tmp_path / "gh").chmod(0o755)
    payload = base64.b64encode(gzip.compress(json.dumps(given).encode())).decode()
    for name, value in (("PATH", f"{tmp_path}:{os.environ['PATH']}"), ("GITHUB_REPOSITORY", "o/dew"),
                        ("RUNNER_TEMP", str(tmp_path)), ("GITHUB_RUN_ID", "1"), ("GITHUB_JOB", "shards-run"),
                        ("INPUT_SHARDS_JSON", payload), ("JOB_MINUTES", "35")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(shard_task.time, "time", lambda: 200.0)
    laid(tmp_path, {"asked.json": "[0]"})
    shard_task.main(["pick", "0", "taken-n-"])
    assert capfd.readouterr().out == f"bundle={'' if takes is None else takes}\n"


def acted(steps: list[dict], given: dict[str, str], temp: Path, env: dict[str, str]) -> dict[str, dict]:
    """A composite action's `steps` as GitHub's runner takes them, `given` its inputs: each whose `if` holds,
    one that fails ending the action unless it may, its uploads the files each `path` then names, by artifact.
    An upload's id is the count of those before it."""
    done, failed, sent = {}, False, {}

    def said(text: str) -> str:
        return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lambda found: str(value(found[1])), text)

    def value(expression: str) -> object:
        words = re.sub(r"'[^']*'|[\w.-]+(?:\(\))?|&&", lambda found: {"&&": " and ", "always()": "True"}.get(
            found[0], found[0] if found[0][0] == "'" else repr(known.get(found[0], ""))), expression)
        return eval(words)

    for step in steps:
        known = {"runner.temp": str(temp), "github.token": "t",
                 **{f"inputs.{name}": text for name, text in given.items()},
                 **{f"steps.{name}.{part}": text for name, told in done.items()
                    for part, text in told.items()}}
        condition = step.get("if", "")
        if (failed and "always()" not in condition) or (condition and not value(condition)):
            continue
        output = temp / "output"
        output.write_text("")
        if step.get("uses"):
            name = said(step["with"]["name"])
            sent[name] = {path: Path(path).read_text() for path in glob.glob(said(step["with"]["path"]))}
            output.write_text(f"artifact-id={len(sent)}\n")
            code = 0
        else:
            code = subprocess.run(["bash", "-euc", step["run"]], cwd=temp, check=False, env={
                **env, "GITHUB_OUTPUT": str(output), "SENT": " ".join(sent),
                **{name: said(text) for name, text in step.get("env", {}).items()}}).returncode
        failed |= bool(code) and not step.get("continue-on-error")
        done[step.get("id", "")] = {"outcome": "failure" if code else "success", **{
            f"outputs.{name}": text for name, _, text in (
                line.partition("=") for line in output.read_text().splitlines())}}
    return sent


@pytest.mark.parametrize("tests", ["green", "red"])
def test_a_bundles_verdicts_are_out_before_its_programs_are_packed_whatever_became_of_either(
        tmp_path: Path, tests: str) -> None:
    """The steps of .github/actions/bundle, taken as GitHub takes them, leave the verdicts of the bundle a
    runner claimed first, its tests red or green, before it packs their programs, which may fail or be
    cut short; a runner that was given none, or whose claim came second, leaves none. A bundle that fails
    whole, as one whose verdicts could not leave does, costs the runner none of its next."""
    steps = yaml.safe_load((ROOT / ".github/actions/bundle/action.yml").read_text())["runs"]["steps"]
    laid(tmp_path, {
        "workflow-tools/shard_task.py": (
            "import os, pathlib, sys\ntemp = pathlib.Path(os.environ['RUNNER_TEMP'])\nmatch sys.argv[1]:\n"
            "    case 'pick':\n        (temp / 'asked.json').write_text('{}')\n"
            "        print('bundle=' + os.environ['GIVEN'])\n"
            "    case 'claim':\n        print('first=' + os.environ['FIRST'])\n"
            "    case 'run':\n        (out := temp / f'bundle-{sys.argv[2]}').mkdir()\n"
            "        (out / 'task.json').write_text('verdict')\n"
            "        sys.exit(os.environ['TESTS'] == 'red')\n"),
        "workflow-tools/compiled.py": (
            "import os, pathlib, sys\nif sys.argv[1] == 'pack':\n"
            "    pathlib.Path(os.environ['RUNNER_TEMP'], 'packed-after').write_text(os.environ['SENT'])\n"
            "    sys.exit('cut short')\n"),
        ".venv/bin/python": f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'})
    (tmp_path / ".venv/bin/python").chmod(0o755)
    env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "HOME": str(tmp_path), "TESTS": tests}

    def sent(bundle: str, first: str) -> dict[str, list[str]]:
        given = {"nonce": "n", "runner": "0", "class": "A"}
        return {name: sorted(files.values()) for name, files in acted(
            steps, given, tmp_path, {**env, "GIVEN": bundle, "FIRST": first}).items() if name != "taken-n-4"}

    assert sent("", "true") == sent("4", "false") == {}
    assert sent("4", "true") == {"test-shard-n-4": ["verdict"]}
    assert "test-shard-n-4" in (tmp_path / "packed-after").read_text()
    turns = [{**step, "uses": None, "run": "echo turn >> turns; exit 1"} for step in yaml.safe_load(
        (ROOT / ".github/workflows/train-gha.yml").read_text())["jobs"]["shards-run"]["steps"]
        if step.get("uses", "").endswith("/actions/bundle")]
    acted(turns, {}, tmp_path, env)
    assert len((tmp_path / "turns").read_text().split()) == len(turns) > 1


def test_the_programs_a_landed_trains_shards_read_or_added_are_kept_for_the_next(tmp_path: Path) -> None:
    """A target's kept programs (tools/armada/compiled.py) are laid as JAX reads them, and gain those
    each runner's green bundles added and its algebra's derivations, by the steps that leave and fetch them,
    each bundle's own archive: not a red one's between them, though the packing before it was cut short (row
    19754), a host's own readings nor a program a killed test left cut short; past their size they lose
    first what no shard has read or written for longest: a program an older train compiled and this one read
    outlives a later one nobody read. The step that names a runner's target names it by what its tests compile
    for: alike each time, and apart where that is another instruction set."""
    compiled = load("compiled", "tools/armada")
    kept, day = tmp_path / ".cache/dew-programs", 86_400 * 10**9
    as_jax_writes = zstandard.compress(bytes(range(256)))
    leaving = yaml.safe_load((ROOT / ".github/actions/bundle/action.yml").read_text())["runs"]["steps"]
    running = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())["jobs"]["shards-run"]
    keeping = yaml.safe_load((ROOT / ".github/workflows/gha-compiled.yml").read_text())["jobs"]["keep"]
    holding, packing = (step["run"] for step in leaving if step.get("id") in ("hold", "pack"))
    [uploading] = [step for step in running["steps"]
                   if step.get("with", {}).get("name", "").startswith("compiled-")]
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

    written(kept, read_cache=as_jax_writes, unread_cache=as_jax_writes)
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
        compiled.lay(shutil.copytree(kept, work / "restored"), shard, work / "laid.json")
        read = shard / "python3.12/read-cache"
        assert read.read_bytes() == as_jax_writes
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
    [naming] = [step["run"] for step in running["steps"] if step.get("id") == "compiled-for"]
    work = tmp_path / "work-0"
    for name in ("src", "tests"):
        (work / name).symlink_to(ROOT / name)
    for isa in ("AVX2", "AVX2", "AVX"):
        ran(naming, work, GITHUB_OUTPUT=str(work / "named"), XLA_FLAGS=f"--xla_cpu_max_isa={isa}")
    first, again, narrower = (work / "named").read_text().split()
    assert first == again != narrower
    whole = 4 * len(as_jax_writes) + len(b"form")
    ran(joining, tmp_path, KEPT_BYTES=str(whole))
    assert held() == {"read-cache", "unread-cache", "first-cache", "second-cache", "dew-derived/form"}
    assert (kept / "python3.12/first-cache").read_bytes() == as_jax_writes
    assert compiled.join(kept, [], whole - 1) == whole - len(as_jax_writes)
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
    digits (row 19604); and never one that has expired. Once kept they replace their target's caches of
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

    def found() -> dict[str, list[str]]:
        [line] = said("find")
        return {each["target"]: each["archives"].split() for each in json.loads(line.partition("=")[2])}

    told(kept)
    assert found() == {"A-1": ["21", "40", "41"], "B": ["42"]}
    # One GitHub lists and does not give is no archive to go without; once it lists it no more, it is.
    with pytest.raises(subprocess.CalledProcessError):
        said("fetch", str(tmp_path / "left"), "21", "41")
    expired.add(41)
    told(kept)
    assert said("fetch", str(tmp_path / "left"), "21", "40", "41")  # Said of 41.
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
    assert found() == {}


def test_a_lint_shards_gates_run_beside_each_other_and_each_answers(tmp_path: Path) -> None:
    """The lint shard's step runs its gates at once (each of two here waits until the other has begun) and
    keeps each one's exit and output, in the shard's order, the job red where one is. A dispatch that names no
    jobs runs every gate."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())
    steps = workflow["jobs"]["lint-shard"]["steps"]
    [script] = [step["run"] for step in steps if step.get("name") == "Run shard gates"]
    laid(tmp_path, {".python-version": "3.12\n", "tools/check.sh": (
        '[ "$1" = --list ] && printf "one\\ntwo\\ncollect-3.14\\n" && exit\n'
        'touch "$2.began"\n'
        'for _ in $(seq 100); do [ -e one.began ] && [ -e two.began ] && break; sleep 0.1; done\n'
        '[ -e one.began ] && [ -e two.began ] || exit 9\n'
        'echo "$2 read $BASE"; [ "$2" = one ] || exit 3\n')})
    every, *_ = json.loads(workflow[True]["workflow_dispatch"]["inputs"]["lint_shards"]["default"])
    common = {**os.environ, "RUNNER_TEMP": str(tmp_path), "INPUT_BASE": "abc", "INPUT_LINT_SCOPE": "",
              "SHARD_PYTHON": ""}
    for name, gates in (("pair", ["one", "two"]), (every["name"], every["gates"])):
        env = {**common, "SHARD_NAME": name, "SHARD_GATES_JSON": json.dumps(gates)}
        assert subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env).returncode == 1
        kept = json.loads((tmp_path / f"shard-out/{name}.json").read_text())
        assert [(each["gate"], each["exit"], each["tail"]) for each in kept] == [
            ("one", 0, "one read abc"), ("two", 3, "two read abc")]
    green = {**common, "SHARD_NAME": "one", "SHARD_GATES_JSON": '["one"]'}  # The other has begun already.
    assert subprocess.run(["bash", "-c", script], cwd=tmp_path, env=green).returncode == 0


def test_a_lint_shard_holds_what_each_commit_changed_before_its_gates_begin(tmp_path: Path) -> None:
    """The checkout comes with its own tree's blobs alone, and a gate reads the commits since the base one by
    one: all they changed is there before the gates run, so none asks GitHub, which is gone here by then."""
    def git(where: Path, *arguments: str) -> str:
        named = "git", "-c", "user.name=t", "-c", "user.email=t@example.com"
        return subprocess.run([*named, *arguments], cwd=where, check=True, capture_output=True,
                              text=True).stdout.strip()

    def committed(name: str, text: str) -> str:
        laid(source, {name: text})
        git(source, "add", "-A")
        git(source, "commit", "-qm", text)
        return git(source, "rev-parse", "HEAD")

    source, checkout = tmp_path / "source", tmp_path / "checkout"
    source.mkdir()
    git(source, "init", "-q", "-b", "main")
    for allowed in ("allowFilter", "allowAnySHA1InWant"):
        git(source, "config", f"uploadpack.{allowed}", "true")
    committed("a.txt", "a, before the base")
    laid(source, {"b.txt": "b"})
    base = committed("a.txt", "a")
    git(source, "checkout", "-qb", "head")
    for text in ("a, once", "a, twice"):
        committed("a.txt", text)
    git(source, "checkout", "-q", "main")
    committed("b.txt", "b, once")
    committed("b.txt", "b, twice")
    git(source, "merge", "-q", "--no-edit", "head")
    head = committed("a.txt", "a, thrice")
    git(tmp_path, "clone", "-q", "--filter=blob:none", f"file://{source}", str(checkout))
    jobs = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())["jobs"]
    steps = jobs["lint-shard"]["steps"]
    [script] = [step["run"] for step in steps if step.get("name") == "Verify exact commit"]
    subprocess.run(["bash", "-c", script], cwd=checkout, check=True,
                   env={**os.environ, "INPUT_SHA": head, "INPUT_BASE": base})
    source.rename(tmp_path / "gone")
    commits = git(checkout, "rev-list", f"{base}..HEAD").split()
    assert len(commits) == 6 and all(git(checkout, "diff", f"{commit}~1..{commit}") for commit in commits)
