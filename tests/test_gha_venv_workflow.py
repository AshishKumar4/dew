"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

import base64
import glob
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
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
    assert len(ran[step(6, 0)]) == 2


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
        if "uses" in step:
            name = said(step["with"]["name"])
            sent[name] = {path: Path(path).read_text() for path in glob.glob(said(step["with"]["path"]))}
            output.write_text(f"artifact-id={len(sent)}\n")
            code = 0
        else:
            code = subprocess.run(["bash", "-euc", step["run"]], cwd=temp, check=False, env={
                **env, "GITHUB_OUTPUT": str(output),
                **{name: said(text) for name, text in step.get("env", {}).items()}}).returncode
        failed |= bool(code) and not step.get("continue-on-error")
        done[step.get("id", "")] = {"outcome": "failure" if code else "success", **{
            f"outputs.{name}": text for name, _, text in (
                line.partition("=") for line in output.read_text().splitlines())}}
    return sent


@pytest.mark.parametrize("tests", ["green", "red"])
def test_a_bundles_verdicts_leave_the_runner_that_claimed_it_first_red_or_green(
        tmp_path: Path, tests: str) -> None:
    """The steps of .github/actions/bundle, taken as GitHub takes them, leave the verdicts of the bundle a
    runner claimed first, its tests red or green; a runner that was given none, or whose claim came second,
    leaves none."""
    steps = yaml.safe_load((ROOT / ".github/actions/bundle/action.yml").read_text())["runs"]["steps"]
    laid(tmp_path, {
        "workflow-tools/shard_task.py": (
            "import os, pathlib, sys\ntemp = pathlib.Path(os.environ['RUNNER_TEMP'])\nmatch sys.argv[1]:\n"
            "    case 'pick':\n        (temp / 'asked.json').write_text('{}')\n"
            "        print('bundle=' + os.environ['GIVEN'])\n"
            "    case 'claim':\n        print('first=' + os.environ['FIRST'])\n"
            "    case 'run':\n        (out := temp / f'bundle-{sys.argv[2]}').mkdir()\n"
            "        (out / 'task.json').write_text('verdict')\n"
            "        sys.exit(os.environ['TESTS'] == 'red')\n")})
    env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "HOME": str(tmp_path), "TESTS": tests}

    def sent(bundle: str, first: str) -> dict[str, list[str]]:
        given = {"nonce": "n", "runner": "0", "class": "A"}
        return {name: sorted(files.values()) for name, files in acted(
            steps, given, tmp_path, {**env, "GIVEN": bundle, "FIRST": first}).items() if name != "taken-n-4"}

    assert sent("", "true") == sent("4", "false") == {}
    assert sent("4", "true") == {"test-shard-n-4": ["verdict"]}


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
    every, collection = json.loads(workflow[True]["workflow_dispatch"]["inputs"]["lint_shards"]["default"])
    assert collection["gates"] == ["collect-3.14"]
    for name, gates in (("pair", ["one", "two"]), (every["name"], every["gates"])):
        env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "INPUT_BASE": "abc", "INPUT_LINT_SCOPE": "",
               "SHARD_NAME": name, "SHARD_GATES_JSON": json.dumps(gates), "SHARD_PYTHON": ""}
        assert subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env).returncode == 1
        kept = json.loads((tmp_path / f"shard-out/{name}.json").read_text())
        assert [(each["gate"], each["exit"], each["tail"]) for each in kept] == [
            ("one", 0, "one read abc"), ("two", 3, "two read abc")]
    green = {**env, "SHARD_GATES_JSON": '["one"]'}  # The other has begun already.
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
