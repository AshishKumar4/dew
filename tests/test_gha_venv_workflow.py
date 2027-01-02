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
import time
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
    taken = step(6, 0)
    assert taken is not None and len(ran[taken]) == 2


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
