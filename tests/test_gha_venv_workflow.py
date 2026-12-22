"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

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
    the link naming it among it. A Python with no image, or whose image will not mount, is left with nothing
    in its place, to be installed. The mounts are copies here, as a test runs without root."""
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
    laid(repo, {".venv-3.12/bin/tool": "tool", ".venv-3.12/.dew-venv-root": "root"})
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


def test_the_programs_a_landed_trains_shards_read_or_added_are_kept_for_the_next(tmp_path: Path) -> None:
    """A CPU class's kept programs (tools/armada/compiled.py) are laid as JAX reads them, and gain those each
    shard added and its algebra's derivations, not a host's own readings nor a program a killed test left cut
    short; past their size they lose first what no shard has read or written for longest: a program an older
    train compiled and this one read outlives a later one nobody read."""
    compiled = load("compiled", "tools/armada")
    kept, day = tmp_path / "kept", 86_400 * 10**9

    def written(root: Path, **files: bytes) -> None:
        for name, content in files.items():
            path = root / "python3.12" / name.replace("__", "/").replace("_", "-")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def held() -> set[str]:
        minor = kept / "python3.12"
        return {path.relative_to(minor).as_posix() for path in minor.rglob("*") if path.is_file()}

    program = bytes(range(256))
    as_jax_writes = zstandard.compress(program)
    written(kept, read_cache=program, unread_cache=program)
    for age, name in enumerate(("read", "unread"), 1):
        os.utime(kept / f"python3.12/{name}-cache", ns=(age * day, age * day))
    archives = []
    for number, added in enumerate(({"first_cache": as_jax_writes, "dew_links__host": b"host"},
                                    {"second_cache": as_jax_writes, "dew_derived__form": b"form",
                                     "killed_cache": as_jax_writes[:-8]})):
        shard, work = tmp_path / f"shard-{number}", tmp_path / f"work-{number}"
        work.mkdir()
        compiled.lay(kept, shard, work / "held.json")
        written(shard, **added)
        read = shard / "python3.12/read-cache"
        assert zstandard.decompress(read.read_bytes()) == program
        os.utime(read, ns=(3 * day, read.stat().st_mtime_ns))  # As a disk that keeps access times has it.
        for code in (1, 0):  # A red task's shard leaves nothing.
            laid(work, {"verdicts/shard.json": json.dumps({"3": {"exit": 0}, "4": {"exit": code}})})
            compiled.pack(shard, work / "held.json", work / "compiled.tar", work / "verdicts")
            assert (work / "compiled.tar").exists() is (code == 0)
        archives.append(work / "compiled.tar")
    whole = 4 * len(program) + len(b"form")
    assert compiled.join(kept, archives, whole) == whole
    assert held() == {"read-cache", "unread-cache", "first-cache", "second-cache", "dew-derived/form"}
    assert (kept / "python3.12/first-cache").read_bytes() == program
    assert compiled.join(kept, [], whole - 1) == whole - len(program)
    assert held() == {"read-cache", "first-cache", "second-cache", "dew-derived/form"}


GH = """#!{python}
import json, pathlib, sys
world, words = json.loads(pathlib.Path({world!r}).read_text()), sys.argv[1:]
if words[:2] == ["run", "download"]:
    nonce = words[6].removeprefix("gha-receipt-")
    receipt = {{"sha": world["receipts"][words[2]], "nonce": nonce, "gate": "shards"}}
    pathlib.Path(words[8], "receipt.json").write_text(json.dumps(receipt))
elif "DELETE" in words:
    with open({deleted!r}, "a") as log:
        print(words[-1].rpartition("/")[2], file=log)
else:
    path, _, query = words[1].removeprefix("repos/o/dew/").partition("?")
    answer = world[path]
    if key := dict(each.split("=") for each in query.split("&")).get("key"):
        answer = {{"actions_caches": [each for each in answer if each["key"].startswith(key)]}}
    print(json.dumps([answer] if "--slurp" in words else answer))
"""


def test_programs_come_from_the_landed_commits_own_run_and_replace_only_earlier_landings(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """A landed commit's programs are taken from the run whose receipt names it whole, never from one that
    only bears its title: another branch's workflow, another account's, a stopped one, another commit's of
    the same first nine digits (row 19604). Once kept they replace their class's caches of earlier landings
    and never a later landing's, after which an older one's job adds nothing (row 19605)."""
    compiled, world, deleted = load("compiled", "tools/armada"), tmp_path / "world.json", tmp_path / "deleted"
    landed, first, second, later = "abcdef012" + "3" * 31, "1" * 40, "2" * 40, "4" * 40
    title = f"train-gha shards {landed[:9]}-shards-"
    ours = {"head_branch": "main", "conclusion": "success", "actor": {"login": "o"}}
    runs = [{**ours, "head_branch": "ci/x"}, {**ours, "actor": {"login": "p"}},
            {**ours, "conclusion": "cancelled"}, ours, {**ours, "conclusion": "failure"}]
    kept = {1: f"compiled-A-1-{second}", 2: f"compiled-A-1-{first}", 3: f"compiled-A-17-{first}",
            4: f"compiled-B-{later}", 5: f"compiled-B-{first}"}

    def told(caches: dict[int, str]) -> None:
        world.write_text(json.dumps({
            "actions/workflows/train-gha.yml/runs": {"workflow_runs": [
                {**ours, "id": 9, "display_title": "x"},
                *({**run, "id": number, "display_title": f"{title}{number}"}
                  for number, run in enumerate(runs))]},
            "receipts": {**dict.fromkeys("012", landed), "3": landed[:9] + "9" * 31, "4": landed},
            "actions/runs/4/artifacts": {"artifacts": [{"name": name} for name in (
                "compiled-A-1-0", "compiled-A-1-7", "compiled-B-3", "gha-receipt-x")]},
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
    assert said("find") == ["run=4", 'classes=["A-1", "B"]']
    assert [said("superseded", each) for each in ("A-1", "B", "C")] == [
        ["superseded=false"], ["superseded=true"], ["superseded=false"]]
    said("replace", "A-1")
    assert not deleted.exists()
    told({**kept, 6: f"compiled-A-1-{landed}", 7: f"compiled-B-{landed}"})
    said("replace", "A-1")
    said("replace", "B")
    assert deleted.read_text().split() == ["1", "2", "5"]
    runs[4] = {**ours, "conclusion": "cancelled"}
    told(kept)
    assert said("find") == ["run=", "classes=[]"]
