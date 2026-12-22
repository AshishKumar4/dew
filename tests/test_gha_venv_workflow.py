"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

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
        compiled.pack(shard, work / "held.json", work / "compiled.tar")
        archives.append(work / "compiled.tar")
    whole = 4 * len(program) + len(b"form")
    assert compiled.join(kept, archives, whole) == whole
    assert held() == {"read-cache", "unread-cache", "first-cache", "second-cache", "dew-derived/form"}
    assert (kept / "python3.12/first-cache").read_bytes() == program
    assert compiled.join(kept, [], whole - 1) == whole - len(program)
    assert held() == {"read-cache", "first-cache", "second-cache", "dew-derived/form"}
