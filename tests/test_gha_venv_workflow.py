"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): cold miss,
exact same-root editable refresh, relocated-workspace rebuild, and mixed hit/miss shard behavior."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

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
