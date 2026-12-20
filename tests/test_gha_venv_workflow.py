"""GitHub Actions prebuilt Python venv cache tests (`.github/workflows/train-gha.yml`): exact-key
per-Python venv restore/save, same-root editable refresh, and clean fallback on misses or relocation."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from test_sync_tree import laid

ROOT = Path(__file__).parents[1]


def _step_by_id(job: dict, step_id: str) -> dict:
    return next(s for s in job["steps"] if s.get("id") == step_id)


def _assert_shard_editable_uses_rust_handoff(
    workflow: dict, tmp_path: Path, install_script: str,
) -> None:
    """Both `shards-run` and `lint-shard` stage the verified Rust handoff BEFORE their install step
    under their real `if` condition and publish the four `DEW_RUST_*`/`CARGO_TARGET_DIR` bindings via
    `GITHUB_ENV`, so both cold venv misses and cached refreshes consume the handoff with zero Cargo."""
    real_so = ROOT / "src/_rime.abi3.so"
    assert real_so.is_file() and real_so.stat().st_size > 0
    repo = tmp_path / "shard-setup-repo"
    plan_home, rtmp = tmp_path / "plan-setup-home", tmp_path / "shard-setup-tmp"
    for d in (plan_home, rtmp):
        d.mkdir()
    cargo_log, built_out = tmp_path / "shard-setup-cargo.log", tmp_path / "shard-setup-built"
    laid(repo, {
        ".python-version": "3.12\n",
        "rust/Cargo.toml": "[workspace]\n",
        "rust/crates/demo/src/lib.rs": "pub fn f() {}\n",
        "rust-toolchain.toml": '[toolchain]\nchannel = "1.90"\n',
        "licenses/highs-LICENSE": "MIT\n",
        "src/demo.py": "VALUE = 1\n",
        "tools/rust_toolchain.sh": (
            'echo "cargo-ran" >> "$CARGO_LOG"\n'
            'if [ "${TRAP_CARGO:-0}" = "1" ]; then exit 99; fi\n'
            'mkdir -p "$CARGO_TARGET_DIR/release"\n'
            f'cp {str(real_so)!r} "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        ),
        "tools/armada/install.sh": (
            '#!/bin/sh\nset -eu\n'
            'for p in $ARMADA_INSTALL_PYTHONS; do\n'
            '  mkdir -p ".venv-$p/bin"\n'
            f'  ln -sf {sys.executable!r} ".venv-$p/bin/python"\n'
            '  DEW_RUST_DESTINATION="$BUILT_OUT" sh tools/build_rust.sh\n'
            'done\n'
        ),
        "tools/armada/followed.py": "def installed():\n    pass\n",
        "tools/fetched_fixtures.py": "pass\n",
    })
    for name in ("build_rust.sh", "sync_tree.py", "rust_inputs.py"):
        shutil.copy(ROOT / "tools" / name, repo / "tools" / name)
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "t"], ["git", "add", "."], ["git", "commit", "-qm", "base"]):
        subprocess.run(cmd, cwd=repo, check=True)

    uv_bin = tmp_path / "shard-uv-bin"
    uv_bin.mkdir()
    # Mirror `setup.py`'s Linux `build_ext` invocation during `uv pip install --no-deps -e .`.
    (uv_bin / "uv").write_text(
        '#!/bin/sh\nset -eu\nDEW_RUST_DESTINATION="$BUILT_OUT" sh tools/build_rust.sh\n',
    )
    (uv_bin / "uv").chmod(0o755)
    cleared = ("CARGO_TARGET_DIR", "DEW_RUST_KEPT", "DEW_RUST_PREBUILT", "DEW_RUST_HOME", "DEW_RUST_READY")
    base_env = {
        **{k: v for k, v in os.environ.items() if k not in cleared},
        "RUNNER_TEMP": str(rtmp), "PATH": f"{uv_bin}:{os.environ['PATH']}",
        "CARGO_LOG": str(cargo_log), "BUILT_OUT": str(built_out),
    }

    # Planner builds in its own separate `plan_home`; each shard starts with an empty `shard_home`.
    plan_pb = tmp_path / "plan-pb"
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=repo, check=True,
                   env={**base_env, "HOME": str(plan_home), "DEW_RUST_PREBUILT": str(plan_pb)})
    real_key = next(plan_pb.glob("*/_rime.abi3.so")).parent.name
    handoff = rtmp / "rust-handoff"
    handoff.mkdir()
    shutil.copy2(real_so, handoff / "_rime.abi3.so")

    for plan_name, shard_name in (("shards-plan", "shards-run"), ("lint-plan", "lint-shard")):
        stage_step = _step_by_id(workflow["jobs"][shard_name], "stage-rust-handoff")
        shard_home = tmp_path / f"{shard_name}-setup-home"
        shard_home.mkdir()
        (handoff / "prebuilt-key").write_text(real_key + "\n")

        def stage_with_actions_if(
            rust_artifact: str, *, _s=stage_step, _p=plan_name, _h=shard_home,
        ) -> dict[str, str]:
            gh_env = rtmp / f"{_p}-github-env"
            gh_env.write_text("")
            env = {**base_env, "HOME": str(_h), "GITHUB_ENV": str(gh_env), "TRAP_CARGO": "1",
                   "ARMADA_INSTALL_PYTHONS": "3.12", "ARMADA_FIXTURES": "skip"}
            cond = str(_s.get("if") or "").strip()
            assert cond == f"needs.{_p}.outputs.rust_artifact == {rust_artifact!r}", (cond, _p)
            subprocess.run(["bash", "-c", _s["run"]], cwd=repo, check=True, env=env)
            env.update(dict(line.split("=", 1) for line in gh_env.read_text().splitlines() if "=" in line))
            return env

        shard_env = stage_with_actions_if("true")
        for hit_312 in ("", "true"):
            cargo_log.write_text("")
            shutil.rmtree(built_out, ignore_errors=True)
            subprocess.run(["bash", "-c", install_script], cwd=repo, check=True,
                           env={**shard_env, "HIT_312": hit_312})
            assert cargo_log.read_text() == ""
            assert (built_out / "_rime.abi3.so").read_bytes() == real_so.read_bytes()

        # Wrong handoff key fails closed during shard environment setup without invoking Cargo.
        (handoff / "prebuilt-key").write_text("0" * 32 + "\n")
        bad_env = stage_with_actions_if("true")
        cargo_log.write_text("")
        bad = subprocess.run(["bash", "-c", install_script], cwd=repo, capture_output=True, text=True,
                             env={**bad_env, "HIT_312": "true"})
        assert bad.returncode != 0 and cargo_log.read_text() == ""


def test_train_gha_prebuilt_venv_cache_install(tmp_path: Path) -> None:
    """`warm-cache`, `lint-shard`, and `shards-run` share exact-key per-Python prebuilt venv caches
    (no prefix `restore-keys`) and one install script that skips `install.sh` on exact same-root hits,
    re-installs editable Dew + `followed.py` + checked-hash bytecode, and cleanly rebuilds on misses or
    relocated workspaces."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())
    on_block = workflow.get("on") or workflow.get(True)
    push_paths = on_block["push"]["paths"]
    for rel in ("tools/armada/install.sh", "tools/install_environment.sh", "tools/armada/followed.py"):
        assert rel in push_paths, rel

    warm, lint, shards = (workflow["jobs"][k] for k in ("warm-cache", "lint-shard", "shards-run"))
    for step_id in ("restore-venv-312", "restore-venv-314"):
        ref = _step_by_id(warm, step_id)["with"]
        assert "restore-keys" not in ref, (step_id, ref)
        for job in (lint, shards):
            assert _step_by_id(job, step_id)["with"] == ref
    install_script = next(
        s["run"] for s in warm["steps"] if s.get("name") == "Populate trusted main caches"
    )
    assert next(s["run"] for s in lint["steps"] if s.get("name") == "Install locked CPU environment") == (
        install_script
    )
    assert next(
        s["run"] for s in shards["steps"] if s.get("name") == "Install locked CPU environments for shard"
    ) == install_script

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
    _assert_shard_editable_uses_rust_handoff(workflow, tmp_path, install_script)
