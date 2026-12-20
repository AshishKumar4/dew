"""GitHub Actions Rust handoff, corrupt-cache ingress, missing-transfer receipt, and shard verdict
durability tests (`.github/workflows/train-gha.yml` and `tools/armada/shard_task.py`)."""

import base64
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml
from test_sync_tree import laid

ROOT = Path(__file__).parents[1]
TOOLS = ROOT / "tools"


def _step_by_id(job: dict, step_id: str) -> dict:
    return next(s for s in job["steps"] if s.get("id") == step_id)


def _step_by_name(job: dict, name: str) -> dict:
    return next(s for s in job["steps"] if s.get("name") == name)


def _git_commit(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", msg], cwd=repo, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _parse_gh_out(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def _run_plan_steps(
    workflow: dict, repo: Path, env: dict[str, str], *, plan_job_name: str = "shards-plan",
) -> dict[str, str]:
    """Run the real `verify-rust` -> `rust-build` -> `rust` handoff scripts directly."""
    plan_job = workflow["jobs"][plan_job_name]
    verify_out = Path(env["RUNNER_TEMP"]) / "verify-rust.out"
    build_out = Path(env["RUNNER_TEMP"]) / "rust-build.out"
    stage_out = Path(env["GITHUB_OUTPUT"])
    for p in (verify_out, build_out, stage_out):
        p.write_text("")
    subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "verify-rust")["run"]],
        cwd=repo, check=True, env={**env, "GITHUB_OUTPUT": str(verify_out)},
    )
    merged = _parse_gh_out(verify_out)
    subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "rust-build")["run"]],
        cwd=repo, check=True, env={**env, "GITHUB_OUTPUT": str(build_out)},
    )
    b_out = _parse_gh_out(build_out)
    subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "rust")["run"]],
        cwd=repo, check=True,
        env={
            **env, "GITHUB_OUTPUT": str(stage_out),
            "BUILT_PREBUILT": b_out.get("prebuilt", ""),
            "BUILT_KEY": b_out.get("key", ""),
            "RUST_REJECTED": merged.get("rejected", ""),
        },
    )
    merged.update(_parse_gh_out(stage_out))
    return merged


def _run_finalize_receipt(
    workflow: dict, tmp_path: Path, tag: str, plan_out: dict[str, str], *,
    expected: list[int] | None = None, download_outcome: str = "success",
    shard_tasks: dict | None = None, shard_tar: bytes | None = None,
    shard_tar_name: str = "shard-0-artifacts.tar.gz",
) -> dict:
    fin_step = _step_by_name(workflow["jobs"]["shards-finalize"], "Assemble shards receipt")
    rtmp = tmp_path / f"fin-{tag}"
    shards_dir = rtmp / "shards"
    shards_dir.mkdir(parents=True)
    if shard_tasks is not None:
        (shards_dir / "shard-0.json").write_text(json.dumps(shard_tasks))
    if shard_tar is not None:
        (shards_dir / shard_tar_name).write_bytes(shard_tar)
    env = {
        **os.environ, "RUNNER_TEMP": str(rtmp), "INPUT_SHA": "a" * 40, "INPUT_BASE": "b" * 40,
        "INPUT_NONCE": f"nonce-{tag}", "EXPECTED_JSON": json.dumps(expected if expected is not None else [0]),
        "DOWNLOAD_OUTCOME": download_outcome,
        "RUST_SOURCE": plan_out.get("source", ""), "RUST_REJECTED": plan_out.get("rejected", ""),
    }
    subprocess.run(["bash", "-c", fin_step["run"]], check=True, env=env)
    if shard_tar is not None and download_outcome == "success":
        assert (rtmp / "receipt" / shard_tar_name).read_bytes() == shard_tar
    return json.loads((rtmp / "receipt/receipt.json").read_text())


def _assert_capabilities_parser(tmp_path: Path) -> None:
    """Pinned-blob capability parser accepts only regular Git blobs and integer opt-ins."""
    spec = importlib.util.spec_from_file_location("armada_caps", TOOLS / "armada/capabilities.py")
    assert spec is not None and spec.loader is not None
    caps_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(caps_mod)
    cap_repo = tmp_path / "caps-repo"
    cap_repo.mkdir()
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=cap_repo, check=True)

    def commit_cap(content: str | None, *, symlink_to: Path | None = None) -> str:
        target = cap_repo / "tools/armada/capabilities.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        if symlink_to is not None:
            target.symlink_to(symlink_to)
        elif content is not None:
            target.write_text(content)
        else:
            (cap_repo / "README").write_text("base\n")
        return _git_commit(cap_repo, "cap")

    assert not caps_mod.gang_rust_ready(cap_repo, commit_cap(None))
    assert not caps_mod.gang_rust_ready(cap_repo, commit_cap("{}"))
    assert caps_mod.gang_rust_ready(cap_repo, commit_cap('{"gang_rust_ready": 1}'))
    assert not caps_mod.gang_rust_ready(cap_repo, commit_cap('{"gang_rust_ready": 2}'))
    host_file = tmp_path / "host-caps.json"
    host_file.write_text('{"gang_rust_ready": 1}\n')
    for bad in ('{"gang_rust_ready": 1.0}', '{"gang_rust_ready": true}', "{bad", None):
        with pytest.raises(ValueError):
            caps_mod.gang_rust_ready(
                cap_repo, commit_cap(bad, symlink_to=host_file if bad is None else None),
            )


def _make_durability_repo(tmp_path: Path) -> tuple[Path, Path, str]:
    """Create a minimal git repo and shard runner tmp dir for `_assert_shard_verdict_durability`.
    Nested under `task-291` so outer shard paths sharing a `task-2` prefix never confuse worktree matching."""
    outer = tmp_path / "task-291"
    repo = outer / "durability-repo"
    rtmp = outer / "durability-tmp"
    rtmp.mkdir(parents=True)
    shard_json = rtmp / "shard-out/shard-0.json"
    task1_tar = rtmp / "shard-out/shard-0-task-1-artifacts.tar.gz"
    laid(repo, {
        "tools/armada/ci.py": (
            "import json, os, pathlib, sys, tarfile, time\n"
            "args = dict(a[2:].split('=', 1) for a in sys.argv[2:] if a.startswith('--') and '=' in a)\n"
            "tests = args['tests']\n"
            "out = pathlib.Path(args['out'])\n"
            "if tests == 'tests/test_red.py':\n"
            "    art = pathlib.Path(os.environ['ARMADA_ARTIFACTS']) / 'diag.txt'\n"
            "    art.write_text('red-evidence')\n"
            "    out.write_text(json.dumps({'rows': [{'name': '3.12:tests/test_red.py', 'exitCode': 1, "
            "'tests': ['tests/test_red.py::t'], 'skipped': [], 'artifacts': ['diag.txt']}]}))\n"
            "    raise SystemExit(3)\n"
            "if tests == 'tests/test_ok.py':\n"
            f"    verdict = pathlib.Path({str(shard_json)!r})\n"
            f"    archive = pathlib.Path({str(task1_tar)!r})\n"
            "    deadline = time.monotonic() + 8.0\n"
            "    while time.monotonic() < deadline:\n"
            "        if verdict.is_file() and '\"1\"' in verdict.read_text():\n"
            "            with tarfile.open(archive, 'r:gz') as tf:\n"
            "                assert tf.getnames() == ['task-1/diag.txt']\n"
            "            break\n"
            "        time.sleep(0.05)\n"
            "    else:\n"
            "        raise SystemExit(99)\n"
            "out.write_text(json.dumps({'rows': [{'name': '3.12:tests/test_ok.py', 'exitCode': 0, "
            "'tests': ['tests/test_ok.py::t'], 'skipped': []}]}))\n"
        ),
    })
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=repo, check=True)
    return repo, rtmp, _git_commit(repo, "base")


def _assert_shard_verdict_durability(workflow: dict, tmp_path: Path, monkeypatch) -> None:
    """When one task in a shard raises during `git worktree add`, `shard_task.run_shard` still persists
    completed green and red sibling verdicts and bounded artifacts, marking only the failed task `lost`,
    and `shards-finalize` marks only the lost task missing (`18811`)."""
    spec = importlib.util.spec_from_file_location("armada_shard_task", TOOLS / "armada/shard_task.py")
    assert spec is not None and spec.loader is not None
    shard_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shard_mod)

    repo, rtmp, sha = _make_durability_repo(tmp_path)

    real_run = shard_mod.subprocess.run
    failed_worktree = str(rtmp / "task-2" / "dew")

    def fail_task2_worktree(cmd, *args, **kwargs):
        if (
            isinstance(cmd, list)
            and "worktree" in cmd
            and "add" in cmd
            and failed_worktree in map(str, cmd)
        ):
            raise subprocess.CalledProcessError(128, cmd, stderr="simulated worktree add failure")
        return real_run(cmd, *args, **kwargs)

    tasks = [
        {"idx": 0, "name": "ok", "python": "3.12", "tests": "tests/test_ok.py"},
        {"idx": 1, "name": "red", "python": "3.12", "tests": "tests/test_red.py"},
        {"idx": 2, "name": "broken", "python": "3.12", "tests": "tests/test_broken.py"},
        {"idx": 3, "name": "spawn-fail", "python": "3.12", "tests": "tests/test_spawn.py"},
    ]
    real_ran = shard_mod.ran

    def fail_task3_spawn(cmd, *args, **kwargs):
        if any("test_spawn.py" in str(c) for c in cmd):
            return real_ran(["/nonexistent-dew-spawn-binary"], *args, **kwargs)
        return real_ran(cmd, *args, **kwargs)

    real_flush = shard_mod._flush_shard_verdicts
    verified_archive_before_verdict: list[str] = []

    def checked_flush(out_dir: Path, shard_id: int, tasks_out):
        if "1" in tasks_out and "1" not in verified_archive_before_verdict:
            # Synchronously verify at verdict commit time (BEFORE `shard-0.json` is written) that task 1's
            # gzip archive is already closed, atomically renamed, and readable (`18871`).
            with tarfile.open(out_dir / f"shard-{shard_id}-task-1-artifacts.tar.gz", "r:gz") as tf:
                assert tf.getnames() == ["task-1/diag.txt"]
                member = tf.extractfile("task-1/diag.txt")
                assert member is not None and member.read() == b"red-evidence"
            verified_archive_before_verdict.append("1")
        return real_flush(out_dir, shard_id, tasks_out)

    with monkeypatch.context() as mp:
        mp.setattr(shard_mod.subprocess, "run", fail_task2_worktree)
        mp.setattr(shard_mod, "ran", fail_task3_spawn)
        mp.setattr(shard_mod, "_flush_shard_verdicts", checked_flush)
        out = shard_mod.run_shard(
            base_repo=repo, input_sha=sha, shard_id=0, tasks=tasks, mainline=sha,
            runner_tmp=rtmp, workers=2, cpu_class="test-cpu", base_env=os.environ,
        )
    assert verified_archive_before_verdict == ["1"]

    written = json.loads((rtmp / "shard-out/shard-0.json").read_text())
    assert written == out
    assert written["0"]["exit"] == 0 and not written["0"].get("lost")
    assert written["1"]["exit"] == 3 and not written["1"].get("lost")
    assert written["1"]["artifacts"] == ["diag.txt"] and written["1"]["artifacts_complete"] is True
    assert written["2"]["lost"] is True and written["2"]["exit"] is None
    assert written["3"]["lost"] is True and written["3"]["exit"] is None
    # A real payload returning exit 127 must NOT be misclassified as a spawn failure.
    rc127, _, timed_out127, _ = real_ran(
        [sys.executable, "-c", "import sys; sys.exit(127)"], cwd=str(repo), env=dict(os.environ), seconds=30,
    )
    assert rc127 == 127 and not timed_out127
    tar_path = rtmp / "shard-out/shard-0-task-1-artifacts.tar.gz"
    with tarfile.open(tar_path, "r:gz") as tf:
        assert tf.getnames() == ["task-1/diag.txt"]
        member = tf.extractfile("task-1/diag.txt")
        assert member is not None and member.read() == b"red-evidence"

    receipt = _run_finalize_receipt(
        workflow, tmp_path, "durability", {"source": "cached", "rejected": ""},
        expected=[0, 1, 2, 3], shard_tasks=written, shard_tar=tar_path.read_bytes(),
        shard_tar_name=tar_path.name,
    )
    assert receipt["conclusion"] == "infra"
    assert receipt["missing_indices"] == [2, 3]
    assert receipt["tasks"]["0"]["exit"] == 0 and receipt["tasks"]["1"]["exit"] == 3


def _assert_shard_handoff_runs_zero_cargo(
    workflow: dict, tmp_path: Path, repo: Path, runner_tmp: Path, cargo_log: Path, plan_env: dict[str, str],
) -> None:
    """Single-build handoff runs editable install (`build_rust.sh` key lookup) + shards with Cargo
    disabled via `stage-rust-handoff` (`DEW_RUST_HOME=no-shard-cargo`), loads `shard_task.py` from
    workflow tools even on a pre-cutover candidate lacking `run_shard`, and fails closed on a missing
    or wrong-key handoff without invoking Cargo."""
    # Strip `run_shard` from the candidate commit's copy (outside `EXTENSION_BUILD`, so the handoff
    # key stays identical) to prove workflow-tools overrides it cleanly on pre-cutover candidates.
    (repo / "tools/armada/shard_task.py").write_text("# pre-cutover candidate lacking run_shard\n")
    modern_sha = _git_commit(repo, "simulate pre-cutover shard_task")
    shards_payload = base64.b64encode(gzip.compress(json.dumps({
        "mainline": modern_sha,
        "shards": [{"id": 0, "tasks": [{"idx": 0, "name": "t0", "python": "3.12", "tests": "tests/t.py"}]}],
    }).encode())).decode("ascii")
    cap_script = _step_by_id(workflow["jobs"]["shards-run"], "rust-cap")["run"]
    stage_script = _step_by_id(workflow["jobs"]["shards-run"], "stage-rust-handoff")["run"]
    run_script = _step_by_name(workflow["jobs"]["shards-run"], "Run shard CPU tasks")["run"]

    def stage_env(rtmp: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
        shard_home = rtmp / "shard-home"
        shard_home.mkdir(exist_ok=True)
        # Simulate actions/checkout@v4 sparse checkout of trusted workflow tools, then run the real
        # `rust-cap` step to stage `workflow-tools/` and resolve `direct_ready` from the candidate commit.
        wf_tools_src = repo / ".gha-workflow-tools/tools/armada"
        wf_tools_src.mkdir(parents=True, exist_ok=True)
        for name in ("capabilities.py", "shard_task.py"):
            shutil.copy(TOOLS / "armada" / name, wf_tools_src / name)
        cap_out = rtmp / "cap-github-output"
        cap_out.write_text("")
        cap_res = subprocess.run(
            ["bash", "-c", cap_script], cwd=repo, capture_output=True, text=True,
            env={**plan_env, "RUNNER_TEMP": str(rtmp), "GITHUB_OUTPUT": str(cap_out),
                 "INPUT_SHA": modern_sha, "RUST_ARTIFACT": "true"},
        )
        assert cap_res.returncode == 0, cap_res.stdout + cap_res.stderr
        assert not (repo / ".gha-workflow-tools").exists()
        assert (rtmp / "workflow-tools/shard_task.py").is_file()
        direct_ready = _parse_gh_out(cap_out)["direct_ready"]
        assert direct_ready == "true"
        gh_env = rtmp / "shard-github-env"
        gh_env.write_text("")
        env = {
            **plan_env, "HOME": str(shard_home), "RUNNER_TEMP": str(rtmp), "GITHUB_ENV": str(gh_env),
            "INPUT_SHA": modern_sha, "INPUT_SHARDS_JSON": shards_payload, "SHARD_ID": "0",
            "RUST_ARTIFACT": "true", "RUST_DIRECT_READY": direct_ready, "DEW_SHARD_WORKERS": "1",
        }
        staged = subprocess.run(
            ["bash", "-c", stage_script], cwd=repo, capture_output=True, text=True, env=env,
        )
        if staged.returncode == 0:
            env.update(_parse_gh_out(gh_env))
        return staged, env

    # 1. Editable install (`build_rust.sh` key lookup) + shard run both succeed with zero Cargo.
    cargo_log.write_text("")
    ok_tmp = tmp_path / "shard-ok"
    shutil.copytree(runner_tmp / "rust-handoff", ok_tmp / "rust-handoff")
    staged, env = stage_env(ok_tmp)
    assert staged.returncode == 0, staged.stdout + staged.stderr
    built_dest = ok_tmp / "editable-out"
    res_inst = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=repo, capture_output=True, text=True,
        env={**env, "DEW_RUST_DESTINATION": str(built_dest)},
    )
    assert res_inst.returncode == 0 and (built_dest / "_rime.abi3.so").is_file(), res_inst.stderr
    res_ok = subprocess.run(["bash", "-c", run_script], cwd=repo, capture_output=True, text=True, env=env)
    assert res_ok.returncode == 0, res_ok.stdout + res_ok.stderr
    assert json.loads((ok_tmp / "shard-out/shard-0.json").read_text())["0"]["exit"] == 0
    assert cargo_log.read_text() == ""

    # 2. Wrong handoff key fails closed during editable `build_rust.sh` lookup without invoking Cargo.
    bad_key_tmp = tmp_path / "shard-bad-key"
    shutil.copytree(runner_tmp / "rust-handoff", bad_key_tmp / "rust-handoff")
    (bad_key_tmp / "rust-handoff/prebuilt-key").write_text("0" * 32 + "\n")
    staged_bad, env_bad = stage_env(bad_key_tmp)
    assert staged_bad.returncode == 0, staged_bad.stderr
    res_bad_inst = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=repo, capture_output=True, text=True,
        env={**env_bad, "DEW_RUST_DESTINATION": str(bad_key_tmp / "editable-out")},
    )
    assert res_bad_inst.returncode != 0 and cargo_log.read_text() == ""

    # 3. Missing handoff fails closed before tasks launch.
    miss_tmp = tmp_path / "shard-miss"
    miss_tmp.mkdir()
    staged_miss, _ = stage_env(miss_tmp)
    assert staged_miss.returncode != 0 and not (miss_tmp / "shard-out/shard-0.json").exists()
    assert cargo_log.read_text() == ""


def test_train_gha_rust_cache_ingress_build_and_handoff(tmp_path: Path, monkeypatch) -> None:
    """Trusted cache-writer boundary, corrupt-cache rejection + missing-transfer receipt outcomes,
    single-build handoff to shards with zero Cargo, pinned capabilities, and shard verdict durability."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())

    # Trusted cache-write boundary: only `warm-cache` holds `actions: write`; all other jobs are read-only.
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["warm-cache"]["permissions"] == {"contents": "read", "actions": "write"}
    for name, job in workflow["jobs"].items():
        if name != "warm-cache":
            assert "permissions" not in job, (name, job.get("permissions"))

    _assert_capabilities_parser(tmp_path)
    _assert_shard_verdict_durability(workflow, tmp_path, monkeypatch)

    real_so = ROOT / "src/_rime.abi3.so"
    assert real_so.is_file() and real_so.stat().st_size > 0
    repo = tmp_path / "handoff-repo"
    laid(repo, {
        "rust/Cargo.toml": "[workspace]\n",
        "rust/crates/demo/src/lib.rs": "pub fn f() {}\n",
        "rust-toolchain.toml": '[toolchain]\nchannel = "1.90"\n',
        "licenses/highs-LICENSE": "MIT\n",
        "src/__init__.py": "",
        "tools/rust_toolchain.sh": (
            'echo "cargo ran" >> "$CARGO_LOG"\n'
            'mkdir -p "$CARGO_TARGET_DIR/release"\n'
            f'cp {str(real_so)!r} "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        ),
        "tools/armada/ci.py": (
            "import json, pathlib, sys\n"
            "out = pathlib.Path(next(a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--out=')))\n"
            "sys.path.insert(0, 'tools/armada')\n"
            "import session\n"
            "session.rust_built(30.0)\n"
            "out.write_text(json.dumps({'rows': []}))\n"
        ),
    })
    for name in ("build_rust.sh", "sync_tree.py", "rust_inputs.py"):
        shutil.copy(TOOLS / name, repo / "tools" / name)
    (repo / "rust/crates/rime-highs").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        TOOLS.parent / "rust/crates/rime-highs/highs_archive.py",
        repo / "rust/crates/rime-highs/highs_archive.py",
    )
    for name in ("capabilities.json", "capabilities.py", "invocation.py", "session.py", "shard_task.py"):
        shutil.copy(TOOLS / "armada" / name, repo / "tools/armada" / name)
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "t"]):
        subprocess.run(cmd, cwd=repo, check=True)
    _git_commit(repo, "modern")

    py_bin = str(Path(sys.executable).parent)
    plan_home, runner_tmp = tmp_path / "plan-home", tmp_path / "runner-tmp"
    runner_tmp.mkdir()
    cargo_log, gh_out = tmp_path / "cargo.log", tmp_path / "plan-gh-out"
    gh_out.write_text("")
    cleared = ("CARGO_TARGET_DIR", "DEW_RUST_KEPT", "DEW_RUST_PREBUILT", "DEW_RUST_HOME", "DEW_RUST_READY")
    plan_env = {
        **{k: v for k, v in os.environ.items() if k not in cleared},
        "HOME": str(plan_home), "PATH": f"{py_bin}:{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_tmp), "GITHUB_OUTPUT": str(gh_out), "CARGO_LOG": str(cargo_log),
    }

    # 1. Warm-cache publishes verified extension + SHA-256 receipt.
    warm_job = workflow["jobs"]["warm-cache"]
    warm_build_out = runner_tmp / "warm-build.out"
    warm_build_out.write_text("")
    subprocess.run(
        ["bash", "-c", _step_by_id(warm_job, "rust-build")["run"]],
        cwd=repo, check=True, env={**plan_env, "GITHUB_OUTPUT": str(warm_build_out)},
    )
    wb = _parse_gh_out(warm_build_out)
    subprocess.run(
        ["bash", "-c", _step_by_name(warm_job, "Publish rust/'s extension to Actions cache")["run"]],
        cwd=repo, check=True, env={**plan_env, "BUILT_PREBUILT": wb["prebuilt"], "BUILT_KEY": wb["key"]},
    )
    real_key = wb["key"]
    real_entry = plan_home / ".cache/dew/rust-artifacts" / real_key / "_rime.abi3.so"
    real_receipt = real_entry.with_name("_rime.abi3.so.sha256")
    expected_sha = hashlib.sha256(real_so.read_bytes()).hexdigest()
    assert real_receipt.read_text().strip() == expected_sha

    # 2. Verified hit builds nothing; corrupt digest rejects, rebuilds, and reports rejection in receipt
    #    (including when artifact transfer fails -> infra with empty tasks).
    cargo_log.write_text("")
    hit_out = _run_plan_steps(workflow, repo, plan_env)
    assert hit_out["source"] == "cached" and hit_out["rejected"] == "" and cargo_log.read_text() == ""

    real_entry.write_bytes(real_so.read_bytes() + b"\x00")
    cargo_log.write_text("")
    bad_out = _run_plan_steps(workflow, repo, plan_env)
    assert bad_out["source"] == "rebuilt" and bad_out["rejected"] == f"{real_key}:digest-mismatch"
    assert cargo_log.read_text().splitlines() == ["cargo ran"]
    bad_dl = _run_finalize_receipt(
        workflow, tmp_path, "missing-transfer", bad_out,
        download_outcome="failure", shard_tasks={"0": {"exit": 0}},
    )
    assert bad_dl["conclusion"] == "infra" and bad_dl["tasks"] == {} and bad_dl["missing_indices"] == [0]
    assert bad_dl["rust_handoff"] == {"source": "rebuilt", "rejected": [f"{real_key}:digest-mismatch"]}

    _assert_shard_handoff_runs_zero_cargo(workflow, tmp_path, repo, runner_tmp, cargo_log, plan_env)
