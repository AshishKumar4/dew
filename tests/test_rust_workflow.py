"""GitHub Actions Rust extension workflow tests (`.github/workflows/train-gha.yml`): shared trusted
cache-ingress verification, single-build artifact handoff, lint rejection receipts, and pinned capability
parsing."""

import base64
import fnmatch
import glob
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from test_sync_tree import laid

ROOT = Path(__file__).parents[1]
TOOLS = ROOT / "tools"


def _step_by_id(job: dict, step_id: str) -> dict:
    return next(s for s in job["steps"] if s.get("id") == step_id)


def _parse_gh_out(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


def _assert_shards_workflow_wiring(workflow: dict) -> None:
    """Verify `warm-cache`, `lint-shard`, `shards-plan`, `shards-run`, and `shards-finalize`
    share one trusted ingress receipt verifier and one extension builder/resolver."""
    warm_job = workflow["jobs"]["warm-cache"]
    lint_job = workflow["jobs"]["lint-shard"]
    plan_job = workflow["jobs"]["shards-plan"]
    run_job = workflow["jobs"]["shards-run"]
    fin_job = workflow["jobs"]["shards-finalize"]

    assert _step_by_id(lint_job, "verify-rust")["run"] == _step_by_id(plan_job, "verify-rust")["run"]
    assert _step_by_id(warm_job, "rust-build")["run"] == _step_by_id(plan_job, "rust-build")["run"]
    lint_steps = lint_job["steps"]
    lint_restore_idx = next(
        i for i, s in enumerate(lint_steps)
        if str(s.get("uses", "")).startswith("actions/cache/restore@")
        and (s.get("with") or {}).get("path") == "~/.cache/dew/rust-artifacts"
    )
    lint_verify_idx = next(i for i, s in enumerate(lint_steps) if s.get("id") == "verify-rust")
    lint_install_idx = next(
        i for i, s in enumerate(lint_steps) if s.get("name") == "Install locked CPU environment"
    )
    assert lint_restore_idx < lint_verify_idx < lint_install_idx

    assert plan_job["outputs"]["rust_artifact"] == "${{ steps.rust.outputs.artifact }}"
    assert plan_job["outputs"]["rust_source"] == "${{ steps.rust.outputs.source }}"
    assert plan_job["outputs"]["rust_rejected"] == "${{ steps.verify-rust.outputs.rejected }}"
    fin_step = next(s for s in fin_job["steps"] if s.get("name") == "Assemble shards receipt")
    assert fin_step["env"]["RUST_SOURCE"] == "${{ needs.shards-plan.outputs.rust_source }}"
    assert fin_step["env"]["RUST_REJECTED"] == "${{ needs.shards-plan.outputs.rust_rejected }}"
    assert any(
        s.get("uses", "").startswith("actions/upload-artifact@")
        and (s.get("with") or {}).get("name") == "rust-artifacts-${{ inputs.nonce }}"
        and (s.get("with") or {}).get("path") == "${{ runner.temp }}/rust-handoff"
        for s in plan_job["steps"]
    )
    assert any(
        s.get("uses", "").startswith("actions/download-artifact@")
        and (s.get("with") or {}).get("name") == "rust-artifacts-${{ inputs.nonce }}"
        and (s.get("with") or {}).get("path") == "${{ runner.temp }}/rust-handoff"
        and "needs.shards-plan.outputs.rust_artifact == 'true'" in str(s.get("if", ""))
        for s in run_job["steps"]
    )
    assert not any(
        str(s.get("uses", "")).startswith("actions/cache/")
        and (s.get("with") or {}).get("path") == "~/.cache/dew/rust-artifacts"
        for s in run_job["steps"]
    )
    run_steps = run_job["steps"]
    cap_co_idx = next(
        i for i, s in enumerate(run_steps)
        if s.get("uses", "").startswith("actions/checkout@")
        and (s.get("with") or {}).get("path") == ".gha-workflow-tools"
        and (s.get("with") or {}).get("sparse-checkout") == "tools/armada/capabilities.py"
    )
    cap_step_idx = next(i for i, s in enumerate(run_steps) if s.get("id") == "rust-cap")
    install_idx = next(
        i for i, s in enumerate(run_steps) if s.get("name") == "Install locked CPU environments for shard"
    )
    assert cap_co_idx < cap_step_idx < install_idx


def _run_plan_steps(
    workflow: dict, repo: Path, env: dict[str, str], *, check: bool = True,
    stage_env: dict[str, str] | None = None,
) -> tuple[int, dict[str, str]]:
    """Execute `shards-plan`'s real `verify-rust` -> `rust-build` -> `rust` steps sequentially,
    preserving `verify-rust` outputs even if `rust-build` fails, matching GitHub Actions."""
    plan_job = workflow["jobs"]["shards-plan"]
    verify_out = Path(env["RUNNER_TEMP"]) / "verify-rust.out"
    build_out = Path(env["RUNNER_TEMP"]) / "rust-build.out"
    stage_out = Path(env["GITHUB_OUTPUT"])
    for p in (verify_out, build_out, stage_out):
        p.write_text("")
    r1 = subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "verify-rust")["run"]],
        cwd=repo, capture_output=True, text=True, env={**env, "GITHUB_OUTPUT": str(verify_out)},
    )
    merged = _parse_gh_out(verify_out)
    if r1.returncode != 0:
        if check:
            raise AssertionError(r1.stdout + r1.stderr)
        return r1.returncode, merged
    r2 = subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "rust-build")["run"]],
        cwd=repo, capture_output=True, text=True, env={**env, "GITHUB_OUTPUT": str(build_out)},
    )
    b_out = _parse_gh_out(build_out)
    if r2.returncode != 0:
        if check:
            raise AssertionError(r2.stdout + r2.stderr)
        return r2.returncode, merged
    r3_env = {
        **env, **(stage_env or {}), "GITHUB_OUTPUT": str(stage_out),
        "BUILT_PREBUILT": b_out.get("prebuilt", ""),
        "BUILT_KEY": b_out.get("key", ""),
        "RUST_REJECTED": merged.get("rejected", ""),
    }
    r3 = subprocess.run(
        ["bash", "-c", _step_by_id(plan_job, "rust")["run"]],
        cwd=repo, capture_output=True, text=True, env=r3_env,
    )
    merged.update(_parse_gh_out(stage_out))
    if r3.returncode != 0 and check:
        raise AssertionError(r3.stdout + r3.stderr)
    return r3.returncode, merged


def _run_warm_cache_steps(workflow: dict, repo: Path, env: dict[str, str]) -> None:
    warm_job = workflow["jobs"]["warm-cache"]
    build_out = Path(env["RUNNER_TEMP"]) / "warm-build.out"
    build_out.write_text("")
    subprocess.run(
        ["bash", "-c", _step_by_id(warm_job, "rust-build")["run"]],
        cwd=repo, check=True, env={**env, "GITHUB_OUTPUT": str(build_out)},
    )
    b_out = _parse_gh_out(build_out)
    pub_step = next(
        s for s in warm_job["steps"] if s.get("name") == "Publish rust/'s extension to Actions cache"
    )
    subprocess.run(
        ["bash", "-c", pub_step["run"]], cwd=repo, check=True,
        env={**env, "BUILT_PREBUILT": b_out.get("prebuilt", ""), "BUILT_KEY": b_out.get("key", "")},
    )


def _run_finalize_receipt(
    workflow: dict, tmp_path: Path, tag: str, plan_out: dict[str, str],
) -> dict:
    fin_step = next(
        s for s in workflow["jobs"]["shards-finalize"]["steps"]
        if s.get("name") == "Assemble shards receipt"
    )
    rtmp = tmp_path / f"fin-{tag}"
    rtmp.mkdir()
    subprocess.run(
        ["bash", "-c", fin_step["run"]], check=True,
        env={
            **os.environ,
            "RUNNER_TEMP": str(rtmp),
            "INPUT_SHA": "a" * 40,
            "INPUT_BASE": "b" * 40,
            "INPUT_NONCE": f"nonce-{tag}",
            "EXPECTED_JSON": "[0]",
            "RUST_SOURCE": plan_out.get("source", ""),
            "RUST_REJECTED": plan_out.get("rejected", ""),
        },
    )
    return json.loads((rtmp / "receipt/receipt.json").read_text())


def _assert_shards_plan_aborts(
    workflow: dict, repo: Path, tmp_path: Path, plan_env: dict[str, str],
    cargo_log: Path, real_entry: Path, real_receipt: Path, real_so: Path, stale_dir: Path,
    real_key: str,
) -> None:
    """Verify `shards-plan` failure modes: untouched publisher-verified binary failing to load aborts with
    zero rebuilds, same-key 0-byte warm entry overwritten by fresh bad build exits after 1 build without
    retrying while still reporting the ingress rejection to `shards-finalize`, and producer failure aborts
    without emitting `artifact=true`."""
    broken_bin = tmp_path / "broken-loader-bin"
    broken_bin.mkdir()
    py_wrap = broken_bin / "python3"
    py_wrap.write_text(
        "#!/bin/sh\n"
        'case "$*" in\n'
        '  *importlib.util*) echo "simulated runner loader error" >&2; exit 1 ;;\n'
        f'  *) exec {sys.executable!r} "$@" ;;\n'
        "esac\n",
    )
    py_wrap.chmod(0o755)
    (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
    loader_out, loader_tmp = tmp_path / "plan-gh-out-loader", tmp_path / "runner-tmp-loader"
    loader_tmp.mkdir()
    cargo_log.write_text("")
    loader_rc, loader_parsed = _run_plan_steps(
        workflow, repo,
        {
            **plan_env, "PATH": f"{broken_bin}:{plan_env['PATH']}",
            "RUNNER_TEMP": str(loader_tmp), "GITHUB_OUTPUT": str(loader_out),
        },
        check=False,
    )
    assert loader_rc != 0 and loader_parsed == {"rejected": ""}
    assert cargo_log.read_text() == ""
    assert real_entry.read_bytes() == real_so.read_bytes() and real_receipt.is_file()
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    bad_out, bad_tmp = tmp_path / "plan-gh-out-bad", tmp_path / "runner-tmp-bad"
    bad_tmp.mkdir()
    real_entry.write_bytes(b"")
    cargo_log.write_text("")
    bad_rc, bad_parsed = _run_plan_steps(
        workflow, repo,
        {**plan_env, "RUNNER_TEMP": str(bad_tmp), "GITHUB_OUTPUT": str(bad_out),
         "BAD_ELF": "1", "CARGO_TAG": "bad build"},
        check=False,
    )
    assert bad_rc != 0 and bad_parsed == {"rejected": f"{real_key}:empty-entry"}
    assert _run_finalize_receipt(workflow, tmp_path, "bad", bad_parsed)["rust_handoff"] == {
        "source": None, "rejected": [f"{real_key}:empty-entry"],
    }
    assert cargo_log.read_text().splitlines() == ["bad build"]
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    real_entry.unlink(missing_ok=True)
    bad_prod_rc, bad_prod_out = _run_plan_steps(
        workflow, repo,
        {**plan_env, "RUNNER_TEMP": str(bad_tmp), "GITHUB_OUTPUT": str(bad_out),
         "FAIL_AFTER_DEST": str(repo / "src/_rime.abi3.so")},
        check=False,
    )
    assert bad_prod_rc != 0 and "artifact" not in bad_prod_out


def _assert_lint_rejection_handoff(
    workflow: dict, tmp_path: Path, repo: Path, plan_env: dict[str, str],
    cargo_log: Path, real_entry: Path, real_receipt: Path, real_so: Path,
    expected_so_sha: str, real_key: str,
) -> None:
    """Exercise `lint-shard`'s `verify-rust` -> `Record rejected Rust cache entries` ->
    `actions/upload-artifact` -> `actions/download-artifact` -> `lint-finalize` chain through the
    workflow's configured step expressions and upload/download globs, covering both a pre-gate
    install failure (no shard outcome file) and a failing collection gate."""
    real_entry.write_bytes(b"corrupt-for-lint-collect")
    real_receipt.write_text(expected_so_sha + "\n")
    lint_tmp = tmp_path / "lint-runner-tmp"
    lint_tmp.mkdir()
    lint_out = lint_tmp / "lint-verify.out"
    lint_out.write_text("")
    lint_job = workflow["jobs"]["lint-shard"]
    subprocess.run(
        ["bash", "-c", _step_by_id(lint_job, "verify-rust")["run"]], cwd=repo, check=True,
        env={**plan_env, "RUNNER_TEMP": str(lint_tmp), "GITHUB_OUTPUT": str(lint_out)},
    )
    lint_parsed = _parse_gh_out(lint_out)
    assert lint_parsed == {"rejected": f"{real_key}:digest-mismatch"}
    assert not real_entry.exists()

    rec_step = next(s for s in lint_job["steps"] if s.get("name") == "Record rejected Rust cache entries")
    assert rec_step.get("if") == "always() && steps.verify-rust.outputs.rejected != ''"
    expr_map = {
        "${{ matrix.shard.name }}": "collect-3.12",
        **{f"${{{{ steps.verify-rust.outputs.{k} }}}}": v for k, v in lint_parsed.items()},
    }
    rec_env = {**plan_env, "RUNNER_TEMP": str(lint_tmp)}
    for k, raw_val in (rec_step.get("env") or {}).items():
        assert raw_val in expr_map, (k, raw_val)
        rec_env[k] = expr_map[raw_val]
    subprocess.run(["bash", "-c", rec_step["run"]], cwd=repo, check=True, env=rec_env)

    upload_step = next(
        s for s in lint_job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload_step.get("if") == "always()"
    fin_steps = workflow["jobs"]["lint-finalize"]["steps"]
    download_step = next(
        s for s in fin_steps if str(s.get("uses", "")).startswith("actions/download-artifact@")
    )
    assert (download_step.get("with") or {}).get("merge-multiple") is True
    nonce = "nonce-lint"
    upload_name = upload_step["with"]["name"].replace(
        "${{ inputs.nonce }}", nonce
    ).replace("${{ matrix.shard.name }}", "collect-3.12")
    download_pattern = download_step["with"]["pattern"].replace("${{ inputs.nonce }}", nonce)
    assert fnmatch.fnmatch(upload_name, download_pattern), (upload_name, download_pattern)
    upload_glob = upload_step["with"]["path"].replace("${{ runner.temp }}", str(lint_tmp))
    lint_fin_step = next(s for s in fin_steps if s.get("name") == "Assemble lint receipt")

    def finalize_from_upload(tag: str) -> dict:
        fin_tmp = tmp_path / f"lint-fin-{tag}"
        dest = Path(download_step["with"]["path"].replace("${{ runner.temp }}", str(fin_tmp)))
        dest.mkdir(parents=True)
        uploaded = sorted(Path(p) for p in glob.glob(upload_glob))
        assert uploaded, upload_glob
        for src in uploaded:
            shutil.copy(src, dest / src.name)
        subprocess.run(
            ["bash", "-c", lint_fin_step["run"]], check=True,
            env={
                **os.environ, "RUNNER_TEMP": str(fin_tmp), "INPUT_SHA": "a" * 40,
                "INPUT_BASE": "b" * 40, "INPUT_NONCE": nonce, "EXPECTED_JSON": '["collect-3.12"]',
            },
        )
        return json.loads((fin_tmp / "receipt/receipt.json").read_text())

    # Pre-gate failure (no collect-3.12.json produced): rejection sidecar still uploads and finalizes.
    pre_gate = finalize_from_upload("pre-gate")
    assert pre_gate["conclusion"] == "infra"
    assert pre_gate["missing_gates"] == ["collect-3.12"]
    assert pre_gate["rust_rejected"] == [f"{real_key}:digest-mismatch"]

    # Post-gate failure (collect-3.12 red): both outcome and rejection sidecar upload and finalize.
    (lint_tmp / "shard-out/collect-3.12.json").write_text(
        json.dumps([{"gate": "collect-3.12", "exit": 1, "seconds": 0.5, "tail": "collect failed"}])
    )
    post_gate = finalize_from_upload("post-gate")
    assert post_gate["conclusion"] == "failure"
    assert post_gate["rust_rejected"] == [f"{real_key}:digest-mismatch"]

    (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
    cargo_log.write_text("")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=repo, check=True, env=plan_env)
    assert cargo_log.read_text().splitlines() == ["cargo ran"]
    assert (repo / "src/_rime.abi3.so").read_bytes() == real_so.read_bytes()


def _assert_shards_plan_receipt_ingress(
    workflow: dict, tmp_path: Path, repo: Path, runner_tmp: Path,
    plan_env: dict[str, str], cargo_log: Path, real_entry: Path,
    real_receipt: Path, real_so: Path, expected_so_sha: str, stale_dir: Path, real_key: str,
) -> None:
    """Verify shared trusted cache-ingress receipt checks across `shards-plan` and `lint-shard`:
    importable byte mismatch and missing receipt skip staging SHA-256 even when an unrelated verified
    entry survives, verified hits hash once and build nothing, and `lint-shard` hands off rejections."""
    real_sha256sum = shutil.which("sha256sum")
    assert real_sha256sum is not None
    sha_bin, sha_log = tmp_path / "stage-sha-bin", tmp_path / "stage-sha.log"
    sha_bin.mkdir()
    sha_wrap = sha_bin / "sha256sum"
    sha_wrap.write_text(f'#!/bin/sh\necho "$*" >> "$SHA_STAGE_LOG"\nexec {real_sha256sum!r} "$@"\n')
    sha_wrap.chmod(0o755)
    stage_env = {"PATH": f"{sha_bin}:{plan_env['PATH']}", "SHA_STAGE_LOG": str(sha_log)}

    def check_plan(
        tag: str, source: str, rejected: str, expected_cargo: list[str], expected_hashes: int,
    ) -> None:
        (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
        cargo_log.write_text("")
        sha_log.write_text("")
        _, out = _run_plan_steps(workflow, repo, plan_env, stage_env=stage_env)
        assert out == {"artifact": "true", "source": source, "rejected": rejected}
        expected_list = [rejected] if rejected else []
        assert _run_finalize_receipt(workflow, tmp_path, tag, out)["rust_handoff"] == {
            "source": source, "rejected": expected_list,
        }
        assert cargo_log.read_text().splitlines() == expected_cargo
        assert len(sha_log.read_text().splitlines()) == expected_hashes
        assert [p.name for p in (runner_tmp / "rust-handoff/prebuilt").iterdir()] == [real_key]
        assert not any((runner_tmp / "rust-prebuilt").glob("*/*.so"))
        assert (runner_tmp / "rust-handoff/_rime.abi3.so").read_bytes() == real_so.read_bytes()
        assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    alt_so = real_so.read_bytes() + b"\x00"
    assert hashlib.sha256(alt_so).hexdigest() != expected_so_sha
    real_entry.parent.mkdir(parents=True, exist_ok=True)
    real_entry.write_bytes(alt_so)
    real_receipt.write_text(expected_so_sha + "\n")
    subprocess.run(
        [
            sys.executable, "-c",
            "import importlib.util, sys; s = importlib.util.spec_from_file_location('_rime', sys.argv[1]); "
            "assert s and s.loader; m = importlib.util.module_from_spec(s); s.loader.exec_module(m)",
            str(real_entry),
        ],
        check=True,
    )
    check_plan("mismatch", "rebuilt", f"{real_key}:digest-mismatch", ["cargo ran"], 0)

    real_receipt.write_text(expected_so_sha + "\n")
    check_plan("cached", "cached", "", [], 1)

    real_receipt.unlink()
    check_plan("missing", "rebuilt", f"{real_key}:missing-or-symlink-receipt", ["cargo ran"], 0)

    _assert_lint_rejection_handoff(
        workflow, tmp_path, repo, plan_env, cargo_log,
        real_entry, real_receipt, real_so, expected_so_sha, real_key,
    )


def _assert_shards_plan_handoff(
    workflow: dict, tmp_path: Path, real_so: Path,
) -> tuple[Path, Path, Path, dict[str, str], str, str]:
    """Execute the real `warm-cache` and `shards-plan` Rust steps from `train-gha.yml`."""
    _assert_shards_workflow_wiring(workflow)
    orig_toolchain = (
        'echo "${CARGO_TAG:-cargo ran}" >> "$CARGO_LOG"\n'
        'mkdir -p "$CARGO_TARGET_DIR/release"\n'
        'if [ "${BAD_ELF:-0}" = "1" ]; then\n'
        '  echo bad-elf > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        'else\n'
        f'  cp {str(real_so)!r} "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        'fi\n'
        'if [ -n "${FAIL_AFTER_DEST:-}" ]; then\n'
        '  cp "$CARGO_TARGET_DIR/release/lib_rime.so" "$FAIL_AFTER_DEST"\n'
        '  exit 1\n'
        'fi\n'
    )
    repo = tmp_path / "handoff-repo"
    laid(repo, {
        "rust/Cargo.toml": "[workspace]\n",
        "rust/crates/demo/src/lib.rs": "pub fn f() {}\n",
        "rust-toolchain.toml": '[toolchain]\nchannel = "1.90"\n',
        "licenses/highs-LICENSE": "MIT\n",
        "src/__init__.py": "",
        "tools/rust_toolchain.sh": orig_toolchain,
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
                ["git", "config", "user.name", "t"], ["git", "add", "."], ["git", "commit", "-qm", "modern"]):
        subprocess.run(cmd, cwd=repo, check=True)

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

    _run_warm_cache_steps(workflow, repo, plan_env)
    real_key = next((plan_home / ".cache/dew/rust-artifacts").glob("*/_rime.abi3.so")).parent.name
    real_entry = plan_home / ".cache/dew/rust-artifacts" / real_key / "_rime.abi3.so"
    real_receipt = real_entry.with_name("_rime.abi3.so.sha256")
    expected_so_sha = hashlib.sha256(real_so.read_bytes()).hexdigest()
    assert real_entry.read_bytes() == real_so.read_bytes()
    assert real_receipt.read_text().strip() == expected_so_sha
    stale_dir = plan_home / ".cache/dew/rust-artifacts" / ("f" * 32)
    stale_dir.mkdir(parents=True)
    (stale_dir / "_rime.abi3.so").write_bytes(b"stale-entry")
    (stale_dir / "_rime.abi3.so.sha256").write_text(hashlib.sha256(b"stale-entry").hexdigest() + "\n")
    _assert_shards_plan_aborts(
        workflow, repo, tmp_path, plan_env, cargo_log,
        real_entry, real_receipt, real_so, stale_dir, real_key,
    )
    _assert_shards_plan_receipt_ingress(
        workflow, tmp_path, repo, runner_tmp, plan_env, cargo_log,
        real_entry, real_receipt, real_so, expected_so_sha, stale_dir, real_key,
    )
    return repo, runner_tmp, cargo_log, plan_env, orig_toolchain, real_key


def _resolve_rust_cap(
    cap_script: str, target_repo: Path, sha: str, base_env: dict[str, str], out_file: Path,
) -> str:
    tools_dir = target_repo / ".gha-workflow-tools/tools/armada"
    tools_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOOLS / "armada/capabilities.py", tools_dir / "capabilities.py")
    shadow = target_repo / "json.py"
    shadow.write_text("raise RuntimeError('candidate CWD json.py imported')\n")
    out_file.write_text("")
    try:
        subprocess.run(
            ["bash", "-c", cap_script], cwd=target_repo, check=True,
            env={**base_env, "INPUT_SHA": sha, "GITHUB_OUTPUT": str(out_file)},
        )
    finally:
        shadow.unlink(missing_ok=True)
    assert not (target_repo / ".gha-workflow-tools").exists()
    line = out_file.read_text().strip()
    assert line.startswith("direct_ready="), line
    return line.split("=", 1)[1]


def _assert_historical_home_cache_handoff(
    workflow: dict, tmp_path: Path, legacy_repo: Path, cargo_log: Path, plan_env: dict[str, str],
    cap_script: str, run_script: str, orig_toolchain: str, shards_payload: str,
) -> None:
    """Historical home-cache-only pin (ignores DEW_RUST_PREBUILT/DEW_RUST_KEPT, reads only
    `$HOME/.cache/dew/rust-artifacts/<key>/_rime.abi3.so`): valid handoff passes with zero Cargo."""
    hist_repo = tmp_path / "historical-home-cache-repo"
    shutil.copytree(legacy_repo, hist_repo)
    (hist_repo / "tools/build_rust.sh").write_text(
        '#!/bin/sh\nset -eu\n'
        'key=$(sha256sum rust/Cargo.toml | cut -c1-32)\n'
        'dest="${DEW_RUST_DESTINATION:-src}/_rime.abi3.so"\n'
        'kept="$HOME/.cache/dew/rust-artifacts/$key/_rime.abi3.so"\n'
        'mkdir -p "$(dirname "$dest")" "$(dirname "$kept")"\n'
        'if [ -s "$kept" ]; then cp "$kept" "$dest"; exit 0; fi\n'
        'home="${DEW_RUST_HOME:-$HOME/.cache/dew/rust}"\n'
        'export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$home/target}"\n'
        'mkdir -p "$home/src" "$CARGO_TARGET_DIR/release"\n'
        'sh tools/rust_toolchain.sh\n'
        'cp "$CARGO_TARGET_DIR/release/lib_rime.so" "$kept"\n'
        'cp "$kept" "$dest"\n',
    )
    (hist_repo / "tools/rust_toolchain.sh").write_text(orig_toolchain)
    subprocess.run(["git", "add", "-A"], cwd=hist_repo, check=True)
    subprocess.run(["git", "commit", "-qm", "historical home-cache build"], cwd=hist_repo, check=True)
    hist_home = tmp_path / "hist-plan-home"
    hist_tmp, hist_out = tmp_path / "hist-plan-tmp", tmp_path / "hist-out"
    hist_tmp.mkdir()
    hist_plan_env = {
        **plan_env, "HOME": str(hist_home), "RUNNER_TEMP": str(hist_tmp), "GITHUB_OUTPUT": str(hist_out),
    }
    _, hist_parsed = _run_plan_steps(workflow, hist_repo, hist_plan_env)
    assert hist_parsed == {"artifact": "true", "source": "rebuilt", "rejected": ""}
    assert list((hist_tmp / "rust-handoff/kept").glob("*/_rime.abi3.so"))
    (hist_repo / "tools/rust_toolchain.sh").write_text(
        'echo "unexpected-hist-cargo" >> "$CARGO_LOG"\nexit 99\n',
    )
    subprocess.run(["git", "add", "tools/rust_toolchain.sh"], cwd=hist_repo, check=True)
    subprocess.run(["git", "commit", "-qm", "trap hist cargo"], cwd=hist_repo, check=True)
    hist_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=hist_repo, text=True).strip()

    cargo_log.write_text("")
    shard_home = tmp_path / "hist-shard-home"
    shard_home.mkdir()
    hist_ready = _resolve_rust_cap(cap_script, hist_repo, hist_sha, plan_env, tmp_path / "hist-cap-out")
    assert hist_ready == "false"
    res_hist_ok = subprocess.run(
        ["bash", "-c", run_script], cwd=hist_repo, capture_output=True, text=True,
        env={
            **plan_env, "HOME": str(shard_home), "RUNNER_TEMP": str(hist_tmp), "INPUT_SHA": hist_sha,
            "INPUT_SHARDS_JSON": shards_payload, "SHARD_ID": "0", "RUST_ARTIFACT": "true",
            "RUST_DIRECT_READY": hist_ready, "DEW_SHARD_WORKERS": "1",
        },
    )
    assert res_hist_ok.returncode == 0, res_hist_ok.stdout + res_hist_ok.stderr
    assert json.loads((hist_tmp / "shard-out/shard-0.json").read_text())["0"]["exit"] == 0
    assert cargo_log.read_text() == ""


def _assert_shards_run_handoff(
    workflow: dict, tmp_path: Path, repo: Path, runner_tmp: Path, cargo_log: Path,
    plan_env: dict[str, str], orig_toolchain: str,
) -> None:
    """Execute the real `shards-run` driver from `train-gha.yml` with Cargo trapped: modern and legacy
    pre-helper shards consume the verified handoff with zero Cargo; missing handoff fails before
    launching tasks and wrong-key legacy handoff fails closed without invoking Cargo."""
    cap_script = next(s for s in workflow["jobs"]["shards-run"]["steps"] if s.get("id") == "rust-cap")["run"]
    run_script = next(
        s for s in workflow["jobs"]["shards-run"]["steps"] if s.get("name") == "Run shard CPU tasks"
    )["run"]
    (repo / "tools/rust_toolchain.sh").write_text('echo "unexpected-shard-cargo" >> "$CARGO_LOG"\nexit 99\n')
    subprocess.run(["git", "add", "tools/rust_toolchain.sh"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "trap cargo on shards"], cwd=repo, check=True)
    modern_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    shards_payload = base64.b64encode(gzip.compress(json.dumps({
        "mainline": modern_sha,
        "shards": [{"id": 0, "tasks": [{"idx": 0, "name": "t0", "python": "3.12", "tests": "tests/t.py"}]}],
    }).encode())).decode("ascii")

    def run_shard(target_repo: Path, sha: str, rtmp: Path) -> subprocess.CompletedProcess[str]:
        direct = _resolve_rust_cap(cap_script, target_repo, sha, plan_env, rtmp / "rust-cap.out")
        shard_env = {
            **plan_env, "RUNNER_TEMP": str(rtmp), "INPUT_SHA": sha,
            "INPUT_SHARDS_JSON": shards_payload, "SHARD_ID": "0",
            "RUST_ARTIFACT": "true", "RUST_DIRECT_READY": direct, "DEW_SHARD_WORKERS": "1",
        }
        return subprocess.run(
            ["bash", "-c", run_script], cwd=target_repo, capture_output=True, text=True, env=shard_env,
        )

    cargo_log.write_text("")
    mod_tmp = tmp_path / "shard-modern"
    shutil.copytree(runner_tmp / "rust-handoff", mod_tmp / "rust-handoff")
    res_mod = run_shard(repo, modern_sha, mod_tmp)
    assert res_mod.returncode == 0, res_mod.stdout + res_mod.stderr
    assert json.loads((mod_tmp / "shard-out/shard-0.json").read_text())["0"]["exit"] == 0
    assert cargo_log.read_text() == ""

    miss_tmp = tmp_path / "shard-missing"
    miss_tmp.mkdir()
    res_miss = run_shard(repo, modern_sha, miss_tmp)
    assert res_miss.returncode != 0 and not (miss_tmp / "shard-out/shard-0.json").exists()
    assert cargo_log.read_text() == ""

    legacy_repo = tmp_path / "legacy-handoff-repo"
    shutil.copytree(repo, legacy_repo)
    (legacy_repo / "tools/armada/capabilities.json").unlink()
    (legacy_repo / "tools/armada/capabilities.py").unlink()
    (legacy_repo / "tools/rust_inputs.py").unlink()
    (legacy_repo / "tools/build_rust.sh").write_text(
        '#!/bin/sh\nset -eu\n'
        'key=$(sha256sum rust/Cargo.toml | cut -c1-32)\n'
        'dest="${DEW_RUST_DESTINATION:-src}/_rime.abi3.so"\n'
        'prebuilt="${DEW_RUST_PREBUILT:+$DEW_RUST_PREBUILT/$key/_rime.abi3.so}"\n'
        'mkdir -p "$(dirname "$dest")"\n'
        'if [ -n "$prebuilt" ] && [ -s "$prebuilt" ]; then cp "$prebuilt" "$dest"; exit 0; fi\n'
        'home="${DEW_RUST_HOME:-$HOME/.cache/dew/rust}"\n'
        'export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$home/target}"\n'
        'mkdir -p "$home/src" "$CARGO_TARGET_DIR/release"\n'
        'sh tools/rust_toolchain.sh\n'
        'if [ -n "$prebuilt" ]; then\n'
        '  mkdir -p "$(dirname "$prebuilt")"\n'
        '  cp "$CARGO_TARGET_DIR/release/lib_rime.so" "$prebuilt"\n'
        'fi\n'
        'cp "$CARGO_TARGET_DIR/release/lib_rime.so" "$dest"\n',
    )
    (legacy_repo / "tools/rust_toolchain.sh").write_text(orig_toolchain)
    subprocess.run(["git", "add", "-A"], cwd=legacy_repo, check=True)
    subprocess.run(["git", "commit", "-qm", "legacy build"], cwd=legacy_repo, check=True)
    leg_tmp, leg_out = tmp_path / "legacy-plan-tmp", tmp_path / "legacy-plan-out"
    leg_tmp.mkdir()
    _, leg_parsed = _run_plan_steps(
        workflow, legacy_repo,
        {**plan_env, "RUNNER_TEMP": str(leg_tmp), "GITHUB_OUTPUT": str(leg_out)},
    )
    assert leg_parsed["artifact"] == "true"
    (legacy_repo / "tools/rust_toolchain.sh").write_text(
        'echo "unexpected-legacy-cargo" >> "$CARGO_LOG"\nexit 99\n',
    )
    subprocess.run(["git", "add", "tools/rust_toolchain.sh"], cwd=legacy_repo, check=True)
    subprocess.run(["git", "commit", "-qm", "trap legacy cargo"], cwd=legacy_repo, check=True)
    legacy_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=legacy_repo, text=True).strip()

    cargo_log.write_text("")
    res_leg_ok = run_shard(legacy_repo, legacy_sha, leg_tmp)
    assert res_leg_ok.returncode == 0, res_leg_ok.stdout + res_leg_ok.stderr
    assert json.loads((leg_tmp / "shard-out/shard-0.json").read_text())["0"]["exit"] == 0
    assert cargo_log.read_text() == ""

    _assert_historical_home_cache_handoff(
        workflow, tmp_path, legacy_repo, cargo_log, plan_env, cap_script, run_script,
        orig_toolchain, shards_payload,
    )

    wrong_tmp = tmp_path / "legacy-wrong-key"
    shutil.copytree(leg_tmp / "rust-handoff", wrong_tmp / "rust-handoff")
    only_key = next((wrong_tmp / "rust-handoff/prebuilt").glob("*/_rime.abi3.so")).parent
    only_key.rename(only_key.with_name("0" * 32))
    res_leg_wrong = run_shard(legacy_repo, legacy_sha, wrong_tmp)
    assert res_leg_wrong.returncode == 0, res_leg_wrong.stdout + res_leg_wrong.stderr
    assert json.loads((wrong_tmp / "shard-out/shard-0.json").read_text())["0"]["exit"] != 0
    assert cargo_log.read_text() == ""


def _assert_capabilities_parser(tmp_path: Path) -> None:
    """Shared pinned-blob capability parser (`tools/armada/capabilities.py`) accepts only regular Git
    blobs and integer opt-ins, rejecting symlinks, floats, and invalid JSON."""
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
        if target.exists() or target.is_symlink():
            target.unlink()
        if symlink_to is not None:
            target.symlink_to(symlink_to)
        elif content is not None:
            target.write_text(content)
        else:
            (cap_repo / "README").write_text("base\n")
        subprocess.run(["git", "add", "-A"], cwd=cap_repo, check=True)
        subprocess.run(["git", "commit", "-qm", "cap"], cwd=cap_repo, check=True)
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cap_repo, text=True).strip()

    assert caps_mod.gang_rust_ready(cap_repo, commit_cap(None)) is False
    assert caps_mod.gang_rust_ready(cap_repo, commit_cap("{}")) is False
    assert caps_mod.gang_rust_ready(cap_repo, commit_cap('{"gang_rust_ready": 1}')) is True
    assert caps_mod.gang_rust_ready(cap_repo, commit_cap('{"gang_rust_ready": 2}')) is False
    for bad_content in ('{"gang_rust_ready": 1.0}', '{"gang_rust_ready": true}', "{bad"):
        with pytest.raises(ValueError):
            caps_mod.gang_rust_ready(cap_repo, commit_cap(bad_content))
    host_file = tmp_path / "host-caps.json"
    host_file.write_text('{"gang_rust_ready": 1}\n')
    with pytest.raises(ValueError):
        caps_mod.gang_rust_ready(cap_repo, commit_cap(None, symlink_to=host_file))


def _assert_venv_cache_install(workflow: dict, tmp_path: Path) -> None:
    """`warm-cache`, `lint-shard`, and `shards-run` share exact-key per-Python prebuilt venv caches
    (no prefix `restore-keys`) and one install script that skips `install.sh` on exact same-root hits,
    re-installs editable Dew + `followed.py` + checked-hash bytecode, and cleanly rebuilds on misses or
    relocated workspaces."""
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


def test_train_gha_rust_cache_ingress_build_and_handoff(tmp_path: Path) -> None:
    """`.github/workflows/train-gha.yml` verifies restored Rust caches at trusted ingress for both
    `shards-plan` and `lint-shard`, records rejections across pre-gate and post-gate failures, skips
    staging SHA-256 on known misses, builds once via the shared step, and hands off to all shard pins."""
    workflow = yaml.safe_load((ROOT / ".github/workflows/train-gha.yml").read_text())
    _assert_venv_cache_install(workflow, tmp_path)
    _assert_capabilities_parser(tmp_path)
    real_so = ROOT / "src/_rime.abi3.so"
    assert real_so.is_file() and real_so.stat().st_size > 0
    repo, runner_tmp, cargo_log, plan_env, orig_toolchain, _ = _assert_shards_plan_handoff(
        workflow, tmp_path, real_so,
    )
    _assert_shards_run_handoff(workflow, tmp_path, repo, runner_tmp, cargo_log, plan_env, orig_toolchain)
