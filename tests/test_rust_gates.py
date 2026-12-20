"""tools/rust_gates.py, train CI's gates over Rime's Rust: each gate's key reads what its verdict rests on and
nothing else, a green is kept by its key and a red never, and every harness Kani's compiler lists is verified
in its shard's time."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
from test_sync_tree import laid

TOOL = Path(__file__).parents[1] / "tools/rust_gates.py"


@pytest.fixture
def gates(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("rust_gates", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "VERDICTS", tmp_path / "verdicts")
    return module


def test_a_green_is_kept_by_its_key_on_the_machine_and_in_the_store_and_a_red_never(gates):
    """A check green once at a key is not run again there, on this machine or wherever the CI store holds
    the key; a red check keeps nothing and runs again."""
    held: dict[str, bytes] = {}
    records = types.SimpleNamespace(recorded=lambda key, token: {} if key in held else None,
                                    written=lambda key, token, body: held.__setitem__(key, body))
    runs = []

    def check(code: int):
        return lambda: runs.append(code) or code

    assert gates.gated("k1", check(1), (records, "token")) == 1
    assert gates.gated("k1", check(0), (records, "token")) == 0
    assert gates.gated("k1", check(1), (records, "token")) == 0
    assert runs == [1, 0] and set(held) == {f"{gates.STORE}/k1"}
    held[f"{gates.STORE}/k2"] = b"{}"
    assert gates.gated("k2", check(1), (records, "token")) == 0
    assert gates.gated("k3", check(0), None) == 0 and gates.gated("k3", check(1), None) == 0
    assert runs == [1, 0, 0]


def test_a_gate_whose_tools_never_install_is_infra_and_its_check_never_runs(gates, monkeypatch):
    """A gate's install is tried again on failure (a release server's 504); one that never installs exits 75,
    infrastructure's, its check unrun and nothing kept; one installed on a later try is checked; one that
    refuses the commit's own inputs is the commit's red."""
    installs = iter([1, 1, 1, 1, 0, 0])
    tried = []
    monkeypatch.setattr(gates, "ran", lambda argv: tried.append(argv) or next(installs))
    monkeypatch.setattr(gates.time, "sleep", lambda seconds: None)
    checks = []
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == gates.INFRA
    assert len(tried) == gates.INSTALL_TRIES and not checks
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == 0
    assert checks == [1] and gates.gated("k", lambda: 1, None) == 0
    # An install that refuses the commit's own inputs (a Lean manifest resolving another Aeneas) is its red,
    # at once: never retried, never infrastructure's, its check unrun.
    tried.clear()
    installs = iter([gates.REFUSED])
    assert gates.checked("lean", lambda: checks.append(2) or 0) == 1
    assert len(tried) == 1 and checks == [1]


def test_a_lean_pin_the_commit_gets_wrong_is_its_red_and_a_machines_failure_is_not(gates, tmp_path):
    """tools/aeneas_lean.sh's install (--setup) refuses a lake-manifest.json resolving another Aeneas than
    lakefile.toml pins, or one that does not parse or is not shaped as one (a lakefile's `[require]` table for
    its `[[require]]` list among them), with `REFUSED`, the commit's red, before it installs or fetches
    anything; a manifest it cannot read, or no Python to read it, is the machine's failure instead."""
    manifest = json.loads((TOOL.parents[1] / "rust/lean/lake-manifest.json").read_text())
    for package in manifest["packages"]:
        if package["name"] == "aeneas":
            package["rev"] = "0" * 40
    no_python = tmp_path / "no-python"
    no_python.mkdir()
    (no_python / "python3").write_text("#!/bin/sh\nexit 127\n")
    (no_python / "python3").chmod(0o755)
    lakefile = (TOOL.parents[1] / "rust/lean/lakefile.toml").read_text()
    for case, required, laid_out, path, refused in (
            ("another", lakefile, json.dumps(manifest), os.environ["PATH"], "resolves aeneas to"),
            ("garbled", lakefile, "{", os.environ["PATH"], "does not parse"),
            ("no-packages", lakefile, '{"packages": null}', os.environ["PATH"], "is not a list of tables"),
            ("not-a-table", lakefile, "[]", os.environ["PATH"], "is not a table"),
            ("one-require", '[require]\nname = "aeneas"\n', "{}", os.environ["PATH"],
             "is not a list of tables"),
            ("unreadable", lakefile, None, os.environ["PATH"], None),
            ("no-python", lakefile, json.dumps(manifest), f"{no_python}:{os.environ['PATH']}", None)):
        root = tmp_path / case
        (root / "tools").mkdir(parents=True)
        (root / "rust/lean").mkdir(parents=True)
        shutil.copy(TOOL.parent / "aeneas_lean.sh", root / "tools")
        (root / "rust/lean/lakefile.toml").write_text(required)
        if laid_out is None:
            (root / "rust/lean/lake-manifest.json").mkdir()
        else:
            (root / "rust/lean/lake-manifest.json").write_text(laid_out)
        home = tmp_path / f"verify-{case}"
        env = {**os.environ, "DEW_VERIFY_HOME": str(home), "HOME": str(tmp_path), "PATH": path}
        done = subprocess.run(["sh", "tools/aeneas_lean.sh", "--setup"], cwd=root, capture_output=True,
                              text=True, env=env)
        assert done.returncode != 0, (case, done)
        assert (done.returncode == gates.REFUSED) == (refused is not None), (case, done)
        assert (refused is None or refused in done.stderr) and not home.exists(), (case, done.stderr)


class Kani:
    """tools/kani.sh as `verified` starts it, offline in a session of its own: `list` writes kani-list.json
    where it runs, its package's harnesses `listed`'s, and keeps where that was and the toolchain file it
    found there; a verifying run's argv kept, its exit `code`; a run of `slow` never ends on its own, and
    one `interrupted` is interrupted (Ctrl-C) as it is awaited."""

    runs: ClassVar[list[list[str]]] = []
    lists: ClassVar[list[tuple[list[str], Path, str]]] = []
    listed: ClassVar[dict[str, list[str]]] = {}
    code = 0
    slow = False
    interrupted = False

    def __init__(self, argv, cwd, env, start_new_session):
        # Run as the kernel's first choice out of memory, through `sh -c OOM_FIRST sh`.
        assert start_new_session and env["CARGO_NET_OFFLINE"] == "true" and argv[:2] == ["sh", "-c"]
        assert "oom_score_adj" in argv[2] and argv[3] == "sh"
        argv = argv[4:]
        self.pid, self.argv, self.listing = 4242, argv, "list" in argv
        # Kani's -p takes every word up to the next option: one package, then an option.
        assert argv[argv.index("-p") + 2].startswith("-")
        if self.listing:
            assert argv[-2:] == ["-Z", "stubbing"]
            crate = argv[argv.index("-p") + 1]
            Kani.lists.append((argv, Path(cwd), (Path(cwd) / "rust-toolchain.toml").read_text()))
            (Path(cwd) / "kani-list.json").write_text(json.dumps({
                "standard-harnesses": {f"crates/{crate}/src/lib.rs": Kani.listed[crate]},
                "contract-harnesses": {}}))
        else:
            Kani.runs.append(argv)

    def wait(self, timeout=None):
        if timeout is not None and not self.listing:
            if Kani.interrupted:
                raise KeyboardInterrupt
            if Kani.slow:
                raise subprocess.TimeoutExpired(self.argv, timeout)
        return 0 if self.listing else Kani.code


def test_a_kani_shard_verifies_its_share_of_the_harnesses_kani_lists_and_is_red_past_its_time(
        gates, monkeypatch, tmp_path):
    """A shard's harnesses are those Kani's own compiler lists of each crate, contracts' among them, built as
    it verifies them, each list in a directory of its own outside the checkout (beside the checkout's
    toolchain file, gone once read) with the unstable features the workspace's Kani metadata enables, sorted
    and dealt in turn, each crate's share verified by their exact names over the workspace's manifest, a
    crate that declares `kani-pure` built with it; red where Kani fails, and where the shard outruns its
    time. However a run ends, interrupted among them, its whole process group is killed."""
    root = tmp_path / "checkout"
    laid(root, {"rust/Cargo.toml": '[workspace]\nmembers = ["crates/pure", "crates/plain"]\n'
                                   '[workspace.metadata.kani.unstable]\nstubbing = true\n',
                "rust/crates/pure/Cargo.toml": '[package]\nname = "pure"\n[features]\nkani-pure = []\n',
                "rust/crates/plain/Cargo.toml": '[package]\nname = "plain"\n',
                "rust-toolchain.toml": '[toolchain]\nchannel = "1.100.1"\n'})
    monkeypatch.setattr(gates, "ROOT", root)
    monkeypatch.setattr(gates, "installed", lambda gate: None)
    monkeypatch.setattr(gates.subprocess, "Popen", Kani)
    monkeypatch.setattr(Kani, "runs", [])
    monkeypatch.setattr(Kani, "lists", [])
    monkeypatch.setattr(Kani, "listed", {"pure": ["store::kani_proofs::b", "store::kani_proofs::a"],
                                         "plain": ["kani_proofs::c"]})
    killed = []
    monkeypatch.setattr(gates.os, "killpg", lambda pid, signal: killed.append(pid))
    assert gates.verified(1, 2) == 0 and gates.verified(2, 2) == 0
    by_crate = {run[run.index("-p") + 1]: run for run in Kani.runs}
    assert all(run[run.index("--manifest-path") + 1] == str(root / "rust/Cargo.toml") for run in Kani.runs)
    assert "kani-pure" in by_crate["pure"] and "--features" not in by_crate["plain"]
    # Each list builds its crate as its verification does, where nothing else lists, outside the checkout.
    for argv, _, _ in Kani.lists:
        run = by_crate[argv[argv.index("-p") + 1]]
        assert argv[2:argv.index("list")] == run[2:run.index("--exact")]
    places = [where for _, where, _ in Kani.lists]
    assert len(set(places)) == len(places) == 4 and not any(where.exists() for where in places)
    assert not any(where.is_relative_to(root) for where in places)
    assert {toolchain for _, _, toolchain in Kani.lists} == {(root / "rust-toolchain.toml").read_text()}
    ran = [run[index + 1] for run in Kani.runs for index, word in enumerate(run) if word == "--harness"]
    assert sorted(ran) == ["kani_proofs::c", "store::kani_proofs::a", "store::kani_proofs::b"]
    assert not list(root.glob("rust/crates/*/kani-list.json"))
    monkeypatch.setattr(Kani, "code", 1)
    assert gates.verified(1, 1) == 1
    monkeypatch.setattr(Kani, "code", 0)
    monkeypatch.setattr(Kani, "slow", True)
    assert gates.verified(1, 1) == 1
    monkeypatch.setattr(Kani, "interrupted", True)
    killed.clear()
    with pytest.raises(KeyboardInterrupt):
        gates.verified(1, 1)
    assert killed[-1] == 4242 and not list(root.glob("rust/crates/*/kani-list.json"))


def _assert_prunes_and_aborts_on_helper_failure(
    gates, root: Path, env: dict[str, str], tmp_path: Path,
) -> None:
    """`iter_files` prunes `rust/target` and `rust/lean` before `os.walk` descent, propagates directory scan
    errors in included subtrees, and `build_rust.sh` aborts nonzero without running Cargo or writing the
    mirror when scanning fails or `rust_inputs.py` fails on either subcommand."""
    (root / "rust/target/release").mkdir(parents=True)
    (root / "rust/target/release/huge.o").write_bytes(b"build-output")
    (root / "rust/lean/.lake/build").mkdir(parents=True)
    (root / "rust/lean/.lake/build/proof.olean").write_bytes(b"lean-output")
    visited_dirs: list[str] = []
    real_walk = gates.rust_inputs.os.walk

    def spy_walk(top, *args, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, *args, **kwargs):
            visited_dirs.append(Path(dirpath).relative_to(root).as_posix())
            yield dirpath, dirnames, filenames

    gates.rust_inputs.os.walk = spy_walk
    try:
        assert gates.rust_inputs.extension_digest(root) == gates.rust_inputs.extension_digest(root)
    finally:
        gates.rust_inputs.os.walk = real_walk
    assert not any(d.startswith(("rust/target", "rust/lean")) for d in visited_dirs), visited_dirs

    # Directory scan failure in an included subtree MUST raise (never silently produce a partial digest).
    real_scandir = gates.rust_inputs.os.scandir
    blocked = (root / "rust/crates/demo/src").resolve()

    def denying_scandir(path="."):
        if Path(path).resolve() == blocked:
            raise PermissionError(13, "Permission denied", str(path))
        return real_scandir(path)

    gates.rust_inputs.os.scandir = denying_scandir
    try:
        with pytest.raises(PermissionError):
            gates.rust_inputs.extension_digest(root)
    finally:
        gates.rust_inputs.os.scandir = real_scandir

    # Real broken input (and chmod 0o000 subtree when non-root) plus failing `sync-except` must abort
    # `build_rust.sh` nonzero with zero Cargo run and zero mirror write.
    bad_root = tmp_path / "bad-repo"
    shutil.copytree(root, bad_root)
    bad_kept, bad_seen = tmp_path / "bad-kept", tmp_path / "bad-seen"
    bad_env = {**env, "DEW_RUST_KEPT": str(bad_kept), "SEEN": str(bad_seen)}
    broken_link = bad_root / "rust/crates/demo/src/dangling.rs"
    broken_link.symlink_to("does-not-exist.rs")
    res = subprocess.run(["sh", "tools/build_rust.sh"], cwd=bad_root, env=bad_env,
                         capture_output=True, text=True)
    assert res.returncode != 0 and not bad_seen.exists() and not bad_kept.exists()
    broken_link.unlink()

    if os.geteuid() != 0:
        inaccessible = bad_root / "rust/crates/demo/src"
        inaccessible.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                gates.rust_inputs.extension_digest(bad_root)
            res = subprocess.run(["sh", "tools/build_rust.sh"], cwd=bad_root, env=bad_env,
                                 capture_output=True, text=True)
            assert res.returncode != 0 and not bad_seen.exists() and not bad_kept.exists()
        finally:
            inaccessible.chmod(0o755)

    (bad_root / "tools/rust_inputs.py").write_text(
        "import sys\n"
        "if sys.argv[1] == 'extension-digest': print('0' * 64)\n"
        "else: raise SystemExit('sync-except failed')\n",
    )
    res = subprocess.run(["sh", "tools/build_rust.sh"], cwd=bad_root, env=bad_env,
                         capture_output=True, text=True)
    assert res.returncode != 0 and not bad_seen.exists() and not bad_kept.exists()


def _assert_shards_workflow_wiring(workflow: dict) -> str:
    """Verify `shards-plan` / `shards-run` artifact & trusted-capability step ordering; return plan script."""
    plan_job = workflow["jobs"]["shards-plan"]
    run_job = workflow["jobs"]["shards-run"]
    fin_job = workflow["jobs"]["shards-finalize"]
    assert plan_job["outputs"]["rust_artifact"] == "${{ steps.rust.outputs.artifact }}"
    assert plan_job["outputs"]["rust_source"] == "${{ steps.rust.outputs.source }}"
    assert plan_job["outputs"]["rust_rejected"] == "${{ steps.rust.outputs.rejected }}"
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
    return next(s for s in plan_job["steps"] if s.get("id") == "rust")["run"]


def _parse_gh_out(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)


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
    workflow: dict, plan_script: str, repo: Path, tmp_path: Path, plan_env: dict[str, str],
    cargo_log: Path, real_entry: Path, real_receipt: Path, real_so: Path, stale_dir: Path,
    real_key: str,
) -> None:
    """Verify `shards-plan` failure modes: untouched publisher-verified binary failing to load aborts with
    zero rebuilds, same-key 0-byte warm entry overwritten by fresh bad build exits after 1 build without
    retrying while still reporting the ingress rejection to `shards-finalize`, and producer failure aborts
    without emitting `artifact=true`."""
    # Untouched warm-cache binary + receipt failing import (runner loader error) -> 0 rebuilds, cache kept.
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
    loader_out.write_text("")
    loader_tmp.mkdir()
    cargo_log.write_text("")
    loader_fail = subprocess.run(
        ["bash", "-c", plan_script], cwd=repo, capture_output=True, text=True,
        env={
            **plan_env, "PATH": f"{broken_bin}:{plan_env['PATH']}",
            "RUNNER_TEMP": str(loader_tmp), "GITHUB_OUTPUT": str(loader_out),
        },
    )
    assert loader_fail.returncode != 0
    assert _parse_gh_out(loader_out) == {"rejected": ""}
    assert cargo_log.read_text() == ""
    assert real_entry.read_bytes() == real_so.read_bytes() and real_receipt.is_file()
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    # Same-key 0-byte warm entry overwritten by fresh bad build -> 1 build only, no artifact, and
    # the ingress rejection still reaches `shards-finalize`'s receipt.
    bad_out, bad_tmp = tmp_path / "plan-gh-out-bad", tmp_path / "runner-tmp-bad"
    bad_out.write_text("")
    bad_tmp.mkdir()
    real_entry.write_bytes(b"")
    cargo_log.write_text("")
    bad_plan = subprocess.run(
        ["bash", "-c", plan_script], cwd=repo, capture_output=True, text=True,
        env={**plan_env, "RUNNER_TEMP": str(bad_tmp), "GITHUB_OUTPUT": str(bad_out),
             "BAD_ELF": "1", "CARGO_TAG": "bad build"},
    )
    bad_parsed = _parse_gh_out(bad_out)
    assert bad_plan.returncode != 0
    assert bad_parsed == {"rejected": f"{real_key}:empty-entry"}
    assert _run_finalize_receipt(workflow, tmp_path, "bad", bad_parsed)["rust_handoff"] == {
        "source": None, "rejected": [f"{real_key}:empty-entry"],
    }
    assert cargo_log.read_text().splitlines() == ["bad build"]
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    # Producer exit failure (even after writing valid `src/_rime.abi3.so`) aborts immediately.
    real_entry.unlink(missing_ok=True)
    bad_out.write_text("")
    bad_prod = subprocess.run(
        ["bash", "-c", plan_script], cwd=repo, capture_output=True, text=True,
        env={**plan_env, "RUNNER_TEMP": str(bad_tmp), "GITHUB_OUTPUT": str(bad_out),
             "FAIL_AFTER_DEST": str(repo / "src/_rime.abi3.so")},
    )
    assert bad_prod.returncode != 0 and "artifact" not in _parse_gh_out(bad_out)


def _assert_shards_plan_receipt_ingress(
    workflow: dict, tmp_path: Path, plan_script: str, repo: Path, runner_tmp: Path,
    plan_env: dict[str, str], cargo_log: Path, gh_out: Path, real_entry: Path,
    real_receipt: Path, real_so: Path, expected_so_sha: str, stale_dir: Path, real_key: str,
) -> None:
    """Verify trusted cache-ingress receipt checks: importable byte mismatch rebuilds once,
    receipt-verified warm hit builds nothing, and missing receipt rebuilds once."""
    alt_so = real_so.read_bytes() + b"\x00"
    assert hashlib.sha256(alt_so).hexdigest() != expected_so_sha
    real_entry.parent.mkdir(parents=True, exist_ok=True)
    real_entry.write_bytes(alt_so)
    real_receipt.write_text(expected_so_sha + "\n")
    # Prove the alternate entry imports on its own so post-import checks cannot catch it.
    subprocess.run(
        [
            sys.executable, "-c",
            "import importlib.util, sys; s = importlib.util.spec_from_file_location('_rime', sys.argv[1]); "
            "assert s and s.loader; m = importlib.util.module_from_spec(s); s.loader.exec_module(m)",
            str(real_entry),
        ],
        check=True,
    )
    (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
    cargo_log.write_text("")
    subprocess.run(["bash", "-c", plan_script], cwd=repo, env=plan_env, check=True)
    mismatch_out = _parse_gh_out(gh_out)
    assert mismatch_out == {
        "artifact": "true", "source": "rebuilt", "rejected": f"{real_key}:digest-mismatch",
    }
    assert _run_finalize_receipt(workflow, tmp_path, "mismatch", mismatch_out)["rust_handoff"] == {
        "source": "rebuilt", "rejected": [f"{real_key}:digest-mismatch"],
    }
    assert cargo_log.read_text().splitlines() == ["cargo ran"]
    assert [p.name for p in (runner_tmp / "rust-handoff/prebuilt").iterdir()] == [real_key]
    assert (runner_tmp / "rust-handoff/_rime.abi3.so").read_bytes() == real_so.read_bytes()
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"

    # Valid warm hit matching the publisher receipt -> zero Cargo rebuilds and source=cached.
    real_receipt.write_text(expected_so_sha + "\n")
    (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
    cargo_log.write_text("")
    gh_out.write_text("")
    subprocess.run(["bash", "-c", plan_script], cwd=repo, env=plan_env, check=True)
    cached_out = _parse_gh_out(gh_out)
    assert cached_out == {"artifact": "true", "source": "cached", "rejected": ""}
    assert _run_finalize_receipt(workflow, tmp_path, "cached", cached_out)["rust_handoff"] == {
        "source": "cached", "rejected": [],
    }
    assert cargo_log.read_text() == ""
    assert (runner_tmp / "rust-handoff/_rime.abi3.so").read_bytes() == real_so.read_bytes()

    # Missing receipt on an importable warm entry -> reported, purged at ingress, and rebuilt once.
    real_receipt.unlink()
    (repo / "src/_rime.abi3.so").unlink(missing_ok=True)
    cargo_log.write_text("")
    gh_out.write_text("")
    subprocess.run(["bash", "-c", plan_script], cwd=repo, env=plan_env, check=True)
    missing_out = _parse_gh_out(gh_out)
    assert missing_out == {
        "artifact": "true", "source": "rebuilt", "rejected": f"{real_key}:missing-or-symlink-receipt",
    }
    assert _run_finalize_receipt(workflow, tmp_path, "missing", missing_out)["rust_handoff"] == {
        "source": "rebuilt", "rejected": [f"{real_key}:missing-or-symlink-receipt"],
    }
    assert cargo_log.read_text().splitlines() == ["cargo ran"]
    assert (runner_tmp / "rust-handoff/_rime.abi3.so").read_bytes() == real_so.read_bytes()
    assert (stale_dir / "_rime.abi3.so").read_bytes() == b"stale-entry"


def _assert_shards_plan_handoff(
    workflow: dict, tmp_path: Path, real_so: Path,
) -> tuple[Path, Path, Path, dict[str, str], str, str, str]:
    """Execute the real `shards-plan` Rust-build step from `train-gha.yml`: importable mismatched
    and unreceipted cache entries are purged at trusted ingress and rebuilt once, verified hits
    stage with zero Cargo builds, and verified loader failures abort without rebuilding."""
    plan_script = _assert_shards_workflow_wiring(workflow)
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
        shutil.copy(TOOL.parent / name, repo / "tools" / name)
    (repo / "rust/crates/rime-highs").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        TOOL.parents[1] / "rust/crates/rime-highs/highs_archive.py",
        repo / "rust/crates/rime-highs/highs_archive.py",
    )
    for name in ("capabilities.json", "capabilities.py", "invocation.py", "session.py", "shard_task.py"):
        shutil.copy(TOOL.parent / "armada" / name, repo / "tools/armada" / name)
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

    warm_script = next(
        s for s in workflow["jobs"]["warm-cache"]["steps"] if s.get("name") == "Build rust/'s extension"
    )["run"]
    subprocess.run(["bash", "-c", warm_script], cwd=repo, env=plan_env, check=True)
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
        workflow, plan_script, repo, tmp_path, plan_env, cargo_log,
        real_entry, real_receipt, real_so, stale_dir, real_key,
    )
    _assert_shards_plan_receipt_ingress(
        workflow, tmp_path, plan_script, repo, runner_tmp, plan_env, cargo_log, gh_out,
        real_entry, real_receipt, real_so, expected_so_sha, stale_dir, real_key,
    )
    return repo, runner_tmp, cargo_log, plan_env, plan_script, orig_toolchain, real_key


def _resolve_rust_cap(cap_script: str, target_repo: Path, sha: str, base_env: dict[str, str],
                      out_file: Path) -> str:
    tools_dir = target_repo / ".gha-workflow-tools/tools/armada"
    tools_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOOL.parent / "armada/capabilities.py", tools_dir / "capabilities.py")
    # Candidate CWD shadow (`json.py`) must be ignored by `python3 -I -S` (row 17995).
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
    tmp_path: Path, legacy_repo: Path, cargo_log: Path, plan_env: dict[str, str],
    plan_script_miss: str, cap_script: str, run_script: str, orig_toolchain: str, shards_payload: str,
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
    hist_out.write_text("")
    hist_plan_env = {
        **plan_env, "HOME": str(hist_home), "RUNNER_TEMP": str(hist_tmp), "GITHUB_OUTPUT": str(hist_out),
    }
    subprocess.run(["bash", "-c", plan_script_miss], cwd=hist_repo, check=True, env=hist_plan_env)
    assert "artifact=true" in hist_out.read_text().splitlines()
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
    plan_env: dict[str, str], plan_script_miss: str, orig_toolchain: str,
) -> None:
    """Execute the real `shards-run` driver from `train-gha.yml` with Cargo trapped: modern and legacy
    pre-helper shards consume the verified handoff with zero Cargo; missing handoff fails before
    launching tasks and wrong-key legacy handoff fails closed without invoking Cargo (row 17986)."""
    import base64
    import gzip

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
    leg_out.write_text("")
    subprocess.run(
        ["bash", "-c", plan_script_miss], cwd=legacy_repo, check=True,
        env={**plan_env, "RUNNER_TEMP": str(leg_tmp), "GITHUB_OUTPUT": str(leg_out)},
    )
    assert "artifact=true" in leg_out.read_text().splitlines()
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
        tmp_path, legacy_repo, cargo_log, plan_env, plan_script_miss, cap_script, run_script,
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
    """Shared pinned-blob capability parser (`tools/armada/capabilities.py`, row 17995) accepts only
    regular Git blobs and integer opt-ins, rejecting symlinks, floats, and invalid JSON."""
    spec = importlib.util.spec_from_file_location("armada_caps", TOOL.parent / "armada/capabilities.py")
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


def _assert_shards_plan_and_run_handoff(workflow: dict, tmp_path: Path) -> None:
    _assert_capabilities_parser(tmp_path)
    real_so = TOOL.parents[1] / "src/_rime.abi3.so"
    assert real_so.is_file() and real_so.stat().st_size > 0
    repo, runner_tmp, cargo_log, plan_env, plan_script_miss, orig_toolchain, _ = _assert_shards_plan_handoff(
        workflow, tmp_path, real_so,
    )
    _assert_shards_run_handoff(workflow, tmp_path, repo, runner_tmp, cargo_log, plan_env, plan_script_miss,
                               orig_toolchain)


def _assert_workflow_uses_canonical_rust_inputs(gates, root: Path, tmp_path: Path) -> None:
    import yaml

    synced_texts: dict[str, str] = {}
    for rel, cmd, renderer, drop in (
        (".github/workflows/train-gha.yml", "sync-workflow", gates.rust_inputs.render_workflow_paths,
         "      - licenses/highs-LICENSE\n"),
        ("MANIFEST.in", "sync-manifest", gates.rust_inputs.render_manifest, " licenses/highs-LICENSE"),
    ):
        text = (TOOL.parents[1] / rel).read_text()
        assert renderer(text) == text
        stale = tmp_path / f"stale-{Path(rel).name}"
        stale.write_text(text.replace(drop, ""))
        subprocess.run([sys.executable, str(root / "tools/rust_inputs.py"), cmd, str(stale)], check=True)
        assert stale.read_text() == text
        synced_texts[rel] = text
    workflow = yaml.safe_load(synced_texts[".github/workflows/train-gha.yml"])
    expected_globs = list(gates.rust_inputs.gha_extension_globs())
    on_block = workflow.get("on") or workflow.get(True)
    push_paths = on_block["push"]["paths"]
    for pattern in expected_globs:
        assert pattern in push_paths, (pattern, push_paths)
    for job_name in ("warm-cache", "lint-shard", "shards-plan"):
        steps = workflow["jobs"][job_name]["steps"]
        key_step = next(step for step in steps if step.get("id") == "rust-key")
        assert "tools/rust_inputs.py extension-digest" in key_step["run"], (job_name, key_step)
        rust_cache_steps = [
            step for step in steps
            if str(step.get("uses", "")).startswith("actions/cache/")
            and (step.get("with") or {}).get("path") == "~/.cache/dew/rust-artifacts"
        ]
        assert rust_cache_steps, job_name
        for step in rust_cache_steps:
            assert step["with"]["key"] == "${{ steps.rust-key.outputs.key }}", (job_name, step)
            assert "steps.rust-key.outputs.key != ''" in str(step.get("if", "")), (job_name, step)
    key_script = next(
        s for s in workflow["jobs"]["warm-cache"]["steps"] if s.get("id") == "rust-key"
    )["run"].replace("${{ runner.os }}", "Linux")
    gh_out = tmp_path / "gh-out-modern"
    gh_out.write_text("")
    subprocess.run(["bash", "-c", key_script], cwd=root, check=True,
                   env={**os.environ, "GITHUB_OUTPUT": str(gh_out)})
    expected_digest = gates.rust_inputs.extension_digest(root).hex()
    assert gh_out.read_text().strip() == f"key=rust-v3-Linux-{expected_digest}"

    legacy_root = tmp_path / "legacy-pre-helper"
    laid(legacy_root, {"rust/Cargo.toml": "[workspace]\n", "tools/build_rust.sh": "#!/bin/sh\n"})
    gh_out_legacy = tmp_path / "gh-out-legacy"
    gh_out_legacy.write_text("")
    subprocess.run(["bash", "-c", key_script], cwd=legacy_root, check=True,
                   env={**os.environ, "GITHUB_OUTPUT": str(gh_out_legacy)})
    assert gh_out_legacy.read_text() == ""

    (legacy_root / "tools/rust_inputs.py").write_text("raise SystemExit('broken helper')\n")
    gh_out_broken = tmp_path / "gh-out-broken"
    gh_out_broken.write_text("")
    broken = subprocess.run(["bash", "-c", key_script], cwd=legacy_root, capture_output=True, text=True,
                            env={**os.environ, "GITHUB_OUTPUT": str(gh_out_broken)})
    assert broken.returncode != 0 and gh_out_broken.read_text() == ""
    _assert_shards_plan_and_run_handoff(workflow, tmp_path)


def test_cargo_keys_include_highs_license_and_exclude_lean_across_gates_build_and_workflow(gates, tmp_path):
    """Canonical Cargo build inputs (`tools/rust_inputs.py`) include `licenses/highs-LICENSE` and exclude
    `rust/lean/` across `tools/rust_gates.py`, `tools/build_rust.sh`, and `.github/workflows/train-gha.yml`:
    a Lean-only edit re-keys only `lean` (leaving Cargo gates and `build_rust.sh` warm), while a
    `licenses/highs-LICENSE` edit re-keys every Rust gate and triggers a fresh extension build."""
    root = tmp_path / "repo"
    laid(root, {
        "rust/Cargo.toml": "[workspace]\n",
        "rust/crates/demo/src/lib.rs": "pub fn f() {}\n",
        "rust/lean/Proof.lean": "theorem t : True := trivial\n",
        "rust-toolchain.toml": '[toolchain]\nchannel = "1.90"\n',
        "licenses/highs-LICENSE": "MIT v1\n",
        "tools/rust_toolchain.sh": (
            'echo "cargo ran" >> "$SEEN"\n'
            'mkdir -p "$CARGO_TARGET_DIR/release" && echo built > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        ),
        "tools/aeneas_lean.sh": "#!/bin/sh\n",
        "tools/miri.sh": "#!/bin/sh\n",
        "tools/kani.sh": "#!/bin/sh\n",
    })
    for name in ("build_rust.sh", "sync_tree.py", "rust_inputs.py", "rust_gates.py"):
        shutil.copy(TOOL.parent / name, root / "tools" / name)
    (root / "rust/crates/rime-highs").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        TOOL.parents[1] / "rust/crates/rime-highs/highs_archive.py",
        root / "rust/crates/rime-highs/highs_archive.py",
    )
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"],
                ["git", "config", "user.name", "t"], ["git", "add", "."], ["git", "commit", "-qm", "base"]):
        subprocess.run(cmd, cwd=root, check=True)

    kept, home, seen = tmp_path / "kept", tmp_path / "home", tmp_path / "seen"
    cleared = ("CARGO_TARGET_DIR", "DEW_RUST_KEPT", "DEW_RUST_PREBUILT", "DEW_RUST_HOME")
    env = {**{k: v for k, v in os.environ.items() if k not in cleared},
           "HOME": str(tmp_path), "DEW_RUST_HOME": str(home), "DEW_RUST_KEPT": str(kept), "SEEN": str(seen)}
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=root, env=env, check=True)
    assert seen.read_text().splitlines() == ["cargo ran"]

    base_keys = {g: gates.key(root, [g]) for g in ("test", "miri", "kani", "lean")}

    # Lean-only edit: changes ONLY `lean` gate key; Cargo gates stay identical and `build_rust.sh` hits cache.
    (root / "rust/lean/Proof.lean").write_text("theorem t : True := trivial\n-- updated\n")
    lean_keys = {g: gates.key(root, [g]) for g in ("test", "miri", "kani", "lean")}
    assert lean_keys["lean"] != base_keys["lean"]
    for g in ("test", "miri", "kani"):
        assert lean_keys[g] == base_keys[g]
    (root / "src/_rime.abi3.so").unlink()
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=root, env=env, check=True)
    assert seen.read_text().splitlines() == ["cargo ran"]

    # `licenses/highs-LICENSE` edit: changes EVERY Rust gate key and forces `build_rust.sh` to rebuild.
    (root / "licenses/highs-LICENSE").write_text("MIT v2\n")
    lic_keys = {g: gates.key(root, [g]) for g in ("test", "miri", "kani", "lean")}
    for g in ("test", "miri", "kani", "lean"):
        assert lic_keys[g] != lean_keys[g]
    (root / "src/_rime.abi3.so").unlink()
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=root, env=env, check=True)
    assert seen.read_text().splitlines() == ["cargo ran", "cargo ran"]

    # Build-script edit (`tools/rust_toolchain.sh`, executed by `build_rust.sh`): changes BOTH
    # `rust_inputs.extension_digest` AND `build_rust.sh`'s local mirror key, forcing a fresh build.
    before_tool_digest = gates.rust_inputs.extension_digest(root)
    (root / "tools/rust_toolchain.sh").write_text(
        (root / "tools/rust_toolchain.sh").read_text() + "# toolchain updated\n",
    )
    assert gates.rust_inputs.extension_digest(root) != before_tool_digest
    (root / "src/_rime.abi3.so").unlink()
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=root, env=env, check=True)
    assert seen.read_text().splitlines() == ["cargo ran", "cargo ran", "cargo ran"]

    _assert_prunes_and_aborts_on_helper_failure(gates, root, env, tmp_path)
    _assert_workflow_uses_canonical_rust_inputs(gates, root, tmp_path)
