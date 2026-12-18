"""tools/rust_gates.py, train CI's gates over Rime's Rust: each gate's key reads what its verdict rests on and
nothing else, a green is kept by its key and a red never, and every harness Kani's compiler lists is verified
in its shard's time."""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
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


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


def test_a_gates_key_reads_rust_its_toolchain_and_its_own_tool_and_nothing_else(gates, tmp_path, monkeypatch):
    """A gate's key moves with rust/ (committed, changed in the working tree or untracked), its toolchain's
    pin and install and its own tool script; another gate's tool, a file outside them, and a build's output
    git ignores leave it."""
    root = tmp_path / "checkout"
    registry = (("rust-test", "test"), ("rust-miri", "miri -p a"), ("rust-kani-1", "kani --shard 1/2"),
                ("rust-kani-2", "kani --shard 2/2"))
    laid(root, {"rust/crates/a/src/lib.rs": "pub fn a() {}\n", "rust-toolchain.toml": "[toolchain]\n",
                "tools/rust_toolchain.sh": "", "tools/kani.sh": "", "tools/miri.sh": "",
                "tools/aeneas_lean.sh": "", "README.md": "", ".gitignore": "/rust/target/\n",
                "tools/check_gates": "".join(f'{name}\t"$PYTHON" tools/rust_gates.py {args}\n'
                                             for name, args in registry)})
    shutil.copy(TOOL, root / "tools/rust_gates.py")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")

    def keyed() -> dict[str, str]:
        return {gate: held["key"] for gate, held in gates.keys(root).items()}

    first = keyed()
    assert len(set(first.values())) == 4
    assert {held["family"] for held in gates.keys(root).values()} == {"test", "miri", "kani"}
    (root / "README.md").write_text("changed\n")
    laid(root, {"rust/target/debug/a.rlib": "built"})
    assert keyed() == first
    (root / "tools/kani.sh").write_text("# a new release\n")
    moved = keyed()
    assert [gate for gate in first if moved[gate] != first[gate]] == ["rust-kani-1", "rust-kani-2"]
    for change in ({"rust/crates/a/src/lib.rs": "pub fn a() -> u8 { 1 }\n"}, {"rust/crates/a/src/new.rs": ""},
                   {"tools/rust_toolchain.sh": "# another rustup\n"}):
        before = keyed()
        laid(root, change)
        assert all(keyed()[gate] != before[gate] for gate in before)
    # The workflow's one reading of a verdict, of a checkout's keys: a gate is kept where main holds its
    # runner's cache at its key, and only there, the cache main's caches are queried by beginning with the
    # runner's prefix.
    now = keyed()
    monkeypatch.setattr(gates, "ROOT", root)
    saved = tmp_path / "kept.txt"
    saved.write_text(f'{gates.cached("Linux", now["rust-test"])}\n'
                     f'{gates.cached("macOS", now["rust-miri"])}\n')
    (tmp_path / "keys.json").write_text(run_main(gates, ["keys"]))
    read = json.loads(run_main(gates, ["verdicts", "--runner", "Linux", "--kept", str(saved),
                                       "--keys", str(tmp_path / "keys.json")]))
    assert {gate: held["kept"] for gate, held in read.items()} == {
        "rust-test": True, "rust-miri": False, "rust-kani-1": False, "rust-kani-2": False}
    assert all(held["cache"].startswith(run_main(gates, ["caches", "--runner", "Linux"]).strip())
               and held["key"] == now[gate] for gate, held in read.items())
    # A checkout's keys are its gates' keys and families alone, the map a workflow of any commit reads.
    assert json.loads(run_main(gates, ["keys"])) == gates.keys(root)


def run_main(gates, argv: list[str]) -> str:
    """What `gates.main(argv)` prints, its exit 0."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert gates.main(argv) == 0
    return out.getvalue()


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
