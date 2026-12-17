"""tools/rust_gates.py, train CI's gates over Rime's Rust: each gate's key reads what its verdict rests on and
nothing else, a green is kept by its key and a red never, and every harness Kani's compiler lists is verified
in its shard's time."""

import importlib.util
import json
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


def test_a_gates_key_reads_rust_its_toolchain_and_its_own_tool_and_nothing_else(gates, tmp_path):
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
    infrastructure's, its check unrun and nothing kept; one installed on a later try is checked."""
    installs = iter([1, 1, 1, 1, 0, 0])
    tried = []
    monkeypatch.setattr(gates, "ran", lambda argv: tried.append(argv) or next(installs))
    monkeypatch.setattr(gates.time, "sleep", lambda seconds: None)
    checks = []
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == gates.INFRA
    assert len(tried) == gates.INSTALL_TRIES and not checks
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == 0
    assert checks == [1] and gates.gated("k", lambda: 1, None) == 0


class Kani:
    """tools/kani.sh as `verified` starts it, offline in a session of its own: `list` writes kani-list.json
    where it runs (its crate's directory), its harnesses `listed`'s; a verifying run's argv kept, its
    exit `code`; a run of `slow` never ends on its own, and one `interrupted` is interrupted (Ctrl-C) as
    it is awaited."""

    runs: ClassVar[list[list[str]]] = []
    listed: ClassVar[dict[str, list[str]]] = {}
    code = 0
    slow = False
    interrupted = False

    def __init__(self, argv, cwd, env, start_new_session):
        # Run as the kernel's first choice out of memory, through `sh -c OOM_FIRST sh`.
        assert start_new_session and env["CARGO_NET_OFFLINE"] == "true" and argv[:2] == ["sh", "-c"]
        assert "oom_score_adj" in argv[2] and argv[3] == "sh"
        argv = argv[4:]
        self.pid, self.argv = 4242, argv
        if argv[2] == "list":
            assert argv[-2:] == ["-Z", "stubbing"]
            crate = Path(cwd).name
            (Path(cwd) / "kani-list.json").write_text(json.dumps({
                "standard-harnesses": {f"crates/{crate}/src/lib.rs": Kani.listed[crate]},
                "contract-harnesses": {}}))
        else:
            Kani.runs.append(argv)

    def wait(self, timeout=None):
        if timeout is not None and self.argv[2] != "list":
            if Kani.interrupted:
                raise KeyboardInterrupt
            if Kani.slow:
                raise subprocess.TimeoutExpired(self.argv, timeout)
        return 0 if self.argv[2] == "list" else Kani.code


def test_a_kani_shard_verifies_its_share_of_the_harnesses_kani_lists_and_is_red_past_its_time(
        gates, monkeypatch, tmp_path):
    """A shard's harnesses are those Kani's own compiler lists of each crate, contracts' among them, one
    list at a time in its crate's directory with the unstable features the workspace's Kani metadata
    enables, sorted and dealt in turn, each crate's share verified by their exact names over the
    workspace's manifest, a crate that declares `kani-pure` built with it; red where Kani fails, and
    where the shard outruns its time. However a run ends, interrupted among them, its whole process
    group is killed."""
    root = tmp_path / "checkout"
    laid(root, {"rust/Cargo.toml": '[workspace]\nmembers = ["crates/pure", "crates/plain"]\n'
                                   '[workspace.metadata.kani.unstable]\nstubbing = true\n',
                "rust/crates/pure/Cargo.toml": '[package]\nname = "pure"\n[features]\nkani-pure = []\n',
                "rust/crates/plain/Cargo.toml": '[package]\nname = "plain"\n'})
    monkeypatch.setattr(gates, "ROOT", root)
    monkeypatch.setattr(gates, "installed", lambda gate: True)
    monkeypatch.setattr(gates.subprocess, "Popen", Kani)
    monkeypatch.setattr(gates, "LISTING", tmp_path / "kani-list.lock")
    monkeypatch.setattr(Kani, "runs", [])
    monkeypatch.setattr(Kani, "listed", {"pure": ["store::kani_proofs::b", "store::kani_proofs::a"],
                                         "plain": ["kani_proofs::c"]})
    killed = []
    monkeypatch.setattr(gates.os, "killpg", lambda pid, signal: killed.append(pid))
    assert gates.verified(1, 2) == 0 and gates.verified(2, 2) == 0
    by_crate = {run[run.index("-p") + 1]: run for run in Kani.runs}
    assert all(run[run.index("--manifest-path") + 1] == "rust/Cargo.toml" for run in Kani.runs)
    assert "kani-pure" in by_crate["pure"] and "--features" not in by_crate["plain"]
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
