"""tools/rust_gates.py, train CI's gates over Rime's Rust: each gate's key reads what its verdict rests on and
nothing else, a green is kept by its key and a red never, and Kani's harnesses are found whole, each
checked."""

import importlib.util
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
    installs = iter([1, 1, 1, 1, 0])
    tried = []
    monkeypatch.setattr(gates, "ran", lambda argv: tried.append(argv) or next(installs))
    monkeypatch.setattr(gates.time, "sleep", lambda seconds: None)
    checks = []
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == gates.INFRA
    assert len(tried) == gates.INSTALL_TRIES and not checks
    assert gates.gated("k", lambda: gates.checked("kani", lambda: checks.append(1) or 0), None) == 0
    assert checks == [1] and gates.gated("k", lambda: 1, None) == 0


RUST_SOURCES = {
    "src/lib.rs": """//! #[kani::proof] in a doc comment is no harness.
/* nested /* #[kani::proof] */ still a comment */
pub mod extract;
const NOTE: &str = "#[kani::proof] in a string";
const RAW: &str = r#"#[kani::proof] in "a raw" string"#;
const BRACE: char = '{';
pub fn keep<'a>(text: &'a str) -> &'a str { text }

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(3)]
    fn verify_root() { let _ = keep("}"); }
}
""",
    "src/extract/mod.rs": """pub mod flat;
#[cfg(kani)]
mod kani_proofs {
    mod inner {
        #[kani::proof]
        pub fn verify_inner() {}
    }
    #[kani::proof_for_contract(crate::extract::flat::f)]
    fn verify_contract() {}
}
""",
    "src/extract/flat.rs": """pub fn f() {}
#[cfg(kani)]
mod kani_proofs {
    #[kani::proof]
    #[kani::solver(cadical)]
    fn verify_flat() {}
}
""",
}


def test_every_kani_harness_is_found_by_its_path_and_one_no_harness_reads_refuses_the_crate(gates, tmp_path):
    """Harnesses are named by their file's modules and the inline modules around them, contracts' among
    them; a mention in a comment, a string or a raw string is none; a `kani::proof` that is no harness's
    attribute on a fn (a cfg_attr's) refuses the crate rather than leaving a harness unverified."""
    crate = tmp_path / "crate"
    laid(crate, RUST_SOURCES)
    assert gates.harnesses(crate / "src") == [
        "extract::flat::kani_proofs::verify_flat", "extract::kani_proofs::inner::verify_inner",
        "extract::kani_proofs::verify_contract", "kani_proofs::verify_root"]
    laid(crate, {"src/extract/hidden.rs": "#[cfg_attr(kani, kani::proof)]\nfn verify_hidden() {}\n"})
    with pytest.raises(SystemExit):
        gates.harnesses(crate / "src")


class Kani:
    """tools/kani.sh as `verified` starts it: each run's argv kept, and each harness it was given reported
    checked but `skipped`, its exit `code`."""

    runs: ClassVar[list[list[str]]] = []
    skipped: ClassVar[set[str]] = set()
    code = 0

    def __init__(self, argv, **_):
        Kani.runs.append(argv)
        named = [argv[index + 1] for index, word in enumerate(argv) if word == "--harness"]
        self.stdout = iter([f"Checking harness {name}...\n" for name in named if name not in Kani.skipped])

    def wait(self) -> int:
        return Kani.code

    def kill(self) -> None:
        """Ended past its shard's time: as Kani killed then, it ran no further."""


def test_a_kani_shard_runs_each_crates_share_with_its_kani_pure_feature_and_is_red_on_one_unchecked(
        gates, monkeypatch, tmp_path):
    """A shard's harnesses, every crate's sorted and dealt in turn, run a crate at a time over the
    workspace's manifest by their exact paths, a crate that declares `kani-pure` built with it and one that
    does not without; a harness Kani reports no check of is red, as is Kani's own failure and a share that
    outruns its shard's time."""
    root = tmp_path / "checkout"
    laid(root, {"rust/Cargo.toml": '[workspace]\nmembers = ["crates/pure", "crates/plain"]\n',
                "rust/crates/pure/Cargo.toml": '[package]\nname = "pure"\n[features]\nkani-pure = []\n',
                "rust/crates/plain/Cargo.toml": '[package]\nname = "plain"\n',
                **{f"rust/crates/pure/{name}": text for name, text in RUST_SOURCES.items()},
                "rust/crates/plain/src/lib.rs": "#[cfg(kani)]\nmod kani_proofs {\n    #[kani::proof]\n"
                                                "    fn verify_plain() {}\n}\n"})
    monkeypatch.setattr(gates, "ROOT", root)
    monkeypatch.setattr(gates, "installed", lambda gate: True)
    monkeypatch.setattr(gates.subprocess, "Popen", Kani)
    monkeypatch.setattr(Kani, "runs", [])
    assert gates.verified(1, 2) == 0 and gates.verified(2, 2) == 0
    by_crate = {run[run.index("-p") + 1]: run for run in Kani.runs}
    assert sorted(by_crate) == ["plain", "pure"]
    assert all(run[run.index("--manifest-path") + 1] == "rust/Cargo.toml" for run in Kani.runs)
    assert "kani-pure" in by_crate["pure"] and "--features" not in by_crate["plain"]
    ran = [run[index + 1] for run in Kani.runs for index, word in enumerate(run) if word == "--harness"]
    every = [*gates.harnesses(root / "rust/crates/pure/src"), "kani_proofs::verify_plain"]
    assert sorted(ran) == sorted(every)
    monkeypatch.setattr(Kani, "skipped", {"kani_proofs::verify_plain"})
    assert gates.verified(1, 1) == 1
    monkeypatch.setattr(Kani, "skipped", set())
    monkeypatch.setattr(Kani, "code", 1)
    assert gates.verified(1, 1) == 1
    monkeypatch.setattr(Kani, "code", 0)
    monkeypatch.setattr(gates, "KANI_SECONDS", 0)
    assert gates.verified(1, 1) == 1
