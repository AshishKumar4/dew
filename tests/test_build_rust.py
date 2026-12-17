"""tools/build_rust.sh's lock: the machine's, held over its local build alone, never with the shared store."""

import os
import shutil
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def checkout_of(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A checkout holding rust/ and build_rust.sh, its environment beside it: HOME and DEW_RUST_HOME in
    `tmp_path`, the store (DEW_RUST_ARTIFACTS, STORE) there too, a `cp` that writes to SEEN where it copies
    into the store with the machine's build lock held, and a cargo (tools/rust_toolchain.sh) that builds
    "built", writing to SEEN that it ran and every file of the store's open in it."""
    checkout = tmp_path / "checkout"
    (checkout / "rust").mkdir(parents=True)
    (checkout / "rust/Cargo.toml").write_text("[workspace]\n")
    (checkout / "tools").mkdir()
    for name in ("build_rust.sh", "sync_tree.py"):
        shutil.copy(TOOLS / name, checkout / "tools" / name)
    (checkout / "tools/rust_toolchain.sh").write_text(
        'echo "cargo ran" >> "$SEEN"\n'
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        'for fd in /proc/$$/fd/*; do case $(readlink "$fd") in "$STORE"/*) echo "open in the build: $fd" '
        '>> "$SEEN" ;; esac; done\n')
    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "cp").write_text(
        '#!/bin/sh\n'
        'case "$2" in "$STORE"/*) flock -n "$DEW_RUST_HOME/.build.lock" true'
        ' || echo "the store is copied into under the build lock" >> "$SEEN" ;; esac\n'
        f'exec {shutil.which("cp")} "$@"\n')
    (shims / "cp").chmod(0o755)
    store = tmp_path / "store"
    env = {**{name: value for name, value in os.environ.items() if name != "CARGO_TARGET_DIR"},
           "PATH": f"{shims}:{os.environ['PATH']}", "HOME": str(tmp_path),
           "DEW_RUST_HOME": str(tmp_path / "home"), "DEW_RUST_ARTIFACTS": str(store), "STORE": str(store),
           "SEEN": str(tmp_path / "seen")}
    return checkout, env


def test_no_call_on_the_shared_store_runs_under_the_machines_build_lock(tmp_path):
    """The store (DEW_RUST_ARTIFACTS, a network filesystem whose close can hang past any signal) is copied
    into with the machine's build lock free, no process of the build holds a file of the store's open, and no
    lock of the store's is taken (a checkout of the order before it takes the machine's lock, then the
    store's), so a store call that hangs stalls its own build and no other of the machine's, and no two
    checkouts wait on each other."""
    checkout, env = checkout_of(tmp_path)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=checkout, env=env, check=True)
    store = Path(env["STORE"])
    assert (checkout / "src/_rime.abi3.so").read_text() == "built\n"
    assert [path.read_text() for path in store.glob("*/_rime.abi3.so")] == ["built\n"]
    assert Path(env["SEEN"]).read_text() == "cargo ran\n"
    assert not list(store.glob("*.lock"))


def test_a_build_that_waited_for_the_machine_takes_what_the_build_before_it_kept(tmp_path):
    """A build of a key the machine kept while it waited for the machine's lock (a build of the same key
    before it) takes that, and runs no cargo."""
    first, first_env = checkout_of(tmp_path / "first")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
    (key,) = [path.name for path in (tmp_path / "first/.cache/dew/rust-artifacts").iterdir()]
    checkout, env = checkout_of(tmp_path / "second")
    # The machine's lock taken once the build before this one kept the key.
    real = shutil.which("flock")
    kept = Path(env["HOME"]) / ".cache/dew/rust-artifacts" / key
    (Path(env["PATH"].split(":")[0]) / "flock").write_text(
        f'#!/bin/sh\n[ "$1" != 8 ] || {{ mkdir -p {kept} && echo before > {kept}/_rime.abi3.so; }}\n'
        f'exec {real} "$@"\n')
    (Path(env["PATH"].split(":")[0]) / "flock").chmod(0o755)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=checkout, env=env, check=True)
    assert (checkout / "src/_rime.abi3.so").read_text() == "before\n"
    assert not Path(env["SEEN"]).exists()
