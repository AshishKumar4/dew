"""tools/build_rust.sh's locks: the machine's, held over its local build alone, and the shared store's."""

import os
import shutil
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def test_no_call_on_the_shared_store_runs_under_the_machines_build_lock(tmp_path):
    """The store (DEW_RUST_ARTIFACTS, a network filesystem whose close can hang past any signal) is copied into
    with the machine's build lock free, and no process of the build holds the store's lock file open, so a
    store call that hangs stalls its own build and no other of the machine's."""
    checkout = tmp_path / "checkout"
    (checkout / "rust").mkdir(parents=True)
    (checkout / "rust/Cargo.toml").write_text("[workspace]\n")
    (checkout / "tools").mkdir()
    for name in ("build_rust.sh", "sync_tree.py"):
        shutil.copy(TOOLS / name, checkout / "tools" / name)
    seen, home, store = tmp_path / "seen", tmp_path / "home", tmp_path / "store"
    # The build: its extension where cargo puts it, and whether the store's lock file is open in it.
    (checkout / "tools/rust_toolchain.sh").write_text(
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        '[ ! -e /proc/$$/fd/9 ] || echo "the store lock is open in the build" >> "$SEEN"\n')
    # Every copy into the store: whether the machine's build lock is free as it runs.
    shims = tmp_path / "bin"
    shims.mkdir()
    (shims / "cp").write_text(
        '#!/bin/sh\n'
        'case "$2" in "$STORE"/*) flock -n "$DEW_RUST_HOME/.build.lock" true'
        ' || echo "the store is copied into under the build lock" >> "$SEEN" ;; esac\n'
        f'exec {shutil.which("cp")} "$@"\n')
    (shims / "cp").chmod(0o755)
    env = {**{name: value for name, value in os.environ.items() if name != "CARGO_TARGET_DIR"},
           "PATH": f"{shims}:{os.environ['PATH']}", "HOME": str(tmp_path), "DEW_RUST_HOME": str(home),
           "DEW_RUST_ARTIFACTS": str(store), "STORE": str(store), "SEEN": str(seen)}
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=checkout, env=env, check=True)
    assert (checkout / "src/_rime.abi3.so").read_text() == "built\n"
    assert [path.read_text() for path in store.glob("*/_rime.abi3.so")] == ["built\n"]
    assert not seen.exists(), seen.read_text()
