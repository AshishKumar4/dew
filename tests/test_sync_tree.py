"""tools/sync_tree.py, which keeps tools/build_rust.sh's source directory in step with rust/."""

import os
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parents[1] / "tools/sync_tree.py"


def synced(source: Path, kept: Path) -> None:
    subprocess.run([sys.executable, str(TOOL), str(source), str(kept), "--except", "target"], check=True)


def test_a_kept_tree_rewrites_what_changed_alone_deletes_what_went_and_leaves_its_target_be(tmp_path):
    """The kept tree holds the source's files, links and modes; a file the same in both keeps its time (cargo
    rebuilds by times), a changed one is rewritten, what the source no longer holds goes, and the build's own
    target directory is neither copied from the source nor deleted from the kept tree."""
    source, kept = tmp_path / "rust", tmp_path / "home/src/rust"
    (source / "crate/src").mkdir(parents=True)
    (source / "crate/src/lib.rs").write_text("pub fn a() {}\n")
    (source / "crate/src/gone.rs").write_text("pub fn gone() {}\n")
    (source / "crate/old").mkdir()
    (source / "crate/old/stale.rs").write_text("\n")
    (source / "Cargo.toml").write_text("[workspace]\n")
    (source / "build.sh").write_text("#!/bin/sh\n")
    (source / "build.sh").chmod(0o755)
    (source / "lib.rs").symlink_to("crate/src/lib.rs")
    (source / "target").mkdir()
    (source / "target/checkout-only").write_text("x")
    synced(source, kept)
    assert (kept / "crate/src/lib.rs").read_text() == "pub fn a() {}\n"
    assert os.readlink(kept / "lib.rs") == "crate/src/lib.rs"
    assert (kept / "build.sh").stat().st_mode & 0o777 == 0o755
    assert not (kept / "target").exists()

    (kept / "target").mkdir()
    (kept / "target/built").write_text("artifact")
    long_ago = 1_000_000_000
    os.utime(kept / "Cargo.toml", (long_ago, long_ago))
    os.utime(kept / "crate/src/lib.rs", (long_ago, long_ago))
    (source / "crate/src/lib.rs").write_text("pub fn b() {}\n")
    (source / "crate/src/gone.rs").unlink()
    (source / "crate/old/stale.rs").unlink()
    (source / "crate/old").rmdir()
    (source / "crate/src/new.rs").write_text("pub fn new() {}\n")
    (source / "build.sh").chmod(0o644)
    synced(source, kept)
    assert (kept / "Cargo.toml").stat().st_mtime == long_ago
    assert (kept / "crate/src/lib.rs").read_text() == "pub fn b() {}\n"
    assert (kept / "crate/src/lib.rs").stat().st_mtime != long_ago
    assert (kept / "crate/src/new.rs").read_text() == "pub fn new() {}\n"
    assert not (kept / "crate/src/gone.rs").exists() and not (kept / "crate/old").exists()
    assert (kept / "build.sh").stat().st_mode & 0o777 == 0o644
    assert (kept / "target/built").read_text() == "artifact"
