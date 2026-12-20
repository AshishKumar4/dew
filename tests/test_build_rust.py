"""tools/build_rust.sh's local mirror (`DEW_RUST_KEPT`) and attempt prebuilt (`DEW_RUST_PREBUILT`):
single-open consumption resilient to eviction, sealed local publication with diagnostics and dead-writer
reaping, single-generation handoff with live waiter retention, and non-evictable prebuilt handoff."""

import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def checkout_of(
    tmp_path: Path, *, kept: Path | None = None, prebuilt: Path | None = None,
) -> tuple[Path, dict[str, str]]:
    """A checkout holding rust/ and build_rust.sh, its environment beside it: HOME and DEW_RUST_HOME in
    `tmp_path`, local mirror `DEW_RUST_KEPT`, optional `DEW_RUST_PREBUILT`, a retired shared-mount sentinel
    `DEW_RUST_ARTIFACTS` that must never be touched, and a cargo stub recording invocations in `SEEN`."""
    checkout = tmp_path / "checkout"
    (checkout / "rust/crates/rime-highs").mkdir(parents=True)
    (checkout / "rust/Cargo.toml").write_text("[workspace]\n")
    shutil.copy(
        TOOLS.parent / "rust/crates/rime-highs/highs_archive.py",
        checkout / "rust/crates/rime-highs/highs_archive.py",
    )
    (checkout / "tools").mkdir()
    for name in ("build_rust.sh", "sync_tree.py", "rust_inputs.py"):
        shutil.copy(TOOLS / name, checkout / "tools" / name)
    (checkout / "tools/rust_toolchain.sh").write_text(
        'echo "cargo ran" >> "$SEEN"\n'
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        'for fd in /proc/$$/fd/*; do case $(readlink "$fd") in "$SHARED"/*) echo "open in the build: $fd" '
        '>> "$SEEN" ;; esac; done\n')
    shared = tmp_path / "retired-shared"
    kept_dir = tmp_path / "kept" if kept is None else kept
    cleared = ("CARGO_TARGET_DIR", "DEW_RUST_KEPT", "DEW_RUST_PREBUILT", "DEW_RUST_ARTIFACTS")
    env = {**{name: value for name, value in os.environ.items() if name not in cleared},
           "HOME": str(tmp_path), "DEW_RUST_HOME": str(tmp_path / "home"),
           "DEW_RUST_KEPT": str(kept_dir), "DEW_RUST_ARTIFACTS": str(shared), "SHARED": str(shared),
           "SEEN": str(tmp_path / "seen")}
    if prebuilt is not None:
        env["DEW_RUST_PREBUILT"] = str(prebuilt)
    return checkout, env


def test_local_mirror_publishes_and_serves_cold_checkouts_without_shared_mount_calls(tmp_path):
    """One worker builds into `DEW_RUST_KEPT/<key>/_rime.abi3.so` without touching retired
    `DEW_RUST_ARTIFACTS` (reaping dead mirror `.tmp/*.part` leftovers while sparing live locked writers);
    a second cold checkout consumes the mirrored entry through one open with no cargo run; an unavailable
    mirror warns on stderr without blocking checkout installation; and `DEW_RUST_PREBUILT` survives mirror
    eviction between connected gang preparation and offline rank startup."""
    kept = tmp_path / "shared-mirror"
    pub_tmp = kept / ".tmp"
    pub_tmp.mkdir(parents=True)
    dead_part = pub_tmp / f"{'a' * 32}.000001.part"
    dead_part.write_text("abandoned-copy")
    live_part = pub_tmp / f"{'b' * 32}.000002.part"
    live_part.write_text("in-flight-copy")
    unrelated_three = pub_tmp / "report.backup.part"
    unrelated_three.write_text("keep-unrelated")
    with open(live_part, "r+") as live_fh:
        fcntl.flock(live_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        first, first_env = checkout_of(tmp_path / "first", kept=kept)
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
        assert not dead_part.exists()
        assert live_part.is_file()
        assert unrelated_three.read_text() == "keep-unrelated"
    assert (first / "src/_rime.abi3.so").read_text() == "built\n"
    assert [path.read_text() for path in kept.glob("*/_rime.abi3.so")] == ["built\n"]
    assert Path(first_env["SEEN"]).read_text() == "cargo ran\n"
    assert not Path(first_env["SHARED"]).exists()

    # Second cold checkout consumes the mirrored entry with zero cargo builds, populates DEW_RUST_PREBUILT,
    # and reaps both abandoned mirror `.tmp/<32-hex>.*.part` files and abandoned staged generations on a warm
    # hit (rows 17910, 17933) while leaving unrelated three-component `.part` files untouched.
    dead_warm = pub_tmp / f"{'c' * 32}.000003.part"
    dead_warm.write_text("abandoned-after-warm")
    prebuilt = tmp_path / "gang-prebuilt"
    second, second_env = checkout_of(tmp_path / "second", kept=kept, prebuilt=prebuilt)
    abandoned_gen = Path(second_env["DEW_RUST_HOME"]) / "staged" / "abandoned-waiter.gen"
    abandoned_gen.mkdir(parents=True)
    (abandoned_gen / "artifact").write_text("orphaned-generation")
    (abandoned_gen / "owner.lock").write_text("")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=second, env=second_env, check=True)
    assert (second / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(second_env["SEEN"]).exists()
    assert not dead_warm.exists()
    assert not abandoned_gen.exists()
    assert unrelated_three.read_text() == "keep-unrelated"

    # A warm mirror hit whose required DEW_RUST_PREBUILT write fails must exit nonzero with the
    # destination path on stderr (even when platform `mkdir` omits it) and NEVER fall through to Cargo.
    bad_prebuilt = tmp_path / "bad-prebuilt"
    bad_prebuilt.write_text("not-a-directory")
    terse_bin = tmp_path / "terse-mkdir-bin"
    terse_bin.mkdir()
    real_mkdir = shutil.which("mkdir")
    assert real_mkdir is not None
    (terse_bin / "mkdir").write_text(
        f'#!/bin/sh\n{real_mkdir!r} "$@" 2>/dev/null || {{ echo "mkdir: Not a directory" >&2; exit 1; }}\n',
    )
    (terse_bin / "mkdir").chmod(0o755)
    bad_pre, bad_pre_env = checkout_of(tmp_path / "bad-pre", kept=kept, prebuilt=bad_prebuilt)
    bad_pre_env["PATH"] = f"{terse_bin}:{bad_pre_env['PATH']}"
    bad_pre_done = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=bad_pre, env=bad_pre_env, capture_output=True, text=True,
    )
    assert bad_pre_done.returncode != 0
    assert str(bad_prebuilt) in bad_pre_done.stderr, bad_pre_done.stderr
    assert not Path(bad_pre_env["SEEN"]).exists()

    # Evicting the mirror entry before the offline rank runs still hits DEW_RUST_PREBUILT with zero cargo.
    shutil.rmtree(kept)
    rank, rank_env = checkout_of(tmp_path / "rank", kept=kept, prebuilt=prebuilt)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=rank, env=rank_env, check=True)
    assert (rank / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(rank_env["SEEN"]).exists()

    # An unwritable/non-directory mirror reports its failure on stderr without blocking local installation.
    blocked_mirror = tmp_path / "blocked-mirror"
    blocked_mirror.write_text("file-not-dir")
    third, third_env = checkout_of(tmp_path / "third", kept=blocked_mirror)
    done = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=third, env=third_env, capture_output=True, text=True, check=True,
    )
    assert (third / "src/_rime.abi3.so").read_text() == "built\n"
    assert Path(third_env["SEEN"]).read_text() == "cargo ran\n"
    assert str(blocked_mirror) in done.stderr, done.stderr
    assert list((Path(third_env["DEW_RUST_HOME"]) / "staged").iterdir()) == []

    # An invalid/non-regular mirror `.tmp/.lock` aborts mirror publication cleanly with a stderr
    # warning, leaving local checkout installation intact and no partial artifact behind.
    lockfail_kept = tmp_path / "lockfail-mirror"
    (lockfail_kept / ".tmp" / ".lock").mkdir(parents=True)
    lockfail, lockfail_env = checkout_of(tmp_path / "lockfail", kept=lockfail_kept)
    lf_done = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=lockfail, env=lockfail_env,
        capture_output=True, text=True, check=True,
    )
    assert (lockfail / "src/_rime.abi3.so").read_text() == "built\n"
    assert str(lockfail_kept) in lf_done.stderr, lf_done.stderr
    assert list(lockfail_kept.glob("*/_rime.abi3.so")) == []
    assert list((lockfail_kept / ".tmp").glob("*.part")) == []


def test_a_build_that_waited_for_the_machine_takes_what_the_build_before_it_kept(tmp_path):
    """A build of a key the mirror kept while it waited for the machine's lock takes that entry through one
    open (with `.build.lock` released before probing or copying) and runs no cargo; empty files and empty
    directories in the mirror are repaired cleanly, while non-empty directories warn without deletion."""
    first, first_env = checkout_of(tmp_path / "first")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
    (key,) = [p.name for p in Path(first_env["DEW_RUST_KEPT"]).iterdir() if not p.name.startswith(".")]

    checkout, env = checkout_of(tmp_path / "second")
    shims = tmp_path / "shims"
    shims.mkdir()
    real, real_mv = shutil.which("flock"), shutil.which("mv")
    kept = Path(env["DEW_RUST_KEPT"]) / key
    wait_lock = Path(env["DEW_RUST_HOME"]) / ".build.lock"
    wait_probe, fl_count = tmp_path / "wait-mirror-copy.log", tmp_path / "fl-count"
    # On the first `.build.lock` acquisition (`flock 8`), seed `$kept/_rime.abi3.so` as a FIFO fed by a
    # background writer checking `.build.lock` at `open()`. A locked `ready_file` (`[ -f ]` is false on a
    # FIFO) skips the attempt and runs Cargo; a locked open logs `locked-open`.
    (shims / "flock").write_text(
        '#!/bin/sh\n'
        'if [ "${1:-}" = "8" ]; then\n'
        f'  n=$(( $(cat "{fl_count}" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{fl_count}"\n'
        '  if [ "$n" -eq 1 ]; then\n'
        f'    mkdir -p "{kept}" && rm -f "{kept}/_rime.abi3.so" && mkfifo "{kept}/_rime.abi3.so"\n'
        f'    ( exec 8>&-; exec timeout 10 sh -c \'exec 3>"{kept}/_rime.abi3.so"; '
        f'if {real} -n "{wait_lock}" true; then echo "free-open" >> "{wait_probe}"; '
        f'else echo "locked-open" >> "{wait_probe}"; fi; '
        f'printf "before\\n" >&3; exec 3>&-\' ) >/dev/null 2>&1 &\n'
        '  fi\n'
        'fi\n'
        f'exec {real} "$@"\n',
    )
    (shims / "flock").chmod(0o755)
    (shims / "mv").write_text(
        '#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
        'case "$last" in src/_rime.abi3.so)\n'
        f'  {real} -n "{wait_lock}" true || {{ echo "locked-mv" >> "{wait_probe}"; exit 99; }}\n'
        f'  echo "free-mv" >> "{wait_probe}" ;;\nesac\nexec {real_mv} "$@"\n',
    )
    (shims / "mv").chmod(0o755)
    env["PATH"] = f"{shims}:{env['PATH']}"
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=checkout, env=env, check=True)
    assert (checkout / "src/_rime.abi3.so").read_text() == "before\n"
    assert wait_probe.read_text().splitlines() == ["free-open", "free-mv"]
    assert not Path(env["SEEN"]).exists()

    # A 0-byte empty file at the mirror entry falls through to build, is repaired with the real artifact,
    # and the next consumer hits it with zero cargo builds.
    empty_fix, empty_env = checkout_of(tmp_path / "empty-fix")
    empty_mirror = Path(empty_env["DEW_RUST_KEPT"])
    (empty_mirror / key).mkdir(parents=True)
    (empty_mirror / key / "_rime.abi3.so").write_bytes(b"")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=empty_fix, env=empty_env, check=True)
    assert (empty_mirror / key / "_rime.abi3.so").read_text() == "built\n"
    empty_hit, empty_hit_env = checkout_of(tmp_path / "empty-hit", kept=empty_mirror)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=empty_hit, env=empty_hit_env, check=True)
    assert not Path(empty_hit_env["SEEN"]).exists()

    # A stale empty directory at the mirror entry falls through to build, is replaced with a real artifact,
    # and the next consumer hits it with zero cargo builds.
    evicted, evicted_env = checkout_of(tmp_path / "evicted")
    evicted_mirror = Path(evicted_env["DEW_RUST_KEPT"])
    (evicted_mirror / key / "_rime.abi3.so").mkdir(parents=True)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=evicted, env=evicted_env, check=True)
    assert (evicted / "src/_rime.abi3.so").read_text() == "built\n"
    assert Path(evicted_env["SEEN"]).read_text() == "cargo ran\n"
    assert (evicted_mirror / key / "_rime.abi3.so").is_file()
    follower, follower_env = checkout_of(tmp_path / "follower", kept=evicted_mirror)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=follower, env=follower_env, check=True)
    assert (follower / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(follower_env["SEEN"]).exists()

    # A nonempty directory at the mirror entry warns on stderr and is never deleted or populated with copies.
    nonempty, nonempty_env = checkout_of(tmp_path / "nonempty")
    keep_dir = Path(nonempty_env["DEW_RUST_KEPT"]) / key / "_rime.abi3.so"
    keep_dir.mkdir(parents=True)
    (keep_dir / "keep").write_text("do-not-delete")
    warned = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=nonempty, env=nonempty_env,
        capture_output=True, text=True, check=True,
    )
    assert (nonempty / "src/_rime.abi3.so").read_text() == "built\n"
    assert str(keep_dir) in warned.stderr, warned.stderr
    assert [p.name for p in keep_dir.iterdir()] == ["keep"]

    # A malformed directory at a required destination never succeeds or hides temp copies inside it.
    bad_dest, bad_dest_env = checkout_of(tmp_path / "bad-dest", kept=evicted_mirror)
    (bad_dest / "src/_rime.abi3.so").mkdir(parents=True)
    failed = subprocess.run(["sh", "tools/build_rust.sh"], cwd=bad_dest, env=bad_dest_env)
    assert failed.returncode != 0
    assert list((bad_dest / "src/_rime.abi3.so").iterdir()) == []


def test_lock_free_publication_and_failed_rebuild_isolation(tmp_path):
    """Destination and prebuilt publication run with `.build.lock` already released (verified with no
    competing locker), leaving `DEW_RUST_HOME/staged` empty; a failing rebuild with an older target
    artifact on disk fails nonzero and publishes nothing under the new key."""
    real_mv = shutil.which("mv")
    solo, solo_env = checkout_of(tmp_path / "solo", prebuilt=tmp_path / "solo-prebuilt")
    solo_shims, solo_log = tmp_path / "solo-shims", tmp_path / "solo-lock.log"
    solo_shims.mkdir()
    solo_lock = Path(solo_env["DEW_RUST_HOME"]) / ".build.lock"
    (solo_shims / "mv").write_text(
        '#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
        f'case "$last" in "src/_rime.abi3.so"|"{tmp_path}/solo-prebuilt"/*/_rime.abi3.so)\n'
        f'  flock -n "{solo_lock}" true || {{ echo "locked:$last" >> "{solo_log}"; exit 99; }}\n'
        f'  echo "free:$last" >> "{solo_log}" ;;\nesac\n'
        f'{real_mv} "$@"\n'
        'rc=$?\n'
        # Overwrite the mutable checkout output immediately after installation to prove prebuilt and mirror
        # publication read the immutable pinned FD rather than reopening `src/_rime.abi3.so`.
        'if [ "$rc" -eq 0 ] && [ "$last" = "src/_rime.abi3.so" ]; then\n'
        '  printf "mutated-by-other-flags\\n" > "$last"\n'
        'fi\n'
        'exit "$rc"\n',
    )
    (solo_shims / "mv").chmod(0o755)
    solo_env["PATH"] = f"{solo_shims}:{solo_env['PATH']}"
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=solo, env=solo_env, check=True)
    probed = solo_log.read_text().splitlines()
    assert len(probed) == 2 and all(line.startswith("free:") for line in probed), probed
    assert [p.read_text() for p in (tmp_path / "solo-prebuilt").glob("*/_rime.abi3.so")] == ["built\n"]
    assert [p.read_text() for p in Path(solo_env["DEW_RUST_KEPT"]).glob("*/_rime.abi3.so")] == ["built\n"]
    assert list((Path(solo_env["DEW_RUST_HOME"]) / "staged").iterdir()) == []

    stale_keys = {p.name for p in Path(solo_env["DEW_RUST_KEPT"]).iterdir() if not p.name.startswith(".")}
    (solo / "rust/Cargo.toml").write_text("[workspace]\n# changed key\n")
    (solo / "src/_rime.abi3.so").unlink()
    (solo / "tools/rust_toolchain.sh").write_text("#!/bin/sh\nexit 101\n")
    assert subprocess.run(["sh", "tools/build_rust.sh"], cwd=solo, env=solo_env).returncode == 101
    assert not (solo / "src/_rime.abi3.so").exists()
    after_keys = {p.name for p in Path(solo_env["DEW_RUST_KEPT"]).iterdir() if not p.name.startswith(".")}
    assert after_keys == stale_keys
    assert len(list((tmp_path / "solo-prebuilt").glob("*/_rime.abi3.so"))) == 1


def test_interleaved_builds_preserve_live_handoff_and_exit_without_cargo_lock(tmp_path):
    """While key K is paused at destination install: an unrelated K2 build reaps dead generation/waiter
    orphans without disturbing K's live generation; while a slow K3 build is stalled mid-read (`cat`) of
    its Cargo output holding `.build.lock`, a new K waiter pins K's generation via `.staged.lock` alone
    (zero Cargo runs) and K finishes exit cleanup without blocking on K3."""
    real_cat, real_mv = shutil.which("cat"), shutil.which("mv")
    shared_home, shared_kept = tmp_path / "shared-home", tmp_path / "shared-kept"
    first, first_env = checkout_of(tmp_path / "race-a", kept=shared_kept, prebuilt=tmp_path / "race-a-pre")
    other, other_env = checkout_of(tmp_path / "race-k2", kept=shared_kept)
    slow, slow_env = checkout_of(tmp_path / "race-k3", kept=shared_kept)
    blocked_waiter_kept = tmp_path / "blocked-waiter-kept"
    blocked_waiter_kept.write_text("file-not-dir")
    waiter, waiter_env = checkout_of(
        tmp_path / "race-b", kept=blocked_waiter_kept, prebuilt=tmp_path / "race-b-pre",
    )
    for env_map in (first_env, other_env, slow_env, waiter_env):
        env_map["DEW_RUST_HOME"] = str(shared_home)
    (other / "rust/Cargo.toml").write_text("[workspace]\n# key K2\n")
    (other / "tools/rust_toolchain.sh").write_text(
        'echo "cargo ran" >> "$SEEN"\n'
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built-k2 > "$CARGO_TARGET_DIR/release/lib_rime.so"\n',
    )
    k3_reading, k3_go = tmp_path / "k3-reading", tmp_path / "k3-go"
    (slow / "rust/Cargo.toml").write_text("[workspace]\n# key K3\n")
    (slow / "tools/rust_toolchain.sh").write_text(
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built-k3 > "$CARGO_TARGET_DIR/release/lib_rime.so"\n',
    )
    k3_shims = tmp_path / "k3-shims"
    k3_shims.mkdir()
    # Pause K3 inside the actual `cat` stream of Cargo's output `lib_rime.so` (not the trailing `mv`).
    (k3_shims / "cat").write_text(
        '#!/bin/sh\n'
        'if [ "$#" -eq 0 ]; then\n'
        '  case "$(readlink /proc/self/fd/0 2>/dev/null || true)" in */release/lib_rime.so)\n'
        f'    : > "{k3_reading}"\n'
        f'    while [ ! -f "{k3_go}" ]; do sleep 0.05; done ;;\n'
        '  esac\n'
        'fi\n'
        f'exec {real_cat} "$@"\n',
    )
    (k3_shims / "cat").chmod(0o755)
    slow_env["PATH"] = f"{k3_shims}:{slow_env['PATH']}"
    paused, release = tmp_path / "paused", tmp_path / "release"
    a_shims = tmp_path / "a-shims"
    a_shims.mkdir()
    (a_shims / "mv").write_text(
        '#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
        f'if [ "$last" = "src/_rime.abi3.so" ]; then : > "{paused}"; '
        f'while [ ! -f "{release}" ]; do sleep 0.05; done; fi\nexec {real_mv} "$@"\n',
    )
    (a_shims / "mv").chmod(0o755)
    first_env["PATH"] = f"{a_shims}:{first_env['PATH']}"

    p1 = subprocess.Popen(["sh", "tools/build_rust.sh"], cwd=first, env=first_env)
    p3 = None
    try:
        deadline = time.monotonic() + 30.0
        while not paused.is_file():
            assert time.monotonic() < deadline and p1.poll() is None
            time.sleep(0.05)
        staged_dir = shared_home / "staged"
        (staged_dir / ".wait.dead.000001").write_text("")
        (staged_dir / ".gen.dead.000002").mkdir()
        (staged_dir / "dead.gen").mkdir()
        (staged_dir / "dead.gen/artifact").write_text("orphan")
        (staged_dir / "dead.gen/owner.lock").write_text("")
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=other, env=other_env, check=True)
        assert (other / "src/_rime.abi3.so").read_text() == "built-k2\n"
        assert not (staged_dir / ".wait.dead.000001").exists()
        assert not (staged_dir / ".gen.dead.000002").exists()
        assert not (staged_dir / "dead.gen").exists()
        p3 = subprocess.Popen(["sh", "tools/build_rust.sh"], cwd=slow, env=slow_env)
        while not k3_reading.is_file():
            assert time.monotonic() < deadline and p3.poll() is None
            time.sleep(0.05)
        waiter_done = subprocess.run(
            ["sh", "tools/build_rust.sh"], cwd=waiter, env=waiter_env,
            capture_output=True, text=True, check=True, timeout=15,
        )
        assert (waiter / "src/_rime.abi3.so").read_text() == "built\n"
        assert [p.read_text() for p in (tmp_path / "race-b-pre").glob("*/_rime.abi3.so")] == ["built\n"]
        assert str(blocked_waiter_kept) in waiter_done.stderr, waiter_done.stderr
        assert not Path(waiter_env["SEEN"]).exists()
        release.write_text("go")
        assert p1.wait(timeout=15) == 0
        assert p3.poll() is None
    finally:
        release.write_text("go")
        k3_go.write_text("go")
        assert p1.wait(timeout=30) == 0
        if p3 is not None:
            assert p3.wait(timeout=30) == 0
    assert list((shared_home / "staged").iterdir()) == []


def test_descheduled_builder_reuses_peers_preserved_generation(tmp_path):
    """A queued builder descheduled after missing the unlocked mirror check before reacquiring `.build.lock`
    still finds the generation a peer built and exited with (kept alive by its live `.wait.<key>.*` lease),
    installs with zero Cargo runs, and reaps the generation on exit."""
    real_flock = shutil.which("flock")
    q_home, q_kept = tmp_path / "q-home", tmp_path / "q-kept"
    queued, q_env = checkout_of(tmp_path / "queued", kept=q_kept)
    peer, p_env = checkout_of(tmp_path / "peer", kept=q_kept)
    for env_map in (q_env, p_env):
        env_map["DEW_RUST_HOME"] = str(q_home)
    q_paused, q_go, q_count = tmp_path / "q-paused", tmp_path / "q-go", tmp_path / "q-flock-count"
    q_shims = tmp_path / "q-shims"
    q_shims.mkdir()
    (q_shims / "flock").write_text(
        '#!/bin/sh\n'
        'if [ "${1:-}" = "8" ]; then\n'
        f'  n=$(( $(cat "{q_count}" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{q_count}"\n'
        '  if [ "$n" -eq 2 ]; then\n'
        f'    : > "{q_paused}"\n'
        f'    while [ ! -f "{q_go}" ]; do sleep 0.05; done\n'
        '  fi\n'
        'fi\n'
        f'exec {real_flock} "$@"\n',
    )
    (q_shims / "flock").chmod(0o755)
    q_env["PATH"] = f"{q_shims}:{q_env['PATH']}"
    pq = subprocess.Popen(["sh", "tools/build_rust.sh"], cwd=queued, env=q_env)
    try:
        deadline = time.monotonic() + 30.0
        while not q_paused.is_file():
            assert time.monotonic() < deadline and pq.poll() is None
            time.sleep(0.05)
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=peer, env=p_env, check=True, timeout=15)
        assert (peer / "src/_rime.abi3.so").read_text() == "built\n"
        assert Path(p_env["SEEN"]).read_text() == "cargo ran\n"
        q_go.write_text("go")
        assert pq.wait(timeout=15) == 0
    finally:
        q_go.write_text("go")
        if pq.poll() is None:
            pq.wait(timeout=30)
    assert (queued / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(q_env["SEEN"]).exists()
    assert list((q_home / "staged").iterdir()) == []


def _seed_highs_pin(
    checkout: Path,
    commit: str,
    sha256: str,
    *,
    url: str = "https://example.invalid/highs.tar.gz",
    max_bytes: int = 67_108_864,
    curl_retry: int = 2,
    extra_lines: str = "",
) -> None:
    crate_dir = checkout / "rust/crates/rime-highs"
    crate_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(TOOLS.parent / "rust/crates/rime-highs/highs_archive.py", crate_dir / "highs_archive.py")
    (crate_dir / "highs_pin.txt").write_text(
        f"commit={commit}\n"
        f"sha256={sha256}\n"
        f"top_dir=HiGHS-{commit}\n"
        f"url={url}\n"
        f"max_bytes={max_bytes}\n"
        f"curl_retry={curl_retry}\n"
        f"curl_retry_delay=0\n"
        f"{extra_lines}",
    )


def _install_highs_lock_probes(
    checkout: Path,
    env: dict[str, str],
    log: Path,
    commit: str,
    good_sha: str,
    *,
    archive_url: str = "https://example.invalid/highs.tar.gz",
    max_bytes: int = 67_108_864,
    curl_payload: bytes | None = None,
    curl_fail_first_partial: bool = False,
    curl_exit_code: int = 0,
    curl_http_status: int | None = None,
    curl_enforce_max_filesize: bool = True,
    curl_broken_exec: bool = False,
    curl_stderr_bytes: int = 0,
    curl_stderr_marker: str = "",
    curl_large_429_hdr_bytes: int = 0,
    curl_rotate_highs_before_429: Path | None = None,
    curl_retry: int = 2,
    extra_pin_lines: str = "",
) -> None:
    archive_name = f"highs-{commit}.tar.gz"
    _seed_highs_pin(
        checkout,
        commit,
        good_sha,
        url=archive_url,
        max_bytes=max_bytes,
        curl_retry=curl_retry,
        extra_lines=extra_pin_lines,
    )
    home_resolved = (checkout / env["DEW_RUST_HOME"]).resolve()
    (checkout / "tools/rust_toolchain.sh").write_text(
        'echo "cargo ran" >> "$SEEN"\n'
        'echo "local-only=${DEW_HIGHS_LOCAL_ONLY:-0}" >> "$SEEN"\n'
        f'if [ -f "$DEW_RUST_HOME/highs/{archive_name}" ]; then echo "local-present" >> "$SEEN"; '
        'else echo "local-absent" >> "$SEEN"; fi\n'
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built > "$CARGO_TARGET_DIR/release/lib_rime.so"\n'
        'for fd in /proc/$$/fd/*; do case $(readlink "$fd" 2>/dev/null || true) in '
        '"${DEW_RUST_KEPT}"/*) echo "kept-open-in-cargo: $fd" >> "$SEEN" ;; esac; done\n',
    )
    real_python, real_flock = shutil.which("python3"), shutil.which("flock")
    shims = checkout / "lock-shims"
    shims.mkdir()
    build_lock = home_resolved / ".build.lock"
    (shims / "python3").write_text(
        '#!/bin/sh\n'
        'case "${1:-}" in */highs_archive.py)\n'
        '  if [ "${2:-}" = "stage" -o "${2:-}" = "publish" ]; then\n'
        f'    {real_flock} -n "{build_lock}" true || {{ echo "locked-$2" >> "{log}"; exit 99; }}\n'
        f'    echo "free-$2" >> "{log}"\n'
        '  fi ;;\n'
        'esac\n'
        f'exec {real_python} "$@"\n',
    )
    (shims / "python3").chmod(0o755)
    _write_curl_lock_shim(
        checkout,
        shims,
        build_lock,
        log,
        real_flock or "flock",
        curl_payload=curl_payload,
        curl_fail_first_partial=curl_fail_first_partial,
        curl_exit_code=curl_exit_code,
        curl_http_status=curl_http_status,
        curl_enforce_max_filesize=curl_enforce_max_filesize,
        curl_broken_exec=curl_broken_exec,
        curl_stderr_bytes=curl_stderr_bytes,
        curl_stderr_marker=curl_stderr_marker,
        curl_large_429_hdr_bytes=curl_large_429_hdr_bytes,
        curl_rotate_highs_before_429=curl_rotate_highs_before_429,
    )
    env["PATH"] = f"{shims}:{env['PATH']}"


def _write_curl_lock_shim(
    checkout: Path,
    shims: Path,
    build_lock: Path,
    log: Path,
    real_flock: str,
    *,
    curl_payload: bytes | None,
    curl_fail_first_partial: bool,
    curl_exit_code: int,
    curl_http_status: int | None,
    curl_enforce_max_filesize: bool,
    curl_broken_exec: bool,
    curl_stderr_bytes: int,
    curl_stderr_marker: str,
    curl_large_429_hdr_bytes: int,
    curl_rotate_highs_before_429: Path | None,
) -> None:
    if curl_broken_exec:
        (shims / "curl").write_text("#!/nonexistent-interpreter-for-spawn-test\n")
        (shims / "curl").chmod(0o755)
        return
    if curl_payload is None and curl_exit_code == 0:
        return
    curl_file = checkout / "curl-payload.tar.gz"
    if curl_payload is not None:
        curl_file.write_bytes(curl_payload)
    curl_count = checkout / "curl-count"
    parse_args = (
        'hdr=""; maxf=""; prev=""\n'
        'for a in "$@"; do\n'
        '  if [ "$prev" = "-D" ]; then hdr="$a"; prev=""\n'
        '  elif [ "$prev" = "--max-filesize" ]; then maxf="$a"; prev=""\n'
        '  else prev="$a"; fi\n'
        'done\n'
    )
    large_hdr_pad = (
        f'[ -n "$hdr" ] && {{ printf "X-Pad: "; head -c {curl_large_429_hdr_bytes} /dev/zero '
        '| tr "\\0" "H"; printf "\\r\\n\\r\\n"; } >> "$hdr"\n'
        if curl_large_429_hdr_bytes > 0
        else ""
    )
    rotate_cmd = (
        f'mv "$DEW_RUST_HOME/highs" "{curl_rotate_highs_before_429}" && mkdir -p "$DEW_RUST_HOME/highs"\n'
        if curl_rotate_highs_before_429 is not None
        else ""
    )
    fail_first = (
        f'n=$(( $(cat "{curl_count}" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{curl_count}"\n'
        'if [ "$n" -eq 1 ]; then\n'
        f'  {rotate_cmd}'
        '  [ -n "$hdr" ] && printf "HTTP/1.1 429 Too Many Requests\\r\\n" > "$hdr"\n'
        f'  {large_hdr_pad}'
        '  printf "partial-truncated-body"; echo "HTTP 429" >&2; exit 22\n'
        'fi\n'
        if curl_fail_first_partial
        else ""
    )
    stderr_spam = (
        f'head -c {curl_stderr_bytes} /dev/zero | tr "\\0" "E" >&2\n'
        + (f'printf "\\n%s\\n" "{curl_stderr_marker}" >&2\n' if curl_stderr_marker else "")
        if curl_stderr_bytes > 0
        else ""
    )
    if curl_exit_code != 0:
        status_line = (
            f'[ -n "$hdr" ] && printf "HTTP/1.1 {curl_http_status}\\r\\n\\r\\n" > "$hdr"\n'
            if curl_http_status is not None
            else ""
        )
        err_echo = "" if curl_stderr_marker else 'echo "curl failed" >&2; '
        body = f'{status_line}{stderr_spam}{err_echo}exit {curl_exit_code}\n'
    else:
        maxf_check = (
            f'if [ -n "$maxf" ] && [ "$(wc -c < "{curl_file}")" -gt "$maxf" ]; then\n'
            '  echo "Maximum file size exceeded" >&2; exit 63\n'
            'fi\n'
            if curl_enforce_max_filesize
            else ""
        )
        body = (
            f'{maxf_check}{stderr_spam}'
            '[ -n "$hdr" ] && printf "HTTP/1.1 200 OK\\r\\n\\r\\n" > "$hdr"\n'
            f'cat "{curl_file}"\n'
        )
    (shims / "curl").write_text(
        '#!/bin/sh\n'
        f'{real_flock} -n "{build_lock}" true || {{ echo "locked-curl" >> "{log}"; exit 99; }}\n'
        f'printf "free-curl:%s\\n" "$*" >> "{log}"\n'
        f'{parse_args}{fail_first}{body}',
    )
    (shims / "curl").chmod(0o755)


def test_highs_mirror_stages_and_publishes_outside_build_lock_without_aborting_verified_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """HiGHS mirror staging, local-cache verification/repair, and HTTP retries run strictly outside
    `.build.lock` through the single `highs_archive.py` resolver; wrapped Cargo always receives
    `DEW_HIGHS_LOCAL_ONLY=1` with zero `DEW_RUST_KEPT` or network I/O; failing prefetches and unknown
    pin keys abort before locking Cargo; corrupt/truncated local caches are repaired atomically; and
    uninspectable or unrepairable mirrors warn without aborting verified local builds."""
    commit = "a" * 40
    good_bytes = b"authentic-highs-tarball-payload\n"
    bad_bytes = b"tampered-highs-tarball-payload!\n"
    good_sha = hashlib.sha256(good_bytes).hexdigest()
    archive_name = f"highs-{commit}.tar.gz"
    url = "https://example.invalid/highs.tar.gz"

    # 1. Cold local + valid mirror -> pre-lock stages verified archive with .build.lock FREE; zero curl.
    kept_ok = tmp_path / "kept-ok"
    (kept_ok / "highs").mkdir(parents=True)
    (kept_ok / "highs" / archive_name).write_bytes(good_bytes)
    c1, env1 = checkout_of(tmp_path / "c1", kept=kept_ok)
    log1 = tmp_path / "log1"
    _install_highs_lock_probes(c1, env1, log1, commit, good_sha, curl_exit_code=99)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=c1, env=env1, check=True)
    assert Path(env1["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
    assert (Path(env1["DEW_RUST_HOME"]) / "highs" / archive_name).read_bytes() == good_bytes
    assert log1.read_text().splitlines() == ["free-stage", "free-publish"]

    # 1b. Truncated/corrupt local archive + valid mirror (row 17991) -> pre-lock verifies local
    #     archive, warns, atomically repairs it from mirror with .build.lock FREE and zero curl,
    #     so wrapped Cargo sees the repaired archive under DEW_HIGHS_LOCAL_ONLY=1.
    kept_rep = tmp_path / "kept-local-repair"
    (kept_rep / "highs").mkdir(parents=True)
    (kept_rep / "highs" / archive_name).write_bytes(good_bytes)
    c_rep, env_rep = checkout_of(tmp_path / "c-local-repair", kept=kept_rep)
    local_corrupt = Path(env_rep["DEW_RUST_HOME"]) / "highs" / archive_name
    local_corrupt.parent.mkdir(parents=True)
    local_corrupt.write_bytes(b"truncated")
    log_rep = tmp_path / "log-local-repair"
    _install_highs_lock_probes(c_rep, env_rep, log_rep, commit, good_sha, curl_exit_code=99)
    res_rep = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=c_rep, env=env_rep, capture_output=True, text=True, check=True,
    )
    assert Path(env_rep["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
    assert local_corrupt.read_bytes() == good_bytes
    assert str(local_corrupt) in res_rep.stderr, res_rep.stderr
    assert log_rep.read_text().splitlines() == ["free-stage", "free-publish"]

    # 2. Cold local + corrupt mirror -> rejected pre-lock; attempt 1 partial body + HTTP 429 is discarded
    #    on a fresh private file, attempt 2 verifies authentic bytes outside .build.lock, Cargo sees
    #    local-present under DEW_HIGHS_LOCAL_ONLY=1, and post-lock repairs the corrupt mirror unlocked.
    kept_corrupt = tmp_path / "kept-corrupt"
    (kept_corrupt / "highs").mkdir(parents=True)
    corrupt_path = kept_corrupt / "highs" / archive_name
    corrupt_path.write_bytes(bad_bytes)
    c2, env2 = checkout_of(tmp_path / "c2", kept=kept_corrupt)
    log2 = tmp_path / "log2"
    _install_highs_lock_probes(
        c2, env2, log2, commit, good_sha,
        archive_url=url, curl_payload=good_bytes, curl_fail_first_partial=True,
    )
    res2 = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=c2, env=env2, capture_output=True, text=True, check=True,
    )
    assert Path(env2["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
    assert corrupt_path.read_bytes() == good_bytes
    assert str(corrupt_path) in res2.stderr, res2.stderr
    log2_lines = log2.read_text().splitlines()
    assert log2_lines[0] == "free-stage" and log2_lines[3:] == ["free-publish"]
    assert log2_lines[1].startswith("free-curl:") and log2_lines[2].startswith("free-curl:")

    # 2b. Relative DEW_RUST_HOME/DEW_RUST_KEPT stay anchored across `cd "$home/src"` (row 18037),
    #     and failing prefetches abort outside .build.lock with retries restricted to transient
    #     fetch outcomes (row 18039).
    _assert_relative_home_anchoring(tmp_path, commit, good_sha, good_bytes)
    _assert_terminal_and_transient_fetch_outcomes(
        tmp_path, commit, good_sha, good_bytes, bad_bytes, url
    )

    # 3. Symlinked mirror (even pointing to authentic bytes) and FIFO mirror are refused pre-lock without
    #    hanging; pre-lock curl recovers outside .build.lock, and post-lock warns without clobbering.
    _assert_invalid_and_unwritable_highs_mirrors(tmp_path, commit, good_sha, good_bytes, bad_bytes)
    _assert_highs_resolver_eio_and_portable_mode(
        tmp_path, monkeypatch, commit, good_sha, good_bytes, bad_bytes
    )

    # 5. Paused-waiter race starting from a truncated local archive (rows 17922, 17991): checkout A
    #    detects the truncated local cache, pauses inside curl, and gets HTTP 429; meanwhile peer B
    #    sharing DEW_RUST_HOME atomically repairs the local archive, runs Cargo, and publishes the
    #    generation preserved by A's live waiter lease. A re-verifies B's repaired local archive,
    #    skips retry and Cargo, and installs from B's generation.
    _assert_paused_curl_waiter_reuses_peers_archive_and_generation(tmp_path, commit, good_sha, good_bytes)


def _assert_relative_home_anchoring(
    tmp_path: Path, commit: str, good_sha: str, good_bytes: bytes
) -> None:
    archive_name = f"highs-{commit}.tar.gz"
    # Relative DEW_RUST_HOME & DEW_RUST_KEPT (row 18037): wrapper anchors both once via
    # `realpath -ms --` before `cd "$home/src"` so local-only Cargo verifies from `$home/src`.
    c_rel, env_rel = checkout_of(tmp_path / "c-rel-home", kept=tmp_path / "c-rel-home/.cache/dew-kept")
    env_rel["DEW_RUST_HOME"] = ".cache/dew-rust"
    env_rel["DEW_RUST_KEPT"] = ".cache/dew-kept"
    rel_mirror = c_rel / ".cache/dew-kept/highs" / archive_name
    rel_mirror.parent.mkdir(parents=True)
    rel_mirror.write_bytes(good_bytes)
    log_rel = tmp_path / "log-rel-home"
    _install_highs_lock_probes(c_rel, env_rel, log_rel, commit, good_sha, curl_exit_code=99)
    seen_abs = tmp_path / "rel-home-abs"
    (c_rel / "tools/rust_toolchain.sh").write_text(
        (c_rel / "tools/rust_toolchain.sh").read_text()
        + f'printf "%s\\n" "$DEW_RUST_HOME" > "{seen_abs}"\n'
        + 'python3 rust/crates/rime-highs/highs_archive.py verify-local '
        + 'rust/crates/rime-highs/highs_pin.txt "$DEW_RUST_HOME" >/dev/null\n',
    )
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=c_rel, env=env_rel, check=True)
    assert Path(env_rel["SEEN"]).read_text().splitlines() == [
        "cargo ran",
        "local-only=1",
        "local-present",
    ]
    assert Path(seen_abs.read_text().strip()) == (c_rel / ".cache/dew-rust").resolve()


def _assert_terminal_and_transient_fetch_outcomes(
    tmp_path: Path,
    commit: str,
    good_sha: str,
    good_bytes: bytes,
    bad_bytes: bytes,
    url: str,
) -> None:
    archive_name = f"highs-{commit}.tar.gz"
    # Terminal integrity, exit 63, HTTP 404, and local-I/O failures must NOT retry curl;
    # only transient curl/HTTP statuses (e.g. HTTP 429) retry (row 18039).
    for tag, expected_err, expected_curls, probe in (
        (
            "filesize63",
            url,
            1,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url,
                curl_payload=b"x" * 64, max_bytes=16, curl_enforce_max_filesize=True, curl_retry=3,
            ),
        ),
        (
            "oversize-stream",
            url,
            1,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url,
                curl_payload=b"x" * 64, max_bytes=16, curl_enforce_max_filesize=False, curl_retry=3,
            ),
        ),
        (
            "tampered",
            url,
            1,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url, curl_payload=bad_bytes, curl_retry=3,
            ),
        ),
        (
            "http404",
            url,
            1,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url,
                curl_exit_code=22, curl_http_status=404, curl_retry=3,
            ),
        ),
        (
            "http404-large-stderr",
            "final-404-marker",
            1,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url,
                curl_exit_code=22, curl_http_status=404,
                curl_stderr_bytes=262_144, curl_stderr_marker="final-404-marker", curl_retry=3,
            ),
        ),
        (
            "http429",
            url,
            3,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url,
                curl_exit_code=22, curl_http_status=429, curl_retry=3,
            ),
        ),
        (
            "spawn",
            url,
            0,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url, curl_broken_exec=True, curl_retry=3,
            ),
        ),
        (
            "unknown-pin-key",
            "unknown key",
            0,
            lambda c, e, lg: _install_highs_lock_probes(
                c, e, lg, commit, good_sha, archive_url=url, extra_pin_lines="bogus_key=1\n",
            ),
        ),
    ):
        c_fail, env_f = checkout_of(tmp_path / f"c-fail-{tag}", kept=tmp_path / f"kept-empty-{tag}")
        log_f = tmp_path / f"log-fail-{tag}"
        probe(c_fail, env_f, log_f)
        res_f = subprocess.run(
            ["sh", "tools/build_rust.sh"], cwd=c_fail, env=env_f, capture_output=True, text=True,
            timeout=15,
        )
        assert res_f.returncode != 0
        assert not Path(env_f["SEEN"]).exists()
        assert not (Path(env_f["DEW_RUST_HOME"]) / "highs" / archive_name).exists()
        assert not list((Path(env_f["DEW_RUST_HOME"]) / "highs").glob("*.err"))
        assert not list((Path(env_f["DEW_RUST_HOME"]) / "highs").glob("*.hdr"))
        assert expected_err in res_f.stderr, res_f.stderr
        log_lines = log_f.read_text().splitlines()
        assert all(line.startswith("free-") for line in log_lines)
        assert sum(line.startswith("free-curl:") for line in log_lines) == expected_curls, log_lines
    _assert_large_stderr_and_unwritable_local_outcomes(tmp_path, commit, good_sha, good_bytes, url)


def _assert_large_stderr_and_unwritable_local_outcomes(
    tmp_path: Path, commit: str, good_sha: str, good_bytes: bytes, url: str
) -> None:
    archive_name = f"highs-{commit}.tar.gz"
    # Large stderr (>256 KiB, exceeding Linux's 64 KiB pipe buffer) BEFORE curl writes the valid
    # archive to stdout must never deadlock `_stream_verify_fd` and must clean up capture files
    # (row 18745).
    c_bigerr, env_be = checkout_of(tmp_path / "c-large-stderr-ok", kept=tmp_path / "kept-bigerr")
    log_be = tmp_path / "log-large-stderr-ok"
    _install_highs_lock_probes(
        c_bigerr, env_be, log_be, commit, good_sha, archive_url=url,
        curl_payload=good_bytes, curl_stderr_bytes=262_144, curl_retry=2,
    )
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=c_bigerr, env=env_be, check=True, timeout=15)
    assert Path(env_be["SEEN"]).read_text().splitlines() == [
        "cargo ran",
        "local-only=1",
        "local-present",
    ]
    assert (Path(env_be["DEW_RUST_HOME"]) / "highs" / archive_name).read_bytes() == good_bytes
    assert not list((Path(env_be["DEW_RUST_HOME"]) / "highs").glob("*.err"))
    assert not list((Path(env_be["DEW_RUST_HOME"]) / "highs").glob("*.hdr"))

    # A 429 followed by >64 KiB of response headers must still be recognized as transient HTTP 429
    # (streaming `.hdr` line-by-line rather than truncating to a 64 KiB tail) and retry to success.
    c_bighdr, env_bh = checkout_of(tmp_path / "c-large-hdr-429", kept=tmp_path / "kept-bighdr")
    log_bh = tmp_path / "log-large-hdr-429"
    _install_highs_lock_probes(
        c_bighdr, env_bh, log_bh, commit, good_sha, archive_url=url,
        curl_payload=good_bytes, curl_fail_first_partial=True,
        curl_large_429_hdr_bytes=81_920, curl_retry=2,
    )
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=c_bighdr, env=env_bh, check=True, timeout=15)
    assert (Path(env_bh["DEW_RUST_HOME"]) / "highs" / archive_name).read_bytes() == good_bytes
    assert sum(ln.startswith("free-curl:") for ln in log_bh.read_text().splitlines()) == 2
    assert not list((Path(env_bh["DEW_RUST_HOME"]) / "highs").glob("*.hdr"))

    # Unwritable local `$DEW_RUST_HOME/highs` (regular file blocking dir) fails immediately as
    # terminal local I/O with 0 curl calls, reporting the unwritable destination (never the mirror).
    kept_valid = tmp_path / "kept-valid-for-local-io"
    (kept_valid / "highs").mkdir(parents=True)
    (kept_valid / "highs" / archive_name).write_bytes(good_bytes)
    c_io, env_io = checkout_of(tmp_path / "c-fail-local-io", kept=kept_valid)
    Path(env_io["DEW_RUST_HOME"]).mkdir(parents=True, exist_ok=True)
    (Path(env_io["DEW_RUST_HOME"]) / "highs").write_text("file-blocking-local-highs")
    log_io = tmp_path / "log-fail-local-io"
    _install_highs_lock_probes(
        c_io, env_io, log_io, commit, good_sha, archive_url=url, curl_payload=good_bytes, curl_retry=3
    )
    res_io = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=c_io, env=env_io, capture_output=True, text=True,
    )
    assert res_io.returncode != 0
    assert not Path(env_io["SEEN"]).exists()
    assert str(Path(env_io["DEW_RUST_HOME"]) / "highs") in res_io.stderr, res_io.stderr
    assert str(kept_valid) not in res_io.stderr, res_io.stderr
    io_lines = log_io.read_text().splitlines()
    assert sum(line.startswith("free-curl:") for line in io_lines) == 0, io_lines
    _assert_rotated_dir_429_retries_via_inherited_fd(tmp_path, commit, good_sha, good_bytes, url)
    _assert_sigint_reaps_curl_and_cleans_staging(tmp_path, commit, good_sha, url)


def _assert_rotated_dir_429_retries_via_inherited_fd(
    tmp_path: Path, commit: str, good_sha: str, good_bytes: bytes, url: str
) -> None:
    # Rotating `$DEW_RUST_HOME/highs` immediately before curl writes its 429 header must still
    # deliver the 429 via the inherited `/dev/fd/<n>` descriptor, retry to HTTP 200 success, and
    # leave zero `.hdr`/`.err`/`.tmp` files in either the rotated or replacement directory (18755).
    archive_name = f"highs-{commit}.tar.gz"
    c_rot, env_rot = checkout_of(tmp_path / "c-rot-429", kept=tmp_path / "kept-rot-429")
    rotated_dir = Path(env_rot["DEW_RUST_HOME"]) / "highs.rotated"
    log_rot = tmp_path / "log-rot-429"
    _install_highs_lock_probes(
        c_rot, env_rot, log_rot, commit, good_sha, archive_url=url,
        curl_payload=good_bytes, curl_fail_first_partial=True,
        curl_rotate_highs_before_429=rotated_dir, curl_retry=2,
    )
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=c_rot, env=env_rot, check=True, timeout=15)
    new_highs = Path(env_rot["DEW_RUST_HOME"]) / "highs"
    assert (new_highs / archive_name).read_bytes() == good_bytes
    assert [p.name for p in new_highs.iterdir()] == [archive_name]
    assert rotated_dir.is_dir() and list(rotated_dir.iterdir()) == []
    assert sum(ln.startswith("free-curl:") for ln in log_rot.read_text().splitlines()) == 2


def _assert_sigint_reaps_curl_and_cleans_staging(
    tmp_path: Path, commit: str, good_sha: str, url: str
) -> None:
    # Cancelling a cold fetch via SIGINT (KeyboardInterrupt) must kill/reap curl and remove all
    # unpublished `.tmp`, `.hdr`, and `.err` files from `$DEW_RUST_HOME/highs` (row 18753).
    c_int, env_int = checkout_of(tmp_path / "c-sigint", kept=tmp_path / "kept-sigint")
    _seed_highs_pin(c_int, commit, good_sha, url=url, curl_retry=2)
    shims = c_int / "sigint-shims"
    shims.mkdir()
    pid_file = tmp_path / "sigint-curl.pid"
    ready_file = tmp_path / "sigint-curl.ready"
    (shims / "curl").write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "sys.stdout.buffer.write(b'partial-chunk'); sys.stdout.buffer.flush()\n"
        "sys.stderr.write('partial-stderr\\n'); sys.stderr.flush()\n"
        f"pathlib.Path({str(ready_file)!r}).write_text('ready')\n"
        "time.sleep(30)\n",
    )
    (shims / "curl").chmod(0o755)
    env_int["PATH"] = f"{shims}:{env_int['PATH']}"
    pin_path = c_int / "rust/crates/rime-highs/highs_pin.txt"
    home_dir = Path(env_int["DEW_RUST_HOME"])
    runner = (
        "import runpy, signal, sys; "
        "signal.signal(signal.SIGINT, signal.default_int_handler); "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            runner,
            str(c_int / "rust/crates/rime-highs/highs_archive.py"),
            "stage",
            str(pin_path),
            str(home_dir),
            env_int["DEW_RUST_KEPT"],
        ],
        cwd=c_int,
        env=env_int,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not ready_file.is_file():
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.05)
        assert len(list((home_dir / "highs").iterdir())) == 3
        curl_pid = int(pid_file.read_text().strip())
        proc.send_signal(signal.SIGINT)
        _, stderr_out = proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    assert proc.returncode != 0 and "KeyboardInterrupt" in stderr_out
    with pytest.raises(ProcessLookupError):
        os.kill(curl_pid, 0)
    assert list((home_dir / "highs").iterdir()) == []


def _assert_paused_curl_waiter_reuses_peers_archive_and_generation(
    tmp_path: Path, commit: str, good_sha: str, good_bytes: bytes
) -> None:
    shared_home = tmp_path / "race-curl-home"
    shared_local = shared_home / "highs" / f"highs-{commit}.tar.gz"
    shared_local.parent.mkdir(parents=True)
    shared_local.write_bytes(b"truncated-before-race")
    kept_a = tmp_path / "race-curl-kept-a"
    kept_b = tmp_path / "race-curl-kept-b"
    waiter, env_a = checkout_of(tmp_path / "race-curl-a", kept=kept_a)
    peer, env_b = checkout_of(tmp_path / "race-curl-b", kept=kept_b)
    for env_map in (env_a, env_b):
        env_map["DEW_RUST_HOME"] = str(shared_home)
    _install_highs_lock_probes(
        waiter, env_a, tmp_path / "log-race-a", commit, good_sha, curl_exit_code=22,
    )
    _install_highs_lock_probes(
        peer, env_b, tmp_path / "log-race-b", commit, good_sha, curl_payload=good_bytes,
    )
    in_curl, go_curl, a_curls = tmp_path / "a-in-curl", tmp_path / "a-go-curl", tmp_path / "a-curls"
    (waiter / "lock-shims/curl").write_text(
        '#!/bin/sh\n'
        'hdr=""; prev=""\n'
        'for a in "$@"; do if [ "$prev" = "-D" ]; then hdr="$a"; prev=""; else prev="$a"; fi; done\n'
        f'echo call >> "{a_curls}"\n'
        f': > "{in_curl}"\n'
        f'while [ ! -f "{go_curl}" ]; do sleep 0.05; done\n'
        '[ -n "$hdr" ] && printf "HTTP/1.1 429 Too Many Requests\\r\\n\\r\\n" > "$hdr"\n'
        'echo "HTTP 429" >&2\n'
        'exit 22\n',
    )
    (waiter / "lock-shims/curl").chmod(0o755)
    pa = subprocess.Popen(["sh", "tools/build_rust.sh"], cwd=waiter, env=env_a)
    try:
        deadline = time.monotonic() + 30.0
        while not in_curl.is_file():
            assert time.monotonic() < deadline and pa.poll() is None
            time.sleep(0.05)
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=peer, env=env_b, check=True, timeout=15)
        assert (peer / "src/_rime.abi3.so").read_text() == "built\n"
        assert Path(env_b["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
        assert shared_local.read_bytes() == good_bytes
        go_curl.write_text("go")
        assert pa.wait(timeout=15) == 0
    finally:
        go_curl.write_text("go")
        if pa.poll() is None:
            pa.wait(timeout=30)
    assert (waiter / "src/_rime.abi3.so").read_text() == "built\n"
    assert a_curls.read_text().splitlines() == ["call"]
    assert not Path(env_a["SEEN"]).exists()
    assert list((shared_home / "staged").iterdir()) == []


def _assert_invalid_and_unwritable_highs_mirrors(
    tmp_path: Path, commit: str, good_sha: str, good_bytes: bytes, bad_bytes: bytes
) -> None:
    archive_name = f"highs-{commit}.tar.gz"
    authentic_outside = tmp_path / "outside.tar.gz"
    authentic_outside.write_bytes(good_bytes)
    kept_link = tmp_path / "kept-link"
    (kept_link / "highs").mkdir(parents=True)
    link_slot = kept_link / "highs" / archive_name
    link_slot.symlink_to(authentic_outside)
    c3, env3 = checkout_of(tmp_path / "c3", kept=kept_link)
    _install_highs_lock_probes(c3, env3, tmp_path / "log3", commit, good_sha, curl_payload=good_bytes)
    res3 = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=c3, env=env3, capture_output=True, text=True, check=True,
    )
    assert Path(env3["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
    assert link_slot.is_symlink() and str(link_slot) in res3.stderr, res3.stderr

    kept_fifo = tmp_path / "kept-fifo"
    (kept_fifo / "highs").mkdir(parents=True)
    fifo_slot = kept_fifo / "highs" / archive_name
    os.mkfifo(fifo_slot)
    c_fifo, env_fifo = checkout_of(tmp_path / "c-fifo", kept=kept_fifo)
    _install_highs_lock_probes(
        c_fifo, env_fifo, tmp_path / "log-fifo", commit, good_sha, curl_payload=good_bytes,
    )
    res_fifo = subprocess.run(
        ["sh", "tools/build_rust.sh"], cwd=c_fifo, env=env_fifo,
        capture_output=True, text=True, check=True, timeout=15,
    )
    assert Path(env_fifo["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
    assert str(fifo_slot) in res_fifo.stderr, res_fifo.stderr

    # 4. Verified local archive + unrepairable corrupt mirror (non-directory `.tmp` blocks mirror
    #    staging even as root) or uninspectable non-directory mirror dir finishes cleanly from the
    #    verified local copy with explicit stderr warnings (never aborts).
    kept_unrepair = tmp_path / "kept-unrepair"
    (kept_unrepair / "highs").mkdir(parents=True)
    (kept_unrepair / ".tmp").write_text("file-blocking-mirror-tmp")
    unrepair_path = kept_unrepair / "highs" / archive_name
    unrepair_path.write_bytes(bad_bytes)

    kept_notdir = tmp_path / "kept-notdir"
    kept_notdir.mkdir()
    (kept_notdir / "highs").write_text("file-not-dir")

    # Symlinked `KEPT/.tmp` must never be followed or sweep unrelated `*.part` in its target,
    # and a FIFO at `KEPT/.tmp/.lock` must fail fast without blocking either publisher.
    outside_tmp = tmp_path / "outside-tmp-target"
    outside_tmp.mkdir()
    outside_unrelated = outside_tmp / "unrelated.part"
    outside_unrelated.write_text("untouched")
    kept_symtmp = tmp_path / "kept-symtmp"
    (kept_symtmp / "highs").mkdir(parents=True)
    os.symlink(outside_tmp, kept_symtmp / ".tmp")

    # Symlink at DEW_RUST_KEPT itself must NOT be dereferenced by `realpath -ms --` in build_rust.sh;
    # owned-looking stale `.part` files inside its target remain untouched and nothing publishes there.
    outside_kept_root = tmp_path / "outside-kept-root-target"
    (outside_kept_root / ".tmp").mkdir(parents=True)
    outside_highs_part = outside_kept_root / ".tmp" / f"highs-{commit}.dead01.part"
    outside_ext_part = outside_kept_root / ".tmp" / f"{'c' * 32}.dead01.part"
    outside_highs_part.write_text("owned-looking-highs-part")
    outside_ext_part.write_text("owned-looking-ext-part")
    kept_symroot = tmp_path / "kept-symroot"
    os.symlink(outside_kept_root, kept_symroot)

    kept_lockfifo = tmp_path / "kept-lockfifo"
    (kept_lockfifo / "highs").mkdir(parents=True)
    (kept_lockfifo / ".tmp").mkdir(parents=True)
    os.mkfifo(kept_lockfifo / ".tmp" / ".lock")

    for tag, kept_dir in (
        ("c4", kept_unrepair),
        ("c5", kept_notdir),
        ("c6", kept_symtmp),
        ("c7", kept_lockfifo),
        ("c8", kept_symroot),
    ):
        checkout, env = checkout_of(tmp_path / tag, kept=kept_dir)
        local_slot = Path(env["DEW_RUST_HOME"]) / "highs" / archive_name
        local_slot.parent.mkdir(parents=True)
        local_slot.write_bytes(good_bytes)
        _install_highs_lock_probes(
            checkout, env, tmp_path / f"log-{tag}", commit, good_sha, curl_exit_code=99,
        )
        res = subprocess.run(
            ["sh", "tools/build_rust.sh"],
            cwd=checkout,
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        assert (checkout / "src/_rime.abi3.so").read_text() == "built\n"
        assert Path(env["SEEN"]).read_text().splitlines() == ["cargo ran", "local-only=1", "local-present"]
        assert str(kept_dir / "highs" / archive_name) in res.stderr, res.stderr
        if tag in ("c6", "c7"):
            assert not list(kept_dir.glob("*/_rime.abi3.so"))
            ext_key_dirs = [p for p in kept_dir.iterdir() if p.name not in ("highs", ".tmp")]
            assert len(ext_key_dirs) == 1
            assert str(ext_key_dirs[0] / "_rime.abi3.so") in res.stderr, res.stderr
        elif tag == "c8":
            assert not list(outside_kept_root.glob("*/_rime.abi3.so"))
            assert not (outside_kept_root / "highs").exists()
            assert outside_highs_part.read_text() == "owned-looking-highs-part"
            assert outside_ext_part.read_text() == "owned-looking-ext-part"
            assert str(kept_symroot) in res.stderr, res.stderr
    assert unrepair_path.read_bytes() == bad_bytes
    assert outside_unrelated.read_text() == "untouched"


def _make_eio_reader(fail_inos: set[int]) -> Callable[[int, int], bytes]:
    import errno as errno_mod

    real_read = os.read

    def failing_read(fd: int, n: int) -> bytes:
        if os.fstat(fd).st_ino in fail_inos:
            raise OSError(errno_mod.EIO, os.strerror(errno_mod.EIO))
        return real_read(fd, n)

    return failing_read


def _assert_highs_resolver_eio_and_portable_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    commit: str,
    good_sha: str,
    good_bytes: bytes,
    bad_bytes: bytes,
) -> None:
    """Inside a real `KEPT/.tmp`, HiGHS publish reaps only stale `highs-<40-hex>.*.part` files;
    post-open EIO during mirror reads warns without aborting a verified local build while
    `verify-local` fails closed; and the portable non-Unix path works without `fcntl`/`dir_fd`."""
    import importlib.util
    import io
    import sys
    from contextlib import redirect_stderr, redirect_stdout

    archive_name = f"highs-{commit}.tar.gz"
    ha_path = TOOLS.parent / "rust/crates/rime-highs/highs_archive.py"
    ha_spec = importlib.util.spec_from_file_location("rime_highs_archive_test", ha_path)
    assert ha_spec is not None and ha_spec.loader is not None
    ha = importlib.util.module_from_spec(ha_spec)
    sys.modules[ha_spec.name] = ha
    ha_spec.loader.exec_module(ha)

    pin_path = tmp_path / "test_highs_pin.txt"
    pin_path.write_text(
        f"commit={commit}\nsha256={good_sha}\ntop_dir=HiGHS-test\n"
        "url=https://example.invalid/highs.tar.gz\nmax_bytes=67108864\n"
        "curl_retry=1\ncurl_retry_delay=0\n"
    )
    home_sc = tmp_path / "home-scoped"
    (home_sc / "highs").mkdir(parents=True)
    (home_sc / "highs" / archive_name).write_bytes(good_bytes)
    kept_sc = tmp_path / "kept-scoped"
    (kept_sc / ".tmp").mkdir(parents=True)
    stale_highs_part = kept_sc / ".tmp" / f"highs-{commit}.dead01.part"
    unrelated_part = kept_sc / ".tmp" / "report.backup.part"
    stale_highs_part.write_text("stale-highs")
    unrelated_part.write_text("keep-me")
    fds_before = len(os.listdir("/proc/self/fd"))
    assert ha.main(["highs_archive.py", "publish", str(pin_path), str(home_sc), str(kept_sc)]) == 0
    assert ha.main(["highs_archive.py", "reap-ext", str(kept_sc)]) == 0
    assert len(os.listdir("/proc/self/fd")) == fds_before
    assert not stale_highs_part.exists()
    assert unrelated_part.read_text() == "keep-me"
    assert (kept_sc / "highs" / archive_name).read_bytes() == good_bytes

    mirror_ino = (kept_sc / "highs" / archive_name).stat().st_ino
    local_ino = (home_sc / "highs" / archive_name).stat().st_ino
    fail_inos: set[int] = {mirror_ino}

    with monkeypatch.context() as mp:
        mp.setattr(os, "read", _make_eio_reader(fail_inos))
        err_stage, out_stage = io.StringIO(), io.StringIO()
        with redirect_stdout(out_stage), redirect_stderr(err_stage):
            rc_stage = ha.main(
                ["highs_archive.py", "stage", str(pin_path), str(home_sc), str(kept_sc), "--publish-mirror"]
            )
        assert rc_stage == 0, err_stage.getvalue()
        assert str(kept_sc / "highs" / archive_name) in err_stage.getvalue()

        fail_inos.add(local_ino)
        err_loc = io.StringIO()
        with redirect_stderr(err_loc):
            rc_loc = ha.main(["highs_archive.py", "verify-local", str(pin_path), str(home_sc)])
        assert rc_loc == 1
        assert str(home_sc / "highs" / archive_name) in err_loc.getvalue()

        # Local read EIO in `stage` on an existing archive in a writable dir is terminal:
        # must fail closed, preserve the local file inode/bytes, and never spawn curl (row 18039).
        empty_kept = tmp_path / "kept-empty-local-eio"
        err_st_eio = io.StringIO()

        def forbid_popen(*_args: object, **_kwargs: object) -> object:
            raise AssertionError("local read EIO must never spawn curl")

        mp.setattr(subprocess, "Popen", forbid_popen)
        with redirect_stderr(err_st_eio):
            rc_st_eio = ha.main(
                ["highs_archive.py", "stage", str(pin_path), str(home_sc), str(empty_kept)]
            )
        assert rc_st_eio == 1
        assert str(home_sc / "highs" / archive_name) in err_st_eio.getvalue()
    assert (home_sc / "highs" / archive_name).stat().st_ino == local_ino
    assert (home_sc / "highs" / archive_name).read_bytes() == good_bytes

    _assert_waiter_recheck_local_eio_is_terminal(
        tmp_path, monkeypatch, ha, commit, good_sha, archive_name, good_bytes,
    )

    # Delayed EIO on closing the mirror `.part` fd must warn without failing `stage --publish-mirror`.
    _assert_highs_close_eio_and_portable_mode(
        tmp_path, monkeypatch, ha, pin_path, home_sc, archive_name, good_bytes, bad_bytes, fds_before,
    )


def _assert_waiter_recheck_local_eio_is_terminal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ha: types.ModuleType,
    commit: str,
    good_sha: str,
    archive_name: str,
    good_bytes: bytes,
) -> None:
    """When a peer installs the local archive while a waiter is inside HTTP 429 and reading that
    peer-installed inode hits EIO on the waiter's recheck, the waiter must stop at attempt 1,
    report the local path (not HTTP 429), and leave the peer file intact (row 18039)."""
    import io
    from contextlib import redirect_stderr

    pin_retry = tmp_path / "test_highs_pin_waiter_eio.txt"
    pin_retry.write_text(
        f"commit={commit}\nsha256={good_sha}\ntop_dir=HiGHS-test\n"
        "url=https://example.invalid/highs.tar.gz\nmax_bytes=67108864\n"
        "curl_retry=3\ncurl_retry_delay=0\n"
    )
    home_wait = tmp_path / "home-waiter-eio"
    peer_file = home_wait / "highs" / archive_name
    kept_empty = tmp_path / "kept-waiter-eio"
    fail_inos: set[int] = set()
    curl_calls = [0]

    class _Fake429Proc:
        def __init__(self, rfd: int) -> None:
            self.stdout = os.fdopen(rfd, "rb", buffering=0)
            self.stderr = io.BytesIO(b"HTTP 429\n")

        def kill(self) -> None:
            return None

        def wait(self) -> int:
            return 22

    def fake_popen(cmd: list[str], **_kwargs: object) -> _Fake429Proc:
        curl_calls[0] += 1
        hdr_idx = cmd.index("-D") + 1
        Path(cmd[hdr_idx]).write_bytes(b"HTTP/1.1 429 Too Many Requests\r\n\r\n")
        peer_file.parent.mkdir(parents=True, exist_ok=True)
        peer_file.write_bytes(good_bytes)
        fail_inos.add(peer_file.stat().st_ino)
        rfd, wfd = os.pipe()
        os.close(wfd)
        return _Fake429Proc(rfd)

    with monkeypatch.context() as mp:
        mp.setattr(os, "read", _make_eio_reader(fail_inos))
        mp.setattr(subprocess, "Popen", fake_popen)
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc = ha.main(["highs_archive.py", "stage", str(pin_retry), str(home_wait), str(kept_empty)])
    assert rc == 1
    assert curl_calls[0] == 1, f"waiter retried curl after local recheck EIO: {curl_calls[0]}"
    assert str(peer_file) in err_buf.getvalue(), err_buf.getvalue()
    assert "429" not in err_buf.getvalue(), err_buf.getvalue()
    assert peer_file.stat().st_ino in fail_inos
    assert peer_file.read_bytes() == good_bytes


def _run_with_part_close_eio(
    monkeypatch: pytest.MonkeyPatch, kept_root: Path, fn: Callable[[], int]
) -> tuple[int, str]:
    import errno as errno_mod
    import io
    from contextlib import redirect_stderr, redirect_stdout

    real_close = os.close
    tripped = [False]

    def failing_close(fd: int) -> None:
        link = f"/proc/self/fd/{fd}"
        target = os.readlink(link) if os.path.islink(link) else ""
        # Matches `.part` ONLY (not final destination), proving `os.close` runs BEFORE `os.replace`.
        is_part = str(kept_root) in target and target.endswith(".part")
        real_close(fd)
        if is_part and not tripped[0]:
            tripped[0] = True
            raise OSError(errno_mod.EIO, os.strerror(errno_mod.EIO))

    with monkeypatch.context() as mp:
        mp.setattr(os, "close", failing_close)
        err_buf, out_buf = io.StringIO(), io.StringIO()
        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            rc = fn()
    assert tripped[0], f"expected delayed EIO on .part close under {kept_root}"
    return rc, err_buf.getvalue()


def _assert_highs_close_eio_and_portable_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ha: types.ModuleType,
    pin_path: Path,
    home_sc: Path,
    archive_name: str,
    good_bytes: bytes,
    bad_bytes: bytes,
    fds_before: int,
) -> None:
    # Empty mirror + close EIO on `.part`: warns without failing, publishes nothing, cleans `.part`.
    kept_close_eio = tmp_path / "kept-close-eio"
    rc_cl, err_cl = _run_with_part_close_eio(
        monkeypatch,
        kept_close_eio,
        lambda: ha.main(
            [
                "highs_archive.py",
                "stage",
                str(pin_path),
                str(home_sc),
                str(kept_close_eio),
                "--publish-mirror",
            ]
        ),
    )
    assert rc_cl == 0 and str(kept_close_eio / "highs" / archive_name) in err_cl, err_cl
    assert not (kept_close_eio / "highs" / archive_name).exists()
    assert not list((kept_close_eio / ".tmp").glob("*.part"))

    # Pre-existing mirror entry + close EIO on `.part`: prior entry stays intact for both HiGHS
    # and extension publishers (row 18038).
    kept_prior = tmp_path / "kept-close-eio-prior"
    prior_highs = kept_prior / "highs" / archive_name
    prior_highs.parent.mkdir(parents=True)
    prior_highs.write_bytes(bad_bytes)
    rc_pr, err_pr = _run_with_part_close_eio(
        monkeypatch,
        kept_prior,
        lambda: ha.main(["highs_archive.py", "publish", str(pin_path), str(home_sc), str(kept_prior)]),
    )
    assert rc_pr == 0 and str(prior_highs) in err_pr, err_pr
    assert prior_highs.read_bytes() == bad_bytes
    assert not list((kept_prior / ".tmp").glob("*.part"))

    ext_key = "b" * 32
    prior_ext = kept_prior / ext_key / "_rime.abi3.so"
    prior_ext.parent.mkdir(parents=True)
    prior_ext.write_bytes(b"prior-ext")
    new_ext_src = tmp_path / "new-ext.so"
    new_ext_src.write_bytes(b"new-ext-bytes")
    rc_ext, err_ext = _run_with_part_close_eio(
        monkeypatch,
        kept_prior,
        lambda: ha.main(
            ["highs_archive.py", "publish-ext", str(kept_prior), ext_key, "_rime.abi3.so", str(new_ext_src)]
        ),
    )
    assert rc_ext == 0 and str(prior_ext) in err_ext, err_ext
    assert prior_ext.read_bytes() == b"prior-ext"
    assert not list((kept_prior / ".tmp").glob("*.part"))
    assert len(os.listdir("/proc/self/fd")) == fds_before

    with monkeypatch.context() as mp:
        mp.setattr(ha, "_IS_UNIX", False)
        home_win = tmp_path / "home-portable"
        kept_win = tmp_path / "kept-portable"
        (kept_win / "highs").mkdir(parents=True)
        (kept_win / "highs" / archive_name).write_bytes(good_bytes)
        (home_win / "highs").mkdir(parents=True)
        (home_win / "highs" / archive_name).write_bytes(bad_bytes)
        assert (
            ha.main(
                [
                    "highs_archive.py",
                    "stage",
                    str(pin_path),
                    str(home_win),
                    str(kept_win),
                    "--publish-mirror",
                ]
            )
            == 0
        )
        assert (home_win / "highs" / archive_name).read_bytes() == good_bytes
        kept_win2 = tmp_path / "kept-portable-2"
        assert ha.main(["highs_archive.py", "publish", str(pin_path), str(home_win), str(kept_win2)]) == 0
        assert (kept_win2 / "highs" / archive_name).read_bytes() == good_bytes
        assert ha.main(["highs_archive.py", "verify-local", str(pin_path), str(home_win)]) == 0


def test_session_rust_built_uses_verified_attempt_local_extension_when_ready(tmp_path, monkeypatch):
    """When connected gang preparation already installed `_rime.abi3.so` into the bind-mounted attempt
    checkout (`DEW_RUST_READY=1`), `tools/armada/session.py::rust_built` accepts that file directly without
    invoking `build_rust.sh` again offline (even after `DEW_RUST_KEPT` eviction), fails closed if the
    prepared file is missing/empty, and still runs `build_rust.sh` normally when `DEW_RUST_READY` is unset."""
    import importlib.util
    import json

    import pytest

    caps = json.loads((TOOLS / "armada" / "capabilities.json").read_text())
    assert caps.get("gang_rust_ready") == 1 and not isinstance(caps.get("gang_rust_ready"), bool)
    spec = importlib.util.spec_from_file_location("armada_session_17963", TOOLS / "armada" / "session.py")
    assert spec is not None and spec.loader is not None
    armada_session = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(armada_session)

    kept = tmp_path / "kept"
    checkout, env = checkout_of(tmp_path / "attempt", kept=kept)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=checkout, env=env, check=True)
    shutil.rmtree(kept)
    # Replace build_rust.sh with a trap that must NEVER be invoked when DEW_RUST_READY=1 is active.
    (checkout / "tools/build_rust.sh").write_text("#!/bin/sh\necho unexpected-rebuild >&2\nexit 99\n")

    monkeypatch.chdir(checkout)
    monkeypatch.setenv("DEW_RUST_READY", "1")
    monkeypatch.delenv("DEW_RUST_DESTINATION", raising=False)
    assert armada_session.rust_built(30.0) >= 0.0
    assert (checkout / "src/_rime.abi3.so").read_text() == "built\n"

    # Missing or empty prepared extension fails closed rather than silently invoking build_rust.sh offline.
    (checkout / "src/_rime.abi3.so").unlink()
    with pytest.raises(RuntimeError):
        armada_session.rust_built(30.0)
    (checkout / "src/_rime.abi3.so").write_bytes(b"")
    with pytest.raises(RuntimeError):
        armada_session.rust_built(30.0)

    # Non-gang path (`DEW_RUST_READY` unset) invokes `tools/build_rust.sh` normally.
    monkeypatch.delenv("DEW_RUST_READY")
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        armada_session.rust_built(30.0)
    assert exc_info.value.returncode == 99
