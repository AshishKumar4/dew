"""tools/build_rust.sh's local mirror (`DEW_RUST_KEPT`) and attempt prebuilt (`DEW_RUST_PREBUILT`):
single-open consumption resilient to eviction, sealed local publication with zero shared-mount access,
lock waiter reuse, and non-evictable prebuilt handoff for offline gang ranks."""

import os
import shutil
import subprocess
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def checkout_of(
    tmp_path: Path, *, kept: Path | None = None, prebuilt: Path | None = None,
) -> tuple[Path, dict[str, str]]:
    """A checkout holding rust/ and build_rust.sh, its environment beside it: HOME and DEW_RUST_HOME in
    `tmp_path`, local mirror `DEW_RUST_KEPT`, optional `DEW_RUST_PREBUILT`, a retired shared-mount sentinel
    `DEW_RUST_ARTIFACTS` that must never be touched, and a cargo stub recording invocations in `SEEN`."""
    checkout = tmp_path / "checkout"
    (checkout / "rust").mkdir(parents=True)
    (checkout / "rust/Cargo.toml").write_text("[workspace]\n")
    (checkout / "tools").mkdir()
    for name in ("build_rust.sh", "sync_tree.py"):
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
    `DEW_RUST_ARTIFACTS`; a second cold checkout consumes the mirrored entry through one open with no cargo
    run; an unavailable mirror never blocks checkout installation; and `DEW_RUST_PREBUILT` survives mirror
    eviction between connected gang preparation and offline rank startup."""
    kept = tmp_path / "shared-mirror"
    first, first_env = checkout_of(tmp_path / "first", kept=kept)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
    assert (first / "src/_rime.abi3.so").read_text() == "built\n"
    assert [path.read_text() for path in kept.glob("*/_rime.abi3.so")] == ["built\n"]
    assert Path(first_env["SEEN"]).read_text() == "cargo ran\n"
    assert not Path(first_env["SHARED"]).exists()

    # Second cold checkout consumes the mirrored entry with zero cargo builds and populates DEW_RUST_PREBUILT.
    prebuilt = tmp_path / "gang-prebuilt"
    second, second_env = checkout_of(tmp_path / "second", kept=kept, prebuilt=prebuilt)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=second, env=second_env, check=True)
    assert (second / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(second_env["SEEN"]).exists()

    # Evicting the mirror entry before the offline rank runs still hits DEW_RUST_PREBUILT with zero cargo.
    shutil.rmtree(kept)
    rank, rank_env = checkout_of(tmp_path / "rank", kept=kept, prebuilt=prebuilt)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=rank, env=rank_env, check=True)
    assert (rank / "src/_rime.abi3.so").read_text() == "built\n"
    assert not Path(rank_env["SEEN"]).exists()

    # An unwritable/non-directory mirror never blocks local checkout installation or leaves staged files.
    blocked_mirror = tmp_path / "blocked-mirror"
    blocked_mirror.write_text("file-not-dir")
    third, third_env = checkout_of(tmp_path / "third", kept=blocked_mirror)
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=third, env=third_env, check=True)
    assert (third / "src/_rime.abi3.so").read_text() == "built\n"
    assert Path(third_env["SEEN"]).read_text() == "cargo ran\n"
    assert list((Path(third_env["DEW_RUST_HOME"]) / "staged").iterdir()) == []


def test_a_build_that_waited_for_the_machine_takes_what_the_build_before_it_kept(tmp_path):
    """A build of a key the mirror kept while it waited for the machine's lock takes that entry through one
    open and runs no cargo; an entry evicted while reading falls through cleanly to build."""
    first, first_env = checkout_of(tmp_path / "first")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
    (key,) = [path.name for path in Path(first_env["DEW_RUST_KEPT"]).iterdir()]

    checkout, env = checkout_of(tmp_path / "second")
    shims = tmp_path / "shims"
    shims.mkdir()
    real, real_mktemp, real_mv = shutil.which("flock"), shutil.which("mktemp"), shutil.which("mv")
    kept = Path(env["DEW_RUST_KEPT"]) / key
    wait_lock = Path(env["DEW_RUST_HOME"]) / ".build.lock"
    wait_probe = tmp_path / "wait-mirror-copy.log"
    # Leave `$kept` absent while holding `.build.lock` and seed it only in the unlocked mirror attempt's
    # `mktemp` hook: a locked pre-check skips the mirror attempt and runs Cargo, whereas releasing
    # `.build.lock` before probing the mirror sees `before` with zero Cargo runs.
    (shims / "mktemp").write_text(
        '#!/bin/sh\n'
        f'case "${{1:-}}" in "{env["DEW_RUST_HOME"]}/staged"/..mine.*)\n'
        f'  {real} -n "{wait_lock}" true || {{ echo "locked-open" >> "{wait_probe}"; exit 99; }}\n'
        f'  mkdir -p "{kept}" && echo before > "{kept}/_rime.abi3.so"\n'
        f'  echo "free-open" >> "{wait_probe}" ;;\nesac\nexec {real_mktemp} "$@"\n',
    )
    (shims / "mktemp").chmod(0o755)
    (shims / "mv").write_text(
        '#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
        f'case "$last" in "{env["DEW_RUST_HOME"]}/staged"/.mine.*)\n'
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

    # A nonempty directory at the mirror entry is never deleted or populated with hidden copies.
    nonempty, nonempty_env = checkout_of(tmp_path / "nonempty")
    keep_dir = Path(nonempty_env["DEW_RUST_KEPT"]) / key / "_rime.abi3.so"
    keep_dir.mkdir(parents=True)
    (keep_dir / "keep").write_text("do-not-delete")
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=nonempty, env=nonempty_env, check=True)
    assert (nonempty / "src/_rime.abi3.so").read_text() == "built\n"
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
        f'  echo "free:$last" >> "{solo_log}" ;;\nesac\nexec {real_mv} "$@"\n',
    )
    (solo_shims / "mv").chmod(0o755)
    solo_env["PATH"] = f"{solo_shims}:{solo_env['PATH']}"
    subprocess.run(["sh", "tools/build_rust.sh"], cwd=solo, env=solo_env, check=True)
    probed = solo_log.read_text().splitlines()
    assert len(probed) == 2 and all(line.startswith("free:") for line in probed), probed
    assert list((Path(solo_env["DEW_RUST_HOME"]) / "staged").iterdir()) == []

    stale_keys = {p.name for p in Path(solo_env["DEW_RUST_KEPT"]).iterdir()}
    (solo / "rust/Cargo.toml").write_text("[workspace]\n# changed key\n")
    (solo / "src/_rime.abi3.so").unlink()
    (solo / "tools/rust_toolchain.sh").write_text("#!/bin/sh\nexit 101\n")
    assert subprocess.run(["sh", "tools/build_rust.sh"], cwd=solo, env=solo_env).returncode == 101
    assert not (solo / "src/_rime.abi3.so").exists()
    assert {p.name for p in Path(solo_env["DEW_RUST_KEPT"]).iterdir()} == stale_keys
    assert len(list((tmp_path / "solo-prebuilt").glob("*/_rime.abi3.so"))) == 1


def test_interleaved_builds_preserve_live_handoff_and_exit_without_cargo_lock(tmp_path):
    """While key K is paused at destination install: an unrelated K2 build reaps dead/unpaired orphans
    without disturbing K's live handoff; while a slow K3 build is stalled inside its post-Cargo staging
    copy holding `.build.lock`, a new K waiter still pins K's live handoff via `.staged.lock` alone
    (zero Cargo runs, zero wait on K3) and K itself finishes exit cleanup without blocking on K3."""
    real_mv = shutil.which("mv")
    shared_home, shared_kept = tmp_path / "shared-home", tmp_path / "shared-kept"
    first, first_env = checkout_of(tmp_path / "race-a", kept=shared_kept, prebuilt=tmp_path / "race-a-pre")
    other, other_env = checkout_of(tmp_path / "race-k2", kept=shared_kept)
    slow, slow_env = checkout_of(tmp_path / "race-k3", kept=shared_kept)
    waiter, waiter_env = checkout_of(tmp_path / "race-b", kept=shared_kept, prebuilt=tmp_path / "race-b-pre")
    for env_map in (first_env, other_env, slow_env, waiter_env):
        env_map["DEW_RUST_HOME"] = str(shared_home)
    (other / "rust/Cargo.toml").write_text("[workspace]\n# key K2\n")
    (other / "tools/rust_toolchain.sh").write_text(
        'echo "cargo ran" >> "$SEEN"\n'
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built-k2 > "$CARGO_TARGET_DIR/release/lib_rime.so"\n',
    )
    k3_copying, k3_go = tmp_path / "k3-copying", tmp_path / "k3-go"
    (slow / "rust/Cargo.toml").write_text("[workspace]\n# key K3\n")
    (slow / "tools/rust_toolchain.sh").write_text(
        'mkdir -p "$CARGO_TARGET_DIR/release" && echo built-k3 > "$CARGO_TARGET_DIR/release/lib_rime.so"\n',
    )
    k3_shims = tmp_path / "k3-shims"
    k3_shims.mkdir()
    (k3_shims / "mv").write_text(
        '#!/bin/sh\nfor a in "$@"; do last="$a"; done\n'
        f'case "$last" in "{shared_home}/staged"/.mine.*)\n'
        f'  : > "{k3_copying}"\n'
        f'  while [ ! -f "{k3_go}" ]; do sleep 0.05; done ;;\nesac\nexec {real_mv} "$@"\n',
    )
    (k3_shims / "mv").chmod(0o755)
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
        (staged_dir / ".mine.unpaired").write_text("orphan")
        (staged_dir / "dead._rime.abi3.so").write_text("orphan")
        (staged_dir / "dead._rime.abi3.so.owner").write_text("dead")
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=other, env=other_env, check=True)
        assert (other / "src/_rime.abi3.so").read_text() == "built-k2\n"
        assert not (staged_dir / ".mine.unpaired").exists()
        assert not (staged_dir / "dead._rime.abi3.so").exists()
        # Start K3 and pause it mid-copy (`copied_open "$built" "$mine"`) while holding `.build.lock`.
        p3 = subprocess.Popen(["sh", "tools/build_rust.sh"], cwd=slow, env=slow_env)
        while not k3_copying.is_file():
            assert time.monotonic() < deadline and p3.poll() is None
            time.sleep(0.05)
        # While K3 is stalled mid-copy under `.build.lock`, a new K waiter pins K's live handoff
        # via `.staged.lock` alone (zero Cargo runs) AND K finishes exit cleanup immediately!
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=waiter, env=waiter_env, check=True, timeout=15)
        assert (waiter / "src/_rime.abi3.so").read_text() == "built\n"
        assert list((tmp_path / "race-b-pre").glob("*/_rime.abi3.so"))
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
