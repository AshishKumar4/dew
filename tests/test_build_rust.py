"""tools/build_rust.sh's local mirror (`DEW_RUST_KEPT`) and attempt prebuilt (`DEW_RUST_PREBUILT`):
single-open consumption resilient to eviction, sealed local publication with diagnostics and dead-writer
reaping, single-generation handoff with live waiter retention, and non-evictable prebuilt handoff."""

import fcntl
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
    dead_part = pub_tmp / "dead.000001.part"
    dead_part.write_text("abandoned-copy")
    live_part = pub_tmp / "live.000002.part"
    live_part.write_text("in-flight-copy")
    with open(live_part, "r+") as live_fh:
        fcntl.flock(live_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        first, first_env = checkout_of(tmp_path / "first", kept=kept)
        subprocess.run(["sh", "tools/build_rust.sh"], cwd=first, env=first_env, check=True)
        assert not dead_part.exists()
        assert live_part.is_file()
    assert (first / "src/_rime.abi3.so").read_text() == "built\n"
    assert [path.read_text() for path in kept.glob("*/_rime.abi3.so")] == ["built\n"]
    assert Path(first_env["SEEN"]).read_text() == "cargo ran\n"
    assert not Path(first_env["SHARED"]).exists()

    # Second cold checkout consumes the mirrored entry with zero cargo builds, populates DEW_RUST_PREBUILT,
    # and reaps both abandoned mirror `.tmp/*.part` files and abandoned staged generations on a warm hit
    # (rows 17910, 17933).
    dead_warm = pub_tmp / "dead-warm.000003.part"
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

    # A warm mirror hit whose required DEW_RUST_PREBUILT write fails must exit nonzero with the
    # destination error on stderr and NEVER fall through to Cargo.
    bad_prebuilt = tmp_path / "bad-prebuilt"
    bad_prebuilt.write_text("not-a-directory")
    bad_pre, bad_pre_env = checkout_of(tmp_path / "bad-pre", kept=kept, prebuilt=bad_prebuilt)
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

    # A failing flock on mirror temp registration aborts mirror publication cleanly with a stderr warning,
    # leaving local checkout installation intact and no partial artifact behind.
    real_flock = shutil.which("flock")
    lockfail_kept = tmp_path / "lockfail-mirror"
    lockfail, lockfail_env = checkout_of(tmp_path / "lockfail", kept=lockfail_kept)
    lf_shims = tmp_path / "lf-shims"
    lf_shims.mkdir()
    (lf_shims / "flock").write_text(
        '#!/bin/sh\n'
        'if [ "${1:-}" = "3" ]; then echo "simulated mirror flock failure" >&2; exit 1; fi\n'
        f'exec {real_flock} "$@"\n',
    )
    (lf_shims / "flock").chmod(0o755)
    lockfail_env["PATH"] = f"{lf_shims}:{lockfail_env['PATH']}"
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
    with pytest.raises(RuntimeError, match="DEW_RUST_READY=1"):
        armada_session.rust_built(30.0)
    (checkout / "src/_rime.abi3.so").write_bytes(b"")
    with pytest.raises(RuntimeError, match="DEW_RUST_READY=1"):
        armada_session.rust_built(30.0)

    # Non-gang path (`DEW_RUST_READY` unset) invokes `tools/build_rust.sh` normally.
    monkeypatch.delenv("DEW_RUST_READY")
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        armada_session.rust_built(30.0)
    assert exc_info.value.returncode == 99
