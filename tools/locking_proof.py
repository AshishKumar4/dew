"""Dew's file locks and tree removal, proved across processes on the system it runs on.

    python tools/locking_proof.py DIRECTORY

Runs Dew's own calls (`dew._files.locked`, `unlocked`, `Unlocking`, `dew.data.retention.read_pin` and
`evictable`, `dew._files._removed`) in this process and in children of it, each step said as `LOCKPROOF <step>
ok` and the run ending `LOCKPROOF all ok`; any step that does not hold raises, and the run exits non-zero. The
same program is tests/test_files.py's on Linux and check-install's on Windows, where `locked` is LockFileEx's
lock and `_removed` removes a tree by its paths:

- shared: a pin another process holds is shared with this one's, and keeps evicting off until both are closed;
- exclusive: a lock another process holds exclusively refuses this one's shared and exclusive locks at once,
  and is free the moment its holder closes the file (`Unlocking`), Windows' eventual release on close aside;
- waits: a lock waited for is taken only once its holder releases it, and then at once;
- publication: a release's publication lock, on its descriptor, refuses another process's while held, and
  publishers of one release at once leave it one publisher's whole;
- integrity: writers that append records in pieces, each record under the exclusive lock of a separate file
  (a Windows lock is mandatory, so the data is never the locked file), leave every record whole;
- tree: a tree removed with a link to a folder outside it (a junction on Windows) leaves that folder's file;
- sandbox (Windows alone): the RL sandbox refuses before any process starts.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import time
from pathlib import Path

RECORDS, PIECES, WRITERS = 200, 4, 4
"""Each integrity writer's records, the pieces each is written in, and the writers at once."""
PARTS, PUBLISHERS = 8, 4
"""Each publisher's files of one release, and the publishers of it at once."""


def waited(path: Path, seconds: float = 60.0) -> None:
    """Return once `path` exists, raising after `seconds`."""
    until = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() > until:
            raise TimeoutError(f"{path} never appeared")
        time.sleep(0.01)


def child(role: str, directory: Path) -> None:
    """A child's part: hold a pin or a lock until told, or write records under the lock."""
    from dew._files import Unlocking, locked, unlocked
    from dew.data.retention import read_pin

    if role == "pin":
        pin = read_pin(directory / "guard.pin")
        (directory / "held").touch()
        waited(directory / "release")
        pin.close()
        (directory / "released").touch()
    elif role == "exclusive":
        with Unlocking(directory / "guard.pin", "a+") as held:
            locked(held)
            (directory / "held").touch()
            waited(directory / "release")
            (directory / "releasing").write_text(repr(time.monotonic()))
        (directory / "released").touch()
    elif role == "publication":
        from dew._files import _publication_lock, _publishing

        lock = _publication_lock(directory / "release")
        with _publishing(lock):
            (directory / "held").touch()
            waited(directory / "release-lock")
        os.close(lock)
        (directory / "released").touch()
    elif role.startswith("publisher"):
        from dew._files import swapped

        index = int(role.removeprefix("publisher"))
        waited(directory / "go")
        try:
            with swapped(directory / "release", lambda written, held, release: set()) as staging:
                for part in range(PARTS):
                    (staging / f"part{part}").write_text(f"{index}:{part}\n" * 512)
        except OSError as refused:
            # A release another publisher made is replaced only by an exchange, which Windows has none of.
            if refused.errno != errno.ENOSYS:
                raise
            (directory / f"refused{index}").touch()
    elif role.startswith("writer"):
        index = int(role.removeprefix("writer"))
        with Unlocking(directory / "data.lock", "a+") as guard, \
                (directory / "data").open("ab", buffering=0) as data:
            for record in range(RECORDS):
                body = f"{index:02d}:{record:04d}:".encode() * 64
                locked(guard)
                try:
                    for piece in range(PIECES):
                        data.write(body[piece * len(body) // PIECES:(piece + 1) * len(body) // PIECES])
                        time.sleep(0)
                    data.write(b"\n")
                finally:
                    unlocked(guard)
    else:
        raise ValueError(role)


def started(role: str, directory: Path) -> subprocess.Popen[bytes]:
    """A child of this program in `role` (`child`), working in `directory`."""
    return subprocess.Popen([sys.executable, __file__, "--child", role, str(directory)])


def step(name: str) -> None:
    """Say the step `name` held."""
    print(f"LOCKPROOF {name} ok", flush=True)


def shared(root: Path) -> None:
    """A pin another process holds is shared with this one's, and keeps evicting off until both are closed."""
    from dew.data.retention import evictable, read_pin

    directory = root / "shared"
    directory.mkdir(parents=True)
    holder = started("pin", directory)
    waited(directory / "held")
    mine = read_pin(directory / "guard.pin")
    with evictable(directory / "guard.pin") as free:
        assert not free, "a pin two processes hold was evictable"
    mine.close()
    with evictable(directory / "guard.pin") as free:
        assert not free, "a pin another process holds was evictable"
    (directory / "release").touch()
    waited(directory / "released")
    assert holder.wait(60) == 0
    with evictable(directory / "guard.pin") as free:
        assert free, "a pin no process holds was not evictable"


def exclusive(root: Path) -> None:
    """A lock another process holds exclusively refuses this one's, shared or exclusive, at once; free the
    moment its holder closes the file."""
    from dew._files import Unlocking, locked

    directory = root / "exclusive"
    directory.mkdir(parents=True)
    holder = started("exclusive", directory)
    waited(directory / "held")
    with Unlocking(directory / "guard.pin", "a+") as mine:
        for kind in ("shared", "exclusive"):
            try:
                locked(mine, shared=kind == "shared", wait=False)
            except BlockingIOError:
                continue
            raise AssertionError(f"a {kind} lock was taken beside an exclusive one")
        (directory / "release").touch()
        waited(directory / "released")
        locked(mine, wait=False)
    assert holder.wait(60) == 0


def waits(root: Path) -> None:
    """A lock waited for is taken only once its holder releases it."""
    from dew._files import Unlocking, locked

    directory = root / "waits"
    directory.mkdir(parents=True)
    holder = started("exclusive", directory)
    waited(directory / "held")
    with Unlocking(directory / "guard.pin", "a+") as mine:
        (directory / "release").touch()
        locked(mine)
        taken = time.monotonic()
    releasing = float((directory / "releasing").read_text())
    assert taken >= releasing, "a waited lock was taken before its holder released it"
    assert holder.wait(60) == 0


def publication(root: Path) -> None:
    """A release's publication lock (`dew._files._publishing`, taken on the descriptor `_publication_lock`
    opens) that another process holds refuses this process's at once and is free once released; publishers of
    one release at once leave it one publisher's whole, never a mix, each other publisher's refused only where
    the system has no exchange to replace a release with (any but Linux)."""
    from dew._files import _publication_lock, locked, unlocked

    directory = root / "publication"
    directory.mkdir(parents=True)
    holder = started("publication", directory)
    waited(directory / "held")
    lock = _publication_lock(directory / "release")
    try:
        try:
            locked(lock, wait=False)
        except BlockingIOError:
            print("publication: a second taker is refused while another process holds the lock", flush=True)
        else:
            raise AssertionError("a release's publication lock was taken beside another process's")
        (directory / "release-lock").touch()
        waited(directory / "released")
        locked(lock, wait=False)
        unlocked(lock)
    finally:
        os.close(lock)
    assert holder.wait(60) == 0
    publishers = [started(f"publisher{index}", directory) for index in range(PUBLISHERS)]
    (directory / "go").touch()
    assert all(publisher.wait(300) == 0 for publisher in publishers)
    release = directory / "release"
    parts = sorted(path.name for path in release.iterdir())
    assert parts == sorted(f"part{part}" for part in range(PARTS)), parts
    owners = {(release / name).read_text().split(":")[0] for name in parts}
    assert len(owners) == 1, f"a release mixed publishers' files: {owners}"
    for name in parts:
        assert (release / name).read_text() == f"{next(iter(owners))}:{name.removeprefix('part')}\n" * 512
    # Linux exchanges a release in place (renameat2); macOS and Windows have no such call, so there the other
    # publishers are refused before anything moves (`dew._files.exchange_directories`).
    refused = sorted(path.name for path in directory.glob("refused*"))
    assert not refused or sys.platform != "linux", refused


def integrity(root: Path) -> None:
    """Writers appending records in pieces, each record under the exclusive lock of a separate file, leave
    every record whole."""
    directory = root / "integrity"
    directory.mkdir(parents=True)
    writers = [started(f"writer{index}", directory) for index in range(WRITERS)]
    assert all(writer.wait(300) == 0 for writer in writers)
    lines = (directory / "data").read_bytes().splitlines()
    assert len(lines) == WRITERS * RECORDS, len(lines)
    for line in lines:
        assert line == line[:8] * 64, f"a record interleaved with another: {line[:40]!r}"
    assert sorted(line[:8] for line in lines) == sorted(
        f"{index:02d}:{record:04d}:".encode() for index in range(WRITERS) for record in range(RECORDS))


def tree(root: Path) -> None:
    """A tree removed with a link to a folder outside it (a junction on Windows) leaves that folder's file."""
    from dew._files import _removed

    directory = root / "tree"
    outside = directory / "outside"
    outside.mkdir(parents=True)
    (outside / "keep.txt").write_text("kept")
    discarded = directory / "discarded"
    (discarded / "inner").mkdir(parents=True)
    (discarded / "inner" / "file.txt").write_text("gone")
    link = discarded / "inner" / "outward"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    _removed(discarded)
    assert not os.path.lexists(discarded), "the discarded tree was left"
    assert (outside / "keep.txt").read_text() == "kept", "a folder linked from the tree lost its file"


def sandbox(root: Path) -> None:
    """On Windows, which enforces neither RLIMIT_CPU/AS nor a process group the sandbox owns, the RL sandbox
    refuses before any process starts (`dew.rl.sandbox.launched`), and dew.rl imports there."""
    import subprocess as spawning

    from dew.rl import sandbox as rl_sandbox

    def started(*_: object, **__: object) -> None:
        raise AssertionError("the sandbox started a process on Windows")

    # Every process the sandbox could start goes through subprocess's Popen: one started fails the proof.
    kept = spawning.Popen
    spawning.Popen = started
    try:
        rl_sandbox.launched((sys.executable, "-c", "pass"), rl_sandbox.SandboxLimits(), str(root))
    except NotImplementedError as refused:
        print(f"sandbox: refused before any process started: {refused}", flush=True)
    else:
        raise AssertionError("the sandbox did not refuse Windows")
    finally:
        spawning.Popen = kept


STEPS = (shared, exclusive, waits, publication, integrity, tree,
         *((sandbox,) if sys.platform == "win32" else ()))
"""Every step, in order: the sandbox's refusal on Windows alone, where it refuses."""


def proved(root: Path) -> None:
    """Every step, each in a directory of its own under `root`, each said as it holds."""
    for proof in STEPS:
        proof(root)
        step(proof.__name__)
    print("LOCKPROOF all ok", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], Path(sys.argv[3]))
    else:
        proved(Path(sys.argv[1]))
