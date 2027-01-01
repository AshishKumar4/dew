"""A file written through dew._files is the old one or the new one, never part of one."""

import concurrent.futures
import contextlib
import inspect
import os
from pathlib import Path

import pytest
from process_support import an_interrupt_at
from tool_support import descriptors

from dew._files import replaced, staged, swapped, write_atomically, written_once


def test_a_write_that_fails_leaves_the_old_file_and_no_temporary(tmp_path):
    target = tmp_path / "run.json"
    target.write_text("old")
    def write(temporary) -> None:
        temporary.write_text("half of the new")
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        replaced(target, write)
    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_writers_of_one_file_each_publish_it_whole(tmp_path):
    """Each thread writes its own megabyte and every write succeeds; the file
    that remains is one of them entire, and no writer's temporary is left
    beside it."""
    target = tmp_path / "ledger.json"
    contents = [bytes([index]) * 2**20 for index in range(8)]
    with concurrent.futures.ThreadPoolExecutor(len(contents)) as pool:
        writes = [pool.submit(write_atomically, target, content) for content in contents]
    for write in writes:
        write.result()
    assert target.read_bytes() in contents
    assert list(tmp_path.iterdir()) == [target]


def test_a_file_written_once_is_never_replaced_by_a_later_writer_of_its_name(tmp_path):
    """Concurrent writers of one name each write it only where it is not there (`written_once`): exactly
    one publishes, the file a reader opened first is the file that stays (its inode, its contents), and no
    writer's temporary is left beside it."""
    target = tmp_path / "closure"
    contents = [bytes([index]) * 2**20 for index in range(8)]
    with concurrent.futures.ThreadPoolExecutor(len(contents)) as pool:
        writes = [pool.submit(written_once, target, content) for content in contents]
    assert sum(write.result() for write in writes) == 1
    with open(target, "rb") as reader:
        held = os.fstat(reader.fileno()).st_ino
        assert written_once(target, b"another") is False
        assert reader.read() in contents
    assert target.stat().st_ino == held and list(tmp_path.iterdir()) == [target]


def test_a_directory_is_published_by_the_writer_that_finishes_first_and_kept_whole(tmp_path):
    """Two writers stage one cache entry; the one whose write ends first
    publishes it, the later one's is dropped, and no staging is left."""
    target = tmp_path / "entry"
    def later(staging: Path) -> None:
        (staging / "weights").write_text("later")
        staged(target, lambda sooner: (sooner / "weights").write_text("sooner"))

    staged(target, later)
    assert (target / "weights").read_text() == "sooner"
    assert list(tmp_path.iterdir()) == [target]


def test_a_directory_whose_block_fails_is_not_published(tmp_path):
    target = tmp_path / "entry"
    def written(staging: Path) -> None:
        (staging / "weights").write_text("half")
        raise RuntimeError("crash")

    with pytest.raises(RuntimeError):
        staged(target, written)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", ["../escape.json", "/etc/passwd", "a/../../b", "a/./b", "a//b", "a\\..\\b",
                                  "C:/windows/file", "."])
def test_every_reader_of_outside_paths_refuses_one_out_of_its_directory_alike(path):
    """A path out of the directory it is read against, or written in a form that could reach out of it (a
    `.` or empty part, a backslash, a drive), is refused alike by every reader of outside input: a saved
    run's tokenizer files, a DDUF archive's entries, a source's subfolder and a sandboxed program's files,
    and a store's child, each through the one test of it (`dew._files.inside`). Their rules differed: only
    a tokenizer's refused `.`, empty parts, backslashes and drives, so a fix to one left the others
    weaker."""
    from dew._files import inside
    from dew.data.storage import Store
    from dew.data.text import confined_files
    from dew.interop.dduf import _contained
    from dew.interop.sources import SourceReference
    from dew.rl.sandbox import Program

    assert not inside(path)
    for read in (lambda: confined_files({path: "0" * 64}), lambda: _contained({path: (0, 1)}, "archive"),
                 lambda: SourceReference("org/name", subfolder=path),
                 lambda: Program(command=("python",), files={path: ""}),
                 lambda: Store("/tmp").child(path)):
        with pytest.raises(ValueError):
            read()
    assert inside("transformer/config.json") and inside("unet/") and not inside("unet/", directory=False)


def test_publishers_of_one_destination_validate_and_replace_it_in_turn(tmp_path):
    """Two Dew publishers of one destination take its validation and replacement one at a time: one held
    between its validation and its exchange keeps the other from validating the tree it is about to
    replace (train 1383's review: a publisher's exchange displaced a sidecar another had published after
    its validation)."""
    import threading

    from dew._files import exchange_directories

    destination = tmp_path / "release"
    destination.mkdir()
    (destination / "model.safetensors").write_text("first")
    events: list[str] = []
    paused, resume = threading.Event(), threading.Event()

    def validated(written, held, directory):
        events.append(f"{threading.current_thread().name} validates")
        return set()

    def exchanged(staging, directory):
        if threading.current_thread().name == "first":
            paused.set()
            assert resume.wait(30)
        exchange_directories(staging, directory)
        events.append(f"{threading.current_thread().name} exchanged")

    def publish(text):
        def written(staging: Path) -> None:
            (staging / "model.safetensors").write_text(text)

        swapped(destination, validated, written, exchange=exchanged)

    first = threading.Thread(target=publish, args=("one",), name="first")
    second = threading.Thread(target=publish, args=("two",), name="second")
    first.start()
    assert paused.wait(30)
    second.start()
    second.join(1)
    # The second publisher waits on the first's publication, not validating the tree it replaces.
    assert second.is_alive() and "second validates" not in events
    resume.set()
    first.join(30)
    second.join(30)
    assert events.index("first exchanged") < events.index("second validates")
    assert (destination / "model.safetensors").read_text() == "two"


def test_dews_file_locks_hold_across_processes_and_tree_removal_stays_inside_its_tree(tmp_path):
    """Dew's locks (`dew._files.locked`, `Unlocking`, retention's pins) and its removal of a discarded tree,
    proved across processes by tools/locking_proof.py: pins share, an exclusive lock refuses both kinds at
    once and frees on its holder's close, a waited lock comes only after its holder's release, a release's
    publication lock excludes another process's and concurrent publishers leave one's release whole, records
    written under the lock stay whole, and a link out of a removed tree keeps its target's file."""
    from tool_support import load

    # Each step raises where it does not hold.
    load("locking_proof").proved(tmp_path / "proof")


def test_an_interrupt_at_each_point_of_an_atomic_write_leaves_no_descriptor_and_no_temporary(tmp_path):
    """An atomic write (`write_atomically`, the writer a release's files take), interrupted at each point it
    reaches of the file module's own code, ends with no descriptor of its own left open and no temporary
    beside its target, which holds its old contents or the new whole (row 20986: the temporary's
    descriptor was opened and closed before its removal was armed, and an interrupt between them leaked
    both)."""
    from dew import _files

    target = tmp_path / "release.json"
    functions = [inspect.unwrap(each) for each in vars(_files).values()
                 if inspect.isfunction(each) and each.__module__ == _files.__name__]
    landing = 0
    while True:
        target.write_text("old")
        opened = descriptors()
        with an_interrupt_at(landing, *functions) as calls, contextlib.suppress(KeyboardInterrupt):
            _files.write_atomically(target, "new")
        assert not descriptors() - opened, landing
        assert [path.name for path in tmp_path.iterdir()] == [target.name], landing
        assert target.read_text() in ("old", "new"), landing
        if calls[0] <= landing:
            break
        landing += 1
