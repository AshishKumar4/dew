"""A file written through dew._files is the old one or the new one, never part of one."""


import pytest

from dew._files import swapped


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
        with swapped(destination, validated, exchange=exchanged) as staging:
            (staging / "model.safetensors").write_text(text)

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
