"""The CI store on a shared filesystem (tools/armada/r2.py): the Worker's contract over files, and
the compare-and-swap records.py's epochs rest on, under writers racing in separate processes."""

import json
import multiprocessing
import os
import zlib
from pathlib import Path

import pytest

from tools.armada import r2
from tools.armada.r2 import FileStore


@pytest.mark.parametrize("body", [bytes(4096), b"one" * 1000, json.dumps(["row"] * 5000).encode()],
                         ids=["all zero", "stored", "compressed"])
def test_a_version_is_read_once_all_its_bytes_have_come_and_never_before(tmp_path, body):
    """A mount names a version, its size right, before all its bytes have come, zeros for the rest: a record
    read so ended the task that parsed it. An object of zeros is one as any other."""
    store = FileStore(tmp_path)
    store.put("records/a", b"an earlier version")
    store.put("records/a", body)
    version = max(path for path in store.versions("records/a").iterdir() if path.name.isdigit())
    written = version.read_bytes()
    for come in {0, 1, len(written) // 2, len(written) - 1}:
        partly = written[:come] + bytes(len(written) - come)
        version.write_bytes(partly)
        if partly == written:
            continue
        with pytest.raises(r2.Unavailable):
            store.get("records/a")
    version.write_bytes(written)
    assert store.get("records/a") == body


def test_a_conditional_write_holds_only_on_its_etag_and_a_late_or_replayed_one_never_lands(tmp_path):
    """If-None-Match: * writes only where there is no object; If-Match only on the ETag read, so a write sent
    again after another took the version (a replay, a late retry) is a Conflict and changes nothing."""
    store = FileStore(tmp_path)
    store.put("epochs/row", b'{"epoch": "a"}')
    with pytest.raises(r2.Conflict), store.request("PUT", "epochs/row", headers={"If-None-Match": "*"},
                                                   body=b'{"epoch": "b"}'):
        pass
    with store.request("GET", "epochs/row") as reply:
        tag = reply.headers["ETag"]
    with store.request("PUT", "epochs/row", headers={"If-Match": tag}, body=b'{"epoch": "red"}'):
        pass
    with pytest.raises(r2.Conflict), store.request("PUT", "epochs/row", headers={"If-Match": tag},
                                                   body=b'{"epoch": "late-green"}'):
        pass
    assert json.loads(store.get("epochs/row")) == {"epoch": "red"}


def raced(root: str, writer: int, rounds: int, out: str) -> None:
    """One writer of `rounds` compare-and-swaps on one key: each reads the epoch, then writes its own over it
    on its ETag; its wins appended to `out`."""
    store = FileStore(Path(root))
    won = []
    for round_ in range(rounds):
        with store.request("GET", "epochs/row") as reply:
            tag = reply.headers.get("ETag")
        name = f"{writer}-{round_}"
        condition = {"If-Match": tag} if tag else {"If-None-Match": "*"}
        try:
            with store.request("PUT", "epochs/row", headers=condition,
                               body=json.dumps({"epoch": name}).encode()):
                won.append((int(tag.strip('"')) + 1 if tag else 1, name))
        except r2.Conflict:
            with store.request("HEAD", "epochs/row") as current:
                assert int(current.headers["ETag"].strip('"')) > (int(tag.strip('"')) if tag else 0)
    with open(out, "w") as written:
        json.dump(won, written)


def test_racing_writers_in_separate_processes_lose_no_swap_and_take_no_version_twice(tmp_path):
    """Writers in separate processes swapping one key on their ETags: each version is won by exactly one, the
    versions won run 1..N without a gap, and the key holds the last winner's epoch: no write landed over one
    it had not read."""
    context = multiprocessing.get_context("spawn")
    writers = [context.Process(target=raced, args=(str(tmp_path / "store"), writer, 200,
                                                   str(tmp_path / f"won-{writer}.json")))
               for writer in range(6)]
    for process in writers:
        process.start()
    for process in writers:
        process.join(120)
        assert process.exitcode == 0
    won = sorted(tuple(each) for writer in range(6)
                 for each in json.loads((tmp_path / f"won-{writer}.json").read_text()))
    versions = [version for version, _ in won]
    assert versions == list(range(1, len(versions) + 1)) and len(versions) >= 200
    assert json.loads(FileStore(tmp_path / "store").get("epochs/row"))["epoch"] == won[-1][1]
    directory = tmp_path / "store" / "epochs" / "row.v"
    kept = os.listdir(directory)
    for version, winner in won:
        written = (directory / f"{version:0{r2.WIDTH}d}").read_bytes()
        assert json.loads(zlib.decompress(written.removeprefix(r2.PACKED)))["epoch"] == winner
    assert not [name for name in kept if name.startswith(".")]
