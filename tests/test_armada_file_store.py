"""The CI store on a shared filesystem (tools/armada/file_store.py): the R2 Worker's contract over files, and
the compare-and-swap records.py's epochs rest on, under writers racing in separate processes."""

import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from tools.armada import file_store, r2, records
from tools.armada.file_store import FileStore


def test_a_file_url_opens_the_filesystem_store_and_it_answers_as_the_worker_does(tmp_path):
    """`r2.opened` gives the filesystem's store for a file:// URL; it reads, writes, lists and deletes as the
    Worker does: a miss None, a listing the keys under a prefix without it, an ETag on every read."""
    store = r2.opened(f"file://{tmp_path}/ci", "token", "test", 10)
    assert isinstance(store, FileStore) and store.get("records/a") is None
    store.put("records/a", b"one")
    store.put("records/b/c", b"two")
    store.put("other/d", b"three")
    assert store.get("records/a") == b"one" and sorted(store.keys("records/")) == ["a", "b/c"]
    with store.request("GET", "records/a") as reply:
        assert reply.status == 200 and reply.headers["ETag"] == '"1"' and reply.body.whole() == b"one"
    store.put("records/a", b"again")
    assert store.get("records/a") == b"again"
    store.delete("records/a")
    # A read of a key with none leaves an empty directory (`newest`), which is no key.
    assert store.get("records/a") is None and list(store.keys("records/")) == ["b/c"]
    with pytest.raises(ValueError, match="no key"):
        store.get("records/../x")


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
            pass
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
    assert len([name for name in kept if name.isdigit() and (directory / name).stat().st_size]) <= 2
    assert not [name for name in kept if name.startswith(".")]


def test_a_trim_past_its_ceiling_removes_the_least_used_payloads_to_its_mark_and_nothing_held_nor_an_epoch(
        tmp_path):
    """Past `above` bytes in use, a trim removes whole keys of the records' payloads alone, least recently
    used first, until the bytes they held bring the store to `to`; a key used within `held` seconds stays,
    and so do an epoch and any key of no payload family, however old. A read stamps a key it finds unused for
    an hour, so a key read lately is not the oldest."""
    store = FileStore(tmp_path)
    now = time.time()
    payload = records.PAYLOADS[0]
    ages = {f"{payload}a/old": 10, f"{payload}a/older": 20, f"{payload}a/read": 30, f"{payload}a/new": 0.5,
            records.epoch_key("3.12", "3.12:tests/test_a.py", "c", "f" * 16): 40, "timings/old": 50}
    for key, hours in ages.items():
        store.put(key, b"x" * 8192)
        version = store.versions(key) / f"{1:012d}"
        os.utime(version, (now - hours * 3600, now - hours * 3600))
    assert store.get(f"{payload}a/read") == b"x" * 8192  # read now: stamped, its last use now
    size = sum(entry.stat().st_blocks * 512 for entry in os.scandir(store.versions(f"{payload}a/old")))
    # At its ceiling, not past it: nothing trimmed.
    held = file_store.trimmed(tmp_path, records.PAYLOADS, above=10 * size, to=8 * size, used=10 * size)
    assert held == {"used": 10 * size, "removed": 0, "freed": 0, "left": 10 * size}
    trim = file_store.trimmed(tmp_path, records.PAYLOADS, above=size, to=8 * size, held=3 * 3600,
                              used=10 * size)
    assert trim["removed"] == 2 and trim["left"] == 10 * size - trim["freed"] <= 8 * size, trim
    assert [store.get(key) is not None for key in ages] == [False, False, True, True, True, True]
    # Nothing past the fence of its families: a trim that cannot reach its mark stops short of it.
    short = file_store.trimmed(tmp_path, records.PAYLOADS, above=size, to=0, held=3 * 3600, used=10 * size)
    assert short["removed"] == 0 and all(store.get(key) is not None for key in list(ages)[2:])
