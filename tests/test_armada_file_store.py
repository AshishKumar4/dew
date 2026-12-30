"""The CI store on a shared filesystem (tools/armada/r2.py): the Worker's contract over files, and
the compare-and-swap records.py's epochs rest on, under writers racing in separate processes."""

import errno
import hashlib
import json
import multiprocessing
import os
import zlib
from pathlib import Path

import pytest

from tools.armada import r2
from tools.armada.r2 import FileStore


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
    assert store.get("records/a") is None and list(store.keys("records/")) == ["b/c"]
    # A read of a key with none makes nothing.
    held = sorted((tmp_path / "ci").rglob("*"))
    assert store.get("records/none/here") is None and sorted((tmp_path / "ci").rglob("*")) == held
    with pytest.raises(ValueError):
        store.put("records/../x", b"escape")
    assert store.get("x") is None


def test_a_baseline_listing_never_returns_the_readable_part_of_an_unreadable_prefix(tmp_path, monkeypatch):
    store = FileStore(tmp_path)
    store.put("baseline/visible", b"ok")
    store.put("baseline/nested/cell", b"required")
    assert list(store.keys("absent/")) == []
    scan = os.scandir

    def failed(path):
        if Path(path) == tmp_path / "baseline/nested":
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return scan(path)

    monkeypatch.setattr(os, "scandir", failed)
    with pytest.raises(r2.Unavailable):
        list(store.keys("baseline/"))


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


@pytest.mark.parametrize("earlier", [b'{"key": "a"}', r2.PACKED + zlib.compress(b'{"key": "a"}', 1)],
                         ids=["kept as it was", "compressed"])
def test_a_version_is_its_writers_alone_whichever_client_wrote_it(tmp_path, earlier):
    """Clients from before a version's digest write beside this one while trains hold both. Of two that would
    make a version, the first to link it has made it whole, and the other leaves nothing it is read by."""
    store = FileStore(tmp_path)
    store.put("records/a", b"first")
    directory = store.versions("records/a")
    (directory / f"{2:0{r2.WIDTH}d}").write_bytes(earlier)
    held = sorted(path.name for path in directory.iterdir())
    assert not store.linked("records/a", 2, b"another")
    assert store.read("records/a") == (2, b'{"key": "a"}')
    assert store.linked("records/a", 3, b"third") and not store.linked("records/a", 3, b"another")
    assert store.read("records/a") == (3, b"third")
    assert {path.name for path in directory.iterdir()} - {*held} == {
        f"{3:0{r2.WIDTH}d}", f"{2:0{r2.WIDTH}d}.superseded"}
    # And an earlier client reads this one's: zlib's stream, whatever follows it.
    written = (directory / f"{3:0{r2.WIDTH}d}").read_bytes()
    assert zlib.decompress(written.removeprefix(r2.PACKED)) == b"third"


@pytest.mark.parametrize(("kept", "body"), [
    (bytes(range(256)) * 16, bytes(range(256)) * 16),
    (r2.PACKED + zlib.compress(b'{"key": "a"}' * 400, 1), b'{"key": "a"}' * 400)], ids=["program", "record"])
def test_a_version_its_writer_named_the_digest_of_beside_it_is_read_whole_or_not_at_all(tmp_path, kept, body):
    """Main's clients of 2026-12-30 kept a file's digest in the name of another beside it, and their versions
    outlast them: one that begins as written, the rest of its bytes to come, is unread. The digest of such a
    client that lost a version to this one says nothing of what this one linked."""
    store = FileStore(tmp_path)
    store.put("records/a", b"first")
    digest = hashlib.sha256(kept).hexdigest()
    second, third = (store.versions("records/a") / f"{version:0{r2.WIDTH}d}" for version in (2, 3))
    second.with_name(f"{second.name}{r2.DIGEST}{digest}").touch()
    for come in (0, len(r2.PACKED), len(kept) // 2, len(kept) - 1):
        second.write_bytes(kept[:come] + bytes(len(kept) - come))
        with pytest.raises(r2.Unavailable):
            store.get("records/a")
    second.write_bytes(kept)
    assert store.read("records/a") == (2, body)
    third.with_name(f"{third.name}{r2.DIGEST}{digest}").touch()
    store.put("records/a", b"third")
    assert store.read("records/a") == (3, b"third")


def test_directory_prefixes_do_not_walk_class_contents(tmp_path, monkeypatch):
    store = FileStore(tmp_path)
    long_name = "x" * 210
    for name in ("first", "quoted.v", long_name):
        store.put(f"records/{name}/tests/unit/group", b"present")
    store.put("records/direct", b"not a directory")
    actual = os.scandir
    def guarded(path):
        if Path(path).name in {"first", "quoted%v"}:
            pytest.fail("class discovery enumerated its contents")
        return actual(path)
    monkeypatch.setattr(os, "scandir", guarded)
    assert list(store.prefixes("records/")) == sorted(["first/", "quoted.v/", long_name + "/"])
    assert list(store.prefixes("absent/")) == []
    def unavailable(path):
        raise OSError(errno.EIO, "storage unavailable")
    monkeypatch.setattr(os, "scandir", unavailable)
    with pytest.raises(r2.Unavailable):
        list(store.prefixes("records/"))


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


def test_long_keys_and_literal_path_components_round_trip_without_aliasing(tmp_path):
    store = FileStore(tmp_path)
    keys = ["a/b", "a/./b", "a.v/b", "a/" + "x" * 300]
    for key in keys:
        store.put(key, key.encode())
    assert sorted(store.keys("")) == sorted(keys)
    assert sorted(store.keys("a/")) == sorted(k[2:] for k in keys if k.startswith("a/"))
    for key in keys:
        assert store.get(key) == key.encode()


def test_a_json_body_is_kept_compressed_and_reads_whole_held_to_the_readers_limit(tmp_path):
    """A JSON body past a block is kept compressed (`r2.PACKED`), any other at its size; it reads as it was
    written, its length and its ETag the whole's, and past the reader's limit it is refused, small as its file
    is."""
    store = FileStore(tmp_path)
    whole = json.dumps({"parts": dict.fromkeys(map(str, range(5000)), "same")}).encode()
    store.put("records/a", whole)
    assert store.read("records/a") == (1, whole)
    kept = {}
    for name, body in (("json", whole), ("small", b'{"key": "a"}'), ("program", bytes(range(256)) * 640)):
        store.put(f"records/{name}", body)
        kept[name] = (tmp_path / f"records/{name}.v/{1:0{r2.WIDTH}d}").stat().st_size
        assert store.get(f"records/{name}", limit=len(body)) == body
    assert kept["json"] < len(whole) / 4 and kept["program"] < 256 * 640 * 1.001
    with store.request("GET", "records/a") as reply:
        assert reply.headers["Content-Length"] == str(len(whole)) and reply.body.whole() == whole
    with pytest.raises(ValueError):
        store.get("records/a", limit=len(whole) - 1)


def test_a_write_says_the_version_it_made_even_past_a_tombstone_it_did_not_read(tmp_path):
    """A conditional or plain write returns the version it made, the one its readback reads: an If-None-Match
    write past a put and a delete made after its caller read the key makes the version after their tombstone,
    which its caller's own read could not have named."""
    store = FileStore(tmp_path)
    assert store.written("row/key", b"first", {"If-None-Match": "*"}) == 1
    assert store.written("row/key", b"second", {"If-Match": '"1"'}) == 2
    store.put("row/key", b"third")
    store.delete("row/key")
    assert store.written("row/key", b"fourth", {"If-None-Match": "*"}) == 5
    assert store.written("row/key", b"fifth", {}) == 6
    assert store.read("row/key") == (6, b"fifth")


def test_an_old_etag_never_matches_after_delete_and_recreate(tmp_path):
    store = FileStore(tmp_path)
    store.put("row/key", b"first")
    with store.request("GET", "row/key") as read:
        etag = read.headers["ETag"]
    store.delete("row/key")
    with store.request("PUT", "row/key", body=b"second", headers={"If-None-Match": "*"}):
        pass
    condition = {"If-Match": etag}
    with pytest.raises(r2.Conflict), store.request("PUT", "row/key", body=b"replay", headers=condition):
        pass
    assert store.get("row/key") == b"second"


def test_script_mode_uses_its_own_store_and_conditional_error_type(tmp_path):
    import subprocess
    import sys

    module = Path(r2.__file__).parent
    script = """import sys
sys.path.insert(0, sys.argv[1])
import r2
s = r2.opened(sys.argv[2], '', '', 2)
s.put('row/k', b'green')
try:
    with s.request('PUT', 'row/k', body=b'bad', headers={'If-None-Match': '*'}): pass
except r2.Conflict: pass
else: raise AssertionError('conflicting write accepted')
assert s.get('row/k') == b'green'
"""
    subprocess.run([sys.executable, '-I', '-c', script, str(module), tmp_path.as_uri()], check=True)
