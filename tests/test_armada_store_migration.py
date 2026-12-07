import io
import sqlite3
import threading
import urllib.error

import pytest

from tools.armada import migrate_results as migration
from tools.armada.r2 import FileStore


def test_mirror_survives_interrupted_page_and_refuses_unrelated_writes(tmp_path, monkeypatch):
    objects = {"a": ("first", b"alpha"), "b": ("first", b"bravo")}
    store = FileStore(tmp_path / "destination")
    seen = []

    def pages(source, token, prefix, cursor):
        for i, (key, (tag, body)) in enumerate(objects.items()):
            if i >= int(cursor or 0):
                next_cursor = str(i + 1) if i + 1 < len(objects) else None
                yield [{"key": key, "size": len(body), "etag": tag}], next_cursor

    broken = {"b"}

    def get(url, token, etag):
        key = url.split("/")[-1]
        seen.append(key)
        if key in broken:
            raise OSError("interrupted transfer")
        tag, body = objects[key]
        assert etag == tag
        return io.BytesIO(body)

    monkeypatch.setattr(migration, "pages", pages)
    monkeypatch.setattr(migration, "request", get)
    with sqlite3.connect(tmp_path / "receipt") as db:
        with pytest.raises(OSError):
            migration.migrate(db, "http://source", "read", store)
        broken.clear()
        assert migration.migrate(db, "http://source", "read", store) == (2, 10, 0)
        assert seen.count("a") == 1 and store.get("b") == b"bravo"
        assert migration.migrate(db, "http://source", "read", store) == (2, 10, 0)
        assert seen.count("a") == 1
        objects["b"] = ("second", b"changed")
        store.put("b", b"independent")
        with pytest.raises(OSError):
            migration.migrate(db, "http://source", "read", store)
        assert store.get("b") == b"independent"


def test_time_sliced_task_resumes_its_existing_page_cursor(tmp_path, monkeypatch):
    keys = ["a", "b"]
    seen = []
    store = FileStore(tmp_path / "store")

    def pages(source, token, prefix, cursor):
        for i, key in enumerate(keys):
            if i >= int(cursor or 0):
                yield [{"key": key, "size": 1, "etag": key}], str(i + 1) if i == 0 else None

    def get(url, token, etag):
        seen.append(etag)
        return io.BytesIO(etag.encode())

    monkeypatch.setattr(migration, "request", get)
    monkeypatch.setattr(migration, "pages", pages)
    with sqlite3.connect(tmp_path / "receipt") as db:
        assert migration.migrate(db, "http://s", "read", store, until=0) == (1, 1, 0)
        assert migration.migrate(db, "http://s", "read", store, until=0) == (2, 2, 0)
        assert db.execute("SELECT pass,cursor FROM progress").fetchone() == (1, None)
        assert seen == keys


def test_moving_source_is_not_a_verified_migration(tmp_path, monkeypatch):
    store = FileStore(tmp_path / "destination")
    page = [{"key": "k", "size": 3, "etag": "old"}]
    monkeypatch.setattr(migration, "pages", lambda *args: iter([(page, None)]))

    def changed(*args):
        raise urllib.error.HTTPError("http://source/k", 412, "changed", {}, None)

    monkeypatch.setattr(migration, "request", changed)
    with sqlite3.connect(tmp_path / "receipt") as db:
        assert migration.migrate(db, "http://source", "read", store) == (0, 0, 1)
        assert store.get("k") is None


def test_destination_identity_guards_resumed_copy(tmp_path, monkeypatch):
    objects = {"a": ("first", b"alpha")}
    store1 = FileStore(tmp_path / "first_store")
    store2 = FileStore(tmp_path / "second_store")
    # Independent store2 holds different same-length bytes at generation 1 ("1").
    store2.put("a", b"other")
    fetches = []

    def pages(source, token, prefix, cursor):
        yield [{"key": "a", "size": 5, "etag": "first"}], None

    def get(url, token, etag):
        fetches.append(url)
        return io.BytesIO(objects["a"][1])

    monkeypatch.setattr(migration, "pages", pages)
    monkeypatch.setattr(migration, "request", get)
    with sqlite3.connect(tmp_path / "receipt") as db:
        assert migration.migrate(db, "http://source", "read", store1) == (1, 5, 0)
        assert store1.listed("") == ["a"]
        assert store1.identity() != store2.identity()
        # Reusing store1's receipt against store2 must refuse rather than trusting generation-1 ETag+size.
        with pytest.raises(ValueError):
            migration.migrate(db, "http://source", "read", store2)
        assert store2.get("a") == b"other"
        # Same destination still reuses its verified receipt without re-downloading.
        assert migration.migrate(db, "http://source", "read", store1) == (1, 5, 0)
        assert len(fetches) == 1

    # A legacy unbound receipt lacking destination identity must also be refused when non-empty.
    with sqlite3.connect(tmp_path / "legacy_db") as legacy:
        legacy.executescript(
            "CREATE TABLE receipt(key TEXT PRIMARY KEY,source TEXT,generation TEXT,"
            "sha TEXT,bytes INTEGER,pass INTEGER);"
            "CREATE TABLE progress(id INTEGER PRIMARY KEY,source TEXT,prefix TEXT,"
            "pass INTEGER,cursor TEXT,unstable INTEGER);"
        )
        legacy.execute("INSERT INTO progress VALUES(1,'http://source','',1,NULL,0)")
        legacy.execute("INSERT INTO receipt VALUES('a','first','\"1\"','deadbeef',5,1)")
        legacy.commit()
        with pytest.raises(ValueError):
            migration.migrate(legacy, "http://source", "read", store2)


def test_store_identity_marker_never_collides_with_dot_store_id_keys(tmp_path):
    """Reserved identity marker sits outside `_path_of_key`'s image, so keys at or under `.store-id`
    succeed in both operation orders and never leak the physical marker into listings."""
    # Order 1: keys under `.store-id/...` and `.store-id` exist BEFORE identity() is read.
    before = FileStore(tmp_path / "keys_first")
    before.put(".store-id/existing", b"hello")
    before.put(".store-id", b"rootval")
    ident_before = before.identity()
    assert before.identity() == ident_before
    assert before.get(".store-id/existing") == b"hello"
    assert before.get(".store-id") == b"rootval"
    assert before.listed("") == [".store-id", ".store-id/existing"]

    # Order 2: identity() is created BEFORE writing keys under `.store-id/...` and `.store-id`.
    after = FileStore(tmp_path / "identity_first")
    ident_after = after.identity()
    assert ident_after != ident_before
    after.put(".store-id/later", b"world")
    after.put(".store-id", b"afterval")
    assert after.identity() == ident_after
    assert after.get(".store-id/later") == b"world"
    assert after.get(".store-id") == b"afterval"
    assert after.listed("") == [".store-id", ".store-id/later"]


def test_concurrent_initial_opens_against_two_stores_never_steal_ownership(tmp_path, monkeypatch):
    """Two concurrent initial migrate() calls on a fresh receipt targeting distinct stores serialize
    in one IMMEDIATE write transaction: the second cannot observe an unbound progress row while the
    first claims ownership, raises ValueError, and cannot overwrite the binding or certify same-length
    generation-1 bytes on the second store."""
    store1 = FileStore(tmp_path / "concurrent_1")
    store2 = FileStore(tmp_path / "concurrent_2")
    store2.put("a", b"other")
    db_path = tmp_path / "concurrent_receipt.sqlite"

    def pages(source, token, prefix, cursor):
        yield [{"key": "a", "size": 5, "etag": "first"}], None

    def get(url, token, etag):
        return io.BytesIO(b"alpha")

    monkeypatch.setattr(migration, "pages", pages)
    monkeypatch.setattr(migration, "request", get)

    t1_at_select = threading.Event()
    t2_reached_select = threading.Event()
    t1_finished_claim = threading.Event()
    t2_saw_concurrent_select = False

    def trace1(sql: str) -> None:
        nonlocal t2_saw_concurrent_select
        if "SELECT source,prefix,destination" in sql and not t1_at_select.is_set():
            t1_at_select.set()
            if t2_reached_select.wait(timeout=0.5):
                t2_saw_concurrent_select = True
        elif "INSERT" in sql and "progress" in sql:
            t1_finished_claim.set()

    def trace2(sql: str) -> None:
        if "SELECT source,prefix,destination" in sql and not t2_reached_select.is_set():
            t2_reached_select.set()
        elif "INSERT" in sql and "progress" in sql:
            t1_finished_claim.wait(timeout=2.0)

    outcomes: dict[str, object] = {}

    def run_worker(tag: str, target: FileStore, tracer) -> None:
        with sqlite3.connect(db_path, timeout=30) as conn:
            conn.set_trace_callback(tracer)
            try:
                outcomes[tag] = migration.migrate(conn, "http://source", "read", target)
            except (ValueError, OSError, sqlite3.Error) as err:
                outcomes[tag] = err

    t1 = threading.Thread(target=run_worker, args=("s1", store1, trace1))
    t2 = threading.Thread(target=run_worker, args=("s2", store2, trace2))
    t1.start()
    assert t1_at_select.wait(timeout=5.0)
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)
    assert not t1.is_alive() and not t2.is_alive()
    assert not t2_saw_concurrent_select
    assert outcomes["s1"] == (1, 5, 0), outcomes
    assert isinstance(outcomes["s2"], ValueError), outcomes
    with sqlite3.connect(db_path, timeout=30) as check_db:
        owner = check_db.execute("SELECT destination FROM progress WHERE id=1").fetchone()[0]
    assert owner == store1.identity()
    assert store2.get("a") == b"other"

