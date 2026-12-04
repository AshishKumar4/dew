import io
import sqlite3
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
