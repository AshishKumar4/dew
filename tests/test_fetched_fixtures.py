"""The fetched store of recordings over 1 MiB (tools/fetched_fixtures.py): a recording is committed or
pinned by its size, read back only as its pin's bytes, fetched and uploaded only as checked, and
check.sh refuses an oversized recording in git and an incomplete pin. A file whose license lets it be
re-hosted is kept in GitHub's store, every other in the Hub's; the Hub's tests pin under a license GitHub's
store does not take (HUB_ONLY)."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tool_support import load

LARGE, SMALL = "tests/fixtures/site/large.npz", "tests/fixtures/site/small.npz"
HUB_ONLY = "lfm1.0"
"""A license GitHub's store does not re-host, so a file under it is kept in the Hub's store."""


@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setenv("DEW_SCRATCH", str(tmp_path / "scratch"))
    fetched = load("fetched_fixtures")
    monkeypatch.setattr(fetched, "IN_GIT", 4096)
    return fetched


def _recorded(size: int) -> dict[str, np.ndarray]:
    """A recording's arrays, as record_case writes them, about `size` bytes compressed."""
    rng = np.random.default_rng(0)
    return {"site.reference.y": rng.normal(size=size // 8), "site.truth.y": rng.normal(size=size // 8),
            "site.seeds": np.int32(8), "site.redraw": np.int32(4)}


def _flipped(data: bytes) -> bytes:
    """`data` with one bit of its last byte flipped."""
    return data[:-1] + bytes([data[-1] ^ 1])


def _hub(commits: list, private: list[bool]):
    """A stand-in for huggingface_hub's `HfApi` over the store's public dataset, private while
    `private[0]`: each commit's operations appended to `commits` by their paths, every commit "b" * 40."""
    class Hub:
        def create_repo(self, repo, **options):
            assert options == {"repo_type": "dataset", "private": False, "exist_ok": True}

        def repo_info(self, repo, **options):
            return type("Info", (), {"private": private[0]})()

        def create_commit(self, repo, operations, **options):
            commits.append({operation.path_in_repo: operation for operation in operations})
            return type("Commit", (), {"oid": "b" * 40})()

    return Hub


def _checkout(root: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "tests/fixtures").mkdir(parents=True)
    return root


def _saved(store, root: Path, name: str = LARGE, size: int = 1 << 16, license: str = HUB_ONLY) -> Path:
    return store.save(name, _recorded(size), reference="a reference", license=license, root=root)


def _uploaded(store, root: Path) -> None:
    """Every pin given a revision, as `upload` leaves it."""
    for name, pin in store.pins(root).items():
        store._pinned(name, {**pin, "revision": "a" * 40}, root)


def test_a_small_recording_is_committed_and_a_large_one_pinned_and_read_as_its_pin(store, tmp_path):
    root = _checkout(tmp_path)
    small = _saved(store, root, SMALL, 256)
    assert small == root / SMALL
    assert store.local(SMALL, root) == small
    large = _saved(store, root)
    pin = store.pins(root)[LARGE]
    assert large == root / store.LOCAL / f"{pin['sha256']}.npz"
    assert (pin["revision"], pin["bytes"]) == (None, large.stat().st_size)
    assert not (root / LARGE).exists()
    with np.load(store.local(root / LARGE, root)) as read:
        np.testing.assert_array_equal(read["site.truth.y"], _recorded(1 << 16)["site.truth.y"])
    # A file at a pinned fixture's place is not what the test reads: the pin's is, a symlink's too.
    (root / LARGE).write_bytes(small.read_bytes())
    assert store.local(LARGE, root) == large
    (root / LARGE).unlink()
    (tmp_path / "elsewhere.npz").write_bytes(small.read_bytes())
    (root / LARGE).symlink_to(tmp_path / "elsewhere.npz")
    assert store.local(LARGE, root) == large
    (root / LARGE).unlink()
    large.write_bytes(_flipped(large.read_bytes()))
    with pytest.raises(AssertionError):
        store.local(LARGE, root)
    large.unlink()
    with pytest.raises(FileNotFoundError):
        store.local(LARGE, root)
    # Recorded again small, it is committed and its pin dropped.
    _saved(store, root, LARGE, 256)
    assert store.pins(root) == {}
    # A recording outside tests/fixtures/ is read where it is, and none is saved there.
    elsewhere = tmp_path / "elsewhere.npz"
    assert store.local(elsewhere, root) == elsewhere
    with pytest.raises(ValueError):
        _saved(store, root, "tests/../outside.npz")
    # Nor through a symlink at the place that leads out of the fixtures: the file it leads to is kept.
    (root / SMALL).unlink()
    (root / SMALL).symlink_to(elsewhere)
    kept = elsewhere.read_bytes()
    with pytest.raises(ValueError):
        _saved(store, root, SMALL, 256)
    assert elsewhere.read_bytes() == kept


def test_check_refuses_a_large_recording_in_git_and_a_pin_not_uploaded_or_not_whole(store, tmp_path):
    root = _checkout(tmp_path)
    np.savez(root / "tests/fixtures/weights.npz", w=np.zeros(1 << 12))
    np.savez(root / "tests/fixtures/recorded.npz", **_recorded(1 << 16))
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    [refused] = store.check(root)
    assert refused.startswith("tests/fixtures/recorded.npz")
    subprocess.run(["git", "rm", "-q", "--cached", "tests/fixtures/recorded.npz"], cwd=root, check=True)
    _saved(store, root)
    assert len(store.check(root)) == 1
    _uploaded(store, root)
    assert store.check(root) == []
    pin = store.pins(root)[LARGE]
    for broken in ({"license": ""}, {"revision": "main"}, {"path": "recordings/other.npz"}, {"bytes": 100}):
        store._pinned(LARGE, {**pin, **broken}, root)
        assert len(store.check(root)) == 1
    store._pinned(LARGE, pin, root)
    (root / LARGE).write_bytes(b"tracked")
    subprocess.run(["git", "add", LARGE], cwd=root, check=True)
    assert len(store.check(root)) == 1


def _on_the_hub(store, tmp_path, monkeypatch) -> tuple[Path, Path, Path, list]:
    """An uploaded recording's checkout, its stored file, the Hub's copy `hf_hub_download` answers with, and
    each download it was asked for (repo, path, where)."""
    import huggingface_hub

    root = _checkout(tmp_path)
    stored = _saved(store, root)
    _uploaded(store, root)
    hub = tmp_path / "hub.npz"
    hub.write_bytes(stored.read_bytes())
    asked = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, path, **where: asked.append((repo, path, where)) or str(hub))
    return root, stored, hub, asked


def test_fetch_keeps_a_whole_file_and_takes_a_download_only_as_its_pin(store, tmp_path, monkeypatch):
    root, stored, hub, asked = _on_the_hub(store, tmp_path, monkeypatch)
    store.fetch(root)
    assert asked == []
    stored.unlink()
    store.fetch(root)
    assert stored.read_bytes() == hub.read_bytes()
    assert asked[0][2] == {"repo_type": "dataset", "revision": "a" * 40}
    stored.unlink()
    hub.write_bytes(_flipped(hub.read_bytes()))
    with pytest.raises(AssertionError):
        store.fetch(root)
    assert not stored.exists()


def test_upload_pins_a_revision_only_once_each_file_reads_back_anonymously_as_its_pin(store, tmp_path,
                                                                                    monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    root = _checkout(tmp_path)
    stored = _saved(store, root)
    commits, private = [], [False]
    kept = {"0" * 64: {"fixture": "tests/fixtures/old.npz", "bytes": 5000, "reference": "an older one",
                       "license": "MIT"}}

    served = tmp_path / "served.npz"
    catalog = tmp_path / "catalog.json"

    def download(repo, path, **where):
        if path == store.CATALOG:
            if not catalog.exists():
                raise EntryNotFoundError("no catalog")
            return str(catalog)
        assert where["token"] is False and where["revision"] == "b" * 40
        return str(served)

    monkeypatch.setattr(huggingface_hub, "HfApi", _hub(commits, private))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    private[0] = True
    with pytest.raises(SystemExit):
        store.upload(root)
    private[0] = False
    served.write_bytes(b"not the file")
    with pytest.raises(AssertionError):
        store.upload(root)
    assert store.pins(root)[LARGE]["revision"] is None
    served.write_bytes(stored.read_bytes())
    catalog.write_text(json.dumps(kept))
    store.upload(root)
    pin = store.pins(root)[LARGE]
    assert pin["revision"] == "b" * 40
    assert set(commits[-1]) == {pin["path"], store.CATALOG, "README.md"}
    # The catalog keeps every file the store has held, so the card names each one's source.
    assert set(json.loads(commits[-1][store.CATALOG].path_or_fileobj)) == {"0" * 64, pin["sha256"]}
    assert store.check(root) == []


class _Served:
    """A response `urlopen` gives: its bytes, read once."""

    def __init__(self, data: bytes) -> None:
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        return None

    def read(self) -> bytes:
        return self.data


def test_a_download_a_transient_failure_cuts_is_asked_again_and_any_other_failure_stands(store, monkeypatch,
                                                                                          capsys):
    """A download a reset connection, a short read or a 503 cuts is asked again, each retry said on stderr
    with a wait that doubles, and its bytes are the next answer's (base/kernels CI 44663115158, 44670885709);
    a 404 stands at once, and a failure every attempt meets stands at the last."""
    import http.client
    import urllib.error
    import urllib.request

    waits: list[float] = []
    monkeypatch.setattr("time.sleep", waits.append)
    answers: list = [urllib.error.URLError(ConnectionResetError(104, "reset")),
                     http.client.IncompleteRead(b"x"), urllib.error.HTTPError("u", 503, "busy", None, None),
                     _Served(b"file")]
    asked: list[str] = []

    def urlopen(url, timeout):
        asked.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert store.downloaded("https://example/f") == b"file"
    assert len(asked) == 4 and waits == [store.BACKOFF, 2 * store.BACKOFF, 4 * store.BACKOFF]
    assert len(capsys.readouterr().err.strip().splitlines()) == 3
    answers[:] = [urllib.error.HTTPError("u", 404, "gone", None, None)]
    with pytest.raises(urllib.error.HTTPError):
        store.downloaded("https://example/f")
    assert len(waits) == 3
    answers[:] = [urllib.error.URLError(ConnectionResetError(104, "reset"))] * store.ATTEMPTS
    with pytest.raises(urllib.error.URLError):
        store.downloaded("https://example/f")
    assert len(waits) == 3 + store.ATTEMPTS - 1
    # CLI `fetch` maps exhausted transient HTTP 503/429 and transport errors to `TRANSIENT_EXIT` (75),
    # while non-transient HTTP 404 and pin/checksum errors keep raising (exit != 75) (row 19183).
    monkeypatch.setattr(store, "fetch", lambda **_kw: (_ for _ in ()).throw(
        urllib.error.HTTPError("u", 503, "busy", None, None)
    ))
    assert store.main(["fetch", "--absent"]) == store.TRANSIENT_EXIT
    monkeypatch.setattr(store, "fetch", lambda **_kw: (_ for _ in ()).throw(
        urllib.error.HTTPError("u", 429, "rate", None, None)
    ))
    assert store.main(["fetch", "--absent"]) == store.TRANSIENT_EXIT
    monkeypatch.setattr(store, "fetch", lambda **_kw: (_ for _ in ()).throw(
        urllib.error.HTTPError("u", 404, "gone", None, None)
    ))
    with pytest.raises(urllib.error.HTTPError):
        store.main(["fetch", "--absent"])
    monkeypatch.setattr(store, "fetch", lambda **_kw: (_ for _ in ()).throw(
        ValueError("does not match its pin")
    ))
    with pytest.raises(ValueError):
        store.main(["fetch", "--absent"])
    # Hub `LocalEntryNotFoundError` wrapping transient 503 or `httpx.ConnectError` exits 75, while
    # a 404 cause or bare missing local entry stays permanent (row 19219).
    import httpx
    from huggingface_hub.errors import LocalEntryNotFoundError

    def raise_wrapped(cause: BaseException | None):
        def _boom(**_kw):
            if cause is None:
                raise LocalEntryNotFoundError("not cached")
            raise LocalEntryNotFoundError("not cached") from cause
        return _boom

    monkeypatch.setattr(store, "fetch", raise_wrapped(httpx.ConnectError("dial failed")))
    assert store.main(["fetch", "--absent"]) == store.TRANSIENT_EXIT
    monkeypatch.setattr(store, "fetch", raise_wrapped(urllib.error.HTTPError("u", 503, "busy", None, None)))
    assert store.main(["fetch", "--absent"]) == store.TRANSIENT_EXIT
    monkeypatch.setattr(store, "fetch", raise_wrapped(urllib.error.HTTPError("u", 404, "gone", None, None)))
    with pytest.raises(LocalEntryNotFoundError):
        store.main(["fetch", "--absent"])
    monkeypatch.setattr(store, "fetch", raise_wrapped(None))
    with pytest.raises(LocalEntryNotFoundError):
        store.main(["fetch", "--absent"])
