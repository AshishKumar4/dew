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


def test_upload_takes_a_release_file_beside_a_recording_each_by_its_own_path(store, tmp_path, monkeypatch):
    """An upload due with a recording and release files commits each under its own store path, catalogs
    a release file by its path with its kind and license (two files of the same bytes and two names
    each, and one the store listed before by its sha256 moved to its path) and the recording by its
    sha256 with its four keys alone, and the card's recording row stays as it was; each reads back by
    its own path before its pin takes the revision. A release pin naming a file other than its
    fixture's is refused by check, and a release file tracked by git beside its pin too."""
    import huggingface_hub

    root = _checkout(tmp_path)
    recording = _saved(store, root)
    name, code = "tests/fixtures/hf/site/release/modeling_site.py", b"class Site:\n    pass\n"
    released = store.pin_release(name, code, reference="org/site@abc/modeling_site.py", license=HUB_ONLY,
                                 root=root)
    # The same bytes as another file of another name: two files, each listed.
    twin = "tests/fixtures/hf/site/release/site_twin.py"
    store.pin_release(twin, code, reference="org/site@abc/site_twin.py", license=HUB_ONLY, root=root)
    # A release file the store listed before by its sha256, which the catalog moves to its path.
    listed = {"fixture": "tests/fixtures/hf/old/release/old.py", "bytes": 3, "license": "MIT",
              "reference": "org/old@abc/old.py", "kind": "release", "path": f"releases/{'1' * 64}/old.py"}
    commits = []

    def download(repo, path, **where):
        if path == store.CATALOG:
            catalog = tmp_path / "catalog.json"
            catalog.write_text(json.dumps({"1" * 64: listed}))
            return str(catalog)
        served = tmp_path / "served" / path
        served.parent.mkdir(parents=True, exist_ok=True)
        served.write_bytes(commits[-1][path].path_or_fileobj)
        return str(served)

    monkeypatch.setattr(huggingface_hub, "HfApi", _hub(commits, [False]))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    store.upload(root)
    pins = store.pins(root)
    release, held = pins[name], pins[LARGE]
    assert release["path"] == f"releases/{release['sha256']}/modeling_site.py"
    assert commits[-1][release["path"]].path_or_fileobj == released.read_bytes() == code
    assert commits[-1][held["path"]].path_or_fileobj == recording.read_bytes()
    catalog = json.loads(commits[-1][store.CATALOG].path_or_fileobj)
    assert catalog[release["path"]] == {
        "fixture": name, "bytes": len(code), "reference": release["reference"], "license": HUB_ONLY,
        "kind": "release", "path": release["path"]}
    assert catalog[pins[twin]["path"]]["fixture"] == twin and pins[twin]["sha256"] == release["sha256"]
    assert set(catalog[held["sha256"]]) == {"fixture", "bytes", "reference", "license"}
    assert catalog[listed["path"]] == listed and len(catalog) == 4
    card = commits[-1]["README.md"].path_or_fileobj.decode()
    assert f"| `{LARGE}` | `recordings/{held['sha256']}.npz` |" in card
    for pinned in (name, twin):
        assert f"| `{pinned}` | `{pins[pinned]['path']}` |" in card
    assert (release["revision"], held["revision"]) == ("b" * 40, "b" * 40) and store.check(root) == []
    # A pin naming another file than its fixture's is refused, as is the fixture tracked beside its pin.
    store._pinned(name, {**release, "path": f"releases/{release['sha256']}/other.py"}, root)
    assert store.check(root)
    store._pinned(name, release, root)
    (root / name).write_bytes(code)
    subprocess.run(["git", "add", name], cwd=root, check=True)
    assert store.check(root)


RELEASE_ASSETS = 1000
"""The most assets GitHub keeps in one release, past which the store's upload workflow (dew-fixtures'
upload.yml), which `_github` stands in for, opens the next."""


def _github(store, monkeypatch, releases: list[dict], private: bool = False, exists: bool = True,
            uploads: dict[str, bytes] | None = None) -> list:
    """GitHub's store stood in for `gh`, its releases `releases` (each its tag and assets), the repository
    private or missing as told: every `gh` call it is asked is appended to the list returned. A dispatch
    of the store's workflow does what upload.yml does: the bytes `uploads` holds for its URL, if their
    sha256 is the one asked, become its asset in the open release (a full one opening the next) with
    GitHub's digest."""
    import hashlib

    asked: list[tuple[str, ...]] = []

    def gh(*arguments: str) -> str:
        asked.append(arguments)
        if arguments[0] == "api" and not exists:
            raise subprocess.CalledProcessError(1, ["gh", *arguments], stderr="Not Found")
        if arguments == ("api", f"repos/{store.GITHUB}"):
            return json.dumps({"private": private})
        if arguments[:3] == ("api", "--paginate", "--slurp"):
            return json.dumps([releases])
        if arguments[:3] == ("workflow", "run", "upload.yml"):
            given = dict(argument.split("=", 1) for argument in arguments[6::2])
            data = (uploads or {}).get(given["url"])
            if data is None or hashlib.sha256(data).hexdigest() != given["sha256"]:
                return ""
            open_ = next((release for release in releases
                          if len(release["assets"]) < RELEASE_ASSETS), None)
            if open_ is None:
                highest = max((int(release["tag_name"].removeprefix("store-")) for release in releases),
                              default=0)
                open_ = {"tag_name": f"store-{highest + 1}", "assets": []}
                releases.append(open_)
            open_["assets"].append({"name": given["asset"], "digest": f"sha256:{given['sha256']}"})
            return ""
        raise AssertionError(arguments)

    monkeypatch.setattr(store, "github", gh)
    return asked
