"""Reads of a file as its producer declared it (`dew.data.declared`): an export's manifest, a source's
`file_info` or a generation's, held to the version a store published the file at, checked against its
digest, or read at the commit its URL pins; never as other bytes."""

import importlib
import shutil
from pathlib import Path

import pytest

from dew.data.sinks import export
from dew.data.sources import Files, Memory


@pytest.mark.parametrize(("scheme", "transport"), [
    ("hf", ""), ("hf", "simplecache::"), ("privatehub", ""), ("privatehub", "simplecache::"), ("", "")],
    ids=["the hub", "the hub through a transport cache", "a named hub profile",
         "a named hub profile through a transport cache", "the hub its options name"])
def test_a_hub_export_read_by_its_branch_reads_every_file_at_the_commit_it_named(monkeypatch, tmp_path,
                                                                              transport, scheme):
    """An export on a Hub repository read by its branch, directly or through a transport cache over the Hub
    (`simplecache::hf://`), is read at the commit the branch named as its manifest was read, each file it
    lists at that commit (a Hub file at a commit is one version by its URL): the branch moved on since, to a
    commit whose files hold other records, the source reads the records its manifest listed, from the files
    it listed (row 13554: through a cache, its files were read at the moved branch), through the Hub
    filesystem its URL names, a named profile's (`privatehub://`, its credential its own) as the Hub's
    own (row 13709: its files were reopened through the plain Hub, which holds no credential of it), and a
    path its storage options name the Hub of (`protocol`) as a path still."""
    from types import SimpleNamespace

    from huggingface_hub import HfApi, HfFileSystem, parse_hf_uri
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    commits = {}
    for index, ids in enumerate(([0, 1], [10, 11, 12])):
        directory = tmp_path / f"commit-{index}"
        export(Memory([{"id": value} for value in ids]), str(directory / "export"), format="parquet")
        commits[f"{index}" * 40] = directory
    branch = {"main": "0" * 40}

    class LocalHub(HfFileSystem):
        """A Hub of one dataset repository, each commit's files a local directory, `main` naming one."""

        def resolve_path(self, path, revision=None):
            uri = parse_hf_uri(f"hf://{path}")
            return HfFileSystemResolvedRepositoryPath(f"{uri.type}", uri.id, uri.revision or "main",
                                                      uri.path_in_repo)

        def _local(self, path) -> Path:
            resolved = self.resolve_path(path)
            return commits[branch.get(resolved.revision, resolved.revision)] / resolved.path_in_repo

        def exists(self, path, **options):
            return self._local(path).exists()

        def info(self, path, **options):
            return {"name": path, "type": "file", "size": self._local(path).stat().st_size}

        def cat_file(self, path, start=None, end=None, **options):
            return self._local(path).read_bytes()[start:end]

        def _open(self, path, mode="rb", **options):
            return open(self._local(path), mode)

        def get_file(self, rpath, lpath, **options):
            # A transport cache fetches a file whole (`simplecache`), which the Hub's own fetches over HTTP.
            shutil.copyfile(self._local(rpath), lpath)

    class Unreadable(LocalHub):
        """The Hub filesystem a named profile's files would be read through without the profile's
        credential."""

        def _local(self, path) -> Path:
            raise PermissionError(f"no credential reads {path}")

    class Profiled(LocalHub):
        """A named Hub profile, as `dew.data.storage` registers one over the Hub's filesystem."""

        protocol = ("privatehub", "hf")

    monkeypatch.setattr(HfApi, "repo_info", lambda self, repo_id, repo_type=None, revision=None, **options:
                        SimpleNamespace(sha=branch.get(revision or "main", revision)))
    # The real Hub's filesystem again once the test ends.
    registry = importlib.import_module("fsspec.registry")._registry
    monkeypatch.setitem(registry, "hf", Unreadable if scheme == "privatehub" else LocalHub)
    if scheme:
        monkeypatch.setitem(registry, scheme, LocalHub if scheme == "hf" else Profiled)
    options = {"simplecache": {"cache_storage": str(tmp_path / "cache")}} if transport else (
        None if scheme else {"protocol": "hf"})
    url = f"{transport}{scheme}{'://' * bool(scheme)}datasets/owner/data@main/export"
    source = Files(url, format="parquet", storage_options=options)
    # Its manifest read, none of its files yet, as a run's identity is taken before its reads.
    assert source.committed is not None
    branch["main"] = "1" * 40
    manifest = source.manifest()
    assert [row["id"] for part in manifest.shards for row in manifest.reader(part)] == [0, 1]


