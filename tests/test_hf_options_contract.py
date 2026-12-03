"""Hub sources pin revisions and open prepared Arrow only when requested."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from hub_support import native_builder

from dew.data.sources.hub import Hub


@pytest.mark.parametrize("read", ["indexed", "memory"])
def test_a_prepared_arrow_read_resumes_when_only_the_parquet_conversion_moves(tmp_path, monkeypatch, read):
    import datasets
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import GitRefInfo, GitRefs

    from dew.data import Loading
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition
    from dew.data.pipeline import Pipeline

    builder = native_builder({"train": datasets.Dataset.from_dict({"id": list(range(8))})}, tmp_path,
                             tmp_path / "arrow")
    builder.download_and_prepare()
    converted = ["first"]

    def refs(self, repo_id, **kwargs):
        ref = GitRefInfo(name="parquet", ref="refs/convert/parquet", target_commit=converted[-1])
        return GitRefs(branches=[], converts=[ref], tags=[])

    def listing(self, repo_id, *, revision, repo_type):
        return ["train.tar"] if revision == "original" else ["default/train/0000.parquet"]

    monkeypatch.setattr(HfApi, "dataset_info",
                        lambda self, repo_id, **kwargs: SimpleNamespace(sha="original"))
    monkeypatch.setattr(HfApi, "list_repo_files", listing)
    monkeypatch.setattr(HfApi, "list_repo_refs", refs)
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args, **kwargs: builder)

    def reader():
        pipeline = Pipeline(Hub("acme/records")).shuffle(0).repeat().batch(2)
        return compile(pipeline, read=read, loading=Loading(workers=0)).train(DataPartition())

    first = reader()
    try:
        next(first)
        state = first.get_state()
        expected = next(first)["id"].tolist()
    finally:
        first.close()
    converted.append("second")
    resumed = reader()
    try:
        resumed.set_state(state)
        assert resumed.manifest_changes == ()
        assert next(resumed)["id"].tolist() == expected
    finally:
        resumed.close()


def test_an_unprepared_arrow_store_is_refused_without_preparation(tmp_path, monkeypatch):
    import datasets
    from huggingface_hub import HfApi

    builder = native_builder({"train": datasets.Dataset.from_dict({"id": [0, 1, 2]})},
                             tmp_path / "files", tmp_path / "arrow")
    monkeypatch.setattr(HfApi, "dataset_info", lambda self, repo_id, **kwargs: SimpleNamespace(sha="frozen"))
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda *args, **kwargs: builder)
    source = Hub("acme/records")
    with pytest.raises(FileNotFoundError):
        source.records("indexed")
    assert not Path(builder.cache_dir, "dataset_info.json").exists()
    source.provision()
    rows = source.records("indexed")
    assert [int(rows[index]["id"]) for index in range(len(rows))] == [0, 1, 2]
