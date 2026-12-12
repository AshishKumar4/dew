"""Resume a real pool on another process count: global, per-share and published packed inputs."""

import shutil

import pytest
from matrix_support import published_matrix
from process_support import run_pool
from test_multiprocess import assert_same_parameters, dumped_params

from dew.data.dataset import DataPartition
from dew.data.plan import PlanChanged
from dew.training import Checkpoints

pytestmark = [pytest.mark.mesh, pytest.mark.distributed]


@pytest.mark.parametrize("cell,saved_by,processes", [
    pytest.param(cell, saved, other, id=f"{cell}-saved-by-{saved}-then-{other}-other")
    for cell, saved, other in (("indexed,nocache,all,rows", 2, 4), ("memory,cache,rejecting,rows", 1, 4),
                               ("indexed,published,rejecting,packed", 4, 1))
])
def test_a_saved_position_resumes_where_an_uninterrupted_pool_lands(tmp_path, cell, saved_by, processes):
    steps = 3
    _, cache, rejecting, packed = cell.split(",")
    flags = {}
    if cache == "published":
        prepared = tmp_path / "prepared"
        published_matrix(rejecting == "rejecting", packed == "packed", prepared)
        flags["prepared"] = str(prepared)

    def train(name, count, stop):
        root = tmp_path / name
        return run_pool("matrix", root / "out", count, run_dir=root / "run", cell=cell, name="matrix",
                        steps=stop, save_every=steps, **flags)

    first = train("saving", saved_by, steps)
    elastic = first[0]["lowering"] == "global"
    assert elastic or cache != "published"
    # Move only the checkpoint, not the filling host's cache.
    (tmp_path / "resumed").mkdir()
    directory = tmp_path / "resumed/run"
    shutil.move(tmp_path / "saving/run", directory)
    if not elastic:
        with Checkpoints(str(directory / "matrix")) as checkpoints:
            checkpoints.restore(share=DataPartition(0, saved_by))
            with pytest.raises(PlanChanged):
                checkpoints.restore(share=DataPartition(0, processes))
    resumed = train("resumed", processes, 2 * steps)
    # The independent run on the target topology reuses only its worker processes, not its run or cache.
    whole = train("whole", processes, 2 * steps)
    if not elastic:
        assert resumed[0]["restarted"] == ["topology"]
    for index, (actual, expected) in enumerate(zip(resumed, whole, strict=True)):
        assert actual["restored_step"] == steps and actual["step"] == 2 * steps
        if not elastic:
            assert actual["batches"] == expected["batches"][:len(actual["batches"])]
            continue
        assert actual["batches"][:steps] == expected["batches"][steps:2 * steps]
        assert actual["dataset_state"] == expected["dataset_state"]
        name = f"process{index}.json"
        assert_same_parameters(dumped_params(tmp_path / "resumed/out" / name),
                               dumped_params(tmp_path / "whole/out" / name))
