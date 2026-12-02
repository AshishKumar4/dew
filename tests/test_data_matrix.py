"""The data layer's distributed and resume contract, one cell at a time.

Each cell is a read mode (memory, indexed, streamed), with or without a cache
the pool fills, a filter that rejects rows and online packing
(`multiprocess_worker.matrix_data`). A pool of one, two or four processes
trains it for three steps and saves; a pool of the same size resumes that
checkpoint for three more and lands where a pool of its size that nobody
stopped lands: every process reads, after the resume, the batches that
pool's process read after its third step, and ends at the same data
position with the same parameters, bit for bit.
A cell compiled to one global order resumes on any process count, so the
checkpoint also resumes on another count, there on that count's run's
parameters; a per-share cell keeps each share's rows, so it resumes on its
own count and refuses every other.

The rows are a covering set, not the whole product: every pair of settings
(read mode, cache, filter, packing, the count that saves and the other count
the save is resumed on or refused) meets in some row, and the boundary rows
hold the indexed read beside each single step that turns its global order
into a per-share one. One pool per cell and count trains six steps and saves
at the third on its way, nobody stopping it: it is the run a resume on its
count must land on, and its third step's checkpoint is what a row saved by
that count resumes from. Each runs once and is read by every test that needs
it; each row resumes on its own count and on the other as two tests, each
within its budget (rows 2788, 3568).

Run the matrix alone with `pytest tests/test_data_matrix.py`; `-k` picks rows.
"""

import functools
import shutil
from pathlib import Path

import pytest
from matrix_support import published_matrix
from process_support import run_pools
from test_multiprocess import assert_identical_parameters, assert_same_parameters, dumped_params

from dew.data.dataset import DataPartition
from dew.data.plan import PlanChanged
from dew.training import Checkpoints

pytestmark = [pytest.mark.mesh, pytest.mark.distributed]

STEPS = 3
ROWS = [
    # Every pair of settings meets in one of these ten: read mode, cache, filter, packing, the count
    # that saves and the other count the save resumes on or is refused.
    ("memory,cache,all,rows", 2, 1),
    ("memory,cache,rejecting,rows", 1, 4),
    ("memory,nocache,all,packed", 4, 1),
    ("memory,nocache,rejecting,rows", 1, 2),
    ("indexed,cache,all,rows", 1, 4),
    ("indexed,cache,rejecting,packed", 4, 2),
    ("indexed,nocache,rejecting,packed", 2, 1),
    ("streamed,cache,all,packed", 1, 2),
    ("streamed,nocache,all,packed", 2, 4),
    ("streamed,nocache,rejecting,rows", 4, 1),
    # The indexed read's global order, elastic, and each single step that makes it per-share.
    ("indexed,nocache,all,rows", 2, 4),
    ("indexed,nocache,all,rows", 4, 1),
    ("indexed,nocache,rejecting,rows", 2, 1),
    ("indexed,nocache,all,packed", 1, 2),
    # The filtered and the packed read made global by preparation: their rows, and the plan of their
    # windows, published once and read as a generation.
    ("indexed,published,rejecting,rows", 2, 4),
    ("indexed,published,rejecting,packed", 4, 1),
]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """The flags a pool that trains `cell` takes: for a published cell, the cache its generation was
    published to once here, in the test, as a preparation job would, which every pool training the cell
    reads (saving, resuming and uninterrupted alike)."""
    @functools.cache
    def flags(cell: str) -> dict[str, str]:
        _, cached, rejecting, packed = cell.split(",")
        if cached != "published":
            return {}
        directory = tmp_path_factory.mktemp("prepared")
        published_matrix(rejecting == "rejecting", packed == "packed", directory)
        return {"prepared": str(directory)}

    return flags


@pytest.fixture(scope="module")
def trained(tmp_path_factory, prepared):
    """A pool of `processes` that trains `cell` for six steps, saving at the third and the sixth, and
    nobody stops: its reports, where it wrote them and the run directory it saved to, run once a cell
    and count; where `beside`, another pool reading nothing of it (`run_pools`' `(mode, directory,
    processes, flags)`), run at the same time, and its reports too, so a resumed pool and the pool it is
    compared with take the longer one's time, not the sum."""
    held: dict[tuple[str, int], tuple[list[dict], Path, Path]] = {}

    def run(cell: str, processes: int, beside: tuple | None = None):
        directory = None if (cell, processes) in held else tmp_path_factory.mktemp("trained")
        pools = [] if directory is None else [("matrix", directory / "out", processes, {
            "run_dir": directory / "run", "cell": cell, "name": "matrix", "steps": 2 * STEPS,
            "save_every": STEPS, **prepared(cell)})]
        reports = run_pools(*pools, *([] if beside is None else [beside]))
        if directory is not None:
            held[cell, processes] = reports.pop(0), directory / "out", directory / "run"
        return held[cell, processes] if beside is None else (held[cell, processes], reports[0])

    return run


def saved_at_third_step(run: Path, directory: Path) -> None:
    """`run`'s directory copied to `directory` as it stood once its third step saved: without the
    sixth step's checkpoint, which it wrote after."""
    shutil.copytree(run, directory,
                    ignore=lambda at, names: [str(2 * STEPS)] if Path(at).name == "matrix" else [])


# A row's two resumes, on the count that saved it and on the other, share its saving pool (`trained`) in one
# CI group, but where the pair outgrows the group target (the streamed rejecting rows read by four, the
# published packed rows, the indexed cached rows saved by one), each runs its own.
@pytest.mark.shared_setup("trained", by=r"^(?!streamed,nocache,rejecting,rows-|indexed,published,rejecting,"
                                       r"packed-|indexed,cache,all,rows-)[a-z,]+-saved-by-[0-9]-then-[0-9]")
@pytest.mark.parametrize("resumed_by", ["same", "other"])
@pytest.mark.parametrize("cell, saved_by, other", ROWS,
                         ids=[f"{cell}-saved-by-{saved}-then-{other}" for cell, saved, other in ROWS])
def test_a_saved_position_resumes_where_an_uninterrupted_pool_lands(tmp_path, trained, prepared,
                                                                    cell, saved_by, other, resumed_by):
    first, _, run = trained(cell, saved_by)
    elastic = first[0]["lowering"] == "global"
    # A published generation is the preparation that makes a filtered or packed read global.
    assert elastic or ",published," not in cell
    processes = saved_by if resumed_by == "same" else other
    directory = tmp_path / f"resumed{processes}" / "run"
    saved_at_third_step(run, directory)
    if not elastic and processes != saved_by:
        # The checkpoint resumes the shares that saved it and refuses another count's position, which a
        # pool resumed relaxed (the default) on another count names, its data started again: every
        # process trains on from the step it saved, reading what a pool of its count reads first.
        checkpoints = Checkpoints(str(directory / "matrix"))
        checkpoints.restore(share=DataPartition(0, saved_by))
        with pytest.raises(PlanChanged):
            checkpoints.restore(share=DataPartition(0, processes))
        (fresh, _, _), restarted = trained(cell, processes, beside=(
            "matrix", tmp_path / f"resumed{processes}-out", processes,
            {"run_dir": directory, "cell": cell, "name": "matrix", "steps": 2 * STEPS, **prepared(cell)}))
        # The run's records, which process 0 writes, name what differed.
        assert restarted[0]["restarted"] == ["topology"], restarted[0]["restarted"]
        for report, whole in zip(restarted, fresh, strict=True):
            assert report["step"] == 2 * STEPS
            assert report["batches"] == whole["batches"][:len(report["batches"])]
        return
    (whole, written, _), resumed = trained(cell, processes, beside=(
        "matrix", tmp_path / f"resumed{processes}-out", processes,
        {"run_dir": directory, "cell": cell, "name": "matrix", "steps": 2 * STEPS, **prepared(cell)}))
    # On the count that saved it a resume reduces in the order the run it continues did, so it lands
    # on that run's parameters bit for bit; on another count it reduces otherwise.
    same = assert_identical_parameters if processes == saved_by else assert_same_parameters
    for index, report in enumerate(resumed):
        assert report["restored_step"] == STEPS
        assert report["step"] == 2 * STEPS
        assert report["batches"][:STEPS] == whole[index]["batches"][STEPS:2 * STEPS]
        assert report["dataset_state"] == whole[index]["dataset_state"]
        name = f"process{index}.json"
        same(dumped_params(tmp_path / f"resumed{processes}-out" / name), dumped_params(written / name))
