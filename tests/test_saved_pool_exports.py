"""A pool of real processes exporting a saved run's release (`dew.interop.saved_sources`): one publisher
writing the release and every process reading each tensor home one at a time, each host's allocated bytes
held under half the model. Python's newest version runs this file whole on a pushed run
(tools/armada/ci.py's `NEWEST_FILES`): the bound once read tracemalloc's peak, which moved on 3.14
(ledger 3794)."""

from pathlib import Path

import pytest
from process_support import run_pool

WORKER = Path(__file__).with_name("saved_export_worker.py")


@pytest.mark.distributed
@pytest.mark.mesh
@pytest.mark.parametrize("scan", [False, True], ids=["looped", "scanned"])
def test_a_pool_exports_a_model_spanning_its_processes_a_shard_at_a_time(tmp_path, scan):
    """Two real processes export a decoder whose kernels span both, looped or scanning its layers over a
    banked store (each run's row read home as it is written, `stored_layers`, ledger 4103), every layer's
    attention extended by DEX, as a saved run's release (`export_run`, ledger 2874), in a score of shards,
    each output projection folded as it is written: each reads one tensor home at a time, together, so
    neither host's allocated bytes rise during the export by half the model, where the same measure over
    that tree held home rises at least half of it on each host, so the measure sees the bytes in that run
    (`saved_export_worker.allocated_growth`, glibc's own count, a decoder of 256 KiB tensors): resident
    pages missed what the allocator served from pages freed before (rows 5266, 5562), and
    tracemalloc never saw the buffers a tensor is read home into, and held a 1.3 MB decoder's export to
    its own fixed cost, which CI's process state crossed (ledger 3794). The publishing process writes the
    tensors one process writes of the same weights unplaced, byte for byte, though the restored tree's
    key order may place one in another shard; the other writes the release's small files alone, no
    weights. Outside the export's scope the write is refused rather than left waiting on the other
    process. Exported again from weights on the publisher's devices alone, which the other refuses to
    read, the publisher hears of it before it exchanges the release into place: the first stays whole.
    Exported where the publisher can stage none, where its disk fills past its first shard, where its
    replacement is refused, and failed through two nested agreements, every process hears of it at the same
    boundary and takes no round after, and the exports after them run as they did (train 1383's F3)."""
    publisher, reader = run_pool("exported", tmp_path / "pool", processes=2, script=WORKER, devices=2,
                                 fsdp_size=4, run_dir=str(tmp_path), **({"scan": True} if scan else {}))
    for report in (publisher, reader):
        assert report["processes"] == 2 and report["spanning"] > 0
        assert report["refused_outside"]
        assert report["exported"] < report["whole"] / 2 <= report["held"]
    assert publisher["differing"] == {} and len(publisher["release"]) > 10
    assert publisher["alone"] == reader["alone"]
    assert reader["release"] == {} and reader["small_files"] == publisher["small_files"]
    assert (publisher["refusal"], reader["refusal"]) == ("PeerFailure", "ValueError")
    assert publisher["kept"]
    assert (publisher["unstaged"], reader["unstaged"]) == ("FileExistsError", "PeerFailure")
    # A disk full past the publisher's first shard, an exchange that fails, and a failure through two nested
    # agreements: each heard on the other process at the same boundary, neither left in a round alone.
    assert (publisher["full"], reader["full"]) == ("OSError", "PeerFailure")
    assert (publisher["unexchanged"], reader["unexchanged"]) == ("FileExistsError", "PeerFailure")
    assert (publisher["nested"], reader["nested"]) == ("ValueError", "PeerFailure")
    # A pooled export whose reader cannot make its scratch directory: heard by the publisher in that round.
    assert (publisher["scratch"], reader["scratch"]) == ("PeerFailure", "FileNotFoundError")
