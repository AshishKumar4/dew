"""A pool of real processes exporting a saved run's release (`dew.interop.saved_sources`): one publisher
writing the release and every process reading each tensor home one at a time, each host's allocated bytes
held under half the model. Python's newest version runs this file whole on a pushed run
(tools/armada/ci.py's `NEWEST_FILES`): the bound once read tracemalloc's peak, which moved on 3.14
(ledger 3794)."""

import dataclasses
import functools
from pathlib import Path

import pytest
from process_support import run_pool
from run_kinds import lm, trained

from dew.nn.backbones.causal_transformer import CausalTransformer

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


@pytest.mark.distributed
@pytest.mark.mesh
def test_a_pool_reads_a_saved_runs_release_through_one_publisher(tmp_path, monkeypatch):
    """Two real processes sharing Dew's cache read a saved language model run as a source (`released_run`,
    ledger 2992): the release is written once, the first process publishing it and the other reading
    every tensor as it does, writing none, each host's allocated bytes rising inside the export by less
    than half the release, written in shards a fraction of it, where the same measure over the release
    held home rises at least half of it (`saved_export_worker.allocated_growth`): at one shard, the 5 GB
    default, the writer held the whole release, which tracemalloc did not see (ledger 3794). Both read
    the one release. `dew export` to a destination they share writes it once
    likewise, the tensors one process's export writes.

    The release is sixteen layers deep, 67 MB, its tensors a megabyte at most, so the shards a writer
    holds are a small fraction of it (row 4868)."""
    from dew._cli.main import main
    from dew.registry import ModelConfig

    run = dataclasses.replace(lm(tmp_path, drawn=False),
                              model=ModelConfig(
                                  functools.partial(CausalTransformer, emb_features=256,
                                                    num_layers=16, num_heads=4, dtype="float32")))
    trained(run, tmp_path, "first", trainer={"checkpoint_final": True})
    source = tmp_path / "runs" / "first"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "shared_cache"))
    publisher, reader = run_pool("released", tmp_path / "pool", processes=2, script=WORKER, devices=2,
                                 fsdp_size=4, run_dir=str(source))
    assert publisher["processes"] == 2 and publisher["release"] == reader["release"]
    assert publisher["release_files"] == reader["release_files"] and publisher["release_files"]
    whole = sum(path.stat().st_size for path in Path(publisher["release"]).glob("*.safetensors"))
    assert [scope["writes"] for scope in publisher["read"]] == [True]
    assert [scope["writes"] for scope in reader["read"]] == [False]
    for report in (publisher, reader):
        assert report["read"][0]["growth"] < whole / 2 <= report["held"]

    assert publisher["export_code"] == reader["export_code"] == 0
    assert [scope["writes"] for scope in reader["exported"]] == [False]
    assert main(["export", str(source), str(tmp_path / "alone")]) == 0
    assert exported_tensors(source.parent / "exported") == exported_tensors(tmp_path / "alone")


def exported_tensors(directory: Path) -> dict[str, bytes]:
    """Each tensor an export's weight files hold, by name, as bytes beside its dtype and shape."""
    from safetensors.numpy import load_file

    return {name: (str(array.dtype), array.shape, array.tobytes())
            for path in sorted(directory.glob("*.safetensors")) for name, array in load_file(path).items()}
