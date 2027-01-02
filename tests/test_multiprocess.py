"""Run real ranks through prepare_process on an eight-device CPU mesh.
The preemption tests SIGKILL workers mid-epoch after Orbax commits and before the next save.
"""

import json
import os
import re
import select
import shutil
import signal
import sys
import time
from pathlib import Path

import multiprocess_worker as worker
import numpy as np
import pytest
from lane_environment import MESH_DEVICES
from model_support import attending
from pool_records import batch_records, indexed_loader, served_image
from process_support import (
    ProcessGroup,
    Worker,
    output,
    report_of,
    run_pool,
    run_pools,
    run_worker,
    serving,
    spawn,
    start_process,
    stuck,
    terminate,
)
from room_support import relabelled
from test_whole_validation import POOLED
from token_support import Corpus, write_token_corpus

from dew._cli.launch import coordinator_port
from dew._position import ENVELOPE
from dew.checkpoints import FROZEN_STORE

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


# The simulated mesh the rest of the suite runs on, split among the processes: the tolerance for the same
# step on another topology.
PARITY = {"rtol": 2e-4, "atol": 2e-5}


# The preempted runs: nine steps, a checkpoint every three, killed two steps
# past the first one.
STEPS = 9
SAVE_EVERY = 3
BLOCK_AFTER = 5
RECORDS = worker.BATCH * 16
AVERAGING = Path(__file__).with_name("averaging_worker.py")
"""The worker of the pools that average runs."""


def dumped_params(out: Path, suffix: str = ".npz") -> dict:
    """The parameter leaves a worker wrote next to its report, or, at suffix ".update.npz", the
    per-parameter update its step took."""
    with np.load(out.with_suffix(suffix)) as dump:
        return {name: dump[name] for name in dump.files}


def largest_difference(left: dict, right: dict) -> float:
    assert set(left) == set(right), "the two runs do not even hold the same parameters"
    return max(float(np.max(np.abs(left[name] - right[name]))) for name in left)


def assert_same_parameters(left: dict, right: dict) -> None:
    assert set(left) == set(right), "the two runs do not even hold the same parameters"
    for name in left:
        np.testing.assert_allclose(left[name], right[name], err_msg=name, **PARITY)


def assert_identical_parameters(left: dict, right: dict) -> None:
    """Two runs of one program over the same processes and mesh: a resume
    restores the state, the key and the data position, so it reduces in the
    order the run it continues did, and lands on its parameters bit for bit."""
    from placement_parity import assert_same_leaf

    assert set(left) == set(right) and left, "the two runs must hold the same nonempty parameters"
    for name in left:
        assert_same_leaf(left[name], right[name], err_msg=name)


def token_corpus(directory: Path, records: int, seq_len: int, rows: int | None = None) -> Corpus:
    """A tokenized corpus whose windows say which record they are.

    The stream is a ramp, so the window of record i opens with token
    i * seq_len and a process can report the records it read by index, with
    no contents. A model that reads it with a table of `rows` reads it wrapped below them, each window
    still opening with its own token where the ramp stays below them.
    """
    tokens = np.arange(records * seq_len + 1, dtype=np.uint16)
    tokens = tokens if rows is None else tokens % rows
    return write_token_corpus(directory, tokens, tokens, vocab_size=int(tokens.max()) + 1)


@pytest.mark.parametrize("mode, steps, failed", [("survived_validation", 5, [1, 2, 3, 4]),
                                                 ("evicted_validation", 3, [1])])
def test_a_pool_trains_past_an_evaluation_one_rank_fails_on_its_host_alone(tmp_path, mode, steps, failed):
    """A two-process fit whose evaluations fail on one rank alone, in work that rank does on its own, trains
    past each on every rank to its last step: each rank's own work is agreed before the next collective, so
    both meet each failure at one agreement and train on (`Evaluator.midway`) where one left its peer waiting
    in the next. Its rows' token count, the weights it brings to its devices, before the evaluation's first
    collective, its peer inside the evaluation's first agreement, and past its last, a score it finishes on
    its host (`survived_validation`): every rank agrees each evaluation's outcome before any goes on
    (`Evaluator.survived`, `dew._coordination.agreed_outcome`, row 17286); or, keeping its average in the
    host's memory, the average as it comes to the devices after every rank freed its live weights for it
    (`evicted_validation`): every rank, the failing one and its peer that met the failure at the agreement,
    puts them back (`Evaluator.restored`)."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64)
    reports = run_pool(mode, tmp_path / "pool", 2, devices=1, tokens=train.train, held_tokens=train.train,
                       seq_len=4, timeout=300,
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    # Every rank went on past each failure at its step, and trained on to its last update.
    assert [report["survived"] for report in reports] == [failed, failed]
    assert [report["step"] for report in reports] == [steps, steps]


@pytest.mark.parametrize("service", ["true", "false"])
def test_a_pool_stops_at_one_step_on_an_interrupt_one_process_takes(tmp_path, service):
    """Two-process fits over data that never runs out, whose steps after the first agree nothing, with JAX's
    preemption service on and off, rank 1 alone interrupted as it dispatches a step: both ranks run the same
    steps. One in the middle ends both short, rank 1 on its interrupt and rank 0 on the cancellation; one
    asked at the run's last point between steps, or in its last step, lets both run whole and ends both the
    same way, though rank 1 closes before rank 0's thread hears of it; one the program's handler takes
    without raising ends neither; and one a preemption notice meets leaves both preempted. No thread that
    answers outlives its fit, nor any word of theirs at the coordination service, and the next fit of the
    same pool runs whole."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64)
    reports = run_pool("interrupted_steps", tmp_path / "pool", 2, devices=1, tokens=train.train,
                       seq_len=4, timeout=600, environment={"JAX_ENABLE_PREEMPTION_SERVICE": service},
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    assert [report["words"] for report in reports] == [[], []], reports
    first, second = (report["fits"] for report in reports)
    whole = max(first["whole"]["steps"], 4)
    assert first.keys() == second.keys() and ("preempted" in first) == (service == "true")
    for case, ended in first.items():
        assert ended["steps"] == second[case]["steps"], (case, first, second)
        assert not ended["answering"] and not second[case]["answering"], (case, first, second)
        cut = case in ("middle", "preempted")
        assert 3 <= ended["steps"] < whole if cut else ended["steps"] == whole, (case, first, second)
    raised = {case: (ended["raised"], second[case]["raised"]) for case, ended in first.items()}
    cancelled = ("PeerCancelled", "KeyboardInterrupt")
    assert raised == {"middle": cancelled, "last": cancelled, "end": cancelled, "late": cancelled,
                      "handled": (None, None),
                      **({"preempted": ("Preempted", "Preempted")} if service == "true" else {}),
                      "whole": (None, None)}, raised
    assert (first["handled"]["handled"], second["handled"]["handled"]) == (0, 1)


def document_corpus(directory: Path, documents: int, length) -> Corpus:
    """A corpus whose documents each say which document they are.

    Document i is the token value i + 1 repeated `length` times (one length
    for all, or one per document), closed by the eos id 0, so the values in a
    packed window name the documents packed into it and padding, which is
    also 0, names none.
    """
    lengths = [length] * documents if isinstance(length, int) else list(length)
    # The dtype has to stay uint16 through the join, or the file holds twice
    # the bytes and reads back as a different corpus entirely.
    stream = np.concatenate([
        np.array([index + 1] * lengths[index] + [0], np.uint16)
        for index in range(documents)])
    assert stream.dtype == np.uint16
    return write_token_corpus(directory, stream, stream, vocab_size=documents + 1, eos_id=0)


ZONES = ("UTC0", "ZZZ+11", "ZZZ-9", "ZZZ+5")
"""Each rank's time zone (TZ, POSIX's offset form, which needs no zone database): its wall clock
eleven, nine or five hours from the first rank's, as processes on hosts set apart read theirs, where
processes on one machine read nearly the same second."""


def zoned(mode, out, *, process_id: int, **flags):
    """Each rank has its own time zone. The first leaves its cache unnamed and the fourth disables it."""
    environment = {"TZ": ZONES[process_id], "JAX_ENABLE_COMPILATION_CACHE": str(process_id != 3),
                   "JAX_COMPILATION_CACHE_DIR": str(out.with_name("named-cache")) if process_id else ""}
    return spawn(mode, out, process_id=process_id, environment=environment, **flags)


def assert_topology(reports):
    """Every rank sees all devices and agrees on admission despite its local clock and cache."""
    processes = len(reports)
    for index, report in enumerate(reports):
        assert not report["cached"] and report["run_timestamp"] == reports[0]["run_timestamp"]
        assert report["fits"] == [True, False, True] and report["refusals"] == 1
        assert report["process_index"] == index and report["process_count"] == processes
        assert report["device_count"] == report["mesh_devices"] == MESH_DEVICES
        assert report["local_device_count"] == MESH_DEVICES // processes
        assert report["mesh_shape"] == {"diloco": 1, "data": MESH_DEVICES // 2, "expert": 1, "fsdp": 2,
                                        "tensor": 1, "sequence": 1, "stage": 1}
        assert report["mesh_process_indices"] == list(range(processes))


@pytest.mark.distributed
def test_the_mesh_covers_every_process_in_the_pool(tmp_path):
    """Check both rank agreement and the addressable portion of the global batch."""
    reports = run_pool("topology", tmp_path, 2, fsdp_size=2, start=zoned)
    assert_topology(reports)
    assert reports[0]["own_clock"] != reports[1]["own_clock"]
    refused = "sigma=0 target has no finite update: the grid ends at sigma 0"
    rows = worker.BATCH // 2
    for index, report in enumerate(reports):
        assert report["grid_refusals"] == {"alone": refused if index == 0 else None, "laid": refused}
        assert report["batch_shape"] == [worker.BATCH, worker.RES, worker.RES, 3]
        assert report["addressable_shards"] == MESH_DEVICES // 2
        assert not report["aliases_reader"] and report["preserved_rows"] == report["local_rows"]
        assert report["local_rows"] == list(range(index * rows, (index + 1) * rows))


@pytest.mark.distributed
def test_processes_read_disjoint_shards_that_cover_the_corpus(tmp_path):
    """ShardByJaxProcess has to partition the records, not repeat them.

    The union of what the processes read is the dataset, the intersection is
    empty, and no process reads a record twice. Under one process the sharding
    is the identity, so this is the only place the property can fail.
    """
    records, seq_len = 32, 8
    corpus = token_corpus(tmp_path / "corpus", records, seq_len)
    reports = run_pool("data", tmp_path / "out", 2, tokens=corpus.train, held_tokens=corpus.val,
                       seq_len=seq_len, workers=2)

    shards = [report["records"] for report in reports]
    for shard in shards:
        assert len(set(shard)) == len(shard), "a record arrived twice in one process"
    assert not set(shards[0]) & set(shards[1]), "both processes read the same record"
    assert sorted(shards[0] + shards[1]) == list(range(records))
    for report in reports:
        # The dataset reports the whole corpus (a run turns that into steps
        # per epoch) and batches the local slice of the global batch.
        assert report["train_len"] == records
        assert report["global_batch_size"] == worker.BATCH
        assert report["local_batch_size"] == worker.BATCH // 2
        assert report["batches"] == records // worker.BATCH


@pytest.mark.distributed
def test_processes_read_disjoint_windows_of_one_packing(tmp_path):
    """The packing is planned over the whole corpus, ahead of the shard, and
    the windows are what the processes divide.

    Sharding the documents instead, as this loader once did, made a window a
    fact about one process's own documents: no two process counts packed the
    same windows and a saved position belonged to the count that wrote it.
    With one plan, a process reads every nth window of it, so the union of
    what the pool reads is the split and the intersection is empty.
    """
    documents, seq_len = 24, 6
    # Each document is six tokens and an eos, so it fills a seven-id window
    # by itself and window i holds document i.
    corpus = document_corpus(tmp_path / "corpus", documents, length=seq_len)
    reports = run_pool("packed", tmp_path / "out", 2, tokens=corpus.train, held_tokens=corpus.val,
                       seq_len=seq_len, workers=2)

    packed = [report["documents"] for report in reports]
    for index, seen in enumerate(packed):
        assert seen, f"process {index} read nothing"
        # Window i is document i + 1 here, and process p reads windows
        # p, p + 2, ... of the one plan.
        assert all((value - 1) % 2 == index for value in seen), seen
    assert not set(packed[0]) & set(packed[1]), "both processes read one window"
    assert set(packed[0] + packed[1]) == set(range(1, documents + 1))
    for report in reports:
        assert report["local_batch_size"] == worker.BATCH // 2
        assert report["windows"] % (worker.BATCH // 2) == 0, "a partial batch came out"


@pytest.mark.distributed
@pytest.mark.parametrize("part", range(len(POOLED)))
def test_every_objective_scores_every_record_of_a_split_once_on_two_processes(tmp_path, part):
    """`tests/test_whole_validation.py`'s passes on a pool of two: each
    process reads its share of a split of a batch and one record, the share
    that runs out first scoring its last batch's copy with every row a
    repeat, and every objective's loss and `Perplexity` count each record once.
    A split of one record leaves process 1's share empty, and it is scored once.
    Each part is a pool of its own over its objectives (`POOLED`, which holds
    every evaluated objective once), and the first also scores `Perplexity`.
    Each pass's programs are compiled on every process before any process runs
    one, so none compiles while a pass scores (a two-node run's first
    evaluation started its program on one node while the other still compiled
    it, and XLA's deadline ended the first)."""
    from test_whole_validation import EVALUATED, assert_every_record_once, assert_the_metric_over_every_record

    assert sorted(name for names in POOLED for name in names) == EVALUATED
    reports = run_pool("whole_validation", tmp_path / "out", 2, run_dir=tmp_path / "run", timeout=1800,
                       part=str(part))
    # Every process holds a pass's programs before any runs one: none compiles while the pass scores but the
    # copy `collective_host` reads its results home through (`dew.collective._identity`), which compiles in
    # milliseconds where it first reads a shape.
    compiled = [report["compiled_while_scoring"] for report in reports]
    assert not [name for names in compiled for name in names if name != "jit(_identity)"], compiled
    assert reports[0]["passes"] == reports[1]["passes"]
    assert sorted(reports[0]["passes"]) == sorted(POOLED[part])
    for name, report in reports[0]["passes"].items():
        assert_every_record_once(name, report)
    if part == 0:
        assert_the_metric_over_every_record(reports[0]["perplexity"])
        assert_the_metric_over_every_record(reports[0]["one"], 1)


# --------------------------------------------------------------------------
# The same step, on more processes
# --------------------------------------------------------------------------

@pytest.mark.distributed
def test_two_processes_train_the_step_one_process_trains_and_one_process_restores_it(tmp_path):
    """Splitting the batch across processes must not change the arithmetic.

    Same seed, same global batch, same 4x2 mesh; only the number of processes
    holding it differs, and the reference is this process running the same
    twenty steps on all eight devices itself. Largest observed difference on
    CPU is 6.0e-8 for the losses and 6.3e-8 for the parameters, against a
    tolerance of rtol 2e-4 and atol 2e-5.

    The two processes write the shards of one checkpoint and one process reads
    it, on a different mesh, as a resume on smaller hardware does: a checkpoint
    is bytes, not arithmetic, so the restored parameters are equal, not close.
    The DiT's `constants` (its time embedding's frequencies) go to the store
    once (`FROZEN_STORE`).
    """
    steps = 20
    pool = run_pool("steps", tmp_path / "pool", 2, fsdp_size=2, steps=steps, save=True,
                    name="pool", run_dir=tmp_path / "written")
    written = worker.checkpoint_dir(tmp_path / "written", "pool")
    assert pool[0]["checkpoint_path"] == str(written)
    assert len(list((written / FROZEN_STORE).iterdir())) == 1
    restored = run_worker("steps", tmp_path / "restored.json", fsdp_size=1, steps=0,
                          save=True, name="pool", run_dir=tmp_path / "written")
    assert restored["restored_step"] == steps
    assert restored["sharding"]["split_by"] == [], "a replicated run sharded something"
    assert largest_difference(dumped_params(tmp_path / "restored.json"),
                              dumped_params(tmp_path / "pool" / "process0.json")) == 0.0

    from dew.distributed.batches import shard_batch

    trainer = worker.build_trainer("single", tmp_path / "single-run", fsdp=2)
    state, _, _ = trainer.place()
    batch = shard_batch(trainer.device_mesh, {"image": worker.global_images()})
    compiled = trainer.compile(state, batch)
    losses = []
    for _ in range(steps):
        state, loss, _, _, _, _ = compiled(state, batch)
        losses.append(float(loss))

    assert len(pool[0]["losses"]) == steps
    assert np.isfinite(pool[0]["losses"]).all(), "the pool diverged"
    assert pool[0]["losses"] == pool[1]["losses"], "the processes disagreed with each other"
    np.testing.assert_allclose(pool[0]["losses"], losses, **PARITY)

    # The pool's arrays really do span processes, so the parity above is not
    # two single-process runs agreeing with each other.
    assert pool[0]["sharding"]["fully_addressable"] == [False]
    assert pool[0]["sharding"]["device_counts"] == [MESH_DEVICES]

    assert_same_parameters(dumped_params(tmp_path / "pool" / "process0.json"),
                           worker.params_dict(state.variables))


POOLED_LAYOUTS = ("data4", "fsdp4", "replicas4", "replicas2_fsdp2")
"""The layouts whose sums cross hosts in the multi-host gang (tests/test_multihost.py), which runs each
once."""
POOLED_LAYOUT_SEEDS = 32
"""Their declared check-1 draws: `seeds_for` paired sized data4 and fsdp4 at 32 on four devices of one
host (armada, 11-06); a replica layout sums its rows across processes as data does."""


@pytest.mark.distributed
@pytest.mark.parametrize("model", ["dense"])
def test_the_layouts_a_gang_crosses_hosts_with_match_one_device_across_four_processes(model, tmp_path):
    """The layout tool's dense decoder or mixture of experts over a pool of four processes of one device
    each, as the multi-host gang runs it over four hosts: each of POOLED_LAYOUTS, whose sums cross the
    processes, on par with one device over POOLED_LAYOUT_SEEDS draws (check 1), in one pool that pays the
    processes' start, the model's load and its one-device references once (212 s dense and 269 s the
    mixture, where a pool a layout took 57 s and 100 s each, CI 11-14 and 11-30). A replica layout forms only
    across processes or slices, so its draws are judged here, where a draw takes a fraction of its time
    across hosts."""
    rows = tmp_path / "rows.json"
    command = [sys.executable, "tools/layout_parity.py", "--models", model,
               "--seeds", str(POOLED_LAYOUT_SEEDS), "--out", str(rows), "--layouts", *POOLED_LAYOUTS]
    pool = {"DEW_PROCESS_COUNT": "4", "JAX_COORDINATOR_ADDRESS": f"127.0.0.1:{coordinator_port()}"}
    with ProcessGroup() as group:
        group.running.extend(start_process(command, 1, environment={**pool, "DEW_PROCESS_ID": str(rank)})
                             for rank in range(4))
        judged = report_of(group.running[0], rows, timeout=1200, pool=group.running)
        # Every peer ends before the group's exit, which kills whatever still runs.
        for process in group.running[1:]:
            output(process, 120)
    assert [process.returncode for process in group.running] == [0] * 4
    assert {row["layout"]: row["status"] for row in judged} == dict.fromkeys(POOLED_LAYOUTS, "works"), judged


@pytest.mark.distributed
def test_two_processes_run_the_pipeline_one_process_runs(tmp_path):
    """A two-stage pipeline over a pool of two processes, each holding half
    of every stage's devices, against this process running the same twenty
    steps on the eight devices itself, pipelined and whole. Largest observed
    difference on CPU: 4.8e-07 for the losses and 2.9e-06 for the
    parameters, against a tolerance of rtol 2e-4 and atol 2e-5.
    """
    steps = 20
    pool = run_pool("pipeline", tmp_path / "pool", 2, fsdp_size=2, stage_size=2,
                    microbatches=2, steps=steps)

    piped, _piped_state = worker.pipeline_losses(
        worker.pipeline_trainer(2, 2, 2), worker.token_batch(), steps)
    whole, whole_state = worker.pipeline_losses(
        worker.pipeline_trainer(1, None, 4), worker.token_batch(), steps)

    assert len(pool[0]["losses"]) == steps
    assert np.isfinite(pool[0]["losses"]).all(), "the pool diverged"
    assert pool[0]["losses"] == pool[1]["losses"], "the processes disagreed with each other"
    assert pool[0]["mesh_shape"]["stage"] == 2
    np.testing.assert_allclose(pool[0]["losses"], piped, rtol=PARITY["rtol"], atol=PARITY["atol"])
    np.testing.assert_allclose(pool[0]["losses"], whole, rtol=PARITY["rtol"], atol=PARITY["atol"])
    assert pool[0]["sharding"]["fully_addressable"] == [False]
    assert_same_parameters(dumped_params(tmp_path / "pool" / "process0.json"),
                           worker.params_dict(whole_state.variables))


@pytest.mark.distributed
def test_a_pipeline_whose_stages_are_each_one_processs_checkpoints_and_resumes(tmp_path):
    """A two-stage pipeline over two processes, each stage one process's devices alone: every process reads
    the finite check over leaves each placed on one process's devices alone, alike; the run checkpoints on
    its local tier and resumes from it, then from its persistent tier, each stage writing its own rows; and
    the persistent checkpoint, the plain per-layer one with its frozen scalar a layer, resumes in this one
    process on one stage (row 10780: each rank read each stage's finite flag, and Orbax refused each
    stage's rows as host-local). The other way, a distillation one device left, its teacher stored banked,
    goes on over the pool's stages, each process reading its own stage's layers of it (row 20966); and a
    frozen bank saved in float64, which a process with x64 off reads on its host, is cast onto its own."""
    import jax
    from stage_save_worker import distilled, wide_run
    from test_stage_local import ADAM, decoder, stream, trainer

    from dew.checkpoints import Checkpoints
    from dew.training import MeshSpec

    distilled(MeshSpec().build(jax.devices()[:1]), tmp_path / "one device", 1)
    wide_run(tmp_path / "wide")
    pool = run_pool("stage_save", tmp_path / "pool", 2, devices=2, run_dir=tmp_path / "run",
                    local_dir=tmp_path / "local", one_device=tmp_path / "one device",
                    script=Path(__file__).with_name("stage_save_worker.py"))
    assert [report["went_on"] for report in pool] == [[2, True]] * 2, pool
    # Both processes hold the layer both stages run, and each the two its own stage does.
    held = [[2, 2, 2, 0, 0], [2, 0, 0, 2, 2]]
    assert [report["wide"] for report in pool] == [[["float32", count, True] for count in counts]
                                                   for counts in held], pool
    assert [report["finite"] for report in pool] == [[True, False]] * 2, pool
    # A scalar on the second stage and a vector on the first, written and read back by the processes that
    # hold them, the other making each with no shard; read by unmodified Orbax, each array's sharding record
    # its own and its values whole on every process; a pmap's output on each process's own devices refused.
    stock = {"scalar": {"sharding": "NamedShardingMetadata", "value": 3.5},
             "vector": {"sharding": "NamedShardingMetadata", "value": [0.0, 1.0, 2.0, 3.0]}}
    assert [report["handled"] for report in pool] == [
        {"scalar": {"shape": [], "held": [], "stock": stock["scalar"]},
         "vector": {"shape": [4], "held": [[0.0, 1.0, 2.0, 3.0]], "stock": stock["vector"]}},
        {"scalar": {"shape": [], "held": [3.5], "stock": stock["scalar"]},
         "vector": {"shape": [4], "held": [], "stock": stock["vector"]}}], pool
    assert [report["refused"] for report in pool] == [True, True], pool
    # A value each process puts on its own stage's devices under one name, no checkpoint's row, is refused.
    assert [report["stray_refused"] for report in pool] == [True, True], pool
    # A run of stages copied over a replicas axis, its step 1 on the local tier alone, process 1's copy then
    # lost: its fit resumes it from process 0's replica, to step 2 the persistent tier holds, its state then
    # the unbroken run's, weights, optimizer and rows alike (rows 10897, 11891).
    assert [report["lost"] for report in pool] == [[1, 2, 2, True]] * 2, pool
    # The stepped step and the persistent tier's latest after each run: the first ran on the local tier
    # alone, the second resumed from it, the third from the persistent tier's step 2.
    assert [report["steps"] for report in pool] == [[[1, None], [2, 2], [3, 2]]] * 2, pool
    alone = trainer(decoder(layer_scalar="frozen"), ADAM, MeshSpec(fsdp=2), 2,
                    checkpoints=Checkpoints(str(tmp_path / "run")))
    assert int(alone.fit(stream(), steps=3, log_every=1, resume="require", checkpoint_final=False).step) == 3


# --------------------------------------------------------------------------
# Checkpoints between topologies
# --------------------------------------------------------------------------

@pytest.mark.distributed
def test_a_checkpoint_written_by_one_process_restores_in_a_pool(tmp_path):
    """The other direction, onto a mesh whose fsdp axis is four wide.

    Every process has to end up with the same parameters the writer had, and
    with arrays that span the pool, not copies of a local restore.
    """
    single = run_worker("steps", tmp_path / "single.json", fsdp_size=1, steps=4,
                        save=True, name="single", run_dir=tmp_path / "written")
    written = worker.checkpoint_dir(tmp_path / "written", "single")
    assert single["checkpoint_path"] == str(written)

    pool = run_pool("steps", tmp_path / "pool", 2, fsdp_size=4, steps=0, save=True,
                    name="single", run_dir=tmp_path / "written")
    expected = dumped_params(tmp_path / "single.json")
    for index, report in enumerate(pool):
        assert report["restored_step"] == 4
        assert report["mesh_shape"] == {
            "diloco": 1,
            "data": 2,
            "expert": 1,
            "fsdp": 4,
            "tensor": 1,
            "sequence": 1,
            "stage": 1,
        }
        assert report["sharding"]["fully_addressable"] == [False]
        assert largest_difference(
            dumped_params(tmp_path / "pool" / f"process{index}.json"), expected) == 0.0


# --------------------------------------------------------------------------
# Resuming a pool
# --------------------------------------------------------------------------

POOL_STEPS = 3


def shard_of(position: str) -> int:
    """The process whose shard a saved grain position belongs to."""
    return int(re.search(r"shard_index=(\d+)", json.loads(position)["sampler"]).group(1))


def saved_pool(directory, flags):
    """Write the common three-step source for each destination topology."""
    run = directory / "run"
    reports = run_pool("fit", directory / "out", 2, run_dir=run, steps=POOL_STEPS, **flags)
    assert all(report["step"] == POOL_STEPS for report in reports)
    return run, reports


def global_position(reports):
    """Every rank saves the same complete cursor, including the global row count."""
    positions = {report["dataset_state"] for report in reports}
    assert len(positions) == 1
    assert json.loads(positions.pop())[ENVELOPE]["records"] == POOL_STEPS * worker.BATCH


def compare_resumed_pool(tmp_path, saved, processes, flags):
    """Run an uninterrupted control on the destination mesh and compare every rank to its resume."""
    flags = {**flags, "steps": 2 * POOL_STEPS}
    resumed, whole = run_pools(
        ("fit", tmp_path / "resumed", processes, {"run_dir": saved, **flags}),
        ("fit", tmp_path / "whole", processes, {"run_dir": tmp_path / "whole-run", **flags}))
    # saved_pool always commits on two processes. Only resharding can change reduction order.
    check = assert_identical_parameters if processes == 2 else assert_same_parameters
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS and report["step"] == 2 * POOL_STEPS
        position = json.loads(report["restored_dataset_state"])[ENVELOPE]
        assert position["records"] == POOL_STEPS * worker.BATCH
        assert report["dataset_state"] == whole[index]["dataset_state"]
        check(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
              dumped_params(tmp_path / "whole" / f"process{index}.json"))
    return resumed


def served(request) -> None:
    """A pool's server: each record's url answered with its image (`pool_records.served_image`), a pure
    function of the path, so processes that fetch at once read what one would."""
    body = served_image(int(request.path.strip("/")))
    request.send_response(200)
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)


@pytest.fixture(scope="module")
def online_server():
    with serving(served) as address:
        yield address


@pytest.fixture(scope="module")
def global_orders(tmp_path_factory, online_server):
    """Compare the two transports at the saved step before resuming each on a different mesh."""
    root = tmp_path_factory.mktemp("orders")
    common = {"fsdp_size": 1, "records": RECORDS}
    flags = {"http": {**common, "name": "online", "online": online_server},
             "resident": {**common, "name": "elastic", "elastic": True}}
    for transport, options in flags.items():
        _, reports = saved_pool(root / transport, options)
        global_position(reports)
    for index in range(2):
        assert_identical_parameters(*(dumped_params(root / transport / "out" / f"process{index}.json")
                                      for transport in flags))
    return {name: (root / name / "run", values) for name, values in flags.items()}


@pytest.mark.distributed
@pytest.mark.shared_setup("global_orders")
@pytest.mark.parametrize(("processes", "records"), [(1, "http"), (4, "resident")])
def test_a_pool_position_resumes_on_another_process_count(tmp_path, global_orders, records, processes):
    """A global position from two processes works on one or four processes."""
    saved, flags = global_orders[records]
    compare_resumed_pool(tmp_path, shutil.copytree(saved, tmp_path / "run"), processes, flags)


# --------------------------------------------------------------------------
# Preemption
# --------------------------------------------------------------------------

def fit_flags(run_dir: Path, **flags) -> dict:
    return {"name": "preempt", "run_dir": run_dir, "fsdp_size": 2, "steps": STEPS,
            "save_every": SAVE_EVERY, "records": RECORDS, **flags}


def committed(checkpoints: Path, step: int) -> Path:
    """The file orbax writes last when a step has landed on disk."""
    return checkpoints / str(step) / "commit_success.txt"


def committed_steps(checkpoints: Path) -> list[int]:
    """The steps that landed, ignoring whatever a killed writer left behind."""
    return sorted(int(step.name) for step in checkpoints.iterdir()
                  if step.name.isdigit() and committed(checkpoints, int(step.name)).exists())


def channel(path: Path) -> Path:
    """A FIFO at `path` for a worker to tell how many batches its source handed out once it is
    blocked mid-epoch with its checkpoints landed (multiprocess_worker.blocked); `told` reads it."""
    os.mkfifo(path)
    return path


def told(pool: list[tuple[Worker, Path]], timeout: float = 600) -> list[int]:
    """What each worker of `pool` tells its channel, read as it arrives: one blocking wait at a time
    on the channels and on the workers' exits, and a worker that ends before it tells fails the
    test with its output. Every worker is killed, and the channels removed, however it ends. A
    worker that opens its channel first waits there until this opens it to read."""
    readers = [os.open(path, os.O_RDONLY | os.O_NONBLOCK) for _, path in pool]
    waiting = {reader: index for index, reader in enumerate(readers)}
    exits = {os.pidfd_open(process.pid): index for index, (process, _) in enumerate(pool)}
    heard: dict[int, int] = {}
    deadline = time.monotonic() + timeout
    try:
        while waiting:
            left = deadline - time.monotonic()
            # A worker that told is no longer waited on: its exit, once killed, is not a failure.
            unheard = [handle for handle, index in exits.items() if index not in heard]
            # The channels come first, so a worker's word is read before its exit in one wake.
            ready = select.select([*waiting, *unheard], [], [], left)[0] if left > 0 else []
            if not ready:
                raise stuck([process for process, _ in pool],
                            f"blocking with its checkpoints landed within {timeout}s")
            for handle in ready:
                if handle in waiting:
                    heard[waiting.pop(handle)] = int(os.read(handle, 64))
                elif exits[handle] not in heard:
                    process = pool[exits[handle]][0]
                    pytest.fail(f"a run ended before it blocked\n{output(process)}")
    finally:
        for handle in [*exits, *readers]:
            os.close(handle)
        terminate([process for process, _ in pool])
        for _, path in pool:
            path.unlink()
    return [heard[index] for index in range(len(pool))]


def first_batch_after(position: str) -> list[int]:
    """The records a fresh loader hands out next from a saved position."""
    iterator = iter(indexed_loader(RECORDS))
    iterator.set_state(position.encode())
    return batch_records(next(iterator))


@pytest.mark.slow
def test_a_killed_run_resumes_on_the_batch_after_its_checkpoint(tmp_path):
    """Resume from the first kill, then repeat with a second kill after the next commit."""
    whole = tmp_path / "whole.json"
    expected = run_worker("fit", whole, **fit_flags(tmp_path / "control", name="whole"))
    assert expected["step"] == STEPS

    def interrupt(run, after):
        blocked = channel(run.with_suffix(".fifo"))
        process = spawn("fit", run.with_suffix(".json"), **fit_flags(run, block_after=after, notify=blocked))
        [handed] = told([(process, blocked)])
        assert handed == after
        assert process.returncode == -signal.SIGKILL
        return committed_steps(worker.checkpoint_dir(run, "preempt"))

    def finish(run, step):
        out = run.with_suffix(".resumed.json")
        resumed = run_worker("fit", out, **fit_flags(run))
        assert resumed["restored_step"] == step and resumed["step"] == STEPS
        assert resumed["dataset_state"] == expected["dataset_state"]
        assert_identical_parameters(dumped_params(out), dumped_params(whole))
        return resumed["restored_dataset_state"]

    source = tmp_path / "source"
    committed_first = interrupt(source, BLOCK_AFTER)
    assert committed_first == [SAVE_EVERY]
    position = finish(shutil.copytree(source, tmp_path / "first"), SAVE_EVERY)
    assert position is not None
    assert json.loads(position)["last_seen_indices"] == {"0": SAVE_EVERY * worker.BATCH - 1}
    start = SAVE_EVERY * worker.BATCH
    assert first_batch_after(position) == list(range(start, start + worker.BATCH))
    second = shutil.copytree(source, tmp_path / "second")
    committed_again = interrupt(second, SAVE_EVERY)
    assert committed_again[-1] == 2 * SAVE_EVERY
    finish(second, 2 * SAVE_EVERY)


# --------------------------------------------------------------------------
# Local checkpoints on a pool
# --------------------------------------------------------------------------

# A pool run with a local checkpoint every two steps beside the persistent
# one every three. Local step eight is the last local write of a full run
# (nine is the final persistent save) and the kill point of the preempted
# run, so both cases look for it.
LOCAL_EVERY = 2
LAST_LOCAL_STEP = 8
LOCAL_KILL_AFTER = LAST_LOCAL_STEP


def local_flags(directory: Path, **flags) -> dict:
    return {"name": "local", "run_dir": directory / "run", "fsdp_size": 2,
            "steps": STEPS, "save_every": SAVE_EVERY, "records": RECORDS,
            "local_dir": directory / "local", "local_every": LOCAL_EVERY, **flags}


def local_committed(directory: Path, process: int, step: int) -> Path:
    return committed(directory / "local" / f"process{process}", step)


def killed_pool(directory: Path, processes: int = 2, **flags) -> Path:
    """`directory`'s killed pool run (`local_flags`, with `flags`): `processes` processes, each SIGKILLed once
    every process has committed local step eight, with persistent steps three and six."""
    channels = [channel(directory / f"blocked{index}") for index in range(processes)]
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (directory / "killed").mkdir()
    pool = [spawn("fit", directory / "killed" / f"process{index}.json", processes=processes,
                  process_id=index, coordinator=coordinator,
                  **local_flags(directory, block_after=LOCAL_KILL_AFTER, notify=path, **flags))
            for index, path in enumerate(channels)]
    handed = told(list(zip(pool, channels, strict=True)))
    assert all(process.returncode == -signal.SIGKILL for process in pool)
    assert handed == [LOCAL_KILL_AFTER] * processes
    # Each process waited on its writes before it told: local step eight on each, persistent six.
    assert all(local_committed(directory, index, LOCAL_KILL_AFTER).exists() for index in range(processes))
    assert committed(worker.checkpoint_dir(directory / "run", "local"), 2 * SAVE_EVERY).exists()
    return directory


@pytest.fixture(scope="module")
def killed_local_pool(tmp_path_factory):
    """The killed pool run (`killed_pool`), fsdp within each process and data across them."""
    return killed_pool(tmp_path_factory.mktemp("killed-local"))


@pytest.fixture(scope="module")
def whole_local_pool(tmp_path_factory):
    """The run of `killed_local_pool` nobody killed: where its processes' reports and parameters are, and
    the reports, which each resume of the killed run lands on."""
    out = tmp_path_factory.mktemp("whole-local")
    return out / "out", run_pool("fit", out / "out", 2, **local_flags(out))


def persistent_bytes(checkpoints: Path) -> dict[str, bytes]:
    return {str(path.relative_to(checkpoints)): path.read_bytes()
            for path in sorted(checkpoints.rglob("*")) if path.is_file()}


@pytest.mark.distributed
@pytest.mark.shared_setup("whole_local_pool")
@pytest.mark.parametrize("copies", ["both-present", "lost-replica", "written-anew"])
def test_a_killed_pool_resumes_from_the_newer_local_checkpoint(tmp_path, killed_local_pool, whole_local_pool,
                                                               copies):
    """Both local copies, the surviving replica alone, or the later of two saves of the step, a peer killed
    with the earlier still on its disk, restore the exact cursor and all parameters. The final save must
    preserve the older persistent checkpoints byte for byte."""
    directory, lost = tmp_path / "killed", copies != "both-present"
    shutil.copytree(killed_local_pool, directory)
    if copies == "lost-replica":
        shutil.rmtree(directory / "local" / "process1")
    elif copies == "written-anew":
        for index, (save, later) in enumerate((("0" * 16, 1), ("f" * 16, 0))):
            relabelled(directory / "local" / f"process{index}" / str(LAST_LOCAL_STEP), save=save, later=later)
    persistent = worker.checkpoint_dir(directory / "run", "local")
    assert committed_steps(persistent) == [SAVE_EVERY, 2 * SAVE_EVERY]
    before = persistent_bytes(persistent)
    out, whole = whole_local_pool
    resumed = run_pool("fit", tmp_path / "resumed", 2, **local_flags(directory))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == LOCAL_KILL_AFTER
        source = directory / "local" / f"process{0 if lost else index}"
        assert report["restored_from"] == str(source) + (" (a replica)" if lost and index else "")
        position = report["restored_dataset_state"]
        assert shard_of(position) == index
        assert json.loads(position)["last_seen_indices"] == {
            "0": (LOCAL_KILL_AFTER * worker.BATCH // 2 - 1) * 2 + index}
        assert report["step"] == STEPS and report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(out / f"process{index}.json"))
    after = persistent_bytes(persistent)
    assert committed_steps(persistent) == [SAVE_EVERY, 2 * SAVE_EVERY, STEPS]
    assert {name: after[name] for name in before} == before


# --------------------------------------------------------------------------
# Validation and artifacts in a pool
# --------------------------------------------------------------------------

@pytest.mark.distributed
def test_a_pool_scores_a_diffusion_validation_pass(tmp_path):
    """The default diffusion validation on two ranks.

    Every rank holds one shard of the sampled grid and of the batch the metric
    reads, and numpy cannot read a shard at all: `evaluate` decoding captions
    off the batch's tokens with np.asarray, or the clip metric reading the
    artifact the same way, raises on every rank at once. The artifacts and the
    batch come home through one collective every rank makes, so the score is
    over the whole global batch and both ranks agree on it.
    """
    reports = run_pool("validate", tmp_path, 2, fsdp_size=2, steps=1)

    assert [report["process_count"] for report in reports] == [2, 2]
    assert [report["step"] for report in reports] == [1, 1]
    # The run went on past no failed evaluation (a preview's failure leaves its grid undrawn).
    assert reports[0]["failed"] == [], reports[0]["failed"]
    # The tracker draws on process zero only, and what it drew is the whole
    # grid, not this rank's quarter of it.
    drawn, rest = reports[0]["drawn"], reports[1]["drawn"]
    assert rest == []
    assert [entry["type"] for entry in drawn] == ["ImageGrid"]
    assert drawn[0]["shape"][0] == 4
    assert drawn[0]["captions"] == worker.PROMPTS[:4]
    score = reports[0]["scores"]["val/clip_similarity"]
    assert np.isfinite(score)
    # A metric that reads the whole field sees the global batch, not the rows
    # this rank happens to hold.
    # The field is integers, so its sum is exact and its mean one division: the same number either way.
    assert reports[0]["scores"]["val/global_mean"] == float(worker.global_images().mean())

    single = run_worker("validate", tmp_path / "single.json", steps=1)
    assert single["scores"]["val/clip_similarity"] == pytest.approx(
        score, rel=PARITY["rtol"], abs=PARITY["atol"])


@pytest.mark.distributed
def test_a_pool_samples_rollouts_with_different_lengths_and_eos(tmp_path):
    """Two ranks own prompts of different lengths and stop at different steps.

    A shared padded shape and fixed decode trip count keep collectives in
    the same order despite different validity masks. Both ranks reach the
    rendezvous after sampling and after a peer rejects invalid input or a
    decoding component only it can describe, and over weights on no mesh
    each rank's input is its own.
    The sampled rows, lengths and likelihoods match a single process over
    the same prompts, and the update that follows moves the same parameters.
    """
    reports = run_pool("rollout", tmp_path, 2, fsdp_size=2, timeout=90)
    single = run_worker("rollout", tmp_path / "single.json", fsdp_size=1)

    assert [report["arrivals"] for report in reports] == [[0, 1], [0, 1]]
    # Every rank refuses each rank-local invalid input, both returning from it (the worker fails on one
    # accepted), by its category whatever its words: rank 1, whose input it is, as invalid (a token past
    # the model's table as `OutsideTable`), and rank 0 as its peer's failure.
    faults = ("token", "length", "key", "component")
    invalid = {**dict.fromkeys(faults, "ValueError"), "token": "OutsideTable"}
    assert [report["invalid_errors"] for report in reports] == [dict.fromkeys(faults, "PeerFailure"), invalid]
    # Over weights on no mesh, rank 1's zero prompt length is its own refusal
    # and rank 0 samples its rows without hearing of it.
    assert reports[0]["meshless"] == {"rows": 2 * len(reports[0]["prompt_lengths"])}
    assert reports[1]["meshless"] == {"refused": "ValueError"}
    assert all(report["sampled_seconds"] < 300 for report in reports)
    for report in reports:
        assert report["process_count"] == 2
        assert report["sharding"]["fully_addressable"] == [False]
        assert report["step"] == 1
    def completions(report):
        """Each completion's chain and columns, in rollout order: packing
        places chains per rank, so rows are compared through their chains."""
        index = np.asarray(report["session_index"])
        return [{name: np.asarray(report[name])[index == number]
                 for name in ("input_ids", "response_mask", "old_log_probs", "behavior_log_probs")}
                for number in range(int(index.max()) + 1)]

    pooled = completions(reports[0]) + completions(reports[1])
    expected = completions(single["single"])
    assert len(pooled) == len(expected)
    for mine, theirs in zip(pooled, expected, strict=True):
        np.testing.assert_array_equal(mine["input_ids"], theirs["input_ids"])
        np.testing.assert_array_equal(mine["response_mask"], theirs["response_mask"])
        for name in ("old_log_probs", "behavior_log_probs"):
            np.testing.assert_allclose(mine[name], theirs[name], rtol=1e-5, atol=1e-6)
    # The ranks stop at different steps and hold different prompt lengths.
    drawn = [int(completion["response_mask"].sum()) for completion in pooled]
    assert len(set(drawn)) > 1
    assert reports[0]["response_mask"] != reports[1]["response_mask"]
    assert sorted(set(reports[0]["prompt_lengths"])) != sorted(set(reports[1]["prompt_lengths"]))
    # Stochastic draws: each rank's rows are drawn with their global row keys,
    # so the pool reproduces the single process token for token.
    for name in ("drawn_tokens", "drawn_lengths"):
        assert reports[0][name] + reports[1][name] == single[name]
    for name in ("drawn_behavior", "drawn_raw"):
        np.testing.assert_allclose(reports[0][name] + reports[1][name], single[name],
                                   rtol=1e-5, atol=1e-6)
    assert any(value < 0 for row in single["drawn_behavior"] for value in row)
    # A task takes a resident global array without fetching it to the host;
    # each rank generates from its own rows exactly as the direct call does:
    # one generation program over the same rows, moved, not computed (row 3177).
    for report in reports:
        assert report["resident_addressable"] is False
        assert report["resident_tokens"] == report["direct_tokens"]
        np.testing.assert_array_equal(report["resident_behavior"], report["direct_behavior"])
    assert reports[0]["resident_tokens"] + reports[1]["resident_tokens"] == single["resident_tokens"]
    assert_same_parameters(dumped_params(tmp_path / "process0.json"),
                           dumped_params(tmp_path / "single.json"))


@attending("reference")

def request_rows(mesh_axes: list[str]) -> list[str]:
    """The axes a request's rows split over on a mesh of `mesh_axes`: every one but the sequence's and the
    stages', in the mesh's order."""
    from dew.mesh import SEQUENCE_AXIS, STAGE_AXIS

    return [axis for axis in mesh_axes if axis not in (SEQUENCE_AXIS, STAGE_AXIS)]

@pytest.mark.distributed
def test_the_front_door_answers_the_same_rows_on_a_pool(tmp_path):
    """Identical user code on one device and on a two-process pool: the run's
    weights land on the mesh under the trainer's layout, each rank hands in
    its own prompts, results stay row-sharded, and `host()` gives every rank
    the rows a single process draws for the same prompts."""
    from test_inference import make_lm_run, make_run

    make_run(tmp_path / "diffusion", encoder="char_table", checkpoint="char_table")
    make_lm_run(tmp_path / "lm")
    runs = {"run_dir": str(tmp_path / "diffusion"), "lm_dir": str(tmp_path / "lm")}
    reports = run_pool("inference_pipeline", tmp_path, 2, devices=2, fsdp_size=2, timeout=240, **runs)
    single = run_worker("inference_pipeline", tmp_path / "single.json", fsdp_size=1, devices=1, **runs)

    for report in reports:
        assert report["process_count"] == 2
        # Each request's rows split over every axis of its mesh but the sequence's and the stages'.
        assert report["image_axes"] == report["token_axes"] == [request_rows(report["mesh_axes"])]
        assert report["image_rows"] == report["rows"] == 3
        assert set(report["rejected"]) == {"prompts", "guidance", "steps", "row_count", "prepared",
                                           "prepared_rows", "request_kind", "prepared_key", "called_key",
                                           "budget", "served"}
        assert "fsdp" in report["parameter_axes"]
    assert single["image_rows"] == single["rows"] == 6
    np.testing.assert_allclose(
        reports[0]["images"] + reports[1]["images"], single["images"], atol=2e-5, rtol=2e-5
    )
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    assert reports[0]["text"] + reports[1]["text"] == single["text"]


@pytest.mark.distributed
def test_a_pool_refuses_what_its_processes_do_not_share_before_any_trains(tmp_path):
    """Each process opens its own stream over its own copy of the corpus, reads
    its batches on its own prefetch thread and lists the checkpoints itself.
    Where one process's corpus holds other records of the same length, under
    its own description or one name both copies share, or another count of
    them, where its first read fails, where its
    stream (one Dew does not know endless) runs out a step before its peers',
    where its batch lacks a field, where its share fails to open, as a run handed
    a state inside an update starts reading on or, at its cap already, saves its
    stream's start (row 19780), or as a cooldown branch opens it again (row 19842), or where its listing has
    not yet seen the
    newest checkpoint a resume reads, or its profiled step's exchanges fail to read, every process refuses
    with the cause,
    rather than one raising alone while its peers enter a step or a restore
    it never joins. Streams that run out at the same step on every process
    end the run there."""
    reports = run_pool("pool_refusals", tmp_path / "pool", 2, devices=4, timeout=300,
                       run_dir=str(tmp_path / "runs"))
    before = ("content", "named", "count", "first_read", "layout")
    # The steps the pool logged, which its first process's tracker hears.
    logged = reports[0]
    assert logged["same"]["steps"] == logged["saved"]["steps"] == [1, 2] and logged["ended"]["steps"] == [1]
    assert logged["eof"]["steps"] in ([], [1]) and all(logged[case]["steps"] == [] for case in before), logged
    differs = {"type": "PoolDiffers", "phase": "training data", "named": 1}
    for rank, report in enumerate(reports):
        # The controls train: one corpus, a saved run, and streams that run out together end there.
        assert all(report[case]["refused"] is None for case in ("same", "saved", "ended")), report
        assert report["latest"] == 2, report
        # What the processes hold apart, every process refuses before any step logs, by the agreement it
        # failed and the process that held otherwise: process 1 differs however its copy is described or
        # named; its read failed, which it refuses with its own error and process 0 with the rank that failed.
        assert all(report[case]["refused"] == differs for case in ("content", "named", "count")), report
        failed = {"type": "PeerFailure", "phase": "training read", "named": 1}
        own = {"type": "ValueError", "phase": None, "named": None}
        assert report["first_read"]["refused"] == (failed if rank == 0 else own), report
        for case, phase in (("handed", "handed stream start"), ("handed_on", "training stream open"),
                            ("cooled", "training stream reopen")):
            opening = {"type": "PeerFailure", "phase": phase, "named": 1}
            assert report[case]["refused"] == (opening if rank == 0 else own), (case, report)
        assert report["layout"]["refused"] == {"type": "PoolDiffers", "phase": "training batch layout",
                                               "named": 1}
        # A stream one process ends refuses where it ends, past the steps both read; a listing older than
        # the pool's newest checkpoint restores nothing.
        assert report["eof"]["refused"] == {"type": "StreamsEnded", "phase": "training read", "named": 1}
        # A share holding none, which borrowed a peer's first batch to declare its input, ends there alike.
        assert report["inferred"]["refused"] == report["eof"]["refused"], report
        # A profile window whose first process cannot read its step's exchanges reports nothing on any.
        unread = ({"type": "OSError", "phase": None, "named": None} if rank == 0 else
                  {"type": "PeerFailure", "phase": "profile exchanges", "named": 0})
        assert report["profiled"] == {"refused": unread, "reported": []}, report
        newest = {"type": "PoolDiffers", "phase": "newest checkpoint", "named": 1}
        assert report["stale"] == {"refused": newest, "restored": None}, report


@pytest.mark.distributed
def test_runs_average_across_a_pool_each_process_its_own_shards(tmp_path):
    """Two runs a pool trained, averaged in the pool onto its mesh with their leaves split over its
    fsdp axis, which no one process holds whole: every process's gathered mean is float64's mean of
    the two runs' weights rounded to fp32, read from their checkpoints in one process."""
    import jax

    from dew.checkpoints import Checkpoints

    corpus = document_corpus(tmp_path / "corpus", 24, length=7)
    # The fsdp axis spans both processes' devices, so a split leaf is half on each.
    reports = run_pool("averaged", tmp_path / "out", 2, script=AVERAGING, run_dir=tmp_path / "runs",
                       fsdp_size=MESH_DEVICES, tokens=corpus.train, seq_len=7)
    assert all(report["split"] for report in reports)
    trees = []
    for run in reports[0]["runs"]:
        with Checkpoints(run) as checkpoints:
            restored, _ = checkpoints.restore()
        # The live weights, as the pool averages them (ema=False).
        trees.append(restored["variables"])
    flat = [{jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf
             in jax.tree_util.tree_leaves_with_path(tree)} for tree in trees]
    for index in range(2):
        dumped = dumped_params(tmp_path / "out" / f"process{index}.json")
        assert set(dumped) == set(flat[0])
        for name, got in dumped.items():
            wide = (flat[0][name].astype(np.float64) + flat[1][name].astype(np.float64)) / 2
            np.testing.assert_array_equal(got, wide.astype(np.float32), err_msg=name)
