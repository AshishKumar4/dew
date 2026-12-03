"""Real processes, a real mesh across them, and runs that die mid-epoch.

Every other test in the suite simulates eight devices inside one process,
which is the one topology a bug on the process axis cannot show up in: a mesh
that stops at the local devices still covers every device, a pipeline that
shards by process still yields the whole dataset, and a checkpoint still has
one writer. These tests spawn processes that join a jax.distributed pool over a
loopback coordinator, and SIGKILL one mid-epoch so a resume has to prove
itself.

The pool runs on CPU with the simulated eight devices split among its
processes, so the global device count is the one the rest of the suite uses.
The processes join through `prepare_process` from the environment a launcher
leaves, so the production join and the rendezvous right after it are what
every pool test runs.
"""

import collections
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import jax.numpy as jnp
import multiprocess_worker as worker
import numpy as np
import pytest
from lane_environment import MESH_DEVICES
from interop_support import assert_same_stored_tensors, written_tensors
from model_support import attending
from pool_records import served_image
from process_support import (
    ProcessGroup,
    coordinator_port,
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
    worker_env as worker_env,
)
from test_whole_validation import POOLED
from token_support import Corpus, write_token_corpus

from dew._position import ENVELOPE
from dew.checkpoints import FROZEN_STORE

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


# The simulated mesh the rest of the suite runs on, split among the processes.
# tests/test_parallelism.py's tolerance for the same step on another topology.
PARITY = {"rtol": 2e-4, "atol": 2e-5}


# The preempted runs: nine steps, a checkpoint every three, killed two steps
# past the first one.
STEPS = 9
SAVE_EVERY = 3
BLOCK_AFTER = 5
RECORDS = worker.BATCH * 16
AVERAGING = Path(__file__).with_name("averaging_worker.py")
"""The worker of the pools that average runs."""
PROFILE_STOP = Path(__file__).with_name("profile_stop_worker.py")
"""The worker of the pools whose profile window one rank cannot stop."""
EXAMPLES_CLOCK = Path(__file__).with_name("examples_clock_worker.py")
"""The worker of the pools that run on the examples clock."""
SEARCHED_AGAIN = Path(__file__).with_name("searched_again_worker.py")
"""The worker of the pool whose plan, made before its state was placed, one process alone would search
again once placed."""
READ_ROUNDS = Path(__file__).with_name("read_rounds_worker.py")
"""The worker of the pool that counts the rounds a fit agrees its reads in."""
REPLICA_KEY = Path(__file__).with_name("replica_key_worker.py")
"""The worker of the pool that recovers a lost key from a replica."""
CLOCKED = 17
"""The examples a pool's run bounded in examples is bounded to: of ten records, seven read twice, and in
one global order a last global batch of one row, which one share holds and the other does not."""

LOG_WRITER = Path(__file__).with_name("log_writer_worker.py")
PREVIEW_REFUSAL = Path(__file__).with_name("preview_refusal_worker.py")
"""The worker of the pool whose tracker fails off the step loop."""


def dumped_params(out: Path, suffix: str = ".npz") -> dict:
    """The parameter leaves a worker wrote next to its report, or, at suffix ".update.npz", the
    per-parameter update its step took."""
    with np.load(out.with_suffix(suffix)) as dump:
        return {name: dump[name] for name in dump.files}


def relative_difference(left: dict, right: dict) -> float:
    """The largest disagreement over the scale of `right`.

    Gradients of different runs are compared this way, so a difference is
    read against the size of the gradient itself and not an absolute bound
    that a rate or a batch size would move.
    """
    scale = max(float(np.max(np.abs(leaf))) for leaf in right.values())
    return largest_difference(left, right) / scale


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
    assert set(left) == set(right), "the two runs do not even hold the same parameters"
    for name in left:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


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


@pytest.mark.distributed
def test_a_pool_agrees_a_steps_fit_on_each_processs_own_read_and_a_failed_read_ends_every_check(tmp_path):
    """Each process reads its own devices' headroom for a step over both processes' devices and the pool
    answers alike in the same round (`memory.step_fits`): the step fits where every process's holds, a
    process reading none holding, a refused compile none; and a process whose read fails ends every
    process's check with its error, its peer naming it, where its peer had waited in an exchange it never
    reached (row 8767: the read came before the agreement)."""
    script = Path(__file__).with_name("step_fits_worker.py")
    reports = run_pool("step_fits", tmp_path / "pool", 2, script=script)
    # Each: the pool's answer, whether this process's headroom holds, whether it read none.
    assert [[report[name] for name in ("roomy", "tight", "unread", "refused")] for report in reports] == [
        [[True, True, False], [False, True, False], [True, True, False], [False, True, False]],
        [[True, True, False], [False, False, False], [True, False, True], [False, False, True]]], reports
    assert [report["failed"] for report in reports] == [
        ["PeerFailure", "a step's fit", 1], ["RuntimeError", "the allocator's statistics could not be read"]]
    # The terms its fit admits by read within the same agreement (row 11712's review).
    assert [report["unanalysed"] for report in reports] == [
        ["PeerFailure", "a step's fit", 1],
        ["RuntimeError", "the executable's memory analysis could not be read"]]


@pytest.mark.distributed

def test_a_field_no_step_reads_stays_on_the_host_across_processes(tmp_path):
    """Each process places its share of the rows, so a batch as placed is
    bigger than as read; the read mask is found by the placed signature, and
    the step runs on the batch with its unread field left on the host."""
    for report in run_pool("reads", tmp_path / "out", 2):
        # The batch as read has a share of the rows, so its own signature names no mask.
        assert report["read_differs_from_placed"]
        assert report["unused_on_host"] and report["x_placed"]
        # A stand-in of the placed rows, which the executable checks and drops.
        assert report["unused_shape"] == [MESH_DEVICES]
        assert report["sum"] == 3 * MESH_DEVICES


def test_a_pool_whose_held_out_share_holds_a_token_past_its_table_refuses_on_every_rank(tmp_path):
    """A two-process fit whose held-out split holds a token past its model's 64-row table in one rank's
    share (multiprocess_worker.VOCAB) refuses on every rank, the rank holding it naming the token
    (`OutsideTable`) and its peer its failure, inside the agreement each batch's cover is: no rank waits on
    a peer that left."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    held = tokens.copy()
    held[61] = 100
    # Both stores of one tokenizer, of 101 ids, which a table of 64 rows does not hold.
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=101)
    corpus = write_token_corpus(tmp_path / "held", held, held, vocab_size=101)
    reports = run_pool("bounded_validation", tmp_path / "pool", 2, devices=1, tokens=train.train,
                       held_tokens=corpus.train, seq_len=4, timeout=300,
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    assert sorted(report["refused"] for report in reports) == ["OutsideTable", "PeerFailure"]


def test_a_real_token_budget_agrees_across_processes_after_logging_ticks(tmp_path):
    # The worker's model reads 64 rows (multiprocess_worker.VOCAB); the ramp's last target is the 65th id.
    corpus = token_corpus(tmp_path / "tokens", records=16, seq_len=4, rows=64)
    reports = run_pool("token_budget", tmp_path / "pool", 2, devices=1, tokens=corpus.train, seq_len=4)
    assert [report["step"] for report in reports] == [3, 3]
    assert [report["updates"] for report in reports] == [3, 3]
    assert [report["logged"] for report in reports] == [3, 0]


def clocked(directory: Path, processes: int, devices: int = 1, **flags) -> tuple:
    """The pool of `processes` processes of `devices` each training a run bounded to CLOCKED examples as
    `flags` set it (`examples_clock_worker.examples_clock`), as `run_pools` launches it beside others."""
    return ("examples_clock", directory, processes,
            {"script": EXAMPLES_CLOCK, "devices": devices, "examples": CLOCKED, **flags})


def clocked_pool(directory: Path, processes: int, devices: int = 1, **flags) -> list[dict]:
    """The `clocked` pool's reports, each process's."""
    return run_pools(clocked(directory, processes, devices, **flags))[0]


def assert_trained_once(reports: list[dict], *, clocked: bool = True) -> None:
    """A pooled run bounded to CLOCKED examples: it ended on every process at one step, and its steps
    trained exactly the examples its shares' streams deal them, id by id, each example's rows whole: seven
    of its ten records twice and the others once. On the examples clock (`clocked`), it ended with its
    bound consumed on every process, its clock the pool's (the examples its logs read rising to the
    bound); planned ahead, as a read in one global order is, it keeps no clock."""
    assert len({report["step"] for report in reports}) == 1
    if clocked:
        assert [report["consumed"] for report in reports] == [CLOCKED] * len(reports)
        logged = reports[0]["logged"]
        assert logged == sorted(logged) and logged[-1] == CLOCKED
    else:
        assert [report["consumed"] for report in reports] == [None] * len(reports)
    assert all(not report["logged"] for report in reports[1:])
    trained = {record: round(count, 4) for record, count in reports[0]["counts"].items()}
    assert trained == {record: round(count, 4) for record, count in reports[0]["dealt"].items()}
    assert sorted(trained.values()) == [1] * 3 + [2] * 7


def test_a_share_that_ran_out_counts_no_work_in_the_batch_it_steps_with():
    """A share whose stream ran out steps with its pool's batch emptied (`emptied`): no row real, none
    consuming an example, none counting a token, and none counting work, so train/flops and train/mfu
    count the rows that train, where the work its last batch counted was counted again each step it
    stepped emptied (row 4403)."""
    from dew.batch import VALID_ROWS
    from dew.training._fit import emptied
    from dew.training.model_flops import TOKENS, TRAINING_FLOPS, step_counts

    batch = {"x": np.ones((4, 2), np.float32), VALID_ROWS: np.ones(4, bool),
             TOKENS: np.full((4, 2), 3, np.uint32), TRAINING_FLOPS: np.full(4, 7.0, np.float32)}
    held = emptied(batch)
    counted = step_counts({name: jnp.asarray(held[name]) for name in (TOKENS, TRAINING_FLOPS)})
    assert float(counted[TRAINING_FLOPS]) == 0.0 and not np.asarray(counted[TOKENS]).any()


@pytest.mark.distributed
@pytest.mark.parametrize("refusing", [False, True])
@pytest.mark.parametrize("deal", ["records", "shards"])
def test_a_pools_rollout_drawing_further_on_the_examples_clock_ends_at_its_bound_and_resumes_as_it_ran(
        tmp_path, deal, refusing):
    """Two processes bounded to CLOCKED examples, each share reading its own, through a rollout that draws a
    batch past each step's (`--further`), each draw a pooled read (`FitRun.further`), every fifth record's
    rows refused or none: the pool ends at one step on both processes with its bound consumed once, its
    clock the pool's, the look-ahead for its streams' end read after the rollout's last draw and what that
    end leaves unconsumed credited to the pool's first row; paused at half its examples and resumed, it
    ends where the run that never paused does, to its parameters (row 3329)."""
    flags = {"deal": deal, "further": True, **({"refusing": True} if refusing else {})}
    # Run side by side, as neither reads the other's (`run_pools`).
    reports, paused = run_pools(clocked(tmp_path / "whole", 2, **flags),
                                clocked(tmp_path / "paused", 2, pause=0.5, **flags))
    assert len({report["step"] for report in reports}) == 1
    assert [report["consumed"] for report in reports] == [CLOCKED] * 2
    logged = reports[0]["logged"]
    assert logged == sorted(logged) and logged[-1] == CLOCKED
    assert [report["step"] for report in paused] == [report["step"] for report in reports]
    for index in range(2):
        assert_same_parameters(dumped_params(tmp_path / "paused" / f"process{index}.json"),
                               dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
@pytest.mark.parametrize("deal", ["order", "records", "shards"])
def test_a_pool_bounded_in_examples_trains_its_bound_once_however_its_read_deals_it(tmp_path, deal):
    """Two processes bounded to CLOCKED examples of ten records, read in one global order, as records each
    share reads its own of (an objective making one to three rows of each), or as physical shards of 3,
    3, 3 and 1 rows each share reads its own, where a pool once refused a bound in examples (row 2538).
    Dealt, the shares run out at steps apart, each reading on with a batch of the pool's emptied until
    both have, on the examples clock; in one order, the pool plans its steps as one process of two devices
    does and trains its batches, to its parameters. Either way it trains its bound once
    (`assert_trained_once`)."""
    # The pool and, read in one order, its one process of two devices side by side (`run_pools`).
    alone = [clocked(tmp_path / "alone", 1, devices=2, deal=deal)] if deal == "order" else []
    reports, *ran = run_pools(clocked(tmp_path / "pool", 2, deal=deal), *alone)
    assert_trained_once(reports, clocked=deal != "order")
    for one in ran:
        assert reports[0]["counts"] == one[0]["counts"]
        for index in range(2):
            assert_same_parameters(dumped_params(tmp_path / "pool" / f"process{index}.json"),
                                   dumped_params(tmp_path / "alone" / "process0.json"))


@pytest.mark.distributed
def test_a_pool_counting_its_passes_evaluates_at_their_ends_whichever_rank_prefetches_ahead(tmp_path):
    """A pool bounded in steps that counts its passes for its evaluation and checkpoints (`count_passes`),
    each share reading records of its own: its first rank prefetching eight batches deep, ahead of the
    pool's evaluation and checkpoint rounds, and its second one, behind them, then the other way round. Its
    clock is the pool's whichever rank runs ahead: it evaluates at the steps the pool prefetching one batch
    deep on both ranks does, each pass's end, and every rank saves the examples the whole pool consumed,
    as the pool's read round counts them on the loop's thread (`pooled_read`) whatever its prefetch runs
    ahead to."""
    # The level pool and each lagging one side by side, none reading another's (`run_pools`).
    level, *lagged = run_pools(("counted_passes", tmp_path / "level", 2, {"script": EXAMPLES_CLOCK}),
                               *(("counted_passes", tmp_path / f"lag{lagging}", 2,
                                  {"script": EXAMPLES_CLOCK, "lag": 8, "lag_rank": lagging})
                                 for lagging in (0, 1)))
    assert level[0]["pass"] == 10 and len(level[0]["evaluated"]) >= 2
    assert level[0]["consumed"] == level[1]["consumed"] is not None
    for reports in lagged:
        assert reports[0]["evaluated"] == level[0]["evaluated"]
        assert [report["consumed"] for report in reports] == [level[0]["consumed"]] * 2


@pytest.mark.distributed
def test_a_pool_whose_shares_two_processes_each_read_counts_each_share_once(tmp_path):
    """Four processes, two to each share of the data (a tensor axis across them, `DataPartition.readers`):
    each share's examples count once, by its first reader, so the run trains its bound once
    (`assert_trained_once`) and every process's clock is the pool's."""
    assert_trained_once(clocked_pool(tmp_path / "pool", 4, deal="records", tensor=2))


@pytest.mark.distributed
def test_a_pool_paused_inside_its_uneven_tail_resumes_to_the_run_that_never_paused(tmp_path):
    """A pool on the examples clock, its shares dealt records of their own, paused at 90% of its examples,
    where one share's stream ends steps before the other's, and resumed: a share that ran out reads none
    from its first read on, and steps with a batch of the pool's emptied, so the resumed run trains its
    bound once (`assert_trained_once`), to the parameters of the run that never paused, bit for bit."""
    paused, whole = run_pools(clocked(tmp_path / "paused", 2, deal="records", pause=0.9),
                              clocked(tmp_path / "whole", 2, deal="records"))
    assert_trained_once(paused)
    assert [report["step"] for report in paused] == [report["step"] for report in whole]
    assert paused[0]["counts"] == whole[0]["counts"]
    for index in range(2):
        assert_identical_parameters(dumped_params(tmp_path / "paused" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
def test_a_pools_cooldown_across_its_uneven_tail_reads_its_shares_as_its_run_does(tmp_path):
    """A pool on the examples clock whose cooldown branches from the step before its first share's stream
    ends to the step its last one's does, across the steps its shares end apart at: the branch's reads are
    the pool's (a share that ran out stepping emptied), so it runs to its end on every process and scores
    once, and the run reads on after it and trains its bound once (`assert_trained_once`). A pool planned
    in one order cools as one process of two devices does, to the bit."""
    reports, planned, alone = run_pools(
        clocked(tmp_path / "pool", 2, deal="records", cooldown=True),
        clocked(tmp_path / "planned", 2, deal="order", cooldown=True),
        clocked(tmp_path / "alone", 1, devices=2, deal="order", cooldown=True))
    assert max(reports[0]["batches"]) > min(reports[0]["batches"]), "the shares' streams end at one step"
    assert_trained_once(reports)
    assert len(reports[0]["cooled"]) == 1 and np.isfinite(reports[0]["cooled"]).all()
    # The same programs over the same rows, a sum of two devices' parts in either order: one SPMD program
    # over one two-device mesh, whichever processes hold its devices (row 3177).
    assert len(planned[0]["cooled"]) == 1 and planned[0]["cooled"] == alone[0]["cooled"]


@pytest.mark.distributed
def test_a_schedule_ends_its_stage_at_one_step_on_every_process(tmp_path):
    """The committed tokens a schedule's stage ends on are the pool's, summed over its processes, so
    two processes end the first stage at one step, the one a single process ends it at, and land on
    its parameters."""
    # Fifteen windows of four, whose tokens all stand in the model's vocabulary of 64.
    corpus = token_corpus(tmp_path / "tokens", records=15, seq_len=4)
    flags = {"tokens": corpus.train, "seq_len": 4, "steps": 6}
    pool, alone = run_pools(("schedule_fit", tmp_path / "pool", 2, flags),
                            ("schedule_fit", tmp_path / "alone", 1, flags))
    assert [report["step"] for report in pool + alone] == [6, 6, 6]
    ends = {tuple(report["stage_ends"]) for report in pool + alone}
    assert len(ends) == 1, ends
    (end,) = ends.pop()
    assert 0 < end < 6 * worker.BATCH
    for index in range(2):
        assert_same_parameters(dumped_params(tmp_path / "pool" / f"process{index}.json"),
                               dumped_params(tmp_path / "alone" / "process0.json"))


@attending("xla")
@pytest.mark.distributed
def test_a_decision_release_partitioned_over_a_pool_publishes_its_readout(tmp_path):
    """A slot release placed over two processes, its readout partitioned across them, publishes every
    tensor it saves: its readout gathered home to process 0 beside its backbone, written to
    safetensors as `SafetensorsReload` writes them and exported as `NCCLPush` sends them, the tensors
    the release saves and exports on one host."""
    from test_slot_sources import slot_release

    from dew.interop import Pretrained

    source, _ = slot_release(tmp_path, "head")
    reports = run_pool("decision_publish", tmp_path / "out", 2, release=source, run_dir=tmp_path / "served")
    assert [report["partitioned"] for report in reports] == [True, True]
    host = Pretrained.load(source, dtype="float32", on_host=True)
    host.save(tmp_path / "saved")
    assert_same_stored_tensors(written_tensors(tmp_path / "served"), written_tensors(tmp_path / "saved"))
    assert_same_stored_tensors(dumped_params(tmp_path / "out" / "process0.json"),
                               {name: np.asarray(value) for name, value in host.export().items()})


@pytest.mark.distributed
def test_a_pool_refuses_serving_from_one_processs_engine_before_it_compiles(tmp_path):
    """Over two processes, an engine over a scoring server whose weights span both is refused by name on
    every process before any program compiles (row 4361)."""
    reports = run_pool("served_refusals", tmp_path, 2, timeout=120,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    for report in reports:
        assert "an engine steps kinds of one process" in report["scoring"], report
        assert report["compiled"] == 0, report


@pytest.mark.distributed
def test_a_pool_draws_its_rollouts_ahead_from_one_server_it_steps_together(tmp_path):
    """A GRPO run over two processes whose rollouts are served (`RolloutScheduler.served`) draws them from
    one server over both processes' devices, which every process steps together on its run's own thread
    as each call admits its groups, with no engine thread, and reloads at each push (row 4279): both
    train three updates, each call admitting a group of every task, and a batch submitted a step ahead
    trails the trainer's weights by the third (a lag above 0)."""
    reports = run_pool("served_rollout", tmp_path, 2, timeout=300,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    for report in reports:
        assert report["step"] == 3 and report["pooled"] and report["engines"] == [], report
        assert report["groups"] == [4, 4, 4], report
        assert max(report["lags"]) > 0, report


@pytest.mark.distributed
def test_a_pooled_servers_step_failing_on_one_process_stops_it_on_every_one(tmp_path):
    """A served GRPO run over two processes whose server's step fails on one process alone fails on both,
    neither left waiting on a round the other never reads: the failing process raises its own error, the
    other hears it at the step's agreement (`PeerFailure`), and each server then refuses a draw as
    stopped (row 4279's review)."""
    reports = run_pool("served_step_failure", tmp_path, 2, timeout=300,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    assert reports[1]["raised"].startswith("RuntimeError: an injected step failure"), reports
    assert reports[0]["raised"].startswith("PeerFailure"), reports
    for report in reports:
        assert report["stopped"] is not None and "stopped" in report["stopped"], report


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
    """`spawn`, the rank's wall clock in its own time zone (`ZONES`)."""
    return spawn(mode, out, process_id=process_id, environment={"TZ": ZONES[process_id]}, **flags)


@pytest.fixture(scope="module")
def two_processes(tmp_path_factory):
    """The topology two real processes on one 4x2 mesh report, each its clock in its own zone."""
    return run_pool("topology", tmp_path_factory.mktemp("topology"), 2, fsdp_size=2, start=zoned)


# --------------------------------------------------------------------------
# The mesh across processes
# --------------------------------------------------------------------------

@pytest.mark.distributed
def test_the_mesh_covers_every_process_in_the_pool(two_processes):
    """A mesh that stopped at the local devices would train two models.

    MeshSpec.build takes jax.devices(), which inside a pool is every device of
    every process, so its axes have to multiply out to the global count and
    its devices have to come from every process. Nothing in a simulated
    single-process run can tell the two apart.
    """
    for index, report in enumerate(two_processes):
        assert report["process_index"] == index
        assert report["process_count"] == 2
        assert report["device_count"] == MESH_DEVICES
        assert report["local_device_count"] == MESH_DEVICES // 2
        assert report["mesh_shape"] == {"diloco": 1, "data": MESH_DEVICES // 2, "expert": 1, "fsdp": 2,
                                        "tensor": 1, "sequence": 1, "stage": 1}
        assert report["mesh_devices"] == MESH_DEVICES
        assert report["mesh_process_indices"] == [0, 1]


@pytest.mark.distributed
def test_a_plan_one_process_alone_would_search_again_once_placed_is_searched_again_by_every_one(tmp_path):
    """A fresh fit's plan made before its state is placed is searched again where the placed devices' room
    covers one of its misses: where process 0's do and process 1's do not (`searched_again_worker`), both
    search again and step one plan, the search's coordination rounds paired across them, where process 0
    searched alone and process 1 stepped the held plan: the processes' rounds crossed or hung (train 993's
    F1). Its premise first: the batch whole needs more than two microbatches by more than the state each
    process places, so process 1 is short of the whole by more than placing frees."""
    reports = run_pool("searched_again", tmp_path / "out", 2, script=SEARCHED_AGAIN, devices=1, timeout=900)
    assert reports[0]["delta"] > 0, reports[0]
    assert [report["searched_again"] for report in reports] == [True, True], reports
    assert reports[0]["plan"] == reports[1]["plan"] == [2, None], reports


@pytest.mark.distributed
def test_every_process_names_its_run_by_the_first_processs_clock(two_processes):
    """A run's default name holds its start time, and that name is the checkpoint directory every
    process writes into, so each process takes process 0's clock (`run_timestamp`): two processes
    whose own clocks read eleven hours apart, as hosts in other zones read theirs, name one run."""
    first, second = two_processes
    assert first["own_clock"] != second["own_clock"]
    assert first["run_timestamp"] == second["run_timestamp"]


@pytest.mark.distributed
def test_four_processes_build_the_same_mesh_as_two(tmp_path):
    """Two devices per process, four processes, one mesh over all eight."""
    reports = run_pool("topology", tmp_path, 4, fsdp_size=2, start=zoned)
    for index, report in enumerate(reports):
        assert report["process_index"] == index
        assert report["local_device_count"] == MESH_DEVICES // 4
        assert report["mesh_shape"] == {"diloco": 1, "data": MESH_DEVICES // 2, "expert": 1, "fsdp": 2,
                                        "tensor": 1, "sequence": 1, "stage": 1}
        assert report["mesh_process_indices"] == [0, 1, 2, 3]


@pytest.mark.distributed
def test_the_global_batch_is_the_union_of_the_process_slices(two_processes):
    """Each process hands shard_batch its own rows and gets the whole batch.

    The rows a process can address have to be the ones it contributed, and the
    two sets have to cover the global batch exactly once. A process that
    assembled the wrong slice would train on duplicated data and never say so.
    """
    slices = [report["local_rows"] for report in two_processes]
    for report in two_processes:
        assert report["batch_shape"] == [worker.BATCH, worker.RES, worker.RES, 3]
        assert report["addressable_shards"] == MESH_DEVICES // 2
    assert not set(slices[0]) & set(slices[1]), "both processes hold the same rows"
    assert sorted(slices[0] + slices[1]) == list(range(worker.BATCH))
    assert slices[0] == list(range(worker.BATCH // 2)), "process 0 did not get its own rows"


@pytest.mark.distributed
def test_process_placement_owns_its_reader_buffer(two_processes):
    for report in two_processes:
        assert not report["aliases_reader"]
        assert report["preserved_rows"] == report["local_rows"]


# --------------------------------------------------------------------------
# The data pipeline across processes
# --------------------------------------------------------------------------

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
    every evaluated objective once), and the first also scores `Perplexity`."""
    from test_whole_validation import EVALUATED, assert_every_record_once, assert_the_metric_over_every_record

    assert sorted(name for names in POOLED for name in names) == EVALUATED
    reports = run_pool("whole_validation", tmp_path / "out", 2, run_dir=tmp_path / "run", timeout=1800,
                       part=str(part))
    assert reports[0]["passes"] == reports[1]["passes"]
    assert sorted(reports[0]["passes"]) == sorted(POOLED[part])
    for name, report in reports[0]["passes"].items():
        assert_every_record_once(name, report)
    if part == 0:
        assert_the_metric_over_every_record(reports[0]["perplexity"])
        assert_the_metric_over_every_record(reports[0]["one"], 1)


@pytest.mark.distributed
def test_a_metric_reads_the_host_fields_of_every_process_share(tmp_path):
    """`tests/test_whole_validation.py`'s metric over host fields on a pool of two: each process
    reads its share of every batch, and the root's metric reads every record's name and its list of tags
    beside the label the objective produced for that record, each record once."""
    from test_whole_validation import RECORDS

    reports = run_pool("host_fields", tmp_path / "out", 2)
    seen = [tuple(read) for read in reports[0]["seen"]]
    assert sorted(seen, key=lambda read: read[2]) == [(f"record {index}", index % 3 + 1, index)
                                                      for index in range(RECORDS)]


# --------------------------------------------------------------------------
# The same step, on more processes
# --------------------------------------------------------------------------

@pytest.mark.distributed
def test_two_processes_train_the_step_one_process_trains(tmp_path):
    """Splitting the batch across processes must not change the arithmetic.

    Same seed, same global batch, same 4x2 mesh; only the number of processes
    holding it differs, and the reference is this process running the same
    twenty steps on all eight devices itself. Largest observed difference on
    CPU is 6.0e-8 for the losses and 6.3e-8 for the parameters, against a
    tolerance of rtol 2e-4 and atol 2e-5.
    """
    steps = 20
    pool = run_pool("steps", tmp_path / "pool", 2, fsdp_size=2, steps=steps,
                    name="pool", run_dir=tmp_path / "pool-run")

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


@pytest.mark.distributed
def test_the_layout_tools_step_reads_each_row_at_its_place_among_the_examples_on_two_processes(tmp_path):
    """The layout tool places one global batch on every process (`layout_parity.placed`) and marks it as
    `fit` would (`step_batch`): each row's place among the step's examples is its place in that batch
    on every process, as on its one-device reference, so a recording arm draws what the reference
    draws; marked as a share of the mesh's, process 1's rows took other places (row 3832's review)."""
    script = Path(__file__).with_name("layout_rows_worker.py")
    pool = run_pool("layout_rows", tmp_path / "pool", 2, script=script)
    for report in pool:
        assert report["rows"] == list(range(report["batch"])), report


POOLED_LAYOUTS = ("data4", "fsdp4", "replicas4", "replicas2_fsdp2")
"""The layouts whose sums cross hosts in the multi-host gang (tests/test_multihost.py), which runs each
once."""
POOLED_LAYOUT_SEEDS = 32
"""Their declared check-1 draws: `seeds_for` paired sized data4 and fsdp4 at 32 on four devices of one
host (armada, 11-06); a replica layout sums its rows across processes as data does."""


@pytest.mark.distributed
@pytest.mark.parametrize("model", ["dense", "moe"])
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
    assert [(row["layout"], row["status"]) for row in judged] == [(layout, "works") for layout in
                                                                     POOLED_LAYOUTS], judged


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
def test_a_local_saves_write_holds_no_array_it_was_handed_on_the_devices_while_it_is_pending(tmp_path):
    """An array and a typed key, each process holding one diagonal of a 2 x 2 mesh, saved asynchronously
    as the local tier writes them, each index a process holds once (`SubmeshArrays`' indexed write), its
    write held from landing: once the save returns and the arrays it was handed are dropped, none remains
    on either process's devices while the write is still pending, and once it lands each process reads its
    shards back as written, the key under its own implementation (row 12132: the write held every array
    it was handed until it landed, a save's own copies on the devices beside the state it copied)."""
    pool = run_pool("pending_local", tmp_path / "pool", 2, devices=2, local_dir=tmp_path / "local",
                    script=Path(__file__).with_name("stage_save_worker.py"))
    for report in pool:
        assert report["indexed"] == [True, True] and report["pending"], report
        assert report["before"] == 2 and report["remaining"] == 0, report
        assert report["held"] and report["key_held"] and report["key_impl"], report


@pytest.mark.distributed
def test_a_pipeline_whose_stages_are_each_one_processs_checkpoints_and_resumes(tmp_path):
    """A two-stage pipeline over two processes, each stage one process's devices alone: every process reads
    the finite check over leaves each placed on one process's devices alone, alike; the run checkpoints on
    its local tier and resumes from it, then from its persistent tier, each stage writing its own rows; and
    the persistent checkpoint, the plain per-layer one with its frozen scalar a layer, resumes in this one
    process on one stage (row 10780: each rank read each stage's finite flag, and Orbax refused each
    stage's rows as host-local)."""
    from test_stage_local import ADAM, decoder, stream, trainer

    from dew.checkpoints import Checkpoints
    from dew.training import MeshSpec

    pool = run_pool("stage_save", tmp_path / "pool", 2, devices=2, run_dir=tmp_path / "run",
                    local_dir=tmp_path / "local", script=Path(__file__).with_name("stage_save_worker.py"))
    assert [report["finite"] for report in pool] == [[True, False]] * 2, pool
    # A scalar on the second stage and a vector on the first, written and read back by the processes that
    # hold them, the other making each with no shard; a pmap's output on each process's own devices refused.
    assert [report["handled"] for report in pool] == [
        {"scalar": {"shape": [], "held": []}, "vector": {"shape": [4], "held": [[0.0, 1.0, 2.0, 3.0]]}},
        {"scalar": {"shape": [], "held": [3.5]}, "vector": {"shape": [4], "held": []}}], pool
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
def test_a_checkpoint_written_by_a_pool_restores_in_one_process(tmp_path):
    """Two processes write the shards of one checkpoint; one process reads it.

    A checkpoint is bytes, not arithmetic, so the restored parameters have
    to be equal, not close. The reading run also uses a different mesh, as a
    resume on smaller hardware does. The DiT's `constants` (its time
    embedding's frequencies) go to the store once (`FROZEN_STORE`).
    """
    pool = run_pool("steps", tmp_path / "pool", 2, fsdp_size=2, steps=4, save=True,
                    name="pool", run_dir=tmp_path / "written")
    written = worker.checkpoint_dir(tmp_path / "written", "pool")
    assert pool[0]["checkpoint_path"] == str(written)
    assert len(list((written / FROZEN_STORE).iterdir())) == 1

    restored = run_worker("steps", tmp_path / "restored.json", fsdp_size=1, steps=0,
                          save=True, name="pool", run_dir=tmp_path / "written")
    assert restored["restored_step"] == 4
    assert restored["sharding"]["specs"] == ["P()"], "a replicated run sharded something"
    assert largest_difference(dumped_params(tmp_path / "restored.json"),
                              dumped_params(tmp_path / "pool" / "process0.json")) == 0.0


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


@pytest.fixture(scope="module")
def pool_checkpoint(tmp_path_factory):
    """A three-step fit on two processes, saved with each one's data position."""
    directory = tmp_path_factory.mktemp("pool-checkpoint")
    reports = run_pool("fit", directory / "out", 2, name="pool", run_dir=directory / "run",
                       fsdp_size=2, steps=POOL_STEPS, records=RECORDS)
    for index, report in enumerate(reports):
        assert report["written_steps"] == [POOL_STEPS]
        assert shard_of(report["dataset_state"]) == index
    return {"checkpoints": worker.checkpoint_dir(directory / "run", "pool"),
            "reports": reports}


@pytest.mark.distributed
def test_a_pools_observer_holds_every_processs_parameters_whole_at_each_observed_step(tmp_path):
    """An observer on two processes of one device each, whose parameters fsdp splits between them:
    every process runs the call and holds each observed step's variables whole, copied home before
    the next step donates them, the same on both, and the last observation is the variables the
    fit returns."""
    reports = run_pool("fit", tmp_path / "out", 2, devices=1, name="observed", run_dir=tmp_path / "run",
                       fsdp_size=2, steps=4, records=RECORDS, observe_every=2)
    assert all(report["split_between_processes"] for report in reports)
    observed = [dict(np.load(tmp_path / "out" / f"process{index}.observed.npz")) for index in range(2)]
    assert sorted({name.partition("[")[0] for name in observed[0]}) == ["2", "4"]
    assert_identical_parameters(*observed)
    # The fit's own dump gathers each global leaf whole (`params_dict`).
    final = dumped_params(tmp_path / "out" / "process0.json")
    assert_identical_parameters({name.removeprefix("4"): leaf for name, leaf in observed[0].items()
                                 if name.startswith("4")}, final)
    assert any(not np.array_equal(observed[0][f"2{name}"], leaf) for name, leaf in final.items())


@pytest.mark.distributed
def test_a_pool_resumes_every_process_at_its_own_position(tmp_path, pool_checkpoint):
    """A checkpoint hands each process back the position that process wrote.

    The steps-mode checkpoint tests above never call fit, so they save no
    position and this could not show up there: a checkpoint holding one
    position, which orbax writes from process 0, hands process 0's shard to
    process 1, and grain refuses a sampler whose shard_index is not its own.
    Process 1 died at load and process 0 followed in its next collective.
    With one row per process the resumed pool has to land where a pool
    nobody stopped lands, at the same final position with the same
    parameters.
    """
    shared = {"fsdp_size": 2, "steps": 2 * POOL_STEPS, "records": RECORDS}
    resumed, whole = run_pools(
        ("fit", tmp_path / "resumed", 2, {"name": "pool", "run_dir": pool_checkpoint["checkpoints"].parent,
                                          **shared}),
        ("fit", tmp_path / "whole", 2, {"name": "whole", "run_dir": tmp_path / "whole-run", **shared}))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert report["restored_dataset_state"] == pool_checkpoint["reports"][index]["dataset_state"]
        assert shard_of(report["restored_dataset_state"]) == index
        assert report["step"] == 2 * POOL_STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.fixture(scope="module")
def elastic_checkpoint(tmp_path_factory):
    """A three-step fit on two processes over a compiled global order, saved."""
    directory = tmp_path_factory.mktemp("elastic-checkpoint")
    reports = run_pool("fit", directory / "out", 2, name="elastic", elastic=True,
                       run_dir=directory / "run", fsdp_size=1, steps=POOL_STEPS,
                       records=RECORDS)
    positions = {report["dataset_state"] for report in reports}
    assert len(positions) == 1, "the processes saved different global positions"
    saved = json.loads(positions.pop())[ENVELOPE]
    assert saved["records"] == POOL_STEPS * worker.BATCH
    return {"run_dir": directory / "run", "reports": reports, "out": directory / "out"}


@pytest.mark.distributed
@pytest.mark.parametrize("records", ["resident", "http"])
@pytest.mark.parametrize("processes", [1, 4])
def test_a_pool_position_resumes_on_another_process_count(tmp_path, request, records, processes):
    """Two processes save where the run's data stopped, and one process or
    four take it over, over records held in memory or fetched over HTTP by
    every process into one global order.

    Real processes, because a pool is where the position is gathered onto
    every host, written by orbax from process zero and read back by
    `read_position` against a process count that is not the one that wrote
    it. The resumed pool has to land on the parameters of a pool of its own
    size that nobody stopped: the global batches after the resume are the
    global batches that run trained on, and the loss is a mean over the
    step's rows, so which process holds which row cannot change them.
    """
    resident = records == "resident"
    saved = request.getfixturevalue("elastic_checkpoint" if resident else "online_checkpoint")
    directory = tmp_path / "resumed-run"
    shutil.copytree(saved["run_dir"], directory)
    flags = {"name": "elastic", "elastic": True} if resident else {
        "name": "online", "online": request.getfixturevalue("online_server"), "environment": ONLINE}
    flags |= {"fsdp_size": 1, "steps": 2 * POOL_STEPS, "records": RECORDS}

    resumed, whole = run_pools(("fit", tmp_path / "resumed", processes, {"run_dir": directory, **flags}),
                               ("fit", tmp_path / "whole", processes,
                                {"run_dir": tmp_path / "whole-run", **flags}))

    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert json.loads(report["restored_dataset_state"])[ENVELOPE]["records"] == (
            POOL_STEPS * worker.BATCH)
        assert report["step"] == 2 * POOL_STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_same_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                               dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
def test_a_pool_that_mounts_its_records_at_different_paths_resumes_where_it_stopped(tmp_path):
    """Two processes read one file of records, each at its own path, into one global order: the
    positions they save name one place in it, their bytes apart in the paths alone, so the pool resumes
    from them and lands where the pool nobody stopped does."""
    mounts = tmp_path / "mounts"
    for index in range(2):
        (mounts / f"process{index}").mkdir(parents=True)
    written = mounts / "process0" / "records.jsonl"
    written.write_text("".join(json.dumps({"id": index}) + "\n" for index in range(RECORDS)))
    shutil.copy2(written, mounts / "process1" / "records.jsonl")

    def flags(run_dir: Path, steps: int) -> dict:
        return {"name": "mounted", "mounts": str(mounts), "fsdp_size": 1, "records": RECORDS,
                "run_dir": run_dir, "steps": steps}

    run_pool("fit", tmp_path / "saved", 2, **flags(tmp_path / "run", POOL_STEPS))
    resumed, _ = run_pools(("fit", tmp_path / "resumed", 2, flags(tmp_path / "run", 2 * POOL_STEPS)),
                           ("fit", tmp_path / "whole", 2, flags(tmp_path / "whole-run", 2 * POOL_STEPS)))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert report["step"] == 2 * POOL_STEPS
        assert_same_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                               dumped_params(tmp_path / "whole" / f"process{index}.json"))


def served(request) -> None:
    """A pool's server: each record's url answered with its image (`pool_records.served_image`), a pure
    function of the path, so processes that fetch at once read what one would."""
    body = served_image(int(request.path.strip("/")))
    request.send_response(200)
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)


ONLINE = {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
"""The workers reach the parent's server directly, past any proxy their environment names."""


@pytest.mark.distributed
def test_processes_fetch_disjoint_shares_of_one_online_order(tmp_path):
    """Two processes each fetch their own share of one pass of a shuffled catalog over HTTP, to its end:
    their shares cover the corpus once, and the server answers each url once, so neither fetched a
    record of the other's share."""
    answered, lock = collections.Counter(), threading.Lock()

    def counted(request) -> None:
        with lock:
            answered[request.path] += 1
        served(request)

    with serving(counted) as address:
        reports = run_pool("online_data", tmp_path / "out", 2, online=address, records=RECORDS,
                           environment=ONLINE)
    shards = [report["records"] for report in reports]
    assert not set(shards[0]) & set(shards[1]), "both processes read the same record"
    assert sorted(shards[0] + shards[1]) == list(range(RECORDS))
    assert answered == {f"/{index}": 1 for index in range(RECORDS)}


@pytest.mark.distributed
def test_a_pool_whose_processes_fetched_other_records_is_refused_before_it_trains(tmp_path,
                                                                                online_checkpoint):
    """Every process of a memory read fetches the whole catalog itself. A fetch that fails for now on
    one of them (the first GET of a url answered 503) leaves that process holding other accepted
    records, and the pool is refused before any process trains, rather than cutting its shares from
    two different orders."""
    asked, lock = set(), threading.Lock()

    def flaky(request) -> None:
        with lock:
            first = request.path == "/5" and request.path not in asked
            asked.add(request.path)
        if not first:
            served(request)
            return
        request.send_response(503)
        request.send_header("Content-Length", "0")
        request.end_headers()

    with serving(flaky) as address:
        reports = run_pool("fit", tmp_path / "out", 2, name="online", online=address, refusal=True,
                           observe_every=1, run_dir=tmp_path / "run", fsdp_size=1, steps=POOL_STEPS,
                           records=RECORDS, environment=ONLINE)
    # The same pool over a server that answers every url trains (`online_checkpoint`); this one
    # observed no step and saved none.
    assert [(report["refused"], report["observed"], report["written_steps"]) for report in reports] == [
        ("PoolDiffers", [], [])] * 2


@pytest.fixture(scope="module")
def online_server():
    with serving(served) as address:
        yield address


def online_run(directory: Path, address: str, *, shared: bool) -> dict:
    """`elastic_checkpoint`'s fit over the same records fetched from the pool's server, saved: every
    process fetching the whole catalog as a memory read does, one global order, or each its own
    share (`shared`)."""
    reports = run_pool("fit", directory / "out", 2, name="online", online=address, shared=shared or None,
                       run_dir=directory / "run", fsdp_size=1, steps=POOL_STEPS, records=RECORDS,
                       environment=ONLINE)
    return {"run_dir": directory / "run", "out": directory / "out", "reports": reports}


@pytest.fixture(scope="module")
def online_checkpoint(tmp_path_factory, online_server):
    saved = online_run(tmp_path_factory.mktemp("online-checkpoint"), online_server, shared=False)
    positions = {report["dataset_state"] for report in saved["reports"]}
    assert len(positions) == 1, "the processes saved different global positions"
    assert json.loads(positions.pop())[ENVELOPE]["records"] == POOL_STEPS * worker.BATCH
    return saved


@pytest.mark.distributed
def test_an_online_pool_trains_on_what_its_records_hold(online_checkpoint, elastic_checkpoint):
    """Records every process fetches over HTTP train the pool as the same records held in memory do:
    the same global batches in the same steps, to the same parameters bit for bit."""
    for index in range(2):
        assert_identical_parameters(dumped_params(online_checkpoint["out"] / f"process{index}.json"),
                                    dumped_params(elastic_checkpoint["out"] / f"process{index}.json"))


@pytest.mark.distributed
def test_a_pool_fetching_its_shares_online_resumes_where_it_stopped(tmp_path, online_server):
    """A pool whose processes each fetch their own share over HTTP saves each share's position and
    resumes on the same processes where it stopped: the resumed pool lands where the pool nobody
    stopped does, on its parameters bit for bit."""
    saved = online_run(tmp_path / "saved", online_server, shared=True)
    flags = {"name": "online", "online": online_server, "shared": True, "fsdp_size": 1,
             "steps": 2 * POOL_STEPS, "records": RECORDS, "environment": ONLINE}
    resumed, whole = run_pools(("fit", tmp_path / "resumed", 2, {"run_dir": saved["run_dir"], **flags}),
                               ("fit", tmp_path / "whole", 2, {"run_dir": tmp_path / "whole-run", **flags}))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert report["step"] == 2 * POOL_STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


def replicated_flags(run_dir: Path, steps: int) -> dict:
    """A fit over a filtered stream read elastically (`Pipeline.elastic`): every process reads the
    order one reads, and keeps its rows."""
    return {"name": "replicated", "replicated": True, "run_dir": run_dir, "fsdp_size": 1, "steps": steps,
            "records": RECORDS}


@pytest.fixture(scope="module")
def replicated_checkpoint(tmp_path_factory):
    """Two processes' elastic fit over a filtered stream, saved after `POOL_STEPS` steps."""
    from dew._position import REPLICATED

    directory = tmp_path_factory.mktemp("replicated-checkpoint")
    reports = run_pool("fit", directory / "out", 2, **replicated_flags(directory / "run", POOL_STEPS))
    positions = {report["dataset_state"] for report in reports}
    assert len(positions) == 1, "the processes saved different elastic positions"
    assert REPLICATED in json.loads(positions.pop())
    return directory / "run"


@pytest.mark.distributed
@pytest.mark.parametrize("processes", [1, 4])
def test_an_elastic_filtered_stream_resumes_on_another_process_count(tmp_path, replicated_checkpoint,
                                                                      processes):
    """A filtered stream read per share resumes only on the shares that saved it. Read elastically,
    the position two processes saved is every process's, and one process or four resume from it:
    they land where a pool of their own size that nobody stopped lands, its data position and its
    parameters, since both read the batches one process reads."""
    directory = tmp_path / "resumed-run"
    shutil.copytree(replicated_checkpoint, directory)
    resumed, whole = run_pools(
        ("fit", tmp_path / "resumed", processes, replicated_flags(directory, 2 * POOL_STEPS)),
        ("fit", tmp_path / "whole", processes, replicated_flags(tmp_path / "whole-run", 2 * POOL_STEPS)))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert report["step"] == 2 * POOL_STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_same_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                               dumped_params(tmp_path / "whole" / f"process{index}.json"))


PACKED_SEQ_LEN = 15


@pytest.fixture(scope="module")
def packed_checkpoint(tmp_path_factory):
    """A three-step fit on two processes over the packed training stream."""
    directory = tmp_path_factory.mktemp("packed-checkpoint")
    corpus = document_corpus(directory / "corpus", 48, length=PACKED_SEQ_LEN)
    reports = run_pool("packed_fit", directory / "out", 2, name="packed",
                       run_dir=directory / "run", fsdp_size=1, steps=POOL_STEPS,
                       tokens=corpus.train, seq_len=PACKED_SEQ_LEN)
    positions = {report["dataset_state"] for report in reports}
    assert len(positions) == 1, "the processes saved different global positions"
    saved = json.loads(positions.pop())[ENVELOPE]
    assert saved["records"] == POOL_STEPS * worker.BATCH
    # The token store states its documents' lengths, so the run reads it through a plan over the
    # whole store (`PackedSource`), and no Pack stage is left to run per share.
    from dew.data import presets
    from dew.data.analysis import _promoted
    from dew.data.packing import PackedSource
    from dew.data.pipeline import Pack
    from dew.data.sources.tokens import TokenFiles

    train = TokenFiles(corpus.train).pipe(presets.lm, None, seq_len=PACKED_SEQ_LEN, batch=None,
                                          pack="first-fit")
    read = _promoted(train)
    assert isinstance(read.source, PackedSource) and isinstance(read.source.plan.pack, Pack)
    assert not any(isinstance(stage, Pack) for stage in read.stages)
    return {"run_dir": directory / "run", "corpus": corpus, "reports": reports}


@pytest.mark.distributed
@pytest.mark.shared_setup("packed_checkpoint")
@pytest.mark.parametrize("processes", [1, 4])
def test_a_packed_pool_position_resumes_on_another_process_count(tmp_path,
                                                                 packed_checkpoint,
                                                                 processes):
    """The packed corpus is the case a resume used to refuse.

    Its windows are planned over the whole corpus ahead of the shard, so
    global batch k is the same windows at any process count, and the count
    two processes saved is where one process or four carry on. What is
    compared is the windows themselves, step by step, against a run of the
    resumed size that nobody stopped, and the parameters they trained.
    """
    directory = tmp_path / "resumed-run"
    shutil.copytree(packed_checkpoint["run_dir"], directory)
    flags = {"name": "packed", "fsdp_size": 1, "steps": 2 * POOL_STEPS,
             "tokens": packed_checkpoint["corpus"].train, "seq_len": PACKED_SEQ_LEN}

    resumed, whole = run_pools(
        ("packed_fit", tmp_path / "resumed", processes, {"run_dir": directory, **flags}),
        ("packed_fit", tmp_path / "whole", processes, {"run_dir": tmp_path / "whole-run", **flags}))

    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS
        assert json.loads(report["restored_dataset_state"])[ENVELOPE]["records"] == (
            POOL_STEPS * worker.BATCH)
        assert report["step"] == 2 * POOL_STEPS
        assert report["windows"] == whole[index]["windows"][POOL_STEPS:], (
            "the resumed run read other windows than the run nobody stopped")
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_same_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                               dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
@pytest.mark.shared_setup("packed_checkpoint")
def test_a_packed_pool_reads_the_windows_one_process_reads(tmp_path, packed_checkpoint):
    """The same claim without a checkpoint in it: the union of the windows a
    pool reads at a step, the checkpointed pool's (`packed_checkpoint`, the same
    fit), is the step one process reads, row for row."""
    flags = {"name": "packed", "fsdp_size": 1, "steps": POOL_STEPS,
             "tokens": packed_checkpoint["corpus"].train, "seq_len": PACKED_SEQ_LEN}
    single = run_worker("packed_fit", tmp_path / "single.json", devices=MESH_DEVICES,
                        run_dir=tmp_path / "single-run", **flags)
    pool = packed_checkpoint["reports"]

    for step in range(POOL_STEPS):
        rows = [row for held in zip(*(report["windows"][step] for report in pool), strict=True)
                for row in held]
        assert rows == single["windows"][step], f"step {step} read other windows"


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


def told(pool: list[tuple[subprocess.Popen, Path]], timeout: float = 600) -> list[int]:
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
    iterator = iter(worker.indexed_loader(RECORDS))
    iterator.set_state(position.encode())
    return worker.batch_records(next(iterator))


@pytest.fixture(scope="module")
def whole_run(tmp_path_factory):
    """One nine-step run that nothing interrupts, as the yardstick."""
    directory = tmp_path_factory.mktemp("whole")
    out = directory / "whole.json"
    report = run_worker("fit", out, **fit_flags(directory / "run", name="whole"))
    assert report["step"] == STEPS
    return {**report, "params": dumped_params(out)}


@pytest.mark.slow
def test_a_killed_run_resumes_on_the_batch_after_its_checkpoint(tmp_path, whole_run):
    """A preempted run redoes the work it never checkpointed, and no more.

    The killed process trained five steps and had committed three, so the
    resume has to open on the fourth batch, not on the sixth (the two steps
    whose work was never saved) and not on the first. It then has to land on
    the parameters of the run nobody killed, bit for bit.
    """
    run_dir = tmp_path / "run"
    checkpoints = worker.checkpoint_dir(run_dir, "preempt")
    blocked = channel(tmp_path / "blocked")
    killed = spawn("fit", tmp_path / "killed.json",
                   **fit_flags(run_dir, block_after=BLOCK_AFTER, notify=blocked))
    [handed] = told([(killed, blocked)])

    assert killed.returncode == -signal.SIGKILL, "the run was not preempted"
    assert handed == BLOCK_AFTER, "the run did not get past its checkpoint"
    assert committed_steps(checkpoints) == [SAVE_EVERY], "the kill was not mid-epoch"

    resumed = run_worker("fit", tmp_path / "resumed.json", **fit_flags(run_dir))
    position = resumed["restored_dataset_state"]
    assert position is not None, "the checkpoint carries no position for the data pipeline"
    assert resumed["restored_step"] == SAVE_EVERY
    assert json.loads(position)["last_seen_indices"] == {
        "0": SAVE_EVERY * worker.BATCH - 1}, "the checkpoint holds the wrong position"
    assert first_batch_after(position) == list(
        range(SAVE_EVERY * worker.BATCH, (SAVE_EVERY + 1) * worker.BATCH))

    assert resumed["step"] == STEPS
    # Same final position means the same batches were consumed overall, in the
    # same order, with the two uncommitted ones redone, not skipped.
    assert resumed["dataset_state"] == whole_run["dataset_state"]
    assert_identical_parameters(dumped_params(tmp_path / "resumed.json"), whole_run["params"])


@pytest.mark.slow
def test_two_preemptions_in_one_epoch_still_land_where_the_whole_run_did(tmp_path, whole_run):
    """Resuming a resume has to work: a rerun into the run's own directory
    continues from the last step that landed, so two kills and two resumes
    still end where the run nobody killed ended.
    """
    run_dir = tmp_path / "run"
    checkpoints = worker.checkpoint_dir(run_dir, "preempt")

    blocked = channel(tmp_path / "blocked-first")
    first = spawn("fit", tmp_path / "first.json",
                  **fit_flags(run_dir, block_after=BLOCK_AFTER, notify=blocked))
    told([(first, blocked)])
    assert first.returncode == -signal.SIGKILL
    assert committed(checkpoints, SAVE_EVERY).exists()

    # The second window: three more steps, a checkpoint at six, killed again.
    blocked = channel(tmp_path / "blocked-second")
    second = spawn("fit", tmp_path / "second.json",
                   **fit_flags(run_dir, block_after=SAVE_EVERY, notify=blocked))
    told([(second, blocked)])
    assert second.returncode == -signal.SIGKILL
    assert committed_steps(checkpoints)[-1] == 2 * SAVE_EVERY, "the run was not killed mid-epoch"

    third = run_worker("fit", tmp_path / "third.json", **fit_flags(run_dir))
    assert third["step"] == STEPS
    assert third["dataset_state"] == whole_run["dataset_state"]
    assert_identical_parameters(dumped_params(tmp_path / "third.json"), whole_run["params"])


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


@pytest.fixture(scope="module")
def killed_local_pool(tmp_path_factory):
    """The killed pool run: two processes, both SIGKILLed once every process
    has committed local step eight, with persistent steps three and six."""
    directory = tmp_path_factory.mktemp("killed-local")
    channels = [channel(directory / f"blocked{index}") for index in range(2)]
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (directory / "killed").mkdir()
    pool = [spawn("fit", directory / "killed" / f"process{index}.json", processes=2,
                  process_id=index, coordinator=coordinator,
                  **local_flags(directory, block_after=LOCAL_KILL_AFTER, notify=path))
            for index, path in enumerate(channels)]
    handed = told(list(zip(pool, channels, strict=True)))
    assert all(process.returncode == -signal.SIGKILL for process in pool)
    assert handed == [LOCAL_KILL_AFTER] * 2
    # Each process waited on its writes before it told: local step eight on each, persistent six.
    assert all(local_committed(directory, index, LOCAL_KILL_AFTER).exists() for index in range(2))
    assert committed(worker.checkpoint_dir(directory / "run", "local"), 2 * SAVE_EVERY).exists()
    return directory


def persistent_bytes(checkpoints: Path) -> dict[str, bytes]:
    return {str(path.relative_to(checkpoints)): path.read_bytes()
            for path in sorted(checkpoints.rglob("*")) if path.is_file()}


@pytest.mark.distributed
def test_every_process_writes_its_own_local_checkpoint_every_n_steps(tmp_path):
    """A pool run to the end: every process holds exactly the newest local
    step under a directory of its own, the persistent directory holds the
    persistent cadence and nothing of the local one."""
    directory = tmp_path
    reports = run_pool("fit", directory / "out", 2, **local_flags(directory))
    for index, report in enumerate(reports):
        assert report["step"] == STEPS
        assert report["local_path"] == str(directory / "local" / f"process{index}")
        # Steps 2, 4, 6 and 8 were written; one is kept.
        assert report["local_steps"] == [LAST_LOCAL_STEP]
        assert local_committed(directory, index, LAST_LOCAL_STEP).exists()
        assert report["written_steps"] == [SAVE_EVERY, 2 * SAVE_EVERY, STEPS]
    assert committed_steps(worker.checkpoint_dir(directory / "run", "local")) == [
        SAVE_EVERY, 2 * SAVE_EVERY, STEPS]


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["local_made", "local_made_lost"], ids=["held", "lost"])
def test_a_pools_local_step_restores_into_a_template_holding_an_array_it_never_wrote(tmp_path, mode):
    """A local step restores onto the placement it was written with, each process its own shards of it,
    and a template's array the step lacks, which the template holds made (a scheduled solver's horizons,
    of a step written before a state held them), is kept as made wherever it lies: the step reads none
    of it (row 5628: it was refused as placed as None, a current resume of every scheduled run). So too
    where process 1 lost its copy (the data axis across the processes, so process 0 holds a replica of its
    shards): its written leaves come from process 0's, its made array is its own."""
    reports = run_pool(mode, tmp_path / "out", 2, name="made", run_dir=tmp_path / "run", fsdp_size=2,
                       local_dir=tmp_path / "local")
    for report in reports:
        assert report == {"refused": None, "made": [0.0, 1.0, 2.0], "as_written": True}, report


PACKED_CHECKPOINT = Path(__file__).with_name("packed_checkpoint_worker.py")


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["local_packed", "local_packed_lost"], ids=["held", "lost"])
def test_a_pools_local_step_restores_its_packed_matrices_and_refuses_a_foreign_form(tmp_path, mode):
    """A pool's train state holding a frozen quantized collection (a bfloat16 window and an NVFP4 matrix,
    each placed whole on the run's mesh) saved on the local tier alone at steps 1 and 2 and restored into
    its template: each packed matrix its type, its form and every shard as written on every process, where
    process 1 lost its local copy too (its matrices read from process 0's replica); the same step 2 with
    its window under another encoder's form is refused by every process, each holding its digest, as it
    reads it, where a control run's step 2 of the same matrices reads (row 13742; train 1431's review: the
    refusal and its control differ in the digest alone)."""
    reports = run_pool(mode, tmp_path / "out", 2, script=PACKED_CHECKPOINT, run_dir=tmp_path / "run",
                       fsdp_size=2, local_dir=tmp_path / "local")
    read = {"window": True, "nvfp4": True}
    for report in reports:
        assert report == {"read": read, "control": read, "first": read,
                          "foreign": {"type": "ValueError", "phase": None, "named": None}}, report


@pytest.mark.distributed
def test_a_pipelines_stage_saves_and_restores_packed_matrices_its_other_rank_holds_none_of(tmp_path):
    """A two-stage pipeline whose stages are each one process's devices, its frozen quantized collection on
    the second stage's devices alone (process 0 holding no shard of its matrices or of their digests), saved
    as a pipeline's rows held apart and restored into its template: each matrix as written where it is
    held; a step whose window is under another encoder's form is refused on both processes, process 1 by
    its digest's check and process 0, holding none of it, by the pool's agreement (row 13742)."""
    reports = run_pool("stage_packed", tmp_path / "out", 2, script=PACKED_CHECKPOINT, devices=2,
                       run_dir=tmp_path / "run")
    assert [report["holds"] for report in reports] == [False, True], reports
    assert [report["read"] for report in reports] == [{"window": True, "nvfp4": True}] * 2, reports
    assert [report["foreign"] for report in reports] == [
        {"type": "PeerFailure", "phase": "packed forms", "named": 1},
        {"type": "ValueError", "phase": None, "named": None}], reports


@pytest.mark.distributed
def test_a_local_save_that_fails_in_the_background_ends_the_pool(tmp_path):
    """A process whose local checkpoint fails in orbax's background thread
    (its tmp directory not made, as FileExistsError left one on a CI shard on
    2026-10-05; here a file stands where its local directory was) raises at
    its next save, and the pool ends with it, rather than the two processes
    waiting for ever in barriers the other will not reach: that shard's pool
    hung until its 600 s timeout."""
    directory = tmp_path
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (directory / "out").mkdir()
    pool = [spawn("fit", directory / "out" / f"process{index}.json", processes=2, process_id=index,
                  coordinator=coordinator, **local_flags(directory), fail_local_save=LOCAL_EVERY * 2)
            for index in range(2)]
    outputs = []
    for process in pool:
        try:
            outputs.append(output(process, 120))
        except subprocess.TimeoutExpired as late:
            raise stuck(pool, "end after a failed local save") from late
    assert pool[1].returncode != 0 and "NotADirectoryError" in outputs[1], outputs[1][-4000:]
    assert pool[0].returncode != 0, outputs[0][-4000:]


@pytest.mark.distributed
def test_a_killed_pool_resumes_from_the_newer_local_checkpoint(tmp_path, killed_local_pool):
    """The resume reads local step eight on every process, not persistent
    step six, opens on the ninth batch, leaves the persistent checkpoints
    byte for byte as they were, and lands on the parameters of the run
    nobody killed."""
    directory = tmp_path / "killed"
    shutil.copytree(killed_local_pool, directory)
    persistent = worker.checkpoint_dir(directory / "run", "local")
    assert committed_steps(persistent) == [SAVE_EVERY, 2 * SAVE_EVERY]
    before = persistent_bytes(persistent)
    whole, resumed = run_pools(("fit", tmp_path / "whole", 2, local_flags(tmp_path / "whole-run")),
                               ("fit", tmp_path / "resumed", 2, local_flags(directory)))

    for index, report in enumerate(resumed):
        assert report["restored_step"] == LOCAL_KILL_AFTER
        assert report["restored_from"] == str(directory / "local" / f"process{index}")
        position = report["restored_dataset_state"]
        assert shard_of(position) == index
        # Eight batches of this process's shard, half the batch each, were
        # consumed when local step eight was written; grain strides the
        # sampler's index over the processes, so the last one seen is the
        # 32nd of this process's stride.
        assert json.loads(position)["last_seen_indices"] == {
            "0": (LOCAL_KILL_AFTER * worker.BATCH // 2 - 1) * 2 + index}
        assert report["step"] == STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))
    # The resume added its final step and touched nothing that was there.
    after = persistent_bytes(persistent)
    assert committed_steps(persistent) == [SAVE_EVERY, 2 * SAVE_EVERY, STEPS]
    assert {name: after[name] for name in before} == before


@pytest.mark.distributed
def test_a_process_that_lost_its_local_copy_recovers_it_from_a_replica(tmp_path, killed_local_pool):
    """Process 1's local directory is gone, as a replaced host's is. Its shards each have a copy on
    process 0 (the data axis runs across the two processes, fsdp within each), so the pool still
    resumes from local step eight, not persistent step six: process 0 from its own disk, process 1
    from process 0's copy over the mesh. Both land on the data position and the parameters of the
    run nobody killed, byte for byte."""
    directory = tmp_path / "lost"
    shutil.copytree(killed_local_pool, directory)
    shutil.rmtree(directory / "local" / "process1")
    whole, resumed = run_pools(("fit", tmp_path / "whole", 2, local_flags(tmp_path / "whole-run")),
                               ("fit", tmp_path / "resumed", 2, local_flags(directory)))

    assert [report["restored_step"] for report in resumed] == [LOCAL_KILL_AFTER] * 2
    assert resumed[0]["restored_from"] == str(directory / "local" / "process0")
    assert resumed[1]["restored_from"] == f"{directory / 'local' / 'process0'} (a replica)"
    for index, report in enumerate(resumed):
        assert shard_of(report["restored_dataset_state"]) == index
        assert report["step"] == STEPS
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


def test_a_replicas_holder_whose_read_fails_ends_every_process_of_the_resume(tmp_path, killed_local_pool):
    """Process 1 lost its local step and process 0, which holds its replica, cannot read that step's
    metadata (a disk that went bad): the holder's read fails on every process of the resume, each ending
    with an error, none left waiting for an answer it never sends (row 12175: the peer waited for ever,
    `Stuck`)."""
    directory = tmp_path / "unreadable"
    shutil.copytree(killed_local_pool, directory)
    shutil.rmtree(directory / "local" / "process1")
    step = local_committed(directory, 0, LOCAL_KILL_AFTER).parent
    for written in [*step.rglob("_CHECKPOINT_METADATA"), *step.rglob("_METADATA")]:
        written.write_text("not a checkpoint's metadata")
    reports = run_pool("fit_refused", tmp_path / "resumed", 2, timeout=240, **local_flags(directory))
    raised = [report["raised"] for report in reports]
    assert raised[0] not in (None, "PeerFailure") and raised[1] == "PeerFailure", raised


@pytest.fixture(scope="module")
def killed_split_pool(tmp_path_factory):
    """The killed pool run of `killed_local_pool` with fsdp over every device of the pool, so each
    process holds half of each sharded variable, and its local step half the state, of which the other
    holds no copy."""
    directory = tmp_path_factory.mktemp("killed-split")
    channels = [channel(directory / f"blocked{index}") for index in range(2)]
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (directory / "killed").mkdir()
    pool = [spawn("fit", directory / "killed" / f"process{index}.json", processes=2,
                  process_id=index, coordinator=coordinator,
                  **local_flags(directory, fsdp_size=MESH_DEVICES, block_after=LOCAL_KILL_AFTER, notify=path))
            for index, path in enumerate(channels)]
    handed = told(list(zip(pool, channels, strict=True)))
    assert all(process.returncode == -signal.SIGKILL for process in pool)
    assert handed == [LOCAL_KILL_AFTER] * 2
    assert all(local_committed(directory, index, LOCAL_KILL_AFTER).exists() for index in range(2))
    return directory


@pytest.mark.distributed
def test_a_survivors_newer_local_step_gives_way_to_the_one_its_resumed_pool_writes(tmp_path,
                                                                                   killed_split_pool):
    """Where each process holds half the state, no survivor holds a lost process's shards, so a pool
    missing one process's local step resumes, every process, from persistent step six. Process 0's
    local step eight, from the run the kill cut short, gives way to the one the resumed run writes,
    which Orbax refuses to write beside it, and the pool lands on the data position and parameters of
    the run nobody killed (row 5219)."""
    directory = tmp_path / "killed"
    shutil.copytree(killed_split_pool, directory)
    shutil.rmtree(directory / "local" / "process1")
    flags = {"fsdp_size": MESH_DEVICES}
    whole, resumed = run_pools(("fit", tmp_path / "whole", 2, local_flags(tmp_path / "whole-run", **flags)),
                               ("fit", tmp_path / "resumed", 2, local_flags(directory, **flags)))

    for index, report in enumerate(resumed):
        assert report["split_between_processes"]
        assert report["restored_step"] == 2 * SAVE_EVERY
        assert report["step"] == STEPS
        assert report["local_steps"] == [LAST_LOCAL_STEP]
        assert report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
def test_a_process_that_lost_its_copy_of_a_key_of_another_implementation_recovers_it(tmp_path):
    """A key whose implementation is not the default (`rbg`, four words where threefry's has two) is
    recovered from a replica as every other leaf is: the process that lost it holds zeros in its own
    implementation's words, from a concrete key's template and from a shape's (`_zeros`), and receives
    the holder's words, which draw what the key draws."""
    for report in run_pool("replica_key", tmp_path / "pool", 2, script=REPLICA_KEY):
        assert report["zeros"] == [[4], [4]]
        for name in ("key", "shape"):
            assert report[name] == report["expected"]


@pytest.mark.distributed
def test_a_local_step_on_two_meshes_is_recovered_on_each_from_a_replica(tmp_path):
    """Two leaves the pool replicates, each on its own mesh of the same devices: the local step's record holds
    a grid a mesh, the holders cover both, and the process that lost its copy receives each leaf's values
    over its own mesh (row 10814; `replica_key_worker.replica_grids`)."""
    for report in run_pool("replica_grids", tmp_path / "pool", 2, devices=2, script=REPLICA_KEY):
        assert report["grids"] == 2 and report["covered"] is True, report
        assert report["recovered"] == report["expected"], report


@pytest.mark.distributed
def test_a_pool_whose_first_process_cannot_mark_a_shared_directory_fails_on_every_process(tmp_path):
    """Process 0's mark of a directory the pool asks whether it shares (`seen_by_every_process`) that it
    cannot write fails on every process, process 0 with its own error and its peer with the agreement's,
    none left waiting for the mark (row 12176: the peer waited for ever)."""
    reports = run_pool("shared_mark_refused", tmp_path / "pool", 2, script=REPLICA_KEY, timeout=120)
    assert [report["raised"] for report in reports] == ["NotADirectoryError", "PeerFailure"], reports


@pytest.mark.distributed
def test_a_complex_leaf_a_process_lost_is_recovered_bit_for_bit_from_a_replica(tmp_path):
    """A complex leaf the pool replicates, which the process that lost its copy receives from its replica's
    holder, its real and imaginary parts each as their words, bit for bit (row 12177;
    `replica_key_worker.replica_complex`)."""
    for report in run_pool("replica_complex", tmp_path / "pool", 2, script=REPLICA_KEY):
        assert report["bits"] == report["expected"], report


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
def test_the_readers_of_one_share_score_and_pack_one_synchronous_rollout(tmp_path):
    """`tensor` across two processes, both reading the one share, a stochastic reward drawing
    differently on each: the first reader alone scores, and both hand the step the rows, advantages
    and likelihoods it packed, the reward run once a share."""
    first, second = run_pool("replicated_rollout", tmp_path, 2, timeout=120, devices=1)
    assert first["partition"] == {"count": 1, "readers": 2}
    assert first["rewarded"][0] > 0 and first["rewarded"][1] == 0
    for name, rows in first["handed"].items():
        np.testing.assert_array_equal(rows[1], rows[0], err_msg=name)
    assert second["handed"] == first["handed"]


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


@pytest.mark.distributed
def test_a_pool_agrees_one_validity_schema_when_only_some_ranks_padded(tmp_path):
    """Validity is optional and rank-local, and the pool has to agree on it.

    Process zero's prompts and token rows fill their width, so its host
    producer omits the field; process one's are padded and carry it. Both
    assembly seams have to hand every rank the same tree: generation agrees
    the schema before it digests the request, and placement materializes the
    field before it assembles the batch. The run then has to be the run with
    the mask spelled out on every row: the same draws, and the same gradient.

    The step is plain unclipped SGD, so each parameter's update is the rate
    times its gradient and comparing updates compares gradient magnitudes.
    Adam's first step would divide them away and pass on a wrong gradient.
    Observed on CPU: the largest update is 1.85e-02, the pool sits 1.6e-06 of
    that from the explicit-mask reference (parameters 3.0e-08 apart), and the
    same batch with no validity anywhere, which counts the padded targets,
    sits 3.4e-01 away. That last number is why the comparison means
    something, and the loss shows why it has to be the gradient: masked
    4.419333 against unmasked 4.421612, three digits apart.

    Without the agreement this fails in generation with "generation input
    shapes and sampling must agree across processes", which is also how
    test_a_pool_samples_rollouts_with_different_lengths_and_eos fails, since
    `PolicyCollector` omits validity for a rank whose prompts are whole. With
    generation agreed but placement left alone, a rank dies inside the step
    and the coordination service takes the pool down with it.
    """
    reports = run_pool("mixed_validity", tmp_path / "pool", 2, fsdp_size=2, timeout=180)
    single = run_worker("mixed_validity", tmp_path / "single.json", fsdp_size=2,
                        explicit=True)

    # The producers really did disagree, and the seams really did agree, on one layout: each rank's
    # validity laid out as its rows' coordinates (ledger 1122).
    assert reports[0]["local_fields"] == [] and reports[1]["local_fields"] == ["attention_mask"]
    assert [report["agreed_fields"] for report in reports] == [["coordinates"]] * 2
    assert [report["placed_fields"] for report in reports] == [["coordinates"]] * 2
    assert reports[0]["agreed_all_true"] is True and reports[1]["agreed_all_true"] is False
    assert reports[0]["batch_sharding"]["fully_addressable"] == [False]

    # The pool is the explicit-mask reference: the same draws and the same step.
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    np.testing.assert_allclose(reports[0]["raw_log_probs"] + reports[1]["raw_log_probs"],
                               single["raw_log_probs"], rtol=1e-5, atol=1e-6)
    assert reports[0]["loss"] == reports[1]["loss"], "the processes disagreed with each other"
    assert single["loss"] == pytest.approx(reports[0]["loss"], rel=PARITY["rtol"], abs=PARITY["atol"])
    assert_same_parameters(dumped_params(tmp_path / "pool" / "process0.json"),
                           dumped_params(tmp_path / "single.json"))

    # The gradient itself, normalized by its own scale.
    pooled = dumped_params(tmp_path / "pool" / "process0.json", ".update.npz")
    reference = dumped_params(tmp_path / "single.json", ".update.npz")
    scale = max(float(np.max(np.abs(leaf))) for leaf in reference.values())
    # The single run's own record of the scale it dumped.
    assert scale == single["update_scale"] and scale > 1e-3
    assert relative_difference(pooled, reference) < 1e-4

    # A step that ignored validity is a different gradient, so the comparison
    # above is sensitive to the term the field controls.
    import jax.numpy as jnp

    from dew.nn.inputs import ModelInputs

    unmasked = worker.mixed_validity_step(
        worker.mixed_validity_trainer(2),
        {"text": ModelInputs(jnp.asarray(worker.token_batch()))})["update"]
    assert relative_difference(unmasked, reference) > 1e-2


@pytest.mark.distributed
def test_a_pool_trains_a_hybrid_split_over_the_sequence(tmp_path):
    """Two processes of one device each train a hybrid decoder's Mamba-2 and attention layers split
    over the sequence, each half of every sequence on another process: the pool fills validity on
    both, so the Mamba-2 layers take their padded-row path under the sequence axis, its halo and state
    crossing the processes (tests/test_mamba2.py holds that path's output and gradients to the unsplit
    layer's by check 1), and the processes report one finite loss and a finite, real update."""
    worker_script = Path(__file__).with_name("sequence_worker.py")
    reports = run_pool("sequence_hybrid", tmp_path / "pool", 2, script=worker_script, devices=1, fsdp_size=1,
                       timeout=180)
    assert [report["sequence_processes"] for report in reports] == [[[0, 1]]] * 2
    # Each rank's validity laid out as its rows' coordinates, one layout (ledger 1122).
    assert [report["placed_fields"] for report in reports] == [["coordinates"]] * 2
    assert reports[0]["loss"] == reports[1]["loss"], "the processes disagreed with each other"
    assert np.isfinite(reports[0]["loss"]) and np.isfinite(reports[0]["update_scale"])
    assert reports[0]["update_scale"] > 0


@pytest.mark.distributed
def test_a_pool_decides_its_frozen_fp8_sites_on_process_zero(tmp_path):
    """The frozen FP8 sites decide which kernels a rank's train state holds
    packed, so process 0 decides them for the pool: on CPUs it refuses for
    want of FP8 tensor cores and its peer hears of it at the agreement,
    deciding nothing itself. A tree that lacks a site on process 1 alone is
    refused there and heard of on process 0, and both pass the next
    agreement."""
    reports = run_pool("fp8_sites", tmp_path / "pool", 2, timeout=180)
    unsupported = [report["unsupported"] for report in reports]
    assert unsupported[0].startswith("ValueError") and "no FP8 tensor cores" in unsupported[0]
    assert unsupported[1].startswith("PeerFailure")
    missing = [report["missing"] for report in reports]
    assert missing[0].startswith("PeerFailure")
    assert missing[1].startswith("ValueError") and "frozen FP8 site narrow" in missing[1]
    assert [report["after"] for report in reports] == [True, True]


@attending("reference")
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
        requests = "P(('diloco', 'data', 'expert', 'fsdp', 'tensor'),)"
        assert report["image_spec"] == report["token_spec"] == requests
        assert report["image_rows"] == report["rows"] == 3
        assert set(report["rejected"]) == {"prompts", "guidance", "steps", "row_count",
                                           "prepared", "prepared_rows", "request_kind", "budget"}
        assert any("fsdp" in spec for spec in report["parameter_specs"])
    assert single["image_rows"] == single["rows"] == 6
    np.testing.assert_allclose(
        reports[0]["images"] + reports[1]["images"], single["images"], atol=2e-5, rtol=2e-5
    )
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    assert reports[0]["text"] + reports[1]["text"] == single["text"]


@pytest.mark.distributed
def test_a_pool_draws_every_prompts_continuations_on_the_process_that_asked(tmp_path):
    """Three continuations of each prompt over two processes against one
    process drawing the same global batch. Each rank reads back its own
    prompts' continuations in prompt order, the padded prompt row it placed
    for the mesh contributes none of them, and a rank asking for a different
    number of continuations is refused on both ranks rather than issuing a
    decode collective the peer never enters.
    """
    reports = run_pool("continuations", tmp_path, 2, devices=2, fsdp_size=2, timeout=240)
    single = run_worker("continuations", tmp_path / "single.json", fsdp_size=1, devices=1)

    for report in reports:
        assert report["process_count"] == 2
        assert report["spec"] == "P(('diloco', 'data', 'expert', 'fsdp', 'tensor'),)"
        # Four placed prompt rows per process, three of them real, times three
        # continuations: the padded prompt's group stays out of the result.
        assert report["global_rows"] == 24 and report["rows"] == 9
        assert len(report["tokens"]) == 9
        assert len(report["rejected"]) == 1 and "agree across processes" in report["rejected"][0]
    # Each rank's rows fold from its own root by global row index (row 13493).
    import jax

    for rank, report in enumerate(reports):
        root = jax.random.key(100 + rank)
        expected = [jax.random.key_data(jax.random.fold_in(root, rank * report["rows_each"] + row)).tolist()
                    for row in range(report["rows_each"])]
        assert report["row_keys"] == expected, rank
    assert single["rows"] == 18 and single["global_rows"] == 18
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    assert reports[0]["lengths"] + reports[1]["lengths"] == single["lengths"]
    assert reports[0]["terminated"] + reports[1]["terminated"] == single["terminated"]
    np.testing.assert_allclose(reports[0]["behavior"] + reports[1]["behavior"],
                               single["behavior"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(reports[0]["raw"] + reports[1]["raw"], single["raw"], rtol=1e-5, atol=1e-6)
    for report in reports:
        assert report["canvas_rejected"] and report["canvas_rows"] == 4
    assert [report["canvas_alone"] for report in reports] == [1, 2]
    for name in ("canvas_tokens", "canvas_lengths", "canvas_steps"):
        assert reports[0][name] + reports[1][name] == single[name]


@pytest.mark.distributed
def test_a_pool_draws_a_jepa_artifact(tmp_path):
    """A tracker attached to a real pool run gets a complete artifact.

    The render path transfers with numpy on process zero, so a representation
    still sharded across the pool would raise there, and a renderer that
    gathered it from that one process would wedge the pool in a collective the
    others never enter. What process zero draws covers the global batch.
    """
    reports = run_pool("tracked", tmp_path, 2, fsdp_size=2, steps=1)

    assert [report["step"] for report in reports] == [1, 1]
    assert reports[1]["drawn"] == []
    drawn = reports[0]["drawn"]
    assert [entry["type"] for entry in drawn] == ["Representations"]
    assert drawn[0]["rendered"] is True
    assert drawn[0]["features"][0] == worker.BATCH
    assert drawn[0]["std"] > 0.0


@pytest.mark.distributed
def test_evaluation_coordinates_root_consumers_keys_and_host_failures(tmp_path):
    reports = run_pool("evaluation_contract", tmp_path, 2)
    first, second = (report["results"] for report in reports)
    for event in ("normal", "repeat", "untracked", "preview_only", "uneven"):
        assert first[event]["scores"] == second[event]["scores"]
    assert first["normal"]["scores"]["val/mean"] == first["repeat"]["scores"]["val/mean"]
    assert first["normal"]["scores"]["val/mean"] == first["untracked"]["scores"]["val/mean"]
    # Reports come in rank order (`run_pool`).
    for rank, report in enumerate(reports):
        events = report["results"]["normal"]["events"]
        scoring = [key for kind, key in events if kind == "score"]
        preview = [key for kind, key in events if kind == "preview"]
        assert len(scoring) == 2 and scoring[0] != scoring[1]
        assert len(preview) == 1 and preview[0] not in scoring
        assert report["results"]["preview_only"]["events"][0][0] == "preview"
        assert len(report["results"]["preview_only"]["events"]) == 1
        assert report["results"]["preview_only"]["scores"]["evaluation/counts/val/coordinated_batches"] == 1
        assert report["results"]["preview_only"]["scores"]["evaluation/counts/val/records"] == 8
        # Process 0 holds one batch and process 1 two: process 0 covers the
        # second with its first's rows marked repeats, so the pass reads all 12.
        assert report["results"]["uneven"]["scores"]["evaluation/counts/val/coordinated_batches"] == 2
        # Each injected failure keeps its category on the rank it was injected on, which raises it noted;
        # its peer raises the agreement's own refusal of it (row 4506).
        for phase, injected, at in (("metric", "InjectedValueError", 0), ("preview", "InjectedValueError", 0),
                                    ("finalize", "InjectedValueError", 0), ("log", "InjectedValueError", 0),
                                    ("render", "InjectedValueError", 0), ("construct", "InjectedOSError", 1),
                                    ("next", "InjectedOSError", 1)):
            failed = report["results"][phase]
            # The injected failure itself on its own rank; the agreement's refusal, or a peer's, on the other.
            allowed = {(injected, True)} if rank == at else {("RuntimeError", False), ("PeerFailure", False)}
            assert (failed["error"], failed["own"]) in allowed, (phase, report)
            if phase != "construct":
                assert phase in report["closed"]
        assert report["results"]["empty"] == {"scores": {}, "events": []}
        assert report["results"]["no_consumer"] == {"scores": {}, "events": []}
        assert "no_consumer" not in report["closed"]
        assert report["results"]["normal"]["scores"]["evaluation/counts/val/records"] == 16
        assert report["results"]["uneven"]["scores"]["evaluation/counts/val/records"] == 12
        for invalid in ("mismatch", "duplicates"):
            assert "error" in report["results"][invalid]
            assert report["results"][invalid]["events"] == []
        # A resource rank 0 deleted fails there, as the deleted array's own error, and its peer by the
        # agreement; a gather plan the ranks differ on is refused on every rank, each its own refusal.
        for failure in ("deleted_first", "deleted_later", "deleted_batch", "deleted_preview"):
            failed = report["results"][failure]
            allowed = ((("RuntimeError", True),) if rank == 0
                       else (("RuntimeError", False), ("PeerFailure", False)))
            assert (failed["error"], failed["own"]) in allowed, (failure, report)
            assert failure in report["closed"]
        assert report["results"]["mismatched_plan"]["error"] == "PoolDiffers", report


@pytest.mark.distributed
def test_a_tracker_failing_off_the_step_loop_stops_both_processes_at_one_tick(tmp_path):
    """Rank 0's tracker fails writing its second log, which its writer does off the step loop (row 2313):
    both processes end with rank 0's error, the peer through the agreement, having run the same steps,
    as the loop agrees on each write's outcome at a tick every process reaches alike, never on the
    writer's threads. Which tick that is depends on when the writer runs, so the steps run are the
    processes' agreement, not a count."""
    reports = run_pool("training_log_failure", tmp_path, 2, script=LOG_WRITER)
    # Rank 0 raises its tracker's own error; its peer, the agreement's report of it.
    assert [report["error"] for report in reports] == ["ValueError", "PeerFailure"], reports
    assert reports[0]["steps"] == reports[1]["steps"], reports


@pytest.mark.distributed
@pytest.mark.parametrize("axis", ["stage", "sequence"])
def test_evaluation_counts_rows_once_across_replicated_process_axes(tmp_path, axis):
    reports = run_pool("evaluation_replicas", tmp_path, 2, devices=1, name=axis)
    assert reports[0]["measured"] == reports[1]["measured"]
    for report in reports:
        assert report["measured"]["val/count"] == 3
        assert report["measured"]["evaluation/counts/val/records"] == 3
        assert report["no_consumer"] == {}


@pytest.mark.distributed
def test_a_pass_only_root_is_asked_to_keep_runs_alike_on_every_rank(tmp_path):
    """Process 0 alone is asked to keep a pass's decisions, which scores no metric: both ranks score
    every batch and end, with root's loss, and root writes each batch's file."""
    first, second = run_pool("evaluation_kept", tmp_path / "out", 2, run_dir=tmp_path / "run")
    assert first["scores"] == second["scores"] and "val/loss" in first["scores"]
    assert first["written"] == second["written"] == ["val-00000.npz", "val-00001.npz"]


@pytest.mark.distributed
def test_ranks_whose_clocks_differ_evaluate_at_roots(tmp_path):
    """Rank 1's step and schedule step run ahead of rank 0's. Both report
    root's step and event identity, and a diffusion validation loss, which
    draws its noise from the event key, scores as one process at root's
    clocks scores it, to the pool's reduction order."""
    reports = run_pool("evaluation_clocks", tmp_path, 2, devices=1)
    alone = run_pool("evaluation_clocks", tmp_path / "alone", 1, devices=2)[0]
    assert reports[0] == reports[1], reports
    assert (reports[0]["step"], reports[0]["event"]) == (alone["step"], alone["event"]) == (5, alone["event"])
    assert reports[0]["scores"] == pytest.approx(alone["scores"], rel=1e-5), (reports, alone)


@pytest.mark.distributed
def test_composite_rejection_and_partial_restart_agree_across_processes(tmp_path):
    pool = run_pool("training_contract", tmp_path / "pool", 2, devices=1,
                    run_dir=str(tmp_path / "pool-state"))
    single = run_worker("training_contract", tmp_path / "single.json", devices=2,
                        run_dir=str(tmp_path / "single-state"))
    for report in [*pool, single]:
        assert report["flags"] == [[True, True], [True, False], [True, True], [True, True]]
        # The rejected second attempt drops its window, the first with it: the last two make the update.
        assert report["clocks"] == [4, 2, 1]
        assert report["resumed_equal"]
        assert report["scale"] == 65536.
    for report in pool:
        for want, got in zip(single["state"], report["state"], strict=True):
            np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


@pytest.mark.distributed
def test_a_pool_serves_a_prefix_run_as_one_process_and_refuses_a_short_prompt_together(tmp_path):
    """A prefix run's task over a request two processes each hold a share of, as one global array, answers
    the rows one process answers: each prompt's blocks are made of the process's own rows inside the
    request's agreed check. A prompt too short for the prefix in one rank's share alone is refused on both
    ranks, neither left waiting on its peer's agreement."""
    worker_script = Path(__file__).with_name("prefix_worker.py")
    reports = run_pool("prefix_generation", tmp_path / "pool", 2, script=worker_script, devices=2,
                       fsdp_size=2, timeout=240)
    single = run_worker("prefix_generation", tmp_path / "single.json", script=worker_script, fsdp_size=1,
                        devices=1)

    assert [report["refused"] for report in reports] == [True, True] and single["refused"]
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    assert reports[0]["lengths"] + reports[1]["lengths"] == single["lengths"]


@pytest.mark.distributed
def test_a_pool_agrees_on_its_decoding_components_or_refuses_the_request(tmp_path):
    """Two processes resolving the same chain answer the same rows as one, and
    a rank whose components differ only in their values is refused on both
    ranks rather than issuing a decode collective its peer never enters.

    The disagreements keep every shape and dtype identical: one rank bans a
    different token, one names a different function, one suppresses a
    different token, one function by one name reads a global set apart, and one
    mapping holds the same pairs in another order (row 12171: a name and its
    cells, a mapping sorted). A pool comparing only the schema would accept them
    and run two different policies without saying so.
    """
    reports = run_pool("decoding_components", tmp_path, 2, devices=2, fsdp_size=2, timeout=240)
    single = run_worker("decoding_components", tmp_path / "single.json", fsdp_size=1, devices=1)

    for rank, report in enumerate(reports):
        assert report["rows"] == 3
        assert report["refused"] == ["criterion payload", "transform identity", "transform payload",
                                     "transform globals", "transform mapping order"]
        # A chain both ranks agreed on, undefined on rank 1's rows alone,
        # is refused on both; weights on no mesh answer each rank's own
        # request of its own size as one process answers it.
        assert "without a distribution" in report["undefined"], report["undefined"]
        assert report["independent"] == {str(rank): single["independent"][str(rank)]}
    assert reports[0]["tokens"] + reports[1]["tokens"] == single["tokens"]
    assert reports[0]["lengths"] + reports[1]["lengths"] == single["lengths"]
    np.testing.assert_allclose(reports[0]["behavior"] + reports[1]["behavior"],
                               single["behavior"], rtol=1e-5, atol=1e-6)
    # A search and a speculative block both run ragged rows over the pool: a
    # criterion ends some rows early while their peers keep going, and each
    # rank still answers exactly what one process answers for its own rows.
    for name in ("beam_tokens", "beam_lengths", "draft_tokens", "draft_lengths"):
        assert reports[0][name] + reports[1][name] == single[name], name
    assert len(set(single["draft_lengths"])) > 1, "the rows did not end raggedly"
    assert len(single["beam_tokens"]) == 2 * len(single["draft_tokens"])


@pytest.mark.distributed
def test_masked_task_preserves_pool_rows_and_coordinates_invalid_requests(tmp_path):
    deadline = 180
    reports = run_pool("masked_generation", tmp_path / "pool", 2,
                       devices=2, fsdp_size=2, timeout=deadline)
    out = tmp_path / "single.json"
    single = report_of(spawn("masked_generation", out, devices=1, fsdp_size=1), out, timeout=deadline)
    assert reports[0]["valid_lengths"] == [4, 4, 4]
    assert reports[1]["valid_lengths"] == [2, 3, 1]
    for report in reports:
        assert report["rows"] == 6
        assert report["refused"] == ["token_type_ids", "steps"]
    assert [report["alone_width"] for report in reports] == [3 + 4, 4 + 4]
    for name in ("tokens", "lengths", "terminated", "decoder_steps"):
        assert reports[0][name] + reports[1][name] == single[name], name


@pytest.mark.distributed
def test_a_profile_window_that_fails_on_one_rank_fails_the_pool_together(tmp_path):
    """A capture that cannot start on one rank must not leave its peer's open.

    Rank 0's scheduled directory is a file, so its start fails while rank 1's
    already began. Both have to report the profiling-start failure and reach
    the barrier after it rather than hang in a collective. The capture's
    export reads XProf, the optional profile extra, as installed."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    reports = run_pool("profile_failure", tmp_path / "pool", 2,
                       devices=2, timeout=120, steps=4,
                       profile_dir=str(tmp_path / "pool" / "trace"))
    assert "profiling window start" in reports[0]["failed"]
    assert "NotADirectoryError" in reports[0]["failed"]
    assert "profiling window start" in reports[1]["failed"]
    assert all(report["recovered"] == 2 for report in reports)

@pytest.mark.distributed
def test_a_profile_window_that_one_rank_cannot_stop_still_waits_for_its_peers_exports(tmp_path):
    """Rank 0 cannot write its trace as the window stops, while rank 1's stop starts its export: the pool
    fails the stop together, and each rank's cleanup waits for the exports it started, so rank 1's export
    has written its manifest and none runs on as the fit returns (row 2767's review)."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    reports = run_pool("profile_stop_failure", tmp_path / "pool", 2, script=PROFILE_STOP, devices=2,
                       timeout=300, steps=4, profile_dir=str(tmp_path / "pool" / "trace"))
    assert all("profile stop" in (report["failed"] or "") for report in reports), reports
    assert reports[1]["manifests"] == 1
    assert all(report["recovered"] == 2 for report in reports)


@pytest.mark.distributed
def test_a_pools_reads_after_its_first_agree_nothing_where_no_share_can_run_out_alone(tmp_path):
    """A pool agrees a read of its training stream after the first only where its shares may run out
    apart: over a finite global order, which every share runs out of at the same read, over arrays
    handed whole, over a Grain map dataset handed to read without end, and in a cooldown branch of an
    endless order, a run of twice the steps takes no round more than the shorter one (a read agreed
    at each step, as every one of these was, takes one a step: 1.4 ms on two loopback processes, 38 ms
    on eight containers, docs/performance.md)."""
    reports = run_pool("read_rounds", tmp_path / "rounds", 2, script=READ_ROUNDS, timeout=300, steps=4)
    for report in reports:
        assert {kind: longer - shorter for kind, (shorter, longer) in report.items()} == {
            "global": 0, "whole": 0, "map": 0, "cooldown": 0}, report


@pytest.mark.distributed
def test_a_preview_only_process_zeros_tracker_takes_is_refused_on_every_process(tmp_path):
    """A preview asked of a model that cannot sample, at a validation of batches, with a tracker on process
    0 alone and a checkpointer both share, is refused on both processes before either enters its
    checkpoint's agreement, each with the model's own refusal, whether both ask it or process 0 alone; the
    same fit asking none trains on both; one whose objective refuses on process 1 alone is refused on both,
    process 0 with its peer's (train 1421's F1); and both pass the agreement after (audit P02: process 0
    refused alone, its peer waiting in the checkpoint's)."""
    reports = run_pool("preview_refusal", tmp_path, 2, devices=4, timeout=300, script=PREVIEW_REFUSAL)
    own = {"refused": {"type": "ValueError", "phase": None, "named": None}, "step": None}
    assert [report["every"] for report in reports] == [own, own], reports
    assert [report["zero"] for report in reports] == [own, own], reports
    assert [report["none"] for report in reports] == [{"refused": None, "step": 2}] * 2, reports
    # An objective refusing on process 1 alone: process 1 with its own refusal, process 0 with its peer's,
    # named, at the fit's preflight (train 1421's F1).
    peer = {"type": "PeerFailure", "phase": "fit preflight", "named": 1}
    assert [report["uneven"] for report in reports] == [{"refused": peer, "step": None}, own], reports


@pytest.mark.distributed
def test_a_pool_refuses_what_its_processes_do_not_share_before_any_trains(tmp_path):
    """Each process opens its own stream over its own copy of the corpus, reads
    its batches on its own prefetch thread and lists the checkpoints itself.
    Where one process's corpus holds other records of the same length, under
    its own description or one name both copies share, or another count of
    them, where its first read fails, where its
    stream (one Dew does not know endless) runs out a step before its peers',
    where its batch lacks a field, or where its listing has not yet seen the
    newest checkpoint a resume reads, every process refuses with the cause,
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
        assert report["layout"]["refused"] == {"type": "PoolDiffers", "phase": "training batch layout",
                                               "named": 1}
        # A stream one process ends refuses where it ends, past the steps both read; a listing older than
        # the pool's newest checkpoint restores nothing.
        assert report["eof"]["refused"] == {"type": "StreamsEnded", "phase": "training read", "named": 1}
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


@pytest.mark.distributed
def test_runs_one_process_refuses_are_refused_by_every_process_of_the_pool(tmp_path):
    """Two runs whose integer counts differ in an entry the first process alone holds, one with its
    token table frozen and kept whole, the other training and splitting it: that process refuses them
    (ValueError), and its peer, whose placement of the table gathers it, hears the refusal where the
    pool agrees on each run (PeerFailure), rather than waiting in the gather alone or averaging."""
    corpus = document_corpus(tmp_path / "corpus", 24, length=7)
    reports = run_pool("averaged_refused", tmp_path / "out", 2, script=AVERAGING, run_dir=tmp_path / "runs",
                       fsdp_size=MESH_DEVICES, tokens=corpus.train, seq_len=7)
    assert all(report["split"] for report in reports)
    assert [report["refused"] for report in reports] == ["ValueError", "PeerFailure"]
