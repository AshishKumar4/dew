"""Run real ranks through prepare_process on an eight-device CPU mesh.
The preemption tests SIGKILL workers mid-epoch after Orbax commits and before the next save.
"""

import collections
import json
import os
import re
import select
import shutil
import signal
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
    Worker,
    output,
    pool_outputs,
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
"""The worker of the pools whose profile window one rank cannot stop."""
EXAMPLES_CLOCK = Path(__file__).with_name("examples_clock_worker.py")
"""The worker of the pools that run on the examples clock."""
READ_ROUNDS = Path(__file__).with_name("read_rounds_worker.py")
"""The worker of the pool that counts the rounds a fit agrees its reads in."""
CLOCKED = 17
"""The examples a pool's run bounded in examples is bounded to: of ten records, seven read twice, and in
one global order a last global batch of one row, which one share holds and the other does not."""

LOG_WRITER = Path(__file__).with_name("log_writer_worker.py")
INTERRUPTED = Path(__file__).with_name("interrupted_worker.py")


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


def test_a_frozen_model_a_pool_placed_is_stacked_into_its_bank_where_its_rows_lie(tmp_path):
    """A teacher whose layers a pool's FSDP fit placed holds global arrays, each process its own shards
    alone; a run's start stacks them into its bank on the devices, each process's shards of the bank its
    layers' rows at the bank's placement, the bank the start's own, wherever the two lie
    (`multiprocess_worker.POOL_PLACED_ROWS`): on the bank's mesh (row 19755: read on the host, a process
    fetched shards it does not hold), on its devices in another order or shape, and on other devices of one
    shape or another, a region another host holds among them (rows 19761, 19766: one program over two
    meshes; a placement of other devices and shape, which the companion transfer refused). Layers a placed
    run left every other one in host memory are stacked alike, as is a bank stacked by stage of a host
    array's layer beside placed ones in either memory (row 20834: each host read every row whole, which no
    host holds, and moved each to every stage's devices)."""
    for report in run_pool("placed_bank", tmp_path / "out", 2):
        staged = report.pop("stage-led")
        assert staged["shards"] and all(staged["shards"]) and staged["placed"] and staged["stacked"], staged
        assert set(report) == set(worker.POOL_PLACED_ROWS)
        for name, case in report.items():
            for ran in (case, case["mixed"]):
                assert ran["shards"] and all(ran["shards"]), (name, ran)
                assert (ran["rows_addressable"], ran["placed"], ran["stacked"]) == (False, True, True), name


def test_a_pools_fit_whose_count_fails_on_its_unlogging_rank_refuses_on_every_rank_and_fits_again(tmp_path):
    """A two-process fit keeping no rung record whose plan's FLOP count fails on the rank that logs none of
    its counts refuses on every rank at its cleanup's agreement, that rank naming its count's failure and
    its peer the failure; each rank's next fit trains (row 20788)."""
    # A pool of its own keeping no compilation cache and no rung record, so no write of one waits on the
    # count either: no cold run's cache directory of its own (`process_support.cold`) among them.
    reports = run_pool("fit_uncounted", tmp_path / "pool", 2, timeout=300, environment={
        "JAX_ENABLE_COMPILATION_CACHE": "false", "JAX_COMPILATION_CACHE_DIR": "", "DEW_RUNG_RECORDS": "",
        "DEW_TEST_COLD_ROOT": ""})
    assert [report["outcomes"] for report in reports] == [["PeerFailure", None], ["Uncounted", None]], reports


def test_a_pools_public_compile_whose_count_fails_on_one_rank_refuses_on_every_rank(tmp_path):
    """A two-process public compile (`Trainer.compile`) whose plan's FLOP count fails on one rank alone
    refuses on every rank, the failing rank naming its count's failure and its peer the failure, at the
    compile's agreement: no rank returns a step and waits at its first collective on a peer that left
    (row 20789's review)."""
    reports = run_pool("compile_agreed", tmp_path / "pool", 2, fsdp_size=1, timeout=300)
    assert sorted(report["refused"] for report in reports) == ["PeerFailure", "Uncounted"]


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


def test_a_pool_holds_an_interrupt_through_an_evaluation_it_survives_until_it_agrees_it(tmp_path):
    """A two-process fit that goes on past an evaluation's failure, its first evaluation failing on rank 0
    alone on its host (an `OSError`) and rank 1 interrupted inside that evaluation's agreed outcome: rank 1
    holds the interrupt through the vote and goes through the survival with its peer (`Evaluator._survived`),
    and the interrupt lands no sooner than the pool stops on it together, firm through the survival's compile
    and collectives (the review of row 20864's head: landed as the vote ended, then in the compile past it,
    rank 1 unwound while its peer waited in the survival's collectives)."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64)
    reports = run_pool("interrupted_survived_validation", tmp_path / "pool", 2, devices=1, tokens=train.train,
                       held_tokens=train.train, seq_len=4, timeout=300,
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    assert [report["stopped"] for report in reports] == ["PeerCancelled", "KeyboardInterrupt"], reports
    assert reports[0]["survived"] == reports[1]["survived"] == [1], reports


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


def test_a_pools_fit_closes_whole_on_an_interrupt_one_process_takes_as_it_closes(tmp_path):
    """Two-process fits that return their best model, rank 1 alone interrupted inside an agreement of the
    fit's close, its cleanup's, the best model's, or its end's once it has come to it: both read that
    model and report, then both stop, rank 1 on its interrupt and rank 0 on the cancellation (row 21031:
    replayed as the cleanup's vote ended, it took rank 1 past the best model's read, which rank 0 waited
    in). A fit whose caller's last work of the state it returns fails on rank 0 alone, or is interrupted
    there, ends on both alike, each on its own or on its peer's (row 21033's review: rank 1 waited at
    the fit's end for a rank that had left it)."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64)
    first, second = run_pool("interrupted_close", tmp_path / "pool", 2, devices=1, tokens=train.train,
                             held_tokens=train.train, seq_len=4, timeout=300,
                             script=Path(__file__).with_name("bounded_validation_worker.py"))
    for phase in ("fit cleanup", "best model", "training run"):
        assert (first[phase]["stopped"], second[phase]["stopped"]) == (
            "PeerCancelled", "KeyboardInterrupt"), (phase, first, second)
    for ended, stopped in (("failed return", ("OSError", "PeerFailure")),
                           ("cancelled return", ("KeyboardInterrupt", "PeerCancelled"))):
        assert (first[ended]["stopped"], second[ended]["stopped"]) == stopped, (ended, first, second)


def test_a_pool_on_the_examples_clock_stops_together_wherever_an_interrupt_lands_in_its_reads(tmp_path):
    """A two-process fit on the examples clock, whose every read the pool agrees (`_fit.pooled_read`), an
    interrupt landing on rank 1 at each place in their code, their agreement among them: each landing ends
    the fit on both ranks together, rank 1 on its interrupt and rank 0 on the peer's; never one rank alone in
    a read's agreement (the review of row 20864's head: landed before the read, rank 1 left while its peer
    waited there)."""
    # Documents for both ranks' shares: each reads its own of them.
    tokens = np.arange(160, dtype=np.uint16) % 5
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64, eos_id=4)
    reports = run_pool("swept_pooled_read", tmp_path / "pool", 2, devices=1, tokens=train.train,
                       held_tokens=train.train, seq_len=4, timeout=900,
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    first, second = (report["swept"] for report in reports)
    assert len(first) == len(second) > 2, reports
    # Rank 0 hears rank 1's interrupt as the cancellation it is, in a read as at the fit's end, which no
    # caller goes on past as a failure.
    stopped = ("PeerCancelled", "KeyboardInterrupt")
    together = (("fit", "fit"), stopped)
    for landing, ended in enumerate(zip(first, second, strict=True)):
        assert ended in together, (landing, ended, [report["raised"] for report in reports])
    assert stopped in zip(first, second, strict=True), (first, second)
    assert first[-1] == second[-1] == "fit"


@pytest.mark.parametrize("mode, stop", [("interrupted_validation", "KeyboardInterrupt"),
                                        ("interrupted_early_validation", "KeyboardInterrupt"),
                                        ("unrestored_validation", "RuntimeError"),
                                        ("halted_close_run", "KeyboardInterrupt"),
                                        ("interrupted_read_run", "KeyboardInterrupt"),
                                        ("agreed_read_run", "KeyboardInterrupt")])
def test_a_pool_stops_on_every_rank_at_an_evaluation_one_rank_alone_cannot_survive(tmp_path, mode, stop):
    """A two-process fit whose first evaluation is interrupted on rank 1 alone, past the evaluation's last
    collective or before its first, its peer inside the evaluation's first agreement: an interrupt is
    fatal, so every rank stops at the evaluation's agreed outcome (`dew._coordination.agreed_outcome`), the
    first keeping its average in the host's memory and putting its live weights back on no device, a failure
    noted on the interrupt, never ending the run in its place (`Evaluator.rejoined`, row 17321); or,
    keeping its average in the host's memory, whose rank 1 alone cannot put its live weights back after it
    (`unrestored_validation`): every rank agrees they are back before any trains on (`Evaluator.apart`).
    Rank 1 stops on its own failure and rank 0 on the peer outcome naming it, an interrupt's a cancellation
    (`PeerCancelled`) and no `Exception` (row 17286: rank 0 trained on into a step its peer had left; row
    17461: it met an interrupt as a `PeerFailure`, which a caller going on past ordinary failures went on
    past)."""
    tokens = np.arange(65, dtype=np.uint16) % 64
    train = write_token_corpus(tmp_path / "tokens", tokens, tokens, vocab_size=64)
    reports = run_pool(mode, tmp_path / "pool", 2, devices=1, tokens=train.train, held_tokens=train.train,
                       seq_len=4, timeout=300,
                       script=Path(__file__).with_name("bounded_validation_worker.py"))
    peer = "PeerCancelled" if stop == "KeyboardInterrupt" else "PeerFailure"
    assert [report["stopped"] for report in reports] == [peer, stop], reports
    if mode == "interrupted_validation":
        # The rollback's injected failure rides the interrupt, the failure the run ends with, on every rank.
        assert all(report["noted"] for report in reports), reports
    if mode in ("halted_close_run", "interrupted_read_run", "agreed_read_run"):
        # A direct scoring, which no trainer's outcome follows: rank 0 hears of rank 1's fatal close at the
        # close every rank meets (row 17357), and of its interrupted read as the cancellation it is at the
        # read, which it carries through the close, and its caller, going on past ordinary scoring failures,
        # goes on past it on no rank (row 17461).
        heard = "iterator cleanup" if mode == "halted_close_run" else "iterator next batch 0"
        assert reports[0]["phase"] == heard, reports
        assert [report["went_on"] for report in reports] == [[], []], reports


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


@pytest.mark.distributed
# Each deal and each way of refusing once: the four cells went red at once (Nov 18, one setup error).
@pytest.mark.parametrize(("deal", "refusing"), [("records", False), ("shards", True)])
def test_a_pools_rollout_drawing_further_on_the_examples_clock_ends_at_its_bound_and_resumes_as_it_ran(
        tmp_path, deal, refusing):
    """Two processes bounded to CLOCKED examples, each share reading its own, through a rollout that draws a
    batch past each step's (`--further`), each draw a pooled read (`FitRun.further`), every fifth record's
    rows refused or none: the pool ends at one step on both processes with its bound consumed once, its
    clock the pool's, the look-ahead for its streams' end read after the rollout's last draw and what that
    end leaves unconsumed credited to the pool's first row; paused inside the run and resumed, it
    ends where the run that never paused does, to its parameters (row 3329)."""
    flags = {"deal": deal, "further": True, **({"refusing": True} if refusing else {})}
    # Refused rows leave only two steps, the last crossing half the budget. Pause that
    # run as soon as the first example has been consumed, the other at half its budget.
    pause = 1 / CLOCKED if refusing else 0.5
    reports, paused = run_pools(clocked(tmp_path / "whole", 2, **flags),
                                clocked(tmp_path / "paused", 2, pause=pause, **flags))
    assert len({report["step"] for report in reports}) == 1
    assert [report["consumed"] for report in reports] == [CLOCKED] * 2
    logged = reports[0]["logged"]
    assert logged == sorted(logged) and logged[-1] == CLOCKED
    assert_clock_resume(tmp_path, paused, reports)


def assert_clock_resume(tmp_path, paused, whole):
    assert paused[0]["logged"] == whole[0]["logged"]
    assert [report["consumed"] for report in paused] == [CLOCKED] * 2
    assert [report["step"] for report in paused] == [report["step"] for report in whole]
    for index in range(2):
        assert_identical_parameters(dumped_params(tmp_path / "paused" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
def test_a_pool_bounded_in_examples_trains_its_bound_once_however_its_read_deals_it(tmp_path):
    """Two processes bounded to CLOCKED examples of ten records, read as physical shards of 3, 3, 3 and 1 rows
    each share reads its own (records each share reads its own of, an objective making one to three rows of
    each: the run that never paused of
    `test_a_pool_paused_inside_its_uneven_tail_resumes_to_the_run_that_never_paused`), where a pool once
    refused a bound in examples (row 2538): dealt, the shares run out at steps apart, each reading on with a
    batch of the pool's emptied until both have, on the examples clock, and it trains its bound once
    (`assert_trained_once`). Read in one global order, the pool plans its steps as one process of two
    devices does (`test_a_pools_cooldown_across_its_uneven_tail_reads_its_shares_as_its_run_does`)."""
    assert_trained_once(clocked_pool(tmp_path / "pool", 2, deal="shards"))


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
    bound once (`assert_trained_once`), to the parameters of the run that never paused, bit for bit, which
    trains its bound once too, its shares dealt records each reads its own of."""
    paused, whole = run_pools(clocked(tmp_path / "paused", 2, deal="records", pause=0.9),
                              clocked(tmp_path / "whole", 2, deal="records"))
    assert_trained_once(whole)
    assert_trained_once(paused)
    assert paused[0]["counts"] == whole[0]["counts"]
    assert_clock_resume(tmp_path, paused, whole)


@pytest.mark.distributed
def test_a_pools_cooldown_across_its_uneven_tail_reads_its_shares_as_its_run_does(tmp_path):
    """A pool on the examples clock whose cooldown branches from the step before its first share's stream
    ends to the step its last one's does, across the steps its shares end apart at: the branch's reads are
    the pool's (a share that ran out stepping emptied), so it runs to its end on every process and scores
    once, and the run reads on after it and trains its bound once (`assert_trained_once`). A pool planned
    in one order cools and trains as one process of two devices does, to the bit."""
    reports, planned, alone = run_pools(
        clocked(tmp_path / "pool", 2, deal="records", cooldown=True),
        clocked(tmp_path / "planned", 2, deal="order", cooldown=True),
        clocked(tmp_path / "alone", 1, devices=2, deal="order", cooldown=True))
    assert max(reports[0]["batches"]) > min(reports[0]["batches"]), "the shares' streams end at one step"
    assert_trained_once(reports)
    assert len(reports[0]["cooled"]) == 1 and np.isfinite(reports[0]["cooled"]).all()
    # The same programs over the same rows, a sum of two devices' parts in either order: one SPMD program
    # over one two-device mesh, whichever processes hold its devices (row 3177). Read in one global order,
    # the pool trains its bound once with no clock, as its one process does, to its counts and parameters.
    assert len(planned[0]["cooled"]) == 1 and planned[0]["cooled"] == alone[0]["cooled"]
    assert_trained_once(planned, clocked=False)
    assert planned[0]["counts"] == alone[0]["counts"]
    for index in range(2):
        assert_same_parameters(dumped_params(tmp_path / "planned" / f"process{index}.json"),
                               dumped_params(tmp_path / "alone" / "process0.json"))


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
    every process before any program compiles (row 4361); and a reload of weights one process alone holds, of
    a leaf misshapen on one, or of each one's own in dtypes that differ, is refused on both before either
    moves a leaf (row 19677: the other waited in a move for the one that had stopped), and they score on
    together."""
    reports = run_pool("served_refusals", tmp_path, 2, timeout=120,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    for report in reports:
        assert "an engine steps kinds of one process" in report["scoring"], report
        assert report["compiled"] == 0 and report["refused"] == [True] * 3, report


@pytest.mark.distributed
def test_a_pooled_decision_server_keeps_each_processs_parts_filling_them_together(tmp_path):
    """A decision server over weights two processes hold keeps one shared part a process (`kept_parts`),
    each process asking over its states in its own order, so the second and third passes find one process's
    part held and the other's not: both fill together, each computing only the part it does not hold and
    keeping the one it holds, and each answers as a server keeping none does (rows 19871, 19896: a pool's
    server kept none, then each process took its own fill length into the one call). A process of one request
    warms and pads the pass its peer's second runs, and one keeping no part, its processes' passes unlike,
    refuses them on both before either enters its own (row 21033's review)."""
    from reference_error import assert_rows_near

    reports = run_pool("served_kept_parts", tmp_path, 2, timeout=300,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    # Each computes its own misses alone: its first state, then the second where its order meets it new.
    assert [report["computed"] for report in reports] == [[1, 1, 2], [1, 2, 2]], reports
    for report in reports:
        for numbers, alone in (*zip(report["numbers"], report["alone"], strict=True),
                               *report["uneven"]["whole"], *report["uneven"]["behind"]):
            assert_rows_near(np.asarray(numbers), np.asarray(alone), "kept", scaled=1e-5)
        assert report["unlike"], report


@pytest.mark.distributed
def test_a_pooled_decision_servers_warm_up_compiles_the_passes_its_pool_runs(tmp_path):
    """A decision server keeping parts over weights two processes hold, each process's request over a part
    of its own pass length and a question of its own width, warmed ahead (`compile_waiting`), compiles the
    fill and the continuation its pool's pass runs, at the length and widths the processes agree
    (`KeptParts.pooled`), so serving compiles none of its programs on either, only JAX's reshards of the
    filled cache onto its rows' devices (`rows_placed`), which no compile places (row 19939: each process
    warmed its own length and width, so their warm-ups compiled programs apart, waiting on each other's
    cache votes until they timed out)."""
    reports = run_pool("served_kept_warm", tmp_path, 2, timeout=300,
                       script=Path(__file__).with_name("serving_pool_worker.py"))
    assert [[name for name in report["compiled"] if name != "jit(_device_put_reshard)"]
            for report in reports] == [[], []], reports
    assert all(report["answered"] for report in reports), reports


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
def test_four_processes_build_the_same_mesh_as_two(tmp_path):
    assert_topology(run_pool("topology", tmp_path, 4, fsdp_size=2, start=zoned))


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


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["host_depths", "host_depths_warm"])
def test_a_depth_one_processs_evaluate_reports_alone_is_finalized_by_every_process(tmp_path, mode):
    """`tests/test_whole_validation.py`'s pass whose host `evaluate` reports a depth on the last of a pool of
    two alone, with its loss, each process scoring its own devices' batch: both meet the depth's finalizing
    agreements and its loss's read home and end the pass, the root scoring its own rows and loss (rows 19827,
    19918: the last process alone walked into them); a warm pass, scoring nothing, reads the depth's loss
    home on both alike and ends."""
    reports = run_pool(mode, tmp_path / "out", 2)
    scores = reports[0]["scores"]
    assert len(reports) == 2 and not any("pass_3" in name for name in scores), reports
    assert ("val/rows" in scores and "val/loss" in scores) == (mode == "host_depths"), reports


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
def test_a_local_saves_write_holds_no_array_it_was_handed_on_the_devices_while_it_is_pending(tmp_path):
    """An array and a typed key, each process holding one diagonal of a 2 x 2 mesh, saved asynchronously
    through the local tier's own manager, each index a process holds once (`SubmeshArrays`' own write through
    TensorStore, `submesh._stored`), its write held from landing: once the save returns and the arrays it
    was handed are dropped, none remains on either process's devices while the write is still pending, and
    once it lands each process reads its shards back as written, the key as its words (row 12132: the write
    held every array it was handed until it landed; row 15462: the write is Dew's on public APIs, not
    Orbax's private one)."""
    pool = run_pool("pending_local", tmp_path / "pool", 2, devices=2, local_dir=tmp_path / "local",
                    script=Path(__file__).with_name("stage_save_worker.py"))
    for report in pool:
        assert report["indexed"] == [True, True] and report["pending"], report
        assert report["before"] == 2 and report["remaining"] == 0, report
        assert report["held"] and report["key_held"], report
        # Through the local tier's own manager, no directory signal contracted under Orbax's unprefixed key,
        # which two pools of one share (train 1666: one's cleanup took it under the other's wait).
        assert report["contracted"] == [], report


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


def saved_pool(directory, flags, *, program="fit"):
    """Write the common three-step source for each destination topology."""
    run = directory / "run"
    reports = run_pool(program, directory / "out", 2, run_dir=run, steps=POOL_STEPS, **flags)
    assert all(report["step"] == POOL_STEPS for report in reports)
    return run, reports


def global_position(reports):
    """Every rank saves the same complete cursor, including the global row count."""
    positions = {report["dataset_state"] for report in reports}
    assert len(positions) == 1
    assert json.loads(positions.pop())[ENVELOPE]["records"] == POOL_STEPS * worker.BATCH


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
def test_a_pool_resumes_every_process_at_its_own_position(tmp_path):
    """Each process resumes at its own Grain position and reaches the uninterrupted parameters."""
    flags = {"name": "pool", "fsdp_size": 2, "records": RECORDS}
    saved, before = saved_pool(tmp_path, flags)
    resumed = compare_resumed_pool(tmp_path, saved, 2, flags)
    for index, (prior, report) in enumerate(zip(before, resumed, strict=True)):
        assert prior["written_steps"] == [POOL_STEPS]
        assert report["restored_dataset_state"] == prior["dataset_state"]
        assert shard_of(prior["dataset_state"]) == index


def compare_resumed_pool(tmp_path, saved, processes, flags, *, global_cursor=False, program="fit"):
    """Run an uninterrupted control on the destination mesh and compare every rank to its resume."""
    flags = {**flags, "steps": 2 * POOL_STEPS}
    resumed, whole = run_pools(
        (program, tmp_path / "resumed", processes, {"run_dir": saved, **flags}),
        (program, tmp_path / "whole", processes, {"run_dir": tmp_path / "whole-run", **flags}))
    # saved_pool always commits on two processes. Only resharding can change reduction order.
    check = assert_identical_parameters if processes == 2 else assert_same_parameters
    for index, report in enumerate(resumed):
        assert report["restored_step"] == POOL_STEPS and report["step"] == 2 * POOL_STEPS
        if global_cursor:
            position = json.loads(report["restored_dataset_state"])[ENVELOPE]
            assert position["records"] == POOL_STEPS * worker.BATCH
        if program == "packed_fit":
            assert report["windows"] == whole[index]["windows"][POOL_STEPS:]
        assert report["dataset_state"] == whole[index]["dataset_state"]
        check(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
              dumped_params(tmp_path / "whole" / f"process{index}.json"))
    return resumed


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

    flags = {"name": "mounted", "mounts": str(mounts), "fsdp_size": 1, "records": RECORDS}
    saved, before = saved_pool(tmp_path, flags)
    resumed = compare_resumed_pool(tmp_path, saved, 2, flags)
    for prior, report in zip(before, resumed, strict=True):
        assert prior["written_steps"] == [POOL_STEPS]
        assert report["restored_dataset_state"] == prior["dataset_state"]


def served(request) -> None:
    """A pool's server: each record's url answered with its image (`pool_records.served_image`), a pure
    function of the path, so processes that fetch at once read what one would."""
    body = served_image(int(request.path.strip("/")))
    request.send_response(200)
    request.send_header("Content-Length", str(len(body)))
    request.end_headers()
    request.wfile.write(body)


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
        reports = run_pool("online_data", tmp_path / "out", 2, online=address, records=RECORDS)
    shards = [report["records"] for report in reports]
    assert not set(shards[0]) & set(shards[1]), "both processes read the same record"
    assert sorted(shards[0] + shards[1]) == list(range(RECORDS))
    assert answered == {f"/{index}": 1 for index in range(RECORDS)}


@pytest.mark.distributed
@pytest.mark.shared_setup("global_orders")
def test_a_pool_whose_processes_fetched_other_records_is_refused_before_it_trains(tmp_path, global_orders):
    """A transient HTTP failure gives one rank a different catalog. Refuse before any update."""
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
                           records=RECORDS)
    # The complete catalog trained successfully on both ranks in global_orders.
    assert [(report["refused"], report["observed"], report["written_steps"]) for report in reports] == [
        ("PoolDiffers", [], [])] * 2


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
    compare_resumed_pool(tmp_path, shutil.copytree(saved, tmp_path / "run"), processes, flags,
                         global_cursor=True)


@pytest.mark.distributed
def test_a_pool_fetching_its_shares_online_resumes_where_it_stopped(tmp_path, online_server):
    """Each rank fetches and resumes its own HTTP share."""
    flags = {"name": "online", "online": online_server, "shared": True,
             "fsdp_size": 1, "records": RECORDS}
    saved, _ = saved_pool(tmp_path, flags)
    compare_resumed_pool(tmp_path, saved, 2, flags)


@pytest.fixture(scope="module")
def replicated_checkpoint(tmp_path_factory):
    from dew._position import REPLICATED

    flags = {"name": "replicated", "replicated": True, "fsdp_size": 1, "records": RECORDS}
    saved, reports = saved_pool(tmp_path_factory.mktemp("replicated"), flags)
    position, = {report["dataset_state"] for report in reports}
    assert REPLICATED in json.loads(position)
    return saved, flags


@pytest.mark.distributed
@pytest.mark.shared_setup("replicated_checkpoint")
@pytest.mark.parametrize("processes", [1, 4])
def test_an_elastic_filtered_stream_resumes_on_another_process_count(tmp_path, replicated_checkpoint,
                                                                     processes):
    """A filtered stream with an elastic cursor resumes at the same rows on a different mesh."""
    saved, flags = replicated_checkpoint
    compare_resumed_pool(tmp_path, shutil.copytree(saved, tmp_path / "run"), processes, flags)


PACKED_SEQ_LEN = 15


@pytest.fixture(scope="module")
def packed_checkpoint(tmp_path_factory):
    """A three-step fit on two processes over the packed training stream."""
    directory = tmp_path_factory.mktemp("packed-checkpoint")
    corpus = document_corpus(directory / "corpus", 48, length=PACKED_SEQ_LEN)
    flags = {"name": "packed", "tokens": corpus.train, "seq_len": PACKED_SEQ_LEN, "fsdp_size": 1}
    # Its rungs recorded apart, as the shared pool reads this process's Dew settings each run.
    with pytest.MonkeyPatch.context() as patched:
        patched.setenv("DEW_RUNG_RECORDS", str(directory / "rungs"))
        saved, reports = saved_pool(directory, flags, program="packed_fit")
    global_position(reports)
    # Packing runs once over all documents, before partitioning the windows.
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
    return saved, flags, reports, directory / "rungs"


@pytest.mark.distributed
@pytest.mark.shared_setup("packed_checkpoint")
@pytest.mark.parametrize("processes", [1, 4])
def test_a_packed_pool_position_resumes_on_another_process_count(tmp_path, packed_checkpoint, processes):
    """Global windows, cursor and trained weights survive a change of process count."""
    saved, flags, _, _ = packed_checkpoint
    compare_resumed_pool(tmp_path, shutil.copytree(saved, tmp_path / "run"), processes, flags,
                         global_cursor=True, program="packed_fit")


@pytest.mark.distributed
@pytest.mark.shared_setup("packed_checkpoint")
def test_a_packed_pool_reads_the_windows_one_process_reads(tmp_path, monkeypatch, packed_checkpoint):
    """A packed run's windows agree across process counts and a later pool starts at the saved remat."""
    from dew.training.rungs import keep_rung

    _, options, pool, rungs = packed_checkpoint
    flags = {**options, "steps": POOL_STEPS}
    single = run_worker("packed_fit", tmp_path / "single.json", devices=MESH_DEVICES,
                        run_dir=tmp_path / "single-run", **flags)
    assert all(report["first"] is None for report in pool)
    for path in rungs.glob("*.json"):
        saved = json.loads(path.read_text())
        keep_rung(tmp_path / path.name, saved["key"], {**saved["rung"], "remat": "minimal"})
    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    warm = run_pool("packed_fit", tmp_path / "again", 2, run_dir=tmp_path / "fresh-run", **flags)
    for before, after in zip(pool, warm, strict=True):
        assert after["first"] == "minimal" and before["dataset_state"] == after["dataset_state"]
        assert before["windows"] == after["windows"]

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
    iterator = iter(worker.indexed_loader(RECORDS))
    iterator.set_state(position.encode())
    return worker.batch_records(next(iterator))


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


def relabelled(directory: Path, process: int, *, save: str, later: int = 0) -> None:
    """`process`'s last local step in `directory` as another save's, `save` its id, `later` places past its
    own among the pool's local saves."""
    header = directory / "local" / f"process{process}" / str(LAST_LOCAL_STEP) / "_CHECKPOINT_METADATA"
    written = json.loads(header.read_text())
    custom = written["custom_metadata"]
    custom.update(save=save, order=custom.get("order", 0) + later)
    header.write_text(json.dumps(written))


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
def test_every_process_writes_its_own_local_checkpoint_every_n_steps(tmp_path, whole_local_pool):
    """A pool run to the end: every process holds the newest local step and
    the one before it, which stays until all hold the newest, under a
    directory of its own, the persistent directory holds the persistent
    cadence and nothing of the local one. A run whose last step
    no cadence saves, its processes killed inside its final evaluation (each
    ends at once, as a kill ends it, no cleanup run), wrote that step whole
    before the evaluation ran, and a fresh pool restores it."""
    out, reports = whole_local_pool
    directory = out.parent
    for index, report in enumerate(reports):
        assert report["step"] == STEPS
        assert report["local_path"] == str(directory / "local" / f"process{index}")
        # Steps 2, 4, 6 and 8 were written; two are kept.
        assert report["local_steps"] == [LAST_LOCAL_STEP - LOCAL_EVERY, LAST_LOCAL_STEP]
        assert local_committed(directory, index, LAST_LOCAL_STEP).exists()
        assert report["written_steps"] == [SAVE_EVERY, 2 * SAVE_EVERY, STEPS]
    assert committed_steps(worker.checkpoint_dir(directory / "run", "local")) == [
        SAVE_EVERY, 2 * SAVE_EVERY, STEPS]
    ended = {"name": "ended", "run_dir": tmp_path / "ended", "fsdp_size": 2, "steps": STEPS - 1,
             "save_every": SAVE_EVERY, "records": RECORDS}
    with pytest.raises(AssertionError):
        run_pool("fit", tmp_path / "killed", 2, exit_in_evaluation=True, **ended)
    assert all(report["restored_step"] == STEPS - 1
               for report in run_pool("fit", tmp_path / "restored", 2, **ended))


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["local_made", "local_made_lost"], ids=["held", "lost"])
def test_a_pools_local_step_restores_into_a_template_holding_an_array_it_never_wrote(tmp_path, mode):
    """A local restore preserves supplied arrays and reads the same progress and late score on every
    rank as the persistent step, including after a replica replaced a missing local copy; a local write
    alone at a scored step's number reads none of that score (`retried`). Where one rank's own part of a
    restore fails (`lone_restore_failures`), both raise where it is agreed, before the read or the exchange
    they make together (row 20965's review: the other went on into it alone)."""
    reports = run_pool(mode, tmp_path / "out", 2, name="made", run_dir=tmp_path / "run", fsdp_size=2,
                       local_dir=tmp_path / "local")
    for report in reports:
        assert report == {"refused": None, "made": [0.0, 1.0, 2.0], "as_written": True,
                          "control": {"consumed_examples": worker.BATCH, "patience": 3}, "window": 1,
                          "retried": {"consumed_examples": worker.BATCH}}, report


@pytest.mark.distributed
def test_a_pools_local_step_an_earlier_dew_wrote_restores_its_clocks_reached_rows(tmp_path):
    """A pool's local step holding a message clock's tables as an earlier Dew wrote them, a row a knot some
    no count reaches, each split over the pool along its rows, restores onto the run's own template on every
    process, each table read where the step wrote it and its reached rows taken (`checkpoints._legacy.asked`;
    row 17320's review: the read asked them whole along their rows, which the step's placement check
    refused)."""
    reports = run_pool("legacy_clocks", tmp_path / "out", 2, name="clocks", run_dir=tmp_path / "run",
                       fsdp_size=2, local_dir=tmp_path / "local")
    assert reports == [{"as_written": True}] * 2, reports


@pytest.mark.distributed
def test_a_local_save_that_fails_in_the_background_ends_the_pool(tmp_path):
    """A process whose local checkpoint fails in orbax's background thread
    (its tmp directory not made, as FileExistsError left one on a CI shard on
    2026-10-05; here a file stands where its local directory was) raises at
    its next save, and the pool ends with it, rather than the two processes
    waiting for ever in barriers the other will not reach: that shard's pool
    hung until its 600 s timeout. Its peer ends on the failure at the next
    agreement it reaches, with no failure watch's grace to end it here. The
    pool is waited on as every pool is (`pool_outputs`), each rank by its own
    milestones: a fixed bound on the whole run counted its start against the
    ending it judges, and a runner five times slower than the suite's nodes
    ran out of it with one rank still importing and the other waiting for it
    to join (row 19281)."""
    directory = tmp_path
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (directory / "out").mkdir()
    outs = [directory / "out" / f"process{index}.json" for index in range(2)]
    pool = [spawn("fit", out, processes=2, process_id=index, coordinator=coordinator,
                  **local_flags(directory), fail_local_save=LOCAL_EVERY * 2, failure_grace=3600)
            for index, out in enumerate(outs)]
    outputs = pool_outputs(pool, outs)
    assert pool[1].returncode != 0 and "NotADirectoryError" in outputs[1], outputs[1][-4000:]
    # Its peer ends on the failure it heard at an agreement (`dew._coordination.PeerFailure`).
    assert pool[0].returncode != 0 and "PeerFailure" in outputs[0], outputs[0][-4000:]


@pytest.mark.distributed
@pytest.mark.parametrize("processes, corrupt", [(2, 0), (4, 1)], ids=["first-holder", "second-holder"])
def test_a_pool_reading_a_lost_replica_from_a_corrupt_planes_manifest_ends_together(tmp_path, processes,
                                                                                   corrupt):
    """A pool resuming its local checkpoints coded in planes (`PlaneCodec`), its last process's copy lost and
    a surviving holder's `_planes` manifest disagreeing with the planes it stores, the first holder's, whose
    read every process takes, or the second's, which restores from its own copy: every surviving copy is
    validated under one agreement before any restores from it (`agreed`; row 19176's validation of a pooled
    cold read, row 19321's of each holder's), so the pool ends together, the corrupt holder refused and its
    peers at the agreement, with no failure watch's grace to end it."""
    from dew.checkpoints._planes import PLANES_MANIFEST

    directory = killed_pool(tmp_path, processes, plane_codec=True)
    shutil.rmtree(directory / "local" / f"process{processes - 1}")
    copy = directory / "local" / f"process{corrupt}" / str(LOCAL_KILL_AFTER)
    manifest = next(copy.rglob(PLANES_MANIFEST))
    described = json.loads(manifest.read_text())
    entry = next(iter(described.values()))
    entry["shape"] = [2 * dim for dim in entry["shape"]]
    manifest.write_text(json.dumps(described))
    coordinator = f"127.0.0.1:{coordinator_port()}"
    (tmp_path / "resumed").mkdir()
    outs = [tmp_path / "resumed" / f"process{index}.json" for index in range(processes)]
    pool = [spawn("fit", out, processes=processes, process_id=index, coordinator=coordinator,
                  **local_flags(directory, plane_codec=True), failure_grace=3600)
            for index, out in enumerate(outs)]
    outputs = pool_outputs(pool, outs)
    refused = outputs[corrupt]
    assert pool[corrupt].returncode != 0 and "CorruptPlanesManifest" in refused, refused[-4000:]
    for index, process in enumerate(pool):
        assert process.returncode != 0, outputs[index][-4000:]


@pytest.mark.distributed
@pytest.mark.shared_setup("whole_local_pool")
@pytest.mark.parametrize("copies", ["both-present", "lost-replica", "written-anew"])
def test_a_killed_pool_resumes_from_the_newer_local_checkpoint(tmp_path, killed_local_pool, whole_local_pool,
                                                               copies):
    """Both local copies, the surviving replica alone, or the one a run that went back to an earlier step
    wrote anew, its peer killed with the step's first save still on its disk, restore the exact cursor and
    all parameters. The final save must preserve the older persistent checkpoints byte for byte."""
    directory, lost = tmp_path / "killed", copies != "both-present"
    shutil.copytree(killed_local_pool, directory)
    if copies == "lost-replica":
        shutil.rmtree(directory / "local" / "process1")
    elif copies == "written-anew":
        relabelled(directory, 0, save="0" * 16, later=1)
        relabelled(directory, 1, save="f" * 16)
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


@pytest.mark.distributed
@pytest.mark.shared_setup("whole_local_pool")
def test_a_pool_keeps_the_newest_local_step_it_can_read_where_one_disk_skipped_its_copy(tmp_path,
                                                                                        whole_local_pool):
    """A pool whose data-parallel replicas each hold every shard, the last process's disk short of room for
    local step four and every process killed as it writes the next, step six, with no persistent step yet: the
    one copy of step four outlives the write of step six, step two giving way on both disks, and the pool
    resumes from it, the process that skipped its copy reading the replica's, onto the uninterrupted
    result."""
    full, killed = 2 * LOCAL_EVERY, 3 * LOCAL_EVERY
    flags = local_flags(tmp_path, save_every=STEPS)
    with pytest.raises(AssertionError):
        run_pool("fit", tmp_path / "killed", 2, full_local=full, killed_local=killed, **flags)
    disks = [tmp_path / "local" / f"process{index}" for index in range(2)]
    assert [committed_steps(disk) for disk in disks] == [[full], []]
    assert any((disk / f"{killed}.orbax-checkpoint-tmp").exists() for disk in disks)
    out, whole = whole_local_pool
    for index, report in enumerate(run_pool("fit", tmp_path / "resumed", 2, **flags)):
        assert report["restored_step"] == full
        assert report["restored_from"] == str(disks[0]) + (" (a replica)" if index else "")
        assert report["step"] == STEPS and report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(out / f"process{index}.json"))


@pytest.mark.distributed
def test_a_survivors_newer_local_step_gives_way_to_the_one_its_resumed_pool_writes(
        tmp_path, tmp_path_factory):
    """A pool whose shards have no replica on another process, ended with one process short of local step
    eight. Where the write alone was cut short, or that process still holds the step eight of a save before
    it, which it was killed before deleting, both hold the local step before it and resume from their own
    disks; where that process's disk is lost with both, the pool restarts from the persistent step six.
    Each way the survivor's step eight is replaced and the pool reaches the uninterrupted result."""
    killed = killed_pool(tmp_path_factory.mktemp("killed-split"), fsdp_size=MESH_DEVICES)
    flags, before = {"fsdp_size": MESH_DEVICES}, LAST_LOCAL_STEP - LOCAL_EVERY
    cut, mixed, lost = (shutil.copytree(killed, tmp_path / name) for name in ("cut", "mixed", "lost"))
    shutil.rmtree(cut / "local" / "process1" / str(LAST_LOCAL_STEP))
    relabelled(mixed, 1, save="0" * 16)
    shutil.rmtree(lost / "local" / "process1")
    whole, *resumed = run_pools(
        ("fit", tmp_path / "whole", 2, local_flags(tmp_path / "whole-run", **flags)),
        *(("fit", tmp_path / f"{ended.name}-resumed", 2, local_flags(ended, **flags))
          for ended in (cut, mixed, lost)))

    for ended, reports in zip((cut, mixed, lost), resumed, strict=True):
        for index, report in enumerate(reports):
            source = (worker.checkpoint_dir(lost / "run", "local") if ended is lost
                      else ended / "local" / f"process{index}")
            assert report["split_between_processes"]
            assert (report["restored_step"], report["restored_from"]) == (before, str(source))
            assert report["step"] == STEPS
            assert report["local_steps"][-1] == LAST_LOCAL_STEP
            assert report["dataset_state"] == whole[index]["dataset_state"]
            assert_identical_parameters(
                dumped_params(tmp_path / f"{ended.name}-resumed" / f"process{index}.json"),
                dumped_params(tmp_path / "whole" / f"process{index}.json"))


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
                                           "prepared_rows", "request_kind", "budget", "served"}
        assert "fsdp" in report["parameter_axes"]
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
        assert report["axes"] == [request_rows(report["mesh_axes"])]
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
def test_a_rank_waiting_at_an_agreement_names_the_rank_it_waits_for(tmp_path):
    """A rank that waits at an agreement past a wait it warns at (`DEW_AGREEMENT_WARN_SECONDS`, here half a
    second) warns which ranks have not reached it, read off the coordination service beside its wait, and the
    agreement then completes, its peer reaching it only once the warning was made: a peer stalled elsewhere
    (inside a compile its peers never enter) is named while they wait, where they waited silent up to the
    agreement's patience (row 16011). The rank that came last warned of none, its own included."""
    def start(mode, out, *, processes, process_id, coordinator):
        return spawn(mode, out, processes, process_id, coordinator, devices=1,
                     environment={"DEW_AGREEMENT_WARN_SECONDS": "0.5"})

    first, last = run_pool("watched_agreement", tmp_path, 2, start=start)
    assert any("a slow rank's agreement for ranks [1]" in said for said in first["warned"]), first
    assert last["warned"] == []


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
def test_a_composite_rejection_and_a_restart_past_it_agree_across_processes(tmp_path):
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
def test_a_pools_release_whose_write_reads_home_ends_together_wherever_an_interrupt_lands(tmp_path):
    """A release two ranks publish together, its write reading home an array spanning both ranks' devices
    (`collective.read_home`), an interrupt landing on rank 1 at each point of the call, the read's preflight,
    its plan's vote, its gather and their agreements among them: each landing ends the call on both ranks
    together, rank 1 on its interrupt and rank 0 on the peer's, the release unpublished, or whole where it
    came past the commit; or lets both publish it, rank 1 raising its interrupt past the call's last
    agreement, no failure of it left published to end the pool later (the review of row 20985's head: a
    landing in the read's vote or past it left rank 0 waiting in the vote or the gather)."""
    first, second = run_pool("swept_release", tmp_path / "pool", 2, devices=1, timeout=900,
                             script=INTERRUPTED)
    swept = list(zip(first["swept"], second["swept"], strict=True))
    assert len(swept) > 2, (first, second)
    # Rank 0 hears rank 1's interrupt as the cancellation it is (`PeerCancelled`), whichever round tells it.
    stopped = ("PeerCancelled", "KeyboardInterrupt")
    together = (("published", "published"), ("published", "KeyboardInterrupt"), stopped)
    for landing, ended in enumerate(swept):
        assert ended in together, (landing, swept)
        assert first["held"][landing] or ended == stopped, (landing, first)
    unpublished = {ended for ended, held in zip(swept, first["held"], strict=True) if not held}
    assert stopped in unpublished and swept[-1] == ("published", "published"), swept


def ended_alike(first: list[str], second: list[str]) -> list[tuple[str, str]]:
    """Each landing of an interrupt on rank 1 (`interrupt_sweep`), told as both ranks ended: on rank 1's
    interrupt and rank 0's hearing it as the cancellation it is, or both having finished, rank 1 raising its
    interrupt past its last agreement. Neither was left in a round the other never took, nor did rank 1 leave
    a failure published of what both ended alike, which would end the pool later."""
    stopped = ("PeerCancelled", "KeyboardInterrupt")
    swept = list(zip(first, second, strict=True))
    assert set(swept) <= {("done", "done"), ("done", "KeyboardInterrupt"), stopped}, swept
    assert stopped in swept and swept[-1] == ("done", "done"), swept
    return swept


@pytest.mark.distributed
def test_a_pools_host_read_of_a_run_ends_on_every_rank_or_on_none_wherever_an_interrupt_lands(tmp_path):
    """A run read by two ranks as host arrays, whole, by one that keeps local steps too, and by its variables,
    each through a store neither has opened, a frozen collection read after the step's own, an interrupt
    landing on rank 1 at each point of the call (row 21033): each landing ends the read on both, or lets both
    finish it (`ended_alike`), and one rank 1 came past the read's last collective with ends it on both (row
    21033's review: raised as the call returned, on rank 1 alone, it left rank 0 to go on into the next
    collective by itself). So does a failure of one rank's own between the two reads. Orbax ends each of
    its restores at a barrier of every process, which the other rank entered alone."""
    from stage_save_worker import held_state

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints

    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, held_state({FROZEN: {"layers_0": {"scale": jnp.arange(4.0)}}}))
    first, second = run_pool("swept_reads", tmp_path / "pool", 2, devices=1, timeout=900, script=INTERRUPTED,
                             run_dir=tmp_path / "run")
    for name in ("restored", "tiered", "hosted"):
        swept, owed = ended_alike(first[name], second[name]), second["owed"][name]
        assert any(owed) and {ended for ended, late in zip(swept, owed, strict=True) if late} == {
            ("PeerCancelled", "KeyboardInterrupt")}, (name, swept, owed)
    assert (first["failed"], second["failed"]) == (["PeerFailure"] * 3, ["OSError"] * 3)


@pytest.mark.distributed
def test_ranks_apart_from_a_pools_first_restore_the_local_copy_one_of_them_lost(tmp_path):
    """Two ranks of three, neither the pool's first, that share their agreements alone restore a local step
    one of them lost its copy of: the other's, whichever that is, is found by its rank, read by it, and
    handed to the one that lost it, the pool's first rank taking no part (the review of row 20864's head: a
    rank's place among the two was read as its rank, so the one with no copy was asked for it)."""
    apart, *pair = run_pool("apart_local", tmp_path / "pool", 3, devices=1, script=INTERRUPTED)
    assert apart == {}
    for rank, report in enumerate(pair, start=1):
        assert report == {str(lost): {"head": [1.0, 2.0, 3.0, 4.0],
                                      "from": f"/process{3 - lost} (a replica)" if rank == lost
                                      else f"/process{rank}"} for lost in (1, 2)}, report


@pytest.mark.distributed
def test_what_a_pool_does_in_several_rounds_ends_on_every_rank_or_on_none_wherever_an_interrupt_lands(
        tmp_path):
    """Work two ranks do together in several agreements, an interrupt landing on rank 1 at each point between
    them: a rollout's weights pushed through a shared directory, written there alone, and sent over an
    emulated NCCL as both read them home, and a release staged into one by one rank and into a scratch one by
    the other (rows 21032 and 21034). Each landing ends the call on both, or lets both finish it
    (`ended_alike`). A push stopped as its weights are written asks no engine to load them."""
    first, second = run_pool("swept_operations", tmp_path / "pool", 2, devices=1, timeout=900,
                             script=INTERRUPTED)
    for name in ("push", "written", "sent", "staged"):
        ended_alike(first[name], second[name])
    asked = dict(zip(first["push"], first["loaded"], strict=True))
    assert not all(loaded for ended, loaded in zip(first["push"], first["loaded"], strict=True)
                   if ended != "done"), asked
    assert all(loaded for ended, loaded in zip(first["push"], first["loaded"], strict=True)
               if ended == "done"), asked


@pytest.mark.distributed
def test_a_pooled_servers_run_ends_on_every_rank_or_on_none_wherever_an_interrupt_lands(tmp_path):
    """Two ranks of three step servers over weights the two hold, one interrupted (row 21033's review): at
    each point of a scoring server's run in turn, which ends on both or finishes on both (`ended_alike`), its
    programs behind the server's until they end; as a server of generations settles its run's last call,
    which one rank left alone; and between two of a rollout server's rounds, which left the other waiting.
    One whose rank alone withdrew a request ends both before the other enters its pass alone. Each leaves
    every request settled. A load of the next version interrupted anywhere leaves both serving one; a first
    one that fails on one rank past its build is built again on both, and one that fails on one past the
    change of its weights stops both."""
    first, second, _ = run_pool("swept_servers", tmp_path / "pool", 3, devices=1, timeout=600,
                                script=INTERRUPTED)
    for name in ("scored", "reloaded", "loaded"):
        ended_alike(first[name], second[name])
    assert first["serving"] == second["serving"] and first["stopped"] == second["stopped"] == [True]
    assert (first["built"], second["built"]) == (["PeerFailure", "done", 0, 1], ["OSError", "done", 0, 1])
    assert (first["broken"], second["broken"]) == ("PeerFailure", "OSError")
    for report, ended in ((first, "PeerCancelled"), (second, "KeyboardInterrupt")):
        assert (report["uneven"], report["run"], report["rounds"]) == ("PoolDiffers", ended, ended), report
        assert not any((*report["left"], *report["undrawn"], *report["lost"])), report


@pytest.mark.distributed
def test_an_interrupt_at_each_point_of_one_ranks_part_of_a_pools_read_leaves_no_peer_waiting(tmp_path):
    """An interrupt landing on one rank at each point of a read two ranks make together past each one's own
    part (`_coordination.admitting`) ends the call on both: wherever it lands, either both join the read or
    neither does, and the peer hears it as the cancellation it is at an agreement of theirs, before the read
    or past it (row
    20965's review: one landing as the rank agreed spent its word unsaid, one landing past it left the peer in
    the read alone, and one landing between a round's two barriers left the peer at the second). Where the
    peer's own part fails at the agreement the interrupt lands around, both end there, neither meeting the
    other's failure again at the next. One the interrupted rank comes past the read with ends the call on
    both (row 21033's review: it was raised there alone, its peer going on)."""
    first, second = run_pool("admitted_read", tmp_path / "pool", 2, devices=1, script=INTERRUPTED)
    assert len(first["swept"]) == len(second["swept"]) > 2, (first, second)
    for landing, (peer, own, *joined) in enumerate(zip(first["swept"], second["swept"], first["joined"],
                                                       second["joined"], strict=True)):
        assert own in ("read", "KeyboardInterrupt"), (landing, second)
        assert joined[0] == joined[1] and peer in ("read", "PeerCancelled"), (landing, first, second)
        assert joined[0] or peer == "PeerCancelled", (landing, first)
        assert not second["owed"][landing] or (joined[0] and (peer, own) == (
            "PeerCancelled", "KeyboardInterrupt")), (landing, first, second)
    assert any(second["owed"]), second
    # Where both fail at one agreement, the cancellation is what both end on.
    assert set(first["failed"]) == {"OSError", "PeerCancelled"}, first
    assert set(second["failed"]) == {"PeerFailure", "KeyboardInterrupt"}, second
    assert not first["failed_joined"] and not second["failed_joined"]
    assert first["swept"][-1] == second["swept"][-1] == "read"
    assert set(first["swept"]) == {"read", "PeerCancelled"}, first


@pytest.mark.distributed
def test_a_pools_lowering_publishes_only_what_every_rank_lowered_to_the_path_every_rank_named(tmp_path):
    """A pool's lowering for a target (`published_lowering`, `dew lower`'s): a path one rank alone names is
    refused on both ranks before either lowers; a lowering one rank's interrupt ends is published by none,
    the interrupted rank raising its interrupt and its peer the peer's (`PeerCancelled`), neither waiting
    for the other; and one both lower to one path is published there once (row 20867: the uninterrupted
    rank, or the one naming a path, published and then waited for its peer at the export's agreement). An
    interrupt landing on one rank at each point of its call, an agreement or a handoff between two, ends the
    call on every rank, published by all or by none: its path holds the programs where its peer published
    (row 20867's review: one landing between the lowering and its agreement, or past it, left the peer
    waiting at the next agreement)."""
    reports = run_pool("lowering_export", tmp_path / "pool", 2, devices=1, timeout=600, script=INTERRUPTED)
    assert all(report["stated"] not in ("published", "returned") for report in reports), reports
    assert [report["interrupted"] for report in reports] == ["PeerCancelled", "KeyboardInterrupt"], reports
    assert [report["agreed"] for report in reports] == ["published"] * 2, reports
    assert all(report["written"] == ["agreed"] for report in reports), reports
    assert reports[0]["programs"] == ["programs.json", "step.mlirbc"]
    swept = [report["swept"] for report in reports]
    assert len(swept[0]) == len(swept[1]) > 2, swept
    for landing, ((first, held), (second, seen)) in enumerate(zip(*swept, strict=True)):
        assert held == seen == (first == "published"), (landing, swept)
        assert first in ("published", "PeerCancelled") and second in ("published", "KeyboardInterrupt"), (
            landing, swept)
    assert swept[1][-1][0] == "published"


@pytest.mark.distributed
def test_a_profile_window_that_fails_on_a_rank_ends_no_run_and_waits_for_its_peers_exports(tmp_path):
    """A profile never ends a run (a two-node run's capture refused by CUPTI ended it): a capture that cannot
    start, its directory a file, starts on no rank, leaving none open; one rank 0 cannot write as the window
    stops, while rank 1's stop starts its export, stops on every rank, each rank's cleanup waiting for the
    exports it started, so rank 1's manifest is written and none runs on as the fit returns (row 2767's
    review). Both train every step and reach the barrier after, rather than hang in a collective, one fit
    after the other on one pool (`mode_profile_failures`). The capture's export reads XProf, the optional
    profile extra, as installed."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    reports = run_pool("profile_failures", tmp_path / "pool", 2, devices=2, timeout=300, steps=4,
                       profile_dir=str(tmp_path / "pool" / "trace"))
    for window, manifests in (("start", [0, 0]), ("stop", [0, 1])):
        ran = [report[window] for report in reports]
        assert [(each["failed"], each["step"]) for each in ran] == [(None, 4)] * 2, (window, ran)
        assert [each["manifests"] for each in ran] == manifests, window
        assert all(each["recovered"] == 2 for each in ran), window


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
def test_a_thread_agreeing_apart_hears_its_own_rounds_whichever_thread_meets_first_on_each_rank(tmp_path):
    """Two threads of each of two processes agree at once, one in a stream of its own (`agreeing_apart`), as a
    server compiling behind its steps does: rank 0's second thread meets each round before its main one, and
    rank 1's after it. Each hears both ranks' words of its own rounds, in order, where one count of the
    rounds paired a thread's with the other's."""
    steps = 3
    reports = run_pool("streams", tmp_path / "streams", 2, script=READ_ROUNDS, timeout=300, steps=steps)
    said = {name: [[[name, rank, step] for rank in range(2)] for step in range(steps)]
            for name in ("main", "beside")}
    assert reports == [said, said], reports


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
    token table frozen and kept whole, the other training and splitting it: that process finds them not
    one model's, and its peer, whose placement of the table gathers it, hears it where the pool agrees on
    each run, every process raising the soup's one refusal (`NotOneModel`, row 15394), rather than waiting in
    the gather alone or averaging."""
    corpus = document_corpus(tmp_path / "corpus", 24, length=7)
    reports = run_pool("averaged_refused", tmp_path / "out", 2, script=AVERAGING, run_dir=tmp_path / "runs",
                       fsdp_size=MESH_DEVICES, tokens=corpus.train, seq_len=7)
    assert all(report["split"] for report in reports)
    assert [report["refused"] for report in reports] == ["NotOneModel", "NotOneModel"]
