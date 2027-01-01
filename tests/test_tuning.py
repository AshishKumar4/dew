"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by bucketed shape, resolved from
a pin, a stored pick or a heuristic, stored and read back in a fresh process, and measured on a GPU a
process has to itself."""

import contextlib
import dataclasses
import itertools
import json
import os
import threading
import time
from collections.abc import Callable, Hashable

import jax
import jax.numpy as jnp
import pytest
from lane_environment import DETERMINISTIC_OPS
from process_support import READ_ONLY, fresh, keeping_picks

from dew.nn.kernels import (
    assembled,
    fla_gdn,
    generation,
    pick_store,
    refusals,
    tuning,
    tuning_run,
    verdict_store,
)

CHUNK = 64
"""The rule's chunk (`fla_gdn`'s launches', 64 tokens)."""


def scan(q, k, v, g, beta, h0):
    """fla's chunked gated delta rule on its ported Pallas launches (`fla_gdn.chunk_gated_delta_rule`),
    interpreted where no CUDA GPU is targeted: its output and final state."""
    return fla_gdn.chunk_gated_delta_rule(q, k, v, g, beta, h0, None, q.shape[-1] ** -0.5, CHUNK,
                                          interpret=not generation.cuda_at_least(8, 0))


def loss(q, k, v, g, beta, h0):
    y, final = scan(q, k, v, g, beta, h0)
    return jnp.sum(y) + jnp.sum(final)


def step():
    """A step's gradient of the rule: its forward's launches and its reverse's."""
    return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5)))


def _shapes(rows: int, heads: int = 2, width: int = 64):
    """A row of `rows` tokens: bf16 queries and keys `[1, rows, 1, width]`, values `[1, rows, heads, width]`
    and write gates `[1, rows, heads]`, fp32 log decays `[1, rows, heads]` and the initial memory."""
    bf16, fp32 = jnp.bfloat16, jnp.float32
    return tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((1, rows, 1, width), bf16), ((1, rows, 1, width), bf16), ((1, rows, heads, width), bf16),
        ((1, rows, heads), fp32), ((1, rows, heads), bf16), ((1, heads, width, width), fp32)))


def traced(rows: int) -> list[tuning.Observed]:
    """The launches the step at `rows` tokens makes as it traces, each as the tuner records it
    (`generation.seen`)."""
    with generation.seen() as found:
        jax.make_jaxpr(step())(*_shapes(rows))
    return list(found)


def taken(rows: int) -> dict[str, list]:
    """The config each launch of the step at `rows` tokens takes as it traces, by its op's name, each as its
    fields."""
    return {type(each.op).__name__: list(dataclasses.astuple(each.config)) for each in traced(rows)}


def relief(launch: tuning.Observed) -> tuple[Hashable, ...]:
    """The config `launch` takes, then each its relief steps it to (`Relieved.relief`), each one it takes as
    a pin; the config alone where its op states no relief."""
    op = launch.op
    return op.relief(launch.arguments, launch.config) if isinstance(op, tuning.Relieved) else (launch.config,)


def stored_here(text: str) -> str:
    """The picks `text` (a store's JSON) written where this process reads its device's (`kernel_picks_path`,
    beside its compilation cache): the path."""
    from dew import _cache
    from dew._files import write_atomically

    path = _cache.kernel_picks_path(json.loads(text)["device_kind"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_atomically(path, text)
    return path


READ = """
import json, sys
from test_tuning import taken, _shapes, step, stored_here
from dew.nn.kernels import generation, tuning, tuning_run
# The picks argv[1] holds stored first, where given, and the path they are stored at.
path = stored_here(sys.argv[1]) if len(sys.argv) > 1 else None
with tuning.reading():
    found = taken(64)
    # Whether every launch of the step has a stored pick, every process taking process 0's (`_settle`).
    with generation.seen() as traced:
        step().lower(*_shapes(64))
    reach = tuning_run.Reach(tuple(traced), ())
    settled = bool(traced) and not tuning_run._settle(reach, measurer=None)
print(json.dumps([found, settled, path]))
"""


@dataclasses.dataclass(frozen=True)
class _Other:
    """A config of no launch's type."""

    rows: int


def test_a_steps_launches_take_pins_stored_picks_and_heuristics(tmp_path):
    """A gated delta rule step's launches are recorded as it traces (`generation.seen`), each keyed at its
    operands' shapes. Each takes its heuristic; refused there, the next config its relief steps to, and
    refused at each, its last, kept; a pinned config of its type (another type raises, naming why); and in a
    fresh process reading picks (`tuning.reading`) its device's stored pick, beside another checkout's
    kernel, every launch then settled. Nothing measures on a CPU or beside other work; under deterministic
    ops a process reads none, launches its heuristics and settles nothing. (Each launch's space is its
    heuristic alone, so its stored pick is that config: a fresh process taking a stored pick other than
    a launch's heuristic is `test_a_fresh_process_takes_a_two_config_launchs_stored_pick_over_its_heuristic`.)
    """
    found, again = traced(64), traced(64)
    assert found and [each.keyed.autotuning_cache_key for each in found] == [
        each.keyed.autotuning_cache_key for each in again]
    with refusals.scope():
        for launch in found:
            op, ba = launch.op, launch.arguments
            assert isinstance(op, tuning.Relieved), op
            first = op.remaining(ba)
            walk = op.relief(ba, first)
            refusals.refuse_launch(op, ba, first, {"kernel"})
            assert op.remaining(ba) == walk[min(1, len(walk) - 1)], op
            for config in walk:
                refusals.refuse_launch(op, ba, config, {"kernel"})
            assert op.remaining(ba) == walk[-1] and op.keeps(ba, walk[-1]), op
            assert len(walk) == 1 or not op.keeps(ba, first), op
    heuristics = taken(64)
    # A pinned config of the launch's type wins, its others' launches their own; one of another type raises.
    spaced = next(launch for launch in found if len(relief(launch)) > 1)
    kind, pin = type(spaced.op), relief(spaced)[1]
    with tuning.pinned({kind: pin}):
        pinned = taken(64)
    assert pinned == {**heuristics, kind.__name__: list(dataclasses.astuple(pin))}, pinned
    with tuning.pinned({kind: _Other(1)}), pytest.raises(tuning.Unpinnable) as refused:
        taken(64)
    assert (refused.value.kernel, refused.value.config) == (kind.__name__, _Other(1))
    # The picks a GPU measured, stored for this device, as a fresh process finds them: each launch's config.
    timing = tuning.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, tuple(
        (launch.keyed, tuning.Timings({launch.config: timing})) for launch in found))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    stored, tuned, path = fresh(READ, with_foreign(picks), cache_dir=tmp_path / "cache", flags=flags)
    assert path.startswith(str(tmp_path / "cache" / "autotune" / "jaxlib-")) and path.endswith(".json")
    assert stored == heuristics and tuned is True
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    repeatable, settled, _ = fresh(READ, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == heuristics and settled is False


READ_TWO = """
import json, sys
import jax
from test_tuning import stored_here
from test_tuning_store import TILE, _HookedKernel
from dew.nn.kernels import generation, tuning
# The picks argv[1] holds stored first, where given.
if len(sys.argv) > 1:
    stored_here(sys.argv[1])
with tuning.reading(), generation.seen() as found:
    jax.make_jaxpr(lambda x: _HookedKernel()(x, None))(TILE)
print(json.dumps([each.config for each in found]))
"""


def test_a_fresh_process_takes_a_two_config_launchs_stored_pick_over_its_heuristic(tmp_path):
    """A launch of two configs (test_tuning_store's `_HookedKernel`: its heuristic and one other), its
    device's stored pick the other: a fresh process reading picks (`tuning.reading`) launches the stored
    config, never its heuristic, which a process ignoring its picks would; under deterministic ops it reads
    none and launches its heuristic."""
    from test_tuning_store import TILE, _HookedKernel

    op = _HookedKernel()
    keyed = op.keyed(op.bind(TILE, None))
    heuristic = keyed.heuristics_config
    other = next(config for config in keyed.autotuning_configs if config != heuristic)
    timing = tuning.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, ((keyed, tuning.Timings({other: timing})),))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    assert fresh(READ_TWO, picks, cache_dir=tmp_path / "cache", flags=flags) == [other]
    repeatable = fresh(READ_TWO, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == [heuristic]


def with_foreign(text: str) -> str:
    """Also offer an unknown kernel and one missing an operand from its current signature."""
    stored = json.loads(text)
    entry = stored["data"][0]
    arguments = entry["arguments"].copy()
    del arguments[next(iter(arguments))]
    unknown = {**entry["op"], "dataclass": "dew.nn.kernels.another_branch:Kernel"}
    stored["data"].extend(({**entry, "arguments": arguments}, {**entry, "op": unknown}))
    return json.dumps(stored)


def test_a_step_settles_each_distinct_launch_once():
    """A second scan with the same signatures adds calls without adding tuning work: a held span's replay
    reports its first launch to each scan's tuner, and a launch refused at its config takes another."""
    def scans(*args):
        return loss(*args) + loss(2 * args[0], *args[1:])

    def observed(function):
        with generation.assumed("sm80"), generation.seen() as calls:
            jax.make_jaxpr(jax.grad(function, argnums=(0, 1, 2, 3, 4, 5)))(*_shapes(64))
        return calls

    def signatures(calls):
        return [(type(call.op), call.keyed.autotuning_cache_key) for call in calls]

    with refusals.scope(), generation.assumed("sm80"):
        one = observed(loss)
        # A launch a refusal steps to another config (`Relieved.relief`), and each launch of its kind.
        kind = next(type(call.op) for call in one if len(relief(call)) > 1)

        def states(calls):
            return [call for call in calls if type(call.op) is kind]

        firsts = states(one)
        refusals.refuse([("unrelated", 1, {"another"})])
        two = observed(scans)
        # Replaying a held span reports its original keyed launch to each scan's tuner.
        both = states(two)
        assert firsts and len(both) == 2 * len(firsts)
        assert {id(each.keyed) for each in both} == {id(first.keyed) for first in firsts}
        first = firsts[0]
        refusals.refuse_launch(first.op, first.arguments, first.config, {"kernel"})
        assert states(observed(loss))[0].config != first.config
    expected = set(signatures(one))
    assert expected and len(two) > len(one)
    for calls in (one, two):
        reached = tuning_run.Reach(tuple(calls), ())
        choices = signatures(reached.launches)
        assert len(choices) == len(expected) and set(choices) == expected
        _, groups = tuning_run._agreed_reach(reached)
        assert signatures(group[0] for group in groups) == choices


def _certified(frame: int) -> tuple[assembled.Binary, ...]:
    """Two entries of one launch. Only the second may require a stack frame."""
    first = assembled.Binary("kernel", "launch", 168, 0, "triton")
    return first, dataclasses.replace(first, index="1", frame=frame)


def test_a_verdicts_records_are_written_once_by_concurrent_writers(tmp_path):
    """Both records are immutable and every writer observes rejection once it is published."""
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Barrier(8)

    def store(index):
        with verdict_store.verdicts_kept_in(str(tmp_path)):
            ready.wait()
            return verdict_store.store_verdict("sm90", "launch key", _certified(64 * (index % 2)))

    def records():
        directory = verdict_store._records_dir("sm90")
        return [os.stat(verdict_store._record_path(directory, kind, "launch key")).st_ino
                for kind in (verdict_store.ACCEPTED, verdict_store.REFUSED)]

    with ThreadPoolExecutor(8) as pool:
        returned = list(pool.map(store, range(8)))
    assert returned[1::2] == [_certified(64)] * 4
    with verdict_store.verdicts_kept_in(str(tmp_path)):
        before = records()
        verdict_store.store_verdict("sm90", "launch key", _certified(0))
        assert records() == before and verdict_store.stored_verdict("sm90", "launch key") == _certified(64)


def _hold_slot(gate, *, reserved: int = 0, collective: bool = False, behind_bg: bool = False,
               order_key: tuple[int, str, str] = (0, "", "hold")
               ) -> tuple[threading.Thread, threading.Event, threading.Event]:
    from dew.nn.kernels import admission

    entered, release = threading.Event(), threading.Event()

    def worker():
        if collective:
            with gate.held_collective(reserved=reserved, order_key=order_key):
                entered.set()
                release.wait(10)
        else:
            ctx = admission.behind(admission.Behind()) if behind_bg else contextlib.nullcontext()
            with ctx, gate.held(reserved=reserved):
                entered.set()
                release.wait(10)

    thread = threading.Thread(target=worker)
    thread.start()
    return thread, entered, release


def test_compile_slots_charge_host_memory_and_order_collective_attempts():
    """`CompileSlots` enforces host-RAM and CPU reservations across local, behind, and collective compiles
    through one owner (draining conflicting work before collective admission; a step's compile waiting for one
    behind the steps where host RAM holds not both, never for its slot), and `_ordered_attempts` executes
    multi-process collective compiles strictly in agreed order while overlapping local-only compiles."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    gate = admission.CompileSlots(lambda: 4, available_memory=lambda: 300 * mib)

    # 1. Local holds 200/300 MiB -> arriving 200 MiB collective waits until local drains.
    t_loc, loc_in, loc_rel = _hold_slot(gate, reserved=200 * mib)
    assert loc_in.wait(5)
    t_col, col_in, col_rel = _hold_slot(gate, reserved=200 * mib, collective=True)
    time.sleep(0.05)
    assert not col_in.is_set(), "collective compile must wait while conflicting local work holds budget"
    loc_rel.set()
    t_loc.join(5)
    assert col_in.wait(5)

    # 2. Collective holds 200/300 MiB -> 100 MiB local fits; 200 MiB local & 2nd 200 MiB collective wait.
    t_small, small_in, small_rel = _hold_slot(gate, reserved=100 * mib)
    assert small_in.wait(5), "100 MiB local compile should fit alongside 200 MiB collective in 300 MiB"
    small_rel.set()
    t_small.join(5)
    t_big, big_in, big_rel = _hold_slot(gate, reserved=200 * mib)
    t_col2, col2_in, col2_rel = _hold_slot(gate, reserved=200 * mib, collective=True)
    time.sleep(0.05)
    assert not big_in.is_set() and not col2_in.is_set()
    col_rel.set()
    t_col.join(5)
    for done_event in (big_rel, col2_rel):
        done_event.set()
    assert big_in.wait(5) and col2_in.wait(5)
    for thread in (t_big, t_col2):
        thread.join(5)

    # 3. One slot, held behind the steps: a step's compile goes at once, the next step's waits for it alone,
    # and another behind the steps for both kinds, each of one process or several. A server of one slot waited
    # out the compile behind it before its next step's (row 21524).
    kinds = ({}, {"collective": True})
    for behind, steps in itertools.product(({"behind_bg": True},
                                            {"collective": True, "order_key": (1, "", "behind")}), kinds):
        one_cpu = admission.CompileSlots(lambda: 1)
        t_behind, behind_in, behind_rel = _hold_slot(one_cpu, **behind)
        assert behind_in.wait(5)
        t_step, step_in, step_rel = _hold_slot(one_cpu, **steps)
        assert step_in.wait(5), f"a step's compile {steps} waited for one behind it {behind}"
        t_next, next_in, next_rel = _hold_slot(one_cpu, **steps)
        t_later, later_in, later_rel = _hold_slot(one_cpu, **behind)
        time.sleep(0.05)
        assert not next_in.is_set() and not later_in.is_set()
        step_rel.set()
        assert next_in.wait(5) and not later_in.is_set()
        for done_event in (behind_rel, next_rel, later_rel):
            done_event.set()
        assert later_in.wait(5)
        for thread in (t_behind, t_step, t_next, t_later):
            thread.join(5)
        assert (one_cpu._waited, one_cpu._behind) == (0, 0)
    # Host RAM counts both kinds: a step's compile waits for one behind it that leaves it no room.
    for steps in kinds:
        t_behind, behind_in, behind_rel = _hold_slot(gate, reserved=200 * mib, behind_bg=True)
        assert behind_in.wait(5)
        t_step, step_in, step_rel = _hold_slot(gate, reserved=200 * mib, **steps)
        time.sleep(0.05)
        assert not step_in.is_set(), "a step's compile must wait for host RAM one behind it holds"
        behind_rel.set()
        step_rel.set()
        assert step_in.wait(5)
        for thread in (t_behind, t_step):
            thread.join(5)

    # 4. Multi-process collective compiles run strictly in agreed order while local-only compiles overlap.
    col_active, col_peak, col_order = [0], [0], []
    local_overlapped, col_entered, col_lock = threading.Event(), threading.Event(), threading.Lock()

    def run_stub(tag: str) -> compiling.Attempt:
        if tag in ("a", "b"):
            with col_lock:
                col_active[0] += 1
                col_peak[0] = max(col_peak[0], col_active[0])
                col_order.append(tag)
            col_entered.set()
            local_overlapped.wait(timeout=1.0)
            with col_lock:
                col_active[0] -= 1
        elif col_entered.wait(timeout=1.0):
            local_overlapped.set()
        return compiling.Attempt(None)

    with admission.using_slots(admission.CompileSlots(lambda: 2)):
        settled = compiling._ordered_attempts(
            ["a", "b", "c"], (contextlib.nullcontext,) * 3, [1, 0], [2], run_stub, max_workers=2)
    assert len(settled) == 3 and col_peak[0] == 1 and col_order == ["b", "a"], (col_peak, col_order)
    assert local_overlapped.is_set(), "local-only compile must overlap collective sequence"


def _two_rank_stream_vote(
    on_round: Callable[[int, int, bool], None] | None = None, *, size: int = 2,
    on_pair: Callable[[int, int, bool, bool], None] | None = None,
):
    """Build a real `size`-rank round transport `(make_vote, rounds)` with an optional hook."""
    vote_lock, round_words, round_ready, rank_round = threading.Lock(), {}, {}, {}

    def make_vote(rank: int):
        rank_round[rank] = 0

        def vote(_phase: str, word: str) -> list[str]:
            step = rank_round[rank]
            rank_round[rank] += 1
            if word.startswith("= ") and (on_round is not None or on_pair is not None):
                bits = json.loads(word[2:])
                if on_round is not None:
                    on_round(rank, step, bool(bits[0]))
                if on_pair is not None:
                    on_pair(rank, step, bool(bits[0]), bool(bits[1]))
            with vote_lock:
                words = round_words.setdefault(step, {})
                event = round_ready.setdefault(step, threading.Event())
                words[rank] = word
                if len(words) == size:
                    event.set()
            assert event.wait(5), f"{size}-rank vote {step} timed out"
            return [round_words[step][r] for r in sorted(round_words[step])]

        return vote

    return make_vote, rank_round


def _hold_first_round_hook(rank_slots, target_rank: int, expected_bytes: int,
                           held_event: threading.Event) -> Callable[[int, int, bool], None]:
    """Signal `held_event` once `target_rank` tentatively holds `expected_bytes` on vote round 0."""
    def hook(rank: int, step: int, acquired: bool) -> None:
        if step == 0 and rank == target_rank:
            assert acquired and rank_slots[target_rank]._total_reserved() == expected_bytes
            held_event.set()

    return hook


def _rendezvous_attempt(gate, peaks: list[int], rank: int, barrier: threading.Barrier, *,
                        order: list[str] | None = None, order_lock=None,
                        label: str | None = None, wait_before: threading.Event | None = None):
    """Return an `_ordered_attempts` callback recording peak RAM, optional Rank-0 order, and barrier sync."""
    from dew.nn.kernels import compiling

    def run(_tag: str) -> compiling.Attempt:
        peaks[rank] = max(peaks[rank], gate._reserved)
        if wait_before is not None:
            assert wait_before.wait(5)
        if order is not None and order_lock is not None and label is not None:
            with order_lock:
                order.append(label)
        barrier.wait()
        return compiling.Attempt(None)

    return run


def test_two_concurrent_pooled_streams_order_first_and_later_phases_without_deadlock_or_livelock():
    """Two distinct pooled streams (`scoring-behind/0` and `scoring-behind/1`) sharing two 300-MiB ranks
    resolve opposite-order first-ticket contention (`200+200 > 300`), overlap in XLA when fitting
    (`100+150 <= 300`), and resolve later-phase contention (`250+250 > 300`), and two concurrent foreground
    pooled callers likewise resolve opposite-order contention through `CompileSlots.acquire_collective`."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    rank_slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(2)]
    peaks = [0, 0]
    r0_b_held, r1_a_held = threading.Event(), threading.Event()
    a1_bar, b1_bar = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5)
    fit_bar = threading.Barrier(4, timeout=5)
    a2_bar, b2_bar = threading.Barrier(2, timeout=5), threading.Barrier(2, timeout=5)
    order: list[str] = []
    order_lock = threading.Lock()
    errors: list[BaseException] = []

    vote_a, rounds_a = _two_rank_stream_vote(_hold_first_round_hook(rank_slots, 1, 200 * mib, r1_a_held))
    vote_b, rounds_b = _two_rank_stream_vote(_hold_first_round_hook(rank_slots, 0, 200 * mib, r0_b_held))

    def run_stream(rank: int, stream: str, make_vote, first_bar: threading.Barrier,
                   fit_bytes: int, second_bar: threading.Barrier) -> None:
        gate, rank_vote = rank_slots[rank], make_vote(rank)
        try:
            if rank == 0 and stream.endswith("/0"):
                assert r0_b_held.wait(5)
            elif rank == 1 and stream.endswith("/1"):
                assert r1_a_held.wait(5)
            first_adm = admission.Admission(
                force_collective=True, order_key=(1, stream), agree_all=rank_vote)
            with admission.using_slots(gate), admission.admitting_behind(first_adm):
                compiling._ordered_attempts(
                    ["first"], (contextlib.nullcontext,), [0], [],
                    _rendezvous_attempt(
                        gate, peaks, rank, first_bar, order=order, order_lock=order_lock,
                        label=f"first:{stream}" if rank == 0 else None),
                    collective_bytes=200 * mib)
            overlap = admission.Admission(
                force_collective=True, order_key=(1, stream), agree_all=rank_vote)
            with admission.using_slots(gate), admission.admitting_behind(overlap):
                compiling._ordered_attempts(
                    ["fit"], (contextlib.nullcontext,), [0], [],
                    _rendezvous_attempt(gate, peaks, rank, fit_bar), collective_bytes=fit_bytes)
                compiling._ordered_attempts(
                    ["second"], (contextlib.nullcontext,), [0], [],
                    _rendezvous_attempt(
                        gate, peaks, rank, second_bar, order=order, order_lock=order_lock,
                        label=f"second:{stream}" if rank == 0 else None),
                    collective_bytes=250 * mib)
        except BaseException as failure:
            errors.append(failure)

    workers = [
        threading.Thread(target=run_stream,
                         args=(rank, "scoring-behind/0", vote_a, a1_bar, 100 * mib, a2_bar))
        for rank in range(2)
    ] + [
        threading.Thread(target=run_stream,
                         args=(rank, "scoring-behind/1", vote_b, b1_bar, 150 * mib, b2_bar))
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(15)
    assert not errors, errors
    assert order[:2] == ["first:scoring-behind/0", "first:scoring-behind/1"], (order, rounds_a, rounds_b)
    assert set(order[2:]) == {"second:scoring-behind/0", "second:scoring-behind/1"} and len(order) == 4
    assert all(peak <= 300 * mib for peak in peaks), peaks
    assert all(gate._active() == 0 and gate._reserved == 0 and not gate._pending_collective
               for gate in rank_slots)


def _run_pair(fn: Callable[[int], None]) -> None:
    """`fn` of each of two ranks, each on a thread of its own."""
    workers = [threading.Thread(target=fn, args=(rank,)) for rank in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)


def _check_tentative_kind_split_and_promotion() -> None:
    """On cap=1, foreground compiles bypass a speculative collective's tentative slot, obey shared RAM, and
    promoted-behind tickets retain logical foreground occupancy after a concurrent step releases (21579)."""
    from dew.nn.kernels import admission

    slots = admission.CompileSlots(lambda: 1, available_memory=lambda: 100)
    in_vote, rel_vote, prom_in, rel_prom, fg_in, fg_rel, heavy_in, nxt_in = (
        threading.Event() for _ in range(8))
    counts: list[tuple[int, int, int]] = []

    def bg_vote(_p: str, word: str) -> list[str]:
        assert json.loads(word[2:])[0] and (in_vote.set() or True) and rel_vote.wait(5)
        return [word, "= [true, true, false, true]"]

    def hold(reserved: int, entered: threading.Event, release: threading.Event | None = None) -> None:
        with slots.held(reserved=reserved):
            entered.set()
            if release is not None:
                release.wait(5)

    def run_bg() -> None:
        with slots.held_collective(reserved=60, order_key=(1, "", "spec"), agree_all=bg_vote):
            counts.append((slots._waited, slots._behind, slots._promoted_behind))
            prom_in.set()
            assert rel_prom.wait(5)

    bg_t, heavy_t, fg_t, nxt_t = (
        threading.Thread(target=fn, args=a, daemon=True) for fn, a in (
            (run_bg, ()), (hold, (50, heavy_in)), (hold, (30, fg_in, fg_rel)), (hold, (10, nxt_in))))
    try:
        bg_t.start()
        assert in_vote.wait(5)
        heavy_t.start()
        time.sleep(0.05)
        assert not heavy_in.is_set()
        fg_t.start()
        assert fg_in.wait(2), "foreground stalled behind speculative collective's tentative slot"
        rel_vote.set()
        assert prom_in.wait(5) and counts == [(1, 1, 1)]
        fg_rel.set()
        fg_t.join(5)
        nxt_t.start()
        time.sleep(0.05)
        assert not nxt_in.is_set(), "promoted-behind ticket must still block a new foreground compile"
        rel_prom.set()
        bg_t.join(5)
        assert nxt_in.wait(5) and heavy_in.wait(5)
    finally:
        for gate in (rel_vote, fg_rel, rel_prom):
            gate.set()
        for done in (bg_t, fg_t, nxt_t, heavy_t):
            if done.ident is not None:
                done.join(5)
    assert slots._total_active() == 0 and slots._promoted_behind == 0 and slots._total_reserved() == 0
    _check_promoted_vs_fg_collectives(admission)


def _check_promoted_vs_fg_collectives(admission) -> None:
    """Staggered 2-rank promoted collective beside a blocked foreground collective vote commits cleanly."""
    r0, r1 = admission.CompileSlots(lambda: 1), admission.CompileSlots(lambda: 1)
    a0_in, b0_in, a_bar, errs = threading.Event(), threading.Event(), threading.Barrier(2), []
    va, _ = _two_rank_stream_vote(on_round=lambda rk, _s, acq: a0_in.set() if rk == 0 and acq else None)
    vb, _ = _two_rank_stream_vote(on_round=lambda rk, _s, acq: b0_in.set() if rk == 0 and acq else None)

    def held_on(s, key, vote, *, bar=None, awaited: bool = False) -> None:
        try:
            ctx = admission.behind(aw := admission.Behind[None]()) if awaited else contextlib.nullcontext()
            if awaited:
                aw.awaited = True
            with ctx, s.held_collective(reserved=30, order_key=key, agree_all=vote):
                if bar is not None:
                    bar.wait(timeout=5)
        except BaseException as exc:
            errs.append(exc)

    def r1_ab() -> None:
        held_on(r1, (1, "sa", "a"), va(1), bar=a_bar, awaited=True)
        held_on(r1, (0, "sb", "b"), vb(1))

    threads = [threading.Thread(target=fn, daemon=True) for fn in (
        lambda: held_on(r0, (1, "sa", "a"), va(0), bar=a_bar),
        lambda: held_on(r0, (0, "sb", "b"), vb(0)), r1_ab)]
    for starter, gate in ((threads[0], a0_in), (threads[1], b0_in)):
        starter.start()
        assert gate.wait(5)
    assert r0._tentative_behind == 1 and r0._tentative_waited == 1
    threads[2].start()
    for thread in threads:
        thread.join(5)
        assert not thread.is_alive()
    assert not errs and r0._total_active() == 0 and r1._total_active() == 0


def test_a_collective_compile_a_step_waits_on_is_the_steps_on_every_rank():
    """A collective compile behind the steps compiles, and counts, as a step's own on every rank once their
    steps wait on it, whichever rank's does first, while other work behind the steps holds each rank's one
    slot throughout (row 21524)."""
    from dew.nn.kernels import admission, compiling

    low_cpu = jax.jit(lambda a: a + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    one_each = [admission.CompileSlots(lambda: 1) for _ in range(2)]
    others = [_hold_slot(slots, behind_bg=True) for slots in one_each]
    assert all(entered.wait(5) for _, entered, _ in others)
    refused, retrying = [threading.Event(), threading.Event()], threading.Event()

    def voting(rank: int, step: int, acquired: bool, fits_committed: bool) -> None:
        if step == 0:
            assert not acquired and not fits_committed
            refused[rank].set()
        elif rank == 0:
            retrying.set()

    take_vote, _ = _two_rank_stream_vote(on_pair=voting)
    counted: list[tuple[int, int]] = []
    taken: list[compiling.Attempt | None] = [None, None]

    def run_taken(rank: int) -> None:
        def compile_one(_lowered, _options) -> compiling.Attempt:
            counted.append((one_each[rank]._waited, one_each[rank]._behind))
            return compiling.Attempt(None)

        with (admission.using_slots(one_each[rank]),
              compiling.Prefetch[str](2, compile_one=compile_one, agree_all=take_vote(rank)) as pf):
            assert pf.submit("queued", low_cpu, None)
            # Both ranks have voted it out of room before the first's step comes to take it, and the first is
            # back at their vote, heard by none, before the second's does.
            assert all(vote.wait(5) for vote in refused)
            if rank == 1:
                assert retrying.wait(5)
            assert not counted, "work no step waits on must wait for the slot"
            taken[rank] = pf.take("queued", low_cpu, None)

    # One whose step waits as they first vote, its peer's yet to: both count it a step's, so the next step's
    # compile waits for it and no number of them runs at once.
    early_vote, _ = _two_rank_stream_vote()
    leaves = [admission.Behind[None](), admission.Behind[None]()]
    leaves[0].awaited = True

    def run_early(rank: int) -> None:
        with (admission.behind(leaves[rank]),
              one_each[rank].held_collective(reserved=0, order_key=(1, "", "early"),
                                             agree_all=early_vote(rank))):
            counted.append((one_each[rank]._waited, one_each[rank]._behind))
            t_next, next_in, next_rel = _hold_slot(one_each[rank])
            time.sleep(0.05)
            assert not next_in.is_set()
            next_rel.set()
        t_next.join(5)

    try:
        for run in (run_taken, run_early):
            counted.clear()
            _run_pair(run)
            assert counted == [(1, 1)] * 2, "a step waited out the work behind it, or took none of its slots"
        assert all(out is not None for out in taken), taken
        assert [slots._behind for slots in one_each] == [1, 1]
    finally:
        for _, _, release in others:
            release.set()
        for thread, _, _ in others:
            thread.join(5)
    assert all(slots._active() == 0 for slots in one_each)
    _check_tentative_kind_split_and_promotion()
