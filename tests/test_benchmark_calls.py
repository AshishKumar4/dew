"""`dew.telemetry.benchmark`: calls timed from the call until their output is ready, after warm-up
runs that compile what they trace, laid out by label as tutorial 04 lays out its samplers; and the
process's resident memory as the memory benchmarks read it."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sampling_gate import FALSE_RED
from tool_support import run_from

from dew.telemetry.benchmark import benchmark


class Slow:
    """An output that is ready a known time after it is returned, as a dispatched computation is."""

    def __init__(self, seconds):
        self.seconds = seconds

    def block_until_ready(self):
        time.sleep(self.seconds)
        return self


AT_RUN = "times calls on this GPU, which no prepare can time: no check-1 site"
"""Why a timing test here compiles at its run (`compiles_at_run`)."""


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_benchmark_times_each_call_until_its_output_is_ready_after_untimed_warm_ups():
    traced = []

    @jax.jit
    def step(x):
        traced.append(1)
        return jnp.cumsum(x) * 2

    x = jnp.arange(8.0)
    measured = benchmark({"cumsum": lambda: step(x), "slow": lambda: Slow(0.05)}, warmup=2, repeats=3)
    assert len(traced) == 1, "the warm-up compiles once and no timed run traces again"
    assert [len(measured.seconds[label]) for label in ("cumsum", "slow")] == [3, 3]
    assert min(measured.seconds["slow"]) >= 0.05, "the wait for the output is timed"
    np.testing.assert_array_equal(np.asarray(measured.outputs["cumsum"]), np.cumsum(np.arange(8.0)) * 2)
    assert measured.median("slow") == sorted(measured.seconds["slow"])[1]
    with pytest.raises(ValueError):
        benchmark({"cumsum": lambda: step(x)}, repeats=0)


def test_a_carried_window_hands_each_call_the_last_state_and_times_the_wait_for_it():
    """Calls that carry a state get the state the last returned; one window waits once at its end,
    each call's wait inside it, and a window of samples waits on every call, one sample apiece."""
    from dew.telemetry.benchmark import carried

    def step(carried_state):
        count, _ = carried_state
        return count + 1, Slow(0.02)

    (count, _), (window,) = carried(step, (0, None), 3)
    assert count == 3 and window >= 0.02
    (count, _), each = carried(step, (count, None), 2, each=True)
    assert count == 5 and len(each) == 2 and min(each) >= 0.02
    with pytest.raises(ValueError):
        carried(step, (0, None), 0)


def test_pair_labels_lay_out_as_rows_by_columns_in_one_unit():
    """Medians laid out by label: pairs as a grid of rows by columns, a pair that never ran left
    empty, and one unit a table, milliseconds until a median reaches ten seconds."""
    from dew.telemetry.benchmark import Benchmark

    measured = Benchmark({("euler", "4 steps"): (0.002, 0.001, 0.003), ("euler", "8 steps"): (0.004,),
                          ("heun", "8 steps"): (1.0115,)}, {})
    # Each column right-aligned: every cell ends where its column's label ends, at least two spaces
    # past the column before; a pair that never ran leaves its cell blank.
    header, euler, heun = measured.table().splitlines()
    ends = [header.index(label) + len(label) for label in ("4 steps", "8 steps")]
    assert euler.startswith("euler") and heun.startswith("heun")
    assert [euler.index(cell) + len(cell) for cell in ("2.0 ms", "4.0 ms")] == ends
    assert heun.index("1,011.5 ms") + len("1,011.5 ms") == ends[1] and not heun[len("heun"):ends[0]].strip()
    # Two spaces at least between columns: each cell starts two past the end of the column before it,
    # the row labels' column as wide as its widest label, a blank cell's column included.
    bounds = [max(len("euler"), len("heun")), *ends]
    for line, cells in ((header, ("4 steps", "8 steps")), (euler, ("2.0 ms", "4.0 ms")),
                        (heun, (None, "1,011.5 ms"))):
        for column, cell in enumerate(cells):
            if cell is not None:
                assert line.index(cell) >= bounds[column] + 2, line
    html = measured._repr_html_()
    assert "<th>heun</th>" in html and "1,011.5 ms" in html and html.count("<td") == 4
    slow = Benchmark({"sample": (12.0, 14.0, 13.0), "<script>": (1.0,)}, {})
    # A median of ten seconds or more and its column in seconds, the column right-aligned.
    header, *rows = slow.table().splitlines()
    assert [row.split()[0] for row in rows] == ["sample", "<script>"]
    assert [row.rstrip()[-len(cell):] for row, cell in zip(rows, ("13.0 s", "1.0 s"), strict=True)] == [
        "13.0 s", "1.0 s"]
    assert {len(row.rstrip()) for row in rows} == {len(header.rstrip())}
    assert "&lt;script&gt;" in slow._repr_html_()


class Scheduled:
    """The host's clock as `dew.telemetry.benchmark` reads it (`time.perf_counter`, its seam), advanced by
    the calls it times alone: each by its sleep and the delay a seeded scheduler adds past it, as a busy
    host's do (row 3793's measurements). Outside a burst a call is late by 0.1 to 1.5 ms; a burst, which
    one call in 30 begins, makes 20 calls 1 to 8 ms late and one in ten of them 12 to 40 ms, at most
    `long` such a run. No delay is negative: a sleep returns no sooner than asked."""

    def __init__(self, seed: int, long: int = 15):
        self.rng, self.now, self.burst, self.long = np.random.default_rng(seed), 0.0, 0, long

    def read(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if not self.burst and self.rng.random() < 1 / 30:
            self.burst = 20
        if not self.burst:
            late = self.rng.uniform(1e-4, 1.5e-3)
        elif self.long and self.rng.random() < 0.1:
            self.long, late = self.long - 1, self.rng.uniform(0.012, 0.040)
        else:
            late = self.rng.uniform(1e-3, 8e-3)
        self.burst = max(self.burst - 1, 0)
        self.now += seconds + late


def scheduled(monkeypatch, seed: int) -> Scheduled:
    """A seeded `Scheduled` clock that `compared` reads in place of the host's."""
    from dew.telemetry import benchmark

    clock = Scheduled(seed)
    monkeypatch.setattr(benchmark.time, "perf_counter", clock.read)
    return clock


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_comparison_reads_two_arms_paired_and_role_swapped_against_their_own_noise(monkeypatch):
    """Two calls compared (`compared`): one taking four times the other's 12 ms, timed in role-swapped
    pairs, read as their paired ratio, and the faster call against itself (its A/A), each interval at a
    level of 1 - FALSE_RED / 2 over 64 pairs (`_median_rank`: the 16th smallest and largest), on a host
    whose scheduler bursts (`Scheduled`, seed 3, where 24 pairs at 95% left 1 out of the A/A's interval).
    The A/A's holds 1 but for 2.4e-5 of the coins that order its pairs, its ratios' sides fair coins
    whatever the delays. The pair's starts at most at 4 but for 1.2e-5 of them: a ratio passes 4 only
    where the coin gave the slower call the larger delay, so 49 do with chance P(Bin(64, 1/2) >= 49). And
    the pair's lies above the A/A's whatever the coins: a ratio reaches 2, the arms' geometric middle,
    only where a faster call is 12 ms late, and an A/A's only where either is, so the intervals meet only
    where 16 calls are, one more than the scheduler makes a run: an interval apart from 1 and from the
    A/A's is a difference the placement does not make (row 3616, the kernel challenge's method: one-sided
    runs moved -0.6% to +0.6% whatever the change)."""
    from dew.telemetry.benchmark import compared

    clock = scheduled(monkeypatch, 3)

    def slow():
        clock.sleep(0.048)
        return jnp.zeros(())

    def fast():
        clock.sleep(0.012)
        return jnp.zeros(())

    result = compared(slow, fast, pairs=64, warmup=1, level=1 - FALSE_RED / 2)
    low, _ = result.interval
    alone_low, alone_high = result.alone
    assert alone_low <= 1.0 <= alone_high < low <= 4.0 and result.differs


@pytest.mark.parametrize(("ratios", "alone", "level", "ratio", "interval", "noise", "differs"), [
    # Six pairs at 0.95 hold their median between their least and greatest (rank 1). Every value a binary
    # float holds exactly, so medians and ends are their literals.
    ((1.3125, 1.28125, 1.296875, 1.34375, 1.265625, 1.328125),
     (0.984375, 1.015625, 1.0, 1.03125, 0.96875, 1.0), 0.95, 1.3046875, (1.265625, 1.34375),
     (0.96875, 1.03125), True),
    # Ten pairs at 0.95 between their second least and second greatest (rank 2): the outlier at 0.96875 leaves
    # the interval apart from 1.
    ((1.09375, 1.125, 1.109375, 1.140625, 0.96875, 1.078125, 1.125, 1.09375, 1.109375, 1.15625),
     (1.0, 0.984375, 1.015625, 1.0, 1.03125, 0.96875, 1.0, 1.015625, 0.984375, 1.0), 0.95, 1.109375,
     (1.078125, 1.140625), (0.984375, 1.015625), True),
    # The same ten at 0.99 (rank 1): the outlier holds 1, so nothing differs.
    ((1.09375, 1.125, 1.109375, 1.140625, 0.96875, 1.078125, 1.125, 1.09375, 1.109375, 1.15625),
     (1.0, 0.984375, 1.015625, 1.0, 1.03125, 0.96875, 1.0, 1.015625, 0.984375, 1.0), 0.99, 1.109375,
     (0.96875, 1.15625), (0.96875, 1.03125), False),
    # Apart from 1 but within the A/A's noise: the placement's own, not a difference.
    ((1.03125, 1.046875, 1.0625, 1.03125, 1.078125, 1.046875),
     (0.9375, 1.078125, 1.0, 0.96875, 1.03125, 1.015625), 0.95, 1.046875, (1.03125, 1.078125),
     (0.9375, 1.078125), False),
    # Holding 1, though apart from the A/A's: chance accounts for it.
    ((0.984375, 1.015625, 1.03125, 1.046875, 1.0625, 1.03125),
     (0.96875, 0.984375, 0.984375, 0.96875, 0.984375, 0.984375), 0.95, 1.03125, (0.984375, 1.0625),
     (0.96875, 0.984375), False),
    # Ties at the ends.
    ((1.25,) * 6, (1.0,) * 6, 0.95, 1.25, (1.25, 1.25), (1.0, 1.0), True),
])
def test_paired_ratios_are_judged_against_their_a_a_by_one_rule(ratios, alone, level, ratio, interval,
                                                                  noise, differs):
    """`judged`, the one judgment `compared` and a timing window (tools/timing.py) read a time by: the paired
    ratios' median, the interval their order statistics hold it in at `level` (`_median_rank`), the A/A's
    interval beside it, and a difference only where the interval lies apart from 1 and outside the A/A's."""
    from dew.telemetry.benchmark import judged

    judgment = judged(ratios, alone, level=level)
    assert (judgment.ratio, judgment.interval, judgment.alone, judgment.differs) == (
        ratio, interval, noise, differs)


def test_ratios_too_few_for_an_interval_at_their_level_are_refused_and_six_are_not():
    """Five pairs hold their median at 0.9375 at most, so `judged` refuses them at 0.95, either side short
    (the call's or the A/A's), as `_median_rank` does; six it judges."""
    from dew.telemetry.benchmark import judged

    six = (1.0, 1.1, 1.2, 1.3, 1.4, 1.5)
    with pytest.raises(ValueError):
        judged(six[:5], six)
    with pytest.raises(ValueError):
        judged(six, six[:5])
    assert judged(six, six).interval == (1.0, 1.5)


def test_a_medians_rank_holds_it_at_its_level_and_no_higher_rank_does():
    """`_median_rank`'s k-th smallest and largest of n values hold their median with chance
    1 - 2 P(Bin(n, 1/2) < k) (the sign test, any continuous distribution): at least the level, and the next
    rank's short of it, at every count from the fewest that reach the level to 400; fewer refuse."""
    from scipy import stats

    from dew.telemetry.benchmark import _median_rank

    for level in (0.95, 0.999, 1 - FALSE_RED / 2):
        fewest = next(count for count in range(1, 64) if 1 - 2.0 ** (1 - count) >= level)
        with pytest.raises(ValueError):
            _median_rank(fewest - 1, level)
        for count in range(fewest, 401):
            rank = _median_rank(count, level)
            assert 1 - 2 * stats.binom.cdf(rank - 1, count, 0.5) >= level
            assert rank == (count + 1) // 2 or 1 - 2 * stats.binom.cdf(rank, count, 0.5) < level


NEIGHBOURED = """
import ctypes
import json
import mmap

import numpy as np

from dew.telemetry.benchmark import resident_memory, resident_peak

# The heap serves 64 MiB (glibc's M_MMAP_THRESHOLD, -3), and a freed 64 MiB block stays resident under
# a live one: memory a process's earlier work left for its allocator to hand out again.
ctypes.CDLL(None).mallopt(-3, 1 << 30)
held = np.ones(64 * 2**20, np.uint8)
guard = np.ones(2**20, np.uint8)
del held
# A new private mapping is pages no allocator held: the kernel hands each in as it is written.
size = 64 * 2**20
with mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as pages, resident_peak() as peak:
    before = resident_memory()
    for offset in range(0, size, mmap.PAGESIZE):
        pages[offset] = 1
    after = resident_memory()
ended = resident_memory()["Anonymous"] - peak.before["Anonymous"]
# An array of the freed block's size, which the allocator serves from it: its bytes, which no new page holds.
with resident_peak() as allocated:
    again = np.ones(64 * 2**20, np.uint8)
print(json.dumps({"before": before, "after": after, "size": size, "rise": peak.rise("Anonymous"),
                  "ended": ended, "allocated": allocated.rise("Allocated")}))
"""


def test_resident_memory_reads_the_kernel_fields_in_bytes_and_sees_an_allocation():
    """Each of the kernel's page-counted memory fields in bytes under its own name: 64 MiB of new pages
    written through raise the anonymous resident memory by all of it, read exactly however many CPUs the
    writer ran on (where the kernel's running counters lagged by a batch a CPU), even in a process whose
    allocator holds a freed block of that size resident, which an array of that size would be served from
    without a new page; and a region's peak (`resident_peak`) holds the pages it holds as it ends, which
    the reading after they are unmapped no longer does. Over the bytes the allocator holds allocated
    (`allocated_memory`), a region's peak rises by such an array, served from the freed block, by all of
    it (rows 5266, 5562: a tree held home after an identical one was freed rose by under a fiftieth of
    itself in resident pages)."""
    import json
    import subprocess
    import sys

    measured = json.loads(subprocess.run([sys.executable, "-c", NEIGHBOURED], check=True, capture_output=True,
                                         text=True).stdout.splitlines()[-1])
    before, after, size = measured["before"], measured["after"], measured["size"]
    assert {"Rss", "Anonymous"} <= set(before)
    assert after["Anonymous"] >= before["Anonymous"] + size
    assert after["Rss"] >= after["Anonymous"]
    assert measured["rise"] >= size > measured["ended"]
    assert measured["allocated"] >= size


DEVICE_TIMED = """
import json, sys
import jax, jax.numpy as jnp
from dew.telemetry.benchmark import EVICTION_KERNEL, CuptiHeld, behind, device_time, eviction
from dew.telemetry.profile import Profiler, program_kernels

def squared(a):
    return a @ a
x = jnp.ones((1024, 1024))
matmul = jax.jit(squared)
used = jnp.ones((1024, 1024))
found = {}
try:
    with device_time() as device:
        kernels = device.kernels(matmul, used)
        found["read"] = bool(kernels) and all(kernel.milliseconds > 0 for kernel in kernels)
        found["seconds"] = device.seconds(matmul, used) > 0
        used.delete()
        raise ZeroDivisionError
except ZeroDivisionError:
    found["deleted"] = used.is_deleted()
with device_time() as device:
    try:
        device.kernels(lambda: None)
        found["nothing_refused"] = False
    except ValueError:
        found["nothing_refused"] = True
    buffer = eviction()
    joined = device.kernels(jax.jit(behind(matmul)), buffer, (x,))
    found["eviction_read"] = any(EVICTION_KERNEL in kernel.name for kernel in joined)
    timed = device.kernels(matmul, x, evicted=True)
    found["eviction_left_out"] = bool(timed) and not any(EVICTION_KERNEL in kernel.name for kernel in timed)
    summed = jax.jit(jnp.sum)
    found["evicted_alike"] = len(device.kernels(summed, x, evicted=True)) == len(device.kernels(summed, x))
profiler = Profiler(sys.argv[1])
with profiler, device_time() as device:
    jax.block_until_ready(matmul(x))
    try:
        device.kernels(matmul, x)
        found["held_refused"] = False
    except CuptiHeld:
        found["held_refused"] = True
found["profiled"] = bool(program_kernels(profiler.captures[-1], ["squared"])["squared"])
print(json.dumps(found))
"""
"""A device-timing session in a process that runs no command buffers (`benchmark.UNGRAPHED_FLAG`), each of its
behaviours read into a JSON object of truths (its test's)."""


@pytest.mark.compiles_at_run(reason=AT_RUN)
@pytest.mark.gpu(reason="CUPTI times a GPU's kernels")
def test_device_time_reads_a_calls_kernels_and_hands_cupti_to_a_profiler_however_it_ends(tmp_path):
    """In a process that runs no command buffers (`benchmark.UNGRAPHED_FLAG`, the timing tool's device
    workers'):
    a session reads each kernel a call launched with its device time and refuses a call that launched none,
    whose time would read as zero; a call timed behind an eviction in its program reads its own kernels, the
    eviction's left out; the session detaches CUPTI however it ends, after a read or only a refused one, so a
    profile capture after it records the call's kernels, and a read inside that capture is refused as held.
    Leaving a session runs none of its calls again: an input deleted inside it stays deleted."""
    from process_support import fresh

    from dew.telemetry.benchmark import UNGRAPHED_FLAG

    found = fresh(DEVICE_TIMED, str(tmp_path), flags=UNGRAPHED_FLAG)
    outcomes = ("read", "seconds", "deleted", "nothing_refused", "eviction_read", "eviction_left_out",
                "evicted_alike", "held_refused", "profiled")
    assert found == dict.fromkeys(outcomes, True), found


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_timing_runs_a_call_without_the_command_buffers_its_process_runs(monkeypatch):
    """In a process whose XLA runs command buffers, which CUPTI does not read whole (a conditional node's
    branch unrecorded, G4-LF-2; an A100's measured call failing, row 4880), a call is read as a program of
    the session's, compiled without them, that computes what the call does, jitted or not, and a call
    compiled already is refused (`Ungraphed`); in one that runs none (`UNGRAPHED_FLAG`), the call itself is
    read, compiled or not."""
    from dew.telemetry.benchmark import UNGRAPHED_FLAG, DeviceTime, Ungraphed

    class Read(Exception):
        """CUPTI's reading reached, with the program it reads."""

    class Cupti:
        def measure(self, fn, aggregate):
            raise Read(fn)

    branched = jax.jit(lambda x: jax.lax.cond(jnp.max(x) > 0, lambda a: a @ a, lambda a: a @ a.T, x))
    x = jnp.ones((256, 256))
    compiled = branched.lower(x).compile()
    session = DeviceTime(Cupti())
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    for call in (branched, lambda a: jnp.sin(a) + 1):
        with pytest.raises(Read) as read:
            session.kernels(call, x)
        [program] = read.value.args
        assert program is not call and np.array_equal(program(x), call(x))
    with pytest.raises(Ungraphed):
        session.kernels(compiled, x)
    # The last occurrence holds, a list replacing the one before it and `-KIND`s amending it.
    for flags in (UNGRAPHED_FLAG,
                  "--xla_gpu_enable_command_buffer=FUSION --xla_gpu_enable_command_buffer=-FUSION"):
        monkeypatch.setenv("XLA_FLAGS", flags)
        for call in (branched, compiled):
            with pytest.raises(Read) as read:
                session.kernels(call, x)
            assert read.value.args == (call,)
    for flags in ("--xla_gpu_enable_command_buffer=-FUSION",
                  f"{UNGRAPHED_FLAG} --xla_gpu_enable_command_buffer=+FUSION",
                  "--xla_gpu_enable_command_buffer=CONDITIONAL"
                  " --xla_gpu_enable_command_buffer=-CONDITIONAL,+CONDITIONAL"):
        monkeypatch.setenv("XLA_FLAGS", flags)
        with pytest.raises(Ungraphed):
            session.kernels(compiled, x)


@pytest.mark.compiles_at_run(reason=AT_RUN)
def test_a_projection_benchmark_names_a_grouped_matmul_kernel_and_runs_it(monkeypatch):
    """`tools/benchmark_kernels.py projection` names its grouped matmul by kernel (`--kernel`, `--against`):
    a kernel of the grouped selector's or the selector's own ('auto') is taken, any other name refused at the
    command line (the documented `--implementation mosaic_gpu --against cutlass` raised inside
    `expert_projection`), and a named arm's projection traces its grouped products under that kernel's choice
    (`generation.chosen`), on a CPU XLA's by name, at every call (a benchmark calls each arm again and
    again)."""
    from dew.nn.kernels import generation, grouped_matmul

    with run_from("benchmark_kernels", "tools") as tool:
        parse = tool.argparse.ArgumentParser()
        parse.add_argument("--kernel", type=tool.kernel_name)
        named = {kernel.name for kernel in grouped_matmul.GROUPED.kernels}
        assert named >= {"mosaic", "triton", "cutlass", "xla"}
        for name in ("auto", "mosaic", "cutlass", "xla"):
            assert parse.parse_args(["--kernel", name]).kernel == name
        with pytest.raises(SystemExit):
            parse.parse_args(["--kernel", "mosaic_gpu"])
        forward, _ = tool.projections("xla")
        x = jnp.ones((16, 8), jnp.bfloat16)
        kernel = jnp.ones((2, 8, 4), jnp.float32)
        with generation.routes() as routes:
            out = forward(x, kernel, jnp.asarray([10, 6], jnp.int32))
        again = forward(x, kernel, jnp.asarray([6, 10], jnp.int32))
        assert np.asarray(out).shape == np.asarray(again).shape == (16, 4)
        assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"xla"}


READ = "dew.tpu_read.0"
"""The read's annotation a fixture's host enqueues its runs within (`_tpu_capture`, `TpuTime`'s)."""


def _tpu_capture(directory, ops, runs, read=None, *, deferred: bool = False):
    """A capture under `directory` as JAX writes a TPU's (plugins/profile/<run>/<host>.xplane.pb): `ops`, each
    (device, name, start ms, end ms, program id), on each TPU's `XLA Ops` line, and `runs`, each (device,
    module name, start ms, end ms, program id), on its `XLA Modules` line, an event of a program id carrying
    it as XLA's program_id stat and one of None no stat, as a v5e's XProf writes both (M-FS-90: a run's
    program the id its name carries, its ops none); the i-th run's run id i + 1 (its `run_id` stat), and on
    the host's plane two calls as a v5e's XProf ties each to its runs (M-FS-104): the read's annotation
    (`READ`) over the PJRT C API's execute linkage on its thread, another call's linkage on another thread
    within its time, and on the runtime's thread each linkage's execute, the read's enqueueing each run
    `read` names by run id (every run where None), the other's each other run. Where `deferred`, each
    execute's system execute flows instead to an issue on one queue's thread holding its enqueues, after
    the execute has ended, as an executable taking a tuple index table enqueues once its transfer is done
    (M-FS-105, M-FS-106)."""
    from jax.profiler import ProfileData

    names = sorted({name for _, name, *_ in [*ops, *runs]})
    stated = ("program_id", "run_id", "device_ordinal", "_pt", "_p", "_ct", "_c")

    def event(name, start, end, **stats):
        held = "".join(f" stats {{ metadata_id: {stated.index(key) + 1} int64_value: {value} }}"
                       for key, value in stats.items() if value is not None)
        return (f"events {{ metadata_id: {name} offset_ps: {round(start * 1e9)} "
                f"duration_ps: {round((end - start) * 1e9)}{held} }} ")

    statted = "".join(f'stat_metadata {{ key: {index} value {{ id: {index} name: "{key}" }} }} '
                      for index, key in enumerate(stated, 1))
    metadata = "".join(f'event_metadata {{ key: {index} value {{ id: {index} name: "{name}" }} }} '
                       for index, name in enumerate(names, 1))
    planes = [f'planes {{ id: {plane} name: "/device:TPU:{device}" '
              'lines { id: 1 name: "XLA Ops" timestamp_ns: 0 '
              + "".join(event(names.index(name) + 1, start, end, program_id=program)
                        for each, name, start, end, program in ops if each == device) + '} '
              'lines { id: 2 name: "XLA Modules" timestamp_ns: 0 '
              + "".join(event(names.index(name) + 1, start, end, program_id=program, run_id=index)
                        for index, (each, name, start, end, program) in enumerate(runs, 1) if each == device)
              + f'}} {metadata}{statted}}}'
              for plane, device in enumerate(sorted({device for device, *_ in [*ops, *runs]}), 1)]
    ours = range(1, len(runs) + 1) if read is None else read

    def enqueues(at: float, *, mine: bool) -> str:
        return "".join(event(2, at + 0.01 * index, at + 0.001 + 0.01 * index, run_id=index,
                             device_ordinal=runs[index - 1][0])
                       for index in range(1, len(runs) + 1) if (index in ours) == mine)

    def call(flow: int, start: float, *, mine: bool) -> tuple[str, str]:
        # A call's execute, consuming its linkage's flow, and what the queue's thread issues for it.
        executed = event(4, start, start + 0.15, _ct=14, _c=flow)
        if not deferred:
            return executed + enqueues(start + 0.05, mine=mine), ""
        return (executed + event(5, start + 0.05, start + 0.1, _pt=7, _p=flow + 4),
                event(6, start + 0.2, start + 0.5, _ct=7, _c=flow + 4) + enqueues(start + 0.25, mine=mine))

    (executes, issues), (theirs, their_issues) = call(5, 0.7, mine=True), call(6, 3.0, mine=False)
    host = ('planes { id: 99 name: "/host:CPU" '
            'lines { id: 1 name: "python3" timestamp_ns: 0 ' + event(1, 0.0, 10.0)
            + event(3, 0.5, 0.6, _pt=14, _p=5) + '} '
            'lines { id: 2 name: "another python" timestamp_ns: 0 ' + event(3, 0.5, 0.6, _pt=14, _p=6) + '} '
            'lines { id: 3 name: "main" timestamp_ns: 0 ' + executes + theirs + '} '
            'lines { id: 4 name: "queue" timestamp_ns: 0 ' + issues + their_issues + '} '
            f'event_metadata {{ key: 1 value {{ id: 1 name: "{READ}" }} }} '
            'event_metadata { key: 2 value { id: 2 name: "DoEnqueueProgram" } } '
            'event_metadata { key: 3 value { id: 3 name: "PJRT_LoadedExecutable_Execute linkage" } } '
            'event_metadata { key: 4 value { id: 4 name: "PJRT_LoadedExecutable_Execute" } } '
            'event_metadata { key: 5 value { id: 5 name: "tpu::System::Execute" } } '
            'event_metadata { key: 6 value { id: 6 name: "tpu::System::Execute=>IssueSequencedEvent" } } '
            + statted + '}')
    run = directory / "plugins" / "profile" / "run"
    run.mkdir(parents=True)
    space = ProfileData.text_proto_to_serialized_xspace(" ".join([*planes, host]))
    (run / "host.xplane.pb").write_bytes(space)


OPCODES = {"fusion.1": "fusion", "custom-call.2": "custom-call", "fusion.4": "fusion", "fusion.5": "fusion",
           "fusion.9": "fusion", "copy-start": "copy-start", "copy-done": "copy-done", "fusion": "fusion",
           "fusion.2": "fusion", "copy.3": "copy", "collective-permute.4": "collective-permute",
           "all-gather-start.5": "all-gather-start", "all-reduce.6": "all-reduce"}
"""The opcodes of the instructions of the module the captures' calls run, by name (`tpu_ops`'
`instructions`)."""


def test_a_tpu_call_is_timed_by_its_own_programs_run_on_its_own_devices(tmp_path):
    """A TPU call's device time (`benchmark.tpu_ops`, the kernel tuner's on a TPU core) is the ops of its
    program's one run on its devices, each its device milliseconds: another program's ops and run, a host
    transfer and another device's left out; a call on two devices, each one's. A capture where the call's
    program did not run on one of its devices, or ran there without an op (a host transfer its only one), is
    refused, though another program ran there (`NoKernels`), and one where it ran twice on a device, whose
    runs name no program or two, or where another program's run overlaps the call's, is refused as ambiguous
    (`AmbiguousCapture`); a same-named executable's run the call did not enqueue is no run of the call's."""
    from dew.telemetry.benchmark import AmbiguousCapture, NoKernels, tpu_ops

    ops = [(0, "fusion.1", 0.0, 0.25, 7), (0, "custom-call.2", 0.25, 1.0, 7), (0, "transfer", 1.0, 1.5, None),
           (0, "fusion.4", 2.0, 3.0, 9), (1, "fusion.9", 0.0, 4.0, 7)]
    runs = [(0, "jit_run(7)", 0.0, 1.0, 7), (0, "jit_other(9)", 2.0, 3.0, 9), (1, "jit_run(7)", 0.0, 4.0, 7)]
    one = tmp_path / "one"
    _tpu_capture(one, ops, runs)
    assert [(op.name, op.milliseconds) for op in tpu_ops(one, {0}, "jit_run", annotation=READ,
                                                         instructions=OPCODES)] == [
        ("fusion.1", 0.25), ("custom-call.2", 0.75)]
    assert [op.name for op in tpu_ops(one, {0, 1}, "jit_run", annotation=READ, instructions=OPCODES)] == [
        "fusion.1", "custom-call.2", "fusion.9"]
    # Its enqueue deferred to a queue's thread (a tuple index table's transfer first, M-FS-105), after its
    # execute has ended: read through the flow its execute produces, the other call's issue on the same
    # queue still not the call's.
    deferred = tmp_path / "deferred"
    _tpu_capture(deferred, ops, runs, deferred=True)
    assert [op.name for op in tpu_ops(deferred, {0, 1}, "jit_run", annotation=READ,
                                      instructions=OPCODES)] == [
        "fusion.1", "custom-call.2", "fusion.9"]
    deferred_foreign = tmp_path / "deferred-foreign"
    _tpu_capture(deferred_foreign, ops, runs, read=(3,), deferred=True)
    with pytest.raises(NoKernels):
        tpu_ops(deferred_foreign, {0}, "jit_run", annotation=READ, instructions=OPCODES)
    # A same-named executable's run the read's call did not enqueue (another call's, its linkage on another
    # thread within the read's annotation): no run of the call's, though its name is the call's module's.
    foreign = tmp_path / "foreign"
    _tpu_capture(foreign, ops, runs, read=(3,))
    with pytest.raises(NoKernels):
        tpu_ops(foreign, {0}, "jit_run", annotation=READ, instructions=OPCODES)
    for devices in ({2}, set()):
        with pytest.raises(NoKernels):
            tpu_ops(one, devices, "jit_run", annotation=READ, instructions=OPCODES)
    with pytest.raises(NoKernels):
        tpu_ops(one, {0}, "jit_idle", annotation=READ, instructions=OPCODES)
    # A call on TPUs 0 and 1 whose capture holds its run on TPU 0 alone, another program's on TPU 1; or its
    # run on TPU 1 with no op of its own: part of the call, refused.
    half = tmp_path / "half"
    _tpu_capture(half, ops, [runs[0], (1, "jit_other(9)", 0.0, 4.0, 9)])
    with pytest.raises(NoKernels):
        tpu_ops(half, {0, 1}, "jit_run", annotation=READ, instructions=OPCODES)
    idle = tmp_path / "idle"
    _tpu_capture(idle, ops[:4], runs)
    with pytest.raises(NoKernels):
        tpu_ops(idle, {0, 1}, "jit_run", annotation=READ, instructions=OPCODES)
    twice = tmp_path / "twice"
    _tpu_capture(twice, ops, [*runs, (0, "jit_run(7)", 1.5, 1.8, 7)])
    with pytest.raises(AmbiguousCapture):
        tpu_ops(twice, {0}, "jit_run", annotation=READ, instructions=OPCODES)
    # Another program's run overlapping the call's on its core: the ops within it not told apart, refused.
    overlapped = tmp_path / "overlapped"
    _tpu_capture(overlapped, ops, [*runs, (0, "jit_other(9)", 0.4, 0.8, 9)])
    with pytest.raises(AmbiguousCapture):
        tpu_ops(overlapped, {0}, "jit_run", annotation=READ, instructions=OPCODES)
    # An op inside the call's run stating another program, or one where the run states none: refused.
    for listed, ran in (([*ops, (0, "fusion.5", 0.5, 0.75, 9)], runs),
                        (ops, [(0, "jit_run", 0.0, 1.0, None)])):
        stray = tmp_path / f"stray{len(listed)}"
        _tpu_capture(stray, listed, ran)
        with pytest.raises(AmbiguousCapture):
            tpu_ops(stray, {0}, "jit_run", annotation=READ, instructions=OPCODES)
    # Runs naming two programs on the call's two devices, or a run naming none, its ops stating none (a v5e's
    # layout): not one call's, refused. A host transfer the only op inside a run stating its program by stat:
    # no op of the call's.
    for name, ran in (("two", [(0, "jit_run(7)", 0.0, 1.0, None), (1, "jit_run(9)", 0.0, 4.0, None)]),
                      ("bare", [(0, "jit_run", 0.0, 1.0, None), (1, "jit_run", 0.0, 4.0, None)])):
        unnamed = tmp_path / name
        _tpu_capture(unnamed, [(0, "fusion.1", 0.0, 0.25, None), (1, "fusion.9", 0.0, 4.0, None)], ran)
        with pytest.raises(AmbiguousCapture):
            tpu_ops(unnamed, {0, 1}, "jit_run", annotation=READ, instructions=OPCODES)
    carried = tmp_path / "carried"
    _tpu_capture(carried, [(0, "transfer", 0.25, 0.5, None)], runs[:1])
    with pytest.raises(NoKernels):
        tpu_ops(carried, {0}, "jit_run", annotation=READ, instructions=OPCODES)


@pytest.mark.parametrize("program", [None, 7], ids=["named", "stated"])
def test_a_tpu_run_of_a_generic_async_collective_is_read_as_the_op_it_wraps(tmp_path, program):
    """A TPU call's run whose ops are a generic async collective's start and done alone (`async-start` over
    a computation holding the op itself, as XLA wraps some collectives, `trace.COLLECTIVES`), each the
    instruction its name is, its opcode as it runs read from its module's typed instructions
    (`benchmark._opcodes`: the start as the op its computation's root is, the done by the start it reads):
    an all-to-all's moves data alone and times no kernel of the call's (`NoKernels`), an all-reduce's
    reduces as it moves and is timed (Train 1431's review: its start read as no op, an all-to-all's run was
    timed as kernels); a done naming its own computation is that computation's op, and a fusion calling a
    computation is a fusion. Alike whether a run names its program in its name alone (a v5e's) or states it
    by stat on it and its ops (`program`; row 14120: a stated run's transfers were timed)."""
    from dew.telemetry import benchmark, hlo
    from dew.telemetry.benchmark import NoKernels, tpu_ops

    def instruction(computation, name, opcode, operands=(), called=(), *, root=False):
        return hlo.Instruction(computation, name, opcode, None, tuple(operands), tuple(called), root,
                               computation == "main", None)

    opcodes = benchmark._opcodes([
        instruction("wrapped_all_to_all", "p", "parameter"),
        instruction("wrapped_all_to_all", "a2a", "all-to-all", ["p"], root=True),
        instruction("wrapped_all_reduce", "q", "parameter"),
        instruction("wrapped_all_reduce", "ar", "all-reduce", ["q"], root=True),
        instruction("main", "x", "parameter"),
        instruction("main", "async-start", "async-start", ["x"], ["wrapped_all_to_all"]),
        instruction("main", "async-done", "async-done", ["async-start"]),
        instruction("main", "async-start.1", "async-start", ["x"], ["wrapped_all_reduce"]),
        instruction("main", "async-done.1", "async-done", ["async-start.1"]),
        # A done naming its own computation takes it first.
        instruction("main", "async-done.2", "async-done", ["x"], ["wrapped_all_to_all"]),
        instruction("main", "fusion", "fusion", ["x"], ["wrapped_all_reduce"], root=True)])
    assert (opcodes["async-done.2"], opcodes["fusion"]) == ("all-to-all-done", "fusion")
    runs = [(0, "jit_run(7)", 0.0, 1.0, program)]
    transfer, reduction = tmp_path / "transfer", tmp_path / "reduction"
    _tpu_capture(transfer, [(0, "async-start", 0.25, 0.5, program), (0, "async-done", 0.5, 0.75, program)],
                 runs)
    _tpu_capture(reduction, [(0, "async-start.1", 0.25, 0.5, program),
                             (0, "async-done.1", 0.5, 0.75, program)], runs)
    with pytest.raises(NoKernels):
        tpu_ops(transfer, {0}, "jit_run", annotation=READ, instructions=opcodes)
    assert [op.name for op in tpu_ops(reduction, {0}, "jit_run", annotation=READ, instructions=opcodes)] == [
        "async-start.1", "async-done.1"]


_CARRIED = """
HloModule carried

add {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT sum = f32[] add(a, b)
}

wrapped {
  p = f32[8]{0} parameter(0)
  ROOT op = f32[8]{0} OPERATION
}

body {
  state = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) parameter(0)
  handle = ((f32[8]{0}), f32[8]{0}, u32[]) get-tuple-element(state), index=0
  i = s32[] get-tuple-element(state), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  ROOT out = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) tuple(handle, next)
}

cond {
  state = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) parameter(0)
  i = s32[] get-tuple-element(state), index=1
  two = s32[] constant(2)
  ROOT less = pred[] compare(i, two), direction=LT
}

ENTRY main {
  x = f32[8]{0} parameter(0)
  start = ((f32[8]{0}), f32[8]{0}, u32[]) async-start(x), calls=wrapped
  zero = s32[] constant(0)
  carried = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) tuple(start, zero)
  looped = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) while(carried), condition=cond, body=body
  held = (((f32[8]{0}), f32[8]{0}, u32[]), s32[]) opt-barrier(looped)
  handle = ((f32[8]{0}), f32[8]{0}, u32[]) get-tuple-element(held), index=0
  ROOT done = f32[8]{0} async-done(handle)
}
"""
"""A module whose generic async collective's handle a while loop carries from its start to its done, through
an optimization barrier, the done naming no computation of its own (`OPERATION` the op its start wraps)."""


@pytest.mark.parametrize(("operation", "moves"), [
    ("all-to-all(p), replica_groups={{0}}, dimensions={0}", True),
    ("all-reduce(p), replica_groups={{0}}, to_apply=add", False)], ids=["all-to-all", "all-reduce"])
def test_a_done_reads_the_op_whose_handle_a_loop_carried_to_it(tmp_path, operation, moves):
    """A serialized module (`hlo.module_from_text`) whose generic async collective's handle a tuple, a while
    loop's state and an optimization barrier carry from its `async-start` to its `async-done`, which names no
    computation of its own: the done is read as the op its start wraps (`benchmark._opcodes`, following the
    handle through each, as XLA's async-chain reader does), so an all-to-all's run times no kernel
    (`NoKernels`) and an all-reduce's is timed (Train 1450's review: the done stopped at the
    `get-tuple-element` and an all-to-all's run was timed as kernels)."""
    from dew.telemetry import benchmark, hlo
    from dew.telemetry.benchmark import NoKernels, tpu_ops

    module = hlo.module_from_text(_CARRIED.replace("OPERATION", operation))
    opcodes = benchmark._opcodes(list(hlo.instructions(module)))
    op = operation.split("(")[0]
    assert (opcodes["start"], opcodes["done"]) == (f"{op}-start", f"{op}-done")
    _tpu_capture(tmp_path, [(0, "start", 0.25, 0.5, None), (0, "done", 0.5, 0.75, None)],
                 [(0, "jit_run(7)", 0.0, 1.0, None)])
    if moves:
        with pytest.raises(NoKernels):
            tpu_ops(tmp_path, {0}, "jit_run", annotation=READ, instructions=opcodes)
    else:
        assert [each.name for each in tpu_ops(tmp_path, {0}, "jit_run", annotation=READ,
                                              instructions=opcodes)] == ["start", "done"]


def test_a_tpu_call_is_timed_by_the_ops_inside_its_run_as_a_v5e_records_them(tmp_path):
    """A v5e's XProf (M-FS-90's capture of a bf16 8192x4096 by 4096x4096 GEMM, its three ops' spans as
    recorded, their HLO text shortened): its run on the `XLA Modules` line names its program in its name,
    `jit_fs90_profiled_gemm(370734272565018276)`, with no program_id stat, and its ops on `XLA Ops` state no
    program at all; the call is the ops inside its run's span on its core (one program running there at a
    time), another program's run before and after it (synthetic, as are their ops) left out, each op the
    instruction of its module its HLO text names; a run of transfers alone, or holding an op naming none of
    its module's instructions, refused."""
    from dew.telemetry.benchmark import AmbiguousCapture, NoKernels, tpu_ops

    started = "%copy-start = (bf16[8192,4096]{1,0:T(8,128)(2,1)S(1)}) copy-start(%x.1)"
    done = "%copy-done = bf16[8192,4096]{1,0:T(8,128)(2,1)S(1)} copy-done(%copy-start)"
    fused = "%fusion = bf16[8192,4096]{1,0:T(8,128)(2,1)} fusion(%copy-done, %w.1)"
    other = "%fusion.2 = f32[8] fusion(%param.0)"
    ops = [(0, other, 0.0, 0.5, None), (0, started, 7.198531, 7.198544, None),
           (0, done, 7.198556, 7.198558, None), (0, fused, 7.198568, 8.624394, None),
           (0, other, 8.625, 8.626, None)]
    gemm = "jit_fs90_profiled_gemm(370734272565018276)"
    runs = [(0, "jit_init(11)", 0.0, 0.6, None), (0, "jit_init(11)", 8.6249, 8.6265, None),
            (0, gemm, 7.198516, 8.624395, None)]
    v5e = tmp_path / "v5e"
    _tpu_capture(v5e, ops, runs)
    read = tpu_ops(v5e, {0}, "jit_fs90_profiled_gemm", annotation=READ, instructions=OPCODES)
    # Each op's milliseconds its own picoseconds, as the capture states them.
    assert [(op.name, round(op.milliseconds * 1e9)) for op in read] == [
        (started, 13000), (done, 2000), (fused, 1425826000)]
    # Its ops read as the instructions they name (their HLO text's): a run of ops that move data alone (its
    # copies, async or not, or a collective that reduces nothing) times no kernel of the call's, and one
    # holding an op no instruction of its module names (a label whose first word does is none) is another's.
    def alone(text: str) -> list:
        return [(0, text, 7.198568, 8.624394, None)]

    for name, inside, refusal in (("copies", [ops[1], ops[2]], NoKernels),
                                  ("copy", alone("%copy.3 = bf16[8192,4096]{1,0} copy(%x.1)"), NoKernels),
                                  ("permute", alone("%collective-permute.4 = f32[8] collective-permute(%x)"),
                                   NoKernels),
                                  ("gather", alone("%all-gather-start.5 = f32[16] all-gather-start(%x.1)"),
                                   NoKernels),
                                  ("stray", [*ops[1:3], (0, "%fusion.7 = f32[8] fusion(%x.1)", 7.198568,
                                                         8.624394, None)], AmbiguousCapture),
                                  ("label", [*ops[1:3], (0, "fusion synchronization", 7.198568, 8.624394,
                                                         None)], AmbiguousCapture)):
        refused = tmp_path / name
        _tpu_capture(refused, inside, runs)
        with pytest.raises(refusal):
            tpu_ops(refused, {0}, "jit_fs90_profiled_gemm", annotation=READ, instructions=OPCODES)
    # A collective that reduces computes: its run the call's kernel time.
    reduced = tmp_path / "reduced"
    _tpu_capture(reduced, alone("%all-reduce.6 = f32[8] all-reduce(%x.1)"), runs)
    assert [op.name for op in tpu_ops(reduced, {0}, "jit_fs90_profiled_gemm", annotation=READ,
                                      instructions=OPCODES)] == ["%all-reduce.6 = f32[8] all-reduce(%x.1)"]


def test_a_program_compiled_within_collecting_is_timed_as_its_call_runs_it():
    """An `OuterProgram` compiled within `collecting` over its argument's shape, then timed for a TPU over a
    real array (`benchmark._program_of`), is timed as the executable a call of it runs, the one the collection
    compiled, nothing compiled again (row 14273: fetched by its key alone, it compiled again)."""
    from dew.nn.kernels.options import collecting, owned_program
    from dew.telemetry.benchmark import _program_of
    from dew.telemetry.compiles import Compiles

    placed = jax.sharding.SingleDeviceSharding(jax.local_devices(backend="cpu")[0])
    values = jax.device_put(np.arange(4, dtype=np.float32), placed)
    program = owned_program(lambda values: values * 2 + 1)
    with collecting() as collected:
        program(jax.ShapeDtypeStruct((4,), jnp.float32, sharding=placed))
    with Compiles(None) as compiles:
        executable, call = _program_of(program, (values,))
        ran = call()
    assert [compiled.kind for compiled in compiles.programs].count("compiled") == 0
    assert any(executable is held for held in collected.values())
    np.testing.assert_array_equal(np.asarray(ran), np.arange(4) * 2 + 1)


def test_a_tpu_call_is_timed_as_the_compiled_program_its_module_names_and_any_other_call_refused():
    """A TPU call is timed as a compiled program called with its dynamic operands (`benchmark._program_of`),
    or as the executable Dew's `OuterProgram` runs for its arguments, called on their dynamic part as its own
    call is (row 14249: the recurrence benchmark's jax arms on a TPU), whose module names its runs and whose
    instructions its ops (`_module_of`); a jitted function, whose call may run no program (with JIT
    disabled) or take other operands than its compile (static arguments), and a plain function are refused
    (`AmbiguousCapture`)."""
    from dew.nn.kernels.options import OuterProgram
    from dew.telemetry.benchmark import AmbiguousCapture, _module_of, _program_of

    def scaled(x):
        return x * 2.0

    def times(x, factor):
        return x * factor

    ones = jnp.ones((8,), jnp.float32)
    # On this host's CPU, whatever device a prepare makes the default (a compile-only GPU's holds no array).
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        jitted = jax.jit(scaled)
        compiled = jitted.lower(ones).compile()
        # Its static argument named from the end, as jit takes it: dropped from the executable's operands.
        outer = OuterProgram(times, static_argnums=(-1,))
        program, call = _program_of(outer, (ones, 3.0))
        np.testing.assert_array_equal(np.asarray(call()), np.asarray(outer(ones, 3.0)))
        assert program is outer.executable(ones, 3.0)
        with jax.disable_jit(), pytest.raises(AmbiguousCapture):
            _program_of(outer, (ones, 3.0))
    name, instructions = _module_of(compiled)
    assert _program_of(compiled, (ones,))[0] is compiled and name == "jit_scaled"
    # Its instructions' opcodes by name, which its ops name on a TPU (`tpu_ops`): its product among them.
    assert "multiply" in instructions.values()
    for refused in (jitted, scaled):
        with pytest.raises(AmbiguousCapture):
            _program_of(refused, (ones,))
