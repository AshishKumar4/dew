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


def test_resident_memory_reads_the_kernel_fields_in_bytes_and_sees_an_allocation(tmp_path):
    """Each of the kernel's page-counted memory fields in bytes under its own name: 64 MiB of new pages
    written through raise the anonymous resident memory by all of it, read exactly however many CPUs the
    writer ran on (where the kernel's running counters lagged by a batch a CPU), even in a process whose
    allocator holds a freed block of that size resident, which an array of that size would be served from
    without a new page; and a region's peak (`resident_peak`) holds the pages it holds as it ends, which
    the reading after they are unmapped no longer does. Over the bytes the allocator holds allocated
    (`allocated_memory`), a region's peak rises by such an array, served from the freed block, by all of
    it (rows 5266, 5562: a tree held home after an identical one was freed rose by under a fiftieth of
    itself in resident pages). Where /proc/self/smaps_rollup is absent, the /proc/self/smaps fallback sums
    additive VMA counters over raw-byte headers (including non-UTF-8 mapped paths) without fabricating
    per-VMA page sizes."""
    import json
    import subprocess
    import sys

    from dew.telemetry.benchmark import resident_memory

    measured = json.loads(subprocess.run([sys.executable, "-c", NEIGHBOURED], check=True, capture_output=True,
                                         text=True).stdout.splitlines()[-1])
    before, after, size = measured["before"], measured["after"], measured["size"]
    assert {"Rss", "Anonymous"} <= set(before)
    assert after["Anonymous"] >= before["Anonymous"] + size
    assert after["Rss"] >= after["Anonymous"]
    assert measured["rise"] >= size > measured["ended"]
    assert measured["allocated"] >= size

    (tmp_path / "smaps").write_bytes(
        b"7f0000000000-7f0000010000 r--p 00000000 00:00 0 /tmp/nonutf8-\xff\xfe: 99 kB\n"
        b"Rss:                  16 kB\n"
        b"Anonymous:            12 kB\n"
        b"KernelPageSize:        4 kB\n"
        b"MMUPageSize:           4 kB\n"
        b"7f0000010000-7f0000020000 rw-p 00000000 00:00 0 [anon]\n"
        b"Rss:                  24 kB\n"
        b"Anonymous:            20 kB\n"
        b"KernelPageSize:        4 kB\n"
        b"MMUPageSize:           4 kB\n"
    )
    assert resident_memory(tmp_path) == {"Rss": 40 * 1024, "Anonymous": 32 * 1024}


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


def test_a_timing_releases_cupti_without_taking_a_second_subscription(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from jax.experimental.mosaic.gpu import profiler

    from dew.telemetry.benchmark import UNGRAPHED_FLAG, CuptiHeld, NoKernels, device_time
    from dew.telemetry.profile import Profiler

    class Subscriber:
        owner: object | None = None

        def __init__(self, *, finalize=True):
            self.finalize = finalize

        def measure(self, fn, *, aggregate):
            def read():
                if Subscriber.owner is not None and not isinstance(Subscriber.owner, Subscriber):
                    raise profiler.CuptiHeldError()
                if not self.finalize:
                    Subscriber.owner = self
                return None, fn()
            return read

        @staticmethod
        def finalize_process():
            Subscriber.owner = None

    monkeypatch.setattr(profiler, "Cupti", Subscriber)
    monkeypatch.setenv("XLA_FLAGS", UNGRAPHED_FLAG)
    with run_from("timing", "tools") as window:
        instrument = window.instrument()
    with pytest.raises(NoKernels), device_time() as timing:
        timing.seconds(lambda: None)
    assert Subscriber.owner is None
    # The first thread exits between the second thread's launch and its result. Neither caller
    # overlaps the other's measurement, but the second still needs its subscription.
    with ThreadPoolExecutor(1) as worker, ExitStack() as first:
        earlier = worker.submit(first.enter_context, device_time()).result()
        worker.submit(earlier.seconds, lambda: [("first", 1.0)]).result()

        def waiting():
            worker.submit(first.close).result()
            assert Subscriber.owner is not None
            return [("second", 2.0)]

        with instrument.device_time() as later:
            assert later.seconds(waiting) == 0.002
    assert Subscriber.owner is None
    # A competitor can take over after the last call, even when no further read sees the conflict.
    for capture in (False, True):
        Subscriber.owner = None
        with ExitStack() as stack:
            with instrument.device_time() as timing:
                assert timing.seconds(lambda: [("kernel", 1.0)]) == 0.001
                other = stack.enter_context(Profiler(tmp_path, reports=False)) if capture else object()
                Subscriber.owner = other
                if not capture:
                    with pytest.raises(CuptiHeld):
                        timing.seconds(lambda: None)
            assert Subscriber.owner is other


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
        assert named >= {"rime", "xla"}
        for name in ("auto", "rime", "xla"):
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
