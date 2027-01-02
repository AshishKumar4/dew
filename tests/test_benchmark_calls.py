"""`dew.telemetry.benchmark`: calls timed from the call until their output is ready, after warm-up
runs that compile what they trace, laid out by label as tutorial 04 lays out its samplers; and the
process's resident memory as the memory benchmarks read it."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sampling_gate import FALSE_RED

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
