"""Throughput accounting, the FLOP count and the profiler hook.

None of the performance work is evaluable without these numbers, so they get
the same treatment as the training maths.
"""

import contextlib
import functools
import gc
import inspect
import itertools
import json
import os
import pathlib
import signal
import threading
import time
import types
from collections.abc import Callable
from concurrent import futures

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, TimingRegression as Regression, batches as batches
from jax.sharding import NamedSharding, PartitionSpec as P
from process_support import an_interrupt_at, once_waiting
from recording import RecordingTracker

from dew._cache import autotune_dir
from dew._coordination import Produced
from dew.data.dataset import Loader
from dew.telemetry import compiles, hlo
from dew.telemetry.instrumentation import StepFlops, hlo_flops, step_flops
from dew.training import Layout, Observe, Trainer, TrainerAdvanced
from dew.training.interval import Interval, logged_scalars

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


def make_trainer(**kwargs):
    return Trainer(Regression(), optax.adam(1e-3), key=jax.random.key(0), **kwargs)


def one_device():
    return jax.sharding.Mesh(jax.devices()[:1], ("data",))


# --------------------------------------------------------------------------
# What the FLOP count counts
# --------------------------------------------------------------------------


def _cudnn_attention(config: str) -> str:
    """A module of one cuDNN fused attention forward over `[1, 256, 2, 128]` query, key and value, its backend
    config `config`."""
    return f"""HloModule step

ENTRY %main () -> f32[] {{
  %q = bf16[1,256,2,128]{{3,2,1,0}} parameter(0)
  %k = bf16[1,256,2,128]{{3,2,1,0}} parameter(1)
  %v = bf16[1,256,2,128]{{3,2,1,0}} parameter(2)
  %attention = (bf16[1,2,256,128]{{3,1,2,0}}, u8[0]{{0}}) custom-call(%q, %k, %v), \
custom_call_target="__cudnn$fmhaSoftmax", backend_config={config}
  ROOT %zero = f32[] constant(0)
}}
"""


@pytest.mark.parametrize("spaced", [False, True], ids=["as written", "as an executable states it"])
@pytest.mark.parametrize("window", [None, 64])
def test_a_cudnn_attention_counts_the_pairs_its_stated_mask_computes(window, spaced):
    """cuDNN's fused attention states its mask in its JSON backend config, `mask_type` and a
    `sliding_window_length` of the window's left side and the query's own key: a causal call counts the
    keys up to each query, a windowed one those within its window, whether its JSON is compact, as a module
    is written, or spaced, as XLA prints the proto an executable's module holds (`ProtoToHumanReadableJson`;
    an A100's and a GH200's causal calls counted their whole square, row 5256)."""
    length = 256
    stated = {"cudnn_fmha_backend_config": {"mask_type": "CAUSAL",
                                            "sliding_window_length": 0 if window is None else window + 1}}
    config = json.dumps(stated, indent=1 if spaced else None, separators=None if spaced else (",", ":"))
    counted = hlo_flops(_cudnn_attention(config))
    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * 2 * pairs * 128
    assert counted is not None and (counted.model, counted.hardware) == (2 * product, 2 * product)


BOUNDED_KERNEL = """HloModule step

ENTRY %main (p0: f32[8,16]) -> (f32[8,16], f32[8,16]) {
  %p0 = f32[8,16]{1,0} parameter(0)
  %bounded = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 3000}}}", \
/*"*/ frontend_attributes= /*map*/{/*first*/dew_bounded= "1",dew_model_flops="2000",\
checkpoint_name/0/o proj="",a/b="one",dew-key-612f62="two"}
  %exact = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 1000}}}"
  ROOT %pair = (f32[8,16]{1,0}, f32[8,16]{1,0}) tuple(%bounded, %exact)
}
"""


def test_a_kernel_declaring_its_statement_the_most_makes_the_count_an_upper_bound():
    """A Pallas kernel that declares the work it states the most its data takes (`BOUNDED`: a grouped GEMM's,
    whose groups' sizes are data) is counted at that statement as a bound's (`StepFlops.bounded`, its
    hardware's), its model's share as declared, beside a kernel stating its work exactly: the step's
    utilizations named upper bounds (row 14274). Its attributes read back whole from its text, as XLA's
    parser takes them (a space or a comment before the map, a key and a value) and as its printer writes
    keys the parser cannot read (a JAX checkpoint name's, row 16465), one written as another's encoding."""
    flops = hlo_flops(BOUNDED_KERNEL)
    assert (flops.model, flops.hardware, flops.bounded) == (3000.0, 4000.0, 3000.0)
    assert flops.bound == "_upper_bound"
    bounded, = (each.proto for each in hlo.instructions(hlo.module_from_text(BOUNDED_KERNEL))
                if each.name == "bounded")
    assert dict(bounded.frontend_attributes.map) == {
        "dew_bounded": "1", "dew_model_flops": "2000", "checkpoint_name/0/o proj": "", "a/b": "one",
        "dew-key-612f62": "two"}


def test_each_bounds_logged_utilization_reads_back_with_its_bound():
    """A utilization the trainer logs under the name its count's bound gives it (`StepFlops.utilizations`:
    train/hfu_upper_bound where a loop was counted at its stated bound) is read back, value and bound alike,
    by the one reader of logged utilizations (`logged_utilization`, the profile report's), for every bound;
    an interval that logged none reads none (the report read train/hfu alone, so a bounded step's HFU was
    None)."""
    from dew.telemetry.instrumentation import BOUND_MARKS, logged_utilization

    for unsized, bounded in itertools.product((0.0, 1.0), repeat=2):
        flops = StepFlops(1.0, 2.0, unsized, bounded)
        logged = flops.utilizations(1, 1.0, peak=1.0)
        assert logged_utilization(logged, "hfu") == (2.0, flops.bound)
        assert logged_utilization(logged, "hlo_flops_util") == (1.0, flops.bound)
    assert {StepFlops(1.0, 2.0, unsized, bounded).bound
            for unsized, bounded in itertools.product((0.0, 1.0), repeat=2)} == set(BOUND_MARKS)
    assert logged_utilization({"train/mfu": 0.5}, "hfu") is None


def test_a_runs_mfu_is_rated_against_its_own_meshs_devices():
    """A process can train on an accelerator while the CPU, which states no peak, is its first device."""
    from dew.nn.kernels.generation import compile_only_gpus, gpu_target
    from dew.training.interval import throughput

    gpus, work = compile_only_gpus("sm90", 2), 8e15
    mesh, peak = jax.sharding.Mesh(gpus, ("data",)), gpu_target(gpus[0].device_kind).bf16_peak
    assert jax.devices()[0].platform == "cpu" and peak is not None
    rated = throughput(10.0, 4, 32, None, mesh, training_flops=work)
    assert rated["train/mfu"] == work / 2 / 4 / 2.5 / peak


class Pending(np.ndarray):
    """A step's loss the test says is computed or not (`is_ready`), as one on the devices says."""

    finished = False

    def is_ready(self) -> bool:
        return self.finished


def test_a_log_its_reader_reads_late_ends_where_the_loop_saw_its_step_done():
    """A log whose step had not finished at its take ends its interval where the loop first saw the step
    done as it stepped (`Interval.seen`), not where a reader that runs late reads it: read after the loop
    took the next log, whose step was done at its take, it leaves that next interval its own seconds and
    rates, which a read's own clock would leave none (row 2786: a loaded process's last tick logged no
    `train/step_time_ms`, and a test gated on each tick's waited on one that never came)."""
    interval = Interval(last_log_time=time.time(), last_saved=None)
    first, second = (np.asarray(1.0).view(Pending) for _ in range(2))

    def take(step, loss):
        return interval.take(step, loss, {}, np.asarray(a=True), (None, None), {}, {})

    early = take(1, first)
    first.finished = True
    time.sleep(0.05)
    interval.seen()
    seen = time.time()
    time.sleep(0.05)
    second.finished = True
    late = take(2, second)
    time.sleep(0.05)
    # The reader reads the first log only now, after the loop took the second.
    _, _, done, _ = early.read(None, None)
    _, elapsed, _, _ = late.read(None, done)
    assert done <= seen and elapsed >= 0.05
    # A step found done at its take notes every watched step before it, though the earlier one has not yet
    # said so, no later than itself.
    fourth, fifth = (np.asarray(1.0).view(Pending) for _ in range(2))
    pending = take(4, fourth)
    fifth.finished = True
    found = take(5, fifth)
    _, _, before, _ = pending.read(None, done)
    assert found.done is not None and before <= found.done
    found.read(None, before)
    # A step the loop notes done after its log was read is noted for no log: nothing waits on it.
    third = np.asarray(1.0).view(Pending)
    take(6, third).read(None, done)
    third.finished = True
    interval.seen()
    assert not interval.finished and not interval.watched


def test_a_logs_finiteness_verdict_stops_the_loop_whatever_an_older_report_holds():
    """A read whose steps were not finite stops the loop at the next tick (`LogWriter.raise_failure`), its
    verdict delivered apart from reporting: an older log's report a slow tracker holds does not hold it
    back, nor does the loop step past more than one unchecked interval (row 9022: the verdict sat behind
    the older report while the loop dispatched on)."""
    from dew.training.interval import LogWriter

    writer, held = LogWriter(), threading.Event()

    def stopped():
        raise RuntimeError("not finite")

    try:
        writer.submit(lambda: 1, lambda value: held.wait(), lambda: True)
        writer.submit(stopped, lambda value: None, lambda: True)
        writer.submit(lambda: 3, lambda value: None, lambda: True)
        with pytest.raises(RuntimeError):
            writer.raise_failure(wait=False)
    finally:
        held.set()
        writer.close()

class TickGatedTracker(RecordingTracker):
    """Marks each step's tick, so an input can start a batch's delay only
    when the loop is about to ask for it: the loop reads a step's log once
    the next step is dispatched, just before it asks for the batch after."""

    def __init__(self, steps):
        super().__init__()
        self.ticked = [threading.Event() for _ in range(steps + 1)]

    def log(self, scalars, step):
        super().log(scalars, step)
        if "train/step_time_ms" in scalars:
            self.ticked[step].set()


def test_a_programs_modules_are_read_once_within_a_plans_block_and_kept_by_none_past_it():
    """A compiled program's modules, entry-argument map, and active walked module are shared within a plan's
    block (`modules_held`), nested blocks sharing the outermost's; probes drop with their reads and decoded
    proto graphs (at most one decoded module held at a time), concurrent workers sharing the context never
    race, and past the block each read takes its own (row 20292)."""
    import concurrent.futures
    import contextvars
    import weakref

    compiled = jax.jit(lambda x: x * 2).lower(jnp.ones(4)).compile()
    other = jax.jit(lambda x: x * 3).lower(jnp.ones(4)).compile()
    with hlo.modules_held():
        with hlo.modules_held():
            first = hlo.compiled_modules(compiled)
        assert first and hlo.compiled_modules(compiled) is first
        assert hlo.entry_arguments(compiled) == (0,)
        first_walk = hlo.walked_module(compiled)
        assert first_walk is not None and hlo.walked_module(compiled) is first_walk
        walk_ref = weakref.ref(first_walk)
        del first_walk
        # Walking another candidate evicts the prior decoded proto graph immediately.
        assert hlo.walked_module(other) is not None
        gc.collect()
        assert walk_ref() is None
        probe = jax.jit(lambda x: x + 1).lower(jnp.ones(4)).compile()
        assert hlo.compiled_modules(probe) and hlo.walked_module(probe) is not None
        assert hlo.entry_arguments(probe) == (0,)
        dropped = weakref.ref(probe)
        del probe
        gc.collect()
        assert dropped() is None
        # Dropping a walked probe on a worker thread while another thread looks up `walked_module` never
        # deadlocks, and concurrent workers copying `modules_held` (as `_count` does) never race.
        transient = [jax.jit(lambda x, k=idx: x + k).lower(jnp.ones(4)).compile() for idx in range(4)]

        def _worker(slot: int) -> tuple[int, tuple[int | None, ...] | None]:
            exe = transient[slot]
            read = (len(hlo.compiled_modules(exe)), hlo.entry_arguments(exe))
            assert hlo.walked_module(exe) is not None
            transient[slot] = compiled
            del exe
            return read

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(contextvars.copy_context().run, _worker, idx) for idx in range(4)]
            for _ in range(8):
                assert hlo.walked_module(compiled) is not None
            assert all(fut.result() == (1, (0,)) for fut in futs)
        exit_walk = hlo.walked_module(compiled)
        assert exit_walk is not None
        exit_walk_ref = weakref.ref(exit_walk)
        del exit_walk
    # Leaving `modules_held` clears the last decoded proto graph synchronously without waiting for GC.
    assert exit_walk_ref() is None
    assert hlo.compiled_modules(compiled) is not first
    assert hlo.compiled_modules(compiled) is not hlo.compiled_modules(compiled)
    assert hlo.entry_arguments(compiled) == (0,)
    from dew.telemetry import instrumentation

    m = jnp.ones((32, 32))
    dot_exe = jax.jit(lambda a, b: jnp.tanh(a @ b + a @ b)).lower(m, m).compile()
    lean, lean_entry = instrumentation._read(dot_exe, described=False)
    full, full_entry = instrumentation._read(dot_exe, described=True)
    assert lean_entry == full_entry and instrumentation.hlo_flops(dot_exe).hardware > 0
    assert set(lean[lean_entry].counted) == {n for n, op in full[full_entry].instructions.items()
                                             if op.op in instrumentation._COUNTED_OPS or op.called}


def test_a_programs_memory_analysis_is_read_once_within_a_plans_block(monkeypatch):
    """A compiled program's memory analysis, which serializes its buffer assignment at each read, is read from
    XLA once within a plan's block (`modules_held`) however many of its readers ask (its sizes, its outputs'
    placement, its buffers' walk), and at each read past it, its sizes and placement read of one."""
    import weakref

    from dew.telemetry.instrumentation import compiled_memory
    from dew.training.live_buffers import assignment_of

    reads: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    analysed = jax.stages.Compiled.memory_analysis

    def counted(compiled):
        reads[compiled] = reads.get(compiled, 0) + 1
        return analysed(compiled)

    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", counted)
    compiled = jax.jit(lambda x: jnp.tanh(x @ x.T).sum()).lower(jnp.ones((64, 32))).compile()
    with hlo.modules_held():
        compiled_memory(compiled)
        assignment_of(compiled)
        assignment_of(compiled)
    assert reads[compiled] == 1
    assignment_of(compiled)
    assert reads[compiled] == 2
    fresh = jax.jit(lambda x: jnp.cos(x @ x.T).sum()).lower(jnp.ones((64, 32))).compile()
    compiled_memory(fresh)
    assert reads[fresh] == 1


def test_a_starts_plan_before_its_state_is_placed_reads_each_programs_memory_analysis_once(monkeypatch):
    """A run's start plans its first step before its state is placed (`StepCompiler.planned_unplaced`), each
    program it compiles read once within the plan (`hlo.modules_held`), as a plan after placement is: its
    memory analysis, which its sizes, its outputs' placement and its buffers' walk each read, serializing its
    buffer assignment at each read (three reads of each step a live GH200 compiled, row 20727)."""
    import weakref

    reads: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    analysed = jax.stages.Compiled.memory_analysis

    def counted(compiled):
        reads[compiled] = reads.get(compiled, 0) + 1
        return analysed(compiled)

    monkeypatch.setattr(jax.stages.Compiled, "memory_analysis", counted)
    trainer = make_trainer()
    trainer.fit(Loader(lambda partition: batches(), None, batch=BATCH, records=None), steps=1)
    assert reads and set(reads.values()) == {1}, dict(reads)


def test_a_plans_count_records_its_rung_once_done_and_holds_no_program_past_its_caller(tmp_path):
    """A plan's FLOP count runs behind its asker (`instrumentation.counting`), the plan's rung record taking
    it once it is done (`rungs.kept_counted`, the write registered while the count is pending, as a run's
    first steps begin), and neither the count nor that write holds the program past its caller, the count
    held by the program's weak key (row 20727's review: a write that held the program kept it, and every
    program a fit let go, for the process's life)."""
    import weakref

    from dew import _cache
    from dew._coordination import work_finished
    from dew.training import rungs

    compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()
    pending: Produced[StepFlops | None] = Produced()
    record, named = tmp_path / "rung.json", rungs.fingerprint(compiled)
    written = rungs.kept_counted(record, {"step": "x @ x"}, {"split": 1}, named, pending)
    assert not written.done() and not record.exists()
    pending.set_result(rungs.plan_flops(None, compiled, named).result())
    written.result()
    assert _cache.read_kept(record)["rung"]["flops"][:3] == [named, 128.0, 128.0]
    program = weakref.ref(compiled)
    del compiled
    work_finished()
    gc.collect()
    assert program() is None


def test_a_counts_and_its_records_readers_cannot_cancel_the_work_each_waits_for(monkeypatch, tmp_path):
    """A step's FLOP count (`instrumentation.counting`) and a rung record's write waiting on it
    (`rungs.kept_counted`) are running as their readers take them: while the count is held back, a second
    reader's cancel of either fails, and once it ends every reader takes its one outcome and the record
    holds it (row 20727's review: a pending future any reader could cancel, which ended the run's drain
    early and failed its producer's result)."""
    from dew import _cache
    from dew.telemetry.instrumentation import counting
    from dew.training import rungs

    compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()
    named, record = rungs.fingerprint(compiled), tmp_path / "rung.json"
    reached, released = threading.Event(), threading.Event()
    executable = jax.stages.Compiled.runtime_executable

    def held_back(program: jax.stages.Compiled):
        reached.set()
        released.wait(60)
        return executable(program)

    with monkeypatch.context() as patched:
        patched.setattr(jax.stages.Compiled, "runtime_executable", held_back)
        first = counting(compiled)
        try:
            assert reached.wait(60)
            second = counting(compiled)
            written = rungs.kept_counted(record, {"step": "x @ x"}, {"split": 1}, named, second)
            assert second is first and not second.cancel() and not written.cancel()
        finally:
            released.set()
        counted = first.result(timeout=60)
    assert counted is not None and written.result(timeout=60) is None
    assert _cache.read_kept(record)["rung"]["flops"][:2] == [named, counted.model]


def test_a_count_whose_thread_cannot_start_fails_its_askers_and_leaves_the_process_no_work_to_wait_for(
        monkeypatch):
    """A FLOP count whose thread cannot start (`instrumentation.counting`) fails the future its askers hold,
    which a later ask then counts anew, and leaves the process no unstarted thread to wait for at its end
    (`_coordination.begun_behind`; row 20727's review: the future stayed pending, the thread registered)."""
    from dew._coordination import work_finished
    from dew.telemetry.instrumentation import counting

    compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()

    class Unstarted(RuntimeError):
        """A thread's start refused, as a process out of threads refuses it."""

    def unstarted(thread: threading.Thread) -> None:
        raise Unstarted

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", unstarted)
        with pytest.raises(Unstarted):
            counting(compiled)
    work_finished()
    counted = counting(compiled).result(timeout=60)
    assert counted is not None and counted.model == 128.0


def test_a_failed_build_raises_its_own_failure_and_leaves_none_for_the_next(tmp_path):
    """A failed build's own failure (`StepCompiler.kept_after`, `compile_ahead`'s) stays the one
    raised, what its plans kept noted on it, the trainer's next build finding nothing of it left (row
    20727's review: a failed build's left the next build to raise it)."""
    compiler = make_trainer()._compiler

    class Uncounted(RuntimeError):
        """A count's failure."""

    class Unbuilt(RuntimeError):
        """A build's own failure."""

    failed: Produced[StepFlops | None] = Produced()
    failed.set_exception(Uncounted())
    record, key = tmp_path / "rung.json", {"step": "x @ x"}

    def build() -> None:
        compiler._rung_kept(record, key, {"split": 1}, "named", failed)()
        raise Unbuilt

    with pytest.raises(Unbuilt) as raised:
        compiler.kept_after(build)
    assert len(raised.value.__notes__) == 1
    compiler.kept_after(lambda: None)


def test_a_public_compile_raises_its_plans_failed_count_and_leaves_none_for_a_later_one(monkeypatch):
    """A step compiled through the public `Trainer.compile` returns once its plan's FLOP count is done, a
    failure of the count raised there, so a later compile finds none of it (row 20789: each compile left
    its count in the run's list, which the next fit or build raised)."""
    trainer = make_trainer()
    state, batch = trainer.place()[0], next(batches())

    class Uncounted(RuntimeError):
        """A count's failure, as its thread reads the program."""

    executable = jax.stages.Compiled.runtime_executable

    def refused(program: jax.stages.Compiled):
        if threading.current_thread().name == "dew-step-flops":
            raise Uncounted
        return executable(program)

    with monkeypatch.context() as patched:
        patched.setattr(jax.stages.Compiled, "runtime_executable", refused)
        with pytest.raises(Uncounted):
            trainer.compile(state, batch)
    trainer.compile(state, batch)
    assert trainer.step_flops is not None


def test_a_count_whose_start_is_interrupted_once_its_thread_runs_counts_nothing_and_leaves_no_work(
        monkeypatch):
    """A FLOP count whose start is interrupted once its thread runs (`Thread.start` waiting for it, where a
    `KeyboardInterrupt` lands) fails the future its askers hold, its thread ending without counting,
    withdrawn, and a later ask counts anew (`_coordination.begun_behind` runs its work once its start is
    settled; row 20790: the thread counted on beside the failed future)."""
    from dew._coordination import work_finished
    from dew.telemetry.instrumentation import counting

    compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()

    class Interrupted(BaseException):
        """An interrupt as a thread's start waits for it."""

    start, executable = threading.Thread.start, jax.stages.Compiled.runtime_executable
    started: list[threading.Thread] = []
    counted: list[jax.stages.Compiled] = []

    def interrupted(thread: threading.Thread) -> None:
        started.append(thread)
        start(thread)
        raise Interrupted

    def read(program: jax.stages.Compiled):
        if threading.current_thread() in started:
            counted.append(program)
        return executable(program)

    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", interrupted)
        patched.setattr(jax.stages.Compiled, "runtime_executable", read)
        with pytest.raises(Interrupted):
            counting(compiled)
        (thread,) = started
        thread.join(60)
    assert not thread.is_alive() and not counted
    work_finished()
    later = counting(compiled).result(timeout=60)
    assert later is not None and later.model == 128.0


def test_an_interrupt_at_each_call_of_a_counts_ask_ends_its_count_once_and_leaves_no_work_waiting(
        monkeypatch):
    """An interrupt landing at each call a FLOP count's ask and its start make (`counting`, `begun_behind`)
    leaves the count held and begun, or neither: its thread raising nothing, no work the process's end would
    wait on for ever, and a later ask counted (row 20799: one inside the event that told the count's thread
    its start had settled left that thread asleep; row 20810: one past the count's publication, before its
    start, left a count nothing ends, which every later ask waited on)."""
    from dew._coordination import begun_behind, work_finished
    from dew.telemetry.instrumentation import counting

    raised: list[threading.ExceptHookArgs] = []
    monkeypatch.setattr(threading, "excepthook", raised.append)
    landing = 0
    while True:
        compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()
        with an_interrupt_at(landing, counting, begun_behind) as calls:
            try:
                counting(compiled)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        waited = threading.Thread(target=work_finished, daemon=True)
        waited.start()
        waited.join(60)
        assert not waited.is_alive(), f"an interrupt at the ask's call {landing} left work waiting for ever"
        later = counting(compiled).result(timeout=60)
        assert later is not None and later.model == 128.0
        if not interrupted:
            break
        landing += 1
    assert landing > 1 and not raised


def test_an_interrupt_at_each_call_of_a_wait_for_work_leaves_later_work_free_to_begin(monkeypatch):
    """An interrupt landing at each call a wait for the work begun behind makes (`work_finished`), a FLOP
    count running there, leaves later work free to begin: a later count, begun on a thread of its own, ends
    (row 20812: from Python 3.14 a `with` statement takes a lock by a call, past which Python runs a signal's
    handler before the block's exit is armed, and one landing there left `_BEGINNING` taken, so every later
    start, the next test's compile among them, and the process's end waited for ever)."""
    from dew._coordination import work_finished
    from dew.telemetry.instrumentation import counting

    executable = jax.stages.Compiled.runtime_executable
    released = threading.Event()

    def held_back(program: jax.stages.Compiled):
        if threading.current_thread().name == "dew-step-flops":
            released.wait(60)
        return executable(program)

    taken: list[StepFlops | None] = []

    def counted() -> None:
        taken.append(counting(jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()).result(timeout=60))

    monkeypatch.setattr(jax.stages.Compiled, "runtime_executable", held_back)
    landing = 0
    while True:
        released.clear()
        counting(jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile())
        threading.Timer(0.5, released.set).start()
        with an_interrupt_at(landing, work_finished) as calls:
            try:
                work_finished()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        released.set()
        assert interrupted == (calls[0] > landing)
        later = threading.Thread(target=counted, daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at the wait's call {landing} held every later start"
        assert taken.pop() is not None
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def _counts_held_back(monkeypatch) -> Callable[[float], jax.stages.Compiled]:
    """A program of its own whose FLOP count's thread (`counting`) is held back for `seconds` as it reads the
    program: the counts begun in turn end in the order their holds say."""
    executable, held = jax.stages.Compiled.runtime_executable, {}

    def held_back(program: jax.stages.Compiled):
        if (release := held.get(program)) is not None:
            release.wait(60)
        return executable(program)

    def begun(seconds: float) -> jax.stages.Compiled:
        program = jax.jit(lambda x: x @ x + seconds).lower(jnp.ones((4, 4))).compile()
        held[program] = release = threading.Event()
        threading.Timer(seconds, release.set).start()
        return program

    monkeypatch.setattr(jax.stages.Compiled, "runtime_executable", held_back)
    return begun


def test_an_interrupt_at_each_point_of_the_programs_end_wait_leaves_no_work_running_past_it(monkeypatch):
    """An interrupt landing at each point the program's end waits for the work begun behind
    (`_coordination._drained`, as Python ends its main thread: each call, its loop's back edge),
    two FLOP counts running there, the newer ending first, leaves neither running past the wait (row 20812's
    review: the wait let a thread go before joining it, and one landing on its loop's back edge as the newer
    ended unwound past the older, so a compile ran on into the process's teardown)."""
    from dew import _coordination
    from dew.telemetry.instrumentation import counting

    begun = _counts_held_back(monkeypatch)
    landing = 0
    while True:
        counts = [counting(begun(1.0)), counting(begun(0.3))]
        with an_interrupt_at(landing, _coordination._drained) as calls:
            try:
                _coordination._wait_for_work()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        assert all(count.done() for count in counts), f"an interrupt at the wait's {landing} let one run on"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_as_the_programs_end_begins_its_wait_leaves_the_work_to_the_next_wait(monkeypatch):
    """An interrupt landing at each point the program's end begins its wait for the work begun behind
    (`_coordination._wait_for_work`, before it holds interrupts) leaves every thread registered, so the next
    of the hooks that wait (Python's own, then atexit's) waits for both counts running there."""
    from dew import _coordination
    from dew.telemetry.instrumentation import counting

    begun = _counts_held_back(monkeypatch)
    landing = 0
    while True:
        counts = [counting(begun(1.0)), counting(begun(0.3))]
        with an_interrupt_at(landing, _coordination._wait_for_work) as calls:
            try:
                _coordination._wait_for_work()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        _coordination._wait_for_work()
        assert all(count.done() for count in counts), f"an interrupt at the wait's {landing} let one go"
        if not interrupted:
            break
        landing += 1
    assert landing > 0


def test_an_interrupt_at_each_point_of_a_builds_drain_leaves_its_work_its_own():
    """An interrupt landing at each point a build owns the work its plans began (the call a public compile
    and a fit run in, `StepCompiler.kept_after`, from its caller's call through its hold, `interrupts_let`
    and the drain it ends with, `steps_kept`: each call, their loops' back edges), two pieces of it running,
    the older failing first and the newer running on past it, ends the build only once both have ended: the
    failure raised, or the interrupt with the failure its context (or, where it landed as the build's own
    work ended, noted on it), or, landing before the build began, the interrupt alone; the program's handler
    is back as the build ends, its interrupt kept with its traceback; and the next build drains none of it
    (row 20823: one landing as the drain began left the work in the list, and the next compile raised the
    count's failure as its own; row 20824: the newer ended first, so a drain that waited on none passed; row
    20855: one landing as a block's exit began, still let in, skipped the drain, and the kept traceback held
    the suspended drain and the holds' handler)."""
    from dew._interrupts import interrupts_held, interrupts_let
    from dew.training.compiler import StepCompiler

    class Uncounted(RuntimeError):
        """A count's failure."""

    compiler = make_trainer()._compiler
    began: list[bool] = []
    work: list[Produced[None]] = []

    def build() -> None:
        compiler._keeps.extend(work)
        began.append(True)

    def built() -> None:
        compiler.kept_after(build)

    def ended_in_turn(older: Produced[None], newer: Produced[None], over: threading.Event) -> None:
        once_waiting(lambda: older.set_exception(Uncounted()), over)
        once_waiting(lambda: newer.set_result(None), over, older._end._changed)

    sweep = (built, StepCompiler.kept_after, interrupts_let, build, StepCompiler.steps_kept,
             inspect.unwrap(interrupts_held))
    landing = 0
    while True:
        older: Produced[None] = Produced()
        newer: Produced[None] = Produced()
        older.set_running_or_notify_cancel()
        newer.set_running_or_notify_cancel()
        work[:] = [older, newer]
        over = threading.Event()
        ending = threading.Thread(target=ended_in_turn, args=(older, newer, over), daemon=True)
        ending.start()
        began.clear()
        raised: BaseException | None = None
        with an_interrupt_at(landing, *sweep) as calls:
            try:
                built()
            except BaseException as error:
                raised = error
            # The interrupt kept, its traceback with it: the program's handler back all the same.
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        # Read before `over` ends what no drain waited for.
        drained = older.done() and newer.done()
        over.set()
        ending.join(60)
        interrupted = calls[0] > landing
        assert not compiler._keeps, f"an interrupt at the build's {landing} left its work to the next"
        if not began:
            assert isinstance(raised, KeyboardInterrupt)
        else:
            assert drained, f"an interrupt at the build's {landing} let work run on"
            if not interrupted:
                assert isinstance(raised, Uncounted)
            elif any(note.startswith("Kept step failed") for note in getattr(raised, "__notes__", ())):
                # Landed as the build's own work ended: its failure, the drain's noted on it (`attempted`).
                assert isinstance(raised, KeyboardInterrupt) and "Uncounted" in raised.__notes__[-1]
            else:
                # Landed past the build, held through its drain: handed on as the drain raised.
                assert isinstance(raised, KeyboardInterrupt) and isinstance(raised.__context__, Uncounted)
        compiler.kept_after(lambda: None)
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_read_of_a_count_leaves_its_thread_free_to_end_it(monkeypatch):
    """An interrupt landing at each point a read of a FLOP count waits for it (`step_flops`, the future's own
    `result` and `add_done_callback`), its thread held back there, leaves that thread free to end the count,
    and a later read takes it (row 20822: from Python 3.14 `Future.result` takes the future's condition by a
    `with` statement, and one landing as it did left the condition taken, so the count's thread waited for
    ever to end the future, the process's end with it)."""
    from dew._coordination import _End, work_finished
    from dew.telemetry.instrumentation import step_flops

    begun = _counts_held_back(monkeypatch)
    read: list[StepFlops | None] = []

    def read_later(program: jax.stages.Compiled) -> None:
        read.append(step_flops(program))

    landing = 0
    while True:
        program = begun(0.5)
        sweep = (step_flops, Produced.result, Produced.ended, _End.waited, futures.Future.result,
                 futures.Future.add_done_callback)
        with an_interrupt_at(landing, *sweep) as calls:
            try:
                step_flops(program)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        waited = threading.Thread(target=work_finished, daemon=True)
        waited.start()
        waited.join(60)
        assert not waited.is_alive(), f"an interrupt at the read's {landing} held its count's thread"
        later = threading.Thread(target=read_later, args=(program,), daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at the read's {landing} held a later read for ever"
        assert (taken := read.pop()) is not None and taken.model == 128.0
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_saves_compile_ahead_leaves_its_compile_published_and_begun_once(
        monkeypatch):
    """An interrupt landing at each point a checkpoint save compiles a program ahead (`compile_ahead` of
    `dew.checkpoints._state_trees`, as a restore's decode is, and its compile's start, `begun.compiling`),
    the compile held open in its thread, leaves a compile begun published, so the saves' wait (`ahead_done`,
    `Checkpoints.wait`'s) waits on it, and the program compiled ahead once, a later save of it beginning
    none again where one runs, and the one cut short where none does (row 20822's review: a reservation one
    cut short stayed, so every later save returned at once and each resume compiled it again; row 20856:
    one landing past the compile's start let its reservation go, so no wait saw it, and a later save began
    another)."""
    from dew._coordination import work_finished
    from dew.checkpoints import _state_trees
    from dew.nn.kernels import begun, options

    compiled, launches, release = jax.stages.Lowered.compile, [0], threading.Event()

    def held_open(lowered: jax.stages.Lowered, *args, **kwargs) -> jax.stages.Compiled:
        if threading.current_thread().name == "dew-compile-ahead":
            launches[0] += 1
            release.wait(60)
        return compiled(lowered, *args, **kwargs)

    monkeypatch.setattr(jax.stages.Lowered, "compile", held_open)
    x = jnp.ones((4, 4))
    work_finished()
    landing = 0
    while True:
        key = ("an interrupted save", landing)
        held = options.program(lambda v, landing=landing: v * 2 + landing)
        release.clear()
        launches[0] = 0
        with an_interrupt_at(landing, _state_trees.compile_ahead, begun.compiling) as calls:
            try:
                _state_trees.compile_ahead(key, lambda held=held: held, x, what="a test's program")
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        published = _state_trees._AHEAD.get((jax.config.jax_compilation_cache_dir, key))
        running = any(each.name == "dew-compile-ahead" for each in threading.enumerate())
        assert running == (published is not None), f"an interrupt at the save's {landing} hid its compile"
        if published is not None:
            waited = threading.Thread(target=_state_trees.ahead_done, daemon=True)
            waited.start()
            waited.join(0.2)
            assert waited.is_alive(), f"the saves' wait passed a compile held open at {landing}"
            release.set()
            waited.join(60)
        release.set()
        _state_trees.compile_ahead(key, lambda held=held: held, x, what="a test's program")
        _state_trees.ahead_done()
        work_finished()
        assert launches[0] == 1, f"an interrupt at the save's {landing} compiled it {launches[0]} times"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_programs_first_compile_leaves_a_later_call_to_compile_it():
    """An interrupt landing at each point a program's first call through Dew's compile point reserves,
    compiles and settles it (`OuterProgram._kept_for`, `_reserved`, `_settle`, `_released`,
    `compiling.xla_compiled`, its compile slot and its record in flight) leaves no reservation, lock or slot
    behind, nor a settling half done: a later call of the same signature, on a thread of its own, runs it
    (row 20854's review: from Python 3.14 one landing as the compile point's lock was taken left it taken,
    and every later call waited for ever; one landing between a settling's commits left an executable kept
    whose reservation was gone, and the next call raised)."""
    from dew.nn.kernels import admission, compiling, options
    from dew.nn.kernels.options import OuterProgram

    def called(held: OuterProgram, x: jax.Array, ran: list[jax.Array]) -> None:
        ran.append(held(x))

    x = jnp.ones((4, 4))
    sweep = (OuterProgram._kept_for, OuterProgram._reserved, OuterProgram._settle, OuterProgram._released,
             compiling.xla_compiled, inspect.unwrap(admission.CompileSlots.held),
             inspect.unwrap(compiling.InFlight.compiling))
    landing = 0
    while True:
        held, ran = options.program(lambda v, landing=landing: v * 3 + landing), []
        with an_interrupt_at(landing, *sweep) as calls:
            try:
                held(x)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        later = threading.Thread(target=called, args=(held, x, ran), daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at the compile's {landing} held a later call for ever"
        np.testing.assert_array_equal(ran[0], 3 * x + landing)
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_wait_for_a_compile_slot_leaves_the_slots_free():
    """An interrupt landing at each point a compile waits for the one compile slot another holds
    (`compiling.CompileSlots.held`, its wait on a gate of its own, `_waited_for`) ends the wait while the
    other still holds the slot, where it landed before the wait blocked, and leaves the slots as they were
    once the other lets its slot go: a compile on a thread of its own takes it, nothing counted waiting or
    held (row 20854's review: a wait let in as it handed off the slots' lock, from Python 3.14, left the
    lock let go, and its block's end raised for a lock it no longer held, its count of waits off)."""
    from dew import _waits
    from dew.nn.kernels import admission

    def took(slots: admission.CompileSlots, taken: threading.Event, release: threading.Event) -> None:
        with slots.held():
            taken.set()
            release.wait(60)

    def waiting(slots: admission.CompileSlots) -> bool:
        wake = _waits.installed()
        return wake is not None and wake._on is admission._CHANGED and slots._waiting > 0

    def let_go(slots: admission.CompileSlots, release: threading.Event, over: threading.Event,
               calls: list[int], gated: list[int | None], landing: int) -> None:
        # Once the wait blocks on its SignalWake, the event it got there at; the slot let go at once where no
        # interrupt landed before it, which nothing else would end, and otherwise only where that one has not.
        while not waiting(slots) and not over.is_set():
            time.sleep(0.001)
        gated.append(calls[0] if waiting(slots) else None)
        if not over.wait(60 if gated[0] is not None and landing < gated[0] else 0):
            release.set()

    landing = 0
    while True:
        slots = admission.CompileSlots(lambda: 1)
        taken, release, over, gated = threading.Event(), threading.Event(), threading.Event(), []
        other = threading.Thread(target=took, args=(slots, taken, release), daemon=True)
        other.start()
        assert taken.wait(60)
        waits = (inspect.unwrap(admission.CompileSlots.held), admission.CompileSlots.acquire,
                 admission._waited_for)
        with an_interrupt_at(landing, *waits) as calls:
            threading.Thread(
                target=let_go, args=(slots, release, over, calls, gated, landing), daemon=True
            ).start()
            try:
                with slots.held():
                    pass
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
            held_through = not release.is_set()
            over.set()
        release.set()
        assert interrupted == (calls[0] > landing)
        # One raised before the wait blocked lands there, the other compile still holding its slot; the
        # uninterrupted compile blocked on its gate until the slot was let go.
        if interrupted and gated and gated[0] is not None and landing < gated[0]:
            assert held_through, f"an interrupt at {landing} waited for the other compile's slot"
        if not interrupted:
            assert gated[0] is not None and not held_through, "the compile took the slot without waiting"
        other.join(60)
        later = threading.Thread(target=took, args=(slots, threading.Event(), release), daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at the slot's wait {landing} held a later compile"
        assert (slots._waited, slots._behind, slots._waiting) == (0, 0, 0)
        if not interrupted:
            break
        landing += 1
    assert landing > 1


class _Swaps:
    """A thread state of JAX's whose swaps are calls of Python's, so a sweep's interrupt lands between two of
    them, where one lands as JAX's own compiled call returns."""

    def __init__(self, state):
        self.state = state

    def __getattr__(self, name: str):
        return getattr(self.state, name)

    def swap_local(self, value):
        return self.state.swap_local(value)

    def set_local(self, value) -> None:
        self.state.set_local(value)


def test_an_interrupt_at_each_point_of_reading_a_refusal_leaves_its_readers_context_as_it_stood(monkeypatch):
    """A kernel's refusal read where another mesh and another matmul precision stand, and interrupted at each
    point it sets the refused call's own and puts the reader's back (`KernelRefused.refusals`,
    `interrupts_let_within`, the meshes' and the settings' swaps): the reader's meshes, axes, settings and
    handler stand as they did, and the next read gives every reason, asked of the refused call's mesh."""
    from jax._src import core as jax_core, mesh as mesh_lib

    from dew._cache import Carried
    from dew._interrupts import interrupts_held, interrupts_let, interrupts_let_within
    from dew.nn.kernels import selection
    from dew.nn.kernels.generation import INHERENT, Choice
    from dew.nn.programs import _unmeshed

    for module, state in ((mesh_lib, "device_context"), (jax_core, "axis_env_state")):
        monkeypatch.setattr(module, state, _Swaps(getattr(module, state)))

    def mesh(axis: str) -> jax.sharding.Mesh:
        return jax.sharding.Mesh(np.asarray(jax.local_devices()[:1]), (axis,))

    def axes() -> tuple[str, ...]:
        return jax.sharding.get_abstract_mesh().axis_names

    launch = selection.Op(Choice.GEMM_EPILOGUE, (selection.Kernel("fused", (
        selection.Requirement("form", lambda case: case is None, "no form", INHERENT),
        selection.Requirement("mesh", lambda case: axes() == ("read",), lambda case: axes()[0], INHERENT),
    ), portable=True),))

    def standing() -> tuple:
        return (jax.sharding.get_abstract_mesh(), mesh_lib.get_concrete_mesh(), jax_core.get_axis_env(),
                jax.config.jax_default_matmul_precision)

    def refused() -> selection.KernelRefused:
        with (jax.set_mesh(mesh("refused")), jax.default_matmul_precision("tensorfloat32"),
              pytest.raises(selection.KernelRefused) as raised):
            selection.decided(launch, "a call", "fused")
        return raised.value

    reading = selection.KernelRefused.refusals.fget
    assert reading is not None
    sweep = (reading, interrupts_let_within, interrupts_let, inspect.unwrap(interrupts_held),
             inspect.unwrap(_unmeshed), inspect.unwrap(Carried.__call__))
    landing = 0
    with jax.set_mesh(mesh("read")):
        stood = standing()
        while True:
            refusal = refused()
            with an_interrupt_at(landing, *sweep) as calls:
                with contextlib.suppress(KeyboardInterrupt):
                    reading(refusal)
                assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert standing() == stood, landing
            assert [str(reason) for reason in refusal.refusals] == ["no form", "refused"], landing
            if calls[0] <= landing:
                break
            landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_call_off_its_callers_mesh_leaves_that_mesh_standing(monkeypatch):
    """A call run on a mesh of its own with a GPU assumed in it (`programs.meshless` and its `within`), a
    pricing trace there (`launches.priced_trace`: `generation.unplaced`'s target and the pricing flag), a
    host's compile-time evaluation (`programs.on_host`), and a certification's lowering on a device of its
    own (`replay.lowered_on`), interrupted at each point they swap the meshes, the axes, the target, the flag
    and the default device and put them back: the caller's stand as they did, its handler too, and the calls
    uninterrupted run on their own (row 21075: one landing between the swaps left a certification's thread
    on its launch's mesh)."""
    from jax._src import core as jax_core, mesh as mesh_lib

    from dew import _records
    from dew._interrupts import interrupts_held, interrupts_let_within
    from dew.nn import programs
    from dew.nn.kernels import generation, kernel_names, launches, replay

    for module, state in ((mesh_lib, "device_context"), (jax_core, "axis_env_state")):
        monkeypatch.setattr(module, state, _Swaps(getattr(module, state)))

    def mesh(axis: str) -> jax.sharding.Mesh:
        return jax.sharding.Mesh(np.asarray(jax.local_devices()[:1]), (axis,))

    def standing() -> tuple:
        return (jax.sharding.get_abstract_mesh().axis_names, mesh_lib.get_concrete_mesh().axis_names,
                jax_core.get_axis_env(), generation.assumption(), kernel_names._PRICING.get(),
                jax.config.jax_default_device)

    # The caller's default device unset, which a lowering onto any one sets.
    own, ran, lowering = mesh("own"), [], jax.local_devices()[0]
    operand = jax.ShapeDtypeStruct((2,), jnp.float32)
    traced = jax.jit(lambda value: value + 1).trace(operand)

    def run() -> None:
        assumption = generation.assumption()
        ran.append((*standing()[:2], assumption and assumption.generation))

    def priced() -> None:
        launches.priced_trace(lambda value: value + 1, operand)
        run()

    def calls() -> None:
        programs.meshless(priced, own, within=(functools.partial(generation.assumed, "sm90"),))
        with programs.on_host():
            run()
        replay.lowered_on(traced, lowering)

    sweep = (calls, priced, programs.meshless, generation.unplaced, launches.priced_trace, replay.lowered_on,
             interrupts_let_within, inspect.unwrap(interrupts_held), inspect.unwrap(programs._unmeshed),
             inspect.unwrap(programs.on_host), inspect.unwrap(generation.assumed),
             inspect.unwrap(_records.scoped))
    landing = 0
    with jax.set_mesh(mesh("caller")), jax.default_device(None):
        stood = standing()
        while True:
            with an_interrupt_at(landing, *sweep) as events:
                with contextlib.suppress(KeyboardInterrupt):
                    calls()
                assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert standing() == stood, landing
            if events[0] <= landing:
                break
            landing += 1
    assert landing > 1
    assert ran[-2:] == [(("own",), ("own",), "sm90"), ((), (), None)]


def test_an_interrupt_at_each_point_of_pricing_a_projection_on_each_device_leaves_the_map_unentered():
    """A projection priced on each device's rows over a mesh an Explicit axis splits
    (`projections._gathered_projection`, which `Dense` takes on split rows: `programs.on_each_device`) and a
    launch's identity read in its call's map (`programs.within_map`, `report.lowered_launch`'s), interrupted
    at each point they bind the map's axes, its manual mesh and its variance check and put them back: the
    caller's mesh, axes, check and handler stand as they did, and the calls uninterrupted run in the map (row
    21119: the map was a generator's block, entered by a call past which an interrupt lands before its exit
    is armed)."""
    from jax._src import config as jax_config, core as jax_core
    from jax.sharding import AxisType, Mesh

    from dew._interrupts import interrupts_held, interrupts_let_within
    from dew.nn import programs
    from dew.nn.kernels import generation, projections

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))
    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((128, 64), jnp.bfloat16)

    def standing() -> tuple:
        return jax.sharding.get_abstract_mesh(), jax_core.get_axis_env(), jax_config._check_vma.value

    inside = []

    def calls() -> None:
        projections._gathered_projection(rows, (matrix,), jnp.bfloat16, None)
        programs.within_map(lambda: inside.append(jax.sharding.get_abstract_mesh().manual_axes),
                            jax.sharding.get_abstract_mesh(), ("parts",), check_vma=True)

    sweep = (calls, programs.on_each_device, programs.within_map, interrupts_let_within,
             inspect.unwrap(interrupts_held), inspect.unwrap(programs._within_map),
             projections._gathered_projection)
    landing = 0
    with jax.set_mesh(mesh), generation.assumed("sm90"):
        stood = standing()
        while True:
            with an_interrupt_at(landing, *sweep) as events:
                with contextlib.suppress(KeyboardInterrupt):
                    calls()
                assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert standing() == stood, landing
            if events[0] <= landing:
                break
            landing += 1
    assert landing > 1
    assert inside[-1] == ("parts",)


def test_an_interrupt_after_a_let_within_another_of_one_hold_lands_in_the_outer_work():
    """A let within another's work on the same hold (`interrupts_let`: a fit's start, `begun.compiling`,
    within its loop's, `StepCompiler.kept_after`) leaves the hold letting interrupts in as it found it: an
    interrupt after the inner let returns lands in the outer work at once (the review of row 20855's
    landing: the inner let's end held them, so a fresh fit's later steps and input waits kept a SIGINT till
    the fit ended)."""
    from dew._interrupts import interrupts_held, interrupts_let

    landed = []

    def outer() -> None:
        interrupts_let(lambda: None)
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            landed.append("in the work")
            return
        landed.append("kept")

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with interrupts_held():
            interrupts_let(outer)
    except KeyboardInterrupt:
        landed.append("as the hold ended")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert landed == ["in the work"], landed


@pytest.mark.parametrize("let", [False, True], ids=["held", "let in around it"])
def test_a_compile_within_an_operation_of_several_processes_lets_an_interrupt_in_by_the_operation_alone(let):
    """A program met first within an operation several processes share (`interrupts_held(shared=True)`,
    `dew._coordination.together`) keeps an interrupt landing in its trace to the operation's end, the program
    compiled and run: its peers may be entering that program already (row 21033's review: a pooled load let
    one end its own process's compile of the move they were in). Where the operation lets it in around the
    program, it lands there, as it does outside one."""
    from dew._interrupts import interrupts_held, interrupts_let
    from dew.nn.kernels.options import program

    traced, ran = [], []

    def doubled(x):
        traced.append(None)
        signal.raise_signal(signal.SIGINT)
        return 2 * x

    def work() -> None:
        ran.append(float(program(doubled)(jnp.float32(3))))

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt), interrupts_held(shared=True):
            interrupts_let(work) if let else work()
            ran.append("on")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert traced and ran == ([] if let else [6.0, "on"]), ran


def test_an_interrupt_kept_as_a_compile_begins_lands_at_its_wait_for_a_slot_another_holds():
    """An interrupt kept as a compile begins, under its hold (`compiling.xla_compiled`'s), lands at its wait
    for the one compile slot, the first point it lets one in, while another compile still holds that slot,
    and leaves the slots as they were (the review of row 20854's head: kept by the outer hold alone, it
    waited for that hold's end, the compile blocked until the other let its slot go)."""
    from dew._interrupts import interrupts_held
    from dew.nn.kernels import admission

    slots, taken, release = admission.CompileSlots(lambda: 1), threading.Event(), threading.Event()

    def took() -> None:
        with slots.held():
            taken.set()
            release.wait(60)

    other = threading.Thread(target=took, daemon=True)
    other.start()
    assert taken.wait(60)
    with pytest.raises(KeyboardInterrupt), interrupts_held():
        signal.raise_signal(signal.SIGINT)
        with slots.held():
            pass
    assert other.is_alive() and not release.is_set()
    release.set()
    other.join(60)
    with slots.held():
        assert (slots._waited, slots._behind, slots._waiting) == (1, 0, 0)
    assert (slots._waited, slots._behind, slots._waiting) == (0, 0, 0)


def test_an_interrupt_at_each_point_a_certification_asks_for_its_lowering_workers_leaves_their_locks_free():
    """An interrupt landing at each point a certification asks for this process's lowering workers and
    tells what it shipped (`lowering_workers._workers`, `_told`: their pool's and tally's locks, which a
    launch's certification on the main thread takes on its way to shipping) leaves both locks free: a later
    certification's ask, on a thread of its own, returns (row 20854's review: from Python 3.14 one landing
    as the pool's lock was taken left it taken, and the next compile's certification waited for ever)."""
    from dew.nn.kernels import lowering_workers

    def asked() -> None:
        lowering_workers._workers(0)
        lowering_workers._told("asked")

    _each_interrupt_leaves_a_later_call_free(asked, lowering_workers._workers, lowering_workers._told,
                                             what="a certification's ask")


def test_an_interrupt_at_each_point_of_a_programs_making_leaves_the_next_free_to_be_made():
    """An interrupt landing at each point a program is made at Dew's compile point (`OuterProgram`, its
    holders' registry, `options.held_until_release`) leaves the registry free: a later program, made on a
    thread of its own, is made (row 20854's review: from Python 3.14 one landing as the registry's lock was
    taken left it taken, and the next `dew.jit` made, or the next release, waited for ever)."""
    from dew.nn.kernels import options

    def made() -> None:
        options.program(lambda v: v + 1)

    _each_interrupt_leaves_a_later_call_free(made, options.held_until_release, options.OuterProgram.__init__,
                                             what="a program's making")


def _each_interrupt_leaves_a_later_call_free(called: Callable[[], object], *functions: Callable[..., object],
                                             what: str) -> None:
    """`called()`, an interrupt landing at each point of `functions`' frames (`an_interrupt_at`), and after
    each a later `called()`, on a thread of its own, ending: what an interrupt there left taken (a lock, a
    reservation) would hold it for ever."""
    landing = 0
    while True:
        with an_interrupt_at(landing, *functions) as calls:
            try:
                called()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        later = threading.Thread(target=called, daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at {what}'s {landing} held a later one for ever"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_a_save_compiling_ahead_over_devices_none_attached_compiles_into_each_builds_collection():
    """A save's program compiled ahead where programs are collected over devices none attached (a build
    compiled ahead, `options.collecting`) is in each build's collection, a later build's of the same program
    in the same process among them (row 20858: the first build's reservation, kept for the process, sent the
    later build back before it collected the program, so its file held no restore)."""
    from dew.checkpoints import _state_trees
    from dew.nn.kernels import options
    from dew.nn.kernels.generation import compile_only_gpus

    mesh = jax.sharding.Mesh(np.asarray(compile_only_gpus("sm90", 1)), ("one",))
    x = jax.ShapeDtypeStruct((4, 4), jnp.float32, sharding=NamedSharding(mesh, P()))
    held = options.program(lambda v: v * 2 + 1)
    collections = []
    for _ in range(2):
        with options.collecting() as collected:
            _state_trees.compile_ahead(("a build's program",), lambda: held, x, what="a test's program")
        collections.append(collected)
    first, later = collections
    assert first.live and set(first) == set(later) and len(later.live) == len(first.live)


def test_a_counts_reader_takes_it_while_a_callback_registered_before_waits_on_the_reader(monkeypatch):
    """A reader of a FLOP count (`step_flops`) takes it once the count ends, while a callback registered
    on the count before the read waits for the reader to have read it (row 20857: the read's gate, a
    callback registered at the read, ran only after the earlier one, which waited on the read for ever)."""
    from dew.telemetry.instrumentation import counting

    program = _counts_held_back(monkeypatch)(0.3)
    read, consumed = [], threading.Event()
    counting(program).add_done_callback(lambda _: consumed.wait(60))

    def reader() -> None:
        read.append(step_flops(program))
        consumed.set()

    reading = threading.Thread(target=reader, daemon=True)
    reading.start()
    reading.join(30)
    try:
        assert not reading.is_alive(), "a read waited behind a callback waiting on it"
    finally:
        consumed.set()
    assert read[0] is not None and read[0].model == 128.0


def test_an_interrupt_at_each_point_of_a_produced_futures_reads_leaves_its_producer_free_to_end_it():
    """An interrupt landing at each point a reader on the main thread reads a future work behind it ends
    (`dew._coordination.Produced`: its callbacks', state's and end's reads, and the stdlib's own beneath
    them) leaves the producer free to end it and a later read its outcome (row 20854: from Python 3.14 a
    future's condition is taken by a `with` statement, and one landing there left it taken, so the producer,
    a restore's or a compile's, waited for ever to end it, and the process's end with it)."""
    from dew._coordination import _End

    def read(made: Produced[int]) -> int:
        made.add_done_callback(lambda _: None)
        made.done()
        made.running()
        made.cancelled()
        made.ended(0)
        return made.result()

    names = ("add_done_callback", "done", "running", "cancelled", "result")
    sweep = (read, Produced.ended, _End.waited, *(getattr(Produced, name) for name in names),
             *(getattr(futures.Future, name) for name in names))
    landing = 0
    while True:
        made: Produced[int] = Produced()
        made.set_running_or_notify_cancel()
        producer = threading.Timer(0.05, made.set_result, (landing,))
        producer.start()
        with an_interrupt_at(landing, *sweep) as calls:
            try:
                assert read(made) == landing
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        producer.join(60)
        assert not producer.is_alive(), f"an interrupt at the read's {landing} held its producer"
        assert made.result(timeout=60) == landing
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_an_interrupt_hold_leaves_the_programs_handler_in_place_alone():
    """An interrupt landing at each point the outermost interrupt hold begins or ends (`interrupts_held`:
    as it sets SIGINT's handler aside and as it hands it back, where CPython runs one pending by the handler
    it replaces) is raised there or past the hold, leaves the program's own handler in place, and leaves
    nothing of Dew's holding that handler, however short its epilogue is cut (the review of row 20823's
    head: one landing as the hold let go its last record raised before the program's handler was back, so
    Dew's stayed, and asyncio's runner, finding SIGINT's handler not Python's own, set up no cancellation;
    one landing past it skipped letting go the handler, and asyncio's, a partial of its task, held the
    task's results)."""
    import weakref

    from dew._interrupts import interrupts_held

    class Captured:
        """What a program's handler holds (asyncio's runner: its task)."""

    def raising(captured: Captured) -> Callable[[int, types.FrameType | None], None]:
        def handler(_number: int, _frame: types.FrameType | None) -> None:
            raise KeyboardInterrupt(type(captured).__name__)
        return handler

    landing = 0
    while True:
        captured = Captured()
        held, program = weakref.ref(captured), raising(captured)
        del captured
        with an_interrupt_at(landing, inspect.unwrap(interrupts_held), handler=program) as calls:
            try:
                with interrupts_held():
                    pass
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
            placed = signal.getsignal(signal.SIGINT) is program
        assert placed, f"an interrupt at the hold's {landing} left another handler in the program's place"
        assert interrupted == (calls[0] > landing)
        del program
        gc.collect()
        assert held() is None, f"an interrupt at the hold's {landing} left the program's handler held"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_hold_lets_go_the_programs_handler_as_it_ends():
    """The outermost interrupt hold (`interrupts_held`) holds the program's own SIGINT handler no longer than
    itself, however it ends (the review of row 20823's head: it kept the handler until a later hold, and
    asyncio's runner's, a partial of its task's, kept the task and the results it held past the run)."""
    import weakref

    from dew._interrupts import interrupts_held

    class Captured:
        """What a program's handler holds (asyncio's runner: its task)."""

    def caught(captured: Captured) -> Callable[[int, types.FrameType | None], None]:
        def handler(_number: int, _frame: types.FrameType | None) -> None:
            raise KeyboardInterrupt(captured)
        return handler

    class Failed(RuntimeError):
        """A block's own failure."""

    for failing in (False, True):
        captured = Captured()
        held = weakref.ref(captured)
        previous = signal.signal(signal.SIGINT, caught(captured))
        try:
            with contextlib.suppress(Failed), interrupts_held():
                if failing:
                    raise Failed
        finally:
            signal.signal(signal.SIGINT, previous)
        del captured
        gc.collect()
        assert held() is None, f"a hold {'that failed ' if failing else ''}kept the program's handler"


def test_an_interrupt_at_each_point_of_a_schemas_first_read_leaves_it_free_to_read_again():
    """An interrupt landing at each point a protobuf schema is first read (`hlo.schema`: as its lock is
    taken, from Python 3.14 a call past which Python runs a signal's handler before the block's exit is
    armed) leaves the schema's lock free: a later read, on a thread of its own, returns the schema (row
    20832: one landing as the lock was taken left it taken, and every later count and compile waited)."""
    from google.protobuf import descriptor_pb2

    def read_again(files: list[bytes], read: list[hlo.Schema]) -> None:
        read.append(hlo.schema(files))

    landing = 0
    while True:
        files = [descriptor_pb2.FileDescriptorProto(
            name=f"interrupted_{landing}.proto", package=f"interrupted{landing}",
            message_type=[descriptor_pb2.DescriptorProto(name="Read")]).SerializeToString()]
        with an_interrupt_at(landing, hlo.schema) as calls:
            try:
                hlo.schema(files)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        read: list[hlo.Schema] = []
        later = threading.Thread(target=read_again, args=(files, read), daemon=True)
        later.start()
        later.join(60)
        assert not later.is_alive(), f"an interrupt at the read's {landing} left its lock taken"
        assert f"interrupted{landing}.Read" in read[0].classes
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_lowerings_export_leaves_the_earlier_or_the_later_whole(tmp_path):
    """An interrupt landing at each point of a lowering's export (`Lowered.write`, its publication through
    `dew._files.swapped`, its probes and teardown among it) where an earlier one was leaves the directory the
    earlier export whole or the later one whole, never a mix, and nothing of the export beside it: no
    staging, no earlier tree, no descriptor open (row 20842: each file was rewritten in place, so an export
    cut short left the earlier one's programs beside some of the later one's; row 20874: one landing as the
    staging was made or torn down left it, or its lock's descriptor)."""
    from dew import _files, _records
    from dew.training._lowering import Lowered

    def held(directory: pathlib.Path) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in directory.iterdir()}

    x = jnp.ones(4)
    earlier = Lowered("sm90", [("update", jax.jit(lambda v: v + 1).lower(x)),
                               ("step", jax.jit(lambda v: v * 2).lower(x))])
    later = Lowered("sm90", [("step", jax.jit(lambda v: v - 1).lower(x)),
                             ("step", jax.jit(lambda v: v * 3).lower(x))])
    def descriptors() -> set[str]:
        return set(os.listdir("/proc/self/fd"))

    later.write(tmp_path / "later")
    whole = held(tmp_path / "later")
    landing = 0
    while True:
        directory = tmp_path / f"programs-{landing}"
        earlier.write(directory)
        before, opened = held(directory), descriptors()
        # The calls `swapped` defines among them (its write's scope), and the scope's own frame.
        nested = [types.SimpleNamespace(__code__=code) for code in _files.swapped.__code__.co_consts
                  if isinstance(code, types.CodeType)]
        exporting = (Lowered.write, Lowered._published, _files.swapped, *nested, _records.scoped.__wrapped__,
                     _files._Swap.prepared, _files._Swap.committed, _files._Swap.given_back,
                     _files._made_mode, _files._keeps_folder_group, _files._removed)
        with an_interrupt_at(landing, *exporting) as calls:
            try:
                later.write(directory)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        assert held(directory) in (before, whole), f"an interrupt at {landing} left {sorted(held(directory))}"
        left = [path.name for path in tmp_path.iterdir() if path.is_dir() and path.name.startswith(".dew-")]
        assert not left and descriptors() <= opened, f"an interrupt at {landing} left {left}"
        # No staging named the destination's past the export (`published_counterpart`).
        assert _files._STAGED.get() is None, f"an interrupt at {landing} left {_files._STAGED.get()}"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_staged_write_publishes_it_whole_or_not_and_leaves_nothing_beside(
        tmp_path):
    """An interrupt landing at each point of a staged write (`dew._files.staged`: a tokenizer's cache, a
    DDUF's unpacking), its mode's probe and its staging's making and removal among them, leaves the directory
    written whole or absent, and nothing of the write beside it (row 20874's review: one landing past the
    staging's or the probe's making, before its cleanup began, left a `.dew-*` folder beside the cache).
    """
    from dew import _files

    def write(directory: pathlib.Path) -> None:
        def written(staging: pathlib.Path) -> None:
            (staging / "vocab.json").write_text("{}")
            (staging / "merges.txt").write_text("")

        _files.staged(directory, written)

    # The staging's own frames among them: its making and publication, the calls `staged` defines.
    nested = [types.SimpleNamespace(__code__=code) for code in _files.staged.__code__.co_consts
              if isinstance(code, types.CodeType)]
    writing = (write, _files.staged, *nested, _files._made_mode, _files._removed, _files.published)
    landing = 0
    while True:
        directory = tmp_path / f"cache-{landing}"
        with an_interrupt_at(landing, *writing) as calls:
            try:
                write(directory)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        written = sorted(path.name for path in directory.iterdir()) if directory.exists() else None
        assert written in (None, ["merges.txt", "vocab.json"]), f"an interrupt at {landing} left {written}"
        left = [path.name for path in tmp_path.iterdir() if path.name.startswith(".")]
        assert not left, f"an interrupt at {landing} left {left}"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_a_counts_reader_asking_for_it_again_as_it_ends_takes_it(monkeypatch):
    """A reader of a FLOP count called back as the count ends (`Future.add_done_callback`, registered while
    it runs) may ask for that count again, and takes it, the count ending its future past the lock its asks
    take (row 20809: the count ended it holding `_COUNTING`, which the callback's ask then waited on for
    ever)."""
    from dew.telemetry.instrumentation import counting

    compiled = jax.jit(lambda x: x @ x).lower(jnp.ones((4, 4))).compile()
    asked: list[StepFlops | None] = []
    took, released = threading.Event(), threading.Event()
    executable = jax.stages.Compiled.runtime_executable

    def held_back(program: jax.stages.Compiled):
        released.wait(60)
        return executable(program)

    def again(_: object) -> None:
        asked.append(counting(compiled).result())
        took.set()

    with monkeypatch.context() as patched:
        patched.setattr(jax.stages.Compiled, "runtime_executable", held_back)
        counting(compiled).add_done_callback(again)
        released.set()
        assert took.wait(60)
    assert asked[0] is not None and asked[0].model == 128.0


def test_an_interrupt_at_each_call_of_a_rung_records_write_leaves_the_next_write_of_its_path_to_end(
        tmp_path):
    """An interrupt landing at each call a rung record's pending write makes as it registers
    (`rungs.kept_counted`) leaves it registered and begun on its count, or neither: the next plan's write
    of the same record ends once its count does, the record its rung (row 20811: one past its registration,
    before it was begun on the count, left a write nothing ends, which the next read and write of the record
    waited on for ever)."""
    from dew import _cache
    from dew.training import rungs

    landing = 0
    while True:
        record = tmp_path / f"rung-{landing}.json"
        pending: Produced[StepFlops | None] = Produced()
        with an_interrupt_at(landing, rungs.kept_counted) as calls:
            try:
                rungs.kept_counted(record, {"step": "x"}, {"split": 1}, None, pending)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        later: Produced[StepFlops | None] = Produced()
        written = rungs.kept_counted(record, {"step": "x"}, {"split": 2}, None, later)
        pending.set_result(None)
        later.set_result(None)
        assert written.result(timeout=60) is None
        assert _cache.read_kept(record)["rung"]["split"] == 2
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_traces_fact_records_and_held_values_leaves_their_locks_free():
    """An interrupt landing at each point a compile's trace records the facts it reads and takes the values
    held under them (`dew._facts`: `copied`, `replay`, a fact's read; `dew._cache.holding`), where a compile
    lets interrupts into its trace (`dew.jit`), ends that compile or lets it run on, and leaves the locks
    they take free: the next compile runs (Python 3.14: one landing past a lock's taking, before its block
    armed its release, left it taken, and the next trace waited on it for ever)."""
    from dew import _cache, _facts, jit
    from dew.nn import activations, norms

    def stream(by: float, landing: int) -> Callable[[jax.Array, jax.Array], jax.Array]:
        """A program of its own, its trace cold: keyed by the landing it is of, which no operation of it
        reads, so it compiles as the last of its `by` did, from the cache."""
        def normed(x: jax.Array, scale: jax.Array, _of: int = landing) -> jax.Array:
            return by * norms.stream_rms_normalized(x, None, scale, 1e-6, jnp.float32, scale_offset=False,
                                                    scale_after_cast=False, fp32_statistics=True,
                                                    activation=activations.silu)[1]
        return normed

    x, scale = jnp.ones((4, 128), jnp.float32), jnp.ones((128,), jnp.float32)
    landing = 0
    while True:
        with an_interrupt_at(landing, _cache.holding, _facts.copied, _facts.replay, _facts.x64) as calls:
            try:
                jit(stream(1.0, landing))(x, scale)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        assert float(jit(stream(-1.0, landing))(x, scale).sum()) < 0
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_the_tables_a_compile_reads_leaves_their_locks_free():
    """An interrupt landing at each point a trace or a compile reads or writes one of the tables it shares
    with other threads (a run's compiled steps, `CodeBounded`; the cache's events, `CacheReads`; Dew's
    modules by name; a hooked program's key; an algebra node; the programs admitted to the devices,
    `Resident`) leaves every lock free: another thread then takes them all (Python 3.14: one landing past a
    lock's taking, before its block armed its release, left it taken for ever)."""
    from dew._code import _Tree
    from dew._rime.algebra import AlgebraNode, Term
    from dew.communicators import Resident
    from dew.nn.kernels import kept_lowerings
    from dew.telemetry.compiles import CACHE_EVENTS, CacheReads
    from dew.training.memory import CodeBounded

    held: CodeBounded[int, str] = CodeBounded()
    reads, modules, resident = CacheReads(), _Tree(), Resident()

    def used(key: int) -> None:
        held.hold(key, "a step", 1)
        assert held.get(key) == "a step" and key in held and len(held) and key in list(held)
        held.pop(key)
        for event in CACHE_EVENTS:
            reads.event(event)
        reads.counts()
        assert modules.get("dew") and modules.get(f"dew.none{key}") is None

        body = jax.make_jaxpr(lambda x: x + key)(1.0).jaxpr
        kept_lowerings.hooked_program(body)
        Term.leaf(1000 + key)
        resident.watch(key, body)
        resident.dispatched(key)

    tables = (CodeBounded.hold, CodeBounded.get, CodeBounded.pop, CodeBounded.__contains__,
              CodeBounded.__iter__, CodeBounded.__len__, CacheReads.event, CacheReads.counts, _Tree._lookup,
              kept_lowerings.hooked_program, AlgebraNode.__new__, Resident.watch, Resident.ran)
    landing = 0
    while True:
        with an_interrupt_at(landing, *tables) as calls:
            try:
                used(landing)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        apart = threading.Thread(target=used, args=(-1 - landing,), daemon=True)
        apart.start()
        apart.join(60)
        assert not apart.is_alive(), f"an interrupt at {landing} left a table's lock taken"
        if not interrupted:
            break
        landing += 1
    assert landing > len(tables)


def test_an_interrupt_at_each_point_of_a_compilers_rung_hand_off_leaves_any_write_published_its_drains(
        tmp_path):
    """An interrupt landing at each point a compiler hands its plan's rung record's write to its drain
    (`StepCompiler._keep_rung`, `rungs.kept_counted`), its count pending, leaves a write it published the
    drain's own: the drain's next pass waits for it, and the record is whole once the drain ends (row
    20811's review: one landing past the write's registration left it off the drain, which waited on the
    count alone, so the compile unwound while its rung was still being written)."""
    from dew import _cache
    from dew.training import rungs
    from dew.training.compiler import StepCompiler

    compiler = make_trainer()._compiler
    landing = 0
    while True:
        record = tmp_path / f"rung-{landing}.json"
        pending: Produced[StepFlops | None] = Produced()
        with an_interrupt_at(landing, StepCompiler._keep_rung, rungs.kept_counted) as calls:
            try:
                compiler._rung_kept(record, {"step": "x"}, {"split": 1}, None, pending)()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        published = rungs._WRITING.get(record)
        assert published is None or published in compiler._keeps, f"an interrupt at {landing} left it off"
        pending.set_result(None)
        compiler.steps_kept()
        if published is not None:
            assert published.done() and _cache.read_kept(record)["rung"]["split"] == 1
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_a_public_compile_publishes_its_rung_record_whole_and_a_later_compile_takes_it(monkeypatch,
                                                                                       tmp_path):
    """A public compile (`Trainer.compile`) returns once its plan's rung record is published whole, its
    count's FLOPs in it under its executable's fingerprint, and a later compile of the same step takes that
    record, the one there is: its FLOPs read off it, none counted or written again (row 20844: the only
    witness of the hand-off held every write back on a timer; row 20860: a later compile writing a record of
    its own under another key left the first as it was, and passed)."""
    from dew import _cache
    from dew.training.rungs import keep_rung

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path))
    trainer = make_trainer()
    state, batch = trainer.place()[0], next(batches())
    trainer.compile(state, batch)
    (record,) = tmp_path.glob("*.json")
    kept = _cache.read_kept(record)
    named, model, *rest = kept["rung"]["flops"]
    assert named is not None and (flops := trainer.step_flops) is not None and model == flops.model
    # A count the step's own never is, under its executable's fingerprint: what taking the record reads.
    marked = 7 * model
    keep_rung(record, kept["key"], {**kept["rung"], "flops": [named, marked, *rest]})
    taken = _cache.read_kept(record)
    replace, replaced = os.replace, []

    def watched(source: str | os.PathLike, target: str | os.PathLike) -> None:
        replaced.append(pathlib.Path(target))
        replace(source, target)

    later = make_trainer()
    monkeypatch.setattr(os, "replace", watched)
    later.compile(state, batch)
    later._compiler.steps_kept()
    monkeypatch.setattr(os, "replace", replace)
    # Taken, the record is left as it is: not written again, even with its own contents.
    assert record not in replaced, replaced
    assert list(tmp_path.glob("*.json")) == [record] and _cache.read_kept(record) == taken
    assert (read := later.step_flops) is not None and read.model == marked


def test_a_rung_records_write_on_a_count_already_done_is_handed_on_before_it_is_written(tmp_path,
                                                                                         monkeypatch):
    """A rung record's write registered on a count already done (`rungs.kept_counted`: a plan's count read
    off its record) is handed back while it is written behind, never written as it is handed on, where a
    compile holds its interrupts (row 20811's review: written there, a durable write held them)."""
    from dew.training import rungs

    replace = os.replace
    reached, released, returned = threading.Event(), threading.Event(), threading.Event()
    held: list[bool] = []

    def held_write(source: str | os.PathLike, target: str | os.PathLike) -> None:
        reached.set()
        released.wait(60)
        replace(source, target)

    def watched() -> None:
        held.append(reached.wait(30) and returned.wait(5))
        released.set()

    monkeypatch.setattr(os, "replace", held_write)
    done: Produced[StepFlops | None] = Produced()
    done.set_result(None)
    watcher = threading.Thread(target=watched, daemon=True)
    watcher.start()
    written = rungs.kept_counted(tmp_path / "rung.json", {"step": "x"}, {"split": 1}, None, done)
    returned.set()
    watcher.join(60)
    assert held == [True] and written.result(timeout=60) is None


def test_xlas_message_classes_outlive_a_collection_nothing_else_holds_them_across():
    """Each message class of XLA's schema (`hlo.schema`), a sub-message's no reader asks for by its name
    among them, lives through a collection nothing else holds it across, as long as the schema: protobuf's
    upb binding holds a class in a weak cache alone, and a collection on the main thread cleared one that a
    FLOP count's thread then took from that cache and faulted on (row 20783)."""
    import weakref
    from typing import Any

    from dew.telemetry import hlo

    instruction: Any = hlo.message_class("xla.HloInstructionProto")()
    held = weakref.ref(type(instruction.metadata))
    del instruction
    gc.collect()
    assert held() is not None and held() is hlo.message_class("xla.OpMetadata")


def test_xlas_schema_is_one_for_every_thread_asking_for_it_at_once():
    """XLA's schema (`hlo.schema`) is one for every thread of a fresh process asking for it at once, each
    taking the same pool and classes: a cache whose concurrent first asks each made a schema kept one, the
    classes of the others let go to the collector (row 20783's review)."""
    import subprocess
    import sys

    source = """
import threading
from dew.telemetry import hlo
asking, taken = threading.Barrier(8), []
def ask():
    asking.wait()
    taken.append((hlo.pool(), hlo.message_class("xla.ShapeProto")))
threads = [threading.Thread(target=ask) for _ in range(8)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(len(taken), len({id(pool) for pool, _ in taken}), len({id(made) for _, made in taken}))
"""
    told = subprocess.run([sys.executable, "-c", source], check=True, capture_output=True, text=True)
    assert told.stdout.split() == ["8", "1", "1"], told.stdout


def test_making_programs_counts_each_moment_once_and_the_compiles_of_a_batch_side_by_side():
    """What making a program takes (`compiles.made`): JAX's work on it, a trace within another a part of it,
    and where its compile is read from JAX's persistent cache, what that saved; or, where an earlier process
    traced it, that one's word. A block's programs take that one after another, past the time the block ran
    for, and those compiled together the lowerings in turn and the compiles as many at once as threads do."""
    def heard(event: str, seconds: float) -> None:
        jax.monitoring.record_event_duration_secs(event, seconds)

    trace, _, compiled = compiles.EVENTS
    with compiles.spanning("read from JAX's cache") as span:
        heard(trace, 0.25)
        heard(trace, 1.0)
        heard(compiled, 1.0)
        heard(compiles.SAVED, 6.0)
        heard(compiles.SAVED, -0.5)
    programs = [(span, None), (compiles.Span("kept"), compiles.Took(2.0, 3.0)),
                (compiles.Span("kept"), compiles.Took(1.0, 6.0))]
    # The clock's own share is far under the half second a rounding takes in.
    with compiles.making() as block:
        took = [compiles.made([program])[0] for program in programs]
    assert [tuple(map(round, each)) for each in took] == [(1, 7), (2, 3), (1, 6)]
    assert round(block.seconds) == 6 + 5 + 7
    for threads, compiling in (1, 16), (2, 8), (8, 7):
        with compiles.making() as block:
            assert compiles.made(programs, threads) == took
        assert round(block.seconds) == 4 + compiling - 2


def test_fit_reports_the_wait_on_input_and_a_later_compile():
    """An input slower than the step shows as train/data_wait_ms, and a batch
    of a shape the loop has not met, a later phase's its loader states
    (`Loader.batches`), compiles inside its tick, which reports the compile as
    train/compile_s; the ticks that compiled nothing report none.

    Each batch's 100 ms delay starts at the tick of the step two before the
    one it feeds, read as the step before is dispatched, when the loop is
    about to ask for it, so the loop waits nearly all of it however long its
    own work between reads takes. A delay that ran beside the loop's work
    would leave a wait of 100 ms less that work, which a loaded runner
    stretched past 58 ms."""
    steps = 10
    tracker = TickGatedTracker(steps)

    def slow():
        rng = np.random.default_rng(0)
        for index, rows in enumerate(itertools.chain([BATCH] * 2, itertools.repeat(2 * BATCH))):
            if 1 < index <= steps:
                tracker.ticked[index - 1].wait()
            time.sleep(0.1)
            x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    make_trainer(tracker=tracker).fit(
        Loader(lambda partition: slow(), None, batch=BATCH, records=None, batches=(BATCH, 2 * BATCH)),
        steps=steps, log_every=1)

    ticks = [p for _, p in tracker.scalars if "train/step_time_ms" in p]
    assert len(ticks) == 10
    waits = [p["train/data_wait_ms"] for p in ticks]
    assert min(waits[-4:]) >= 50, waits
    assert [("train/compile_s" in p) for p in ticks] == [False, False, True] + [False] * 7
    assert ticks[2]["train/compile_s"] > 0


def accumulating(tracker, steps: int, log_every: int, **fitted):
    """The affine run of `steps` steps, its update pooling four, logged every `log_every` into `tracker`."""

    def rows():
        rng = np.random.default_rng(0)
        while True:
            x = rng.normal(size=(4 * BATCH, FEATURES)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    make_trainer(tracker=tracker, accumulation=4,
                 advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0))).fit(
        Loader(lambda partition: rows(), None, batch=4 * BATCH, records=None), steps=steps,
        log_every=log_every, **fitted)


def test_an_accumulating_runs_logs_rate_only_whole_windows_and_hold_no_step_counters():
    """A run whose update pools four steps, logged every three: its log at step 3, which closed no update,
    reports its counts and no rates; its last, whose own step commits, rates (row 15749: every log rated its
    own steps, a commit's seconds on one and microseconds on the next). Logged once in forty steps, it
    holds no counters of each step on the devices: the arrays alive grow by no step's, counted once the
    interpreter has collected its garbage (row 16794: uncollected cycles from this test's earlier run and
    the run's own earlier steps, freed whenever the collector next ran, moved the count by a dozen either
    way)."""
    tracker = RecordingTracker()
    accumulating(tracker, 12, 3)
    # The run's goodput summary is logged last, at its final step.
    rated = {step for step, scalars in tracker.scalars if "train/step_time_ms" in scalars}
    assert [step for step, scalars in tracker.scalars if "train/data_wait_ms" in scalars] == [3, 6, 9, 12]
    assert 3 not in rated and 12 in rated and rated <= {6, 9, 12}, rated

    def alive(state) -> int:
        gc.collect()
        return len(jax.live_arrays())

    observed = Observe(10, alive)
    accumulating(RecordingTracker(), 40, 1000, observe=observed)
    counts = [count for _, count in observed.values]
    assert len(counts) == 4 and counts[3] - counts[1] < 10, counts


@pytest.mark.parametrize("logged", [6, 4], ids=["after-the-commit", "at-the-commit"])
def test_a_fits_last_log_rates_the_window_whose_commit_finished_before_its_read(monkeypatch, logged):
    """A fit of four-step updates, each step a different length (1, 2, 3, 4, 5, 6 seconds) and step four's
    fill a quarter, its step four finishing after the loop's last look and before its last log's read
    begins: the writer's watcher, handed step four as the loop watched it (`Interval.watched_step`,
    `LogWriter.watch`), saw it finish at ten seconds, so the read rates steps one to four over their ten
    seconds, tokens and fill (13 of 16 parts), holding the unfinished update's steps unrated (rows 15749,
    15784: the window was lost, or the read found the step done, no one having seen it finish, and rated
    nothing), whether its last log is after the commit (at step six, steps five and six held) or at it
    (step four, taken done at fifteen seconds); the loop's later look leaves the earlier finish it saw, and
    the writer's close, the last step handed to its watcher done as it closes and noted only once close joins
    the watcher, returns with that step noted."""
    import types

    from dew.state import Count
    from dew.training import interval as interval_module
    from dew.training.interval import LogWriter, Reading, Taken, Tally, windowed

    clock = [0.0]
    monkeypatch.setattr(interval_module, "time", types.SimpleNamespace(time=lambda: clock[0]))
    ends = {1: 1.0, 2: 3.0, 3: 6.0, 4: 10.0, 5: 15.0, 6: 21.0, 7: 28.0}
    scored = {step: 1024 if step == 4 else 4096 for step in ends}

    class Running:
        """A step's loss its loop never saw done."""

        def __init__(self, step):
            self.step = step

        def is_ready(self):
            return clock[0] >= ends[self.step]

        def block_until_ready(self):
            clock[0] = max(clock[0], ends[self.step])
            return self

    joining = threading.Event()

    class Closing(Running):
        """The last step handed, done as the writer closes (`LogWriter.close`), its watcher released to note
        it only once close joins the watcher: a close that returns with it noted waited for its watcher."""

        def is_ready(self):
            return True

        def block_until_ready(self):
            joining.wait()
            return self

    writer = LogWriter()
    log = Interval(0.0, None, window=4)
    log.watching = functools.partial(writer.watch, noted=log.noted)
    clock[0] = 3.5  # the loop watches step four as it dispatches it
    log.watched_step(4, Running(4))
    # The watcher the writer started for it, its join releasing the last step's finish.
    watcher = writer._watcher
    joined = watcher.join

    def join(timeout=None):
        joining.set()
        joined(timeout)

    monkeypatch.setattr(watcher, "join", join)
    try:
        log.awaited(4)
        clock[0] = 15.0  # the loop looks again, late, and the read begins once step four has finished
        log.seen()
        reading = Reading(np.float32(1.0), {}, np.float32(1.0), None, None, None, {},
                          (np.float32(1.0), np.float32(1.0)), None, None, {},
                          scored=Count.words(sum(scored[step] for step in range(1, logged + 1))),
                          closed=(np.int32(4), np.int32(1), np.float32(0.0),
                                  Count.words(sum(scored[step] for step in range(1, 5)))))
        counts = Interval(0.0, None, since_log=logged, samples=8 * logged, computed=logged * 4096)
        tallies = tuple(Tally(k, 8 * k, 4096 * k, None, 0.0, 0.0) for k in range(1, logged + 1))
        # The log at the commit takes its step done at fifteen seconds; the one after, step six at twenty-one.
        taken = Taken(logged, log, counts, reading, 21.0 if logged == 6 else 15.0, tallies, watched=4)
        read, elapsed, done, closed = taken.read(None, 0.0)
        rated, held = windowed(done - elapsed, counts, read, closed, None)
        assert rated is not None and (rated[0].steps, rated[1]) == (4, 10.0), rated
        scalars = logged_scalars(read, counts, elapsed, one_device(), rollout=False, pooled=True, rated=rated)
        assert scalars["train/step_time_ms"] == 2500.0, scalars
        assert scalars["train/real_token_share"] == 0.8125, scalars
        assert held is not None and held.steps == (2 if logged == 6 else 0), held
        assert logged == 4 or held.begun == 10.0, held
        # Closed with its last step done, the writer returns once its watcher noted the last step handed.
        log.watched_step(logged + 1, Closing(logged + 1))
        clock[0] = ends[logged + 1]
        writer.close()
        assert log.watch.through == log.watch.handed == logged + 1, (log.watch.through, log.watch.handed)
    finally:
        # The test's watcher released, stopped and waited on, whatever failed.
        joining.set()
        writer.close()
        joined(timeout=60)


def test_a_log_at_its_commit_waits_for_the_watchers_finish_the_loop_saw_later(monkeypatch):
    """A log taken at step four, the watcher having seen the step finish at ten seconds but publishing it
    only once the log's read waits for it, after the loop saw the step done at fifteen and took the log
    (`Interval.take`): its read waits for the watcher's note of every step handed to it through its take
    before it ends the interval, so the interval ends at ten seconds (row 15857: it ended at fifteen,
    retiring the step without waiting, and the late note was refused)."""
    import types

    from dew.training import interval as interval_module

    clock = [3.5]
    monkeypatch.setattr(interval_module, "time", types.SimpleNamespace(time=lambda: clock[0]))

    class Finished:
        """Step four's loss, done at ten seconds."""

        def is_ready(self):
            return clock[0] >= 10.0

    log = Interval(0.0, None, window=4)
    log.watching = lambda step, loss: None  # the watcher's thread, which publishes below
    loss = Finished()
    log.watched_step(4, loss)
    clock[0] = 15.0  # the loop sees step four done and takes the log at it
    taken = log.take(4, loss, {}, np.ones((), bool), (None, None), {}, {})
    # The watcher publishes once the read waits for it, the read's wait still the interval's own.
    waiting, awaited = threading.Event(), log.awaited

    def entered(step: int) -> None:
        if step >= 4:  # a wait that covers step four, not one that waits on nothing
            waiting.set()
        awaited(step)

    log.awaited = entered

    def publish():
        waiting.wait()
        log.noted(4, 10.0)

    watcher = threading.Thread(target=publish)
    watcher.start()
    try:
        _, _, done, _ = taken.read(None, 0.0)
    finally:
        waiting.set()  # a read that never waits ends first, the note after it
        watcher.join()
    assert done == 10.0, done


def test_a_log_rates_the_steps_through_the_last_commit_the_loop_saw_done_and_holds_the_rest():
    """Read as a run's writer reads them (`Taken.read`, `windowed`), the logs of an update of four steps,
    every three steps, each step a second on the devices and computing 4,096 tokens, each window's last
    scoring a quarter of them, the loop running ahead so it never saw step 4 done: the log at step 3 reads
    no commit and rates nothing; the one at 6 reads step 4's commit but no time for it, so it rates nothing
    and holds steps 1 to 6 (review of row 15749: the log's own end, given to step 4, rated four steps over
    six seconds and the next four over two); the one at 9 rates steps 1 to 8 over the eight seconds to
    where the loop saw step 8 done, their tokens and fill (13 of 16 parts) those steps'; the one at 12,
    whose own step commits, rates steps 9 to 12 from there."""
    from dew.state import Count
    from dew.training.interval import Reading, Taken, Tally, windowed

    full, quarter = 4096, 1024
    scored = {step: quarter if step % 4 == 0 else full for step in range(1, 13)}
    interval = Interval(0.0, None, window=4)
    interval.finished[8] = 8.0  # where the loop saw step 8 done; step 4 it never saw

    def taken(first: int, last: int) -> Taken:
        steps = range(first, last + 1)
        commit = max((step for step in steps if step % 4 == 0), default=None)
        place = 0 if commit is None else commit - first + 1
        through = sum(scored[step] for step in range(first, (commit or first - 1) + 1))
        reading = Reading(np.float32(1.0), {}, np.float32(1.0), None, None, None, {},
                          (np.float32(commit is not None), np.float32(commit is not None)), None, None, {},
                          scored=Count.words(sum(scored[step] for step in steps)),
                          closed=(np.int32(place), np.int32(place > 0), np.float32(0.0),
                                  Count.words(through)))
        counts = Interval(0.0, None, since_log=len(steps), samples=8 * len(steps), computed=full * len(steps))
        tallies = tuple(Tally(k, 8 * k, full * k, None, 0.0, 0.0) for k in range(1, len(steps) + 1))
        return Taken(last, interval, counts, reading, float(last), tallies)

    held, since, logged = None, None, {}
    for first, last in ((1, 3), (4, 6), (7, 9), (10, 12)):
        log = taken(first, last)
        read, elapsed, since, closed = log.read(None, since)
        rated, held = windowed(since - elapsed, log.counts, read, closed, held)
        logged[last] = logged_scalars(read, log.counts, elapsed, one_device(), rollout=False, pooled=True,
                                      rated=rated)
        if last == 6:
            assert rated is None and held is not None and (held.begun, held.steps) == (0.0, 6), held

    for last in (3, 6):
        assert not {"train/step_time_ms", "train/real_token_share"} & set(logged[last]), logged[last]
        assert logged[last]["train/data_wait_ms"] == 0.0
    for last in (9, 12):
        # A second a step; 13,312 tokens scored of every 16,384 computed.
        assert logged[last]["train/step_time_ms"] == 1000.0, (last, logged[last])
        assert logged[last]["train/real_token_share"] == 0.8125, (last, logged[last])
    assert logged[9]["train/tokens"] == (6 * full + 2 * quarter) / 8, logged[9]
    assert held is not None and held.steps == 0


GATHERED = """
HloModule gathers, is_scheduled=true

body {
  p = (s32[], f32[2,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  w = f32[2,8] get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  each = f32[4,8] all-gather(w), replica_groups={{0,1}}, dimensions={0}
  ROOT t = (s32[], f32[2,8]) tuple(next, w)
}

cond {
  p = (s32[], f32[2,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(3)
  ROOT lt = pred[] compare(i, n), direction=LT
}

gathering {
  b = f32[2,8] parameter(0)
  ROOT g = f32[4,8] all-gather(b), replica_groups={{0,1}}, dimensions={0}
}

idle {
  b = f32[2,8] parameter(0)
  ROOT twice = f32[4,8] concatenate(b, b), dimensions={0}
}

ENTRY e {
  w0 = f32[4,8] parameter(0)
  w1 = f32[2,8] parameter(1)
  x = f32[2,8] parameter(2)
  w2 = f32[2,8] parameter(3)
  whole = f32[8,8] all-gather(w0), replica_groups={{0,1}}, dimensions={0}
  started = (f32[2,8], f32[4,8]) all-gather-start(w1), replica_groups={{0,1}}, dimensions={0}
  landed = f32[4,8] all-gather-done(started)
  ahead = (f32[2,8], f32[4,8]) all-gather-start(w2), replica_groups={{0,1}}, dimensions={0}
  between = f32[2,8] add(x, x)
  behind = f32[4,8] all-gather-done(ahead)
  rows = f32[4,8] all-gather(x), replica_groups={{0,1}}, dimensions={0}
  flag = pred[] parameter(4)
  chosen = f32[4,8] conditional(flag, w2, w2), true_computation=gathering, false_computation=idle
  zero = s32[] constant(0)
  state = (s32[], f32[2,8]) tuple(zero, w1)
  loop = (s32[], f32[2,8]) while(state), condition=cond, body=body
  ROOT out = (f32[8,8], f32[4,8], f32[4,8], f32[4,8], f32[2,8]) tuple(whole, landed, behind, rows, between)
}
"""
"""Three weights' gathers in a scheduled module: the first's (256 bytes) run as one op, the second's (128
bytes) started and completed with nothing between, the third's (128 bytes) with a launch between, the third
again in one branch of a conditional (128 bytes, at fewest never), and a loop of three trips gathering the
second, which it carries unchanged (128 bytes a trip); a batch's input's (parameter 2) gathered as one op."""


@pytest.mark.mesh(devices=2)
def test_a_gather_of_a_batchs_input_counts_in_no_weights_gathers():
    """A step's arguments a weight, an input it gathers whole before its product, and an argument it never
    reads (JAX prunes it, the entry's parameters numbered past it), its loss and gradients taken under a remat
    that saves nothing, and a constant past what JAX embeds, which it hoists to an entry parameter ahead of
    the arguments: the weight's 128 bytes gathered in its forward and again in its backward's recompute; the
    input's gathers, of an argument as directly as the weight's, are a batch's and count in neither (every
    argument was read as a weight before; the constant shifted every argument's parameter past the one it
    held, read through JAX's private kept indices). Read with the arguments' origins unknown, the weight's
    gathers are unread, never none. Read in a scheduled module (`gathered_weights`, `GATHERED`): a gather in
    a loop's body of a weight the loop carries unchanged counts once a trip, one in a conditional's branch at
    fewest never and at most once, and only a gather started apart from its completion with a launch between
    is one a launch may hide (row 21049: one completed as it started counted as hidden; row 21046: a loop's
    and a branch's gathers counted none); a batch's input counts in none."""
    from dew.telemetry.instrumentation import entry_weights, gathered_weights, weight_gathers

    mesh = jax.make_mesh((2,), ("fsdp",), devices=jax.devices()[:2])
    rows = P("fsdp", None)
    unread = jax.ShapeDtypeStruct((3,), jnp.float32, sharding=NamedSharding(mesh, P()))
    weight = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=NamedSharding(mesh, rows))
    inputs = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, rows))

    def local(weight, inputs):
        whole = jax.lax.all_gather(weight, "fsdp", axis=0, tiled=True)
        return jnp.sum(jax.lax.all_gather(inputs, "fsdp", axis=0, tiled=True) @ whole)

    layer = jax.checkpoint(jax.shard_map(local, mesh=mesh, in_specs=(rows, rows), out_specs=P(),
                                         check_vma=False), policy=jax.checkpoint_policies.nothing_saveable)

    table = np.linspace(0.0, 1.0, 512, dtype=np.float32)  # 2 KiB

    def step(unread, weight, inputs):
        del unread
        loss, grads = jax.value_and_grad(layer, argnums=(0, 1))(weight, inputs)
        return loss * jnp.sum(jnp.asarray(table)), grads

    compiled = jax.jit(step).trace(unread, weight, inputs).lower().compile()
    assert weight_gathers(compiled, entry_weights(compiled, [False, True, False])) == {
        "forward": 128, "backward": 128, "unknown": 0}
    unknown = weight_gathers(compiled, entry_weights(compiled, [None, None, None]))
    assert unknown is not None and unknown["forward"] == unknown["backward"] == 0 < unknown["unknown"]

    def weights(number: int, element: int | None) -> bool:
        del element
        return number in (0, 1, 3)

    gathered = gathered_weights(GATHERED, weights)
    assert gathered is not None
    assert [(each.bytes, each.runs, each.hidden) for each in gathered] == [
        (256, (1.0, 1.0), False), (128, (1.0, 1.0), False), (128, (1.0, 1.0), True), (128, (0.0, 1.0), False),
        (128, (3.0, 3.0), False)], gathered
    assert {each.groups for each in gathered} == {((0, 1),)}, gathered
    assert weight_gathers(GATHERED, weights) == {"forward": 896, "backward": 0, "unknown": 128}


def a_fused_attention_counts_the_pairs_its_mask_computes(window):
    """A causal kernel computes about half the scores, a sliding window fewer: the forward's two
    products and the backward's four count one multiply-add per pair it reaches, head and width, the
    model's work, and the hardware's adds the backward's recomputed `Q K^T`, which the kernel kept off
    memory (row 3948). On an H100 FlashAttention-3 counted the whole square of a causal call, twice its
    work."""
    batch, length, heads, width = 1, 256, 2, 128
    shape = jax.ShapeDtypeStruct((batch, length, heads, width), jnp.bfloat16)
    spans = {} if window is None else {"local_window_size": (window, 0)}

    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, implementation="cudnn", is_causal=True, **spans)

    def loss(q, k, v):
        return attend(q, k, v).astype(jnp.float32).sum()

    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * batch * heads * pairs * width
    forward = step_flops(jax.jit(attend).lower(shape, shape, shape).compile())
    both = step_flops(jax.jit(jax.grad(loss, argnums=(0, 1, 2))).lower(shape, shape, shape).compile())
    assert forward is not None and (forward.model, forward.hardware) == (2 * product, 2 * product)
    assert both is not None and (both.model, both.hardware) == ((2 + 4) * product, (2 + 4 + 1) * product)


def a_run_prepared_on_a_gpu_keeps_its_picks_where_the_policy_puts_them(tmp_path):
    """A run `prepare_process` readies with no directory of its own caches under the user's cache
    directory, and its GPU compile writes the autotuner's picks to this jaxlib's own directory there
    (`autotune_dir`), which its XLA_FLAGS name before the backend opens; JAX puts none of its own in
    the cache directory, whose picks would serve every jaxlib alike."""
    import subprocess
    import sys

    program = (
        "from dew.training import prepare_process\n"
        "prepare_process(multi_host=False)\n"
        "import jax, jax.numpy as jnp\n"
        "a = jnp.ones((512, 512), jnp.bfloat16)\n"
        "jax.jit(lambda x: jax.nn.relu(x @ x.T) @ x)(a).block_until_ready()\n"
        "print(jax.config.jax_compilation_cache_dir)\n"
    )
    env = {key: value for key, value in os.environ.items()
           if key not in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE",
                          "DEW_XLA_CACHE_ROOT")}
    env.update(XLA_FLAGS="--xla_gpu_autotune_level=4", XDG_CACHE_HOME=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    cache = pathlib.Path(done.stdout.strip().splitlines()[-1])
    assert cache.is_relative_to(tmp_path)
    picks = pathlib.Path(autotune_dir(str(cache)))
    assert any(path.is_file() for path in picks.rglob("*"))
    assert not (cache / "xla_gpu_per_fusion_autotune_cache_dir").exists()


LOOPED = """
HloModule m

body {
  p = (s32[], f32[8,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[8,8] get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  y = f32[8,8] dot(x, x), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT t = (s32[], f32[8,8]) tuple(next, y)
}

cond {
  p = (s32[], f32[8,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(5)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY e {
  x = f32[8,8] parameter(0)
  zero = s32[] constant(0)
  start = (s32[], f32[8,8]) tuple(zero, x)
  w = (s32[], f32[8,8]) while(start), condition=cond, body=body
  ROOT r = f32[8,8] get-tuple-element(w), index=1
}
"""
"""A loop whose trips no backend states (a TPU executable's), its counter counting from 0 by 1 below 5, its
body one 8x8x8 product."""


def test_a_loop_no_backend_counts_is_counted_by_its_counter_past_what_the_count_keeps():
    """A count keeps of each computation only what it sizes and what calls a computation (`_counted`); a loop
    whose trips no backend states (`known_trip_count`) is read off its counter, its condition, its body's
    step and its start in its caller, which the count reads whole for it: its body's product five times."""
    flops = hlo_flops(LOOPED)
    assert flops is not None and flops.hardware == flops.model == 5 * 2 * 8 ** 3 and not flops.unsized


@pytest.mark.mesh(devices=4)
def test_an_expert_exchanges_rounds_count_at_the_most_its_routing_may_take():
    """An expert exchange over four devices whose routing may overflow a round (`moe._exchange_shard`, no
    capacity: each device's 128 slots, 32 a round, up to four rounds) runs its rounds as one loop over the
    rounds its routing takes, a count only its data states (`expert_exchange.overflow_rounds`); its loop also
    states the most rounds it may take, so the step's FLOP count holds them at that bound
    (`StepFlops.bounded`), forward and back: four rounds of the projection one round's exchange (a capacity
    of 16 slots an expert) counts once. The count read no trips off the routing's loop and gave none. A
    layout choice ranks the step on the work it counts (`memory.device_price`): a streamed step whose link
    runs past it stays dearer than a device plan recomputing its forward's rounds, where priced at the bound
    the link hid under rounds the routing may never take and the run streamed (row 20752)."""
    from dew.nn.expert_exchange import exchange_share, rounds_taken
    from dew.nn.kernels import generation
    from dew.nn.moe import _exchange_shard
    from dew.training.memory import dense_rate, device_price, streamed_price
    from dew.training.streaming import chosen

    count, top_k, width = 16, 8, 64
    mesh = jax.make_mesh((4,), ("expert",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:4])

    def project(rows, sizes, ids, weight):
        return rows @ weight, ()

    def compiled(capacity: int | None, *, trained: bool) -> jax.stages.Compiled:
        def exchanged(x, indices, weight):
            return _exchange_shard(project, x, indices, weight, None, num_experts=top_k, axes=("expert",),
                                   output_dtype=x.dtype, capacity=capacity)[0]

        mapped = jax.shard_map(exchanged, mesh=mesh, in_specs=(P("expert"), P("expert"), P()),
                               out_specs=P("expert"))

        def loss(x, indices, weight):
            return jnp.sum(jnp.square(mapped(x, indices, weight)))

        given = (jax.device_put(jnp.ones((4 * count, width), jnp.float32), NamedSharding(mesh, P("expert"))),
                 jax.device_put(jnp.tile(jnp.arange(top_k, dtype=jnp.int32), (4 * count, 1)),
                                NamedSharding(mesh, P("expert"))),
                 jax.device_put(jnp.ones((width, width), jnp.float32), NamedSharding(mesh, P())))
        program = jax.grad(loss, argnums=(0, 2)) if trained else mapped
        return jax.jit(program).lower(*given).compile()

    slots = count * top_k
    most = rounds_taken(slots, exchange_share(slots, 4))
    one, every = hlo_flops(compiled(16, trained=False)), hlo_flops(compiled(None, trained=False))
    assert one is not None and every is not None and most == 4
    assert one.hardware == 2 * 4 * exchange_share(slots, 4) * width * width and not one.bounded
    assert every.bounded == every.hardware == every.model == most * one.hardware
    trained = hlo_flops(compiled(None, trained=True))
    assert trained is not None and every.bounded < trained.bounded == trained.hardware

    # The device plan at a rung that recomputes the exchange's forward once more, its link between the
    # streamed step's rounds and that plan's, all of them at their bound.
    target = generation.gpu_target("h100")
    rate, link = dense_rate(target, jnp.bfloat16), target.host_link_rate
    assert link is not None
    recomputing = trained + every
    parameters = int((trained.bounded + recomputing.bounded) / 2 / rate * link / 3)
    device = device_price(recomputing, target, jnp.bfloat16)
    stream = streamed_price(trained, target, jnp.bfloat16, parameters, 0.0)
    assert not chosen(held=True, fits=True, device=device, stream=stream), (device, stream)
    assert device.bounded == recomputing.bounded / rate and stream.compute < stream.link


def test_a_step_counts_the_launches_xlas_rime_pass_declined():
    """A compiled module XLA's Rime pass wrote its declined launches into (`DECLINED`: each one's composite
    and why) counts them among its step's FLOPs (`StepFlops.declined`), logged as train/declined_launches
    and read back by name (`declined_launches`), averaged over an interval; a module it wrote none
    into counts none (row 20259: a composite declined after partitioning ran its decomposition unnoticed)."""
    from dew.telemetry.instrumentation import DECLINED, declined_launches

    declined = [{"name": "rime.grouped_gmm", "reason": "a tile no partitioned shape fills"},
                {"name": "rime.swiglu", "reason": "an alias the partitioned operands break"}]
    body = """
ENTRY e {
  p = f32[8,8] parameter(0)
  ROOT r = f32[8,8] dot(p, p), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
"""
    stated = json.dumps(json.dumps(declined))
    written = f"HloModule m, frontend_attributes={{{DECLINED}={stated}}}\n{body}"
    flops = hlo_flops(written)
    assert flops is not None and flops.declined == 2 and declined_launches(written) == tuple(declined)
    assert (2 * flops + flops).utilizations(3, 1.0, peak=1.0)["train/declined_launches"] == 2
    plain = hlo_flops(f"HloModule m\n{body}")
    assert plain is not None and plain.declined == 0 and plain.hardware == flops.hardware
    assert "train/declined_launches" not in plain.utilizations(1, 1.0, peak=1.0)
