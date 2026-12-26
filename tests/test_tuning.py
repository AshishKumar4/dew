"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by bucketed shape, resolved from
a pin, a stored pick or a heuristic, stored and read back in a fresh process, and measured on a GPU a
process has to itself."""

import contextlib
import dataclasses
import functools
import gc
import json
import os
import threading
import time
import weakref
from collections.abc import Hashable
from types import MappingProxyType
from typing import ClassVar

import jax
import jax.numpy as jnp
import pytest
import tokamax
from lane_environment import DETERMINISTIC_OPS
from generation_support import lowers
from process_support import READ_ONLY, fresh, keeping_picks

from dew.nn import sharding
from dew.nn.kernels import generation, mamba_ssd, pick_store, tuning, tuning_run, verdict_store
from dew.nn.kernels.templates import assembled, refusals
from dew.telemetry.benchmark import CuptiHeld

CHUNK = 64
"""The scan's chunk (`mamba_ssd.ssd_scan`'s, a power of two of at least 16)."""


def scan(x, dt, a, b, c, d, h0):
    """Mamba-2's chunked SSD scan on its ported Pallas launches (`mamba_ssd.ssd_scan`), interpreted where no
    CUDA GPU is targeted, as the recurrence's dispatch calls it: its output and final state."""
    return mamba_ssd.ssd_scan(x, dt, a, b, c, d, h0, None, CHUNK, not generation.cuda_at_least(8, 0),
                              generation.exact_sums())


def loss(x, dt, a, b, c, d, h0):
    y, final = scan(x, dt, a, b, c, d, h0)
    return jnp.sum(y) + jnp.sum(final)


def step():
    """A step's gradient of the scan: its forward's launches and its reverse's."""
    return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6)))


def _shapes(rows: int, heads: int = 2, width: int = 16, state: int = 16):
    """A row of `rows` tokens: bf16 activations `x` `[1, rows, heads, width]` and `B`, `C` `[1, rows, 1,
    state]` (whose chunk state and product launches each time a measured pick beside their derived config,
    `mamba_ssd.MEASURED`), fp32 steps `[1, rows, heads]`, `A`, `D` `[heads]` and the initial state."""
    bf16, fp32 = jnp.bfloat16, jnp.float32
    return tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((1, rows, heads, width), bf16), ((1, rows, heads), fp32), ((heads,), fp32),
        ((1, rows, 1, state), bf16), ((1, rows, 1, state), bf16), ((heads,), fp32),
        ((1, heads, width, state), fp32)))


def operands(rows: int):
    """Values at `_shapes(rows)`: a worker runs the step on them."""
    keys = jax.random.split(jax.random.key(0), 7)
    return tuple(jax.random.normal(key, spec.shape, jnp.float32).astype(spec.dtype)
                 for key, spec in zip(keys, _shapes(rows), strict=True))


def traced(rows: int) -> list[tuning.Observed]:
    """The launches the step at `rows` tokens makes as it traces, each as the tuner records it
    (`tuning.seen`)."""
    with tuning.seen() as found:
        jax.make_jaxpr(step())(*_shapes(rows))
    return list(found)


def taken(rows: int) -> dict[str, list]:
    """The config each launch of the step at `rows` tokens takes as it traces, by its op's name, each as its
    fields."""
    return {type(each.op).__name__: list(dataclasses.astuple(each.config)) for each in traced(rows)}


def picked(launch: tuning.Observed) -> Hashable:
    """A config of `launch`'s space that is not the one it takes, the first in one order on every run."""
    return next(config for config in sorted(launch.keyed.autotuning_configs, key=repr)
                if config != launch.config)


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
from dew.nn.kernels import tuning, tuning_run
# The picks argv[1] holds stored first, where given, and the path they are stored at.
path = stored_here(sys.argv[1]) if len(sys.argv) > 1 else None
with tuning.reading():
    found = taken(64)
    # Whether every launch of the step has a stored pick, every process taking process 0's (`_settle`).
    with tuning.seen() as traced:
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
    """A Mamba-2 scan step's launches are recorded as it traces (`tuning.seen`), each keyed at its operands'
    shapes. Each takes its heuristic; refused there, the next config its relief steps to, and refused at each,
    its last, kept; a pinned config of its type (another type raises, naming why); and in a fresh process
    reading picks (`tuning.reading`) its device's stored pick, beside another checkout's kernel, every launch
    then settled. Nothing measures on a CPU or beside other work; under deterministic ops a process reads
    none and launches its heuristics."""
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
    spaced = next(launch for launch in found if len(launch.keyed.autotuning_configs) > 1)
    kind, pin = type(spaced.op), picked(spaced)
    with tuning.pinned({kind: pin}):
        pinned = taken(64)
    assert pinned == {**heuristics, kind.__name__: list(dataclasses.astuple(pin))}, pinned
    with tuning.pinned({kind: _Other(1)}), pytest.raises(tuning.Unpinnable) as refused:
        taken(64)
    assert (refused.value.kernel, refused.value.config) == (kind.__name__, _Other(1))
    # The picks a GPU measured, stored for this device, as a fresh process finds them: each spaced launch's
    # other config, each other launch its heuristic.
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    chosen = {type(launch.op): picked(launch) if len(launch.keyed.autotuning_configs) > 1 else launch.config
              for launch in found}
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, tuple(
        (launch.keyed, tuning.Timings({chosen[type(launch.op)]: timing})) for launch in found))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    stored, tuned, path = fresh(READ, with_foreign(picks), cache_dir=tmp_path / "cache", flags=flags)
    assert path.startswith(str(tmp_path / "cache" / "autotune" / "jaxlib-")) and path.endswith(".json")
    assert stored == {kind.__name__: list(dataclasses.astuple(config)) for kind, config in chosen.items()}
    assert stored != heuristics and tuned is True
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    repeatable, _, _ = fresh(READ, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == heuristics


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
        with generation.assumed("sm80"), tuning.seen() as calls:
            jax.make_jaxpr(jax.grad(function, argnums=(0, 1, 2, 3, 4, 5, 6)))(*_shapes(64))
        return calls

    def signatures(calls):
        return [(type(call.op), call.keyed.autotuning_cache_key) for call in calls]

    with refusals.scope(), generation.assumed("sm80"):
        one = observed(loss)
        # A launch a refusal steps to another config (`Relieved.relief`), and each launch of its kind.
        kind = next(type(call.op) for call in one if isinstance(call.op, tuning.Relieved)
                    and len(call.op.relief(call.arguments, call.config)) > 1)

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


@pytest.mark.parametrize("capacity", [1, 2])
def test_only_competing_compiles_need_the_host_slot_count(capacity):
    """A compile takes a slot of the process's (`CompileSlots`), whose count is read once a second wants
    one: work a server runs behind its steps (`engine.compiled_behind`) where one is free beside the slot
    held, and where none is after every compile a step waits on, in whatever order they came. One a step
    waits on waits for no work behind it, nor does work behind it that a step comes to wait on, whole or for
    one program it compiles (`compiling.reserved`)."""
    from concurrent.futures import ThreadPoolExecutor

    from dew.inference.engine import compiled_behind
    from dew.nn.kernels.templates import compiling

    asked = threading.Event()
    def slots():
        asked.set()
        return capacity

    gate = compiling.CompileSlots(slots)
    with gate.held():
        assert not asked.is_set()
    with compiling.behind(compiling.Behind()), gate.held():
        assert not asked.is_set()
    order = []

    def compiles(name: str) -> None:
        with gate.held():
            order.append(name)

    def begun(work):
        return compiled_behind(contextlib.nullcontext, work, name="compiles-behind")

    with ThreadPoolExecutor(4) as pool:
        with gate.held():
            # Their threads joined, no outcome waited on, so each stays behind.
            threads = []
            for turn in range(1, 5):
                threads.append(begun(functools.partial(compiles, "behind"))[0])
                assert asked.wait(10)
                if capacity == 2:
                    threads[-1].join(10)
                    continue
                pool.submit(compiles, "a step's")
                while gate._waiting < turn:
                    time.sleep(1e-3)
        for thread in threads:
            thread.join(10)
    assert order == (["behind"] * 4 if capacity == 2 else ["a step's"] * 4 + ["behind"] * 4)
    running, stepped = threading.Semaphore(0), threading.Event()

    def held() -> bool:
        with gate.held():
            running.release()
            return stepped.wait(10)

    each_behind = [begun(held)[1] for _ in range(capacity)]
    assert all(running.acquire(timeout=10) for _ in each_behind)
    with gate.held():
        order.clear()
    begun(functools.partial(compiles, "waited on"))[1].result(timeout=10)
    left: list[compiling.Behind[None]] = []

    def part() -> None:
        left.append(compiling.reserved())
        compiles("a part waited on")
        left[0].set_result(None)

    whole = weakref.ref(begun(part)[1])
    while not left:
        time.sleep(1e-3)
    left[0].result(timeout=10)
    assert order == ["waited on", "a part waited on"]
    # A program holds its compile for the process, and not with it what the work that began it left.
    until = time.monotonic() + 10
    while whole() is not None and time.monotonic() < until:
        gc.collect()
        time.sleep(1e-3)
    assert whole() is None
    stepped.set()
    assert all(each.result(timeout=10) for each in each_behind)


def test_a_launch_record_holds_no_tracer_of_the_trace_it_records():
    """A launch recorded as it traces within an inner trace of the record's block (`tuning.seen`, as a marked
    span's jit traces within its caller's record) holds its operands' shapes:
    the record held the inner trace's tracers past that trace's end, which `jax.checking_leaks` reports, so
    no kernel-cache leak witness ran within a session's record."""
    with generation.assumed("sm90"), tuning.seen() as launches, jax.checking_leaks():
        jax.eval_shape(jax.jit(scan), *_shapes(64))
    assert launches, "no launch recorded: the premise fails"


def test_a_nested_keyword_call_keeps_its_span_across_unrelated_refusals():
    """The enclosing span holds the wrapped function and its statics, never a caller's arrays."""
    from dew.nn.derivative_kinds import Protected
    from dew.nn.derivatives import bound_span
    from dew.nn.kernels.options import owned_program

    plus = bound_span(Protected(), jax.lax.add)
    outer = bound_span(Protected(), plus)

    def traced():
        closed = jax.make_jaxpr(lambda x: outer(x, y=x))(jnp.ones(3))
        span, = closed.jaxpr.eqns
        return span.params["call_jaxpr"]

    def adjusted(x):
        return x + len(refusals.refused_launches())

    registry, x = owned_program(bound_span(Protected(), adjusted)), jnp.ones(3)
    with refusals.scope():
        first, before = traced(), registry(x)
        assert traced() is first
        refusals.refuse([("unrelated", 1, {"another"})])
        assert traced() is first
        assert jnp.array_equal(registry(x), before + 1)


def test_a_process_allowed_three_cpus_compiles_one_at_a_time_reading_no_quota(tmp_path):
    """A process allowed three CPUs or fewer (`_cgroups.allowed_cpus`) compiles one program at a time
    (`compiling.compile_threads`) and reads no quota, which can only lower it; one allowed eight under a
    quota of four compiles two at a time."""
    from dew.nn.kernels.templates import compiling

    unread, limited = tmp_path / "unread", tmp_path / "limited"
    for group, quota in ((unread, "unreadable"), (limited, "400000 100000")):
        group.mkdir()
        (group / "cpu.max").write_text(quota)
    assert [compiling.compile_threads(unread, unread, allowed=allowed) for allowed in (1, 2, 3)] == [1, 1, 1]
    assert compiling.compile_threads(limited, limited, allowed=8) == 2


def test_a_launch_is_chosen_for_the_gpu_its_mesh_names():
    """`tuning_run._mesh_kind` reads the context's placement through public jax, as tokamax keys its cache:
    under a mesh of abstract A100s (`generation.gpu_mesh`) a launch is the A100's, whatever this host is."""
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm80")):
        assert tuning_run._mesh_kind(tuning.Placement.current()) == generation.gpu_target("sm80").device_kind
    assert tuning_run._mesh_kind(tuning.Placement.current()) == jax.devices()[0].device_kind


def _rtx_4080_placements() -> tuple[tuning.Placement, tuning.Placement]:
    """An RTX 4080's placement as its catalog states it (58 multiprocessors) and as a target assumed with 76
    (`Trainer.lower_for`'s own facts), both under its model's abstract mesh: one model, two GPUs' facts."""
    catalog = generation.gpu_target("NVIDIA GeForce RTX 4080")
    own = catalog.replace(multiprocessors=76)
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    placed = []
    for target in (catalog, own):
        with generation.assumed(target), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
            placed.append(tuning.Placement.current())
    return placed[0], placed[1]


@pytest.mark.parametrize("viewed", [False, True], ids=["list", "read-only view of a dict"])
def test_a_launch_whose_hooks_mutable_default_changes_computes_it_as_it_is_then(viewed):
    """A hook reading a mutable default (a list, a read-only dict view) changed after the launch's first call
    computes with it as it is then: `holdable` refuses to hold what may change, where a held trace computed
    the first call's value."""
    scales = {0: 2.0} if viewed else [2.0]
    default = MappingProxyType(scales) if viewed else scales

    def hook(x, *, by=default):
        return x * by[0]

    @tuning.lowered_once(("hook",))
    def launch(x, *, hook):
        return hook(x)

    x = jnp.arange(4.0)
    assert jnp.array_equal(launch(x, hook=hook), 2 * x)
    scales[0] = 3.0
    assert jnp.array_equal(launch(x, hook=hook), 3 * x)


def test_a_launchs_held_trace_is_taken_alike_in_a_scanned_runs_layer_and_outside_it():
    """A launch's held trace (`tuning.lowered_once`) is one whether its call is traced in a decoder's scanned
    run (`sharding.scanned_run`), across serving cache reach/staged/held contexts (`kv_cache.reaching`,
    `kv_cache.staged`, `kv_cache.holding`), or outside any of them (`_cache.OUTSIDE_LAUNCH`), and
    within a checkpoint's read of padded tables (`HeldRows.reading`)."""
    from dew.distributed.held_rows import HeldRows
    from dew.nn import kv_cache

    traced = []

    @tuning.lowered_once(("scale",))
    def launch(x, *, scale):
        traced.append(scale)
        return x * scale

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    contexts = (
        contextlib.nullcontext(),
        sharding.scanned_run(("layers",), 0, 1),
        kv_cache.reaching(64),
        kv_cache.reaching(128),
        kv_cache.staged(stages=True),
        kv_cache.holding(jnp.zeros((2,), jnp.bool_)),
        HeldRows(((("embedding",), 0, 6, 8),)).reading(),
    )
    for ctx in contexts:
        with ctx:
            jitted = jax.jit(lambda x: launch(x, scale=2.0))
            assert jnp.array_equal(jitted.trace(x).lower().compile()(jnp.arange(4.0)), 2 * jnp.arange(4.0))
    assert traced == [2.0]


def _certified(spilled: int) -> dict:
    """A certification verdict of one Mosaic GPU kernel spilling `spilled` bytes: accepting its config
    where none, refusing it otherwise (`Binary.refused`)."""
    return {"kernel": ("module", assembled.Binary("kernel", "launch", 168, 0, "mosaic_gpu", spilled=spilled))}


@pytest.mark.parametrize("first", ["accepted", "refused"])
def test_a_verdicts_refusal_wins_over_its_acceptance_whichever_arrives_first(tmp_path, first):
    """A launch's certification stored accepted and refused by two writers in either order
    (`verdict_store.store_verdict`): each record written once, and every read takes the refusal (row 15328:
    one file rewritten under a lock, which the fleet's shared mount failed to read, ESTALE, 165d03f2b)."""
    accepted, refused = _certified(0), _certified(64)
    order = [accepted, refused] if first == "accepted" else [refused, accepted]
    with verdict_store.verdicts_kept_in(str(tmp_path)):
        returned = [verdict_store.store_verdict("sm90", "launch key", verdict) for verdict in order]
        stored = verdict_store.stored_verdict("sm90", "launch key")
    assert all(verdict == refused for verdict in returned[1:]) and stored == refused, (returned, stored)
    records = sorted(path.relative_to(tmp_path).parts[1] for path in tmp_path.rglob("*.json"))
    assert records == ["accepted", "refused"], records


def test_a_verdict_read_accepted_is_read_refused_once_another_writer_refuses_it(tmp_path):
    """A process that read a launch's acceptance reads its refusal once another process stores one: an
    acceptance is read again past a refusal; a refusal is final (row 15328)."""
    with verdict_store.verdicts_kept_in(str(tmp_path)):
        verdict_store.store_verdict("sm90", "launch key", _certified(0))
        assert verdict_store.stored_verdict("sm90", "launch key") == _certified(0)
        directory = verdict_store._records_dir("sm90")
        # Another process's refusal, written as its store writes one.
        verdict_store._write_record(directory, verdict_store.REFUSED, "launch key", "certified", "verdict",
                             tuning.encoded(_certified(64)))
        assert verdict_store.stored_verdict("sm90", "launch key") == _certified(64)


def test_a_stale_verdict_cannot_accept_a_spilling_launch(tmp_path):
    """A stale payload in an immutable record must not replace a live assembler's rejection."""
    with verdict_store.verdicts_kept_in(str(tmp_path)):
        directory = verdict_store._records_dir("sm90")
        verdict_store._write_record(directory, verdict_store.REFUSED, "key", "certified", "verdict",
                                    tuning.encoded({}))
        assert verdict_store.stored_verdict("sm90", "key") is None
        assert verdict_store.store_verdict("sm90", "key", _certified(64)) == _certified(64)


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


@dataclasses.dataclass(frozen=True)
class _Blocks:
    """`_Facted`'s config: the rows a program takes and its warps."""

    rows: int
    warps: int


@dataclasses.dataclass(frozen=True)
class _Facted(tuning.KernelOp):
    """A launch whose space and pins are read at the GPU in effect: on 76 multiprocessors its space lacks a
    config (`UNSPACED`), refuses another as a pin (`REFUSED`) and derives another, each GPU it was read at
    recorded (`asked`). A sweep's choices of it are the tuner's alone: it launches no kernel."""

    config_cls: ClassVar[type] = _Blocks
    REFUSED: ClassVar = None
    UNSPACED: ClassVar = None
    asked: ClassVar[list] = []

    def _fwd(self, x, *, config, return_residuals=False):
        del config, return_residuals
        return x, None

    def _get_heuristics_config(self, ba):
        return _Blocks(4 if generation.gpu_target().multiprocessors == 76 else 8, 4)

    def _get_autotuning_configs(self, ba):
        target = generation.gpu_target()
        _Facted.asked.append(target.multiprocessors)
        lacking = {_Facted.UNSPACED} if target.multiprocessors == 76 else set()
        return {_Blocks(rows, warps) for rows in (1, 2, 4, 8, 16) for warps in (1, 2, 4, 8)} - lacking

    def pinnable(self, ba, config):
        target = generation.gpu_target()
        _Facted.asked.append(target.multiprocessors)
        refused = config == _Facted.REFUSED and target.multiprocessors == 76
        return not refused and super().pinnable(ba, config)


def _facted_calls(*placements: tuning.Placement) -> list[tuning.Observed]:
    """One call of `_Facted` at each of `placements`: its keyed arguments its key's, its own the call's."""
    op = _Facted()
    arguments = op.bind(jax.ShapeDtypeStruct((16, 64), jnp.float32))
    keyed = op.keyed(arguments)
    # Two of the configs an RTX 4080's catalog placement spaces, neither placement's heuristic (which every
    # space holds, tokamax's `autotuning_configs`), restricted at 76 multiprocessors.
    _Facted.REFUSED = _Facted.UNSPACED = None
    spaces, heuristics = [], set()
    for placed in _rtx_4080_placements():
        with tuning_run._placed_in(placed):
            probe = tokamax.BoundArguments(op, keyed.arguments)
            spaces.append(probe.autotuning_configs)
            heuristics.add(probe.heuristics_config)
    _Facted.REFUSED, _Facted.UNSPACED = sorted(spaces[0] - heuristics, key=repr)[:2]
    return [tuning.Observed(op, keyed, None, arguments, None, placed) for placed in placements]


def test_a_sweep_whose_ranked_picks_are_refused_measures_the_next_ranked_configs():
    """A sweep (`_swept`) wanting two configs of a launch whose first-ranked its call refuses at its placement
    (`_Facted`'s pin at 76 multiprocessors, certification's `_timeable_at`) and whose next its measurement
    refuses: it compiles and measures the next ones in rank order until it holds two, so a refused shortlist
    and derived config never leave it measuring nothing while a viable config remains (row 17604)."""
    catalog, own = _rtx_4080_placements()
    _, call = _facted_calls(catalog, own)
    viable = tuning_run._space(call.op, call.keyed, [call])
    assert _Facted.REFUSED not in viable and len(viable) >= 3
    compiled, measured = [], []

    def measure(candidates):
        compiled.append(list(candidates))
        kept = [config for config in candidates if config != viable[0]]
        measured.extend(kept)
        return len(kept)

    tuning_run._swept(call.op, call.keyed, [call], lambda config: config, [_Facted.REFUSED, *viable], 2,
                      measure)
    assert compiled == [[viable[0]], viable[1:3]] and measured == viable[1:3], compiled


def test_a_held_profiler_stops_a_sweep_keeping_what_it_read():
    """A sweep (`_swept`) measuring through `_measured`'s batch measurement (`_measuring`) whose first batch
    reads one of its two configs (the other refused as it runs) and whose second session finds a profile
    capture holding CUPTI (`CuptiHeld`): the sweep stops there, its error the held batch's config's, the
    config read before it kept, and no config past it compiled (row 17604)."""
    catalog, own = _rtx_4080_placements()
    _, call = _facted_calls(catalog, own)
    viable = tuning_run._space(call.op, call.keyed, [call])
    assert len(viable) >= 4
    read, timings, compiled, sessions = {}, {}, [], iter([False, True])

    @contextlib.contextmanager
    def timing():
        if next(sessions):
            raise CuptiHeld("a profile capture holds CUPTI")
        yield "a session"

    def timed_on(timer, candidates):
        read[viable[0]] = timer

    def compiling(config):
        compiled.append(config)
        return config

    measure = tuning_run._measuring(read, timings, timed_on, timing)
    with pytest.raises(CuptiHeld):
        tuning_run._swept(call.op, call.keyed, [call], compiling, viable, 2, measure)
    assert sorted(compiled, key=viable.index) == viable[:3], compiled
    assert read == {viable[0]: "a session"} and isinstance(timings[viable[2]], CuptiHeld), timings


def test_a_sweep_ignoring_tokamaxs_cache_calibrates_on_its_own_measurements_alone():
    """A sweep in a process ignoring tokamax's cache (`--tokamax_ignore_autotuning_cache`, whose stored picks
    `_timings_of` reads none of) calibrates its prices on none of the measurements its GPU model's other
    sweeps hold, its own alone, which join it as they are measured (row 17604)."""
    from tokamax._src import config as tokamax_config

    kind, row = "an ignoring GPU", ("an ignoring GPU", "rows", 1.0, 1.0)
    try:
        tuning_run._calibration(kind).measured([row] * tuning_run.CALIBRATED)
        with tokamax_config.ignore_autotuning_cache(value=True):
            ignoring = tuning_run._calibration(kind)
            assert ignoring.counted("rows") == 0
            ignoring.measured([row])
            assert tuning_run._calibration(kind).counted("rows") == 1
        assert tuning_run._calibration(kind).counted("rows") == tuning_run.CALIBRATED
    finally:
        for ignored in (False, True):
            tuning_run._CALIBRATIONS.pop((kind, ignored), None)


def _mosaic_recurrence_replay():
    """H100 `recurrence.MOSAIC` `(op, specs, fill, tiles, bound)` fixture shared by sweep pricing tests."""
    from test_recurrence_mosaic import resource_operands

    from dew.nn import programs
    from dew.nn.kernels.templates.recurrence import template as recurrence

    def described(leaf) -> bool:
        return isinstance(leaf, jax.ShapeDtypeStruct)

    bound = recurrence.MOSAIC.bind(*resource_operands("qwen3.5-27b-gdn", jnp.bfloat16, 1, 256), None,
                                   bound=1.0)
    specs, fill = programs.holes((bound.args, bound.kwargs), described, is_leaf=described)
    return recurrence.MOSAIC, specs, fill, recurrence.MOSAIC.derived(bound, generation.gpu_target()), bound


@lowers("sm90")
def test_a_sweep_prices_a_pulled_launch_by_the_program_it_times():
    """A pulled launch's price in a sweep (`_timed`, `_priced`) is that of the program the sweep times, its
    forward and pullback together (`report.reversed_run`): a gated delta net's recurrence at its derived tiles
    on a compile-only H100 prices dearer pulled than its forward alone, by its backward walks' (row 17604)."""
    with generation.assumed("sm90"):
        mosaic_op, specs, fill, tiles, _ = _mosaic_recurrence_replay()
        alone, pulled = (tuning_run._priced(tuning_run._timed(op, fill, tiles, None), specs)
                         for op in (mosaic_op, dataclasses.replace(mosaic_op, pulled=True)))
    assert alone is not None and pulled is not None and pulled.seconds > alone.seconds, (alone, pulled)


def test_clock_reader_resolves_pci_bus_via_devices_gpu_place():
    """`tuning_run._clock_reader` obtains the GPU's PCI bus via `_devices.gpu_place` rather than duplicating
    CUDA driver lookup (row 17866), forwarding the bus id to NVML and returning None cleanly on absence or
    driver error."""
    import types

    seen_bus: list[bytes] = []

    class _FakeNvml:
        def nvmlDeviceGetHandleByPciBusId_v2(self, bus, out_ptr):
            seen_bus.append(bus)
            return 0

        def nvmlDeviceGetClockInfo(self, handle, kind, out_ptr):
            out_ptr._obj.value = 1830
            return 0

    def failing_place(ordinal: int) -> str | None:
        raise RuntimeError(f"driver error for {ordinal}")

    device = types.SimpleNamespace(platform="gpu", local_hardware_id=2)
    reader = tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=lambda o: f"0000:1{o}:00.0")
    assert reader is not None and reader() == 1830 and seen_bus == [b"0000:12:00.0"], seen_bus
    assert tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=lambda _: None) is None
    assert tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=failing_place) is None


def _trace_native_launch():
    """A Mosaic launch (`_mosaic_recurrence_replay`'s gated delta net recurrence at its derived tiles) bound
    on the assumed GPU: its timed program, its specs and its bound arguments."""
    op, specs, fill, tiles, bound = _mosaic_recurrence_replay()
    timed = tuning_run._timed(op, fill, tiles, None)
    assert timed is not None
    return timed, specs, bound


B300 = "NVIDIA B300 SXM6 AC"


def _featured(*at: int) -> tuple[float, ...]:
    """A launch's residual features, one at each of `at`: 0 its DRAM's share, 3 its tensor cores', 21 that
    rime priced it."""
    return tuple(1.0 if i in at else 0.0 for i in range(23))


@pytest.fixture
def shipped():
    """The calibration Rime ships."""
    from dew._rime import facts

    return facts.default_calibrator()


@pytest.fixture
def nvgpu_home(tmp_path):
    """An nvgpu-lean checkout whose environment script starts nothing."""
    home = tmp_path / "nvgpu-lean"
    home.mkdir()
    (home / "env.sh").write_text("#!/bin/bash\nreturn 0\n")
    return home


def _build_pjrt_stub(directory, name: str, tag: int) -> str:
    """Compile a minimal ELF PJRT C API shared library with a distinct GNU build-id for `tag`."""
    import shutil
    import subprocess

    compiler = shutil.which("cc")
    assert compiler is not None, "stand-in PJRT plugins require the host C compiler, cc"
    source = directory / f"{name}.c"
    target = directory / f"{name}.so"
    source.write_text(
        "#include <stddef.h>\n#include <stdint.h>\n"
        "struct PjrtApiStub { size_t struct_size; void *ext; size_t ver_size; void *ver_ext; "
        "int32_t major; int32_t minor; uint64_t pad[256]; };\n"
        "static const struct PjrtApiStub kApi = {\n"
        f"    sizeof(struct PjrtApiStub), NULL, 24, NULL, 0, 50, {{ {tag}ULL }},\n"
        "};\n"
        "const void *GetPjrtApi(void) { return &kApi; }\n"
    )
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-Wl,--build-id=sha1", "-o", str(target), str(source)],
        check=True,
    )
    return str(target)


_TPU_LOADED_PROBE = """
import json, os, sys, types
from pathlib import Path
import jax
from jax._src import xla_bridge
from jaxlib import xla_client
from dew import _builds, _cache
from dew.nn.kernels import generation, pick_store, tuning, tuning_run
from test_tuning import _trace_native_launch

mode, tpu_so, other_so, alt_so, picks_path, build_arg = sys.argv[1:7]
os.environ.pop("TPU_LIBRARY_PATH", None)
if other_so:
    xla_bridge.register_plugin("other_pjrt", library_path=other_so, build="other-9")
    pre_id = _builds.tpu_compiler_identity()
    assert pre_id is None or "other-9" not in pre_id
if build_arg:
    xla_bridge.register_plugin("tpu", library_path=tpu_so, build=build_arg)
else:
    xla_client.load_pjrt_plugin_dynamically("tpu", tpu_so)
# Compile-only CPU hosts load the TPU plugin without attaching a live client in _backends; the stamp
# must match an attached TPU host reporting platform_version for the same loaded binary.
compile_only_ident = _builds.tpu_compiler_identity()
xla_bridge._backends["tpu"] = types.SimpleNamespace(platform_version="PJRT C API\\nlibtpu version 0.1.same")
assert _builds.tpu_compiler_identity() == compile_only_ident
jax.default_backend = lambda: "tpu"
_cache.keeps_picks = lambda: True
_cache.kernel_picks_path = lambda _kind: picks_path

with generation.assumed("sm90"):
    timed_small, small_specs, ba = _trace_native_launch()
    # The launch's native part alone (its quote), as a pure-native calibration row holds it.
    priced = tuning_run._priced(timed_small, small_specs)
    p_native = priced._replace(seconds=priced.native_seconds, xla_seconds=0.0)
    cfg = list(ba.autotuning_configs)[0]
ident = _builds.tpu_compiler_identity()
code = tuning_run._calibration_code(ba.op)
assert ident is not None and ident.startswith("tpu-loaded:"), f"unexpected ident: {ident!r}"
assert code is not None, f"unexpected code: {code!r}"
if mode == "write":
    fake_run = [[types.SimpleNamespace(name="k", milliseconds=p_native.seconds * 1.2e3)]]
    with generation.assumed("sm90"):
        bm = tuning_run._benchmarks({cfg: (fake_run, 1.0, 2.0)}, {}, {cfg: p_native}, calibration_code=code)
        Path(picks_path).write_text(pick_store.dumps_picks("TPU v5e", [(ba, tuning.Timings(bm))]))
    assert len(tuning_run._stored_rows("TPU v5e")) == 1
    # Retargeting TPU_LIBRARY_PATH and replacing the path atomically on disk never alters live identity.
    os.environ["TPU_LIBRARY_PATH"] = alt_so
    os.replace(alt_so, tpu_so)
    assert _builds.tpu_compiler_identity() == ident
    assert tuning_run._calibration_code(ba.op) == code
    assert len(tuning_run._stored_rows("TPU v5e")) == 1
print(json.dumps({
    "ident": ident,
    "code": code,
    "rows": len(tuning_run._stored_rows("TPU v5e")),
    "picks": len(pick_store._stored_picks("TPU v5e")),
}))
"""


def test_a_loaded_tpu_librarys_timings_calibrate_that_binary_alone(tmp_path):
    """Two libtpu binaries that report one platform version: the timings of the one a process loaded calibrate
    no process that loaded the other, or one registered under a build of its own, and replacing the loaded
    file or `TPU_LIBRARY_PATH` moves no live identity."""
    import shutil
    import subprocess
    import sys

    so_dir = tmp_path / "pjrt_stubs"
    so_dir.mkdir()
    tpu_a = _build_pjrt_stub(so_dir, "tpu_a", 1)
    tpu_a_copy = str(so_dir / "tpu_a_copy.so")
    shutil.copy2(tpu_a, tpu_a_copy)
    tpu_b = _build_pjrt_stub(so_dir, "tpu_b", 2)
    tpu_b_copy = str(so_dir / "tpu_b_copy.so")
    shutil.copy2(tpu_b, tpu_b_copy)
    other_so = _build_pjrt_stub(so_dir, "other", 3)
    loaded_picks = str(tmp_path / "loaded_tpu_picks.json")
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(os.path.dirname(tests_dir), "src")
    py_path = os.pathsep.join(filter(None, (src_dir, tests_dir, os.environ.get("PYTHONPATH"))))
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": py_path}

    def _run_probe(mode: str, plugin: str, other: str, alt: str, build: str) -> dict[str, object]:
        proc = subprocess.run(
            [sys.executable, "-c", _TPU_LOADED_PROBE, mode, plugin, other, alt, loaded_picks, build],
            capture_output=True, text=True, check=False, env=env, timeout=120,
        )
        assert proc.returncode == 0, f"probe {mode} failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
        return json.loads(proc.stdout.strip().splitlines()[-1])

    res_a = _run_probe("write", tpu_a, other_so, tpu_b_copy, "")
    res_b = _run_probe("read", tpu_b, "", "", "")
    res_reg = _run_probe("read", tpu_a_copy, "", "", "custom-build-2")
    assert res_a["rows"] == 1 and res_a["picks"] == 1 and "elf=" in str(res_a["ident"])
    assert res_b["code"] != res_a["code"] and res_b["ident"] != res_a["ident"]
    assert res_b["rows"] == 0 and res_b["picks"] == 1
    assert "build=custom-build-2" in str(res_reg["ident"])
    assert res_reg["code"] != res_a["code"] and res_reg["rows"] == 0 and res_reg["picks"] == 1


def test_a_build_id_is_read_past_a_note_aligned_to_eight_bytes():
    """The ELF gABI's 8-byte note alignment: a 5-byte name pads to 24 and its 3-byte descriptor to 32, where
    the GNU note's name already ends on a boundary."""
    import struct

    from dew import _builds

    other = struct.pack("<III", 5, 3, 1) + b"TEST\x00" + b"\x00" * 7 + b"abc" + b"\x00" * 5
    gnu = struct.pack("<III", 4, 4, 3) + b"GNU\x00" + b"\xde\xad\xbe\xef" + b"\x00" * 4
    assert _builds.gnu_build_id_from_notes(other + gnu, align=8) == "deadbeef"


def test_a_node_is_probed_once_and_an_idle_clock_never_scales_it(shipped, tmp_path, monkeypatch):
    """A B300 at half its clock is probed once and read from its host's cache after; a later clock rescales
    what the clock drives and leaves its DRAM, and an idle one (300 MHz) is set aside, with a profiler and
    where another holds it. Two GPUs of a host calibrate apart, and no probe moves a price that names none."""
    import types

    from dew import _cache
    from dew._rime import facts
    from dew.nn.kernels import silicon_cal

    probe_calls: list[bool] = []

    class _FakeProbeTimer:
        def kernels(self, fn, *args, evicted=False):
            del fn, args
            probe_calls.append(evicted)
            count = len(probe_calls)
            ms = 0.035 if count <= 3 else (0.008 if count <= 6 else 0.140)
            return (types.SimpleNamespace(name="probe", milliseconds=ms),)

    @contextlib.contextmanager
    def _fake_device_time():
        yield _FakeProbeTimer()

    fake_gpu = types.SimpleNamespace(device_kind=B300, platform="gpu", local_hardware_id=0)
    cache_file = tmp_path / "silicon" / "b300_node.json"
    launch = facts.launch_feature_input(facts.Work(flops=1e9), 1, 1, 4.0)
    before_cal_s = facts.calibrated_seconds(B300, "gemm", [launch], 1.0e-4)
    with monkeypatch.context() as mp:
        mp.setattr(_cache, "silicon_profile_path", lambda *_a, **_kw: cache_file)
        orig_ones = jnp.ones
        mp.setattr(jnp, "ones", lambda shape, dtype=jnp.float32: orig_ones((1,), dtype))
        probed = silicon_cal.probe_node_silicon(
            fake_gpu, read_clock=lambda: 1016, bus_id="0000:01:00.0", timing=_fake_device_time,
        )
        assert probed is not None and cache_file.is_file()
        assert probed.clock_scale == 0.5 and probed.dram_scale < 0.7 and probed.tensor_scale < 0.7
        assert len(probe_calls) == 9
        cached = silicon_cal.probe_node_silicon(
            fake_gpu, read_clock=lambda: 2032, bus_id="0000:01:00.0", timing=_fake_device_time,
        )
        assert cached == probed and len(probe_calls) == 9
        assert facts.calibrated_seconds(B300, "gemm", [launch], 1.0e-4) == before_cal_s
        assert facts.calibrated_seconds(B300, "gemm", [launch], 1.0e-4, profile=probed) > before_cal_s
        cal_a = tuning_run._calibration(B300, bus_id="0000:01:00.0")
        cal_b = tuning_run._calibration(B300, bus_id="0000:02:00.0")
        assert cal_a is not cal_b
        cal_drift = tuning_run._Calibration([], baseline=shipped, profile=probed)
        kept = cal_drift.observe_clock(B300, 300.0)
        assert kept == probed
        drifted = cal_drift.observe_clock(B300, 1524.0)
        assert drifted is not None and drifted.clock_scale == 0.75
        assert drifted.dram_scale == probed.dram_scale
        assert round(drifted.tensor_scale / probed.tensor_scale, 6) == 1.5
        assert round(drifted.l2_scale / probed.l2_scale, 6) == 1.5

        @contextlib.contextmanager
        def _held_cupti():
            raise CuptiHeld("busy")
            yield

        fb_ok = silicon_cal.probe_node_silicon(
            fake_gpu, force=True, read_clock=lambda: 1016, bus_id="0000:01:00.0",
            timing=_held_cupti, use_cache=False,
        )
        fb_idle = silicon_cal.probe_node_silicon(
            fake_gpu, force=True, read_clock=lambda: 300, bus_id="0000:01:00.0",
            timing=_held_cupti, use_cache=False,
        )
        assert fb_ok is not None and fb_ok.clock_scale == 0.5
        assert fb_idle is not None and fb_idle.clock_scale == 1.0


def test_a_timing_at_half_clock_is_kept_on_the_catalogs_basis():
    """A 100 us launch timed at 200 us on a B300 at half its clock is kept as 100 us: rows of it predict 200
    us there, never 400, and 100 us at full clock. Its own clock is what it is kept by, not the profile the
    sweep began with; reclocking a probed profile keeps its DRAM; and at half clock, in a cell its rows
    calibrate, a DRAM-bound config 20% dearer in the catalog is measured before a tensor-bound one."""
    import math
    import types

    from dew._rime import facts

    comp_f, dram_f = _featured(3, 21), _featured(0, 21)
    half_b300 = facts.silicon_profile(B300, sm_clock_mhz=1016.0)
    full_b300 = facts.silicon_profile(B300)
    assert half_b300 is not None and full_b300 is not None
    priced_entry = tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 1)
    # Pre-sweep cached profile is 2032 MHz, while NVML measures 1016 MHz on this config: persisted
    # metadata and reload normalization must reflect the per-config 1016 MHz clock, not stale 2032 MHz.
    measured_bench = tuning_run._benchmarks(
        {"cfg": ([(types.SimpleNamespace(name="k", milliseconds=0.200),)], 0.0, 0.0)},
        {},
        {"cfg": priced_entry},
        {"cfg": 1016.0},
        calibration_code="seal",
        profile=full_b300,
        kind=B300,
    )["cfg"]
    row = tuning_run._native_calibration_row(B300, "gemm", measured_bench, group_id="g0")
    assert row is not None and round(row[3] / 1.0e-4, 1) == 1.0, row
    # Pure CUPTI duration (DeviceTime.behind excludes gaps): 1 us at half clock -> 0.5 us work + 0.768 us gap.
    norm_1us = facts.normalize_measured_to_catalog(1.0e-6, half_b300, features=comp_f, launch_count=1)
    assert round(norm_1us * 1e6, 3) == round(0.5 + half_b300.spec_launch_gap_seconds * 1e6, 3), norm_1us
    # Stale persisted 2032 MHz profile is refined by valid 1016 MHz clock, while idle 300 MHz is rejected.
    stale_prof = tuning_run._profile_from_metadata(
        B300, {"silicon_profile": full_b300.to_dict(), "sm_clock_after_mhz": 1016.0},
    )
    idle_prof = tuning_run._profile_from_metadata(
        B300, {"silicon_profile": full_b300.to_dict(), "sm_clock_after_mhz": 300.0},
    )
    assert stale_prof is not None and stale_prof.clock_scale == 0.5
    assert idle_prof is not None and idle_prof.clock_scale == 1.0
    # Reclocking when one projected SM-clocked rate falls below Rime's floor preserves independent HBM
    # DRAM, launch gap, and sibling L2 scales instead of collapsing to a clock-only profile.
    custom_2032 = facts.NodeSiliconProfile.from_dict({
        **full_b300.to_dict(),
        "dram_scale": 0.5,
        "l2_scale": 0.8,
        "tensor_scale": 0.4,
        "launch_gap_seconds": 1.5e-6,
    })
    reclocked = facts.validated_silicon_profile(B300, sm_clock_mhz=1016.0, base=custom_2032)
    assert reclocked is not None and reclocked.dram_scale == 0.5 and reclocked.l2_scale == 0.4
    assert reclocked.launch_gap_seconds == 1.5e-6 and reclocked.tensor_scale == 0.5
    dram_norm = facts.normalize_measured_to_catalog(2.0e-4, reclocked, features=dram_f, launch_count=1)
    assert round(dram_norm * 1e6, 3) == round(100.0 + reclocked.spec_launch_gap_seconds * 1e6, 3), dram_norm
    # Fit 12 normalized rows on the 0.5x device; predicting on 0.5x yields ~200 us, on 1.0x yields ~100 us.
    local_rows = [
        (B300, "gemm", row[2], row[3], comp_f, None, f"g_{i}") for i in range(12)
    ]
    local_cal = tuning_run._Calibration(local_rows).fitted()
    pred_half = tuning_run._estimate_priced(
        local_cal, priced_entry, "b300", "gemm", use_features=False, profile=half_b300,
    )
    pred_full = tuning_run._estimate_priced(
        local_cal, priced_entry, "b300", "gemm", use_features=False, profile=full_b300,
    )
    med_half = math.exp(pred_half.log_mu)
    med_full = math.exp(pred_full.log_mu)
    assert round(med_half / med_full, 1) == 2.0 and round(med_half / 2.0e-4, 1) == 1.0, (
        med_half, med_full,
    )
    dearer = tuning_run._Priced(1.2e-4, 1.2e-4, 0.0, dram_f, 1)
    ranked, _ = tuning_run._ranked(
        ["tensor", "dram"], {"tensor": priced_entry, "dram": dearer}, "tensor",
        tuning_run._Calibration(local_rows), B300, "gemm", profile=half_b300,
    )
    assert ranked[0] == "dram", ranked




def test_every_process_takes_rank_zeros_word_on_the_oracle(monkeypatch):
    """A process whose own simulator is absent, or present, does as rank 0 can, so no run splits at the
    settling collective."""
    from dew import _coordination
    from dew.nn.kernels import silicon_cal

    with generation.assumed("sm103"), monkeypatch.context() as mp:
        mp.setattr(jax, "process_index", lambda: 1)
        mp.setattr(silicon_cal, "oracle_enabled_for", lambda _kind: False)
        mp.setattr(
            _coordination, "agreed_values",
            lambda _phase, op, said: (op(), [True, said(op())]),
        )
        assert tuning_run.oracle_enabled() is True
        mp.setattr(silicon_cal, "oracle_enabled_for", lambda _kind: True)
        mp.setattr(
            _coordination, "agreed_values",
            lambda _phase, op, said: (op(), [False, said(op())]),
        )
        assert tuning_run.oracle_enabled() is False


def test_compile_ahead_tunes_off_a_gpu_only_where_the_oracle_simulates_it(nvgpu_home, monkeypatch):
    """Compiling ahead with kernel tuning takes a compile-only B300 with the simulator on, and refuses it with
    the simulator off and an H100 of a size it does not simulate (row 19166)."""
    import optax
    from model_support import TINY_DECODER
    from token_support import token_rows

    from dew.objectives.lm import LMObjective
    from dew.registry import models
    from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
    from dew.training.ahead import _targeted

    tiny_model = models.build("causal_transformer", vocab_size=96, **TINY_DECODER, num_kv_heads=2)
    rows = token_rows(96, 2, 16)
    b300_mesh = MeshSpec().build(generation.compile_only_gpus("sm103", 1, 288 * 2**30))
    b300_trainer = Trainer(
        LMObjective(tiny_model, 16), optax.adam(1e-3), key=jax.random.key(0), mesh=b300_mesh,
        advanced=TrainerAdvanced(layout=Layout(min_shard=256), tune_kernels=True),
    )
    sm90_custom_mesh = MeshSpec().build(
        generation.compile_only_gpus("sm90", 1, 80 * 2**30, multiprocessors=114)
    )
    sm90_custom_trainer = Trainer(
        LMObjective(tiny_model, 16), optax.adam(1e-3), key=jax.random.key(0), mesh=sm90_custom_mesh,
        advanced=TrainerAdvanced(layout=Layout(min_shard=256), tune_kernels=True),
    )
    with monkeypatch.context() as mp:
        mp.setenv("NVGPU_LEAN_HOME", str(nvgpu_home))
        mp.delenv("DEW_NVGPU_ORACLE", raising=False)
        with _targeted(
            b300_trainer, rows, what="compile_ahead", platforms=(frozenset({"gpu"}),)
        ) as targeted:
            assert targeted.generation == "sm103"
        mp.setenv("DEW_NVGPU_ORACLE", "off")
        with (
            pytest.raises(ValueError),
            _targeted(b300_trainer, rows, what="compile_ahead", platforms=(frozenset({"gpu"}),)),
        ):
            pass
        mp.delenv("DEW_NVGPU_ORACLE", raising=False)
        with (
            pytest.raises(ValueError),
            _targeted(sm90_custom_trainer, rows, what="compile_ahead", platforms=(frozenset({"gpu"}),)),
        ):
            pass


def test_the_oracles_switch_is_read_and_its_processes_are_stopped(nvgpu_home, monkeypatch):
    """`DEW_NVGPU_ORACLE` turns the simulator off, an unknown value raises, and a GPU of a size it does not
    simulate keeps it off (rows 19164, 19167). Its processes are stopped on a normal exit and past a timeout,
    its files removed but where a process outlives the stop (row 19238)."""
    import shutil
    from pathlib import Path

    from dew import _cleanup
    from dew.nn.kernels import silicon_cal

    target = generation.gpu_target("sm103")
    with generation.assumed(target), monkeypatch.context() as mp:
        mp.setenv("NVGPU_LEAN_HOME", str(nvgpu_home))
        for off_val in ("0", "off", "false"):
            mp.setenv("DEW_NVGPU_ORACLE", off_val)
            assert not silicon_cal.oracle_enabled_for(target)
            assert tuning_run.tuning_mode(tune_kernels=True, physical=False, target=target) == "off"
        mp.setenv("DEW_NVGPU_ORACLE", "bogus")
        with pytest.raises(ValueError):
            silicon_cal.oracle_enabled_for(target)
        mp.delenv("DEW_NVGPU_ORACLE", raising=False)
        assert silicon_cal.oracle_enabled_for(target)
        assert tuning_run.tuning_mode(tune_kernels=True, physical=False, target=target) == "oracle"

        custom_sm90 = generation.built_target("sm90", 114)
        assert silicon_cal.oracle_target_mismatch(custom_sm90) is not None
        assert not silicon_cal.oracle_enabled_for(custom_sm90)
        assert tuning_run.tuning_mode(tune_kernels=True, physical=False, target=custom_sm90) == "off"

        specs = [jax.ShapeDtypeStruct((4,), jnp.float32)]
        timed_by_cfg = {"a": lambda x: x + 1.0, "b": lambda x: x + 2.0}
        started_dirs: list[Path] = []
        stop_calls: list[int] = []
        fake_survivors: list[list[int]] = [[], [999_999]]
        real_start, real_stop = _cleanup.start, _cleanup.stop

        def _spy_start(cmd, **kw):
            started_dirs.append(Path(cmd[-1]).parent)
            return real_start(cmd, **kw)

        def _spy_stop(procs, *a, **kw):
            stop_calls.append(len(procs))
            real_stop(procs, *a, **kw)
            return fake_survivors.pop(0) if fake_survivors else []

        mp.setattr(silicon_cal, "_export_candidate", lambda *_a, **_kw: b"stub")
        mp.setattr(_cleanup, "start", _spy_start)
        mp.setattr(_cleanup, "stop", _spy_stop)
        ok_env = nvgpu_home / "env.sh"
        ok_env.write_text(
            "#!/bin/bash\n"
            'echo \'NVGPU_ORACLE {"timings": [[0, 200000, 2032.0, 0.05], [1, 100000, 2032.0, 0.05]]}\'\n'
            "exit 0\n"
        )
        res = silicon_cal.oracle_time_finalists(
            timed_by_cfg, specs, ["a", "b"], target=target, timeout_s=5.0,
        )
        assert res is not None and res["b"][0] == 100_000 and len(stop_calls) == 1
        assert not started_dirs[-1].exists()
        ok_env.write_text("#!/bin/bash\nsleep 10 &\nsleep 10\n")
        timed_out = silicon_cal.oracle_time_finalists(
            timed_by_cfg, specs, ["a", "b"], target=target, timeout_s=0.1,
        )
        assert timed_out is None and len(stop_calls) == 2 and started_dirs[-1].exists()
        shutil.rmtree(started_dirs[-1], ignore_errors=True)


def test_a_thread_reads_the_picks_its_own_stream_settled():
    """A launch lowered over a pool takes the pick its thread's stream of agreements settled (`settled_only`)
    and none another stream did, which its peers may not have reached."""
    from dew._coordination import agreeing_apart

    with generation.assumed("sm80"), tuning.reading(), tuning.seen() as found:
        jax.make_jaxpr(step())(*_shapes(64))
        observed, pick = next((observed, held) for observed in found
                              for config in observed.keyed.autotuning_configs
                              if (held := tuning_run._usable(tuning.Timings({config: tokamax.BenchmarkData(
                                  compile_time_ms=0.0, lower_time_ms=0.0, metadata={},
                                  evaluation_times_ms=(1.0,))}), [observed])) is not None)

        def taken():
            with tuning.settled_only():
                return tuning_run._effective(observed)

        identity, key = tuning_run._launch_key(observed.keyed)
        settled = tuning.settled_picks(identity, tuning_run._mesh_kind(observed.placed), "beside")
        settled[key] = pick
        try:
            with agreeing_apart("beside"):
                beside = taken()
            assert (taken(), beside) == (None, next(iter(pick)))
        finally:
            settled.clear()
