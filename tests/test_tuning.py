"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by bucketed shape, resolved from
a pin, a stored pick or a heuristic, stored and read back in a fresh process, and measured on a GPU a
process has to itself."""

import contextlib
import dataclasses
import functools
import gc
import itertools
import json
import os
import threading
import time
import weakref
from collections.abc import Callable, Hashable
from types import MappingProxyType
from typing import ClassVar

import jax
import jax.numpy as jnp
import pytest
import tokamax
from lane_environment import DETERMINISTIC_OPS
from process_support import READ_ONLY, an_interrupt_at, fresh, interrupted_at, keeping_picks

from dew.nn.kernels import (
    assembled,
    fla_gdn,
    generation,
    pick_store,
    refusals,
    tuning,
    tuning_run,
    value_json,
    verdict_store,
)
from dew.telemetry.benchmark import CuptiHeld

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
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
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
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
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


@pytest.mark.parametrize("capacity", [1, 2])
def test_only_competing_compiles_need_the_host_slot_count(capacity):
    """A compile takes a slot of the process's (`CompileSlots`), whose count is read once a second wants
    one: work a server runs behind its steps (`engine.compiled_behind`) where one is free beside the slot
    held, and where none is after every compile a step waits on, in whatever order they came. One a step
    waits on waits for no work behind it, nor does work behind it that a step comes to wait on, whole or for
    one program it compiles (`compiling.reserved`)."""
    from concurrent.futures import ThreadPoolExecutor

    from dew.inference.engine import compiled_behind
    from dew.nn.kernels import admission

    asked = threading.Event()
    def slots():
        asked.set()
        return capacity

    gate = admission.CompileSlots(slots)
    with gate.held():
        assert not asked.is_set()
    with admission.behind(admission.Behind()), gate.held():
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
    # Every slot held behind the steps: a step's compile goes at once, and so does work behind them that one
    # comes to wait on, whole or for one program it compiles. Work none waits on goes as a slot comes free.
    running, stepped = threading.Semaphore(0), threading.Event()

    def held() -> bool:
        with gate.held():
            running.release()
            return stepped.wait(10)

    holders = [begun(held)[1] for _ in range(capacity)]
    assert all(running.acquire(timeout=10) for _ in holders)
    order.clear()
    later, _ = begun(functools.partial(compiles, "later behind"))
    with gate.held():
        order.append("a step's")
    begun(functools.partial(compiles, "waited on"))[1].result(timeout=10)
    left: list[admission.Behind[None]] = []

    def part() -> None:
        left.append(admission.reserved())
        compiles("a part waited on")
        left[0].set_result(None)

    whole = weakref.ref(begun(part)[1])
    while not left:
        time.sleep(1e-3)
    left[0].result(timeout=10)
    assert order == ["a step's", "waited on", "a part waited on"]
    # A program holds its compile for the process, and not with it what the work that began it left.
    until = time.monotonic() + 10
    while whole() is not None and time.monotonic() < until:
        gc.collect()
        time.sleep(1e-3)
    assert whole() is None
    stepped.set()
    assert all(each.result(timeout=10) for each in holders)
    later.join(10)
    assert order[-1] == "later behind"


def test_a_launch_record_holds_no_tracer_of_the_trace_it_records():
    """A launch recorded as it traces within an inner trace of the record's block (`generation.seen`, as a
    marked span's jit traces within its caller's record) holds its operands' shapes:
    the record held the inner trace's tracers past that trace's end, which `jax.checking_leaks` reports, so
    no kernel-cache leak witness ran within a session's record."""
    with generation.assumed("sm90"), generation.seen() as launches, jax.checking_leaks():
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
    from dew.nn.kernels import admission

    unread, limited = tmp_path / "unread", tmp_path / "limited"
    for group, quota in ((unread, "unreadable"), (limited, "400000 100000")):
        group.mkdir()
        (group / "cpu.max").write_text(quota)
    assert [admission.compile_threads(unread, unread, allowed=allowed) for allowed in (1, 2, 3)] == [1, 1, 1]
    assert admission.compile_threads(limited, limited, allowed=8) == 2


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


def test_only_immutable_mask_defaults_can_share_a_splash_trace():
    """Changing a list or the backing dictionary of a read-only view changes the mask."""
    def mask(default):
        def causal(q, k, *, offset=default):
            return q + offset[0] >= k
        return causal

    assert tuning.holdable(mask((1,)))
    assert not tuning.holdable(mask([1]))
    assert not tuning.holdable(mask(MappingProxyType({0: 1})))


def _certified(frame: int) -> tuple[assembled.Binary, ...]:
    """Two entries of one launch. Only the second may require a stack frame."""
    first = assembled.Binary("kernel", "launch", 168, 0, "triton")
    return first, dataclasses.replace(first, index="1", frame=frame)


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
                             value_json.encoded(_certified(64)))
        assert verdict_store.stored_verdict("sm90", "launch key") == _certified(64)


def test_a_stale_verdict_cannot_accept_a_spilling_launch(tmp_path):
    """A stale payload in an immutable record must not replace a live assembler's rejection."""
    with verdict_store.verdicts_kept_in(str(tmp_path)):
        directory = verdict_store._records_dir("sm90")
        verdict_store._write_record(directory, verdict_store.REFUSED, "key", "certified", "verdict",
                                    value_json.encoded(_certified(0)))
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


@dataclasses.dataclass(frozen=True)
class _Fixed(tuning.KernelOp):
    """A launch of one config, read from no device: a store describes it on a host whose backend is a stand-in
    (`_TPU_LOADED_PROBE`), where a port's launch, whose tiles read the GPU's block, asks the backend for its
    devices. It launches no kernel."""

    config_cls: ClassVar[type] = _Blocks

    def _fwd(self, x, *, config, return_residuals=False):
        del config, return_residuals
        return x, None

    def _get_heuristics_config(self, ba):
        return _Blocks(8, 4)


def _facted_calls(*placements: tuning.Placement) -> list[tuning.Observed]:
    """One call of `_Facted` at each of `placements`: its keyed arguments its key's, its own the call's."""
    op = _Facted()
    arguments = op.bind(jax.ShapeDtypeStruct((16, 64), jnp.float32))
    keyed = op.keyed(arguments)
    # Two of the configs an RTX 4080's catalog placement spaces, neither placement's heuristic (which every
    # space holds, tokamax's `autotuning_configs`), restricted at 76 multiprocessors.
    _Facted.REFUSED = _Facted.UNSPACED = None
    spaces, heuristics = [], set()

    def probed() -> tuple:
        probe = tokamax.BoundArguments(op, keyed.arguments)
        return probe.autotuning_configs, probe.heuristics_config

    for placed in _rtx_4080_placements():
        space, heuristic = tuning_run._placed_in(placed, probed)
        spaces.append(space)
        heuristics.add(heuristic)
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

    for platform in ("gpu", "rime_cuda"):
        seen_bus.clear()
        device = types.SimpleNamespace(platform=platform, local_hardware_id=2)
        reader = tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=lambda o: f"0000:1{o}:00.0")
        assert reader is not None and reader() == 1830 and seen_bus == [b"0000:12:00.0"], (platform, seen_bus)
        assert tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=lambda _: None) is None
        assert tuning_run._clock_reader(device, nvml=_FakeNvml(), place_of=failing_place) is None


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
from dew.nn.kernels import pick_store, tuning, tuning_run
from test_tuning import _Fixed

mode, tpu_so, other_so, alt_so, picks_path, build_arg = sys.argv[1:7]
os.environ.pop("TPU_LIBRARY_PATH", None)
if other_so:
    pre_id = _builds.tpu_compiler_identity()
    xla_bridge.register_plugin("other_pjrt", library_path=other_so, build="other-9")
    assert pre_id == _builds.tpu_compiler_identity()
if build_arg:
    xla_bridge.register_plugin("tpu", library_path=tpu_so, build=build_arg)
else:
    xla_client.load_pjrt_plugin_dynamically("tpu", tpu_so)
# Compile-only CPU hosts load the TPU plugin without attaching a live client in _backends; the stamp
# must match an attached TPU host reporting platform_version for the same loaded binary.
compile_only_ident = _builds.tpu_compiler_identity()
op = _Fixed()
keyed = op.keyed(op.bind(jax.ShapeDtypeStruct((16, 64), jax.numpy.float32)))
xla_bridge._backends["tpu"] = types.SimpleNamespace(platform_version="PJRT C API\\nlibtpu version 0.1.same")
assert _builds.tpu_compiler_identity() == compile_only_ident
jax.default_backend = lambda: "tpu"
_cache.keeps_picks = lambda: True
_cache.kernel_picks_path = lambda _kind: picks_path

ident = _builds.tpu_compiler_identity()
code = tuning_run._calibration_code(op)
assert ident is not None and code is not None
if mode == "write":
    # One native timing for the launch. Its config stays readable when a different compiler
    # makes the timing unusable for calibration.
    price = tuning_run._Priced(tuning_run._Side(1.0e-4))
    run = [[types.SimpleNamespace(name="scan", milliseconds=0.12)]]
    cfg = keyed.heuristics_config
    bm = tuning_run._benchmarks({cfg: (run, 1.0, 2.0, {"scan"})}, {cfg: price}, calibration_code=code)
    Path(picks_path).write_text(pick_store.dumps_picks("TPU v5e", [(keyed, tuning.Timings(bm))]))
    assert len(tuning_run._stored_rows("TPU v5e")) == 1
    # Retargeting TPU_LIBRARY_PATH and replacing the path atomically on disk never alters live identity.
    os.environ["TPU_LIBRARY_PATH"] = alt_so
    os.replace(alt_so, tpu_so)
    assert _builds.tpu_compiler_identity() == ident
    assert tuning_run._calibration_code(op) == code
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
    assert _run_probe("read", tpu_a_copy, "", "", "") == res_a
    res_b = _run_probe("read", tpu_b, "", "", "")
    res_reg = _run_probe("read", tpu_a_copy, "", "", "custom-build-2")
    assert res_a["rows"] == 1 and res_a["picks"] == 1
    assert res_b["code"] != res_a["code"] and res_b["ident"] != res_a["ident"]
    assert res_b["rows"] == 0 and res_b["picks"] == 1
    assert res_reg["ident"] != res_a["ident"]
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
    where another holds it. Two GPUs of a host calibrate apart."""
    import types

    from dew import _cache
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
        # Stage 6 (`rime_cuda`) devices are real GPUs: probe and oracle live-GPU skip recognize
        # `platform="rime_cuda"` identically to XLA's `platform="gpu"`.
        fake_rime = types.SimpleNamespace(device_kind=B300, platform="rime_cuda", local_hardware_id=0)
        rime_probed = silicon_cal.probe_node_silicon(
            fake_rime, force=True, read_clock=lambda: 1016, bus_id="0000:01:00.0",
            timing=_held_cupti, use_cache=False,
        )
        assert rime_probed is not None and rime_probed.clock_scale == 0.5
        from jax.extend import backend as jax_backend

        mp.setattr(jax_backend, "get_default_device", lambda: fake_rime)
        env_sh = tmp_path / "nvgpu" / "env.sh"
        env_sh.parent.mkdir(parents=True, exist_ok=True)
        env_sh.write_text("#!/bin/sh\n")
        from dew._rime import facts as rime_facts

        b300_sku = rime_facts.sku_for_device(B300, pinned_only=True)
        assert b300_sku is not None
        assert silicon_cal._should_run_oracle(b300_sku, env_sh.parent, "auto") is False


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
    priced_entry = tuning_run._Priced(tuning_run._Side(1.0e-4, comp_f))
    # Pre-sweep cached profile is 2032 MHz, while NVML measures 1016 MHz on this config: persisted
    # metadata and reload normalization must reflect the per-config 1016 MHz clock, not stale 2032 MHz.
    measured_bench = tuning_run._benchmarks(
        {"cfg": ([(types.SimpleNamespace(name="k", milliseconds=0.200),)], 0.0, 0.0, {"k"})},
        {"cfg": priced_entry},
        {"cfg": 1016.0},
        calibration_code="seal",
        profile=full_b300,
        kind=B300,
    )["cfg"]
    row, = tuning_run._calibration_rows(B300, "gemm", measured_bench, group_id="g0")
    assert round(row[3] / 1.0e-4, 1) == 1.0, row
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
    dearer = tuning_run._Priced(tuning_run._Side(1.2e-4, dram_f))
    ranked, _ = tuning_run._ranked(
        ["tensor", "dram"], {"tensor": priced_entry, "dram": dearer}, "tensor",
        tuning_run._Calibration(local_rows), B300, "gemm", profile=half_b300,
    )
    assert ranked[0] == "dram", ranked




def test_a_sweep_learns_the_cost_of_xlas_kernels_apart_from_its_launches():
    """A B300's launches ran as priced and the XLA fusions beside them five times slower. The next sweep ranks
    a launch alone above one priced cheaper with fusions beside it, as does a prior whose launch family is
    uncalibrated, and still prices a launch as it ran. XLA's work priced uncalibrated on a half-clock node
    takes twice its seconds, beside its launches' gaps."""
    import math
    import types

    from dew._rime import facts

    mixed = tuning_run._Priced(tuning_run._Side(1.0e-4), tuning_run._Side(1.0e-4))
    alone = tuning_run._Priced(tuning_run._Side(2.5e-4))
    run = tuple(types.SimpleNamespace(name=name, milliseconds=time) for name, time in (
        ("chunk_state__l0123456789", 0.1), ("loop_fusion_3", 0.3), ("input_reduce_fusion", 0.2)))
    timed = tuning_run._benchmarks({at: ([run] * 3, 0.0, 0.0, frozenset()) for at in range(16)},
                                   dict.fromkeys(range(16), mixed), calibration_code="seal", kind=B300)
    calibration = tuning_run._Calibration([
        row for at, timing in timed.items()
        for row in tuning_run._calibration_rows(B300, "recurrence", timing, group_id=str(at))])
    ranked, _ = tuning_run._ranked(["mixed", "alone"], {"mixed": mixed, "alone": alone}, "mixed", calibration,
                                   B300, "recurrence")
    assert ranked[0] == "alone", ranked
    priors = [tuning_run._prior_estimate(entry, None, "b300", "recurrence", fusions=calibration.fused())
              for entry in (mixed, alone)]
    assert priors[0].mu_seconds > priors[1].mu_seconds, priors
    launch = tuning_run._estimate_priced(
        calibration.fitted(), tuning_run._Priced(tuning_run._Side(1.0e-4)), "b300", "recurrence")
    assert round(math.exp(launch.log_mu) / 1.0e-4, 2) == 1.0, launch
    half = facts.silicon_profile(B300, sm_clock_mhz=1016.0)
    native, fitted = tuning_run._Side(1.0e-4), calibration.fitted()
    beside, apart = (tuning_run._estimate_priced(fitted, price, "b300", "recurrence", profile=half)
                     for price in (tuning_run._Priced(native, tuning_run._Side(2.0e-6, launches=2)),
                                   tuning_run._Priced(native)))
    xla = beside.mu_seconds - apart.mu_seconds
    assert round(xla / (4.0e-6 + 2 * half.launch_gap_seconds), 3) == 1.0, (xla, half.launch_gap_seconds)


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
            assert tuning_run.tuning_mode(physical=False, target=target) == "off"
        mp.setenv("DEW_NVGPU_ORACLE", "bogus")
        with pytest.raises(ValueError):
            silicon_cal.oracle_enabled_for(target)
        mp.delenv("DEW_NVGPU_ORACLE", raising=False)
        assert silicon_cal.oracle_enabled_for(target)
        assert tuning_run.tuning_mode(physical=False, target=target) == "oracle"

        custom_sm90 = generation.built_target("sm90", 114)
        assert silicon_cal.oracle_target_mismatch(custom_sm90) is not None
        assert not silicon_cal.oracle_enabled_for(custom_sm90)
        assert tuning_run.tuning_mode(physical=False, target=custom_sm90) == "off"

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

    with generation.assumed("sm80"), tuning.reading(), generation.seen() as found:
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


def _check_collective_fit_and_wait(gate, *, fit_bytes: int, wait_bytes: int,
                                   release_holder: threading.Event) -> None:
    """Assert `fit_bytes` overlaps the active collective holder while `wait_bytes` waits until release."""
    t_fit, fit_in, fit_rel = _hold_slot(gate, reserved=fit_bytes, collective=True)
    assert fit_in.wait(5), "fitting collective compile must overlap active holder"
    fit_rel.set()
    t_fit.join(5)
    t_wait, wait_in, wait_rel = _hold_slot(gate, reserved=wait_bytes, collective=True)
    time.sleep(0.05)
    assert not wait_in.is_set(), "over-budget collective compile must wait for active holder"
    release_holder.set()
    wait_rel.set()
    assert wait_in.wait(5)
    t_wait.join(5)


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


def test_compile_workers_bounds_by_host_memory_and_prefetch_compiles_and_invalidates_cleanly():
    """`compiling.compile_workers` caps parallelism by host/cgroup memory and share, and `compiling.Prefetch`
    overlaps admitted XLA compiles on a 2-GiB host, releases consumed executables on `take()`, and rejects
    invalidated entries."""
    from cold_compiles import uncached

    from dew.nn.kernels import admission, compiling
    from dew.telemetry.compiles import BACKEND
    from dew.training import ladder
    from dew.training.memory import LIMIT_EXIT, limit_exited

    gib = 1 << 30
    assert admission.compile_workers(resources=lambda: (16, 4 * gib), per_compile=2 * gib) == 2
    assert admission.compile_workers(resources=lambda: (16, gib), per_compile=2 * gib) == 1
    assert admission.compile_workers(resources=lambda: (2, 64 * gib), per_compile=2 * gib) == 1
    assert admission.compile_workers(resources=lambda: (16, 64 * gib), per_compile=2 * gib) == 8

    low_a = jax.jit(lambda x: x * 2.0 + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    low_b = jax.jit(lambda x: jnp.sin(x) + 3.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))

    # Real admitted XLA overlap inside BACKEND on a 4-vCPU / 2-GiB CompileSlots owner.
    barrier, threads = threading.Barrier(2, timeout=5.0), set()

    def heard(event: str, _duration: float, **_) -> None:
        if event == BACKEND and threading.current_thread().name.startswith("dew-speculate"):
            threads.add(threading.current_thread().name)
            with contextlib.suppress(threading.BrokenBarrierError):
                barrier.wait()

    tight_slots = admission.CompileSlots(lambda: 2, available_memory=lambda: 2 * gib)
    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        with (admission.using_slots(tight_slots),
              compiling.Prefetch[str](tight_slots.slot_limit()) as prefetch):
            assert prefetch.submit("a", low_a, None) and not prefetch.submit("a", low_a, None)
            assert prefetch.submit("b", low_b, None)
            att_a, att_b = prefetch.take("a", low_a, None), prefetch.take("b", low_b, None)
            assert att_a is not None and att_a.executable is not None
            assert att_b is not None and att_b.executable is not None
            assert not barrier.broken and len(threads) == 2, (barrier.broken, threads)
            exe_ref = weakref.ref(att_b.executable)
            del att_b
            prefetch.quiesce()
            gc.collect()
            assert exe_ref() is None, "Prefetch must not pin consumed executables past take()"
            mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
            with (generation.assumed("sm80"),
                  jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm80")), refusals.scope()):
                low_launch = step().trace(*_shapes(64)).lower(lowering_platforms=("cuda",))
                refused_keys = refusals._launches(low_launch)
                assert refused_keys, "expected a kernel launch in lowered step"
                prefetch.seed("launch", low_launch, None, att_a)
                refusals.refuse([(identity, cfg, {"k"}) for identity, cfg in refused_keys])
                assert prefetch.take("launch", low_launch, None) is None
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)
    assert not prefetch._pending and not prefetch._active and prefetch._pool is None

    # Production `Beside.compiling` normalizes away `LIMIT_EXIT` in `options_key` so a completed whole binary
    # is reused when only `LIMIT_EXIT` changes, whereas a stopped early-exit compile is dropped when the limit
    # rises or disappears and reused only at the same or tighter limit.
    gpu = generation.compile_only_gpus("sm90", 1)[0]
    gpu_sharding = jax.sharding.SingleDeviceSharding(gpu)
    low_gpu = jax.jit(lambda x: x @ x + 1.0).lower(
        jax.ShapeDtypeStruct((256, 256), jnp.float32, sharding=gpu_sharding))
    with uncached():
        stopped_exe = low_gpu.compile({LIMIT_EXIT: 1})
        whole_exe = low_gpu.compile({LIMIT_EXIT: 1 << 30})
    assert limit_exited(stopped_exe) and not limit_exited(whole_exe)
    whole_att, stopped_att = compiling.Attempt(whole_exe), compiling.Attempt(stopped_exe)
    beside = ladder.Beside()
    with beside.compiling(2):
        beside.seed((1, "whole"), low_gpu, {LIMIT_EXIT: 10}, whole_att)
        assert beside.take((1, "whole"), low_gpu, {LIMIT_EXIT: 20}) is whole_att
        beside.seed((1, "stopped"), low_gpu, {LIMIT_EXIT: 10}, stopped_att)
        assert beside.take((1, "stopped"), low_gpu, {LIMIT_EXIT: 20}) is None
        beside.seed((1, "stopped"), low_gpu, {LIMIT_EXIT: 10}, stopped_att)
        assert beside.take((1, "stopped"), low_gpu, None) is None
        beside.seed((1, "stopped"), low_gpu, {LIMIT_EXIT: 10}, stopped_att)
        assert beside.take((1, "stopped"), low_gpu, {LIMIT_EXIT: 10}) is stopped_att


def test_prefetch_quiesce_cancels_queued_speculation_and_submit_failure_never_runs_worker():
    """`Prefetch.quiesce()` cancels queued speculative compiles blocked in `CompileSlots` before they enter
    XLA (even when a smaller second job overtakes and finishes first), and both `_coordination.produced` and
    `Prefetch.submit` prevent execution when an executor enqueues work before raising on thread start."""
    from concurrent.futures import Executor

    from dew._coordination import produced
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    low_a = jax.jit(lambda x: x * 2.0 + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    low_b = jax.jit(lambda x: jnp.sin(x) + 3.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    mem_slots = admission.CompileSlots(lambda: 3, available_memory=lambda: 300 * mib)
    t_hold, h_in, h_rel = _hold_slot(mem_slots, reserved=100 * mib)
    assert h_in.wait(5)
    ran_big: list[bool] = []

    def sized_compile(low, _opt) -> compiling.Attempt:
        need = 250 * mib if low is low_a else 100 * mib
        with mem_slots.held(reserved=need):
            if low is low_a:
                ran_big.append(True)
            return compiling.Attempt(None)

    try:
        with (admission.using_slots(mem_slots),
              compiling.Prefetch[str](2, compile_one=sized_compile) as queued):
            assert queued.submit("big", low_a, None)
            time.sleep(0.05)
            assert queued.submit("small", low_b, None)
            assert queued.take("small", low_b, None) is not None
            queued.quiesce()
            assert queued.take("big", low_a, None) is None
    finally:
        h_rel.set()
        t_hold.join(5)
    assert not ran_big, "out-of-order small completion must not strip big job's _Cancel handle"

    # Transferable SlotTicket admits collective start synchronously ahead of step (100 MiB start +
    # 250 MiB step on 300 MiB waits deterministically without deadlock, while 150 MiB step overlaps).
    ticket = mem_slots.acquire_collective(
        reserved=100 * mib, order_key=(0, "", "start"),
        vote=admission._collective_vote((0, "", "start"), peers=None),
    )
    worker_rel, worker_in = threading.Event(), threading.Event()

    def ticket_worker():
        with admission.using_ticket(ticket):
            worker_in.set()
            worker_rel.wait(10)

    t_ticket = threading.Thread(target=ticket_worker)
    t_ticket.start()
    assert worker_in.wait(5)
    _check_collective_fit_and_wait(mem_slots, fit_bytes=150 * mib, wait_bytes=250 * mib,
                                   release_holder=worker_rel)
    t_ticket.join(5)

    # Real begun.compiling -> context.run -> using_ticket -> xla_compiled on a 1-slot owner must not
    # self-deadlock on its own pre-admitted ticket and must release the slot on completion.
    from dew.nn.kernels import begun, options

    one_slot = admission.CompileSlots(lambda: 1)
    sample = jax.ShapeDtypeStruct((4,), jnp.float32)
    with admission.using_slots(one_slot):
        started = begun.compiling(options.owned_program(lambda x: x * 5.0 + 2.0), sample, _pre_admit=True)
        outcome = started.attempt.result(timeout=15)
        assert outcome.executable is not None and outcome.error is None
    assert one_slot._active() == 0 and one_slot._reserved == 0

    spawned: list[threading.Thread] = []
    ran_work: list[bool] = []

    class _EnqueueThenRaise(Executor):
        def submit(self, fn, /, *args, **kwargs):
            worker = threading.Thread(target=fn, args=args, kwargs=kwargs)
            worker.start()
            spawned.append(worker)
            raise RuntimeError("cgroup pid limit")

    bad = _EnqueueThenRaise()
    with pytest.raises(RuntimeError):
        produced(bad, lambda: ran_work.append(True))
    with compiling.Prefetch[str](
        1, executor=bad,
        compile_one=lambda low, opt: (ran_work.append(True), compiling.attempted(low, opt))[1],
    ) as broken:
        with pytest.raises(RuntimeError):
            broken.submit("refused", low_a, None)
        assert not broken._pending and not broken._active and not broken._cancel
    for worker in spawned:
        worker.join(5)
    assert not ran_work, "refused enqueue-then-raise submission must never execute work"


def _sweep_slot_interrupts(one_slot, watched: tuple[Callable[..., object], ...],
                           action: Callable[[int], None]) -> None:
    """Inject SIGINT at every call/jump of `watched` during `action`, asserting clean slot release."""
    from dew import _coordination

    landing = 0
    while True:
        interrupted = interrupted_at(landing, watched, action, landing)
        _coordination.work_finished()
        assert one_slot._active() == 0 and one_slot._reserved == 0
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_pooled_compiled_behind_hands_off_admission_and_begun_interrupt_releases_slots():
    """Pooled `engine.compiled_behind` waits only for staged `SlotTicket` handoff (returning before XLA
    finishes so fitting foreground compiles overlap while over-budget compiles and larger later phases
    strictly obey host RAM without bypassing the budget), reuses its held ticket across sequential compiles
    on a 1-slot owner, and interrupts across `CompileSlots.acquire` / `_ordered_attempts` / `begun.compiling`
    never leak or prematurely release slots."""
    from dew import _coordination
    from dew.inference.engine import compiled_behind
    from dew.nn.kernels import admission, begun, compiling, options

    mib = 1 << 20
    slots = admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib)
    release_p1, entered_p1 = threading.Event(), threading.Event()
    entered_p2, release_p2 = threading.Event(), threading.Event()

    def two_phase_work() -> list[compiling.Attempt]:
        first = compiling._ordered_attempts(
            ["p1"], (contextlib.nullcontext,), [0], [],
            lambda _tag: (entered_p1.set(), release_p1.wait(5), compiling.Attempt(None))[2],
            collective_bytes=100 * mib)
        second = compiling._ordered_attempts(
            ["p2"], (contextlib.nullcontext,), [0], [],
            lambda _tag: (entered_p2.set(), release_p2.wait(5), compiling.Attempt(None))[2],
            collective_bytes=250 * mib)
        return first + second

    with admission.using_slots(slots):
        bg_thread, settled = compiled_behind(
            contextlib.nullcontext, two_phase_work, name="pooled-handoff", collective=True)
        try:
            assert not settled.done(), "pooled compiled_behind must return before XLA finishes"
            assert slots._active() == 1 and slots._reserved == 100 * mib
            t_fg, fg_in, fg_rel = _hold_slot(slots, reserved=150 * mib, collective=True)
            assert fg_in.wait(5)
            release_p1.set()
            until = time.monotonic() + 5
            while slots._reserved != 150 * mib and time.monotonic() < until:
                time.sleep(0.005)
            time.sleep(0.05)
            assert not entered_p2.is_set() and slots._reserved == 150 * mib
            fg_rel.set()
            t_fg.join(5)
            assert entered_p2.wait(5) and slots._reserved == 250 * mib
            release_p2.set()
        finally:
            release_p1.set()
            release_p2.set()
            settled.result(timeout=10)
            bg_thread.join(10)
    assert entered_p1.is_set() and entered_p2.is_set() and slots._active() == 0 and slots._reserved == 0

    # Real sequential xla_compiled inside pooled compiled_behind on a 1-slot owner + early-return handoff.
    low_a = jax.jit(lambda x: x * 2.0 + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    low_b = jax.jit(lambda x: jnp.sin(x) + 3.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    one_slot = admission.CompileSlots(lambda: 1)
    with admission.using_slots(one_slot):
        t_seq, f_seq = compiled_behind(
            contextlib.nullcontext,
            lambda: (compiling.xla_compiled(low_a, None), compiling.xla_compiled(low_b, None)),
            name="pooled-seq", collective=True)
        exes = f_seq.result(timeout=15)
        t_seq.join(10)
        assert len(exes) == 2 and all(exe is not None for exe in exes)
        t_noop, f_noop = compiled_behind(
            contextlib.nullcontext, lambda: None, name="pooled-noop", collective=True)
        assert f_noop.result(timeout=10) is None
        t_noop.join(10)
    assert one_slot._active() == 0 and one_slot._reserved == 0

    sample = jax.ShapeDtypeStruct((4,), jnp.float32)
    _sweep_slot_interrupts(
        one_slot, (admission.CompileSlots.acquire,),
        lambda _step: one_slot.acquire(reserved=64 * mib).release(),
    )

    def ordered_foreground(_step: int) -> None:
        with admission.using_slots(one_slot):
            compiling._ordered_attempts(
                ["c"], (contextlib.nullcontext,), [0], [], lambda _tag: compiling.Attempt(None),
                collective_bytes=64 * mib)

    _sweep_slot_interrupts(
        one_slot, (compiling._ordered_attempts, admission.CompileSlots.acquire_collective),
        ordered_foreground)

    def pre_admitted_begun(step: int) -> None:
        prog = options.owned_program(lambda x, offset=step: x * 5.0 + offset)
        with admission.using_slots(one_slot):
            begun.compiling(prog, sample, _pre_admit=True)

    _coordination.work_finished()
    _sweep_slot_interrupts(
        one_slot, (begun.compiling, admission.CompileSlots.acquire_collective, _coordination.begun_behind),
        pre_admitted_begun,
    )


def _two_rank_stream_vote(
    on_round: Callable[[int, int, bool], None] | None = None, *, size: int = 2,
    on_pair: Callable[[int, int, bool, bool], None] | None = None,
):
    """Build a real `size`-rank 4-bit voting pair `(make_vote, rounds)` with an optional hook."""
    vote_lock = threading.Lock()
    round_votes: dict[int, list[tuple[bool, bool, bool, bool]]] = {}
    round_ready: dict[int, threading.Event] = {}
    rank_round: dict[int, int] = {}

    def make_vote(rank: int):
        rank_round[rank] = 0

        def vote(_phase: str, *, acquired: bool, fits_committed: bool,
                 cancelled: bool = False, waited: bool = False) -> tuple[bool, bool, bool, bool]:
            step = rank_round[rank]
            rank_round[rank] += 1
            if on_round is not None:
                on_round(rank, step, acquired)
            if on_pair is not None:
                on_pair(rank, step, acquired, fits_committed)
            with vote_lock:
                votes = round_votes.setdefault(step, [])
                event = round_ready.setdefault(step, threading.Event())
                votes.append((acquired, fits_committed, cancelled, waited))
                if len(votes) == size:
                    event.set()
            assert event.wait(5), f"{size}-rank vote {step} timed out"
            every_acquired, every_fits, every_cancelled, every_waited = zip(*round_votes[step], strict=True)
            return all(every_acquired), all(every_fits), any(every_cancelled), any(every_waited)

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


def test_two_rank_pooled_phase_transition_avoids_opposite_order_deadlock_and_ram_bypass():
    """On two 300-MiB ranks, foreground `held_collective` (`150 MiB`) and pooled `Admission` (`100 -> 250`)
    share `CompileSlots.acquire_collective` so opposite-order arrival resolves without deadlocking at either
    2-rank XLA rendezvous or exceeding 300 MiB on either rank."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    rank_slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(2)]
    peaks = [0, 0]
    p1_bar, fg_bar, p2_bar = (threading.Barrier(2, timeout=5) for _ in range(3))
    r1_fg_entered, r0_holding_p2 = threading.Event(), threading.Event()
    errors: list[BaseException] = []

    def check_round(rank: int, step: int, acquired: bool) -> None:
        if step == 1 and rank == 0:
            assert acquired and rank_slots[0]._total_reserved() == 250 * mib
            r0_holding_p2.set()
        elif step == 1 and rank == 1:
            assert not acquired
            until = time.monotonic() + 5
            while len(rank_slots[0]._pending_collective) < 2 and time.monotonic() < until:
                time.sleep(0.002)
            assert len(rank_slots[0]._pending_collective) == 2

    make_bg_vote, bg_rounds = _two_rank_stream_vote(check_round)
    make_fg_vote, _ = _two_rank_stream_vote(
        _hold_first_round_hook(rank_slots, 1, 250 * mib, r1_fg_entered))

    def run_rank(rank: int) -> None:
        gate = rank_slots[rank]
        bg_admission = admission.Admission(
            force_collective=True, order_key=(1, "scoring-behind/0"), agree_all=make_bg_vote(rank))

        def bg_work() -> None:
            try:
                with admission.using_slots(gate), admission.admitting_behind(bg_admission):
                    compiling._ordered_attempts(
                        ["p1"], (contextlib.nullcontext,), [0], [],
                        _rendezvous_attempt(gate, peaks, rank, p1_bar,
                                            wait_before=r1_fg_entered if rank == 1 else None),
                        collective_bytes=100 * mib)
                    compiling._ordered_attempts(
                        ["p2"], (contextlib.nullcontext,), [0], [],
                        _rendezvous_attempt(gate, peaks, rank, p2_bar), collective_bytes=250 * mib)
            except BaseException as failure:
                errors.append(failure)

        bg = threading.Thread(target=bg_work)
        bg.start()
        try:
            bg_admission.ready.ended(5)
            if rank == 0:
                assert r0_holding_p2.wait(5)
            with gate.held_collective(reserved=150 * mib, order_key=(0, "", "fg"),
                                      agree_all=make_fg_vote(rank)):
                peaks[rank] = max(peaks[rank], gate._reserved)
                fg_bar.wait()
        except BaseException as failure:
            errors.append(failure)
        finally:
            bg.join(10)

    threads = [threading.Thread(target=run_rank, args=(rank,)) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert not errors, errors
    assert min(bg_rounds.values()) >= 4, f"expected P1 commit + P2 abort/retry/commit, got {bg_rounds}"
    assert all(peak <= 300 * mib for peak in peaks), peaks
    assert all(gate._active() == 0 and gate._reserved == 0 and not gate._pending_collective
               for gate in rank_slots)


def test_ordered_attempts_threaded_interrupt_keeps_live_workers_ticket():
    """Interrupting `submitted`'s `ThreadPoolExecutor` join during a threaded `meanwhile` call must keep the
    live worker's `SlotTicket` held until the worker itself exits, then release it cleanly."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    worker_in, worker_rel, worker_done = threading.Event(), threading.Event(), threading.Event()

    def live_worker(_tag: str) -> compiling.Attempt:
        worker_in.set()
        try:
            worker_rel.wait(5)
            return compiling.Attempt(None)
        finally:
            worker_done.set()

    def interrupt_meanwhile(_alive) -> None:
        assert worker_in.wait(5)
        raise KeyboardInterrupt

    live_slots = admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib)
    try:
        with (admission.using_slots(live_slots), an_interrupt_at(0, threading.Thread.join),
              pytest.raises(KeyboardInterrupt)):
            compiling._ordered_attempts(
                ["live"], (contextlib.nullcontext,), [0], [], live_worker,
                meanwhile=interrupt_meanwhile, collective_bytes=100 * mib)
        assert not worker_done.is_set()
        assert live_slots._active() == 1 and live_slots._reserved == 100 * mib
    finally:
        worker_rel.set()
        assert worker_done.wait(5)
    until = time.monotonic() + 5
    while live_slots._active() != 0 and time.monotonic() < until:
        time.sleep(0.005)
    assert live_slots._active() == 0 and live_slots._reserved == 0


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


def test_foreground_collectives_order_opposite_arrivals_across_overlapping_meshes():
    """Two concurrent foreground pooled meshes on overlapping ranks `{0,1,2}` and `{1,2,3}` arriving in
    opposite orders on shared ranks 1 and 2 (`200+200 > 300 MiB`) resolve deterministically via
    `_ordered_attempts` -> `acquire_collective` without deadlocking or exceeding 300 MiB."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    rank_slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(4)]
    peaks = [0, 0, 0, 0]
    r1_b_held, r2_a_held = threading.Event(), threading.Event()
    fa_bar, fb_bar = threading.Barrier(3, timeout=5), threading.Barrier(3, timeout=5)
    fg_order: list[str] = []
    fg_lock = threading.Lock()
    errors: list[BaseException] = []

    vote_a, _ = _two_rank_stream_vote(_hold_first_round_hook(rank_slots, 2, 200 * mib, r2_a_held), size=3)
    vote_b, _ = _two_rank_stream_vote(_hold_first_round_hook(rank_slots, 1, 200 * mib, r1_b_held), size=3)

    def run_fg(rank: int, tag: str, make_vote, barrier: threading.Barrier) -> None:
        gate = rank_slots[rank]
        try:
            if rank == 1 and tag == "fg_a":
                assert r1_b_held.wait(5)
            elif rank == 2 and tag == "fg_b":
                assert r2_a_held.wait(5)
            with admission.using_slots(gate):
                compiling._ordered_attempts(
                    [tag], (contextlib.nullcontext,), [0], [],
                    _rendezvous_attempt(gate, peaks, rank, barrier, order=fg_order, order_lock=fg_lock,
                                        label=tag if rank == 1 else None),
                    collective_bytes=200 * mib, collective_tag=tag, collective_vote=make_vote(rank))
        except BaseException as failure:
            errors.append(failure)

    fg_threads = [
        threading.Thread(target=run_fg, args=(rank, "fg_a", vote_a, fa_bar)) for rank in (0, 1, 2)
    ] + [
        threading.Thread(target=run_fg, args=(rank, "fg_b", vote_b, fb_bar)) for rank in (1, 2, 3)
    ]
    for thread in fg_threads:
        thread.start()
    for thread in fg_threads:
        thread.join(10)
    assert not errors and fg_order == ["fg_a", "fg_b"], (errors, fg_order)
    assert all(peak <= 300 * mib for peak in peaks), peaks
    assert all(gate._active() == 0 and gate._reserved == 0 and not gate._pending_collective
               for gate in rank_slots)


def _start_collective_group(
    slots, peaks: list[int], errors: list[BaseException], ranks: tuple[int, ...], need: int,
    key, make_vote, barrier: threading.Barrier, *, entered: threading.Event | None = None,
    hold: threading.Event | None = None, done: threading.Event | None = None,
) -> list[threading.Thread]:
    """Launch a multi-rank group through `CompileSlots.held_collective` with barrier/event hooks."""
    def worker(rank: int) -> None:
        try:
            with slots[rank].held_collective(reserved=need, order_key=key, agree_all=make_vote(rank)):
                peaks[rank] = max(peaks[rank], slots[rank]._reserved)
                if entered is not None and rank == ranks[0]:
                    entered.set()
                if hold is not None:
                    assert hold.wait(5)
                barrier.wait()
        except BaseException as failure:
            errors.append(failure)
        finally:
            if done is not None and rank == ranks[0]:
                done.set()

    group = [threading.Thread(target=worker, args=(rank,)) for rank in ranks]
    for thread in group:
        thread.start()
    return group


def _wait_all_ineligible(gates) -> None:
    """Wait until every gate has parked its pending collective entry as globally ineligible."""
    until = time.monotonic() + 5
    while (any(not gate._pending_collective for gate in gates)
           or any(entry.eligible for gate in gates for entry in gate._pending_collective.values())) and (
               time.monotonic() < until):
        time.sleep(0.002)
    assert all(gate._pending_collective for gate in gates)
    assert all(not entry.eligible for gate in gates for entry in gate._pending_collective.values())


def test_asymmetric_head_of_line_admission_and_limit_independent_rendezvous_stream():
    """With 150 MiB active on Rank 1 only (Rank 0 idle) on two 300-MiB ranks, a pending 250-MiB lower-key
    collective is parked as globally ineligible on both ranks so a fitting 100-MiB higher-key collective
    commits everywhere without head-of-line blocking, and production admission stream naming ignores
    rank-local `LIMIT_EXIT` options while distinguishing overlapping peer subsets."""
    from dew.nn.kernels import admission, compiling
    from dew.training.memory import LIMIT_EXIT

    mib = 1 << 20
    pair_slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(2)]
    peaks = [0, 0]
    errors: list[BaseException] = []
    r1_thread, r1_entered, r1_release = _hold_slot(pair_slots[1], reserved=150 * mib)
    assert r1_entered.wait(5)
    big_entered, small_done = threading.Event(), threading.Event()
    big_threads = _start_collective_group(
        pair_slots, peaks, errors, (0, 1), 250 * mib, (0, "", "big"), _two_rank_stream_vote()[0],
        threading.Barrier(2, timeout=5), entered=big_entered)
    _wait_all_ineligible(pair_slots)
    for thread in _start_collective_group(
            pair_slots, peaks, errors, (0, 1), 100 * mib, (1, "s0", "small"), _two_rank_stream_vote()[0],
            threading.Barrier(2, timeout=5), done=small_done):
        thread.join(10)
    assert small_done.is_set() and not big_entered.is_set()
    r1_release.set()
    r1_thread.join(5)
    for thread in big_threads:
        thread.join(10)
    assert not errors and big_entered.is_set(), errors
    assert all(peak <= 300 * mib for peak in peaks), peaks
    assert all(gate._active() == 0 and gate._reserved == 0 and not gate._pending_collective
               for gate in pair_slots)
    low = jax.jit(lambda x: x * 2.0 + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    assert (compiling.option_key(low, {LIMIT_EXIT: 10 << 30})
            != compiling.option_key(low, {LIMIT_EXIT: 8 << 30}))
    tag_a, tag_b = compiling._collective_tag(low, (0, 1)), compiling._collective_tag(low, (1, 2))
    assert tag_a and tag_a != tag_b
    assert admission._collective_admit_stream((0, "", tag_a)) != admission._collective_admit_stream(
        (0, "", tag_b))


def test_commit_during_vote_reconciles_eligibility_without_stale_veto():
    """When a tentative 150-MiB peer job on `{1,2}` denies 250-MiB `big` on `{0,1}` its tentative slot while
    `big` votes `fits_committed=True`, and the peer commits *during* `big`'s vote, `big` reconciles
    eligibility immediately instead of parking with stale `eligible=True` on idle Rank 0, so a fitting
    100-MiB `small` on `{0,1}` commits while the 150-MiB peer is still active."""
    from dew.nn.kernels import admission

    mib = 1 << 20
    slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(3)]
    peaks = [0, 0, 0]
    errors: list[BaseException] = []
    p_tentative, allow_p_commit, p_committed = threading.Event(), threading.Event(), threading.Event()
    release_p, big_entered, small_done = threading.Event(), threading.Event(), threading.Event()

    def peer_hook(rank: int, step: int, acquired: bool, _fits: bool) -> None:
        if step == 0 and rank == 1:
            assert acquired and slots[1]._reserved == 0 and slots[1]._tentative_reserved == 150 * mib
            p_tentative.set()
            assert allow_p_commit.wait(5)

    def big_hook(rank: int, step: int, acquired: bool, fits_committed: bool) -> None:
        if step == 0 and rank == 1:
            assert not acquired and fits_committed
            allow_p_commit.set()
            assert p_committed.wait(5)

    peer_vote, _ = _two_rank_stream_vote(on_pair=peer_hook)
    big_vote, _ = _two_rank_stream_vote(on_pair=big_hook)
    small_vote, _ = _two_rank_stream_vote()
    p_bar, big_bar, small_bar = (threading.Barrier(2, timeout=5) for _ in range(3))

    peer_threads = _start_collective_group(
        slots, peaks, errors, (1, 2), 150 * mib, (0, "", "peer_150"), peer_vote, p_bar,
        entered=p_committed, hold=release_p)
    assert p_tentative.wait(5)
    big_threads = _start_collective_group(
        slots, peaks, errors, (0, 1), 250 * mib, (0, "", "big_250"), big_vote, big_bar, entered=big_entered)
    _wait_all_ineligible(slots[:2])
    for thread in _start_collective_group(
            slots, peaks, errors, (0, 1), 100 * mib, (1, "s0", "small_100"), small_vote, small_bar,
            done=small_done):
        thread.join(10)
    assert small_done.is_set() and not big_entered.is_set()
    release_p.set()
    for thread in (*peer_threads, *big_threads):
        thread.join(10)
    assert not errors and big_entered.is_set(), errors
    assert all(peak <= 300 * mib for peak in peaks), peaks
    assert all(gate._active() == 0 and gate._reserved == 0 and not gate._pending_collective
               for gate in slots)


def test_deviceless_multihost_single_basis_ram_and_signal_wake():
    """Deviceless multi-host ahead targets never trigger distributed peer votes on one process (row 21188);
    `CompileSlots` anchors host-RAM reservations at idle without double-charging live allocations of active
    compiles (row 21194); `Produced.ended` and `_waited_for` wake cleanly via `dew._waits` on SIGINT
    (row 21190); and `CompileSlots.acquire` exposes no local collective bypass (row 21197)."""
    import inspect
    import os
    import signal

    import numpy as np

    from dew._coordination import Produced
    from dew.nn.kernels import admission, compiling, generation

    # 1. Row 21188 & 21197: multi-host deviceless `compile_only_gpus(..., hosts=2)` compiles locally on 1
    # process, and `CompileSlots.acquire` has no local collective bypass.
    gpus = generation.compile_only_gpus("sm90", 2, hosts=2)
    assert len({int(device.process_index) for device in gpus}) == 2
    mesh = jax.sharding.Mesh(np.array(gpus), ("data",))
    x = jax.ShapeDtypeStruct((4, 4), jnp.bfloat16)
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        low_mh = jax.jit(lambda a: a @ a).trace(x).lower(lowering_platforms=("cuda",))
    assert compiling._peer_processes(low_mh) == () and not compiling.is_collective(low_mh)
    assert "collective" not in inspect.signature(admission.CompileSlots.acquire).parameters

    # 2. Row 21194: single-basis RAM budget avoids double-charging active compile RSS, deducts external
    # memory shrinks before active compiles allocate their peak, and never credits retained RSS of a
    # completed compile to a still-running sibling.
    mib = 1 << 20
    live_free, proc_rss = [400 * mib], [100 * mib]
    mem_slots = admission.CompileSlots(
        lambda: 4, available_memory=lambda: live_free[0], process_memory=lambda: proc_rss[0])
    t_a, a_in, a_rel = _hold_slot(mem_slots, reserved=150 * mib)
    assert a_in.wait(5)
    live_free[0], proc_rss[0] = 250 * mib, 250 * mib  # Active compile A allocated its 150 MiB reservation.
    t_b, b_in, b_rel = _hold_slot(mem_slots, reserved=150 * mib)
    assert b_in.wait(5), "active compile allocation must not be double-charged against its reservation"
    a_rel.set()
    t_a.join(5)
    # A finished leaving its 150 MiB pages permanently resident; B has spent 0, so C (150 MiB) must wait.
    t_c, c_in, c_rel = _hold_slot(mem_slots, reserved=150 * mib)
    time.sleep(0.05)
    assert not c_in.is_set(), "completed compile's retained RSS must not credit unspent sibling reservation"
    b_rel.set()
    c_rel.set()
    for thr in (t_b, t_c):
        thr.join(5)
    assert mem_slots._wave_available is None and mem_slots._rss_baseline is None and mem_slots._active() == 0

    # External shrink before active compile peaks (480 MiB baseline, A reserves 300 with 0 RSS spent,
    # sibling takes 120 -> 360 live): 180 MiB B must block (300 + 180 > 360) while 60 MiB D fits.
    ext_free, ext_rss = [480 * mib], [100 * mib]
    ext_slots = admission.CompileSlots(
        lambda: 4, available_memory=lambda: ext_free[0], process_memory=lambda: ext_rss[0])
    ta2, a2_in, a2_rel = _hold_slot(ext_slots, reserved=300 * mib)
    assert a2_in.wait(5)
    ext_free[0] = 360 * mib  # External process took 120 MiB; this process RSS is still 100 MiB.
    tb2, b2_in, b2_rel = _hold_slot(ext_slots, reserved=180 * mib)
    time.sleep(0.05)
    assert not b2_in.is_set(), "external RAM shrink before peak must block oversubscribing reservation"
    td2, d2_in, d2_rel = _hold_slot(ext_slots, reserved=60 * mib)
    assert d2_in.wait(5), "remaining 60 MiB headroom after external shrink should still admit"
    for ev in (d2_rel, a2_rel, b2_rel):
        ev.set()
    for thr in (td2, ta2, tb2):
        thr.join(5)
    assert ext_slots._active() == 0 and ext_slots._wave_available is None

    # 3. Row 21190: signal-aware main-thread waits on `Produced.ended()` and `CompileSlots.acquire()`.
    pending: Produced[None] = Produced()
    killer = threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGINT))
    killer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            pending.ended(timeout=5.0)
    finally:
        killer.cancel()
        pending.set_result(None)

    one_slot = admission.CompileSlots(lambda: 1)
    t_block, block_in, block_rel = _hold_slot(one_slot)
    assert block_in.wait(5)
    killer2 = threading.Timer(0.05, lambda: os.kill(os.getpid(), signal.SIGINT))
    killer2.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            one_slot.acquire()
    finally:
        killer2.cancel()
        block_rel.set()
        t_block.join(5)
    assert one_slot._active() == 0


def _run_pair(fn: Callable[[int], None]) -> None:
    """`fn` of each of two ranks, each on a thread of its own."""
    workers = [threading.Thread(target=fn, args=(rank,)) for rank in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(10)


def test_collective_prefetch_overlaps_and_cancels_pre_xla_across_ranks():
    """`Prefetch.submit` admits collective speculative compiles through `acquire_collective` when budget
    fits and aborts queued collective prefetches across ranks via agreed pre-XLA cancellation on `quiesce()`
    without deadlocking peers (row 21198)."""
    from dew.nn.kernels import admission, compiling

    mib = 1 << 20
    low_cpu = jax.jit(lambda a: a + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    rank_slots = [admission.CompileSlots(lambda: 2, available_memory=lambda: 300 * mib) for _ in range(2)]
    fit_vote, _ = _two_rank_stream_vote()
    fit_bar = threading.Barrier(2, timeout=5)
    fit_out: list[compiling.Attempt | None] = [None, None]

    def run_fit(rank: int) -> None:
        with (admission.using_slots(rank_slots[rank]),
              compiling.Prefetch[str](
                  2, compile_one=lambda _l, _o: (fit_bar.wait(), compiling.Attempt(None))[1],
                  agree_all=fit_vote(rank)) as pf):
            assert pf.submit("spec", low_cpu, None)
            fit_out[rank] = pf.take("spec", low_cpu, None)

    _run_pair(run_fit)
    assert all(out is not None for out in fit_out)

    # Queued collective prefetch behind a full slot aborts on all ranks via agreed cancel when quiesced.
    h0, h0_in, h0_rel = _hold_slot(rank_slots[0], reserved=280 * mib)
    h1, h1_in, h1_rel = _hold_slot(rank_slots[1], reserved=280 * mib)
    assert h0_in.wait(5) and h1_in.wait(5)
    cancel_vote, _ = _two_rank_stream_vote()
    compiled_cancelled: list[int] = []

    def run_cancel(rank: int) -> None:
        with (admission.using_slots(rank_slots[rank]),
              compiling.Prefetch[str](
                  2, compile_one=lambda _l, _o: (compiled_cancelled.append(rank), compiling.Attempt(None))[1],
                  agree_all=cancel_vote(rank)) as pf):
            assert pf.submit("queued", low_cpu, None)
            time.sleep(0.05)
            pf.quiesce()
            assert pf.take("queued", low_cpu, None) is None

    try:
        _run_pair(run_cancel)
    finally:
        h0_rel.set()
        h1_rel.set()
        h0.join(5)
        h1.join(5)
    assert not compiled_cancelled and all(g._active() == 0 and g._reserved == 0 for g in rank_slots)


def _check_tentative_kind_split_and_promotion() -> None:
    """On cap=1, foreground compiles bypass a speculative collective's tentative slot, obey shared RAM, and
    promoted-behind tickets retain logical foreground occupancy after a concurrent step releases (21579)."""
    from dew.nn.kernels import admission

    slots = admission.CompileSlots(lambda: 1, available_memory=lambda: 100)
    in_vote, rel_vote, prom_in, rel_prom, fg_in, fg_rel, heavy_in, nxt_in = (
        threading.Event() for _ in range(8))
    counts: list[tuple[int, int, int]] = []

    def bg_vote(_p: str, *, acquired: bool, **_kw) -> tuple[bool, bool, bool, bool]:
        assert acquired and (in_vote.set() or True) and rel_vote.wait(5)
        return True, True, False, True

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


def test_beside_start_asymmetric_completion_and_cache_vote():
    """Real `FitSearch.beside_start` never invokes collective `_taken` inside a rank-local short-circuit:
    asymmetric compile completion during `beside.hold` completes cleanly with matched gather rounds and no
    submission, asymmetric local cache hits agree to submit together, and symmetric cache hits skip submit."""
    import dataclasses

    from dew.nn.kernels import compiling
    from dew.training.candidate import ExecutableKey
    from dew.training.ladder import Beside
    from dew.training.memory import CodeBounded
    from dew.training.planning import FitSearch

    @dataclasses.dataclass
    class _StubCandidate:
        program: object
        lowered: object

    low_cpu = jax.jit(lambda a: a + 1.0).lower(jax.ShapeDtypeStruct((4,), jnp.float32))
    compiled_cpu = low_cpu.compile()
    exec_key = ExecutableKey("exec-key", "", ())
    lock, round_values = threading.Lock(), []
    round_count = [0]

    def make_gather(rank: int):
        seen_round = [0]

        def gather(value):
            with lock:
                step = seen_round[0]
                seen_round[0] += 1
                while len(round_values) <= step:
                    round_values.append([{}, threading.Event()])
                slot, done = round_values[step]
                slot[rank] = value
                if len(slot) == 2:
                    round_count[0] = max(round_count[0], step + 1)
                    done.set()
            assert done.wait(5), f"gather deadlock on rank {rank} round {step}"
            return [slot[0], slot[1]]

        return gather

    def run_case(compiling_after: tuple[bool, bool], cached: tuple[bool, bool]) -> tuple[list[int], int]:
        round_values.clear()
        round_count[0] = 0
        submitted: list[int] = []
        errors: list[BaseException] = []

        class _Search(FitSearch):
            def __init__(self, rank: int, pf: compiling.Prefetch[tuple[int, str]]):
                self._rank = rank
                self.ahead = None
                self.lowered = {}
                self.kernels = {}
                self.executables = CodeBounded()
                self.beside = Beside()
                self.beside.workers = 2
                self.beside.prefetch = pf
                self.gather = make_gather(rank)

            def rung(self) -> str:
                return "stub-rung"

            def compiled_options(self, _candidate):
                return None

            def compiled_key(self, _lowered, _options) -> ExecutableKey:
                return exec_key

            def lowered_here(self, split: int, *, companions: bool = True):
                del companions
                self.lowered[(split, self.rung())] = _StubCandidate(low_cpu, low_cpu)

        def worker(rank: int) -> None:
            try:
                with compiling.Prefetch[tuple[int, str]](
                    2, compile_one=lambda _l, _o: (submitted.append(rank),
                                                   compiling.Attempt(compiled_cpu))[1],
                ) as pf:
                    search = _Search(rank, pf)
                    if cached[rank]:
                        search.executables.hold(exec_key, compiled_cpu, 0)
                    calls = [0]

                    def is_compiling() -> bool:
                        calls[0] += 1
                        return True if calls[0] == 1 else compiling_after[rank]

                    search.beside_start([1, 2], 0, is_compiling)
                    pf.take((2, "stub-rung"), low_cpu, None)
            except BaseException as failure:
                errors.append(failure)

        threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert not errors, errors
        return sorted(submitted), round_count[0]

    # 1. Rank 0 finishes compiling during `_hold_lowered` while Rank 1 still compiles: no stall, no submit.
    sub_asym_done, rounds_asym_done = run_case((False, True), (False, False))
    assert sub_asym_done == [] and rounds_asym_done == 2
    # 2. Both still compiling, Rank 0 cached locally while Rank 1 missed: both agree to submit together.
    sub_asym_cache, rounds_asym_cache = run_case((True, True), (True, False))
    assert sub_asym_cache == [0, 1] and rounds_asym_cache == 2
    # 3. Both still compiling and both already hold the executable: neither submits.
    sub_both_cached, rounds_both_cached = run_case((True, True), (True, True))
    assert sub_both_cached == [] and rounds_both_cached == 2
