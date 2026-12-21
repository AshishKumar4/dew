"""`dew.nn.kernels.tuning`: a step's launches recorded as it traces, keyed by bucketed shape, resolved from
a pin, a stored pick or a heuristic, stored and read back in a fresh process, and measured on a GPU a
process has to itself."""

import contextlib
import dataclasses
import functools
import json
import os
import threading
from types import MappingProxyType
from typing import ClassVar

import jax
import jax.numpy as jnp
import pytest
import tokamax
from lane_environment import DETERMINISTIC_OPS
from generation_support import lowers
from process_support import READ_ONLY, fresh, keeping_picks
from reference_error import equations
from tuned import recorded

from dew.nn import sharding
from dew.nn.activations import gated_product
from dew.nn.kernels import generation, norm_swiglu, options, pick_store, tuning, tuning_run, verdict_store
from dew.nn.kernels.templates import assembled, kernel_names, refusals
from dew.nn.norms import stream_rms_normalized
from dew.telemetry.benchmark import CuptiHeld


def seam(x, branch, scale):
    """The fused pre-norm seam called itself (`norm_swiglu.stream_rms_norm`), interpreted on a CPU, XLA's
    seam its portable arithmetic."""
    def portable(x, branch, scale):
        return stream_rms_normalized(x, branch, scale, 1e-6, x.dtype, scale_offset=True,
                                     scale_after_cast=False, fp32_statistics=True, implementation="xla")

    return norm_swiglu.stream_rms_norm(x, branch, scale, 1e-6, x.dtype, offset=True, after_cast=False,
                                       portable=portable)


def loss(x, branch, scale, gate, up):
    stream, normed = seam(x, branch, scale)
    # The product feeds the rest of the step, as a down projection reads it: a step whose gradient
    # never reads a fused kernel's output drops its forward launch (`derivatives.linear_tangent`).
    product = norm_swiglu.swiglu(gate, up, gated_product("swiglu", implementation="xla"))
    return jnp.sum(stream * normed) + jnp.sum(product * product)


def plain(x, scale):
    return seam(x, None, scale)[1]


def step():
    return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4)))


def _shapes(rows: int, width: int = 64, hidden: int = 96):
    return tuple(jax.ShapeDtypeStruct(shape, jnp.float32) for shape in (
        (rows, width), (rows, width), (width,), (rows, hidden), (rows, hidden)))


def operands(rows: int, width: int = 64, hidden: int = 96):
    """The worker builds a closed program. Only it needs values for the operands."""
    keys = jax.random.split(jax.random.key(0), 5)
    return tuple(jax.random.normal(key, arg.shape) for key, arg in
                 zip(keys, _shapes(rows, width, hidden), strict=True))


def launches(rows: int) -> dict[str, list]:
    """The grid and warp count by kernel, in the same form as the worker returns."""
    program = jax.make_jaxpr(step())(*_shapes(rows))
    return {name: [grid, warps] for name, grid, warps in launched(program)}


def launched(program) -> list[list]:
    """Each Pallas launch of the traced `program` (a closed jaxpr), its sub-programs' included, as
    `[kernel name, grid, warps]`, in the order traced."""
    # Each kernel's name less its launch's digest (`launch_names.named`).
    return [[kernel_names.kernel_of(str(eqn.params["name"]))[0], list(eqn.params["grid_mapping"].grid),
             eqn.params["compiler_params"].num_warps]
            for eqn in equations(program.jaxpr) if eqn.primitive.name == "pallas_call"]


def stored_here(text: str) -> str:
    """The picks `text` (a store's JSON) written where this process reads its device's (`kernel_picks_path`,
    beside its compilation cache): the path."""
    from dew import _cache
    from dew._files import write_atomically

    path = _cache.kernel_picks_path(json.loads(text)["device_kind"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_atomically(path, text)
    return path


def with_foreign(text: str) -> str:
    """Also offer an unknown kernel and one missing an operand from its current signature."""
    stored = json.loads(text)
    entry = stored["data"][0]
    arguments = entry["arguments"].copy()
    del arguments[next(iter(arguments))]
    unknown = {**entry["op"], "dataclass": "dew.nn.kernels.another_branch:Kernel"}
    stored["data"].extend(({**entry, "arguments": arguments}, {**entry, "op": unknown}))
    return json.dumps(stored)


READ = """
import json, sys
from test_tuning import launches, _shapes, step, stored_here
from dew.nn.kernels import tuning, tuning_run, verdict_store
# The picks argv[1] holds stored first, where given, and the path they are stored at.
path = stored_here(sys.argv[1]) if len(sys.argv) > 1 else None
with tuning.reading():
    found = {rows: launches(rows) for rows in (13, 15, 40)}
    # Whether every launch of the step has a stored pick, every process taking process 0's (`_settle`).
    with tuning.seen() as traced:
        step().lower(*_shapes(15))
    settled = bool(traced) and tuning_run._settle(tuning_run.Reach(tuple(traced), ()), measurer=None) == 0
print(json.dumps([found, settled, path]))
"""


def test_a_steps_launches_take_pins_stored_picks_and_heuristics(tmp_path):
    """A norm seam and SwiGLU step's four launches are recorded as it traces (`tuning.seen`), keyed at a
    power-of-two token axis. Each takes its heuristic, a pinned config of its type (another type raises,
    naming why, or is set aside within `pinned_where_taken`), and in a fresh process reading picks
    (`tuning.reading`) its device's stored picks for every token count in the bucket, a bucket nothing
    stores its heuristic, beside another checkout's kernel. Nothing measures on a CPU or beside other work;
    under deterministic ops a process reads none and launches its heuristics."""
    found, thirteen = recorded(step(), *_shapes(15)), recorded(step(), *_shapes(13))
    ops = {type(ba.op): ba for ba in found}
    assert set(ops) == {norm_swiglu.RmsForward, norm_swiglu.RmsBackward, norm_swiglu.SwigluForward,
                        norm_swiglu.SwigluBackward}
    # A norm launch refused at its heuristic takes twice the warps; refused at each step down, its last, kept.
    with refusals.scope():
        for ba in (ops[norm_swiglu.RmsForward], ops[norm_swiglu.RmsBackward]):
            op = ba.op
            first = op.remaining(ba)
            refusals.refuse_launch(op, ba, first, {"kernel"})
            assert op.remaining(ba) == dataclasses.replace(first, warps=2 * first.warps), op
            for config in op.relief(ba, first):
                refusals.refuse_launch(op, ba, config, {"kernel"})
            assert not op.keeps(ba, first) and op.keeps(ba, op.remaining(ba)), op
    keys = {kind: dict(ba.autotuning_cache_key) for kind, ba in ops.items()}
    assert keys[norm_swiglu.RmsForward]["x"].shape == (16, 64)
    assert keys[norm_swiglu.RmsBackward]["dy"].shape == (16, 64)
    assert keys[norm_swiglu.SwigluBackward]["gate"].shape == (16, 96)
    assert keys == {type(ba.op): dict(ba.autotuning_cache_key) for ba in thirteen}

    heuristics = {str(rows): launches(rows) for rows in (13, 15, 40)}
    usual = heuristics["15"]
    # A pinned config of the launch's type wins; one of another type raises.
    with tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 1),
                        norm_swiglu.RmsBackward: norm_swiglu.ReverseConfig(1, 256, 2),
                        norm_swiglu.SwigluForward: norm_swiglu.BlockConfig(4096, 8)}):
        pinned = launches(15)
    # The reverse's pinned grid launches whole, its programs past the 15 rows walking none (row 17622).
    assert pinned["rms_norm_forward"] == [[15], 1] and pinned["rms_norm_backward"] == [[256], 2]
    assert pinned["swiglu_forward"] == [[1, 1], 8] and pinned["swiglu_backward"] == usual["swiglu_backward"]
    with (tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.BlockConfig(1024, 4)}),
          pytest.raises(tuning.Unpinnable) as refused):
        launches(15)
    assert (refused.value.kernel, refused.value.config) == ("RmsForward", norm_swiglu.BlockConfig(1024, 4))
    # A launch made under a pin it cannot take (`tuning.pinned_where_taken`: a scaled attention forward
    # beside its common one) takes its own config, every other kind's pin kept; one it can take, the pin.
    rms = ops[norm_swiglu.RmsForward]
    for pin, rows in ((norm_swiglu.BlockConfig(1024, 4), usual["rms_norm_forward"]),
                      (norm_swiglu.RowsConfig(1, 1), [[15], 1])):
        with (tuning.pinned({norm_swiglu.RmsForward: pin,
                             norm_swiglu.SwigluForward: norm_swiglu.BlockConfig(4096, 8)}),
              tuning.pinned_where_taken(rms.op, rms)):
            taken = launches(15)
        assert taken["rms_norm_forward"] == rows and taken["swiglu_forward"] == [[1, 1], 8]
    # The op's own config (a measured candidate's) likewise: kept where it can take it, else its own.
    for own, kept in ((norm_swiglu.BlockConfig(1024, 4), None), (norm_swiglu.RowsConfig(1, 1),
                                                                 norm_swiglu.RowsConfig(1, 1))):
        with tuning.pinned_where_taken(rms.op.replace(config=own), rms) as taken_op:
            assert taken_op.config == kept

    # The picks a GPU measured, stored for this device, as a fresh process finds them: each launch's
    # variant beside its heuristic (16 rows and 4 warps a norm program, 4096 elements and 4 warps a SwiGLU's).
    picked = {norm_swiglu.RmsForward: norm_swiglu.RowsConfig(8, 4),
              norm_swiglu.RmsBackward: norm_swiglu.ReverseConfig(16, 1, 8),
              norm_swiglu.SwigluForward: norm_swiglu.BlockConfig(4096, 2),
              norm_swiglu.SwigluBackward: norm_swiglu.BlockConfig(4096, 8)}
    assert all(picked[type(ba.op)] in ba.op.keyed(ba).autotuning_configs for ba in found)
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    # A plain norm's pick beside them: a launch with no branch, which the seam's nearest search passes over.
    [alone] = recorded(plain, _shapes(15)[0], _shapes(15)[2])
    picks = pick_store.dumps_picks(jax.devices()[0].device_kind, (
        *((ba, tuning.Timings({picked[type(ba.op)]: timing})) for ba in found),
        (alone, tuning.Timings({norm_swiglu.RowsConfig(16, 8): timing}))))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    stored, tuned, path = fresh(READ, with_foreign(picks), cache_dir=tmp_path / "cache", flags=flags)
    assert path.startswith(str(tmp_path / "cache" / "autotune" / "jaxlib-")) and path.endswith(".json")
    for rows in ("13", "15"):
        assert stored[rows]["rms_norm_forward"] == [[-(-int(rows) // 8)], 4]
        assert stored[rows]["swiglu_forward"] == [[1, 1], 2]
        assert stored[rows]["swiglu_backward"] == [[1, 1], 8]
        assert stored[rows]["rms_norm_backward"] == [[1], 8]
    assert stored["40"] == heuristics["40"]
    assert tuned is True
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    repeatable, _, _ = fresh(READ, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == heuristics
    assert repeatable != stored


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


def test_a_step_settles_each_distinct_launch_once():
    """A second layer with the same signatures must add calls without adding tuning work."""
    def layers(x, branch, scale, gate, up):
        return loss(x, branch, scale, gate, up) + loss(2 * x, branch, scale, gate, up)

    def observed(function):
        with generation.assumed("sm80"), tuning.seen() as calls:
            jax.make_jaxpr(jax.grad(function, argnums=(0, 1, 2, 3, 4)))(*_shapes(15))
        return calls

    def signatures(calls):
        return [(type(call.op), call.keyed.autotuning_cache_key) for call in calls]

    def norm(calls):
        return [call for call in calls if isinstance(call.op, norm_swiglu.RmsForward)]

    with refusals.scope(), generation.assumed("sm80"):
        one = observed(loss)
        first, = norm(one)
        refusals.refuse([("unrelated", 1, {"another"})])
        two = observed(layers)
        # Replaying a held span reports its original keyed launch to each layer's tuner.
        left, right = norm(two)
        assert left.keyed is right.keyed is first.keyed
        refusals.refuse_launch(first.op, first.arguments, first.config, {"rms_norm_forward"})
        changed, = norm(observed(loss))
        assert changed.config != first.config
    expected = signatures(one)
    assert expected and len(set(expected)) == len(expected)
    assert len(two) > len(one)
    for calls in (one, two):
        reached = tuning_run.Reach(tuple(calls), ())
        choices = signatures(reached.launches)
        assert len(choices) == len(expected) and set(choices) == set(expected)
        _, groups = tuning_run._agreed_reach(reached)
        assert signatures(group[0] for group in groups) == choices


@pytest.mark.parametrize("capacity", [1, 2])
def test_only_competing_compiles_need_the_host_slot_count(capacity):
    from concurrent.futures import ThreadPoolExecutor

    from dew.nn.kernels.templates import compiling

    asked = threading.Event()
    def slots():
        asked.set()
        return capacity

    gate = compiling.CompileSlots(slots)
    for background in (False, True):
        with gate.held(background=background):
            assert not asked.is_set()
    admitted = threading.Event()
    def background_compile():
        with gate.held(background=True):
            admitted.set()

    with ThreadPoolExecutor(1) as pool:
        with gate.held(background=False):
            other = pool.submit(background_compile)
            assert asked.wait(10)
            assert admitted.wait(10 if capacity == 2 else .1) == (capacity == 2)
        other.result(timeout=10)
    assert admitted.is_set()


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


VERSIONED_OP = """
import dataclasses
from typing import ClassVar

from dew.nn.kernels import norm_swiglu, tuning, verdict_store

@dataclasses.dataclass(frozen=True)
class Versioned(tuning.KernelOp):
    config_cls: ClassVar[type] = norm_swiglu.RowsConfig

    def _fwd(self, {parameters}, *, config, return_residuals=False):
        return x, None

    def _get_heuristics_config(self, ba):
        return norm_swiglu.RowsConfig(1, 4)
"""


def _checkout_pick(path, op, operands, rows, warps):
    """Write a measurement, then return all picks this checkout can read and the foreign count."""
    from unittest.mock import patch

    from dew import _cache

    launch = op.bind(*([jax.ShapeDtypeStruct((16, 64), jnp.float32)] * operands))
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    pick = tuning.Timings({norm_swiglu.RowsConfig(rows, warps): timing})
    with patch.object(_cache, "kernel_picks_path", return_value=path):
        pick_store._store("gpu", {tuning._launch_key(launch): (pick_store._described(launch), pick)})
    read, foreign = pick_store._read(path)
    return [[sorted(ba.arguments), dataclasses.astuple(times.fastest_config)]
            for ba, _, times in read.values()], len(foreign)


def test_a_checkout_whose_kernel_drops_an_operand_keeps_the_others_picks_of_it(tmp_path, monkeypatch):
    """Two independent checkouts share a file. Each writer must preserve the other's exact record."""
    import sys
    from importlib.machinery import SourceFileLoader
    from types import ModuleType

    path = tmp_path / "picks.json"
    wide = tmp_path / "wide.py"
    wide.write_text(VERSIONED_OP.format(parameters="x, shift"))
    module = ModuleType("versioned_op")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    SourceFileLoader(module.__name__, str(wide)).exec_module(module)
    expected = [[["return_residuals", "shift", "x"], (4, 2)]]
    op = vars(module)["Versioned"]()
    assert _checkout_pick(str(path), op, 2, 4, 2) == (expected, 0)
    [entry] = json.loads(path.read_text())["data"]
    (tmp_path / "versioned_op.py").write_text(VERSIONED_OP.format(parameters="x"))
    narrow = fresh("""
import json, sys, versioned_op
from test_tuning import _checkout_pick
print(json.dumps(_checkout_pick(sys.argv[1], versioned_op.Versioned(), 1, 2, 8)))
""", str(path), cwd=tmp_path, flags=keeping_picks())
    assert narrow == [[[["return_residuals", "x"], [2, 8]]], 1]
    written = json.loads(path.read_text())["data"]
    assert entry in written
    [other] = [record for record in written if record != entry]
    assert _checkout_pick(str(path), op, 2, 4, 2) == (expected, 1)
    assert other in json.loads(path.read_text())["data"]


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


class _Facted(norm_swiglu.RmsForward):
    """The norm's forward read at the GPU in effect: on 76 multiprocessors its space lacks a config
    (`UNSPACED`), refuses another as a pin (`REFUSED`) and derives another (`DERIVED`), each GPU it was read
    at recorded (`asked`)."""

    REFUSED: ClassVar = None
    UNSPACED: ClassVar = None
    asked: ClassVar[list] = []

    def _get_heuristics_config(self, ba):
        derived = super()._get_heuristics_config(ba)
        if generation.gpu_target().multiprocessors != 76:
            return derived
        return dataclasses.replace(derived, rows=max(1, derived.rows // 2))

    def _get_autotuning_configs(self, ba):
        target = generation.gpu_target()
        _Facted.asked.append(target.multiprocessors)
        lacking = {_Facted.UNSPACED} if target.multiprocessors == 76 else set()
        return super()._get_autotuning_configs(ba) - lacking

    def pinnable(self, ba, config):
        target = generation.gpu_target()
        _Facted.asked.append(target.multiprocessors)
        refused = config == _Facted.REFUSED and target.multiprocessors == 76
        return not refused and super().pinnable(ba, config)


def _facted_calls(*placements: tuning.Placement, rows: int = 15) -> list[tuning.Observed]:
    """One call of `_Facted` at each of `placements`, of a step of `rows` rows (its key's 16 of 13 to 16):
    its keyed arguments its key's, its own the call's."""
    with tuning.seen() as traced:
        jax.make_jaxpr(step())(*_shapes(rows))
    [call] = [observed for observed in traced if type(observed.op) is norm_swiglu.RmsForward]
    norm, own = call.keyed, call.arguments
    fields = {field.name: getattr(norm.op, field.name) for field in dataclasses.fields(norm.op) if field.init}
    op = _Facted(**fields)
    # Two of the configs an RTX 4080's catalog placement spaces, neither placement's heuristic (which every
    # space holds, tokamax's `autotuning_configs`), restricted at 76 multiprocessors.
    _Facted.REFUSED = _Facted.UNSPACED = None
    spaces, heuristics = [], set()
    for placed in _rtx_4080_placements():
        with tuning_run._placed_in(placed):
            probe = tokamax.BoundArguments(op, norm.arguments)
            spaces.append(probe.autotuning_configs)
            heuristics.add(probe.heuristics_config)
    _Facted.REFUSED, _Facted.UNSPACED = sorted(spaces[0] - heuristics, key=repr)[:2]
    keyed, arguments = tokamax.BoundArguments(op, norm.arguments), tokamax.BoundArguments(op, own.arguments)
    return [tuning.Observed(op, keyed, None, arguments, None, placed) for placed in placements]


def test_a_launchs_candidates_are_read_taken_and_compiled_at_its_placement():
    """A launch measured at its call's placement (`tuning_run._candidate_compiles`) reads its space and asks
    each candidate there (`KernelOp.pinnable`), timing no config that GPU lacks or refuses, and compiles each
    on a pool worker under that target and mesh, where they were read at the caller's context."""
    catalog, own = _rtx_4080_placements()
    plain, call = _facted_calls(catalog, own)
    _Facted.asked.clear()

    def compiled(config):
        return threading.get_ident(), generation.assumption(), jax.sharding.get_abstract_mesh()

    accepted = tuning_run._candidate_compiles(call.op, call.keyed, [call], compiled)
    ran = accepted.values()
    assert ran and set(_Facted.asked) == {76}
    assert all(thread != threading.get_ident() for thread, _, _ in ran)
    assert all((assumed, mesh) == (own.assumption, own.abstract) for _, assumed, mesh in ran)
    assert {_Facted.REFUSED, _Facted.UNSPACED}.isdisjoint(accepted)
    allowed = tuning_run._candidate_compiles(plain.op, plain.keyed, [plain], compiled)
    assert {_Facted.REFUSED, _Facted.UNSPACED} <= set(allowed)
    assert all(place[1:] == (catalog.assumption, catalog.abstract) for place in allowed.values())
    _, [calls] = tuning_run._agreed_reach(tuning_run.Reach((plain, call, plain), ()))
    shared = tuning_run._candidate_compiles(plain.op, plain.keyed, calls, compiled)
    assert set(shared) == set(accepted) & set(allowed)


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


@pytest.mark.parametrize("first", ["inside a program", "outside any"])
def test_a_launchs_held_trace_is_taken_alike_inside_a_program_and_outside_any(first):
    """A launch's held trace (`tuning.lowered_once`) is one whether its call is traced inside a program or
    outside any: the program making it traces it inside one wherever it is asked (`options.launch_context`).
    A compile gate's certification lowers each launch in a program of its own and the gate traces the call
    in a plain jit; each launch was traced for both (row 17083: 86 traces of a GEMM gate's 45 cases)."""
    traced = []

    @tuning.lowered_once(("scale",))
    def launch(x, *, scale):
        traced.append(scale)
        return x * scale

    def call(x):
        return launch(x, scale=2.0)

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    inside, outside = (lambda: options.owned_program(call).trace(x)), (lambda: jax.jit(call).trace(x))
    for trace in (inside, outside) if first == "inside a program" else (outside, inside):
        assert jnp.array_equal(trace().lower().compile()(jnp.arange(4.0)), 2 * jnp.arange(4.0))
    assert traced == [2.0]


def test_a_launchs_held_trace_is_taken_alike_in_a_scanned_runs_layer_and_outside_it():
    """A launch's held trace (`tuning.lowered_once`) is one whether its call is traced in a decoder's scanned
    run (`sharding.scanned_run`, which places its layers' parameters) or outside it: no launch's trace reads
    where parameters are stored (`sharding.STORING`, which `options.launch_context` leaves out). A frontier
    step's launches were each traced outside its scanned run and again in it."""
    traced = []

    @tuning.lowered_once(("scale",))
    def launch(x, *, scale):
        traced.append(scale)
        return x * scale

    x = jax.ShapeDtypeStruct((4,), jnp.float32)
    for scanned in (False, True):
        with sharding.scanned_run(("layers",), 0, 1) if scanned else contextlib.nullcontext():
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


def _derivation_call():
    """The first declared attention cell whose Mosaic backward derives a config: its op, bound arguments and
    target, the contexts a derivation reads, and its unheld derivation (`base._kept_derivation`'s input)."""
    from attention_matrix import _backward_op
    from kernel_matrix import covered

    from dew.nn.kernels.templates import base

    contexts = base.derivation_contexts()
    for _, case in covered("attention"):
        with generation.assumed(case["generation"]):
            op, ba, target = _backward_op(case)
            derive = type(op).derived.__wrapped__
            if derive(op, ba, target) is not None:
                return op, ba, target, refusals.derivation_inputs(op, ba, target), contexts, derive
    raise AssertionError("no declared attention cell's backward derives a config")


def test_a_launchs_derived_config_is_kept_by_what_its_key_states_it_read(tmp_path, monkeypatch):
    """Only facts named by a key and unchanged during derivation can survive a restart, beside another
    launch's refusals read as none, read again at the restart."""
    from dew.nn.kernels.templates import base
    from dew.nn.precision import WIDE_CPU_ARITHMETIC, wide_cpu_arithmetic

    op, ba, target, inputs, contexts, derive = _derivation_call()
    calls = []

    def kept(store, under=contexts, observe=lambda: None):
        @functools.wraps(derive)
        def counted(*args):
            calls.append(observe())
            return derive(*args)

        verdict_store._RECORDS.clear()
        with verdict_store.verdicts_kept_in(str(tmp_path / store)):
            return base._kept_derivation(counted, op, ba, target, inputs, under)

    first = kept("read")
    assert first is not None and kept("read") == first and len(calls) == 1
    kept("read", (*contexts[:2], (("attention", "xla"),), *contexts[3:]))
    assert len(calls) == 2
    # Another launch's refusals read as none hold it while that launch is refused nowhere (row 6593); any
    # other fact its key does not state keeps it from the store.
    calls.clear()
    for _ in range(2):
        kept("besides", observe=lambda: refusals.refusals_of("another launch"))
        kept("unkeyed", observe=refusals.refusal_snapshot)
    assert len(calls) == 3
    with refusals.scope():
        refusals.refuse([("another launch", "a config", frozenset({"kernel"}))])
        kept("besides", observe=lambda: refusals.refusals_of("another launch"))
    assert len(calls) == 4
    calls.clear()
    for setting in ("1", "1", "0"):
        monkeypatch.setenv(WIDE_CPU_ARITHMETIC, setting)
        kept("setting", base.derivation_contexts(), wide_cpu_arithmetic)
    assert calls == [True, False]

    common = derive(op, ba, target)
    with refusals.scope():
        stepped = kept("moved", observe=lambda: refusals.refuse([(inputs[0], common, frozenset({"kernel"}))]))
    with refusals.scope():
        assert kept("moved") == common != stepped


def test_a_derivation_kept_under_one_matmul_precision_answers_no_start_under_another(tmp_path):
    """A derivation reads JAX's matmul precision, so a start under another precision derives its own config
    (row 15468: a B200 fp32 forward kept under the default answered HIGHEST with a refused tcgen05 config)."""
    from dew.nn.kernels.templates import attention as template, attention_mosaic, base

    spans = template.spans(512, 512, 1, causal=True)
    arrays = [jnp.zeros((1, 512, heads, 128), jnp.float32) for heads in (4, 2, 2)]
    with generation.assumed("sm100"), verdict_store.verdicts_kept_in(str(tmp_path)):
        op, args = attention_mosaic._forward_call(*arrays, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba, target = op.bind(*args, residuals=template.Kept.NONE, interpret=False), generation.gpu_target()
        with jax.default_matmul_precision("highest"):
            exact = type(op).derived.__wrapped__(op, ba, target)
        with jax.default_matmul_precision("default"):
            kept = op.derived(ba, target)
        # A start after: nothing this process holds of the store or its derivations.
        base._DERIVED.clear()
        verdict_store._RECORDS.clear()
        with jax.default_matmul_precision("highest"):
            again = op.derived(ba, target)
    assert kept != exact, "the precision decides nothing here: the premise fails"
    assert again == exact, (again, exact)


def test_a_launch_record_holds_no_tracer_of_the_trace_it_records():
    """A launch recorded as it traces within an inner trace of the record's block (`tuning.seen`, as a marked
    span's jit traces within its caller's record, `dew.algebra.fusion.recorded`) holds its operands' shapes:
    the record held the inner trace's tracers past that trace's end, which `jax.checking_leaks` reports, so
    no kernel-cache leak witness ran within a session's record."""
    from dew.nn import norms

    def normed(x, scale):
        return norms.rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False, scale_after_cast=False,
                                    fp32_statistics=True, implementation="pallas")

    x, scale = jax.ShapeDtypeStruct((1024, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512,), jnp.float32)
    with generation.assumed("sm90"), tuning.seen() as launches, jax.checking_leaks():
        jax.eval_shape(jax.jit(normed), x, scale)
    assert launches, "no launch recorded: the premise fails"


def test_a_paired_products_pullback_through_an_entrywise_prologue_records_no_tracer():
    """A dense paired product of rows an entrywise prologue scales, differentiated within a launch record
    (`tuning.seen`): its rows' cotangent forms in the epilogue of its cotangents' products, the paired one's
    added (`gemm._prologue_pulled`'s `prior`), whose hook held that traced sum past its trace where it read
    only whether one was given, which `jax.checking_leaks` reports."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.templates.hooks import Hook, Side

    def scaled(rows, scale):
        return rows * scale

    def loss(rows, gate, up, scale):
        first, second = gemm.gemm(rows, gate, prologue=Hook(scaled, (Side(scale, ("depth",)),)), paired=up,
                                  out_dtype=jnp.float32, out_dtypes=(jnp.float32,) * 2)
        return jnp.sum(first * second)

    bf16 = jnp.bfloat16
    shapes = (jax.ShapeDtypeStruct((256, 512), bf16), jax.ShapeDtypeStruct((512, 256), bf16),
              jax.ShapeDtypeStruct((512, 256), bf16), jax.ShapeDtypeStruct((512,), bf16))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches,
          jax.checking_leaks()):
        jax.eval_shape(jax.jit(jax.grad(loss, argnums=(0, 3))), *shapes)
    assert any(each.arguments.arguments.get("trans_rhs") and each.arguments.arguments["hooks"].epilogue
               is not None for each in launches), "no operand's pullback launched: the premise fails"


def test_a_recording_a_cached_trace_keys_on_keeps_none_of_its_records_past_its_block():
    """The launches and routes a block recorded are the caller's alone once it ends: a function traced within
    it, whose trace JAX's cache keeps for as long as that function lives keyed on the block's collections,
    holds none of them, where each record (an op and its bound operands) lived as long as the function."""
    import gc
    import weakref

    class Record:
        pass

    @jax.jit
    def traced(x):
        return x + 1

    records = Record(), Record()
    kept = [weakref.ref(record) for record in records]
    with tuning.seen() as launches, generation.routes(alone=True) as routes:
        launches.append(records[0])
        routes.append(records[1])
        traced(jnp.ones(3))
    del launches, routes, records
    gc.collect()
    assert [ref() for ref in kept] == [None, None]


def test_a_candidate_whose_block_no_multiprocessor_launches_is_named_before_it_runs():
    """A candidate's kernel whose block a GPU's multiprocessor launches none of is named before it runs: its
    registers, in the allocator's steps, times its threads past a block's (255 a thread at 512 threads), or
    its threads past a block's (2048). The driver refuses such a launch with an error XLA passes on as its
    text alone. A kernel within a block's (128 a thread at 512 threads, the block's 65,536 whole) and one
    whose threads no binary states are not named."""
    made = [assembled.Binary("wide", None, 255, 0, "triton", threads=512),
            assembled.Binary("many", None, 32, 0, "triton", threads=2048),
            assembled.Binary("fits", None, 128, 0, "triton", threads=512),
            assembled.Binary("unstated", None, 255, 0, "triton")]
    assert tuning_run.past_block(made, generation.gpu_target("sm90").multiprocessor) == ["wide", "many"]


@pytest.mark.parametrize("admitted", [True, False], ids=["admitted", "unadmitted"])
def test_a_calibrated_sweep_keeps_normalized_derived_baseline(admitted):
    """A calibrated sweep shortlist (`_shortlist`) whose op normalizes `heuristics_config` via
    `op.tuning_config` (as Mosaic attention strips `Tiles.mode`) and derives distinct baselines across
    placements: keeps `admission.derived` when admitted (distinct from live rederivation) and keeps the
    recorded placement's normalized heuristic when unadmitted (distinct from ambient), even when calibrated
    prices rank the expected baseline last (row 17820)."""
    from dew.nn.kernels import tuning_evidence

    @dataclasses.dataclass(frozen=True)
    class _TaggedConfig(norm_swiglu.RowsConfig):
        mode: str | None = None

    class _NormalizedOp(norm_swiglu.RmsForward):
        def _get_heuristics_config(self, ba):
            base = super()._get_heuristics_config(ba)
            rows = base.rows * 2 if generation.gpu_target().multiprocessors == 76 else base.rows
            return _TaggedConfig(rows, base.warps, mode="derived")

        def variants(self, ba):
            base = super()._get_heuristics_config(ba)
            return tuple(_TaggedConfig(r, base.warps, mode="derived" if r == base.rows else None)
                         for r in (base.rows, base.rows * 2, base.rows * 4, base.rows * 8,
                                   base.rows * 16, base.rows * 32))

        def tuning_config(self, config):
            return dataclasses.replace(config, mode=None) if isinstance(config, _TaggedConfig) else config

    catalog, own = _rtx_4080_placements()
    _, raw_call = _facted_calls(catalog, own)
    norm, own_ba = raw_call.keyed, raw_call.arguments
    fields = {f.name: getattr(norm.op, f.name) for f in dataclasses.fields(norm.op) if f.init}
    op = _NormalizedOp(**fields)
    keyed = tokamax.BoundArguments(op, norm.arguments)
    with tuning_run._placed_in(catalog):
        ambient_norm = op.tuning_config(tuning_run._live_bucket(op, keyed).heuristics_config)
    with tuning_run._placed_in(own):
        bucket = tuning_run._live_bucket(op, keyed)
        derived_raw = bucket.heuristics_config
        own_norm = op.tuning_config(derived_raw)
        configs = sorted(bucket.autotuning_configs, key=lambda c: c.rows)
    admitted_norm = next(c for c in configs if c not in (ambient_norm, own_norm))
    assert derived_raw != own_norm and own_norm != ambient_norm and own_norm in configs
    expected = admitted_norm if admitted else own_norm
    admission = (tuning_evidence.Admission({c: f"digest-{i}" for i, c in enumerate(configs)}, admitted_norm)
                 if admitted else None)
    call = tuning.Observed(op, keyed, None, tokamax.BoundArguments(op, own_ba.arguments), admission, own)
    space = tuning_run._space(op, keyed, [call])

    kind = "derived-baseline-gpu"
    family = op.resolved_calibration_family
    # Price expected baseline dearest (3.0x) so only explicit derived-baseline retention keeps it.
    priced_by_config = {
        c: tuning_run._Priced(p := (3.0 if c == expected else 1.0 + 0.01 * i), p, 0.0)
        for i, c in enumerate(space)
    }
    cal_rows = [(kind, family, 1.0, 1.0 + 0.05 * (k % 3 - 1)) for k in range(tuning_run.CALIBRATED)]
    try:
        tuning_run._calibration(kind).measured(cal_rows)
        with tuning_run._placed_in(catalog):
            ranked, wanted = tuning_run._shortlist(
                op, keyed, space, priced_by_config, admission=admission, placed=own, kind=kind, family=family)
    finally:
        for ignored in (False, True):
            tuning_run._CALIBRATIONS.pop((kind, ignored), None)
    assert expected in ranked[:wanted], (expected, ranked, wanted)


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
    """H100 `recurrence.MOSAIC` `(specs, fill, tiles)` fixture shared by sweep pricing tests."""
    from test_recurrence_mosaic import resource_operands

    from dew.nn import programs
    from dew.nn.kernels.templates.recurrence import template as recurrence

    def described(leaf) -> bool:
        return isinstance(leaf, jax.ShapeDtypeStruct)

    bound = recurrence.MOSAIC.bind(*resource_operands("qwen3.5-27b-gdn", jnp.bfloat16, 1, 256), None,
                                   bound=1.0)
    specs, fill = programs.holes((bound.args, bound.kwargs), described, is_leaf=described)
    return recurrence.MOSAIC, specs, fill, recurrence.MOSAIC.derived(bound, generation.gpu_target())


@lowers("sm90")
def test_a_sweep_prices_a_pulled_launch_by_the_program_it_times():
    """A pulled launch's price in a sweep (`_timed`, `_priced`) is that of the program the sweep times, its
    forward and pullback together (`report.reversed_run`): a gated delta net's recurrence at its derived tiles
    on a compile-only H100 prices dearer pulled than its forward alone, by its backward walks' (row 17604)."""
    with generation.assumed("sm90"):
        mosaic_op, specs, fill, tiles = _mosaic_recurrence_replay()
        alone, pulled = (tuning_run._priced(tuning_run._timed(op, fill, tiles, None), specs)
                         for op in (mosaic_op, dataclasses.replace(mosaic_op, pulled=True)))
    assert alone is not None and pulled is not None and pulled.seconds > alone.seconds, (alone, pulled)


@lowers("sm90")
def test_sweep_pricing_includes_xla_padding_and_excludes_unpriceable_replays_from_calibration():
    """`tuning_run._priced` accounts for candidate-dependent XLA padding/casts via `programs.flattened` +
    `algebra.program.priced` (row 17848): pricing padded replays strictly above plain launches, matching
    `jax.jit`-wrapped pad+cast identically to inline pad+cast, charging an inner padded tensor when it also
    escapes, returning `None` on unpriceable XLA work (`gather`), and versioning `priced_seconds` so legacy
    unversioned pick-store records do not enter calibration."""
    with generation.assumed("sm90"):
        mosaic_op, specs, fill, tiles = _mosaic_recurrence_replay()
        plain = tuning_run._timed(mosaic_op, fill, tiles, None)
        assert plain is not None

        def padded(*arrays):
            o, h = plain(*arrays)
            return jnp.pad(o, ((0, 0), (0, 256), (0, 0), (0, 0))), h

        def inline_pad_cast(*arrays):
            o, h = plain(*arrays)
            return jnp.pad(o, ((0, 0), (0, 256), (0, 0), (0, 0))).astype(jnp.float32), h

        @jax.jit
        def jit_pad(y):
            return jnp.pad(y, ((0, 0), (0, 256), (0, 0), (0, 0)))

        def wrapped_pad_cast(*arrays):
            o, h = plain(*arrays)
            return jit_pad(o).astype(jnp.float32), h

        def escaping_pad_and_cast(*arrays):
            o, h = plain(*arrays)
            y = jit_pad(o)
            return y, y.astype(jnp.float32), h

        def unpriceable(*arrays):
            o, h = plain(*arrays)
            return o[:, jnp.arange(256)], h

        p_plain = tuning_run._priced(plain, specs)
        p_padded = tuning_run._priced(padded, specs)
        p_inline = tuning_run._priced(inline_pad_cast, specs)
        p_wrapped = tuning_run._priced(wrapped_pad_cast, specs)
        p_both = tuning_run._priced(escaping_pad_and_cast, specs)
        p_unpriceable = tuning_run._priced(unpriceable, specs)
    assert p_plain is not None and p_padded is not None and p_padded.seconds > p_plain.seconds, (
        p_plain, p_padded)
    assert p_inline is not None and p_wrapped is not None and p_wrapped.seconds == p_inline.seconds, (
        p_inline, p_wrapped)
    assert p_both is not None and p_both.seconds > p_wrapped.seconds, (p_both, p_wrapped)
    assert p_unpriceable is None, p_unpriceable
    legacy = tokamax.BenchmarkData(
        evaluation_times_ms=(0.1,), compile_time_ms=1.0, lower_time_ms=1.0,
        metadata={"priced_seconds": p_padded.seconds})
    missing_code = tokamax.BenchmarkData(
        evaluation_times_ms=(0.1,), compile_time_ms=1.0, lower_time_ms=1.0,
        metadata={"priced_seconds": p_plain.seconds, "price_version": tuning_run.PRICE_VERSION})
    current = tokamax.BenchmarkData(
        evaluation_times_ms=(0.1,), compile_time_ms=1.0, lower_time_ms=1.0,
        metadata={"priced_seconds": p_plain.seconds, "price_version": tuning_run.PRICE_VERSION,
                  "calibration_code": "code-v1"})
    assert tuning_run._measured_row("H100", "rows", legacy, expected_code="code-v1") is None
    assert tuning_run._measured_row("H100", "rows", missing_code, expected_code="code-v1") is None
    assert tuning_run._measured_row("H100", "rows", current, expected_code="code-v1") is not None

    # A CUDA replay through `xla_products.dispatched` (`platform_dependent` `cond_p`) resolves its known
    # arm once for both native launch discovery and XLA segment pricing; a replay whose schedule reports
    # nonzero unpriced work (`erf_inv` -> `Work.unpriced_operations`) returns None instead of a partial price.
    from dew.nn.kernels import gemm

    g_specs = (jax.ShapeDtypeStruct((256, 128), jnp.bfloat16), jax.ShapeDtypeStruct((128, 128), jnp.bfloat16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        p_gemm = tuning_run._priced(lambda a, b: gemm.gemm(a, b, out_dtype=jnp.bfloat16), g_specs)
        p_gemm_pad = tuning_run._priced(
            lambda a, b: jnp.pad(gemm.gemm(a, b, out_dtype=jnp.bfloat16), ((0, 128), (0, 0))), g_specs)
    assert p_gemm is not None and p_gemm_pad is not None and p_gemm_pad.seconds > p_gemm.seconds, (
        p_gemm, p_gemm_pad)

    def unpriced_schedule_xla(a, b):
        return jax.lax.erf_inv(gemm.gemm(a, b, out_dtype=jnp.bfloat16).astype(jnp.float32))

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"):
        p_b200_plain = tuning_run._priced(lambda a, b: gemm.gemm(a, b, out_dtype=jnp.bfloat16), g_specs)
        p_b200_unpriced = tuning_run._priced(unpriced_schedule_xla, g_specs)
    assert p_b200_plain is not None and p_b200_unpriced is None, (p_b200_plain, p_b200_unpriced)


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


def _trace_native_gemm(m: int, k: int, n: int):
    """Trace a direct `MosaicGmm` launch on `sm100` without high-level wrapper XLA ops."""
    from dew.nn import programs
    from dew.nn.kernels import gemm, grouped_mosaic

    a = jax.ShapeDtypeStruct((m, k), jnp.bfloat16)
    b = jax.ShapeDtypeStruct((k, n), jnp.bfloat16)
    with tuning.seen() as seen_ops:
        jax.eval_shape(lambda x, y: gemm.gemm(x, y, out_dtype=jnp.bfloat16), a, b)
    op, ba = seen_ops[0].launch
    assert isinstance(op, grouped_mosaic.MosaicGmm)
    tiles = op.derived(ba, generation.gpu_target())
    assert tiles is not None
    specs, fill = programs.holes(
        (ba.args, ba.kwargs),
        lambda leaf: isinstance(leaf, jax.ShapeDtypeStruct),
        is_leaf=lambda leaf: isinstance(leaf, jax.ShapeDtypeStruct),
    )
    timed = tuning_run._timed(op, fill, tiles, None)
    assert timed is not None
    return timed, specs, ba


def _distinct_cluster_rows(gpu: str, center, count: int, *, family: str = "gemm") -> list:
    """Build `count` distinct feature-bearing rows spanning a local neighborhood around `center`
    (containing `center.features` inside its coordinate bounding box) with two residual regimes so
    local GBDT learns real splits without covering distant shapes."""
    rows = []
    half = count // 2
    for idx in range(count):
        scale = 1.35 if idx < half else 0.85
        feats = list(center.features)
        feats[0] = feats[0] + (idx - half) * 1.0e-3
        rows.append((gpu, family, center.seconds, center.seconds * scale, tuple(feats)))
    return rows


def _assert_stored_rows_provenance(tmp_path, monkeypatch, ba, p_native, p_padded) -> None:
    """Persisted picks with stale or missing `calibration_code` (or XLA replay overhead) remain
    readable via `pick_store._stored_picks`, while `tuning_run._stored_rows` admits only matching
    pure-native rows."""
    import types

    from dew import _builds, _cache
    from dew.nn.kernels import pick_store
    from dew.nn.kernels.templates import assemblers

    op_code = tuning_run._calibration_code(ba.op)
    assert op_code is not None
    fake_run = [[types.SimpleNamespace(name="k", milliseconds=p_native.seconds * 1.2e3)]]
    with generation.assumed("sm100"):
        configs = list(ba.autotuning_configs)[:4]
        assert len(configs) == 4
        bm_ok = tuning_run._benchmarks(
            {configs[0]: (fake_run, 1.0, 2.0), configs[3]: (fake_run, 1.0, 2.0)}, {},
            {configs[0]: p_native, configs[3]: p_padded}, calibration_code=op_code,
        )
        bm_stale = tuning_run._benchmarks(
            {configs[1]: (fake_run, 1.0, 2.0)}, {}, {configs[1]: p_native}, calibration_code="0" * 64,
        )
        bm_missing = tuning_run._benchmarks(
            {configs[2]: (fake_run, 1.0, 2.0)}, {}, {configs[2]: p_native}, calibration_code=None,
        )
        timings = tuning.Timings({
            configs[0]: bm_ok[configs[0]],
            configs[1]: bm_stale[configs[1]],
            configs[2]: bm_missing[configs[2]],
            configs[3]: bm_ok[configs[3]],
        })
        picks_path = tmp_path / "picks.json"
        picks_path.write_text(pick_store.dumps_picks("NVIDIA B200", [(ba, timings)]))
        with monkeypatch.context() as mp:
            mp.setattr(_cache, "keeps_picks", lambda: True)
            mp.setattr(_cache, "kernel_picks_path", lambda _kind: str(picks_path))
            stored = pick_store._stored_picks("NVIDIA B200")
            assert len(stored) == 1 and len(next(iter(stored.values())).values()) == 1
            [read_timings] = next(iter(stored.values())).values()
            assert len(read_timings) == 4
            rows = tuning_run._stored_rows("NVIDIA B200")
            assert len(rows) == 1 and len(rows[0]) == 7 and rows[0][0] == "b200"
            assert rows[0][6] == tuning_run._sweep_group_id(ba)

            # Switching compiler installation or GPU assembler build keeps picks readable while excluding
            # prior binary timings from calibration (`18864`).
            mp.setattr(_builds, "installation", lambda: "alt-jaxlib-cuda-build")
            assert tuning_run._calibration_code(ba.op) != op_code
            assert len(pick_store._stored_picks("NVIDIA B200")) == 1
            assert tuning_run._stored_rows("NVIDIA B200") == []

        with monkeypatch.context() as mp:
            mp.setattr(_cache, "keeps_picks", lambda: True)
            mp.setattr(_cache, "kernel_picks_path", lambda _kind: str(picks_path))
            mp.setattr(jax, "default_backend", lambda: "gpu")
            mp.setattr(assemblers, "named", lambda _kinds: [("ptxas", "build-v1")])
            gpu_code_v1 = tuning_run._calibration_code(ba.op)
            assert gpu_code_v1 is not None and gpu_code_v1 != op_code
            mp.setattr(assemblers, "named", lambda _kinds: [("ptxas", "build-v2")])
            gpu_code_v2 = tuning_run._calibration_code(ba.op)
            assert gpu_code_v2 is not None and gpu_code_v2 != gpu_code_v1
            assert tuning_run._stored_rows("NVIDIA B200") == []
            mp.setattr(assemblers, "named", lambda _kinds: None)
            assert tuning_run._calibration_code(ba.op) is None
            assert tuning_run._stored_rows("NVIDIA B200") == []

    _assert_unsealed_sweep_and_tpu_provenance(
        tmp_path, monkeypatch, ba, configs, picks_path, p_native, p_padded,
    )


def _assert_unsealed_sweep_and_tpu_provenance(
    tmp_path, monkeypatch, ba, configs, picks_path, p_native, p_padded,
) -> None:
    """An unsealed build (`_builds.installation() is None`) skips persisted replay while `_measured` still
    feeds freshly timed pure-native rows into the live in-process `_Calibration`, and replacing
    `TPU_LIBRARY_PATH` changes `_calibration_code` via `_builds.tpu_compiler_identity`."""
    import types

    from dew import _builds, _cache
    from dew.telemetry import benchmark

    class _FakeTimer:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def behind(self, _exe, _flush, _arrays):
            return [types.SimpleNamespace(name="k", milliseconds=p_native.seconds * 1.2e3)]

    saved_calibrations = dict(tuning_run._CALIBRATIONS)
    try:
        with generation.assumed("sm100"), monkeypatch.context() as mp:
            mp.setattr(_cache, "keeps_picks", lambda: True)
            mp.setattr(_cache, "kernel_picks_path", lambda _kind: str(picks_path))
            mp.setattr(_builds, "installation", lambda: None)
            mp.setattr(tuning_run, "materialized", lambda _op, _ba: ((), lambda *_: None))
            mp.setattr(tuning_run, "_space", lambda *_: [configs[0], configs[3]])
            mp.setattr(
                tuning_run, "_priced",
                lambda timed_fn, _specs: p_native if timed_fn == configs[0] else p_padded,
            )
            mp.setattr(tuning_run, "_timed", lambda _op, _fill, cfg, _replays: cfg)
            mp.setattr(tuning_run, "_shortlist", lambda *_, **__: ([configs[0], configs[3]], 2))
            mp.setattr(
                tuning_run, "_swept",
                lambda _op, _ba, _calls, _att, _r, _w, measure: measure({
                    configs[0]: ("exe", 1.0, 2.0), configs[3]: ("exe", 1.0, 2.0),
                }),
            )
            mp.setattr(
                tuning_run, "get_default_device",
                lambda: types.SimpleNamespace(platform="cpu", device_kind="NVIDIA B200"),
            )
            mp.setattr(benchmark, "eviction", lambda: None)
            mp.setattr(benchmark, "device_time", _FakeTimer)
            tuning_run._CALIBRATIONS.clear()
            assert tuning_run._calibration_code(ba.op) is None
            assert tuning_run._stored_rows("NVIDIA B200") == []
            swept = tuning_run._measured(ba.op, ba)
            assert swept[configs[0]].metadata.get("calibration_code") is None
            assert tuning_run._calibration("NVIDIA B200").counted("gemm") == 1
    finally:
        tuning_run._CALIBRATIONS.clear()
        tuning_run._CALIBRATIONS.update(saved_calibrations)

    _assert_tpu_provenance(tmp_path, monkeypatch, ba, configs, p_native)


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
from test_tuning import _trace_native_gemm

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

with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"):
    timed_small, small_specs, ba = _trace_native_gemm(256, 128, 128)
    p_native = tuning_run._priced(timed_small, small_specs)
    cfg = list(ba.autotuning_configs)[0]
ident = _builds.tpu_compiler_identity()
code = tuning_run._calibration_code(ba.op)
assert ident is not None and ident.startswith("tpu-loaded:"), f"unexpected ident: {ident!r}"
assert code is not None, f"unexpected code: {code!r}"
if mode == "write":
    fake_run = [[types.SimpleNamespace(name="k", milliseconds=p_native.seconds * 1.2e3)]]
    with generation.assumed("sm100"):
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


def _assert_tpu_provenance(tmp_path, monkeypatch, ba, configs, p_native) -> None:
    """Verify configured in-place TPU library invalidation and real isolated-process PJRT registration,
    in-memory ELF build-id sealing, and persisted calibration rejection across builds sharing
    `platform_version`."""
    import json
    import os
    import shutil
    import subprocess
    import sys
    import types

    from jaxlib import xla_client

    from dew import _cache

    tpu_lib = tmp_path / "libtpu.so"
    tpu_lib.write_bytes(b"libtpu-build-v1")
    tpu_picks = tmp_path / "tpu_picks.json"
    fake_run = [[types.SimpleNamespace(name="k", milliseconds=p_native.seconds * 1.2e3)]]
    with monkeypatch.context() as mp:
        mp.setattr(_cache, "keeps_picks", lambda: True)
        mp.setattr(_cache, "kernel_picks_path", lambda _kind: str(tpu_picks))
        mp.setattr(jax, "default_backend", lambda: "tpu")
        mp.setattr(xla_client, "pjrt_plugin_loaded", lambda _name: False)
        mp.setenv("TPU_LIBRARY_PATH", str(tpu_lib))
        tpu_code_v1 = tuning_run._calibration_code(ba.op)
        assert tpu_code_v1 is not None
        with generation.assumed("sm100"):
            bm_tpu = tuning_run._benchmarks(
                {configs[0]: (fake_run, 1.0, 2.0)}, {}, {configs[0]: p_native}, calibration_code=tpu_code_v1,
            )
            tpu_picks.write_text(pick_store.dumps_picks("TPU v5e", [(ba, tuning.Timings(bm_tpu))]))
        assert len(tuning_run._stored_rows("TPU v5e")) == 1

        # Replacing bytes in place at the same path invalidates calibration while keeping picks readable.
        tpu_lib.write_bytes(b"libtpu-build-v2-changed")
        tpu_code_v2 = tuning_run._calibration_code(ba.op)
        assert tpu_code_v2 is not None and tpu_code_v2 != tpu_code_v1
        assert len(pick_store._stored_picks("TPU v5e")) == 1
        assert tuning_run._stored_rows("TPU v5e") == []

        # A disappearing configured file is unsealable (`None`), never fatal to a measured sweep.
        tpu_lib.unlink()
        assert tuning_run._calibration_code(ba.op) is None

    # Exercise real PJRT plugin loading and `register_plugin(..., build=...)` in isolated processes.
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

    # Shared ELF note decoder agrees with tools/armada/natives.build_id and respects 8-byte alignment.
    import importlib.util
    import struct

    from dew import _builds

    natives_path = os.path.join(os.path.dirname(tests_dir), "tools", "armada", "natives.py")
    spec = importlib.util.spec_from_file_location("armada_natives_probe", natives_path)
    assert spec is not None and spec.loader is not None
    natives_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(natives_mod)
    assert f"elf={natives_mod.build_id(tpu_b)}" in str(res_b["ident"])
    # ELF gABI 7.6 8-byte alignment: preceding 5-byte name note (12+5 -> pad to 24, desc 3 -> pad to 32)
    # followed by GNU\0 note (offset 32: 12+4=16 already 8-byte aligned -> descriptor directly at +16).
    other_note = struct.pack("<III", 5, 3, 1) + b"TEST\x00" + b"\x00" * 7 + b"abc" + b"\x00" * 5
    gnu_note = struct.pack("<III", 4, 4, 3) + b"GNU\x00" + b"\xde\xad\xbe\xef" + b"\x00" * 4
    assert _builds.gnu_build_id_from_notes(other_note + gnu_note, align=8) == "deadbeef"


def _assert_local_takeover_and_support(cal, shipped, p_native, p_large) -> None:
    """Verify shipped B300 GEMM and B200 rows coverage, native splitless-GBDT rejection, per-candidate
    local support vs shipped fallback on B200, and distinct-feature gating on unshipped B300 recurrence."""
    assert shipped.gbdt_active_for(sku="b300", family="gemm")
    assert shipped.gbdt_active_for(sku="b200", family="rows")
    assert not shipped.gbdt_active_for(sku="b300", family="recurrence")

    # 1. Native splitless-GBDT rejection on both fit (`b300/recurrence` 8 identical rows) and legacy restore.
    b300_splitless = tuning_run._Calibration(
        [("NVIDIA B300 SXM6 AC", "recurrence", p_native.seconds, p_native.seconds * 1.2, p_native.features)]
        * tuning_run.CALIBRATED,
        baseline=shipped,
    )
    res_splitless = b300_splitless.calibrator_for("b300", "recurrence", features=p_native.features)
    assert res_splitless is not None and res_splitless[1] is False and not res_splitless[0].has_gbdt

    splitless_dict = shipped.to_dict()
    splitless_dict["gbdt"] = {
        **splitless_dict["gbdt"],
        "members": [{"base_score": 0.0, "trees": [[(0, 0, 0, 0.0)]]}],
    }
    restored_splitless = type(shipped).from_dict(splitless_dict)
    assert not restored_splitless.has_gbdt
    assert not restored_splitless.gbdt_active_for(sku="b200", family="gemm")

    # 2. Unshipped B300 recurrence with 2 repeated shapes learns a real split, yet stays on Layer 1.
    b300_kind = "NVIDIA B300 SXM6 AC"
    b300_rep = tuning_run._Calibration(
        [
            *[(b300_kind, "recurrence", p_native.seconds, p_native.seconds * 1.8, p_native.features)] * 12,
            *[(b300_kind, "recurrence", p_large.seconds, p_large.seconds * 0.5, p_large.features)] * 12,
        ],
        baseline=shipped,
    )
    assert b300_rep.fitted().gbdt_active_for(sku="b300", family="recurrence")
    res_b300_rep = b300_rep.calibrator_for("b300", "recurrence", features=p_native.features)
    assert res_b300_rep is not None and res_b300_rep[1] is False
    probe_s = 1.0e-4
    ranked_b300_rep, _ = tuning_run._ranked(
        ["a", "b"],
        {
            "a": tuning_run._Priced(probe_s, probe_s, 0.0, p_native.features),
            "b": tuning_run._Priced(probe_s * 1.05, probe_s * 1.05, 0.0, p_large.features),
        },
        "a", b300_rep, "NVIDIA B300 SXM6 AC", "recurrence",
    )
    assert ranked_b300_rep[0] == "a", ranked_b300_rep

    # 3. Unshipped B300 recurrence with 24 distinct rows around `p_native`: L2 in-support, L1 outside.
    b300_cal = tuning_run._Calibration(
        _distinct_cluster_rows("NVIDIA B300 SXM6 AC", p_native, 24, family="recurrence"), baseline=shipped,
    )
    b300_in = b300_cal.calibrator_for("b300", "recurrence", features=p_native.features)
    b300_out = b300_cal.calibrator_for("b300", "recurrence", features=p_large.features)
    assert b300_in is not None and b300_in[0] is not shipped and b300_in[1] is True
    assert b300_out is not None and b300_out[0] is b300_in[0] and b300_out[1] is False

    # 4. B200 takeover: featureless, under-covered, and 2-shape repeated stay shipped; full distinct local
    #    cluster uses local L2 ONLY in-support and retains shipped L2 for uncovered shapes in the same sweep.
    cal.measured([("NVIDIA B200", "gemm", p_native.seconds, p_native.seconds * 1.1)] * tuning_run.CALIBRATED)
    assert cal.calibrator_for("b200", "gemm", features=p_native.features) == (shipped, True)
    shipped_n = shipped.feature_cell_counts[("b200", "gemm")]
    cal_under = tuning_run._Calibration(
        _distinct_cluster_rows("NVIDIA B200", p_native, 24), baseline=shipped,
    )
    assert cal_under.fitted().gbdt_active_for(sku="b200", family="gemm")
    assert cal_under.calibrator_for("b200", "gemm", features=p_native.features) == (shipped, True)

    half = (shipped_n + 1) // 2
    cal_rep = tuning_run._Calibration(
        [
            *[("NVIDIA B200", "gemm", p_native.seconds, p_native.seconds * 1.35, p_native.features)] * half,
            *[("NVIDIA B200", "gemm", p_large.seconds, p_large.seconds * 0.85, p_large.features)] * half,
        ],
        baseline=shipped,
    )
    assert cal_rep.fitted().gbdt_active_for(sku="b200", family="gemm")
    assert cal_rep.calibrator_for("b200", "gemm", features=p_native.features) == (shipped, True)

    cal_cluster = tuning_run._Calibration(
        _distinct_cluster_rows("NVIDIA B200", p_native, shipped_n), baseline=shipped,
    )
    in_sup = cal_cluster.calibrator_for("b200", "gemm", features=p_native.features)
    out_sup = cal_cluster.calibrator_for("b200", "gemm", features=p_large.features)
    assert in_sup is not None and in_sup[0] is not shipped and in_sup[1] is True
    assert out_sup == (shipped, True)
    assert cal_cluster.calibrator_for("b200", "recurrence", features=p_native.features) == (shipped, True)

    # Single sweep containing BOTH an in-support candidate and an out-of-support candidate uses local L2
    # for the covered shape and shipped L2 for the uncovered shape.
    local_mu = in_sup[0].predict(probe_s, sku="b200", family="gemm", features=p_native.features).mu_seconds
    shipped_out_mu = shipped.predict(probe_s, sku="b200", family="gemm", features=p_large.features).mu_seconds
    ranked_mixed, _ = tuning_run._ranked(
        ["covered", "uncovered"],
        {
            "covered": tuning_run._Priced(probe_s, probe_s, 0.0, p_native.features),
            "uncovered": tuning_run._Priced(probe_s, probe_s, 0.0, p_large.features),
        },
        "covered", cal_cluster, "NVIDIA B200", "gemm",
    )
    expected_first = "covered" if local_mu < shipped_out_mu else "uncovered"
    assert ranked_mixed[0] == expected_first, (ranked_mixed, local_mu, shipped_out_mu)


def _assert_recurrence_selector_uses_layer2(monkeypatch, shipped) -> None:
    """Verify the production B200 recurrence selector (`Mosaic.derived`) chooses a different winning
    schedule with Layer 2 features vs Layer 1 alone (`features=None`) on packed Kimi KDA."""
    from test_recurrence_mosaic import resource_operands

    from dew._rime import facts
    from dew.nn.kernels.templates import base
    from dew.nn.kernels.templates.recurrence import template as recurrence

    def _l1_only_calibrated(target, family, launches, physics_seconds, *, sm_clock_mhz=None, profile=None):
        del launches, sm_clock_mhz, profile
        sku = facts.sku_for_device(facts._device_kind_of(target), pinned_only=True)
        if sku is None or not shipped.gbdt_active_for(sku=sku, family=family):
            return physics_seconds
        return shipped.predict(physics_seconds, sku=sku, family=family, features=None).mu_seconds

    with generation.assumed("sm100"), monkeypatch.context() as mp:
        mp.setattr(base.verdict_store, "stored_choice", lambda *_args, **_kw: None)
        target = generation.gpu_target()
        starts = jax.ShapeDtypeStruct((1, 32768), jnp.bool_)
        bound = recurrence.MOSAIC.bind(
            *resource_operands("kimi-linear-kda", jnp.bfloat16, 1, 32768),
            starts=starts, max_segments=64, bound=1.0, delta=True, rounded=True, decayed=True,
        )
        base._DERIVED.clear()
        tiles_l2 = recurrence.MOSAIC.derived(bound, target)
        mp.setattr(facts, "calibrated_seconds", _l1_only_calibrated)
        base._DERIVED.clear()
        tiles_l1 = recurrence.MOSAIC.derived(bound, target)
        base._DERIVED.clear()
    assert tiles_l2 is not None and tiles_l1 is not None and tiles_l2 != tiles_l1, (tiles_l2, tiles_l1)


def _assert_silicon_probe_lifecycle(shipped, b300_kind: str, tmp_path, monkeypatch) -> None:
    """Verify host-cached CUPTI micro-probe (`probe_node_silicon`), idle-clock validation (300 MHz on
    B300), clock-drift scale preservation, PCI-bus isolation, and zero global leakage into derivations."""
    import types

    from test_recurrence_mosaic import resource_operands

    from dew import _cache
    from dew._rime import facts
    from dew.nn.kernels import silicon_cal
    from dew.nn.kernels.templates import base as tpl_base
    from dew.nn.kernels.templates.recurrence import template as recurrence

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

    fake_gpu = types.SimpleNamespace(device_kind=b300_kind, platform="gpu", local_hardware_id=0)
    cache_file = tmp_path / "silicon" / "b300_node.json"
    b200 = generation.gpu_target("NVIDIA B200")
    launch = facts.launch_feature_input(facts.Work(flops=1e9), 1, 1, 4.0)
    before_cal_s = facts.calibrated_seconds(b300_kind, "gemm", [launch], 1.0e-4)
    with generation.assumed(b200):
        rec_args = resource_operands("kimi-linear-kda", jnp.bfloat16, 1, 512)
        rec_ba = recurrence.MOSAIC.bind(*rec_args, bound=1.0, delta=True, rounded=True, decayed=True)
        tpl_base._DERIVED.clear()
        before_kda = recurrence.MOSAIC.derived(rec_ba, b200)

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
        # Explicit `profile=` scales `calibrated_seconds`, while `profile=None` stays pure and global-free.
        assert facts.calibrated_seconds(b300_kind, "gemm", [launch], 1.0e-4) == before_cal_s
        assert facts.calibrated_seconds(b300_kind, "gemm", [launch], 1.0e-4, profile=probed) > before_cal_s
        with generation.assumed(b200):
            tpl_base._DERIVED.clear()
            assert recurrence.MOSAIC.derived(rec_ba, b200) == before_kda
        # Distinct PCI devices keep independent `_Calibration` and `NodeSiliconProfile` state.
        cal_a = tuning_run._calibration(b300_kind, bus_id="0000:01:00.0")
        cal_b = tuning_run._calibration(b300_kind, bus_id="0000:02:00.0")
        assert cal_a is not cal_b
        # Invalid idle 300 MHz clock (<0.25x B300 catalog) is discarded cleanly on both drift and CuptiHeld.
        cal_drift = tuning_run._Calibration([], baseline=shipped, profile=probed)
        kept = cal_drift.observe_clock(b300_kind, 300.0)
        assert kept == probed
        drifted = cal_drift.observe_clock(b300_kind, 1524.0)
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


def _assert_catalog_basis_no_double_scale(shipped, small_ba, b300_kind: str) -> None:
    """Verify local CUPTI measurements normalize onto catalog basis so a 0.5x device predicts ~200 us
    (never double-scaled toward 400 us) and reloaded timings predict ~100 us on a 1.0x device."""
    import math
    import types

    from dew._rime import facts

    comp_f = tuple(1.0 if i == 3 else (1.0 if i == 21 else 0.0) for i in range(23))
    half_b300 = facts.silicon_profile(b300_kind, sm_clock_mhz=1016.0)
    full_b300 = facts.silicon_profile(b300_kind)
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
        kind=b300_kind,
    )["cfg"]
    assert measured_bench.metadata["launch_count"] == 1
    saved_prof = measured_bench.metadata["silicon_profile"]
    assert isinstance(saved_prof, dict) and saved_prof["measured_clock_mhz"] == 1016.0, saved_prof
    row = tuning_run._native_calibration_row(b300_kind, "gemm", measured_bench, group_id="g0")
    assert row is not None and round(row[3] / 1.0e-4, 1) == 1.0, row
    # Pure CUPTI duration (DeviceTime.behind excludes gaps): 1 us at half clock -> 0.5 us work + 0.768 us gap.
    norm_1us = facts.normalize_measured_to_catalog(1.0e-6, half_b300, features=comp_f, launch_count=1)
    assert round(norm_1us * 1e6, 3) == round(0.5 + half_b300.spec_launch_gap_seconds * 1e6, 3), norm_1us
    # Stale persisted 2032 MHz profile is refined by valid 1016 MHz clock, while idle 300 MHz is rejected.
    stale_prof = tuning_run._profile_from_metadata(
        b300_kind, {"silicon_profile": full_b300.to_dict(), "sm_clock_after_mhz": 1016.0},
    )
    idle_prof = tuning_run._profile_from_metadata(
        b300_kind, {"silicon_profile": full_b300.to_dict(), "sm_clock_after_mhz": 300.0},
    )
    assert stale_prof is not None and stale_prof.clock_scale == 0.5
    assert idle_prof is not None and idle_prof.clock_scale == 1.0
    # Reclocking when one projected SM-clocked rate falls below Rime's floor preserves independent HBM
    # DRAM, launch gap, and sibling L2 scales instead of collapsing to a clock-only profile.
    dram_f = tuple(1.0 if i == 0 else (1.0 if i == 21 else 0.0) for i in range(23))
    custom_2032 = facts.NodeSiliconProfile.from_dict({
        **full_b300.to_dict(),
        "dram_scale": 0.5,
        "l2_scale": 0.8,
        "tensor_scale": 0.4,
        "launch_gap_seconds": 1.5e-6,
    })
    reclocked = facts.validated_silicon_profile(b300_kind, sm_clock_mhz=1016.0, base=custom_2032)
    assert reclocked is not None and reclocked.dram_scale == 0.5 and reclocked.l2_scale == 0.4
    assert reclocked.launch_gap_seconds == 1.5e-6 and reclocked.tensor_scale == 0.5
    dram_norm = facts.normalize_measured_to_catalog(2.0e-4, reclocked, features=dram_f, launch_count=1)
    assert round(dram_norm * 1e6, 3) == round(100.0 + reclocked.spec_launch_gap_seconds * 1e6, 3), dram_norm
    # Mixed idle (300 MHz) + active (2032 MHz) clocks filter idle spikes BEFORE median aggregation.
    cal_mixed = tuning_run._Calibration([], baseline=shipped, profile=full_b300)
    with generation.assumed("sm103"):
        tuning_run._record_measured_calibration(
            cal_mixed, b300_kind, "gemm", (), small_ba.op, small_ba, {}, {"c0": 300.0, "c1": 2032.0},
        )
    assert cal_mixed.profile is not None and cal_mixed.profile.measured_clock_mhz == 2032.0
    # Fit 12 normalized rows on the 0.5x device; predicting on 0.5x yields ~200 us, on 1.0x yields ~100 us.
    local_rows = [
        (b300_kind, "gemm", row[2], row[3], comp_f, None, f"g_{i}") for i in range(12)
    ]
    local_cal = tuning_run._Calibration(local_rows, baseline=shipped).fitted()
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


def _assert_measured_silicon_and_grouped_lambda(shipped, small_ba, b300_kind: str, monkeypatch) -> None:
    """Verify `_sweep_group_id` pulled separation, sweep-1 `_measured` silicon probing, catalog-basis
    normalization without double scaling, and grouped LambdaMART local refitting."""
    import types

    from test_recurrence_mosaic import resource_operands

    from dew._rime import facts
    from dew.nn.kernels import silicon_cal
    from dew.nn.kernels.templates.recurrence import template as recurrence
    from dew.telemetry import benchmark as benchmark_mod

    _assert_catalog_basis_no_double_scale(shipped, small_ba, b300_kind)
    dram_f = tuple(1.0 if i == 0 else (1.0 if i == 21 else 0.0) for i in range(23))
    comp_f = tuple(1.0 if i == 3 else (1.0 if i == 21 else 0.0) for i in range(23))
    with generation.assumed("sm100"):
        rec_starts = jax.ShapeDtypeStruct((1, 32768), jnp.bool_)
        rec_args = resource_operands("kimi-linear-kda", jnp.bfloat16, 1, 32768)
        rec_fwd = recurrence.MOSAIC.keyed(recurrence.MOSAIC.bind(
            *rec_args, starts=rec_starts, max_segments=64, bound=1.0, delta=True, rounded=True, decayed=True,
        ))
        rec_pulled_op = dataclasses.replace(recurrence.MOSAIC, pulled=True)
        rec_bwd = rec_pulled_op.keyed(rec_pulled_op.bind(
            *rec_args, starts=rec_starts, max_segments=64, bound=1.0, delta=True, rounded=True, decayed=True,
        ))
    assert tuning_run._sweep_group_id(rec_fwd) != tuning_run._sweep_group_id(rec_bwd)

    events: list[str] = []
    seen_ranked: list[tuple[list[object], facts.NodeSiliconProfile | None]] = []
    half_b300 = facts.silicon_profile(b300_kind, sm_clock_mhz=1016.0)
    assert half_b300 is not None and half_b300.clock_scale == 0.5
    probe_cal = tuning_run._Calibration([], baseline=shipped)
    fake_gpu = types.SimpleNamespace(device_kind=b300_kind, platform="gpu", local_hardware_id=0)

    def _spy_probe(_dev, **_kw):
        events.append("probe")
        return half_b300

    def _spy_swept(op, ba, calls, compiled, ranked, wanted, measure):
        del op, ba, calls, compiled, wanted, measure
        events.append("swept")
        seen_ranked.append((list(ranked), probe_cal.profile))

    price_by_cfg = {
        "comp": tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 1),
        "dram": tuning_run._Priced(1.2e-4, 1.2e-4, 0.0, dram_f, 1),
    }
    with generation.assumed("sm103"), monkeypatch.context() as mp:
        mp.delenv("NVGPU_LEAN_HOME", raising=False)
        mp.setattr(benchmark_mod, "eviction", lambda: jnp.zeros(0, jnp.float32))
        mp.setattr(
            tuning_run, "materialized",
            lambda _op, _ba: ([jnp.ones((2,), jnp.float32)], lambda x: (x, {})),
        )
        mp.setattr(tuning_run, "get_default_device", lambda: fake_gpu)
        mp.setattr(silicon_cal, "probe_node_silicon", _spy_probe)
        mp.setattr(tuning_run, "_clock_reader", lambda _dev: None)
        mp.setattr(tuning_run, "_calibration", lambda _kind, **_kw: probe_cal)
        mp.setattr(tuning_run, "_space", lambda *_args: ["comp", "dram"])
        mp.setattr(tuning_run, "_timed", lambda _op, _fill, cfg, _replays: cfg)
        mp.setattr(tuning_run, "_priced", lambda cfg, _specs: price_by_cfg[cfg])
        mp.setattr(
            tuning_run, "_live_bucket",
            lambda _op, _ba: types.SimpleNamespace(heuristics_config="comp"),
        )
        mp.setattr(tuning_run, "_swept", _spy_swept)
        tuning_run._measured(small_ba.op, small_ba)
    assert events == ["probe", "swept"] and len(seen_ranked) == 1
    assert seen_ranked[0][1] is not None and seen_ranked[0][1].clock_scale == 0.5
    assert seen_ranked[0][0][0] == "dram", seen_ranked

    grouped_rows = [
        (
            b300_kind, "gemm", 1.0e-4 * (1.0 + 0.02 * (i % 4)),
            1.0e-4 * (1.6 if i % 2 else 0.8),
            tuple(0.9 if (i % 2 and j == 13) else (0.1 if j == 13 else (1.0 if j == 21 else 0.0))
                  for j in range(23)),
            None, f"grp_{i // 4}",
        )
        for i in range(24)
    ]
    cal_grouped = tuning_run._Calibration(grouped_rows, baseline=shipped)
    assert cal_grouped.fitted().has_learned_splits and cal_grouped.fitted().gbdt_active_for("b300", "gemm")


def _assert_hooked_oracle_export_and_worker(
    b300_kind: str, tmp_path, monkeypatch,
) -> None:
    """Verify real hooked `MosaicForward(output_mod=...)` exports cleanly for `sm103` (`cuda`)
    without parent allocations or `pick_store` loss, and `_run_oracle_worker` compiles + warms a
    hooked candidate before reading `nvgpuLeanDeviceNs` and stripping `spec_launch_gap_seconds`."""
    import json

    import jax.export

    from dew._rime import facts
    from dew.nn.kernels import silicon_cal
    from dew.nn.kernels.templates import attention as attn_tpl, attention_mosaic

    def scale_out(o, gate):
        return o * (gate + jnp.float32(1.0))

    q = jax.ShapeDtypeStruct((1, 128, 4, 64), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((1, 128, 4, 64), jnp.bfloat16)
    spans = attn_tpl.spans(128, 128, 1, causal=True)
    hooks = attn_tpl.Hooks(output=attn_tpl.Hook(scale_out, (attn_tpl.Side(gate, attn_tpl.Kind.OUTPUT),)))
    with generation.assumed("sm103"):
        f_op, f_ba = attention_mosaic.bind_forward(
            q, q, q, spans, hooks, residuals=attn_tpl.Kept.NONE, in_key=False,
            scale=None, natural=False,
        )
        f_specs, f_fill = tuning_run._abstract_specs_and_fill(f_ba)
        f_cfg = f_op.derived(f_ba, generation.gpu_target())
        assert f_cfg is not None
        hooked_timed = tuning_run._timed(f_op, f_fill, f_cfg, None)
        assert hooked_timed is not None
        exported_gpu = silicon_cal._export_candidate(
            hooked_timed, f_specs, export_platforms=("cuda",), kind=b300_kind,
        )
    deserialized_gpu = jax.export.deserialize(bytearray(exported_gpu))
    assert len(deserialized_gpu.in_avals) == len(f_specs)
    assert deserialized_gpu.out_avals[0].shape == q.shape

    # Row 19103: worker uses `op.operands` via `_write_operand_recipe` (stripping unpicklable hooks)
    # so attention dynamic spans are filled across `[0, keys)` rather than zeroed to empty intervals.
    def attn_span_probe(q_a, k_a, v_a, start_a, end_a, q_id_a, kv_id_a):
        del q_a, k_a, v_a
        return jnp.sum(end_a - start_a) + jnp.sum(q_id_a) + jnp.sum(kv_id_a)

    span_specs = (
        jax.ShapeDtypeStruct((1, 8, 2, 16), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 12, 2, 16), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 12, 2, 16), jnp.bfloat16),
        jax.ShapeDtypeStruct((1, 8), jnp.int32),
        jax.ShapeDtypeStruct((1, 8), jnp.int32),
        jax.ShapeDtypeStruct((1, 8), jnp.int32),
        jax.ShapeDtypeStruct((1, 12), jnp.int32),
    )
    exported_cpu = silicon_cal._export_candidate(attn_span_probe, span_specs, export_platforms=("cpu",))
    prog_file = tmp_path / "hooked_cand.bin"
    prog_file.write_bytes(exported_cpu)
    recipe_path = silicon_cal._write_operand_recipe(f_op, tmp_path)
    assert recipe_path is not None
    spec_file = tmp_path / "hooked_spec.json"
    spec_file.write_text(json.dumps({
        "sku": "b300",
        "programs": [str(prog_file)],
        "launch_counts": [1],
        "op_pickle": str(recipe_path),
    }))
    cat_b300 = facts.NodeSiliconProfile.catalog("b300")
    step_ns = round((1.0e-4 + cat_b300.spec_launch_gap_seconds) * 1e9)
    ns_reads = iter((1_000_000, 1_000_000 + step_ns))
    worker_events: list[str] = []
    worker_outputs: list[int] = []
    orig_block = jax.block_until_ready

    def _spy_block(val):
        worker_events.append("exec")
        worker_outputs.append(int(val))
        return orig_block(val)

    def _read_ns() -> int:
        worker_events.append("ns")
        return next(ns_reads)

    with monkeypatch.context() as mp:
        mp.setattr(jax, "block_until_ready", _spy_block)
        worker_timings = silicon_cal._run_oracle_worker(spec_file, read_device_ns=_read_ns)
    assert worker_events == ["exec", "ns", "exec", "ns"], worker_events
    # 8 queries * (12 - 0) span length + 8 q_ids (1) + 12 kv_ids (1) = 116 (0 if spans were zeroed).
    assert worker_outputs == [116, 116], worker_outputs
    assert len(worker_timings) == 1
    assert worker_timings[0][1] == round(1.0e-4 * cat_b300.spec_clock_mhz * 1e6)


def _assert_distributed_oracle_agreement(monkeypatch) -> None:
    """Verify `tuning_run.oracle_enabled` agrees rank 0's eligibility across peers so multi-host runs
    never split across `_settle`'s collective."""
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


def _assert_oracle_timings_replaced_by_silicon(
    mp, reached, obs, admission, oracle_pick, target, target_kind: str
) -> None:
    """Row 19104: simulator timings in `_TIMINGS`/cache must never satisfy a native `measure=True`
    sweep on an attached GPU; physical silicon measurement runs and replaces them."""
    silicon_calls: list[object] = []
    stored_batches: list[dict] = []
    phys_cfg = next(c for c in admission.programs if c != oracle_pick)

    def _silicon_measure(_op, _ba, _calls):
        silicon_calls.append(phys_cfg)
        return tuning_run.Timings({
            phys_cfg: tokamax.BenchmarkData(
                compile_time_ms=0.0,
                lower_time_ms=0.0,
                metadata={"program": admission.programs[phys_cfg]},
                evaluation_times_ms=(0.05,),
            ),
        })

    mp.setattr(tuning_run, "_chosen_for", lambda _p, _t: True)
    live_measurer = tuning_run.Measurer(
        target_kind, target, _silicon_measure, lambda _k, batch: stored_batches.append(dict(batch)),
    )
    tuning_run._settle(reached, measurer=live_measurer)
    assert silicon_calls == [phys_cfg] and len(stored_batches) == 1
    ident, lkey = tuning_run._launch_key(obs.keyed)
    held = tuning_run._TIMINGS[(ident, target_kind)][lkey]
    assert phys_cfg in held and oracle_pick not in held
    assert "oracle" not in held[phys_cfg].metadata


def _assert_ahead_oracle_gating(nvgpu_home, monkeypatch) -> None:
    """Row 19166: public `ahead._targeted` agrees with `tuning_mode` for compile-only targets."""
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


def _assert_oracle_env_and_target_gates(nvgpu_home, target, monkeypatch) -> None:
    """Rows 19164/19167/19238: verify explicit `DEW_NVGPU_ORACLE` modes, custom-SM catalog mismatch,
    and `_cleanup.start`/`_cleanup.stop` child-group teardown + work-dir retention on surviving PIDs."""
    import shutil
    from pathlib import Path

    from dew import _cleanup
    from dew.nn.kernels import silicon_cal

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

        # Row 19238: verify `oracle_time_finalists` runs through `_cleanup.start`/`_cleanup.stop` on
        # both normal exit and timeout, removing work_root on clean stop and retaining it on survivors.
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
        # Normal exit: `_cleanup.stop` runs and work_root is cleaned up.
        res = silicon_cal.oracle_time_finalists(
            timed_by_cfg, specs, ["a", "b"], target=target, timeout_s=5.0,
        )
        assert res is not None and res["b"][0] == 100_000 and len(stop_calls) == 1
        assert not started_dirs[-1].exists()
        # Surviving processes reported by `_cleanup.stop`: work_root MUST be retained (not deleted).
        ok_env.write_text("#!/bin/bash\nsleep 10 &\nsleep 10\n")
        timed_out = silicon_cal.oracle_time_finalists(
            timed_by_cfg, specs, ["a", "b"], target=target, timeout_s=0.1,
        )
        assert timed_out is None and len(stop_calls) == 2 and started_dirs[-1].exists()
        shutil.rmtree(started_dirs[-1], ignore_errors=True)
        ok_env.write_text("#!/bin/bash\nreturn 0\n")


def _assert_off_gpu_oracle_dispatch(nvgpu_home, target, monkeypatch) -> None:
    """Verify target-driven off-GPU `tuning_run.tuned(lower, measure=False)` under `assumed('sm103')`
    on a 2-device abstract mesh captures admitted hooked `MosaicForward(output_mod=...)` replay graphs
    without concrete parent allocation, exports a finalist cleanly through `programs.meshless()`, and
    re-lowers with the oracle winner."""
    import jax.export
    from jax.experimental.mosaic.gpu import core as mgpu_core

    from dew.nn.kernels import silicon_cal
    from dew.nn.kernels.templates import attention as attn_tpl, attention_mosaic
    from dew.nn.sharding import manual_map

    target_kind = target.device_kind
    assert target.shared_limit is not None
    mesh2 = generation.gpu_mesh(jax.sharding.AbstractMesh((2,), ("data",)), target)
    data_spec = jax.sharding.PartitionSpec("data")
    sharding = jax.sharding.NamedSharding(mesh2, data_spec)
    q_s = g_s = jax.ShapeDtypeStruct((2, 256, 4, 64), jnp.bfloat16, sharding=sharding)
    spans = attn_tpl.spans(256, 256, 1, causal=True)
    comp_f = tuple(1.0 if i in (3, 21) else 0.0 for i in range(23))

    def forward_fn(q, gate):
        def local(q_shard, g_shard):
            hooks = attn_tpl.Hooks(
                output=attn_tpl.Hook(
                    lambda o, g: o * (g + jnp.float32(1.0)),
                    (attn_tpl.Side(g_shard, attn_tpl.Kind.OUTPUT),),
                ),
            )
            return attention_mosaic.forward(
                q_shard, q_shard, q_shard, spans, hooks, residuals=attn_tpl.Kept.NONE,
            )

        return manual_map(local, (data_spec, data_spec), data_spec)(q, gate)

    lower_calls = 0
    oracle_winner: list[object] = []
    seen_pool: list[object] = []
    exported_bytes: list[bytes] = []
    recorded_sels: list[tuning_run._OracleSelection] = []
    real_oracle_measured = tuning_run._oracle_measured

    def _spy_oracle_measured(*args, **kwargs):
        sel = real_oracle_measured(*args, **kwargs)
        recorded_sels.append(sel)
        return sel

    def _real_lower():
        nonlocal lower_calls
        lower_calls += 1
        with mgpu_core.artificial_shared_memory_limit(target.shared_limit):
            return jax.jit(forward_fn).trace(q_s, g_s).lower(lowering_platforms=("cuda",))

    def _fake_oracle_time(
        timed_by_cfg, specs, finalists, *, kind=None, target=None, placed=None, op=None, **_kw
    ):
        assert (
            target is not None and target.device_kind == target_kind
            and placed is not None and len(finalists) >= 2 and specs and op is not None
            and all(timed_by_cfg.get(c) is not None for c in finalists)
        )
        raw = silicon_cal._export_candidate(
            timed_by_cfg[finalists[0]], specs, export_platforms=("cuda",), target=target, placed=placed,
        )
        assert jax.export.deserialize(bytearray(raw)).out_avals[0].shape == (1, 256, 4, 64)
        exported_bytes.append(raw)
        seen_pool[:] = list(finalists)
        base_cfg = dataclasses.replace(finalists[0], mode=None)
        winner = next(c for c in finalists[1:] if dataclasses.replace(c, mode=None) != base_cfg)
        oracle_winner.append(winner)
        return {
            cfg: (120_000 if cfg == winner else 406_400, 2032.0, 0.05)
            for cfg in (finalists[0], winner)
        }

    with (
        generation.assumed(target),
        jax.sharding.use_abstract_mesh(mesh2),
        monkeypatch.context() as mp,
    ):
        mp.setenv("NVGPU_LEAN_HOME", str(nvgpu_home))
        mp.delenv("DEW_NVGPU_ORACLE", raising=False)
        mp.setattr(tuning_run, "materialized", lambda *_a, **_kw: pytest.fail("must not allocate"))
        mp.setattr(silicon_cal, "oracle_time_finalists", _fake_oracle_time)
        mp.setattr(tuning_run, "_TIMINGS", {})
        mp.setattr(tuning_run, "_oracle_measured", _spy_oracle_measured)
        mp.setattr(
            tuning_run, "_priced",
            lambda _fn, _specs: tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 1),
        )
        res = tuning_run.tuned(_real_lower, measure=False)
        assert res.reached is not None and len(res.reached.observed) == 1
        obs = res.reached.observed[0]
        try:
            admission = obs.admission
            assert admission is not None and len(admission.programs) >= 2
            assert seen_pool and seen_pool[0] == admission.derived and len(exported_bytes) == 1
            assert len(oracle_winner) == 1 and lower_calls == 2
            assert obs.op.tuning_config(obs.config) == obs.op.tuning_config(oracle_winner[0])
            ident, lkey = tuning_run._launch_key(obs.keyed)
            sel = recorded_sels[-1]
            assert len(recorded_sels) == 1 and len(sel.observations) == 2
            assert oracle_winner[0] in sel.observations and sel.winner == oracle_winner[0]
            assert list(tuning_run._TIMINGS[(ident, target_kind)][lkey]) == [oracle_winner[0]]
            _assert_oracle_timings_replaced_by_silicon(
                mp, res.reached, obs, admission, oracle_winner[0], target, target_kind
            )
            _assert_oracle_uncompared_incumbent(
                mp, _real_lower, obs, admission, seen_pool, recorded_sels, ident, lkey, target_kind,
                comp_f,
            )
        finally:
            obs.op.get_autotuning_cache(target_kind).pop(obs.keyed.autotuning_cache_key, None)


def _assert_oracle_uncompared_incumbent(
    mp, real_lower, obs, admission, seen_pool, recorded_sels, ident, lkey, target_kind, comp_f
) -> None:
    """Rows 19241 & 19269: (1) regret winner persists across two consecutive settlements even when a
    runner-up has a lower median; (2) export-omitted incumbent stays installed; (3) `xla_seconds > 0`
    incumbent stays installed; (4) timed incumbent + untimed `xla_seconds > 0` challenger leading
    after fusion leaves the incumbent installed without caching runner-ups or leaking globals."""
    from dew.nn.kernels import silicon_cal

    derived_cfg = admission.derived
    challengers = [c for c in seen_pool if c != derived_cfg]
    assert len(challengers) >= 2
    runner_up, regret_winner = challengers[0], challengers[1]

    # 1. Two consecutive settlements with a lower-median, higher-uncertainty runner-up:
    #    `runner_up` (175k, σ=0.9) has the lowest median, while competing against uncertain
    #    `derived_cfg` (185k, σ=0.9) makes low-variance `regret_winner` (180k, σ=0.02) strictly win
    #    `CandidateSelection.best_regret_index` AND stay installed on a second `tuning_run.tuned()`
    #    pass (never flipped to lower-median `runner_up` via `_TIMINGS`).
    recorded_sels.clear()
    mp.setattr(tuning_run, "_TIMINGS", {})
    mp.setattr(
        silicon_cal, "oracle_time_finalists",
        lambda _t, _s, finalists, **_kw: {
            cfg: (
                (175_000, 2032.0, 0.9)
                if cfg == runner_up
                else (
                    (180_000, 2032.0, 0.02)
                    if cfg == regret_winner
                    else ((185_000, 2032.0, 0.9) if cfg == derived_cfg else (300_000, 2032.0, 0.05))
                )
            )
            for cfg in finalists
        },
    )
    obs.op.get_autotuning_cache(target_kind).pop(obs.keyed.autotuning_cache_key, None)
    first_pass = tuning_run.tuned(real_lower, measure=False)
    second_pass = tuning_run.tuned(real_lower, measure=False)
    assert first_pass.reached is not None and second_pass.reached is not None
    assert first_pass.reached.observed[0].op.tuning_config(
        first_pass.reached.observed[0].config
    ) == obs.op.tuning_config(regret_winner)
    assert second_pass.reached.observed[0].op.tuning_config(
        second_pass.reached.observed[0].config
    ) == obs.op.tuning_config(regret_winner)
    assert list(tuning_run._TIMINGS[(ident, target_kind)][lkey]) == [regret_winner]
    assert len(recorded_sels) == 1 and runner_up in recorded_sels[-1].observations

    # 2. Export-omitted incumbent stays installed while `_TIMINGS` stays empty.
    recorded_sels.clear()
    mp.setattr(tuning_run, "_TIMINGS", {})
    mp.setattr(
        silicon_cal, "oracle_time_finalists",
        lambda _t, _s, finalists, **_kw: {
            c: (80_000, 2032.0, 0.05) for c in finalists if c != derived_cfg
        },
    )
    obs.op.get_autotuning_cache(target_kind).pop(obs.keyed.autotuning_cache_key, None)
    uncompared = tuning_run.tuned(real_lower, measure=False)
    assert uncompared.reached is not None and len(uncompared.reached.observed) == 1
    uncomp_obs = uncompared.reached.observed[0]
    assert uncomp_obs.op.tuning_config(uncomp_obs.config) == uncomp_obs.op.tuning_config(derived_cfg)
    assert len(recorded_sels) == 1 and recorded_sels[-1].observations and recorded_sels[-1].winner is None
    assert lkey not in tuning_run._TIMINGS.get((ident, target_kind), {})

    # 3 & 4. Real public `tuning_run.tuned`: (3) `xla_seconds > 0` incumbent stays installed and
    #    excluded from `seen_finalists`; (4) timed incumbent + untimed `xla_seconds > 0` challenger
    #    leading `CandidateSelection` after fusion also leaves incumbent installed (never picks a
    #    slower simulated challenger).
    real_timed = tuning_run._timed
    timed_cfg: dict[int, object] = {}

    def _tagged_timed(op, fill, cfg, replays):
        fn = real_timed(op, fill, cfg, replays)
        if fn is not None:
            timed_cfg[id(fn)] = cfg
        return fn

    mp.setattr(tuning_run, "_timed", _tagged_timed)
    for xla_owner, sim_cycles in ((derived_cfg, 50_000), (runner_up, 400_000)):
        seen_finalists: list[object] = []

        def _priced_with_xla(fn, _specs, *, owner=xla_owner):
            assert fn is not None
            if timed_cfg.get(id(fn)) == owner:
                return tuning_run._Priced(0.6e-4, 0.3e-4, 0.3e-4, comp_f, 1)
            return tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 1)

        def _capture_oracle(_t, _s, finalists, *, cycles=sim_cycles, seen=seen_finalists, **_kw):
            seen.extend(finalists)
            return dict.fromkeys(finalists, (cycles, 2032.0, 0.05))

        recorded_sels.clear()
        mp.setattr(tuning_run, "_TIMINGS", {})
        mp.setattr(tuning_run, "_priced", _priced_with_xla)
        mp.setattr(silicon_cal, "oracle_time_finalists", _capture_oracle)
        obs.op.get_autotuning_cache(target_kind).pop(obs.keyed.autotuning_cache_key, None)
        xla_res = tuning_run.tuned(real_lower, measure=False)
        assert xla_res.reached is not None and len(xla_res.reached.observed) == 1
        xla_obs = xla_res.reached.observed[0]
        assert xla_owner not in seen_finalists and len(seen_finalists) >= 2
        if xla_owner != derived_cfg:
            assert derived_cfg in seen_finalists
        assert xla_obs.op.tuning_config(xla_obs.config) == xla_obs.op.tuning_config(derived_cfg)
        assert len(recorded_sels) == 1 and recorded_sels[-1].observations and recorded_sels[-1].winner is None
        assert lkey not in tuning_run._TIMINGS.get((ident, target_kind), {})


def _assert_oracle_ranker_and_measured_probe(shipped, small_ba, tmp_path, monkeypatch) -> None:
    """Verify silicon probing, hooked off-GPU oracle dispatch, hybrid `GraphScheduleRanker`, and
    `_measured` probing."""
    from dew._rime import facts

    comp_f = tuple(1.0 if i == 3 else (1.0 if i == 21 else 0.0) for i in range(23))
    b300_kind = "NVIDIA B300 SXM6 AC"
    _assert_silicon_probe_lifecycle(shipped, b300_kind, tmp_path, monkeypatch)
    _assert_hooked_oracle_export_and_worker(b300_kind, tmp_path, monkeypatch)
    _assert_distributed_oracle_agreement(monkeypatch)
    nvgpu_home = tmp_path / "nvgpu-lean"
    nvgpu_home.mkdir()
    (nvgpu_home / "env.sh").write_text("#!/bin/bash\nreturn 0\n")
    sm103_target = generation.gpu_target("sm103")
    _assert_ahead_oracle_gating(nvgpu_home, monkeypatch)
    _assert_oracle_env_and_target_gates(nvgpu_home, sm103_target, monkeypatch)
    _assert_off_gpu_oracle_dispatch(nvgpu_home, sm103_target, monkeypatch)

    g_fast = facts.schedule_graph_of(
        b300_kind,
        [
            facts.launch_feature_input(facts.Work(device_bytes=1e7), 128, 2, 4.0),
            facts.launch_feature_input(facts.Work(flops=1e11), 128, 2, 8.0),
        ],
        1.0e-4,
    )
    g_slow = facts.schedule_graph_of(
        b300_kind,
        [
            facts.launch_feature_input(facts.Work(device_bytes=8e7), 32, 1, 2.0),
            facts.launch_feature_input(facts.Work(flops=1e11, shared_bytes=2e7), 32, 1, 2.0),
        ],
        1.0e-4,
    )
    assert g_fast is not None and g_slow is not None and g_fast["edges"] == [(0, 1)]
    ranker = facts.GraphScheduleRanker.fit_listwise(
        [(g_fast, -9.2, -0.3, "g0"), (g_slow, -9.2, 0.3, "g0")] * 4,
        hidden_dim=16, num_mp_layers=1, epochs=25, seed=0,
    )
    assert ranker.predict_log_residual(g_fast) < ranker.predict_log_residual(g_slow)
    assert facts.GraphScheduleRanker.from_dict(ranker.to_dict()) == ranker
    assert facts.default_schedule_ranker().param_count > 0
    hybrid_cal = tuning_run._Calibration([], baseline=shipped, ranker=ranker)
    ranked_hybrid, _ = tuning_run._ranked(
        ["slow", "fast"],
        {
            "slow": tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 2, g_slow),
            "fast": tuning_run._Priced(1.0e-4, 1.0e-4, 0.0, comp_f, 2, g_fast),
        },
        "slow", hybrid_cal, b300_kind, "gemm",
    )
    assert ranked_hybrid[0] == "fast", ranked_hybrid
    _assert_measured_silicon_and_grouped_lambda(shipped, small_ba, b300_kind, monkeypatch)


@lowers("sm100")
def test_layer2_gbdt_calibrator_prunes_first_sweep_roundtrips_features_and_calibrates_recurrence(
    tmp_path, monkeypatch
):
    """Dew's shipped Layer 2 GBDT `ResidualCalibrator` activates on sweep #1 via canonical `(sku, family)`
    keys, changes shortlist order relative to Layer 1 alone, prunes priced candidates without skipping
    unpriced ones, preserves shipped GBDT outside local feature support, rejects stale picks through
    `_stored_rows`, and changes B200 recurrence tile selection."""
    import math

    from dew._rime import facts

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"):
        timed_small, small_specs, small_ba = _trace_native_gemm(256, 128, 128)
        timed_large, large_specs, _ = _trace_native_gemm(4096, 2048, 2048)
        p_native = tuning_run._priced(timed_small, small_specs)
        p_large = tuning_run._priced(timed_large, large_specs)
        p_padded = tuning_run._priced(
            lambda *xs: jnp.pad(timed_small(*xs), ((0, 128), (0, 0))), small_specs
        )
    assert p_native is not None and p_native.xla_seconds == 0.0
    assert p_native.features is not None and len(p_native.features) == len(facts.RESIDUAL_FEATURE_NAMES)
    assert p_large is not None and p_large.xla_seconds == 0.0 and p_large.features is not None
    assert p_padded is not None and p_padded.xla_seconds > 0.0 and p_padded.seconds > p_native.seconds

    # Fresh calibration for NVIDIA B200 uses the shipped GBDT on sweep #1 and moment-matches XLA replay work.
    shipped = facts.default_calibrator()
    cal = tuning_run._Calibration([], baseline=shipped)
    assert cal.calibrator_for("b200", "gemm", features=p_native.features) == (shipped, True)
    est_native = tuning_run._estimate_priced(shipped, p_native, "b200", "gemm")
    est_padded = tuning_run._estimate_priced(shipped, p_padded, "b200", "gemm")
    assert est_padded.physics_seconds == p_padded.seconds and est_padded.mu_seconds > est_native.mu_seconds
    assert round(est_padded.mu_seconds / (est_native.mu_seconds + p_padded.xla_seconds), 9) == 1.0

    # Layer 2 GBDT features must change sweep ranking relative to Layer 1 alone (`features=None`).
    probe_s = 1.0e-4
    mu_small = shipped.predict(probe_s, sku="b200", family="gemm", features=p_native.features).mu_seconds
    mu_large = shipped.predict(probe_s, sku="b200", family="gemm", features=p_large.features).mu_seconds
    assert mu_small != mu_large
    faster_f, slower_f = (
        (p_native.features, p_large.features) if mu_small < mu_large
        else (p_large.features, p_native.features)
    )
    base_faster = probe_s * math.sqrt(max(mu_small, mu_large) / min(mu_small, mu_large))
    ranked_l2, _ = tuning_run._ranked(
        ["slower", "faster"],
        {
            "slower": tuning_run._Priced(probe_s, probe_s, 0.0, slower_f),
            "faster": tuning_run._Priced(base_faster, base_faster, 0.0, faster_f),
        },
        "slower", cal, "NVIDIA B200", "gemm",
    )
    ranked_l1, _ = tuning_run._ranked(
        ["slower", "faster"],
        {
            "slower": tuning_run._Priced(probe_s, probe_s, 0.0, None),
            "faster": tuning_run._Priced(base_faster, base_faster, 0.0, None),
        },
        "slower", cal, "NVIDIA B200", "gemm",
    )
    assert ranked_l1[0] == "slower" and ranked_l2[0] == "faster", (ranked_l1, ranked_l2)

    # Mixed priced + unpriced spaces keep unpriced and derived candidates while pruning dominated priced ones.
    slow = tuning_run._Priced(p_native.seconds * 4.0, p_native.native_seconds * 4.0, 0.0, p_native.features)
    ranked_mix, wanted_mix = tuning_run._ranked(
        ["fast", "slow", "unpriced"], {"fast": p_native, "slow": slow, "unpriced": None},
        "fast", cal, "NVIDIA B200", "gemm",
    )
    assert wanted_mix == 2 and set(ranked_mix[:wanted_mix]) == {"fast", "unpriced"}
    assert ranked_mix[-1] == "slow"
    _assert_oracle_ranker_and_measured_probe(shipped, small_ba, tmp_path, monkeypatch)
    _assert_stored_rows_provenance(tmp_path, monkeypatch, small_ba, p_native, p_padded)
    _assert_local_takeover_and_support(cal, shipped, p_native, p_large)
    _assert_recurrence_selector_uses_layer2(monkeypatch, shipped)

    # Row 18988: active `gh200/rows` Layer 2 GBDT cell changes `rows` estimates relative to both raw
    # analytical physics and Layer 1 alone, while inactive `b300/rows` stays on the analytical/L1 baseline.
    from dew.nn.kernels import targets
    from dew.nn.kernels.templates import attention_algebra, merged

    gh200 = generation.gpu_target("NVIDIA GH200 480GB")
    b300 = generation.gpu_target("NVIDIA B300 SXM6 AC")
    assert facts.calibration_active(gh200, "rows")
    assert not facts.calibration_active(b300, "rows")
    m_spec = attention_algebra.finished_form(
        attention_algebra.Forward("full", 128, ids=False, scale=1.0))
    m_padded = jax.ShapeDtypeStruct((2, 16, 16, 8, 128), jnp.float32)
    m_stacked = jax.ShapeDtypeStruct((2, 2, 8, 16, 16), jnp.float32)
    m_launch = merged.merge_launch(m_spec, m_padded, m_stacked, queries=4, width=128)
    gh_block = merged._planned_candidate(m_launch, gh200, merge=None).block
    gh_work, gh_launched, gh_roles = merged._block_work(m_launch, gh_block, gh200, None, None)
    gh_emitted = facts.EmittedLaunch(
        "merge", gh_work, gh_launched, 1, float(merged.emission.TRITON_WARPS),
        tuple(role.live for role in gh_roles))
    gh_quote = facts.quote_emitted((gh_emitted,), gh200)
    gh_feats = facts.extract_quote_features(gh200, gh_quote.launches, gh_quote.seconds)
    assert gh_feats is not None and len(gh_feats) == len(facts.RESIDUAL_FEATURE_NAMES)
    p_rows = tuning_run._Priced(gh_quote.seconds, gh_quote.seconds, 0.0, gh_feats)
    active_est = tuning_run._estimate_priced(shipped, p_rows, "gh200", "rows")
    active_l1 = shipped.predict(p_rows.seconds, "gh200", "rows")
    assert active_est.mu_seconds > 0.0 and active_est.mu_seconds != active_l1.mu_seconds
    inactive_est = tuning_run._estimate_priced(shipped, p_rows, "b300", "rows")
    assert inactive_est.mu_seconds == shipped.predict(p_rows.seconds, "b300", "rows").mu_seconds
    gh_priced = merged.priced_launch(m_launch, gh200)
    gh_analytic = merged._candidate_for_block(
        m_launch, gh_block, gh200, None, None, calibrated=False,
        warps=float(merged.emission.TRITON_WARPS)).seconds
    assert gh_priced is not None and gh_priced > 0.0
    assert gh_priced != gh_analytic and gh_priced != active_l1.mu_seconds
    b300_cand = merged._planned_candidate(m_launch, b300, merge=None)
    b300_analytic = merged._candidate_for_block(
        m_launch, b300_cand.block, b300, targets.family(b300.generation), None,
        calibrated=False, warps=float(merged.merged_mosaic.THREADS // merged.mgpu_utils.WARP_SIZE)).seconds
    assert merged.priced_launch(m_launch, b300) == b300_analytic
