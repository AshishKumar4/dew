"""The kernel configs' whole path: a step's launches recorded as it traces,
keyed by bucketed shape, resolved from a pin, a stored pick or a
heuristic, stored and read back in a fresh process, and measured once on a
GPU that a process has to itself (dew.nn.kernels.tuning)."""

import dataclasses
import functools
import json
import os
import threading
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar

import jax
import jax.numpy as jnp
import pytest
import tokamax
from lane_environment import DETERMINISTIC_OPS
from process_support import READ_ONLY, fresh, keeping_picks
from reference_error import equations
from tuned import recorded

from dew.nn.activations import gated_product
from dew.nn.kernels import generation, norm_swiglu, tuning
from dew.nn.kernels.templates import assembled, report
from dew.nn.norms import stream_rms_normalized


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
    # never reads a fused kernel's output drops its forward launch (`generation.linear_tangent`).
    product = norm_swiglu.swiglu(gate, up, gated_product("swiglu", implementation="xla"))
    return jnp.sum(stream * normed) + jnp.sum(product * product)


def plain(x, scale):
    return seam(x, None, scale)[1]


def step():
    return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4)))


def operands(rows: int, width: int = 64, hidden: int = 96):
    keys = jax.random.split(jax.random.key(0), 5)
    return (jax.random.normal(keys[0], (rows, width)), jax.random.normal(keys[1], (rows, width)),
            jax.random.normal(keys[2], (width,)), jax.random.normal(keys[3], (rows, hidden)),
            jax.random.normal(keys[4], (rows, hidden)))


def launches(function, *args) -> dict[str, tuple[tuple[int, ...], int]]:
    """Each Pallas launch's grid and warps in `function`'s program, by kernel name."""
    return {name: (tuple(grid), warps) for name, grid, warps in launched(jax.make_jaxpr(function)(*args))}


def launched(program) -> list[list]:
    """Each Pallas launch of the traced `program` (a closed jaxpr), its sub-programs' included, as
    `[kernel name, grid, warps]`, in the order traced."""
    # Each kernel's name less its launch's digest (`report.named`).
    return [[assembled.kernel_of(str(eqn.params["name"]))[0], list(eqn.params["grid_mapping"].grid),
             eqn.params["compiler_params"].num_warps]
            for eqn in equations(program.jaxpr) if eqn.primitive.name == "pallas_call"]


STORED = """
import json, os, sys
from dew import _cache
from dew._files import write_atomically
path = _cache.kernel_picks_path(json.loads(sys.argv[1])["device_kind"])
os.makedirs(os.path.dirname(path), exist_ok=True)
write_atomically(path, sys.argv[1])
print(json.dumps([path]))
"""

FOREIGN = "dew.nn.kernels.another_branch:Kernel"
"""A kernel another checkout stores and this one cannot read."""


def with_foreign(text: str) -> str:
    """A store's JSON with two more launches this checkout cannot read: one of a kernel it lacks, and
    one of a kernel it has whose stored arguments lack an operand (another checkout's signature of
    it, as before a launch gained an operand). The first is last."""
    stored = json.loads(text)
    entry = json.loads(json.dumps(stored["data"][0]))
    entry["op"]["dataclass"] = FOREIGN
    unbound = json.loads(json.dumps(stored["data"][0]))
    del unbound["arguments"][next(iter(unbound["arguments"]))]
    return json.dumps({**stored, "data": [*stored["data"], unbound, entry]})


READ = """
import json
from test_tuning import launches, operands, step
from dew.nn.kernels import tuning
with tuning.reading():
    found = {rows: launches(step(), *operands(rows)) for rows in (13, 15, 40)}
    # Whether every launch of the step has a stored pick, every process taking process 0's (`_settle`).
    with tuning.seen() as traced:
        step().lower(*operands(15))
    settled = tuning._settle(traced, measurer=None) == 0
print(json.dumps([found, settled]))
"""


def test_a_steps_launches_take_pins_stored_picks_and_heuristics(tmp_path):
    """The four launches of a norm seam and SwiGLU step are recorded as it
    traces (`tuning.seen`), keyed with their token axis at a power of two. Each
    takes its heuristic, a pinned config of its type (one of another type
    raises, naming the config and why, or within `pinned_where_taken` is
    set aside), and in a fresh
    process reading picks as an opt-in tuning run does (`tuning.reading`)
    the picks stored for its device beside its compilation cache (each a
    variant of its launch, `KernelOp.variants`), for every token count in
    the bucket, and at a token count of a bucket nothing stores its
    heuristic, a pick serving its own key alone, beside a launch of a kernel
    only another checkout has. Nothing measures on a CPU or beside other
    work on a GPU.
    A process under deterministic ops reads none of them and launches its
    heuristics, the same in every process while other runs store picks."""
    found, thirteen = recorded(step(), *operands(15)), recorded(step(), *operands(13))
    ops = {type(ba.op): ba for ba in found}
    assert set(ops) == {norm_swiglu.RmsForward, norm_swiglu.RmsBackward, norm_swiglu.SwigluForward,
                        norm_swiglu.SwigluBackward}
    # A norm launch refused at its heuristic takes twice the warps; refused at each step down, its last, kept.
    with report.refusals():
        for ba in (ops[norm_swiglu.RmsForward], ops[norm_swiglu.RmsBackward]):
            op = ba.op
            assert isinstance(op, (norm_swiglu.RmsForward, norm_swiglu.RmsBackward))
            first = op.remaining(ba)
            report.refuse_launch(op, ba, first, {"kernel"})
            assert op.remaining(ba) == dataclasses.replace(first, warps=2 * first.warps), op
            for config in norm_swiglu._relieving(first):
                report.refuse_launch(op, ba, config, {"kernel"})
            assert not op.keeps(ba, first) and op.keeps(ba, op.remaining(ba)), op
    keys = {kind: dict(ba.autotuning_cache_key) for kind, ba in ops.items()}
    assert keys[norm_swiglu.RmsForward]["x"].shape == (16, 64)
    assert keys[norm_swiglu.RmsBackward]["dy"].shape == (16, 64)
    assert keys[norm_swiglu.SwigluBackward]["gate"].shape == (16, 96)
    assert keys == {type(ba.op): dict(ba.autotuning_cache_key) for ba in thirteen}

    usual = launches(step(), *operands(15))
    # A pinned config of the launch's type wins; one of another type raises.
    with tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.RowsConfig(1, 1),
                        norm_swiglu.RmsBackward: norm_swiglu.ReverseConfig(1, 256, 2),
                        norm_swiglu.SwigluForward: norm_swiglu.BlockConfig(4096, 8)}):
        pinned = launches(step(), *operands(15))
    assert pinned["rms_norm_forward"] == ((15,), 1) and pinned["rms_norm_backward"] == ((15,), 2)
    assert pinned["swiglu_forward"] == ((1, 1), 8) and pinned["swiglu_backward"] == usual["swiglu_backward"]
    with (tuning.pinned({norm_swiglu.RmsForward: norm_swiglu.BlockConfig(1024, 4)}),
          pytest.raises(tuning.Unpinnable) as refused):
        launches(step(), *operands(15))
    assert (refused.value.kernel, refused.value.config) == ("RmsForward", norm_swiglu.BlockConfig(1024, 4))
    # A launch made under a pin it cannot take (`tuning.pinned_where_taken`: a scaled attention forward
    # beside its common one) takes its own config, every other kind's pin kept; one it can take, the pin.
    rms = ops[norm_swiglu.RmsForward]
    for pin, rows in ((norm_swiglu.BlockConfig(1024, 4), usual["rms_norm_forward"]),
                      (norm_swiglu.RowsConfig(1, 1), ((15,), 1))):
        with (tuning.pinned({norm_swiglu.RmsForward: pin,
                             norm_swiglu.SwigluForward: norm_swiglu.BlockConfig(4096, 8)}),
              tuning.pinned_where_taken(rms.op, rms)):
            taken = launches(step(), *operands(15))
        assert taken["rms_norm_forward"] == rows and taken["swiglu_forward"] == ((1, 1), 8)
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
    [alone] = recorded(plain, operands(15)[0], operands(15)[2])
    picks = tuning.dumps_picks(jax.devices()[0].device_kind, (
        *((ba, tuning.Timings({picked[type(ba.op)]: timing})) for ba in found),
        (alone, tuning.Timings({norm_swiglu.RowsConfig(16, 8): timing}))))
    flags = f"{keeping_picks()} {READ_ONLY}".strip()
    [path] = fresh(STORED, with_foreign(picks), cache_dir=tmp_path / "cache", flags=flags)
    assert path.startswith(str(tmp_path / "cache" / "autotune" / "jaxlib-")) and path.endswith(".json")
    stored, tuned = fresh(READ, cache_dir=tmp_path / "cache", flags=flags)
    heuristics = {str(rows): launches(step(), *operands(rows)) for rows in (13, 15, 40)}
    heuristics = json.loads(json.dumps(heuristics))
    for rows in ("13", "15"):
        assert stored[rows]["rms_norm_forward"] == [[-(-int(rows) // 8)], 4]
        assert stored[rows]["swiglu_forward"] == [[1, 1], 2]
        assert stored[rows]["swiglu_backward"] == [[1, 1], 8]
        assert stored[rows]["rms_norm_backward"] == [[1], 8]
    assert stored["40"] == heuristics["40"]
    assert tuned is True
    assert os.listdir(os.path.dirname(path)) == [os.path.basename(path)]
    repeatable, _ = fresh(READ, cache_dir=tmp_path / "cache", flags=f"{flags} {DETERMINISTIC_OPS}")
    assert repeatable == heuristics
    assert repeatable != stored


DISTINCT = """
import json
import jax
from test_tuning import loss, operands, step
from dew.nn.kernels import generation, tuning


def layers(x, branch, scale, gate, up):
    return loss(x, branch, scale, gate, up) + loss(2 * x, branch, scale, gate, up)


def described(trace):
    # The distinct launches the traced program makes, as the pool decides them (`tuning._distinct`).
    with tuning.seen() as found:
        trace()
    return sorted([type(observed.op).__name__, repr(sorted(observed.keyed.autotuning_cache_key.items()))]
                  for observed in tuning._distinct(found))


with generation.assumed("sm80"):
    two = described(lambda: jax.make_jaxpr(jax.grad(layers, argnums=(0, 1, 2, 3, 4)))(*operands(15)))
    one = described(lambda: jax.make_jaxpr(step())(*operands(15)))
    with tuning.seen() as traced:
        jax.make_jaxpr(step())(*operands(15))
    distinct = sorted({(type(observed.op).__name__, repr(sorted(observed.keyed.autotuning_cache_key.items())))
                       for observed in traced})
print(json.dumps([two, one, [list(launch) for launch in distinct]]))
"""


def test_a_step_settles_each_distinct_launch_once(tmp_path):
    """Two layers of one shape launch the same kernels at the same keys.
    Tuned as on a GPU, the two-layer step's launches are the one layer's,
    and the one layer's are the distinct launches its trace makes, each
    once: the pool decides each distinct launch once, and a measuring pass
    measures it once, not once a layer."""
    two, one, distinct = fresh(DISTINCT, cache_dir=tmp_path / "cache", flags=keeping_picks())
    assert one == distinct and two == one


TRAINED = """
import json, os, sys
import jax, numpy as np, optax
import dew.nn.backbones
from dew import _cache
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.distributed.batches import shard_batch
from dew.training import Trainer

seq = int(sys.argv[1])
model = models.build("causal_transformer", vocab_size=4096, emb_features=1024, num_layers=2, num_heads=8,
                     mlp_features=3584, max_seq_len=seq)
trainer = Trainer(LMObjective(model, seq), optax.adam(1e-3), key=jax.random.key(0))
state, _, _ = trainer.place()
tokens = np.random.default_rng(0).integers(0, 4096, size=(4, seq + 1)).astype(np.int32)
trainer.compile(state, shard_batch(trainer.device_mesh, {"text": tokens}))
path = _cache.kernel_picks_path(jax.devices()[0].device_kind)
print(json.dumps([path, os.stat(path).st_mtime_ns if os.path.exists(path) else None]))
"""


MEASURED = """
import json, os, sys
import jax
from test_tuning import operands, step
from dew import _cache
from dew.nn.kernels import tuning
lowerings = []


def lower():
    lowerings.append(None)
    return step().lower(*operands(int(sys.argv[1])))


tuning.tune(lower, measure=True)
lowered = len(lowerings)
path = _cache.kernel_picks_path(jax.devices()[0].device_kind)
stamp = os.stat(path).st_mtime_ns if os.path.exists(path) else None
# Whether every launch of the step now has a stored pick, every process taking process 0's (`_settle`).
with tuning.reading():
    with tuning.seen() as traced:
        step().lower(*operands(int(sys.argv[1])))
    settled = tuning._settle(traced, measurer=None) == 0
print(json.dumps([path, stamp, settled, lowered]))
"""


def only_an_explicit_pass_on_a_gpu_to_itself_measures_and_it_measures_each_launch_once(tmp_path):
    """A language model's step compiled by the Trainer measures nothing. An
    explicit pass (`tune(..., measure=True)`) on a GPU it has to itself
    measures each launch over every variant (`KernelOp.variants`), stores every time
    and keeps the fastest; the next pass measures nothing, and one beside
    other work on its GPU (gpu-run -n 0.5) adds no picks for a new shape."""
    inherited = keeping_picks()
    if READ_ONLY in inherited:
        pytest.skip("measuring needs the GPU to itself: gpu-run without -n")
    path, untouched = fresh(TRAINED, "2048", cache_dir=tmp_path / "cache", flags=inherited)
    assert untouched is None
    # Another checkout's launch, which the pass reads past and keeps.
    found = recorded(step(), *operands(15))
    timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                                   metadata={})
    seed = tuning.dumps_picks(jax.devices()[0].device_kind,
                              ((found[0], tuning.Timings({found[0].heuristics_config: timing})),))
    foreign = json.loads(with_foreign(seed))["data"][-2:]
    fresh(STORED, json.dumps({**json.loads(seed), "data": foreign}), cache_dir=tmp_path / "cache",
          flags=inherited)
    path, measured, settled, _ = fresh(MEASURED, "2048", cache_dir=tmp_path / "cache", flags=inherited)
    assert settled is True
    with open(path) as file:
        written = json.load(file)
    assert all(entry in written["data"] for entry in foreign)
    stored, others = tuning._read(path)
    assert others == foreign
    kinds = {type(ba.op) for ba, _ in stored.values()}
    assert {norm_swiglu.RmsForward, norm_swiglu.RmsBackward} <= kinds
    for ba, timings in stored.values():
        assert len(timings) > 1, type(ba.op)
        assert all(data.median_evaluation_time_ms > 0 for data in timings.values())
        assert timings.fastest_config in ba.autotuning_configs
    # A pass whose launches all have picks lowers its step once, recording them as it traces.
    assert fresh(MEASURED, "2048", cache_dir=tmp_path / "cache", flags=inherited) == [path, measured, True, 1]
    assert fresh(MEASURED, "1024", cache_dir=tmp_path / "cache",
                 flags=f"{inherited} {READ_ONLY}".strip()) == [path, measured, False, 1]


class KernelBug(Exception):
    """A kernel's own failure, which no GPU limit explains."""


class KernelRefusal(ValueError):
    """A kernel's own failure raised as a ValueError, as a product refusing the tiles it was given does."""


def a_config_failing_for_more_than_its_shared_memory_stops_the_measurement():
    """A launch one of whose configs raises as it lowers, a kernel's bug and not its GPU's shared
    memory: measuring the launch propagates the error, where the tuner had counted it one more
    failed config and kept the others' fastest; a ValueError too, which the tuner refuses only where
    CUPTI read none of a config's kernels (row 4446)."""
    [norm] = [ba for ba in recorded(step(), *operands(15)) if type(ba.op) is norm_swiglu.RmsForward]
    broken_config = sorted(norm.autotuning_configs, key=repr)[0]
    fields = {field.name: getattr(norm.op, field.name) for field in dataclasses.fields(norm.op) if field.init}
    for failure in (KernelBug, KernelRefusal):

        class Broken(norm_swiglu.RmsForward):
            """The norm's forward, raising for one of its variants. Its signature is the norm's, which
            tokamax reads to bind the launch's operands."""

            @functools.wraps(norm_swiglu.RmsForward._fwd)
            def _fwd(self, *args, config, failure=failure, **kwargs):
                if config == broken_config:
                    raise failure
                return super()._fwd(*args, config=config, **kwargs)

        broken = tokamax.BoundArguments(Broken(**fields), norm.arguments)
        with pytest.raises(failure):
            tuning._measured(broken.op, broken)


def a_launch_measured_beside_a_profile_capture_keeps_its_heuristic(tmp_path):
    """A profile capture holds CUPTI, which takes one subscriber: measuring a launch beside it times
    no config, returns each as failed, so the launch keeps its heuristic, and leaves CUPTI to the
    capture without raising; once the capture ends, the same launch measures every config."""
    [norm] = [ba for ba in recorded(step(), *operands(15)) if type(ba.op) is norm_swiglu.RmsForward]
    jax.profiler.start_trace(str(tmp_path / "trace"))
    try:
        beside = tuning._measured(norm.op, norm)
    finally:
        jax.profiler.stop_trace()
    assert set(beside) == set(norm.autotuning_configs) and not beside.prune_errors()
    alone = tuning._measured(norm.op, norm)
    assert set(alone.prune_errors()) == set(norm.autotuning_configs)


def a_pulled_launch_is_timed_with_its_backward():
    """The selective scan's launch measured on this GPU (`tuning._measured`) as a gradient calls it (its op
    pulled, `KernelOp.moded`) and as a forward alone: every config's timed kernels hold its backward's
    (`selective_scan_backward`) pulled and none forward, so a pulled pick weighs the backward its tokens a
    thread and residency set (row 12340: the tuner timed the forward alone)."""
    from dew.nn.kernels.templates import report
    from dew.nn.kernels.templates.recurrence import selective

    rows, length, channels, states = 2, 2048, 1024, 16
    specs = (jax.ShapeDtypeStruct((rows, length, channels), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((channels, states), jnp.float32),
        *(jax.ShapeDtypeStruct((rows, length, states), jnp.bfloat16),) * 2,
        jax.ShapeDtypeStruct((channels,), jnp.float32))
    with report.pulled():
        pulled = selective.SELECTIVE.moded()
    assert pulled.pulled
    for op, backward in ((selective.SELECTIVE, False), (pulled, True)):
        timings = tuning._measured(op, op.keyed(op.bind(*specs)))
        ran = {config: any("selective_scan_backward" in name for name in timed.metadata["kernels"])
               for config, timed in timings.items() if not isinstance(timed, Exception)}
        assert ran and set(ran.values()) == {backward}, (op.pulled, ran)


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


TWO_CPU_MEASURE = """
import json, os, threading, time
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
import jax
from tuned import recorded
from test_tuning import operands, step
from dew.nn.kernels import norm_swiglu, tuning

compile_ = jax.stages.Lowered.compile
held, running, most = threading.Lock(), [0], [0]


def compiled(lowered, *args, **kwargs):
    with held:
        running[0] += 1
        most[0] = max(most[0], running[0])
    try:
        time.sleep(0.05)
        return compile_(lowered, *args, **kwargs)
    finally:
        with held:
            running[0] -= 1


jax.stages.Lowered.compile = compiled
[norm] = [ba for ba in recorded(step(), *operands(15)) if type(ba.op) is norm_swiglu.RmsForward]
measured = tuning._measured(norm.op, norm)
print(json.dumps({"configs": len(norm.autotuning_configs), "measured": len(measured), "most": most[0]}))
"""
"""A launch measured in a process of two CPUs (`os.sched_setaffinity`), each of its compiles counted as JAX
runs it: the candidates' count, those measured and the most compiling at once."""


def a_launchs_measurement_compiles_its_candidates_in_the_processs_compile_slots():
    """A launch measured on this GPU (`tuning._measured`) in a process of two CPUs, whose compile slots are
    one (half its CPUs, `compiling.compile_threads`), compiles one candidate config at a time, as every
    compile of Dew's takes a slot: its pool compiled them raw, a compile a CPU the process may use, beside the
    slots a step's compiles take (base review of 58fdadba6, F4: four compiles at once on a four-vCPU quota,
    past its two slots)."""
    from process_support import fresh

    found = fresh(TWO_CPU_MEASURE)
    assert found["configs"] > 1 and found["measured"] == found["configs"], found
    assert found["most"] == 1, found


def test_a_process_allowed_three_cpus_compiles_one_at_a_time_reading_no_quota(tmp_path):
    """A process allowed three CPUs or fewer (its affinity, `_cgroups.allowed_cpus`) compiles one program at a
    time (`compiling.compile_threads`), whatever quota its cgroup states, and reads none: half of at most
    three is one, which a quota can only lower. Its cgroup's quota there is no quota a read could parse. One
    allowed more reads its quota: eight CPUs under a quota of four compile two at a time."""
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

from dew.nn.kernels import tuning

OPERANDS = {operands!r}


@dataclasses.dataclass(frozen=True)
class Rows:
    rows: int
    warps: int


@dataclasses.dataclass(frozen=True)
class Versioned(tuning.KernelOp):
    config_cls: ClassVar[type] = Rows

    def _fwd(self, {parameters}, *, config, return_residuals=False):
        return x, None

    def _get_heuristics_config(self, ba):
        return Rows(1, 4)
"""
"""One checkout's version of a kernel launch (`versioned_op.Versioned`): its operands (`OPERANDS`), which
another checkout's version of the same launch takes one more or fewer of."""


def versioned_op(root: Path, operands: tuple[str, ...]) -> Path:
    """A directory holding a version of `versioned_op` whose launch takes `operands`."""
    root.mkdir(parents=True)
    (root / "versioned_op.py").write_text(VERSIONED_OP.format(operands=operands,
                                                              parameters=", ".join(operands)))
    return root


STORES = """
import json, sys
sys.path.insert(0, sys.argv[2])
import jax
import tokamax
import versioned_op
from dew import _cache
from dew.nn.kernels import tuning
shape = jax.ShapeDtypeStruct((16, 64), jax.numpy.float32)
launch = versioned_op.Versioned().bind(*(shape for _ in versioned_op.OPERANDS))
timing = tokamax.BenchmarkData(compile_time_ms=1.0, lower_time_ms=1.0, evaluation_times_ms=(1.0,),
                               metadata={})
pick = tuning.Timings({versioned_op.Rows(*json.loads(sys.argv[1])): timing})
tuning._store(jax.devices()[0].device_kind, {tuning._launch_key(launch): (tuning._described(launch), pick)})
path = _cache.kernel_picks_path(jax.devices()[0].device_kind)
read, foreign = tuning._read(path)
picks = {json.dumps(sorted(ba.arguments)): [timings.fastest_config.rows, timings.fastest_config.warps]
         for ba, timings in read.values() if type(ba.op) is versioned_op.Versioned}
print(json.dumps([path, picks, len(foreign)]))
"""


def test_a_checkout_whose_kernel_drops_an_operand_keeps_the_others_picks_of_it(tmp_path):
    """Two checkouts share a store, each with its version of one launch: another branch's, whose kernel
    takes an operand more, and this one's. Each stores its pick of the launch through the store's writer
    and reads back only its own, and each write leaves the other's entry as it was."""
    flags = keeping_picks()
    cache_dir = tmp_path / "cache"
    wide = str(versioned_op(tmp_path / "wide", ("x", "shift")))
    narrow = str(versioned_op(tmp_path / "narrow", ("x",)))
    path, theirs, _ = fresh(STORES, "[4, 2]", wide, cache_dir=cache_dir, flags=flags)
    assert theirs == {json.dumps(["return_residuals", "shift", "x"]): [4, 2]}
    with open(path) as file:
        [entry] = json.load(file)["data"]
    _, ours, foreign = fresh(STORES, "[2, 8]", narrow, cache_dir=cache_dir, flags=flags)
    assert (ours, foreign) == ({json.dumps(["return_residuals", "x"]): [2, 8]}, 1)
    with open(path) as file:
        assert entry in json.load(file)["data"]
    _, theirs, foreign = fresh(STORES, "[4, 2]", wide, cache_dir=cache_dir, flags=flags)
    assert (theirs, foreign) == ({json.dumps(["return_residuals", "shift", "x"]): [4, 2]}, 1)


def test_a_launch_is_chosen_for_the_gpu_its_mesh_names():
    """`tuning._mesh_kind` of the context's placement, read through public jax as tokamax reads a launch's GPU
    for its cache: a launch traced under a mesh of abstract A100s (`generation.gpu_mesh`, `Trainer.lower_for`)
    is the A100's, whatever this host is; under none, the default device's."""
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    with jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, "sm80")):
        assert tuning._mesh_kind(tuning.Placement.current()) == generation.gpu_target("sm80").device_kind
    assert tuning._mesh_kind(tuning.Placement.current()) == jax.devices()[0].device_kind


def _rtx_4080_placements() -> tuple[tuning.Placement, tuning.Placement]:
    """An RTX 4080's placement as its catalog states it (58 multiprocessors) and as a target assumed with 76
    (`Trainer.lower_for`'s own facts), both under its model's abstract mesh: one model, two GPUs' facts."""
    catalog = generation.gpu_target("NVIDIA GeForce RTX 4080")
    own = dataclasses.replace(catalog, multiprocessors=76)
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))
    placed = []
    for target in (catalog, own):
        with generation.assumed(target), jax.sharding.use_abstract_mesh(generation.gpu_mesh(mesh, target)):
            placed.append(tuning.Placement.current())
    return placed[0], placed[1]


class _Facted(norm_swiglu.RmsForward):
    """The norm's forward, its space and its configs read at the GPU in effect: on a GPU of 76
    multiprocessors its space lacks one of its configs (`UNSPACED`) and it refuses another (`REFUSED`) as a
    pin, a tile one GPU's budget holds and another's of the same model does not, and it derives another
    config (`DERIVED`, half the rows), so a derivation states the GPU it was read at; each GPU its space and
    its configs were read at recorded (`asked`)."""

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
    [norm] = [ba for ba in recorded(step(), *operands(16)) if type(ba.op) is norm_swiglu.RmsForward]
    with tuning.seen() as traced:
        jax.make_jaxpr(step())(*operands(rows))
    [own] = [observed.arguments for observed in traced if type(observed.op) is norm_swiglu.RmsForward]
    fields = {field.name: getattr(norm.op, field.name) for field in dataclasses.fields(norm.op) if field.init}
    op = _Facted(**fields)
    # Two of the configs an RTX 4080's catalog placement spaces, neither placement's heuristic (which every
    # space holds, tokamax's `autotuning_configs`), restricted at 76 multiprocessors.
    _Facted.REFUSED = _Facted.UNSPACED = None
    spaces, heuristics = [], set()
    for placed in _rtx_4080_placements():
        with tuning._placed_in(placed):
            probe = tokamax.BoundArguments(op, norm.arguments)
            spaces.append(probe.autotuning_configs)
            heuristics.add(probe.heuristics_config)
    _Facted.REFUSED, _Facted.UNSPACED = sorted(spaces[0] - heuristics, key=repr)[:2]
    keyed, arguments = tokamax.BoundArguments(op, norm.arguments), tokamax.BoundArguments(op, own.arguments)
    return [tuning.Observed(op, keyed, None, arguments, None, placed) for placed in placements]


def _timed(ms: float) -> tokamax.BenchmarkData:
    return tokamax.BenchmarkData(compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(ms,),
                                 metadata={})


def test_a_launchs_candidates_are_read_taken_and_compiled_at_its_placement():
    """A launch measured at its call's placement (`tuning._candidate_compiles`, `_measured`'s): its space is
    read there and each candidate asked of there (`KernelOp.pinnable`), against its GPU's facts, so a config
    that GPU's space lacks or refuses is not timed; and each compile runs on a worker of the compile pool at
    it, the placement's target assumed and its mesh in context, where they were read at the caller's
    context and compiled with none."""
    catalog, own = _rtx_4080_placements()
    [call] = _facted_calls(own)
    _Facted.asked.clear()

    def compiled(config):
        return threading.get_ident(), generation.assumption(), jax.sharding.get_abstract_mesh()

    futures = tuning._candidate_compiles(call.op, call.keyed, [call], compiled)
    ran = [future.result() for future in futures.values()]
    assert ran and set(_Facted.asked) == {76}
    assert all(thread != threading.get_ident() for thread, _, _ in ran)
    assert all((assumed, mesh) == (own.assumption, own.abstract) for _, assumed, mesh in ran)
    assert {_Facted.REFUSED, _Facted.UNSPACED}.isdisjoint(futures)
    [plain] = _facted_calls(catalog)
    assert {_Facted.REFUSED, _Facted.UNSPACED} <= set(tuning._measurable(plain.op, plain.keyed, [plain]))


@dataclasses.dataclass(frozen=True)
class _Scaled:
    """A hook of a value alone: equal for equal factors, which a cache may hold."""

    by: float

    def __call__(self, x):
        return x * self.by


def _doubled(x):
    return 2 * x


@dataclasses.dataclass
class _Lazy:
    """A hook's options, one field set only once it is computed (`init=False`), unset here."""

    factor: float
    computed: float = dataclasses.field(init=False, repr=False, compare=False)


@pytest.mark.parametrize("viewed", [False, True], ids=["list", "read-only view of a dict"])
def test_a_launch_whose_hooks_mutable_default_changes_computes_it_as_it_is_then(viewed):
    """A hook function of no closure reading a default that may change (a list, or a read-only view of a
    dict its caller keeps), changed after the launch's first call (`tuning.lowered_once`): the second call
    computes with it as it is then, the launch run itself at each call (`holdable` refuses what may change
    after it is held), where a held trace computed the first call's value (a walk admitting a list's
    values, or a view's, held it)."""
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


def _foreign(lowered) -> tuple[str, ...]:
    # The foreign kernels a run of `lowered` may reach, no launch traced (`tuning.reach`).
    return tuning.reach(tuning.Seen(), lowered).foreign


def _certified(spilled: int) -> dict:
    """A certification verdict of one Mosaic GPU kernel spilling `spilled` bytes: accepting its config
    where none, refusing it otherwise (`Binary.refused`)."""
    return {"kernel": ("module", assembled.Binary("kernel", "launch", 168, 0, "mosaic_gpu", spilled=spilled))}


@pytest.mark.parametrize("first", ["accepted", "refused"])
def test_a_verdicts_refusal_wins_over_its_acceptance_whichever_arrives_first(tmp_path, first):
    """A launch's certification stored as accepted and as refused, by two writers in either order
    (`tuning.store_verdict`): each record written once, none replaced, and every read of the launch's verdict
    (`stored_verdict`), the second writer's own among them, takes the refusal, as a later enclosing
    executable's refusal won over an earlier standalone success when the store was one file rewritten under
    a lock (row 15328), which the fleet's shared mount serialized and failed to read (ESTALE, 165d03f2b)."""
    accepted, refused = _certified(0), _certified(64)
    order = [accepted, refused] if first == "accepted" else [refused, accepted]
    with tuning.verdicts_kept_in(str(tmp_path)):
        returned = [tuning.store_verdict("sm90", "launch key", verdict) for verdict in order]
        stored = tuning.stored_verdict("sm90", "launch key")
    assert all(verdict == refused for verdict in returned[1:]) and stored == refused, (returned, stored)
    records = sorted(path.relative_to(tmp_path).parts[1] for path in tmp_path.rglob("*.json"))
    assert records == ["accepted", "refused"], records


def test_a_verdict_read_accepted_is_read_refused_once_another_writer_refuses_it(tmp_path):
    """A process that read a launch's acceptance (`stored_verdict`, held for the process) reads its refusal
    once another writer stores one (its record written by that process, not through this one's store):
    an acceptance is read again past a refusal; a refusal is final (row 15328)."""
    with tuning.verdicts_kept_in(str(tmp_path)):
        tuning.store_verdict("sm90", "launch key", _certified(0))
        assert tuning.stored_verdict("sm90", "launch key") == _certified(0)
        directory = tuning._records_dir("sm90")
        # Another process's refusal, written as its store writes one.
        tuning._write_record(directory, tuning.REFUSED, "launch key", "certified", "verdict",
                             tuning.encoded(_certified(64)))
        assert tuning.stored_verdict("sm90", "launch key") == _certified(64)


def test_a_verdicts_records_are_written_once_by_concurrent_writers(tmp_path):
    """Eight threads storing a launch's acceptance and refusal at once, with no lock: each kind's record
    written once and never replaced (its file the one the first writer linked, kept past a later writer of
    its kind), every refusing writer's returned verdict and every read after them the refusal."""
    barrier = threading.Barrier(8)
    returned: dict = {}

    def writer(index: int) -> None:
        with tuning.verdicts_kept_in(str(tmp_path)):
            barrier.wait()
            returned[index] = tuning.store_verdict("sm90", "launch key", _certified(64 * (index % 2)))

    threads = [threading.Thread(target=writer, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with tuning.verdicts_kept_in(str(tmp_path)):
        directory = tuning._records_dir("sm90")
        inodes = {kind: os.stat(tuning._record_path(directory, kind, "launch key")).st_ino
                  for kind in (tuning.ACCEPTED, tuning.REFUSED)}
        tuning.store_verdict("sm90", "launch key", _certified(0))
        assert {kind: os.stat(tuning._record_path(directory, kind, "launch key")).st_ino
                for kind in inodes} == inodes
        assert tuning.stored_verdict("sm90", "launch key") == _certified(64)
    # A refusing writer reads its refusal back, the one record of its kind whichever wrote it.
    assert len(returned) == 8 and all(returned[index] == _certified(64) for index in (1, 3, 5, 7)), returned


def _derivation_call():
    """The first declared attention cell (`kernel_matrix.covered`) whose Mosaic backward derives a config:
    its op, bound arguments and target, the contexts a derivation reads and its own derivation
    (`Template.derived` unheld), under the cell's generation: what `base._kept_derivation` takes."""
    from attention_matrix import _backward_op
    from kernel_matrix import covered

    from dew.nn.kernels.templates import base, report

    contexts = base.derivation_contexts()
    for _, case in covered("attention"):
        with generation.assumed(case["generation"]):
            op, ba, target = _backward_op(case)
            derive = type(op).derived.__wrapped__
            if derive(op, ba, target) is not None:
                return op, ba, target, report.derivation_inputs(op, ba, target), contexts, derive
    raise AssertionError("no declared attention cell's backward derives a config")


def _counted(derive, calls: list, *, reading: str | None = None):
    """`derive` counting its calls into `calls`, named as it is (its stored key the same), reading the
    refusals of the launch `reading` names first where given."""
    from dew.nn.kernels.templates import report

    @functools.wraps(derive)
    def counted(op, ba, target):
        calls.append(1)
        if reading is not None:
            report.refusals_of(reading)
        return derive(op, ba, target)

    return counted


def test_a_launchs_derived_config_is_read_from_the_store_a_start_before_kept(tmp_path):
    """A template's derivation of a launch's config (`base._kept_derivation`), run once and kept in the tuning
    store by what decides it, is read by a start after, its derivation unrun, the config the same: a
    Qwen3.5-9B scoring program's pricing took about half its lowering on every start, an attention census
    several times longer warm than with it (row 15392). Another context (a kernel choice held) derives it
    again."""
    from dew.nn.kernels.templates import base

    op, ba, target, inputs, contexts, derive = _derivation_call()
    calls: list = []
    counted = _counted(derive, calls)
    with tuning.verdicts_kept_in(str(tmp_path)):
        first = base._kept_derivation(counted, op, ba, target, inputs, contexts)
        # A start after: nothing this process holds of the store.
        tuning._CHOICES.clear()
        again = base._kept_derivation(counted, op, ba, target, inputs, contexts)
        assert first is not None and again == first and len(calls) == 1, (first, again, calls)
        chosen = (*contexts[:2], (("attention", "xla"),), *contexts[3:])
        base._kept_derivation(counted, op, ba, target, inputs, chosen)
    assert len(calls) == 2, calls


def test_a_derivation_reading_the_wide_cpu_arithmetic_is_kept_by_a_start_after(tmp_path, monkeypatch):
    """A derivation that read the tests' wide CPU arithmetic (`dew.nn.precision.wide_cpu_arithmetic`), a
    setting its key states (`base.SETTINGS`), is kept: a start after reads it, its derivation unrun, and a
    start under the other setting derives its own (row 15490: 13 of 78 attention derivations read it, kept
    by no start, which the attention's own store of its priced choices stood in for)."""
    from dew.nn.kernels.templates import base
    from dew.nn.precision import WIDE_CPU_ARITHMETIC, wide_cpu_arithmetic

    op, ba, target, inputs, _, derive = _derivation_call()
    calls: list = []

    @functools.wraps(derive)
    def reading(op, ba, target):
        calls.append(wide_cpu_arithmetic())
        return derive(op, ba, target)

    with tuning.verdicts_kept_in(str(tmp_path)):
        for setting in ("1", "1", "0"):
            monkeypatch.setenv(WIDE_CPU_ARITHMETIC, setting)
            tuning._CHOICES.clear()
            base._kept_derivation(reading, op, ba, target, inputs, base.derivation_contexts())
    assert calls == [True, False], calls


def test_a_derivation_reading_a_fact_its_key_omits_is_derived_each_start(tmp_path):
    """A derivation that read a fact its stored key does not state (another launch's refusals) is kept by no
    start: a start after derives it again, its answer then possibly another."""
    from dew.nn.kernels.templates import base

    op, ba, target, inputs, contexts, derive = _derivation_call()
    calls: list = []
    counted = _counted(derive, calls, reading="another launch")
    with tuning.verdicts_kept_in(str(tmp_path)):
        base._kept_derivation(counted, op, ba, target, inputs, contexts)
        tuning._CHOICES.clear()
        base._kept_derivation(counted, op, ba, target, inputs, contexts)
    assert len(calls) == 2, calls


def test_a_derivation_whose_refusals_moved_as_it_derived_is_kept_by_no_start(tmp_path):
    """A derivation that read its own launch's refusals after another compile refused its config, past the
    snapshot its key states (`report.derivation_inputs`), steps to another config, which no start takes:
    kept under the snapshot's key, a fresh process with no refusal took the stepped config (the kernels
    audit of 2026-12-05, row 15491). A start after, its refusals none, derives the config again."""
    from dew.nn.kernels.templates import base, report

    op, ba, target, inputs, contexts, derive = _derivation_call()
    common = derive(op, ba, target)

    @functools.wraps(derive)
    def stepping(op, ba, target):
        report.refuse([(inputs[0], common, frozenset({"kernel"}))])
        return derive(op, ba, target)

    with tuning.verdicts_kept_in(str(tmp_path)):
        with report.refusals():
            stepped = base._kept_derivation(stepping, op, ba, target, inputs, contexts)
        tuning._CHOICES.clear()
        with report.refusals():
            again = base._kept_derivation(_counted(derive, []), op, ba, target, inputs, contexts)
    assert stepped != common, "the refusal stepped nothing: the premise fails"
    assert again == common, (again, common)


def test_a_derivation_kept_under_one_matmul_precision_answers_no_start_under_another(tmp_path):
    """A launch's derivation reads JAX's matmul precision (an fp32 attention call's parts sum in the tensor
    cores' accumulator, which refuses the Mosaic mainloop above the default), so a start under another
    precision derives its own config, never the one kept under the first: a B200's fp32 forward kept under
    the default answered a call under HIGHEST with a tcgen05 config its derivation refuses (row 15468)."""
    from dew.nn.kernels.templates import attention as template, attention_mosaic, base

    spans = template.spans(512, 512, 1, causal=True)
    arrays = [jnp.zeros((1, 512, heads, 128), jnp.float32) for heads in (4, 2, 2)]
    with generation.assumed("sm100"), tuning.verdicts_kept_in(str(tmp_path)):
        op, args = attention_mosaic._forward_call(*arrays, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba, target = op.bind(*args, residuals=template.Kept.NONE, interpret=False), generation.gpu_target()
        with jax.default_matmul_precision("highest"):
            exact = type(op).derived.__wrapped__(op, ba, target)
        with jax.default_matmul_precision("default"):
            kept = op.derived(ba, target)
        # A start after: nothing this process holds of the store or its derivations.
        base._DERIVED.clear()
        tuning._CHOICES.clear()
        with jax.default_matmul_precision("highest"):
            again = op.derived(ba, target)
    assert kept != exact, "the precision decides nothing here: the premise fails"
    assert again == exact, (again, exact)
