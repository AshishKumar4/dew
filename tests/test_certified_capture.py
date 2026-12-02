"""A launch certified aside is certified from its own call (`report.capture`): its program's trace traces it
once, into the jaxpr certification replays and compiles beside it, and the program it lowers is the one it
lowers with no certification pending (row 8720)."""

import threading

import numpy as np
import pytest
from process_support import fresh, keeping_picks

from dew.nn.kernels.templates import lowerings


def test_a_queued_capture_is_lowered_once_by_whichever_thread_asks_first():
    """A capture's replay queued on its block's pool and asked for by a certification in turn on another
    thread (a replayed derivative's launch) is run once, by the asker, whose result the pool's job then finds
    (`lowerings.ran`); a certification in turn asking again finds it under way, none of its own (row 14442: a
    B200 step's RMS norms lowered twice, by a replay's derivative and by their own queued captures)."""
    key, runs = ("row 14442", "queued"), []

    def replay():
        runs.append(threading.current_thread().name)
        return {}, "verdict key", False

    lowering, queued = lowerings.queued(key, replay)
    asker = threading.Thread(target=lowerings.ran, args=(key, lowering), name="in turn")
    asker.start()
    asker.join()
    lowerings.ran(key, lowering)
    again, mine = lowerings.reserved(key)
    assert queued and not mine and again is lowering, (queued, mine)
    assert runs == ["in turn"] and lowering.future.result() == ({}, "verdict key", False), runs
    lowerings.withdrawn(key)


def test_a_failed_lowering_raises_to_its_readers_and_the_next_asking_lowers_afresh():
    """A lowering whose work raised raises to each reader (`future`) and is withdrawn, so a later
    certification of the launch lowers it afresh rather than reading the failure (the review of row 14442's
    fix: an interrupted lowering re-raised forever)."""
    key, failure = ("row 14442", "failed"), RuntimeError("refused alone")

    def refused() -> tuple[dict, str | None, bool]:
        raise failure

    lowering, mine = lowerings.reserved(key)
    lowerings.finished(key, lowering, refused)
    with pytest.raises(RuntimeError) as raised:
        lowering.future.result()
    assert raised.value is failure
    afresh, again = lowerings.reserved(key)
    assert mine and again and afresh is not lowering
    lowerings.withdrawn(key)

MIXED_SETTLE = """
import concurrent.futures
import contextvars
import dataclasses
import json
import threading

import jax
import jax.numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import mlir

from dew.nn.kernels import tuning
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.templates import lowerings, report

# A launch whose certification's lowering (its replay, lowered for the certifying GPU) raises a ValueError,
# the step's own lowering (the host's CPU) lowering it as the identity.
unlowered = Primitive("unlowered_on_a_gpu")
unlowered.def_impl(lambda x: x)
unlowered.def_abstract_eval(lambda x: x)
mlir.register_lowering(unlowered, mlir.lower_fun(lambda x: x, multiple_results=False))


def refused(ctx, x):
    raise ValueError("no GPU lowering of unlowered_on_a_gpu")


mlir.register_lowering(unlowered, refused, platform="cuda")

# A launch whose certification's first lowering for the GPU waits for `gate` once it is under way (`entered`),
# so another caller holds its reservation while the block reads it; each such lowering counted.
held_up = Primitive("held_up_on_a_gpu")
held_up.def_impl(lambda x: x)
held_up.def_abstract_eval(lambda x: x)
mlir.register_lowering(held_up, mlir.lower_fun(lambda x: x, multiple_results=False))
entered, gate, held_lowerings = threading.Event(), threading.Event(), []


def waiting(ctx, x):
    held_lowerings.append(threading.current_thread().name)
    if len(held_lowerings) == 1:
        entered.set()
        gate.wait()
    return [x]


mlir.register_lowering(held_up, waiting, platform="cuda")


@dataclasses.dataclass(frozen=True)
class Failing(tuning.KernelOp):
    name = "failing"
    config_cls = int

    def _fwd(self, x, w, *, config, return_residuals=False):
        return unlowered.bind(x * w), None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1}


@dataclasses.dataclass(frozen=True)
class Held(tuning.KernelOp):
    name = "held"
    config_cls = int

    def _fwd(self, x, w, *, config, return_residuals=False):
        return held_up.bind(x - w), None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1}


@dataclasses.dataclass(frozen=True)
class Scaled(tuning.KernelOp):
    name = "scaled"
    config_cls = int

    def _fwd(self, x, w, *, config, return_residuals=False):
        return x * w + 1, None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1}


lowered = []
jax.monitoring.register_event_duration_secs_listener(
    lambda event, seconds, *, fun_name=None, **_: lowered.append(fun_name)
    if event == "/jax/core/compile/jaxpr_to_mlir_module_duration" else None)
shapes = [jax.ShapeDtypeStruct((8, 16), jnp.float32)] * 2


def aside(step):
    with report.certifying_aside():
        step.trace(*shapes).lower()


def replays():
    # The lowerings of Scaled's certification since the last asked, each its replay's.
    count = sum("certified_Scaled_" in (name or "") for name in lowered)
    lowered.clear()
    return count


# Another caller certifying `Held` in turn, its lowering under way (`entered`) and held at `gate`: the
# block's capture of it reads that caller's reservation. Its trace reaching the failing launch first, the
# block's settle drains it first, the others after: its failure raised to the block's caller, whose thread
# records it.
both = jax.jit(lambda x, w: Failing()(x, w).sum() + Held()(x, w).sum() + Scaled()(x, w).sum())
held_alone = jax.jit(lambda x, w: Held()(x, w).sum())
alone = jax.jit(lambda x, w: Scaled()(x, w).sum())
with report.certifying(compile_only_gpus("sm90")[0]):
    other = threading.Thread(target=contextvars.copy_context().run, name="other caller",
                             args=(lambda: held_alone.trace(*shapes).lower(),))
    other.start()
    entered.wait()
    (held_key,) = lowerings._UNDER_WAY
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        raised = pool.submit(contextvars.copy_context().run, aside, both).exception()
    first = replays()
    # A third caller asking for `Held` as a certification in turn does (`lowerings.reserved`): the other
    # caller's lowering, still under way, or none, which would compile it again.
    third, duplicate = lowerings.reserved(held_key)
    if duplicate:
        lowerings.withdrawn(held_key, third.future)
    under_way = sorted(lowerings._UNDER_WAY) == [held_key]
    gate.set()
    other.join()
    aside(alone)
    second = replays()
    certified = sorted(each.op for each in report.certifications())
print(json.dumps({"raised": f"{type(raised).__name__}: {raised}", "first": first, "under_way": under_way,
                  "duplicate": duplicate, "held": held_lowerings, "second": second, "certified": certified}))
"""


def test_a_settle_a_capture_fails_in_withdraws_the_captures_it_left(tmp_path):
    """A block certifying aside whose trace reached a launch whose certification's lowering raises a
    ValueError, then one another caller is lowering, then one it lowers itself (`MIXED_SETTLE`): the block's
    settle raises the failure to its caller as it was raised and withdraws the capture it reserved and left
    unkept, so a later block certifying it lowers it afresh, once, and certifies it (kernel audit P2 14640:
    a normal trace leaves its block before its settle, the capture held with its replay's closure, a later
    block reading it never lowered); the other caller's reservation it leaves, so a third caller reads that
    lowering under way rather than compiling it again (Train 1572's review, F1), which lowers once."""
    found = fresh(MIXED_SETTLE, platforms="cpu", cache_dir=tmp_path / "cache", flags=keeping_picks())
    assert found["raised"] == "ValueError: no GPU lowering of unlowered_on_a_gpu", found
    assert (found["first"], found["under_way"], found["duplicate"], found["second"]) == (1, True, False, 1), \
        found
    assert found["held"] == ["other caller"], found
    assert found["certified"] == ["Held", "Scaled"], found


CAPTURED_STEP = """
import dataclasses
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec

from dew.nn.kernels import tuning
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import report


def program_of(lowered):
    # The program as its typed lowering states it: its signature, and each kernel call's kind, name, config
    # and operand and result types.
    calls = [[call.kind, call.name, call.config, str(call.signature)] for call in kernel_calls(lowered)]
    typed = [str(jax.tree.map(lambda aval: (aval.shape, str(aval.dtype)), avals))
             for avals in (lowered.in_avals, lowered.out_info)]
    return [typed, calls]


@jax.custom_vjp
def scaled(x, w):
    return x * w


scaled.defvjp(lambda x, w: (x * w, (x, w)), lambda kept, grad: (grad * kept[1], grad * kept[0]))


@dataclasses.dataclass(frozen=True)
class Scaled(tuning.KernelOp):
    HOOKS = ("hook",)
    name = "scaled"
    config_cls = int

    def _fwd(self, x, w, hook, *, config, return_residuals=False):
        return hook(scaled(x, w)), None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1}

    def identified(self, name, value):
        return name


placed, mode = sys.argv[1], sys.argv[2]


def loss(x, w, t):
    # Its hook closes over an operand of the step's own trace (`closed`), which no launch traced alone holds;
    # else over a constant.
    held = t.sum() if mode == "closed" else np.float32(2.0)
    return Scaled()(x, w, lambda y: y * held).sum()


if placed == "sharded":
    mesh = Mesh(np.array(jax.devices()[:4]), ("d",))
    gradient = jax.value_and_grad(lambda x, w, t: jax.lax.psum(loss(x, w, t), "d"), argnums=(0, 1))
    sharded = PartitionSpec("d")
    step = jax.jit(jax.shard_map(gradient, mesh=mesh, in_specs=(sharded, sharded, PartitionSpec()),
                                 out_specs=(PartitionSpec(), (sharded, sharded))))
else:
    mesh = None
    step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))
shapes = [jax.ShapeDtypeStruct(shape, jnp.float32) for shape in ((8, 16), (8, 16), (2,))]
with report.certifying(compile_only_gpus("sm90")[0]):
    if mesh is not None:
        jax.set_mesh(mesh)
    if mode == "certified":
        lowered = step.trace(*shapes).lower()
    else:
        # Certified aside as a compile's lowering is (`OuterProgram._lowered_aside`), settled at its end.
        with report.certifying_aside():
            lowered = step.trace(*shapes).lower()
        assert not report.refused_launches()
    found = [[each.op, each.stored] for each in report.certifications()]
    # The lowered program run here on nonzero operands, its hook's held value 2 either way (`t` sums to 2);
    # and again on a `t` summing to 3, which the closed hook alone reads.
    operands = (np.arange(1, 129, dtype=np.float32).reshape(8, 16) / 64,
                np.linspace(-1, 1, 128, dtype=np.float32).reshape(8, 16), np.float32([1.5, 0.5]))
    other = (*operands[:2], np.float32([2.0, 1.0]))
    executable = lowered.compile()
    ran, reran = executable(*operands), executable(*other)


def listed(values):
    return [np.asarray(value).tolist() for value in jax.tree.leaves(values)]


print(json.dumps({"program": program_of(lowered), "certified": found, "ran": listed(ran),
                  "plain": listed(step(*operands)), "reran": listed(reran), "replain": listed(step(*other)),
                  "uncertified": [str(why) for why in report.uncertified().values()]}))
"""
"""A launch of a custom derivative in a step's gradient traced and lowered with each launch certified on a
compile-only H100: aside, in a block a compile's lowering certifies in (`report.certifying_aside`;
`captured`, and `closed`, its hook closing over an operand of the step's trace, not a constant), or in turn
(`certified`); whole, or a shard's inside a
shard_map of four devices (`sharded`). The program as its typed lowering states it (its signature and its
kernel calls), its loss and gradients run on nonzero operands beside the step's own uncertified call's, and
what was certified."""


def stepped(tmp_path, placed: str, mode: str) -> dict:
    """`CAPTURED_STEP` in a process of its own, its cache and the verdicts kept beside it its own: no
    process reads another's verdict."""
    return fresh(CAPTURED_STEP, placed, mode, platforms="cpu", cache_dir=tmp_path / f"{placed}-{mode}",
                 flags=f"{keeping_picks()} --xla_force_host_platform_device_count=4")


def test_a_launch_certified_aside_lowers_the_program_it_lowers_unpending_and_is_certified(tmp_path):
    """A step's launch certified aside (`report.capture`), its program's trace's call replayed for
    certification: its program, its gradient taken through the launch's custom derivative, is the one it
    lowers with no certification pending (its signature and kernel calls, typed), whole and as a shard
    inside a shard_map, and its loss and both gradients run as the step's own uncertified call's, the
    multiplier its derivative takes and the hook's held value in them; and it is certified either way. A
    hook closing over an operand of the step's own trace, which no launch traced alone could read, is
    certified aside, its operand replayed as an argument, and runs as with a constant of its value, another
    value of it read as it is given."""
    for placed in ("whole", "sharded"):
        captured, certified, closed = (stepped(tmp_path, placed, mode)
                                       for mode in ("captured", "certified", "closed"))
        assert captured["program"] == certified["program"], placed
        loss, *gradients = captured["ran"]
        assert loss != 0 and all(np.any(np.asarray(gradient)) for gradient in gradients), placed
        for found in (captured, certified, closed):
            for ran, plain in (("ran", "plain"), ("reran", "replain")):
                np.testing.assert_allclose(np.concatenate([np.ravel(value) for value in found[ran]]),
                                           np.concatenate([np.ravel(value) for value in found[plain]]),
                                           rtol=0, atol=0, err_msg=placed)
        for found in (certified, closed):
            assert found["ran"] == captured["ran"], placed
        # The closed hook reads the operand it was replayed with: another `t`, another result.
        assert closed["reran"] != closed["ran"] and captured["reran"] == captured["ran"], placed
        for found in (captured, certified, closed):
            assert found["certified"] == [["Scaled", False]] and not found["uncertified"], (placed, found)


TEMPLATE_GRADIENT = """
import json
import sys

import jax
import jax.numpy as jnp
from kernel_compile import lowered_for

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import report

# A shape whose derived configs all hold on an H100: no refusal steps a launch in turn that aside takes as
# holding until its program's compile settles it, which a lowering alone never does.
shapes = [jax.ShapeDtypeStruct(shape, jnp.bfloat16)
          for shape in ((1, 512, 4, 64), (1, 512, 2, 64), (1, 512, 2, 64))]


def loss(query, key, value):
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
    return attended.astype(jnp.float32).sum()


step = jax.value_and_grad(loss, argnums=(0, 1, 2))
with report.certifying(compile_only_gpus("sm90")[0]):
    if sys.argv[1] == "captured":
        with report.certifying_aside():
            lowered = lowered_for(step, shapes, "sm90")
        assert not report.refused_launches()
    else:
        lowered = lowered_for(step, shapes, "sm90")
    # Each kernel by its binary's typed facts: its registers, its frame, its threads.
    found = sorted([each.op, each.pulled, sorted((name, binary.registers, binary.frame, binary.threads)
                                                 for name, (_, binary) in each.kernels.items())]
                   for each in report.certifications())
# The program as its typed lowering states it: each kernel call's kind, name, config and types.
calls = [[call.kind, call.name, call.config, str(call.signature)] for call in kernel_calls(lowered)]
print(json.dumps({"program": calls, "certified": found,
                  "uncertified": [str(why) for why in report.uncertified().values()]}))
"""
"""An H100's attention template's gradient (its launches' custom derivatives) at a shape whose configs all
hold, each launch certified on a compile-only H100 aside (`captured`) or in turn: its program's kernel calls
as its typed lowering states them, and each certification's op and its kernels' binaries' facts."""


def test_a_templates_gradient_certified_aside_lowers_as_certified_in_turn_and_certifies_its_kernels(tmp_path):
    """An attention template's forward and backward launches certified aside from the step's own calls
    (`report.capture`) lower the step's program as certifying each in turn does, and certify the same
    kernels, compiled alike (each binary's registers, frame and threads): the replay is the launch its
    program lowers. At a shape no config is
    refused at: a refused one is stepped from in turn at the trace, aside at its program's compile."""
    captured, certified = (fresh(TEMPLATE_GRADIENT, mode, platforms="cpu", cache_dir=tmp_path / mode,
                                 flags=keeping_picks()) for mode in ("captured", "certified"))
    assert captured["program"] == certified["program"]
    assert captured["certified"] and captured["certified"] == certified["certified"], (captured, certified)
    assert not captured["uncertified"], captured["uncertified"]


PROGRAM_LOWERING = """
import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import assumed, compile_only_gpus, gpu_target
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.templates import report
from dew.training.runtime import ready_process

events = {"hit": 0, "miss": 0}


def heard(event, *args, **kwargs):
    kind = event.rsplit("/", 1)[-1]
    if "/pallas/mosaic_gpu/lowering_cache/" in event and kind in events:
        events[kind] += 1


jax.monitoring.register_event_listener(heard)
# Readied as a run is, its Mosaic GPU lowerings kept beside its compilation cache (`_cache.keep_lowerings`).
ready_process()
mesh = Mesh(np.array(compile_only_gpus("sm90")), ("devices",))
shapes = [jax.ShapeDtypeStruct(shape, jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
          for shape in ((1, 512, 4, 64), (1, 512, 2, 64), (1, 512, 2, 64))]


def loss(query, key, value):
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
    return attended.astype(jnp.float32).sum()


step = owned_program(jax.value_and_grad(loss, argnums=(0, 1, 2)))
# On the step's mesh, as a run's trace is (`jax.set_mesh`), which its replays are lowered on.
with (report.certifying(compile_only_gpus("sm90")[0]), assumed("sm90"), jax.set_mesh(mesh),
      mgpu_core.artificial_shared_memory_limit(gpu_target("sm90").shared_limit)):
    # Traced as its compile traces it, each launch certified aside and settled before it lowers: the
    # replays lowered.
    with report.certifying_aside():
        traced = step.trace(*shapes)
    replayed = dict(events)
    traced.lower()
print(json.dumps({"replayed": replayed, "lowered": {kind: events[kind] - replayed[kind] for kind in events}}))
"""
"""An H100's attention template's gradient through Dew's compile point on a compile-only H100, its launches
certified aside from its trace's calls (`report.capture`): the Mosaic GPU lowering cache's misses and hits
over its trace's replays and over its program's lowering after them."""


def test_a_programs_kernels_certified_aside_are_lowered_once(tmp_path):
    """A program's kernels certified aside are lowered once: each replay's lowering (`replay.replayed`) is
    the one its program's lowering reads back from the Mosaic GPU lowering cache, under the same JAX
    settings, the replay's thread taking the trace's own (`_cache.carried`), its default device among them
    (row 11803: a replay set its device as JAX's default, which the program's lowering on the trace's thread
    left unset, so each of an every-template decoder's 44 kernels was lowered again, a third of its
    program's lowering)."""
    found = fresh(PROGRAM_LOWERING, platforms="cpu", cache_dir=tmp_path / "cache", flags=keeping_picks())
    assert found["replayed"]["miss"], found
    assert found["lowered"]["miss"] == 0 and found["lowered"]["hit"], found


SHARDED_IN_TURN = """
import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from dew.nn.kernels import grouped_matmul
from dew.nn.kernels.generation import assumed, compile_only_gpus
from dew.nn.kernels.templates import report
from dew.training.runtime import ready_process

events = {"hit": 0, "miss": 0}


def heard(event, *args, **kwargs):
    kind = event.rsplit("/", 1)[-1]
    if "/pallas/mosaic_gpu/lowering_cache/" in event and kind in events:
        events[kind] += 1


jax.monitoring.register_event_listener(heard)
ready_process()
devices = compile_only_gpus("sm90", count=2)
mesh = Mesh(np.array(devices), ("data",))
launch = grouped_matmul.MosaicGmm()


def shard(x, w):
    return launch(x, w, jnp.array([x.shape[0]], jnp.int32), out_dtype="bfloat16", trans_rhs=False,
                  interpret=False)


step = jax.jit(jax.shard_map(shard, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec()),
                             out_specs=PartitionSpec("data"), check_vma=False))
x = jax.ShapeDtypeStruct((1024, 512), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec("data")))
w = jax.ShapeDtypeStruct((1, 512, 512), jnp.bfloat16, sharding=NamedSharding(mesh, PartitionSpec()))
with assumed("sm90"), jax.set_mesh(mesh), report.certifying(devices[0]):
    step.trace(x, w).lower()
print(json.dumps({"events": events, "certified": len(report.certifications()),
                  "uncertified": [str(why) for why in report.uncertified().values()]}))
"""
"""A grouped GEMM launch inside a shard_map over two compile-only H100s, its program traced and lowered on
their mesh (`jax.set_mesh`, as a run's) with its launch certified in turn on the first (`report.certifying`,
no aside block: a launch past a refusal certifies so): the Mosaic GPU lowering cache's hits and misses, and
what was certified."""


def test_a_launch_certified_in_turn_on_a_mesh_of_two_gpus_is_lowered_once(tmp_path):
    """A launch in a shard_map on two GPUs certified in turn is lowered once in Python: its certification
    lowers it on the program's mesh, its axes manual (`report._certifying_placement`), and the program reads
    it back from the lowering cache. On a mesh of its own on the first GPU, its lowering was keyed apart from
    the program's by its jaxpr and abstract values, its meshes and its axis environment, and the program
    lowered it again (rows 6327, 12462)."""
    found = fresh(SHARDED_IN_TURN, platforms="cpu", cache_dir=tmp_path / "cache", flags=keeping_picks())
    assert found["certified"] == 1 and not found["uncertified"], found
    assert found["events"] == {"hit": 1, "miss": 1}, found



PROBED_HOOKS = """
import contextlib
import dataclasses
import functools
import json
import sys

import jax
import jax.numpy as jnp
from jax.experimental.pallas import triton as plgpu
from kernel_compile import lowered_for

from dew.nn.kernels import launches, tuning
from dew.nn.kernels.templates import report
from dew.nn.kernels.generation import compile_only_gpus


def kernel(x_ref, o_ref, *, hook):
    o_ref[...] = hook(x_ref[...])


@dataclasses.dataclass(frozen=True)
class Probed(tuning.KernelOp):
    HOOKS = ("hook",)
    name = "probed"
    config_cls = int

    def _fwd(self, x, hook, *, config, return_residuals=False):
        # Named by its launch (`launches.pallas_call`), as a template's kernel is: certification reads it.
        call = launches.pallas_call(functools.partial(kernel, hook=hook), name="probed",
                                    out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
                                    compiler_params=plgpu.CompilerParams(num_warps=4, num_stages=1))
        return call(x), None

    def _get_heuristics_config(self, ba):
        return 1

    def _get_autotuning_configs(self, ba):
        return {1}

    def identified(self, name, value):
        # Every hook one identity, as two hooks alike at a probe's tiles and apart at the launch's are.
        return name


hooks = {"narrow": lambda y: y + 1, "wide": lambda y: y + 1 if y.shape[-1] <= 16 else y * 3 + 1}
mode, *names = sys.argv[1:]
shapes = [jax.ShapeDtypeStruct((8, 64), jnp.float32)]
steps = [functools.partial(lambda x, hook: Probed()(x, hook).sum(), hook=hooks[name]) for name in names]
with report.certifying(compile_only_gpus("sm90")[0]):
    if mode == "one aside":
        with report.certifying_aside():
            for step in steps:
                lowered_for(step, shapes, "sm90")
    for step in steps if mode != "one aside" else ():
        with report.certifying_aside() if mode == "aside" else contextlib.nullcontext():
            lowered_for(step, shapes, "sm90")
# Each certification: read from a stored verdict, its kernels, and whether the assembler refuses one.
print(json.dumps([[each.stored, len(each.kernels), bool(each.refused)] for each in report.certifications()]))
"""
"""A hooked Triton launch whose identity reads every hook alike (`Probed.identified`, as a probe's tiles read
two hooks apart only at a launch's own), traced with each hook `names` names in turn and lowered for a
compile-only H100, each certified on it aside in a block of its own, all in one block, or in turn (`mode`):
each certification's reading from a stored verdict, its kernels and whether one is refused."""


@pytest.mark.parametrize("mode", ["aside", "one aside", "in turn"])
def test_a_hooked_launchs_acceptance_is_its_own_programs(tmp_path, mode):
    """Two hooks one launch's identity reads alike, one computing another program at the launch's tiles: each
    certified as its own program, its kernel compiled and accepted (row 14179), in one process, in one block,
    and across processes; a hook's own program stored is read again by a later process, nothing compiled."""
    def run(cache: str, *names: str) -> list:
        return fresh(PROBED_HOOKS, mode, *names, platforms="cpu", cache_dir=tmp_path / cache,
                     flags=keeping_picks())

    compiled, read = [False, 1, False], [True, 1, False]
    assert run("one", "narrow", "wide") == [compiled, compiled]
    assert run("one", "narrow") == [read]
    assert run("apart", "narrow") == [compiled]
    assert run("apart", "wide") == [compiled]
