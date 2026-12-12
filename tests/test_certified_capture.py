"""A launch certified aside is certified from its own call (`report.capture`): its program's trace traces it
once, into the jaxpr certification replays and compiles beside it, and the program it lowers is the one it
lowers with no certification pending (row 8720)."""


from process_support import fresh, keeping_picks

GRADIENT = """
import json
import sys

import jax
import jax.numpy as jnp

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.templates import report

def loss(query, key, value):
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
    return attended.astype(jnp.float32).sum()

shapes = [jax.ShapeDtypeStruct((1, 512, heads, 64), jnp.bfloat16) for heads in (4, 2, 2)]
step = owned_program(jax.value_and_grad(loss, argnums=(0, 1, 2)))
"""

TEMPLATE_GRADIENT = GRADIENT + """
import contextlib
from jax.sharding import NamedSharding, PartitionSpec
from kernel_compile import compiling_for, _device
from dew.nn.kernels.lowered import kernel_calls

mesh = _device("sm90")
shapes = [shape.update(sharding=NamedSharding(mesh, PartitionSpec())) for shape in shapes]
mode = report.certifying_aside() if sys.argv[1] == "captured" else contextlib.nullcontext()
with report.certifying(mesh.devices.flat[0]), compiling_for("sm90", mesh):
    # Only the captured trace defers certification. Let it settle and retrace a refused tile
    # before comparing it with the trace that certifies each launch immediately.
    with mode:
        traced = step.trace(*shapes)
    lowered = traced.lower()
    assert not report.refused_in(lowered), report.refused_launches()
    # Each kernel by its binary's typed facts: its registers, its frame, its threads.
    found = sorted([each.op, each.pulled, sorted((name, binary.registers, binary.frame, binary.threads,
                                                  binary.spills, binary.refused)
                                                 for name, (_, binary) in each.kernels.items())]
                   for each in report.certifications())
# The program as its typed lowering states it: each kernel call's kind, name, config and types.
calls = [[call.kind, call.name, call.config, str(call.signature)] for call in kernel_calls(lowered)]
print(json.dumps({"program": calls, "certified": found,
                  "uncertified": [str(why) for why in report.uncertified().values()]}))
"""


def test_a_templates_gradient_certified_aside_lowers_as_certified_in_turn_and_certifies_its_kernels(tmp_path):
    """The settled program and all certifications, including any refused rungs, must match."""
    captured, certified = (fresh(TEMPLATE_GRADIENT, mode, platforms="cpu", cache_dir=tmp_path / mode,
                                 flags=keeping_picks()) for mode in ("captured", "certified"))
    assert captured["program"] == certified["program"]
    assert captured["certified"] and captured["certified"] == certified["certified"], (captured, certified)
    assert not captured["uncertified"] and not certified["uncertified"], (captured, certified)


PROGRAM_LOWERING = GRADIENT + """
import numpy as np
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from dew.nn.kernels.generation import assumed, gpu_target
from dew.training.runtime import ready_process

events = {"hit": 0, "miss": 0}


def heard(event, *args, **kwargs):
    kind = event.rsplit("/", 1)[-1]
    if "/dew/mosaic_gpu/lowerings/" in event and kind in events:
        events[kind] += 1


jax.monitoring.register_event_listener(heard)
# Readied as a run is, its Mosaic GPU lowerings kept beside its compilation cache (`_cache.keep_lowerings`).
ready_process()
mesh = Mesh(np.array(compile_only_gpus("sm90")), ("devices",))
shapes = [shape.update(sharding=NamedSharding(mesh, PartitionSpec())) for shape in shapes]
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


def test_a_programs_kernels_certified_aside_are_lowered_once(tmp_path):
    """The replay must share the trace's JAX settings, including an unset default device, for the
    program's lowering to find each kernel in the cache."""
    found = fresh(PROGRAM_LOWERING, platforms="cpu", cache_dir=tmp_path / "cache", flags=keeping_picks())
    assert found["replayed"]["miss"], found
    assert found["lowered"]["miss"] == 0 and found["lowered"]["hit"], found


