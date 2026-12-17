"""Compare an attention gradient's inline and deferred certification in independent CPU processes."""

import contextlib
import threading

import jax
import pytest
from process_support import fresh, keeping_picks


@contextlib.contextmanager
def lowering_events():
    """Program names, programs reusing Mosaic modules and all Mosaic lookup outcomes.
    A certification thread can hit an earlier rung. Attribute hits to the conversion on that thread."""
    programs, reused, lookups = [], [], []
    current = threading.local()

    def seen(event, *args, fun_name=None, **kwargs):
        if event.startswith("/dew/mosaic_gpu/lowerings/"):
            outcome = event.rsplit("/", 1)[-1]
            lookups.append(outcome)
            if outcome == "hit":
                current.hit = True
        elif event == "/jax/core/compile/jaxpr_to_mlir_module_duration":
            programs.append(fun_name)
            if getattr(current, "hit", False):
                reused.append(fun_name)
                current.hit = False

    jax.monitoring.register_event_listener(seen)
    jax.monitoring.register_event_duration_secs_listener(seen)
    try:
        yield programs, reused, lookups
    finally:
        jax.monitoring.unregister_event_duration_listener(seen)
        jax.monitoring.unregister_event_listener(seen)


GRADIENT = """
import contextlib
from collections import Counter
import json
import sys

import jax
import jax.numpy as jnp
from jax.experimental.mosaic.gpu import core as mgpu_core
from jax.sharding import NamedSharding, PartitionSpec
from test_certified_capture import lowering_events

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import gpu_target
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.options import owned_program
from dew.nn.kernels.templates import report, refusals
from dew.nn.rope import rotation_prologue
from dew.training.ahead import lowering_for

def loss(query, key, value, cos, sin):
    # Rotated, the forward's derivation weighs its launch without the prologue, a launch no trace calls.
    prologue = rotation_prologue(cos, sin, 64, 512) if sys.argv[2] == "rotated" else None
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template",
                                            query_prologue=prologue)
    return attended.astype(jnp.float32).sum()

step = owned_program(jax.value_and_grad(loss, argnums=(0, 1, 2)))
mode = refusals.certifying_aside() if sys.argv[1] == "captured" else contextlib.nullcontext()
with (lowering_for("sm90"), mgpu_core.artificial_shared_memory_limit(gpu_target("sm90").shared_limit),
      lowering_events() as (_, _, events)):
    placed = NamedSharding(jax.sharding.get_mesh(), PartitionSpec())
    heads = [jax.ShapeDtypeStruct((1, 512, count, 64), jnp.bfloat16, sharding=placed) for count in (4, 2, 2)]
    shapes = [*heads, *(jax.ShapeDtypeStruct((512, 32), jnp.float32, sharding=placed),) * 2]
    with mode:
        traced = step.trace(*shapes)
    replayed = Counter(events)
    lowered = traced.lower()
    assert not refusals.refused_in(lowered), refusals.refused_launches()
    found = sorted([each.op, each.pulled, sorted((name, b.registers, b.frame, b.threads, b.spills, b.refused)
                                                 for name, (_, b) in each.kernels.items())]
                   for each in report.certifications())
calls = [[c.kind, c.name, c.config, str(c.signature)] for c in kernel_calls(lowered)]
print(json.dumps({"program": calls, "certified": found, "uncertified": list(report.uncertified().values()),
                  "replayed": replayed, "lowered": Counter(events) - replayed}))
"""


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    """One cold standalone prepare, including the refused rungs its trace stepped past."""
    return fresh(GRADIENT, "captured", "plain", platforms="cpu",
                 cache_dir=tmp_path_factory.mktemp("captured"), flags=keeping_picks())


@pytest.mark.parametrize("prologue", ["plain", "rotated"])
def test_a_templates_gradient_certified_aside_lowers_as_certified_in_turn_and_certifies_its_kernels(
        prologue, captured, tmp_path):
    """The settled program and all certifications, including refused rungs and the launches its derivation
    weighed that no trace called (a rotated query's forward without its prologue), must match: a warm start
    reads every verdict a cold one's derivation read (row 6593)."""
    (tmp_path / "captured").mkdir()
    (tmp_path / "inline").mkdir()
    if prologue != "plain":
        captured = fresh(GRADIENT, "captured", prologue, platforms="cpu", cache_dir=tmp_path / "captured",
                         flags=keeping_picks())
    inline = fresh(GRADIENT, "certified", prologue, platforms="cpu", cache_dir=tmp_path / "inline",
                   flags=keeping_picks())
    assert captured["program"] == inline["program"]
    assert captured["certified"] and captured["certified"] == inline["certified"]
    assert not captured["uncertified"] and not inline["uncertified"], (captured, inline)


def test_a_programs_kernels_certified_aside_are_lowered_once(captured):
    """The program must reuse its own certification lowerings before a training runtime starts."""
    assert captured["replayed"].get("miss"), captured
    assert captured["lowered"].get("hit") and not captured["lowered"].get("miss"), captured


def test_a_launchs_trace_reads_the_gpu_it_lowers_for_inside_a_lowering():
    """Inside a lowering (`mlir.lower_fun`: a merged decode's padded call), MLIR's insertion point's block is
    detached. Whether a launch's trace lowers its kernels for a device (`report._traced_for`) reads the
    trace's target, never that point (row 17282: Mosaic GPU's `get_arch` raised there, and a split decode
    attention's launches never compiled)."""
    from jax._src.interpreters import mlir as jax_mlir
    from jax.extend.mlir import ir
    from jax.extend.mlir.dialects import func
    from kernel_compile import compile_only_gpus

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import report

    sm90, sm100 = (compile_only_gpus(chip)[0] for chip in ("sm90", "sm100"))
    with jax_mlir.make_ir_context(), ir.Location.unknown(), generation.assumed("sm90"):
        detached = func.FuncOp("detached", ir.FunctionType.get([], []))
        with ir.InsertionPoint(detached.add_entry_block()):
            assert report._traced_for(sm90) and not report._traced_for(sm100)


def test_a_program_launching_no_kernel_runs_without_loading_certification():
    """Kernel certification (`report`: a launch's kernels compiled alone, their binaries read, a spilling
    config refused) loads where a launch traces: a dense layer's program on a CPU, which launches no
    template's kernel, traces, compiles and runs with it never imported (its refusals and blocks read in
    `refusals` alone), so certification's code is none of such a run's inputs."""
    loaded = fresh("import json, sys\n"
                   "import jax, jax.numpy as jnp\n"
                   "from dew.nn.dense import Dense\n"
                   "from dew.nn.kernels.options import program\n"
                   "layer = Dense(16)\n"
                   "params = layer.init(jax.random.key(0), jnp.ones((4, 8)))\n"
                   "program(layer.apply)(params, jnp.ones((4, 8))).block_until_ready()\n"
                   "print(json.dumps('dew.nn.kernels.templates.report' in sys.modules))\n")
    assert loaded is False

