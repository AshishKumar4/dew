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
from dew.nn.kernels.templates import report
from dew.training.ahead import lowering_for

def loss(query, key, value):
    attended = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
    return attended.astype(jnp.float32).sum()

step = owned_program(jax.value_and_grad(loss, argnums=(0, 1, 2)))
mode = report.certifying_aside() if sys.argv[1] == "captured" else contextlib.nullcontext()
with (lowering_for("sm90"), mgpu_core.artificial_shared_memory_limit(gpu_target("sm90").shared_limit),
      lowering_events() as (_, _, events)):
    placed = NamedSharding(jax.sharding.get_mesh(), PartitionSpec())
    shapes = [jax.ShapeDtypeStruct((1, 512, heads, 64), jnp.bfloat16, sharding=placed) for heads in (4, 2, 2)]
    with mode:
        traced = step.trace(*shapes)
    replayed = Counter(events)
    lowered = traced.lower()
    assert not report.refused_in(lowered), report.refused_launches()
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
    return fresh(GRADIENT, "captured", platforms="cpu", cache_dir=tmp_path_factory.mktemp("captured"),
                 flags=keeping_picks())


def test_a_templates_gradient_certified_aside_lowers_as_certified_in_turn_and_certifies_its_kernels(
        captured, tmp_path):
    """The settled program and all certifications, including refused rungs, must match."""
    inline = fresh(GRADIENT, "certified", platforms="cpu", cache_dir=tmp_path, flags=keeping_picks())
    assert captured["program"] == inline["program"]
    assert captured["certified"] and captured["certified"] == inline["certified"]
    assert not captured["uncertified"] and not inline["uncertified"], (captured, inline)


def test_a_programs_kernels_certified_aside_are_lowered_once(captured):
    """The program must reuse its own certification lowerings before a training runtime starts."""
    assert captured["replayed"].get("miss"), captured
    assert captured["lowered"].get("hit") and not captured["lowered"].get("miss"), captured


