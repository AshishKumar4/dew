"""Mosaic GPU launches at their deepest legal ring compiled spill-free on CPU (`rings.drain`)."""

import dataclasses
import functools

import jax.numpy as jnp
import pytest
from fla_gdn_support import KernelCase
from generation_support import COMPILES_ON_CPU
from kernel_compile import capability, compile_mosaic_kernels, gate_generations, mosaic_failures
from test_attention_mosaic import _residuals
from test_recurrence_mosaic import resource_operands

from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import attention as template, attention_mosaic, attention_mosaic_program
from dew.nn.kernels.templates.recurrence import template as recurrence

pytestmark = pytest.mark.kernel
QUERIES = 8192
FAMILY_GPUS = frozenset(("sm80", "sm86", "sm90", "sm100", "sm120"))


def deepest(op, ba, config, target):
    """Deepen `config.stages` while legal and shared memory strictly grows."""
    def allocations(at):
        if isinstance(op, recurrence.Mosaic):
            return tuple(launch.shared for launch in op.launches(ba, at, target, backward=False))
        return (op.staged_bytes(ba, at, target),)

    while True:
        deeper = dataclasses.replace(config, stages=config.stages + 1)
        if not op.legal(ba, deeper, target):
            return config
        if not any(after > before for before, after in zip(allocations(config), allocations(deeper),
                                                           strict=True)):
            raise AssertionError(
                f"{type(op).__name__} stages no more at {deeper.stages} than {config.stages}")
        config = deeper


def _attention(pass_: str, width: int):
    spans = template.spans(QUERIES, QUERIES, 1, causal=True)
    query = jnp.zeros((1, QUERIES, 4, width), jnp.bfloat16)
    key = jnp.zeros((1, QUERIES, 2, width), jnp.bfloat16)
    if pass_ == "forward":
        op, args = attention_mosaic._forward_call(query, key, key, spans, None, scale=None,
                                                  natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, residuals=template.Kept.OUTPUT, interpret=False)
    else:
        op, args = attention_mosaic._backward_call(query, key, key, spans, None, query,
                                                   _residuals(query.shape), accurate=False, scale=None,
                                                   natural=attention_mosaic.NATURAL)
        ba = op.bind(*args, interpret=False)
    return op, ba, op.derived(ba, generation.gpu_target())


def _recurrence(name: str, dtype):
    ba = recurrence.MOSAIC.bind(*resource_operands(name, dtype, 1, 4096), None, bound=1.0)
    return recurrence.MOSAIC, ba, recurrence.MOSAIC.derived(ba, recurrence.Mosaic.launched())


def _named(architecture) -> str:
    return min((name for name in targets.TARGETS if capability(name) is not None
                and targets.architecture(name) == architecture), key=capability)


def _takes(name: str):
    def needs(family, architecture) -> bool:
        del family
        with generation.assumed(_named(architecture)):
            op, ba, _ = _recurrence(name, jnp.bfloat16)
            return op.eligible(ba, recurrence.Mosaic.launched())
    return needs


ATTENTION = tuple(g for g in gate_generations(
    scoped=True, tpu=True, by_facts=True,
    needs=lambda family, _: attention_mosaic_program.qualified(family)) if g in FAMILY_GPUS)
ATTENTION_BACKWARD = tuple(g for g in gate_generations(
    tpu=True, by_facts=True,
    needs=lambda family, _: attention_mosaic_program.runs_backward(family)) if g in FAMILY_GPUS)
RECURRENCE = {name: tuple(g for g in gate_generations(scoped=True, needs=_takes(name)) if g in FAMILY_GPUS)
              for name in ("qwen3.5-27b-gdn", "kimi-linear-kda")}
CELLS = {
    "attention forward 128": (lambda: _attention("forward", 128), ATTENTION),
    "attention backward 64": (lambda: _attention("backward", 64), ATTENTION_BACKWARD),
    **{f"recurrence {name}": (functools.partial(_recurrence, name, jnp.bfloat16), gens)
       for name, gens in RECURRENCE.items()},
}


def _cells_by_generation() -> list[tuple[str, tuple[str, ...]]]:
    grouped: dict[str, list[str]] = {}
    for cell, (_, names) in CELLS.items():
        for name in names:
            grouped.setdefault(name, []).append(cell)
    return [(name, tuple(cells)) for name, cells in grouped.items()]


CELL_BATCHES = _cells_by_generation()


@COMPILES_ON_CPU
@pytest.mark.parametrize(("generation_name", "cells"), CELL_BATCHES, ids=[n for n, _ in CELL_BATCHES])
def test_a_launch_at_its_deepest_ring_compiles_within_its_resources(generation_name, cells):
    """Each cell's certified tile deepened to its SMEM-legal maximum compiles spill-free."""
    with generation.assumed(generation_name):
        target = generation.gpu_target()
        cases = []
        for cell in cells:
            op, ba, config = CELLS[cell][0]()
            assert config is not None, f"{cell} derives no config on {generation_name}"
            _, shapes = op.lowering(ba, config)

            def launch(*arrays, op=op, ba=ba, cell=cell):
                certified = op.taken(ba)
                assert certified is not None, f"certification holds no config of {cell} on {generation_name}"
                lowered, _ = op.lowering(ba, deepest(op, ba, certified, target))
                return lowered(*arrays)

            cases.append(KernelCase(f"{cell} at its certified tile's deepest ring",
                                    lambda launch=launch, shapes=shapes: (launch, shapes)))
        found = compile_mosaic_kernels(cases, generation_name)
    failed = mosaic_failures(found)
    assert not failed, "\n".join(failed)
