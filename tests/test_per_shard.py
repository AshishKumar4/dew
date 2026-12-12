"""Every Pallas or FFI kernel runs per shard (docs/design/testing.md, scenarios): each kernel a matrix family
tests (tests/kernel_matrix.py, `CELLS`' modules' `KERNELS`) that its layer's production path runs per shard,
named through that path on a two-device mesh splitting the axes it maps, computes what it computes on one
device by check 1 from float64, its split step moving none of its operands between devices but the moves its
layer intends (`sharded.assert_kernel_runs_per_shard`). Each family states its kernels' cells
(`per_shard(choice, kernel)`, through the layer objects its production path calls); which kernels must have
one is read from production: every kernel a model flow's programs launch split over two devices
(tests/split_flows.py, `split_routes`). A cell runs where its kernel runs: on the CPU's devices where they
interpret it as its generation, on a GPU's (an emulated mesh's among them) where its generation is a GPU's,
on a TPU's where a TPU's."""

import functools
import importlib
import re

import pytest
from generation_support import INTERPRETS
from kernel_matrix import CELLS
from model_flows import FLOWS, flow_flags, flow_named
from sharded import Shard, assert_kernel_runs_per_shard, interprets
from split_flows import SPLIT_ROUTES
from witnessed import witnessed


def kernels() -> list[tuple[str, str, str]]:
    """Every kernel the matrix families test: each family's module, a choice its cells run and a kernel of
    that choice they test (`KERNELS`)."""
    modules = dict.fromkeys(module for module, _ in CELLS.values())
    return [(module, choice, kernel) for module in modules
            for choice, named in importlib.import_module(module).KERNELS.items() for kernel in sorted(named)]


@functools.cache
def stated(module: str, choice: str, kernel: str) -> dict[str, Shard]:
    """The family's per-shard cells of `kernel` (`per_shard`): none where the family states none, a family
    whose kernels no production path runs per shard. Built once a process: its layers' cells take 20 s for
    every family (row 6846), which collection's parameters and each flow's check both read."""
    per_shard = getattr(importlib.import_module(module), "per_shard", None)
    return {} if per_shard is None else per_shard(choice, kernel)


WITNESSED = ("gated_delta_rule-tpu-data", "gated_delta_rule-tpu-fsdp", "nvfp4-packed-data", "qkv-joined-data",
             "grouped_matmul-mosaic-dense-fsdp")
"""Per-shard failures, including a gathered weight's checkpoint name in optimized HLO."""


def cells() -> list:
    """The per-shard cells the families state that went red in CI (`WITNESSED`), as the test's parameters."""
    # A node id of letters, digits, _ and -, as the plan reads ids (tools/armada/ci.py `sites`).
    return witnessed([pytest.param(module, choice, kernel, label,
                                   id=re.sub(r"[^A-Za-z0-9_-]", "_", f"{choice}-{kernel}-{label}"))
                      for module, choice, kernel in kernels() for label in stated(module, choice, kernel)],
                     WITNESSED)


@INTERPRETS
@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("module", "choice", "kernel", "label"), cells())
def test_a_kernel_runs_per_shard(module, choice, kernel, label):
    """One kernel's per-shard cell as the CPU's devices interpret it, as its generation
    (`sharded.interprets`), on a CPU alone (`INTERPRETS`: an accelerator runs its route natively), skipped
    where they do not."""
    shard = stated(module, choice, kernel)[label]
    if not interprets(choice, kernel, shard):
        pytest.skip(f"{choice} {kernel} runs as {shard.target}, which this process does not interpret")
    assert_kernel_runs_per_shard(choice, kernel, shard)


@pytest.mark.parametrize("flow", witnessed([pytest.param(flow.name, id=flow.name) for flow in FLOWS],
                                           ("sinks, the lane's", "sinks, a user's")))
def test_a_kernel_every_split_flow_launches_has_a_cell(flow):
    """Each kernel off the reference path a model flow's programs launch split over two devices
    (`split_routes`, in a process of the flow's own XLA flags, `model_flows.flow_flags`, two devices its
    own) has a per-shard cell: production names the kernels that must run per shard, never a list."""
    from process_support import device_flags, fresh

    flags = device_flags(2, flow_flags(flow_named(flow)))
    launched = {tuple(pair) for pair in fresh(SPLIT_ROUTES, flow, flags=flags, platforms="cpu")}
    held = {(choice, kernel) for module, choice, kernel in kernels() if stated(module, choice, kernel)}
    assert launched <= held, sorted(launched - held)
