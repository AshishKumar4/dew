"""Flows of the suite run again in a process that computes as a user's does
(`lane_environment.users_process`).

The suite's processes sum a CPU's float32 products in float64 (Dew's test setting, docs/design/testing.md).
Every program a test builds outside check 1's arms is the wide one: a training step's shapes and placements,
a plan's footprint, a partitioning. Each flow here is a test of another
file, run whole by pytest in a child process on the CPU with the suite's devices and none of its arithmetic,
so a crash or a refusal on the path a library process takes fails a train. Each is the test that first
showed a class the whole suite run without the setting found (row 5438 and its kin, rows 5422 to 5442); a
class whose fix is not in yet adds its flow with it."""

import json
import os
import sys
from pathlib import Path
from xml.etree import ElementTree

import jax
import pytest
import test_sd3_source
from lane_environment import configured, users_process
from process_support import relayed
from tool_support import load

invocation = load("invocation", "tools/armada")
"""What CI's test process is started with: what a task's pytest never inherits (`UNKEYED`)."""

FLOWS = (
    # A T5 tower's attention over 256 keys summed in fp32, the reference route's in blocks of keys and the
    # selector's own (row 13655, train 1373's F5).
    test_sd3_source.test_the_published_t5_tower_over_its_whole_window_is_on_par_with_the_reference,
)
"""The flows, each another file's test function that went red in a user's process in CI (Nov 6 to Dec 3):
each case of it that went red runs in a child of its own (`CASES`)."""

CASES = {test_sd3_source.test_the_published_t5_tower_over_its_whole_window_is_on_par_with_the_reference:
         ("auto",)}
"""The cases a flow runs one to a child, by their ids."""

TARGETS = [(flow, case) for flow in FLOWS for case in CASES.get(flow, (None,))]
"""Each flow, or each of its cases (`CASES`), as one test."""

NAMES = [flow.__name__ + ("" if case is None else f"[{case}]") for flow, case in TARGETS]
"""Each target's name: its flow's, its case's id after it."""

FLOW_SECONDS = 1200.0
"""What a flow's child process has before it is aborted for its stacks (`process_support.relayed`): below
CI's task deadline (tools/armada/session.py's `DEADLINE`), so a flow that hangs fails here with what it
wrote, not as a task cut short."""


def test_the_suite_on_rimes_plugin_runs_as_a_gpu_lane():
    """The suite named on Rime's plugin is set up as it is on XLA's CUDA client: one host device a GPU, steps
    repeatable to the bit. Set up as a CPU's, its exact comparisons failed on an H100."""
    on = {name: configured({"JAX_PLATFORMS": f"{name},cpu", "CUDA_VISIBLE_DEVICES": "0"})
          for name in ("cuda", "rime_cuda")}
    assert on["rime_cuda"] == {**on["cuda"], "JAX_PLATFORMS": "rime_cuda,cpu"}


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="a user's CPU path, which the CPU lane runs")
@pytest.mark.parametrize(("flow", "case"), TARGETS, ids=NAMES)
def test_a_flow_holds_in_a_process_that_computes_as_a_users_does(flow, case, tmp_path):
    """`flow`, a test of the suite, run by pytest in a child process on the CPU with a user's arithmetic:
    every case of it ran and passed, none skipped, each in a process that reports no wide CPU arithmetic, no
    matmul precision of the suite's and the suite's devices (the JUnit property `users_arithmetic`,
    tests/conftest.py), and the child ended clean."""
    tests = Path(__file__).resolve().parent
    report = tmp_path / "flow.xml"
    # The flow whole: what a supervisor's environment would have pytest select or load is no part of it.
    environment = {name: value for name, value in users_process(os.environ).items()
                   if name not in invocation.UNKEYED}
    target = f"{tests.name}/{flow.__module__}.py::{NAMES[TARGETS.index((flow, case))]}"
    ran = relayed([sys.executable, "-m", "pytest", target, "-q", "--no-header", "-p", "no:cacheprovider",
                   f"--junitxml={report}"], environment, timeout=FLOW_SECONDS)
    cases = list(ElementTree.parse(report).iter("testcase"))
    ended = {case.get("name"): [child.tag for child in case if child.tag != "properties"] for case in cases}
    computed = [json.loads(node.get("value")) for case in cases for node in case.iter("property")
                if node.get("name") == "users_arithmetic"]
    assert ran.returncode == 0 and cases and not any(ended.values()), (ran.returncode, ended)
    assert computed == len(cases) * [{"wide_cpu_arithmetic": False, "matmul_precision": None,
                                      "devices": jax.device_count()}]
