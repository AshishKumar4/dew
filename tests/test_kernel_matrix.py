"""Each template kernel family's check-1 matrix (tests/kernel_matrix.py) covers every pair of axis values its
route serves, and nothing it does not: main's GPU tier runs its cells after a publish that reaches the kernels
(after the attention dK escape, where the tier had no GQA width-128 backward cell). A family
whose axes, or whose route's support, change fails here until its cases are regenerated
(`kernel_matrix.covering`)."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import gpu_flow
import kernel_matrix
import pytest

from dew.nn.kernels import generation

TESTS = Path(__file__).resolve().parent


@pytest.mark.parametrize("family", sorted(kernel_matrix.AXES))
def test_a_familys_cells_cover_every_pair_of_axis_values_its_route_offers(family):
    """A family's cells name values of its axes alone and hold every pair of axis values its route's
    derivation offers (`kernel_matrix.supported`, the census of its derivation's offer, cheap enough for each
    commit; the pairs a run's certified launches serve are a tier's census). That each cell is a combination
    the route serves as a run takes it is each cell's own check
    (`test_a_declared_cell_is_a_combination_its_route_serves`)."""
    cells = kernel_matrix.covered(family)
    axes = kernel_matrix.AXES[family]
    unaxed = [label for label, combination in cells
              if set(combination) != set(axes) or any(combination[axis] not in axes[axis] for axis in axes)]
    assert not unaxed, f"{family}'s cells name values outside its axes: {unaxed}"
    held_pairs = set().union(*(gpu_flow.held(combination, values=False) for _, combination in cells))
    missing = kernel_matrix.supported_pairs(family, already=held_pairs) - held_pairs
    assert not missing, (f"{len(missing)} pairs of {family}'s axis values its route serves are in no cell, "
                         f"e.g. {sorted(sorted(pair) for pair in missing)[:10]}: regenerate its cases from "
                         f"kernel_matrix.covering({family!r})")


@pytest.mark.parametrize(("family", "label", "combination"),
                         [(family, label, combination) for family in sorted(kernel_matrix.AXES)
                          for label, combination in kernel_matrix.covered(family)],
                         ids=lambda value: value if isinstance(value, str) and ":" in value else None)
def test_a_declared_cell_is_a_combination_its_route_serves(family, label, combination):
    """Each declared cell covers a combination its family's route serves as a run takes it
    (`kernel_matrix.served`: an attention backward's launch form as certification holds it, compiled for the
    cell's GPU), a cell apiece so the certifications spread across groups."""
    axes = kernel_matrix.AXES[family]
    assert kernel_matrix.served(family, tuple((axis, combination[axis]) for axis in axes)), label


def test_every_kernel_choice_is_run_under_test_by_a_familys_matrix():
    """Every choice a dispatch reports (`generation.CHOICES`) is a kernel some family's matrix runs under
    test: the families' CHOICES, each its cell module's, together are `generation.CHOICES` (row 184), so a
    choice added without a matrix fails here. A fused kernel that runs inside another's (a GEMM's prologue
    in the product) may be two families'."""
    modules = (importlib.import_module(module) for module, _ in kernel_matrix.CELLS.values())
    declared = set().union(*(module.CHOICES for module in modules))
    assert declared == generation.CHOICES, (
        f"choices no family's matrix runs: {sorted(generation.CHOICES - declared)}; "
        f"declared, not choices: {sorted(declared - generation.CHOICES)}")


def test_every_kernel_an_op_serves_is_run_under_test_by_a_familys_matrix():
    """Every kernel a dispatch may select for an op (`selection.Op`'s kernels, read from the production
    modules, the generic path that takes what the others turn down left as the reference) is one some
    family's cells run under test, by the families' KERNELS, each cell module's own, which its cells assert
    their routes against (row 4513): a kernel added to an op without a cell fails here."""
    tested: dict[str, set[str]] = {}
    for module, _ in kernel_matrix.CELLS.values():
        for choice, kernels in importlib.import_module(module).KERNELS.items():
            tested.setdefault(choice, set()).update(kernels)
    served = {choice: {kernel.name for op in found for kernel in op.kernels if not kernel.generic}
              for choice, found in kernel_matrix.ops().items()}
    untested = {choice: sorted(kernels - tested.get(choice, set())) for choice, kernels in served.items()
                if kernels - tested.get(choice, set())}
    assert not untested, f"kernels no family's matrix runs under test: {untested}"


SCHEDULED = """
import json
import os

import pins


def pytest_collection_finish(session):
    found = {}
    for item in session.items:
        found[item.nodeid] = {"scheduled": sorted({pins.NATIVE if on == "any" else on.split("x")[0]
                                                   for on in pins.gpus(item)})}
        if (cells := getattr(getattr(item, "function", None), "part_cells", None)) is not None:
            held = cells(item.callspec.params["part"])
            found[item.nodeid].update(pinned=sorted({cell.generation for cell in held if cell.generation}),
                                      unpinned=any(cell.generation is None for cell in held))
    with open(os.environ["FLOW_SCHEDULE"], "w") as out:
        json.dump(found, out)
"""
"""A pytest plugin writing each test collected: the generations whose GPUs a GPU tier runs it on, by the
tier's own reading of its marks (tools/armada/pins.py's `gpus`), and, for a part of a flow
(`gpu_flow.in_parts`), the generations its cells are pinned to and whether it holds an unpinned one, to the
file `FLOW_SCHEDULE` names."""

GPU_FLOWS = sorted(str(path.relative_to(TESTS.parent)) for path in TESTS.glob("test_gpu_*.py"))
"""The GPU tier's flow files, whose every flow in parts the part schedule check reads."""


def _scheduled(targets: list[str], tier: str, tmp_path: Path) -> dict[str, dict]:
    """Each test of `targets` (node ids or files) pytest collects under `tier`'s selection (`-m gpu`,
    `-m tpu`), whole or in parts (`[part0]` and on), by node id: what `SCHEDULED` writes of it."""
    (tmp_path / "flow_schedule.py").write_text(SCHEDULED)
    out = tmp_path / "scheduled.json"
    path = os.pathsep.join([str(tmp_path), str(TESTS.parent / "tools" / "armada"),
                            os.environ.get("PYTHONPATH", "")])
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-p",
               "flow_schedule", "-m", tier, *targets]
    collected = subprocess.run(command, cwd=TESTS.parent, capture_output=True, text=True, check=False,
                               env={**os.environ, "PYTHONPATH": path, "FLOW_SCHEDULE": str(out)})
    assert out.exists(), (collected.stdout[-2000:], collected.stderr[-2000:])
    return json.loads(out.read_text())


@pytest.mark.parametrize(("flows", "tier"), [(kernel_matrix.FLOWS, "gpu"), (kernel_matrix.TPU_FLOWS, "tpu")],
                         ids=["gpu", "tpu"])
def test_every_matrix_flow_is_a_test_its_tier_selects(flows, tier, tmp_path):
    """Every family with cells a tier's devices run (`cells_on`) has its flow there (`FLOWS`,
    `TPU_FLOWS`: node ids by family), the one place they run: eleven families once had none, and their cells
    ran nowhere. Each flow is a test pytest collects under the tier's selection (`-m gpu`, `-m tpu`), whole
    or in parts, so the tier runs what the matrix declares (a helper's name, or an unmarked test, would run
    nothing)."""
    unflowed = sorted(family for family in kernel_matrix.CELLS
                      if family not in flows and kernel_matrix.cells_on(family, tier))
    assert not unflowed, f"families whose {tier} cells no flow runs: {unflowed}"
    found = {node.split("[")[0] for node in _scheduled(list(flows.values()), tier, tmp_path)}
    missing = sorted(set(flows.values()) - found)
    assert not missing, missing


def test_a_gpu_flow_runs_on_the_gpus_of_the_cells_it_holds(tmp_path):
    """Each GPU flow runs on the GPUs its cells run on and on no other, as the tier reads its marks: a
    matrix's whole flow on its cells' generations (`FLOWS`, `cells_on`); and each part of every flow in parts,
    any GPU flow file's (`gpu_flow.in_parts`), on each generation its cells are pinned to, and on another only
    where it holds an unpinned cell, which any GPU runs. So no cell goes unrun and no part runs on a GPU
    holding none of its cells (the GEMM kernels flow's parts 1 to 5 once ran on an A100 holding none, every
    part marked for the flow's every generation)."""
    files = {flow.split("::")[0] for flow in kernel_matrix.FLOWS.values()}
    scheduled = _scheduled(sorted({*files, *GPU_FLOWS}), "gpu", tmp_path)
    wrong = {}
    for family, flow in kernel_matrix.FLOWS.items():
        if flow in scheduled:
            held = {cell.generation for cell in kernel_matrix.cells_on(family, "gpu")}
            if set(scheduled[flow]["scheduled"]) != held:
                wrong[flow] = (scheduled[flow]["scheduled"], sorted(held))
    parts = {node: found for node, found in scheduled.items() if "pinned" in found}
    for node, found in parts.items():
        on, pinned = set(found["scheduled"]), set(found["pinned"])
        if not pinned <= on or not (on <= pinned or found["unpinned"]) or (found["unpinned"] and not on):
            wrong[node] = found
    assert parts and not wrong, wrong


@pytest.mark.parametrize("family", [family for family in sorted(kernel_matrix.CELLS)
                                    if kernel_matrix.cells_on(family, "cpu")])
def test_a_matrix_whose_cases_pin_no_device_holds_on_the_cpu(family):
    """Every cell of a family whose cases pin no accelerator (the in-context memories': XLA's arithmetic),
    here, the one place they run (`cells_on`)."""
    gpu_flow.run_cells(kernel_matrix.cells_on(family, "cpu"))
