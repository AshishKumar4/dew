"""A GPU flow's runner (tests/gpu_flow.py) on cells whose outcomes are known: every cell runs, every
failure is kept and raised together, a cell's own skip is reported and the cells after it still run,
and a flow of no cell that runs is skipped, never passed."""

import inspect

import gpu_flow
import pytest
from generation_support import node_topology
from gpu_flow import Cell, CellsFailed, run_cells


def test_a_flow_runs_every_cell_and_raises_every_failure_together():
    """A failing cell is kept, the cells after it run, and every failure is raised together after the
    last, each by its label."""
    ran = []
    raised_at: list[int] = []

    def failing(name):
        def run():
            ran.append(name)
            raised_at.append(inspect.currentframe().f_lineno + 1)
            raise AssertionError(f"{name} is off")
        return run

    with pytest.raises(CellsFailed) as raised:
        run_cells([Cell("first", failing("first")), Cell("passing", lambda: ran.append("passing")),
                   Cell("last", failing("last"))])
    assert ran == ["first", "passing", "last"]
    assert raised.value.labels == ["first", "last"]
    # Each failure kept with the frame it was raised at, the cell's own (its report names where it failed).
    assert [raised.value.where[label][-1] for label in ("first", "last")] == [(__file__, line)
                                                                              for line in raised_at]


ran_with = []
TOO_WIDE = True


FORMS = {"p": ("plain", 1.0), "s": ("scaled", 2.0)}


@pytest.mark.parametrize("width", [64, pytest.param(128, marks=pytest.mark.skipif(TOO_WIDE, reason="wide"))])
@pytest.mark.parametrize(("form", "scale"), FORMS.values(), ids=FORMS)
def gridded(form, scale, width, fixture):
    """A cell function whose test kept its grid in its own marks."""
    ran_with.append((form, scale, width, fixture))


def test_a_prepares_flow_counts_the_cells_it_defers_to_its_run(monkeypatch):
    """In a GPU tier part's prepare a cell with nothing to compile ahead (`Cell.at_run`) is deferred to its
    run, and the flow's counts say so (`deferred`), so a prepare that ran none of its cells' sites reads as
    deferred, never as a flow with no cells (2026-12-01: three test_gpu_attention flows read {0, 0, 0})."""
    import tier_wire

    monkeypatch.setattr(tier_wire, "preparing", lambda: True)
    monkeypatch.setattr(tier_wire, "past_cap", lambda: False)
    gpu_flow.REPORTED.clear()
    run_cells([Cell("ahead", lambda: None), Cell("at its run", lambda: None, at_run="no check-1 site")])
    keys = ("passed", "failed", "skipped", "deferred")
    counted = [{key: run[key] for key in keys} for run in gpu_flow.REPORTED]
    assert counted == [{"passed": 1, "failed": 0, "skipped": 0, "deferred": 1}]
    gpu_flow.REPORTED.clear()


def test_a_cell_compiling_at_its_run_names_its_arms_compiled_at_run_not_unprepared(tmp_path, monkeypatch):
    """In a GPU tier part's run, a cell its prepare passed by (`Cell.at_run`: a derivative contract's, which
    runs its programs at every order) reaches arms its prepare never compiled: each is named compiled at run
    on its GPU as its prepare declared (`truths_ahead.AT_RUN`), and none unprepared;
    the same arm in a cell its prepare should have reached is named unprepared (row 14626: the fused router's
    contract cells, at_run, named the router matrix unprepared at main 1ff3268c8)."""
    import json

    import numpy as np
    import tier_wire
    from reference_error import ahead_arm
    from truths_ahead import AT_RUN, UNPREPARED, compiled_truths

    monkeypatch.setattr(tier_wire, "preparing", lambda: False)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_flow_cells.py::test_flow (call)")

    def doubled(x):
        return x * 2

    def reached(label: str):
        np.testing.assert_array_equal(ahead_arm(doubled, label)(np.ones(3, np.float32)), np.full(3, 2.0))

    records = {}
    for at_run, store in (("no check-1 site", tmp_path / "at-run"), (None, tmp_path / "ahead")):
        with compiled_truths(store, prepare=False, stamp="run"):
            run_cells([Cell("a cell", lambda: reached("an arm"), at_run=at_run)])
        records[at_run] = {name: json.loads((store / name).read_text())["reasons"]
                           for name in (AT_RUN, UNPREPARED) if (store / name).is_file()}
    assert [(name, len(reasons)) for name, reasons in records["no check-1 site"].items()] == [(AT_RUN, 1)]
    assert [(name, len(reasons)) for name, reasons in records[None].items()] == [(UNPREPARED, 1)]


def test_a_cell_failing_by_pytests_own_failures_ends_no_flow_and_is_counted():
    """A cell's `pytest.fail`, and a `pytest.raises` that saw nothing, are its failures (they derive from
    BaseException): each is kept and raised with the rest, the cells after it still run, and the flow's
    counts are reported (`gpu_flow.REPORTED`) however it ends."""
    ran = []

    def unraised():
        with pytest.raises(ValueError):
            ran.append("unraised")

    gpu_flow.REPORTED.clear()
    with pytest.raises(CellsFailed) as raised:
        run_cells([Cell("failed", lambda: pytest.fail("its pool never ended")), Cell("unraised", unraised),
                   Cell("after", lambda: ran.append("after"))])
    assert raised.value.labels == ["failed", "unraised"] and ran == ["unraised", "after"]
    assert [{key: run[key] for key in ("passed", "failed", "skipped")} for run in gpu_flow.REPORTED] == [
        {"passed": 1, "failed": 2, "skipped": 0}]
    gpu_flow.REPORTED.clear()


def test_a_native_mma_sync_fused_backward_is_prepared_only_where_its_copies_lower(tmp_path, monkeypatch):
    """The actual retained 32×32 sm80 cell, not a surrogate: its GPU-only fault stays in the covering,
    its A100 prepare can enter the check, and Hopper never asks to compile that instruction-family pin."""
    import dataclasses

    import test_gpu_attention
    import tier_wire

    from dew.nn.kernels import generation

    cells = gpu_flow.covering(test_gpu_attention.mosaic_cells())
    [fused] = [cell for cell in cells if getattr(cell.run, "func", None) is
               test_gpu_attention._mma_sync_fused_32x32_backward_is_on_par_on_an_a100]
    reached = []
    cell = dataclasses.replace(fused, run=lambda: reached.append(generation.device_generation()))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    monkeypatch.setenv(tier_wire.TOPOLOGY, str(node_topology(tmp_path / "a100", gpu="sm80")))
    with generation.assumed("sm80"):
        run_cells([cell])
    monkeypatch.setenv(tier_wire.TOPOLOGY, str(node_topology(tmp_path / "hopper", gpu="sm90")))
    with generation.assumed("sm90"), pytest.raises(pytest.skip.Exception):
        run_cells([cell])
    assert reached == ["sm80"]


def test_a_classs_covering_holds_every_native_value_and_pair_and_every_named_fault():
    """A class's covering (`gpu_flow.covering`) keeps each cell named for a GPU-only fault, and of the rest
    the fewest whose native axes hold every value and every pair of values the class's cells hold, each
    generation apart; a cell no native axis and no fault distinguishes is the CPU's."""
    def cell(label, generation=None, fault=None, **native):
        return Cell(label, lambda: None, generation, native=native, fault=fault)

    cells = [cell("bf16 forward", launch="forward", dtype="bfloat16"),
             cell("bf16 forward, another shape", launch="forward", dtype="bfloat16"),
             cell("fp16 forward", launch="forward", dtype="float16"),
             cell("bf16 backward", launch="backward", dtype="bfloat16"),
             cell("fp16 backward", launch="backward", dtype="float16"),
             cell("fp16 backward, a hook", launch="backward", dtype="float16"),
             cell("an uneven walk", launch="forward", dtype="bfloat16", fault="uneven walks"),
             cell("an A100's forward", "sm80", launch="forward", dtype="bfloat16")]
    kept = {kept.label for kept in gpu_flow.covering(cells)}
    assert {"an uneven walk", "an A100's forward", "fp16 forward", "bf16 backward"} <= kept
    assert len(kept & {"fp16 backward", "fp16 backward, a hook"}) == 1
    assert not kept & {"bf16 forward", "bf16 forward, another shape"}
    mine = [cell for cell in cells if cell.generation is None]
    held = set().union(*(gpu_flow.held(cell.native) for cell in mine if cell.label in kept))
    assert held >= set().union(*(gpu_flow.held(cell.native) for cell in mine))


def test_the_recurrence_decode_cells_covering_keeps_both_its_idle_row_checks():
    """The recurrence's decode cells (tests/test_gpu_recurrence.py `decode_cells`): an idle row's exact bits,
    run-only, and the drawing rows' check 1 beside it, prepared, each kept by the GPU's covering
    (`gpu_flow.covering`), neither dropped as the other's tie (row 13548, review of 936188b63)."""
    import test_gpu_recurrence

    kept = {cell.label for cell in gpu_flow.covering(test_gpu_recurrence.decode_cells())}
    assert {"the decode kernel leaves an idle row alone",
            "the decode kernel's drawing rows step beside idle ones as with none"} <= kept


def test_the_model_widths_recurrence_cells_programs_fit_a_part_of_an_a100(tmp_path, monkeypatch):
    """The gated delta net's GPU cell at Qwen3.5-27B's widths (tests/recurrence_matrix.py's
    `a_gated_delta_nets_training_step_at_a_models_widths_is_on_par`) prepared as an A100 part prepares it
    (`truths_ahead.prepared` on a compile-only sm80 node, its unit's needs filed, `tier_wire.unit_needs`): its
    float64 truth's program and its terms' program each within a lane of a 40 GB A100's tier (7.1 GiB) by
    their filed admissions, which named them (row 13580: at two rows over 1,024 tokens its terms' program
    asked 40.37 GiB and its truth's 38.9, past the whole device, and left test_gpu_recurrence
    unschedulable)."""
    import json

    import model_flows
    import recurrence_matrix
    import tier_wire
    from truths_ahead import prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin")))
    monkeypatch.setenv(tier_wire.UNIT, "a part")
    monkeypatch.setenv(tier_wire.TRUTHS, str(tmp_path))
    # A prepare's flag set for the prepare alone: left set, the suite reads this test's failed assertions
    # below as a prepare's and reports them skipped (tests/conftest.py's report hook; train 1355's review).
    with monkeypatch.context() as preparing:
        preparing.setenv(tier_wire.PREPARE, "1")
        # No cap inherited (a time, a working set): one the environment set defers the site before its
        # admissions are filed, which this witness does not measure (a review of 60968bbfb).
        preparing.delenv(tier_wire.PREPARE_BY, raising=False)
        preparing.delenv(tier_wire.PREPARE_HOLDS, raising=False)
        with prepared(tmp_path / "sites", stamp="a", target=model_flows.node_target()):
            recurrence_matrix.a_gated_delta_nets_training_step_at_a_models_widths_is_on_par("sm80")
    assert not tier_wire.preparing()
    filed = json.loads(tier_wire.needs_file(tmp_path, "a part").read_text())["programs"]
    asked = {program.get("label"): program["resident"] + program["beside"] + program["temporaries"]
             for program in filed}
    kinds = {kind for label in asked for kind in ("truth", "terms") if kind in str(label)}
    assert kinds == {"truth", "terms"}, asked
    assert max(asked.values()) <= 6 * 2 ** 30, asked


def test_a_cell_that_computes_in_a_parts_prepare_is_deferred_to_its_run(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (`tier_wire.preparing`, its store open), a cell that raises, computing
    where nothing computes, is recorded deferred, where it raised (`tier_wire.DEFERRED`), and the flow
    passes its prepare, its other cells run; outside a prepare the same cell fails its flow (rows 8505 and
    8506: such a cell beside a flow's prepared sites turned its test red in the prepare)."""
    import tier_wire
    from tier_wire import DEFERRED
    from truths_ahead import UNPREPARED, compiled_truths

    def computing():
        raise AttributeError("'jaxlib._jax.Executable' object has no attribute 'local_devices'")

    ran = []
    flow = [Cell("computes", computing), Cell("prepared", lambda: ran.append("prepared"))]
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with compiled_truths(tmp_path, prepare=True, stamp="a"):
        run_cells(flow)
    # Recorded deferred, never unprepared, which would take the test's run off its store (tests/conftest.py).
    assert ran == ["prepared"] and (tmp_path / DEFERRED).is_file() and not (tmp_path / UNPREPARED).exists()
    monkeypatch.delenv(tier_wire.PREPARE)
    with pytest.raises(CellsFailed) as raised:
        run_cells(flow)
    assert raised.value.labels == ["computes"]


def test_two_cells_preparing_one_site_label_fail_the_prepare(tmp_path, monkeypatch):
    """In a GPU tier part's prepare, a second site of a label another cell's prepare began
    (`truths_ahead.SiteCollision`) fails its flow there, never deferred to the run, which would read the
    first site's programs as its own (row 13030: two attention-stability cells of one label, the second's
    run a MissingTruth); the first cell's prepare passes."""
    import store_wire
    import tier_wire
    from truths_ahead import compiled_truths

    def site():
        store_wire.COMPILED.get().compile_site("one label", {}, {})

    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with compiled_truths(tmp_path, prepare=True, stamp="a"), pytest.raises(CellsFailed) as raised:
        run_cells([Cell("first", site), Cell("second", site)])
    assert raised.value.labels == ["second"]


def test_a_cell_past_its_prepares_cap_is_deferred_to_its_run_and_not_run(tmp_path, monkeypatch):
    """In a part's prepare past its cap (`tier_wire.PREPARE_BY`), a flow runs the cells before it and defers
    each after, unrun, to its run (`tier_wire.DEFERRED`, where `tier_wire.CAPPED`), its flow passing its
    prepare: the cells it prepared kept, those it left named unprepared."""
    import json
    import time

    import tier_wire
    from truths_ahead import compiled_truths

    ran = []

    def first():
        ran.append("first")
        monkeypatch.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() - 1.0))

    flow = [Cell("first", first), Cell("second", lambda: ran.append("second")),
            Cell("third", lambda: ran.append("third"))]
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    monkeypatch.setenv(tier_wire.PREPARE_BY, repr(time.monotonic() + 600.0))
    with compiled_truths(tmp_path, prepare=True, stamp="a"):
        run_cells(flow)
    assert ran == ["first"]
    record = json.loads((tmp_path / tier_wire.DEFERRED).read_text())
    assert [(reason["where"], reason["cell"]) for reason in record["reasons"]] == [
        (tier_wire.CAPPED, "second"), (tier_wire.CAPPED, "third")]


def test_a_test_opening_its_own_store_past_its_prepares_cap_is_named_unprepared_and_not_run(tmp_path):
    """In a part's prepare past its cap, a test marked `prepares` (a flow's, which opens its own store, as
    tests/test_gpu_flows.py's does, and starts its compile in its body) is skipped before its body, named
    unprepared where its prepare's records are read (tests/conftest.py's `compiled_ahead`, where
    `tier_wire.CAPPED`), never run past the cap."""
    import json
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    import tier_wire
    from truths_ahead import UNPREPARED

    ran = tmp_path / "ran"
    (tmp_path / "test_own_store.py").write_text(
        "import pathlib\nimport pytest\n\n\n@pytest.mark.prepares\ndef test_flow():\n"
        f"    pathlib.Path({str(ran)!r}).write_text('ran')\n")
    tests = Path(__file__).parent
    # The node's one GPU, as its driver lists it (a prepare counts its run's devices by it).
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "nvidia-smi").write_text("#!/bin/sh\necho 'GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-0)'\n")
    (tools / "nvidia-smi").chmod(0o755)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--rootdir", str(tmp_path),
         "--junitxml", str(tmp_path / "report.xml"),
         "-c", str(tests.parent / "pyproject.toml"), "-p", "conftest", str(tmp_path / "test_own_store.py")],
        env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "JAX_PLATFORMS": "cpu",
             "PYTHONPATH": str(tests), tier_wire.PREPARE: "1",
             tier_wire.TRUTHS: str(tmp_path / "truths"), tier_wire.PREPARE_BY: repr(time.monotonic() - 1.0)},
        capture_output=True, text=True, timeout=600, cwd=tests.parent)
    import xml.etree.ElementTree as ElementTree

    suite = ElementTree.parse(tmp_path / "report.xml").getroot().find("testsuite")
    assert done.returncode == 0 and suite is not None
    assert (suite.get("tests"), suite.get("skipped")) == ("1", "1")
    assert not ran.exists()
    [record] = list((tmp_path / "truths").rglob(UNPREPARED))
    held = json.loads(record.read_text())
    assert (held["test"].endswith("test_own_store.py::test_flow"),
            [reason["where"] for reason in held["reasons"]]) == (True, [tier_wire.CAPPED])


def test_a_cell_raising_after_its_prepare_compiled_its_programs_passes_it_unrecorded(tmp_path, monkeypatch):
    """In a GPU tier part's prepare, a cell that compiled a site and then raised, checking what its prepare
    gives in its programs' place (`ahead_arm`'s zeros), passes its prepare with nothing recorded, its run
    judging it (row 8555: every such cell was recorded deferred and its test named unprepared, falsely);
    a cell whose site's prepare did not finish, its compile raised, its arm's trace raised after its
    truths were written, or a second check's truth trace raised after a first was prepared whole, is
    deferred, its failure recorded where it raised (the review)."""
    import arm_store
    import jax
    import numpy as np
    import tier_wire
    from reference_error import ahead_arm, assert_as_exact
    from tier_wire import DEFERRED
    from truths_ahead import UNPREPARED, CompiledTruths, compiled_truths

    def checked():
        made = ahead_arm(jax.jit(lambda x: x + 1.0), "a checked product")(np.zeros(3, np.float32))
        assert np.asarray(made).tolist() == [1.0, 1.0, 1.0]

    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with compiled_truths(tmp_path, prepare=True, stamp="a"):
        run_cells([Cell("checks its product", checked)])
    assert not (tmp_path / DEFERRED).exists() and not (tmp_path / UNPREPARED).exists()

    def unfinished(store, programs, compiled, host=False):
        raise RuntimeError("its compile failed")

    with monkeypatch.context() as failing:
        failing.setattr(CompiledTruths, "_compiled", unfinished)
        failed = ahead_arm(jax.jit(lambda x: x * 2.0), "a failed product")
        with compiled_truths(tmp_path / "unfinished", prepare=True, stamp="a"):
            run_cells([Cell("compiles nothing", lambda: failed(np.zeros(3, np.float32)))])
    assert (tmp_path / "unfinished" / DEFERRED).is_file()

    # A site whose truths are written and whose arm's trace then raises.
    def traced_badly(*arguments, **options):
        raise RuntimeError("its arm's trace failed")

    def site():
        assert_as_exact(jax.jit(lambda x: x * 2.0), jax.jit(lambda x: x * 2.0),
                        lambda seed: (np.full(3, seed, np.float32),), "a product whose arm failed", seeds=8)

    with monkeypatch.context() as failing:
        failing.setattr(arm_store, "_arm_program", traced_badly)
        with compiled_truths(tmp_path / "arms", prepare=True, stamp="a"):
            run_cells([Cell("traces its arm badly", site)])
    assert (tmp_path / "arms" / DEFERRED).is_file()

    # A check prepared whole, then a second check whose truth's trace raises before it compiles any site.
    def two_checks():
        ahead_arm(jax.jit(lambda x: x + 1.0), "a first product")(np.zeros(3, np.float32))

        def truth(x):
            raise RuntimeError("its truth's trace failed")

        assert_as_exact(jax.jit(lambda x: x * 3.0), jax.jit(lambda x: x * 3.0),
                        lambda seed: (np.full(3, seed, np.float32),), "a product whose truth failed", seeds=8,
                        truth_fn=truth)

    with compiled_truths(tmp_path / "second", prepare=True, stamp="a"):
        run_cells([Cell("prepares one check and fails the next", two_checks)])
    assert (tmp_path / "second" / DEFERRED).is_file()


def test_a_flow_module_importing_gpu_flow_first_imports_in_a_parts_prepare():
    """In a GPU tier part's prepare (`tier_wire.PREPARE`) a module importing gpu_flow first imports: gpu_flow
    read the generation helpers at its import, which in a prepare read model_flows' node target, whose
    module imports gpu_flow, a circular import that refused such a module in every prepare and left its
    sites unprepared (the native certificates on a GH200 tier)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import tier_wire

    done = subprocess.run([sys.executable, "-c", "import gpu_flow"], cwd=Path(__file__).parent,
                          env={**os.environ, tier_wire.PREPARE: "1"}, capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_cell_compiling_at_its_run_is_passed_by_in_a_parts_prepare(tmp_path, monkeypatch):
    """A cell with no check-1 site that declares its programs compiled at its run (`Cell.at_run`: its GPU's
    driver facts, a fresh process) is passed by in a GPU tier part's prepare, neither run nor recorded
    deferred, and its flow passes its prepare; outside a prepare it runs, its failure its flow's (rows 8074,
    8635: every such cell was deferred and its test named unprepared)."""
    import tier_wire
    from tier_wire import DEFERRED
    from truths_ahead import compiled_truths

    ran = []

    def facts():
        ran.append("facts")
        raise AssertionError("no driver facts here")

    flow = [Cell("driver facts", facts, at_run="its GPU's driver facts")]
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with compiled_truths(tmp_path, prepare=True, stamp="a"):
        run_cells(flow)
    assert ran == [] and not (tmp_path / DEFERRED).exists()
    monkeypatch.delenv(tier_wire.PREPARE)
    with pytest.raises(CellsFailed) as raised:
        run_cells(flow)
    assert ran == ["facts"] and raised.value.labels == ["driver facts"]


def test_a_parts_prepare_chooses_kernels_as_its_nodes_gpu(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (`truths_ahead.prepared`, its node an H100) and in a child process of its
    test's (`truths_ahead.of_the_parent`, its store the test's: `for_a_child`), a call reads the node's
    generation and facts, as its run on that GPU does, where its compile-only device, placed off the CPU
    backend, read the bare platform 'gpu' and every kernel that GPU takes refused (rows 8076, 10088; the
    child's, row 10765)."""
    import model_flows
    from generation_support import node_target
    from truths_ahead import for_a_child, of_the_parent, prepared

    from dew.nn.kernels.generation import device_generation, gpu_target

    def reads_the_nodes_gpu():
        target = gpu_target()
        return (device_generation(), target.generation, target.multiprocessors) == ("sm90", "sm90", 132)

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        assert reads_the_nodes_gpu()
        child = for_a_child()
    for name, value in child.items():
        monkeypatch.setenv(name, value)
    with of_the_parent():
        assert reads_the_nodes_gpu()


def test_a_parts_prepare_prepares_its_child_processs_arms(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), a check run in a process of its own, the approximate
    divider's (`test_precision_policy.divides_as_ieee_division_on_an_approximate_divider`), prepares its arms
    in its test's store (`truths_ahead.for_a_child`, `of_the_parent`), its failure on their zeros passing the
    prepare: it was passed by, its run compiling every arm on its held GPU, unprepared and unrecorded, and its
    child computed in the prepare (row 10748)."""
    import model_flows
    import test_precision_policy
    import tier_wire
    from arm_store import armed
    from generation_support import node_target
    from truths_ahead import CompiledTruths, prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        test_precision_policy.divides_as_ieee_division_on_an_approximate_divider()
    edges = test_precision_policy.EDGES + test_precision_policy.APPROXIMATELY
    assert CompiledTruths(tmp_path / "store", prepare=False, stamp="a").holds(armed(edges))


def test_a_parts_prepare_draws_an_nvfp4_tiles_values_on_the_host(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), the NVFP4 tile of quantized values
    (`test_algebra_bits._quantized_values`) is drawn and its arms prepared, nothing computed on the
    compile-only GPU its default device is: its draw ran eagerly there and raised "'Executable' object has no
    attribute 'local_devices'", naming its test unprepared (row 8617)."""
    import model_flows
    import test_algebra_bits
    import tier_wire
    from arm_store import armed
    from generation_support import node_target
    from truths_ahead import CompiledTruths, prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        assert test_algebra_bits._quantized_values().shape == (256, 64)
    # Each of its arms prepared in the store, as the run reads them (row 11747).
    store = CompiledTruths(tmp_path / "store", prepare=False, stamp="a")
    assert all(store.holds(armed(f"an NVFP4 tile's values, {step}")) for step in ("quantized", "decoded"))


def test_a_parts_prepare_prepares_the_apg_edges_arms(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), the numerics flow's APG cell
    (`test_guidance.apg_holds_its_projection_at_its_ranges_edges`) prepares each edge's arm in the store: its
    arm closed over the guidance's process, an object no statement holds, and the GH200 prepare named the cell
    unprepared, "its arm has no statement of what it computes" (DC-numerics-vocab-1-gh200)."""
    import model_flows
    import test_guidance
    import tier_wire
    from arm_store import armed
    from generation_support import node_target
    from gpu_flow import Cell, run_cells
    from truths_ahead import CompiledTruths, prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        run_cells([Cell("APG at its range's edges",
                        test_guidance.apg_holds_its_projection_at_its_ranges_edges)])
    store = CompiledTruths(tmp_path / "store", prepare=False, stamp="a")
    assert all(store.holds(armed(f"APG at {name}")) for name in test_guidance.APG_EDGES)


def test_a_parts_prepare_compiles_a_site_calling_the_host_at_its_run(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100, the process's backend a CPU's), a site whose program
    calls back to the host (a reference through `jax.pure_callback`, as Dory's torch gradients) is written to
    compile at its run on its GPU: a host callback is lowered by the backend it runs on, absent here, and the
    prepare raised "Unknown backend: 'gpu' requested" (row 11497)."""
    import jax
    import jax.numpy as jnp
    import model_flows
    import numpy as np
    from generation_support import node_target
    from truths_ahead import prepared

    shape = jax.ShapeDtypeStruct((3,), jnp.float32)

    def doubled(x):
        return jax.pure_callback(lambda value: np.asarray(value) * 2, shape, x)

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    with prepared(tmp_path / "store", stamp="a", target=node_target()) as store:
        store.compile_site("a site calling the host", {"doubled": (doubled, [shape])}, {})
        assert store.at_run("a site calling the host") is not None


@pytest.mark.parametrize(("gpu", "kernel", "causal"),
                         [("sm90", "cudnn", False), ("sm100", "flash_inference", True)],
                         ids=["cudnn-traced", "flash-lowered"])
def test_a_parts_prepare_writes_an_arm_it_cannot_lower_at_run_and_compiles_its_sites_others_ahead(
        tmp_path, monkeypatch, gpu, kernel, causal):
    """In a GPU tier part's prepare, a site whose Dew arm calls a kernel the prepare's compile refuses
    (`selection.Unlowerable`) writes that arm alone to compile at its run and compiles the site's XLA
    reference ahead: on an H100 node cuDNN's attention, refused as it traces (a cuDNN plan holds to its GPU's
    model; the refusal aborted the site's every arm, an A100 tier naming its cuDNN cells' arms unprepared,
    MAINGPU-2b1b88c39), and on a B200 node, a GPU FlashAttention's wheel holds no code for,
    'flash_inference' undifferentiated, its forward staged and refused as it lowers
    (`attention.unlowered_launch`; the refusal at lowering aborted the site, head review)."""
    import jax
    import jax.numpy as jnp
    import model_flows
    import tier_wire
    from arm_store import _unlowered_arm, armed
    from contract_support import normal_drawn
    from generation_support import node_target
    from reference_error import assert_as_exact
    from truths_ahead import CompiledTruths, arm_role, prepared

    from dew.nn.attention import scaled_dot_product_attention

    def attend(implementation):
        return jax.jit(lambda q, k, v: scaled_dot_product_attention(q, k, v, causal=causal,
                                                                    implementation=implementation))

    draw = normal_drawn(0xC0D, *((1, 128, 2, 64),) * 3, dtype=jnp.bfloat16)
    dew, xla = attend(kernel), attend("xla")
    label = f"{kernel} beside XLA"
    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu=gpu)))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        assert_as_exact(dew, xla, draw, label, seeds=8)
    store = CompiledTruths(tmp_path / "store", prepare=False, stamp="a")
    arms = armed(label)
    assert store.at_run(_unlowered_arm(arms, arm_role("dew", dew, label))) is not None
    assert store.at_run(_unlowered_arm(arms, arm_role("reference", xla, label))) is None
    assert store.holds(arms) and store.at_run(arms) is None


def test_a_parts_prepare_passes_by_its_cells_placed_on_the_hosts_cpu(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), the numerics flows' cells placed on the host's CPU, a
    projection and the norm seams, are passed by, none recorded deferred: the prepare chooses every kernel as
    on its GPU, so their CPU programs took Triton kernels that do not lower on a CPU, raised, and named their
    tests unprepared (row 10764)."""
    import model_flows
    import test_gpu_numerics
    import tier_wire
    from generation_support import node_target
    from tier_wire import DEFERRED
    from truths_ahead import prepared

    monkeypatch.setenv(model_flows.TOPOLOGY, str(node_topology(tmp_path / "topology.bin", gpu="sm90")))
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    with prepared(tmp_path / "store", stamp="a", target=node_target()):
        run_cells([*test_gpu_numerics.projection_cells(), *test_gpu_numerics.seams_cells(None)])
    assert not (tmp_path / "store" / DEFERRED).exists()


