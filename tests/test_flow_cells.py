"""A GPU flow's runner (tests/gpu_flow.py) on cells whose outcomes are known: every cell runs, every
failure is kept and raised together, a cell's own skip is reported and the cells after it still run,
and a flow of no cell that runs is skipped, never passed."""


import gpu_flow
from gpu_flow import Cell, run_cells


def test_a_cell_compiling_at_its_run_names_its_arms_compiled_at_run_not_unprepared(tmp_path, monkeypatch):
    """In a GPU tier part's run, a cell its prepare passed by (`Cell.at_run`: a derivative contract's, which
    runs its programs at every order) reaches arms its prepare never compiled: each is named compiled at run
    on its GPU as its prepare declared (`truths_ahead.AT_RUN`), and none unprepared;
    the same arm in a cell its prepare should have reached is named unprepared (row 14626: the fused router's
    contract cells, at_run, named the router matrix unprepared)."""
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
