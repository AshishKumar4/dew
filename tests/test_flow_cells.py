"""A GPU flow's runner (tests/gpu_flow.py) on cells whose outcomes are known: every cell runs, every
failure is kept and raised together, a cell's own skip is reported and the cells after it still run,
and a flow of no cell that runs is skipped, never passed."""


import gpu_flow
import pytest
from generation_support import node_topology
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


def test_a_second_site_of_one_label_fails_its_prepare_never_passing_on_its_zeros(tmp_path):
    """A prepare meeting a second check-1 site of a label its store compiled (`SiteCollision`) is a red, never
    a check of its zeros passed for its run to judge (`CompiledTruths.judged_its_zeros`, tests/conftest.py's
    `judged_on_zeros`): its run would read the first site's programs as the second's truths. Both sites
    finished their prepare's bookkeeping (each label tried and done once), which alone would pass it."""
    import jax
    import numpy as np
    from truths_ahead import SiteCollision, compiled_truths, named

    inputs = np.ones(3, np.float32)
    programs = {named("truth", inputs): (lambda x: x * 2, [jax.ShapeDtypeStruct((3,), np.float32)])}
    held = {name: {"constants": []} for name in programs}
    with compiled_truths(tmp_path / "store", prepare=True, stamp="a") as store:
        with store.preparing("a site"):
            store.compile_site("a site", programs, held)
        with pytest.raises(SiteCollision) as collision, store.preparing("a site"):
            store.compile_site("a site", programs, held)
        assert not store.judged_its_zeros(collision.value)


def test_a_gpu_part_runs_its_own_generations_cells_alone(tmp_path, monkeypatch):
    """An H100's tier part runs its own generation's cells and passes an A100's by, a Triton cell's too,
    which the A100's tier runs natively: an H100 ran it, compiling the A100's Triton tiles for sm_90, a
    kernel no route of either GPU takes."""
    import tier_wire

    reached = []
    monkeypatch.setenv(tier_wire.PREPARE, "1")
    monkeypatch.setenv(tier_wire.TOPOLOGY, str(node_topology(tmp_path / "hopper", gpu="sm90")))
    cells = [Cell(f"a Triton cell on {name}", lambda name=name: reached.append(name), name)
             for name in ("sm80", "sm90")]
    assert run_cells(cells) == ["a Triton cell on sm80"]
    assert reached == ["sm90"]
    # In a tier, one its test's marks do not name is a cell no GPU runs, and red.
    named = gpu_flow.NAMED.set(frozenset({"sm90"}))
    try:
        with pytest.raises(gpu_flow.CellsFailed):
            run_cells(cells)
    finally:
        gpu_flow.NAMED.reset(named)


def test_the_library_attention_parts_run_packed_and_wide_heads_on_hopper(monkeypatch):
    """Exercise the actual covering and partitioning, including a skip beside passing cells."""
    import dataclasses

    import generation_support
    import test_gpu_attention as attention
    import test_kernels as kernels

    packed = kernels.cudnn_runs_a_calls_packed_documents_on_par
    wide = kernels.fused_kernels_are_as_exact_as_the_xla_kernel_from_float64
    seen = set()

    def exercise(cell):
        axes = cell.native
        seen.add((axes["check"], axes.get("implementation"), axes.get("width") or axes.get("head_dim")))

    monkeypatch.setattr(generation_support, "here", lambda: "sm90")
    cells = attention._fused_cells()
    parts = [gpu_flow.parted(cells, part, attention.FUSED_PARTS)
             for part in range(attention.FUSED_PARTS)]
    runs = [dataclasses.replace(cell, run=lambda cell=cell: exercise(cell))
            for part in parts for cell in part if cell.generation is not None]
    assert runs
    run_cells(runs)
    assert {(packed.__name__, None, repr(width)) for width in (64, 256)} <= seen
    assert {(wide.__name__, repr(arm), repr(256)) for arm in ("flash", "cudnn")} <= seen
    # A required cell skipped at runtime must not borrow a sibling's success.
    missing = next(cell for cell in runs if cell.native["check"] == packed.__name__)
    with pytest.raises(gpu_flow.CellsFailed) as failed:
        run_cells([dataclasses.replace(cell, run=pytest.skip) if cell is missing else cell for cell in runs])
    assert failed.value.labels == [missing.label]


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


def test_a_parts_prepare_prepares_the_apg_arms(tmp_path, monkeypatch):
    """In a GPU tier part's prepare (its node an H100), the numerics flow's APG cell
    (`test_guidance.apg_holds_its_projection`) prepares each case's arm in the store: its
    arm closed over the guidance's process, an object no statement holds, and the GH200 prepare named the cell
    unprepared, "its arm has no statement of what it computes"."""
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
        run_cells([Cell("APG's projection", test_guidance.apg_holds_its_projection)])
    store = CompiledTruths(tmp_path / "store", prepare=False, stamp="a")
    assert all(store.holds(armed(f"APG at {name}")) for name in test_guidance.APG_CASES)


