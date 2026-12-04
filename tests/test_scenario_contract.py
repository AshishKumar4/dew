"""The scenario contract's own functions (tests/scenario_contract.py) on their subjects."""




def test_a_cells_run_and_the_uninterrupted_resume_run_are_whole_its_paused_and_resumed_not(tmp_path):
    """What a cell's run is held to past its steps holds on a run of it from its start to its end in one
    process (`Phase.whole`): its own (`CELL`) and the resume claim's uninterrupted run, which is a first
    cell's own where its scenario trains alone; never its paused run or the one resumed from it (row
    15211)."""
    from scenario_contract import CELL, resumption

    assert CELL.whole
    assert [phase.whole for phase in resumption(tmp_path)] == [True, False, False]
