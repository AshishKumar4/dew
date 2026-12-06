"""The pytest plugin that keeps one cell of a check-1 site's test (tools/armada/planning.py's `cell_entries`).

    python -m pytest -p cells --ci-cell=halved tests/test_site.py::test_cells

with tools/armada on the path, as a cell's own map task runs it (running.py's `cell_selected`): its task
selects the site's test whole, and this keeps the parameter whose id is the cell's and deselects the rest.
The cell is read off the site's judge's last row, so the test may no longer hold it (a parameter renamed or
removed since): then every parameter is skipped and the task draws nothing, its draws the site's later
waves' where its judge asks for them, as for any cell with no task of its own (row 15550: a node id of a
cell no longer collected reached pytest and found no node).
"""

import pytest


def pytest_addoption(parser):
    parser.addoption("--ci-cell", help="the parameter id of the one cell of the selected site's test to run")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    cell = config.getoption("ci_cell")
    if cell is None:
        return
    kept = [item for item in items if getattr(getattr(item, "callspec", None), "id", None) == cell]
    if not kept:
        reason = f"the site's test holds no cell {cell}: its draws are its site's later waves'"
        for item in items:
            item.add_marker(pytest.mark.skip(reason=reason))
        return
    config.hook.pytest_deselected(items=[item for item in items if item not in kept])
    items[:] = kept
