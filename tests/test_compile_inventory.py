"""The tests a Rime release runs at its pin (tests/compile_inventory.py, dew-ops `rime-release.sh check`)."""

import subprocess
import sys
from pathlib import Path

INVENTORY = Path(__file__).resolve().parent / "compile_inventory.py"


def _listed(*paths: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(INVENTORY), *map(str, paths)], capture_output=True, text=True,
                          check=False)


def test_the_compile_inventory_lists_tests_whose_generations_the_roster_derives_and_fails_on_a_broken_file(
        tmp_path):
    """The gated stack's backward, whose generations `FAMILIES` derives from the roster (`targets.TARGETS`)
    and whose code spells none, is listed, once, by its function, its parameters apart; a decode write on the
    host (`test_recurrence`) is not. A file that fails to collect fails the inventory and lists nothing,
    where a shorter list would leave its tests out of a pin's check."""
    tests = INVENTORY.parent
    found = _listed(tests / "test_declared_cells_memory.py", tests / "test_recurrence.py")
    assert found.returncode == 0, found.stderr[-4000:]
    listed = found.stdout.splitlines()
    assert listed == sorted(set(listed)), listed
    gated = ("tests/test_declared_cells_memory.py::"
             "test_a_gated_stacks_backward_holds_no_layers_outputs_past_its_layer")
    assert gated in listed, listed
    assert not [line for line in listed if line.startswith("tests/test_recurrence.py") or "[" in line], listed

    broken = tmp_path / "test_broken.py"
    broken.write_text("import dew.no_such_module\n\n\ndef test_nothing():\n    pass\n")
    failed = _listed(tests / "test_recurrence.py", broken)
    assert (failed.returncode, failed.stdout) == (1, ""), failed.stderr[-4000:]
