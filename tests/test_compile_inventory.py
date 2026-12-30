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
    and whose code spells none, a projection's whose GPU target is its fixture's, and a quantized decode's
    asking the planner of an `sm_90a` are listed, each once, by its function, its parameters apart; a decode
    write on the host (`test_recurrence`) is not. A file that fails to collect fails the inventory and lists
    nothing, where a shorter list would leave its tests out of a pin's check."""
    tests = INVENTORY.parent
    found = _listed(*(tests / f"test_{name}.py" for name in ("declared_cells_memory", "recurrence",
                                                             "projection_shards", "rime_composites")))
    assert found.returncode == 0, found.stderr[-4000:]
    listed = found.stdout.splitlines()
    assert listed == sorted(set(listed)), listed
    stating = {
        "tests/test_declared_cells_memory.py::"
        "test_a_gated_stacks_backward_holds_no_layers_outputs_past_its_layer",
        "tests/test_projection_shards.py::"
        "test_a_projection_no_launch_takes_reduce_scatters_its_weight_gradient_to_its_placement",
        "tests/test_rime_composites.py::test_a_quantized_decode_reads_both_cache_scales_before_its_sink"}
    assert stating <= set(listed), stating - set(listed)
    assert not [line for line in listed if line.startswith("tests/test_recurrence.py") or "[" in line], listed

    broken = tmp_path / "test_broken.py"
    broken.write_text("import dew.no_such_module\n\n\ndef test_nothing():\n    pass\n")
    failed = _listed(tests / "test_recurrence.py", broken)
    assert (failed.returncode, failed.stdout) == (1, ""), failed.stderr[-4000:]
