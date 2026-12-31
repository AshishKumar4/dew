"""The tests a Rime release runs at its pin (tests/compile_inventory.py, dew-ops `rime-release.sh check`)."""

import subprocess
import sys
from pathlib import Path

INVENTORY = Path(__file__).resolve().parent / "compile_inventory.py"

TARGETED = '''
import pytest

from dew.nn.kernels.generation import assumed


@pytest.fixture(name="on_hopper")
def _hopper():
    with assumed("sm90"):
        yield


@pytest.fixture
def plain():
    return 1


def interpreted(*, interpret_on_cpu):
    return interpret_on_cpu


@pytest.mark.usefixtures("on_hopper")
def test_by_a_used_fixture():
    pass


class TestByMethod:
    def test_by_its_fixture(self, on_hopper):
        pass


def test_by_an_interpreted_kernel():
    interpreted(interpret_on_cpu=True)


def test_by_a_name_in_capitals():
    assert "SM90"


def test_by_a_word_of_a_name():
    assert "sm90_fp8"


def test_by_an_architecture():
    assert "sm_90a"


def test_on_the_host(plain):
    """Rows of 128 keys, as a host reads them."""
    assert plain + 1 == 2
'''


def _listed(*paths: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(INVENTORY), *map(str, paths)], capture_output=True, text=True,
                          check=False)


def test_the_compile_inventory_lists_tests_whose_generations_the_roster_derives_and_fails_on_a_broken_file(
        tmp_path):
    """The gated stack's backward, whose generations `FAMILIES` derives from the roster (`targets.TARGETS`)
    and whose code spells none, is listed; so is each test that takes its GPU target from a fixture its mark
    uses or a method's argument requests (one registered under another name), interprets a kernel on the
    host as a GPU, or names one in capitals, as a word of a name or by its CUDA architecture;
    a test on the host is not. Each once, by its function, its parameters apart, sorted. A file that fails
    to collect fails the inventory and lists nothing, where a shorter list would leave its tests out of a
    pin's check."""
    targeted = tmp_path / "test_targeted.py"
    targeted.write_text(TARGETED)
    found = _listed(INVENTORY.parent / "test_declared_cells_memory.py", targeted)
    assert found.returncode == 0, found.stderr[-4000:]
    listed = found.stdout.splitlines()
    assert listed == sorted(set(listed)) and not [line for line in listed if "[" in line], listed
    assert ("tests/test_declared_cells_memory.py::"
            "test_a_gated_stacks_backward_holds_no_layers_outputs_past_its_layer") in listed, listed
    # A file outside the rootdir is named by its tests alone (`::test_name`).
    assert sorted(line.split("::", 1)[1] for line in listed if not line.startswith("tests/")) == [
        "TestByMethod::test_by_its_fixture", "test_by_a_name_in_capitals", "test_by_a_used_fixture",
        "test_by_a_word_of_a_name", "test_by_an_architecture", "test_by_an_interpreted_kernel"], listed

    broken = tmp_path / "test_broken.py"
    broken.write_text("import dew.no_such_module\n\n\ndef test_nothing():\n    pass\n")
    failed = _listed(targeted, broken)
    assert (failed.returncode, failed.stdout) == (1, ""), failed.stderr[-4000:]
