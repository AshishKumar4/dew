"""The gate's findings as data (tests/reference_error.py `Finding`, `GateFailure`): each names its leaf,
its rule and its measure, larger worse, and a test the gate fails reports them as the JUnit property
`gate_findings` (tests/conftest.py), what a promotion matches a candidate's failures to its parent's by."""

import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from one_draw import assert_as_exact_as_the_reference
from reference_error import GateFailure


def three_times(label):
    """The one-draw rule on Dew three times the reference's error from float64, which it fails."""
    truth = np.linspace(1.0, 2.0, 64)
    reference = truth + 1e-3 * np.cos(np.arange(64))
    assert_as_exact_as_the_reference(truth + 3 * (reference - truth), reference, truth, label)


def test_a_test_the_gate_fails_reports_its_findings_as_a_junit_property(tmp_path):
    """A test failing the one-draw rule at three times the reference's error (`three_times`), in its call
    and, apart, in its teardown: each reports its finding (leaf, rule, measure, phase) as the JUnit
    property `gate_findings`, the measure the finding's own."""
    site = tmp_path / "test_site.py"
    site.write_text(
        "import pytest\n"
        "from test_gate_findings import three_times\n\n\n"
        "@pytest.fixture\n"
        "def torn():\n"
        "    yield\n"
        "    three_times('teardown')\n\n\n"
        "def test_call():\n"
        "    three_times('call')\n\n\n"
        "def test_teardown(torn):\n"
        "    pass\n")
    report = tmp_path / "report.xml"
    tests = Path(__file__).resolve().parent
    path = os.pathsep.join([str(tests), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider",
                           "-o", "junit_family=xunit1", f"--junitxml={report}", str(site)], cwd=tmp_path,
                          env={**os.environ, "PYTHONPATH": path})
    assert done.returncode == 1
    found = {}
    for case in ElementTree.parse(report).iter("testcase"):
        for node in case.iter("property"):
            if node.get("name") == "gate_findings":
                found[case.get("name")] = json.loads(node.get("value"))
    assert [(item["leaf"], item["rule"], item["phase"]) for item in found["test_call"]] == [
        ("call", "pooled", "call")]
    assert [(item["leaf"], item["rule"], item["phase"]) for item in found["test_teardown"]] == [
        ("teardown", "pooled", "teardown")]
    with pytest.raises(GateFailure) as raised:
        three_times("call")
    assert found["test_call"][0]["measure"] == raised.value.findings[0].measure


def test_a_skip_or_a_failure_outside_the_gate_loads_no_gate(tmp_path):
    """The report hook reads a test's GateFailure only where the gate is loaded: a skipped or failed test
    that never imported it loads none, so the files whose tests skip are not keyed on the gate's every
    change in the test cache (30 of main's 2,204 rows were, 10-29). Nor does the run's end load Hypothesis,
    from which none of them drew."""
    site = tmp_path / "test_site.py"
    site.write_text("import atexit\nimport sys\nimport pytest\n\n\n"
                    "atexit.register(lambda: print('hypothesis' in sys.modules))\n\n\n"
                    "def test_skipped():\n    pytest.skip('not here')\n\n\n"
                    "def test_failed():\n    assert False\n\n\n"
                    "def test_after():\n    assert 'reference_error' not in sys.modules\n")
    report = tmp_path / "report.xml"
    tests = Path(__file__).resolve().parent
    path = os.pathsep.join([str(tests), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "conftest", "-p", "no:cacheprovider",
                           f"--junitxml={report}", str(site)], cwd=tmp_path, capture_output=True,
                          text=True, env={**os.environ, "PYTHONPATH": path})
    assert done.stdout.splitlines()[-1] == "False", done.stdout
    ended = {case.get("name"): [child.tag for child in case]
             for case in ElementTree.parse(report).iter("testcase")}
    assert done.returncode == 1 and ended == {"test_skipped": ["skipped"], "test_failed": ["failure"],
                                              "test_after": []}, ended


def test_a_reference_exactly_zero_on_a_residue_row_does_not_measure_it():
    """A row float64 sizes zero whose truth is float64's residue (a sum that cancels, 1.6e-40 beside a leaf
    of 1) is a row of float64 zero where the reference is exactly zero on it: its error is the row's
    size by the same arithmetic, so Dew's ordinary rounding there (1e-15) is held by the zero rows' rule
    and not read over the residue's size (ledger 1831); a reference that carries the row still
    measures it."""
    from dew.parity import _paired, leaf_summary

    # Residue rows whose squares fall below float64's normal range, where a size and an error taken by
    # two arithmetics part by more than a rounding.
    residue = [[1.6e-40, -1.6e-40, 1.6e-40], [3e-160, -2e-160, 1e-160], [7e-161, 5e-161, -3e-161],
               [1.1e-159, -9e-160, 4e-161], [2.3e-160, 2.9e-160, -1.7e-160]]
    truth = np.asarray([[1.0, -1.0, 0.5], *residue])
    reference = np.where(np.arange(len(truth))[:, None] == 0, truth, 0.0)
    dew = np.where(np.arange(len(truth))[:, None] == 0, truth, 1e-15)
    mine = leaf_summary(dew, truth)
    paired = _paired("leaf", mine, leaf_summary(reference, truth))
    rows, _, _ = paired.zero_rows
    assert rows.tolist() == list(range(1, len(truth))) and paired.worst < 0
    close = np.where(np.arange(len(truth))[:, None] == 1, [1.6e-40, -1.6e-40, 1.5e-40], reference)
    paired = _paired("leaf", mine, leaf_summary(close, truth))
    rows, _, _ = paired.zero_rows
    assert 1 not in rows.tolist() and paired.worst > 50
