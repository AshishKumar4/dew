"""Dew's CI plan and task on armada (tools/armada/ci.py), on small test files written here."""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import pytest
from armada_support import (
    armada_task,
    cached,
    cached_checkout,
    cached_runs,
    commit,
    interpreter,
    loaded,
    reusable_now,
    written,
)
from tool_support import git

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_task_rows_each_file_red_where_ci_would_fail_and_none_green_on_tests_that_did_not_run(ci, tmp_path):
    """A failed test, a skip on a missing import, a file that does not collect and one whose tests a hook
    drops unreported each turn their own file's row red, a red row naming the tests that failed where they
    alone turned it red and the whole file otherwise; a passing file, an ordinary skip and a file whose every
    test the selection deselected (`-m "not network"`) stay green, timed. A process that dies after its report
    leaves every row it ran red, and a run that writes no report leaves every file red, pytest's exit 0
    though."""
    files = {
        "test_pass.py": "import pytest\ndef test_ok(): pass\n"
                        "def test_skip(): pytest.skip('a GPU test on a CPU run')\n",
        "test_fail.py": "import pytest\ndef test_ok(): pass\n"
                        "@pytest.fixture\ndef broken():\n    yield\n    raise RuntimeError('teardown')\n"
                        "def test_wrong(broken): assert 2 == 3\n",
        "test_runtime.py": "import pytest\ndef test_dependency():\n"
                           "    pytest.importorskip('no_such_module_anywhere', reason='optional package')\n",
        "test_setup.py": "import pytest\n@pytest.fixture\ndef broken(request):\n"
                         "    def final(): raise RuntimeError('finalizer')\n"
                         "    request.addfinalizer(final)\n    raise ValueError('setup')\n"
                         "def test_case(broken): pass\n",
        "test_missing.py": "import pytest\nmissing = pytest.importorskip('no_such_module_anywhere')\n"
                           "def test_never(): pass\n",
        "test_broken.py": "import no_such_module_anywhere\n",
        "test_online.py": "import pytest\n@pytest.mark.network\ndef test_fetch(): pass\n",
        "test_dropped.py": "def test_one(): pass\ndef test_two(): pass\n",
    }
    written(tmp_path, files)
    (tmp_path / "tests" / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n"
        "    items[:] = [item for item in items if 'test_dropped' not in item.nodeid]\n")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", [f"tests/{name}" for name in files], "", out, 600.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.12:tests/test_pass.py": 0, "3.12:tests/test_fail.py": 1, "3.12:tests/test_missing.py": 1,
        "3.12:tests/test_broken.py": 1, "3.12:tests/test_online.py": 0, "3.12:tests/test_dropped.py": 1,
        "3.12:tests/test_runtime.py": 1, "3.12:tests/test_setup.py": 1}
    assert {name: (row["kind"], row["failed"]) for name, row in rows.items() if row["exitCode"]} == {
        "3.12:tests/test_fail.py": ("nodes", ["tests/test_fail.py::test_wrong"]),
        "3.12:tests/test_setup.py": ("nodes", ["tests/test_setup.py::test_case"]),
        "3.12:tests/test_missing.py": ("group", ["tests/test_missing.py"]),
        "3.12:tests/test_broken.py": ("whole", []), "3.12:tests/test_dropped.py": ("whole", []),
        "3.12:tests/test_runtime.py": ("group", ["tests/test_runtime.py::test_dependency"])}
    causes = rows["3.12:tests/test_fail.py"]["failure_causes"]
    assert {(cause["node"], cause["kind"]) for cause in causes} == {
        ("tests/test_fail.py::test_wrong", "failure"), ("tests/test_fail.py::test_wrong", "error")}
    assert len({cause["message"] for cause in rows["3.12:tests/test_setup.py"]["failure_causes"]}) == 2
    assert rows["3.12:tests/test_pass.py"]["timings"].keys() == {"3.12:tests/test_pass.py"}
    assert rows["3.12:tests/test_pass.py"]["tests"].keys() == {"tests/test_pass.py::test_ok",
                                                               "tests/test_pass.py::test_skip"}
    assert ci.node_of(ET.Element("testcase", classname="tests.test_split.TestB", name="test_b")) == \
        "tests/test_split.py::TestB::test_b"
    # Each file of a task runs in a process of its own (ci.py's `task`), so a file beside a dying one stays
    # green.
    # A device error reported at exit may even carry pytest's own no-tests status.
    for status in (3, 5):
        (tmp_path / f"tests/test_dies_{status}.py").write_text(
            f"import atexit, os\natexit.register(os._exit, {status})\ndef test_ok(): pass\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_dies_3.py", "tests/test_dies_5.py"], "", out, 600.0)
    assert {row["name"]: (row["exitCode"], row.get("kind"))
            for row in json.loads(out.read_text())["rows"]} == {
        "3.12:tests/test_pass.py": (0, None), "3.12:tests/test_dies_3.py": (1, "whole"),
        "3.12:tests/test_dies_5.py": (1, "whole")}
    assert not ci.collection.selected("3.12", "network", ["tests/test_pass.py"]).nodes
    late = ["tests/test_dies_5.py"]
    with pytest.raises(SystemExit):
        ci.collection.selected("3.12", "", late)
    ci.collect("3.12", late, out, 120.0)
    [collected] = json.loads(out.read_text())["rows"]
    assert collected["exitCode"] == 1 and collected["kind"] == ci.COLLECT
    (tmp_path / "tests" / "conftest.py").write_text(
        "def pytest_configure(config):\n    config.option.xmlpath = None\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_online.py"], "", out, 600.0)
    assert {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]} == {
        "3.12:tests/test_pass.py": 1, "3.12:tests/test_online.py": 1}


def test_a_task_reuses_a_green_row_only_on_the_cpu_class_and_inputs_it_ran_on(ci, tmp_path, monkeypatch,
                                                                                  cache_worker):
    """A file that ran green is reused by a later task on the same CPU class while its inputs are
    unchanged; a task on another class, after its inputs change, or planned with DEW_TEST_CACHE=off
    (a cold run's) runs it again, and once it has run red on those inputs, so does every task
    after, though the red run died before it wrote a report. A commit's retry reuses its green rows,
    and none after a red run on its inputs, though a run of another commit recorded the file since.
    Each task runs as armada starts it: .armada.json's command filled from its plan entry."""
    (tmp_path / "tests/test_counted.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_ok():\n"
        "    with Path('runs').open('a') as runs: runs.write('x')\n"
        "    assert not os.environ.get('FAIL')\n"
        "    if os.environ.get('EXIT'): os._exit(3)\n")
    interpreter(tmp_path, "3.12")
    url, _, _ = cache_worker
    cached(monkeypatch, url)
    out = tmp_path / "verdict.json"

    def run(cpu, policy="on"):
        monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: cpu)
        [only] = armada_task(ci, monkeypatch, out, policy)
        assert (only["exitCode"] == 0) == (not os.environ.get("FAIL") and not os.environ.get("EXIT"))
        return len((tmp_path / "runs").read_text())

    assert run("GenuineIntel-6-143") == 1
    assert run("GenuineIntel-6-143") == 1
    assert run("AuthenticAMD-25-1") == 2
    assert run("AuthenticAMD-25-1") == 2
    assert run("AuthenticAMD-25-1", policy="off") == 3
    (tmp_path / "tests/test_counted.py").write_text(
        (tmp_path / "tests/test_counted.py").read_text() + "def test_more(): pass\n")
    assert run("GenuineIntel-6-143") == 4
    # A flaky red on the inputs a green run recorded: the green row is not reused after it.
    monkeypatch.setenv("FAIL", "1")
    assert run("GenuineIntel-6-143", policy="off") == 5
    monkeypatch.delenv("FAIL")
    assert run("GenuineIntel-6-143") == 6
    assert run("GenuineIntel-6-143") == 6
    # A red run that died before it wrote its report.
    monkeypatch.setenv("EXIT", "1")
    assert run("GenuineIntel-6-143", policy="off") == 7
    monkeypatch.delenv("EXIT")
    assert run("GenuineIntel-6-143") == 8
    # Another commit's run between a commit's run and its retry: a file every test process reads
    # (`SHARED`) differs between them, so each has a record of its own.
    shared, options = tmp_path / "pyproject.toml", "[tool.pytest.ini_options]\nmarkers = [\"a\"]\n"
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 9
    shared.write_text(options)
    assert run("GenuineIntel-6-143") == 10
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 10
    monkeypatch.setenv("FAIL", "1")
    assert run("GenuineIntel-6-143", policy="off") == 11
    monkeypatch.delenv("FAIL")
    shared.write_text(options)
    assert run("GenuineIntel-6-143") == 11
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 12


def test_a_fixture_reruns_only_the_files_that_opened_listed_or_probed_it(ci, tmp_path, monkeypatch,
                                                                         cache_worker):
    """A fixture's arrival reruns the files whose runs opened it, listed its directory, or asked whether it
    exists (`Path.is_file`, `os.path.exists`: recorded as a read, in a test, at collection or in a child it
    started), and no other: an existence probe is a read the record keeps, so a fixture's name is no other
    file's input (train 277 reused 2 of 1967 rows once a head added fixtures;
    train 253's review: a test asserting a fixture's absence must not be reused once it comes)."""
    fixtures = tmp_path / "tests/fixtures"
    (fixtures / "model").mkdir(parents=True)
    (fixtures / "model/config.json").write_text("{}\n")
    (fixtures / "other").mkdir()
    (fixtures / "other/data.json").write_text("{}\n")
    probe = "import os; os.path.exists('tests/fixtures/model/tokenizer.json')"
    sources = {
        "opens": "    Path('tests/fixtures/model/config.json').read_text()\n",
        "probes": "    Path('tests/fixtures/model/weights.bin').is_file()\n",
        "collects": "",
        "child": "    import subprocess, sys\n"
                 f"    subprocess.run([sys.executable, '-c', {probe!r}], check=True)\n",
        "lists": "    [entry.name for entry in Path('tests/fixtures').iterdir()]\n",
        "other": "    Path('tests/fixtures/other/data.json').read_text()\n"}
    for name, body in sources.items():
        found = "[name for name in ('weights.bin',) if Path('tests/fixtures/model', name).exists()]"
        cases = f"{found} or ['none']" if name == "collects" else "['one']"
        (tmp_path / f"tests/test_{name}.py").write_text(
            f"import pytest\nfrom pathlib import Path\n@pytest.mark.parametrize('case', {cases})\n"
            f"def test_{name}(case):\n    with Path('runs-{name}').open('a') as runs: runs.write('x')\n"
            + body)
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, tuple(sources))
    test_files = [f"tests/test_{name}.py" for name in sources]
    commit(tmp_path, "base")
    assert run() == [1] * 6
    assert run() == [1] * 6
    (fixtures / "model/weights.bin").write_text("w\n")
    (fixtures / "model/tokenizer.json").write_text("{}\n")
    git(tmp_path, "add", "tests/fixtures")
    commit(tmp_path, "fixtures arrive beside a model's config")
    # Its probers rerun, at their test, their collection and their child; opener, lister and other do not.
    assert run() == [1, 2, 2, 2, 1, 1]
    (fixtures / "later").mkdir()
    (fixtures / "later/config.json").write_text("{}\n")
    # A new model's directory invalidates what listed the directory it arrived in, and nothing else.
    assert reusable_now(ci, test_files) == [True, True, True, True, False, True]
    (fixtures / "later/config.json").unlink()
    (fixtures / "later").rmdir()
    assert reusable_now(ci, test_files) == [True] * 6
    # A probe answers whether the fixture is there, its kind and its size, never its bytes: a probed file's
    # edit of the same size reruns none of its probers, and one that changes its size reruns each.
    (fixtures / "model/weights.bin").write_text("v\n")
    assert reusable_now(ci, test_files) == [True] * 6
    (fixtures / "model/weights.bin").write_text("wider\n")
    assert reusable_now(ci, test_files) == [True, False, False, True, True, True]


def counted_runs(ci, root: Path, monkeypatch, cache_worker,
                 names: tuple[str, ...]) -> Callable[[], list[int]]:
    """The checkout's 3.12 tasks, run green on one CPU class against the shared test cache as armada starts
    them (`cached_checkout`): each call, how many times each test file named in `names` has run, which it
    counts in runs-<name>."""
    verdict = cached_checkout(ci, root, monkeypatch, cache_worker)

    def run() -> list[int]:
        rows = armada_task(ci, monkeypatch, verdict)
        assert [row["exitCode"] for row in rows] == [0] * len(names)
        return [len((root / f"runs-{name}").read_text()) for name in names]

    return run


def test_a_reused_row_runs_again_when_a_page_its_tests_read_or_a_directory_they_list_changes(
        ci, tmp_path, monkeypatch, cache_worker):
    """A test's inputs outside tests/ and src/ are its file's inputs too (executed.py): a documentation
    page its test reads, and the pages of a directory it lists, so a green row is reused while they
    stay, and its file runs again once the page it trains from changes or a page is added. So are a
    directory `os.walk` lists, the checkout's own directory listed, and a page opened by its name in
    a directory's descriptor. A file it writes is no input, and nor is what the import system or
    pytest's collection lists."""
    (tmp_path / "docs/guides").mkdir(parents=True)
    (tmp_path / "docs/model.md").write_text("width 4\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes/plan.md").write_text("plan\n")
    (tmp_path / "tests/test_pages.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_pages():\n"
        "    with Path('runs').open('a') as runs: runs.write('x')\n"
        "    assert Path('docs/model.md').read_text().startswith('width')\n"
        "    assert sorted(path.name for path in Path('docs').glob('*.md'))\n"
        "    assert [folder for folder, _, _ in os.walk('docs')]\n"
        "    assert 'docs' in os.listdir('.')\n"
        "    folder = os.open('notes', os.O_RDONLY)\n"
        "    try:\n"
        "        os.close(os.open('plan.md', os.O_RDONLY, dir_fd=folder))\n"
        "    finally:\n"
        "        os.close(folder)\n")
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 1]
    # Each page changed, added or listed anew invalidates the row; Python bytecode beside a page does not.
    for page, text, expected in (
        ("docs/model.md", "width 8\n", False),
        ("docs/model.md", "width 4\n", True),
        ("docs/serving.md", "serve\n", False),
        ("docs/serving.md", None, True),
        ("docs/__pycache__", "dir", True),
        ("docs/guides/serving.md", "serve\n", False),
        ("docs/guides/serving.md", None, True),
        ("LICENSE", "license\n", False),
        ("LICENSE", None, True),
    ):
        target = tmp_path / page
        if text == "dir":
            target.mkdir()
        elif text is None:
            target.unlink()
        else:
            target.write_text(text)
        assert reusable_now(ci, ["tests/test_pages.py"]) == [expected], page
    (tmp_path / "notes/plan.md").write_text("plan again\n")
    assert [run(), run()] == [2, 2]


def test_a_row_runs_again_only_where_a_module_comes_or_goes_beside_one_its_tests_executed(
        ci, tmp_path, monkeypatch, cache_worker):
    """A train that loses a head loses the test modules and modules the head added, and its other
    files keep their rows (the land queue's recompose after a pull): a test module, a module in a
    package no test imported, or a module of another name beside one a file's tests executed, added or
    taken away runs no other file again (train 668: a module added to nn/backbones re-keyed 589 rows).
    A module of a name an import the file's run tried and failed looks for runs it again, as the import
    now finds it, and only it; so does a package of the name of a module it executed, which shadows it, and an
    __init__.py added to a namespace package on the way to one, and each taken away again; a top-level
    package added under src/, which may shadow any import, runs every file."""
    # src/pkg/space is a namespace package on the way to pkg.space.sub.used: its import executes no file.
    for name, source in {"src/pkg/__init__.py": "", "src/pkg/space/sub/__init__.py": "",
                         "src/pkg/space/sub/used.py": "def value(): return 1\n",
                         "src/other/__init__.py": "", "src/other/lone.py": "def value(): return 2\n",
                         "src/idle/__init__.py": ""}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(source)
    written(tmp_path, {
        # Imported as it runs, not as it is collected, which every file of the task shares.
        f"test_{name}.py": "import sys\nsys.path.insert(0, 'src')\n"
                           f"def test_{name}():\n"
                           f"    from {package} import value\n"
                           f"    with open('runs-{name}', 'a') as runs: runs.write('x')\n"
                           "    assert value()\n"
                           # An optional module it may find, which its run tries.
                           + ("    try:\n        from other import optional\n    except ImportError:\n"
                              "        pass\n" if name == "lone" else "")
        for name, package in (("uses", "pkg.space.sub.used"), ("lone", "other.lone"))})
    interpreter(tmp_path, "3.12")
    url, _, _ = cache_worker
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    cached(monkeypatch, url)
    out = tmp_path / "verdict.json"

    def run():
        ci.task("3.12", ["tests/test_uses.py", "tests/test_lone.py"], "", out, 600.0)
        assert [row["exitCode"] for row in json.loads(out.read_text())["rows"]] == [0, 0]
        return [len((tmp_path / f"runs-{name}").read_text()) for name in ("uses", "lone")]

    pair = ["tests/test_uses.py", "tests/test_lone.py"]
    assert run() == [1, 1]
    assert reusable_now(ci, pair) == [True, True]
    for path, source in (
        ("tests/test_added.py", "def test_added(): pass\n"),
        ("src/idle/new.py", "def value(): return 3\n"),
        ("src/other/extra.py", "def value(): return 4\n"),
        ("src/other/extra.py", None),
        ("tests/test_added.py", None),
    ):
        target = tmp_path / path
        if source is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(source)
        assert reusable_now(ci, pair) == [True, True], path
    # Taken away again, the file runs again: a lookup keys these inputs with its last run's set
    # alone, and no main of this checkout names an earlier run (`green_record`).
    # test_lone's last run was alone in its process, so its record holds none of test_uses'
    # package lookups: only test_uses runs on src/pkg/space/__init__.py.
    changes = [
        ("src/other/optional.py", "VALUE = 1\n", [1, 2]),
        ("src/other/optional.py", None, [1, 3]),
        ("src/other/lone/__init__.py", "def value(): return 5\n", [1, 4]),
        ("src/other/lone/__init__.py", None, [1, 5]),
        ("src/pkg/space/__init__.py", "", [2, 5]),
        ("src/pkg/space/__init__.py", None, [3, 5]),
        ("src/top/__init__.py", "", [4, 6]),
    ]
    for path, source, runs in changes:
        if source is None:
            (tmp_path / path).unlink()
            # A package taken away whole, as git leaves no empty directory.
            if not any((tmp_path / path).parent.iterdir()):
                (tmp_path / path).parent.rmdir()
        else:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(source)
        assert run() == runs, path
        assert reusable_now(ci, pair) == [True, True], path


def test_structured_collection_grades_errors_and_skipped_imports_without_scraping_stdout(
    ci, tmp_path, monkeypatch,
):
    """The newest Python's collect-only task runs no test and turns a file's row red where it does not import
    or skips on a missing import, a collection's red failing no test of its own; selection
    (`collection.selected`) and collection grading (`ci.collect`) read pytest's structured collect reports
    (`pins.py`), so stdout text resembling error/skip headers never poisons sibling files, ordinary skips
    mentioning `could not import` stay green, and truncated, non-UTF-8 or schema-invalid selection files fall
    back to red rows instead of crashing. The GPUs a file's GPU-marked tests need are reported, and a GPU
    tier's run on one of them runs those that need it (`pins.Tier`)."""
    files = {
        "test_fine.py": "def test_never_run(): raise SystemExit('ran')\n",
        "test_class.py": ("import pytest\ndef test_other(): pass\n"
                          "@pytest.fixture\ndef final():\n    yield\n"
                          "    pytest.importorskip('absent_1', reason='dependency')\n"
                          "def test_runtime(final): pytest.importorskip('absent_2', reason='dependency')\n"
                          "class TestCases:\n"
                          "    def pytest_generate_tests(self, metafunc):\n"
                          "        pytest.importorskip('no_such_module_anywhere')\n"
                          "    def test_item(self): pass\n"),
        "test_noisy.py": (
            "print('ERROR collecting tests/test_fine.py')\n"
            "print('SKIPPED [1] tests/test_fine.py:1: could not import \"fake\"')\n"
            "def test_ok(): pass\n"
        ),
        "test_ordinary_skip.py": (
            "import pytest\n"
            "pytest.skip('optional check: could not import helper on this host', allow_module_level=True)\n"
            "def test_skipped(): pass\n"
        ),
        "test_marked.py": (
            "import pytest\n"
            "@pytest.mark.gpu\n@pytest.mark.generations('sm90', 'sm80')\n"
            "@pytest.mark.parametrize('n', [1, 2])\ndef test_pinned(n): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.parametrize('n', [1,"
            " pytest.param(2, marks=pytest.mark.generations('sm100', beside=True)),"
            " pytest.param(3, marks=pytest.mark.mesh(devices=4))])\ndef test_mixed(n): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.prepares\ndef test_every(): pass\n"
            "@pytest.mark.gpu\n@pytest.mark.generations('sm86')\ndef test_native(): pass\n"
            "def test_cpu(): pass\n"
        ),
        "test_broken.py": "import no_such_module_anywhere\n",
        "test_missing.py": (
            "import pytest\n"
            "pytest.importorskip('no_such_module_anywhere', reason='dependency missing')\n"
            "def test_never(): pass\n"
        ),
    }
    written(tmp_path, files)
    interpreter(tmp_path, "3.14")
    names = [f"tests/{name}" for name in files]
    out = tmp_path / "verdict.json"
    # Keep module output visible through this checkout's own pytest configuration.
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -s\n")
    ci.collect("3.14", names, out, 120.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.14:tests/test_fine.py#collect": 0,
        "3.14:tests/test_noisy.py#collect": 0,
        "3.14:tests/test_ordinary_skip.py#collect": 0,
        "3.14:tests/test_marked.py#collect": 0,
        "3.14:tests/test_broken.py#collect": 1,
        "3.14:tests/test_missing.py#collect": 1,
        "3.14:tests/test_class.py#collect": 1,
    }
    class_id = "tests/test_class.py::TestCases"
    for file, failed in (("broken", "tests/test_broken.py"), ("missing", "tests/test_missing.py"),
                         ("class", class_id)):
        row = rows[f"3.14:tests/test_{file}.py#collect"]
        assert row["kind"] == ci.COLLECT and row["failed"] == [failed]
    # A collection runs no test (test_fine's raises if it does), so its rows count no site moved onto
    # YNNPACK's fusions.
    assert all(row["ynn_switched"] == [] for row in rows.values())
    assert "tests/test_class.py" in rows["3.14:tests/test_class.py#collect"]["collectors"]
    assert class_id not in rows["3.14:tests/test_class.py#collect"]["collectors"]
    ci.task("3.14", ["tests/test_ordinary_skip.py", "tests/test_missing.py", "tests/test_class.py"],
            "", out, 120.0, cache="off")
    executed = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in executed.items()} == {
        "3.14:tests/test_ordinary_skip.py": 0, "3.14:tests/test_missing.py": 1, "3.14:tests/test_class.py": 1}
    class_row = executed["3.14:tests/test_class.py"]
    assert set(class_row["failed"]) == {class_id, "tests/test_class.py::test_runtime"}
    assert rows["3.14:tests/test_class.py#collect"]["failure_causes"][0] in class_row["failure_causes"]
    assert len({cause["message"] for cause in class_row["failure_causes"] if cause["node"] != class_id}) == 2
    selection = ci.collection.selected("3.14", "not network", names, tolerant=True)
    assert selection.errors == ["tests/test_broken.py"]
    assert set(selection.skipped_imports) == {"tests/test_missing.py", class_id}
    assert "tests/test_fine.py" in selection.nodes and "tests/test_noisy.py" in selection.nodes
    prepared = {"test_mixed[1]", "test_mixed[2]", "test_every", "test_native"}
    pinned = {"test_pinned[1]", "test_pinned[2]"}
    choices = {"any": prepared, "sm80x2": pinned, "sm90x2": pinned,
               "sm100x2": {"test_mixed[2]"}, "sm90x4": {"test_mixed[3]"}}
    assert {file: set(needs) for file, needs in selection.gpu.items()} == {
        "tests/test_marked.py": set(choices)}
    for gpu, expected in choices.items():
        report = tmp_path / f"{gpu}.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "pins", f"--tier-gpu={gpu}",
                        f"--junitxml={report}", "tests/test_marked.py"], check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "tools/armada")})
        cases = list(ET.parse(report).iter("testcase"))
        assert {case.get("name") for case in cases} == expected
        assert set(selection.gpu["tests/test_marked.py"][gpu]) == {
            f"tests/test_marked.py::{case.get('name')}" for case in cases}
        assert all(case.find("skipped") is None for case in cases)

    bad = {"nodes": {"tests/test_fine.py": {"lane": [123]}}, "gpu": {}, "errors": [[]],
           "diagnostics": {"tests/test_fine.py": 42}, "skipped_imports": {}}
    for index, payload in enumerate((b"{truncated", b"\xff\xfe\x80", json.dumps(bad).encode())):
        def crashed(cmd, *, _payload=payload, **_kwargs):
            sel = next(arg.partition("=")[2] for arg in cmd if arg.startswith("--selection-out="))
            Path(sel).write_bytes(_payload)
            return subprocess.CompletedProcess(cmd, 1, "", "collector failed")

        monkeypatch.setattr(ci.collection.subprocess, "run", crashed)
        report = tmp_path / f"bad-{index}.json"
        assert ci.collect("3.14", ["tests/test_fine.py"], report, 120.0) == 0
        bad_row, = json.loads(report.read_text())["rows"]
        assert bad_row["exitCode"] == 1 and bad_row["kind"] == ci.COLLECT
        assert bad_row["failed"] == ["tests/test_fine.py"] and bad_row["failure_causes"]
