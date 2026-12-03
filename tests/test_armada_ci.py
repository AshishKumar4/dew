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
    written,
)
from tool_support import git

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_collect_task_rows_each_file_red_where_it_would_not_import(ci, tmp_path):
    """The newest Python's collect-only task turns a file's row red where
    the file does not import or skips on a missing import, and keeps one
    that imports green, without running any test; a red row says it is a
    collection's, failing no test of its own."""
    files = {
        "test_fine.py": "def test_never_run(): raise SystemExit('ran')\n",
        "test_broken.py": "import no_such_module_anywhere\n",
        "test_missing.py": "import pytest\nmissing = pytest.importorskip('no_such_module_anywhere')\n"
                           "def test_never(): pass\n",
    }
    written(tmp_path, files)
    interpreter(tmp_path, "3.14")
    out = tmp_path / "verdict.json"
    ci.collect("3.14", [f"tests/{name}" for name in files], out, 120.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.14:tests/test_fine.py#collect": 0, "3.14:tests/test_broken.py#collect": 1,
        "3.14:tests/test_missing.py#collect": 1}
    assert {name: (row["kind"], row["failed"]) for name, row in rows.items() if row["exitCode"]} == {
        "3.14:tests/test_broken.py#collect": ("collect", []),
        "3.14:tests/test_missing.py#collect": ("collect", [])}
    # A collection runs no test, so its rows count no site moved onto YNNPACK's fusions.
    assert all(row["ynn_switched"] == [] for row in rows.values())


def test_a_task_rows_each_file_red_where_ci_would_fail(ci, tmp_path):
    """A failed test, a skip on a missing import and a file that does not
    collect each turn their own file's row red; a passing file and an
    ordinary skip stay green, timed. A red row names the tests that failed
    where they alone turned it red, and the whole file otherwise."""
    files = {
        "test_pass.py": "import pytest\ndef test_ok(): pass\n"
                        "def test_skip(): pytest.skip('a GPU test on a CPU run')\n",
        "test_fail.py": "def test_ok(): pass\ndef test_wrong(): assert 2 == 3\n",
        "test_missing.py": "import pytest\nmissing = pytest.importorskip('no_such_module_anywhere')\n"
                           "def test_never(): pass\n",
        "test_broken.py": "import no_such_module_anywhere\n",
    }
    written(tmp_path, files)
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", [f"tests/{name}" for name in files], "", out, 600.0)
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    assert {name: row["exitCode"] for name, row in rows.items()} == {
        "3.12:tests/test_pass.py": 0, "3.12:tests/test_fail.py": 1, "3.12:tests/test_missing.py": 1,
        "3.12:tests/test_broken.py": 1}
    assert {name: (row["kind"], row["failed"]) for name, row in rows.items() if row["exitCode"]} == {
        "3.12:tests/test_fail.py": ("nodes", ["tests/test_fail.py::test_wrong"]),
        "3.12:tests/test_missing.py": ("whole", []), "3.12:tests/test_broken.py": ("whole", [])}
    assert rows["3.12:tests/test_pass.py"]["timings"].keys() == {"3.12:tests/test_pass.py"}
    assert rows["3.12:tests/test_pass.py"]["tests"].keys() == {"tests/test_pass.py::test_ok",
                                                               "tests/test_pass.py::test_skip"}
    assert ci.node_of(ET.Element("testcase", classname="tests.test_split.TestB", name="test_b")) == \
        "tests/test_split.py::TestB::test_b"
    # A process that dies after its report is written leaves every row it ran red, green cases included;
    # each file of a task runs in a process of its own (ci.py's `task`), so a file beside it stays green.
    (tmp_path / "tests/test_dies.py").write_text("import atexit, os\natexit.register(lambda: os._exit(3))\n"
                                                 "def test_ok(): pass\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_dies.py"], "", out, 600.0)
    rows = json.loads(out.read_text())["rows"]
    assert {row["name"]: (row["exitCode"], row.get("kind")) for row in rows} == {
        "3.12:tests/test_pass.py": (0, None), "3.12:tests/test_dies.py": (1, "whole")}


def test_a_file_pytest_reports_nothing_of_is_red_unless_its_collection_shows_every_test_deselected(
        ci, tmp_path):
    """Every requested file is accounted for by its tests' rows, or by its collection: one whose every
    test the selection deselected (`-m "not network"`) is green, though another file of its task fails. A
    file whose tests vanish from the run with no word (a hook dropping them unreported) is red, and so is
    every file of a run that wrote no report at all, though pytest exits 0: CI never goes green on tests
    that did not run."""
    files = {
        "test_pass.py": "def test_ok(): pass\n",
        "test_fails.py": "def test_no(): assert False\n",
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
        "3.12:tests/test_pass.py": 0, "3.12:tests/test_fails.py": 1, "3.12:tests/test_online.py": 0,
        "3.12:tests/test_dropped.py": 1}
    assert rows["3.12:tests/test_dropped.py"].get("kind") == "whole"
    # A run that writes no report: pytest exits 0, and no file of it is green.
    (tmp_path / "tests" / "conftest.py").write_text(
        "def pytest_configure(config):\n    config.option.xmlpath = None\n")
    ci.task("3.12", ["tests/test_pass.py", "tests/test_online.py"], "", out, 600.0)
    assert {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]} == {
        "3.12:tests/test_pass.py": 1, "3.12:tests/test_online.py": 1}


def test_a_census_task_runs_its_tests_under_the_census_and_records_no_row(ci, tmp_path, monkeypatch,
                                                                        cache_worker):
    """A census task, run as armada starts it from `plan --census`'s entry, runs its tests with CENSUS set,
    where the accuracy gate compiles check 1's arms with YNNPACK's fusions on (tests/reference_error.py), and
    writes nothing to the test cache: its green row, run in another numerical mode than its inputs say, is
    reused by no later run, and a red one replaces no green. An ordinary task sees no CENSUS, whatever this
    test's own process runs under (the census's whole suite sets it here too: row 4660)."""
    monkeypatch.delenv(ci.check1_wire().CENSUS, raising=False)
    (tmp_path / "tests/test_seen.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "def test_seen():\n"
        "    with Path('seen').open('a') as seen: seen.write(os.environ.get('DEW_GATE_CENSUS', '-'))\n")
    interpreter(tmp_path, "3.12")
    url, stored, _ = cache_worker
    cached(monkeypatch, url)
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    out = tmp_path / "verdict.json"
    [row] = armada_task(ci, monkeypatch, out, census=True)
    assert row["exitCode"] == 0, row["output"]
    assert (tmp_path / "seen").read_text() == "1"
    assert stored == {}
    # The ordinary run after it finds no row of the census's to reuse, runs the file without CENSUS, and
    # records it; the next ordinary run reuses that.
    armada_task(ci, monkeypatch, out)
    assert (tmp_path / "seen").read_text() == "1-"
    assert stored
    kept = dict(stored)
    armada_task(ci, monkeypatch, out)
    assert (tmp_path / "seen").read_text() == "1-"
    armada_task(ci, monkeypatch, out, census=True)
    assert (tmp_path / "seen").read_text() == "1-1"
    assert stored == kept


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
    shared = tmp_path / "constraints.txt"
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 9
    shared.write_text("a-package==1\n")
    assert run("GenuineIntel-6-143") == 10
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 10
    monkeypatch.setenv("FAIL", "1")
    assert run("GenuineIntel-6-143", policy="off") == 11
    monkeypatch.delenv("FAIL")
    shared.write_text("a-package==1\n")
    assert run("GenuineIntel-6-143") == 11
    shared.write_text("")
    assert run("GenuineIntel-6-143") == 12


def test_a_cuda_lock_rekeys_a_gpu_lanes_files_and_no_cpu_tasks(ci, tmp_path):
    """A CPU task's shared key holds the lock its environment is built from (.armada.json's key) and no other,
    so a CUDA or site lock's change reuses every CPU row; a GPU lane's (`lane_inputs`) holds every lock, so
    the same change reruns its files on the new wheels (Main, 2026-11-20: a CUDA wheel bump ran a train's CPU
    suite cold)."""
    for name, text in {".armada.json": '{"environment": {"base": "debian", "key": ["locks/cpu.txt"]}}\n',
                       "locks/cpu.txt": "jax==1\n", "locks/cuda12.txt": "jax-cuda12-plugin==1\n"}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    cpu, gpu = ci.shared("3.12"), ci.lane_inputs("3.12")
    (tmp_path / "locks/cuda12.txt").write_text("jax-cuda12-plugin==2\n")
    assert ci.shared("3.12") == cpu and ci.lane_inputs("3.12") != gpu
    gpu = ci.lane_inputs("3.12")
    (tmp_path / "locks/cpu.txt").write_text("jax==2\n")
    assert ci.shared("3.12") != cpu and ci.lane_inputs("3.12") != gpu


def test_a_fixture_reruns_only_the_files_that_opened_listed_or_probed_it(ci, tmp_path, monkeypatch,
                                                                         cache_worker):
    """A fixture's arrival reruns the files whose runs opened it, listed its directory, or asked whether it
    exists (`Path.is_file`, `os.path.exists`: recorded as a read, in a test, at collection or in a child it
    started), and no other: an existence probe is a read the record keeps, so a fixture's name is no other
    file's input (the maintainer, 2026-10-29: train 277 reused 2 of 1967 rows once a head added fixtures;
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
    git(tmp_path, "add", "tests/fixtures")
    commit(tmp_path, "a model's fixtures arrive")
    # A new model's directory reruns what listed the directory it arrived in, and nothing else.
    assert run() == [1, 2, 2, 2, 2, 1]
    # A probe answers whether the fixture is there, its kind and its size, never its bytes: a probed file's
    # edit of the same size reruns none of its probers, and one that changes its size reruns each.
    for text, runs in (("v\n", [1, 2, 2, 2, 2, 1]), ("wider\n", [1, 3, 3, 2, 2, 1])):
        (fixtures / "model/weights.bin").write_text(text)
        git(tmp_path, "add", "tests/fixtures")
        commit(tmp_path, f"the probed weights become {text!r}")
        assert run() == runs


def test_a_fixture_reruns_its_readers_alone_though_a_native_reader_reads_it(
        ci, tmp_path, monkeypatch, cache_worker):
    """A fixture is the input of the files that open it, whatever opens it: a tokenizer's JSON that Rust's
    `Tokenizer.from_file` reads, which raises no audit event, runs its test again once changed (tests/
    test_text_data.py reads one so), and no other file; a fixture no test opens runs none (owner,
    2026-10-27: one fixture re-recorded reran all 1,300 rows)."""
    tokenizers = pytest.importorskip("tokenizers")

    def tokenizer(vocabulary: dict[str, int]) -> None:
        model = tokenizers.models.WordLevel({**vocabulary, "[UNK]": len(vocabulary)}, unk_token="[UNK]")
        tokenizers.Tokenizer(model).save(str(tmp_path / "tests/fixtures/tok/tokenizer.json"))

    (tmp_path / "tests/fixtures/tok").mkdir(parents=True)
    tokenizer({"a": 0})
    (tmp_path / "tests/fixtures/unread.json").write_text("{}\n")
    written(tmp_path, {
        "test_a_native.py": "from pathlib import Path\nfrom tokenizers import Tokenizer\n"
                            "def test_native():\n"
                            "    with Path('runs-native').open('a') as runs: runs.write('x')\n"
                            "    loaded = Tokenizer.from_file('tests/fixtures/tok/tokenizer.json')\n"
                            "    assert loaded.get_vocab_size()\n",
        "test_b_other.py": "from pathlib import Path\n"
                           "def test_other():\n"
                           "    with Path('runs-other').open('a') as runs: runs.write('x')\n"})
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, ("native", "other"))

    assert run() == [1, 1]
    assert run() == [1, 1]
    tokenizer({"a": 0, "b": 1})
    assert run() == [2, 1]
    (tmp_path / "tests/fixtures/unread.json").write_text("[]\n")
    assert run() == [2, 1]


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


def packed(root: Path, names: list[str]) -> None:
    """The durations record timing each of `names` (tests/<name>) at a second, so the plan packs them into one
    task, as CI packs small files."""
    (root / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/{name}::{name[len('test_'):-len('.py')]}": 1.0 for name in names}))


def test_a_reader_files_share_in_one_process_is_every_such_files_input(
        ci, tmp_path, monkeypatch, cache_worker):
    """A data file a reader opens or probes, and code it runs, is the input of every test file its pytest
    process ran after it, not only the one that ran it: a session fixture's lazy reader, a process-lived
    cache (dew.data.text's load_tokenizer, which asks after a tokenizer's optional files), or a module
    imported inside a test, run under one file serves the next without running again, so a change to the
    data, an optional file's arrival or a change to the module reruns both (train 239's review, row 1987;
    the CI bundle's review; row 2228: 256 test files hold ~2,300 imports inside tests)."""
    (tmp_path / "tests/fixtures").mkdir(parents=True)
    (tmp_path / "tests/fixtures/shared.json").write_text("[1]\n")
    (tmp_path / "tests/lazy_values.py").write_text("VALUE = 1\n")
    (tmp_path / "tests/conftest.py").write_text(
        "import functools, pytest, sys\nfrom pathlib import Path\nsys.path.insert(0, 'tests')\n"
        "@pytest.fixture(scope='session')\ndef vocabulary():\n"
        "    return functools.cache(lambda: Path('tests/fixtures/shared.json').read_text()\n"
        "                           + str(Path('tests/fixtures/template.jinja').exists()))\n")
    body = ("from pathlib import Path\ndef test_{0}(vocabulary):\n"
            "    with Path('runs-{0}').open('a') as runs: runs.write('x')\n    assert vocabulary()\n"
            "    import lazy_values\n    assert lazy_values.VALUE\n")
    written(tmp_path, {"test_a.py": body.format("a"), "test_b.py": body.format("b")})
    packed(tmp_path, ["test_a.py", "test_b.py"])
    run = counted_runs(ci, tmp_path, monkeypatch, cache_worker, ("a", "b"))

    assert run() == [1, 1]
    assert run() == [1, 1]
    (tmp_path / "tests/fixtures/shared.json").write_text("[2]\n")
    assert run() == [2, 2]
    (tmp_path / "tests/fixtures/template.jinja").write_text("{{ x }}\n")
    assert run() == [3, 3]
    (tmp_path / "tests/lazy_values.py").write_text("VALUE = 2\n")
    assert run() == [4, 4]


def test_an_open_after_the_tests_ended_is_the_records_input(ci, tmp_path, monkeypatch, cache_worker):
    """A data file opened after the last test ended, by a later session-finish hook, at exit or by a
    thread, is the task's input as well: the task's supervisor reads the watch once pytest and its process
    group stopped, so a change to it reruns the files (train 239's review, row 1988)."""
    (tmp_path / "tests/fixtures").mkdir(parents=True)
    (tmp_path / "tests/fixtures/verdict.txt").write_text("ok\n")
    (tmp_path / "tests/conftest.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "@pytest.hookimpl(trylast=True)\ndef pytest_sessionfinish(session):\n"
        "    Path('tests/fixtures/verdict.txt').read_text()\n")
    written(tmp_path, {"test_late.py": "from pathlib import Path\ndef test_late():\n"
                                       "    with Path('runs').open('a') as runs: runs.write('x')\n"})
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 1]
    (tmp_path / "tests/fixtures/verdict.txt").write_text("no\n")
    assert run() == 2


def test_a_watched_directory_lost_mid_run_keeps_no_row(ci, tmp_path, monkeypatch, cache_worker):
    """A directory under tests/ or src/ deleted (or moved, or unmounted) while the task runs takes its
    watch with it, and what is opened in it, or in one made again in its place, is not seen: the task's
    records keep no key, so its rows run every time (train 239's review, row 1989)."""
    (tmp_path / "tests/fixtures/scratch").mkdir(parents=True)
    written(tmp_path, {"test_lost.py": "import shutil\nfrom pathlib import Path\ndef test_lost():\n"
                                       "    with Path('runs').open('a') as runs: runs.write('x')\n"
                                       "    shutil.rmtree('tests/fixtures/scratch')\n"
                                       "    Path('tests/fixtures/scratch').mkdir()\n"})
    run = cached_runs(ci, tmp_path, monkeypatch, cache_worker)
    assert [run(), run()] == [1, 2]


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
    # Each page changed, added or listed anew runs the file again, and the run after reuses that row.
    # Python bytecode a run leaves beside a page (a directory, `None` here) is no change to the pages.
    changes = [(None, "", 1), ("docs/model.md", "width 8\n", 2), ("docs/serving.md", "serve\n", 3),
               ("docs/__pycache__", None, 3), ("docs/guides/serving.md", "serve\n", 4),
               ("LICENSE", "license\n", 5), ("notes/plan.md", "plan again\n", 6)]
    for page, text, runs in changes:
        if page and text is None:
            (tmp_path / page).mkdir()
        elif page:
            (tmp_path / page).write_text(text)
        assert run() == runs
        assert run() == runs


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

    changes = [(None, None, [1, 1]), ("tests/test_added.py", "def test_added(): pass\n", [1, 1]),
               ("src/idle/new.py", "def value(): return 3\n", [1, 1]),
               ("src/other/extra.py", "def value(): return 4\n", [1, 1]),
               ("src/other/extra.py", None, [1, 1]),
               # Taken away again, the file runs again: a lookup keys these inputs with its last run's set
               # alone, and no main of this checkout names an earlier run (`green_record`).
               ("src/other/optional.py", "VALUE = 1\n", [1, 2]), ("src/other/optional.py", None, [1, 3]),
               ("src/other/lone/__init__.py", "def value(): return 5\n", [1, 4]),
               ("src/other/lone/__init__.py", None, [1, 5]), ("tests/test_added.py", None, [1, 5]),
               # test_lone's last run was alone in its process, so its record holds none of test_uses'
               # package lookups: only test_uses runs.
               ("src/pkg/space/__init__.py", "", [2, 5]), ("src/pkg/space/__init__.py", None, [3, 5]),
               ("src/top/__init__.py", "", [4, 6])]
    for path, source, runs in changes:
        if path and source is None:
            (tmp_path / path).unlink()
            # A package taken away whole, as git leaves no empty directory.
            if not any((tmp_path / path).parent.iterdir()):
                (tmp_path / path).parent.rmdir()
        elif path:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(source)
        assert run() == runs, path
        assert run() == runs, path


def suite_step(tmp_path: Path, ref: str, proven: str, policy: str, verdict: int) -> list[list[str]]:
    """The armada commands ci.yml's suite step gives, its own script run in bash for a push of `ref` with
    the proven job's output `proven` and the cache's `policy`, beside an armada whose stored verdict at the
    commit exits `verdict` (0 green, 1 red, 2 none): each call's words, a call a list."""
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    [step] = [step for step in workflow["jobs"]["test"]["steps"]
              if step.get("name") == "Run the suite and the multi-host gangs on armada"]
    script = step["run"].replace("${{ github.sha }}", "a" * 40).replace("${{ github.ref_name }}", ref)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "calls"
    (bin_dir / "armada").write_text(f'#!/bin/sh\necho "$*" >> {calls}\n'
                                    f'[ "$1" = verdict ] && exit {verdict}\nexit 0\n')
    (bin_dir / "armada").chmod(0o755)
    subprocess.run(["bash", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120,
                   env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "PROVEN": proven,
                        "DEW_TEST_CACHE": policy, "GITHUB_REF_NAME": ref, "RUNNER_TEMP": str(tmp_path),
                        "ARMADA_URL": "http://127.0.0.1:9", "ARMADA_TOKEN": ""})
    return [line.split() for line in calls.read_text().splitlines()] if calls.exists() else []


def commands(calls: list[list[str]]) -> list[str]:
    """Each armada call's command (`suite_step`)."""
    return [call[0] for call in calls]


def test_a_proven_push_runs_no_suite_though_its_stored_verdict_is_red(tmp_path):
    """Main's push of a tip the land queue graded green, its own CI run red on a row the regrade passed,
    carries the queue's proof: the suite step submits no suite, whatever the stored verdict or the cache's
    policy (a train that changed what every test reads runs main's push with the cache off); an unproven push
    with a red verdict, or with the cache off, runs it (train 237's review, P1: the proof skipped the gangs
    alone)."""
    def ran(ref: str, proven: str, policy: str, verdict: int) -> bool:
        place = tmp_path / ref.replace("/", "-") / policy / (proven or "unproven")
        calls = suite_step(place, ref, proven, policy, verdict)
        return "run" in commands(calls)

    assert not ran("main", "4242", "on", 1) and not ran("main", "4242", "off", 1)
    assert ran("main", "", "off", 0) and ran("fix/lane", "", "on", 1)


def test_the_lint_job_runs_every_gate_on_armada_against_the_merge_base_and_shows_a_red_ones_findings(
        tmp_path):
    """CI's lint job runs each gate of tools/check_gates on an armada container of its own, given the commit's
    merge-base with main as BASE, so the job lasts as long as its slowest gate rather than their sum on the
    runner (the maintainer, 2026-10-28: the lint job set trains' wall at 35-41 min); a train's gates start at
    its priority. A red gate's last lines are in the job's log under its name, and the job fails (Main,
    2026-11-14: base's duplicate-text red named no copy in its log)."""
    import yaml

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    # The step that maps the gates onto armada, by what it runs, whatever it is titled.
    [step] = [step for step in workflow["jobs"]["lint"]["steps"]
              if "armada map" in step.get("run", "") and "gates_told.py" in step.get("run", "")]
    gates = [line.split("\t")[0] for line in (ROOT / "tools/check_gates").read_text().splitlines()
             if line and not line.startswith("#")]
    # A checkout whose main moved on past its merge-base, as CI's (fetch-depth 0) holds it.
    checkout = tmp_path / "checkout"
    (checkout / "tools").mkdir(parents=True)
    # A blank line among the gates, as check_gates may hold: no item of armada's, and no gate's name moves.
    gates_text = (ROOT / "tools/check_gates").read_text().replace("\n", "\n\n", 1)
    (checkout / "tools/check_gates").write_text(gates_text)
    (checkout / "tools/armada").mkdir()
    (checkout / "tools/armada/gates_told.py").write_text((ROOT / "tools/armada/gates_told.py").read_text())
    git(checkout, "init", "-q", "-b", "main")
    git(checkout, "add", "-A")
    git(checkout, "commit", "-qm", "base")
    base = git(checkout, "rev-parse", "HEAD").strip()
    git(checkout, "checkout", "-qb", "head")
    git(checkout, "commit", "-q", "--allow-empty", "-m", "a head")
    git(checkout, "checkout", "-q", "main")
    git(checkout, "commit", "-q", "--allow-empty", "-m", "main moves on")
    git(checkout, "update-ref", "refs/remotes/origin/main", "main")
    git(checkout, "checkout", "-q", "head")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Each gate green but the one `RED` names, whose task printed its finding.
    (bin_dir / "armada").write_text(
        f'#!/bin/sh\necho "$*" > {tmp_path}/words\ncat > {tmp_path}/items\n'
        f'python3 -c "import json, os, sys\n'
        f'for i, g in enumerate(open(sys.argv[1]).read().splitlines()):\n'
        f'    red = g == os.environ.get(\'RED\')\n'
        f'    print(json.dumps({{\'index\': i, \'item\': g, \'exitCode\': int(red), \'seconds\': 1.0,'
        f' \'tail\': \'==src/a.py:[1:8]\\\\n==src/b.py:[3:10]\' if red else \'\'}}))" {tmp_path}/items\n')
    (bin_dir / "armada").chmod(0o755)
    for ref, priority, red in (("fix/lane", [], ""), ("main", ["--priority=5"], gates[-1])):
        script = step["run"].replace("${{ github.sha }}", "a" * 40).replace("${{ github.ref_name }}", ref)
        environment = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GITHUB_REF_NAME": ref,
                       "RUNNER_TEMP": str(tmp_path), "RED": red}
        ran = subprocess.run(["bash", "-c", script], cwd=checkout, capture_output=True, text=True, timeout=60,
                             env=environment)
        assert ran.returncode == (1 if red else 0), ran.stdout + ran.stderr
        # Each gate's verdict as armada gave it (RUNNER_TEMP/lint.jsonl, which gates_told.py reads), and a red
        # one's tail, which the job shows under its name.
        told = [json.loads(line) for line in (tmp_path / "lint.jsonl").read_text().splitlines()]
        assert {each["item"]: each["exitCode"] for each in told} == {gate: int(gate == red) for gate in gates}
        assert {each["item"]: each["tail"] for each in told if each["exitCode"]} == (
            {red: "==src/a.py:[1:8]\n==src/b.py:[3:10]"} if red else {})
        assert all(line in ran.stdout for line in ("==src/a.py:[1:8]", "==src/b.py:[3:10]")) == bool(red)
        assert set((tmp_path / "items").read_text().split()) == set(gates)
        words = (tmp_path / "words").read_text().split()
        assert {f"--commit={'a' * 40}", base} <= set(words)
        assert [word for word in words if word.startswith("--priority")] == priority


def test_a_test_past_the_group_target_is_flagged_and_a_new_one_fails(ci, tmp_path, monkeypatch, capsys):
    """A test whose own seconds in a task's run pass the group target (.armada.json's `target`) is flagged
    from the verdict's rows, as no cut can bring its group within the target (bible §7: every test past the
    target is reported); and with main's durations record, a test it lacks fails the check, while one main
    holds already passes (owner, 2026-10-28: a new slow test fails its lane's check)."""
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_slow.py": "import time\nimport pytest\n"
                       "def test_old(): time.sleep(0.4)\n"
                       "def test_new(): time.sleep(0.6)\n"
                       "def test_quick(): pass\n"
                       "@pytest.mark.parametrize('n', [1, pytest.param(2, id='big')])\n"
                       "def test_sized(n): time.sleep(0.3 * n)\n"})
    (tmp_path / ".verdict").mkdir()
    out = tmp_path / ".verdict/verdict.json"
    verdict = tmp_path / "verdict.json"
    verdict.write_text(json.dumps({"rows": armada_task(ci, monkeypatch, out, "off")}))
    (tmp_path / ".armada.json").write_text(json.dumps({"target": 0.2}))
    base = tmp_path / "base.json"
    base.write_text(json.dumps({f"tests/test_slow.py::{name}": 0.4 for name in ("test_old",
                                                                                 "test_sized[1]")}))

    def slow(*options: str) -> tuple[int, list[str]]:
        monkeypatch.setattr(sys, "argv", ["ci.py", "slow", str(verdict), *options])
        code = ci.main()
        printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
        return code, sorted(item["test"].partition("::")[2] for item in printed)

    assert slow() == (0, ["test_new", "test_old", "test_sized[1]", "test_sized[big]"])
    assert slow("--new", str(base)) == (1, ["test_new", "test_sized[big]"])
