"""What Dew's CI records of a test file's run (tools/armada/lifetime.py, followed.py, executed.py), whose
record keys the file's row in the test cache (tools/armada/ci.py's `cache_key`): the code its run executed,
read, imported and started, for the process's whole life, and its children's."""

import json
import shutil
import time

import pytest
from armada_support import ON_SRC, PASSING, cached, interpreter, lifetime_task, loaded, reusable_now, written
from tool_support import REPO_ROOT


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_pin_reruns_the_files_that_imported_its_distribution_and_pytests_config_read_none(ci, tmp_path,
                                                                                          monkeypatch,
                                                                                          cache_worker):
    """A file's record names each installed distribution its run imported a module of (followed.py's `DIST`),
    keyed by its pins in the environment's locks: a bump of einops's pin reruns the file that imported einops
    and the one that read its installed version alone (importlib.metadata, which imports none of it, from a
    wheel's dist-info), a bump of vendored's the one that read an unversioned egg's, and each reuses the rest,
    the one that imported JAX among them, whose search for a plugin opens every installed one's metadata.
    A bump of rime's reruns the file that took a name whose sources it changed (its wheel's
    `rime/parts.json`), by an attribute or by `getattr`, and the one that listed the module, no other that
    imported it (row 19743: each reran the suite); of its library for XLA, the one that compiled for a GPU,
    not one that listed JAX's devices, which loads it too, and so another build of it named in the wheel's
    place (`RIME_XLA_LIB_PATH`), the wheel's then no input; a wheel that carries no table, every file that
    imported it; each though another interpreter's environment keeps its own, and one beside them, the type
    checkers', holds none (2026-12-24: it re-keyed each by every pin, and no runner's record matched the
    fleet's key).
    pytest's own read of pyproject.toml for its configuration is no file's input beside what every key holds
    of it (followed.py's `configuring`): a lint table's edit reuses every row, and an edit to pytest's options
    reruns them all (2026-12-13: a lock or pyproject.toml change ran the suite cold)."""
    project = '[tool.pytest.ini_options]\nmarkers = ["a"]\n\n[tool.ruff]\nline-length = {}\n'
    (tmp_path / "pyproject.toml").write_text(project.replace("{}", "110"))
    (tmp_path / ".armada.json").write_text('{"environment": {"key": ["locks/cpu.txt"]}}\n')
    lock = tmp_path / "locks/cpu.txt"
    lock.parent.mkdir()
    pinned = ("einops=={} \\\n    --hash=sha256:aa\nvendored=={} \\\n    --hash=sha256:cc\n"
              "rime=={} \\\n    --hash=sha256:dd\n")
    lock.write_text(pinned.format(1, 1, 1))
    names = {"SoftmaxTrack": "a", "blake3_domain_bytes": "a", "librime_xla.so": "a"}
    table, other = (tmp_path / f".venv-{python}/lib/python{python}/site-packages/rime/parts.json"
                    for python in ("3.12", "3.14"))

    def released(at=table, **moved):
        at.parent.mkdir(parents=True, exist_ok=True)
        at.write_text(json.dumps({"format": 1, "names": names | moved, "files": {}}))

    released()
    released(other)
    (tmp_path / ".venv-tools").mkdir()
    # An unversioned egg's metadata (`vendored.egg-info/PKG-INFO`), as a source install leaves it.
    egg = tmp_path / "site-packages/vendored.egg-info"
    egg.mkdir(parents=True)
    (egg / "PKG-INFO").write_text("Metadata-Version: 1.0\nName: vendored\nVersion: 1\n")
    # The GPU compiled for, stated: a host without one describes none itself.
    gpu = ("'cuda', topology='1x1x1', target_config='''platform_name: \"CUDA\" "
           "gpu_device_info { core_count: 72 device_memory_size: 25769803776 "
           "cuda_compute_capability { major: 8 minor: 6 } }'''")
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_array.py": "import einops\ndef test_array():\n    assert einops.rearrange\n",
        "test_b.py": PASSING["test_b.py"],
        "test_egg.py": f"import sys\nsys.path.insert(0, {str(egg.parent)!r})\n"
                       "from importlib.metadata import version\n"
                       "def test_egg():\n    assert version('vendored') == '1'\n",
        "test_gpu.py": "from jax.experimental import topologies\n"
                       f"def test_gpu():\n    assert topologies.get_topology_desc('', {gpu}).devices\n",
        "test_jax.py": "import jax\ndef test_jax():\n    assert jax.devices('cpu')\n",
        "test_named.py": "import rime\ndef test_named():\n    assert getattr(rime, 'Softmax' + 'Track')\n",
        "test_rime.py": "import rime\ndef test_rime():\n    assert rime.blake3_domain_bytes('a', b'a')\n",
        "test_vars.py": "import rime\ndef test_vars():\n    assert vars(rime)['SoftmaxTrack']\n",
        "test_version.py": "from importlib.metadata import version\n"
                           "def test_version():\n    assert version('einops')\n"}, {})

    def rerun():
        names = ("array", "b", "egg", "gpu", "jax", "named", "rime", "vars", "version")
        return [name for name, kept in zip(names, reused(), strict=True) if not kept]

    assert rerun() == []
    lock.write_text(pinned.format(2, 1, 1))
    assert rerun() == ["array", "version"]
    lock.write_text(pinned.format(1, 2, 1))
    assert rerun() == ["egg"]
    lock.write_text(pinned.format(1, 1, 2))
    released(SoftmaxTrack="b")
    assert rerun() == ["named", "vars"]
    released(blake3_domain_bytes="b")
    assert rerun() == ["rime", "vars"]
    released(**{"librime_xla.so": "b"})
    assert rerun() == ["gpu", "vars"]
    table.unlink()
    assert rerun() == ["gpu", "named", "rime", "vars"]
    released()
    lock.write_text(pinned.format(1, 1, 1))
    named, keys = tmp_path / "librime_xla.so", []
    monkeypatch.setenv("RIME_XLA_LIB_PATH", str(named))
    for build, shipped in ((b"one", "a"), (b"two", "a"), (b"two", "b")):
        named.write_bytes(build)
        released(**{"librime_xla.so": shipped})
        assert rerun() == ["gpu"]
        keys.append(ci.digests.contents(ci.digests.followed.RIME_LIBRARY))
    assert keys[0] != keys[1] == keys[2]
    released()
    monkeypatch.delenv("RIME_XLA_LIB_PATH")
    (tmp_path / "pyproject.toml").write_text(project.replace("{}", "100"))
    assert rerun() == []
    (tmp_path / "pyproject.toml").write_text(project.replace("{}", "110").replace('["a"]', '["a", "b"]'))
    assert len(rerun()) == 9


MODULE = """import functools
LIMIT = 3


def scaled(x, by=2):
    '''x by two.'''
    return x * by


def unused(x):
    '''Less one.'''
    return x - 1


class Shape:
    sides = 4

    def area(self, side):
        return side * side

    def perimeter(self, side):
        return self.sides * side
"""


def test_an_edit_reruns_the_files_whose_run_executed_what_it_changed(ci, tmp_path, monkeypatch,
                                                                       cache_worker):
    """A file's key covers the code its run executed, each function it ran, each name of a module it read,
    and the top level of each module it imported (what importing it does beyond binding names: the modules
    it loads, its classes' attributes and methods' signatures, defaults and decorators), not a module's
    whole text: an edit to a function no run executed, a constant or a default no run read, or one that
    only moves lines or rewords a docstring, reruns no file, and an edit to what a run executed or read
    reruns it alone, each file of a task run in a process of its own (ci.py's `task`)."""
    edits = [
        ("a function no test ran",
         ("    return x - 1", "    return x - 2"), [False, False]),
        ("the docstring of one no test ran", ("Less one.", "One less."), [False, False]),
        ("the docstring of one a test ran", ("x by two.", "Twice x."), [False, False]),
        ("a function the first file ran", ("    return x * by", "    return by * x + 0"), [True, False]),
        ("a method the last file ran",
         ("        return side * side", "        return side ** 2"), [False, True]),
        ("a method no test ran",
         ("        return self.sides * side", "        return side * self.sides"), [False, False]),
        ("a default", ("def scaled(x, by=2):", "def scaled(x, by=3):"), [True, False]),
        ("a module's constant no run read", ("LIMIT = 3", "LIMIT = 4"), [False, False]),
        ("a class's attribute", ("    sides = 4", "    sides = 5"), [True, True]),
        ("lines moved", ("import functools\n", "import functools\n\n\n# a note above\n\n"), [False, False]),
    ]
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_a.py": ON_SRC + "import m\ndef test_a():\n    assert m.scaled(2) == 4\n",
        "test_b.py": ON_SRC + "import m\ndef test_b():\n    assert m.Shape().area(3) == 9\n"},
        {"m.py": MODULE})
    assert reused() == [True, True]
    for label, (old, changed), rerun in edits:
        (tmp_path / "src/m.py").write_text(MODULE.replace(old, changed))
        assert reused() == [not each for each in rerun], label
    (tmp_path / "src/m.py").write_text(MODULE)
    assert reused() == [True, True]


EFFECTS = {
    "reg.py": "REG = []\n\n\ndef _install():\n    REG.append(1)\n\n\n_install()\nREG = []\n",
    "snap.py": "import sys\n\nLIMIT = 1\nSNAPSHOT = vars(sys.modules[__name__])['LIMIT']\n",
    "keyed.py": "registry = []\n\n\nclass Key:\n    def __hash__(self):\n        registry.append(1)\n"
                "        return 0\n\n\nkey = Key()\n",
    "helper.py": "registry = []\n\n\nclass Adapter:\n    @property\n    def size(self):\n"
                 "        registry.append(2)\n        return 0\n\n\nadapter = Adapter()\n",
    "lent.py": "from helper import adapter\n",
    "shadow.py": "from functools import partial\n\nREG = []\n\n\ndef partial(*given):\n    REG.append(1)\n",
    "made.py": "from __future__ import annotations\n\nimport dataclasses\n\nLIMIT = 1\nSPARE = 1\n\n\n"
               "@dataclasses.dataclass\nclass Point:\n    x: int = 0\n    y: '(int)' = 0\n",
    "pattern.py": "import re\n\nLIMIT = 1\nPATTERN = re.compile('a')\n",
    "pair.py": "LIMIT = 1\npair = (1, 2)\nLOW, HIGH = pair\n",
    "spaced.py": "LIMIT = 1\nSNAP = globals()['LIMIT']\n",
    "names.py": "A = 1\nB = 2\n",
    "pkg2/__init__.py": "__version__ = '1.0'\nfrom pkg2 import sub\n",
    "pkg2/sub.py": "import pkg2\n\nSEEN = pkg2.__version__\n",
    "annotated.py": "import inspect\n\nLIMIT = 1\n\n\nclass C:\n    x: 'list[LIMIT]'\n\n\n"
                    "HINTS = inspect.get_annotations(C, eval_str=True)\n",
    "got.py": "LIMIT = 1\n",
}


def test_what_a_modules_import_does_is_the_input_of_the_runs_that_read_what_it_changed(
        ci, tmp_path, monkeypatch, cache_worker):
    """Each statement of a module's import that may change what a run reads reruns it once it is edited,
    moved or added: a name bound again moved before the call that fills it, a name the module reads of its
    own namespace by hand, a set hashing the module's own object, a property of an imported object read, and
    a call of a name that shadows an import, a call that may raise, an unpacking of a value no display gives,
    a top level's read of its own namespace by `globals()` or `inspect.get_annotations`, the order of its
    names, a binding moved past an import that reads it, and a module taken by its name from `sys.modules` by
    `get`. A function added changes none of it, and a dataclass made as its module is imported keeps its
    module's other names apart."""
    readers = {"reg": "reg.REG == []", "snap": "snap.SNAPSHOT == 1", "keyed": "keyed.registry == []",
               "lent": "helper.registry == []", "shadow": "shadow.REG == []", "made": "made.LIMIT == 1",
               "pattern": "pattern.LIMIT == 1", "pair": "pair.LIMIT == 1", "spaced": "spaced.SNAP == 1",
               "names": "list(vars(names))[-2:] == ['A', 'B']", "pkg2": "pkg2.sub.SEEN == '1.0'",
               "annotated": "annotated.HINTS == {'x': list[1]}", "got": "sys.modules.get('got').LIMIT == 1"}
    (tmp_path / "src/pkg2").mkdir(parents=True)
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        f"test_{name}.py": f"{ON_SRC}import helper, {name}\ndef test_{name}():\n    assert {check}\n"
        for name, check in readers.items()}, EFFECTS)
    assert reused() == [True] * len(readers)
    edits = [("reg.py", EFFECTS["reg.py"] + "\n\ndef spare():\n    return 1\n", None, "a function added"),
             ("made.py", EFFECTS["made.py"].replace("SPARE = 1", "SPARE = 2"), None, "a name no run read"),
             ("reg.py", EFFECTS["reg.py"].replace("_install()\nREG = []", "REG = []\n_install()"), 0,
              "a name bound again moved before the call that fills it"),
             ("snap.py", EFFECTS["snap.py"].replace("LIMIT = 1", "LIMIT = 2"), 1, "a namespace read by hand"),
             ("keyed.py", EFFECTS["keyed.py"] + "unused = {key}\n", 2, "a set hashing the module's object"),
             ("lent.py", EFFECTS["lent.py"] + "unused = adapter.size\n", 3, "an imported object's property"),
             ("shadow.py", EFFECTS["shadow.py"] + "unused = partial(print)\n", 4,
              "a name shadowing an import"),
             ("pattern.py", EFFECTS["pattern.py"].replace("'a'", "'('"), 6, "a call that may raise"),
             ("pair.py", EFFECTS["pair.py"].replace("(1, 2)", "(1, 2, 3)"), 7,
              "an unpacking of another value"),
             ("spaced.py", EFFECTS["spaced.py"].replace("LIMIT = 1", "LIMIT = 2"), 8,
              "a top level's globals()"),
             ("names.py", "B = 2\nA = 1\n", 9, "the order of a module's names"),
             ("pkg2/__init__.py", "from pkg2 import sub\n__version__ = '1.0'\n", 10,
              "a binding moved past an import that reads it"),
             ("annotated.py", EFFECTS["annotated.py"].replace("LIMIT = 1", "LIMIT = 2"), 11,
              "inspect.get_annotations at the top level"),
             ("got.py", "LIMIT = 2\n", 12, "a module sys.modules.get takes by its name")]
    for name, text, rerun, said in edits:
        (tmp_path / "src" / name).write_text(text)
        assert reused() == [index != rerun for index in range(len(readers))], said
        (tmp_path / "src" / name).write_text(EFFECTS[name])


TYPED = """from collections.abc import Mapping
import typing


def slots(kind):
    return vars(kind).get("__slots__", ())


TABLE = {"a": 1, **dict.fromkeys(("b", "c"), 2)}


def keyed(x, table: Mapping[str, object] = None) -> int | None:
    return x


def other(x: list[int]) -> dict[str, int]:
    return {"x": x[0]}


def checked(x: typing.Optional[int]) -> int:
    return x


def reads():
    return TABLE["b"]


LIMIT = 3


def defaulted(x=LIMIT):
    return x


def generic[T](x: T) -> T:
    return x
"""
WRITTEN = """from collections.abc import Mapping


def mark(kind):
    vars(kind)["seen"] = True


def keyed(x, table: Mapping[str, object] = None):
    return x


def other(x):
    return x
"""


def test_an_annotation_or_a_table_no_other_run_reads_reruns_only_the_runs_that_read_its_name(
        ci, tmp_path, monkeypatch, cache_worker):
    """A function's annotations, which Python 3.12 evaluates as the module is imported, and a table built of
    constants by `dict.fromkeys` are their names' bindings alone where making them runs nothing: an annotation
    subscripting a builtin's or a `collections.abc` generic, or joining types by `|`, changed, reruns the runs
    that read the function and no other importer's, and a key or a value of the table the runs that read the
    table, as a default or an annotation reading a name bound above it or a generic function's type parameter;
    a `vars(x)` read where it is made reads no name of the module's. What may raise as the module is
    imported (a `typing` generic, which checks its operands, a name not yet bound, as an annotation's or a
    default's bound only below it, a division by zero) or run other code (a union comparing aliases of
    values as it drops repeats), and a module that may write a `vars` it makes, whose names it may bind by
    text, keep every importer's run theirs (2027-01-02: a signature edit of `dew._code`'s reran 914 of 989
    rows)."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_keyed.py": ON_SRC + "import m\ndef test_keyed():\n    assert m.keyed(1) == 1\n",
        "test_other.py": ON_SRC + "import m\ndef test_other():\n    assert m.other([2]) == {'x': 2}\n",
        "test_reads.py": ON_SRC + "import m\ndef test_reads():\n    assert m.reads() == 2\n",
        "test_written.py": ON_SRC + "import w\ndef test_written():\n    assert w.other(3) == 3\n"},
        {"m.py": TYPED, "w.py": WRITTEN})
    assert reused() == [True] * 4
    edits = [("m.py", "Mapping[str, object]", "Mapping[str, int]", [False, True, True, True]),
             ("m.py", "-> int | None", "-> int | str | None", [False, True, True, True]),
             ("m.py", '("b", "c"), 2)', '("b", "c"), 3)', [True, True, False, True]),
             ("m.py", '("b", "c")', '("b", "c", "d")', [True, True, False, True]),
             ("m.py", "typing.Optional[int]", "typing.Optional[str]", [False, False, False, True]),
             ("m.py", "x: list[int]", "x: list[Missing]", [False, False, False, True]),
             ("m.py", "-> int | None", "-> list[TABLE] | list[TABLE]", [False, False, False, True]),
             ("m.py", '("b", "c"), 2)', '("b", "c"), 1 // 0)', [False, False, False, True]),
             ("m.py", "LIMIT = 3", "LIMIT = 4", [True, True, True, True]),
             ("m.py", "(x: T) -> T:", "(x: T) -> list[T]:", [True, True, True, True]),
             ("m.py", "LIMIT = 3\n\n\ndef defaulted(x=LIMIT):\n    return x\n",
              "def defaulted(x=LIMIT):\n    return x\n\n\nLIMIT = 3\n", [False, False, False, True]),
             ("w.py", "Mapping[str, object]", "Mapping[str, int]", [True, True, True, False])]
    # Each edit, and which files' rows are reused after it: test_keyed, test_other, test_reads, test_written.
    for name, old, changed, kept in edits:
        text = (tmp_path / "src" / name).read_text()
        (tmp_path / "src" / name).write_text(text.replace(old, changed))
        assert reused() == kept, (name, changed)
        (tmp_path / "src" / name).write_text(text)
    assert reused() == [True] * 4


EXITING = """import subprocess, sys


def test_exits():
    program = "import sys; sys.path.insert(0, 'src'); import status; raise SystemExit(status.STATUS)"
    assert subprocess.run([sys.executable, '-c', program]).returncode == 7
"""
SHORT = """import subprocess, sys


def test_{name}():
    program = ("import resource, sys; hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]; "
               "resource.setrlimit(resource.RLIMIT_FSIZE, (1, hard)); sys.path.insert(0, 'src'); "
               "import status; {lift}")
    subprocess.run([sys.executable, '-c', program], check=True)
"""


def test_a_childs_reads_are_its_input_however_it_ends_and_a_child_short_of_them_keeps_none(
        ci, tmp_path, monkeypatch, cache_worker):
    """A child program that puts the checkout on its path, then imports from it, reads what it imported as
    it ends, by return or by an exception (a CLI's `SystemExit(status.STATUS)`); and a child whose log was
    refused lines it never wrote (a file-size limit it set and never lifted) leaves its file no key, where
    one that lifted it before it ended keeps its."""
    lift = "resource.setrlimit(resource.RLIMIT_FSIZE, (hard, hard))"
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_exits.py": EXITING, "test_short.py": SHORT.format(name="short", lift="pass"),
        "test_lifted.py": SHORT.format(name="lifted", lift=lift)}, {"status.py": "STATUS = 7\nSPARE = 1\n"})
    assert reused() == [True, False, True]
    (tmp_path / "src/status.py").write_text("STATUS = 7\nSPARE = 2\n")
    assert reused() == [True, False, True], "a name no child read"
    (tmp_path / "src/status.py").write_text("STATUS = 8\nSPARE = 1\n")
    assert reused() == [False, False, True], "the name the exiting child read"


def test_a_process_ending_1_after_its_tests_passed_is_red(ci, tmp_path, monkeypatch):
    """A pytest process that ends 1 though every test it reported passed (a late hook's os._exit) is no
    green: its tests ran in a process that failed, and every row it held is red."""
    written(tmp_path, {"conftest.py": "import os, pytest\n@pytest.hookimpl(trylast=True)\n"
                                      "def pytest_sessionfinish(session):\n    os._exit(1)\n", **PASSING})
    interpreter(tmp_path, "3.12")
    ci.task("3.12", ["tests/test_a.py", "tests/test_b.py"], "", tmp_path / "verdict.json", 600.0)
    rows = {row["name"]: row for row in json.loads((tmp_path / "verdict.json").read_text())["rows"]}
    # Each file's one test reported and passed, and its row red for its process alone.
    assert {name: list(row["tests"]) for name, row in rows.items()} == {
        "3.12:tests/test_a.py": ["tests/test_a.py::test_a"],
        "3.12:tests/test_b.py": ["tests/test_b.py::test_b"],
    }
    for row in rows.values():
        assert row["skipped"] == [] == row["failed"], row
        assert row["exitCode"] == 1 and row["kind"] == "whole" and "first_failure" not in row, row


@pytest.mark.parametrize("together", [True, False], ids=["one process", "a process a file"])
def test_each_files_record_is_its_own_where_files_share_a_process(ci, tmp_path, monkeypatch, cache_worker,
                                                                  together):
    """Each input moves exactly the files that may have seen it (row 2642): a fixture's arrival reruns its
    prober, the process's last file, alone; a helper shadowing a name only a file's child imported reruns
    that file alone; a module one file imported lazily reruns it, and, where files share a process (a
    census's, a coverage run's), every file the process ran after it, which what it left may serve, none
    where each file runs in its own (ci.py's `task`); and two files whose records share inputs never take
    each other's row."""
    child = ("import site, sysconfig; site.addsitedir(sysconfig.get_paths()['purelib']); "
             "import tabnanny")
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, together=together, files={
        "test_child.py": f"import subprocess, sys\ndef test_child():\n"
                         f"    subprocess.run([sys.executable, '-c', {child!r}], check=True)\n",
        "test_lazy.py": ON_SRC + "import holder\ndef test_lazy():\n    import lazy\n"
                                 "    holder.VALUES['lazy'] = lazy.VALUE\n",
        "test_later.py": "import holder\ndef test_later():\n    assert holder.VALUES.get('lazy', 1) == 1\n",
        "test_probe.py": "import os\ndef test_probe():\n"
                         "    assert not os.path.exists('tests/fixtures/f.txt')\n",
        "holder.py": "VALUES = {}\n"}, sources={"lazy.py": "VALUE = 1\n"})
    assert reused() == [True, True, True, True]
    (tmp_path / "tests/fixtures").mkdir()
    (tmp_path / "tests/fixtures/f.txt").write_text("")
    assert reused() == [True, True, True, False]
    (tmp_path / "tests/fixtures/f.txt").unlink()
    (tmp_path / "tests/tabnanny.py").write_text("")
    assert reused() == [False, True, True, True]
    (tmp_path / "tests/tabnanny.py").unlink()
    (tmp_path / "src/lazy.py").write_text("VALUE = 2\n")
    assert reused() == [True, False, not together, not together]
    (tmp_path / "src/lazy.py").write_text("VALUE = 1\n")
    common = ci.shared("3.12")
    names = ("tests/test_lazy.py", "tests/test_later.py")
    found = [ci.reused("3.12", name, "", common)["name"] for name in names]
    assert found == [f"3.12:{name}" for name in names]


def test_a_green_run_of_a_host_without_the_caches_token_is_kept_by_one_with_it(ci, tmp_path, monkeypatch,
                                                                               cache_worker):
    """A public runner's green rows are reused as a fleet task's are, once a task that holds the cache's
    token keeps what they left (`left_ran`, `keep`): by what each executed and read, with what only its host
    can tell as that host found it; a red leaves nothing, and one whose inputs beside its code are not this
    checkout's, those every row shares among them, or that does not state what only its host can tell, is
    not kept, nor one planned before a red of it. That red revokes it on every class, as a green of any stands
    for them all. A plan on its commit finds it though a later tree's run of the row ran other code."""
    monkeypatch.delenv("DEW_XLA_CACHE_TOKEN", raising=False)
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    monkeypatch.setenv(ci.run_keys.RAN, str(tmp_path / "ran"))
    written(tmp_path, {
        "test_m.py": ON_SRC + "import os, m\ndef test_m():\n    assert m.one() == 1\n"
                              "    assert not os.path.exists('tests/fixtures/f.txt')\n",
        "test_red.py": "def test_red():\n    assert False\n"})
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.py").write_text("def one():\n    return 1\n\n\ndef two():\n    return 2\n")
    interpreter(tmp_path, "3.12")
    tests = ["tests/test_m.py", "tests/test_red.py"]
    ci.task("3.12", tests, "", tmp_path / "verdict.json", 600.0, "off")
    left, = [json.loads(path.read_text()) for path in (tmp_path / "ran").iterdir()]
    cached(monkeypatch, cache_worker[0])
    assert reusable_now(ci, tests) == [False, False]

    def keep(each: dict, since: float) -> tuple[list[dict], dict[str, int]]:
        return ci.run_keys.keep([each], ci.shared, ci.reused_classes(), since)

    planned_at = time.time()
    for other in ({"common": "0" * 64}, {"stated": {}}, {"beside": {"dist": "0" * 64}}):
        assert keep({**left, **other}, planned_at)[1]["kept"] == 0
    assert keep(left, planned_at) == ([], {"kept": 1}) and reusable_now(ci, tests) == [True, False]
    # The record tells when the run ended, not when it was kept.
    record = ci.recorded(ci.record_key("3.12", left["row"]["name"], left["class"]), "token")
    assert record["at"] == left["at"] < planned_at
    # One kept after another run of the row that ended later leaves that one's record the last: a judge kept
    # late took the place of one that ended after it, whose stop no plan then found.
    second, first, third = (left["at"] + (planned_at - left["at"]) * part for part in (0.5, 0.25, 0.75))
    for ended, last in ((second, second), (first, second), (third, third)):
        assert keep({**left, "at": ended}, time.time())[1] == {"kept": 1}
        row = "3.12", left["row"]["name"], left["class"]
        for place in (ci.record_key(*row), ci.record_key(*row, left["common"]),
                      ci.last_green_key(*row, left["common"])):
            assert ci.recorded(place, "token")["at"] == last
    assert reusable_now(ci, tests) == [True, False]
    # A red of it ends its green's epoch, whatever class either ran on; and no green planned before that red
    # is kept in the epoch it begins, though one planned after is.
    red = {"python": "3.12", "row": {"name": left["row"]["name"], "exitCode": 1}}
    assert keep(red, planned_at) == ([red["row"]], {}) and reusable_now(ci, tests) == [False, False]
    assert keep(left, planned_at)[1] == {"an epoch begun since its plan": 1}
    assert keep(left, time.time()) == ([], {"kept": 1}) and reusable_now(ci, tests) == [True, False]
    module = (tmp_path / "src/m.py").read_text()
    for old, new, reused in (("return 2", "return 3", True), ("return 1", "return 0", False)):
        (tmp_path / "src/m.py").write_text(module.replace(old, new))
        assert reusable_now(ci, tests) == [reused, False], new
    (tmp_path / "src/m.py").write_text(module)
    monkeypatch.setattr(ci.run_keys, "head_commit", lambda: "a" * 40)
    assert keep(left, time.time())[1] == {"kept": 1}
    monkeypatch.delenv(ci.run_keys.RAN)
    monkeypatch.setattr(ci.run_keys, "head_commit", lambda: "b" * 40)
    (tmp_path / "src/m.py").write_text(module.replace("return 1", "return two() - 1"))
    # A run ended when its pytest did, not once what it wrote was looked for.
    changed, looked = ci.watched.changed, []
    monkeypatch.setattr(ci.watched, "changed", lambda *stamps: looked.append(time.time()) or changed(*stamps))
    began = time.time()
    ci.task("3.12", tests[:1], "", tmp_path / "verdict.json", 600.0)
    record = ci.recorded(ci.record_key("3.12", left["row"]["name"], left["class"]), "token")
    assert began < record["at"] < looked[0]
    (tmp_path / "src/m.py").write_text(module)
    for mainline, reused in (("b" * 40, False), ("a" * 40, True)):
        monkeypatch.setenv("DEW_MAINLINE", mainline)
        assert reusable_now(ci, tests) == [reused, False], mainline
    (tmp_path / "tests/fixtures").mkdir()
    (tmp_path / "tests/fixtures/f.txt").write_text("")
    assert reusable_now(ci, tests) == [False, False]
    # A red that no kill ended takes no place among the runs that did, and ends its green's epoch as they do.
    (tmp_path / "tests/fixtures/f.txt").unlink()
    (tmp_path / "src/m.py").write_text(module.replace("return 1", "return 0"))
    finished, row = ci.ran_pytest, ("3.12", left["row"]["name"], left["class"], ci.shared("3.12"), "token")
    monkeypatch.setattr(ci, "ran_pytest", lambda *run: finished(*run)._replace(ended=None))
    green = ci.epoch(*row)
    ci.task("3.12", tests[:1], "", tmp_path / "verdict.json", 600.0)
    (tmp_path / "src/m.py").write_text(module)
    assert json.loads((tmp_path / "verdict.json").read_text())["rows"][0]["exitCode"]
    assert ci.epoch(*row) != green
    assert ci.recorded(ci.record_key("3.12", left["row"]["name"], left["class"]), "token") == record


def test_a_release_runs_none_of_the_files_that_digest_dews_source_again(ci, tmp_path, monkeypatch,
                                                                         cache_worker):
    """`dew._code.whole_digest` names the records Dew's caches look for (the rung cache's, a verified
    mapping's, a saved source's export) by every source file of the package, so a file that calls it runs
    again for any edit to Dew, which a cache hit may have hidden from it, but not for a release's version
    (`dew._version`), which no code computes from: train 396 reused 1 of 2,279 rows for its version bump.
    Under the suite's environment, which names them for each pytest process (`DEW_CODE_ID`), a file runs again
    for the code it ran alone: a task gives each file a process, so none finds what another's child kept,
    whose code no record but that other's holds (row 20238)."""
    package = tmp_path / "src" / "dew"
    shutil.copytree(REPO_ROOT / "src" / "dew", package, ignore=shutil.ignore_patterns("__pycache__"))
    (package / "_version.py").write_text('__version__ = "0.2.0"\n')
    (package / "spare.py").write_text("def spare():\n    return 1\n")
    files = {"test_digested.py": ON_SRC + "from dew._code import whole_digest\n"
                                          "def test_digested():\n    assert whole_digest()\n"}
    monkeypatch.delenv("DEW_CODE_ID", raising=False)
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, files, {})
    assert reused() == [True]
    (package / "_version.py").write_text('__version__ = "0.3.0"\n')
    assert reused() == [True]
    (package / "spare.py").write_text("def spare():\n    return 2\n")
    assert reused() == [False]
    # Beside the checkout, a write into which costs a file its key.
    (kept := tmp_path.with_name(f"{tmp_path.name}-kept")).mkdir()
    (package / "alone.py").write_text("VALUE = '1'\n")
    record = f"Path({str(kept)!r}, whole_digest())"
    child = ("import site, sys, sysconfig; site.addsitedir(sysconfig.get_paths()['purelib']); "
             "sys.path.insert(0, 'src'); from pathlib import Path; from dew import alone; "
             f"from dew._code import whole_digest; {record}.write_text(alone.VALUE)")
    named = ON_SRC + "import subprocess\nfrom pathlib import Path\nfrom dew._code import whole_digest\n"
    written(tmp_path, {
        "conftest.py": f"import os, sys\nsys.path.append({str(REPO_ROOT / 'tests')!r})\n"
                       "import lane_environment\nlane_environment.configure_lane(os.environ)\n",
        "test_keeps.py": named + "def test_keeps():\n"
                         f"    subprocess.run([sys.executable, '-c', {child!r}], check=True)\n"
                         f"    assert {record}.exists()\n",
        "test_finds.py": named + f"def test_finds():\n    assert not {record}.exists()\n"})
    tests = [f"tests/test_{name}.py" for name in ("digested", "keeps", "finds")]
    assert ci.task("3.12", tests, "", tmp_path / "verdict.json", 600.0) == 0
    assert reusable_now(ci, tests) == [True, True, True]
    (package / "spare.py").write_text("def spare():\n    return 3\n")
    (package / "alone.py").write_text("VALUE = '2'\n")
    assert reusable_now(ci, tests) == [True, False, True]
