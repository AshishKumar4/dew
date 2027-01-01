"""What Dew's CI records of a test file's run (tools/armada/lifetime.py, followed.py, executed.py), whose
record keys the file's row in the test cache (tools/armada/ci.py's `cache_key`): the code its run executed,
read, imported and started, for the process's whole life, and its children's."""

import json
import shutil
import time

import pytest
import wheels
from armada_support import ON_SRC, PASSING, cached, interpreter, lifetime_task, loaded, reusable_now, written
from tool_support import REPO_ROOT, load


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_python_child_uv_runs_over_this_environment_joins_its_files_record(ci, tmp_path, monkeypatch,
                                                                            cache_worker):
    """uv's run of this very interpreter with a requirement layered over its environment (`uv run --python
    <this interpreter> --with ...`, a release's code under its own transformers) starts a Python child that
    records itself as any other does: its file keeps its key, which holds until a file it executed changes
    (train 812's review: counted as unfollowed, its file and every one after it in their process kept none).
    """
    url, _, _ = cache_worker
    cached(monkeypatch, url)
    wheel = wheels.wheel(tmp_path, "layered", "1.0")
    launched = ["uv", "run", "--offline", "--no-project", "--python", "{python}", "--with", str(wheel),
                "python", "-c", "import layered, plain"]
    written(tmp_path, {
        "plain.py": "print('plain')\n",
        "test_layered.py": "import subprocess, sys\ndef test_layered():\n"
                           f"    words = [sys.executable if word == '{{python}}' else word\n"
                           f"             for word in {launched!r}]\n"
                           "    subprocess.run(words, check=True, cwd='tests')\n"})
    interpreter(tmp_path, "3.12")
    ci.task("3.12", ["tests/test_layered.py"], "", tmp_path / "verdict.json", 600.0)
    [row] = json.loads((tmp_path / "verdict.json").read_text())["rows"]
    assert row["exitCode"] == 0, row["output"]
    assert reusable_now(ci, ["tests/test_layered.py"]) == [True]
    # The child executed plain.py's module code: a change to what it does moves the file's key.
    (tmp_path / "tests/plain.py").write_text("print('plain, again')\n")
    assert reusable_now(ci, ["tests/test_layered.py"]) == [False]


def test_what_a_conftest_starts_before_any_test_is_every_files_input(ci, tmp_path, monkeypatch,
                                                                     cache_worker):
    """A Python child a conftest starts before the first test, which no test file owns, runs for every
    file the process runs: the code it executes is each one's input, so an edit to it reruns them all. A
    start a conftest makes that no event follows (a shell) leaves every file without a key, and their
    tests still pass."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "conftest.py": "import subprocess, sys\nsubprocess.run([sys.executable, 'src/x.py'], check=True)\n",
        **PASSING}, {"x.py": "print('x')\n"})
    assert reused() == [True, True]
    (tmp_path / "src/x.py").write_text("print('x, again')\n")
    assert reused() == [False, False]
    (tmp_path / "tests/conftest.py").write_text(
        "import subprocess\nsubprocess.run(['sh', '-c', 'true'], check=True)\n")
    ci.task("3.12", ["tests/test_a.py", "tests/test_b.py"], "", tmp_path / "verdict.json", 600.0)
    assert reused() == [False, False]


def test_what_runs_after_the_last_test_is_every_files_input(ci, tmp_path, monkeypatch, cache_worker):
    """What a session runs after its last test, which no test file owns (a session fixture's finalizer, a late
    sessionfinish hook, an atexit a conftest registered, and what a hook of the root's conftest runs once a
    session fixture's ending is done, pytest_fixture_post_finalizer, a plain hook or a wrapper around the
    others), is every file's input: an edit to it reruns them all."""
    (tmp_path / "conftest.py").write_text(
        ON_SRC + "import atexit, pytest\n"
        "@pytest.fixture(scope='session', autouse=True)\ndef held():\n    yield\n    import late_fixture\n"
        "@pytest.hookimpl(trylast=True)\ndef pytest_sessionfinish(session):\n    import late_finish\n"
        "atexit.register(lambda: __import__('late_atexit'))\n"
        "def pytest_fixture_post_finalizer(fixturedef, request):\n    if fixturedef.scope == 'session':\n"
        "        import late_hook\n"
        "class _Wrapper:\n"
        "    @pytest.hookimpl(hookwrapper=True)\n"
        "    def pytest_fixture_post_finalizer(self, fixturedef, request):\n"
        "        yield\n"
        "        if fixturedef.scope == 'session':\n"
        "            import late_wrapper\n"
        "def pytest_configure(config):\n"
        "    config.pluginmanager.register(_Wrapper())\n"
    )
    modules = ("late_fixture.py", "late_finish.py", "late_atexit.py", "late_hook.py", "late_wrapper.py")
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, PASSING,
                           dict.fromkeys(modules, "print('late')\n"))
    assert reused() == [True, True]
    for name in modules:
        (tmp_path / "src" / name).write_text("print('late, again')\n")
        assert reused() == [False, False], name
        (tmp_path / "src" / name).write_text("print('late')\n")
        assert reused() == [True, True], name


@pytest.mark.parametrize("rewritten", [False, True], ids=["plain", "under pytest's assertion rewriting"])
def test_a_module_imported_by_name_is_its_files_input_and_no_earlier_files(ci, tmp_path, monkeypatch,
                                                                             cache_worker, rewritten):
    """A module a test imports by name at run time (importlib.import_module) is its file's input as an
    import statement's is, whichever finder pytest put first (its assertion rewriter, for a name a conftest
    registered): a helper of that name added under tests/, which leads sys.path, reruns the file, and no
    file the process ran before it, which never saw that module."""
    registered = "import pytest\npytest.register_assert_rewrite('tabnanny')\n"
    conftest = {"conftest.py": registered} if rewritten else {}
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        **conftest, "test_b.py": PASSING["test_b.py"],
        "test_named.py": "import importlib\ndef test_named():\n"
                         "    assert importlib.import_module('tabnanny')\n"}, {})
    assert reused() == [True, True]
    (tmp_path / "tests/tabnanny.py").write_text("")
    assert reused() == [True, False]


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


def test_a_file_a_session_parameter_revisits_takes_what_ran_between_its_visits(ci, tmp_path, monkeypatch,
                                                                                cache_worker):
    """A session-scoped parameter runs A[0], B[0], A[1], B[1] in one process (a census's or a coverage run's,
    which hold several files in one pytest): what B's first visit executed and cached serves A's second, so
    it is A's input though A ran first; an edit to it reruns A."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, together=True, files={
        "conftest.py": ON_SRC + "import pytest\n@pytest.fixture(scope='session', params=[0, 1])\n"
                                "def visit(request):\n    return request.param\n",
        "holder.py": "VALUES = {}\n",
        "test_a.py": "import holder\ndef test_a(visit):\n"
                     "    assert visit == 0 or holder.VALUES['m'] == 1\n",
        "test_b.py": "import holder\ndef test_b(visit):\n    import m\n"
                     "    holder.VALUES.setdefault('m', m.VALUE)\n"},
        sources={"m.py": "VALUE = 1\n"})
    assert reused() == [True, True]
    (tmp_path / "src/m.py").write_text("VALUE = 2\n")
    assert reused() == [False, False]


def test_each_start_needs_its_own_record_though_two_start_alike(ci, tmp_path, monkeypatch, cache_worker):
    """Two children a file starts alike are two starts, each owing a record: two that record themselves
    keep the file's key, and one that records itself beside one that starts with no site (-S), which no
    recorder sees, leave the file without one, so an edit to what the second ran cannot reuse its row. A
    tool that runs none of the checkout's code owes none, and a file with no test to run keeps its row by its
    text."""
    plain = "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_two.py": "import subprocess, sys\ndef test_two():\n" + plain * 2,
        "test_twice.py": "import subprocess, sys\ndef test_twice():\n" + plain
                         + "    subprocess.run([sys.executable, '-S', 'src/other.py'], check=True)\n",
        "test_tool.py": "import subprocess\ndef test_tool():\n    subprocess.run(['sleep', '0'])\n",
        "test_none.py": "def helper():\n    return 1\n",
        "test_away.py": "import pytest\n@pytest.mark.network\ndef test_away():\n    pass\n",
        "test_b.py": PASSING["test_b.py"]}, {"other.py": "print('other')\n"})
    assert reused() == [True, False, True, True, True, True]
    (tmp_path / "tests/test_none.py").write_text("def helper():\n    return 2\n")
    assert reused() == [True, False, True, False, True, True]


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


HELPER = """def one():
    return 1


def two():
    return 2


def register(function):
    registered.append(function)
    return function


registered = []
"""

BOUND = """from helper import one
from os import sep
LIMIT = 3


def scaled(x):
    return x * LIMIT + one()


def named(x):
    return globals()["LIMIT"] + x


def unused(x):
    return x - 1
"""


def test_a_name_a_module_binds_is_the_input_of_the_runs_that_read_it_alone(ci, tmp_path, monkeypatch,
                                                                              cache_worker):
    """A module's names are each the input of the runs that read one, by a function of the module's or as an
    attribute, or all at once by a name no instruction gives (`getattr` of a name it builds, its globals: the
    last two files'): an unused name imported beside one or an unused function added reruns no file but those
    that read them all, a name an unedited function reads changed or removed reruns that function's runs and
    theirs, and what importing it does beyond binding names (a module more imported, a call, a decorator that
    registers, a name imported that its module may not hold, which fails the import) reruns every file that
    imported it."""
    edits = [
        ("an unused name imported beside one", ("from helper import one", "from helper import one, two"),
         [False, False, True, True]),
        ("an unused function added", ("def unused(x):", "def added():\n    return 0\n\n\ndef unused(x):"),
         [False, False, True, True]),
        ("a constant an unedited function reads", ("LIMIT = 3", "LIMIT = 4"), [True, False, True, True]),
        ("a name an unedited function reads, no longer imported", ("from helper import one",
                                                                   "from helper import two"),
         [True, False, True, True]),
        ("a module more imported", ("from helper import one", "import json\nfrom helper import one"),
         [True, True, True, True]),
        ("a call as it is imported", ("LIMIT = 3", "LIMIT = 3\nprint('imported')"), [True, True, True, True]),
        ("a function a decorator registers", ("def unused(x):", "from helper import register\n\n\n"
                                              "@register\ndef added():\n    return 0\n\n\ndef unused(x):"),
         [True, True, True, True]),
        ("a name imported beside one that its module does not bind", ("from helper import one",
                                                                      "from helper import one, missing"),
         [True, True, True, True]),
        ("a name imported beside one of a module outside the checkout", ("from os import sep",
                                                                         "from os import sep, missing"),
         [True, True, True, True]),
    ]
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_a.py": ON_SRC + "import m\ndef test_a():\n    assert m.scaled(2) == 7\n",
        "test_b.py": ON_SRC + "import m\ndef test_b():\n    assert m.unused(2) == 1\n",
        "test_c.py": ON_SRC + "import m\ndef test_c():\n    assert getattr(m, 'LIM' + 'IT') == 3\n",
        "test_d.py": ON_SRC + "import m\ndef test_d():\n    assert m.named(1) == 4\n"},
        {"m.py": BOUND, "helper.py": HELPER})
    assert reused() == [True] * 4
    for label, (old, changed), rerun in edits:
        (tmp_path / "src/m.py").write_text(BOUND.replace(old, changed))
        assert reused() == [not each for each in rerun], label
    (tmp_path / "src/m.py").write_text(BOUND)
    (tmp_path / "src/helper.py").write_text(HELPER.replace("    return 1", "    return 5"))
    assert reused() == [False, True, True, True], "a function only the first file's run called"
    (tmp_path / "src/helper.py").write_text(HELPER)
    assert reused() == [True] * 4


ORDERED = """LIMIT = 1


def limit(x=LIMIT):
    return x


LIMIT = 2
"""


LENDING = """import importlib


def __getattr__(name):
    return getattr(importlib.import_module("pkg._version"), name)
"""


def test_the_order_of_a_modules_bindings_and_a_name_its_package_lends_are_the_runs_inputs(
        ci, tmp_path, monkeypatch, cache_worker):
    """A name bound again after a default read it, moved before that default, changes what a run calls, though
    no statement's text changes: the run that called it runs again, and an unrelated statement added reruns
    none. A dunder a module binds, read through its package's `__getattr__` (a release's `__version__`), is
    the input of the run that read it."""
    (tmp_path / "src/pkg").mkdir(parents=True)
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_order.py": ON_SRC + "import m\ndef test_order():\n    assert m.limit() == 1\n",
        "test_version.py": ON_SRC + "import pkg\ndef test_version():\n    assert pkg.__version__ == '1.0'\n"},
        {"m.py": ORDERED, "pkg/__init__.py": LENDING, "pkg/_version.py": "__version__ = '1.0'\n"})
    assert reused() == [True, True]
    (tmp_path / "src/m.py").write_text(ORDERED + "\n\nSPARE = 3\n")
    assert reused() == [True, True], "an unrelated statement added"
    (tmp_path / "src/m.py").write_text("LIMIT = 1\nLIMIT = 2\n\n\ndef limit(x=LIMIT):\n    return x\n")
    assert reused() == [False, True], "a name bound again moved before the default that read it"
    (tmp_path / "src/m.py").write_text(ORDERED)
    (tmp_path / "src/pkg/_version.py").write_text("__version__ = '1.1'\n")
    assert reused() == [True, False], "a release's version"


CLASSED = """import sys
import types


class Lazy(types.ModuleType):
    pass


LIMIT = 5
sys.modules[__name__].__class__ = Lazy
"""
REGISTERING = """registry = []


class Adapter:
    def __iter__(self):
        registry.append(1)
        return iter(())

    @property
    def size(self):
        registry.append(2)
        return 0


adapter = Adapter()
"""


def test_a_value_the_checkouts_code_makes_and_a_module_pytest_rewrites_are_their_runs_inputs(
        ci, tmp_path, monkeypatch, cache_worker):
    """A builtin's call, an unpacking or an attribute's read of a value the checkout's code made runs that
    code (an `__iter__` or a property that registers): added, it reruns the run that reads what it changed.
    A module pytest rewrites (`register_assert_rewrite`), loaded by pytest's own loader, and one that gives
    itself a class of its own, record each name taken of them as any other does."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "conftest.py": ON_SRC + "import pytest\npytest.register_assert_rewrite('rewritten')\n",
        "test_registry.py": ON_SRC + "import registering\ndef test_registry():\n"
                                     "    assert registering.registry == []\n",
        "test_rewritten.py": ON_SRC + "import rewritten\ndef test_rewritten():\n"
                                     "    assert rewritten.LIMIT == 3\n",
        "test_classed.py": ON_SRC + "import classed\ndef test_classed():\n    assert classed.LIMIT == 5\n"},
        {"registering.py": REGISTERING, "rewritten.py": "LIMIT = 3\n", "classed.py": CLASSED})
    assert reused() == [True, True, True]
    (tmp_path / "src/registering.py").write_text(REGISTERING + "unused = list(adapter)\n")
    assert reused() == [False, True, True], "a builtin's call that runs the checkout's code"
    for effect, said in (("[*adapter]", "an unpacking"), ("adapter.size", "a property's read")):
        (tmp_path / "src/registering.py").write_text(REGISTERING)
        assert reused() == [True, True, True], said
        (tmp_path / "src/registering.py").write_text(f"{REGISTERING}unused = {effect}\n")
        assert reused() == [False, True, True], said
    (tmp_path / "src/registering.py").write_text(REGISTERING)
    (tmp_path / "src/rewritten.py").write_text("LIMIT = 4\n")
    assert reused() == [True, False, True], "a name of a module pytest rewrote"
    (tmp_path / "src/rewritten.py").write_text("LIMIT = 3\n")
    (tmp_path / "src/classed.py").write_text(CLASSED.replace("LIMIT = 5", "LIMIT = 6"))
    assert reused() == [True, True, False], "a name of a module of a class of its own"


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


PROFILED = """import sys

import m


def reads():
    return m.X + m.X


def test_profiled():
    seen = []
    sys.setprofile(lambda frame, event, arg: seen.append(frame.f_code.co_name))
    reads()
    sys.setprofile(None)
    assert set(seen) <= {"reads", "test_profiled"}, seen
"""
LIMITED = """import resource


def test_limited():
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1, hard))
    try:
        import n
        assert n.X == 1
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
"""


def test_a_run_observes_no_frame_and_no_refused_write_of_the_recorders(
        ci, tmp_path, monkeypatch, cache_worker):
    """What a run observes of itself is what it would unrecorded: a profiler sees no frame of the recorder's
    as the run reads a module's names (a module class's `__getattribute__` was one at each read, and an
    interrupt landed in it), and a file-size limit the run sets refuses none of its own calls for the
    recorder's write (its log's refused line was a checkpoint's error). Both runs are kept, the limited
    one's record closed once its limit is lifted."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_profiled.py": ON_SRC + PROFILED, "test_limited.py": ON_SRC + LIMITED},
        {"m.py": "X = 1\n", "n.py": "X = 1\n"})
    assert reused() == [True, True]
    (tmp_path / "src/n.py").write_text("X = 1\nY = 2\n")
    assert reused() == [True, True], "a name no run read"
    (tmp_path / "src/n.py").write_text("X = 2\n")
    assert reused() == [True, False], "a name the limited run read"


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


def test_what_a_run_sees_of_code_it_never_entered_is_its_input(ci, tmp_path, monkeypatch, cache_worker):
    """What a run sees of a function it never entered is its input as the code it ran is: the function
    value's kind (a generator's), its code object (`__code__`), the module's text it compiled itself, and
    whether the module still compiles, which a body left out would hide."""
    # The body's constant a string, which every Python keeps in co_consts (3.14 loads a small int inline).
    module = ('import sys\n# note\n\n\ndef unused(x):\n    """Less one."""\n    return x, \'one\'\n\n\n'
              'def counted(x):\n    yield x\n')
    # Order files so plain-import `syntax` runs before `exec` ever calls `loader.get_source('m')`.
    cases = [
        ("syntax", "pass", ("    return x, 'one'", "    return x, 'one'\n    break")),
        ("gen", "import inspect\n    assert inspect.isgeneratorfunction(m.counted)",
         ("    yield x", "    return x")),
        ("code", "assert 'one' in m.unused.__code__.co_consts",
         ("    return x, 'one'", "    return x, 'two'")),
        ("exec", "namespace = {}\n    exec(m.__spec__.loader.get_source('m'), namespace)\n"
                 "    assert namespace['unused'](2) == (2, 'one')",
         ("# note", "# edited")),
    ]
    files = {f"test_{idx}_{name}.py": ON_SRC + f"import m\ndef test_{name}():\n    {seen}\n"
             for idx, (name, seen, _) in enumerate(cases)}
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, files, {"m.py": module}, together=True)
    assert reused() == [True] * len(cases)
    # A valid edit inside an unused body misses `code` and `exec` but keeps plain-import `syntax` green,
    # proving `syntax` is not tainted by `exec`'s later explicit `get_source` read.
    (tmp_path / "src/m.py").write_text(module.replace("    return x, 'one'", "    return x, 'two'"))
    assert reused() == [True, True, False, False]
    # A comment-only edit leaves bytecode/co_consts intact so only `exec`'s full-source read misses.
    (tmp_path / "src/m.py").write_text(module.replace("# note", "# edited"))
    assert reused() == [True, True, True, False]
    (tmp_path / "src/m.py").write_text(module)
    assert reused() == [True] * len(cases)
    for idx, (name, _, (old, changed)) in enumerate(cases):
        (tmp_path / "src/m.py").write_text(module.replace(old, changed))
        assert not reused()[idx], name
        (tmp_path / "src/m.py").write_text(module)
        assert reused() == [True] * len(cases), name


COMPILED = (
    "import types\n\n\nclass Meta(type):\n    def __new__(mcls, name, bases, namespace):\n"
    "        namespace['celled'] = '__classcell__' in namespace\n"
    "        return super().__new__(mcls, name, bases, namespace)\n\n\n"
    "class Plain(metaclass=Meta):\n    def unused(self):\n        return 1\n\n\n"
    "def outer():\n    def inner(x=(yield 1)):\n        pass\n    return inner\n")


def test_what_compiling_a_body_makes_of_the_code_around_it_is_its_modules_input(ci, tmp_path,
                                                                                 monkeypatch, cache_worker):
    """What compiling a function's body makes of the code around it, seen without entering the body, is
    its module's top level's input: whether calling the function builds a generator (a yield in a nested
    definition's default, which runs in its scope), and the cell a class body makes for a method's super()."""
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_seen.py": ON_SRC + "import types\nimport m\ndef test_seen():\n"
                                 "    assert isinstance(m.outer(), types.GeneratorType)\n"
                                 "    assert not m.Plain.celled\n"},
        {"m.py": COMPILED})
    assert reused() == [True]
    for label, old, changed in (
        ("a yield in a nested default", "x=(yield 1)", "x=1"),
        ("a method's super()", "        return 1", "        return super()"),
    ):
        (tmp_path / "src/m.py").write_text(COMPILED.replace(old, changed))
        assert reused() == [False], label
        (tmp_path / "src/m.py").write_text(COMPILED)
        assert reused() == [True], label


def test_a_module_imported_from_its_bytecode_alone_is_its_files_input(ci, tmp_path, monkeypatch,
                                                                       cache_worker):
    """A module imported from bytecode with no source beside it is its whole bytecode: an edit to it reruns
    the file that imported it."""
    import py_compile

    url, _, _ = cache_worker
    cached(monkeypatch, url)
    written(tmp_path, {"test_bytecode.py": ON_SRC + "import m\ndef test_bytecode():\n    assert m.VALUE\n"})
    (tmp_path / "src").mkdir()
    interpreter(tmp_path, "3.12")

    def placed(value: int) -> None:
        source = tmp_path / "src/m_source.py"
        source.write_text(f"VALUE = {value}\n")
        py_compile.compile(str(source), cfile=str(tmp_path / "src/m.pyc"), dfile=str(tmp_path / "src/m.py"))
        source.unlink()

    placed(1)
    ci.task("3.12", ["tests/test_bytecode.py"], "", tmp_path / "verdict.json", 600.0)
    assert reusable_now(ci, ["tests/test_bytecode.py"]) == [True]
    placed(2)
    assert reusable_now(ci, ["tests/test_bytecode.py"]) == [False]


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


def test_a_fork_of_a_files_child_is_followed_with_what_its_parent_ran(ci, tmp_path, monkeypatch,
                                                                       cache_worker):
    """A child a test file starts that forks, as the suite's fork server does each worker, keeps the file its
    key, which holds what ran before the fork and in the forked child alike, though that child is killed. So
    does one the test process spawns through multiprocessing, whose key holds what the child ran, where Python
    audits that start too, as 3.14 does."""
    forks = ("import os, signal, site, sys, sysconfig\n"
             "site.addsitedir(sysconfig.get_paths()['purelib'])\n"
             "sys.path.insert(0, 'src')\nimport m\nm.before()\npid = os.fork()\n"
             "if pid == 0:\n    m.after()\n    os.kill(os.getpid(), signal.SIGKILL)\n"
             "assert os.waitpid(pid, 0)[1] == signal.SIGKILL\n")
    module = "def before():\n    return 1\n\n\ndef after():\n    return 2\n\n\ndef unused():\n    return 3\n"
    reused = lifetime_task(ci, tmp_path, monkeypatch, cache_worker, {
        "test_forks.py": "import subprocess, sys\ndef test_forks():\n"
                         "    subprocess.run([sys.executable, 'tests/forks.py'], check=True)\n",
        "test_spawns.py": ON_SRC + "import _posixsubprocess, multiprocessing, m\n"
                          "started = _posixsubprocess.fork_exec\n"
                          "def audited(args, programs, *rest):\n"
                          "    sys.audit('_posixsubprocess.fork_exec', programs, args, None)\n"
                          "    return started(args, programs, *rest)\n"
                          "_posixsubprocess.fork_exec = audited\ndef test_spawns():\n"
                          "    child = multiprocessing.get_context('spawn').Process(target=m.after)\n"
                          "    child.start()\n    child.join()\n    assert child.exitcode == 0\n",
        "forks.py": forks}, {"m.py": module})
    assert reused() == [True, True]
    for ran, held in (("return 3", [True, True]), ("return 2", [False, False]), ("return 1", [False, True])):
        (tmp_path / "src/m.py").write_text(module.replace(ran, "return 4"))
        assert reused() == held, ran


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


def test_a_file_whose_followed_child_opened_a_checkout_file_to_write_says_so(tmp_path):
    """A followed child, closed and counted, that opened a checkout file to read and write leaves its file no
    key, and its record says which file (review): the reason and the key read the same inputs."""
    followed = load("followed", "tools/armada")
    log = tmp_path / "lifetime.log"
    log.write_text("tests/a.py\tvisit\ntests/a.py\tstart:followed\ntests/a.py\ttests/a.py\n\tclosed\n")
    children = tmp_path / "lifetime.log.children"
    children.mkdir()
    (children / "1.log").write_text(
        "owner\ttests/a.py\nbegan\t0\nfile\tsrc/b.py\nfile\treadwrite:tests/data.bin\nended\t1\nclosed\t1\n")
    record = followed.recorded(log, {})["tests/a.py"]
    assert record["depends"] is None and record["why"] == ["opened tests/data.bin to write"]
    (children / "1.log").write_text("owner\ttests/a.py\nbegan\t0\nfile\tsrc/b.py\nended\t1\nclosed\t1\n")
    # Shared harness code a key mirrors is no input; the placement it lacks is, and a file's own run of any.
    harness = "tests/a.py\ttools/armada/session.py::cut\n\ttools/armada/session.py::cut\n\ttools/armada/"
    log.write_text(log.read_text().replace("\tclosed", harness + "session.py::placed\n\tclosed"))
    record = followed.recorded(log, {}, ("tools/armada/session.py::cut",))["tests/a.py"]
    assert record["depends"] == ["src/b.py", "tests/a.py", "tools/armada/session.py::cut",
                                 "tools/armada/session.py::placed"] and record["why"] is None


def test_each_start_of_a_followed_child_owes_a_record_of_its_own(tmp_path, monkeypatch):
    """A file keeps a key only where each start its children made has the log of its own child: the log of
    what a spawn runs beside its worker (the resource tracker) stands for no other start, one that ran with
    no recorder (`python -S`); and what a child logs up to its end is read, however late."""
    followed = load("followed", "tools/armada")
    log, children = tmp_path / "lifetime.log", tmp_path / "lifetime.log.children"
    children.mkdir()
    log.write_text(f"\t{followed.ROOT}7\ntests/a.py\tvisit\ntests/a.py\tstart:followed\n\tclosed\n")

    def child(pid: int, parent: int, *lines: str) -> None:
        (children / f"{pid}.log").write_text("".join(f"{line}\n" for line in (
            "owner\ttests/a.py", "began\t0", f"parent\t{parent}", *lines)))

    # A child that spawned a worker, beside its tracker, and ran another Python that logged nothing.
    child(20, 7, "start\tfollowed", "start\tfollowed", "closed\t1")
    child(21, 20, "file\tsrc/worker.py", "closed\t1")
    child(22, 20, "helper\t1", "closed\t1")
    record = followed.recorded(log, {})["tests/a.py"]
    assert record["depends"] is None and record["why"] == ["1 child logs for 2 starts of one process"]
    child(23, 20, "file\tsrc/other.py", "closed\t1")
    assert followed.recorded(log, {})["tests/a.py"]["depends"] == ["src/other.py", "src/worker.py"]
    # One still running keeps none; one that ends as it is asked after leaves all it logged by then.
    child(23, 20, "file\tsrc/other.py")
    monkeypatch.setattr(followed, "over", lambda pid: False)
    record = followed.recorded(log, {})["tests/a.py"]
    assert record["depends"] is None and record["why"] == ["1 of 4 children still running"]

    def ending(pid: int) -> bool:
        if pid == 23:
            with (children / "23.log").open("a") as late:
                late.write("file\tsrc/late.py\n")
        return True

    monkeypatch.setattr(followed, "over", ending)
    assert followed.recorded(log, {})["tests/a.py"]["depends"] == ["src/late.py", "src/other.py",
                                                                    "src/worker.py"]
    # uv's child is told by who launched uv: a child of what uv ran, itself with no recorder, is not it.
    shutil.rmtree(children)
    children.mkdir()
    log.write_text(log.read_text().replace("start:followed", "start:launched"))
    child(30, 29, "file\tsrc/deep.py", "closed\t1")
    record = followed.recorded(log, {})["tests/a.py"]
    assert record["depends"] is None and record["why"] == [
        "0 child logs for 1 launches of one process", "1 child logs for 0 starts of one process"]
    (children / "30.log").write_text((children / "30.log").read_text().replace("parent\t29", "launcher\t7"))
    assert followed.recorded(log, {})["tests/a.py"]["depends"] == ["src/deep.py"]


def test_read_only_mount_hardlink_ctime_bump_does_not_mark_fixture_written(tmp_path, monkeypatch):
    """Sibling hardlinks into a sealed, read-only fetched fixture projection advance st_ctime_ns via
    st_nlink without modifying the file; watched.changed ignores ctime-only shifts on verified
    immutable fixture payloads while catching same-size mtime-restored writes on writable files,
    non-fixture ST_RDONLY mounts, writable-mode fixture files, and fixture symlinks."""
    import os
    import time
    from types import SimpleNamespace

    watched = load("watched", "tools/armada")
    checkout = tmp_path / "checkout"
    fetched = checkout / "tests/fixtures/fetched"
    fetched.mkdir(parents=True)
    ro_other = checkout / "tests/ro_view"
    ro_other.mkdir(parents=True)
    payload = fetched / ("a" * 64 + ".npz")
    payload.write_bytes(b"sealed-fixture")
    payload.chmod(0o444)
    unsealed = fetched / ("b" * 64 + ".npz")
    unsealed.write_bytes(b"writable-mode!")
    symlink_target = tmp_path / "escaped.npz"
    symlink_target.write_bytes(b"symlink-escape")
    symlink_fixture = fetched / ("c" * 64 + ".npz")
    os.symlink(symlink_target, symlink_fixture)
    ro_alias = ro_other / "data.txt"
    ro_alias.write_bytes(b"before")
    writable_alias = tmp_path / "writable_alias.txt"
    os.link(ro_alias, writable_alias)
    unsealed_alias = tmp_path / "unsealed_alias.npz"
    os.link(unsealed, unsealed_alias)
    writable = checkout / "tests/data.txt"
    writable.write_bytes(b"before")
    ro_ids = {(each.stat().st_dev, each.stat().st_ino) for each in (fetched, ro_other)}
    real_fstatvfs = os.fstatvfs

    def marked_fstatvfs(fd: int):
        info = real_fstatvfs(fd)
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino) in ro_ids:
            return SimpleNamespace(f_flag=info.f_flag | os.ST_RDONLY)
        return info

    monkeypatch.setattr(os, "fstatvfs", marked_fstatvfs)
    before = watched.stamps(str(checkout), ())
    before_payload_ctime = payload.stat().st_ctime_ns
    targets = (writable, writable_alias, unsealed_alias, symlink_target)
    mtimes = {path: path.stat().st_mtime_ns for path in targets}
    time.sleep(0.02)
    os.link(payload, tmp_path / "sibling-hardlink.npz")
    if payload.stat().st_ctime_ns == before_payload_ctime:
        os.chmod(payload, payload.stat().st_mode)
    assert payload.stat().st_ctime_ns != before_payload_ctime
    # Same-size writes with mtime rolled back: every alias write must be detected via ctime.
    for path, content in ((writable, b"after!"), (writable_alias, b"after!"),
                          (unsealed_alias, b"WRITABLE-MODE!"), (symlink_target, b"SYMLINK-ESCAPE")):
        path.write_bytes(content)
        os.utime(path, ns=(mtimes[path], mtimes[path]))
    after = watched.stamps(str(checkout), ())
    assert watched.changed(before, after) == {"tests/data.txt", "tests/ro_view/data.txt",
                                              f"tests/fixtures/fetched/{'b' * 64}.npz",
                                              f"tests/fixtures/fetched/{'c' * 64}.npz"}
