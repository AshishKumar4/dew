"""Every row's shared key (tools/armada/ci.py's `shared`, a GPU lane's `lane_inputs`): what of the harness,
the environment's key files and the locks moves it, and what does not."""

import json

import pytest
from armada_support import loaded
from tool_support import git


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_shared_modules_comments_and_docstrings_rekey_no_row_and_its_code_does(ci, tmp_path):
    """Every row's shared key holds the SHARED harness modules by their code (`code_of`): an edit to what one
    says of itself, a comment or a docstring, reuses every row, as it changes no run (row 2730: a docstring
    edit to followed.py ran a train's suite cold); an edit to what it does re-keys them all."""
    module = tmp_path / "tools/armada/followed.py"
    module.parent.mkdir(parents=True)
    module.write_text('"""Followed."""\n\n\ndef read(path):\n    """The file."""\n    return path\n')
    before = ci.shared("3.12")
    module.write_text('"""Followed, as each run reads."""\n\n\n# A comment.\ndef read(path):\n'
                      '    """The file, whole."""\n    return path\n')
    assert ci.shared("3.12") == before
    module.write_text('"""Followed."""\n\n\ndef read(path):\n    """The file."""\n    return [path]\n')
    assert ci.shared("3.12") != before


@pytest.mark.parametrize("name", ["tools/armada/invocation.py", "tools/fetched_fixtures.py"])
def test_only_executable_changes_to_shared_python_inputs_force_a_cold_plan(ci, tmp_path, name):
    module = tmp_path / name
    module.parent.mkdir(parents=True)
    config = {"environment": {"key": ["tools/fetched_fixtures.py"]}}
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    module.write_text('LIMIT = 1\n"Old description."\n')
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "initial code")
    base = git(tmp_path, "rev-parse", "HEAD").strip()
    before = ci.shared("3.12")
    module.write_text('LIMIT = 1\n"New description."\n# A comment.\n')
    git(tmp_path, "commit", "-qam", "explain the limit")
    assert (ci.policy(base), ci.shared("3.12")) == ("on", before)
    module.write_text('LIMIT = 2\n"New description."\n')
    git(tmp_path, "commit", "-qam", "raise the limit")
    assert ci.policy(base) == "cold" and ci.shared("3.12") != before


def test_a_plan_change_rekeys_no_row_and_a_test_moved_between_groups_rekeys_those_two(ci, tmp_path):
    """Every row's shared key holds what a test process is started with and runs under (invocation.py), not
    the plan's own code (session.py's weights and cuts, split.py's selection): an edit to session.py's code
    reuses every row, an edit to invocation.py's re-keys them all (878884d7634, a planner change, ran main's
    next suite cold). A split file's group holds the tests its cut puts in it in its own key (`members`), in
    their order, so a change that moves one test from one group to the next re-keys those two and no other."""
    harness = tmp_path / "tools/armada"
    harness.mkdir(parents=True)
    for name in ("session.py", "invocation.py"):
        (harness / name).write_text("def held(seconds):\n    return seconds\n")
    before = ci.shared("3.12")
    (harness / "session.py").write_text("def held(seconds):\n    return 2 * seconds\n")
    assert ci.shared("3.12") == before
    (harness / "invocation.py").write_text("def held(seconds):\n    return 2 * seconds\n")
    assert ci.shared("3.12") != before
    name = "tests/test_split_x.py"
    (tmp_path / name).write_text("".join(f"def test_{letter}():\n    pass\n\n\n" for letter in "abcdef"))
    nodes = [f"{name}::test_{letter}" for letter in "abcdef"]
    common = ci.shared("3.12")

    def keys(seconds: list[float]) -> list[str]:
        record = dict(zip(nodes, seconds, strict=True))
        (tmp_path / "tests/test_durations.json").write_text(json.dumps(record))
        reading = ci.run_keys.Reading()
        return [ci.run_keys.cache_key(common, name, f"{index}/3", [name], reading) for index in (1, 2, 3)]

    alike = keys([10.0] * 6)
    # test_a four times as heavy: test_b moves from the first group to the second, the third's tests stand.
    moved = keys([25.0, *[10.0] * 5])
    assert [left != right for left, right in zip(alike, moved, strict=True)] == [True, True, False]


def test_a_new_fixture_epoch_rebuilds_the_image_and_rekeys_no_row_where_another_key_file_does(ci, tmp_path):
    """tools/armada/fixtures.epoch is one of the image's key files (.armada.json) and of no row's key
    (`UNKEYED_ENVIRONMENT`): written anew between trains it fills the image's store with every pin and reruns
    no row, as a pin's file is the input of the runs that open it; the fixture tool itself, a key file too,
    re-keys every row as before."""
    config = {"environment": {"setup": "tools/armada/setup.sh", "install": "tools/armada/install.sh",
                              "key": ["tools/fetched_fixtures.py", "tools/armada/fixtures.epoch"]}}
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    for name, text in (("tools/armada/setup.sh", "true\n"), ("tools/armada/install.sh", "true\n"),
                       ("tools/fetched_fixtures.py", "PINS = 1\n"), ("tools/armada/fixtures.epoch", "a\n")):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    before = ci.shared("3.12")
    (tmp_path / "tools/armada/fixtures.epoch").write_text("b\n")
    assert ci.shared("3.12") == before
    (tmp_path / "tools/fetched_fixtures.py").write_text("PINS = 2\n")
    assert ci.shared("3.12") != before


def test_a_cuda_lock_rekeys_a_gpu_lanes_files_and_no_cpu_tasks(ci, tmp_path):
    """A CPU task's shared key holds the lock its environment is built from (.armada.json's key) and no other,
    so a CUDA or site lock's change reuses every CPU row; a GPU lane's (`lane_inputs`) holds every lock, so
    the same change reruns its files on the new wheels (2026-11-20: a CUDA wheel bump ran a train's CPU suite
    cold). The modules that set a GPU lane's environment and run it are its key's too (`GPU_LANE`): an edit to
    lanes.py's environment reruns its files and no CPU task's (row 15331: its key read ci.py alone, from which
    the environment had moved). A CPU row that imported numpy keeps its key through the CUDA lock's numpy
    bump: its distributions' pins are the environment's locks' alone (digests.py's `distribution`)."""
    for name, text in {".armada.json": '{"environment": {"base": "debian", "key": ["locks/cpu.txt"]}}\n',
                       "locks/cpu.txt": "jax==1\nnumpy==1\n",
                       "locks/cuda12.txt": "jax-cuda12-plugin==1\nnumpy==1\n"}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    def numpy_row() -> str:
        return ci.run_keys.cache_key(ci.shared("3.12"), "tests/test_numpy.py", "", ["dist:numpy"],
                                     ci.run_keys.Reading())

    cpu, gpu, row = ci.shared("3.12"), ci.lane_inputs("3.12"), numpy_row()
    (tmp_path / "locks/cuda12.txt").write_text("jax-cuda12-plugin==2\nnumpy==2\n")
    assert ci.shared("3.12") == cpu and ci.lane_inputs("3.12") != gpu and numpy_row() == row
    (tmp_path / "locks/cpu.txt").write_text("jax==1\nnumpy==2\n")
    assert numpy_row() != row
    (tmp_path / "locks/cpu.txt").write_text("jax==1\nnumpy==1\n")
    gpu = ci.lane_inputs("3.12")
    (tmp_path / "locks/cpu.txt").write_text("jax==2\n")
    assert ci.shared("3.12") != cpu and ci.lane_inputs("3.12") != gpu
    lanes = tmp_path / "tools/armada/lanes.py"
    lanes.parent.mkdir(parents=True, exist_ok=True)
    environ = ('def environ(share):\n'
               '    return {{"OMP_NUM_THREADS": "{}", "XLA_PYTHON_CLIENT_PREALLOCATE": share}}\n')
    lanes.write_text(environ.format(4))
    cpu, gpu = ci.shared("3.12"), ci.lane_inputs("3.12")
    lanes.write_text(environ.format(8))
    assert ci.shared("3.12") == cpu and ci.lane_inputs("3.12") != gpu


def test_a_pin_rekeys_the_rows_that_imported_its_distribution_and_a_shared_pin_runs_cold(ci, tmp_path):
    """Every row's shared key holds a lock's indexes, the pins every test process runs under (digests.py's
    `SHARED_DISTRIBUTIONS`: pytest, jax) and the names and markers of all it installs; any other pin is the
    input of the rows whose run imported its distribution (followed.py's `DIST`) alone. A bump of flax's
    first pin of two (one a Python each) re-keys the row that imported flax and no other, and the plan stays
    on, as it does beside a constraints.txt edit, or for that edit alone; a `# via` comment moves no key; a
    bump of jax, or a package arriving, which an optional import that failed may now find, re-keys every row
    and runs cold (2026-12-13: every lock or constraints change ran the whole suite cold)."""
    pinned = ("--index-url https://pypi.org/simple\n\n"
              "flax=={} ; python_version < '3.13' \\\n    --hash=sha256:{}\n    # via\n    #   {}\n"
              "flax==9 ; python_version >= '3.13' \\\n    --hash=sha256:99\n"
              "jax=={} \\\n    --hash=sha256:00\n{}")
    lock = tmp_path / "locks/cpu.txt"
    for name, text in {".armada.json": '{"environment": {"key": ["locks/cpu.txt"]}}\n',
                       "locks/cpu.txt": pinned.format(1, "aa", "dew", 1, ""), "constraints.txt": "flax>=1\n",
                       "tests/test_flax.py": "def test_a():\n    pass\n",
                       "tests/test_plain.py": "def test_b():\n    pass\n"}.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "locked")
    base = git(tmp_path, "rev-parse", "HEAD").strip()

    def keys() -> list[str]:
        common, reading = ci.shared("3.12"), ci.run_keys.Reading()
        return [ci.run_keys.cache_key(common, name, "", depends, reading)
                for name, depends in (("tests/test_flax.py", ["dist:flax"]), ("tests/test_plain.py", []))]

    def locked(*pins: object) -> None:
        lock.write_text(pinned.format(*pins))
        git(tmp_path, "commit", "-qam", "relocked")

    before = keys()
    (tmp_path / "constraints.txt").write_text("flax>=2\n")
    git(tmp_path, "commit", "-qam", "constrained")
    assert keys() == before and ci.policy(base) == "on"
    locked(1, "aa", "optax", 1, "")
    assert keys() == before and ci.policy(base) == "on"
    locked(2, "bb", "optax", 1, "")
    flax = keys()
    assert [left != right for left, right in zip(before, flax, strict=True)] == [True, False]
    assert ci.policy(base) == "on"
    locked(2, "bb", "optax", 1, "tensorflow==2 \\\n    --hash=sha256:22\n")
    assert ci.policy(base) == "cold" and all(left != right for left, right in zip(flax, keys(), strict=True))
    locked(2, "bb", "optax", 2, "")
    assert ci.policy(base) == "cold"
    assert all(left != right for left, right in zip(flax, keys(), strict=True))


def test_pyproject_rekeys_every_row_by_what_a_test_process_runs_under_alone(ci, tmp_path):
    """Every row's shared key holds pyproject.toml's pytest options, the project's run fields (name, Python
    bound, entry points) and its build system (digests.py's `shared_part`): a lint table's edit reuses every
    row and the plan stays on; an edit to pytest's options, under its ini table or its native one (pytest 9's
    `[tool.pytest]`), re-keys them all and runs cold."""
    project = tmp_path / "pyproject.toml"
    text = ('[project]\nname = "dew"\n\n[tool.pytest]\naddopts = ["-q"]\n\n'
            '[tool.pytest.ini_options]\nmarkers = ["a"]\n\n'
            '[tool.ruff]\nline-length = 110\n')
    project.write_text(text)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "configured")
    base = git(tmp_path, "rev-parse", "HEAD").strip()
    before = ci.shared("3.12")
    project.write_text(text.replace("110", "100"))
    git(tmp_path, "commit", "-qam", "lint")
    assert (ci.shared("3.12"), ci.policy(base)) == (before, "on")
    project.write_text(text.replace('["a"]', '["a", "b"]'))
    git(tmp_path, "commit", "-qam", "markers")
    assert ci.shared("3.12") != before and ci.policy(base) == "cold"
    marked = ci.shared("3.12")
    project.write_text(text.replace('["a"]', '["a", "b"]').replace('["-q"]', '["-q", "-x"]'))
    assert ci.shared("3.12") not in (before, marked)


def test_a_record_names_the_distributions_owning_each_module_its_run_imported(ci):
    """A run's record names each installed distribution that owns a top-level module it imported, as the
    tests' environment's metadata maps them (a namespace package to each of its distributions), by its
    normalized name; the standard library's and the checkout's modules none."""
    owners = {"flax": ["flax"], "google": ["protobuf", "googleapis_common_protos"], "yaml": ["PyYAML"]}
    followed = ci.digests.followed
    names = ("flax.linen", "google.protobuf", "yaml", "os", "dew.nn")
    imported = {followed.shadowing(name) for name in names}
    assert followed.distributions(imported | {"src/dew/nn.py::<module>"}, owners) == {
        "dist:flax", "dist:protobuf", "dist:googleapis-common-protos", "dist:pyyaml"}


def test_a_reading_reads_each_input_once_and_a_slow_read_holds_up_no_other_input(ci, monkeypatch):
    """The threads sharing a reading (`Reading.part`) read each input once, whichever asks first, and an
    input slow to read holds up no thread asking for another (a plan's lookup threads once waited on one
    lock while each input was read in turn under it)."""
    import threading

    reading, started, slow, reads, found = ci.run_keys.Reading(), threading.Event(), threading.Event(), [], []

    def read(path: str) -> bytes:
        reads.append(path)
        if path == "slow":
            started.set()
            assert slow.wait(10)
        return path.encode()

    monkeypatch.setattr(reading, "read", read)
    asking = [threading.Thread(target=reading.part, args=("slow",)) for _ in range(2)]
    for thread in asking:
        thread.start()
    assert started.wait(10)
    fast = threading.Thread(target=lambda: found.append(reading.part("fast")))
    fast.start()
    fast.join(5)
    assert found == [b"fast"]
    slow.set()
    for thread in asking:
        thread.join(10)
    assert sorted(reads) == ["fast", "slow"] and reading.part("slow") == b"slow"
