"""Every row's shared key (tools/armada/ci.py's `shared`, a GPU lane's `lane_inputs`): what of the harness,
the environment's key files and the locks moves it, and what does not."""

import json

import pytest
from armada_support import loaded
from tool_support import git


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


@pytest.mark.parametrize("name", ["tools/armada/followed.py", "tools/armada/invocation.py",
                                  "tools/fetched_fixtures.py"])
def test_only_executable_changes_to_shared_python_inputs_rekey_every_row_and_plan_cold(ci, tmp_path, name):
    """Every row's shared key holds the harness's shared modules and the environment's by their code: an edit
    to a comment or a docstring reuses every row, as it changes no run (row 2730), and an edit to what one
    does re-keys them all and plans cold."""
    module = tmp_path / name
    source = '"""{}"""\n\n\ndef read(path):\n    """{}"""\n    return {}\n'
    module.parent.mkdir(parents=True)
    keyed = {"environment": {"key": ["tools/fetched_fixtures.py"]}}
    (tmp_path / ".armada.json").write_text(json.dumps(keyed))
    module.write_text(source.format("Read.", "The file.", "path"))
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "initial code")
    base, before = git(tmp_path, "rev-parse", "HEAD").strip(), ci.shared("3.12")
    module.write_text("# A comment.\n" + source.format("Read, as each run reads.", "The file, whole.",
                                                       "path"))
    git(tmp_path, "commit", "-qam", "explain the read")
    assert (ci.policy(base), ci.shared("3.12")) == ("on", before)
    module.write_text(source.format("Read.", "The file.", "[path]"))
    git(tmp_path, "commit", "-qam", "read a list")
    assert ci.policy(base) == "cold" and ci.shared("3.12") != before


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
