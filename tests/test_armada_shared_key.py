"""Every row's shared key (tools/armada/ci.py's `shared`, a GPU lane's `lane_inputs`): what of the harness,
the environment's key files and the locks moves it, and what does not."""

import json

import pytest
from armada_support import loaded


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
    the environment had moved)."""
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
    lanes = tmp_path / "tools/armada/lanes.py"
    lanes.parent.mkdir(parents=True, exist_ok=True)
    environ = ('def environ(share):\n'
               '    return {{"OMP_NUM_THREADS": "{}", "XLA_PYTHON_CLIENT_PREALLOCATE": share}}\n')
    lanes.write_text(environ.format(4))
    cpu, gpu = ci.shared("3.12"), ci.lane_inputs("3.12")
    lanes.write_text(environ.format(8))
    assert ci.shared("3.12") == cpu and ci.lane_inputs("3.12") != gpu
