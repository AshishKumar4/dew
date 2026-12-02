"""CI's recorder records a probed checkout path once a record (tools/armada/followed.py `probed`): a probe of
a path already recorded for the current owner records nothing more, and another owner's first probe of it
records it in that owner's record, as where files share a process each file's record holds what it probed."""

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def followed():
    spec = importlib.util.spec_from_file_location("followed_under_test", ROOT / "tools/armada/followed.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_probed_path_is_recorded_once_for_each_owner(tmp_path):
    module = followed()
    root = str(tmp_path) + os.sep
    (tmp_path / "data.txt").write_text("")
    records: list[tuple[str, str]] = []
    owners = ["tests/test_a.py"]
    exists = module.probed(os.path.exists, lambda name: records.append((owners[-1], name)), root,
                           lambda: owners[-1])
    for _ in range(3):
        assert exists(str(tmp_path / "data.txt"))
    assert not exists(str(tmp_path / "absent.txt"))
    owners.append("tests/test_b.py")
    assert exists(str(tmp_path / "data.txt"))
    assert records == [("tests/test_a.py", "probe:data.txt"), ("tests/test_a.py", "probe:absent.txt"),
                       ("tests/test_b.py", "probe:data.txt")]
