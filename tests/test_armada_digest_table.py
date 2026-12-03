"""A commit's table of module units (tools/armada/run_keys.py `digest_table`): its tasks' row keys digest the
same modules, so the first keeps the table under the commit and the digest code's version, and the next reads
it instead of digesting again; a table is read only for the very text each entry was made of, and a change
of the digest code reads none made before."""

import json
import shutil
from pathlib import Path

from armada_support import cached
from tool_support import load

SOURCE = "def f():\n    return 1\n\n\nclass C:\n    def g(self):\n        return 2\n"


def test_a_commits_second_task_reads_its_units_from_the_first_tasks_table(tmp_path, monkeypatch,
                                                                         cache_worker):
    url, stored, _ = cache_worker
    cached(monkeypatch, url)
    run_keys = load("run_keys", "tools/armada")
    digests = run_keys.digests
    module = tmp_path / "m.py"
    module.write_text(SOURCE)
    monkeypatch.setattr(run_keys, "head_commit", lambda: "c" * 40)
    monkeypatch.setattr(digests, "UNITS", {})

    keep = run_keys.digest_table("token")
    first = digests.units(str(module))
    keep()
    key = run_keys.digest_key("c" * 40)
    assert digests.VERSION in key and "/" + key in stored
    assert json.loads(stored["/" + key]) == digests.table()

    # The commit's next task, in a process of its own: it reads the table and digests nothing.
    monkeypatch.setattr(digests, "UNITS", {})
    def refused(source, path):
        raise AssertionError(f"{path} digested again")

    monkeypatch.setattr(digests, "digested", refused)
    stored_before = dict(stored)
    keep = run_keys.digest_table("token")
    assert digests.units(str(module)) == first
    keep()
    assert stored == stored_before, "nothing new: the table is not kept again"


def test_an_entry_is_read_only_for_its_own_text_and_another_digest_code_reads_no_table(tmp_path, monkeypatch):
    digests = load("digests", "tools/armada")
    monkeypatch.setattr(digests, "UNITS", {})
    module = tmp_path / "m.py"
    module.write_text(SOURCE)
    made = digests.units(str(module))
    table = digests.table()
    monkeypatch.setattr(digests, "UNITS", {})
    # A table whose entry was made for another text: this text's units are digested, not read.
    (text,) = table
    forged = {("0" * 64): table[text]}
    assert digests.seeded(forged) == 1
    assert digests.units(str(module)) == made and bytes.fromhex(text) in digests.UNITS
    assert digests.seeded(["not", "a", "table"]) == 0
    # The version is the digest code's own: the same tools with other digest code are another version.
    tools = tmp_path / "copy" / "tools"
    shutil.copytree(Path(digests.__file__).parents[1], tools, ignore=shutil.ignore_patterns("__pycache__"))
    assert load("digests", str(tools / "armada")).VERSION == digests.VERSION
    with open(tools / "armada" / "digests.py", "a") as other:
        other.write("\n# other digest code\n")
    assert load("digests", str(tools / "armada")).VERSION != digests.VERSION
