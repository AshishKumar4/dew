"""tools/duplicates.py, the duplicate-code gate: it refuses code written twice, read as text (pylint's
similarity) and as structure (a function, or six statements, equal once names are renamed in order of use
and constants read as their types), and passes the same files once the code has one owner its callers
share. Declarations alike (fields, imports, stubs, runs of one call with other data) are no copy. Held to
a base, it refuses only a copy the base did not have, wherever it is written, and holds one that moved."""

import os
import subprocess
import sys
from pathlib import Path

from tool_support import load

REPO = Path(__file__).resolve().parents[1]
# The gate runs as a module of the tools package (`python -m tools.duplicates`), from any directory.
RUN = [sys.executable, "-m", "tools.duplicates"]
ENVIRONMENT = {**os.environ, "PYTHONPATH": str(REPO)}
duplicates = load("duplicates")

BLOCK = """\
    total = 0
    for index, value in enumerate(values):
        if value > limit:
            total += value * index
        else:
            total -= value
    return total
"""
"""Seven lines of logic, one past the text reading's six."""

SPREAD = '''\
def spread(values, limit):
    """How far apart the values past a limit lie, over how many there are, and where their middle falls."""
    kept = [value for value in values if value > limit]
    if not kept:
        raise ValueError(f"no value past {limit}")
    low, high = min(kept), max(kept)
    middle = (low + high) / 2
    above = sum(1 for value in kept if value > middle)
    return {"spread": (high - low) / len(kept), "above": above / len(kept)}
'''

RANGE_OVER_COUNT = '''\
def range_over_count(items, floor):
    """The range of the items above a floor, per item, and the share above the range's midpoint."""
    chosen = [item for item in items if item > floor]
    if not chosen:
        raise ValueError(f"nothing above {floor}")
    lo, hi = min(chosen), max(chosen)
    centre = (lo + hi) / 2
    over = sum(1 for item in chosen if item > centre)
    return {"range": (hi - lo) / len(chosen), "over": over / len(chosen)}
'''
"""`SPREAD` renamed, its message, keys and docstring reworded: no line is SPREAD's; it is the same logic."""


def gate(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([*RUN, *arguments, "."], cwd=root, env=ENVIRONMENT, capture_output=True, text=True,
                          timeout=300)


def sources(root: Path) -> dict[str, str]:
    """`root`'s files as the gate reads them, named from `root`."""
    return {str(path.relative_to(root)): path.read_text() for path in sorted(root.rglob("*.py"))}


def added(root: Path, base: str = "main") -> list:
    """The copies `root`'s checkout adds to `base`'s, which the gate held to it refuses."""
    merged = duplicates.merge_base(root, base)
    return duplicates.named(duplicates.judged(duplicates.found(sources(root)), merged, root)[0])


def owners(hits: list) -> list[tuple[str, list[str]]]:
    return [(hit.kind, [f"{place.file} {place.owner}" for place in hit.places]) for hit in hits]


def tree(tmp_path: Path, name: str, files: dict[str, str]) -> Path:
    # duplicates_*: CI puts tools/armada on its children's PYTHONPATH, where a plain name can be a module.
    root = tmp_path / f"duplicates_{name}"
    root.mkdir()
    for name, text in files.items():
        (root / name).write_text(text)
    return root


def test_seven_lines_two_files_copy_fail_the_gate_and_six_or_one_owner_pass_it(tmp_path):
    copied = tree(tmp_path, "copied", {f"{name}.py": f"def {name}(values, limit):\n{BLOCK}"
                                       for name in ("first", "second")})
    assert gate(copied).returncode == 1
    owned = tree(tmp_path, "owned", {"first.py": f"def first(values, limit):\n{BLOCK}",
                                     "second.py": "from first import first\n\n\ndef second(values, limit):\n"
                                                  "    return first(values, limit)\n"})
    assert gate(owned).returncode == 0
    # The last line differs, so the two share six lines, not past the bar, and differ in what they do.
    differing = BLOCK.replace("return total", "return -total")
    sharing_six = tree(tmp_path, "sharing_six", {"first.py": f"def first(values, limit):\n{BLOCK}",
                                                 "second.py": f"def second(values, limit):\n{differing}"})
    assert gate(sharing_six).returncode == 0


def test_each_reading_alone_fails_its_own_copies_and_passes_the_others(tmp_path):
    """One reading alone (tools/check_gates' two gates; check.sh --changed runs the structure): seven
    settings two files write alike, a copy only the text reading sees, fail the text and pass the structure;
    a function two files write under other names, a copy only the structure sees, fails the structure and
    passes the text."""
    settings = "".join(f"{name} = {value}\n" for value, name in enumerate(
        ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")))
    texts = tree(tmp_path, "texts", {"first.py": settings, "second.py": settings})
    assert gate(texts).returncode == 1
    assert gate(texts, "--reading=text").returncode == 1
    assert gate(texts, "--reading=structure").returncode == 0
    functions = tree(tmp_path, "functions", {"spread.py": SPREAD, "ranges.py": RANGE_OVER_COUNT})
    assert gate(functions).returncode == 1
    assert gate(functions, "--reading=structure").returncode == 1
    assert gate(functions, "--reading=text").returncode == 0


def commit(root: Path, message: str) -> None:
    for command in (["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message]):
        subprocess.run(["git", *command], cwd=root, check=True)


def repository(tmp_path: Path, files: dict[str, str]) -> Path:
    """A repository whose main holds `files`, checked out on a head branch."""
    root = tree(tmp_path, "repository", files)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=root, check=True)
    commit(root, "main")
    subprocess.run(["git", "checkout", "-q", "-b", "head"], cwd=root, check=True)
    return root


def test_held_to_a_base_only_a_copy_the_base_lacked_fails(tmp_path):
    """Main holds a copy (spread.py, ranges.py): a head that leaves it passes with the base and fails
    without; a head that writes the function a third time fails with the base too, naming the new copy,
    however the gate is given the files."""
    root = repository(tmp_path,
                      {"spread.py": SPREAD, "ranges.py": RANGE_OVER_COUNT, "other.py": "VALUE = 1\n"})
    (root / "other.py").write_text("VALUE = 2\n")
    commit(root, "a head that leaves the copy")
    assert gate(root, "--base=main").returncode == 0 and added(root) == []
    assert gate(root).returncode == 1
    third = RANGE_OVER_COUNT.replace("range_over_count", "third").replace("chosen", "picked")
    (root / "third.py").write_text(third)
    commit(root, "a head that copies it again")
    assert gate(root, "--base=main").returncode == 1
    assert owners(added(root)) == [
        ("function", ["ranges.py range_over_count", "spread.py spread", "third.py third"])]
    absolute = subprocess.run([*RUN, "--base=main", str(root)], cwd=root, env=ENVIRONMENT, timeout=300,
                              capture_output=True)
    assert absolute.returncode == 1
