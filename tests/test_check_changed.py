"""tools/check.sh on a scratch checkout of the gate's own tools: its gates are tools/check_gates' lines, run
all side by side, one (`--gate`) or listed (`--list`); and --changed, the gates a head's own files decide,
where a head that touches SLOP020's inventory, or deletes a file it names, fails as the full run fails it."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tool_support import git

TOOLS = Path(__file__).resolve().parents[1] / "tools"
GATE = ("check.sh", "check_gates", "lint_inputs.sh", "base_history.sh", "lint_slop.py", "lint_scopes.py",
        "lint_assertions.py", "lint_texts.py", "lint_tolerances.py", "lint_promotions.py",
        "lint_derivatives.py", "lint_logged.py", "lint_precisions.py", "lint_owned.py", "duplicates.py",
        "forked.py", "test_types.py", "check_tool_types.py", "armada/session.py", "armada/invocation.py")
# Twenty lines beside the comparison, so a copy with its comparison gone is still the same file to Git.
CLOSE = ("import numpy as np\n\n" + "".join(f"WIDTH_{index} = {index}\n" for index in range(20))
         + "\n\ndef test_close():\n    np.testing.assert_allclose(np.ones(2), np.ones(2), rtol=1e-6)\n")
HELD = {"tests/test_close.py": {"comparisons": 1, "lane": "Data", "by": "2099-01-01"}}


def inventory(files: dict) -> str:
    return json.dumps({"about": "SLOP020's held comparisons", "empty_by": "2099-01-01", "files": files})


def checkout(tmp_path: Path) -> Path:
    """A checkout whose main holds one test comparing floats within a tolerance, held by the inventory, with
    main as origin/main, so tools/base_history.sh fetches nothing, and a head branch checked out."""
    root = tmp_path / "checkout"
    for name in ("src/dew", "src/_dew_torch", "tools/armada", "tests", "examples", "site"):
        (root / name).mkdir(parents=True)
    for name in GATE:
        shutil.copy(TOOLS / name, root / "tools" / name)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    (root / ".python-version").write_text(version + "\n")
    (root / f".venv-{version}").symlink_to(sys.prefix, target_is_directory=True)
    # The scratch checkout exercises these gates independently; its ruff settings are intentionally default.
    pyright = '[tool.pyright]\nstubPath="stubs"\nextraPaths=["src", "tests", "tools"]\n'
    (root / "pyproject.toml").write_text(pyright)
    (root / "tests/test_close.py").write_text(CLOSE)
    (root / "tools/tolerance_inventory.json").write_text(inventory(HELD))
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "main")
    git(root, "update-ref", "refs/remotes/origin/main", "HEAD")
    git(root, "checkout", "-q", "-b", "head")
    return root


def typed_roots(root: Path) -> list[str]:
    """The roots the type gate reads, as the checkout's tools/lint_inputs.sh declares them
    (`pyright_inputs`)."""
    return subprocess.run(["sh", "-c", '. tools/lint_inputs.sh; printf %s "$pyright_inputs"'], cwd=root,
                          capture_output=True, text=True, check=True).stdout.split()


def check(root: Path, *arguments: str, **environ: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", "tools/check.sh", *arguments], cwd=root, capture_output=True, text=True,
                          timeout=600, env={**os.environ, "PYTHON": sys.executable, **environ})


def changed(root: Path) -> subprocess.CompletedProcess:
    return check(root, "--changed")


COPIED = ("def {name}(values, limit):\n    total = 0\n    for index, value in enumerate(values):\n"
          "        if value > limit:\n            total += value * index\n        else:\n"
          "            total -= value\n    return total\n")


def test_the_registrys_gates_run_together_or_one_at_a_time(tmp_path):
    """check.sh runs tools/check_gates' gates: all of them together, its verdict any one's failure, or one by
    name (the lanes' lint gate runs each on a container of its own). Here the registry holds the real gates
    a scratch checkout has the tools for."""
    root = checkout(tmp_path)
    lines = (TOOLS / "check_gates").read_text().splitlines()
    (root / "tools/check_gates").write_text(
        "".join(f"{line}\n" for line in lines if line.split("\t")[0] in ("ratchet", "duplicate-structure")))
    git(root, "commit", "-qam", "the gates this checkout has the tools for")
    assert sorted(check(root, "--list").stdout.split()) == ["duplicate-structure", "ratchet"]
    assert check(root).returncode == 0
    assert check(root, "--gate", "duplicate-structure").returncode == 0
    # One function written in two files: the structure gate fails, alone and in the whole run.
    for name in ("first", "second"):
        (root / "src/dew" / f"{name}.py").write_text(COPIED.format(name=name))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "a head that writes one function twice")
    assert check(root, "--gate", "duplicate-structure").returncode == 1
    assert check(root, "--gate", "ratchet").returncode == 0
    assert check(root).returncode == 1
    assert check(root, "--gate", "a-gate-no-line-names").returncode != 0


def test_the_ratchet_gate_alone_holds_the_inventory_to_the_base_its_checkout_carries(tmp_path):
    """A gate run on its own container (the lanes' lint gate on armada) has a checkout that carries its
    commit's history and is given BASE, its merge-base with main, with no origin/main and no reachable
    origin: the ratchet holds the inventory to BASE, fetching nothing (the gates'
    fetches of main over HTTPS failed lanes' lint)."""
    root = checkout(tmp_path)
    git(root, "checkout", "-q", "main")
    carried = tmp_path / "carried"
    git(tmp_path, "clone", "-q", root.as_uri(), str(carried))
    git(carried, "remote", "set-url", "origin", str(tmp_path / "unreachable"))
    git(carried, "update-ref", "-d", "refs/remotes/origin/main")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=carried, capture_output=True, text=True,
                          check=True).stdout.strip()
    ratchet = check(carried, "--gate", "ratchet", BASE=head)
    assert ratchet.returncode == 0, ratchet.stdout + ratchet.stderr
    # Dropping the held comparison's entry loosens nothing; adding a held file the base lacks does.
    (carried / "tools/tolerance_inventory.json").write_text(
        inventory({**HELD, "tests/test_other.py": {"comparisons": 1, "lane": "Data", "by": "2099-01-01"}}))
    git(carried, "commit", "-qam", "a head that holds one more comparison")
    assert check(carried, "--gate", "ratchet", BASE=head).returncode == 1


def test_a_head_touching_the_inventory_or_deleting_a_file_it_names_fails_its_changed_check(tmp_path):
    root = checkout(tmp_path)
    assert changed(root).returncode == 0
    # Uncommitted: the inventory no longer holds the comparison.
    (root / "tools/tolerance_inventory.json").write_text(inventory({}))
    assert changed(root).returncode == 1
    # Committed: the same.
    git(root, "commit", "-qam", "a head that drops the entry")
    assert changed(root).returncode == 1
    # A deleted file whose entry stays.
    git(root, "checkout", "-q", "-b", "deleting", "origin/main")
    (root / "tests/test_close.py").unlink()
    git(root, "commit", "-qam", "a head that deletes the held file")
    assert changed(root).returncode == 1
    # A file renamed with its comparisons gone, its old name's entry left: Git reads it as a rename.
    git(root, "checkout", "-q", "-b", "renaming", "origin/main")
    git(root, "mv", "tests/test_close.py", "tests/test_near.py")
    exact = "assert (np.ones(2) == np.ones(2)).all()"
    (root / "tests/test_near.py").write_text(
        CLOSE.replace("np.testing.assert_allclose(np.ones(2), np.ones(2), rtol=1e-6)", exact))
    git(root, "commit", "-qam", "a head that renames the held file and drops its comparison")
    renamed = subprocess.run(["git", "diff", "--name-status", "origin/main"], cwd=root, capture_output=True,
                             text=True, check=True).stdout
    assert renamed.startswith("R")
    assert changed(root).returncode == 1


def test_a_changed_check_held_to_a_base_its_checkout_lacks_fails_and_one_gate_runs_alone(tmp_path):
    """--changed holds a head to BASE (a base head's precheck gives it base's tip) and GATE runs that one
    gate alone: the slop lint fails on the head's own function annotated Any where ruff, run alone, passes
    it; a BASE its checkout holds no history of fails apart (2), never reading as nothing changed
    (2026-11-09: a base head's touched lint was green over a SLOP009 its CI then found)."""
    root = checkout(tmp_path)
    base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                          check=True).stdout.strip()
    for name in ("wide",):
        (root / "src/dew" / f"{name}.py").write_text(
            "from typing import Any\n\n\ndef wide() -> Any:\n    return 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "a head whose function is annotated Any")
    assert check(root, "--changed", "slop", BASE=base).returncode == 1
    assert check(root, "--changed", "ruff", BASE=base).returncode == 0
    assert check(root, "--changed", "slop", BASE="1" * 40).returncode == 2


def test_a_changed_type_check_reads_the_heads_files_under_every_root_its_gate_reads(tmp_path):
    """--changed runs the type gate's own command over the head's Python files under its inputs (src/dew
    and src/_dew_torch, `pyright_inputs`), where the full run reads the inputs whole: a type error in a
    changed src/dew file fails it, as the full run fails it (2026-11-10: the gate took its command's last
    word for its only root, so a head whose every FitSearch(...) call was a type error read "pyright ok")."""
    root = checkout(tmp_path)
    # The type checker stood in for: it fails on a file given it holding a type error, listing what it read.
    (root / "tools/typecheck.sh").write_text(
        'for path in "$@"; do echo "$path" >> typecheck.log; '
        '! grep -rq TYPE_ERROR "$path" 2>/dev/null || exit 1; done\n')
    lines = (root / "tools/check_gates").read_text().splitlines()
    command = next(line.split("\t")[1] for line in lines if line.split("\t")[0] == "pyright")
    (root / "tools/check_gates").write_text("".join(
        f"pyright\tsh tools/typecheck.sh {command.split()[-1]}\n" if line.split("\t")[0] == "pyright"
        else f"{line}\n" for line in lines))
    git(root, "commit", "-qam", "the type gate stood in for, its inputs as the real gate's")
    # A file under each root the gate reads, as its inputs declare them.
    library, twin = typed_roots(root)
    (root / library / "fit.py").write_text("search: int = 'TYPE_ERROR'\n")
    # A name holding a space, as git names it, is one file to the checker.
    (root / twin / "fit search.py").write_text("search: int = 1\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "a head whose library file is a type error")
    assert check(root, "--changed", "pyright").returncode == 1
    (root / library / "fit.py").write_text("search: int = 1\n")
    git(root, "commit", "-qam", "the type error fixed")
    (root / "typecheck.log").unlink()
    assert check(root, "--changed", "pyright").returncode == 0
    # It read the head's files under both inputs, never an input whole in their place.
    assert sorted((root / "typecheck.log").read_text().splitlines()) == sorted(
        [f"{twin}/fit search.py", f"{library}/fit.py"])
    (root / "typecheck.log").unlink()
    assert check(root, "--gate", "pyright").returncode == 0
    assert sorted((root / "typecheck.log").read_text().splitlines()) == sorted([library, twin])
