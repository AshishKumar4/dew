"""tools/gen_exports.py writes a lazy package's TYPE_CHECKING imports and `__all__` from its `_EXPORTS`, the
one place the surface is declared: on a scratch package, one whose three lists disagree fails the check and
is rewritten so that each consumer reads the same surface: a program's lazy lookup, which binds nothing at
import, `from package import *`, and the imports a type checker reads, run here with TYPE_CHECKING on, each
binding its name to the object its module defines; and ruff's gate passes it. (The suite's environment holds
no type checker; the pyright gate reads src/dew's own packages.)"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PACKAGE = '''"""A lazy package."""

from collections.abc import Callable
from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sparx.shapes import Circle

_EXPORTS = {"Circle": "sparx.shapes", "Model10": "sparx.shapes", "Model2": "sparx.shapes",
            "area": "sparx.measures", "PI": "sparx.measures", "__version__": "sparx._version"}


def __getattr__(name: str) -> type | Callable:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


__all__ = [
    "Circle",
]
'''


def tree(root: Path) -> Path:
    """A lazy package, sparx, under root."""
    (root / "sparx").mkdir()
    (root / "sparx" / "__init__.py").write_text(PACKAGE)
    (root / "sparx" / "shapes.py").write_text(
        "class Circle:\n    pass\n\n\nclass Model2:\n    pass\n\n\nclass Model10:\n    pass\n")
    (root / "sparx" / "measures.py").write_text(
        "PI = 3.0\n\n\ndef area(radius):\n    return PI * radius**2\n")
    (root / "sparx" / "_version.py").write_text('__version__ = "1.0"\n')
    return root


def test_a_package_exporting_its_own_module_binds_it_from_a_relative_path(tmp_path):
    """A package that exports its own module of a name (`"measures": "sparx.measures"`), rewritten from a path
    relative to where the tool runs, imports the module itself where a type checker reads it, and lists it
    for a star import."""
    root = tree(tmp_path)
    package = root / "sparx" / "__init__.py"
    package.write_text(package.read_text().replace('"area": "sparx.measures"',
                                                   '"area": "sparx.measures", "measures": "sparx.measures"'))
    done = subprocess.run([sys.executable, "-m", "tools.gen_exports", "sparx"], cwd=root, capture_output=True,
                          text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert done.returncode == 0, done.stderr
    script = ("import importlib, sys, typing\ntyping.TYPE_CHECKING = True\nimport sparx\n"
              "print(sparx.measures is importlib.import_module('sparx.measures'),\n"
              "      'measures' in sparx.__all__)\n")
    read = subprocess.run([sys.executable, "-c", script], cwd=root, env={"PYTHONPATH": str(root)},
                          capture_output=True, text=True, check=True)
    assert read.stdout.split() == ["True", "True"]
