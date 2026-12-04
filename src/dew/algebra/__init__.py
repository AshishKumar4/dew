"""Dew's algebraic rewrite of its own programs (docs/design/algebra.md): a jaxpr held as an e-graph of terms
(`terms`), rules applied in named sets (`rules`), and each value's cheapest form under a device's prices
(`cost`) evaluated in place of the program's (`program.rewritten`).

Every outer program and the resident training step jit their function rewritten (`rewritten`, §6.7), under
the switch the gate opens per arm (`passes`); each rewrite joins the one kernel report
(`dew.nn.kernels.templates.report.rewrites`). Its saturation stops at `SATURATION`'s limits (§6.6).

Its derivation of a template's walk forms from its declaration (`derive`: a `Reduction` to its forms as
terms; `walks.derive`: those forms as the `Derived` init, step, merge, finish and mapped outputs a template
calls) and of a recurrence's chunk forms and adjoint from its token update (`scan`), each shared piece in
`forms`.

Each submodule and name is loaded where it is first read (PEP 562's module `__getattr__`), never with the
package: importing one module of it (`dew.algebra.bits`, `dew.algebra.terms`) runs this file, and an eager
import here loaded the cost model and with it the kernels' templates (their resources, emission and report)
into every process that read any of it, so the test cache keyed every such test on them (3,891 rows moved on
one change to the templates' resources, train 1107 to 1108)."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dew.algebra import cost, derive, engine, error, forms, program, rules, scan, terms, walks
    from dew.algebra.derive import Reduction
    from dew.algebra.engine import SATURATION, AlgebraReport, Saturation
    from dew.algebra.forms import Derived, Refused
    from dew.algebra.program import Rewrite, passes, rewritten, rewritten_program
    from dew.algebra.scan import Scan

_SUBMODULES = frozenset({"cost", "derive", "engine", "error", "forms", "program", "rules", "scan", "terms",
                         "walks"})
"""The submodules the package names (`__all__`), each imported where it is first read."""

_NAMED = {"Reduction": "derive", "Derived": "forms", "Refused": "forms", "AlgebraReport": "engine",
          "SATURATION": "engine", "Saturation": "engine", "Rewrite": "program", "passes": "program",
          "rewritten": "program", "rewritten_program": "program", "Scan": "scan"}
"""Each name the package re-exports, by the submodule that defines it: the engine's limits (`SATURATION`,
§6.6) and the program pass at them (`rewritten`, a function with its program rewritten; `rewritten_program`,
a jit's own trace of a program, rewritten) among them."""


def __getattr__(name: str) -> ModuleType | type | Saturation | Callable:
    """`name` of the package, loaded where it is first read and held from then on, so each read after the
    first is the same object (the module's own attribute)."""
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    if name not in _NAMED:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    found = getattr(importlib.import_module(f"{__name__}.{_NAMED[name]}"), name)
    globals()[name] = found
    return found


__all__ = ["SATURATION", "AlgebraReport", "Derived", "Reduction", "Refused", "Rewrite", "Saturation", "Scan",
           "cost", "derive", "engine", "error", "forms", "passes", "program", "rewritten",
           "rewritten_program", "rules", "scan", "terms", "walks"]
