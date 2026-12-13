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

Each submodule and name is loaded where it is first read (PEP 562's module `__getattr__`, the shared
`dew._exports.lookup` over `_EXPORTS`), never with the package: importing one module of it
(`dew.algebra.bits`, `dew.algebra.terms`) runs this file, and an eager import here loaded the cost model and
with it the kernels' templates (their resources, emission and report) into every process that read any of it,
so the test cache keyed every such test on them (3,891 rows moved on one change to the templates' resources,
train 1107 to 1108)."""

from typing import TYPE_CHECKING

from dew._exports import lookup as _lookup

if TYPE_CHECKING:  # written from _EXPORTS (tools/gen_exports.py)
    from dew.algebra import cost, derive, engine, error, forms, program, rules, scan, terms, walks
    from dew.algebra.derive import Reduction
    from dew.algebra.engine import SATURATION, AlgebraReport, Saturation
    from dew.algebra.forms import Derived, Refused
    from dew.algebra.program import Rewrite, passes, rewritten, rewritten_program
    from dew.algebra.scan import Scan

_EXPORTS = {
    "cost": "dew.algebra.cost",
    "derive": "dew.algebra.derive",
    "engine": "dew.algebra.engine",
    "error": "dew.algebra.error",
    "forms": "dew.algebra.forms",
    "program": "dew.algebra.program",
    "rules": "dew.algebra.rules",
    "scan": "dew.algebra.scan",
    "terms": "dew.algebra.terms",
    "walks": "dew.algebra.walks",
    "Reduction": "dew.algebra.derive",
    "SATURATION": "dew.algebra.engine",
    "AlgebraReport": "dew.algebra.engine",
    "Saturation": "dew.algebra.engine",
    "Derived": "dew.algebra.forms",
    "Refused": "dew.algebra.forms",
    "Rewrite": "dew.algebra.program",
    "passes": "dew.algebra.program",
    "rewritten": "dew.algebra.program",
    "rewritten_program": "dew.algebra.program",
    "Scan": "dew.algebra.scan",
}

__getattr__, __dir__ = _lookup(__name__, _EXPORTS)

__all__ = [
    "SATURATION",
    "AlgebraReport",
    "Derived",
    "Reduction",
    "Refused",
    "Rewrite",
    "Saturation",
    "Scan",
    "cost",
    "derive",
    "engine",
    "error",
    "forms",
    "passes",
    "program",
    "rewritten",
    "rewritten_program",
    "rules",
    "scan",
    "terms",
    "walks",
]
