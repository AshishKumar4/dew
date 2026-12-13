"""SLOP026, SLOP030, SLOP031, SLOP035 and SLOP036's reading of a file, for tools/lint_slop.py: a construct one
module of `src/<package>` owns (`OWNED`), used anywhere in `src/<package>` but its owner: a name read through
the imports of its scope, an attribute of any object by its name (`.name`), or a string literal that begins so
(`'prefix`).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping, Sequence

from tools import lint_scopes as scopes

DERIVATIVE_OWNER = "nn/derivatives.py"
"""The module of `src/<package>` that applies JAX's custom derivatives (SLOP026); every other declares one
through its functions (`declared_derivative`, `declared_tangent`, each with its kind, and `surrogate`), each
one marked call of its kind."""

CUSTOM_DERIVATIVES = frozenset({"jax.custom_vjp", "jax.custom_jvp", "jax.custom_derivatives.custom_vjp",
                                "jax.custom_derivatives.custom_jvp"})
"""JAX's custom derivatives, by their public paths, which SLOP026 reports outside `DERIVATIVE_OWNER`."""


SOFTPLUS_OWNER = "nn/precision.py"
"""The module of `src/<package>` that forms softplus (SLOP030), by its own series, past a backend's log1p."""

SOFTPLUS = frozenset({"jax.nn.softplus", "flax.linen.softplus", "flax.linen.activation.softplus",
                      "jax._src.nn.functions.softplus", "jax.nn.log_sigmoid", "flax.linen.log_sigmoid",
                      "flax.linen.activation.log_sigmoid", "jax._src.nn.functions.log_sigmoid"})
"""JAX's and Flax's softplus and log-sigmoid (`-softplus(-x)`), by their public paths, which SLOP030 reports
outside `SOFTPLUS_OWNER`."""

SILU_OWNER = "nn/activations.py"
"""The module of `src/<package>` that forms silu and the logistic (SLOP031): Dew's one logistic and `x` times
it; a kernel's body takes the logistic's arithmetic (`precision.logistic_value`)."""

SILU = frozenset({"jax.nn.silu", "jax.nn.swish", "flax.linen.silu", "flax.linen.swish",
                  "flax.linen.activation.silu", "flax.linen.activation.swish", "jax._src.nn.functions.silu",
                  "jax._src.nn.functions.swish", "jax.nn.sigmoid", "flax.linen.sigmoid",
                  "flax.linen.activation.sigmoid", "jax._src.nn.functions.sigmoid", "jax.lax.logistic",
                  "jax._src.lax.lax.logistic", "jax.scipy.special.expit", "jax._src.scipy.special.expit"})
"""JAX's and Flax's silu (and its name swish) and logistic (sigmoid, expit), by their public paths, which
SLOP031 reports outside `SILU_OWNER`."""

HLO_OWNER = "telemetry/hlo.py"
"""The module of `src/<package>` that reads an executable's HLO modules (SLOP035): `compiled_modules`, which
reads none past XLA's 2 GiB serialization bound, where `hlo_modules()` raises."""

OWNED = (
    ("SLOP026", DERIVATIVE_OWNER, CUSTOM_DERIVATIVES,
     "applies {named} itself; declare it with its kind through `dew.nn.derivatives` (`declared_derivative`, "
     "`declared_tangent` or `surrogate`)"),
    ("SLOP030", SOFTPLUS_OWNER, SOFTPLUS,
     "calls {named}, its log1p the backend's; call `dew.nn.precision.softplus` (a log-sigmoid its "
     "`-softplus(-x)`), its series past it"),
    ("SLOP031", SILU_OWNER, SILU,
     "calls {named}, its logistic the backend's; call `dew.nn.activations.silu` or `logistic`, Dew's one "
     "logistic (a kernel's body `dew.nn.precision.logistic_value`)"),
    ("SLOP035", HLO_OWNER, frozenset({".hlo_modules"}),
     "reads {named} itself, which raises past 2 GiB; read them through `dew.telemetry.hlo.compiled_modules`"),
    ("SLOP036", None, frozenset({"'checkpoint_name/"}),
     "parses JAX's checkpoint names by hand ({named}); read them with `jax.ad_checkpoint.checkpoint_names`"),
)
"""The constructs one module of `src/<package>` owns, each its rule, its owner, its names and its finding:
JAX's custom derivatives (SLOP026: applied by a site, its derivative is a call the algebra pass cannot tell a
kernel's glue from a rule its numerics need as written), softplus (SLOP030: JAX's and Flax's log1p is the
backend's, on a v5e 1.4e-4 from float64, row 7062), silu (SLOP031: a v5e's logistic is approximate even at
HIGHEST, which held Mamba-2's layer at 3.5 times its CPU float32, row 7062), an executable's HLO modules
(SLOP035: read past 2 GiB, `hlo_modules()` raises, which crashed its callers) and JAX's checkpoint names
(SLOP036, owned by no module of Dew's: `jax.ad_checkpoint.checkpoint_names` reads them, as a hand parse of
their prefix misreads a name JAX writes otherwise)."""


def owned(relative: str, package: str, scoped: Sequence[tuple[ast.AST, Mapping[str, str]]]
          ) -> Iterator[tuple[int, int, str, str]]:
    """Each construct of `OWNED` the file at `relative` (its nodes `scoped`, each with its import table) uses
    outside its owner, as its line, column, rule and finding."""
    prefix = f"src/{package}/"
    if not relative.startswith(prefix):
        return
    within = relative.removeprefix(prefix)
    rules = [(code, names, finding) for code, owner, names, finding in OWNED if within != owner]
    for node, table in scoped:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            named, keys = repr(node.value[:40]), {key for _, names, _ in rules for key in names
                                                  if key[0] == "'" and node.value.startswith(key[1:])}
        elif isinstance(node, ast.Attribute):
            named = scopes.resolved(node, table) or f".{node.attr}()"
            keys = {named, f".{node.attr}"}
        elif isinstance(node, ast.Name):
            named = scopes.resolved(node, table)
            keys = {named}
        else:
            continue
        for code, names, finding in rules:
            if keys & names:
                yield node.lineno, node.col_offset + 1, code, finding.format(named=named)
