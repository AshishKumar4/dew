"""Chan, Golub and LeVeque's walk of central second moments (`dew.algebra.derive`, docs/design/algebra.md
§6.9): moment-specific region fact emission and resource registration.

All moment walking, shape, and decoupling rules live once in Rust (`rime_algebra::derive_rules`)."""

from __future__ import annotations

from collections.abc import Hashable

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime

from dew import _keys
from dew._rime.algebra import NodeArg, TypedJobBuilder, func_id
from dew.algebra import terms
from dew.algebra.terms import Term

_REDUCE = terms.ref(Term.reduce)
_BINARY = terms.ref(Term.binary)


def may_have_moments(region: terms.Region) -> bool:
    """Whether `region` holds the minimum equations moment walking needs to match a central moment: at
    least two distinct `sum` reductions (count/first-sum and central sum), a division (mean), and a
    subtraction (centered difference)."""
    sum_reduces: set[Hashable] = set()
    has_div = has_sub = False
    for term, _ in region.shapes:
        made = terms.made_by(term)
        if (made == _REDUCE and (args := terms.args_of(term, Term.reduce)) is not None
                and terms.text(args[1]) == "sum"):
            sum_reduces.add(terms.key(term))
        elif made == _BINARY and (args := terms.args_of(term, Term.binary)) is not None:
            op = terms.text(args[1])
            if op == "div":
                has_div = True
            elif op == "sub":
                has_sub = True
    return len(sum_reduces) >= 2 and has_div and has_sub


def emit_moment_facts(builder: TypedJobBuilder, region: terms.Region) -> None:
    """Emits parameter, term, and literal facts read exclusively by `moment_walking`."""
    layouts = region.layouts
    for index, (primitive, params) in enumerate(region.params):
        if primitive is jax.lax.integer_pow_p and params.get("y") == 2:
            builder.emit_relation("is_square", index)
        elif primitive is jax.lax.broadcast_in_dim_p:
            if tuple(params["broadcast_dimensions"]) == tuple(range(len(params["shape"]))):
                builder.emit_relation("identity_broadcast", index)
            elif (inserted := terms.inserted_axis(params)) is not None:
                builder.emit_relation("inserts_axis", index, inserted)
        elif primitive is jax.lax.reshape_p and params.get("dimensions") is None:
            after = tuple(params["new_sizes"])
            for axis, size in enumerate(after):
                if size == 1 and layouts[index] == after[:axis] + after[axis + 1:]:
                    builder.emit_relation("inserts_axis", index, axis)
    for term, _ in region.shapes:
        named = terms.key(term)
        if region.dtypes.get(named) == np.bool_:
            builder.emit_relation("boolean", term)
        if named in region.nonnegative:
            builder.emit_relation("nonnegative", term)
    for index, value in enumerate(region.literals):
        if _keys.typed_key(value):
            continue
        literal_array = np.asarray(value)
        if np.all(literal_array == 0):
            continue
        literal = Term.literal(index)
        if np.all(literal_array == 1):
            builder.emit_relation("unit_array", literal)
            builder.emit_relation("positive_guard", literal)
        elif (literal_array.dtype != np.bool_ and np.all(np.isfinite(literal_array))
              and np.all(literal_array > 0)):
            builder.emit_relation("positive_guard", literal)


def register_moment_resources(
    session: _rime.RimeNativeSession,
    builder: TypedJobBuilder,
    region: terms.Region,
    reductions: tuple[Term, ...],
) -> None:
    """Registers the moment rules' resources (`comp_gt`, `zero_of`, `one_of`, `filled`, `unreduced`) in
    deterministic first-reached order."""
    def registered(
        func_name: str, args: tuple[NodeArg, ...], primitive, params: dict
    ) -> None:
        region.params.append((primitive, params))
        builder.emit_set(func_name, args, len(region.params) - 1)

    registered("comp_gt", (), jax.lax.gt_p, {})
    held: dict[np.dtype, tuple[int, ...]] = {}
    filled_shapes: set[tuple[int, ...]] = set()
    for reduction in reductions:
        dtype = region.dtypes.get(terms.key(reduction))
        if dtype is not None and jnp.issubdtype(dtype, jnp.floating):
            if dtype not in held:
                for value in (0.0, 1.0):
                    region.literals.append(np.asarray(value, dtype))
                    literal = Term.literal(len(region.literals) - 1)
                    region.shaped(literal, ())
                    builder.emit_set("shape", (literal,), ())
                held[dtype] = (len(region.literals) - 2, len(region.literals) - 1)
            for rel_name, index in zip(("zero_of", "one_of"), held[dtype], strict=True):
                builder.emit_set(rel_name, (reduction,), index)
        if (to := tuple(region.shape(reduction))) not in filled_shapes:
            filled_shapes.add(to)
            registered("filled", (to,), jax.lax.broadcast_in_dim_p,
                       {"shape": to, "broadcast_dimensions": (), "sharding": None})
    if builder.has_pending():
        session.ingest_delta(*builder.take_delta())
    walked_func = func_id("walked")
    lifted: set[tuple[tuple[int, ...], int]] = set()
    for term, extent in list(region.shapes):
        handle = builder.handle_of(term)
        if handle is None:
            continue
        axis = session.lookup_i64(walked_func, [handle])
        if axis is None:
            continue
        to = tuple(extent)
        if (to, axis) in lifted:
            continue
        lifted.add((to, axis))
        registered("unreduced", (to, axis), jax.lax.broadcast_in_dim_p,
                   {"shape": to, "broadcast_dimensions": tuple(p for p in range(len(to)) if p != axis),
                    "sharding": None})
    if builder.has_pending():
        session.ingest_delta(*builder.take_delta())
