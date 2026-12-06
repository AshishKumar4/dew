"""Case keys and dispatch for checked-in generated modules, without loading the dev-time registry."""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType

import jax
import jax.numpy as jnp
from jax._src import core as jax_core
from jax.core import ShapedArray

from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import contracted, declared_tangent


def case_of(operands: Sequence) -> tuple:
    """The flat, unplaced array ABI admitted by the generator."""
    return tuple((tuple(value.shape), jnp.dtype(value.dtype).name) for value in operands)


def refused(operands: Sequence) -> str | None:
    """Why `operands` are not the generated ABI, strongly typed unplaced arrays alone: a Python number, a
    weakly typed value or a placed one keys no case as the written math reads it. None where they are."""
    for operand in operands:
        if not (hasattr(operand, "shape") and hasattr(operand, "dtype")):
            return f"an operand of type {type(operand).__name__}, not an array"
        aval = jax.typeof(operand)
        if not isinstance(aval, ShapedArray) or aval.weak_type or not aval.sharding.mesh.empty:
            return f"an operand {aval}, not a strongly typed unplaced array"
    return None


@dataclasses.dataclass(frozen=True)
class Forms:
    """A generated function's checked forms by policy, target and case, and its return convention: one value
    (`single`, its forms' one-element tuples unwrapped) or its forms' tuple."""

    single: bool
    cases: Mapping[tuple, Callable[..., tuple]]
    shaped: bool = True
    """Whether a case is keyed by its operands' shapes and dtypes (`case_of`), else by their dtypes alone
    (`dtypes_of`): a derived tangent's form, printed over its operands' own extents in its layout
    (`dew.algebra.tangents`), runs at every shape of it."""
    ranked: bool = True
    """Whether a shape-general case's key holds its operands' ranks (`dtypes_of`): a rows form printed over
    its operands' own rank (`reduced`, `kept`) runs at every rank, keyed by its dtypes alone."""


def dtypes_of(operands: Sequence, *, ranked: bool = True) -> tuple:
    """A shape-general form's key: its operands' dtypes, by name, each with its rank (`float32[2]`), or
    without it where the form runs at every rank (`Forms.ranked`)."""
    names = (jnp.dtype(value.dtype).name for value in operands)
    return tuple(f"{name}[{len(value.shape)}]" if ranked else name
                 for name, value in zip(names, operands, strict=True))


def key(forms: Forms, operands: Sequence) -> tuple:
    """`operands`' case key in `forms`' table (`Forms.shaped`, `Forms.ranked`)."""
    return case_of(operands) if forms.shaped else dtypes_of(operands, ranked=forms.ranked)


def reduced(rows) -> tuple[int, ...]:
    """A rows form's reduced axes, every axis of `rows` after its first: a form printed over its operands'
    rank (`dew.algebra.printed.formed`'s `rows`), which runs at every count of them."""
    return tuple(range(1, rows.ndim))


def kept(rows) -> tuple[int, ...]:
    """A rows form's reduction with its reduced dims kept, `rows`' first extent and ones (`reduced`)."""
    return (rows.shape[0], *(1,) * (rows.ndim - 1))


def placed_like(value):
    """`value`'s placement on an explicit mesh, as a broadcast beside it takes it; None elsewhere (a form's
    broadcast unplaced, as traced): `printed.formed`'s `borrow_placement`."""
    sharding = jax.typeof(value).sharding
    return None if sharding.mesh.empty else sharding


def table_name(name: str) -> str:
    """The name of a generated module's table of `name`'s forms (`Forms`)."""
    return f"_{name}_forms"


def table(module: ModuleType, name: str) -> Forms:
    """The generated `module`'s table of `name`'s forms; one it lacks raises (the module is stale: generate
    it again)."""
    return getattr(module, table_name(name))


def found(forms: Forms, operands: Sequence, policy: str, target: str) -> Callable[..., tuple] | None:
    """The checked form for `operands`' exact policy, target and case key (`Forms.shaped`), one lookup;
    None for operands of no generated ABI (`refused`) or a case the table does not hold."""
    if refused(operands) is not None:
        return None
    return forms.cases.get((policy, target, key(forms, operands)))


def call(forms: Forms, operands: tuple, policy: str, target: str):
    """Run only the checked form for the exact policy, target and case key (`Forms.shaped`), as its function
    returns."""
    outputs = forms.cases[policy, target, key(forms, operands)](*operands)
    return outputs[0] if forms.single else outputs


def bound(primitive, *operands, **params):
    """`primitive` bound over `operands` at `params` as JAX's own operations bind it: its operands first cast
    to vary along the same manual axes (`jax._src.core.auto_insert_reshard`, which `lax.add` and every lax
    operation of several operands calls before binding), so a printed body runs inside a `shard_map` that
    checks its values' varying axes: a literal, varying along none, beside a value varying along the map's.
    Outside a manual mesh it binds them as they are."""
    return primitive.bind(*jax_core.auto_insert_reshard(*operands), **params)


def _added_words(left, right):
    """A rounded sum and its separate residual, whether its operands already hold low words or not."""
    from dew.nn import precision

    if isinstance(left, tuple):
        return precision.compensated_add(left, right)
    return precision.two_sum(left, right)


def _added_words_jvp(primals, tangents):
    words = added_words(*primals)
    left, right = tangents
    if isinstance(left, tuple):
        left, right = left[0], right[0]
    # The residual restores a primal rounding. Its low word is not another path for a cotangent.
    return words, (left + right, jnp.zeros_like(words[1]))


def _multiplied_words(left, right):
    """A product's rounded value and its separate residual; its split is private to the forward."""
    from dew.nn import precision

    return precision.two_product(left, right, bit_split=True)


def _multiplied_words_jvp(primals, tangents):
    left, right = primals
    dleft, dright = tangents
    words = multiplied_words(left, right)
    return words, (dleft * right + left * dright, jnp.zeros_like(words[1]))


added_words = contracted("test_generated_compensated_words_hold_every_order")(
    declared_tangent(Protected(), _added_words, _added_words_jvp))
multiplied_words = contracted("test_generated_compensated_words_hold_every_order")(
    declared_tangent(Protected(), _multiplied_words, _multiplied_words_jvp))
