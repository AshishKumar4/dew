"""Case keys and dispatch for the checked-in generated module, without loading the dev-time registry."""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType

import jax
import jax.numpy as jnp
from jax._src import core as jax_core

from dew.nn.derivatives import Realization, Statement, bind


@dataclasses.dataclass(frozen=True)
class Forms:
    """A derived tangent's checked forms by policy, target and its operands' dtypes (`key`), each returning
    its tangents as a tuple: printed over its operands' own extents in its layout (`dew.nn.derived.tangents`),
    a form runs at every shape of it."""

    cases: Mapping[tuple, Callable[..., tuple]]
    ranked: bool = True
    """Whether a key holds its operands' ranks (`dtypes_of`): a rows form printed over its operands' own rank
    (`reduced`, `kept`) runs at every rank, keyed by its dtypes alone."""


def dtypes_of(operands: Sequence, *, ranked: bool = True) -> tuple:
    """A form's key: its operands' dtypes, by name, each with its rank (`float32[2]`), or without it where
    the form runs at every rank (`Forms.ranked`)."""
    names = (jnp.dtype(value.dtype).name for value in operands)
    return tuple(f"{name}[{len(value.shape)}]" if ranked else name
                 for name, value in zip(names, operands, strict=True))


def key(forms: Forms, operands: Sequence) -> tuple:
    """`operands`' key in `forms`' table (`Forms.ranked`)."""
    return dtypes_of(operands, ranked=forms.ranked)


def reduced(rows) -> tuple[int, ...]:
    """A rows form's reduced axes, every axis of `rows` after its first: a form printed over its operands'
    rank (`tools.algebra.printed.formed`'s `rows`), which runs at every count of them."""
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


def _added_meaning(left, right):
    """The compensated sum's meaning: its high words' sum, and a residual that restores a primal rounding,
    no path for a cotangent (a constant zero)."""
    if isinstance(left, tuple):
        left, right = left[0], right[0]
    total = left + right
    return total, jnp.zeros_like(total)


def _multiplied_words(left, right):
    """A product's rounded value and its separate residual; its split is private to the forward."""
    from dew.nn import precision

    return precision.two_product(left, right, bit_split=True)


def _multiplied_meaning(left, right):
    """The compensated product's meaning: the product, and a residual no path for a cotangent."""
    product = left * right
    return product, jnp.zeros_like(product)


added_words = bind(Statement("test_generated_compensated_words_hold_every_order", meaning=_added_meaning),
                   Realization(_added_words))
multiplied_words = bind(Statement("test_generated_compensated_words_hold_every_order",
                                  meaning=_multiplied_meaning), Realization(_multiplied_words))
