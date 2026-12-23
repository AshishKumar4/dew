"""What a loaded source gains beside its weights, drawn from a model's initializers: the variables an
extension adds (`extension_drawn`) and a model's whole draw (`initialized`), which `dew.interop.Pretrained`
draws cross-attention's blocks, DEX's projections and a model's new parameters from."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.batch import Variables, unboxed
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.nn.kernels.options import owned_program
from dew.nn.sharding import abstract_draw


def held_tables(model: nn.Module, variables: Variables) -> HeldRows:
    """The host tables `variables` (a placed tree of `model`'s, or its placed shapes) holds, padded past the
    rows `model` draws them in or not (`HeldRows.placed`, row 19475): none where no leaf of them is placed in
    host memory, else read off its draw traced for its shapes and its boxes' axes alone."""
    if not any(isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) and leaf.sharding is not None
               and leaf.sharding.memory_kind == "pinned_host" for leaf in jax.tree.leaves(variables)):
        return NO_TABLES
    return HeldRows.placed(abstract_draw(functools.partial(_drawn, model), _key()), variables)


def extension_drawn(model: nn.Module, selected: Callable[[tuple[str, ...]], bool], key: int | jax.Array, *,
                     shaped: bool = False) -> Variables:
    """The variables an extension adds to a source (cross-attention's blocks, DEX's projections and
    constants): `model`, the source with the extension, drawn from `key` (`request_key`) over a token more
    than the prediction depths it carries, which each read one further on, and the leaves whose path
    `selected` takes kept, plain. Only those leave the program, so the source's own draws are dead code to
    XLA; with `shaped`, a source loaded without its weights, their shapes alone."""
    from dew.batch import select, thaw
    from dew.nn.inputs import request_key

    def drawn(draw: jax.Array) -> Variables:
        return select(thaw(initialized(model, draw)), selected)

    return jax.eval_shape(drawn, request_key(key)) if shaped else owned_program(drawn)(request_key(key))


def initialized(model: nn.Module, key: jax.Array) -> Variables:
    """`model`'s variables drawn from `key`, plain, over one token for each prediction depth it reads,
    within a fresh draw (`fresh_draw`): its forward makes no variable, so no launch is derived, traced or
    certified at its shapes, its shapes alone traced (a source's layout, a loop's new parameters) or the
    draw run (row 15392: a Qwen3.5-9B's abstract draw certified its launches for an A100, 326 s of a cold
    start)."""
    return unboxed(_drawn(model, key))


def declared(model: nn.Module) -> Variables:
    """The shapes of the variables `model` initializes (`initialized`), nothing drawn on any device
    (`dew.nn.sharding.abstract_draw`)."""
    return abstract_draw(functools.partial(initialized, model), _key())


def _key() -> jax.Array:
    """A key's shape, which a draw read for its shapes alone takes."""
    return jax.eval_shape(lambda: jax.random.key(0))


def _drawn(model: nn.Module, key: jax.Array) -> Variables:
    """`initialized`'s draw, its boxes (`nn.with_logical_partitioning`'s axes) kept."""
    from dew.nn.protocols import prediction_depths
    from dew.objectives.drawn import fresh_draw

    with fresh_draw():
        return model.init(key, jnp.zeros((1, 1 + prediction_depths(model)), jnp.int32))
