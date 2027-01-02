"""What a loaded source gains beside its weights, drawn from a model's initializers: the variables an
extension adds (`extension_drawn`) and a model's whole draw (`initialized`), which `dew.interop.Pretrained`
draws cross-attention's blocks, DEX's projections and a model's new parameters from."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.batch import Variables, unboxed
from dew.distributed.held_rows import HeldRows
from dew.nn.kernels.options import owned_program
from dew.nn.sharding import abstract_draw

if TYPE_CHECKING:
    from dew.nn.wrapping import HeadedModel


def held_tables(model: nn.Module, variables: Variables) -> HeldRows:
    """The host tables `variables` (a placed tree of `model`'s, or its placed shapes) holds, padded past the
    rows `model` draws them in or not (`HeldRows.placed`, row 19475): none where no leaf of them is placed in
    host memory, else read off its draw traced for its shapes and its boxes' axes alone."""
    return HeldRows.placed(variables, lambda: boxed(model))


def export_rows(model: nn.Module | HeadedModel, variables: Variables, *,
                hosted_only: bool = False) -> Variables:
    """The model's own vocabulary rows, before a writer binds its shapes or decodes a lookup.
    Validate each host's padding together. A table stays on its shards until the writer reads it.
    With `hosted_only`, `model` is drawn only for a tree that holds a leaf in host memory, so a model
    whose draw reads no tokens may be given (`HeldRows.placed`)."""
    from dew.collective import agreed_reading
    from dew.nn.backbones.layer_names import StoredRow

    tables = HeldRows.placed(variables, lambda: boxed(model), hosted_only=hosted_only)
    if not any(entry.rows != entry.held for entry in tables.entries):
        return variables
    agreed_reading(lambda: tables.check_padding(variables))

    def logical(path, leaf):
        shape = tables.own_shape(tables.names(path), leaf.shape)
        if shape == tuple(leaf.shape):
            return leaf
        return StoredRow(leaf, (), extent=shape)

    return jax.tree_util.tree_map_with_path(logical, variables)


def extension_drawn(model: nn.Module, source: Variables, selected: Callable[[tuple[str, ...]], bool],
                     key: int | jax.Array, *, fold_in: int | None = None) -> Variables:
    """The variables an extension adds to a source (cross-attention's blocks, DEX's projections and
    constants): `model`, the source with the extension, drawn from `key` (`request_key`) over a token more
    than the prediction depths it carries, which each read one further on, and the leaves whose path
    `selected` takes kept, plain. Only those leave the program, so the source's own draws are dead code to
    XLA. For a source loaded without weights, trace the whole draw including its key derivation."""
    from dew.batch import select, thaw
    from dew.nn.inputs import request_key, seed_of

    def drawn(draw: jax.Array) -> Variables:
        if fold_in is not None:
            draw = jax.random.fold_in(draw, fold_in)
        return select(thaw(initialized(model, draw)), selected)

    if not any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(source)):
        return owned_program(drawn)(request_key(key))
    if seed_of(key) is not None:
        return abstract_draw(drawn)
    return jax.eval_shape(lambda held: drawn(request_key(held)), key)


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
    return unboxed(boxed(model))


def boxed(model: nn.Module | HeadedModel, *, tokens: int = 1) -> Variables:
    """The shapes and logical axes of a decoder draw over `tokens` plus its prediction depths; a headed
    model's, each part's that reads tokens under its name (`HeadedModel.token_parts`)."""
    from dew.nn.wrapping import HeadedModel

    if isinstance(model, HeadedModel):
        from dew.objectives.base import joined

        return joined(model.token_parts(functools.partial(boxed, tokens=tokens)))
    return abstract_draw(functools.partial(_drawn, model, tokens=tokens))


def _drawn(model: nn.Module, key: jax.Array, *, tokens: int = 1) -> Variables:
    """`initialized`'s draw, its boxes (`nn.with_logical_partitioning`'s axes) kept."""
    from dew.nn.protocols import prediction_depths
    from dew.objectives.drawn import fresh_draw

    with fresh_draw():
        return model.init(key, jnp.zeros((1, tokens + prediction_depths(model)), jnp.int32))
