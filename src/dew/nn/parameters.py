"""A layer's read of a parameter its variables hold (`stored_param`): Flax's own read and declaration of it,
checked against its initializer's draw traced once a process for each initializer, shape and dtype alike."""

from __future__ import annotations

import collections
import logging
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import meta
from flax.typing import Initializer
from jax.typing import DTypeLike

from dew import _cache, _facts

_log = logging.getLogger(__name__)

type Draw = jax.ShapeDtypeStruct | meta.AxisMetadata
"""The types of an initializer's draw (`jax.eval_shape`): an array's, or a box's
(`nn.with_logical_partitioning`) holding one."""


def stored_param(module: nn.Module, name: str, init: Initializer, shape: Sequence[int],
                 dtype: DTypeLike | None = None) -> jax.Array:
    """`module.param(name, init, shape, dtype)`, Flax's own read and declaration of the parameter, its draw
    traced once a process for each initializer, shape and dtype alike (`_drawn`) where its variables hold
    it: Flax checks a held parameter against its initializer's draw traced for its types (`jax.eval_shape`)
    at every read, which every trace of a large model's every layer paid again, a loss's and a step's alike,
    and here checks it against a draw of zeros of those types, as Flax would against the draw itself (its
    refusal `ScopeParamShapeError`, its unboxing). An initializer no statement holds is Flax's to trace."""
    drawn = (tuple(shape),) if dtype is None else (tuple(shape), dtype)
    if not module.has_variable("params", name) or (held := _drawn(init, drawn)) is None:
        return module.param(name, init, *drawn)
    return module.param(name, lambda *_: jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), held),
                        *drawn)


_DRAWS: collections.OrderedDict = collections.OrderedDict()
"""Each initializer's draw's types (`_drawn`) by its statement and its shape and dtype (`_cache.holding`)."""

DRAWS_HELD = 4096
"""The most draws `_DRAWS` holds, the least recently read let go past it, as `derivatives.SPANS_HELD`."""


def drawn_types(init: Initializer, shape: Sequence[int], dtype: DTypeLike | None = None) -> Draw | jax.Array:
    """The types of `init`'s draw at `shape` and `dtype` (a box's names among them), traced once a process
    where a statement holds the initializer (`_drawn`), else traced here alike (`_abstract_draw`): what a
    reader of a parameter held in another shape than its draw's reads of the draw (`dense.lookup_table`'s
    padded rows)."""
    drawn: tuple = (tuple(shape),) if dtype is None else (tuple(shape), dtype)
    held = _drawn(init, drawn)
    return _abstract_draw(init, drawn) if held is None else held


def _abstract_draw(init: Initializer, drawn: tuple) -> Draw | jax.Array:
    """`init`'s draw at `drawn` traced for its types alone, Flax's logical axis rules unbound
    (`sharding.abstract`): the same draw whatever rules and mesh a caller binds, so a draw held once a
    process serves every one."""
    from dew.nn.sharding import abstract

    return abstract(lambda: init(jax.random.key(0), *drawn))


def _drawn(init: Initializer, drawn: tuple) -> Draw | jax.Array | None:
    """The types of `init`'s draw at `drawn` (its shape and dtype), traced once for every initializer alike
    (`dew._stated.stated`: its code and what it reads, an initializer a layer builds anew at each call held
    alike) at each width JAX makes arrays (`_facts.x64`: a default float drawn at 32 bits or at 64), None
    where no statement holds it (`Unestablished`): a user's own code, or an array on a device, which stating
    would read whole (`own=False`)."""
    from dew._stated import Unestablished, stated
    from dew.nn.derivatives import cached_statement

    hit, statement = cached_statement(init, "a parameter's initializer")
    if hit:
        if statement is None:
            return None
    else:
        try:
            statement = stated(init, "a parameter's initializer", own=False)
        except Unestablished as unstated:
            _log.debug("an initializer no statement holds is traced by Flax at each read: %s", str(unstated))
            return None
    key = (statement, drawn, _facts.x64())
    return _cache.holding(_DRAWS, key, lambda: _abstract_draw(init, drawn), DRAWS_HELD)
