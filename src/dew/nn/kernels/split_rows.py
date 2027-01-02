"""The rows a map splits over its devices, as the recipe products inside it read them: a share's NVFP4 tensor
scales are the whole tensor's, as one device quantizing every row computes them (`rows_split_over`,
`split_map`)."""

import contextlib
import contextvars
from collections.abc import Callable, Collection

import jax

from dew import _cache
from dew._records import scoped
from dew.mesh import spec_axes
from dew.nn.sharding import on_shards

_SPLIT: contextvars.ContextVar[tuple[str, ...]] = _cache.outside_pricing(
    contextvars.ContextVar("rows_split", default=()))


def rows_split_over(axes: Collection[str]) -> contextlib.AbstractContextManager[None]:
    """The recipe products called within: a map's body splitting their rows over the manual `axes` (no stage
    axis), each share's current NVFP4 scales the whole tensors' (`split`), as one device quantizes them."""
    return scoped(_SPLIT, tuple(sorted(axes)))


def row_domain(spec: jax.sharding.PartitionSpec) -> tuple[str, ...]:
    """The axes splitting a recipe map's rows at `spec`: an enclosing map's stated ones and its own."""
    return tuple(sorted({*stated_row_axes(), *spec_axes(spec)}))


def stated_row_axes() -> tuple[str, ...]:
    """The manual axes an enclosing map states split its recipe products' rows (`rows_split_over`): none
    outside one or in an exchange's rounds. A vote among products spans them, so each member reaches them."""
    return _SPLIT.get()


def split_map(local: Callable, spec: jax.sharding.PartitionSpec, operands, **placed):
    """`local(*operands)` on each shard as `on_shards` places them (`placed`, its keywords), every recipe
    product it calls splitting its rows as the map does (`rows_split_over`, at `row_domain(spec)`): the one
    map of a product over rows its devices split, whose NVFP4 scales are then the whole tensors', not each
    share's own."""
    domain = row_domain(spec)

    def each(*held):
        with rows_split_over(domain):
            return local(*held)

    return on_shards(each, spec, operands, **placed)
