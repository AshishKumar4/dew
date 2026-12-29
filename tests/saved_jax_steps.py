"""The step a position saved before Rime stated JAX's values ran (tests/fixtures/positions, one for each
Python, whose bytecode a plan holds), and nothing else, as `saved_code`: an edit here is a change of what
those positions ran."""

import enum
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Loading
from dew.data.pipeline import Pipeline


class Sign(enum.Enum):
    """Which way `drawing`'s step moves an id."""

    UP = 1
    DOWN = -1


def drawing(seed: int = 3, sign: Sign = Sign.UP) -> Callable:
    """A step that draws from its id by a jitted function, holding a random key, an array and an enum."""
    offsets, key = jnp.arange(8, dtype=jnp.int32), jax.random.key(seed)

    @jax.jit
    def drawn(identity):
        return offsets[identity % 8] + jax.random.randint(jax.random.fold_in(key, identity), (), 0, 100)

    def step(row):
        return {**row, "id": np.int32(row["id"] + sign.value * int(drawn(row["id"])))}

    return step


def drawn_rows(step: Callable | None = None):
    """Sixteen rows through `drawing`'s step, or `step`, read on without end."""
    rows = Pipeline(Memory(tuple({"id": np.int32(index)} for index in range(16)), identity="rows"))
    chain = rows.named("rows").map(drawing() if step is None else step).repeat().batch(2)
    return compile(chain, read="indexed", resume="exact",
                   loading=Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1))
