"""The keys a server's rows draw by: a request's as its row holds it (`row_seed`), and an admission's, made
in one program (`row_keys`)."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.inputs import request_key
from dew.nn.kernels.options import program as outer_program


@dataclass(frozen=True)
class KeyData:
    """The shape and dtype of the data of a key of one implementation, and the key's own dtype."""

    shape: tuple[int, ...]
    dtype: np.dtype
    key_type: np.dtype


@functools.cache
def key_data(impl: str) -> KeyData:
    """A key of `impl`'s data's shape and dtype and its own dtype, read once, without a device."""
    key = jax.eval_shape(lambda: jax.random.key(0, impl=impl))
    bits = jax.eval_shape(lambda: jax.random.key_data(jax.random.key(0, impl=impl)))
    return KeyData(bits.shape, bits.dtype, key.dtype)


def row_seed(key: int | jax.Array, impl: str) -> int | jax.Array:
    """A request's key as a row holds it: an integer seed as given, for `row_keys` to make into a key, or a
    key's data, its copy to the host begun here, so the admission that reads it waits only for a key still
    being computed. `row_keys` makes and reads every row's key with the server's PRNG implementation
    (`impl`), so a key of another is refused here, before the request queues."""
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return int(key)
    typed = request_key(key)
    if typed.dtype != key_data(impl).key_type:
        raise ValueError(f"a served request's key is {jax.random.key_impl(typed)}, and the server batches "
                         f"keys of the implementation that was the default as it was built, {impl}; pass an "
                         "integer seed or a key of that implementation")
    data = jax.random.key_data(typed)
    data.copy_to_host_async()
    return data


@functools.partial(outer_program, static_argnums=(5,))
def row_keys(keys: jax.Array, seeds: jax.Array, seeded: jax.Array, folds: jax.Array,
             continuations: jax.Array, impl: str) -> jax.Array:
    """One fixed-width admission's key data: each row's key, its data in `keys` or `key(seed)` where it came
    as an integer seed, folded by the row's index in the batch it came in, all of the server's PRNG
    implementation (`impl`, a static argument, as no trace context holds the default one). A key made here
    has the bits an eager `jax.random.key(seed)` has, so a request draws as it would alone, and submitting it
    launched nothing (each submit's own small programs left the RTX 4080 idle between serving steps). A row
    that is a request's continuation `c` past its first (`TextGeneration.n`) folds its key by `c` again, as
    `continuation_keys` folds a call's row's. Every argument is the host's, so one executable takes each
    admission of as many rows, wherever its requests' keys lay."""
    def folded(row: jax.Array, fold: jax.Array, continuation: jax.Array) -> jax.Array:
        key = jax.random.fold_in(jax.random.wrap_key_data(row, impl=impl), fold)
        again = jax.random.key_data(jax.random.fold_in(key, continuation))
        return jnp.where(continuation > 0, again, jax.random.key_data(key))

    made = jax.vmap(lambda seed: jax.random.key_data(jax.random.key(seed, impl=impl)))(seeds)
    return jax.vmap(folded)(jnp.where(seeded[:, None], made, keys), folds, continuations)


def compile_keys(count: int, impl: str) -> None:
    """Compile `row_keys` for an admission of `count` rows in the context it is called in, ahead of the
    first: called on rows of no request, a few words each."""
    key = key_data(impl)
    folds = np.zeros((count,), np.int32)
    row_keys(np.zeros((count, *key.shape), key.dtype), np.zeros((count,), np.int64),
             np.zeros((count,), bool), folds, folds, impl)
