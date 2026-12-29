"""Compiles JAX's persistent cache neither serves nor keeps, for a test whose subject is a compile."""

import contextlib
from collections.abc import Iterator

import jax
from jax.experimental.compilation_cache import compilation_cache

from dew import _cache


@contextlib.contextmanager
def uncached() -> Iterator[None]:
    """JAX settles whether a process uses its cache at its first compile and keeps that; its
    `reset_cache` forgets it, so the compiles inside settle it again with the cache turned off, and
    the next one after with the setting as it was. Compiles on other threads meanwhile go without the
    cache, and calls on two threads take turns, so neither restores the setting the other made."""
    with _cache._CACHE_SETUP:
        enabled = jax.config.jax_enable_compilation_cache
        jax.config.update('jax_enable_compilation_cache', val=False)
        compilation_cache.reset_cache()
        try:
            yield
        finally:
            jax.config.update('jax_enable_compilation_cache', val=enabled)
            compilation_cache.reset_cache()
