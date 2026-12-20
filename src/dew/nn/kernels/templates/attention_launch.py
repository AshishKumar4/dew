"""Shared `AttentionLaunch` base: semantic hook-program keying and full-span timing operands."""

import math
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp

from dew.nn.kernels import tuning
from dew.nn.kernels.templates.attention import Kind, differentiable, floating_params, tiled
from dew.nn.kernels.templates.hooks import TRACED_TILE, laid

SITES = {"score_mod": ("queries", "keys"), "output_mod": ("queries", "width"),
         "query_mod": ("queries", "width"), "key_mod": ("keys", "width")}


def hook_program(name: str, hook, kinds: tuple[Kind, ...], dtypes: tuple[str, ...], *,
                 differentiated: bool = False, width: int = TRACED_TILE, operand: str = "float32",
                 widths: tuple[int, ...] = ()) -> str | None:
    """Key a score, output, or prologue hook by its traced jaxpr (`tuning.program`, cached per call)."""
    if hook is None or isinstance(hook, str):
        return hook
    stated = widths or (width,) * len(kinds)

    def traced() -> str | None:
        tile = TRACED_TILE
        params = [
            jax.ShapeDtypeStruct(
                laid(SITES[name], tiled(kind), {"queries": tile, "keys": tile, "width": columns}), dtype)
            for kind, dtype, columns in zip(kinds, dtypes, stated, strict=True)]
        positions = (jax.ShapeDtypeStruct((tile, 1), jnp.int32), jax.ShapeDtypeStruct((1, tile), jnp.int32))
        square = jax.ShapeDtypeStruct((tile, tile), jnp.float32)
        if name == "output_mod":
            return tuning.program(hook, jax.ShapeDtypeStruct((tile, width), jnp.float32), *params)
        if name in ("query_mod", "key_mod"):
            return tuning.program(hook, jax.ShapeDtypeStruct((tile, width), operand),
                                  jax.ShapeDtypeStruct((tile, 1), jnp.int32), *params)
        if not differentiated:
            return tuning.program(hook, square, *positions, *params)
        floating = floating_params(params)

        def pulled(s, q_pos, k_pos, *values):
            hooked = differentiable(hook, q_pos, k_pos, values, floating)
            out, pull = jax.vjp(hooked, s, *(values[index] for index in floating))
            return out, pull(jnp.ones_like(out))

        return tuning.program(pulled, square, *positions, *params)

    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    return tuning.once_a_call(
        source,
        ("hook_program", name, kinds, tuple(map(str, dtypes)), differentiated, width, str(operand), stated),
        traced)


class AttentionLaunch(tuning.KernelOp):
    """Shared `tuning.KernelOp` base keying hooks via `hook_program` and filling full spans in `operands`."""

    calibration_family: ClassVar[str | None] = "attention"
    DIFFERENTIATED: ClassVar[bool] = False
    score_kinds: tuple[Kind, ...] = ()
    score_dtypes: tuple[str, ...] = ()
    output_kinds: tuple[Kind, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    output_width: int = TRACED_TILE
    query_kinds: tuple[Kind, ...] = ()
    query_dtypes: tuple[str, ...] = ()
    query_widths: tuple[int, ...] = ()
    query_width: int = TRACED_TILE
    query_dtype: str = "float32"

    def traced(self, name: str, value: Callable | str | None) -> str | None:
        if name == "output_mod":
            return hook_program(name, value, self.output_kinds, self.output_dtypes, width=self.output_width)
        if name == "query_mod":
            return hook_program(name, value, self.query_kinds, self.query_dtypes, width=self.query_width,
                                operand=self.query_dtype, widths=self.query_widths)
        return hook_program(name, value, self.score_kinds, self.score_dtypes,
                            differentiated=self.DIFFERENTIATED)

    def operands(self, specs: list[jax.ShapeDtypeStruct], seed: int) -> list[jax.Array]:
        return spanned(specs, super().operands(specs, seed), 4 if self.DIFFERENTIATED else 3)


def spanned(specs: list[jax.ShapeDtypeStruct], arrays: list[jax.Array], first: int) -> list[jax.Array]:
    """A launch's timing operands with its spans whole, so a timed launch visits every tile a dense call
    does: its spans' starts and ends at `specs[first]` and the next (`[B, Q]`, or a call's runs `[B, Q, R]`),
    each query's interval, or its first run, every key (`specs[1]` being the keys) and its other runs
    empty past them; and its queries' and keys' ids where the call has them, the two integer arrays after
    them, one document. Every other operand keeps its draw."""
    keys = specs[1].shape[1]
    start, end = specs[first], specs[first + 1]
    runs = start.shape[2:]
    opened = (jnp.arange(math.prod(runs)) == 0).reshape(runs)
    arrays[first] = jnp.broadcast_to(jnp.where(opened, 0, keys), start.shape).astype(start.dtype)
    arrays[first + 1] = jnp.full(end.shape, keys, end.dtype)
    ids = [index for index in (first + 2, first + 3)
           if index < len(specs) and jnp.issubdtype(specs[index].dtype, jnp.integer)]
    if len(ids) == 2:
        for index in ids:
            arrays[index] = jnp.ones(specs[index].shape, specs[index].dtype)
    return arrays
