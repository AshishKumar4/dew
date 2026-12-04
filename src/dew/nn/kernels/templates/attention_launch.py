"""What every launch of the attention template shares as the tuner sees it (`AttentionLaunch`): its hooks
keyed by what each computes (`hook_program`) and its timing operands' spans whole (`spanned`). The template's
own vocabulary (`templates.attention`: its spans, hooks, dtypes and arithmetic) defines no launch, so a model
that reads it loads no launch machinery (row 5556: `import dew.config` loaded tokamax through it)."""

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
"""Each hook site's tile by its axes, which its side operands are laid over (`hooks.laid`): the score tile's
queries by keys, the output tile's and a query prologue's queries by width, a key prologue's keys by width."""


def hook_program(name: str, hook, kinds: tuple[Kind, ...], dtypes: tuple[str, ...], *,
                 differentiated: bool = False, width: int = TRACED_TILE, operand: str = "float32",
                 widths: tuple[int, ...] = ()) -> str | None:
    """What a score, output or prologue hook computes, as its launch's picks key it (`tuning.program`): a
    score hook traced at a `TRACED_TILE` square fp32 tile, an output hook at `TRACED_TILE` queries of the
    call's padded value `width`, a prologue (`query_mod`, `key_mod`) at `TRACED_TILE` rows of the head
    `width` in the `operand` dtype, the entries' indices and each side operand laid over its site's tile
    (`SITES`, `hooks.laid`), in its dtype in the kernels (`dtypes`); `differentiated`, a score hook's
    pullback too, so a hook whose derivative is its own rule (`jax.custom_vjp`) keys by that rule (a
    prologue's pullback runs past the kernels, `jax.vjp` of `prologued`). None or a traced key as it is. One
    trace a kernel call by its arguments and the trace's context (`tuning.once_a_call`; K-F1, K-F5). A
    prologue's sides each at its own columns where `widths` states them (`AttentionLaunch.query_widths`)."""
    if hook is None or isinstance(hook, str):
        return hook

    def traced() -> str | None:
        tile = TRACED_TILE
        def extents(columns: int) -> dict[str, int]:
            return {"queries": tile, "keys": tile, "width": columns}

        stated = widths or (width,) * len(kinds)
        params = [jax.ShapeDtypeStruct(laid(SITES[name], tiled(kind), extents(columns)), dtype)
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
    return tuning.once_a_call(source, ("hook_program", name, kinds, tuple(map(str, dtypes)), differentiated,
                                       width, str(operand)), traced)


class AttentionLaunch(tuning.KernelOp):
    """What every launch of the template shares as the tuner sees it (ahead of the op's own bases): its hooks
    keyed by what each computes (`tuning.KernelOp.traced`, `hook_program`), a score hook at its parameters'
    kinds and dtypes (`score_kinds`, `score_dtypes`) and with its pullback where the launch differentiates
    it (`DIFFERENTIATED`, a backward's), a forward's output hook at its parameters' and the padded value
    width (`output_kinds`, `output_dtypes`, `output_width`), a forward's query prologue at its parameters'
    and the query's width and dtype (`query_kinds`, `query_dtypes`, `query_width`, `query_dtype`); and its
    timing operands' spans whole (`tuning.KernelOp.operands`, `spanned`), the spans' starts at `SPANS`."""

    DIFFERENTIATED: ClassVar[bool] = False
    SPANS: ClassVar[int] = 3
    """The place of the spans' starts among the launch's array arguments, their ends the next, then the
    queries' and keys' ids where the call has them (a forward's after its queries, keys and values)."""
    score_kinds: tuple[Kind, ...] = ()
    score_dtypes: tuple[str, ...] = ()
    output_kinds: tuple[Kind, ...] = ()
    output_dtypes: tuple[str, ...] = ()
    output_width: int = TRACED_TILE
    query_kinds: tuple[Kind, ...] = ()
    query_dtypes: tuple[str, ...] = ()
    query_widths: tuple[int, ...] = ()
    """Each query prologue parameter's columns as a launch loads it (`padded_side`): a rotation's angles at
    their own, a width's at the query's."""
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
        return spanned(specs, super().operands(specs, seed), self.SPANS)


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
