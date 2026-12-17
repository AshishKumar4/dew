"""A bound module applied at its own scope over variables and streams a caller supplies (Flax's `lift.pack`):
a row of a scanned run's stacked weights (`backbones.spanned`, `backbones.decoder_stack`), a token's own
network (`memory.InContextMemory`). Each call meets the caller's method interceptors and watches at the
module's own path, and draws from its own streams alone."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
from flax import linen as nn
from flax.core import lift
from flax.linen.transforms import lift_direct_transform


def applied_in_scope[Value](module: nn.Module, body: Callable[[Callable], Value], *,
                            writes: bool = True) -> Value:
    """`body(apply)` under one lifted transform of `module` (`flax.core.lift.pack`), `apply(variables, rngs,
    *args, **kwargs)` calling `module` over `variables` (`{"params": ..., ...}`) and the streams `rngs`
    (`row_streams`' row: a key of each stream it holds, none for none) in place of those it holds, at the
    module's own path, where every interceptor, watch and stored path meets its layers as the module's (row
    17115: a layer applied as a model of its own met them at paths no caller named): its output, and the
    collections but `params` the call wrote. Without `writes`, every collection is read-only and a call
    writes none. The module's own collections are left as they were; it runs at its one scope, sharing no
    other module's.

    Each call draws from its streams as a call of its own does, its counters from zero (`Scope.rewound`):
    `lift.pack`'s scopes share one tree of counters, so a call applied again, the program a reverse
    recomputes staged beside its forward's (`spanned._staged`), drew other keys from the same streams than the
    first did, and `nn.map_variables`, which filters the enclosing scope's streams, draws one key for every
    row and token a scan or a vmap holds."""

    def transform(call, scope):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            (group,) = variable_groups
            if len(group) != 1:
                raise ValueError(f"{type(module).__name__} applies at its own scope alone, sharing no other "
                                 "module's")

            def apply(variables: Mapping, rngs: Mapping[str, jax.Array], *args, **kwargs):
                own = scope_fn(((dict(variables),),), ((dict(rngs),),), mutable_filter=writes)
                # Its one scope (a list of the lifted scopes), its counters from zero.
                own = jax.tree.map(lambda scope: scope.rewound(rewind_rngs=True), own)
                out = call(own, *args, **kwargs)
                ((written,),) = repack_fn(own)
                return out, {name: tree for name, tree in written.items() if name != "params"}

            return body(apply), repack_fn(scope_fn(variable_groups, rng_groups))

        return lift.pack(inner, (True,), (writes,), (True,), name="in_scope")(scope)

    return lift_direct_transform(transform, (_called,), module)


def row_streams(module: nn.Module, count: int) -> dict[str, jax.Array]:
    """The streams each of `count` rows a scan applies `module` over draws from (`applied_in_scope`), a row
    each: every stream it holds but its parameters' (its dropout's, a quantizer's stochastic rounding's), a
    key of each split a row each; none where it holds none."""
    held = () if module.scope is None else sorted(name for name in module.scope.rngs if name != "params")
    return {name: jax.random.split(module.make_rng(name), count) for name in held}


def _called(module: nn.Module, *args, **kwargs):
    """`module`'s call, a lifted transform's target (`applied_in_scope`)."""
    return module(*args, **kwargs)
