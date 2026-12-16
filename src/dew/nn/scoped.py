"""A bound module applied at its own scope over variables and streams a caller supplies (Flax's `lift.pack`):
a row of a scanned run's stacked weights (`backbones.spanned`, `backbones.decoder_stack`), a token's own
network (`memory.InContextMemory`). Each call meets the caller's method interceptors and watches at the
module's own path, and draws from its own streams alone."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping

import jax
from flax import linen as nn
from flax.core import lift
from flax.linen import module as flax_module
from flax.linen.transforms import lift_direct_transform


def applied_in_scope[Value](module: nn.Module, body: Callable[[Callable], Value], *,
                            writes: bool = True) -> Value:
    """`body(apply)` under one lifted transform of `module` (`flax.core.lift.pack`), `apply(variables, rngs,
    *args, **kwargs)` calling `module` over `variables` (`{"params": ..., ...}`) and the streams `rngs`
    (`row_streams`' row: `{"dropout": key}`, none for none) in place of those it holds, at the module's own
    path, where every interceptor, watch and stored path meets its layers as the module's (row 17115: a
    layer applied as a model of its own met them at paths no caller named): its output, and the collections
    but `params` the call wrote. Without `writes`, every collection is read-only and a call writes none. The
    module's own collections are left as they were; it runs at its one scope, sharing no other module's.

    Each call draws from its streams as a call of its own does, its counters from zero (`Scope.rewound`):
    `lift.pack`'s scopes share one tree of counters, so a call applied again, a reverse recomputing its
    forward, drew other keys from the same streams than its first did, and `nn.map_variables`, which filters
    the enclosing scope's streams, draws one key for every row and token a scan or a vmap holds. Each call
    runs under the method interceptors installed where `applied_in_scope` is called (`interceptors`), in
    place of those installed where it runs (`intercepted_by`): a reverse run after their blocks closed
    applies what its forward applied."""
    installed = interceptors()

    def transform(call, scope):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            (group,) = variable_groups
            if len(group) != 1:
                raise ValueError(f"{type(module).__name__} applies at its own scope alone, sharing no other "
                                 "module's")

            def apply(variables: Mapping, rngs: Mapping[str, jax.Array], *args, **kwargs):
                own = scope_fn(((dict(variables),),), ((dict(rngs),),), mutable_filter=writes)
                own = own.rewound(rewind_rngs=True)
                with intercepted_by(installed):
                    out = call(own, *args, **kwargs)
                ((written,),) = repack_fn(own)
                return out, {name: tree for name, tree in written.items() if name != "params"}

            return body(apply), repack_fn(scope_fn(variable_groups, rng_groups))

        return lift.pack(inner, (True,), (writes,), (True,), name="in_scope")(scope)

    return lift_direct_transform(transform, (_called,), module)


def row_streams(module: nn.Module, count: int) -> dict[str, jax.Array]:
    """The streams each of `count` rows a scan applies `module` over draws from (`applied_in_scope`), a row
    each: its dropout key split a row each, none where it holds no dropout stream."""
    if not module.has_rng("dropout"):
        return {}
    return {"dropout": jax.random.split(module.make_rng("dropout"), count)}


def interceptors() -> tuple[Callable, ...]:
    """The Flax method interceptors installed here (`nn.intercept_methods`, Flax's own stack), the innermost
    first, as the stack iterates them."""
    return tuple(flax_module._global_interceptor_stack)


@contextlib.contextmanager
def intercepted_by(installed: tuple[Callable, ...]) -> Iterator[None]:
    """Within the block, Flax's interceptor stack holding `installed` (`interceptors`') in place of what it
    holds, restored after."""
    stack = flax_module._global_interceptor_stack
    if tuple(stack) == installed:
        yield
        return
    held = [stack.pop() for _ in range(len(stack))]
    for interceptor in reversed(installed):
        stack.push(interceptor)
    try:
        yield
    finally:
        for _ in installed:
            stack.pop()
        for interceptor in reversed(held):
            stack.push(interceptor)


def _called(module: nn.Module, *args, **kwargs):
    """`module`'s call, a lifted transform's target (`applied_in_scope`)."""
    return module(*args, **kwargs)
