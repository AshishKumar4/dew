"""A bound module applied at its own scope over variables and streams a caller supplies (Flax's `lift.pack`):
a row of a scanned run's stacked weights (`backbones.spanned`, `backbones.decoder_stack`), a token's own
network (`memory.InContextMemory`). Each call meets the caller's method interceptors and watches at the
module's own path, and draws from its own streams alone."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator, Mapping

import jax
from flax import linen as nn
from flax.core import lift
from flax.linen.transforms import lift_direct_transform

_FANNED: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar("dew_fanned_streams", default=None)
"""The streams the calls applied in the innermost fan-out drew from (`fanned_streams`)."""


def applied_in_scope[Value](module: nn.Module, body: Callable[..., Value], *, writes: bool = True,
                            rows: int | None = None) -> Value:
    """`body(apply)` under one lifted transform of `module` (`flax.core.lift.pack`), `apply(variables, rngs,
    *args, **kwargs)` calling `module` over `variables` (`{"params": ..., ...}`) and the streams `rngs`
    (`fanned_streams`' row: a key of each stream it holds, none for none) in place of those it holds, at the
    module's own path, where every interceptor, watch and stored path meets its layers as the module's (row
    17115: a layer applied as a model of its own met them at paths no caller named): its output, and the
    collections but `params` the call wrote. Without `writes`, every collection is read-only and a call
    writes none. The module's own collections are left as they were; it runs at its one scope, sharing no
    other module's.

    Each call draws from its streams as a call of its own does, its counters from zero (`Scope.rewound`):
    `lift.pack`'s scopes share one tree of counters, so a call applied again, the program a reverse
    recomputes staged beside its forward's (`spanned._staged`), drew other keys from the same streams than the
    first did, and `nn.map_variables`, which filters the enclosing scope's streams, draws one key for every
    row and token a scan or a vmap holds.

    With `rows`, `body(apply, streams)` is handed a key of each stream `module` holds a row each
    (`fanned_streams`), for a scan over its rows to hand each row its own, a stream no call of `apply` drew
    from taken back."""
    def run(streams: dict[str, jax.Array] | None) -> Value:
        def transform(call, scope):
            def inner(scope_fn, repack_fn, variable_groups, rng_groups):
                (group,) = variable_groups
                if len(group) != 1:
                    raise ValueError(f"{type(module).__name__} applies at its own scope alone, sharing no "
                                     "other module's")

                def apply(variables: Mapping, rngs: Mapping[str, jax.Array], *args, **kwargs):
                    own = scope_fn(((dict(variables),),), ((dict(rngs),),), mutable_filter=writes)
                    # Its one scope (a list of the lifted scopes), its counters from zero.
                    own = jax.tree.map(lambda scope: scope.rewound(rewind_rngs=True), own)
                    out = call(own, *args, **kwargs)
                    fanned = _FANNED.get()
                    if fanned is not None:
                        fanned.update(*(_drawn_streams(lifted.rng_counters)
                                        for lifted in jax.tree.leaves(own)))
                    ((written,),) = repack_fn(own)
                    return out, {name: tree for name, tree in written.items() if name != "params"}

                returned = body(apply) if streams is None else body(apply, streams)
                return returned, repack_fn(scope_fn(variable_groups, rng_groups))

            return lift.pack(inner, (True,), (writes,), (True,), name="in_scope")(scope)

        return lift_direct_transform(transform, (_called,), module)

    if rows is None:
        return run(None)
    with fanned_streams(module, rows) as streams:
        return run(streams)


@contextlib.contextmanager
def fanned_streams(module: nn.Module, shape: int | tuple[int, ...], *, parameters: bool = False
                   ) -> Iterator[dict[str, jax.Array]]:
    """A key of each stream `module` holds but its parameters' (its dropout's, a quantizer's stochastic
    rounding's; its parameters' too where `parameters`, an initialization's, which a stream a callee asks for
    and the call lacks falls back to), split to `shape` (a key a row of a scan's rows, `applied_in_scope`'s;
    a key a token and head of an in-context memory's, `memory.InContextMemory`'s), for the calls applied at
    their own scopes within (`applied_in_scope`) to draw from: a stream none of them drew from leaves
    `module`'s counters as they stood, its draw here taken back, so a call none of whose callees draws counts
    as drawing none (`looping._draws`; row 17641: a training step's dropout and stochastic-rounding streams,
    which no layer of it drew from, counted as draws, and a loop's bounded backward window refused them;
    row 17711: an in-context memory's token keys alike). The one fan-out of a module's streams to the calls
    it applies; each call's draws are its own scopes' (`Scope.rewound`), none of them `module`'s."""
    held = () if module.scope is None else sorted(
        name for name in module.scope.rngs if parameters or name != "params")
    streams = {name: jax.random.split(module.make_rng(name), shape) for name in held}
    drawn: set[str] = set()
    token = _FANNED.set(drawn)
    try:
        yield streams
    finally:
        _FANNED.reset(token)
    if module.scope is not None:
        # The parameters' draw stands, which no count of draws reads, so an initialization draws as ever.
        for name in streams.keys() - drawn - {"params"}:
            module.scope.rng_counters[name] -= 1


def _drawn_streams(counters: Mapping) -> set[str]:
    """The streams a scope's counters (`Scope.rng_counters`, a tree beside its children's) show drawn from."""
    drawn: set[str] = set()
    for name, count in counters.items():
        if isinstance(count, Mapping):
            drawn |= _drawn_streams(count)
        elif count:
            drawn.add(name)
    return drawn


def _called(module: nn.Module, *args, **kwargs):
    """`module`'s call, a lifted transform's target (`applied_in_scope`)."""
    return module(*args, **kwargs)
