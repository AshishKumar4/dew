"""A bound module applied at its own scope over variables and streams a caller supplies (Flax's `lift.pack`):
a row of a scanned run's stacked weights (`backbones.spanned`, `backbones.decoder_stack`), a token's own
network (`memory.InContextMemory`). Each call meets the caller's method interceptors and watches at the
module's own path, and draws from its own streams alone. And an unbound model read as its own `apply` binds
it over a store's shapes (`read_over`)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator, Mapping, Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.core import lift
from flax.linen.transforms import lift_direct_transform
from jax.extend import core as jcore

from dew._cache import outside_pricing
from dew.nn.programs import interpreted

_FANNED: contextvars.ContextVar[set[str] | None] = outside_pricing(
    contextvars.ContextVar("dew_fanned_streams", default=None))
"""The streams the calls applied in the innermost fan-out drew from (`fanned_streams`), which no kernel
reads (`_cache.outside_pricing`)."""


def _rewound(lifted):
    """`lifted` rewound to zero RNG counters with every stream in `lifted.rngs` initialized."""
    rewound = lifted.rewound(rewind_rngs=True)
    for name in rewound.rngs:
        rewound.rng_counters.setdefault(name, 0)
    return rewound


def applied_in_scope[Value](module: nn.Module, body: Callable[..., Value], *, writes: bool = True,
                            rows: int | None = None, method: Callable | None = None) -> Value:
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
                    own = jax.tree.map(_rewound, own)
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

        return lift_direct_transform(transform, (_called if method is None else method,), module)

    if rows is None:
        return run(None)
    with fanned_streams(module, rows) as streams:
        return run(streams)


def read_over[Model: nn.Module, Read](model: Model, store: Mapping, read: Callable[[Model], Read]) -> Read:
    """`read` of `model` bound to the shapes of the variables `store`: through its own `apply`, which an
    adapted model runs under its interceptor, so what it reads of its layers is what its forward meets (a run
    split where its adapter's targets differ, `CausalTransformer.scanned_like`), a model within
    it at the path the forward runs it at; of a model already bound, as it is. It comes back as `read` returns
    it: Flax types `apply`'s result as anything or a pair."""
    if model.scope is not None:
        return read(model)
    found: list[Read] = []
    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), store)
    model.apply(shapes, method=lambda bound: found.append(read(bound)))
    (held,) = found
    return held


def staged_scan(scan: Callable, bind: Callable[[jcore.JaxprEqn, list], Sequence]) -> Callable:
    """Flax's `nn.scan` of a function, `scan(module, carry, xs)`, staged before any transformation reads it
    and replayed with each of its own program's equations bound by `bind`, its loop's among them
    (`dew.nn.programs.interpreted`): Flax's own splitting of its streams, counters, broadcast checks, stacking
    of collections and carried cache stand as they are, and `bind` says how the loop runs."""
    def transform(fn, scope, carry, xs):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            def pure(v_groups, r_groups, c_in, xs_in):
                s = scope_fn(v_groups, r_groups)
                out = fn(s, c_in, xs_in)
                return out, repack_fn(s)

            closed, out_shape = jax.make_jaxpr(pure, return_shape=True)(
                variable_groups, rng_groups, carry, xs)
            flat_in = jax.tree.leaves((variable_groups, rng_groups, carry, xs))
            flat_out = interpreted(closed.jaxpr, closed.consts, flat_in, bind)
            return jax.tree.unflatten(jax.tree.structure(out_shape), flat_out)

        return lift.pack(inner, (True,), (True,), (True,), name='staged_scan')(scope)

    def run(module, carry, xs):
        return lift_direct_transform(transform, (scan,), module, carry, xs)

    return run


def split_rng(module: nn.Module, name: str, shape: int | tuple[int, ...]) -> jax.Array:
    """Fold `module`'s RNG stream `name` inside its own mesh before resharding onto an enclosing Explicit
    mesh and splitting to `shape` (rows 17710, 19028)."""
    mesh = jax.sharding.get_abstract_mesh()
    replicated = jax.sharding.PartitionSpec() if mesh.explicit_axes else None
    raw_leaves = jax.tree.leaves(module.scope.rngs[name]) if module.scope is not None else ()
    own_mesh = (jax.typeof(raw_leaves[0]).sharding.mesh
                if raw_leaves and isinstance(raw_leaves[0], jax.Array) else mesh)
    ctx = jax.sharding.use_abstract_mesh(own_mesh) if own_mesh != mesh else contextlib.nullcontext()
    with ctx:
        key = module.make_rng(name)
    if replicated is not None and jax.typeof(key).sharding.mesh != mesh:
        key = jax.sharding.reshard(key, replicated)
    return jax.random.split(key, shape)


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
    streams = {name: split_rng(module, name, shape) for name in held}
    drawn: set[str] = set()
    parent = _FANNED.get()
    token = _FANNED.set(drawn)
    try:
        yield streams
    finally:
        _FANNED.reset(token)
    if parent is not None:
        parent.update(drawn)
    if module.scope is not None:
        # The parameters' draw stands, which no count of draws reads, so an initialization draws as ever.
        for name in streams.keys() - drawn - {"params"}:
            module.scope.rng_counters[name] -= 1


def _reset_counters(scopes) -> None:
    """Give each lifted scope its own fresh zeroed `rng_counters` without mutating outer scopes."""
    for leaf in jax.tree.leaves(scopes):
        leaf.rng_counters = dict.fromkeys(leaf.rngs, 0)


def drawn_streams[Value](module: nn.Module, body: Callable[[nn.Module], Value]) -> frozenset[str]:
    """Non-`params` RNG streams that `body(module)` draws during abstract tracing, without mutating
    `module`'s collections or advancing its RNG counters (row 17710)."""
    scope = module.scope
    if scope is None:
        return frozenset()
    held = sorted(name for name in scope.rngs if name != "params")
    if not held:
        return frozenset()
    drawn: set[str] = set()

    def transform(call, lifted_scope):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            def traced():
                own = scope_fn(variable_groups, rng_groups, mutable_filter=True)
                _reset_counters(own)
                out = call(own)
                for leaf in jax.tree.leaves(own):
                    drawn.update(_drawn_streams(leaf.rng_counters))
                return out

            jax.eval_shape(traced)
            return None, repack_fn(scope_fn(variable_groups, rng_groups))

        return lift.pack(inner, (True,), (False,), (True,), name="probe_draws")(lifted_scope)

    lift_direct_transform(transform, (body,), module)
    return frozenset(drawn - {"params"})


def with_rngs[Value](module: nn.Module, rngs: Mapping[str, jax.Array],
                     body: Callable[..., Value], *args, **kwargs) -> Value:
    """Run `body(module, *args, **kwargs)` with `rngs` replacing non-`params` streams at `module`'s scope,
    preserving per-pass RNG identity across loop drivers without advancing outer counters (row 17710)."""
    if not rngs:
        return body(module, *args, **kwargs)

    def transform(call, lifted_scope, *call_args, **call_kwargs):
        def inner(scope_fn, repack_fn, variable_groups, rng_groups):
            replaced = tuple(tuple({**group, **rngs} for group in groups) for groups in rng_groups)
            own = scope_fn(variable_groups, replaced)
            _reset_counters(own)
            out = call(own, *call_args, **call_kwargs)
            return out, repack_fn(own)

        return lift.pack(inner, (True,), (True,), (True,), name="pass_rngs")(lifted_scope)

    return lift_direct_transform(transform, (body,), module, *args, **kwargs)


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
