"""Compare local shards of real-process expert exchange with whole-array routing."""

import functools
import itertools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.sharding import NamedSharding, PartitionSpec as P

from dew._accuracy import distance
from dew.nn.moe import ExpertMLP
from dew.parity import FACTOR
from dew.training import MeshSpec


def main() -> None:
    rank, coordinator, output = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    jax.distributed.initialize(coordinator_address=coordinator, num_processes=2,
                               process_id=rank, local_device_ids=[0], initialization_timeout=30)
    from moe_support import objective, routing_case

    mesh = MeshSpec(expert=2).build()
    split = NamedSharding(mesh, P('expert'))
    replicated = NamedSharding(mesh, P())
    errors: dict[str, list[float]] = {}
    for dtype, activation, skewed in itertools.product(
            (jnp.float32, jnp.bfloat16), ('swiglu', 'geglu_exact'), (False, True)):
        inputs, routing_weights, choices = routing_case(16, 4, 2, skewed)
        model = ExpertMLP(4, 12, 8, dtype=dtype, activation=activation)
        with jax.default_device(jax.local_devices()[0]):
            x = jnp.asarray(inputs, dtype)
            weights, ids = jnp.asarray(routing_weights), jnp.asarray(choices)
            parameters = nn.unbox(model.init(jax.random.key(19), x, weights, ids))
            expected = jax.jit(jax.value_and_grad(functools.partial(objective, model, ids),
                                                (0, 1, 2), has_aux=True))(parameters, x, weights)
            # The same step in fp32 over the same rows: a 16-bit run's experts' gradients' truth.
            wide = ExpertMLP(4, 12, 8, dtype=jnp.float32, activation=activation)
            truth = jax.jit(jax.grad(functools.partial(objective, wide, ids), has_aux=True))(
                parameters, x.astype(jnp.float32), weights)[0]
            parameters_, x_, weights_, ids_ = parameters, x, weights, ids
        parameter_specs = jax.tree.map(lambda _: split, parameters)

        def distribute(value: jax.Array, sharding: NamedSharding) -> jax.Array:
            local = np.asarray(value)
            return jax.make_array_from_callback(local.shape, sharding, lambda index: local[index])

        parameters = jax.tree.map(distribute, parameters, parameter_specs)
        x, weights, ids = (distribute(value, split) for value in (x, weights, ids))
        out_specs = ((replicated, split), (parameter_specs, split, split))
        with jax.set_mesh(mesh):
            def loss(p, x, weights, ids, *, model=model):
                return objective(model.clone(dispatch='exchange'), ids, p, x, weights)
            actual = jax.jit(jax.value_and_grad(loss, (0, 1, 2), has_aux=True),
                             out_shardings=out_specs)(parameters, x, weights, ids)
        assert actual[0][1].dtype == dtype
        maxima = []
        (value, out), (d_parameters, d_x, d_weights) = actual
        (value_, out_), (d_parameters_, d_x_, d_weights_) = expected
        compared = list(zip(jax.tree.leaves((value, out, d_parameters, d_weights, d_x)),
                            jax.tree.leaves((value_, out_, d_parameters_, d_weights_, d_x_)), strict=True))
        truths = jax.tree.leaves(truth)
        narrow = jnp.finfo(dtype).bits < 32
        if narrow:
            # Each token's output apart from the one-process dispatch's by its shards' partial sums
            # rounded on the wire (`partials_rounded_bound`), and the loss, the sum of their sines, by at
            # most the sum of those (each sine's slope within one).
            with jax.default_device(jax.local_devices()[0]):
                rows = route_rows(model, parameters_, x_, ids_)
            partials = partials_rounded_bound(rows, np.asarray(weights_), np.asarray(ids_), 2,
                                              jnp.finfo(dtype).eps / 2)
            # How far the experts' gradients move by the output's cotangent, the cosine of an output its
            # rounded partials move: the fp32 layer's pullback of the cosines' difference from the output an
            # independent reference of the exchange's numerics forms, each shard's partial rounded where
            # the exchange rounds it (`partials_rounded`; no tolerance reads the exchange's output, row
            # 17669).
            with jax.default_device(jax.local_devices()[0]):
                formed = partials_rounded(rows, np.asarray(weights_), np.asarray(ids_), 2, dtype)
                moved = moved_gradients(wide, parameters_, x_, weights_, ids_, out_, formed)
        for at, (ours, theirs) in enumerate(compared):
            whole = np.asarray(theirs).astype(np.float64)
            allowed = 3e-5 + 3e-5 * np.abs(whole)
            if at < 2 and narrow:
                allowed = allowed + (np.sum(partials) if at == 0 else partials)
            if 2 <= at < 2 + len(truths) and jnp.finfo(dtype).bits < 32:
                # An expert's gradient, its matrix read in the rows' dtype, rounded to it where each read
                # forms it: the exchange reads it once a round, the one-process dispatch once
                # (`moe._exchange_shard`).
                # Its RMS distance from the step in fp32 within check 1's factor of the dispatch's, beside
                # what its output's cotangent moved it by (`moved_gradients`).
                maxima += held_within(ours, whole, FACTOR, np.asarray(truths[at - 2]).astype(np.float64),
                                      beside=jax.tree.leaves(moved)[at - 2])
                continue
            if at == len(compared) - 2 and jnp.finfo(dtype).bits < 32:
                # The routes' weights' gradient, each a route's row against its token's cotangent: the
                # exchange's rows rounded to their dtype, the one-process dispatch's products unrounded
                # (`combined.pulled`, no row kept), apart by a rounding of each (`weights_rounded_bound`).
                with jax.default_device(jax.local_devices()[0]):
                    rows = route_rows(model, parameters_, x_, ids_)
                    cotangent = np.asarray(jnp.cos(out_.astype(jnp.float32)).astype(out_.dtype), np.float64)
                allowed = weights_rounded_bound(rows, cotangent, jnp.finfo(dtype).eps / 2, partials)
            if at == len(compared) - 1 and jnp.finfo(dtype).bits < 32:
                # The input's narrow cotangent, its routes rounded on the wire (`routes_rounded_bound`) and
                # the exchange's rows' cotangents rounded, which the one-process dispatch never forms
                # (`weighed_rounded_bound`).
                with jax.default_device(jax.local_devices()[0]):
                    routes = route_cotangents(model, parameters_, x_, weights_, ids_, out_)
                    weighed = weighed_rounded_bound(wide, parameters_, x_, weights_, ids_, out_,
                                                    jnp.finfo(dtype).eps / 2, partials)
                allowed = routes_rounded_bound(routes, jnp.finfo(dtype).eps / 2) + weighed
            maxima += held_within(ours, whole, allowed)
        errors[f'{jnp.dtype(dtype).name}/{activation}/{skewed}'] = maxima
    output.write_text(json.dumps({'processes': jax.process_count(), 'errors': errors}))
    jax.distributed.shutdown()


def held_within(ours: jax.Array, whole: np.ndarray, allowed, truth: np.ndarray | None = None,
                beside=None) -> list[float]:
    """Each local shard of `ours` within `allowed` of the whole reference, entry by entry; given `truth`,
    its RMS distance from the truth within `allowed` times the reference's (check 1 of one draw,
    `dew._accuracy.distance`), and, given `beside`, how far a moved input of it moves it, twice its RMS (the
    truth at the moved input as far from the truth, and slack for the rounding of each); each shard's
    largest error as its share of what it allows, the share an exchange worker reports
    (`moe_support.assert_exchange_across_processes`, at most 1)."""
    shares = []
    for shard in ours.addressable_shards:
        mine, theirs = np.asarray(shard.data).astype(np.float64), whole[shard.index]
        if truth is None:
            error, bound = np.abs(mine - theirs), np.broadcast_to(allowed, whole.shape)[shard.index]
        else:
            error, bound = distance(mine, truth[shard.index]), allowed * distance(theirs, truth[shard.index])
            if beside is not None:
                bound = bound + 2 * distance(np.asarray(beside, np.float64)[shard.index], 0.0)
        assert np.all(error <= bound), (error, bound)
        shares.append(float(np.max(error / np.maximum(bound, np.finfo(np.float64).tiny), initial=0)))
    return shares


def route_cotangents(model, parameters, x, weights, ids, out) -> np.ndarray:
    """Each route's share of the input's cotangent under the objective's (`moe_support.objective`: the
    output's cosine, in its dtype), `[top_k, *x.shape]` float64: the experts' layer of each route alone, at
    the one-process dispatch, pulled back from the one-process output's cotangent."""
    cotangent = jnp.cos(out.astype(jnp.float32)).astype(out.dtype)
    routes = []
    for k in range(ids.shape[-1]):
        def routed(rows, k=k):
            return model.apply(parameters, rows, weights[:, k:k + 1], ids[:, k:k + 1])
        routes.append(np.asarray(jax.vjp(routed, x)[1](cotangent)[0], np.float64))
    return np.stack(routes)


def moved_gradients(wide, parameters, x, weights, ids, out, ours: np.ndarray):
    """How far the experts' gradients move where the output's cotangent, its cosine, is taken at the
    exchange's output `ours` rather than the one-process dispatch's `out`: the fp32 layer's (`wide`) pullback
    of the two cosines' difference to its parameters, each leaf as the parameters' are."""
    _, pullback = jax.vjp(lambda p: wide.apply(p, x.astype(jnp.float32), weights, ids), parameters)
    shift = (np.cos(np.asarray(ours, np.float64)) - np.cos(np.asarray(out, np.float64))).astype(np.float32)
    return jax.tree.map(np.asarray, pullback(jnp.asarray(shift))[0])


def route_rows(model, parameters, x, ids) -> np.ndarray:
    """Each route's row of its expert's output, `[top_k, *out.shape]` float64: the experts' layer of each
    route alone at the one-process dispatch, its weight one."""
    ones = jnp.ones((ids.shape[0], 1), jnp.float32)
    return np.stack([np.asarray(model.apply(parameters, x, ones, ids[:, k:k + 1]), np.float64)
                     for k in range(ids.shape[-1])])


def weights_rounded_bound(rows: np.ndarray, cotangent: np.ndarray, unit: float, moved: np.ndarray
                          ) -> np.ndarray:
    """How far the exchange's routes' weights' gradient may lie from the one-process dispatch's, entry by
    entry (`[tokens, top_k]`): each a route's row against its token's output cotangent, the exchange's row
    rounded to the rows' dtype (`unit`, its unit roundoff, of each term), the one-process dispatch's formed
    from its products unrounded, and a token's cotangent, the cosine of its output, apart by a rounding where
    the two outputs round across one (`unit` again) and by as far as the outputs lie apart (`moved`, the
    output's bound, `partials_rounded_bound`; a cosine's slope within one), beside fp32's sums (`rows`,
    `[top_k, tokens, width]`; `cotangent` and `moved`, `[tokens, width]`)."""
    return np.einsum("ktw,tw->tk", np.abs(rows), 2 * unit * np.abs(cotangent) + moved) + 3e-5


def weighed_rounded_bound(wide, parameters, x, weights, ids, out, unit: float, moved: np.ndarray
                          ) -> np.ndarray:
    """How far the exchange's input cotangent may move from the one-process dispatch's by its rows'
    cotangents rounded, entry by entry (`[tokens, depth]`): each route's row's cotangent, its weight times
    its token's output cotangent, rounded to the rows' dtype (`unit` of each entry) where the exchange forms
    it, the one-process dispatch weighing its products unrounded (`combined.pulled`), reaching the input
    through the magnitude of the route's layer's Jacobian (the fp32 layer's, `wide`, each row its token's):
    the first-order bound, doubled as slack, not proof, for a hidden cotangent's own rounding it may move
    across (counted explicitly, unit times the down matrix's magnitude times it, should that ever bind); and
    the output cotangent, the cosine of an output as far from the one-process dispatch's as `moved` bounds
    (`partials_rounded_bound`, `[tokens, width]`), as far apart as that."""
    cotangent = np.abs(np.asarray(jnp.cos(out.astype(jnp.float32)).astype(out.dtype), np.float64))
    ones = jnp.ones((ids.shape[0], 1), jnp.float32)
    bound = np.zeros(x.shape)
    for k in range(ids.shape[-1]):
        jacobian = np.abs(np.asarray(jax.jacobian(
            lambda rows, k=k: wide.apply(parameters, rows, ones, ids[:, k:k + 1]))(x.astype(jnp.float32)),
            np.float64))
        weighed = np.abs(np.asarray(weights[:, k], np.float64))[:, None] * (2 * unit * cotangent + moved)
        bound += np.einsum("toti,to->ti", jacobian, weighed)
    return bound


def partials_rounded_bound(rows: np.ndarray, weights: np.ndarray, ids: np.ndarray, per_shard: int,
                           unit: float) -> np.ndarray:
    """How far the combined exchange's output may lie from the one-process dispatch's, entry by entry
    (`[tokens, width]`): the exchange sums each token's slots on each shard holding any of them, wide, and
    rounds that partial sum to the rows' dtype as it crosses back (`unit`, its unit roundoff, of the
    partial's magnitude; `moe._exchange_combined`), then sums a token's partials wide and rounds once, where
    the one-process dispatch sums its slots wide and rounds once, so the two are apart by at most `unit` of
    each partial's magnitude and `unit` of the sum's for each side's one rounding of it. `rows`
    (`[top_k, tokens, width]`), each route's row at weight one (`route_rows`), weighed by its `weights`
    (`[tokens, top_k]`) and summed by the shard its expert of `ids` lies on, `per_shard` experts a shard."""
    weighed = rows * np.asarray(weights, np.float64).T[..., None]
    shard = np.asarray(ids).T // per_shard
    partials = np.stack([np.sum(np.where((shard == held)[..., None], weighed, 0.0), axis=0)
                         for held in np.unique(shard)])
    return unit * (np.sum(np.abs(partials), axis=0) + 2 * np.abs(np.sum(partials, axis=0)))


def partials_rounded(rows: np.ndarray, weights: np.ndarray, ids: np.ndarray, per_shard: int, dtype
                     ) -> np.ndarray:
    """The combined exchange's output as it forms it (`moe._exchange_combined`), from the one-process
    dispatch's route rows (`rows`, `[top_k, tokens, width]`, `route_rows`) weighed by their `weights`
    (`[tokens, top_k]`): each shard's sum of a token's routes on it (its experts of `ids`, `per_shard` a
    shard), wide, rounded to `dtype` as it crosses back, and a token's partials summed wide and rounded once:
    an independent reference of the exchange's numerics, each rounding where the exchange takes it."""
    weighed = rows * np.asarray(weights, np.float64).T[..., None]
    shard = np.asarray(ids).T // per_shard

    def rounded(value: np.ndarray) -> np.ndarray:
        return np.asarray(jnp.asarray(value.astype(np.float32), dtype).astype(jnp.float32), np.float64)

    partials = [rounded(np.sum(np.where((shard == held)[..., None], weighed, 0.0), axis=0))
                for held in np.unique(shard)]
    return rounded(np.sum(partials, axis=0))


def routes_rounded_bound(routes: np.ndarray, unit: float) -> np.ndarray:
    """How far the exchange's input cotangent may lie from the one-process dispatch's, entry by entry: the
    exchange rounds each route's cotangent to the rows' dtype as it crosses back (`unit`, its unit roundoff,
    2**-8 for bfloat16, of that route's magnitude), then sums a token's routes wide and rounds once, where
    the one-process dispatch sums them unrounded and rounds once (row 12396), so the two are apart by at
    most `unit` of each route's magnitude (`top_k` roundings, one a route's cotangent on the wire) and
    `unit` of the sum's for each side's one rounding of it (`routes`, `[top_k, *x.shape]`, each route's
    cotangent at the one-process dispatch)."""
    return unit * (np.sum(np.abs(routes), axis=0) + 2 * np.abs(np.sum(routes, axis=0)))


if __name__ == '__main__':
    main()
