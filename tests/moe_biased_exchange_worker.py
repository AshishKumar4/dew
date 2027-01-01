"""Pooled GPT OSS updates with real all-to-all traffic between CPU processes."""

import itertools
import json
import sys
import traceback
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import NamedSharding, PartitionSpec as P

from dew.nn.gpt_oss import GptOssMLP
from dew.parity import FACTOR
from dew.training import MeshSpec


def place(value: jax.Array, sharding: NamedSharding) -> jax.Array:
    if value.is_fully_addressable:
        host = np.asarray(value)
        return jax.make_array_from_callback(host.shape, sharding, lambda index: host[index])
    return jax.device_put(value, sharding)


def whole(value: jax.Array) -> np.ndarray:
    """`value` whole on this process in its own dtype: an array over both processes' devices gathered from
    each (`process_allgather`), every process gathering the same arrays in the same order."""
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(value, tiled=True))


def gathered(value: jax.Array) -> np.ndarray:
    """`value` whole on this process (`whole`), float64."""
    return whole(value).astype(np.float64)


def partials_bound(model: GptOssMLP, parameters, x: jax.Array) -> np.ndarray:
    """How far the combined exchange's output may lie from the one-process dispatch's at `parameters` and
    rows `x`, entry by entry (`moe_exchange_worker.partials_rounded_bound`): each shard's sum of a token's
    routes rounded to the rows' dtype for its trip back (`moe._exchange_combined`), where the one-process
    dispatch sums a token's routes wide and rounds once; each route's row and weight the one-process
    layer's on this process's first device, its experts' as its router hands them their rows."""
    from flax import linen as nn
    from moe_exchange_worker import partials_rounded_bound, route_rows

    from dew.nn.gpt_oss import GptOssExperts

    calls = []

    def captured(next_fun, args, kwargs, context):
        if isinstance(context.module, GptOssExperts) and context.method_name == '__call__':
            calls.append(args)
        return next_fun(*args, **kwargs)

    held, rows = jax.tree.map(whole, parameters), whole(x)
    with jax.default_device(jax.local_devices()[0]):
        with nn.intercept_methods(captured):
            model.clone(dispatch='global').apply({'params': held}, rows)
        tokens, weights, ids = calls[0]
        experts = GptOssExperts(model.hidden_size, model.intermediate_size, model.num_local_experts,
                                dtype=model.dtype)
        routed = route_rows(experts, {'params': held['experts']}, tokens, ids)
    return partials_rounded_bound(routed, np.asarray(weights), np.asarray(ids), model.num_local_experts // 2,
                                  jnp.finfo(model.dtype).eps / 2)


def compared(result, reference, truth, moved: np.ndarray | None) -> list[float]:
    """The exchange's training step `result` against the one-process dispatch's `reference`, each leaf
    within 3e-5 of it (`moe_exchange_worker.held_within`); in bf16 (`truth`, the fp32 step's), its loss,
    output and gradients within check 1's factor of the reference's RMS distance from the fp32 step, but
    the first step's loss and output (`moved`, `partials_bound`), within 3e-5 of the reference's beyond what
    the combined exchange's partial sums, rounded for their trip back, move them: a bank's gradient is
    formed and summed in bf16 (`moe.narrowed_before_dispatch`), the exchange's and the one-process
    dispatch's in their own orders, its rounding theirs, and the exchange's partials rounded where the
    dispatch sums a token's routes once. Its bf16 parameters and Adam's moments each step's own gradients'
    (`stepped`), not the reference's: Adam's normalized step turns a rounding's difference in a gradient
    near zero into a whole step of the learning rate."""
    from moe_exchange_worker import held_within

    def tight(ours, theirs, beyond=0.0):
        whole = gathered(theirs)
        return held_within(ours, whole, 3e-5 + 3e-5 * np.abs(whole) + beyond)

    if truth is None:
        return [share for ours, theirs in zip(jax.tree.leaves(result), jax.tree.leaves(reference),
                                              strict=True)
                for share in tight(ours, theirs)]
    shares, held = [], (result[:2], reference[:2], truth[:2])
    if moved is not None:
        # The loss, the mean of the outputs' sines, apart by at most the mean of the outputs' bounds.
        (loss, out), (loss_, out_) = result[0], reference[0]
        shares, held = tight(loss, loss_, float(np.mean(moved))) + tight(out, out_, moved), (
            result[1], reference[1], truth[1])
    for leaf, theirs, exact in zip(*(jax.tree.leaves(each) for each in held), strict=True):
        shares += held_within(leaf, gathered(theirs), FACTOR, gathered(exact))
    return shares


LEARNING_RATE, B1, B2, EPS = 1e-3, 0.9, 0.999, 1e-8
"""The step's Adam (`optax.adam(LEARNING_RATE)`, its decays and epsilon optax's own)."""


def stepped(result, parameters, state) -> list[float]:
    """A step's Adam transition (`result`'s parameters and moments from `parameters` and `state`) against
    the float64 one of its own gradients, whatever dispatch formed them: its count one past the last; each
    moment within six roundings of its dtype of the last one decayed by its gradient; each parameter within
    its one rounding of the last stepped by the bias-corrected moments it holds, that update within ten
    roundings of its dtype and fp32's epsilon over each bias correction (optax forms `1 - decay**count` in
    fp32, whose cancellation leaves that much); so a lost or wrong update is red at every step, the last
    too, whose parameters no later step reads."""
    from moe_exchange_worker import held_within

    (adam, _), moved, gradients = result[3], result[2], result[1][0]
    (before, _) = state
    count = int(gathered(adam.count))
    assert count == int(gathered(before.count)) + 1, (count, gathered(before.count))
    corrected = float(jnp.finfo(jnp.float32).eps) * (1 / (1 - B1**count) + 0.5 / (1 - B2**count))
    shares = []
    for new, old, gradient, mu, last_mu, nu, last_nu in zip(
            *(jax.tree.leaves(tree) for tree in (moved, parameters, gradients, adam.mu, before.mu, adam.nu,
                                                  before.nu)), strict=True):
        unit = float(jnp.finfo(new.dtype).eps) / 2
        g, m0, v0 = gathered(gradient), gathered(last_mu), gathered(last_nu)
        shares += held_within(mu, B1 * m0 + (1 - B1) * g, 6 * unit * (B1 * np.abs(m0) + (1 - B1) * np.abs(g)))
        shares += held_within(nu, B2 * v0 + (1 - B2) * g * g, 6 * unit * (B2 * v0 + (1 - B2) * g * g))
        # The update of the moments the step holds, bias-corrected.
        m, v = gathered(mu) / (1 - B1**count), gathered(nu) / (1 - B2**count)
        update = -LEARNING_RATE * m / (np.sqrt(v) + EPS)
        wanted = gathered(old) + update
        shares += held_within(new, wanted, unit * np.abs(wanted) + (10 * unit + corrected) * np.abs(update))
    return shares


def main() -> None:
    rank, coordinator, output = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    from moe_exchange_worker import held_within
    from moe_support import reference_case, training_shardings, training_step
    from process_support import join_pool

    join_pool(rank, 2, coordinator, output)
    try:
        mesh = MeshSpec(expert=2).build()
        tokens, replicated = NamedSharding(mesh, P('expert')), NamedSharding(mesh, P())
        specs = training_shardings(mesh)
        errors: dict[str, list[float]] = {}
        truths: dict[bool, list] = {}
        for dtype, skewed in itertools.product((jnp.float32, jnp.bfloat16), (False, True)):
            arrays, parameters, reference_gradients = reference_case(skewed)
            x = place(jnp.asarray(arrays['hidden'].reshape(-1, 8), dtype), tokens)
            parameters = jax.tree.map(place, parameters, specs)
            optimizer = optax.adam(LEARNING_RATE)
            state = optimizer.init(parameters)
            state_specs = jax.tree.map(lambda value: replicated if value.ndim == 0 else value.sharding, state)
            state = jax.tree.map(place, state, state_specs)
            outputs = ((replicated, tokens), (specs, tokens), specs, state_specs)
            model = GptOssMLP(8, 12, 4, 2, dtype=dtype)
            moved = None if dtype == jnp.float32 else partials_bound(model, parameters, x)
            baseline = []
            maxima = []
            for dispatch in ('global', 'exchange'):
                step = training_step(model.clone(dispatch=dispatch), optimizer)
                with jax.set_mesh(mesh):
                    compiled = jax.jit(step, out_shardings=outputs)
                    p, s = parameters, state
                    for index in range(3):
                        result = jax.block_until_ready(compiled(p, s, x))
                        assert result[0][1].dtype == dtype
                        maxima += stepped(result, p, s)
                        if dispatch == 'global':
                            baseline.append(result)
                            if dtype == jnp.float32:
                                truths.setdefault(skewed, []).append(result)
                        else:
                            truth = None if dtype == jnp.float32 else truths[skewed][index]
                            maxima += compared(result, baseline[index], truth, moved if index == 0 else None)
                        if index == 0 and dtype == jnp.float32:
                            expected = ((arrays['loss'], arrays['output'].reshape(-1, 8)),
                                        (reference_gradients, arrays['input_grad'].reshape(-1, 8)))
                            for actual, target in zip(jax.tree.leaves(result[:2]),
                                                       jax.tree.leaves(expected), strict=True):
                                whole = np.asarray(target, np.float64)
                                maxima += held_within(actual, whole, 3e-5 + 3e-5 * np.abs(whole))
                        p, s = result[2:]
            errors[f'{jnp.dtype(dtype).name}/{skewed}'] = maxima
        output.write_text(json.dumps({'processes': jax.process_count(), 'errors': errors}))
    except BaseException:
        # Said before the shutdown, which aborts this process while the other waits in a collective.
        traceback.print_exc()
        raise
    finally:
        jax.distributed.shutdown()


if __name__ == '__main__':
    main()
