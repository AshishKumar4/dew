"""Pooled GPT OSS updates with real all-to-all traffic between CPU processes."""

import itertools
import json
import sys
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


def gathered(value: jax.Array) -> np.ndarray:
    """`value` whole on this process, float64: an array over both processes' devices gathered from each
    (`process_allgather`), every process gathering the same arrays in the same order."""
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(value, tiled=True), np.float64)


def compared(result, reference, truth, step: int) -> list[float]:
    """The exchange's training step `result` against the one-process dispatch's `reference`, each leaf
    within 3e-5 of it (`moe_exchange_worker.held_within`); in bf16 (`truth`, the fp32 step's), what the
    experts' gradients reach (their gradients, the parameters and Adam's moments they move, and every leaf
    of a later step, which reads them) within check 1's factor of the reference's RMS distance from the
    fp32 step: a bank's gradient is formed and summed in bf16 (`moe.narrowed_before_dispatch`), the
    exchange's and the one-process dispatch's in their own orders, its rounding theirs."""
    from moe_exchange_worker import held_within

    def tight(ours, theirs):
        whole = gathered(theirs)
        return held_within(ours, whole, 3e-5 + 3e-5 * np.abs(whole))

    if truth is None:
        return [share for ours, theirs in zip(jax.tree.leaves(result), jax.tree.leaves(reference),
                                              strict=True)
                for share in tight(ours, theirs)]
    (forward, (_, input_grad)), moved = result[:2], (result[1][0], *result[2:])
    (forward_, (_, input_grad_)), moved_ = reference[:2], (reference[1][0], *reference[2:])
    pairs = [(moved, moved_, (truth[1][0], *truth[2:]))]
    if step == 0:
        shares = [share for ours, theirs in zip(jax.tree.leaves((forward, input_grad)),
                                                jax.tree.leaves((forward_, input_grad_)), strict=True)
                  for share in tight(ours, theirs)]
    else:
        shares, pairs = [], [(result, reference, truth)]
    for ours, theirs, wanted in pairs:
        for leaf, whole, exact in zip(jax.tree.leaves(ours), jax.tree.leaves(theirs), jax.tree.leaves(wanted),
                                      strict=True):
            shares += held_within(leaf, gathered(whole), FACTOR, gathered(exact))
    return shares


def main() -> None:
    rank, coordinator, output = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    jax.distributed.initialize(coordinator_address=coordinator, num_processes=2,
                               process_id=rank, local_device_ids=[0], initialization_timeout=30)
    from moe_exchange_worker import held_within
    from moe_support import reference_case, training_shardings, training_step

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
            optimizer = optax.adam(1e-3)
            state = optimizer.init(parameters)
            state_specs = jax.tree.map(lambda value: replicated if value.ndim == 0 else value.sharding, state)
            state = jax.tree.map(place, state, state_specs)
            outputs = ((replicated, tokens), (specs, tokens), specs, state_specs)
            model = GptOssMLP(8, 12, 4, 2, dtype=dtype)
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
                        if dispatch == 'global':
                            baseline.append(result)
                            if dtype == jnp.float32:
                                truths.setdefault(skewed, []).append(result)
                        else:
                            truth = None if dtype == jnp.float32 else truths[skewed][index]
                            maxima += compared(result, baseline[index], truth, index)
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
    finally:
        jax.distributed.shutdown()


if __name__ == '__main__':
    main()
