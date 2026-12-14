"""Router parity readings, the fixtures the balance tests share (`balanced_decoder`,
`favour_expert_zero` and `uniform_gates`), the two-process expert-exchange launch the MoE tests
share, and the reading of an exchange's lowered operations (`exchange_read`). The routers stay with
their tests: V2's softmax and best-expert group score and V3's sigmoid, two-best group score and bias
differ."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.traverse_util import flatten_dict, unflatten_dict
from process_support import start_process

BALANCED_VOCAB, BALANCED_EXPERTS = 16, 4
"""The token ids and experts of the decoder the balance tests train (`balanced_decoder`)."""


def balanced_decoder(max_seq_len: int, *, layers: int = 2, causal: bool = True):
    """The decoder the expert-balance tests train: `layers` layers of four softmax-routed experts, two a
    token, whose balancing bias is in the routing weights."""
    from dew.nn.backbones.causal_transformer import CausalTransformer

    return CausalTransformer(vocab_size=BALANCED_VOCAB, emb_features=8, num_layers=layers, num_heads=2,
                             mlp_features=16, max_seq_len=max_seq_len, causal=causal, qk_norm=False,
                             mixture={"experts": BALANCED_EXPERTS, "top_k": 2, "bias": True,
                                      "bias_in_weights": True, "score_function": "softmax"})


def favour_expert_zero(variables, amount):
    """`variables` with expert 0's balancing bias raised in every router, so every token favours it."""
    moe = flatten_dict(variables["moe"])
    moe = {path: leaf.at[0].add(amount) if path[-1] == "e_score_correction_bias" else leaf
           for path, leaf in moe.items()}
    return {**variables, "moe": unflatten_dict(moe)}


def uniform_gates(variables):
    """`variables` with every router's gate at zero. Its scores are then the same for every token, so its
    choice is its balancing bias alone, and no mask a microbatch draws can change what it counts."""
    params = flatten_dict(variables["params"])
    params = {path: jnp.zeros_like(leaf) if path[-2:] == ("gate", "kernel") else leaf
              for path, leaf in params.items()}
    return {**variables, "params": unflatten_dict(params)}


def exchange_worker(script, out, processes, process_id, coordinator):
    """One rank of an expert-exchange script, as run_pool's `start`: one CPU
    device, its own session, and the rank, coordinator and report as argv."""
    return start_process(
        [sys.executable, str(script), str(process_id), coordinator, str(out)], devices=1)


def held_within(ours: jax.Array, whole: np.ndarray, allowed, truth: np.ndarray | None = None) -> list[float]:
    """Each local shard of `ours` within `allowed` of the whole reference, entry by entry; given `truth`,
    its RMS distance from the truth within `allowed` times the reference's (check 1 of one draw,
    `dew._accuracy.distance`); each shard's largest error as its share of what it allows, the share an
    exchange worker reports (`assert_exchange_across_processes`, at most 1)."""
    from dew._accuracy import distance

    shares = []
    for shard in ours.addressable_shards:
        mine, theirs = np.asarray(shard.data).astype(np.float64), whole[shard.index]
        if truth is None:
            error, bound = np.abs(mine - theirs), np.broadcast_to(allowed, whole.shape)[shard.index]
        else:
            error, bound = distance(mine, truth[shard.index]), allowed * distance(theirs, truth[shard.index])
        assert np.all(error <= bound), (error, bound)
        shares.append(float(np.max(error / np.maximum(bound, np.finfo(np.float64).tiny), initial=0)))
    return shares


def assert_exchange_across_processes(worker: Path, tmp_path: Path, bound: float) -> None:
    """`worker` (a script beside the tests) run in two real CPU processes (`exchange_worker`):
    each reports two processes, and every error it measured against its one-process reference
    within `bound`."""
    from process_support import run_pool

    for report in run_pool(worker, tmp_path, 2, timeout=120, start=exchange_worker):
        assert report['processes'] == 2
        for errors in report['errors'].values():
            assert max(errors) < bound, errors


def routing_case(tokens: int, experts: int, top_k: int, skewed: bool):
    rng = np.random.default_rng(219)
    x = rng.normal(size=(tokens, 8)).astype(np.float32)
    weights = rng.uniform(0.1, 0.9, size=(tokens, top_k)).astype(np.float32)
    choices = (np.tile(np.arange(top_k), (tokens, 1)) if skewed
               else np.argsort(rng.normal(size=(tokens, experts)), axis=-1)[:, :top_k])
    return x, weights, choices.astype(np.int32)


def objective(module, indices, parameters, x, weights):
    out = module.apply(parameters, x, weights, indices)
    return jnp.sum(jnp.sin(out.astype(jnp.promote_types(out.dtype, jnp.float32)))), out


def reference_case(skewed: bool):
    name = 'exchange_skewed' if skewed else 'exchange_random'
    with np.load(Path(__file__).parent / 'fixtures' / 'gpt_oss' / (name + '.npz')) as fixture:
        arrays = {name: np.asarray(value) for name, value in fixture.items()}

    def parameters(prefix):
        return {'router': {'kernel': jnp.asarray(arrays[prefix + 'router.weight'].T),
                           'bias': jnp.asarray(arrays[prefix + 'router.bias'])},
                'experts': {name.removeprefix(prefix + 'experts.'): jnp.asarray(value)
                            for name, value in arrays.items() if name.startswith(prefix + 'experts.')}}

    return arrays, parameters(''), parameters('grad.')


def training_shardings(mesh):
    from jax.sharding import NamedSharding, PartitionSpec as P
    return {
        'router': {'kernel': NamedSharding(mesh, P('fsdp', 'expert')),
                   'bias': NamedSharding(mesh, P('expert'))},
        'experts': {'gate_up_proj': NamedSharding(mesh, P('expert', None, 'fsdp')),
                    'gate_up_proj_bias': NamedSharding(mesh, P('expert', 'fsdp')),
                    'down_proj': NamedSharding(mesh, P('expert', 'fsdp')),
                    'down_proj_bias': NamedSharding(mesh, P('expert'))}}


def training_step(model, optimizer):
    def objective(parameters, x):
        output = jnp.asarray(model.apply({'params': parameters}, x))
        return jnp.mean(jnp.sin(output.astype(jnp.float32))), output

    def step(parameters, state, x):
        result, gradients = jax.value_and_grad(objective, (0, 1), has_aux=True)(parameters, x)
        updates, state = optimizer.update(gradients[0], state, parameters)
        return result, gradients, optax.apply_updates(parameters, updates), state

    return step


FLOATS = frozenset({"f16", "bf16", "f32", "f64"})
"""The floating element types of a lowered array, as MLIR spells them (`dew.nn.kernels.lowered.typed`)."""


def exchange_read(operation) -> tuple | None:
    """A lowered operation an expert exchange's cliffs are read off (`lowered.read_operations`' reader), its
    arrays read by `dew.nn.kernels.lowered.typed`: a `ragged_all_to_all`, by the updates its offsets cut its
    runs into (`("exchange", updates)`, its third operand's rows), an all-to-all (`("all-to-all",)`), a sort
    by its key's element type (`("sort", key)`), a scatter of float rows by its target's and updates' shapes
    and whether its indices are unique (`("float scatter", target, updates, unique)`: one not unique onto as
    many rows as it scatters is a permutation's atomic adds), and a gather of float rows by its rows' shape
    (`("rows gathered", rows)`); None for any other."""
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import typed

    name = operation.name
    if name == "stablehlo.custom_call":
        target = ir.StringAttr(operation.attributes["call_target_name"]).value
        return ("exchange", typed(operation.operands)[2][0][0]) if target == "ragged_all_to_all" else None
    if name == "stablehlo.all_to_all":
        return ("all-to-all",)
    if name == "stablehlo.sort":
        return "sort", typed(operation.operands)[0][1]
    if name == "stablehlo.scatter":
        (target, kind), *_, (updates, _) = typed(operation.operands)
        unique = ir.BoolAttr(operation.attributes["unique_indices"]).value
        return ("float scatter", target, updates, unique) if kind in FLOATS and len(target) == 2 else None
    if name == "stablehlo.gather":
        ((rows, kind),) = typed(operation.results)
        return ("rows gathered", rows) if kind in FLOATS and len(rows) == 2 else None
    return None
