"""Expert exchange against global dispatch and MaxText's capacity mask against a slot loop."""

import contextlib
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from moe_support import assert_exchange_across_processes, objective
from reference_error import as_given, assert_as_exact, assert_computes_the_oracle, equations

from dew.nn.moe import ExpertMLP
from dew.training import MeshSpec

MAXTEXT = Path(__file__).resolve().parent / "fixtures" / "maxtext" / "capacity.npz"

pytestmark = pytest.mark.mesh


@pytest.fixture(scope="module")
def maxtext():
    with np.load(MAXTEXT) as loaded:
        arrays = dict(loaded)
    return arrays, json.loads(arrays.pop("meta").tobytes())["cases"]


def expert_loop(x, weights, indices, kept, parameters):
    """A slot's SwiGLU expert at its weight, summed per token."""
    kernels = parameters["params"]
    gate, up, down = (kernels[name]["kernel"][indices] for name in ("gate_proj", "up_proj", "down_proj"))
    hidden = jax.nn.silu(jnp.einsum("bsm,bskmh->bskh", x, gate)) * jnp.einsum("bsm,bskmh->bskh", x, up)
    slots = jnp.einsum("bskh,bskhm->bskm", hidden, down)
    return jnp.einsum("bskm,bsk->bsm", slots, weights * kept)


CAPACITY_SEEDS = 16


# Every pair of a case, a dispatch and a mesh once (each dispatch over each mesh, each case under each
# dispatch and over each mesh): the three choose apart in the code, and their pairs meet in it.
CAPACITY_CELLS = [("whole-sequences", "global", "expert2-fsdp2"), ("whole-sequences", "exchange", "expert4"),
                  ("short", "global", "expert4"), ("short", "exchange", "expert2-fsdp2"),
                  ("tight", "global", "expert2-fsdp2"), ("tight", "exchange", "expert4")]
CAPACITY_MESHES = {"expert2-fsdp2": MeshSpec(expert=2, fsdp=2), "expert4": MeshSpec(expert=4)}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize(("case", "dispatch", "mesh"), CAPACITY_CELLS,
                         ids=["-".join(cell) for cell in CAPACITY_CELLS])
def test_capacity_drops_compute_maxtexts_experts(maxtext, case, dispatch, mesh):
    """Dropped slots have zero weight gradient. Kept slots agree with a masked dropless layer."""
    arrays, cases = maxtext
    shape = cases[case]
    indices, weights = arrays[f"{case}/indices"], arrays[f"{case}/weights"]
    kept = np.take_along_axis(arrays[f"{case}/dispatch"].any(-1), indices, axis=-1)
    dropless = ExpertMLP(shape["experts"], 12, 8)
    names = ["output", "down", "gate", "up", "tokens", "weights"]

    def compiled(loss):
        """The output and gradients of `loss` as host leaves, one program for every draw."""
        step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2), has_aux=True))

        def run(parameters, x, given):
            (_, output), grads = step(parameters, x, given)
            return [np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))]
        return run

    def through(module):
        return compiled(functools.partial(objective, module, jnp.asarray(indices)))

    def loop(parameters, tokens, given):
        out = expert_loop(tokens, given, indices, kept, parameters)
        return jnp.sum(jnp.sin(out)), out

    def held(leaves):
        """The leaves check 1 reads, the weights' gradient at the slots kept."""
        return {name: leaf[kept] if name == "weights" else leaf
                for name, leaf in zip(names, leaves, strict=True)}

    initialized = jax.jit(dropless.init)

    def draw(seed):
        rng = np.random.default_rng([29, seed])
        x = rng.normal(size=(shape["batch"], shape["length"], 8)).astype(np.float32)
        return nn.unbox(initialized(jax.random.key(seed), x, weights, indices)), x

    layer = dropless.clone(dispatch=dispatch, capacity_factor=shape["factor"])
    whole, exchanged, wide, looped = (through(dropless), through(layer),
                                      through(dropless.clone(dtype=jnp.float64)), compiled(loop))

    def reference(parameters, x):
        return held(whole(parameters, x, np.where(kept, weights, 0).astype(np.float32)))

    def widened(parameters, x):
        return jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf), jnp.float64), (parameters, x))

    def twin(parameters, x):
        with jax.enable_x64(new_val=True):
            return held(wide(*widened(parameters, x), np.where(kept, weights, 0).astype(np.float64)))

    def truth(parameters, x):
        with jax.enable_x64(new_val=True):
            return held(looped(*widened(parameters, x), jnp.asarray(weights, jnp.float64)))

    spec = CAPACITY_MESHES[mesh]
    mesh = spec.build(jax.devices()[:4])
    if spec.fsdp > 1 and (shape["batch"] % mesh.size == 0 or dispatch == "exchange"):
        # The forward sends bf16 operands, the exchange's rows padded to the mesh before they split. The
        # gather's tangent carries fp32 master directions. An exchange over every device, its experts split
        # over the expert axis and fsdp together (`expert_routes.expert_axes`), gathers none of its banks
        # (rows 16442, 16509).
        params, values = draw(0)
        with jax.set_mesh(mesh):
            graph = jax.make_jaxpr(layer.clone(dtype=jnp.bfloat16).apply)(params, values, weights, indices)
        moves = {eq.invars[0].aval.dtype for eq in equations(graph)
                 if eq.primitive is jax.lax.all_gather_p and eq.invars[0].aval.ndim == 3}
        everywhere = dispatch == "exchange" and shape["experts"] % mesh.size == 0
        assert moves == (set() if everywhere else {jnp.dtype(jnp.bfloat16)})

    def dropping(parameters, x):
        with jax.set_mesh(mesh):
            leaves = exchanged(parameters, x, weights)
        np.testing.assert_array_equal(np.where(kept, 0, leaves[-1]), 0)
        return held(leaves)

    first, wanted = twin(*draw(0)), truth(*draw(0))
    for name in names:
        assert_computes_the_oracle(first[name], wanted[name], f"{case} {name}",
                                   roundings=8 + 12 + shape["top_k"] + shape["batch"] * shape["length"])
    assert_as_exact(as_given(dropping), as_given(reference), draw,
                    f"{case} {dispatch} capacity drops over {spec}",
                    seeds=CAPACITY_SEEDS, truth_fn=as_given(truth))


def test_exchange_collectives_work_across_two_real_processes(tmp_path):
    assert_exchange_across_processes(Path(__file__).with_name('moe_exchange_worker.py'), tmp_path, 1.0)




def _exchange_mesh():
    """Four devices on an Explicit expert axis, a shard's experts on each."""
    return jax.make_mesh((4,), ("expert",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:4])


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("pieces", [1, 2])
@pytest.mark.parametrize("routing", ["balanced", "skewed"])
def test_an_exchange_and_its_reverse_move_each_row_as_the_ragged_collective_does(routing, pieces):
    """The CPU's whole block per peer and the GPU's runs agree with JAX's ragged all-to-all
    and its transpose. Some runs are empty, others land in two groups by expert and sender."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.expert_exchange import Runs, _exchanged
    from dew.nn.kernels import generation

    table = (np.full((4, 4), 3) if routing == "balanced"
             else np.array([[7, 0, 1, 0], [5, 2, 0, 0], [6, 0, 0, 1], [1, 0, 0, 0]]))
    share, width = int(table.max()), 8
    mesh = _exchange_mesh()

    def moved(operand, exchange):
        def shard(operand):
            me = jax.lax.axis_index("expert")
            sizes = jnp.asarray(table, jnp.int32)
            starts = jnp.cumsum(sizes, axis=1) - sizes
            first = sizes // 2 if pieces == 2 else sizes
            # Each piece's rows `[sender, receiver]`, where it starts in its sender's run, and where it lands:
            # after the earlier pieces' groups and the piece's earlier senders.
            parts, within = [first, sizes - first][:pieces], [jnp.zeros_like(sizes), first][:pieces]
            groups = [part.sum(0) for part in parts]
            landing = [sum(groups[:index], jnp.zeros(4, jnp.int32))[None] + jnp.cumsum(part, axis=0) - part
                       for index, part in enumerate(parts)]

            def runs(*arrays):
                return Runs(*(jnp.stack(each, axis=1).ravel() for each in arrays))

            sent = runs([starts[me] + offset[me] for offset in within], [part[me] for part in parts],
                        [place[me] for place in landing])
            received = runs([place[:, me] for place in landing], [part[:, me] for part in parts],
                            [starts[:, me] + offset[:, me] for offset in within])
            return exchange(operand, jnp.zeros((4 * share, width), operand.dtype), sent, received)

        return jax.shard_map(shard, mesh=mesh, in_specs=P("expert"), out_specs=P("expert"))(operand)

    def whole(operand, output, sent, received):
        return jax.lax.ragged_all_to_all(operand, output, *sent, received.sizes, axis_name="expert")

    rows = jax.sharding.NamedSharding(mesh, P("expert"))
    operand = jax.device_put(jax.random.normal(jax.random.key(0), (4 * 4 * share, width)), rows)
    cotangent = jax.device_put(jax.random.normal(jax.random.key(1), (4 * 4 * share, width)), rows)
    expected, expected_vjp = jax.vjp(functools.partial(moved, exchange=whole), operand)
    wanted, = expected_vjp(cotangent)
    exchange = functools.partial(_exchanged, axes=("expert",))
    for target in (None, "sm90"):
        with generation.assumed(target):
            landed, pull = jax.vjp(functools.partial(moved, exchange=exchange), operand)
            returned, = pull(cotangent)
        np.testing.assert_array_equal(landed, expected)
        np.testing.assert_array_equal(returned, wanted)


EXCHANGE_ROUTINGS = {
    # Eight slots a device, two a shard but device 0's three to shard 1 (and one to shard 3): a token past
    # the balanced share, a second round.
    "a token past": ([[0, 0, 1, 1, 1, 2, 2, 3], [0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 3, 3],
                      [0, 0, 1, 1, 2, 2, 3, 3]], 2),
    # Each device's runs of four, one, one and two: the second round starts past the short runs' ends.
    "short runs": ([[0, 0, 0, 0, 1, 2, 3, 3]] * 4, 2),
}


def _exchange_project(calls: list | None = None):
    """A projection of an exchange's rows (`moe._exchange_shard`'s `project`): each shard's one expert, its
    local id 0, scales its rows by its scale; each call noted in `calls` where given."""
    def project(rows, sizes, ids, scales):
        if calls is not None:
            jax.debug.callback(lambda: calls.append(1))
        return rows * scales[0], ()

    return project


def _squares_summed(mapped):
    """A step's loss over an exchange's mapped call (`mapped(x, indices, scales, weights)`): its output's
    squares summed in fp32."""
    def loss(x, indices, scales, weights):
        out = mapped(x, indices, scales, weights).astype(jnp.float32)
        return jnp.sum(out * out)

    return loss


def _exchange_shard_of(project):
    """`moe._exchange_shard` of four experts over four shards projected by `project`: its projected rows."""
    from dew.nn.moe import _exchange_shard

    def shard(x, indices, scales, weights):
        return _exchange_shard(project, x, indices, scales, weights, num_experts=4, axes=("expert",),
                               output_dtype=x.dtype, capacity=None)[0]

    return shard


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("dispatch", ["exchange", "global"])
def test_a_dispatchs_tokens_sum_their_slots_after_an_initial_term_placed_apart(dispatch):
    """An expert dispatch on an Explicit expert axis, its tokens' rows split over it, summing each token's
    slots after an initial term (`ExpertMLP`'s `initial`, a mixture's shared experts' output), the term and
    the routing's weights and indices values the call closes over, typed on no mesh: each token's output is
    its initial term plus its routes', exactly (small integers through a squared ReLU), each operand placed
    where the dispatch reads it (`sharding.resharded_as`), where an exchange's sum met the term replicated
    beside the landed slots and the global dispatch's map refused an operand off the mesh."""
    from jax.sharding import PartitionSpec as P

    mesh = _exchange_mesh()
    layer = ExpertMLP(4, 8, 8, activation="relu2", dispatch=dispatch, dtype=jnp.float32)
    rng = np.random.default_rng(17012)
    x, initial = (jnp.asarray(rng.integers(-2, 3, (16, 8)), jnp.float32) for _ in range(2))
    indices = jnp.asarray(rng.integers(0, 4, (16, 2)), jnp.int32)
    weights = jnp.asarray(rng.integers(1, 3, (16, 2)), jnp.float32)
    shapes = nn.unbox(layer.init(jax.random.key(0), x, weights, indices))
    params = jax.tree.map(lambda leaf: jnp.asarray(rng.integers(-1, 2, leaf.shape), leaf.dtype), shapes)
    # The tokens' rows and the experts' banks split over the expert axis, each shard its own experts'.
    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    with jax.set_mesh(mesh):
        split = [jax.device_put(value, placed) for value in (x, weights, indices)]
        banks = jax.device_put(params, placed)
        alone = jax.jit(layer.apply)(banks, *split)
        started = jax.jit(lambda banks, x: layer.apply(banks, x, weights, indices, initial=initial))(
            banks, split[0])
    np.testing.assert_array_equal(np.asarray(started), np.asarray(alone) + np.asarray(initial))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("started", [True, False], ids=["its shared experts' term", "no initial term"])
def test_an_exchange_whose_capacity_keeps_no_slot_returns_each_tokens_initial_term(started):
    """An expert layer's exchange over four devices of eight sequences of one token each, split over the
    devices, each token routed to two of 64 experts at a capacity factor of a half, whose queues keep no slot
    (`moe.capacity_positions`: a half of a share of one, truncated): each token's output its initial term (a
    mixture's shared experts'), or zero, as wide as its projections' rows and placed where the same layer's
    output keeping every slot lies, and the step's gradients of the tokens and the experts none, the initial
    term's its cotangent's (row 17671: an exchange of no admitted slot divided its rows by its empty share;
    its review: its zeros were placed on no device's rows)."""
    from jax.sharding import PartitionSpec as P

    mesh = _exchange_mesh()
    layer = ExpertMLP(64, 8, 8, dispatch="exchange", capacity_factor=0.5, dtype=jnp.float32)
    rng = np.random.default_rng(17671)
    x, initial = (jnp.asarray(rng.normal(size=(8, 1, 8)), jnp.float32) for _ in range(2))
    weights = jnp.full((8, 1, 2), 0.5, jnp.float32)
    indices = jnp.asarray(rng.permutation(64)[:16].reshape(8, 1, 2), jnp.int32)
    params = nn.unbox(layer.init(jax.random.key(0), x, weights, indices))
    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    with jax.set_mesh(mesh):
        x, weights, indices, initial = (jax.device_put(value, placed)
                                        for value in (x, weights, indices, initial))
        banks = jax.device_put(params, placed)
        start = initial if started else None

        def loss(banks, x, start):
            return jnp.sum(layer.apply(banks, x, weights, indices, initial=start))

        out = jax.jit(lambda banks, x, start: layer.apply(banks, x, weights, indices, initial=start))(
            banks, x, start)
        kept = jax.jit(lambda banks, x, start: layer.clone(capacity_factor=None).apply(
            banks, x, weights, indices, initial=start))(banks, x, start)
        d_banks, d_x, d_start = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(banks, x, start)
    assert out.sharding.spec == kept.sharding.spec, (out.sharding.spec, kept.sharding.spec)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(initial) if started else np.zeros((8, 1, 8)))
    untouched = [np.any(np.asarray(leaf)) for leaf in jax.tree.leaves((d_banks, d_x))]
    assert untouched and not any(untouched), "no slot reads the tokens or the experts"
    if started:
        np.testing.assert_array_equal(np.asarray(d_start), np.ones((8, 1, 8)))
    else:
        # Row 17826: Explicit sequence-split capacity_positions and ExpertMLP(capacity_factor=...) compute
        # exact per-sequence queue positions via shard prefixes without gathering full index tensors.
        from dew.nn.moe import capacity_positions

        with jax.enable_x64(new_val=True):
            seq_rng = np.random.default_rng(17826)
            seq_x = jnp.asarray(seq_rng.normal(size=(2, 16, 8)), jnp.float64)
            seq_w = jnp.asarray(seq_rng.uniform(0.2, 0.8, size=(2, 16, 2)), jnp.float64)
            seq_ids = jnp.asarray(seq_rng.integers(0, 8, size=(2, 16, 2)), jnp.int32)
            ref_pos, ref_cap = capacity_positions(seq_ids, 8, 1.0)
            seq_layer = ExpertMLP(8, 12, 8, dispatch="global", capacity_factor=1.0, dtype=jnp.float64)
            seq_params = jax.tree.map(
                lambda a: a.astype(jnp.float64),
                nn.unbox(seq_layer.init(jax.random.key(17826), seq_x, seq_w, seq_ids)))
            _, (ref_dp, ref_dx) = jax.value_and_grad(
                lambda p, t: jnp.sum(seq_layer.apply(p, t, seq_w, seq_ids)), argnums=(0, 1))(
                seq_params, seq_x)
            ref_y = seq_layer.apply(seq_params, seq_x, seq_w, seq_ids)
            cases = (
                (MeshSpec(sequence=2, expert=2, explicit=("sequence", "expert")), P(None, "sequence", None),
                 P("expert", None, None), ("global", "exchange")),
                (MeshSpec(fsdp=2, sequence=2, explicit=("fsdp", "sequence")), P("fsdp", "sequence", None),
                 P(), ("global",)),
            )
            for spec_cfg, row_spec, bank_spec, dispatches in cases:
                smesh = spec_cfg.build(jax.devices()[:4])
                row_sh = jax.sharding.NamedSharding(smesh, row_spec)
                bank_sh = jax.sharding.NamedSharding(smesh, bank_spec)
                sh_ids = jax.device_put(seq_ids, row_sh)
                # Meshless Explicit call outside set_mesh must also preserve sharding and match unsharded.
                got_pos, got_cap = jax.jit(lambda ids: capacity_positions(ids, 8, 1.0))(sh_ids)
                assert got_cap == ref_cap and got_pos.sharding.spec == row_spec, (got_cap, got_pos.sharding)
                np.testing.assert_array_equal(np.asarray(got_pos), np.asarray(ref_pos))
                sh_x = jax.device_put(seq_x, row_sh)
                sh_w = jax.device_put(seq_w, row_sh)
                sh_p = jax.device_put(seq_params, bank_sh)
                for disp in dispatches:
                    sh_layer = seq_layer.clone(dispatch=disp)
                    with jax.set_mesh(smesh):
                        out_sh = jax.jit(
                            lambda p, t, layer=sh_layer, w=sh_w, ids=sh_ids: layer.apply(p, t, w, ids))(
                            sh_p, sh_x)
                        _, (dp_sh, dx_sh) = jax.jit(jax.value_and_grad(
                            lambda p, t, layer=sh_layer, w=sh_w, ids=sh_ids: jnp.sum(
                                layer.apply(p, t, w, ids)),
                            argnums=(0, 1)))(sh_p, sh_x)
                    assert_computes_the_oracle(np.asarray(out_sh), np.asarray(ref_y),
                                               f"{spec_cfg} {disp} out", roundings=64)
                    assert_computes_the_oracle(np.asarray(dx_sh), np.asarray(ref_dx),
                                               f"{spec_cfg} {disp} dx", roundings=64)
                    for got_g, want_g in zip(jax.tree.leaves(dp_sh), jax.tree.leaves(ref_dp), strict=True):
                        assert_computes_the_oracle(np.asarray(got_g), np.asarray(want_g),
                                                   f"{spec_cfg} {disp} dp", roundings=64)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("routing", sorted(EXCHANGE_ROUTINGS))
def test_an_exchange_takes_the_rounds_its_routing_needs_and_lands_every_slot(routing):
    """A routing whose run from one device to one shard is a token past the balanced share (its slots over the
    shards, `exchange_share`) takes a second round of exchanges and projections; one whose runs outlast a
    round takes a second, each shorter run's update in it starting at that run's end. Every slot lands where
    the per-slot projection puts it, and the rounds' gradients of the tokens, the experts' scales and the
    routing weights are the per-slot projection's, exactly (small integers, whose float32 sums are exact in
    any order): each round's exchange reversed over its own runs (`expert_exchange._exchanged`), each
    reordering by its inverse's gather (`moe._permute`)."""
    from jax.sharding import PartitionSpec as P

    mesh = _exchange_mesh()
    experts, rounds = EXCHANGE_ROUTINGS[routing]
    calls = []
    rng = np.random.default_rng(16616)
    x, scales, weights, cotangent = (jnp.asarray(rng.integers(-3, 4, shape), jnp.float32)
                                     for shape in ((32, 8), (4,), (32, 1), (32, 1, 8)))
    indices = jnp.asarray(np.asarray(experts, np.int32).reshape(32, 1))
    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    mapped = jax.jit(jax.shard_map(_exchange_shard_of(_exchange_project(calls)), mesh=mesh,
                                   in_specs=P("expert"), out_specs=P("expert")))
    given = [jax.device_put(value, placed) for value in (x, indices, scales, weights)]
    out = mapped(*given)
    jax.effects_barrier()
    assert len(calls) == 4 * rounds, len(calls)

    def per_slot(x, scales, weights):
        return x[:, None] * weights[..., None] * scales[indices][..., None]

    np.testing.assert_array_equal(np.asarray(out), np.asarray(per_slot(x, scales, weights)))
    _, pulled = jax.vjp(lambda x, scales, weights: mapped(x, given[1], scales, weights),
                        given[0], given[2], given[3])
    _, oracle = jax.vjp(per_slot, x, scales, weights)
    for name, got, want in zip(("tokens", "scales", "weights"), pulled(jax.device_put(cotangent, placed)),
                               oracle(cotangent), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=name)


SHARED_SHARDS = [[0, 1], [0, 2], [2, 3], [4, 7], [6, 7], [1, 5], [3, 6], [4, 5]]
"""Eight tokens a device, two slots each of eight experts over four shards: a token's two on one shard
(reaching it once) or on two."""

COMBINED_ROUTINGS = {
    # Every device's slots `SHARED_SHARDS`: one round.
    "shared shards": (SHARED_SHARDS, SHARED_SHARDS, 1),
    # Device 0's every slot on shard 1: sixteen slots past a balanced share of four, four rounds of slots
    # over the eight tokens its rows reach shard 1 with once.
    "skewed": ([[2, 3]] * 8, SHARED_SHARDS, 4),
    # Three slots a token, device 0's a recorded route naming expert 0 twice, its three slots on shard 0 of
    # its two experts: twenty-four slots past a balanced share of six, four rounds of two tokens each.
    "repeated": ([[0, 1, 0]] * 8,
                 [[0, 2, 4], [1, 3, 5], [2, 4, 6], [3, 5, 7], [0, 4, 7], [1, 2, 6], [3, 4, 5], [0, 6, 7]], 4),
}


def _exchanged_beside_global(mesh, rows_spec, rules, shape):
    """A combined exchange (`ExpertMLP`'s, its slots summed by their weights) of float64 tokens of `shape`
    placed as `rows_spec` on `mesh` under the rule table `rules` (a layout's, `bound_rules`; None, the
    default's), its banks split over the experts: each of its loss and gradients of the tokens and the
    experts beside the global dispatch's on one device, its output as it lies beside the global dispatch's on
    the mesh, and its forward's program."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.mesh import bound_rules

    rng = np.random.default_rng(19573)
    x = jnp.asarray(rng.normal(size=shape), jnp.float64)
    weights = jnp.asarray(rng.uniform(0.2, 0.8, size=(*shape[:-1], 2)), jnp.float64)
    indices = jnp.asarray(rng.integers(0, 8, size=(*shape[:-1], 2)), jnp.int32)
    layer = ExpertMLP(8, 12, 8, dispatch="global", dtype=jnp.float64)
    params = jax.tree.map(lambda leaf: leaf.astype(jnp.float64),
                          nn.unbox(layer.init(jax.random.key(19573), x, weights, indices)))

    def stepped(layer, weights, indices):
        return jax.jit(jax.value_and_grad(lambda p, t: jnp.sum(layer.apply(p, t, weights, indices)),
                                          argnums=(0, 1)))

    wanted, (wanted_params, wanted_x) = stepped(layer, weights, indices)(params, x)
    exchanged = layer.clone(dispatch="exchange")
    with jax.set_mesh(mesh), (contextlib.nullcontext() if rules is None else bound_rules(rules)):
        placed = [jax.device_put(value, NamedSharding(mesh, rows_spec)) for value in (x, weights, indices)]
        banks = jax.device_put(params, NamedSharding(mesh, P("expert", None, None)))
        got, (got_params, got_x) = stepped(exchanged, *placed[1:])(banks, placed[0])
        output, laid = (jax.jit(lambda banks, x, each=each: each.apply(banks, x, *placed[1:]))(
            banks, placed[0]) for each in (exchanged, layer))
        program = jax.make_jaxpr(lambda banks, x: exchanged.apply(banks, x, *placed[1:]))(banks, placed[0])
    pairs = [(got, wanted, "the loss"), (got_x, wanted_x, "the tokens' gradient"),
             *((found, want, "an expert's gradient") for found, want in
               zip(jax.tree.leaves(got_params), jax.tree.leaves(wanted_params), strict=True))]
    return pairs, (output, laid), program


def _activations_whole():
    """A layout's rule table keeping the activations whole, the rest the default's."""
    from dew.mesh import DEFAULT_RULES

    activations = ("activation_batch", "activation_length")
    return (*((name, None) for name in activations),
            *(rule for rule in DEFAULT_RULES if rule[0] not in activations))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "auto"])
@pytest.mark.parametrize("whole", [False, True], ids=["activations split", "activations whole"])
def test_a_combined_exchange_beside_an_axis_of_one_device_computes_the_global_dispatch(whole, explicit):
    """A combined exchange on a mesh whose sequence axis is one device wide beside two expert shards
    (`MeshSpec(sequence=1, expert=2)`, both axes Explicit or both Auto), its tokens placed on that axis
    though it splits nothing, under the default rules or a layout keeping the activations whole (`whole`)
    beside the experts split: its loss and gradients of the tokens and the experts those of the global
    dispatch on one device, in float64, and where the activations are whole its output whole on every
    device as the layout places it (row 19573: an Explicit map left the axis to its context, and its pairs'
    `jnp.where` met the tokens' `P('sequence', None)` beside its own `P(None, None)`, a ShardingTypeError;
    its review: activations kept whole left the map no axis, its banks' specs stripped of the experts' and
    refused, then its output left split over the experts on an Auto mesh)."""
    from jax.sharding import PartitionSpec as P

    mesh = MeshSpec(sequence=1, expert=2, explicit=("sequence", "expert") if explicit else ()).build(
        jax.devices()[:2])
    with jax.enable_x64(new_val=True):
        pairs, (output, _), _ = _exchanged_beside_global(mesh, P(None, "sequence", None),
                                                          _activations_whole() if whole else None, (2, 16, 8))
        for found, want, label in pairs:
            assert_computes_the_oracle(np.asarray(found), np.asarray(want), label, roundings=64)
    assert not whole or output.sharding.is_fully_replicated, output.sharding


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("explicit", ["expert", "data"])
@pytest.mark.parametrize(("batch", "rows"), [(2, 4), (3, 4), (5, 8)])
def test_a_spread_exchange_on_a_mixed_mesh_pads_once_and_lies_as_its_layout_places_its_tokens(
        explicit, batch, rows):
    """A combined exchange on a mixed mesh of four devices, its data and expert axes two each and one of them
    Explicit, the other Auto, under a layout placing the batch on the data axis and the length whole: its
    rows spread over the expert axis too, laid out at once from the batch's rows to the `rows` both splits
    take (`expert_exchange.exchanged_rows`: an odd batch of three as an even one of two, five as eight, each
    shard's four), no extent between; its loss and gradients the global dispatch's in float64, and its output
    placed as the layout places the unpadded tokens, an odd batch's whole (row 19573's review: the Auto axis
    went into the Explicit reshard, which refuses one; the rows padded to the batch's split, then again; the
    output placed on the Explicit data axis as the padded rows were, which three rows do not divide)."""
    from jax.sharding import PartitionSpec as P

    from dew.mesh import DEFAULT_RULES

    rules = (("activation_batch", "data"), ("activation_length", None),
             *(rule for rule in DEFAULT_RULES if rule[0] not in ("activation_batch", "activation_length")))
    mesh = MeshSpec(expert=2, explicit=(explicit,)).build(jax.devices()[:4])
    with jax.enable_x64(new_val=True):
        pairs, (output, laid), program = _exchanged_beside_global(
            mesh, P("data", None, None) if batch % 2 == 0 else P(), rules, (batch, 16, 8))
        for found, want, label in pairs:
            assert_computes_the_oracle(np.asarray(found), np.asarray(want), label, roundings=64)
    maps = [equation for equation in equations(program.jaxpr) if equation.primitive.name == "shard_map"]
    # The tokens', their routes' and their weights' rows, each `[rows, 16, ...]` as the map takes them.
    taken = {var.aval.shape[0] for equation in maps for var in equation.invars
             if var.aval.ndim == 3 and var.aval.shape[1] == 16}
    assert maps and taken == {rows}, taken
    # Outside the map, those rows are the batch's or the map's alone: no extent of a padding between.
    outside = {var.aval.shape[0] for equation in equations(
        program.jaxpr, skip=lambda equation: equation.primitive.name == "shard_map")
        for var in equation.outvars if var.aval.ndim == 3 and var.aval.shape[1] == 16}
    assert outside <= {batch, rows}, outside
    # Its output lies as the global dispatch's on the mesh does, the layout's placement of the tokens.
    assert output.sharding.is_equivalent_to(laid.sharding, 3), (output.sharding, laid.sharding)


@pytest.mark.mesh(devices=8)
def test_an_odd_batch_the_rules_place_on_another_axis_than_its_padded_rows_lies_as_they_place_it():
    """A combined exchange on six devices (`MeshSpec(expert=2, explicit=("data",))`, its Explicit data axis
    three, its Auto expert axis two) under a layout placing the batch on the expert axis, else the data axis,
    the length whole: a batch of three, which the expert axis does not divide, the rules place on the data
    axis, and its rows padded to four, which the data axis does not divide, on the expert axis, the map's
    four; its loss and gradients the global dispatch's in float64 and its output placed on the data axis as
    the global dispatch's lies (row 19573's review: the output placed on the data axis while it held the
    four padded rows)."""
    from jax.sharding import PartitionSpec as P

    from dew.mesh import DEFAULT_RULES

    rules = (("activation_batch", "expert"), ("activation_batch", "data"), ("activation_length", None),
             *(rule for rule in DEFAULT_RULES if rule[0] not in ("activation_batch", "activation_length")))
    mesh = MeshSpec(expert=2, explicit=("data",)).build(jax.devices()[:6])  # Its data axis three.
    with jax.enable_x64(new_val=True):
        pairs, (output, laid), program = _exchanged_beside_global(mesh, P(), rules, (3, 16, 8))
        for found, want, label in pairs:
            assert_computes_the_oracle(np.asarray(found), np.asarray(want), label, roundings=64)
    maps = [equation for equation in equations(program.jaxpr) if equation.primitive.name == "shard_map"]
    taken = {var.aval.shape[0] for equation in maps for var in equation.invars
             if var.aval.ndim == 3 and var.aval.shape[1] == 16}
    assert maps and taken == {4}, taken
    assert output.sharding.is_equivalent_to(laid.sharding, 3), (output.sharding, laid.sharding)


@pytest.mark.mesh(devices=4)
def test_an_exchange_whose_tokens_split_over_its_axis_by_their_length_pads_no_row():
    """One long row a layout splits over the experts' axis by its length (activation_length on the expert
    axis, the batch whole) over `MeshSpec(expert=4)`: its tokens already split over the exchange's axis, the
    exchange's map takes that one row as it is, padding none, and computes the global dispatch's loss and
    gradients in float64 (row 19573's review: an exchange padded every exchange axis onto the batch, one row
    to four, three of them synthetic)."""
    from jax.sharding import PartitionSpec as P

    from dew.mesh import DEFAULT_RULES

    rules = (("activation_batch", None), ("activation_length", "expert"),
             *(rule for rule in DEFAULT_RULES if rule[0] not in ("activation_batch", "activation_length")))
    mesh = MeshSpec(expert=4).build(jax.devices()[:4])
    with jax.enable_x64(new_val=True):
        pairs, _, program = _exchanged_beside_global(mesh, P(None, "expert", None), rules, (1, 32, 8))
        for found, want, label in pairs:
            assert_computes_the_oracle(np.asarray(found), np.asarray(want), label, roundings=64)
    maps = [equation for equation in equations(program.jaxpr) if equation.primitive.name == "shard_map"]
    # The tokens', their routes' and their weights' rows, each `[rows, 32, ...]` as the map takes them.
    rows = {var.aval.shape[0] for equation in maps for var in equation.invars
            if var.aval.ndim == 3 and var.aval.shape[1] == 32}
    assert maps and rows == {1}, rows


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("routing", sorted(COMBINED_ROUTINGS))
def test_a_combined_exchange_sends_a_token_once_a_shard_and_sums_its_slots_there(routing):
    """A combined exchange (`moe._exchange_combined`, an expert dispatch whose tokens sum their slots by their
    weights): each token's row sent once to each shard holding any of its experts, its slots projected and
    summed there, one row back a token; each token's output its initial term plus its slots' weighted rows,
    and the gradients of its tokens, the experts' scales, the weights and the initial term those of that
    sum, exactly (small integers, whose float32 sums are exact in any order), the rounds its slots need taken,
    a token's slots on a shard as many as its route names there, an expert named twice among them (row
    17329's EP theme: a token's row crossed the wire once a slot; its review: a pair summed no more slots than
    its shard's distinct experts)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.moe import _exchange_combined

    mesh = _exchange_mesh()
    routed, others, rounds = COMBINED_ROUTINGS[routing]
    calls = []
    rng = np.random.default_rng(17329)
    x, initial, cotangent = (jnp.asarray(rng.integers(-3, 4, (32, 8)), jnp.float32) for _ in range(3))
    scales = jnp.asarray(rng.integers(1, 4, (8,)), jnp.float32)
    indices = jnp.asarray(np.concatenate([np.asarray(each, np.int32) for each in (routed, *[others] * 3)]))
    weights = jnp.asarray(rng.integers(1, 3, indices.shape), jnp.float32)

    def project(rows, sizes, ids, scales):
        jax.debug.callback(lambda: calls.append(1))
        return rows * scales[jnp.minimum(ids, scales.shape[0] - 1)][:, None], ()

    def combined(x, indices, scales, weights, initial):
        return _exchange_combined(project, x, indices, scales, weights, initial, num_experts=8,
                                  axes=("expert",), output_dtype=x.dtype, capacity=None)[0]

    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    mapped = jax.jit(jax.shard_map(combined, mesh=mesh, in_specs=P("expert"), out_specs=P("expert")))
    given = [jax.device_put(value, placed) for value in (x, indices, scales, weights, initial)]
    out = mapped(*given)
    jax.effects_barrier()
    assert len(calls) == 4 * rounds, len(calls)

    def summed(x, scales, weights, initial):
        return initial + jnp.einsum("tk,tf->tf", weights * scales[indices], x)

    np.testing.assert_array_equal(np.asarray(out), np.asarray(summed(x, scales, weights, initial)))
    _, pulled = jax.vjp(lambda x, scales, weights, initial: mapped(x, given[1], scales, weights, initial),
                        given[0], given[2], given[3], given[4])
    _, oracle = jax.vjp(summed, x, scales, weights, initial)
    for name, got, want in zip(("tokens", "scales", "weights", "initial"),
                               pulled(jax.device_put(cotangent, placed)), oracle(cotangent), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=name)


def _check_wired_capacity(dispatched, *, mesh, placed, given, banks, x, landed, recipe, capacity):
    """Verify wired forward parity, unwired token+bank and bank-only gradients, and MXFP8 single-encode."""
    import functools

    from jax.sharding import PartitionSpec as P

    from dew.nn import derivative_kinds, programs as dew_programs
    from dew.nn.kernels.lowered import read_operations, typed

    def moved(operation):
        return typed(operation.operands)[0][1] if operation.name == "stablehlo.all_to_all" else None

    def row_quantizations(fn, *args) -> int:
        jaxpr = jax.make_jaxpr(fn)(*args).jaxpr
        return sum(
            1 for eqn in dew_programs.equations(jaxpr)
            if isinstance(eqn.params.get("kind"), derivative_kinds.Quantized)
            and eqn.params["kind"].format == "mxfp8" and not eqn.params["kind"].transposed
        )

    found, quant_counts = {}, {}
    arms = (("wired", recipe, x), ("as they are", None, x), ("landed", None, landed))
    for name, wire, values in arms:
        mapped = jax.jit(jax.shard_map(functools.partial(dispatched, wire=wire, capacity=capacity),
                                       mesh=mesh, in_specs=P("expert"), out_specs=P("expert"),
                                       check_vma=False))
        operands = (jax.device_put(values, placed), jax.device_put(banks, placed))

        def call(rows, banks, mapped=mapped):
            return mapped(rows, given[0], banks, given[1])

        out, pulled = jax.vjp(call, *operands)
        bank_grad = jax.jit(jax.grad(
            lambda b, call=call, r=operands[0]: jnp.sum(call(r, b).astype(jnp.float32))))
        found[name] = (call(*operands), out, *pulled(given[2]), bank_grad(operands[1]))
        if capacity is None and recipe == "mxfp8" and name in ("wired", "as they are"):
            quant_counts[name] = row_quantizations(call, *operands)
        if wire is not None:
            assert "ui8" in read_operations(jax.jit(call).lower(*operands), moved), (name, capacity)
            gradient = jax.jit(jax.grad(
                lambda *ops, call=call: jnp.sum(call(*ops).astype(jnp.float32)), argnums=(0, 1)))
            assert "ui8" not in read_operations(gradient.lower(*operands), moved), (name, capacity)
            assert "ui8" not in read_operations(bank_grad.lower(operands[1]), moved), (name, capacity)
    if capacity is None and recipe == "mxfp8":
        assert quant_counts["wired"] == quant_counts["as they are"] == 1, quant_counts
    for name in ("as they are", "landed"):
        np.testing.assert_array_equal(np.asarray(found["wired"][0], np.float32),
                                      np.asarray(found[name][0], np.float32),
                                      err_msg=f"{name} capacity={capacity}")
    for index, name in enumerate(("output", "tokens", "experts", "bank_only_grad"), 1):
        np.testing.assert_array_equal(np.asarray(found["wired"][index], np.float32),
                                      np.asarray(found["as they are"][index], np.float32),
                                      err_msg=f"{name} capacity={capacity}")


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("exchange", ["rows", "combined"])
@pytest.mark.parametrize("recipe", ["blockwise_fp8", "mxfp8"])
def test_a_wired_exchange_keeps_its_recipes_output_and_every_gradient_unwired(recipe, exchange):
    """An exchange, of rows or combined, under a recipe whose quantization of a row is its own
    (`expert_exchange.WIRES`): where no derivative is taken, its tokens' rows move as their codes and scales
    (`expert_exchange.Wired`, about half their bf16 bytes) and land decoded, and the experts' recipe
    projection of them is the one of the rows moved as they are, bit for bit; where one is, the rows move as
    they are, so its output and the gradients of its tokens and its experts are the unwired exchange's, bit
    for bit, the recipe's weight gradient quantizing the rows themselves along the tokens (row 17329's EP
    review: the experts' gradients read the decoded codes, a second rounding the recipe never takes). Each
    edge of a landed row's quantization again: a 1 x 128 tile whose largest code rounds to 224, quantized
    again at half its scale and its codes doubled, and a 32-wide block whose largest saturates at 448, its
    scale the same."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.kernels import formats, generation, projections
    from dew.nn.moe import _exchange_combined, _exchange_shard
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    mesh = _exchange_mesh()
    rng = np.random.default_rng(17330)
    rows = rng.normal(size=(32, 128))
    rows[0, 5], rows[1, 7] = 225.0, 480.0
    x = jnp.asarray(rows, jnp.bfloat16)
    if recipe == "blockwise_fp8":
        codes, scales = projections.rows_quantized(x)
        landed = (codes.astype(jnp.float32).reshape(32, 1, 128) * scales[..., None]).reshape(32, 128)
        again = projections.rows_quantized(landed.astype(jnp.bfloat16))[1]
        assert float(again[0, 0]) == float(scales[0, 0]) / 2
    else:
        landed = formats.MxFp8.dequantized(x)
        held, again = formats.MxFp8.quantized(x), formats.MxFp8.quantized(landed.astype(jnp.bfloat16))
        assert float(held.codes[1, 7].astype(jnp.float32)) == 448.0
        np.testing.assert_array_equal(np.asarray(again.scales, np.float32),
                                      np.asarray(held.scales, np.float32))
    landed = landed.astype(jnp.bfloat16)
    banks = jnp.asarray(rng.normal(size=(8, 128, 128)) * 0.1, jnp.bfloat16)
    indices = jnp.asarray(np.tile(np.asarray(SHARED_SHARDS, np.int32), (4, 1)))
    # Weights of one or two, which scale a row's quantization by its power of two (a row exchange's inputs).
    weights = jnp.asarray(rng.integers(1, 3, (32, 2)), jnp.float32)
    cotangent = jnp.asarray(rng.normal(size=(32, 2, 128)), jnp.bfloat16)
    cotangent = cotangent if exchange == "rows" else cotangent[:, 0]

    class _RecipeProject:
        accepts_mxfp8 = recipe == "mxfp8"

        def __init__(self, expected_mx: bool | None = None, gain: jax.Array | None = None):
            # One expecting `MxFp8` rows takes them alone (`MxFp8Only`), an inference callback's form.
            self.expected_mx, self.gain, self.mxfp8_only = expected_mx, gain, expected_mx is True

        def __call__(self, rows, sizes, ids, banks):
            del ids
            is_mx = isinstance(rows, formats.MxFp8)
            if self.expected_mx is not None:
                assert is_mx is self.expected_mx, (
                    f"expected MxFp8={self.expected_mx}, got {type(rows).__name__}")
            with projection_role("experts"):
                out = projections.recipe_projection(rows, banks, sizes, out_dtype=x.dtype)
            assert out is not None, "the recipe takes the experts"
            return out if self.gain is None else (out * self.gain).astype(out.dtype), ()

    project = _RecipeProject()

    def make_dispatched(proj):
        def dispatched(x, indices, banks, weights, *, wire, capacity):
            common = {"num_experts": 8, "axes": ("expert",), "output_dtype": x.dtype, "capacity": capacity,
                      "wire": wire}
            if exchange == "rows":
                return _exchange_shard(proj, x, indices, banks, weights.astype(x.dtype), **common)[0]
            return _exchange_combined(proj, x, indices, banks, weights, **common)[0]

        return dispatched

    dispatched = make_dispatched(project)

    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    given = [jax.device_put(value, placed) for value in (indices, weights, cotangent)]
    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"],
                        low_precision=LowPrecision(recipe=recipe, roles=("experts",)))
    with generation.run_precision(numerics):
        # Both multi-round (`capacity=None`, `overflow_rounds`) and single-round (`capacity=2`,
        # `most <= share`, `wired_round`) exchanges switch wired vs unwired at the full dispatch boundary,
        # including when differentiating only the expert bank (`argnums=1`, row 17821).
        for capacity in (None, 2):
            _check_wired_capacity(dispatched, mesh=mesh, placed=placed, given=given, banks=banks,
                                  x=x, landed=landed, recipe=recipe, capacity=capacity)
            if recipe == "mxfp8":
                # Rows 18808, 18922, 19144: differentiated training never traces the wired MxFp8 arm, while
                # typed-only forward MXFP8 inference never traces the inactive raw-row arm.
                mx_only = jax.jit(jax.shard_map(
                    functools.partial(make_dispatched(_RecipeProject(expected_mx=True)), wire="mxfp8",
                                      capacity=capacity),
                    mesh=mesh, in_specs=P("expert"), out_specs=P("expert"), check_vma=False))
                plain_map = jax.shard_map(
                    functools.partial(make_dispatched(_RecipeProject(expected_mx=False)), wire="mxfp8",
                                      capacity=capacity),
                    mesh=mesh, in_specs=P("expert"), out_specs=P("expert"), check_vma=False)
                plain_only = jax.jit(jax.grad(
                    lambda r, b, fn=plain_map: jnp.sum(fn(r, given[0], b, given[1]).astype(jnp.float32)),
                    argnums=(0, 1)))
                x_sh, b_sh = jax.device_put(x, placed), jax.device_put(banks, placed)
                mx_only(x_sh, given[0], b_sh, given[1])
                plain_only(x_sh, b_sh)

                # A typed-only callback closing over a scalar its jitted forward traces stages no raw-row arm:
                # a traced capture is no derivative's (row 19144's review).
                def gained(r, i, b, w, gain, capacity=capacity):
                    return jax.shard_map(
                        functools.partial(make_dispatched(_RecipeProject(expected_mx=True, gain=gain)),
                                          wire="mxfp8", capacity=capacity),
                        mesh=mesh, in_specs=P("expert"), out_specs=P("expert"), check_vma=False)(r, i, b, w)

                jax.jit(gained)(x_sh, given[0], b_sh, given[1], jnp.float32(2.0))
    if recipe == "mxfp8" and exchange == "rows":
        _check_pipelined_overflow_closure_gain()


def _check_pipelined_overflow_closure_gain() -> None:
    """Row 18801: public `expert_dispatch` on `MeshSpec(stage=2, expert=2)` (taking the direct pipelined path
    at `moe.py:1481-1484`) with multi-round overflow lifts an arbitrary closed-over trainable `gain` via
    `_staged` and differentiates `(x, bank, gain)` identically to the unsharded loop."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.moe import expert_dispatch
    from dew.training import MeshSpec

    pipe_mesh = MeshSpec(stage=2, expert=2).build(jax.devices()[:4])
    rng = np.random.default_rng(18801)
    # 8 tokens x top-2 routed overwhelmingly to expert 0 so `most > share` triggers `overflow_rounds`.
    x_raw = jnp.asarray(rng.normal(size=(8, 16)) * 0.25, jnp.float32)
    idx_raw = jnp.zeros((8, 2), jnp.int32).at[7, 1].set(3)
    bank_raw = jnp.asarray(rng.normal(size=(4, 16, 16)) * 0.25, jnp.float32)
    gain_raw = jnp.asarray(rng.uniform(0.5, 1.5, size=(16,)), jnp.float32)
    cot_raw = jnp.asarray(rng.normal(size=(8, 2, 16)) * 0.2, jnp.float32)

    def ref_loss(x_in, bank_in, gain_in):
        # Gather expert matrices per slot: `[8, 2, 16, 16]`, project, and scale by captured `gain_in`.
        out = jnp.einsum("td,tkde->tke", x_in, bank_in[idx_raw]) * gain_in
        return jnp.sum(out * cot_raw)

    def piped_loss(x_in, bank_in, gain_in, idx_in, cot_in):
        def project(rows, _sizes, expert_ids, params):
            (cur_bank,) = params
            local_ids = jnp.clip(expert_ids % cur_bank.shape[0], 0, cur_bank.shape[0] - 1)
            return jnp.einsum("nd,nde->ne", rows, cur_bank[local_ids]) * gain_in, ()

        out, _ = expert_dispatch(
            project, x_in, idx_in, (bank_in,), (("exp", "embed", "mlp"),),
            num_experts=4, dispatch="exchange", output_dtype=jnp.float32)
        return jnp.sum(out * cot_in)

    ref_val, ref_grads = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2)))(
        x_raw, bank_raw, gain_raw)
    with jax.set_mesh(pipe_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        x_sh = jax.device_put(x_raw, NamedSharding(pipe_mesh, P("expert", None)))
        idx_sh = jax.device_put(idx_raw, NamedSharding(pipe_mesh, P("expert", None)))
        cot_sh = jax.device_put(cot_raw, NamedSharding(pipe_mesh, P("expert", None, None)))
        bank_sh = jax.device_put(bank_raw, NamedSharding(pipe_mesh, P("expert", None, None)))
        gain_sh = jax.device_put(gain_raw, NamedSharding(pipe_mesh, P()))
        got_val, got_grads = jax.jit(jax.value_and_grad(piped_loss, argnums=(0, 1, 2)))(
            x_sh, bank_sh, gain_sh, idx_sh, cot_sh)
    assert_rows_near(np.asarray([[got_val]], np.float64), np.asarray([[ref_val]], np.float64),
                     "pipelined overflow closed-over gain value", scaled=1e-5)
    got_gain = np.asarray(got_grads[2], np.float64).reshape(1, -1)
    with pytest.raises(AssertionError):
        assert_rows_near(np.zeros_like(got_gain), got_gain, "nonzero closed-over gain grad", scaled=1e-3)
    for got, ref in zip(got_grads, ref_grads, strict=True):
        g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
        assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                         "pipelined overflow closed-over gain grad", scaled=1e-5)
    _check_warmed_jit_mxfp8_raw_only_gain(pipe_mesh, idx_raw, rng)


def _check_warmed_jit_mxfp8_raw_only_gain(pipe_mesh, idx_raw, rng) -> None:
    """Row 18808: an MXFP8-aware custom `expert_dispatch` projection (`accepts_mxfp8=True`) whose typed
    `MxFp8` arm reads no `gain` while its raw-row arm multiplies by closed-over trainable `gain`
    differentiates cleanly through warmed `jax.grad(jax.jit(loss))` on `MeshSpec(stage=2, expert=2)`."""
    import contextvars

    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import formats
    from dew.nn.moe import expert_dispatch

    ambient_gain: contextvars.ContextVar[jax.Array | None] = contextvars.ContextVar("mx_gain", default=None)
    x_mx = jnp.asarray(rng.normal(size=(8, 32)) * 0.25, jnp.bfloat16)
    bank_mx = jnp.asarray(rng.normal(size=(4, 32, 32)) * 0.25, jnp.bfloat16)
    gain_mx = jnp.asarray(rng.uniform(0.5, 1.5, size=(32,)), jnp.float32)
    def_mx = jnp.asarray(rng.uniform(0.6, 1.4, size=(32,)), jnp.float32)
    ctx_mx = jnp.asarray(rng.uniform(0.7, 1.3, size=(32,)), jnp.float32)
    cot_mx = jnp.asarray(rng.normal(size=(8, 2, 32)) * 0.2, jnp.bfloat16)

    def ref_loss(x_in, bank_in, gain_in, def_in, ctx_in):
        out = (jnp.einsum("td,tkde->tke", x_in, bank_in[idx_raw]).astype(jnp.float32)
               * gain_in * def_in * ctx_in).astype(jnp.bfloat16)
        return jnp.sum(out.astype(jnp.float32) * cot_mx.astype(jnp.float32))

    def make_piped_loss(*, capacity_factor: float | None):
        def piped_mxfp8_loss(x_in, bank_in, gain_in, def_in, ctx_in, idx_in, cot_in):
            class _MetaDict(dict):
                pass

            class _MetaList(list):
                pass

            # Row 18922: callable with uninitialized `__slots__`, container subclasses, self-referential
            # closure, method closure over `gain_in`, function default over `def_in`, and a `ContextVar`
            # binding over `ctx_in` (unreachable from `gc.get_referents` on the callable).
            class MxAwareProject:
                __slots__ = ("helper", "items", "meta", "uninitialized_opt")
                accepts_mxfp8 = True

                def __init__(self):
                    self.meta = _MetaDict(scale=1.0)
                    self.items = _MetaList([1])

                    def scale_fn(v, depth=0, default_gain=def_in):
                        return v * default_gain if depth == 0 else scale_fn(v, depth - 1, default_gain)

                    self.helper = scale_fn

                def __call__(self, rows, _sizes, expert_ids, params):
                    assert isinstance(self.meta, _MetaDict) and isinstance(self.items, _MetaList)
                    (cur_bank,) = params
                    local_ids = jnp.clip(expert_ids % cur_bank.shape[0], 0, cur_bank.shape[0] - 1)
                    bound = ambient_gain.get()
                    assert bound is not None
                    inputs = rows.decoded(jnp.bfloat16) if isinstance(rows, formats.MxFp8) else rows
                    raw = jnp.einsum("nd,nde->ne", inputs, cur_bank[local_ids]).astype(jnp.float32)
                    return (self.helper(raw) * gain_in * bound).astype(jnp.bfloat16), ()

            tok = ambient_gain.set(ctx_in)
            try:
                out, _ = expert_dispatch(
                    MxAwareProject(), x_in, idx_in, (bank_in,), (("exp", "embed", "mlp"),),
                    num_experts=4, dispatch="exchange", output_dtype=jnp.bfloat16, wire="mxfp8",
                    capacity_factor=capacity_factor)
            finally:
                ambient_gain.reset(tok)
            return jnp.sum(out.astype(jnp.float32) * cot_in.astype(jnp.float32))

        return piped_mxfp8_loss

    ref_grads = jax.jit(jax.grad(ref_loss, argnums=(0, 1, 2, 3, 4)))(x_mx, bank_mx, gain_mx, def_mx, ctx_mx)
    with jax.set_mesh(pipe_mesh), nn.logical_axis_rules(DEFAULT_RULES):
        x_sh = jax.device_put(x_mx, NamedSharding(pipe_mesh, P("expert", None)))
        idx_sh = jax.device_put(idx_raw, NamedSharding(pipe_mesh, P("expert", None)))
        cot_sh = jax.device_put(cot_mx, NamedSharding(pipe_mesh, P("expert", None, None)))
        bank_sh = jax.device_put(bank_mx, NamedSharding(pipe_mesh, P("expert", None, None)))
        gain_sh = jax.device_put(gain_mx, NamedSharding(pipe_mesh, P()))
        def_sh = jax.device_put(def_mx, NamedSharding(pipe_mesh, P()))
        ctx_sh = jax.device_put(ctx_mx, NamedSharding(pipe_mesh, P()))
        for cap, label in ((None, "overflow"), (4.0, "single-round")):
            warmed = jax.jit(make_piped_loss(capacity_factor=cap))
            _ = warmed(x_sh, bank_sh, gain_sh, def_sh, ctx_sh, idx_sh, cot_sh)
            got_grads = jax.grad(warmed, argnums=(0, 1, 2, 3, 4))(
                x_sh, bank_sh, gain_sh, def_sh, ctx_sh, idx_sh, cot_sh)
            for idx_g, name in ((2, "method-closure gain"), (3, "default-arg gain"),
                                (4, "contextvar gain")):
                g_arr = np.asarray(got_grads[idx_g], np.float64).reshape(1, -1)
                with pytest.raises(AssertionError):
                    assert_rows_near(np.zeros_like(g_arr), g_arr, f"nonzero {label} {name}", scaled=1e-3)
            for got, ref in zip(got_grads, ref_grads, strict=True):
                g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
                assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                                 f"warmed JIT MXFP8 {label} raw-only gain grad", scaled=1e-2)


def _hlo_exchange_programs(seen) -> list[tuple[str, set[str]]]:
    """Each compiled span in `seen` that runs an `all-to-all` collective, beside its moved element dtypes."""
    from dew.telemetry.instrumentation import hlo_instructions

    found: list[tuple[str, set[str]]] = []
    for program in seen.programs:
        if program.span is not None and program.span.executable is not None:
            dtypes: set[str] = set()
            for inst in hlo_instructions(program.span.executable).values():
                if inst.op == "all-to-all":
                    if inst.element:
                        dtypes.add(inst.element)
                    dtypes.update(inst.arrays)
            if dtypes:
                found.append((program.called, dtypes))
    return found


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("family", ["expert_mlp", "gpt_oss", "value_experts",
                                    "value_experts_fp32_residual"])
def test_an_expert_layer_moves_its_rows_wired_in_a_draw_alone(family):
    """Public generation (`sampling.generate`), serving prefill/decode (`Server`), and cache-writing training
    on a 4-way expert mesh under BF16 MXFP8 across MoE families (`ExpertMLP`, GPT-OSS `GptOssMLP`, and MoVA
    `ValueExperts`, including `residual_in_fp32=True, pre_norms=False`): generation and serving emit encoded
    `u8` expert exchanges for eligible banks (rounding FP32 residuals to BF16 before encoding on the sender
    and matching unwired `global` dispatch), stay plain for ineligible banks, and keep plain FP32/BF16 rows
    in cache-writing training with gradients matching an unwired dispatch."""
    from flax import linen as nn

    from dew.inference import TextGeneration
    from dew.inference.loading import place
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import read_operations, typed
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics
    from dew.nn.value_experts import ValueExperts
    from dew.sampling import Sampling
    from dew.training import Layout

    mesh = MeshSpec(expert=4).build(jax.devices()[:4])
    layout = Layout(min_shard=1, tolerance=1.0)
    numerics = Numerics(DTYPE_PRESETS["bf16-mixed"],
                        low_precision=LowPrecision(recipe="mxfp8", roles=("experts",)))

    def make_model(*, dispatch: str, emb_features: int = 128) -> CausalTransformer:
        # For MoVA `value_experts`, keep MLP width ineligible (48 % 32 != 0) so only `RoutedValues` wires.
        extra: dict = {}
        mlp_features = 128
        if family == "gpt_oss":
            extra["mlp"] = "swigluoai"
        elif family in ("value_experts", "value_experts_fp32_residual"):
            extra["value_experts"] = ValueExperts(experts=4, top_k=2)
            mlp_features = 48
            if family == "value_experts_fp32_residual":
                extra["residual_in_fp32"] = True
                extra["pre_norms"] = False
        return CausalTransformer(
            vocab_size=32, emb_features=emb_features, num_layers=1, num_heads=4, num_kv_heads=4,
            head_dim=32, mlp_features=mlp_features, max_seq_len=16, dtype="bfloat16",
            mixture=Mixture(experts=4, top_k=2, dispatch=dispatch), **extra)

    def moved(operation):
        return typed(operation.operands)[0][1] if operation.name == "stablehlo.all_to_all" else None

    model = make_model(dispatch="exchange")
    prompts = jnp.asarray([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], jnp.int32)
    greedy = Sampling(temperature=0.0)

    with generation.run_precision(numerics), jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        params = jax.jit(model.init)(jax.random.key(0), prompts)
        placed_params = place(params, mesh, layout)
        placed = TextGeneration(model, placed_params, sampling=greedy)
        _, opened = model.apply(placed_params, 4, method=CausalTransformer.init_cache, mutable=["cache"])

        def trained_cached(weights):
            logits, _ = model.apply({**placed_params, "params": weights, "cache": opened["cache"]},
                                    prompts, decode=True, mutable=["cache"])
            assert isinstance(logits, jax.Array)
            return jnp.sum(logits.astype(jnp.float32))

        def trained_plain(weights):
            logits = model.apply({**placed_params, "params": weights}, prompts, decode=False)
            assert isinstance(logits, jax.Array)
            return jnp.sum(logits.astype(jnp.float32))

        stepped_ops = read_operations(
            jax.jit(jax.grad(trained_cached)).lower(placed_params["params"]), moved)
        assert stepped_ops and "ui8" not in stepped_ops, (family, stepped_ops)

        grad_cached = jax.jit(jax.grad(trained_cached))(placed_params["params"])
        grad_plain = jax.jit(jax.grad(trained_plain))(placed_params["params"])
        for (path, one), (_, other) in zip(
            jax.tree_util.tree_flatten_with_path(grad_cached)[0],
            jax.tree_util.tree_flatten_with_path(grad_plain)[0], strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(one), np.asarray(other),
                                          err_msg=f"{family}:{jax.tree_util.keystr(path)}")

        _check_wired_draws(family, model, make_model, placed, placed_params, prompts, greedy, mesh, layout)


def _check_wired_draws(family: str, model, make_model, placed, placed_params, prompts, greedy, mesh,
                       layout) -> None:
    """Verify `sampling.generate` and `Server` prefill/decode emit `u8` exchanges, check FP32-residual
    wired parity against unwired `global` dispatch, and confirm ineligible banks stay plain."""
    from dew.inference.loading import place
    from dew.inference.serving import Server
    from dew.nn.moe import inference_exchanges
    from dew.sampling import generate
    from dew.telemetry.compiles import Compiles

    with Compiles(None) as gen_compiles:
        drawn = generate(model, placed_params, prompts, 3, key=jax.random.key(0), sampling=greedy)
    gen_progs = _hlo_exchange_programs(gen_compiles)
    assert gen_progs and all("u8" in dtypes for _, dtypes in gen_progs), (family, gen_progs)

    with Compiles(None) as init_compiles:
        server = Server.from_task(placed, slots=4, capacity=16)
    tickets = [server.submit(np.asarray(row), 3, key=0) for row in prompts]
    with Compiles(None) as admit_compiles:
        server.step()
    with Compiles(None) as decode_compiles:
        server.run()
    admit_progs = _hlo_exchange_programs(admit_compiles)
    steady_progs = _hlo_exchange_programs(init_compiles) + _hlo_exchange_programs(decode_compiles)
    assert admit_progs and all("u8" in dtypes for _, dtypes in admit_progs), (family, admit_progs)
    assert steady_progs and all("u8" in dtypes for _, dtypes in steady_progs), (family, steady_progs)
    served_tokens = np.stack([t.result().host().tokens[0] for t in tickets])
    np.testing.assert_array_equal(served_tokens, np.asarray(drawn.host().tokens), err_msg=family)
    if family == "expert_mlp":
        _check_sm103_mxfp8_wired_carries_codes_without_requant(model, placed_params, prompts)
    if family == "value_experts_fp32_residual":
        with inference_exchanges():
            wired_logits = jax.jit(lambda p, x: model.apply(p, x, decode=False))(placed_params, prompts)
        unwired_logits = jax.jit(lambda p, x: model.apply(p, x, decode=False))(placed_params, prompts)
        np.testing.assert_array_equal(np.asarray(wired_logits), np.asarray(unwired_logits), err_msg=family)
        _check_sm103_fp32_wired_and_explicit_wire_contract(model, placed_params, prompts, mesh)
    if family == "gpt_oss":
        plain_model = make_model(dispatch="exchange", emb_features=48)
        plain_params = place(jax.jit(plain_model.init)(jax.random.key(1), prompts), mesh, layout)
        with Compiles(None) as plain_compiles:
            generate(plain_model, plain_params, prompts, 2, key=jax.random.key(0), sampling=greedy)
        plain_progs = _hlo_exchange_programs(plain_compiles)
        assert plain_progs and all("u8" not in dtypes for _, dtypes in plain_progs), plain_progs


def _b300_exchange_specs(placed_params, prompts):
    """Build 4x B300 (`sm103`) `MeshSpec(expert=4)` and matching abstract parameter/prompt specs."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.nn.kernels.generation import compile_only_gpus

    b300 = MeshSpec(expert=4).build(compile_only_gpus("sm103", 4))

    def on_b300(leaf):
        spec = leaf.sharding.spec if hasattr(leaf, "sharding") else P()
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(b300, spec))

    param_specs = jax.tree.map(on_b300, placed_params)
    prompt_spec = jax.ShapeDtypeStruct(prompts.shape, prompts.dtype, sharding=NamedSharding(b300, P()))
    return b300, param_specs, prompt_spec


def _check_mxfp8_senders(exe, instructions, sends, depth):
    """Trace each byte send through its loop and packing fusion to the corresponding native launch."""
    from collections import Counter

    from dew.nn.kernels import assembled
    from dew.telemetry.instrumentation import element_type

    # ThunkInfoProto.profile_annotation is the optimized instruction's name. Distinct calls of
    # the same symbol can produce different buffers, including the expert weights.
    sites = Counter()
    for thunk in assembled.executable_thunks(exe):
        for binary, _ in assembled.carried_entries([thunk]):
            assert not binary.frame, binary
            if binary.kind == "rime":
                info = assembled.proto_fields(thunk[1])[1][0]
                sites[assembled.proto_fields(info)[1][0].decode()] += 1
    native = Counter(op.name for op in instructions.values() if op.custom_call_target == "__rime$kernel")
    assert sites == native, (native - sites, sites - native)

    # A send can be the root of an async computation. Follow its data operand alone, including
    # the selected loop carry. Walking the entire tuple would also see unrelated quantizers.
    callers = {called: op for op in instructions.values() for called in op.called}
    roots = {op.computation: op for op in instructions.values() if op.root}

    def sources(name, slot=None):
        op = instructions[name]
        if op.opcode == "parameter" and not op.entry:
            owner = callers[op.computation]
            yield from sources(owner.operands[op.proto.parameter_number], slot)
        elif op.opcode == "tuple":
            yield from sources(op.operands[slot])
        elif op.opcode == "get-tuple-element":
            yield from sources(op.operands[0], op.proto.tuple_index)
        elif op.opcode == "fusion":
            yield from sources(roots[op.called[0]].name, slot)
        elif op.opcode in ("bitcast", "bitcast-convert", "reshape", "copy", "concatenate"):
            for operand in op.operands:
                yield from sources(operand, slot)
        else:
            assert name in sites, (name, op.opcode)
            shape = op.proto.shape if slot is None else op.proto.shape.tuple_shapes[slot]
            yield name, element_type(shape), tuple(shape.dimensions)

    for send in sends:
        rows, width = instructions[send.operands[0]].proto.shape.dimensions
        parts = list(sources(send.operands[0]))
        assert len({name for name, _, _ in parts}) == 1, parts
        assert {(dtype, dims) for _, dtype, dims in parts} == {
            ("f8e4m3fn", (rows, depth)), ("u8", (rows, width - depth))}, parts


def _check_sm103_mxfp8_wired_carries_codes_without_requant(model, placed_params, prompts) -> None:
    """Serving transmits the quantized expert inputs and consumes them without requantizing."""
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.moe import inference_exchanges
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    b300, param_specs, prompt_spec = _b300_exchange_specs(placed_params, prompts)

    def compile_wired(*, wired: bool):
        ctx = inference_exchanges() if wired else contextlib.nullcontext()
        # Rime's attention named: the wire is this witness's, and a B300's default attention is cuDNN's,
        # which a host whose cuDNN plans with no device alone lowers.
        with (compiling_for("sm103", b300), jax.set_mesh(b300), nn.logical_axis_rules(DEFAULT_RULES), ctx,
              generation.chosen(attention="rime")):
            lowered = jax.jit(lambda p, x: model.apply(p, x, decode=False)).trace(
                param_specs, prompt_spec).lower()
            exe = lowered.compile()
        module, = hlo.compiled_modules(exe)
        ops = {op.name: op for op in hlo.instructions(module)}
        ragged = [op for op in ops.values() if op.opcode == "ragged-all-to-all"]
        sends = [op for op in ragged if element_type(op.proto.shape) == "u8"]
        quant_calls = sum(1 for call in kernel_calls(lowered, unrun=True)
                          if call.kind == "rime" and call.name == "block_quantize")
        if wired:
            _check_mxfp8_senders(exe, ops, sends, model.emb_features)
        return sum(element_type(op.proto.shape) == "bf16" for op in ragged), len(sends), quant_calls

    plain_bf16, plain_u8, plain_quants = compile_wired(wired=False)
    wired_bf16, wired_u8, wired_quants = compile_wired(wired=True)
    assert plain_u8 == 0 and wired_u8 >= 1 and wired_bf16 < plain_bf16, (
        plain_bf16, plain_u8, wired_bf16, wired_u8)
    # Without carrying typed MxFp8 across landing, wired generation runs an extra quantizer launch after
    # decoding the landed rows.
    assert plain_quants >= 1 and wired_quants == plain_quants, (wired_quants, plain_quants)


def _check_sm103_fp32_wired_and_explicit_wire_contract(model, placed_params, prompts, cpu_mesh) -> None:
    """Verify compiled 4x B300 (`sm103`) HLO for the FP32-residual MoVA model switches its `ragged-all-to-all`
    from `f32` to `u8`, moving fewer bytes (its results' `HloInstruction.buffers`), and that explicit
    `wire='mxfp8'` with `wire_dtype=None` preserves FP32 row quantization even when `output_dtype=bfloat16`.
    The step's temp allocation is no measure of the wire at this fixture's size: its peak is a heap of
    index tuples each aligned to 256 bytes, which the wire's scales add three of."""
    import contextlib

    from flax import linen as nn
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn.expert_exchange import wire_decoded, wired_rows
    from dew.nn.kernels import generation
    from dew.nn.moe import expert_dispatch, inference_exchanges
    from dew.telemetry.instrumentation import hlo_instructions

    b300, param_specs, prompt_spec = _b300_exchange_specs(placed_params, prompts)

    def compile_ragged(*, wired: bool):
        ctx = inference_exchanges() if wired else contextlib.nullcontext()
        # Rime's attention named: the wire is this witness's, and a B300's default attention is cuDNN's,
        # which a host whose cuDNN plans with no device alone lowers.
        with (compiling_for("sm103", b300), jax.set_mesh(b300), nn.logical_axis_rules(DEFAULT_RULES), ctx,
              generation.chosen(attention="rime")):
            exe = jax.jit(lambda p, x: model.apply(p, x, decode=False)).trace(
                param_specs, prompt_spec).lower().compile()
        ragged = [inst for inst in hlo_instructions(exe).values() if inst.op == "ragged-all-to-all"]
        elements = [inst.element for inst in ragged if inst.element]
        return elements.count("f32"), elements.count("u8"), sum(sum(inst.buffers) for inst in ragged)

    plain_f32, plain_u8, plain_sent = compile_ragged(wired=False)
    wired_f32, wired_u8, wired_sent = compile_ragged(wired=True)
    # The fixture keeps the width-48 ExpertMLP unwired (sending FP32), so wiring RoutedValues replaces
    # its FP32 activation ragged-all-to-all with a u8 send while leaving ExpertMLP's f32 sends intact.
    assert plain_u8 == 0 and wired_u8 >= 1, (plain_f32, plain_u8, wired_f32, wired_u8)
    assert wired_f32 < plain_f32, (plain_f32, plain_u8, wired_f32, wired_u8)
    assert wired_sent < plain_sent, (wired_sent, plain_sent)

    # Explicit `wire='mxfp8'` with `output_dtype=bfloat16` and `wire_dtype=None` keeps FP32 row quantization:
    # at block max 448.0 (unit MXFP8 scale), 1.0625 + 2**-10 rounds to 1.125 in FP32 vs 1.0 via BF16 tie.
    x_fp32 = (jnp.zeros((4, 32), jnp.float32)
              .at[:, 0].set(np.float32(1.0625 + 2.0 ** -10))
              .at[:, 1].set(np.float32(448.0)))
    indices = jnp.zeros((4, 1), jnp.int32)
    bank = jnp.ones((4, 32, 32), jnp.bfloat16)

    def identity_project(rows, _sizes, _ids, _params):
        return rows.astype(jnp.bfloat16), ()

    def run_explicit(wire_dtype):
        with jax.set_mesh(cpu_mesh), nn.logical_axis_rules(DEFAULT_RULES):
            return jax.jit(lambda x, i, b: expert_dispatch(
                identity_project, x, i, (b,), (("exp", "embed", "mlp"),), num_experts=4,
                dispatch="exchange", output_dtype=jnp.bfloat16, wire="mxfp8",
                wire_dtype=wire_dtype)[0])(x_fp32, indices, bank)

    fp32_out = run_explicit(None)[:, 0, :]
    bf16_out = run_explicit(jnp.bfloat16)[:, 0, :]
    expect_fp32 = wire_decoded("mxfp8", wired_rows("mxfp8", x_fp32).payload, 32, jnp.bfloat16)
    expect_bf16 = wire_decoded("mxfp8", wired_rows("mxfp8", x_fp32.astype(jnp.bfloat16)).payload,
                               32, jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(fp32_out), np.asarray(expect_fp32))
    np.testing.assert_array_equal(np.asarray(bf16_out), np.asarray(expect_bf16))
    assert not np.array_equal(np.asarray(fp32_out), np.asarray(bf16_out))


@pytest.mark.mesh(devices=4)
def test_an_exchanges_rounds_sum_a_16_bit_matrixs_gradient_wide_and_round_it_once():
    """Every device's six slots to shard 1, three rounds of two a device (`exchange_share`), its expert
    scaling bf16 rows feature by feature by a bf16 scale, its product summing in fp32 and rounding once to
    bf16: the scale's gradient is one rounding of its terms' sum, as one product of every slot rounds it. Each
    round's sum of eight products of small integers is a bf16's, and the rounds' sums are summed in fp32 and
    rounded once (`moe._exchange_shard`'s each round reading the scale through `copies.compute_read`), where
    summed in bf16 the third round's rounded the first two's sum again."""
    from jax.sharding import PartitionSpec as P

    mesh = _exchange_mesh()
    rng = np.random.default_rng(16708)
    x, cotangent = (jnp.asarray(rng.integers(4, 6, shape), jnp.bfloat16) for shape in ((32, 8), (32, 1, 8)))
    scales = jnp.asarray(rng.integers(1, 4, (4, 8)), jnp.bfloat16)
    indices = jnp.asarray(np.tile([1, 1, 1, 1, 1, 1, 0, 2], 4).reshape(32, 1), jnp.int32)

    def project(rows, sizes, ids, scales):
        scaled = jnp.einsum("rf,f->rf", rows, scales[0], preferred_element_type=jnp.float32)
        return scaled.astype(rows.dtype), ()

    placed = jax.sharding.NamedSharding(mesh, P("expert"))
    mapped = jax.jit(jax.shard_map(_exchange_shard_of(project), mesh=mesh, in_specs=P("expert"),
                                   out_specs=P("expert")))
    weights = jnp.ones((32, 1), jnp.bfloat16)
    given = [jax.device_put(value, placed) for value in (x, indices, scales, weights)]
    _, pulled = jax.vjp(lambda scales: mapped(given[0], given[1], scales, given[3]), given[2])
    (found,) = pulled(jax.device_put(cotangent, placed))
    summed = np.zeros((4, 8))
    terms = np.asarray(x, np.float64) * np.asarray(cotangent[:, 0], np.float64)
    np.add.at(summed, np.asarray(indices).ravel(), terms)
    rounded = np.asarray(jnp.asarray(summed, jnp.bfloat16), np.float64)
    np.testing.assert_array_equal(np.asarray(found, np.float64), rounded)


@pytest.mark.mesh(devices=4)
def test_an_exchange_that_may_overflow_holds_across_its_layers_what_one_that_cannot_holds():
    """Four layers of `moe._exchange_shard` over four devices, each device's sixteen tokens' eight slots a
    share to every shard (one round), their step's gradient compiled: where the routing may overflow (no
    capacity: up to four rounds a layer) its temporaries are within a quarter of the same exchange's whose
    capacity keeps it to one round: the rounds past the first run as one bound loop of the rounds the routing
    takes (`moe._overflowed`), whose reverse rebuilds the rows it sends from the tokens and recomputes each
    round, so no layer holds the rows a round sends or any round's values past its forward (row 17642: a loop
    over every round a routing may take held each one's reverse's values, and every layer's sent rows)."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.moe import _exchange_shard

    layers, count, top_k, width = 4, 16, 8, 64
    mesh = _exchange_mesh()

    def project(rows, sizes, ids, scales):
        # Each row by its expert's scale; the padding past the groups (the experts' count) by any.
        return rows * scales[ids % scales.shape[0]][:, None], ()

    def stack(x, indices, scales, *, capacity):
        def layer(x, scale):
            out = _exchange_shard(project, x, indices, scale, None, num_experts=top_k, axes=("expert",),
                                  output_dtype=x.dtype, capacity=capacity)[0]
            return x + jnp.mean(out, axis=1), None
        return jax.lax.scan(layer, x, scales)[0]

    def temporaries(capacity: int | None) -> int:
        mapped = jax.shard_map(functools.partial(stack, capacity=capacity), mesh=mesh,
                               in_specs=(P("expert"), P("expert"), P(None, "expert")), out_specs=P("expert"))

        def loss(x, indices, scales):
            return jnp.sum(jnp.square(mapped(x, indices, scales)))

        rows = jax.sharding.NamedSharding(mesh, P("expert"))
        split = jax.sharding.NamedSharding(mesh, P(None, "expert"))
        given = (jax.device_put(jnp.ones((4 * count, width), jnp.float32), rows),
                 jax.device_put(jnp.tile(jnp.arange(top_k, dtype=jnp.int32), (4 * count, 1)), rows),
                 jax.device_put(jnp.ones((layers, top_k), jnp.float32), split))
        compiled = jax.jit(jax.grad(loss, argnums=(0, 2))).lower(*given).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    # A capacity of sixteen slots an expert keeps a pair of devices to its share, 32 slots: one round.
    overflowing, bounded = temporaries(None), temporaries(16)
    assert overflowing < 1.25 * bounded, (overflowing, bounded)


def test_an_overflowing_exchanges_rounds_add_their_kernel_gradients_as_rimes_launch_forms_them():
    """An expert exchange whose routing may overflow (`expert_exchange.overflow_rounds`: no capacity, a
    device's every slot one shard's) over four B300s (sm103, compile-only), its experts' bf16 banks each a
    grouped product of Rime's (`gemm.gemm`), its step's gradient lowered: each round's kernel gradient
    (`rime.grouped_tgmm`) is formed in fp32 over its bank's widened value (`copies.WideCopy`) and added into
    the rounds' sum as it is made, no 16-bit gradient widened after it nor a barrier between them
    (`derivatives.deferred_gradient_barrier`), so Rime's launch accumulates into the sum in place."""
    from jax.extend.mlir import ir
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels import gemm, generation
    from dew.nn.kernels.lowered import reached_operations, rime_launch
    from dew.nn.moe import _exchange_shard
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import element_type

    shards, count, top_k, width, features, experts = 4, 128, 8, 256, 256, 16

    class _WideProject:
        accepts_wide_copy = True

        def __call__(self, rows, sizes, _ids, banks):
            up, down = banks
            hidden = jax.nn.relu(gemm.gemm(rows, up, sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16))
            return gemm.gemm(hidden, down, sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16), ()

    project = _WideProject()

    def exchanged(x, indices, ups, downs):
        out = _exchange_shard(project, x, indices, (ups, downs), None, num_experts=experts, axes=("expert",),
                              output_dtype=x.dtype, capacity=None)[0]
        return jnp.mean(out, axis=1)

    mapped = jax.shard_map(exchanged, in_specs=(P("expert"),) * 4, out_specs=P("expert"))

    def loss(x, indices, ups, downs):
        return jnp.sum(jnp.square(mapped(x, indices, ups, downs).astype(jnp.float32)))

    shapes = (jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16),
              jax.ShapeDtypeStruct((shards * count, top_k), jnp.int32),
              jax.ShapeDtypeStruct((experts, width, features), jnp.bfloat16),
              jax.ShapeDtypeStruct((experts, features, width), jnp.bfloat16))
    with generation.chosen(grouped_matmul="rime"), jax.default_matmul_precision("default"):
        lowered = lowered_for(jax.grad(loss, argnums=(0, 2, 3)), shapes, "sm103",
                              Expected((("expert", shards),), (P("expert"),) * 4, frozenset()))
        compiled = lowered.compile()

    def kernel_gradient(operation):
        if rime_launch(operation) != "rime.grouped_tgmm":
            return None
        stated = ir.DictAttr(operation.attributes["composite_attributes"])
        return (ir.StringAttr(stated["output_dtype"]).value,
                tuple(use.owner.name for use in operation.results[0].uses))

    made = reached_operations(lowered, kernel_gradient)
    assert len(made) == 2 and set(made) == {("f32", ("stablehlo.add",))}, made

    # Compiled sm103 HLO: each weight-gradient launch fuses into native in-place f32 accumulation
    # aliasing its loop-carried f32 accumulator (zero bf16 round-trip or temp buffer).
    module, = hlo.compiled_modules(compiled)
    by_comp: dict[str, dict[str, hlo.Instruction]] = {}
    for op in hlo.instructions(module):
        by_comp.setdefault(op.computation, {})[op.name] = op
    bank_shape = (experts // shards, width, features)
    tgmms = [op for ops in by_comp.values() for op in ops.values()
             if op.custom_call_target == "__rime$kernel"
             and tuple(op.proto.shape.dimensions) == bank_shape]
    assert len(tgmms) == 2, [(op.name, tuple(op.proto.shape.dimensions), element_type(op.proto.shape))
                             for op in tgmms]
    for op in tgmms:
        assert element_type(op.proto.shape) == "f32", (op.name, element_type(op.proto.shape))
        ops = by_comp[op.computation]
        aliased = [ops[op.operands[a.operand_index]] for a in op.proto.output_operand_aliasing]
        assert any(element_type(src.proto.shape) == "f32"
                   and tuple(src.proto.shape.dimensions) == bank_shape for src in aliased), (
            op.name, [(src.name, tuple(src.proto.shape.dimensions), element_type(src.proto.shape))
                      for src in aliased])


@pytest.mark.parametrize("dispatch", ["rows", "combined"])
def test_an_exchange_compiled_for_eight_b300s_holds_as_much_whatever_rounds_it_may_take(dispatch):
    """Four layers of an expert exchange (`moe._exchange_shard`, or `moe._exchange_combined`) over eight B300s
    (sm103, compile-only), each layer's experts a grouped product up and down (`jax.lax.ragged_dot`, 64
    experts of 512 to 256, bf16 banks), 128 tokens a device of 8 routes, its step's gradient compiled: its
    temporaries the same whatever count of rounds its routing may take, two (a capacity of 32 slots an
    expert) or eight (none). The rounds past the first are one bound loop of the rounds the routing takes
    (`expert_exchange.overflow_rounds`), whose reverse rebuilds the rows it sends and recomputes each round,
    so no step holds a round's values past its forward, its working set one round's and its parameters'
    sums (row 17642: a loop over every round a routing may take held each one's reverse's values)."""
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for

    from dew.nn.moe import _exchange_combined, _exchange_shard

    shards, layers, count, top_k, width, features, experts = 8, 4, 128, 8, 512, 256, 64
    exchange = _exchange_combined if dispatch == "combined" else _exchange_shard

    def project(rows, sizes, ids, banks):
        up, down = banks
        hidden = jax.nn.relu(jax.lax.ragged_dot(rows, up, sizes))
        return jax.lax.ragged_dot(hidden.astype(rows.dtype), down, sizes), ()

    def stack(x, indices, weights, ups, downs, *, capacity):
        def layer(x, banks):
            out = exchange(project, x, indices, banks, weights, num_experts=experts, axes=("expert",),
                           output_dtype=x.dtype, capacity=capacity)[0]
            return x + (out if dispatch == "combined" else jnp.mean(out, axis=1).astype(x.dtype)), None
        return jax.lax.scan(layer, x, (ups, downs))[0]

    def compiled_for(capacity: int | None, *, unrolled: bool = False):
        def run_stack(x, indices, weights, ups, downs):
            if not unrolled:
                return stack(x, indices, weights, ups, downs, capacity=capacity)
            for idx in range(layers):
                out = exchange(project, x, indices, (ups[idx], downs[idx]), weights, num_experts=experts,
                               axes=("expert",), output_dtype=x.dtype, capacity=capacity)[0]
                x = x + (out if dispatch == "combined" else jnp.mean(out, axis=1).astype(x.dtype))
            return x

        mapped = jax.shard_map(run_stack, in_specs=(P("expert"),) * 3 + (P(None, "expert"),) * 2,
                               out_specs=P("expert"))

        def loss(x, indices, weights, ups, downs):
            return jnp.sum(jnp.square(mapped(x, indices, weights, ups, downs).astype(jnp.float32)))

        shapes = (jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16),
                  jax.ShapeDtypeStruct((shards * count, top_k), jnp.int32),
                  jax.ShapeDtypeStruct((shards * count, top_k), jnp.float32),
                  jax.ShapeDtypeStruct((layers, experts, width, features), jnp.bfloat16),
                  jax.ShapeDtypeStruct((layers, experts, features, width), jnp.bfloat16))
        placed = Expected((("expert", shards),), (P("expert"),) * 3 + (P(None, "expert"),) * 2, frozenset())
        return lowered_for(jax.grad(loss, argnums=(0, 2, 3, 4)), shapes, "sm103", placed).compile()

    from dew.telemetry.instrumentation import hlo_instructions

    # A capacity of 32 slots an expert keeps a pair of devices to two shares of 128 slots: two rounds at most.
    every_exe, two_exe = compiled_for(None), compiled_for(32)
    every, two = every_exe.memory_analysis().temp_size_in_bytes, two_exe.memory_analysis().temp_size_in_bytes
    assert every <= 1.02 * two, (every, two)
    # Unrolled layers (as in an un-scanned decoder / spanned chunk, row 17915): unified `overflow_rounds`
    # avoids duplicating round 0 and keeps `[slots, width]` buffers out of cross-layer residuals, while
    # unrolled small-table `searchsorted` emits zero extra `while` loops over single-round baseline.
    unrolled_exe = compiled_for(None, unrolled=True)
    one_round_exe = compiled_for(16, unrolled=True)
    unrolled_ops = [inst.op for inst in hlo_instructions(unrolled_exe).values()]
    one_round_ops = [inst.op for inst in hlo_instructions(one_round_exe).values()]
    extra = layers * (4 if dispatch == "combined" else 3)
    assert unrolled_ops.count("while") <= one_round_ops.count("while") + extra, (
        unrolled_ops.count("while"), one_round_ops.count("while"))
    max_r2a = layers * (10 if dispatch == "combined" else 6)
    assert unrolled_ops.count("ragged-all-to-all") <= max_r2a, unrolled_ops.count("ragged-all-to-all")
    one_round_temp = one_round_exe.memory_analysis().temp_size_in_bytes
    unrolled_temp = unrolled_exe.memory_analysis().temp_size_in_bytes
    assert unrolled_temp <= 1.05 * one_round_temp, (unrolled_temp, one_round_temp)


def test_an_exchanges_step_lowered_for_gpus_moves_its_rows_over_their_own_runs():
    """`moe._exchange_shard` over bf16 tokens lowered for four H100s. Its forward gathers the tokens' rows as
    they are, no fp32 copy of them (`moe._routes`), and reorders rows twice, the slots sorted by expert and
    then back in their own order: a round's rows land on their shard grouped by expert
    (`expert_exchange._landed`), projected as they lie. Its gradient: every exchange, each round's and its
    reverse's, moves each expert's run as a single update, with no all-to-all of their offsets
    (`expert_exchange._exchanged`); its one sort orders the slots by expert under an unsigned key
    (`moe.expert_order`); and every reordering of the rows reverses by its inverse's gather (`moe._permute`),
    as does the tokens' gather into their routes, each token's routes summed in fp32 at their slots
    (`moe._routes`): no scatter of float rows, none an atomic add (rows 16616, 16639, 16826)."""
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for
    from moe_support import exchange_read

    from dew.nn.kernels.lowered import read_operations, typed

    mapped = jax.shard_map(_exchange_shard_of(_exchange_project()), in_specs=P("expert"),
                           out_specs=P("expert"))
    loss = _squares_summed(mapped)

    shapes = (jax.ShapeDtypeStruct((64, 16), jnp.bfloat16), jax.ShapeDtypeStruct((64, 2), jnp.int32),
              jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((64, 2), jnp.float32))
    placed = Expected((("expert", 4),), (P("expert"),) * 4, frozenset())

    def read(operation):
        # The exchange's operations (`exchange_read`), and a bf16 array widened to fp32.
        if (found := exchange_read(operation)) is not None:
            return found
        arrays = typed([*operation.operands, *operation.results])
        if operation.name == "stablehlo.convert" and [kind for _, kind in arrays] == ["bf16", "f32"]:
            return "widened", arrays[0][0]
        return None

    forward = read_operations(lowered_for(mapped, shapes, "sm90", placed), read)
    assert ("widened", (16, 16)) not in forward, forward
    regathered = [rows for kind, *rows in forward if kind == "rows gathered"]
    assert regathered == [[(32, 16)]] * 2, forward
    found = read_operations(lowered_for(jax.grad(loss, argnums=(0, 2, 3)), shapes, "sm90", placed), read)
    # Each peer holds one expert. A split here creates an NCCL transfer per fragment of its run.
    assert {count for kind, count, *_ in found if kind == "exchange"} == {4}, found
    # One sort, of an unsigned key; no scatter of float rows; no all-to-all.
    assert [key for kind, *key in found if kind == "sort"] == [["ui16"]], found
    assert not [entry for entry in found if entry[0] == "float scatter"], found
    assert not [entry for entry in found if entry[0] == "all-to-all"], found


def _expert_scaled(rows, sizes, ids, scales):
    """A combined exchange's projection (`moe._exchange_combined`'s `project`): each slot's row times its
    expert's scale."""
    del sizes
    return rows * scales[jnp.minimum(ids, scales.shape[0] - 1)][:, None].astype(rows.dtype), ()


def test_a_combined_exchanges_step_compiled_for_gpus_holds_no_more_rows_than_a_round():
    """`moe._exchange_combined` over eight H100s at a top-2 (more shards than a token's slots), its step
    compiled: no array of rows, forward or back, holds more than a round's (its tokens' `shards * share`,
    each landed row's slots, `[shards * share, 2]`, and its slots' `shards * (share + 1)`) or the device's
    own slots, never a row of every shard for every token (`[shards * tokens]`, which at an EP of 64 over
    4,096 tokens a device made a 7,168 wide bf16 landing 3.5 GiB beside a 7 GiB fp32 sum, its reverse as tall
    each round; row 17329's EP review), and no scatter of float rows. Shapes the routing never moves: a skewed
    routing takes more rounds of the same arrays."""
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for
    from moe_support import exchange_read

    from dew.nn.kernels.lowered import read_operations
    from dew.nn.moe import _exchange_combined
    from dew.telemetry.instrumentation import hlo_instructions

    shards, count, top_k, width = 8, 32, 2, 24
    slots = count * top_k
    share = -(-slots // shards)

    def combined(x, indices, scales, weights):
        return _exchange_combined(_expert_scaled, x, indices, scales, weights, num_experts=2 * shards,
                                  axes=("expert",), output_dtype=x.dtype, capacity=None)[0]

    loss = _squares_summed(jax.shard_map(combined, in_specs=P("expert"), out_specs=P("expert")))

    shapes = (jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16),
              jax.ShapeDtypeStruct((shards * count, top_k), jnp.int32),
              jax.ShapeDtypeStruct((2 * shards,), jnp.float32),
              jax.ShapeDtypeStruct((shards * count, top_k), jnp.float32))
    placed = Expected((("expert", shards),), (P("expert"),) * 4, frozenset())
    lowered = lowered_for(jax.grad(loss, argnums=(0, 2, 3)), shapes, "sm90", placed)
    # One update per peer for token rows, one per expert for slot positions and weights.
    exchanges = read_operations(lowered, exchange_read)
    assert {op[1] for op in exchanges if op[0] == "exchange"} == {shards, 2 * shards}
    compiled = lowered.compile()
    # Each float array of rows' rows, a slot's per row counted.
    rows = {name: int(np.prod(each.dims[:-1])) for name, each in hlo_instructions(compiled).items()
            if each.element in ("bf16", "f32") and len(each.dims) > 1 and each.dims[-1] == width}
    bound = max(slots, shards * share * top_k, shards * (share + top_k - 1) + 1)
    assert rows and max(rows.values()) <= bound, sorted(rows.items(), key=lambda item: -item[1])[:4]
    # No scatter of float rows: each landed row's slots' sums reverse at the slots' rows (`_slot_sums`); the
    # experts' scales' gradient a scatter of the projection's own.
    scattered = [name for name, each in hlo_instructions(compiled).items() if each.op == "scatter"
                 and each.element in ("bf16", "f32") and len(each.dims) == 2 and each.dims[-1] == width]
    assert not scattered, scattered


class _WideCopies:
    """A combined exchange's projection (`_expert_scaled`) taking its 16-bit matrices as wide copies
    (`moe.AcceptsWideCopy`, as GPT-OSS's does)."""

    accepts_wide_copy = True
    __call__ = staticmethod(_expert_scaled)


def test_a_combined_exchanges_routes_weights_move_as_they_are_beside_wide_copies_on_gpus():
    """`moe._exchange_combined` under a projection taking wide copies of its 16-bit matrices
    (`_WideCopies`), over bf16 routes' weights and scales, in more rounds than one, its step lowered for
    eight H100s: the routes' weights move between the devices as they are, never as a matrix's wide copy
    (`moe._rounds`' `read`), which no collective takes; one update per peer for token rows, one per expert
    for the slots' places and weights."""
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for
    from moe_support import exchange_read

    from dew.nn.kernels.lowered import read_operations
    from dew.nn.moe import _exchange_combined

    shards, count, top_k, width = 8, 32, 2, 24

    def combined(x, indices, scales, weights):
        return _exchange_combined(_WideCopies(), x, indices, scales, weights, num_experts=2 * shards,
                                  axes=("expert",), output_dtype=x.dtype, capacity=None)[0]

    loss = _squares_summed(jax.shard_map(combined, in_specs=P("expert"), out_specs=P("expert")))
    shapes = (jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16),
              jax.ShapeDtypeStruct((shards * count, top_k), jnp.int32),
              jax.ShapeDtypeStruct((2 * shards,), jnp.bfloat16),
              jax.ShapeDtypeStruct((shards * count, top_k), jnp.bfloat16))
    placed = Expected((("expert", shards),), (P("expert"),) * 4, frozenset())
    lowered = lowered_for(jax.grad(loss, argnums=(0, 2, 3)), shapes, "sm90", placed)
    exchanges = read_operations(lowered, exchange_read)
    assert {op[1] for op in exchanges if op[0] == "exchange"} == {shards, 2 * shards}, exchanges


def test_a_routers_int16_experts_sort_as_one_radix_sort_on_a_gpu():
    """Expert ids a router writes as int16 (`moe.capacity_positions`' queue of a sequence's slots), compiled
    for a B300: their sort keys them unsigned (`moe.expert_order`), which XLA runs as one CUB radix sort over
    the slots, never the bitonic network a signed 16-bit key ran (row 16639); each expert's slots are counted
    in the sorted ids (`ExpertOrder.runs`), so the program's one scatter writes the slots' places, and no loop
    searches the ids a step at a time (row 19915)."""
    from kernel_compile import lowered_for

    from dew.nn.moe import capacity_positions
    from dew.telemetry.instrumentation import hlo_instructions

    indices = jax.ShapeDtypeStruct((1, 4096, 2), jnp.int16)
    compiled = lowered_for(lambda ids: capacity_positions(ids, 256, 1.0)[0], (indices,), "sm103").compile()
    held = hlo_instructions(compiled).values()
    assert [each for each in held if each.target.startswith("xla.gpu.ext.cub_sort")]
    assert not [each for each in held if "sort" in {each.op, *each.fused} or each.op == "while"]
    assert len([each for each in held if each.op == "scatter"]) == 1, [each.op for each in held]

    # Row 17826: Explicit sequence-sharded int16 routing sorts each shard with CUB radix sort and gathers only
    # `[shards, rows, experts]` counts rather than full `[rows, length, top_k]` indices.
    import math

    from jax.sharding import PartitionSpec as P

    from dew.nn.kernels.generation import compile_only_gpus

    mesh = MeshSpec(sequence=2, explicit=("sequence",)).build(compile_only_gpus("sm103", 2))
    sharded = jax.ShapeDtypeStruct((1, 4096, 2), jnp.int16,
                                   sharding=jax.sharding.NamedSharding(mesh, P(None, "sequence", None)))
    with jax.set_mesh(mesh):
        compiled_seq = jax.jit(lambda ids: capacity_positions(ids, 256, 1.0)[0]).lower(sharded).compile()
    held_seq = hlo_instructions(compiled_seq).values()
    assert [each for each in held_seq if each.target.startswith("xla.gpu.ext.cub_sort")]
    assert not [each for each in held_seq if "sort" in {each.op, *each.fused}]
    gathers = [each for each in held_seq if each.op == "all-gather"]
    assert gathers and all(math.prod(each.dims) <= 2 * 256 for each in gathers), gathers


FSDP_EXCHANGES = {"fsdp": (("fsdp", 4),), "expert and fsdp": (("expert", 2), ("fsdp", 2))}
"""Meshes whose rules split a bank's experts over fsdp (`expert_routes.expert_axes`): alone, and beside the
expert axis."""


STEP_MESHES = {"fsdp": MeshSpec(fsdp=8), "expert and fsdp": MeshSpec(expert=2, fsdp=4)}
"""Eight devices whose rules split a bank's experts over fsdp (`expert_routes.expert_axes`): alone, and beside
the expert axis."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("spec", STEP_MESHES.values(), ids=STEP_MESHES)
def test_an_fsdp_step_exchanges_its_experts_rows_and_gathers_no_bank(spec):
    """A decoder's training step on eight devices whose rules split its experts over fsdp: its default
    dispatch exchanges its slots' rows over those axes and its compiled step gathers no expert bank, where an
    FSDP8 step gathered every layer's experts for each use (rows 16442, 16509: 24.4% of the step) and an
    exchange over the expert axis alone gathered its experts' fsdp shards; it trains as the global dispatch,
    which gathers them, does."""
    import optax
    from reference_error import assert_rows_near

    from dew.batch import leaves_by_path
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.objectives.lm import LMObjective
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import Layout, Trainer

    batch = {"text": jax.random.randint(jax.random.key(16509), (8, 17), 0, 64)}

    def stepped(dispatch: str):
        model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                                  max_seq_len=16, mixture=Mixture(experts=8, top_k=2, dispatch=dispatch))
        trainer = Trainer(LMObjective(model, 16), optax.sgd(1.0), key=jax.random.key(0),
                          mesh=spec.build(jax.devices()[:8]), checkpoints=None, tracker=None,
                          layout=Layout(min_shard=1))
        params = leaves_by_path(trainer.fit(batch, steps=1, log_every=100).variables["params"])
        banks = {tuple(np.shape(leaf)[-2:]) for path, leaf in params.items()
                 if "experts" in path and np.ndim(leaf) >= 3}
        # Each all-gather of an expert bank's matrices, whole or some devices' experts of them.
        gathered = [(op.op, op.dims) for op in hlo_instructions(trainer.executable).values()
                    if op.op.startswith("all-gather") and len(op.dims) >= 3 and op.dims[-2:] in banks]
        return params, banks, gathered

    def rows(leaf) -> np.ndarray:
        held = np.atleast_2d(np.asarray(leaf))
        return held.reshape(-1, held.shape[-1])

    (exchanged, banks, none), (alone, _, gathers) = stepped("auto"), stepped("global")
    assert banks and gathers and not none, (banks, gathers, none)
    for path, leaf in exchanged.items():
        assert_rows_near(rows(leaf), rows(alone[path]), "/".join(path), scaled=2.0 ** -14)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", FSDP_EXCHANGES.values(), ids=FSDP_EXCHANGES)
def test_an_exchange_over_fsdp_computes_and_learns_as_the_global_dispatch_does(axes):
    """An expert layer exchanging its rows over the axes its rules split its experts over, fsdp among them
    (`FSDP_EXCHANGES`), each device's experts the run its linear index over them names: its outputs and every
    gradient are the global dispatch's, exactly (small integers through a squared ReLU), where an exchange
    over fsdp was refused (an expert axis of more than one device alone exchanged)."""
    from jax.sharding import PartitionSpec as P

    mesh = jax.make_mesh(tuple(size for _, size in axes), tuple(name for name, _ in axes),
                         axis_types=(jax.sharding.AxisType.Explicit,) * len(axes), devices=jax.devices()[:4])
    names = tuple(name for name, _ in axes)
    rng = np.random.default_rng(16509)
    x = jnp.asarray(rng.integers(-2, 3, (16, 8)), jnp.float32)
    indices = jnp.asarray(rng.integers(0, 8, (16, 2)), jnp.int32)
    weights = jnp.asarray(rng.integers(1, 3, (16, 2)), jnp.float32)
    layers = {dispatch: ExpertMLP(8, 8, 8, activation="relu2", dispatch=dispatch, dtype=jnp.float32)
              for dispatch in ("exchange", "global")}
    shapes = nn.unbox(layers["global"].init(jax.random.key(0), x, weights, indices))
    params = jax.tree.map(lambda leaf: jnp.asarray(rng.integers(-1, 2, leaf.shape), leaf.dtype), shapes)
    scales = jnp.asarray(rng.integers(0, 3, (16, 8)), jnp.float32)

    def learned(layer):
        def loss(params, x):
            out = layer.apply(params, x, weights, indices)
            return jnp.sum(out * scales), out

        placed = jax.sharding.NamedSharding(mesh, P(names))
        with jax.set_mesh(mesh):
            (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(
                jax.device_put(params, placed), jax.device_put(x, placed))
        return jax.tree.map(np.asarray, (out, grads))

    exchanged, alone = learned(layers["exchange"]), learned(layers["global"])
    jax.tree.map(np.testing.assert_array_equal, exchanged, alone)


def _layer_gathers(axes: tuple[tuple[str, int], ...], experts: int, dispatch: str = "auto"
                   ) -> tuple[int | None, int | None]:
    """A two-layer decoder of `experts` experts its mixture dispatches by `dispatch`, placed over four devices
    on a mesh of `axes` as a run lays it: the bytes its step combines its all-gathers up to
    (`gathered_layer_bytes`), those of the same placement with its banks (an entry of each expert leading,
    `over_experts`) unsplit."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.batch import unboxed
    from dew.distributed.placement import Layout
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.expert_parameters import over_experts
    from dew.nn.sharding import boxed, declared_axes
    from dew.objectives.lm import LMObjective
    from dew.training.memory import gathered_layer_bytes, splits_parameter

    mesh = MeshSpec(**dict(axes)).build(jax.devices()[:4])
    model = CausalTransformer(vocab_size=64, emb_features=32, num_layers=2, num_heads=2, mlp_features=64,
                              max_seq_len=16, mixture=Mixture(experts=experts, top_k=2, dispatch=dispatch))
    decoder = LMObjective(model, 16)
    shapes = unboxed(jax.eval_shape(decoder.init, jax.random.key(0)))
    with boxed(decoder.parameter_axes):
        laid = Layout(min_shard=1).shardings(mesh, shapes)
        banks = jax.tree_util.tree_map_with_path(
            lambda path, leaf: leaf.ndim > 1 and over_experts(declared_axes(path, leaf.ndim) or ()), shapes)

    def placed(unsplit: bool):
        return jax.tree.map(lambda leaf, sharding, bank: jax.ShapeDtypeStruct(
            leaf.shape, leaf.dtype, sharding=NamedSharding(mesh, P()) if unsplit and bank else sharding),
            shapes, laid, banks)

    split_banks = [leaf for leaf, bank in zip(jax.tree.leaves(placed(unsplit=False)), jax.tree.leaves(banks),
                                              strict=True) if bank and splits_parameter(leaf)]
    assert split_banks, laid
    return (gathered_layer_bytes(decoder, placed(unsplit=False)),
            gathered_layer_bytes(decoder, placed(unsplit=True)))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", FSDP_EXCHANGES.values(), ids=FSDP_EXCHANGES)
def test_a_bank_its_dispatch_exchanges_weighs_on_a_steps_gathers_as_an_unsplit_one(axes):
    """A decoder whose rules split its experts over fsdp exchanges its banks' rows and gathers none of them
    (`expert_routes.expert_axes`): the bytes its step combines its all-gathers up to, its largest layer's
    (`gathered_layer_bytes`), are those of the same placement with its banks unsplit, where every bank was
    charged as gathered whole (row 16509). Six experts on two expert devices by two fsdp split over the
    expert axis alone, their banks' width over fsdp, which each use gathers: there they count."""
    exchanged, unsplit = _layer_gathers(axes, 4)
    assert exchanged == unsplit is not None, (exchanged, unsplit)
    widths, unsplit = _layer_gathers((("expert", 2), ("fsdp", 2)), 6)
    assert widths is not None and unsplit is not None and widths > unsplit, (widths, unsplit)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", FSDP_EXCHANGES.values(), ids=FSDP_EXCHANGES)
def test_a_bank_its_mixture_dispatches_globally_weighs_on_a_steps_gathers_where_its_rules_split_it(axes):
    """The same decoder, its mixture stating the global dispatch (`Mixture(dispatch='global')`), its banks'
    experts split over fsdp as the rules split them: each use gathers its banks whole, so they count among
    its largest layer's gathers (`gathered_layer_bytes`), past those of its banks unsplit (row 19577,
    where the run's memory read the placement alone and charged it as the exchange's)."""
    gathered, unsplit = _layer_gathers(axes, 4, dispatch="global")
    assert gathered is not None and unsplit is not None and gathered > unsplit, (gathered, unsplit)


def _assert_checked_fsdp_initial_excluded(rng: np.random.Generator, *, varying_banks: bool = False) -> None:
    """Checked outer `fsdp` around `_gated_on_shares` with `Gathered.slots.initial` sharded on `fsdp`
    must not pull `fsdp` into the down-LoRA dropout key. A gate and up typed varying along `fsdp`
    (`varying_banks`, their values alike) make the hidden rows each device's own there: their masks fold over
    it too, each output column share's at its own device."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.nn.activations import gated_product
    from dew.nn.dropout import kept
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.expert_routes import Gathered, _inverted, expert_order, slot_tokens
    from dew.nn.kernels.combined import Combined
    from dew.nn.moe import Adapters, gated_experts

    mesh_2d = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("tensor", "fsdp"),
                   axis_types=(AxisType.Explicit, AxisType.Explicit))
    with jax.enable_x64(new_val=True):
        t_n, k_n, e_n, d_n, h_n = 4, 2, 4, 8, 8
        ord_2 = expert_order(jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1]], jnp.int32).ravel(), e_n)
        tab_2, sz_2 = _inverted(ord_2.slots).reshape(t_n, k_n), ord_2.runs(e_n)[1]
        x_2 = jnp.asarray(rng.standard_normal((t_n, d_n)) * 0.25, jnp.float64)
        gw_2, uw_2 = (jnp.asarray(rng.standard_normal((e_n, d_n, h_n)) * 0.25, jnp.float64) for _ in range(2))
        dw_2 = jnp.asarray(rng.standard_normal((e_n, h_n, d_n)) * 0.25, jnp.float64)
        w_2 = jnp.asarray(rng.uniform(0.2, 0.8, (t_n, k_n)), jnp.float64)
        init_2 = jnp.asarray(rng.standard_normal((t_n, d_n)) * 0.25, jnp.float64)
        a_2 = jnp.asarray(rng.standard_normal((e_n, h_n, 2)) * 0.25, jnp.float64)
        b_2 = jnp.asarray(rng.standard_normal((e_n, 2, d_n)) * 0.25, jnp.float64)
        drop_key, keep = jax.random.key(99), 0.5
        rows_ref, hi = x_2[slot_tokens(ord_2.slots, k_n)], jax.lax.Precision.HIGHEST
        hid_ref = gated_product("swiglu")(jax.lax.ragged_dot(rows_ref, gw_2, sz_2, precision=hi),
                                          jax.lax.ragged_dot(rows_ref, uw_2, sz_2, precision=hi))

        def independent(fold):
            # The output, each `tensor` share of the hidden rows dropped by a mask folded at `fold(share)`.
            masks = [kept(jax.random.fold_in(drop_key, fold(s)), keep, (t_n * k_n, h_n // 2)) for s in (0, 1)]
            drop_ref = jax.lax.select(jnp.concatenate(masks, axis=-1),
                                      hid_ref / jnp.asarray(keep, hid_ref.dtype), jnp.zeros_like(hid_ref))
            return init_2 + jnp.sum(
                (jax.lax.ragged_dot(hid_ref, dw_2, sz_2, precision=hi)
                 + jax.lax.ragged_dot(jax.lax.ragged_dot(drop_ref, a_2, sz_2, precision=hi) * 0.75,
                                      b_2, sz_2, precision=hi))[tab_2] * w_2[:, :, None], axis=1)

        # Folded over `tensor` alone, or over (`tensor`, `fsdp`), the device's linear index, each `fsdp`
        # device's output columns its own masks'.
        if varying_banks:
            columns = [independent(lambda s, f=f: 2 * s + f)[:, 4 * f:4 * f + 4] for f in (0, 1)]
            indep_o = jnp.concatenate(columns, axis=-1)
        else:
            indep_o = independent(lambda s: s)
        drop_site = LowRankSite(0.75, rate=0.5, group_size=1)

        def down_fwd(rx, rg, ru, rd, rwt, rini, ra, rb):
            if varying_banks:
                rg, ru = (jax.lax.pcast(bank, ("fsdp",), to="varying") for bank in (rg, ru))
            comb = Combined(ord_2.slots, tab_2, rwt, jax.lax.stop_gradient(rwt.ravel()[ord_2.slots]), rini)
            gx = Gathered(rx, slot_tokens(ord_2.slots, k_n), comb, by_token=tab_2)
            ad = Adapters((None, None, LowRank(drop_site, ra, rb, drop_key)), sz_2,
                          jnp.float64, "xla", hi)
            return gated_experts(gx, rg, ru, rd, sz_2, jnp.float64, "xla", hi, "swiglu", None,
                                 scatter=comb, adapted=ad)

        checked_fsdp_fwd = jax.shard_map(
            down_fwd, mesh=mesh_2d, axis_names={"fsdp"},
            in_specs=(P(), P(), P(), P(None, None, "fsdp"), P(), P(None, "fsdp"), P(), P(None, None, "fsdp")),
            out_specs=P(None, "fsdp"), check_vma=True)
        vals = (x_2, gw_2, uw_2, dw_2, w_2, init_2, a_2, b_2)
        specs = (P(), P(None, None, "tensor"), P(None, None, "tensor"), P(None, "tensor", "fsdp"),
                 P(), P(None, "fsdp"), P(None, "tensor", None), P(None, None, "fsdp"))
        with jax.set_mesh(mesh_2d):
            placed = tuple(jax.device_put(v, NamedSharding(mesh_2d, s))
                           for v, s in zip(vals, specs, strict=True))
            checked_out = jax.jit(checked_fsdp_fwd)(*placed)
        assert_rows_near(np.asarray(checked_out, np.float64), np.asarray(indep_o, np.float64),
                         "checked_fsdp_drop_out", scaled=1e-12)


def _assert_sparse_mlp_global_lora_dropout(rng: np.random.Generator) -> None:
    """`SparseMLP(dispatch="global")` folds authoritative VMA (`check_vma=True`: distinct across `data`,
    identical across `fsdp`) and never guesses on unclassified external `check_vma=False` axes."""
    from jax.sharding import Mesh, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.nn.moe import SparseMLP
    from dew.nn.sharding import LOW_RANK_FACTORS

    mesh_data = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    mesh_df = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "fsdp"))
    mlp = SparseMLP(num_experts=4, top_k=2, hidden_features=8, out_features=8,
                    dispatch="global", implementation="xla")
    x_one = jnp.asarray(rng.standard_normal((2, 2, 8)) * 0.25, jnp.float32)
    variables = nn.unbox(mlp.init(jax.random.key(11), x_one))
    adapter = LoRA(rank=2, modules=("gate_proj", "up_proj", "down_proj"), dropout=0.5).apply(
        mlp, variables, key=12)
    filled_b = 0

    def fill_b(path, leaf):
        nonlocal filled_b
        if path and getattr(path[-1], "key", None) == LOW_RANK_FACTORS[1]:
            filled_b += 1
            return jnp.asarray(rng.standard_normal(leaf.shape) * 0.25, jnp.float32)
        return leaf

    filled_params = jax.tree_util.tree_map_with_path(fill_b, adapter.variables["params"])
    assert filled_b == 3, filled_b
    vars_ad = {**adapter.variables, "params": filled_params}
    x_all = jnp.concatenate([x_one, x_one], axis=0)
    ct_all = jnp.asarray(rng.standard_normal(x_all.shape), jnp.float32)
    drop_key_2 = jax.random.key(37)

    def run_on(mesh_cur, *, check_vma: bool, fold_data: bool = False):
        def body(params, rx, rk):
            local_k = jax.random.fold_in(rk, jax.lax.axis_index("data")) if fold_data else rk
            return adapter.model.apply({**vars_ad, "params": params}, rx, rngs={"dropout": local_k})

        mapped = jax.shard_map(body, mesh=mesh_cur, in_specs=(P(), P("data", None, None), P()),
                               out_specs=P("data", None, None), check_vma=check_vma)
        with jax.set_mesh(mesh_cur):
            out = jax.jit(mapped)(filled_params, x_all, drop_key_2)
            grads = jax.jit(jax.grad(
                lambda p: jnp.sum(mapped(p, x_all, drop_key_2) * ct_all)))(filled_params)
        return out, jax.tree.leaves(grads)

    checked_1d_o, checked_1d_g = run_on(mesh_data, check_vma=True)
    with pytest.raises(AssertionError):
        assert_rows_near(np.asarray(checked_1d_o[:2]).reshape(-1, 8),
                         np.asarray(checked_1d_o[2:]).reshape(-1, 8),
                         "checked_data_shards_differ", scaled=1e-6)
    checked_2d_o, checked_2d_g = run_on(mesh_df, check_vma=True)
    assert_rows_near(np.asarray(checked_2d_o).reshape(-1, 8), np.asarray(checked_1d_o).reshape(-1, 8),
                     "checked_2d_vs_1d_out", scaled=1e-6)
    for idx_g, (g2, g1) in enumerate(zip(checked_2d_g, checked_1d_g, strict=True)):
        assert_rows_near(np.asarray(g2).reshape(-1, g2.shape[-1]),
                         np.asarray(g1).reshape(-1, g1.shape[-1]), f"checked_2d_g{idx_g}", scaled=1e-6)

    def unchecked_replicas(params, rx, rk, *, fold_data: bool):
        local_k = jax.random.fold_in(rk, jax.lax.axis_index("data")) if fold_data else rk
        return adapter.model.apply({**vars_ad, "params": params}, rx, rngs={"dropout": local_k})[:, None]

    with jax.set_mesh(mesh_df):
        raw_un = jax.jit(jax.shard_map(
            functools.partial(unchecked_replicas, fold_data=False),
            mesh=mesh_df, in_specs=(P(), P("data", None, None), P()),
            out_specs=P("data", "fsdp", None, None), check_vma=False,
        ))(filled_params, x_all, drop_key_2)
        raw_folded = jax.jit(jax.shard_map(
            functools.partial(unchecked_replicas, fold_data=True),
            mesh=mesh_df, in_specs=(P(), P("data", None, None), P()),
            out_specs=P("data", "fsdp", None, None), check_vma=False,
        ))(filled_params, x_all, drop_key_2)
    assert_rows_near(np.asarray(raw_un[:, 0]).reshape(-1, 8), np.asarray(raw_un[:, 1]).reshape(-1, 8),
                     "unchecked_fsdp_replicas_equal", scaled=1e-6)
    assert_rows_near(np.asarray(raw_folded[:, 0]).reshape(-1, 8),
                     np.asarray(raw_folded[:, 1]).reshape(-1, 8),
                     "unchecked_folded_fsdp_replicas_equal", scaled=1e-6)
    with pytest.raises(AssertionError):
        assert_rows_near(np.asarray(raw_folded[:2, 0]).reshape(-1, 8),
                         np.asarray(raw_folded[2:, 0]).reshape(-1, 8),
                         "unchecked_folded_data_shards_differ", scaled=1e-6)
    folded_1d_o, folded_1d_g = run_on(mesh_data, check_vma=False, fold_data=True)
    folded_2d_o, folded_2d_g = run_on(mesh_df, check_vma=False, fold_data=True)
    assert_rows_near(np.asarray(folded_2d_o).reshape(-1, 8), np.asarray(folded_1d_o).reshape(-1, 8),
                     "unchecked_folded_2d_vs_1d_out", scaled=1e-6)
    for idx_g, (g2, g1) in enumerate(zip(folded_2d_g, folded_1d_g, strict=True)):
        assert_rows_near(np.asarray(g2).reshape(-1, g2.shape[-1]),
                         np.asarray(g1).reshape(-1, g1.shape[-1]), f"folded_2d_g{idx_g}", scaled=1e-6)


@pytest.mark.mesh(devices=4)
def test_expert_lora_dropout_authoritative_vma_and_unchecked_replicas():
    """Expert LoRA dropout excludes `Gathered.slots.initial` from checked outer VMA, folds authoritative
    VMA on `SparseMLP(dispatch="global")`, and never guesses on unclassified external `check_vma=False`."""
    rng = np.random.default_rng(181)
    _assert_checked_fsdp_initial_excluded(rng)
    _assert_checked_fsdp_initial_excluded(rng, varying_banks=True)
    _assert_sparse_mlp_global_lora_dropout(rng)


@pytest.mark.mesh(devices=2)
def test_a_combined_exchange_with_fewer_shards_than_top_k_packs_pairs_and_routes_gather_sum_on_sm103():
    """On `shards=2 < top_k=8` (row 21593), `_exchange_combined` packs pairs to `[tokens, shards]` and caps
    `landing` at `shards * min(count, share)` (4x smaller than `slots`), passes `Gathered` into expert GEMMs,
    routes both `_slot_sums` and `_combined_routes` to `rime.gather_row` (`gather_sum`) on `sm103`, and
    matches global dispatch forward and backward (with `initial` and capacity drops) on 2 devices."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import Expected, lowered_for
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.training import Layout

    shards, count, top_k, num_experts, width, hidden = 2, 1024, 8, 8, 256, 64
    ex_layer = ExpertMLP(num_experts=num_experts, hidden_features=hidden, out_features=width,
                         dtype=jnp.bfloat16, dispatch="exchange")
    x_s = jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16)
    w_s = jax.ShapeDtypeStruct((shards * count, top_k), jnp.float32)
    i_s = jax.ShapeDtypeStruct((shards * count, top_k), jnp.int32)
    init_s = jax.ShapeDtypeStruct((shards * count, width), jnp.bfloat16)
    vars_s = nn.unbox(jax.eval_shape(ex_layer.init, jax.random.key(0), x_s, w_s, i_s))
    axes_s = boxed_axes(jax.eval_shape(ex_layer.init, jax.random.key(0), x_s, w_s, i_s))
    layout = Layout(min_shard=1)

    def sm103_step(v, x_in, w_in, idx_in, init_in):
        out = jnp.asarray(ex_layer.apply(v, x_in, w_in, idx_in, initial=init_in))
        return jnp.sum(out.astype(jnp.float32))

    placed = Expected((("expert", shards),),
                      (P("expert", None, None),
                       P("expert", None), P("expert", None), P("expert", None), P("expert", None)),
                      frozenset())
    with (generation.assumed("sm103"), nn.logical_axis_rules(DEFAULT_RULES),
          placing(layout), boxed(axes_s)):
        low_auto = lowered_for(jax.value_and_grad(sm103_step, argnums=(0, 1, 2, 4)),
                               (vars_s, x_s, w_s, i_s, init_s), "sm103", placed)
        with generation.chosen(routed_sum="rime"):
            low_rime = lowered_for(jax.value_and_grad(sm103_step, argnums=(0, 1, 2, 4)),
                                   (vars_s, x_s, w_s, i_s, init_s), "sm103", placed)
        # Direct selector contract (row 21645): unweighted pulls follow SM-wave occupancy on XLA `sm103`,
        # weighted/initial forward combines stay on XLA under default auto and route to Rime when explicit.
        from dew.nn.kernels import routed as routed_k

        r_s = jax.ShapeDtypeStruct((2048, width), jnp.bfloat16)
        t_big = jax.ShapeDtypeStruct((1024, 2), jnp.int32)
        t_tiny = jax.ShapeDtypeStruct((1, 2), jnp.int32)
        w_big = jax.ShapeDtypeStruct((1024, 2), jnp.float32)
        init_big = jax.ShapeDtypeStruct((1024, width), jnp.bfloat16)
        assert routed_k.routed_kernel(r_s, t_big, output=jnp.bfloat16) == "rime"
        assert routed_k.routed_kernel(r_s, t_tiny, output=jnp.bfloat16) == "xla"
        assert routed_k.routed_kernel(r_s, t_big, w_big, output=jnp.bfloat16) == "xla"
        assert routed_k.routed_kernel(r_s, t_big, w_big, initial=init_big, output=jnp.bfloat16) == "xla"
        with generation.chosen(routed_sum="rime"):
            assert routed_k.routed_kernel(r_s, t_big, w_big, initial=init_big, output=jnp.bfloat16) == "rime"
    # On XLA `sm103`, weighted forward combines stay on XLA by default while unweighted backward pulls still
    # use `rime.gather_row`; explicit `routed_sum="rime"` lowers both weighted combines to `rime.gather_row`.
    auto_weighted = [c for c in kernel_calls(low_auto, unrun=True)
                     if c.kind == "rime" and c.name == "gather_row"
                     and 'kind = "gather_sum"' in c.config and 'has_weights = true' in c.config]
    assert not auto_weighted, auto_weighted
    rime_weighted = [c for c in kernel_calls(low_rime, unrun=True)
                     if c.kind == "rime" and c.name == "gather_row"
                     and 'kind = "gather_sum"' in c.config and 'has_weights = true' in c.config]
    table_shapes = {c.signature[0][1][0] for c in rime_weighted}
    assert (shards * count, top_k) in table_shapes, (table_shapes, rime_weighted)
    assert (count, shards) in table_shapes, (table_shapes, rime_weighted)
    comp = low_auto.compile()
    r2a_rows = [int(np.prod(each.dims[:-1])) for each in hlo_instructions(comp).values()
                if each.op == "ragged-all-to-all" and each.element in ("bf16", "f32")
                and len(each.dims) == 2 and each.dims[-1] == width]
    assert r2a_rows and max(r2a_rows) <= shards * count, r2a_rows

    # 2-device CPU fwd+bwd parity vs global dispatch (`shards=2 < top_k=8`, with `initial` + drops).
    cpu_mesh = MeshSpec(expert=2).build(jax.devices()[:2])
    rng = np.random.default_rng(21593)
    tok = 16
    x_a = jnp.asarray(rng.normal(size=(shards * tok, 16)) * 0.2, jnp.bfloat16)
    w_a = jnp.asarray(jax.nn.softmax(rng.normal(size=(shards * tok, top_k)), axis=-1), jnp.float32)
    idx_a = jnp.asarray(rng.integers(0, 16, size=(shards * tok, top_k)), jnp.int32)
    init_a = jnp.asarray(rng.normal(size=(shards * tok, 16)) * 0.2, jnp.bfloat16)
    cot_a = jnp.asarray(rng.normal(size=(shards * tok, 16)), jnp.float32)
    for cap in (None, 0.75):
        ex = ExpertMLP(num_experts=16, hidden_features=12, out_features=16, dtype=jnp.bfloat16,
                       dispatch="exchange", capacity_factor=cap)
        gl = ExpertMLP(num_experts=16, hidden_features=12, out_features=16, dtype=jnp.bfloat16,
                       dispatch="global", capacity_factor=cap)
        base_v = nn.unbox(ex.init(jax.random.key(3), x_a, w_a, idx_a))
        ex_axes = boxed_axes(jax.eval_shape(ex.init, jax.random.key(3), x_a, w_a, idx_a))

        def run_mode(layer, *, _axes=ex_axes, _vars=base_v):
            def loss_fn(v, xi, wi, ii, ini, ci):
                out = jnp.asarray(layer.apply(v, xi, wi, ii, initial=ini))
                return jnp.sum(out.astype(jnp.float32) * ci), out

            with (jax.set_mesh(cpu_mesh), nn.logical_axis_rules(DEFAULT_RULES),
                  placing(layout), boxed(_axes)):
                v_sh = jax.tree.map(jax.device_put, _vars, layout.shardings(cpu_mesh, _vars))
                sh_row = NamedSharding(cpu_mesh, P("expert", None))
                return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 4), has_aux=True))(
                    v_sh, jax.device_put(x_a, sh_row), jax.device_put(w_a, sh_row),
                    jax.device_put(idx_a, sh_row), jax.device_put(init_a, sh_row),
                    jax.device_put(cot_a, sh_row))

        (got_l, got_o), got_g = run_mode(ex)
        (ref_l, ref_o), ref_g = run_mode(gl)
        assert_rows_near(np.asarray(got_o, np.float32), np.asarray(ref_o, np.float32),
                         f"21593 cap={cap} out", scaled=2e-2)
        assert_rows_near(np.asarray([[got_l]], np.float32), np.asarray([[ref_l]], np.float32),
                         f"21593 cap={cap} loss", scaled=2e-2)
        for pos, (gg, rg) in enumerate(zip(jax.tree.leaves(got_g), jax.tree.leaves(ref_g), strict=True)):
            assert_rows_near(np.asarray(gg, np.float32).reshape(-1, gg.shape[-1]),
                             np.asarray(rg, np.float32).reshape(-1, rg.shape[-1]),
                             f"21593 cap={cap} grad[{pos}]", scaled=3e-2)


@pytest.mark.mesh(devices=4)
def test_overflow_exchange_backward_on_explicit_expert_tensor_mesh():
    """Row 21828: overflow_rounds backward on Explicit expert+tensor mesh preserves tensor-sharded bank
    cotangent placements in `while_loop` carry (`zero_like` / `zero_cotangent`)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.sharding import boxed, boxed_axes, placing, stored_on
    from dew.training import Layout

    et_mesh = MeshSpec(expert=2, tensor=2, explicit=("expert", "tensor")).build(jax.devices()[:4])
    layout = Layout(min_shard=1)
    et_rng = np.random.default_rng(21828)
    et_x = jnp.asarray(et_rng.normal(size=(16, 16)) * 0.2, jnp.float32)
    et_w = jnp.asarray(jax.nn.softmax(et_rng.normal(size=(16, 2)), axis=-1), jnp.float32)
    # Skew all rank-0 routes to rank-1 experts (2, 3) to force multi-round overflow_rounds.
    et_idx = jnp.asarray([[2, 3]] * 8 + [[0, 1]] * 8, jnp.int32)
    et_cot = jnp.asarray(et_rng.normal(size=(16, 16)), jnp.float32)
    et_ex = ExpertMLP(num_experts=4, hidden_features=16, out_features=16, dtype=jnp.float32,
                      dispatch="exchange")
    et_gl = ExpertMLP(num_experts=4, hidden_features=16, out_features=16, dtype=jnp.float32,
                      dispatch="global")
    et_v = nn.unbox(et_ex.init(jax.random.key(9), et_x, et_w, et_idx))
    et_axes = boxed_axes(jax.eval_shape(et_ex.init, jax.random.key(9), et_x, et_w, et_idx))

    def _run_et(layer):
        def loss_fn(v, xi, wi, ii, ci):
            out = jnp.asarray(layer.apply(v, xi, wi, ii))
            return jnp.sum(out * ci), out

        with jax.set_mesh(et_mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(et_axes):
            auto_sh = layout.shardings(stored_on(et_mesh), et_v)
            v_sh = jax.tree.map(lambda a, s: jax.device_put(a, NamedSharding(et_mesh, s.spec)), et_v, auto_sh)
            sh_row = NamedSharding(et_mesh, P("expert", None))
            return jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(
                v_sh, jax.device_put(et_x, sh_row), jax.device_put(et_w, sh_row),
                jax.device_put(et_idx, sh_row), jax.device_put(et_cot, sh_row))

    (et_gl_l, et_gl_o), et_gl_g = _run_et(et_gl)
    (et_ex_l, et_ex_o), et_ex_g = _run_et(et_ex)
    assert_rows_near(np.asarray(et_ex_o, np.float32), np.asarray(et_gl_o, np.float32), "21828 out",
                     scaled=1e-4)
    assert_rows_near(np.asarray([[et_ex_l]], np.float32), np.asarray([[et_gl_l]], np.float32), "21828 loss",
                     scaled=1e-4)
    for pos, (gg, rg) in enumerate(zip(jax.tree.leaves(et_ex_g), jax.tree.leaves(et_gl_g), strict=True)):
        assert_rows_near(np.asarray(gg, np.float32).reshape(-1, gg.shape[-1]),
                         np.asarray(rg, np.float32).reshape(-1, rg.shape[-1]),
                         f"21828 grad[{pos}]", scaled=1e-4)
