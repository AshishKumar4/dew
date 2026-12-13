"""Expert exchange against global dispatch and MaxText's capacity mask against a slot loop."""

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
    gradient = functools.partial(jax.value_and_grad, argnums=(0, 1, 2), has_aux=True)
    names = ["output", "down", "gate", "up", "tokens", "weights"]

    def run(module, values, given):
        loss = functools.partial(objective, module, jnp.asarray(indices))
        (_, output), grads = jax.jit(gradient(loss))(*values, given)
        return [np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))]

    def held(leaves):
        """The leaves check 1 reads, the weights' gradient at the slots kept."""
        return {name: leaf[kept] if name == "weights" else leaf
                for name, leaf in zip(names, leaves, strict=True)}

    def draw(seed):
        rng = np.random.default_rng([29, seed])
        x = rng.normal(size=(shape["batch"], shape["length"], 8)).astype(np.float32)
        return nn.unbox(dropless.init(jax.random.key(seed), x, weights, indices)), x

    def reference(parameters, x):
        return held(run(dropless, (parameters, x), np.where(kept, weights, 0).astype(np.float32)))

    def widened(parameters, x):
        return jax.tree.map(lambda leaf: jnp.asarray(np.asarray(leaf), jnp.float64), (parameters, x))

    def twin(parameters, x):
        with jax.enable_x64(new_val=True):
            return held(run(dropless.clone(dtype=jnp.float64), widened(parameters, x),
                            np.where(kept, weights, 0).astype(np.float64)))

    def truth(parameters, x):
        with jax.enable_x64(new_val=True):
            def loop(params, tokens, given):
                out = expert_loop(tokens, given, indices, kept, params)
                return jnp.sum(jnp.sin(out)), out

            (_, output), grads = gradient(loop)(*widened(parameters, x), jnp.asarray(weights, jnp.float64))
            return held([np.asarray(leaf) for leaf in jax.tree.leaves((output, grads))])

    layer = dropless.clone(dispatch=dispatch, capacity_factor=shape["factor"])
    spec = CAPACITY_MESHES[mesh]
    mesh = spec.build(jax.devices()[:4])
    if spec.fsdp > 1 and (shape["batch"] % mesh.size == 0 or dispatch == "exchange"):
        # The forward sends bf16 operands, the exchange's rows padded to the mesh before they split. The
        # gather's tangent carries fp32 master directions.
        params, values = draw(0)
        with jax.set_mesh(mesh):
            graph = jax.make_jaxpr(layer.clone(dtype=jnp.bfloat16).apply)(params, values, weights, indices)
        moves = {eq.invars[0].aval.dtype for eq in equations(graph)
                 if eq.primitive is jax.lax.all_gather_p and eq.invars[0].aval.ndim == 3}
        assert moves == {jnp.dtype(jnp.bfloat16)}

    def dropping(parameters, x):
        with jax.set_mesh(mesh):
            leaves = run(layer, (parameters, x), weights)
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
@pytest.mark.parametrize("routing", ["balanced", "skewed"])
def test_an_exchange_cut_into_updates_moves_each_row_where_its_whole_run_moves_it(routing):
    """An exchange whose runs are cut into updates (`moe._exchanged`, as many as a GPU's multiprocessors take
    over the shards, `exchange_updates`) lands every row where XLA's ragged all-to-all of the whole runs lands
    it, and its reverse, the exchange back over the runs each device holds (no exchange of their offsets, no
    mask of the rows written), returns every cotangent as JAX's own transpose of that all-to-all does, bit for
    bit, over an Explicit expert axis: runs of a balanced routing, and of one skewed onto a shard, some
    empty, others shorter than the updates."""
    from jax.sharding import PartitionSpec as P

    from dew.nn.moe import Runs, _exchanged

    table = (np.full((4, 4), 3) if routing == "balanced"
             else np.array([[7, 0, 1, 0], [5, 2, 0, 0], [6, 0, 0, 1], [1, 0, 0, 0]]))
    share, width = int(table.max()), 8
    mesh = _exchange_mesh()

    def moved(operand, updates):
        def shard(operand):
            me = jax.lax.axis_index("expert")
            sizes = jnp.asarray(table, jnp.int32)
            starts = jnp.cumsum(sizes, axis=1) - sizes
            sent = Runs(starts[me], sizes[me], jnp.full((4,), me * share, jnp.int32))
            output = jnp.zeros((4 * share, width), operand.dtype)
            if updates is None:
                return jax.lax.ragged_all_to_all(operand, output, *sent, sizes[:, me], axis_name="expert")
            received = Runs(jnp.arange(4, dtype=jnp.int32) * share, sizes[:, me], starts[:, me])
            return _exchanged(operand, output, sent, received, updates=updates)

        return jax.shard_map(shard, mesh=mesh, in_specs=P("expert"), out_specs=P("expert"))(operand)

    rows = jax.sharding.NamedSharding(mesh, P("expert"))
    operand = jax.device_put(jax.random.normal(jax.random.key(0), (4 * 4 * share, width)), rows)
    cotangent = jax.device_put(jax.random.normal(jax.random.key(1), (4 * 4 * share, width)), rows)
    whole, whole_vjp = jax.vjp(functools.partial(moved, updates=None), operand)
    for updates in (1, 2, 3, 8):
        cut, cut_vjp = jax.vjp(functools.partial(moved, updates=updates), operand)
        assert np.array_equal(np.asarray(cut), np.asarray(whole)), updates
        assert np.array_equal(np.asarray(cut_vjp(cotangent)[0]), np.asarray(whole_vjp(cotangent)[0])), updates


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


def _exchange_shard_of(project):
    """`moe._exchange_shard` of four experts over four shards projected by `project`: its projected rows."""
    from dew.nn.moe import _exchange_shard

    def shard(x, indices, scales, weights):
        return _exchange_shard(project, x, indices, scales, weights, num_experts=4, shards=4,
                               output_dtype=x.dtype, capacity=None)[0]

    return shard


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("routing", sorted(EXCHANGE_ROUTINGS))
def test_an_exchange_takes_the_rounds_its_routing_needs_and_lands_every_slot(routing):
    """A routing whose run from one device to one shard is a token past the balanced share (its slots over
    the shards, `exchange_share`) takes a second round of exchanges and projections; one whose runs outlast a
    round takes a second, each shorter run's update in it starting at that run's end. Every slot lands where
    the per-slot projection puts it, and the rounds' gradients of the tokens, the experts' scales and the
    routing weights are the per-slot projection's, exactly (small integers, whose float32 sums are exact in
    any order): each round's exchange reversed over its own runs (`moe._exchanged`), each reordering by its
    inverse's gather (`moe._permute`)."""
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


def test_an_exchanges_gradient_lowered_for_gpus_moves_its_rows_over_their_own_runs():
    """`moe._exchange_shard`'s gradient lowered for four H100s: every exchange, each round's and its
    reverse's, cuts its runs into more updates than the shards (`exchange_updates`, two blocks on every
    multiprocessor) and moves back over the runs each device holds, with no all-to-all of their offsets
    (`moe._exchanged`), and every reordering of the rows reverses by its inverse's gather (`moe._permute`):
    the program's one scatter of float rows sums each token's routes into its row (`rows_gathered_wide`),
    none a permutation's atomic adds."""
    from jax.extend.mlir import ir
    from jax.sharding import PartitionSpec as P
    from kernel_compile import Expected, lowered_for

    from dew.nn.kernels.lowered import read_operations

    shard = _exchange_shard_of(_exchange_project())

    def loss(x, indices, scales, weights):
        out = jax.shard_map(shard, in_specs=P("expert"), out_specs=P("expert"))(x, indices, scales, weights)
        return jnp.sum(out * out)

    shapes = (jax.ShapeDtypeStruct((64, 16), jnp.float32), jax.ShapeDtypeStruct((64, 2), jnp.int32),
              jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((64, 2), jnp.float32))
    lowered = lowered_for(jax.grad(loss, argnums=(0, 2, 3)), shapes, "sm90",
                          Expected((("expert", 4),), (P("expert"),) * 4, frozenset()))

    def read(operation):
        # Each exchange's offsets, one an update; an all-to-all; a scatter of floats.
        if operation.name == "stablehlo.custom_call":
            target = ir.StringAttr(operation.attributes["call_target_name"]).value
            return ("exchange", ir.RankedTensorType(operation.operands[2].type).shape[0]
                    ) if target == "ragged_all_to_all" else None
        if operation.name == "stablehlo.all_to_all":
            return "all-to-all", None
        if operation.name == "stablehlo.scatter":
            element = ir.RankedTensorType(operation.results[0].type).element_type
            return ("float scatter", None) if isinstance(element, ir.FloatType) else None
        return None

    found = read_operations(lowered, read)
    updates = [count for kind, count in found if kind == "exchange"]
    assert updates and all(count > 4 for count in updates), found
    assert [kind for kind, _ in found if kind != "exchange"] == ["float scatter"], found
