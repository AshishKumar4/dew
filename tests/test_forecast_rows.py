"""What a step's backward keeps, as a cold search forecasts it (`dew.training.keeping.named_saves`): the
batch's rows followed off a launch's tags, through a placement and across an expert exchange, each value they
lead priced at their scale (row 21101: a forecast that lost them read 0 bytes and kept nothing in the room
left)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import ad_checkpoint
from test_plan import rows_of

from dew.nn import programs
from dew.training.keeping import named_saves


def test_a_launchs_results_lead_with_the_rows_their_tags_state():
    """A Rime launch states its results' dimensions by a tag on each, its own operation stating none, and the
    batch's rows lead them so. Read off the launch alone, a step's first norm lost its rows and no value past
    it was proven: a cold search forecast 0 bytes from every trace, and nothing was kept in spare room (row
    21101)."""

    from dew.nn.kernels import generation
    from dew.nn.norms import RMSNorm

    norm = RMSNorm(dtype=jnp.bfloat16, implementation="rime")
    tokens = jax.ShapeDtypeStruct((8, 4, 256), jnp.bfloat16)
    params = jax.eval_shape(norm.init, jax.random.key(0), tokens)
    with generation.assumed("sm90"):
        traced = jax.make_jaxpr(lambda params, x: ad_checkpoint.checkpoint_name(
            norm.apply(params, rows_of(x)), "normed").astype(jnp.float32).sum())(params, tokens)
    launched = {each.params["name"] for each in programs.equations(traced.jaxpr)
                if each.primitive.name == "composite"}
    assert "rime.row_norm_fwd" in launched, launched
    saves = named_saves(traced.jaxpr, 0.5)
    assert saves["normed"][0] == 8 * 4 * 256 * 2 // 2, saves


def test_a_placement_hands_each_value_on_as_its_own():
    """A placement hands the rows on as they are (`programs.MOVES`): a sharding constraint, which a step on an
    Explicit mesh puts on its values (row 21101: a two-device hybrid's every named value passed one, and none
    was proven), and a placement of several values, each its own operand's alone, its rows, fill and taint;
    and a value an Explicit mesh places is priced at what a device holds of it."""
    one = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)),
                                     jax.sharding.PartitionSpec())
    placed = jax.make_jaxpr(lambda x: ad_checkpoint.checkpoint_name(
        jax.lax.with_sharding_constraint(rows_of(x), one) * 2.0, "placed").sum())(
        jnp.ones((8, 4), jnp.float32)).jaxpr
    assert "sharding_constraint" in {each.primitive.name for each in programs.equations(placed)}, placed
    assert named_saves(placed, 0.5) == {"placed": (8 * 4 * 4 // 2, 8 * 4)}
    # One placement of several values hands each on as its own: the rows' value as the rows', and a bias
    # broadcast along them as a fill, whose sum with the rows' is charged whole at half the rows
    # (`_leans_on_fill`).

    def mixed(x):
        rows, bias = jax.device_put((rows_of(x), jnp.broadcast_to(jnp.arange(4.0), (8, 4))), jax.devices()[0])
        return (ad_checkpoint.checkpoint_name(rows * 2.0, "rows").sum()
                + ad_checkpoint.checkpoint_name(rows + bias, "biased").sum())

    together = jax.make_jaxpr(mixed)(jnp.ones((8, 4), jnp.float32)).jaxpr
    puts = [each for each in programs.equations(together) if each.primitive.name == "device_put"]
    assert [len(each.invars) for each in puts] == [2], puts
    halved = named_saves(together, 0.5, ratio=0.5)
    assert halved == {"rows": (8 * 4 * 4 // 4, 8 * 4), "biased": (8 * 4 * 4 // 2, 8 * 4)}, halved
    # Placed together, a value charged whole (its sum with a fill) leaves another one beside it scaling.

    def tainting(x):
        rows = rows_of(x)
        biased, doubled = jax.device_put((rows + jnp.broadcast_to(jnp.arange(4.0), (8, 4)), rows * 2.0),
                                         jax.devices()[0])
        return (ad_checkpoint.checkpoint_name(biased * 3.0, "tainted").sum()
                + ad_checkpoint.checkpoint_name(doubled * 3.0, "scaled").sum())

    apart = named_saves(jax.make_jaxpr(tainting)(jnp.ones((8, 4), jnp.float32)).jaxpr, 0.5, ratio=0.5)
    assert apart == {"tainted": (8 * 4 * 4 // 2, 8 * 4), "scaled": (8 * 4 * 4 // 4, 8 * 4)}, apart
    # A value an Explicit mesh places whole on each device (`P()`), its rows lost to none, is a device's
    # whole, not its share of the rows'.
    spec = jax.sharding.PartitionSpec
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:1])
    rowed = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=jax.sharding.NamedSharding(mesh, spec("data")))
    with jax.set_mesh(mesh):
        replicated = jax.make_jaxpr(lambda x: ad_checkpoint.checkpoint_name(
            jax.sharding.reshard(rows_of(x), spec()) * 2.0, "whole").sum())(rowed).jaxpr
    assert named_saves(replicated, 0.5) == {"whole": (8 * 4 * 4, 8 * 4)}


@pytest.mark.mesh(devices=4)
def test_an_experts_projection_of_the_rows_an_exchange_lands_leads_with_the_batchs_rows():
    """The rows an expert exchange lands (`expert_exchange._exchanged`, `ExpertMLP(dispatch='exchange')`) are
    the rows it sends, as it states (`expert_exchange.LANDED`): an expert's projection of them, named, is
    priced at the rows' scale, where the collective, stating nothing, lost them, and every exchanged
    expert's projections went unproven."""
    from jax.sharding import PartitionSpec as P
    from test_moe_exchange import _exchange_mesh

    from dew.nn.expert_exchange import Runs, _exchanged

    share, width = 4, 8

    def shard(x, weight):
        peers, sizes = jnp.arange(4, dtype=jnp.int32), jnp.full(4, share, jnp.int32)
        mine = jnp.full(4, jax.lax.axis_index("expert") * share, jnp.int32)
        runs = Runs(peers * share, sizes, mine)
        landed = _exchanged(rows_of(x), jnp.zeros((4 * share, width), x.dtype), runs, runs, axes=("expert",))
        return ad_checkpoint.checkpoint_name(landed @ weight, "gate_proj").sum()[None]

    mesh = _exchange_mesh()
    step = jax.shard_map(shard, mesh=mesh, in_specs=(P("expert"), P()), out_specs=P("expert"))
    rows, weight = (jax.ShapeDtypeStruct(shape, jnp.float32, sharding=jax.sharding.NamedSharding(mesh, spec))
                    for shape, spec in (((4 * 4 * share, width), P("expert")), ((width, width), P())))
    traced = jax.make_jaxpr(step)(rows, weight).jaxpr
    saves = named_saves(traced, 1.0, ratio=0.5)
    assert saves["gate_proj"][0] == 4 * share * width * 4 // 2, saves
