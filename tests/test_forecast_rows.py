"""What a step's backward keeps, as a cold search forecasts it (`dew.training.keeping.named_saves`): the
batch's rows followed off a launch's tags, through a placement and across an expert exchange, each value they
lead priced at their scale (row 21101: a forecast that lost them read 0 bytes and kept nothing in the room
left)."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import ad_checkpoint
from test_plan import rows_of

from dew.nn import programs
from dew.training.keeping import named_saves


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
