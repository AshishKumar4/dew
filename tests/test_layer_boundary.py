"""A training step's decoder stack ties each layer's input to the next layer's parameters (row 15471,
`decoder_stack.layer_boundary`), in place of each of that layer's projections tying its own gathered weights
(`sharding.on_shards`, row 12898), so a layer's weight reduce-scatters overlap the backward of the layer
below rather than hold it."""

import jax
import jax.numpy as jnp
import pytest


def test_a_layer_boundary_holds_the_inputs_cotangent_with_the_next_layers_gradients():
    """The boundary passes a layer's input and the next layer's parameters through one tie, values as they
    are: no barrier in the forward, so the next layer's weight gathers are issued as early as before (a
    forward barrier held them until the input existed, row 15471's probe of the step), and one in the
    backward holding the input's cotangent with the parameters' gradients, so the layer below waits on those
    gradients (their reduce-scatters) and on none of its own layer's."""
    import jax.extend.core as jcore
    from flax import linen as nn

    from dew.nn.backbones.decoder_stack import layer_boundary

    layer = nn.Dense(4, use_bias=False)
    variables = layer.init(jax.random.key(0), jnp.ones((2, 4), jnp.float32))

    def loss(x, variables):
        x, params = layer_boundary(x, layer.bind(variables))
        return layer.bind({"params": params})(jnp.tanh(x)).sum()

    def barriers(program: jcore.Jaxpr) -> list[int]:
        # Each barrier the program holds, its calls' among them, by how many operands it holds.
        return [len(equation.invars) for equation in program.eqns
                if equation.primitive is jax.lax.optimization_barrier_p] + [
            count for equation in program.eqns for inner in jcore.jaxprs_in_params(equation.params)
            for count in barriers(inner)]

    x = jnp.ones((2, 4), jnp.float32)
    plain = jax.grad(lambda x, variables: layer.bind(variables)(jnp.tanh(x)).sum(), argnums=(0, 1))(
        x, variables)
    tied = jax.grad(loss, argnums=(0, 1))(x, variables)
    assert jax.tree.all(jax.tree.map(lambda one, other: bool(jnp.array_equal(one, other)), plain, tied))
    assert barriers(jax.make_jaxpr(loss)(x, variables).jaxpr) == []
    backward = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1)))(x, variables).jaxpr
    assert barriers(backward) == [2], barriers(backward)  # the input's cotangent with the kernel's


@pytest.mark.parametrize(("kind", "copies"), [("mamba3", False), ("qsa_attention", True)],
                         ids=["mamba3-no copies", "qsa_attention-copies"])
def test_a_deeper_decoder_holds_no_more_unreduced_gradients_than_the_one_layer_in_flight(kind, copies):
    """`step_memory.holds`: the reduce-scatters bound a layer behind (row 15471) hold one layer of
    unreduced weight gradients at any depth, so a decoder of six blocks holds no more of them than one of
    four, its growth what the forward saves and the added blocks' gradients alone (the two cases whose growth
    from two blocks to four the layer in flight took past that)."""
    from step_memory import holds

    holds(kind, "plain", copies, start=4)


def tied(model, ids: jax.ShapeDtypeStruct | jax.Array, variables) -> int:
    """Count each tie once across all nested calls in the training forward."""
    import jax.extend.core as jcore

    from dew.nn.programs import formed_outputs

    def counted(body: jcore.Jaxpr) -> int:
        return sum(bool(formed_outputs(equation)) + sum(counted(inner) for inner in jcore.jaxprs_in_params(
            equation.params)) for equation in body.eqns)

    def loss(variables, ids) -> jax.Array:
        logits = model.apply(variables, ids, train=True)
        assert isinstance(logits, jax.Array)
        return logits.sum()

    return counted(jax.make_jaxpr(loss)(variables, ids).jaxpr)
