"""A training step's decoder stack ties each layer's input to the next layer's parameters (row 15471,
`decoder_stack.layer_boundary`), in place of each of that layer's projections tying its own gathered weights
(`sharding.on_shards`, row 12898), so a layer's weight reduce-scatters overlap the backward of the layer
below rather than hold it."""

import jax
import jax.numpy as jnp
import pytest


@pytest.mark.mesh(devices=2)
def test_a_projection_leaves_out_its_own_tie_only_in_a_layer_its_stack_tied():
    """A projection gathering its weight per shard (`on_shards`'s `gathered`) ties its rows' cotangent to the
    weight's reduced gradient (row 12898), as every projection outside a stack keeps doing (a head's, a vision
    stage's, an encoder's); traced in a layer its stack tied at the layer before (`tied_at_layer`) it leaves
    its own out, the boundary holding that gradient a layer behind instead."""
    from jax.sharding import AxisType, PartitionSpec

    from dew.nn.programs import own_derivative
    from dew.nn.sharding import on_shards, tied_at_layer

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    rows = PartitionSpec("data")

    def projected(x, weight):
        return on_shards(lambda x, weight: x @ weight, rows, (x, weight), gathered={1: rows}).sum()

    def ties() -> int:
        closed = jax.make_jaxpr(projected)(jnp.ones((4, 8), jnp.float32), jnp.ones((8, 8), jnp.float32))
        return sum(own_derivative(equation.primitive) for equation in closed.jaxpr.eqns)

    with jax.set_mesh(mesh):
        alone = ties()
        with tied_at_layer():
            tied = ties()
    assert (alone, tied) == (1, 0), (alone, tied)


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
    """`step_memory.grows_by_depth`: the reduce-scatters bound a layer behind (row 15471) hold one layer of
    unreduced weight gradients at any depth, so a decoder of six blocks holds no more of them than one of
    four, its growth what the forward saves and the added blocks' gradients alone (the two cases whose growth
    from two blocks to four the layer in flight took past that)."""
    from step_memory import grows_by_depth

    grows_by_depth(kind, "plain", copies)


def tied(model, ids: jax.ShapeDtypeStruct | jax.Array, variables) -> int:
    """How many ties (`forms_together`'s calls) `model`'s training forward over `ids` traces, every call's
    body read."""
    import jax.extend.core as jcore

    from dew.nn.derivatives import forms_together

    def counted(body: jcore.Jaxpr) -> int:
        return sum(forms_together(equation) + sum(counted(inner) for inner in jcore.jaxprs_in_params(
            equation.params)) for equation in body.eqns)

    def loss(variables, ids) -> jax.Array:
        logits = model.apply(variables, ids, train=True)
        assert isinstance(logits, jax.Array)
        return logits.sum()

    return counted(jax.make_jaxpr(loss)(variables, ids).jaxpr)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("layer_types", "scan", "axis", "ties"), [
    (("attention",) * 4, "plain", "fsdp", 3), (("attention",), "plain", "fsdp", 0),
    (("attention",) * 4, "scanned", "fsdp", 0), (("attention", "sliding") * 2, "scanned", "fsdp", 0),
    (("sliding",) + ("attention",) * 3, "scanned", "fsdp", 0), (("attention",) * 4, "plain", "data", 0)],
    ids=["four runs of one", "one layer", "one scanned run", "a period scanned",
         "a run of one, then scanned", "weights replicated"])
def test_a_training_stack_ties_a_run_of_one_layer_only_after_another(layer_types, scan, axis, ties):
    """A decoder's training forward over two devices, its run's layout placing its weights (`placing`),
    traced: its stack ties the boundary before a run of one layer that follows another (`tied_runs`,
    `layer_boundary`), so four unrolled layers tie three where the layout places their weights apart (fully
    sharded over `fsdp`), none before a call's first run (a lone layer keeps its projections' own ties,
    row 15471), none across a scanned run (a layer of one then three scanned ties nothing: its
    backward a tie before the scan would hold the next layer's unreduced gradients through), none inside a
    scanned run's body, a period's layers each a run of one there (`within_scanned_run`), and none where
    the layout replicates the weights (an Auto data-parallel mesh's: no reduce-scatter to defer, row 15908).
    Counted as `forms_together`'s calls in the traced forward."""
    from dew.distributed.placement import Layout
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    from dew.nn.sharding import placing

    kinds = {kind: {"window": 4} if kind == "sliding" else {} for kind in set(layer_types)}
    model = CausalTransformer(vocab_size=37, emb_features=32, num_layers=len(layer_types), num_heads=4,
                              mlp_features=64, max_seq_len=16, layer_types=layer_types, kinds=kinds)
    ids = jnp.zeros((2, 8), jnp.int32)
    # A trainer's mesh: its axes Auto, whose layout places the weights (`MeshSpec.build`).
    mesh = jax.make_mesh((2,), (axis,), devices=jax.devices()[:2], axis_types=(jax.sharding.AxisType.Auto,))

    # The layout places each weight by its shape (no axes declared): over fsdp, every weight split; over data,
    # whole on each device.
    with jax.set_mesh(mesh), generation.chosen(layer_scan=scan), placing(Layout(min_shard=1)):
        assert tied(model, ids, model.init(jax.random.key(0), ids)) == ties


def test_a_lone_layers_projections_keep_their_own_ties_and_each_later_layer_trades_them_for_a_boundary():
    """A decoder's training forward over two compile-only H100s at FSDP 2, its projections launched per
    shard and gathering their weights there (`placing` a run's layout, `on_shards`), traced: a one-layer
    decoder's projections tie their own gathered weights (row 12898), no boundary before its lone run (row
    15471: a call's first run had them left out); each layer past the first adds one tie, the
    boundary before it, its projections leaving theirs out (`tied_at_layer`). Counted as `forms_together`'s
    calls."""
    from flax import linen as nn
    from step_memory import MIXER_HEAD, MIXER_LENGTH, MIXER_ROWS, MIXER_WIDTH

    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.sharding import placing
    from dew.training import MeshSpec

    mesh = MeshSpec(fsdp=2).build(compile_only_gpus("sm90", 2, 2**36))
    # Every input abstract: no array is placed on the devices, which only compile. The step-memory guard's
    # decoder (`step_memory`), its products wide enough for a launch per device to take them.
    ids = jax.ShapeDtypeStruct((MIXER_ROWS, MIXER_LENGTH), jnp.int32)

    def ties(layers: int) -> int:
        model = CausalTransformer(vocab_size=512, emb_features=MIXER_WIDTH, num_layers=layers, num_heads=8,
                                  head_dim=MIXER_HEAD, mlp_features=4 * MIXER_WIDTH, max_seq_len=MIXER_LENGTH,
                                  dtype="bfloat16")
        variables = jax.eval_shape(model.init, jax.random.key(0), ids)
        with (jax.set_mesh(mesh), generation.assumed("sm90", portable=True),
              nn.logical_axis_rules(DEFAULT_RULES), placing(Layout(min_shard=1))):
            return tied(model, ids, variables)

    one, two, four = ties(1), ties(2), ties(4)
    assert one > 0 and (two, four) == (one + 1, one + 3), (one, two, four)
