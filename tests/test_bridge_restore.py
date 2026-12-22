"""A loop bridge's calibration a checkpoint an earlier Dew wrote holds among its parameters, stepped by its
optimizer, or in a frozen split (a LoRA run's base, recorded apart in the store), where the run holds it
among its constants (`dew.nn.pass_rules`'s `legacy_collections`, `dew.checkpoints._legacy.Migration.moved`,
row 19376)."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import TINY_DECODER

from dew.batch import FROZEN
from dew.checkpoints import Checkpoints
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import PassReads, ResidualReads
from dew.state import TrainState

TOKENS = jax.random.randint(jax.random.key(0), (2, 12), 0, 64)
BRIDGED = CausalTransformer(**{**TINY_DECODER, "vocab_size": 64, "tie_embeddings": False, "loop": Loop(
    3, step_norm=False, rule=ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4))})


def stepped(variables: dict, params: dict) -> TrainState:
    """A train state at its first step holding `variables`, with an Adam's moments of `params` one step in."""
    optimizer = optax.adam(1e-3)
    _, moments = optimizer.update(jax.tree.map(lambda leaf: jnp.full_like(leaf, 0.5), params),
                                  optimizer.init(params), params)
    zero = jnp.zeros((), jnp.int32)
    return TrainState(step=jnp.ones((), jnp.int32), microstep=zero, updates=zero, variables=variables,
                      opt_state=moments, ema=None, key=jax.random.key(0), scale=None,
                      window_size=jnp.ones((), jnp.int32))


@pytest.mark.parametrize("held", ["among its parameters", "frozen"])
def test_a_bridges_calibration_an_earlier_dew_held_apart_resumes_among_its_constants(tmp_path, held):
    """A step holding a bridge's calibration among its parameters, its optimizer's moments of it beside them
    (as a Dew before the calibration moved to the constants wrote it), or in a frozen split the step records
    apart in its store, restores through the run's template:
    the calibration among its constants exactly as the step holds it, the moments the template's own, none
    of the calibration's kept, each the step's; and the decoder over it computes and learns as it does over
    the run's own layout."""
    variables = nn.unbox(BRIDGED.init(jax.random.key(0), TOKENS))
    params = variables["params"]
    calibration = {name: jnp.asarray(leaf) + 0.25
                   for name, leaf in variables["constants"]["loop_bridge"].items()}
    own = {**variables, "constants": {**variables["constants"], "loop_bridge": calibration}}
    # The step's other constants as the run's, its calibration elsewhere.
    others = {name: tree for name, tree in own["constants"].items() if name != "loop_bridge"}
    if held == "frozen":
        earlier_params = params
        earlier = {**own, "constants": others, FROZEN: {"loop_bridge": calibration}}
    else:
        earlier_params = {**params, "loop_bridge": {**params["loop_bridge"], **calibration}}
        earlier = {**own, "constants": others, "params": earlier_params}
    earlier = {name: tree for name, tree in earlier.items() if tree}
    state = stepped(own, params)
    template = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), state)
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, stepped(earlier, earlier_params))
        checkpoints.wait()
        restored, _ = checkpoints.restore(template)
    for name, leaf in calibration.items():
        np.testing.assert_array_equal(np.asarray(restored.variables["constants"]["loop_bridge"][name]),
                                      np.asarray(leaf), err_msg=name)
    assert jax.tree.structure(restored.opt_state) == jax.tree.structure(state.opt_state)
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(restored.opt_state),
                                 jax.tree.leaves(state.opt_state), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=jax.tree_util.keystr(path))

    def loss(trainable, held):
        return jnp.sum(jnp.square(BRIDGED.apply({**held, "params": trainable}, TOKENS)))

    for got, want in zip(jax.value_and_grad(loss)(restored.variables["params"], restored.variables),
                         jax.value_and_grad(loss)(own["params"], own), strict=True):
        jax.tree.map(np.testing.assert_array_equal, got, want)
    assert int(restored.step) == 1
