"""A loop bridge's calibration a checkpoint an earlier Dew wrote holds among its parameters, stepped by its
optimizer, or in a frozen split (a LoRA run's base, recorded apart in the store), where the run holds it
among its constants (`dew.nn.pass_rules`'s `legacy_collections`, `dew.checkpoints._legacy.Migration.moved`,
row 19376)."""

import dataclasses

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
from dew.state import REPLICA_FIELDS, Replicas, TrainState

TOKENS = jax.random.randint(jax.random.key(0), (2, 12), 0, 64)
BRIDGED = CausalTransformer(**{**TINY_DECODER, "vocab_size": 64, "tie_embeddings": False, "loop": Loop(
    3, step_norm=False, rule=ResidualReads(1, PassReads(3), bridge_init=0.08, bridge_rank=4))})


def stepped(variables: dict, params: dict, groups: int | None = None) -> TrainState:
    """A train state at its first step holding `variables`, with an Adam's moments of `params` one step in;
    with `groups`, their DiLoCo replicas' inner state (`Replicas`), stacked over them."""
    optimizer = optax.adam(1e-3)
    _, moments = optimizer.update(jax.tree.map(lambda leaf: jnp.full_like(leaf, 0.5), params),
                                  optimizer.init(params), params)
    zero = jnp.zeros((), jnp.int32)
    state = TrainState(step=jnp.ones((), jnp.int32), microstep=zero, updates=zero, variables=variables,
                       opt_state=moments, ema=None, key=jax.random.key(0), scale=None,
                       window_size=jnp.ones((), jnp.int32))
    if groups is None:
        return state
    inner = Replicas(**{name: jax.tree.map(lambda leaf: jnp.stack([leaf] * groups), getattr(state, name))
                        for name in REPLICA_FIELDS})
    return dataclasses.replace(state, inner=inner)


@pytest.mark.parametrize("held", ["params", FROZEN, "inner"])
def test_a_bridges_calibration_an_earlier_dew_held_apart_resumes_among_its_constants(tmp_path, held):
    """A step holding a bridge's calibration among its parameters, its optimizer's moments of it beside them
    (as a Dew before the calibration moved to the constants wrote it), in a frozen split the step records
    apart in its store, or among a DiLoCo group's parameters (`TrainState.inner`, a `Replicas`), restores
    through the run's template: the calibration among its constants exactly as the step holds it, the
    moments the template's own, none of the calibration's kept, each the step's; and the decoder over it
    computes and learns as it does over the run's own layout. A read of the step's variables in a narrower
    storage reads the calibration in the dtype it was stored in, as the constants it restores among
    (rows 19376, 19430, 19432)."""
    variables = nn.unbox(BRIDGED.init(jax.random.key(0), TOKENS))
    params = variables["params"]
    calibration = {name: jnp.asarray(leaf) + 0.25
                   for name, leaf in variables["constants"]["loop_bridge"].items()}
    own = {**variables, "constants": {**variables["constants"], "loop_bridge": calibration}}
    # The step's other constants as the run's, its calibration elsewhere.
    others = {name: tree for name, tree in own["constants"].items() if name != "loop_bridge"}
    if held == FROZEN:
        earlier_params = params
        earlier = {**own, "constants": others, FROZEN: {"loop_bridge": calibration}}
    else:
        earlier_params = {**params, "loop_bridge": {**params["loop_bridge"], **calibration}}
        earlier = {**own, "constants": others, "params": earlier_params}
    earlier = {name: tree for name, tree in earlier.items() if tree}
    groups = 2 if held == "inner" else None
    state = stepped(own, params, groups)
    template = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), state)
    saved = (dataclasses.replace(stepped(own, params), inner=stepped(earlier, earlier_params, groups).inner)
             if groups else stepped(earlier, earlier_params))
    with Checkpoints(str(tmp_path / "run")) as checkpoints:
        checkpoints.save(1, saved)
        checkpoints.wait()
        restored, _ = checkpoints.restore(template)
        reads = [checkpoints.variables(step=1, param_dtype=jnp.bfloat16, on_host=on_host)
                 for on_host in (False, True)]
    kept, asked = restored, state
    if groups:
        assert restored.inner is not None and state.inner is not None
        kept, asked = restored.inner, state.inner
    for name, leaf in calibration.items():
        want = jnp.stack([leaf] * groups) if groups else leaf
        np.testing.assert_array_equal(np.asarray(kept.variables["constants"]["loop_bridge"][name]),
                                      np.asarray(want), err_msg=name)
        for read in reads:
            # The run's own variables, a group's apart, hold it among their constants.
            stored = read["constants" if groups else held]["loop_bridge"][name]
            assert stored.dtype == leaf.dtype, (name, stored.dtype)
            np.testing.assert_array_equal(np.asarray(stored), np.asarray(leaf), err_msg=name)
    assert jax.tree.structure(kept.opt_state) == jax.tree.structure(asked.opt_state)
    for (path, got), want in zip(jax.tree_util.tree_leaves_with_path(kept.opt_state),
                                 jax.tree.leaves(asked.opt_state), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=jax.tree_util.keystr(path))

    def loss(trainable, held):
        return jnp.sum(jnp.square(BRIDGED.apply({**held, "params": trainable}, TOKENS)))

    for got, want in zip(jax.value_and_grad(loss)(restored.variables["params"], restored.variables),
                         jax.value_and_grad(loss)(own["params"], own), strict=True):
        jax.tree.map(np.testing.assert_array_equal, got, want)
    assert int(restored.step) == 1
