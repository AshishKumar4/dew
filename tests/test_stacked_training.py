"""A decoder's own feed-forward blocks stepped in context (dew.objectives.lm.stacking) where its store banks
its layers (each block read and written at its row of the bank, or at its position of a periodic run's,
`StackView.stored_layer`), and an objective that steps them training through the steps: the literal loop,
the decoder and the draws are test_level_stacking's."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from reference_error import assert_as_exact
from test_level_stacking import (
    LENGTH,
    ROWS,
    STACKED,
    STACKING_SEEDS,
    TRUTH,
    VOCAB,
    banked,
    chunk_loop,
    draw,
    stacked,
)

from dew.nn.backbones.decoder_stack import Loop, StackView, stacked_rows
from dew.nn.backbones.layer_names import array_rows
from dew.objectives.lm import LMObjective
from dew.objectives.lm.adaptation import ChunkAdaptation


@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize(("layers", "windows"), [((1,), (3,)), ((0, 1), (3, 6)), ((1, 0), (6, 3))],
                         ids=["one-layer", "faster-first", "slower-first"])
def test_a_banked_stores_blocks_step_as_the_literal_chunk_loop(layers, windows):
    """A store that banks the decoder's two like layers as one run (`banked`, as a store built bank by bank
    holds them) steps its blocks in context at their own windows and rates as the literal chunk loop does
    (`chunk_loop`, check 1): each block read and written at its row of the bank (`StackView.stored_layer`),
    the bank's other rows as stored."""
    adaptation = ChunkAdaptation(window=windows, rate=(0.1, 0.05)[:len(layers)], layers=layers)

    def literal(reference, *, truth):
        return jax.jit(lambda variables, tokens: chunk_loop(reference, variables, tokens, adaptation,
                                                            truth=truth))

    assert_as_exact(jax.jit(stacked(adaptation, STACKED, banked)), literal(STACKED, truth=False), draw,
                    f"banked stacked blocks of layers {layers} at windows {windows}",
                    seeds=STACKING_SEEDS[layers, windows], truth_fn=literal(TRUTH, truth=True))


def staged(variables):
    """`variables` with the decoder's two like layers stacked by stage on one stage as a one-stage fit's state
    holds them (`StackView.stage_form`, `dew.training.stages`), under `stages/layers_0_1`."""
    (site,) = STACKED.stage_sites(variables, 1)
    return {**variables, "params": site.view.stage_form("params", variables["params"], stacked_rows)}


def staged_beside_frozen(variables):
    """`variables` as a one-stage fit that trains the blocks' down projections alone holds them, joined
    into its parameters: those stacked by stage (`staged`), every other leaf, the blocks' gate and up among
    them, on its layer beside them, as its frozen base is held (`dew.training.stages`)."""
    (site,) = STACKED.stage_sites(variables, 1)
    params = dict(variables["params"])
    layers = {name: dict(params[name]) for name in ("layers_0", "layers_1")}
    trained = {name: {"mlp": {"down_proj": layer["mlp"]["down_proj"]}} for name, layer in layers.items()}
    frozen = {name: {**layer, "mlp": {key: value for key, value in layer["mlp"].items()
                                      if key != "down_proj"}} for name, layer in layers.items()}
    stacked_trained = site.view.stage_form("params", trained, stacked_rows)
    return {**variables, "params": {**params, **frozen, **stacked_trained}}


STAGED = {"staged": staged, "beside-frozen": staged_beside_frozen}
"""A one-stage state's stores: its run stacked by stage whole, and its trained leaves alone stacked beside
the frozen ones on their layers, a block's leaves apart between them."""


@attending("xla")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("store", STAGED)
@pytest.mark.parametrize("loop", [None, Loop(2)], ids=["stack", "looped"])
def test_a_one_stage_states_blocks_step_as_its_layers_do(loop, store):
    """A one-stage state holding the decoder's run stacked by stage (`StageLocal` on one stage, a one-stage
    fit's), whole or its trained leaves beside its frozen ones on their layers, a looped block's among them,
    steps its blocks in context read and written where the state holds each leaf (`StackView.stored_layer`,
    a block's leaves joined across the stage's run and its layer): each target's loss on par with the same
    blocks stepped over their layers' store (check 1; train 1527's review: the stored-layer seam looked
    under no `stages`, `no stored layer holds layer 0`, then not past a layer's own entry)."""
    adaptation = ChunkAdaptation(window=(3, 6), rate=(0.1, 0.05), layers=(0, 1))
    model = STACKED.clone(loop=loop)
    assert_as_exact(jax.jit(stacked(adaptation, model, STAGED[store])), jax.jit(stacked(adaptation, model)),
                    draw, f"{store} one-stage blocks of {'a looped' if loop else 'a'} stack",
                    seeds=STACKING_SEEDS[(0, 1), (3, 6)],
                    truth_fn=jax.jit(stacked(adaptation, TRUTH.clone(loop=loop))))


@attending("xla")
def test_a_training_step_continues_pretraining_through_the_blocks_steps():
    """A training step's loss (`LMObjective.loss`, its summed head and z-loss) of a decoder stepping its
    own blocks in context is finite and moves the blocks' starts, as continued pre-training trains them."""
    from dew.objectives.base import Step

    objective = LMObjective(STACKED, LENGTH, adaptation=ChunkAdaptation(window=(3, 6), rate=0.05,
                                                                        layers=(0, 1)), z_loss=1e-4)
    variables = objective.init(jax.random.key(0))
    tokens = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (ROWS, LENGTH + 1)), jnp.int32)

    def loss(params):
        step = Step(jnp.asarray(0), jax.random.key(0), None)
        statistics, _ = objective.loss(params, {"text": tokens}, step)
        return statistics.mean()[0]

    value, gradient = jax.value_and_grad(loss)(variables)
    assert np.isfinite(float(value))
    blocks = gradient["params"]["layers_0"]["mlp"]
    assert any(float(jnp.abs(leaf).max()) > 0 for leaf in jax.tree.leaves(blocks))


FORMS = {
    "scan": (lambda view, layers: view.stack({"params": layers})["params"],
             lambda view, stored: view.unstack({"params": stored})["params"]),
    "staged": (lambda view, layers: view.stage_form("params", layers, stacked_rows),
               lambda view, stored: view.layer_form(stored, array_rows)),
}
"""A one-stage store's two forms of a run, each with its inverse: the scan's own (`StackView.stack`, a bank's
form) and a one-stage state's stacked by stage (`StackView.stage_form`, a one-stage fit's)."""


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("period", [1, 2])
def test_a_runs_layer_is_read_and_written_at_its_row(period, form):
    """A store a run of four layers stacks, whole or by position of its period of two, as the scan reads it
    or stacked by stage as a one-stage state holds it, reads each layer's block at its row
    (`StackView.stored_layer`), and a block written there (`with_stored_layer`) is that layer's alone once
    the run is back on its layers, every other layer as stored (train 1527's review: a stage-local state's
    run was looked for outside `stages`)."""
    stacked, layered = FORMS[form]
    view = StackView(((0, 4),), periods=(period,))
    layers = {f"layers_{index}": {"mlp": {"kernel": jnp.full((2, 3), index, jnp.float32)},
                                  "norm": {"scale": jnp.full(3, -index, jnp.float32)}} for index in range(4)}
    stored = stacked(view, layers)
    for index in range(4):
        np.testing.assert_array_equal(view.stored_layer(stored, index, "mlp")["kernel"],
                                      layers[f"layers_{index}"]["mlp"]["kernel"])
    written = view.with_stored_layer(stored, 3, "mlp", {"kernel": jnp.full((2, 3), 9.0)})
    unstacked = layered(view, written)
    for index in range(4):
        kernel = 9.0 if index == 3 else index
        np.testing.assert_array_equal(unstacked[f"layers_{index}"]["mlp"]["kernel"], jnp.full((2, 3), kernel))
        np.testing.assert_array_equal(unstacked[f"layers_{index}"]["norm"]["scale"],
                                      layers[f"layers_{index}"]["norm"]["scale"])
