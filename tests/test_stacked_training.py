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

from dew.nn.backbones.decoder_stack import Loop, StackView
from dew.nn.backbones.layer_names import array_rows, on_layers, stacked_rows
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


def _split(view, layers):
    """`layers` as a one-stage state holding its blocks' kernels alone stacked by stage, their biases and the
    norms on their layers beside them (a trained leaf beside frozen ones, a block's leaves apart)."""
    kernels = {name: {"mlp": {"kernel": layer["mlp"]["kernel"]}} for name, layer in layers.items()}
    rest = {name: {"mlp": {"bias": layer["mlp"]["bias"]}, "norm": layer["norm"]}
            for name, layer in layers.items()}
    return {**rest, **view.stage_form("params", kernels, stacked_rows)}


FORMS = {
    "scan": (lambda view, layers: view.stack({"params": layers})["params"],
             lambda view, stored: view.unstack({"params": stored})["params"]),
    "staged": (lambda view, layers: view.stage_form("params", layers, stacked_rows),
               lambda view, stored: on_layers(view, stored, array_rows)),
    "split": (_split, lambda view, stored: on_layers(view, stored, array_rows)),
}
"""A one-stage store's forms of a run, each with its inverse: the scan's own (`StackView.stack`, a bank's
form), a one-stage state's stacked by stage (`StackView.stage_form`, a one-stage fit's), and such a state's
trained leaves alone stacked, the others on their layers (`layer_names.on_layers` joins them)."""


VIEWS = {"one stage": StackView(((0, 4),)), "a period of two": StackView(((0, 4),), periods=(2,)),
         "two stages": StackView(((0, 2),), stages=2)}
"""Views of a run of four stored layers: one stage's, whole or by position of its period of two, and a
pipeline's of two stages, two layers each."""


@pytest.mark.parametrize(("view", "form"), [(view, form) for view in VIEWS for form in FORMS
                                            if VIEWS[view].stages == 1 or form != "scan"])
def test_a_runs_layer_is_read_and_written_at_its_row(view, form):
    """A store a run of four layers stacks, whole or by position of its period of two, as the scan reads it
    or stacked by stage as a one-stage state or a pipeline of two stages holds it, whole or its blocks'
    kernels alone, reads each layer's block at its row (`StackView.stored_layer`, joined across the run and
    the layer; a pipeline's at its stage and its place there, `StackView.run_at`), and a block written there
    (`with_stored_layer`) is that layer's alone once the run is back on its layers, every other layer as
    stored; the reads' and writes' derivatives, data movement alone, land on the layer's own row (train
    1527's review: a stage-local state's run was looked for outside `stages`, then not past a layer's own
    entry; train 1531's review: a pipeline's run was read on one stage alone)."""
    stacked, layered = FORMS[form]
    view = VIEWS[view]
    layers = {f"layers_{index}": {"mlp": {"kernel": jnp.full((2, 3), index, jnp.float32),
                                          "bias": jnp.full(3, 2 * index, jnp.float32)},
                                  "norm": {"scale": jnp.full(3, -index, jnp.float32)}} for index in range(4)}
    stored = stacked(view, layers)
    for index in range(4):
        jax.tree.map(np.testing.assert_array_equal, view.stored_layer(stored, index, "mlp"),
                     layers[f"layers_{index}"]["mlp"])
    block = {"kernel": jnp.full((2, 3), 9.0), "bias": jnp.full(3, 8.0)}
    unstacked = layered(view, view.with_stored_layer(stored, 3, "mlp", block))
    for index in range(4):
        expected = block if index == 3 else layers[f"layers_{index}"]["mlp"]
        jax.tree.map(np.testing.assert_array_equal, unstacked[f"layers_{index}"]["mlp"], expected)
        np.testing.assert_array_equal(unstacked[f"layers_{index}"]["norm"]["scale"],
                                      layers[f"layers_{index}"]["norm"]["scale"])

    def read(stored):
        return sum(jnp.sum(leaf) for leaf in jax.tree.leaves(view.stored_layer(stored, 1, "mlp")))

    def written(stored):
        return sum(jnp.sum(leaf) for leaf in jax.tree.leaves(view.with_stored_layer(stored, 3, "mlp", block)))

    for derivative, layer, held in ((read, 1, 1.0), (written, 3, 0.0)):
        gradients = layered(view, jax.grad(derivative)(stored))
        for index in range(4):
            mlp = gradients[f"layers_{index}"]["mlp"]
            # A read's cotangent reaches its own layer's block alone; a write's leaves every other leaf's.
            own = held if index == layer else 0.0 if derivative is read else 1.0
            for leaf in jax.tree.leaves(mlp):
                np.testing.assert_array_equal(leaf, jnp.full(leaf.shape, own))


@pytest.mark.usefixtures("scanned_stacks")
def test_a_pipelines_prefix_layer_reads_its_shapes_from_its_own_entry_not_a_stage_run_of_its_name():
    """A two-stage store of a decoder whose two first layers (gated delta nets) the stages replicate before
    the four attention layers they hold stacked under `stages`, a stage's run named within its stage as the
    prefix's own run is (`layers_0_1`): the prefix's first layer's shapes (`CausalTransformer.layer_shapes`)
    are its own entry's alone, none of the stage run's (train 1531's review: the decoder's banks were looked
    for under `stages`)."""
    from flax import linen as nn
    from test_serving import DELTA_NET

    from dew.nn.backbones.causal_transformer import CausalTransformer

    model = CausalTransformer(
        vocab_size=VOCAB, emb_features=16, num_layers=6, num_heads=2, num_kv_heads=2, head_dim=8,
        mlp_features=32, max_seq_len=16, dtype="float32",
        layer_types=("linear_attention",) * 2 + ("full_attention",) * 4,
        kinds={"linear_attention": {"mixer": {"class": "gated_delta_net", "fields": DELTA_NET}}})
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32)))["params"]
    (site,) = model.stage_sites({"params": params}, 2)
    staged = {"params": site.view.stage_form("params", params, stacked_rows)}
    held = staged["params"]
    assert "layers_0" in held and "layers_0_1" in held["stages"], list(held)
    shapes = model.bind(staged).layer_shapes()[0]["params"]
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), params["layers_0"])


@pytest.mark.parametrize("written", ["scanned", "plain"])
def test_a_store_of_layers_beside_a_collection_stacked_by_stage_applies_off_its_stage_mesh(written):
    """A store over two stages of four like layers, two a stage, whose parameters are held a layer at a time
    beside another collection the stages hold stacked as a writer under either stack choice stacked it
    (`other/stages/layers_0_1` scanned, a layer each unrolled), applied off its stage mesh under the
    default: its logits are those of its parameters alone, the store's runs read from the collection that
    holds them (train 1560's review, F1: the reader read the runs from `params` alone, which holds none)."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation

    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=4, num_heads=2, num_kv_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16, dtype="float32")
    tokens = jnp.ones((1, 4), jnp.int32)
    params = nn.unbox(model.init(jax.random.key(0), tokens))["params"]
    with generation.chosen(layer_scan=written):
        (site,) = model.stage_sites({"params": params}, 2)
        store = {"params": params, "other": site.view.stage_form("other", params, stacked_rows)}
    np.testing.assert_array_equal(np.asarray(model.apply(store, tokens)),
                                  np.asarray(model.apply({"params": params}, tokens)))


def test_a_pipelines_layer_held_whole_beside_a_collection_its_stages_stack_reads_its_own_entry():
    """A store over two stages of two like layers, one a stage, whose parameters are held a layer at a time
    beside another collection the stages hold stacked (a mixed layout a pipeline stages on entry): the first
    layer's parameter shapes (`CausalTransformer.layer_shapes`) are its own entry's, where the pipeline's
    view read that entry, `layers_0`, as its stage run of the same name and dropped its first axis (the
    confirm review's R3b)."""
    from flax import linen as nn

    from dew.nn.backbones.causal_transformer import CausalTransformer

    model = CausalTransformer(vocab_size=VOCAB, emb_features=16, num_layers=2, num_heads=2, num_kv_heads=2,
                              head_dim=8, mlp_features=32, max_seq_len=16, dtype="float32")
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((1, 4), jnp.int32)))["params"]
    (site,) = model.stage_sites({"params": params}, 2)
    store = {"params": params, "other": site.view.stage_form("other", params, stacked_rows)}
    assert "layers_0" in store["other"]["stages"], list(store["other"]["stages"])
    shapes = model.bind(store).layer_shapes()[0]["params"]
    assert jax.tree.map(lambda leaf: (leaf.shape, leaf.dtype), shapes) == jax.tree.map(
        lambda leaf: (leaf.shape, leaf.dtype), params["layers_0"])
