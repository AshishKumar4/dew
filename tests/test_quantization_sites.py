"""A quantized checkpoint in every view of its projection sites.

Each quantized Linear holds its stored weight's codec and its input scale in its own variables, so the
views that rename or restack its scope carry them with its kernel: the scanned stack and the pipeline's
stages, for every checkpoint fixture a codec stores (`quantized_checkpoints`: ModelOpt's, compressed-tensors'
FP8, NVFP4, input-QDQ and integer packings, block FP8; row 178), and the packed query, key and value of the
serving step and every entry method of the model, for the input-QDQ checkpoints. Each view's logits are
held by check 1 to the plain loop's over drawn ids, the truth the loaded model's own float64 forward; the
plain loop is held to each codec's author reference in tests/test_codec_checkpoints.py, and the model
without its input QDQ fails the same check.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from float64_terms import float64_forward
from interop_support import (
    NVFP4_QDQ_CASES,
    clearing_selections,
    nvfp4_qdq_case,
    quantized_checkpoints,
    token_draw,
)
from model_support import attending, scanning, stacked
from reference_error import GateFailure, Inconclusive, as_given, assert_as_exact, dew_path
from serving_support import assert_same_draws

import dew
from dew.interop import Pretrained
from dew.mesh import LayoutRefused
from dew.nn.projections import inference_projections, pending, projection_groups
from dew.nn.protocols import Looped
from dew.nn.sharding import pipeline_microbatches
from dew.quantization import QUANTIZATION
from dew.registry import ModelConfig
from dew.training import Layout, MeshSpec


@pytest.fixture(scope="module", params=NVFP4_QDQ_CASES)
@attending("reference")
def case(request):
    """The checkpoint, loaded, and its reference arrays."""
    directory, reference = nvfp4_qdq_case(request.param)
    return directory, Pretrained.load(directory, dtype="float32"), reference


CHECKPOINTS = quantized_checkpoints()


@pytest.fixture(scope="module", params=CHECKPOINTS, ids=[directory.name for directory in CHECKPOINTS])
@attending("reference")
def stored(request):
    """A codec's checkpoint, loaded."""
    return Pretrained.load(request.param, dtype="float32")


VIEW_SEEDS = 8
"""Each view's declared check-1 seeds against the plain loop, sized by `seeds_for` paired on armada."""
IDS = (2, 8)
"""A drawn batch's rows and tokens."""


def assert_view(model, variables, reference, label, *, prepared=None, draw=None, staged=None):
    """Pass scales as operands to both arms so quantization runs inside the program, as when
    the model is called with the checkpoint tree."""
    draw = draw or token_draw(0xF4, int(reference["ids"].max()) + 1, reference["ids"].shape)
    wide = ModelConfig.from_model(model).with_dtype("float64").build()
    trees = (variables,) if prepared is None else (variables, prepared)

    def plain(weights, ids):
        return model.apply(weights[0], ids)

    def packed(weights, ids):
        return model.apply(weights[1], ids)

    view = staged or (scanning(plain) if prepared is None else packed)
    assert_as_exact(view, dew_path(plain), lambda seed: (trees, *draw(seed)), label, seeds=VIEW_SEEDS,
                    truth_fn=as_given(lambda weights, ids: np.asarray(float64_forward(
                        wide, weights[0], ids)[0])))


def assert_stored_view(loaded, label, *, staged=None):
    draw = clearing_selections(loaded, token_draw(0xF5, loaded.model.vocab_size, IDS), label)
    assert_view(loaded.model, loaded.variables, None, label, draw=draw, staged=staged)


@attending("reference")
def test_without_its_scales_the_model_fails_the_rule_every_view_is_held_to(case):
    """The rule detects a dropped QDQ: the same weights with no input scale fail check 1 against the
    model with them."""
    _, loaded, reference = case
    bare = {name: tree for name, tree in loaded.variables.items() if name != QUANTIZATION}
    with pytest.raises(GateFailure) as failed:
        assert_view(loaded.model, loaded.variables, reference, "without its scales", prepared=bare)
    assert not isinstance(failed.value, Inconclusive)


@attending("reference")
def test_the_scanned_stack_quantizes_each_layer_with_its_own_scales(stored):
    """A scanned run stacks every collection on the layer axis, the scales
    with the kernels, so each layer reads its own."""
    assert_stored_view(stored, "scanned")


def quantized_apart(case):
    """The case's loaded model, its ids, and a copy of its variables whose second layer's query projection
    is left unquantized: layers quantized apart, which one scanned body cannot read alike."""
    _, loaded, reference = case
    variables = jax.tree.map(lambda leaf: leaf, dict(loaded.variables))
    layer = variables[QUANTIZATION]["layers_1"]
    mixer = next(name for name in layer if "q_proj" in layer[name] or "qkv" in layer[name])
    layer[mixer] = {name: leaves for name, leaves in layer[mixer].items() if name != "q_proj"}
    return loaded, reference["ids"].astype(np.int32), variables


@attending("reference")
def test_layers_quantized_apart_run_as_scanned_runs_of_their_own(case):
    """Layers with different scale trees need separate runs. Their forward agrees with the plain
    loop and both forms initialize the same per-layer checkpoint tree."""
    loaded, ids, variables = quantized_apart(case)
    assert_view(loaded.model, variables, case[2], "layers quantized apart, scanned")
    initialized = [scanning(jax.eval_shape)(loaded.model.init, jax.random.key(0), ids),
                   jax.eval_shape(loaded.model.init, jax.random.key(0), ids)]
    assert jax.tree.structure(initialized[0]) == jax.tree.structure(initialized[1])


@attending("reference")
def test_layers_quantized_apart_that_one_bank_holds_are_refused(case):
    """A store that banks a run of like layers holds one array per leaf for all of them, which
    layers quantized apart cannot share: the run stays the one the store holds, and its unlike
    rows are refused by name, rather than read as runs of their own the store does not hold."""
    from dew.nn.backbones.layer_names import group_name

    loaded, ids, variables = quantized_apart(case)
    params = dict(variables["params"])
    with stacked(scanned=True):
        for first, count in loaded.model.bind(loaded.variables).groups:
            if count > 1:
                rows = [params.pop(f"layers_{index}") for index in range(first, first + count)]
                params[group_name(first, count)] = jax.tree.map(lambda *leaves: jnp.stack(leaves), *rows)
        with pytest.raises(ValueError):
            loaded.model.apply({**variables, "params": params}, ids)


@attending("reference")
@pytest.mark.mesh(devices=2)
def test_the_pipeline_stages_quantize_each_layer_with_its_own_scales(stored):
    """Two stages, two microbatches of one row: the stage axis stacks the scales as it stacks the
    kernels. A checkpoint looping a block of its layers (Inkling 2's) runs part of its stack in passes,
    which a pipeline cuts into stages of its own: its staged run is refused (`LayoutRefused`), naming
    the loop."""
    mesh = MeshSpec(stage=2).build(jax.devices()[:2])
    placed = jax.device_put(stored.variables, Layout().shardings(mesh, stored.variables))
    staged = jax.jit(stored.model.apply)

    # Placed on a mesh and run in microbatches by its own program: as given.
    @as_given
    def view(weights, ids):
        with jax.set_mesh(mesh), pipeline_microbatches(2):
            return staged(placed, jnp.asarray(ids, jnp.int32))

    loop = stored.model.loop if isinstance(stored.model, Looped) else None
    if loop is not None and loop.layers is not None:
        with pytest.raises(LayoutRefused) as refused:
            view((stored.variables,), np.zeros((2, 8), np.int32))
        # The stack's first span the loop runs: its prelude's, before the block, where it has one.
        first = loop.layers[0]
        assert f"a loop over layers {(0, first) if first else loop.layers} runs part of the stack" in str(
            refused.value)
        return
    assert_stored_view(stored, "two stages", staged=view)


@attending("reference")
def test_packed_projections_carry_their_members_shared_scale(case):
    """The query, key and value read one input, and the checkpoint scales it
    once for all three, so their packed product quantizes it once: the
    packed tree computes the quantized logits."""
    _, loaded, reference = case
    assert projection_groups(loaded.model, loaded.variables)
    packed = inference_projections(loaded.model, loaded.variables)
    assert_view(loaded.model, loaded.variables, reference, "packed", prepared=packed)


def scaled_apart(loaded):
    """The loaded tree with its first projection group's second member's input scale doubled: members
    that no longer share one quantized input."""
    group = projection_groups(loaded.model, loaded.variables)[0]
    variables = jax.tree.map(lambda leaf: leaf, dict(loaded.variables))
    node = variables[QUANTIZATION]
    for part in group.path:
        node = node[part]
    member = node[group.members[1]]
    leaf = next(iter(member))
    node[group.members[1]] = {**member, leaf: np.float32(2) * member[leaf]}
    return variables


@attending("reference")
def test_a_generation_over_the_loaded_tree_packs_under_its_one_scale_in_the_call(case):
    """Pack during generation or at load. Projections sharing a scale may use one quantized input.
    After changing one scale they must compute separate inputs in both forms."""
    directory, loaded, reference = case
    ids = reference["ids"].astype(np.int32)[:1, :4]
    borrowed = loaded.text_generation()
    assert pending(loaded.model, loaded.variables)
    prepacked = borrowed.bind(inference_projections(loaded.model, loaded.variables))
    drawn, expected = (task(ids, 3, key=0).host() for task in (borrowed, prepacked))
    np.testing.assert_array_equal(drawn.tokens, expected.tokens)
    np.testing.assert_array_equal(drawn.raw_log_probs, expected.raw_log_probs)
    assert drawn.lengths[0] == 3 and np.isfinite(drawn.raw_log_probs).all()
    generated = dew.pipeline(str(directory), dtype=jnp.float32)(ids, 3, key=0).host()
    assert generated.lengths[0] == 3 and np.isfinite(generated.raw_log_probs).all()
    # Members scaled apart quantize their input each at its own scale (row 4401): the tree prepared to
    # serve computes the logits the loaded tree's members do apart, on par (check 1: `apart` scans its
    # identical layers while the prepared tree packs only the second, leaving its layers unrolled, two
    # programs), and a generation over the loaded tree draws what one over the prepared tree draws.
    apart = scaled_apart(loaded)
    prepared = inference_projections(loaded.model, apart)
    assert_view(loaded.model, apart, reference, "members scaled apart", prepared=prepared)
    drawn, expected = (task(ids, 3, key=0).host() for task in (borrowed.bind(apart), borrowed.bind(prepared)))
    assert_same_draws(drawn, expected)
    assert np.isfinite(drawn.raw_log_probs).all()


