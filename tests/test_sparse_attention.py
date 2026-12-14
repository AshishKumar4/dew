"""DeepSeek sparse attention executed over the selection, not a mask.

`sparse_latent_attention` attends each query's top-k keys in MLA's latent
space. The reference is the attention the V3.2 reference computes: expanded
keys and values under the selection folded into a `[B, S, T]` mask, which
`tests/test_mla.py` holds against transformers 5.16.1 (the V3.2 fixture's
seven tokens exceed its top-k of four, so that parity test runs this path).
The selection is on par with it from the reference in float64 over drawn
inputs (check 1, tests/reference_error.py), and a dropped-out adapter's call,
which keeps the masked kernel, with the masked kernel's call: two programs,
which XLA holds to no common bits. A quantized kv_b_proj's call is still held
to the masked kernel's bit for bit: its FP8 rounding of the latents parts
float32 from float64 at 7 seeds of 1024 (the input scale's, on armada), a
whole FP8 step at an element, so check 1's control did not resolve within
512 seeds; its draw needs a margin on those roundings, the frozen product's
cotangents' too, first.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from reference_error import as_given, assert_as_exact, dew_path, widened

from dew.lora import LoRA
from dew.nn.kernels.generation import device_generation
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.sparse_selection import selection_mask, top_k_selection
from dew.quantization import QUANTIZATION, InputQuantization

HEADS, RANK, NOPE, ROPE, VALUE = 4, 24, 16, 8, 12


def pieces(length, batch=2, seed=0, rank=RANK, rope=ROPE):
    keys = jax.random.split(jax.random.key(seed), 7)
    q_nope = jax.random.normal(keys[0], (batch, length, HEADS, NOPE))
    q_rot = jax.random.normal(keys[1], (batch, length, HEADS, rope))
    latent = jax.random.normal(keys[2], (batch, length, rank))
    rot = jax.random.normal(keys[3], (batch, length, rope))
    key_weight = jax.random.normal(keys[4], (rank, HEADS, NOPE)) / np.sqrt(rank)
    value_weight = jax.random.normal(keys[5], (rank, HEADS, VALUE)) / np.sqrt(rank)
    scores = jax.random.normal(keys[6], (batch, length, length))
    return q_nope, q_rot, latent, rot, key_weight, value_weight, scores

SEEDS = {'selection': 8, 'templated selection': 8, 'packed selection': 8, 'sparse layer': 8,
         'dropped-out adapter': 16,
         'act-quantized kv_b_proj': 8, 'weight-quantized kv_b_proj': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""


def causal_selection(scores, top_k, segments=None):
    length = scores.shape[-1]
    keep = jnp.tril(jnp.ones((length, length), bool))[None]
    if segments is not None:
        keep = keep & (segments[:, :, None] == segments[:, None, :]) & (segments[:, :, None] != 0)
    return top_k_selection(scores, keep, top_k)


@attending("reference")
def test_the_layer_runs_the_selection_and_matches_its_masked_kernel():
    """The V3.2 layer past its top-k takes the sparse path; an open `qk`
    collection sends the same call through the masked dense kernel, on par
    (check 1), its truth that kernel in float64."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    variables = layer.init(jax.random.key(3), jnp.zeros((2, 21, 32)))

    def masked(variables, hidden):
        return layer.apply(variables, hidden, mutable=["qk"])[0]

    assert_as_exact(jax.jit(partial(layer.apply, variables)), jax.jit(partial(masked, variables)),
                    hidden_draw, 'sparse layer', seeds=SEEDS['sparse layer'],
                    truth_fn=partial(masked, widened(variables)))


def hidden_draw(seed):
    """Check 1's draw of a layer's hidden states."""
    return (jax.random.normal(jax.random.fold_in(jax.random.key(2), seed), (2, 21, 32)),)


@attending("reference")
def test_an_adapter_dropping_out_kv_b_proj_keeps_the_masked_kernel():
    """LoRA dropout on kv_b_proj draws a mask per token and latent dimension.
    The absorbed path applies kv_b_proj to the identity, where the same draw
    would be one mask for every token, so such a training call runs the
    masked kernel: on par (check 1) with the same call with `qk` open, rng for
    rng, its truth that call in float64 under the same mask. The rate is a
    float32, so the mask draws float32 uniforms under x64 too: a float rate
    would draw float64 ones from other bits, another mask."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    adapter = LoRA(rank=4, modules=("kv_b_proj",), alpha=8.0, dropout=np.float32(0.5)).apply(
        layer, layer.init(jax.random.key(3), jnp.zeros((2, 21, 32))), key=3)
    adapted, variables = adapter.model, adapter.variables
    factor = variables["params"]["kv_b_proj"]["lora_B"]
    variables["params"]["kv_b_proj"]["lora_B"] = jax.random.normal(jax.random.key(4), factor.shape)
    rngs = {"dropout": jax.random.key(5)}

    def masked(variables, hidden):
        return adapted.apply(variables, hidden, rngs=rngs, mutable=["qk"])[0]

    assert_as_exact(jax.jit(lambda hidden: adapted.apply(variables, hidden, rngs=rngs)),
                    jax.jit(partial(masked, variables)), hidden_draw, 'dropped-out adapter',
                    seeds=SEEDS['dropped-out adapter'], truth_fn=partial(masked, widened(variables)))


@attending("reference")
@pytest.mark.parametrize("quantized", ["input", "frozen"])
def test_a_quantized_kv_b_proj_keeps_the_masked_kernel(quantized):
    """A checkpoint's FP8 input scale at kv_b_proj, or a frozen FP8 product
    there, rounds the latents themselves. The absorbed path applies kv_b_proj
    to the identity, where the rounding would land on the identity instead,
    so such a call runs the masked kernel: its output and every gradient are
    the same call's with `qk` open."""
    layer = MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)
    hidden = jax.random.normal(jax.random.key(2), (2, 21, 32))
    variables = layer.init(jax.random.key(3), hidden)
    if quantized == "input":
        record = InputQuantization(sites=(("kv_b_proj", "fp8"),))
        held = {"kv_b_proj": {"fp8_input_scale": jnp.asarray(0.01, jnp.float32)}}
    else:
        record = InputQuantization(frozen_fp8=("kv_b_proj",), measured_on=device_generation())
        held = record.packed(variables["params"])
    model = record.apply(layer)
    cotangent = jax.random.normal(jax.random.key(4), hidden.shape)

    def run(*, qk: bool):
        def loss(params, x):
            tree = {"params": params, QUANTIZATION: held}
            output = model.apply(tree, x, mutable=["qk"])[0] if qk else model.apply(tree, x)
            return jnp.sum(output * cotangent), output

        (_, output), gradients = jax.value_and_grad(loss, (0, 1), has_aux=True)(variables["params"], hidden)
        return output, gradients

    for sparse, masked in zip(jax.tree.leaves(run(qk=False)), jax.tree.leaves(run(qk=True)), strict=True):
        np.testing.assert_array_equal(np.asarray(sparse), np.asarray(masked))


def latent_layer() -> MultiHeadLatentAttention:
    """The V3.2 layer the quantized kv_b_proj checks run, its selection narrower than its keys."""
    return MultiHeadLatentAttention(
        emb_features=32, num_heads=HEADS, max_seq_len=64, q_lora_rank=16, kv_lora_rank=RANK,
        qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, v_head_dim=VALUE,
        index_topk=5, index_n_heads=2, index_head_dim=16)


def produced_shapes(jaxpr) -> set[tuple[int, ...]]:
    """Every shape an equation of `jaxpr`, or of a program nested in one, produces."""
    shapes = set()
    for equation in jaxpr.eqns:
        shapes |= {tuple(var.aval.shape) for var in equation.outvars if hasattr(var.aval, "shape")}
        for parameter in equation.params.values():
            for nested in parameter if isinstance(parameter, tuple | list) else (parameter,):
                program = getattr(nested, "jaxpr", nested)
                if hasattr(program, "eqns"):
                    shapes |= produced_shapes(program)
    return shapes


@attending("reference")
@pytest.mark.parametrize("weight_only", [False, True], ids=["act", "weight"])
def test_a_qwix_quantized_kv_b_proj_attends_as_its_latents_allow(weight_only):
    """Qwix's fake-quantized products at kv_b_proj (`dew.quantization.Quantization`). Quantizing their
    activations rounds kv_b_proj's input, the latents themselves; the absorbed path applies kv_b_proj
    to the identity, where the rounding would land on the identity instead, so such a call runs the
    masked kernel, whose logits are `[B, H, S, T]`. Weight-only, the product stays linear in the
    latents, and the absorbed path reads the quantized matrix itself, so the call stays on the
    selection and holds no such logits. Either is on par (check 1) with the same call with `qk` open,
    its truth that call in float64, each seed drawing its own weights."""
    pytest.importorskip("qwix")
    from dew.quantization import Quantization

    layer = latent_layer()
    model = Quantization(patterns=("kv_b_proj",), weight_only=weight_only).apply(layer)
    init = jax.jit(layer.init)

    def draw(seed):
        return (init(jax.random.key(seed), jnp.zeros((2, 21, 32))), *hidden_draw(seed))

    def masked(variables, hidden):
        return model.apply(variables, hidden, mutable=["qk"])[0]

    traced = jax.make_jaxpr(model.apply)(*draw(0))
    assert ((2, HEADS, 21, 21) in produced_shapes(traced.jaxpr)) == (not weight_only)
    label = 'weight-quantized kv_b_proj' if weight_only else 'act-quantized kv_b_proj'
    assert_as_exact(jax.jit(model.apply), dew_path(jax.jit(masked)), draw, label, seeds=SEEDS[label],
                    truth_fn=as_given(lambda variables, hidden: masked(widened(variables), hidden)))


@attending("reference")
def test_a_provider_dew_did_not_configure_keeps_kv_b_proj_on_the_masked_kernel():
    """A model quantized through `quantize_with` by a provider of its caller's own, under the caller's
    opaque cache key (here 7), computes under no Dew quantization whose rules a layer can read, so MLA
    takes kv_b_proj to be quantized however the provider may: it runs the masked kernel, computing the
    same call with `qk` open bit for bit."""
    qwix = pytest.importorskip("qwix")
    from dew.quantization import quantize_with

    layer = latent_layer()
    provider = qwix.QtProvider([qwix.QtRule(module_path="kv_b_proj", weight_qtype="int8", act_qtype="int8")])
    model = quantize_with(layer, provider, key=7)
    variables, hidden = layer.init(jax.random.key(3), jnp.zeros((2, 21, 32))), hidden_draw(0)[0]
    np.testing.assert_array_equal(np.asarray(model.apply(variables, hidden)),
                                  np.asarray(model.apply(variables, hidden, mutable=["qk"])[0]))


def test_a_querys_empty_selection_slots_leave_the_next_querys_keys_alone():
    """A selection's -1 slots (`top_k_selection` leaves them where fewer keys are allowed than the top
    k) mark no key in `selection_mask`, so packed documents keep their own keys: the second query, the
    first of its document, sees its own key alone and never the first query's key 0."""
    segments = jnp.asarray([[1, 2, 2, 2]])
    indices = causal_selection(jnp.zeros((1, 4, 4)), 2, segments)
    np.testing.assert_array_equal(np.asarray(indices)[0, :2], [[0, -1], [1, -1]])
    expected = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0]], bool)
    np.testing.assert_array_equal(np.asarray(jax.jit(selection_mask, static_argnums=1)(indices, 4))[0],
                                  expected)


def test_a_window_selections_ordered_runs_are_its_selected_runs():
    """`ordered_runs`, one 16-bit sort a query, of a top-k selection of a row's windows (runs in key order
    as their indices, apart: QSA's, `qsa_runs`) beside each query's own run past them, empty for some, are
    the general `selected_runs` of it bit for bit: its windows' runs sorted, its own next, its empty slots
    after."""
    from dew.nn.sparse_selection import ordered_runs, selected_runs

    rng = np.random.default_rng(16707)
    rows, queries, windows, picks, ratio = 3, 7, 9, 4, 4
    bounds = np.stack([np.arange(windows) * ratio, np.arange(windows) * ratio + ratio], axis=-1)
    scores = rng.standard_normal((rows, queries, windows)).astype(np.float32)
    complete = rng.random((rows, queries, windows)) < 0.6
    selected = top_k_selection(jnp.asarray(scores), jnp.asarray(complete), picks)
    start = np.where(complete, bounds[:, 1], 0).max(axis=-1)
    stop = start + rng.integers(0, 3, start.shape)
    own = jnp.asarray(np.stack([start, stop], axis=-1).astype(np.int32))
    bounds = jnp.asarray(np.broadcast_to(bounds, (rows, windows, 2)).astype(np.int32))
    np.testing.assert_array_equal(np.asarray(ordered_runs(selected, bounds, own)),
                                  np.asarray(selected_runs(selected, bounds, own=own, causal=False)))


@pytest.mark.mesh(devices=2)
def test_a_selections_key_runs_are_each_rows_own_where_an_explicit_axis_splits_its_rows():
    """`selected_runs` of a selection whose rows an Explicit axis splits (a gathered loop's step, row 16548),
    with each query's own run and without: each row's runs, sorted, a repeat and an empty run after the
    rest, are the runs of the same rows unplaced, bit for bit, split as the selection is; its sorts' iotas
    were asked to be placed as the selection is."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.sparse_selection import selected_runs

    rng = np.random.default_rng(16548)
    rows, queries, entries, blocks = 4, 6, 3, 5
    selected = rng.integers(-1, blocks, (rows, queries, entries)).astype(np.int32)
    bounds = np.stack([np.arange(blocks) * 2, np.arange(blocks) * 2 + 3], axis=-1).astype(np.int32)
    own = np.broadcast_to(np.stack([np.arange(queries), np.arange(queries) + 1], axis=-1),
                          (rows, queries, 2)).astype(np.int32)
    mesh = jax.make_mesh((2,), ("data",), (AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))
    for given in (None, own):
        alone = selected_runs(jnp.asarray(selected), jnp.asarray(bounds),
                              own=None if given is None else jnp.asarray(given))
        with jax.set_mesh(mesh):
            runs = jax.jit(lambda chosen, mine: selected_runs(chosen, jnp.asarray(bounds), own=mine))(
                jax.device_put(selected, split), None if given is None else jax.device_put(given, split))
        np.testing.assert_array_equal(np.asarray(runs), np.asarray(alone))
        assert runs.sharding.is_equivalent_to(split, runs.ndim)
