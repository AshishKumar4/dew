"""Every token model's reads give what its own forward gives.

A loss, a probe or a server reads a token model through the capabilities in
`dew.nn.protocols`: `logits`, `hidden_states`, `logits_from_hidden` and
`output_table`. Each read stands for a forward the model already has, and
these tests hold it to that forward: the logits to the call's, the head over
the states to the logits, the table's product (the matrix a tiled loss
contracts, `OutputTable.logits`) or else the exact head to
the logits, the gradients to the call's, and no read writing a cache.

The models are every family Dew loads. `dew.registry.models` holds classes,
and a class is not a family: a `CausalTransformer` is Qwen 3 or Gemma 2 only
once a config fills its fields, and its defaults build a 512-wide model.
The decoder family registry (`dew.interop.hf_decoders.families`) maps each
family's `model_type` to that config, and every family keeps a tiny random
checkpoint under tests/fixtures/hf for its parity tests. The cases are those
checkpoints: each one whose config names a registered family, itself or as
the decoder of a wrapper (`text_config`), loaded by `Pretrained.load` into
the model the loader builds for it, a `CausalTransformer`, a
`MultimodalTransformer` or a `DiffusionGemma`. A source config names its
`architectures` or nests its decoder, so the two DiffusionGemma reference
files that keep only a text config beside the released wrapper's tensors
(read by tests/test_block_diffusion.py through the wrapper) are not
checkpoints. A checkpoint whose `model_type` is the registry name of a Dew
model of its own (DiffusionGemma's) is that model's bundle, whose call
denoises a canvas; its reads stand for its causal encoder's forward, which
the DiffusionGemma tests below hold them to. Every other checkpoint is a
decoder or a wrapper around one, and its call is its logits.

Checkpoints that take the same code path prove nothing twice, so each check
runs on the smallest checkpoint of each path (each wrapper, set of token
mixers and layer kinds, expert routing, head and attention direction a
checkpoint declares), and of those on the paths whose reads went red and one
of each kind a path distinguishes (`WITNESSES`). Every comparison is bitwise, the
logits at both checkpoint dtypes,
because the read and the forward run the same operations on the same operands: the reads run
eagerly, operation by operation, as the forward they are compared with does.
Two programs compiled whole need not agree to the bit even then, since XLA
fuses each program as a whole: one that also returns the statistics the
layers sow (`mutable=True`) moved the tiny Gemma 3's logits (up to 9.2) by
3.3e-6 against the same forward compiled alone.

Beside the families: DiffusionGemma's layer-scalar preparation, a LoRA
adapter on the head, media through the multimodal reads, the JEPA encoders'
representations (test_architectures.py's cases), and the torchax fallback.
The last section holds the denoisers and autoencoders to what they declare:
every registered model built tiny by tests/tiny_models.py's `build_model`
and `tiny_inputs`, which that file's registry-wide parametrization needs.
"""

import dataclasses
import functools
import json
from collections.abc import Callable, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quantized_arms
from architecture_cases import CASES as ARCHITECTURES
from checkpoint_cases import (
    CHECKPOINTS,
    DECODERS,
    FIXTURES,
    LENGTH,
    OWN,
    PATHS,
    ROWS,
    code_path,
    loaded,
    reads,
    tokens,
)
from flax.traverse_util import flatten_dict, unflatten_dict
from jepa_cases import MASK
from model_support import attending, float64_twin, floating_gradient, moved
from reference_error import Followed, Rounded, as_given, assert_as_exact, dew_path, summed_as_run, widened
from tiny_models import build_model, tiny_inputs

from dew.batch import coordinates
from dew.interop import Pretrained
from dew.lora import LoRA
from dew.nn.autoencoders.kl import AutoencoderKL, posterior_latent
from dew.nn.autoencoders.sd_vae import StableDiffusionVAE
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.inputs import ModelInputs
from dew.nn.precision import FP32_SUMS
from dew.nn.protocols import IntervalModel, OutputTable, RequiresText, TimeScaled
from dew.registry import models

# CI runs this file in tasks of its own: torchax renames torch's privateuse1 backend process-wide.
pytestmark = pytest.mark.torchax

DTYPES = ("float32", "bfloat16")


def same(actual, expected) -> None:
    """Every leaf of `actual` the same bits as `expected`'s."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want), strict=True)


def contracted(hidden: jax.Array, table: OutputTable, variables) -> jax.Array:
    """`table.logits`, whose matrix is one of `variables`' own arrays: the
    stored parameter, which a loss keeps, and no copy of it."""
    assert any(table.matrix is leaf for leaf in jax.tree.leaves(variables))
    return table.logits(hidden)


def _cotangent(logits: jax.Array | jax.ShapeDtypeStruct) -> jax.Array:
    return jax.random.normal(jax.random.key(1), logits.shape, logits.dtype)


def gradient(model, variables, tokens, cotangent, **apply) -> dict:
    """The gradient of `<model's output, cotangent>` in every floating parameter, by path
    (`floating_gradient`)."""
    return floating_gradient(lambda held: model.apply(held, tokens, **apply), variables, cotangent)


dtypes = pytest.mark.parametrize("dtype", DTYPES)

WITNESSES = ("diffusion-gemma-workflow", "mimo-v2-flash-tiny", "phi-tiny", "gpt-bigcode-tiny",
             "gemma3-native-tiny", "deepseek-v3-tiny", "deepseek-v4-tiny", "mixtral-tiny", "qwen38-moe-tiny",
             "kimi-linear-tiny", "nemotron-h-tiny", "qwen35-tiny", "lfm3-tiny", "gemma4-tiny-mm",
             "gemma3n-vision-tiny", "modernbert-tiny", "llada2-tiny", "dory-tiny")
"""The code paths the per-path reads are held on: the two whose reads went red (DiffusionGemma's workflow
bundle, MiMo's decode), and one of each kind a path distinguishes: a biased head, multi-query attention, a
local and global decoder, latent attention with routed experts, compressed attention, sparse experts (two
routers), each linear mixer (Kimi's delta attention, Mamba 2, a gated delta net, short convolutions), a
multimodal wrapper of each tower, a bidirectional encoder, a masked diffusion LM and a looped stack."""

WITNESSED = [name for name in PATHS if name in WITNESSES]
"""`WITNESSES` among the paths the checkpoints declare."""


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", WITNESSED)
def test_a_token_models_reads_and_cache_invariance_match_its_forward(name):
    """A token model's `logits`, `logits_from_hidden` and `output_table` contraction agree bit for bit
    with its forward (at both checkpoint dtypes for decoders), and neither `logits` nor `hidden_states`
    writes a `cache` or alters an allocated decode cache."""
    source, read = loaded(name, "float32"), reads(name, "float32")
    model, variables = source.model, source.variables
    if name in DECODERS:
        same(read.logits, model.apply(variables, read.tokens))
        bf16, bf16_read = loaded(name, "bfloat16"), reads(name, "bfloat16")
        same(bf16_read.logits, bf16.model.apply(bf16.variables, bf16_read.tokens))
    same(model.apply(variables, read.hidden, method="logits_from_hidden"), read.logits)
    same(model.apply(variables, read.hidden, method="logits_from_hidden")
         if read.table is None else contracted(read.hidden, read.table, variables), read.logits)

    cache = (model.apply(variables, ROWS, method="init_cache", mutable=["cache"])[1]["cache"]
             if model.causal else None)
    for method in ("logits", "hidden_states"):
        without, written = model.apply(variables, read.tokens, method=method, mutable=True)
        assert "cache" not in written, method
        if cache is not None:
            beside, written_c = model.apply({**variables, "cache": cache}, read.tokens,
                                            method=method, mutable=True)
            same(written_c["cache"], cache)
            same(beside, without)

@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", [name for name in WITNESSED if name in DECODERS])
def test_a_decoders_gradients_through_its_logits_match_its_forwards(name):
    """A decoder's gradients through `logits` match its forward's, bit for bit, each run eagerly as the
    reads are: a test apart from its reads', so each runs its own eager programs (row 7665: together they
    compiled 1,700 to 2,300 programs, 40 to 53 s of a cold run)."""
    source, rows = loaded(name, "float32"), tokens(name, "float32")
    model, variables = source.model, source.variables
    cotangent = _cotangent(jax.eval_shape(lambda: model.apply(variables, rows, method="logits")))
    same(gradient(model, variables, rows, cotangent, method="logits"),
         gradient(model, variables, rows, cotangent))


# DiffusionGemma: the clean read is the causal encoder over the shared tree.


def _text(variables):
    """DiffusionGemma's text tree, in every collection that holds one."""
    return {collection: tree["text"] for collection, tree in variables.items() if "text" in tree}


@attending("reference")
@dtypes
# The model's name alone, the id's last part (the dtype's, `dtypes`) left out: one key with its other tests.
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*(?=-[a-z0-9_+]+$)")
@pytest.mark.parametrize("name", OWN)
def test_the_clean_read_is_the_causal_encoders_forward_over_the_shared_tree(name, dtype):
    """The encoder the canvas shares its tree with, run over the whole
    sequence: the same logits and states as the text model's own forward
    over the text tree, and the gradient its forward gives that tree, with
    none for the parameters only the canvas reads. Packed rows reach it as
    they reach the text model: two documents a row, the second's states
    moved off the unpacked row's. `encode`, the cached commit, still moves
    the cache the clean read leaves alone."""
    source, read = loaded(name, dtype), reads(name, dtype)
    model, variables = source.model, source.variables
    text = _text(variables)
    same(read.logits, model.text.apply(text, read.tokens))
    same(read.hidden, model.text.apply(text, read.tokens, method="hidden_states"))
    boundary, places = LENGTH // 2, jnp.arange(LENGTH)
    shape = read.tokens.shape
    packing = {"coordinates": coordinates(
        segments=jnp.broadcast_to((places >= boundary).astype(jnp.int32), shape),
        positions=jnp.broadcast_to(jnp.where(places >= boundary, places - boundary, places), shape))}
    packed = model.apply(variables, read.tokens, method="hidden_states", **packing)
    same(packed, model.text.apply(text, read.tokens, method="hidden_states", **packing))
    assert not np.array_equal(np.asarray(packed[:, boundary:]), np.asarray(read.hidden[:, boundary:]))
    cotangent = _cotangent(read.logits)
    clean = gradient(model, variables, read.tokens, cotangent, method="logits")
    encoder = gradient(model.text, text, read.tokens, cotangent)
    same({path[1:]: value for path, value in clean.items() if path[0] == "text"}, encoder)
    others = [value for path, value in clean.items() if path[0] != "text"]
    assert others
    assert not any(np.any(np.asarray(value)) for value in others)
    cache = model.apply(variables, ROWS, method="init_cache", mutable=["cache"])[1]["cache"]
    _, written = model.apply({**variables, "cache": cache}, read.tokens, method="encode", mutable=["cache"])
    pairs = zip(jax.tree.leaves(written["cache"]), jax.tree.leaves(cache), strict=True)
    assert not all(np.array_equal(np.asarray(after), np.asarray(before)) for after, before in pairs)


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", OWN)
def test_trainable_layer_scalars_read_the_frozen_tree_moved_without_a_copy(name):
    """The published SFT's model reads each layer's scalar as a parameter,
    where a frozen source keeps it among the constants: the same arrays,
    each scalar moved under its layer's params and every other leaf where
    it was, give the same logits, and the scalars then take a gradient. The
    last layer's scalar scales the stream the final norm divides back out, so
    its gradient is the norm's epsilon term alone, which float32 rounds to
    noise (on an A100, exactly zero); it is taken in float64, which resolves it."""
    source, read = loaded(name), reads(name, "float32")
    model, variables = source.model, source.variables
    trainable = model.with_trainable_layer_scalars()
    moved = model.trainable_variables(variables)
    before = flatten_dict(variables)
    after = flatten_dict(moved)
    scalars = {path for path in before if path[0] == "constants" and path[-1] == "layer_scalar"}
    assert scalars
    expected = {(("params", *path[1:]) if path in scalars else path): leaf for path, leaf in before.items()}
    assert after.keys() == expected.keys()
    assert all(after[path] is leaf for path, leaf in expected.items())
    same(trainable.apply(moved, read.tokens, method="logits"), read.logits)
    with jax.enable_x64(new_val=True):
        learned = gradient(float64_twin(trainable), widened(moved), read.tokens,
                           np.asarray(_cotangent(read.logits), np.float64), method="logits")
    assert all(np.any(np.asarray(learned[path[1:]])) for path in scalars)
    assert trainable.trainable_variables(moved) is moved


# A LoRA adapter on the head.


def _adapted(modules):
    """A tiny untied decoder whose head adds a bias and caps, under an adapter
    on `modules` whose B factors are drawn, so the adapter counts."""
    model = CausalTransformer(vocab_size=97, emb_features=24, num_layers=1, num_heads=3, mlp_features=32,
                              max_seq_len=16, tie_embeddings=False, head_bias=True, final_logit_softcap=5.0)
    tokens = jnp.asarray(np.random.RandomState(0).randint(0, 97, (ROWS, LENGTH)), jnp.int32)
    variables = model.init(jax.random.key(0), tokens)
    variables["params"]["head_bias"] = jax.random.normal(jax.random.key(2), (97,)) / 7
    adapter = LoRA(rank=2, modules=modules).apply(model, variables, key=3)
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jax.random.normal(jax.random.key(4), leaf.shape, leaf.dtype) / 3
        if jax.tree_util.keystr(path).endswith("['lora_B']") else leaf, adapter.variables["params"])
    return model, variables, adapter.model, {**adapter.variables, "params": params}, tokens


@attending("reference")
def test_an_adapter_on_the_head_leaves_no_table_and_the_exact_head_scores_it():
    """The adapted head is `x W + scale (x A) B`, which no stored matrix is,
    so the model gives no table; its exact head over its states is its
    logits, which the adapter moved off the base model's."""
    model, variables, adapted, adapted_variables, tokens = _adapted(("lm_head",))
    assert adapted.apply(adapted_variables, method="output_table") is None
    logits = adapted.apply(adapted_variables, tokens, method="logits")
    hidden = adapted.apply(adapted_variables, tokens, method="hidden_states")
    same(adapted.apply(adapted_variables, hidden, method="logits_from_hidden"), logits)
    same(logits, adapted.apply(adapted_variables, tokens))
    assert not np.array_equal(np.asarray(logits), np.asarray(model.apply(variables, tokens)))


@attending("reference")
def test_an_adapter_off_the_head_keeps_the_table():
    """An adapter on attention leaves the head a stored matrix: the table,
    read through the adapted model's frozen tree, contracts to its logits."""
    model, variables, adapted, adapted_variables, tokens = _adapted(("q_proj",))
    table = adapted.apply(adapted_variables, method="output_table")
    assert table is not None
    logits = adapted.apply(adapted_variables, tokens, method="logits")
    hidden = adapted.apply(adapted_variables, tokens, method="hidden_states")
    same(contracted(hidden, table, adapted_variables), logits)
    assert not np.array_equal(np.asarray(logits), np.asarray(model.apply(variables, tokens)))


# Media through the multimodal reads.

MEDIA = [name for name in CHECKPOINTS
         if (FIXTURES / name / "prompts.json").is_file() and (FIXTURES / name / "raw_images.npy").is_file()]
"""The checkpoints tools/multimodal_reference.py wrote prompts and images
for, beside the reference's own encoding of them."""


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", MEDIA)
def test_media_reach_the_logits_through_the_fused_reads(name):
    """The processor's request, images placed as the writer placed them (one
    in the first row, two in the second, `_encode`): the reads fuse the
    images as the call does, and blank pixels move the logits."""
    source = loaded(name)
    model, variables = source.model, source.variables
    assert source.processor is not None
    images = np.load(FIXTURES / name / "raw_images.npy")
    inputs = source.processor(json.loads((FIXTURES / name / "prompts.json").read_text()),
                              images=[[images[0]], [images[1], images[2]]])
    fields = inputs.kwargs()
    logits = model.apply(variables, inputs.tokens, method="logits", **fields)
    same(logits, model.apply(variables, inputs.tokens, **fields))
    hidden = model.apply(variables, inputs.tokens, method="hidden_states", **fields)
    same(model.apply(variables, hidden, method="logits_from_hidden"), logits)
    conditioning = fields["conditioning"]
    blank = {**fields, "conditioning": {**conditioning,
                                        "pixel_values": jnp.zeros_like(conditioning["pixel_values"])}}
    valid = np.asarray(inputs.token_fields["attention_mask"])
    moved = np.asarray(model.apply(variables, inputs.tokens, method="logits", **blank)) != np.asarray(logits)
    assert moved[valid].any()


# The JEPA encoders' representations.


JEPA = [case for case in ARCHITECTURES if case.is_jepa]


@pytest.mark.parametrize("case", JEPA, ids=[case.name for case in JEPA])
def test_a_jepa_encoders_hidden_states_are_its_representation(case):
    """Each encoder test_architectures.py trains, at its size there: the
    states are its call's normed tokens, of the whole input and of a
    context subset."""
    encoder = models.build(case.architecture, **case.config)
    sample = jax.random.normal(jax.random.key(0), (ROWS, *case.sample_shape))
    context = jnp.broadcast_to(jnp.arange(MASK.num_context, dtype=jnp.int32), (ROWS, MASK.num_context))
    variables = encoder.init(jax.random.key(1), sample, context)
    same(encoder.apply(variables, sample, method="hidden_states"), encoder.apply(variables, sample))
    same(encoder.apply(variables, sample, method="hidden_states", token_idx=context),
         encoder.apply(variables, sample, context))


# The torchax fallback.


TORCHAX_HEAD_SEEDS = 8
"""The torchax head site's declared check-1 seeds, sized by `seeds_for` paired on armada."""


@attending("reference")
def test_a_torchax_models_reads_are_its_forward(tmp_path):
    """A tiny random GPT-NeoX through transformers' own forward: the logits
    read is the call's, it writes no cache, and every field past the tokens
    is refused by name. Its plain head's stored weight contracts its hidden
    states on par with its own logits, both from that product in float64 (check
    1 over drawn tokens): two programs, torchax's XLA sum against Dew's head as
    a CPU sums under `FP32_SUMS` (`accumulated`), which need not agree to the bit."""
    import torch
    import transformers

    torch.manual_seed(0)
    config = transformers.GPTNeoXConfig(num_hidden_layers=2, hidden_size=64, num_attention_heads=4,
                                        intermediate_size=256, vocab_size=256, max_position_embeddings=64)
    transformers.GPTNeoXForCausalLM(config).eval().save_pretrained(tmp_path)
    with pytest.warns(UserWarning):
        source = Pretrained.load(tmp_path, fallback="torchax", dtype="float32")
    model, variables = source.model, source.variables
    tokens = jnp.asarray(np.random.RandomState(0).randint(0, 256, (ROWS, LENGTH)), jnp.int32)
    logits, written = model.apply(variables, tokens, method="logits", mutable=True)
    assert "cache" not in written
    same(logits, model.apply(variables, tokens))
    table = model.apply(variables, method="output_table")
    assert table is not None

    def draw(seed):
        drawn = np.random.default_rng([0x7A, seed]).integers(0, 256, (ROWS, LENGTH))
        return (jnp.asarray(drawn, jnp.int32),)

    def hidden(tokens):
        return model.apply(variables, tokens, method="hidden_states")

    @as_given
    def head(tokens):
        with jax.default_matmul_precision(FP32_SUMS):
            return np.asarray(contracted(hidden(tokens), table, variables))

    @as_given
    def wide(tokens):
        states = np.asarray(hidden(tokens), np.float64)
        with jax.enable_x64(new_val=True):
            return np.asarray(jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float64), table).logits(states))

    assert_as_exact(head, as_given(lambda tokens: np.asarray(model.apply(variables, tokens))), draw,
                    "torchax head", seeds=TORCHAX_HEAD_SEEDS, truth_fn=wide)
    for method in ("logits", "hidden_states"):
        with pytest.raises(ValueError):
            model.apply(variables, tokens, method=method, positions=tokens)
    assert model.causal


# The hooks a task, a server and the trainer read off a model: the same
# model at another cache capacity or remat rung, the projections its decode
# step reads packed, and a request continued into its response.


STEPS = 3
CAPACITY = LENGTH + STEPS
"""Room for the prompt and the greedy steps, below every checkpoint's own capacity."""


class _Served(NamedTuple):
    """A model's cache allocation and call, compiled once as a server compiles its prefill and its step:
    each a jitted program of the variables it reads, so a packed variables tree is its own trace."""

    allocated: Callable
    applied: Callable


def _served(model, call: dict) -> _Served:
    """`_Served`: the call returns its logits, the cache it leaves and the roundings its fake quantizers met
    (`quantized_arms.rounding`: their inputs and decisions, none for a model with no quantizer), taking
    `decided`'s where given, as a following run rounds where an arm rounded."""
    def applied(variables, cache, tokens, decided=None):
        with quantized_arms.rounding(decided) as roundings:
            logits, held = model.apply({**variables, "cache": cache}, tokens, mutable=["cache"], **call)
        return logits, held, (roundings.rounded(), roundings.decisions())

    return _Served(jax.jit(lambda variables: model.apply(variables, ROWS, method="init_cache",
                                                         mutable=["cache"])[1]["cache"]),
                   jax.jit(applied))


@functools.cache
def _programs(name: str, kind: str, call: tuple) -> _Served:
    """`name`'s compiled call (`_served`) by `kind`: the model, the model `sized` to `CAPACITY`, or its
    float64 twin (`wide`), each compiled once a process for every test that runs it."""
    model = loaded(name).model
    model = {"model": model, "sized": model.with_cache_capacity(CAPACITY),
             "wide": float64_twin(model)}[kind]
    return _served(model, dict(call))


def _greedy(programs: _Served, variables, tokens, forced=None, decided=None):
    """The cache the programs allocate, the `STEPS` greedy draws after `tokens` (or the `forced` ones),
    the logits of every call, through their call (the decode mode, or DiffusionGemma's `encode`, the
    clean commits a canvas reads), and each call's roundings (`_served`), each call following its own of
    `decided` (`_by_call`) where given."""
    calls = [None] * (STEPS + 1) if decided is None else _by_call(decided)
    cache = programs.allocated(variables)
    logits, held, met = programs.applied(variables, cache, jnp.asarray(tokens), calls[0])
    drawn, scores, roundings = [], [logits], [met]
    for step in range(STEPS):
        drawn.append(jnp.argmax(logits[:, -1], axis=-1).astype(jnp.int32) if forced is None
                     else jnp.asarray(forced)[:, step])
        logits, held, met = programs.applied(variables, held["cache"], drawn[-1][:, None], calls[step + 1])
        scores.append(logits)
        roundings.append(met)
    return cache, jnp.stack(drawn, axis=1), scores, roundings


def _margined_prompts(name: str, call: tuple) -> jax.Array:
    """`ROWS` prompts of `LENGTH` tokens in `name`'s vocabulary whose float64 greedy walk through its cache
    (the `wide` programs) selects each of its `STEPS` tokens by more than `MARGIN` of its logits' scale
    (`top_margin`), and whose every discontinuous selection over the prompt and its draws (a mixture's
    routing, a lightning indexer's top-k, `selection_margins.margin` of the float64 forward over them,
    each position's as its decode step selects it) clears `MARGIN` too: the first such draw from seed 0
    (`clearing`), so a float32 run of either cache shape selects as it does (testing.md, a selection
    compared across programs)."""
    import selection_margins
    from selection_margins import MARGIN, clearing, top_margin

    source = loaded(name)
    wide, variables = _programs(name, "wide", call), widened(source.variables)
    config, method = _decoder_selecting(name, source)
    captured = (selection_margins.capture(float64_twin(source.model), method=method)
                if selection_margins.selects(config) else None)

    def draw(key):
        rng = np.random.default_rng([0x6693, key])
        return rng.integers(0, source.model.vocab_size, (ROWS, LENGTH)).astype(np.int32)

    def clears(prompts) -> bool:
        with jax.enable_x64(new_val=True):
            _, drawn, scores, _ = _greedy(wide, variables, prompts)
            walked = jnp.concatenate([jnp.asarray(prompts), drawn[:, :-1]], axis=1)
            selections = None if captured is None else captured(variables, walked)
        if not all(float(np.min(top_margin(np.asarray(score[:, -1], np.float64), 1))) > MARGIN
                   for score in scores[:STEPS]):
            return False
        return selections is None or selection_margins.margin(
            config, selections, f"{name} greedy walk") > MARGIN

    return jnp.asarray(clearing(draw, clears)(0))


def _decoder_selecting(name: str, source) -> tuple[Mapping[str, object], str | None]:
    """The record of the decoder whose selections `source` (`name`'s `Pretrained`) makes, and the method its
    capture runs (`selection_margins.capture`): a decoder's own record, a wrapper's text decoder's
    (`model_config['text']`), its forward over tokens; DiffusionGemma's text model's, as the module holds
    it, through its clean causal encoder (`logits`), not its canvas denoiser."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.registry import to_record

    if name in OWN:
        text = source.model.text
        record = to_record(text, CausalTransformer)
        assert isinstance(record, dict)
        # Its fields as a translated record holds them: a field it leaves unset is absent, not null.
        return {"num_layers": text.num_layers,
                **{field: value for field, value in record.items() if value is not None}}, "logits"
    return source.model_config.get("text", source.model_config), None


def _by_call(decisions: dict) -> list[dict]:
    """A run's decisions (`_scored`'s, `<call>/<kind>`) as each of its `STEPS + 1` calls takes them."""
    return [{name.split("/", 1)[1]: value for name, value in decisions.items()
             if name.split("/", 1)[0] == str(call)} for call in range(STEPS + 1)]


def _decoding(name: str) -> dict:
    return {"method": "encode"} if name in OWN else {"decode": True}


CACHED_SEEDS = 8
"""Check 1's declared seeds for a decoder's cached scores against another program's (a cache capacity, packed
projections), sized by `seeds_for` on armada."""


def _continued(model):
    """Check 1's draw for a decoder's cached scores: `ROWS` prompts of `LENGTH` tokens and the `STEPS`
    tokens each continues by, drawn uniformly from its vocabulary, so no step's scores rest on an argmax."""
    def draw(seed):
        rng = np.random.default_rng([0x2B, seed])
        return (rng.integers(0, model.vocab_size, (ROWS, LENGTH)).astype(np.int32),
                rng.integers(0, model.vocab_size, (ROWS, STEPS)).astype(np.int32))
    return draw


def _scored(programs: _Served, variables, *, wide: bool = False):
    """A drawn prompt's logits and each forced step's through the cache, as `_greedy` takes them, beside
    each call's values its fake quantizers rounded (`rounded/<call>/<kind>`), and its decisions
    (`Rounded`): a host loop over the programs, which the gate runs as given. With `wide`, under x64, the
    float64 twin's truth, following an arm's decisions (`Followed`): a float32 rounding a value within its
    noise of a decision boundary decides it either way, so no truth that rounds for itself holds every arm
    (docs/design/testing.md, a quantized computation's truth; row 1551). A model with no quantizer rounds
    nothing and decides nothing, its check as before."""
    def judged(scores, roundings) -> dict:
        rounded = {f"rounded/{call}/{name.removeprefix('rounded/')}": np.asarray(value)
                   for call, (inputs, _) in enumerate(roundings) for name, value in inputs.items()}
        return {"scores": [np.asarray(score, np.float64 if wide else score.dtype) for score in scores],
                **rounded}

    if wide:
        def truth(decisions, tokens, forced):
            with jax.enable_x64(new_val=True):
                _, _, scores, roundings = _greedy(programs, variables, tokens, forced, decisions)
                return judged(scores, roundings)
        return as_given(truth)

    @as_given
    def run(tokens, forced):
        _, _, scores, roundings = _greedy(programs, variables, tokens, forced)
        decisions = {f"{call}/{kind}": np.asarray(value)
                     for call, (_, decided) in enumerate(roundings) for kind, value in decided.items()}
        return Rounded(judged(scores, roundings), decisions)
    return run


@functools.cache
def _reference(name: str, call: tuple) -> tuple[Callable, Callable]:
    """`name`'s reference arm over `_continued` draws (`_scored`), each draw's scores kept once a process,
    and its float64 truth following an arm's roundings (`Followed`): the cache-capacity and
    packed-projection tests judge their programs against the same two. Each claims the model computes
    alike another way (another cache's capacity, its projections packed), so the reference is the model's
    own path (`dew_path`), run under the rewrite as the arm and the tests' greedy decodes run it: one
    program for all of them, which unrewritten was compiled again for each token shape (row 12473)."""
    variables = loaded(name).variables

    results: dict[bytes, object] = {}

    @dew_path
    @as_given
    def reference(tokens, forced):
        key = np.asarray(tokens).tobytes() + np.asarray(forced).tobytes()
        if key not in results:
            results[key] = _scored(_programs(name, "model", call), variables)(tokens, forced)
        return results[key]

    return reference, Followed(_scored(_programs(name, "wide", call), widened(variables), wide=True),
                               quantized_arms.rounds)


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", WITNESSED)
def test_a_model_at_a_cache_capacity_computes_the_models_logits(name):
    """The resized model reads the same variables to the model's logits, both in one program, bit for
    bit."""
    source, rows = loaded(name), tokens(name)
    sized = source.model.with_cache_capacity(CAPACITY)
    same(*jax.jit(lambda variables, rows: [network.apply(variables, rows, method="logits")
                                           for network in (sized, source.model)])(source.variables, rows))


def _decodes(name: str) -> bool:
    """Whether `name`'s model decodes causally through a cache: DiffusionGemma's clean encoder (`OWN`), and
    a decoder whose record is causal or whose family only its own translator reads (`code_path`'s
    direction), as its load builds it (the decode test holds it to `model.causal`)."""
    path = code_path(name)
    return name in OWN or len(path) == 2 or path[2][4]


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", [name for name in WITNESSED if _decodes(name)])
def test_a_model_at_a_cache_capacity_decodes_what_the_model_does_within_it(name):
    """A causal model decodes into a cache of `CAPACITY` slots and draws the same tokens as at its own over
    prompts whose float64 greedy walk clears the selection margin at every step (`_margined_prompts`). Its
    attention reduces over the shorter cache, so the cached logits are the model's bits or as exact as
    them (`as_exact`). Each call is compiled, where op by op the logits took a minute of the test, and the
    greedy decodes run as the check runs its arms (`summed_as_run`), whose programs they share (ledger
    2957). Its logits at the capacity are the model's (the logits test beside it)."""
    source = loaded(name)
    model, variables = source.model, source.variables
    assert model.causal
    call = tuple(_decoding(name).items())
    own, at_capacity = _programs(name, "model", call), _programs(name, "sized", call)
    # Prompts whose float64 greedy walk selects each token by a margin float32's rounding cannot cross, so
    # the two programs' draws are the model's, whatever order each sums in.
    prompts = _margined_prompts(name, call)
    with summed_as_run():
        cache, drawn, _, _ = _greedy(own, variables, prompts)
        sized_cache, sized_drawn, _, _ = _greedy(at_capacity, variables, prompts)
    assert jax.tree.structure(sized_cache) == jax.tree.structure(cache)
    assert (any(CAPACITY in leaf.shape for leaf in jax.tree.leaves(sized_cache))
            == any(model.max_seq_len in leaf.shape for leaf in jax.tree.leaves(cache)))
    np.testing.assert_array_equal(np.asarray(sized_drawn), np.asarray(drawn))
    reference, followed = _reference(name, call)
    assert_as_exact(_scored(at_capacity, variables), reference, _continued(model),
                    f"{name} cached logits at a capacity", seeds=CACHED_SEEDS, followed=followed)


def _packed(variables, groups) -> dict:
    """`variables` with each group's members concatenated, in order, on
    their output axis into its packed projection, as `ProjectionGroup`
    describes the layout its module reads."""
    params = flatten_dict(variables["params"])
    for group in groups:
        fields = {path[-1] for path in params if path[:-1] == (*group.path, group.members[0])}
        for field in fields:
            params[(*group.path, group.packed, field)] = jnp.concatenate(
                [params.pop((*group.path, member, field)) for member in group.members], axis=-1)
    return {**variables, "params": unflatten_dict(params)}


@attending("reference")
@pytest.mark.shared_setup("models", by=r"[a-z0-9_+]+(?:-[a-z0-9_+]+)*")
@pytest.mark.parametrize("name", [name for name in WITNESSED if name in DECODERS])
def test_packed_projections_score_as_the_model_does(name):
    """Every group a decoder declares packs while preserving its declared group widths; a causal decoder's
    greedy decode over packed variables draws the exact tokens its own variables draw (`summed_as_run`),
    and its packed logits and cached decode hold check 1 from float64 over drawn prompts and forced
    continuations."""
    source, rows = loaded(name), tokens(name)
    model, variables = source.model, source.variables
    groups = model.inference_projection_groups(variables)
    widths = flatten_dict(variables["params"])
    for group in groups:
        assert all(widths[(*group.path, member, "kernel")].shape[-1] == width
                   for member, width in zip(group.members, group.widths, strict=True))
    packed = _packed(variables, groups)
    assert model.inference_projection_groups(packed) == groups
    label = f"{name} packed"
    if not model.causal:
        def logits(net, held):
            return lambda tok, forced: net.apply(held, tok, method="logits")

        assert_as_exact(logits(model, packed), logits(model, variables), _continued(model), label,
                        seeds=CACHED_SEEDS, truth_fn=logits(float64_twin(model), widened(variables)))
        return
    call = (("decode", True),)
    own = _programs(name, "model", call)
    with summed_as_run():
        _, drawn, _, _ = _greedy(own, variables, rows)
        _, packed_drawn, _, _ = _greedy(own, packed, rows)
    same(packed_drawn, drawn)
    reference, followed = _reference(name, call)
    assert_as_exact(_scored(own, packed), reference, _continued(model), label,
                    seeds=CACHED_SEEDS, followed=followed)


def _request() -> ModelInputs:
    """Two left-padded prompts, the second a document reset at slot 3 with
    an image read at slots 3 and 4, and three-axis rotary coordinates."""
    valid = jnp.asarray([[False, False, True, True, True], [False, True, True, True, True]])
    rotary = jnp.asarray([[[0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 1, 1], [2, 2, 2]],
                          [[0, 0, 0], [0, 0, 0], [1, 1, 1], [2, 3, 4], [3, 4, 4]]], jnp.int32)
    return ModelInputs(
        jnp.asarray([[0, 0, 5, 6, 7], [0, 8, 9, 10, 11]], jnp.int32),
        {"attention_mask": valid,
         "positions": jnp.asarray([[0, 0, 0, 1, 2], [0, 0, 1, 0, 1]], jnp.int32),
         "segment_ids": jnp.asarray([[0, 0, 1, 1, 1], [0, 1, 1, 2, 2]], jnp.int32),
         "rotary_positions": rotary,
         "image_indices": jnp.asarray([[-1, -1, -1, -1, -1], [-1, -1, -1, 0, 1]], jnp.int32),
         "image_groups": jnp.asarray([[-1, -1, -1, -1, -1], [-1, -1, -1, 0, 0]], jnp.int32)},
        {"pixel_values": jnp.ones((2, 1, 4, 4, 3))})


def test_a_request_continues_into_its_response_by_each_fields_meaning():
    """The response's slots read no media and sit in no image group (-1),
    are real in rows with a real prompt token, count logical positions on
    from the last real token and rotary ones past the largest coordinate,
    stay in the last document, and keep each field's dtype; the prompt's
    slots and the media are as they were."""
    request = _request()
    response = jnp.full((2, 2), 3, jnp.int32)
    extended = request.extended(response)
    fields = extended.token_fields
    same(extended.tokens, jnp.concatenate([request.tokens, response], axis=1))
    for name, value in request.token_fields.items():
        same(fields[name][:, :5], value)
    same(fields["image_indices"][:, 5:], jnp.full((2, 2), -1, jnp.int32))
    same(fields["image_groups"][:, 5:], jnp.full((2, 2), -1, jnp.int32))
    same(fields["attention_mask"][:, 5:], jnp.ones((2, 2), bool))
    same(fields["positions"][:, 5:], jnp.asarray([[3, 4], [2, 3]], jnp.int32))
    same(fields["segment_ids"][:, 5:], jnp.asarray([[1, 1], [2, 2]], jnp.int32))
    same(fields["rotary_positions"][:, 5:],
         jnp.asarray([[[3, 3, 3], [4, 4, 4]], [[5, 5, 5], [6, 6, 6]]], jnp.int32))
    same(extended.conditioning, request.conditioning)
    extended.validate()
    same(jax.jit(lambda inputs: inputs.extended(response))(request), extended)


def test_a_packed_rows_padding_continues_nothing():
    """Segment 0 pads a packed row as a mask does (`real_slots`), and a
    caller's mask still narrows a row its segments leave whole: a row padded
    by segment 0, one padded by its mask, and one whose last document follows
    another continue their positions and document from their last real
    token, each as that row's real tokens alone do."""
    response = jnp.full((3, 2), 3, jnp.int32)
    packed = ModelInputs(jnp.asarray([[5, 6, 7, 0, 0], [0, 5, 6, 7, 0], [9, 5, 6, 7, 0]], jnp.int32), {
        "attention_mask": jnp.asarray([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0], [1, 1, 1, 1, 1]], bool),
        "positions": jnp.asarray([[0, 1, 2, 0, 0], [0, 0, 1, 2, 0], [0, 0, 1, 2, 0]], jnp.int32),
        "segment_ids": jnp.asarray([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 2, 2, 2, 0]], jnp.int32)})
    alone = ModelInputs(jnp.asarray([[5, 6, 7]] * 3, jnp.int32), {
        "positions": jnp.asarray([[0, 1, 2]] * 3, jnp.int32),
        "segment_ids": jnp.asarray([[1, 1, 1], [1, 1, 1], [2, 2, 2]], jnp.int32)})
    continued, expected = packed.extended(response).token_fields, alone.extended(response).token_fields
    for name in ("positions", "segment_ids"):
        same(continued[name][:, 5:], expected[name][:, 3:])
    # Only the segments mark the padding when the request carries no mask.
    unmasked = dataclasses.replace(packed, token_fields={
        name: value for name, value in packed.token_fields.items() if name != "attention_mask"})
    same(unmasked.extended(response).token_fields["positions"][::2, 5:], expected["positions"][::2, 3:])


@attending("reference")
def test_a_field_with_no_extension_rule_is_refused_and_a_named_rule_extends_it():
    """A routing replay has no value for slots the model has not routed, so
    extending it is refused until the caller names a rule, which also
    replaces a built-in one."""
    tokens = jnp.zeros((2, 3), jnp.int32)
    request = ModelInputs(tokens, {"routed": jnp.ones((2, 3), bool),
                                   "positions": jnp.zeros((2, 3), jnp.int32)})
    with pytest.raises(ValueError):
        request.extended(jnp.ones((2, 2), jnp.int32))

    def unrouted(value, valid, width):
        return jnp.zeros((value.shape[0], width), bool)

    def zeros(value, valid, width):
        return jnp.zeros((value.shape[0], width), value.dtype)

    extended = request.extended(jnp.ones((2, 2), jnp.int32), rules={"routed": unrouted, "positions": zeros})
    same(extended.token_fields["routed"][:, 3:], jnp.zeros((2, 2), bool))
    same(extended.token_fields["positions"][:, 3:], jnp.zeros((2, 2), jnp.int32))
    with pytest.raises(ValueError):
        request.extended(jnp.ones((3, 2), jnp.int32), rules={"routed": unrouted})


# Autoencoders and denoisers: the KL posterior an objective trains an
# autoencoder through, the text a denoiser cannot run without, and the
# interval and time scale it reads its time in.


def kl_module(dtype=jnp.float32) -> AutoencoderKL:
    return AutoencoderKL(channels=(8, 16), latent_channels=4, blocks_per_level=1, norm_groups=4, dtype=dtype)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=["float32", "bfloat16"])
def test_a_kl_autoencoder_gives_the_posterior_end_to_end_tuning_trains_through(dtype):
    """REPA-E's step (objective.py's `_end_to_end_latents`) read the
    posterior and decoded its draw by applying the autoencoder's module
    itself. `moments` and `decode_raw` give the same arrays and the same
    gradients, bit for bit, and `encode_batch`'s latent is a draw from that
    posterior, which is what lets the step renormalize the draw itself."""
    module = kl_module(dtype)
    params = module.init(jax.random.PRNGKey(5), jnp.zeros((1, 8, 8, 3)))["params"]
    autoencoder = StableDiffusionVAE(model=module, params=params, dtype=dtype, latent_shift=0.1,
                                     latent_scale=0.8)
    images = jax.random.uniform(jax.random.PRNGKey(1), (8, 8, 8, 3), minval=-1.0, maxval=1.0)
    key = jax.random.PRNGKey(2)

    def module_applied(tree):
        weights = {"params": tree}
        moments = module.apply(weights, images, method=module.moments)
        return moments, module.apply(weights, posterior_latent(moments, key), method=module.decode)

    def asked(tree):
        moments = autoencoder.moments(tree, images)
        return moments, autoencoder.decode_raw(tree, posterior_latent(moments, key))

    def loss(read):
        return lambda tree: sum(jnp.sum(jnp.square(part.astype(jnp.float32))) for part in read(tree))

    for transform in (lambda read: read, lambda read: jax.grad(loss(read))):
        got, expected = (jax.jit(transform(read))(params) for read in (asked, module_applied))
        for leaf, reference in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(leaf, reference)
    drawn = jax.jit(lambda tree: posterior_latent(autoencoder.moments(tree, images), key))(params)
    np.testing.assert_array_equal(autoencoder.encode_batch(params, images, key), drawn)


def denoiser(architecture: str, rng):
    """The registered `architecture` at a tiny size in float32, its sample,
    time and the rest of its tiny inputs; None where those are not a batch
    of samples and one time per row, a denoiser's."""
    inputs = tiny_inputs(architecture, rng)
    (sample, *args), conditions = inputs if isinstance(inputs[0], tuple) else (inputs, {})
    if not args or sample.ndim < 4 or jnp.shape(args[0]) != sample.shape[:1]:
        return None
    return build_model(architecture, "float32"), sample, args[0], tuple(args[1:]), conditions


def _declared(architecture: str) -> tuple[bool, ...] | None:
    """Which of the text, interval and time-scale declarations a registered denoiser makes; None for an
    architecture that is no denoiser (`denoiser`)."""
    built = denoiser(architecture, jax.random.PRNGKey(0))
    return None if built is None else tuple(isinstance(built[0], kind)
                                            for kind in (RequiresText, IntervalModel, TimeScaled))


DENOISERS = sorted({declared: architecture for architecture in sorted(models, reverse=True)
                    if (declared := _declared(architecture)) is not None}.values())
"""One registered denoiser of each set of declarations (`_declared`), the first by name."""


@pytest.mark.parametrize("architecture", DENOISERS)
def test_a_denoiser_reads_the_text_interval_and_time_it_declares(architecture, rng):
    """What the diffusion recipe relies on, held to one denoiser of each set of declarations (`DENOISERS`).

    An unconditional run builds and calls its denoiser on the sample and
    time alone: one declaring `RequiresText` refuses that, naming the keyword
    its text arrives under, and runs on that keyword's text; every other
    runs. An interval process hands its model each step's `duration`: cloned
    with `interval` set, an `IntervalModel` embeds it, a missing one as the
    zero duration, and cloned without refuses one, as every other denoiser
    does. MeanFlow and sCM slow a `TimeScaled` denoiser's time features
    through `time_scale`, which is the time's unit: at 16 on t and d it
    computes bit for bit what it computes at 2 on 8t and 8d, powers of two
    keeping both sides exact. Each claim's calls run as one compiled program, where op by op they took
    most of the test (ledger 3908).
    """
    model, sample, time, rest, conditions = denoiser(architecture, rng)
    if isinstance(model, RequiresText):
        variables = model.init(rng, sample, time, *rest, **conditions)
        with pytest.raises(TypeError):
            model.apply(variables, sample, time)
        text = conditions.get(model.text_keyword, rest[0] if rest else None)
        denoised = model.apply(variables, sample, time, **{model.text_keyword: text})
    else:
        denoised = jax.jit(lambda sample, time: model.apply(model.init(rng, sample, time), sample, time))(
            sample, time)
    assert denoised.shape == sample.shape and bool(jnp.all(jnp.isfinite(denoised)))

    def built(model, scale=None):
        """`model` (at `scale`), its variables drawn, and its call of them at a time and its keywords."""
        model = model if scale is None else model.clone(time_scale=scale)
        # Noise on every parameter, so a zero-initialized head hides nothing a change of input does.
        initialized = jax.jit(lambda: model.init(rng, sample, time, *rest, **conditions))()
        variables = {**initialized, "params": moved(initialized["params"], rng, 0.1)}
        return variables, lambda variables, at, **duration: model.apply(variables, sample, at, *rest,
                                                                         **duration, **conditions)

    duration = jnp.full_like(time, 0.25)
    if isinstance(model, IntervalModel):
        with pytest.raises(ValueError):
            variables, call = built(model.clone(interval=False))
            call(variables, time, duration=duration)
        model = model.clone(interval=True)
        variables, call = built(model)
        missing, zero, spanning = jax.jit(lambda variables, time, duration: (
            call(variables, time), call(variables, time, duration=jnp.zeros_like(time)),
            call(variables, time, duration=duration)))(variables, time, duration)
        np.testing.assert_array_equal(missing, zero)
        assert not np.array_equal(missing, spanning)
    else:
        with pytest.raises(TypeError):
            variables, call = built(model)
            call(variables, time, duration=duration)
    if isinstance(model, TimeScaled):
        spanned = isinstance(model, IntervalModel)
        pairs = [(*built(model, scale), unit) for scale, unit in ((16.0, 1.0), (2.0, 8.0))]
        fast, slow = jax.jit(lambda held, time, duration: [
            call(variables, unit * time, **({"duration": unit * duration} if spanned else {}))
            for (_, call, unit), variables in zip(pairs, held, strict=True)])(
                [variables for variables, _, _ in pairs], time, duration)
        assert not np.array_equal(fast, jnp.zeros_like(fast))
        np.testing.assert_array_equal(fast, slow)
