"""Source-matched Qwen3.8 checkpoints using their actual Qwen3.5 model types.

The source revisions, configs, templates and weight indexes live in
qwen38-source. The tiny fixtures come from Transformers 5.16.1 through
qwen_qualification_reference.py; no model weights are downloaded at test time.
"""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, stepped_outputs
from reference_error import as_given

from dew.interop import Pretrained
from dew.layout import coordinates, flat_field, prefix_sum, real_slots, token_positions
from dew.objectives.lm import LMObjective
from dew.training import TrainerAdvanced

ROOT = Path(__file__).parent / "fixtures" / "hf"


@attending("xla")
def test_a_media_source_trains_and_saves_text_without_loading_media(monkeypatch, tmp_path):
    import optax
    from transformers import AutoProcessor

    from dew.data.dataset import Loader
    from dew.data.text import load_tokenizer
    from dew.training import Layout, MeshSpec, Trainer

    directory = ROOT / "qwen38-dense-tiny"
    tokenizer = load_tokenizer(str(directory), local_files_only=True)

    def load_media(*args, **kwargs):
        pytest.fail("text-only preprocessing constructed a media processor")

    monkeypatch.setattr(AutoProcessor, "from_pretrained", load_media)
    loaded = Pretrained.load(directory, dtype="float32")
    processor = loaded.processor
    from dew.interop.sources import SourceReference

    assert processor is not None and processor.source == SourceReference(str(directory))
    texts = ["token4 token5", "token4 token5 token6"]
    expected = tokenizer(text=texts, padding=True, truncation=False, return_tensors="np")
    inputs = processor(texts)
    np.testing.assert_array_equal(inputs.tokens, expected["input_ids"])
    assert processor.decode(inputs.tokens) == tokenizer.batch_decode(
        expected["input_ids"], skip_special_tokens=True)
    np.testing.assert_array_equal(processor(texts[0]).tokens[0], tokenizer.encode(texts[0]))
    for content in ("token4", [{"type": "text", "text": "token4"}]):
        messages = [{"role": "user", "content": content}]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert processor.reference.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True) == rendered
        expected_chat = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="np", add_generation_prompt=True)
        with monkeypatch.context() as torchless:
            # A text-only chat needs no Torch, as a text prompt needs none.
            torchless.setitem(sys.modules, "torch", None)
            chat = processor.chat(messages)
        np.testing.assert_array_equal(chat.tokens, expected_chat["input_ids"])

    objective = LMObjective(loaded, inputs.tokens.shape[1] - 1, ema_decay=None,
                            pad_id=tokenizer.pad_token_id)
    rows = 2 * jax.device_count()
    batch = inputs.take_rows(jnp.arange(rows) % 2)
    data = Loader(train=lambda partition: iter([{"text": batch}]), val=None, records=rows, batch=rows)
    state = Trainer(objective, optax.sgd(1e-3), key=jax.random.key(0), mesh=MeshSpec(),
                    advanced=TrainerAdvanced(layout=Layout(min_shard=2**30))).fit(data, steps=1, log_every=1)
    assert any(np.any(np.asarray(before) != np.asarray(after)) for before, after in zip(
        jax.tree.leaves(loaded.variables), jax.tree.leaves(state.variables), strict=True))
    exported = tmp_path / "exported"
    loaded.save(exported, variables=state.variables)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        assert (exported / name).read_bytes() == (directory / name).read_bytes()
    restored = Pretrained.load(exported, dtype="float32")
    assert restored.processor is not None
    np.testing.assert_array_equal(restored.processor(texts).tokens, inputs.tokens)
    assert restored.processor.decode(inputs.tokens) == processor.decode(inputs.tokens)


@pytest.fixture(scope="module", params=["dense", "moe"])
@attending("reference")
def source(request):
    if request.param == "dense":
        pytest.importorskip("torchvision")
    directory = ROOT / f"qwen38-{request.param}-tiny"
    loaded = Pretrained.load(directory, dtype="float32")
    assert loaded.processor is not None
    prompts = json.loads((directory / "prompts.json").read_text())
    if request.param == "dense":
        inputs = loaded.processor(prompts, images=[[image] for image in np.load(directory / "images.npy")])
    else:
        inputs = loaded.processor(prompts)
    return loaded, inputs, np.load(directory / "reference.npz")


ENCODED = ("input_ids", "attention_mask", "mm_token_type_ids", "pixel_values", "image_grid_thw")
"""The processor's fields a source's recorded encoding holds, of these, in a draw's order."""


def depths(module, inputs):
    """A source's prediction depths' logits over its trunk's final states, of `inputs` (`ModelInputs`),
    their fields read by both."""
    hidden = module.hidden_states(inputs.tokens, **inputs.kwargs())
    return module.mtp_logits(hidden, inputs.tokens, **inputs.kwargs())[0]


def encoded_fields(loaded) -> dict[str, np.ndarray]:
    """The source's recorded batch encoding (tests/fixtures/hf/<source>/reference.npz): its rows,
    padding, media placeholders and pixels, the template a draw keeps the geometry of."""
    with np.load(loaded.source / "reference.npz") as recorded:
        return {name: recorded[name] for name in ENCODED if name in recorded.files}

def encoded_draw(loaded):
    """Check 1's draw for a source's prediction depth: its recorded encoding with every real
    ordinary token drawn again among the byte tokens (its specials, from 256, stay where the
    encoding places media) and its pixels drawn at their scale, its padding, media slots and grid
    as recorded; for a decoder that routes, redrawn until every routing its trunk and its
    prediction depth take clears `selection_margins.MARGIN` (`selection_margins.clearing`)."""
    import selection_margins

    template = encoded_fields(loaded)
    ordinary = (template["input_ids"] < 256) & (template["attention_mask"] > 0)

    def draw(seed):
        rng = np.random.default_rng([0x2739, seed])
        fields = dict(template)
        fields["input_ids"] = np.where(ordinary, rng.integers(0, 256, ordinary.shape), template["input_ids"])
        if "pixel_values" in fields:
            pixels = template["pixel_values"]
            fields["pixel_values"] = (rng.standard_normal(pixels.shape) * pixels.std()).astype(pixels.dtype)
        return tuple(fields[name] for name in template)

    if not selection_margins.selects(loaded.model_config):
        return draw
    captured = selection_margins.capture(loaded.model, depths)

    def clears(fields):
        # The routing of the computation judged: the drawn encoding as the source's processor arranges it.
        inputs = loaded.processor.from_hf(dict(zip(template, fields, strict=True)))
        selections = captured(loaded.variables, inputs)
        return (selection_margins.margin(loaded.model_config, selections, "prediction depth", stable=False)
                > selection_margins.MARGIN)
    return selection_margins.clearing(draw, clears)

MTP_CACHE_SEEDS = {"qwen38-dense-tiny": 8, "qwen38-moe-tiny": 8}

"""Each family's cached prediction steps' declared check-1 seeds, sized by `seeds_for` on armada."""

def depth_draw(loaded):
    """Check 1's draw for a source's prediction depth over Dew's own trunk: a draw of its encoding
    (`encoded_draw`) and the depth's inputs as the trunk gives them in float32, its final states and the
    embeddings it sows (media in place), which a prefill hands the depth; the tokens; which slots are real;
    and each token's positions, its rotary positions where the source lays them out, else its rank among its
    row's real tokens, as the trunk counts them."""
    names = tuple(encoded_fields(loaded))
    encoded = encoded_draw(loaded)

    @jax.jit
    def trunk(variables, inputs):
        hidden, sown = loaded.model.apply(variables, inputs.tokens, method="hidden_states",
                                          mutable=["embeddings"], **inputs.kwargs())
        return hidden, jax.tree.leaves(sown["embeddings"])[0]

    def draw(seed):
        # The source's processor arranges the drawn encoding as the model's inputs, on the host.
        inputs = loaded.processor.from_hf(dict(zip(names, encoded(seed), strict=True)))
        hidden, embeddings = trunk(loaded.variables, inputs)
        real = np.asarray(real_slots(inputs.token_fields, inputs.tokens.shape))
        rotary = flat_field(inputs.token_fields, "rotary_positions")
        given = token_positions(inputs.token_fields)
        positions = (rotary if rotary is not None else given if given is not None
                     else prefix_sum(jnp.asarray(real), dtype=jnp.int32) - 1)
        return (np.asarray(hidden), np.asarray(inputs.tokens), np.asarray(embeddings), real,
                np.asarray(positions))
    return draw

def depth_layout(real, positions) -> dict:
    """A depth call's layout of tokens `real` at `positions`, as a decode's draft lays a step out: rotary
    positions (`[B, S, 3]`) under their own name, else one-axis positions in the tokens' coordinates."""
    rotary = positions.ndim == 3
    return {"coordinates": coordinates(real.shape, valid=real, positions=None if rotary else positions),
            "rotary_positions": positions if rotary else None}

def prepared_depths(module, hidden, tokens, **options):
    """The first prediction depth's logits over its prepared inputs (`CausalTransformer.mtp_logits`'s
    `input_embeddings`), through the decoder holding it, a wrapper's (`DecoderWrapper.wraps`), as a
    wrapper's `mtp_step` hands them on."""
    from dew.nn.wrapping import DecoderWrapper

    decoder = getattr(module, module.wraps) if isinstance(module, DecoderWrapper) else module
    return decoder.mtp_logits(hidden, tokens, **options)[0]

def cached_steps(loaded, admitted: np.ndarray):
    """The depth's cached steps over a draw (`depth_draw`), a token at a time over the depth's own cache
    (`init_mtp_cache`, `mtp_step`), as a decode drafts: each a token's final state with the next token's
    embedding at the next token's positions, valid where both tokens are real; their logits at the pairs
    `admitted`."""
    @jax.jit
    def step(variables, cache, hidden, tokens, embeddings, valid, positions):
        (logits, _), updated = loaded.model.apply(
            {**variables, **cache}, hidden, tokens, input_embeddings=embeddings, decode=True,
            method="mtp_step", mutable=["cache"], **depth_layout(valid, positions))
        return logits, updated

    @as_given
    def stepped(hidden, tokens, embeddings, real, positions):
        cache = loaded.model.apply(loaded.variables, len(tokens), method="init_mtp_cache",
                                   mutable=["cache"])[1]
        pairs = real[:, :-1] & real[:, 1:]
        found = []
        for index in range(tokens.shape[1] - 1):
            following = slice(index + 1, index + 2)
            logits, cache = step(loaded.variables, cache, hidden[:, index:index + 1], tokens[:, following],
                                 embeddings[:, following], pairs[:, index:index + 1], positions[:, following])
            found.append(np.asarray(logits))
        return np.concatenate(found, axis=1)[admitted]
    return stepped

def uncached_steps(loaded, admitted: np.ndarray):
    """The depth's logits over a draw at the widths its cached steps compute them (`stepped_outputs`):
    each step's from its uncached forward (`prepared_depths`) over the pairs up to it, at the pairs
    `admitted`."""
    @jax.jit
    def depths(hidden, tokens, embeddings, real, positions):
        return loaded.model.apply(loaded.variables, hidden, tokens, method=prepared_depths,
                                  input_embeddings=embeddings, **depth_layout(real, positions))

    @as_given
    def stepped(hidden, tokens, embeddings, real, positions):
        def forward(pairs: int) -> jax.Array:
            # The first `pairs` pairs' logits, a forward over one token more.
            end = pairs + 1
            return depths(hidden[:, :end], tokens[:, :end], embeddings[:, :end], real[:, :end],
                          positions[:, :end])
        return np.asarray(stepped_outputs(forward, tokens.shape[1] - 1, 1))[admitted]
    return stepped

@attending("reference")
def test_prediction_cache_matches_reference_candidate_steps(source):
    """The prediction depth's cached steps, a token at a time over its own cache (`cached_steps`), over
    draws of its inputs from Dew's own trunk (`depth_draw`: drawn tokens and pixels in the source's
    encoding, its padding and media slots as recorded) on par with its uncached forward at the widths each
    step computes (`uncached_steps`), from its float64 twin's uncached forward (check 1, ledger 3912)."""
    from arm_arithmetic import float64_held
    from model_support import float64_twin
    from reference_error import assert_as_exact, dew_path

    loaded, _, _ = source
    real = encoded_fields(loaded)["attention_mask"] > 0
    admitted = real[:, :-1] & real[:, 1:]
    wide, held = float64_twin(loaded.model), float64_held(loaded.variables)

    @jax.jit
    def truth(hidden, tokens, embeddings, real, positions):
        return jnp.asarray(wide.apply(held, hidden, tokens, method=prepared_depths,
                                      input_embeddings=embeddings, **depth_layout(real, positions)))[admitted]

    assert_as_exact(cached_steps(loaded, admitted), dew_path(uncached_steps(loaded, admitted)),
                    depth_draw(loaded),
                    f"{loaded.source.name} cached prediction steps",
                    seeds=MTP_CACHE_SEEDS[loaded.source.name], truth_fn=truth)
