"""The vendored CLIP towers against transformers' own.

The claim is parity, not plausibility: the same weights and the same token ids
through the reference implementation and through dew have to produce the same
hidden states and the same pooled row, and the same pixels the same projected
image embedding. Every output is on par with transformers' own float32 output
from its float64 one over the same weights (`transformers_clip`), over drawn
prompts and images (check 1, tests/reference_error.py). tools/clip_reference.py
writes the fixtures under torch and transformers, including a tiny
random-weight checkpoint whose token ids, pixels and float32 outputs are
committed; the float32 and float64 reference outputs are computed here, so the
comparison runs in CI without a download.

What rounds differently at all is one rearrangement: dew's attention kernel
divides the query by sqrt(head_dim) before the logits, where the reference
multiplies the logits after (modeling_clip.py, eager_attention_forward).
"""

import functools
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from reference_error import as_given, assert_as_exact

from dew.inputs import CLIPText
from dew.interop.text_encoders import CLIPModel

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "clip"
TINY = FIXTURES / "tiny"
REAL = FIXTURES / "large-patch14"


def reference(directory):
    return np.load(directory / "reference.npz")


def prompts(directory):
    return json.loads((directory / "prompts.json").read_text())["prompts"]


def image_processor(directory_or_repo):
    from transformers import CLIPImageProcessorPil
    return CLIPImageProcessorPil.from_pretrained(str(directory_or_repo))


SEEDS = {'tiny text tower': 8, 'tiny encode': 8, 'tiny text projection': 8, 'tiny image embeddings': 8,
         'quick_gelu image embeddings': 8, 'gelu image embeddings': 8,
         'gelu_pytorch_tanh image embeddings': 8, 'real text tower': 16, 'real embeddings': 8,
         'T5 bfloat16 hidden states': 8, 'image transform': 8}
"""Check 1's declared seeds for each site of the file, sized by `seeds_for` (on armada)."""
WORDS = ("a", "red", "bird", "two", "cats", "on", "mat", "painted", "x", "blue", "sky", "of", "the", "dog")
"""The words a drawn prompt is made of."""


def drawn_prompts(seed: int, rows: int = 4) -> list[str]:
    """`rows` prompts of up to eleven drawn words, the empty one among the draws."""
    rng = np.random.default_rng([0xC11, seed])
    return [" ".join(rng.choice(WORDS, rng.integers(0, 12))) for _ in range(rows)]


def text_draw(encoder):
    """Check 1's draw of drawn prompts' token ids and masks, as `encoder` (anything with a
    `tokenize`) tokenizes them."""
    def draw(seed):
        tokens = encoder.tokenize(drawn_prompts(seed))
        return ({name: np.asarray(tokens[name], np.int32) for name in ("input_ids", "attention_mask")},)
    return draw


def image_draw(directory_or_repo, shape):
    """Check 1's draw of uint8 images of `shape` through `directory_or_repo`'s own processor."""
    processor = image_processor(directory_or_repo)

    def draw(seed):
        images = np.random.RandomState(seed).randint(0, 256, shape, dtype=np.uint8)
        return ({"pixel_values": processor(images=images, return_tensors="np")["pixel_values"]},)
    return draw


@functools.cache
def reference_clip(source, dtype):
    """transformers' CLIPModel over `source`'s weights at `dtype`, float64's the float32 one's twin
    (`float64_twin`), built under `float64`."""
    import torch
    from transformers import CLIPModel as ReferenceCLIP

    from _dew_torch.precision import float64_twin

    if dtype == torch.float64:
        return float64_twin(reference_clip(source, torch.float32))
    return ReferenceCLIP.from_pretrained(str(source), attn_implementation="eager").to(dtype).eval()


def precision(dtype):
    """transformers at `dtype`: under `float64` for float64, every float32 pin of it widened."""
    import contextlib

    import torch

    from _dew_torch.precision import float64

    return float64() if dtype == torch.float64 else contextlib.nullcontext()


def transformers_clip(source, inputs, dtype, names):
    """transformers' CLIPModel over `source`'s weights at `dtype`, float64 built and run under
    `float64`: of its text tower's states and pooled row and its text embeddings for `inputs`' token
    ids and mask, and its image embeddings for their pixel values, the outputs `names`, at `dtype`."""
    import torch

    model = reference_clip(source, dtype)
    outputs = {}
    with precision(dtype), torch.no_grad():
        if {"last_hidden_state", "pooler_output", "text_embeds"} & set(names):
            ids, mask = (torch.from_numpy(np.asarray(inputs[name], np.int64))
                         for name in ("input_ids", "attention_mask"))
            text = model.text_model(input_ids=ids, attention_mask=mask)
            outputs.update(last_hidden_state=text.last_hidden_state, pooler_output=text.pooler_output)
            # `get_text_features`' projection of the pooled row, without running the tower again.
            outputs["text_embeds"] = model.text_projection(text.pooler_output)
        if {"image_embeds", "vision_hidden_state", "vision_pooler_output"} & set(names):
            pixels = torch.from_numpy(np.asarray(inputs["pixel_values"])).to(dtype)
            vision = model.vision_model(pixel_values=pixels)
            outputs.update(vision_hidden_state=vision.last_hidden_state,
                           vision_pooler_output=vision.pooler_output,
                           image_embeds=model.visual_projection(vision.pooler_output))
    return {name: outputs[name].numpy() for name in names}


def text_tower(encoder):
    """`encoder`'s text transformer on a draw's token ids and mask: its states and its pooled row."""
    apply = jax.jit(encoder.transformer.apply)

    def run(inputs):
        outputs = apply(encoder.params, inputs["input_ids"], inputs["attention_mask"])
        return {"last_hidden_state": outputs.last_hidden_state, "pooler_output": outputs.pooler_output}
    return run


def assert_as_exact_as_transformers(ours, names, source, draw, label: str) -> None:
    """Check 1: each of `ours(inputs)`' outputs, `names`, on par with transformers' float32 one from its
    float64 one over `draw`'s inputs."""
    import torch

    def theirs(dtype):
        return as_given(lambda inputs: transformers_clip(source, inputs, dtype, names))

    assert_as_exact(as_given(lambda inputs: {name: np.asarray(value)
                                             for name, value in ours(inputs).items()}),
                    theirs(torch.float32), draw, label, seeds=SEEDS[label], truth_fn=theirs(torch.float64))


def hidden(encoder, ids, mask) -> np.ndarray:
    """The encoder's last hidden state for `ids` under `mask`."""
    tokens = {"input_ids": ids, "attention_mask": mask}
    return np.asarray(encoder.encode(encoder.params, tokens).hidden, np.float32)


def test_tiny_checkpoint_text_projection_matches_the_reference():
    """`get_text_features` is the pooled row through `text_projection`, which
    the metrics score with; the head is loaded out of the same file."""
    model = CLIPModel.from_pretrained(str(TINY))

    def projected(inputs):
        return {"text_embeds": model.get_text_features(inputs["input_ids"], inputs["attention_mask"])}

    assert_as_exact_as_transformers(projected, ("text_embeds",), TINY,
                                    text_draw(CLIPText.from_pretrained(str(TINY))), "tiny text projection")


@pytest.mark.network
def test_the_real_checkpoint_matches_the_reference():
    """The flagship: twelve layers of clip-vit-large-patch14, fp32, from the
    checkpoint's own safetensors, against what transformers computes for the
    same prompts. Its outlier channels reach 33, where an fp32 sum carries
    errors of 2.8e-4: transformers' own float32 states lie that far from its
    float64 ones, and the rule holds Dew to them."""
    expected = reference(REAL)
    repo = json.loads((REAL / "prompts.json").read_text())["repo"]
    encoder = CLIPText.from_pretrained(repo)

    tokens = encoder.tokenize(prompts(REAL))
    assert np.array_equal(np.asarray(tokens["input_ids"], np.int32),
                          expected["input_ids"])
    assert_as_exact_as_transformers(text_tower(encoder), ("last_hidden_state", "pooler_output"), repo,
                                    text_draw(encoder), "real text tower")


@pytest.mark.network
def test_the_real_checkpoint_embeddings_match_the_reference():
    """Both heads of clip-vit-large-patch14, the twenty-four vision layers
    behind one of them, against what transformers computes for the same
    drawn prompts and drawn images (check 1)."""
    repo = json.loads((REAL / "prompts.json").read_text())["repo"]
    model = CLIPModel.from_pretrained(repo)

    shape = tuple(json.loads((REAL / "prompts.json").read_text())["images"]["shape"])
    draw = image_draw(repo, shape)

    def embedded(inputs):
        return {"image_embeds": model.get_image_features(inputs["pixel_values"]),
                "text_embeds": model.get_text_features(inputs["input_ids"], inputs["attention_mask"])}

    from transformers import CLIPTokenizer

    # The checkpoint's tokenizer alone, padded and truncated as `CLIPText.tokenize` does.
    tokenizer = CLIPTokenizer.from_pretrained(repo)
    prompts_of = text_draw(SimpleNamespace(tokenize=lambda texts: tokenizer(
        texts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True,
        return_tensors="np")))

    def drawn(seed):
        # Drawn images and drawn prompts, each its own draw of the seed.
        return ({**draw(seed)[0], **prompts_of(seed)[0]},)

    assert_as_exact_as_transformers(embedded, ("image_embeds", "text_embeds"), repo, drawn, "real embeddings")


def test_a_tower_layer_asking_wide_logits_attends_with_them():
    """`clip_layer`'s `wide_logits` reaches its attention (`MixerContext.wide_logits`): from the same
    weights and bf16 inputs, the program of a layer asking them multiplies every product over the head
    width (its attention logits) from operands of at least 32 bits, and the layer that does not, which is
    CLIP's own, from its 16-bit ones (row 4149's review, train 608: the world model's blocks build on
    `clip_layer`, attending so). Read from the program's operands, as no output shows it on a CPU, and a
    16-bit attention's logits are float32 there too (rows 5429, 5439)."""
    import jax.numpy as jnp

    from dew.nn.programs import equations
    from dew.nn.text_encoders import clip_layer

    x = jnp.asarray(np.random.default_rng(23).normal(scale=4.0, size=(2, 8, 32)), jnp.bfloat16)
    wide, narrow = (clip_layer(32, 2, 64, 8, norm_type="rms", qk_norm=True, wide_logits=flag,
                               dtype=jnp.bfloat16) for flag in (True, False))
    variables = narrow.init(jax.random.key(24), x)

    def operands(layer) -> set[np.dtype]:
        # The promoted operand dtype of every product contracting one axis the head width (16) long.
        program = jax.make_jaxpr(layer.apply)(variables, x)
        return {np.dtype(jnp.promote_types(equation.invars[0].aval.dtype, equation.invars[1].aval.dtype))
                for equation in equations(program.jaxpr) if equation.primitive is jax.lax.dot_general_p
                and [equation.invars[0].aval.shape[axis]
                     for axis in equation.params["dimension_numbers"][0][0]] == [16]}

    # At least 32 bits where asked (float64 under Dew's wide CPU test arithmetic), 16 where not.
    asked, own = operands(wide), operands(narrow)
    assert asked and all(dtype.itemsize >= 4 for dtype in asked)
    assert own and all(dtype.itemsize == 2 for dtype in own)
