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
from model_support import attending

from dew.interop import Pretrained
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
