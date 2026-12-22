"""Liquid's LFM3 text decoder (`lfm3`) at LiquidAI/LFM3-1.7B@40ebe0a: tools/remote_code_reference.py
writes tests/fixtures/hf/lfm3-tiny, its six layers gated short convolutions between full and sliding
attention layers, whose release outputs tests/test_remote_code_releases.py holds Dew to."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from model_support import attending, compiled_init
from run_kinds import stated
from safetensors.numpy import load_file

from dew.interop import Pretrained
from dew.interop.families.lfm3 import LFM3

FIXTURES = Path(__file__).parent / 'fixtures' / 'hf'
TINY = FIXTURES / 'lfm3-tiny'
VL = FIXTURES / 'lfm3-vl-tiny'


def fixture(name: str) -> np.ndarray:
    return np.load(TINY / f'{name}.npy')


RELEASED = {'configuration_lfm3.py': 'from transformers import PretrainedConfig\n',
            'modeling_lfm3.py': 'from .lfm3_conv import conv\n', 'lfm3_conv.py': 'conv = None\n'}
"""Stand-ins for LFM3's release modules: its config's two auto_map modules, the modeling one importing a
third relatively, as the release's does (modeling_lfm3.py:48)."""


@pytest.fixture
def release_cache(tmp_path, monkeypatch) -> Path:
    """The hub's cache seeded with stand-ins for LFM3's release modules (`RELEASED`) at the commit Dew is
    held to (`DecoderFamily.release_code`), which a native export reads from it without the network:
    the snapshot directory. The network test fetches the release's own."""
    import huggingface_hub.constants

    code = LFM3.release_code
    repository = f"models--{str(code.source).replace('/', '--')}"
    snapshot = tmp_path / 'hub' / repository / 'snapshots' / code.revision
    snapshot.mkdir(parents=True)
    for file, text in RELEASED.items():
        (snapshot / file).write_text(text)
    monkeypatch.setattr(huggingface_hub.constants, 'HF_HUB_CACHE', str(tmp_path / 'hub'))
    return snapshot


@attending("reference")
@pytest.mark.parametrize("arm", ["plain", "looped"])
def test_plain_and_looped_lfm3_train_through_a_decision_run(tmp_path, release_cache, arm):
    """Plain and looped LFM3 (LiquidAI/LFM3-1.7B at da90f4c, whose config, code and weights are
    40ebe0a's, which Dew is held to; ledger 2011): a decision run from an LFM3 release trains at a fixed
    rate, plain and with a block of its layers looped twice (`DecoderRunConfig.loop`), a short
    convolution and full and sliding attention among them, under a text-only decision source (its
    language model, no prediction depth, its full-attention layers reading blocks both ways): every
    weight it trains finite, each kind of layer's weights moved, its short convolutions', its full
    attention's and its sliding attention's, and the run records its loop."""
    import shutil

    from model_support import flat_tree
    from test_decision_recipe import QWEN, TICKETS

    from dew.config import SourceOptions
    from dew.decision.config import DecisionRunConfig
    from dew.interop import PretrainedDecoder
    from dew.nn.backbones.decoder_stack import Loop

    # The tiny release at the vocabulary of a tokenizer a decision layout reads its specials from.
    model = Pretrained.load(TINY, dtype='float32').model.clone(vocab_size=289)
    variables = nn.unbox(compiled_init(model, jax.random.key(0), jnp.zeros((1, 4), jnp.int32)))
    PretrainedDecoder.from_model(model, variables).save(tmp_path / 'release')
    for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja'):
        shutil.copy(QWEN / name, tmp_path / 'release' / name)
    loop = Loop(2, step_norm=False, layers=(1, 5)) if arm == "looped" else None
    config = DecisionRunConfig.cli(["--pretrained", str(tmp_path / 'release'), "--trainer.name", arm,
                                    "--trainer.checkpoint-dir", str(tmp_path / "runs"),
                                    "--trainer.steps",
                                    "2", "--trainer.eval-every", "None", "--trainer.checkpoint-every", "None",
                                    "--trainer.log-every", "1", "--trainer.multi-host", "False",
                                    "--trainer.compilation-cache-dir", "None", "--optim.lr",
                                    "5e-06"],
                                   default=stated(DecisionRunConfig(
                                       data=TICKETS, loop=loop, source=SourceOptions(
                                           text_only=True, prediction_depths=0,
                                           attention={"full_attention": "block_bidirectional"})),
                                       model_fields={"dtype": "float32"}))
    state = config.run()
    trained = flat_tree(jax.device_get(state.variables["params"]["backbone"]))
    start = flat_tree(variables["params"])
    assert set(trained) == set(start)
    assert all(np.isfinite(trained[name]).all() for name in trained)
    kinds = json.loads((TINY / 'config.json').read_text())['layer_types']
    for kind in set(kinds):
        layers = {f"layers_{index}." for index, layer in enumerate(kinds) if layer == kind}
        moved = [name for name in trained if any(name.startswith(layer) for layer in layers)
                 and not np.array_equal(trained[name], start[name])]
        assert moved, kind
    recorded = DecisionRunConfig.load(str(tmp_path / "runs" / arm))
    assert recorded.loop == loop


def wrapped(directory: Path, **wrapper: object) -> Path:
    """The tiny LFM3 as an LFM3-VL wrapper holds it: its decoder's tensors under `model.language_model.`,
    lfm3-vl-tiny's vision tower and projector beside them, under lfm3-vl-tiny's config with `wrapper`'s
    fields."""
    from safetensors.numpy import save_file

    config = json.loads((TINY / 'config.json').read_text())
    tensors = {f"model.language_model.{name.removeprefix('model.')}": tensor
               for name, tensor in load_file(TINY / 'model.safetensors').items()}
    tensors.update({name: tensor for name, tensor in load_file(VL / 'model.safetensors').items()
                    if name.startswith(('model.vision_tower.', 'model.multi_modal_projector.'))})
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps({
        **json.loads((VL / 'config.json').read_text()), 'text_config': config, **wrapper}))
    save_file(tensors, directory / 'model.safetensors')
    return directory


