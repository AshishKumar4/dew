"""Phi's parallel biased decoder and Phi's and GPT-J's affine training heads, against transformers 5.16.1."""

import contextlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import (
    dew_next_token_loss,
    fixture_ids,
    next_token_losses,
    respelled,
    transformers_arms,
    transformers_model,
)
from model_support import attending
from reference_error import as_given, assert_as_exact

from dew.interop import Pretrained

ROOT = Path(__file__).parent / 'fixtures' / 'hf'
DIRECTORY = ROOT / 'phi-tiny'

AFFINE_HEADS = {"phi-tiny": (16, {"head_chunks": 3}), "gptj-tiny": (8, {})}
"""Each recorded decoder with a biased head (Phi's parallel decoder, GPT-J's interleaved partial rotary in
the shared rotate-half layout): its declared draws of ids against transformers' cross entropy over its
logits (check 1, sized by `seeds_for` paired with Dew's token scores on the CPU), and how its objective cuts
its head beside the tiles every case takes."""


@attending("reference")
@pytest.mark.parametrize("fixture", sorted(AFFINE_HEADS))
def test_an_affine_head_trains_through_the_public_objective(fixture):
    """The public objective's per-token losses through a decoder's biased head, cut in tiles (and Phi's in
    chunks too), are on par with the cross entropy of transformers' logits, from its float64 twin's, over
    drawn ids (check 1); its correct-token marks are the logits' argmax, the head's bias takes a gradient,
    and a step along it lowers the loss."""
    from dew.objectives.lm import LMObjective

    directory = ROOT / fixture
    seeds, cut = AFFINE_HEADS[fixture]
    loaded = Pretrained.load(directory, dtype='float32')
    draw = fixture_ids(directory)
    ids = jnp.asarray(draw(0)[0])
    objective = LMObjective(loaded.model, seq_len=ids.shape[1] - 1, variables=loaded.variables,
                            head_tile=(3, 17), ema_decay=None, **cut)

    def loss(params, ids):
        scores = objective.token_scores({'params': params}, ids)
        return scores.losses.mean(), scores

    reference, truth = transformers_arms(transformers_model(directory), next_token_losses)
    assert_as_exact(lambda ids: loss(loaded.variables['params'], jnp.asarray(ids))[1].losses, reference, draw,
                    f'{fixture} affine-head likelihoods', seeds=seeds, truth_fn=truth)

    (value, scores), gradient = jax.value_and_grad(loss, has_aux=True)(loaded.variables['params'], ids)
    logits = loaded.model.apply(loaded.variables, ids[:, :-1])
    np.testing.assert_array_equal(scores.correct, (logits.argmax(-1) == ids[:, 1:]).astype(jnp.float32))
    assert np.linalg.norm(gradient['head_bias']) > 0
    changed = jax.tree.map(lambda parameter, grad: parameter - 1e-3 * grad,
                           loaded.variables['params'], gradient)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient))
    assert float(loss(changed, ids)[0]) < float(value)


YARN = {"rope_type": "yarn", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "factor": 4.0,
        "original_max_position_embeddings": 12, "beta_fast": 32.0, "beta_slow": 1.0}
"""A YaRN entry over Phi's half rotary, which transformers ramps over `head_dim * partial_rotary_factor`
(`_compute_yarn_parameters`): its rows of 32 tokens reach well past the 12 the ramp stretches from."""

YARN_SEEDS = 64
"""The YaRN source's declared draws (check 1, `assert_as_exact`), sized by `seeds_for` on armada."""


def yarn_source(tmp_path) -> Path:
    """phi-tiny's checkpoint under `YARN`."""
    return respelled(DIRECTORY, tmp_path / 'phi-yarn', lambda config: {**config, 'rope_parameters': YARN})


@attending("reference")
def test_a_yarn_phi_trains_as_transformers_computes_it_and_writes_it_back(tmp_path):
    """Phi rotates half its head, the 'default' partial rotary, and transformers' YaRN ramps that half
    alone, and PhiModel's embedding leaves its pad row untrained by its lookups (padding_idx). Dew's
    logits and every parameter's gradient of the next-token loss over drawn rows of 32 tokens, the pad
    id among them, are on par with transformers' float32 run by check 1, from its float64 run; the export
    writes the ramp and the fraction in one record, which transformers reads to the logits it
    computes for the source, and which loads back to the same model."""
    import torch
    from transformers import AutoModelForCausalLM

    from _dew_torch.precision import float64, float64_twin
    from dew.interop import PretrainedDecoder
    from dew.nn.rope import YarnScaling

    source = yarn_source(tmp_path)
    loaded = Pretrained.load(source, dtype='float32')
    assert isinstance(loaded.model.rope_scaling, YarnScaling) and loaded.model.partial_rotary_factor == 0.5

    def dew(ids):
        (_, logits), gradient = jax.value_and_grad(dew_next_token_loss, argnums=2, has_aux=True)(
            loaded.model, loaded.variables, loaded.variables['params'], ids)
        return logits, gradient

    stepped = jax.jit(dew)

    @as_given
    def ours(ids):
        logits, gradient = stepped(jnp.asarray(ids, jnp.int32))
        return {'logits': logits, 'gradients': {
            layout.name: np.asarray(layout.export({'params': gradient})).reshape(layout.shape)
            for layout in loaded.weight_layouts}}

    narrow_model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32).eval()
    narrow_model.set_attn_implementation('eager')
    wide_model = float64_twin(narrow_model, lambda: AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float32).eval())
    wide_model.set_attn_implementation('eager')

    def reference(model, *, wide=False):
        @as_given
        def run(ids):
            model.zero_grad(set_to_none=True)
            with float64() if wide else contextlib.nullcontext():
                tokens = torch.from_numpy(np.asarray(ids, np.int64))
                output = model(tokens, labels=tokens)
                output.loss.backward()
            return {'logits': output.logits.detach().numpy(),
                    'gradients': {name: parameter.grad.detach().numpy().copy()
                                  for name, parameter in model.named_parameters()}}

        return run

    def draw(seed):
        return (np.random.default_rng([0xA2, seed]).integers(0, 64, (4, 32)).astype(np.int32),)

    assert_as_exact(ours, reference(narrow_model), draw, 'phi under a partial YaRN', seeds=YARN_SEEDS,
                    truth_fn=reference(wide_model, wide=True))

    export = tmp_path / 'export'
    PretrainedDecoder.from_model(loaded.model, loaded.variables).save(export)
    written = json.loads((export / 'config.json').read_text())['rope_parameters']
    assert {key: written[key] for key in YARN} == YARN
    assert Pretrained.load(export, dtype='float32').model == loaded.model

    def transformers_logits(directory):
        model = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.float32).eval()
        with torch.no_grad():
            return model(torch.from_numpy(draw(0)[0].astype(np.int64))).logits.numpy()

    np.testing.assert_array_equal(transformers_logits(export), transformers_logits(source))
