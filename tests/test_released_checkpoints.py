"""Network-gated released-weight checks for load, scoring, generation, SGD and export.

SmolLM2-135M and Qwen3-0.6B are revision-pinned below. Dew and Transformers
5.16.1 load the same snapshot in float32; the Torch reference stays on CPU.
The GPU run uses the suite's highest matmul precision.

Each numeric comparison holds Dew to transformers by the accuracy gate's
reference rule (`assert_as_exact_as_the_reference`): Dew's fp32 result as near
the float64 truth as transformers' fp32 result over the same ids, mask and
positions, the truth transformers' float64 twin of the same weights
(`_dew_torch.precision.float64_twin`), each logit sized by Dew's own float64
terms. No bound is fitted to a measured residual: these checkpoints' residual
streams carry massive activations (near 19279 for SmolLM2 and 6560 for
Qwen3), so their fp32 logits round by tens of eps, and the rule scales with
whatever the reference's own rounding is, where a wrong operator moves Dew
by orders of magnitude.

Each prompt is tokenized individually, then the public numeric-input seam
assembles padded rows. This does not exercise raw-text batch padding when
the source tokenizer has no pad token; masked fill uses its EOS id instead.
"""

import math

import jax
import numpy as np
import optax
import pytest
from flax import linen as nn
from model_support import attending, flat_tree
from reference_error import as_given, assert_as_exact

from dew.interop import Pretrained
from dew.objectives.lm import LMObjective

# Pinned: the numbers above are these commits' weights, and a repository
# that moved would compare dew against a different checkpoint.
CHECKPOINTS = {
    "SmolLM2-135M": ("HuggingFaceTB/SmolLM2-135M",
                     "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "Qwen3-0.6B": ("Qwen/Qwen3-0.6B",
                   "c1899de289a04d12100db370d81485cdf75e47ca"),
}
PROMPTS = ("The Cascade Range runs from northern California through Oregon and Washington, "
           "and its tallest volcano is",
           "The capital of France is")
SEQ = 32
RATE = 1e-4


pytestmark = pytest.mark.network


@pytest.fixture(scope="module", params=list(CHECKPOINTS), ids=list(CHECKPOINTS))
def checkpoint(request):
    """Which pinned checkpoint the case runs on: the key into `CHECKPOINTS`."""
    return request.param


@pytest.fixture(scope="module")
@attending("reference")
def bundle(checkpoint):
    """One released checkpoint as a native model, loaded once per checkpoint."""
    repo, revision = CHECKPOINTS[checkpoint]
    return Pretrained.load(repo, dtype="float32",
                           max_seq_len=SEQ, revision=revision)


@pytest.fixture(scope="module")
@attending("reference")
def batch(bundle):
    """The prompts as one right-padded batch, built without asking the
    tokenizer to pad.

    Each prompt goes through the processor alone, and the rows are handed
    back through `Processor.from_hf`, the seam that validates processor
    output and derives the positions. `fill` is the id the short row is
    padded with: the tokenizer's pad token when it declares one, its
    end-of-text id otherwise, since a released base checkpoint need not
    name a pad token and this changes no tokenizer.
    """
    assert bundle.processor is not None, "the released checkpoint carries no tokenizer"
    tokenizer = bundle.processor.reference
    fill = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
               else tokenizer.eos_token_id)
    rows = [np.asarray(bundle.processor(text).tokens)[0] for text in PROMPTS]
    lengths = [int(row.shape[0]) for row in rows]
    width = max(lengths)
    ids = np.stack([np.concatenate([row, np.full(width - len(row), fill, row.dtype)])
                    for row in rows])
    valid = np.stack([np.arange(width) < length for length in lengths])
    return bundle.processor.from_hf({"input_ids": ids, "attention_mask": valid}), lengths, fill


@pytest.fixture(scope="module")
@attending("reference")
def reference(bundle):
    """transformers over the same snapshot directory the loader resolved."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(bundle.source), dtype=torch.float32,
                                                 local_files_only=True)
    model.eval()
    model.set_attn_implementation("eager")
    return model


def wide_logits(model, ids, mask=None, positions=None) -> np.ndarray:
    """`model`'s float64 twin's logits for exactly the ids, mask and positions dew was given, the twin
    released as soon as they are read: a 0.6B model's float64 copy beside the float32 ones is most of
    a CI task's memory."""
    from _dew_torch.precision import float64, float64_twin

    twin = float64_twin(model)
    with float64():
        logits = reference_logits(twin, ids, mask, positions, wide=True)
    del twin
    return logits


def reference_logits(model, ids, mask=None, positions=None, *, wide: bool = False) -> np.ndarray:
    """`model`'s logits for exactly the ids, mask and positions dew was given, in float32, or as the
    model computes them where `wide`."""
    import torch

    def rows(value):
        return torch.from_numpy(np.asarray(value).astype(np.int64))

    fields = {"input_ids": rows(ids)}
    if mask is not None:
        fields["attention_mask"] = rows(mask)
        fields["position_ids"] = rows(positions)
    with torch.no_grad():
        logits = model(**fields).logits
        return (logits if wide else logits.to(torch.float32)).numpy()


@pytest.fixture(scope="module")
@attending("reference")
def scoring(bundle, batch):
    """The objective the scoring and the training step share, and its rows.

    Module-scoped because a second copy of a real parameter tree buys these
    tests nothing. No EMA: the averaged weights are not what the export
    reads.
    """
    inputs, _, fill = batch
    ids = np.asarray(inputs.tokens)
    rows = np.concatenate(
        [ids, np.full((ids.shape[0], SEQ + 1 - ids.shape[1]), fill, ids.dtype)], axis=1)
    objective = LMObjective(bundle, seq_len=SEQ, ema_decay=None, pad_id=fill)
    return objective, nn.unbox(objective.init(jax.random.key(0))), rows


@pytest.fixture(scope="module")
@attending("reference")
def trained(scoring):
    """The state after one real `Trainer` step of plain SGD over the released
    weights."""
    import grain

    from dew.data.dataset import Loader
    from dew.training import Trainer

    objective, _, rows = scoring
    count = math.lcm(rows.shape[0], jax.device_count())
    tokens = np.concatenate([rows] * (count // rows.shape[0]), axis=0)
    entries = [{"text": tokens[row]} for row in range(count)]
    stream = (grain.MapDataset.source(entries).repeat().to_iter_dataset()
              .batch(count, drop_remainder=True))
    data = Loader(train=lambda partition: iter(stream), val=None, records=count, batch=count)
    return Trainer(objective, optax.sgd(RATE), key=jax.random.key(2)).fit(
        data, steps=1, log_every=1)


SEEDS = 8
"""Each released checkpoint's declared check-1 seeds, sized by `seeds_for` paired on armada."""


def batch_draw(batch, vocab: int, salt: int, avoid: int | None = None):
    """Check 1's draw of the batch's ids: each real position a token below `vocab` (never `avoid`, the
    fill), the padding, mask and positions the batch's own."""
    inputs, _, _ = batch
    ids = np.asarray(inputs.tokens)
    valid = np.asarray(inputs.token_fields["attention_mask"]).astype(bool)

    def draw(seed):
        tokens = np.random.default_rng([salt, seed]).integers(0, vocab - (avoid is not None), ids.shape)
        if avoid is not None:
            tokens += tokens >= avoid
        return (np.where(valid, tokens, ids).astype(ids.dtype),)
    return draw


def assert_logits_as_exact(model, variables, reference, batch, label, salt):
    """Dew's fp32 logits of `model` over `variables` as exact as transformers' `reference` (check 1) over
    drawn ids (`batch_draw`) at the batch's mask and positions, real positions alone, the truth the
    reference's float64 twin."""
    inputs, _, _ = batch
    valid = np.asarray(inputs.token_fields["attention_mask"]).astype(bool)
    positions = inputs.token_fields["positions"]
    forward = jax.jit(model.apply)
    assert_as_exact(
        as_given(lambda ids: np.asarray(forward(variables, ids, **inputs.kwargs()), np.float64)[valid]),
        as_given(lambda ids: reference_logits(reference, ids, valid, positions).astype(np.float64)[valid]),
        batch_draw(batch, reference.config.vocab_size, salt), label, seeds=SEEDS,
        truth_fn=as_given(lambda ids: wide_logits(reference, ids, valid, positions)[valid]))


@attending("reference")
def test_the_trained_export_reloads_and_transformers_reads_it(
        bundle, batch, trained, checkpoint, tmp_path):
    """`Pretrained.save` writes the trained weights back into the released
    layout: `Pretrained.load` reads them back leaf for leaf, rebuilds the
    same model and still carries a tokenizer, and transformers loads the
    same directory, consuming every tensor and wanting none, and computes
    logits Dew's are as exact as over drawn ids (check 1), the truth its
    float64 twin of the exported weights."""
    import torch
    from transformers import AutoModelForCausalLM

    inputs, _, _ = batch
    state = trained
    valid = np.asarray(inputs.token_fields["attention_mask"]).astype(bool)
    export = tmp_path / "trained"

    bundle.save(export, variables=state.variables)
    ours = np.asarray(bundle.model.apply(state.variables, inputs.tokens, **inputs.kwargs()),
                      np.float32)
    again = Pretrained.load(export, dtype="float32", max_seq_len=SEQ)

    assert again.model == bundle.model, "the exported config rebuilds a different model"
    assert again.processor is not None, "the export carries no tokenizer"
    held = flat_tree(state.variables)
    for name, leaf in flat_tree(again.variables).items():
        assert np.array_equal(np.asarray(leaf), np.asarray(held[name])), name
    reloaded = np.asarray(again.model.apply(again.variables, inputs.tokens, **inputs.kwargs()),
                          np.float32)
    np.testing.assert_array_equal(reloaded[valid], ours[valid])

    # The loading report, as `tools/decoder_export_reference.py` reads it:
    # silent name drift leaves a tensor behind and a randomly initialized
    # parameter in its place, which agreeing logits below would then have to
    # catch by luck. These two families declare no module transformers lacks,
    # so nothing may be missing, mismatched or left over.
    read_back, report = AutoModelForCausalLM.from_pretrained(
        str(export), dtype=torch.float32, local_files_only=True, output_loading_info=True)
    for category in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not report.get(category), f"{category}: {report[category]}"

    read_back.eval()
    read_back.set_attn_implementation("eager")
    assert_logits_as_exact(bundle.model, state.variables, read_back, batch, f"{checkpoint} export", 0x5E3)
