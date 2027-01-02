# Diffusion language models

A diffusion language model writes a span of text by denoising it, all its positions at once, rather than one token after another. Dew trains masked diffusion models (MDLM's objective), runs LLaDA and Dream from their released weights, and runs and fine-tunes DiffusionGemma's block diffusion. The examples run on a CPU in seconds; [Language models](language_models.md) covers the autoregressive decoders, tokenizers and token files they share.

The masked example below trains on the same small corpus as that page's, written in the token-store layout. The examples after it read the tiny checkpoints under `tests/fixtures/hf` in a Dew repository checkout.

```python
import jax
import jax.numpy as jnp
import numpy as np
import optax
from pathlib import Path

import dew
from dew import Trainer
from dew.data import ByteTokenizer, presets
from dew.data.sinks import export
from dew.data.sources import TokenFiles
from dew.nn.backbones import CausalTransformer
from dew.optim import OptimConfig

tokenizer = ByteTokenizer()
stories = [
    "Once upon a time, there was a little girl named Lily. She had a red ball.",
    "One day, Lily saw a big dog in the park. The dog wanted to play.",
    "Lily threw the ball and the dog ran after it. They played all day.",
    "At night, Lily went home. She was happy and tired.",
]
ids = np.array(tokenizer.encode(" ".join(stories * 200)), dtype=np.int32)
metadata = {"token_store": True, "tokenizer": "byte", "vocab_size": tokenizer.vocab_size,
            "dtype": "int32", "eos_id": None}
export([{"text": ids[len(ids) // 20:]}], "data/stories-byte/train", format="array_record",
       metadata=metadata, length_field="text")
train = TokenFiles("data/stories-byte/train")
fixtures = Path(dew.__file__).parents[2] / "tests" / "fixtures" / "hf"
```

## Masked diffusion

`MaskedDiffusionObjective` trains a bidirectional decoder to recover masked tokens under MDLM's negative ELBO. As in MDLM's SUBS parameterization, the mask token gets no probability mass, so its column is left out of the cross entropy's partition. LLaDA's published training script takes the cross entropy over the whole vocabulary, so its loss values differ from Dew's by that term. Each row holds exactly `seq_len` tokens, because there is no next-token shift; `token_windows` at `seq_len=63`, whose rows hold 64 IDs, feeds a 64-token objective. The mask token needs an ID of its own, here the one after the last byte:

```python
from dew.diffusion.discrete import MDLM
from dew.objectives.diffusion import MaskedDiffusionObjective

masked_data = train.shuffle(seed=0).repeat().pipe(presets.token_windows, seq_len=63, batch=16)
mask_id = tokenizer.vocab_size
process = MDLM(mask_id=mask_id)()
masked_model = CausalTransformer(vocab_size=mask_id + 1,
                                 emb_features=64, num_layers=2, num_heads=2,
                                 mlp_features=256, max_seq_len=64, causal=False)
masked_objective = MaskedDiffusionObjective(masked_model, process, seq_len=64)
masked_state = Trainer(masked_objective, OptimConfig(lr=3e-3), key=jax.random.key(4)).fit(
    masked_data, steps=300, log_every=150)
drawn = process.generate(masked_model, masked_state.variables,
                         [tokenizer.encode("One day, Lily")], 24, key=jax.random.key(5))
print(tokenizer.decode(drawn.tokens[0]))
```

```text
Training CausalTransformer from step 0 to 300: 147,968 parameters, on 1 × cpu, batch 16, float32
step 150/300  loss 2.317  masked_accuracy 32.2%  masked_fraction 47.3%  step_time_ms 24.75  samples_per_sec 646.4  accepted 100.0%  0:00:04 left
step 300/300  loss 1.414  masked_accuracy 43.1%  masked_fraction 50.5%  step_time_ms 21.53  samples_per_sec 743.0  accepted 100.0%
Trained 300 steps in 0:00:16: first step after 9.75 s, then 44.8 step/s
40.6% of the wall time in steps, final loss 1.414
One day, Lily tond �ara d Linted thed
```

The loss is MDLM's negative ELBO per token. `process.generate` unmasks the 24 tokens after the prompt together, in MDLM's 128 reveal steps by default (`steps=`), then fills what is still masked with the model's most likely tokens, as MDLM's noise removal does. A model this small, after 300 steps, draws broken fragments of words rather than a sentence, and a byte it draws that ends no character decodes as `�`.

On TinyStories, with the GPT-2 tokenizer, a 4-layer, 256-wide model trained on 128-token rows at batch 64 took about five minutes for 4,000 steps on an L4. Its loss fell from 3.48 at step 1,000 to 2.78 at step 4,000, and validation perplexity reached 15.0. That perplexity is exp of the ELBO, an upper bound on the model's own perplexity, so it does not compare directly with an autoregressive decoder's. One draw of 48 tokens read:

> Once upon a time, in a small town, there lived a little girl named Lily. Mia loved whistle. She had an key telling to try to sleep. One day, she always to see her favorite mom, dad unate to have lots of.

Dew runs LLaDA and Dream through this masked-token path, from their released weights. They read the whole sequence at once and fill in masked tokens, so they need a mask token ID and `MaskedDiffusionObjective`; changing the loss of an autoregressive model is not enough. `PretrainedMaskedDecoder.load(...).text_generation()`, `dew.pipeline(source_or_run)` and `MaskedDiffusionObjective.pipeline(state)` all return a `MaskedGeneration` task.

The task fills in the masks the way each release does, where Dew has that sampler:

| Model | How it generates |
|---|---|
| Dream, DiffuCoder | Dream's `origin` sampling: `Unmask` over the release's own steps |
| LLaDA 2.0 | 32 tokens at a time, over 32 steps each. `Confident` reveals the tokens drawn above 0.95 probability, and otherwise each step's share of the most confident ones |
| LLaDA 2.1 | As LLaDA 2.0, without the release's editing of tokens already revealed |
| LLaDA, LLaDA 2.2 and others | Dew's MDLM sampler over the whole response (`DiscreteProcess` with `Unmask`). LLaDA 2.2's own editing stage is not included |

At temperature 0, `Confident` takes the most likely token at each position and never the mask token. `MaskedSettings`, `MaskedGeneration` and `MaskedDiffusionObjective` accept `Confident` and `block` for any masked model. An objective over LLaDA 2.0 uses its sampler by default, and its previews still generate whole rows.

```python
from dew.interop import PretrainedMaskedDecoder

llada = PretrainedMaskedDecoder.load(fixtures / "llada-tiny", dtype=jnp.float32)
masked_task = llada.text_generation()
result = masked_task([[1, 2, 3]], 8, key=7, steps=16, n=2)
print(result.host().tokens)
```

```text
[[  1   2   3  34  71  40  47  69  66  55  36]
 [  1   2   3  88 125  84  65  97 111   3 112]]
```

Released sources that ship a tokenizer also accept text and provide `result.text`. This path handles text only and rejects media payloads and media token fields; numeric requests use `ModelInputs`. Attention validity, logical `[B, S]` positions, rotary coordinates and segment IDs pass through the masked model. The prompt stays fixed, even if it contains a literal mask ID. An MDLM walk refines all requested response positions together under bidirectional attention, a blockwise walk one block at a time, each position reading its document through its own block; mask IDs are never drawn as generated tokens.

The default step count is the source's own walk's where its family declares one (Dream's generation config, LLaDA2's 32 a block), else MDLM's 128 reveal steps (`dew.diffusion.discrete.MDLM_STEPS`), each a model evaluation, then one more for the closing clean prediction; a call can override `steps`. The `n` continuations are grouped by prompt, and continuation zero does not change when you ask for more. EOS is applied after the whole span is refined, so lengths include the first EOS and the rest is padded; an MDLM walk does not stop early at an EOS, while LLaDA2's blockwise walk stops a row after the block that revealed its end, its refinement count the steps its blocks took. A request for zero tokens keeps the prompt and reports zero refinements. `CanvasGeneration` reports lengths, EOS flags and refinement counts, and has no autoregressive log-probabilities. This path does not accept autoregressive sampling, beam or logits controls.

A source generation control that native MDLM cannot follow is rejected by name. Neutral values are accepted, as are the shared budget, continuation count, EOS and padding metadata. MDLM does not use a KV cache, so `use_cache=False` is accepted and asking for a cache is not.

Saved masked-diffusion recipe runs keep their compute and storage precision, and `dew.pipeline`'s `ema` option picks the live or EMA weights. The run record saves the objective's task settings (`MaskedDiffusionObjective.task_settings`: its process, solver, sampling steps and block), so the task it rebuilds walks as the objective's did, a source's declared walk included where the objective took it. Plain `Checkpoints` saves weights and training state but not these task settings, so a task over bare checkpoints takes the source's walk or MDLM's defaults unless you pass your own. The run saves its end-of-sequence ids: an objective over a loaded source takes the source's (`Pretrained.eos_token_ids`), and `eos_token_ids=` sets them otherwise, so the run's task and the task its record rebuilds stop a response there, as the source's own task does.

## DiffusionGemma

DiffusionGemma uses uniform-vocabulary corruption, a causal prompt encoder, a bidirectional canvas and self-conditioning. `Pretrained.load` loads the complete model. Its `BlockProcess` generation policy refines whole canvases and commits clean tokens to the shared text cache. It returns `CanvasGeneration` with response lengths (including EOS), termination flags and per-row refinement counts, and no autoregressive likelihood fields.

The next example loads the tiny reference checkpoint, then tokenizes, generates, decodes, saves and reloads it. Its synthetic vocabulary has 64 tokens. The released model ID is `google/diffusiongemma-26B-A4B-it`, which downloads large weights and needs matching host and device memory.

```python
from tempfile import TemporaryDirectory

from dew.interop import PretrainedBlockDecoder

gemma = PretrainedBlockDecoder.load(fixtures / "diffusion-gemma-workflow", dtype=jnp.float32, max_seq_len=32)
prompt = gemma.processor(["<bos> t5 t7 t9 t11"])
block_task = gemma.block_generation()
generated = block_task(prompt, 7, key=jax.random.key(11))
print(block_task.decode(generated))
with TemporaryDirectory() as checkpoint:
    gemma.save(checkpoint)
    restored = PretrainedBlockDecoder.load(checkpoint, dtype=jnp.float32,
                                           max_seq_len=32)
    replay = restored.block_generation()(prompt, 7, key=jax.random.key(11))
    np.testing.assert_array_equal(replay.tokens, generated.tokens)
```

```text
('t37 t49 t62 t14 t23 t49 t34',)
```

The last canvas is refined at full width, and the returned response is then cut to `max_new_tokens`. The prefix plus the canvas capacity, rounded up to whole canvases, must fit in `max_seq_len`. Generation defaults come from `generation_config.json`; pass a `BlockProcess` as `process=` to override them. Media go through the checkpoint's processor and run only during prompt prefill, not on every refinement. The [training-contract note](../research/inference.md#diffusiongemma-training-contract-and-open-prerequisites) explains which part of training is public (the official fine-tuning recipe) and which Google has not published (the original sampler-distillation and RL objective).

### Block diffusion fine-tuning

`BlockDiffusionObjective` ports Google's public SFT adapter, released after the model. It samples a valid response canvas, corrupts the whole response with uniform-vocabulary noise, and runs self-conditioning with a detached first pass. It then combines the canvas loss and the encoder loss, each normalized per row on its own. The default time safety margin is 1e-4 and the self-conditioning probability is 0.5. It is not the unpublished sampler-distillation and RL objective.

The next example takes one optimizer step on the tiny reference model, with a synthetic vocabulary and unequal target support. This dense model has neither the routed experts nor the vision tower that transformers' `DiffusionGemmaForBlockDiffusion` builds, so `save` refuses to export it, and you keep it as a run checkpoint instead.

A run of the image-reading model exports with `Pretrained.from_run(run).save(destination)`, which writes the config from the run's model: the text stack, the Gemma 4 tower's `vision_config` and the canvas length. Dew places images by position and keeps no image token IDs, so transformers' defaults apply to them. Because transformers reads `generation_config.json` as a closed set of fields, the run must use a Hugging Face tokenizer, whose files are its whole record, and a run on Dew's byte vocabulary is refused.

```python
from dew.objectives.diffusion import BlockDiffusionObjective
from dew.data.dataset import Loader

sft_source = fixtures / "diffusion-gemma-sft"
sft_bundle = PretrainedBlockDecoder.load(sft_source, dtype=jnp.float32, max_seq_len=32)
with np.load(sft_source / "reference.npz") as reference:
    train_tokens = np.tile(reference["tokens"], (jax.device_count(), 1))
block_data = Loader(train=lambda partition: iter([{"text": train_tokens}]), val=None,
                     records=len(train_tokens), batch=len(train_tokens))
block_objective = BlockDiffusionObjective(sft_bundle, prompt_length=4, num_canvases=2)
block_state = Trainer(block_objective, optax.sgd(0.001), key=jax.random.key(2)).fit(
    block_data, steps=1, log_every=1)
print("Optimizer updates:", int(block_state.updates))
```

```text
Training DiffusionGemma from step 0 to 1: 1,858 parameters, on 1 × cpu, batch 2, float32
step 1/1  loss 6.674  canvas_ce 3.131  encoder_ce 3.542  step_time_ms 93.39  samples_per_sec 21.42  accepted 100.0%
Trained 1 steps in 0:00:15: first step after 15.06 s
0.1% of the wall time in steps, final loss 6.674
Optimizer updates: 1
```

The LM recipe's run with `ObjectiveConfig(functools.partial(BlockDiffusionObjective, prompt_length=256))` runs the same objective; there is no separate recipe. It trains on complete token-window rows, and the chain's `seq_len + 1` must equal the objective's `prompt_length` plus a whole number of training canvases. Its `canvas_size` defaults to the checkpoint's canvas length. Packed documents are rejected, because their context boundaries differ. Block SFT logs `canvas_ce` and `encoder_ce`. It does not report autoregressive perplexity or use the autoregressive preview settings.

```python
# block_sft.py: the recipe's run over the token windows, its objective block diffusion.
import dataclasses
import functools

from dew.config import ObjectiveConfig
from dew.config.lm import LMRunConfig
from dew.data import presets
from dew.data.sources.tokens import TokenFiles
from dew.objectives.diffusion.block import BlockDiffusionObjective

run = LMRunConfig(
    data=TokenFiles("data/diffusion-token-windows").shuffle(seed=0).repeat().pipe(
        presets.token_windows, seq_len=511, batch=8),
    objective=ObjectiveConfig(functools.partial(BlockDiffusionObjective, prompt_length=256)),
    pretrained="google/diffusiongemma-26B-A4B-it", tokenizer="google/diffusiongemma-26B-A4B-it",
    max_new_tokens=0)
run = dataclasses.replace(run, optim=dataclasses.replace(run.optim, lr=0.00015))
```

```bash
dew train block_sft.py
```

The token files must use the checkpoint's tokenizer and hold the clean prompt prefix followed by the response canvases you intend. Trainer checkpoints keep the optimizer and iterator state, and `Pretrained.save` writes a complete inference checkpoint in the source format.

## Mechanics: SUBS ELBO, block-causal masks, and iterative unmasking

Autoregressive decoders enforce a strict triangular attention mask so every token depends only on its left context. Discrete diffusion language models replace that single chain with three distinct attention and denoising mechanisms inside `dew.diffusion.discrete` and `dew.objectives.diffusion`.

### Absorbing-state corruption and the SUBS ELBO

Under `MDLM`, each clean sequence $x_0 \in \{0, \dots, V-1\}^S$ draws a continuous noise time $t \in (0, 1]$ with survival probability $\alpha_t = 1 - t$ (log-linear schedule) and independently replaces each position with `mask_id` with probability $1 - \alpha_t$. In the SUBS parameterization, the denoiser's logit column for `mask_id` is clamped to $-\infty$ before `log_softmax`, and unmasked positions carry over verbatim (`carry_over`):

$$p_\theta(x_0^{(i)} = v \mid x_t) = \begin{cases} \mathbf{1}[v = x_t^{(i)}] & x_t^{(i)} \neq \text{mask} \\ \dfrac{\exp(\ell_\theta^{(i, v)})}{\sum_{u \neq \text{mask}} \exp(\ell_\theta^{(i, u)})} & x_t^{(i)} = \text{mask},\; v \neq \text{mask} \\ 0 & v = \text{mask} \end{cases}$$

The continuous-time negative ELBO weights each masked position's cross-entropy by $-\alpha_t' / (1 - \alpha_t)$ (which simplifies to $1/t$ for the linear schedule):

$$\mathcal{L}_{\text{MDLM}}(x_0) = \mathbb{E}_{t,\, x_t \sim q(\cdot \mid x_0)} \left[ \frac{-\alpha_t'}{1 - \alpha_t} \sum_{i : x_t^{(i)} = \text{mask}} -\log p_\theta\bigl(x_0^{(i)} \mid x_t\bigr) \right]$$

Excluding `mask_id` from the softmax denominator removes an exact $-\log(1 - p_{\text{mask}})$ bias per masked token compared to full-vocabulary cross-entropy scripts (such as LLaDA's original training loop). During `MaskedDiffusionObjective` training, only masked positions contribute to `Ratio.total` while the count of valid non-pad tokens supplies `Ratio.mass`, keeping gradients unbiased across variable-length packed rows.

### Block-causal attention masks vs bidirectional canvases

Whole-sequence masked diffusion (`MDLM`, `Dream`, `LLaDA`) attends bidirectionally across the entire prompt and response span at every step, preventing KV caching across generated spans. Block-diffusion architectures reconcile bidirectional denoising with KV-cached prefix reuse in two ways:

| Mechanism | Attention pattern during refinement | Corruption kernel | KV-cache reuse |
|---|---|---|---|
| **MDLM / LLaDA / Dream** | Full bidirectional attention over prompt + entire response | Absorbing `mask_id` | None (`use_cache=False`) |
| **LLaDA 2.0 blockwise walk** | Causal over prompt and committed blocks $0 \dots b-1$; bidirectional inside active 32-token block $b$; masked out for blocks $> b$ | Absorbing `mask_id` per active block | Prefix and committed blocks stay fixed while block $b$ refines |
| **DiffusionGemma** | Causal encoder over prompt + committed canvases; bidirectional denoiser over active canvas with detached self-conditioning ($p_{\text{sc}} = 0.5$, time margin $10^{-4}$) | Uniform over non-special vocabulary | Committed canvases append to the shared causal text cache |

In `BlockDiffusionObjective`, training samples a valid canvas position, corrupts the response with uniform vocabulary noise, runs a detached first pass with probability $0.5$ to feed self-conditioning logits into the main pass, and combines `canvas_ce` and `encoder_ce` with independent per-row normalization.

<!-- ILLUSTRATION: Bidirectional MDLM vs Block-Causal LLaDA2 and DiffusionGemma Self-Conditioning Masks - Side-by-side attention-mask heatmaps comparing (1) full bidirectional MDLM over prompt + response, (2) LLaDA 2.0 staircase block-causal mask with causal prefix/committed 32-token blocks and a bidirectional active block, and (3) DiffusionGemma's causal encoder + bidirectional self-conditioned canvas committing clean tokens into the shared KV cache. -->

### `Confident` iterative unmasking schedule

Uniform random unmasking (`Unmask`) commits low-confidence tokens early and locks in errors that downstream steps cannot revise without an edit pass. LLaDA 2.0's `Confident` sampler (`dew.diffusion.discrete`) unmasks high-certainty tokens first while guaranteeing forward progress on every step.

Given an active span of $S$ masked positions over $T$ refinement steps (for LLaDA 2.0, $S = 32$ and $T = 32$), step $i \in \{0, \dots, T-1\}$ computes its minimum reveal quota:

$$q_i = \min\Bigl(\lfloor S / T \rfloor + \mathbf{1}[i < S \bmod T],\; |M_i|\Bigr)$$

where $M_i$ is the set of still-masked indices. At step $i$, the model draws candidate tokens $\hat{x}^{(j)}$ and records each candidate's probability $p_j = p_\theta(\hat{x}^{(j)} \mid x^{(i)})$ (with `mask_id` forced to zero probability, and greedy argmax when `temperature=0`). `Confident` then partitions $M_i$ by threshold $\tau = 0.95$:

1. **Threshold override:** let $H_i = \{j \in M_i : p_j > 0.95\}$. If $|H_i| \ge q_i$, commit every position in $H_i$ at once, skipping extra model evaluations when the span resolves cleanly.
2. **Quota fallback:** if $|H_i| < q_i$, commit the top $q_i$ masked positions ranked by $p_j$, breaking exact probability ties deterministically left-to-right by token index so batched and single-row trajectories agree.
3. **Blockwise EOS termination:** once all positions in block $b$ are revealed, a blockwise walk checks whether EOS appeared inside block $b$. If so, the row stops immediately after block $b$ (avoiding refinement work on trailing blocks) and records the exact refinement steps executed across its active blocks.

<!-- ILLUSTRATION: Confident Iterative Unmasking Schedule (Quota vs 0.95 Threshold Override) - Step-by-step visualization of a 32-token active block showing per-position token probabilities at steps t=0, t=1, t=2: positions exceeding the 0.95 confidence bar commit together under threshold override, while uncertain steps fall back to the exact top-q_i quota with left-to-right tie-breaking until the block commits and checks EOS. -->
