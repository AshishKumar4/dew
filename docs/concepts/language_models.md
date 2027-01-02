# Language models

`LMObjective` trains a decoder on next-token prediction. It reads rows of token IDs, feeds all but the last token to the model and scores its predictions against the following tokens with cross entropy. The decoder is usually `CausalTransformer` from `dew.nn.backbones`, and `dew.sampling.generate` draws text from the trained weights. This page also covers loading published checkpoints with `Pretrained.load`, and the two non-autoregressive language objectives, `MaskedDiffusionObjective` and `BlockDiffusionObjective`.

## Example

The example writes a small corpus of token records, trains a two-layer decoder on it and generates a continuation. It uses `ByteTokenizer`, which maps each UTF-8 byte to one of 256 IDs, so it downloads nothing.

```python
import numpy as np

from dew.data import ByteTokenizer
from dew.data.sinks import export

tokenizer = ByteTokenizer()
stories = [
    "Once upon a time, there was a little girl named Lily. She had a red ball.",
    "One day, Lily saw a big dog in the park. The dog wanted to play.",
    "Lily threw the ball and the dog ran after it. They played all day.",
    "At night, Lily went home. She was happy and tired.",
]
ids = np.array(tokenizer.encode(" ".join(stories * 200)), dtype=np.int32)
held_out = len(ids) // 20
metadata = {"token_store": True, "tokenizer": "byte", "vocab_size": tokenizer.vocab_size,
            "dtype": "int32", "eos_id": None}
export([{"text": ids[held_out:]}], "data/stories-byte/train", format="array_record",
       metadata=metadata, length_field="text")
export([{"text": ids[:held_out]}], "data/stories-byte/val", format="array_record",
       metadata=metadata, length_field="text")
print(len(ids) - held_out, "training tokens,", held_out, "validation tokens")
```

```text
48830 training tokens, 2569 validation tokens
```

`export` writes each split as committed ArrayRecord shards with a manifest recording the tokenizer, vocabulary size and dtype. Each holds the token IDs as one stream, and the validation split is the head of it.

```python
import jax

from dew import Trainer
from dew.optim import OptimConfig
from dew.data import presets
from dew.data.sources import TokenFiles
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective, Perplexity
from dew.sampling import Sampling, generate

train, val = TokenFiles("data/stories-byte/train"), TokenFiles("data/stories-byte/val")
data = train.shuffle(seed=0).repeat().pipe(presets.token_windows, seq_len=64, batch=16)
held = val.pipe(presets.token_windows, seq_len=64, batch=16, records=64)
model = CausalTransformer(vocab_size=tokenizer.vocab_size,
                          emb_features=64, num_layers=2, num_heads=2, mlp_features=256,
                          max_seq_len=128)
objective = LMObjective(model, seq_len=64)
lm_state = Trainer(objective, OptimConfig(lr=3e-3), key=jax.random.key(0)).fit(
    data, validation=held, steps=100, log_every=50, eval_every=100, metrics=(Perplexity(),))
continuation = generate(model, lm_state.variables, [tokenizer.encode("One day, Lily")],
                        max_new_tokens=40, key=jax.random.key(1),
                        sampling=Sampling(temperature=0.0))
print(tokenizer.decode(continuation.tokens[0]))
```

```text
Training CausalTransformer from step 0 to 100: 147,904 parameters, on 1 × cpu, batch 16, float32
step 50/100  loss 0.2531  ce 0.2531  perplexity 1.288  token_accuracy 95.6%  step_time_ms 32.71  samples_per_sec 489.1  accepted 100.0%  0:00:01 left
step 100/100  loss 0.09353  ce 0.09353  perplexity 1.098  token_accuracy 97.2%  step_time_ms 27.76  samples_per_sec 576.4  accepted 100.0%
eval val at step 100: perplexity 1.087   loss 0.08359 (40 records in 0.91 s)
Trained 100 steps in 0:00:10: first step after 6.46 s, then 35.6 step/s
27.2% of the wall time in steps, final loss 0.09353
One day, Lily saw a big dog in the park. The dog want
```

`TokenFiles` reads each store, and the `token_windows` preset cuts its stream into windows by index: `seq_len=64` yields rows of 65 IDs under the key `text`. `LMObjective(model, seq_len=64)` feeds the first 64 to the model and scores the predictions against the next 64. Token IDs must be integers inside the model's vocabulary. `temperature=0.0` picks the most likely token at every step, and the returned row holds the prompt followed by the continuation.

The training loss is near zero because the same four sentences repeat, and validation on the held-out start of the stream scores just as low. Validation and the generation above both use the trained `lm_state.variables`, since the objective keeps no moving average unless `ema_decay` is set.

## TinyStories

The same code trains a decoder on TinyStories, a corpus of short stories in simple English, with the GPT-2 tokenizer. Download the 22 MB validation file of TinyStories V2 and export two token stores; the script reserves the first 1% for validation:

```bash
hf download roneneldan/TinyStories TinyStoriesV2-GPT4-valid.txt \
    --repo-type dataset --local-dir data
python - <<'PY'
from pathlib import Path
import numpy as np
from dew.data import HFTokenizer
from dew.data.sinks import export

tokenizer = HFTokenizer("gpt2")
ids = np.asarray(tokenizer.encode(Path("data/TinyStoriesV2-GPT4-valid.txt").read_text()), np.int32)
held = int(len(ids) * 0.01)
metadata = {"token_store": True, "tokenizer": "gpt2", "vocab_size": tokenizer.vocab_size,
            "dtype": "int32", "eos_id": None}
export([{"text": ids[held:]}], "data/tinystories/train", format="array_record",
       metadata=metadata, length_field="text")
export([{"text": ids[:held]}], "data/tinystories/val", format="array_record",
       metadata=metadata, length_field="text")
PY
```

The measured run changes these settings from the example:

| Setting | Value |
|---|---|
| Tokenizer | `HFTokenizer("gpt2")` |
| Data | `TokenFiles("data/tinystories/train")` and `TokenFiles("data/tinystories/val")`, each through `presets.token_windows` with `seq_len=256, batch=32` |
| Model | `emb_features=256, num_layers=4, num_heads=4, max_seq_len=256, dtype=jnp.bfloat16` |
| Optimizer | `OptimConfig(lr=1e-3)` |
| Objective | `LMObjective(model, seq_len=256, ema_decay=0.999)` |
| Run | `steps=2000, log_every=500, eval_every=1000` |
| Prompt | `"Once upon a time"`, 40 new tokens, `temperature=0.0` |

On one Colab L4 GPU the run takes about three minutes. The training loss falls from 2.75 at step 500 to 1.95 at step 2,000, and validation perplexity reaches 8.7. Validation reads the EMA weights, and at step 1,000 their perplexity is 29.3. One run's greedy continuation reads:

> Once upon a time, there was a little girl named Lily. She had a big, red ball. Lily loved to play with her ball. One day, she saw a big box. She wanted to open it.

GPU reductions are not bitwise repeatable by default, so a second run can continue differently after the first sentence. [Post-training](post_training.md) continues a decoder with SFT, DPO and GRPO, and [Inference](inference.md) covers generation tasks.

## Tokenizers and token files

Use one tokenizer everywhere: data preparation, model construction, decoding and checkpoint export. `ByteTokenizer` has a vocabulary of 256 and uses ID 255 as its EOS. `HFTokenizer(name)` wraps a Hugging Face tokenizer with that model's vocabulary and chat template, and downloads its files on first use.

`ByteTokenizer` and `HFTokenizer` have `encode` and `decode`. A source loaded with `Pretrained.load` has the checkpoint's own processor instead, which has no `encode`; you call it on text. `bundle.processor(["The capital of France is", "Hello"])` returns `ModelInputs`, whose `tokens` are the ID rows padded the way the tokenizer pads and whose `kwargs()` hold the attention mask and positions. `bundle.processor.decode(rows)` turns IDs back into strings, and `bundle.processor.chat(messages)` runs the checkpoint's chat template when it has one.

`RunProcessor(tokenizer)` in `dew.inference` wraps an `encode`/`decode` tokenizer in the same kind of callable, which is what a task takes as `processor=`. A text-to-image run's captions are tokenized by its condition encoder, for example `CLIPText.tokenize` in `dew.inputs`.

`export` writes token records as committed ArrayRecord shards with a producer manifest and length index. Use the same tokenizer for data, model construction, decoding and checkpoint export. `dew data export` writes one from the command line, from a store's URL (a text file's lines here), a chain's `.json` record or a Python file's `data` chain; `--tokenizer` tokenizes the records as `text.export_tokens` does, each document ended with the tokenizer's EOS unless `--no-eos` says otherwise.

```bash
dew data export data/corpus.txt data/corpus-byte --tokenizer byte --read memory
```

That command publishes the complete input. Prepare held-out records separately and read them as a second `Files` source. To preserve a token-axis head split, encode the stream once and export two slices:

```python
from pathlib import Path
import numpy as np
from dew.data import ByteTokenizer
from dew.data.sinks import export

tokenizer = ByteTokenizer()
ids = np.asarray(tokenizer.encode("The cat sat on the warm mat.\n" * 256), np.int32)
held = int(len(ids) * 0.1)
metadata = {"token_store": True, "tokenizer": "byte", "vocab_size": 256,
            "dtype": "int32", "eos_id": None}
export([{"text": ids[held:]}], "data/corpus-byte/train", format="array_record",
       metadata=metadata, length_field="text")
export([{"text": ids[:held]}], "data/corpus-byte/val", format="array_record",
       metadata=metadata, length_field="text")
```

`TokenFiles("data/corpus-byte/train")` and `TokenFiles("data/corpus-byte/val")` read those stores, and `presets.token_windows` with `seq_len=64, batch=8` cuts each into windows. Indexed mode reads producer lengths without scanning token payloads.

- `token_windows`, and `presets.lm` with `pack=None`, cut fixed windows of `seq_len + 1` IDs, `{"text": int32 [B, seq_len + 1]}`. Each starts `seq_len` IDs after the last.
- `presets.lm` with `pack="first-fit"`, its default, keeps documents in padded windows and adds aligned segment IDs and positions; `pack="concat"` concatenates and splits aligned fields. Over a store's documents it takes `tokenizer=None`.

## LMObjective

`LMObjective(model, seq_len, **options)` reads `batch["text"]` of shape `[B, seq_len + 1]`. `model` may be a loaded decoder bundle in place of the model (see [Pretrained checkpoints](#pretrained-checkpoints)). Every auxiliary term is off until its argument is set.

| Argument | Default | Meaning |
|---|---|---|
| `ema_decay` | `None` | Decay of an EMA copy, which evaluation and previews then read. `None` keeps no copy. |
| `pad_id` | `None` | Token ID whose targets carry no loss. |
| `head_chunks` | `4` | Vocabulary slices the tiled head scores in. `1` is the full pass. |
| `head_tile` | `None` | Backward tile of the head, or `'whole'` / `'tiled'`. `None` keeps the whole logits where they fit, and the fit ladder tiles them where they do not. The masked- and block-diffusion objectives take `head_chunks` and `head_tile` too: every token objective runs its head by this one policy (`dew.objectives.lm.head`). |
| `samples` | `None` | `Samples` configuration for generated previews at evaluation. |
| `variables` | `None` | The tree to start from instead of a fresh init, whole or split by `freeze` or an adapter. A split tree stays split, so its `params` train and its `frozen` part does not change. |
| `loss_role` | `None` | Count only targets whose `text_roles` entry equals this `Role` (SFT). |
| `balance` | `None` | Router training for mixture layers, an `ExpertBalance` (`dew.objectives.routing`): `balance_rate`, the aux-loss-free routing-bias update rate; `aux_loss_alpha` and `seq_aux`, DeepSeek V2's expert balance loss and its per-sequence form, which balances each packed document alone (Megatron-LM and MaxText balance a packed row as one sequence); and `router_z_loss`, ST-MoE's router z-loss coefficient. |
| `mtp_weight` | `None` | Weight of DeepSeek V3's multi-token prediction loss. |
| `z_loss` | `0.0` | PaLM's squared log-partition auxiliary. |
| `token_accuracy` | `True` | Report argmax accuracy. |
| `prefix` | `None` | A prefix run: each document's first tokens (an int) or its prompt (`"prompt"`) form one block the model reads whole, and no target inside it is scored ([Prefix blocks](#prefix-blocks)). |
| `adaptation` | `None` | `ChunkAdaptation(window, rate, select, damped, carry, layers)`: step the model's continuum levels, or its own feed-forward blocks of `layers`, in context by this loss (test-time training over the task loss, below). `None` reads the levels as trained. |

The step reports `ce`, `perplexity` and `token_accuracy`. `LMObjective` refuses a model built with `causal=False`.

### Test-time training over the task loss

A decoder can keep learning while it reads, with Nested Learning's continuum memory (Behrouz et al., [arXiv:2512.24695](https://arxiv.org/abs/2512.24695), section 7.1). Build it with `continuum=ContinuumLevel(hidden)` (`dew.nn.continuum`), a small residual layer `x + up(act(down(x)))` before the head. `up` starts at zero, so the decoder's first logits do not change.

`LMObjective(model, seq_len, adaptation=ChunkAdaptation(window=16, rate=0.01))` then updates that layer within each document. After every `window` tokens it takes a gradient step of size `rate` on the loss of those tokens, and the next window reads the updated layer. Training learns the starting point through all of those steps. Evaluation works the same way.

- `carry="document"`, the default, starts each document from the trained layer, as Titans and TTT do. Documents packed into one row stay separate.
- `carry="run"` keeps what earlier documents taught the layer. Each training update passes on the average change over its rows, in a collection named `carried` that checkpoints save and restore.
- `select` names the parts that step, `down` or `up`. The others keep their trained values.

A `rate` that is too large for the loss makes these steps diverge, as in any gradient descent. `ChunkAdaptation(damped=True)` lowers the rate at each step to one that a bound on the loss's curvature shows is safe, so a step never overshoots. When only `up` steps and the head is a plain linear map, the loss is convex, and two nearby states of the layer never move apart.

The bound does not exist for every model. Dew refuses a damped step, and says why, for `down` under a ReLU activation; for a head or an `up` that is not a linear map, such as one with a frozen FP8 product or an adapter's dropout; for a head transform whose norm states no bounds (`dew.nn.protocols.BoundedNorm`); and for Qwix rules that quantize the backward or calibrate weights other than by `absmax`.

A chain of levels, `continuum=(ContinuumLevel(hidden=64), ContinuumLevel(hidden=256))`, is the section's multi-frequency memory (equation 70): each level reads the one before it, and `ChunkAdaptation(window=(16, 64), rate=(1e-2, 2e-3))` steps each at its own window and rate, one for each level in the chain's order (a single window or rate applies to every level). The windows, ordered, each divide the next, so a slower level steps on a faster one's boundary. A token reads every level at the version its own window of that level opened with, and each window's gradient in its level is its tokens' own, read through the other levels as they read them. A damped chain bounds each level's curvature through the levels after it, their Jacobians and second derivatives in the states they read, at the states and versions each token read, so every level's step stays below `1 / L`.

`ChunkAdaptation(layers=(26, 27))` steps a decoder's own feed-forward blocks instead, section 7.3's ad-hoc level stacking: a pretrained model's blocks are the levels, its trained weights their starts, and the model's tree is unchanged. A block mid-stack reads every earlier token through attention, so the row runs chunk by chunk, a chunk the least window, through the decoder's decode cache: each chunk reads the earlier chunks from the cache as they were, at the blocks' versions they read, and each window's gradient in its block sums its chunks' loss gradients there, the cache holding the earlier chunks fixed. Continued pre-training through the steps trains the blocks' starts, the outer loss's meta-gradient. Stacked blocks step one level a row, so they read one document a row, refusing a packed row of several; they collect no routing or attention statistics, and a damped step is refused there, as attention's curvature in a mid-stack block's output has no useful bound.

`dew.eval.continual` measures continual learning: `continual_run(tasks, fit, accuracy)` trains a sequence of tasks and scores every task after each, its `AccuracyMatrix` giving the final average accuracy, each task's forgetting (its best accuracy less its last) and the backward transfer, and `label_scores` scores a language model's choice among labels by the log-likelihood its objective gives each, in context or not. `tutorials/13-continual-learning-in-context.ipynb` puts a pretrained model's blocks through class-incremental learning against the same model without adaptation.

A preview, a rollout's `policy` and a saved run's task generate with the levels stepped as the training forward steps them (`InContextDecoder`): each real token closes the slot before it as one slot of the training scan, its target counted where the loss counts it, so a row's next token is drawn from the logits its training forward gives that slot, and a run that carries its level starts each row from what it carried. Generation draws a token a row at a time (`Sample`). A damped or stacked adaptation, or a loss of one role's targets (`loss_role`), steps where no generation can: such an objective takes no `samples`, refuses `policy` and records no inference task. Its runs save and resume their trained state either way. A continuum level has no transformers counterpart, so a decoder with one does not export.

### Loss and precision

The vocabulary loss runs in float32. The head's matrix product uses the compute dtype, as it does in torch autocast and MaxText. Under bf16 compute, the hidden states and the head multiply as bf16 and sum in float32, in the backward pass too, which is 1.5x faster on an L4 and 1.6x faster on an RTX 4080 than with fp32 operands. At the default `matmul_precision` (unset or `"default"`), the logits are then rounded to bf16 and their gradient is rounded to bf16 once, as torch autocast's and MaxText's bf16 logits are. The softmax and the loss read them in float32. An fp32 model multiplies in fp32 ([Performance measurements](../performance.md)).

The rounding makes a step faster (13% for a 3-layer decoder and 3% for Qwen3-0.6B on an RTX 4080) and does not change what a run learns: over 2,000 steps the validation loss moved less than it moves between two seeds. If a run compares layouts in bf16, or resumes on a different mesh and expects the same numbers, set `matmul_precision="highest"`, which keeps the head in float32.

`token_accuracy=False` (the objective's field on a run config) skips the argmax over every logit, which costs 0.77 ms of the head's 8.0 ms on a TPU v6e. Chunking the head with `head_chunks` can lower peak memory but adds work, and the backend compiler may rewrite it; the saving depends on vocabulary size, sequence length, batch size and the compiled executable.

With bf16 compute, Dew keeps the residual stream and every norm and sublayer output in bf16, each rounded where transformers rounds a bf16 tensor, as MaxText and Megatron (with `fp32_residual_connection=False`) do. `torch.autocast` keeps the residual stream and the norms in float32 and rounds at each matmul's input, so its bf16 losses differ slightly from Dew's.

### EMA weights

`LMObjective` keeps no moving average unless `ema_decay` is set. Without one, `state.ema` is `None`, `state.averaged` raises `ValueError`, and previews and evaluation read the live variables. With `ema_decay=0.999`, `state.averaged` holds the EMA copy merged into the live variables, evaluation and previews read it, and the console labels the split `val (ema)`. The copy costs one more set of trained parameters. A checkpoint written with one setting does not restore into the other.

To measure validation perplexity, give the dataset a validation split and set `eval_every`, as in the example ([Evaluation and tracking](../guides/evaluation.md)). With a tracker and `fit(preview=True)`, `Samples` adds one generated preview per evaluation event, separate from the teacher-forced scoring of the batch.

### Gradient accumulation

With gradient accumulation, the cross-entropy and multi-token-prediction (MTP) losses are weighted by the mass of supported main targets, including the target-role masks at each MTP depth. Sequence-level router losses normalize by rows. Global router losses first add up the selected-slot counts and the score sums, then take their product. The routing bias stays fixed during an accumulation window and is updated from the window's total counts. A window with zero cross-entropy can still update when a router auxiliary loss is active. Accumulated and combined batches match only when their random draws are the same and mutable state follows its declared rules.

### Prefix blocks

`prefix` trains a prefix run. Each document's first `prefix` tokens, an int, or its tokens before the first assistant token, `"prompt"`, form one block. A layer that reads blocks whole (`AttentionMixer(bidirectional_blocks=True)` on one of the model's layer kinds) lets each token of the block see the block's later tokens too, and every other token stays causal. The loss scores no target inside its source's block, since the source would read that target off; each other target counts as usual.

```python
from dew.nn.mixers import AttentionMixer

# The example's decoder with its one layer kind reading blocks whole.
prefixed = CausalTransformer(vocab_size=tokenizer.vocab_size, emb_features=64, num_layers=2, num_heads=2,
                             mlp_features=256, max_seq_len=128, layer_types=("full_attention",) * 2,
                             kinds={"full_attention": {"mixer": AttentionMixer(bidirectional_blocks=True)}})
prefix_objective = LMObjective(prefixed, seq_len=64, prefix=16)  # or prefix="prompt" on chat rows
```

On a run config it is the objective's `prefix` field, `64` or `"prompt"`. The model's trunk must read blocks in at least one layer kind; a prediction depth's kind does not count. The run refuses a prefix longer than `seq_len`, and `mtp_weight`, because a prediction depth's layers read blocks beyond their own source and the exclusion does not cover them. A layer kind's attention chunk (`LayerKind.chunk`) cuts a block wherever the block crosses one of its multiples, and a block's places start wherever its tokens sit in their document (a window that continues a document, or a prompt after cached tokens), so a chunk of any length can cut one. The loss would drop targets that layer never saw, so a prefix, and any batch's blocks, need a trunk layer that reads blocks with no chunk.

Serving reads the same blocks. A served prompt's first `prefix` tokens form the block (the whole prompt under `"prompt"`), and its generated tokens stay causal, as in training. `TextGeneration` does this for a task built from a run's settings, and a server does it per request. A server refuses a prompt shorter than `prefix`, since its trained block would cover tokens the prompt does not hold, and one that prefills in pieces (`chunk`) refuses a block longer than a piece, since a block read whole cannot be split across pieces. Shared prefix pages (`prefix_cache`) are shared only between prompts whose blocks hold the same tokens.

The data stage `Blocks` (`dew.data.steps.blocks`) makes blocks for any chain: `Blocks(prefix=N)`, `Blocks(prompt=True)` on chat rows, or `Blocks(given="field")`, where the field gives each token a number (-1 for none) and each run of consecutive tokens with one number inside one document is a block. A batch carrying `text_block_groups` trains with those blocks whatever `prefix` says, and a model that reads no blocks refuses such a batch. A prefix run's batch that carries none, as a precompiled loader or a raw stream gives it, takes the prefix's blocks where the loss scores it and where the host counts its targets (`prefixed_fields`, the stage's own rules), so a run trains on the blocks it serves whatever built its batches; a prompt prefix reads them off the rows' `text_roles`, and refuses a batch without them.

A layer that reads blocks builds a dense mask and runs the XLA attention kernel. The in-block targets are not scored, so a prefix run counts fewer targets than the causal run over the same rows.

## Pretrained checkpoints

`Pretrained.load(name_or_dir)` reads a local Hugging Face directory or a Hub identifier into a `Pretrained` bundle that holds the native Flax model, its variables, the checkpoint's processor or tokenizer, the source config and the generation defaults. The bundle's class depends on the kind of source it read, and each class has the methods that work for that kind: `PretrainedDecoder` (text generation), `PretrainedMaskedDecoder` (LLaDA, Dream), `PretrainedBlockDecoder` (DiffusionGemma), `PretrainedPipeline` (latent diffusion, `text_to_image`) and `PretrainedFallback` (tier 3, transformers' own forward; text generation where its attention is Dew's). Every kind can take an adapter (`adapt`), and you can pass any of them in place of the model to the objective that trains it. Calling `load` on a specifi…

`LMObjective(bundle, seq_len, **options)` trains a decoder bundle from its loaded weights. With token files prepared using the checkpoint's tokenizer (`dew data export ... --tokenizer Qwen/Qwen3-0.6B`), fine-tuning uses the same trainer as training from scratch:

```python
from dew.data import presets
from dew.data.sources import TokenFiles
from dew.interop import PretrainedDecoder

data = TokenFiles("data/qwen3-tokens").shuffle(seed=0).repeat().pipe(presets.token_windows, seq_len=512,
                                                                     batch=4)
bundle = PretrainedDecoder.load("Qwen/Qwen3-0.6B", max_seq_len=512)
objective = LMObjective(bundle, seq_len=512)
state = Trainer(objective, OptimConfig(lr=1e-5), key=jax.random.key(0)).fit(data, steps=100)
```

This downloads the Hub weights and needs memory for the model, gradients and optimizer. The bundle supplies the model, the initial variables and its processor, so `objective.pipeline(state)` takes text prompts. Passing `variables=` or `processor=` as well overrides that part of the bundle.

`dew.lora.LoRA` describes a low-rank adapter with PEFT's own fields (`rank`, `modules` as PEFT's `target_modules`, `alpha`, `rslora`, `dropout`). `bundle.adapt(lora, key=)` returns the same kind of bundle with the adapter attached: the adapted model, the variables with the factors under `params` and every base weight under `frozen`, and the bound `adapter`. Any objective over that bundle trains the factors and leaves every other weight as loaded. `tuned.adapter.save` writes PEFT's adapter directory, and `tuned.save` writes the source's layout with the factors merged into the kernels. Both take the trainer's `state.variables` as they come back from `fit`:

```python
from dew.lora import LoRA

tuned = bundle.adapt(LoRA(rank=8, modules=("q_proj", "v_proj")), key=0)
objective = LMObjective(tuned, seq_len=512)
state = Trainer(objective, OptimConfig(lr=1e-4), key=0).fit(data, steps=100)
tuned.adapter.save(state.variables, "qwen3-adapter")
tuned.save("qwen3-merged", variables=state.variables)
print(objective.pipeline(state)("The capital of France is", 8, key=0).text[0])
```

`adapt` leaves `bundle` itself unchanged and returns a new value; adapting an already adapted bundle is refused. `LoRA(...).apply(model, variables, key=)` attaches the same adapter to any model and variables, including a model built from its class, and `LoRA.load(model, variables, path, layouts=)` reads an adapter that PEFT or Diffusers wrote. Both return the bound `Adapter`, whose `model` and `variables` you pass to an objective.

On the command line, a run takes the same spec as `--lora.rank 8 --lora.modules q_proj v_proj`. With `--pretrained`, the adapter goes on the loaded weights; without it, on a fresh draw of the model from the run's key. `Pretrained.from_run(run).adapter.save(...)` writes the run's factors under the source's names from the run alone. To train part of a model without an adapter, split its starting variables with `dew.batch.freeze(variables, filter)`. The leaves the filter keeps are trained and the rest stay frozen.

`PretrainedDecoder.from_model` wraps a trained `CausalTransformer` as a source bundle so you can export it, and the bundle's `save` writes the Hugging Face layout. This exports the decoder from the example and loads it back:

```python
import jax.numpy as jnp

import dew
from dew.interop import PretrainedDecoder

trained = PretrainedDecoder.from_model(model, lm_state.variables, tokenizer="byte",
                                       generation_config={"do_sample": False, "max_new_tokens": 24})
trained.save("stories-decoder")
task = dew.pipeline("stories-decoder", dtype=jnp.float32)
print(task.sampling)
result = task([tokenizer.encode("At night")], key=0).host()
print(tokenizer.decode(result.tokens[0]), result.lengths)
```

```text
Sampling(temperature=0.0, top_k=None, eos_token_ids=None, pad_token_id=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, no_repeat_ngram_size=0, min_new_tokens=0, typical_p=1.0, stop=())
At night, Lily went home. She wa [24]
```

The directory holds `config.json`, `generation_config.json` and `model.safetensors`. `generation_config.json` sets the task's defaults: `do_sample: false` becomes `temperature=0.0`, and `max_new_tokens` becomes the budget, so the call passes neither. The byte vocabulary has no Hugging Face tokenizer files, so the export records only `tokenizer_name: "byte"` and the loaded task takes token rows.

An export with an `HFTokenizer` writes the tokenizer's own files (`save_pretrained`) and does not record its name, because for a local tokenizer the name would be a path on the exporting machine. So the directory loads on any other machine, and its task accepts strings and returns `result.text`. `from_model` refuses a model whose computation the exported config would not reproduce, and names the field.

A Hub name such as `"Qwen/Qwen3-0.6B"` loads the same way, and the published checkpoint needs enough host and device memory for its weights and cache. `LMObjective.policy(params)` returns the same kind of task for a training tree, and `RolloutScheduler.sampled` samples with it. To serve the weights with Ollama or vLLM, export them and point the runtime at the directory; the [README](https://github.com/AshishKumar4/dew/blob/main/README.md#exporting-a-decoder-and-serving-it) shows the steps.

### Loading from the Hub

From the Hub, the loader fetches the configs and indexes first, then only the weight files the index's `weight_map` names, or `model.safetensors` when there is no index. It does not download other copies of the weights in the repo, such as Mistral's `consolidated.safetensors`, a pipeline's fp16 variants and root single-file checkpoints. A tensor stored in two shards is refused. `Pretrained.revision` records the commit the Hub resolved, so you know exactly what you loaded even if the branch moves later. It is `None` for a local directory.

`Pretrained.load`'s `param_dtype` defaults to float32 master weights, and `dew.pipeline`'s to `"auto"`. `param_dtype="auto"` keeps each tensor in the dtype the checkpoint stores it in, so a bf16 checkpoint's fp32 state (Mamba's `A_log`, a router's correction bias) stays fp32; a quantized checkpoint's packed weights decode to the `dtype` its `config.json` declares, or else the first floating tensor's. `Pretrained.load(..., mesh=MeshSpec(...), layout=Layout(...))`, which `dew.pipeline` calls, places each weight on its devices directly from the memory-mapped checkpoint, one device shard at a time, so the host never holds the whole translated model ([Distributed training](distributed.md) has the measurements).

A config field Dew cannot express is refused by name. The exceptions are the fields in `_INERT_FIELDS` (`dew/interop/hf_decoders.py`), which transformers 5.16.1 neither declares nor reads, such as SmolLM2's `transformers.js_config`, Qwen2.5's `use_mrope: false` and the Mamba2 ports' `rms_norm`. A family reads only the fields its transformers config class declares. A Llama config that names a sliding window is refused, because transformers' Llama attends to every key; the window is read only for a model type that applies it, such as Mistral or Ministral. MLX quantization is refused by name.

The real prompt plus the continuation must fit in `model.max_seq_len`; input padding takes no room. `Sampling` holds temperature, top-k, top-p, min-p, EOS and the output padding ID. For a loaded checkpoint, the source's `generation_config.json` fills it in, and `text_generation(sampling=...)` overrides it. Generation prepares the inputs on the host, then runs prefill and decode in one compiled call with one padded input shape and a cache cursor per row, so inputs with different valid lengths but the same padded shape reuse the executable.

The base checkpoints used below are not instruction-tuned chat models. With an instruction-tuned model, use the chat template its checkpoint documents. The [Supported models](../models.md) page lists which decoder families load, train, generate and export.

### Other weight formats

- **GGUF.** `Pretrained.load(repo, gguf_file="Model-Q4_K_M.gguf")` reads one llama.cpp file (the `gguf` extra). The file's metadata becomes the config, and every tensor is dequantized to float32 on the host. The model then trains and generates like a safetensors load, and `param_dtype` sets how it is stored. When the repo has no tokenizer, the tokenizer comes from the file. The llama, qwen2 and qwen3 architectures load, and anything else is refused. Loading a repo that has only GGUF files without `gguf_file` is refused with a message that lists its files and names the argument that loads one.
- **PyTorch pickles.** A repo with only `pytorch_model.bin` (or its index) also loads. If SFconvertbot has opened a safetensors pull request for that commit, Dew loads that `refs/pr/N` revision, logs which one, and records its commit in `Pretrained.revision`. Otherwise, with torch installed (the `torch` extra), Dew unpickles the files once with `torch.load(weights_only=True)`, which runs no code from the file. It saves them as safetensors under `~/.cache/dew/converted/` (`$XDG_CACHE_HOME/dew/converted/` when that is set), and later loads read that copy without importing torch. Without torch and without a pull request, the load is refused, and the refusal names the extra to install and the https://huggingface.co/spaces/safetensors/convert space. Local directories work the same way.
- **mamba_ssm checkpoints.** `state-spaces/mamba2-*` and other checkpoints in mamba_ssm's own format have a config.json with `d_model`, `n_layer` and `ssm_cfg` but no `model_type`. They load as the transformers Mamba2 port that transformers' conversion script would produce, and `save` writes that port.

### Model types without a Dew family

`Pretrained.load` tries three ways to load a decoder, in this order:

| Tier | When | What you get | Needs |
|---|---|---|---|
| 1. Native family | The model type is registered in Dew | Dew's kernels, sharding rules, cached generation and export | |
| 2. Verified mapping | An unregistered type computes a model Dew builds natively | The same, saved under the type's own config and tensor names | the `torch` extra |
| 3. Transformers' forward | No mapping matches, and the type is a causal LM | Training through `Trainer` and `LMObjective`, without cached generation | the `torchax` extra |

A load through tier 2 or 3 warns once and says which tier it used and why. When a required extra is missing, the load is refused and the message names it.

**Verified mapping.** Dew first tries to assemble the model from parts it knows, such as Llama's attention, Mixtral's experts and DeepSeek V3's latent attention. Granite, SmolLM3, OLMo 2, OLMoE, StableLM, LFM2, LFM2-MoE, ERNIE 4.5, Hunyuan, HY-3 and GLM-4.7-Flash load this way. If that fails, it tries each registered family that can read the config: CWM loads as Llama, and Seed-OSS as Qwen2.

Before it downloads any weights, Dew checks the mapping on a small random copy of the model. The mapping's float64 logits must be as close to Transformers' float64 logits as Transformers' own float32 run is. A model assembled from parts must also match in every gradient. A type that no mapping matches goes to tier 3. Two details to know:

- Tensors that Transformers does not read, such as the multi-token prediction layer of GLM-4.7-Flash and HY-3, are skipped.
- Hunyuan's rotary frequencies stay at their static base at every length, as vLLM serves them. Transformers recomputes them past `max_position_embeddings`.

**Transformers' forward.** Dew runs Transformers' PyTorch model through torchax. To use this tier for any source, pass `Pretrained.load(repo, fallback="torchax")`. The variables keep their torch names, split into `params`, which train, and `buffers`, which do not, and `TorchLayout` places them on a mesh. Before the download, Dew checks on a small copy that no position reads a later one and that no operation's output shape depends on the input's values. It checks each new sequence length again before the first run at that length.

- Where Dew's masks can express the model's attention, its layers run Dew's attention kernels, and packed rows keep their documents apart. Other models keep their own attention and cannot train on packed rows.
- `text_generation` refuses, and only float weights load.
- Plan for at least twice the checkpoint size in host memory, because the torch model stays loaded.
- Train with `dtype="float32"`; the weights can be stored in any `param_dtype`. In `bfloat16`, JAX sums the gradients of norm weights and biases in `bfloat16` ([jax-ml/jax#30310](https://github.com/jax-ml/jax/issues/30310)), which leaves them about 2.5 times further from float64 than torch's own `bfloat16` training.

### Multimodal checkpoints

A multimodal checkpoint loads as a `MultimodalTransformer`. Its variables hold the text decoder under `language_model` and the vision tower and projector under `tower` and `projector`; Gemma 3n and Gemma 4 also have an audio tower and its embedder, under `audio_tower` and `audio_projector`. The checkpoint's processor resizes and normalizes the media, cuts them into patches and expands the placeholders, and Dew's `Processor` runs it and lays out its outputs row by row.

To train or serve the language model alone, load it with `text_only=True`: `Pretrained.load("Qwen/Qwen3.5-0.8B", text_only=True)` builds Qwen3.5's text decoder from the checkpoint's `model.language_model.*` tensors and the tokenizer, and reads no vision tensor. It computes the multimodal model's logits on text, and `save` writes Qwen3.5's own text checkpoint (`Qwen3_5ForCausalLM`). A checkpoint whose config names a prediction depth it doesn't hold, as transformers' own re-saves of Qwen3.5 are, loads as its trunk. Its multi-token prediction depths, where it holds some, load too; `prediction_depths=0` builds none and reads none of their tensors, and `prediction_depths=n` keeps the first `n`. A training run passes both as `--source.text-only` and `--source.prediction-depths`.

The next examples read the tiny checkpoints under `tests/fixtures/hf` in a Dew repository checkout. They run on CPU and show how the calls work; the models are too small to say anything about language quality. This one loads a tiny Gemma 3 and gives it images:

```python
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from dew.interop import PretrainedDecoder

fixtures = Path(dew.__file__).parents[2] / "tests" / "fixtures" / "hf"
source = fixtures / "gemma3-native-tiny"
bundle = PretrainedDecoder.load(source, dtype=jnp.float32, max_seq_len=64)
images = np.load(source / "raw_images.npy")          # uint8 [3, 32, 32, 3]
inputs = bundle.processor(["token7 <start_of_image> token9",
                           "token5 <start_of_image> token8 <start_of_image> token6"],
                          images=[[images[0]], [images[1], images[2]]])
logits = bundle.model.apply(bundle.variables, inputs.tokens, **inputs.kwargs())
task = bundle.text_generation(sampling=Sampling(temperature=0))
for text in task(inputs, 3, key=1).text:
    print(text)
```

```text
token9token9token9
token6token6token6
```

`ModelInputs` has three parts:

| Part | Contents |
|---|---|
| `tokens` | `[B, S]` token IDs. |
| `token_fields` | `attention_mask`, `positions`, `image_indices` and `image_groups` (the soft feature and the image behind each slot, -1 for text), `audio_indices` for audio slots, and for Qwen 3.5 the three-axis `rotary_positions`. |
| `conditioning` | The media, padded to the row with the most images or clips. `pixel_values` is `[B, images, ...]` in the processor's own layout, with `image_position_ids` (Gemma 4) or `image_grid_thw` (Qwen 3.5) beside it. `input_features` and `input_features_mask` are `[B, clips, frames, mel]`. |

The two rows above have different numbers of images, so the processor left-pads the shorter one. `inputs.token_fields["attention_mask"]` is the only record of which slots are valid, and padded slots take no cache. A batch with nothing to pad has no `attention_mask` at all, and that absence is how the host says every slot is real. Without a mask, the model passes causality to the kernel as a flag and attention runs fused, which an all-true mask would prevent ([Performance measurements](../performance.md)). So code that handles both cases reads the field with `token_fields.get("attention_mask")`.

Each process pads its own rows, so on a process pool the processes agree on whether the mask is present before anything is assembled. A generation request creates the field on every process if any process has it, and leaves it out if none does. A training batch placed by `shard_batch` has it on every process. For text-only prompts, leave out `images`. Gemma 3n and Gemma 4 take `audio=[waveform, ...]`, one waveform per audio placeholder in reading order.

The processor checks token IDs, placeholder counts and media shapes on the host, and the compiled model does no checking. You pass the same `ModelInputs` to `model.apply`, the objective and `generate`. The model encodes the media at prefill, and the decode steps read the cache.

To keep training, build the bundle's objective and feed the trainer `{"text": inputs}` batches:

```python
import optax
from dew.data.dataset import Loader
from dew.training import Layout, MeshSpec

mm_objective = LMObjective(bundle, inputs.tokens.shape[1] - 1, pad_id=0)
rows = 2 * jax.device_count()
batch = inputs.take_rows(jax.numpy.arange(rows) % 2)
mm_data = Loader(train=lambda partition: iter([{"text": batch}]), val=None,
                  records=rows, batch=rows)
mm_trainer = Trainer(mm_objective, optax.sgd(1e-4), key=jax.random.key(3),
                     mesh=MeshSpec(), layout=Layout(min_shard=2**30))
mm_state = mm_trainer.fit(mm_data, steps=1, log_every=1)
bundle.save("gemma3-tiny-step1", variables=mm_state.variables)
```

`bundle.save(directory, variables=...)` writes the trained weights back under the source tensor names, together with the processor, so the directory loads again in both Dew and Transformers. The weights include Gemma 4's frozen standardization and clipping buffers, which are kept in the `constants` collection and stay bit-for-bit unchanged through training. Past `max_shard_size` (default `"5GB"`), the weights are written as numbered shards with an index.

A dense decoder or a source-layout checkpoint builds each tensor on the host only when its shard is written. A quantized source, a `from_model` export of a Gemma 4 or GLM-5-next model, and a DiffusionGemma export build the whole export first. Saving over an earlier export replaces it in one step. The new shards get fresh names and the index is written last, so a save that stops partway leaves the previous export whole. Files the export did not write, such as `model.fp16.safetensors`, are left alone.

Each family's processor emits what its reference implementation expects:

- Gemma 3 gives one fixed-resolution image per placeholder block.
- Llama 4 splits each image into local tiles and a global tile with separator tokens. It normalizes pixels in bfloat16, as the original implementation does, and the loader widens them to float32 exactly.
- Gemma 4 emits padded patch streams with 2D patch positions. It expands video placeholders, which the decoder maps to the pad embedding.
- Qwen 3.5 packs patches channel first, then time, with a grid per image. The loader derives the spatial rotary coordinates that the reference's `get_rope_index` computes.
- Gemma 3n uses the MobileNet-v5 encoder. It embeds its hard vision and audio vocabulary ranges through the multimodal embedders and keeps placeholder IDs for its per-layer inputs while masking the hard ranges, on both training and decode steps.
- DeepSeek-V4.1 ships no processor. Its release resizes and pads each image in its own `inference/image_processor.py`, which Dew does not reproduce, so the caller builds the inputs it writes. `pixel_values` is `[B, images, 3, H, W]`, normalized to [-1, 1], with H and W multiples of the patch size. Each image fills `rows * (columns + 1) + 2` positions of `image_token_id`, where rows and columns count the aligner's `downsample_ratio` squares over the patch grid. `image_indices` numbers those positions in reading order.

Audio clips have a mask that is True for valid frames. Gemma 4 inserts one placeholder per encoded frame. Gemma 3n inserts a fixed `audio_soft_tokens_per_image` per clip and fills the remaining slots with the embedder's padding token.

The Gemma 3n and Gemma 4 audio encoders are `dew.nn.audio.Gemma3nAudio` and `Gemma4Audio`, with the tower aliases `gemma3n_audio` and `gemma4_audio`. `audio_config` reads the checkpoint's `audio_config` record and rejects unknown computational fields. `audio_weights` converts the tower's own tensors and keeps Gemma 4's checkpointed clipping bounds in a frozen `constants` collection.

An encoder takes `input_features` shaped `[B, T, F]` and a boolean `input_features_mask` that is True for valid frames, and returns `AudioEncoding(features, mask)`, with the mask subsampled to the encoder's frame rate. A loaded source's processor (`Pretrained.load(...).processor`) runs the checkpoint's own Transformers feature extractor, which turns 16 kHz mono waveforms into those two arrays. Nothing resamples the audio. Gemma 3n projects audio through `Gemma3nProjector.soft_embeddings`, without the scaling used for vision. Gemma 4 reuses `Gemma4Projector`, with its input width taken from `output_proj_dims`.

## Hybrid backbones, recurrent depth, and packed coordinates

`CausalTransformer` composes heterogeneous `LayerKind` stages (full attention, sliding-window attention, sparse QSA attention, Gated DeltaNet, Kimi Delta Attention, Mamba2, and MoE blocks), multi-stream residual mixing, recurrent pass execution, and document-packed sequence layouts through shared primitives so every model family inherits the same kernels, sharding, and serving behavior.

### Recurrent depth (`Loop`) and cross-pass reads (`ResidualReads`, `TimeReads`)

A looped decoder executes a contiguous span of physical layers $[l_{\text{start}}, l_{\text{end}})$ multiple times between a prelude ($0 \dots l_{\text{start}} - 1$) and a coda ($l_{\text{end}} \dots L - 1$) (`dew.nn.backbones.looping`):

1. **Compiled execution layout:** pass 0 runs once to seed the recurrent state, and later passes $1 \dots K - 1$ run inside a scanned `PassStack` so compile time and XLA program size stay $O(1)$ in the pass count $K$.
2. **Truncated backpropagation (`backprop_steps`):** when `backprop_steps < K`, Dew inserts a static gradient boundary before the last `backprop_steps` passes so earlier passes execute forward without retaining intermediate activations for backward.
3. **Variable pass counts and shared KV caches:** at inference time, `counted_step` dispatches per-call pass counts through `lax.cond`/`lax.switch` without recompiling. Under `shared_cache`, `SharedPassView` lets every intermediate pass read the entering KV cache while only the final pass commits new keys and values to the resident store.

Plain looped transformers overwrite the residual stream at every pass, forcing one fixed-width vector to remember both early features and late refinements. `ResidualReads` (`dew.nn.pass_rules`) instead partitions $[l_{\text{start}}, l_{\text{end}})$ into sub-blocks of `block_size` layers and records each sub-block's float32 residual offset in a `SpanOffsets` bank. Before layer $l$ runs, it attends across $n$ source vectors $v_1, \dots, v_n$ (the block input $a$, the previous pass's sub-block offsets, and the current pass's completed sub-blocks and partial offset) to form a **temporary input departure** $D_l$:

$$\alpha_s = n \cdot \operatorname{softmax}_s\!\left(\frac{q_l \cdot \operatorname{RMSNorm}(v_s)}{\sqrt{d}}\right), \qquad D_l = \sum_{s=1}^{n} \bigl((\omega_{l,s} + \beta_{l,s})\alpha_s - \omega_{l,s}\bigr) v_s$$

Layer $l$ evaluates $R_l(r + D_l)$ and adds only $R_l(r + D_l)$ back to $r$ (leaving $D_l$ out of the carried residual stream so each layer injects only its own increment). When pass count varies continuously, `TimeReads(knots, anchor_shift, shortcut)` parameterizes the reader weights as a function of normalized pass time $\tau \in [0, 1]$ by linearly interpolating `active_rows` across evenly spaced knots (2 active rows for linear knot interpolation, 4 with shortcut mixing), adding a learned `AnchorShift` $c(\tau)$, an optional low-rank `adapter_rank` input projection, and `CrossPassMemory` (`memory_lanes`) slots carried across passes.

### Multi-stream hyper-connections (`mHC`)

Standard transformers carry one residual stream of width $D$. `HyperConnections` (`dew.nn.hyper_connections`) widens the residual bus to $H = \text{hc\_mult}$ parallel streams $X \in \mathbb{R}^{B \times S \times H \times D}$ while guaranteeing norm stability across depth via doubly-stochastic stream mixing:

1. Flatten and RMS-normalize the $H$ streams in float32: $\tilde{x} = \operatorname{RMSNorm}(\operatorname{reshape}(X, [B, S, H D]))$, then project $m = \tilde{x} W_{\text{mix}}^\top$ into three slices of widths $(H, H, H^2)$.
2. Compute positive read weights, write gains, and a doubly-stochastic mixing matrix $C \in \mathbb{R}^{H \times H}$:

$$\text{pre} = \sigma(m_{:H} \cdot s_0 + b_0) + \varepsilon, \qquad \text{post} = 2\,\sigma(m_{H:2H} \cdot s_1 + b_1)$$

$$C = \operatorname{SinkhornKnopp}\!\bigl(\operatorname{softmax}(m_{2H:} \cdot s_2 + b_2) + \varepsilon,\; \text{iters}\bigr)$$

   `sinkhorn` normalizes columns first and runs `iters - 1` alternating row and column normalizations in float32 so every row and column of $C$ sums to 1, preventing exponential stream blowup across deep stacks.
3. Collapse into the sublayer, then scatter and mix:

$$h = \sum_{h'=1}^{H} \text{pre}_{h'} X_{h'}, \qquad X'_{h''} = \text{post}_{h''}\, f(h) + \sum_{h'=1}^{H} C_{h', h''}\, X_{h'}$$

Two lighter variants share the same wiring: **Single-Pass mHC** (`head='carried'`, `Carried(streams, pre)`) carries the prior site's `pre` weights forward to save one projection per sublayer, while **low-rank gated residuals** (`hc_lowrank`) apply $g = \sigma(W_{\text{up}}(\operatorname{SiLU}(W_{\text{down}}(\operatorname{RMSNorm}(x))/H)))$ without cross-stream matrix mixing.

<!-- ILLUSTRATION: Loop Recurrent Depth, ResidualReads Departure Bank, and mHC Doubly-Stochastic Stream Mixing - Three-panel architecture diagram showing (1) Loop executing prelude -> pass 0 -> scanned PassStack with static backprop_steps gradient cut and SharedPassView KV commit on the final pass, (2) ResidualReads attending over SpanOffsets sub-blocks to form departure D_l = sum(((omega+beta)*alpha - omega)*v) injected into R_l(r + D_l) without polluting the carried residual, and (3) mHC collapsing H streams via pre weights, running sublayer f, and scattering via post + doubly-stochastic Sinkhorn matrix C. -->

### Sparse attention (`QSA`) and chunked linear recurrences (`GDN` / `KDA`)

Long-context hybrid backbones pair dense local or full attention with two sub-quadratic sequence mixers:

- **Query-Sparse Attention (`QSA`, `dew.nn.qsa`):** groups causal keys into fixed blocks of `indexer_compress_ratio` tokens, mean-pools each complete block, applies RMSNorm with `(1 + w)` gain, and rotates the pooled key at the block's first token position. A lightweight indexer with `indexer_n_heads` RoPE query heads of width `indexer_head_dim` scores every complete causal block:

$$\text{score}(t, b) = \sum_{h=1}^{H_{\text{idx}}} \frac{\operatorname{ReLU}(q_{t,h} \cdot k_{\text{block}, b})}{\sqrt{d_{\text{idx}}}}$$

  Main attention attends only to the top `indexer_budget // indexer_compress_ratio` complete blocks plus any trailing partial block unconditionally. During decode, `KVStore` stores `qsa_index_keys`, `qsa_index_places`, `qsa_index_starts`, `qsa_windows`, and `qsa_window_firsts` as co-pooled `SlotLeaf` tensors so paged decode scores and gathers only the selected keys without scanning full cache capacity.
- **Gated DeltaNet (`GDN`) and Kimi Delta Attention (`KDA`, `dew.nn.kda`):** both obey the single token-level affine recurrence (see [algebraic optimization](../design/algebra.md)):

$$h_t = (I - s_t B_t C_t^\top)\, D_t h_{t-1} E_t + B_t U_t^\top, \qquad o_t = Q_t^\top h_t + R_t$$

  GDN uses a scalar per-head decay $D_t = \exp(g_t) I$, while KDA uses a per-key-dimension vector decay $D_t = \operatorname{diag}(\exp(g_t))$ with $g_t = f_b(f_a(x_t)) + \text{dt\_bias}$, step size $\beta_t = \sigma(b(x_t))$, $l_2$-normalized $q_t, k_t$, and sigmoid-gated output normalization (`o_norm`). Rather than scanning sequentially over all $S$ tokens, Dew factors the sequence into chunks of width $C$ using the **compact WY representation**: with segment-local masked float32 inclusive decay prefix $G_i = \sum_{r \le i} g_r$ (avoiding cross-document prefix-difference cancellation of order $10^{-6}$) and $\Gamma_{ij} = \exp(G_i - G_j)$, the chunk's corrected values $W$ solve a $C \times C$ unit lower-triangular system:

$$\Bigl(I + \operatorname{diag}(s)\,\operatorname{strictly\_lower}\!\bigl(\sum_k C_{ik} B_{jk} \Gamma_{ijk}\bigr)\Bigr) W = U - \operatorname{diag}(s)(C \odot \gamma) h_{\text{in}}$$

  Execution splits into three stages: parallel per-chunk `prepare` (forming the triangular inverse and local contributions), a short sequential carry `step` across chunk boundaries ($h_{\text{out}} = \gamma_{\text{last}} h_{\text{in}} + \sum_j (B_j \exp(G_{\text{last}} - G_j)) W_j^\top$), and parallel `mapped` output contraction using tensor-core matrix multiplies.

<!-- ILLUSTRATION: QSA Block-Pooled Sparse Selection and Chunked Compact WY Recurrence (GDN/KDA) - Split technical diagram showing (Left) QSA compressing keys into fixed-width blocks, scoring blocks with ReLU(q . k_block) / sqrt(d_idx), selecting top-K blocks plus the trailing partial block, and routing only selected pages to full attention; (Right) GDN/KDA decomposing a sequence into chunks with segment-local fp32 decay cumsum G, parallel unit-lower-triangular WY solve, sequential chunk state carry h_in -> h_out, and parallel matmul output projection. -->

### Packed `Coordinates` and `Forks` prefix trees

Packing multiple variable-length documents into a fixed `[B, S]` batch row removes padding waste without allowing cross-document leakage (`dew.layout`). Every packed batch carries a `Coordinates` bundle:

| Field | Shape | Invariant |
|---|---|---|
| `segments` | `int32 [B, S]` | 1-indexed contiguous document ID per token; `0` marks padding. |
| `positions` | `int32 [B, S]` | Logical RoPE position restarting at `0` for each new segment (or parent length under `Forks`). |
| `real` | `bool [B, S]` | `True` on live tokens (`segments > 0`), `False` on padding. |
| `forks` (`Forks`) | `parents [B, D], depth` | Optional tree over the $D$ segments in a row: every parent index strictly precedes its children (`parents[b, d] < d`, `0` for roots). |

When multiple completions or candidate trajectories share a common prompt inside one packed row (GRPO rollouts, multi-turn chat trees, or speculative verification), `Forks` stores the shared prefix segment **once** and links child segments to its index. Every layer honors `Forks` uniformly without duplicating prefix compute:

- **Attention** masks keys to ancestor segments along the path from the root to token $t$'s segment (`segments[k]` is an ancestor of `segments[t]`, with causal ordering inside the same segment).
- **Linear recurrences (GDN, KDA, Mamba2)** reset state at root segments and inherit `h_exit` from `parents[d]` at the boundary of each child segment via `window_predecessors`.
- **Short causal convolutions** gather the final $W - 1$ tail tokens from `parents[d]` instead of reading across an unrelated document boundary.

<!-- ILLUSTRATION: Packed Coordinates and Forks Prefix-Sharing Trees Inside One Row - Sequence-layout diagram showing a single packed [B, S] row containing a shared root prompt (segment 1) branching into two child completions (segments 2 and 3) plus a separate root document (segment 4) and padding (segment 0), showing exact segment IDs, reset positions, attention ancestor visibility mask, recurrence parent-exit state handoff, and short-conv tail token gather. -->

## Diffusion language models

Masked diffusion (MDLM, LLaDA, Dream) and DiffusionGemma's block diffusion denoise a whole span at once rather than decode token by token; they have their own page, [Diffusion language models](diffusion_language_models.md).
