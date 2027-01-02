# Inference

An inference task holds a Dew model, its variables, and any tokenizer or condition encoders that come with the source. You call it with inputs and a key or seed, and it generates. `dew.pipeline(source)` loads a task from a run directory, a checkpoint directory or a Hub repository holding either. It returns `TextGeneration` for decoders, `BlockGeneration` for DiffusionGemma, `MaskedGeneration` for masked-diffusion language models such as LLaDA and Dream, and `TextToImage` for diffusion models. `dew.inference.serving.Server` serves a `TextGeneration` with continuous batching over one resident KV cache.

## Example

The example trains a small byte-level decoder for a few seconds, then generates from it in three ways: from the training state, through a server, and from an exported checkpoint loaded with `dew.pipeline`.

```python
import dataclasses

import jax
import numpy as np

from dew import Trainer
from dew.data.dataset import Loader
from dew.optim import OptimConfig
from dew.data import ByteTokenizer
from dew.inference import RunProcessor
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective
from dew.sampling import Sampling

tokenizer = ByteTokenizer()
ids = np.array(tokenizer.encode("One day, Lily saw a big dog in the park. "
                                "The dog wanted to play. " * 40), dtype=np.int32)
rows = np.stack([ids[i:i + 65] for i in range(0, 16 * 64, 64)])
data = Loader(train=lambda partition: iter([{"text": rows}] * 200), val=None,
               records=16, batch=16)
model = CausalTransformer(vocab_size=tokenizer.vocab_size,
                          emb_features=64, num_layers=2, num_heads=2, mlp_features=256,
                          max_seq_len=128)
objective = LMObjective(model, seq_len=64)
state = Trainer(objective, OptimConfig(lr=3e-3), key=jax.random.key(0)).fit(
    data, steps=150, log_every=150)

task = objective.pipeline(state, processor=RunProcessor(tokenizer))
result = task(["One day", "The dog"], 20, key=0, n=2)
for text in result.text:
    print(repr(text))
print(result.lengths, result.terminated)
```

```text
Training CausalTransformer from step 0 to 150: 147,904 parameters, on 1 × cpu, batch 16, float32
step 150/150  loss 0.009061  ce 0.009061  perplexity 1.009  token_accuracy 99.6%  step_time_ms 59.83  samples_per_sec 267.4  accepted 100.0%
Trained 150 steps in 0:00:11: first step after 2.49 s, then 17.0 step/s
77.9% of the wall time in steps, final loss 0.009061
', Lily saw a big dog'
', Lily saw a big dog'
' play. One day, Lily'
' play. One day, Lily'
[20 20 20 20] [False False False False]
```

`objective.pipeline(state)` builds a `TextGeneration` over the trained weights without reloading a checkpoint, and `RunProcessor(tokenizer)` lets it take strings and decode its results. The call asks for 20 new tokens and `n=2` continuations per prompt, so the result has four rows: prompt zero's two continuations, then prompt one's. `result.text` has the continuations without their prompts, `lengths` counts the generated tokens, and `terminated` says whether a row stopped at EOS. The task samples at temperature 1.0, the `Sampling` default, but this decoder has memorized its one sentence, so both draws of a prompt agree.

## dew.pipeline

```text
pipeline(source, *, mesh=None, layout=None, dtype=None, param_dtype=None,
         ema=None, step=None, revision=None)
```

| Argument | Meaning |
|---|---|
| `source` | A run directory (it holds `run.json`), a checkpoint directory in a published layout, or a Hub repository holding either. |
| `mesh`, `layout` | Where the weights are placed. Without `mesh`, `MeshSpec()` puts the current process pool's devices on data parallelism. |
| `dtype` | Compute dtype. |
| `param_dtype` | Parameter storage. `None` and `"auto"` keep each tensor in the dtype it is stored in, for a run or a published source; a quantized source's packed weights decode to the dtype its `config.json` declares. `"float32"` gives a published source float32 master weights. |
| `ema` | `None` (default): the run's moving-average weights when it stored them, else the live ones. `True` requires the average; `False` reads the live weights. |
| `step` | Which of a run's checkpoints to load; refused for a source checkpoint. |
| `revision` | Pins a Hub source; refused for a run directory. |

Decoding reads the weights at the compute dtype. A text task's call and a `Server` cast each floating parameter stored wider, such as a run's float32 masters under bfloat16 compute, to that dtype once: a call before its decode loop, a server when it is built and on each `reload`. The head bias stays float32, as a source loaded at bfloat16 storage keeps it. transformers' `torch_dtype` and vLLM's `dtype` store a model the same way.

A run's `run.json` must name its objective. Saved diffusion, LM, DPO, GRPO, PPO, block-diffusion and masked-diffusion runs have generation tasks. Other kinds, such as JEPA runs, have none, and loading them raises. Loading a task also points XLA at the on-disk compilation cache, so a restarted process reuses what it compiled before, unless `JAX_ENABLE_COMPILATION_CACHE=false` turns it off ([Compilation cache](../installation.md#compilation-cache)).

Checkpoints in a published layout load through `dew.interop.Pretrained.load`, including latent-diffusion pipelines in the diffusers layout, which a `model_index.json` describes. An original-format single-file checkpoint loads with `Pretrained.load(repo_or_dir, single_file="name.safetensors")`. diffusers' key maps convert the file once, into Dew's cache, as the diffusers pipeline it describes. The configs are `repo_or_dir`'s own when it has a `model_index.json`; otherwise they are the configs of the diffusers repo that diffusers infers from the file, pinned to the commit that was fetched. A component the file does not include, such as a Flux file's text encoders and VAE, gets its weights from the same place, and if there are none there, the load names the component and stops. The cache entry is kept only after the pipeline loads, and a newer diffusers converts the file again. FLUX.1's config repos are gated on the Hub, so accept the license and log in, or load from a local directory that holds the configs. The conversion needs the `diffusers` extra; the loaded pipeline runs in JAX.

A pipeline packed into one DDUF file loads with `Pretrained.load(repo_or_dir, dduf_file="name.dduf")`. huggingface_hub's own reader checks the archive and maps its entries, which are unpacked once into Dew's cache. The pipeline then loads as the directory the file packs, the same way diffusers' `from_pretrained(..., dduf_file=)` reads it. An entry whose name points outside that directory is refused.

This exports the decoder from the example in the Hugging Face layout and loads it back:

```python
import jax.numpy as jnp

import dew
from dew.interop import PretrainedDecoder
from dew.training import MeshSpec

PretrainedDecoder.from_model(model, state.variables, tokenizer="byte").save("lily-decoder")
loaded = dew.pipeline("lily-decoder", mesh=MeshSpec(), dtype=jnp.float32)
loaded = dataclasses.replace(loaded, processor=RunProcessor(tokenizer),
                             sampling=Sampling(temperature=0.0))
print(loaded("One day", 20, key=0).text)
```

```text
(', Lily saw a big dog',)
```

The byte vocabulary has no Hugging Face tokenizer files, so the loaded task has no processor and the example attaches one. A checkpoint that includes a tokenizer loads with its processor, and its `generation_config.json` sets the sampling policy and the token budget. A Hub name such as `"Qwen/Qwen3-0.6B"` loads the same way, as long as you have enough host and device memory for its weights and cache. If you already loaded a bundle with `Pretrained.load`, `PretrainedDecoder.text_generation`, `PretrainedBlockDecoder.block_generation` and `PretrainedPipeline.text_to_image` build the same task types from it.

`dew.pipeline(directory)` rebuilds the task from the configuration saved next to the checkpoints, because the checkpoint arrays alone do not describe the model. A recipe's `RunConfig.train` writes that configuration as `run.json`. For a run you assembled by hand, save the matching configuration yourself with `config.save(directory)`. The LM recipe records the resolved model, tokenizer, sampling value and `max_new_tokens` budget, and reloading the run restores them.

## Weights

For the plain LM, image-diffusion and block-diffusion objectives, `ema=True` asks for the moving-average weights and raises if the run or state has no EMA copy, and `ema=False` reads the live weights. `dew.pipeline`, the tasks' `from_run` and `from_saved`, `objective.pipeline` and `Pretrained.from_run` all default to `ema=None`, which uses the EMA copy when the run or state has one and the live weights otherwise. DPO, GRPO and PPO keep a frozen reference in the EMA slot, so their pipelines always use the trained policy and never the reference. PPO's pipeline also leaves out the critic.

A task that loads its weights (`dew.pipeline`, `from_run`, `from_saved`) owns them: their projections pack once at the load, as its decode reads them. Its runs of like layers stack then too, unless `dew.kernels.use(layer_scan="plain")` is named around the load, so `task.variables` holds such a run under `stages` (`dew.nn.backbones.layer_names.stored_layers` reads it per layer). A task over weights you hand it keeps them as you hand them. `objective.pipeline(state)` picks weights by the same rule and keeps the arrays where the trainer already placed them. `LMObjective.policy(params, sampling)` returns a `TextGeneration` over the given parameter tree, and GRPO rollouts sample with that task. `task.bind(variables)` makes a task over another set of variables. It copies the mapping structure but shares the array buffers, so do not change or donate those arrays while a task uses them.

`TextGeneration.quantized(Quantization(...))` returns a task that stores the language-model weights the `Quantization` matches as int8 or fp8 values with their scales. It goes through the same Qwix serving path as image tasks, needs the same `dewml[quantization]` extra, and keeps the processor, sampling policy and token budget. Weight quantization is separate from `KVCache.quantized`, which changes how the cache is stored, and `Server.from_task` can use both. On a GPU, an int8 task compiles its GEMMs on cuBLAS, because XLA's Triton fusion miscomputes some int8 dots ([Distributed training](distributed.md) has the details and the options for a program you compile yourself).

```python
import jax.numpy as jnp

import dew
from dew.quantization import Quantization

task = dew.pipeline("Qwen/Qwen3-0.6B", dtype=jnp.bfloat16)
served = task.quantized(Quantization(dtype="int8", weight_only=True))
print(served("The capital of France is", max_new_tokens=20, key=0).text[0])
```

This example downloads a Hub checkpoint. `dtype="fp8"` selects e4m3 weights, and whether the quantized operations run natively depends on the hardware. To trace a decoder, `quantized` uses one numeric token as its default example input. For a multimodal model, pass `example=inputs`, a `ModelInputs` that its processor prepared with the media fields its weights need.

Weights that are already JAX arrays on devices keep their placement through Qwix. Unplaced NumPy weights from a bundle are quantized one kernel at a time on the default device and returned to host storage, ready to be placed, so quantization needs temporary device storage for one kernel at most. If a single kernel will not fit, load with `mesh=` and `layout=` so the weights are placed before quantization.

`TextToImage.quantized(Quantization(...))` returns the task with its denoiser's kernels stored as int8 or fp8 values and their scales, using Qwix's post-training quantization (the `quantization` extra). The encoders and the autoencoder keep their weights. `Quantization(dtype="int8")` quantizes weights and activations, so each matmul runs in int8. `weight_only=True` keeps activations in the compute dtype, which saves the weight memory but not the time. `patterns` chooses the modules by path.

On an RTX 4080, Dew's 176M text-to-image model holds 183 MiB of denoiser weights in int8 instead of 670 MiB. In bf16 its denoiser forward takes 21% less time, and its CLIP score stays within 0.002 of fp32 ([measurements](../performance.md#quantized-serving-of-the-176m-text-to-image-model-2026-09-28)). The time saved depends on the device: on an A100 the quantized forward is slower than the unquantized one. This example keeps the model's depthwise convolutions in float:

```python
import jax.numpy as jnp

import dew
from dew.quantization import Quantization

pipe = dew.pipeline("dewml/hybrid-dit-176m", dtype=jnp.bfloat16,
                    revision="a8da69cf12f2dc26464b72d609548cbd2c514b0a")
served = pipe.quantized(Quantization(dtype="int8", patterns=("^(?!.*spatial_fusion).*",)))
images = served(["a red fox in a snowy forest"], steps=20, key=0).host().images
```

### A release quantized in its inputs

Some quantized releases declare that each product's inputs are quantized too, at scales the runtime forms from every row as it computes. Dew reads three such declarations and computes what they say, on every device:

| Declaration in `quantization_config` | Inputs rounded |
| --- | --- |
| `quant_method: fp8` with `activation_scheme: dynamic` (DeepSeek V3, Qwen3 and MiniMax M2 in FP8) | E4M3, one scale for each `weight_block_size[1]` channels, a power of two under `scale_fmt: ue8m0` |
| compressed-tensors' `FP8_DYNAMIC` preset: 8-bit float `input_activations`, `strategy: token`, `dynamic: true` | E4M3, one scale a token |
| ModelOpt's `NVFP4` over Inkling 2's expert banks | NVFP4 or MXFP8, as each layer's bank is stored |

Only weights the release stores quantized read rounded inputs, an expert layer's projection by projection: experts storing their gate and up projections in FP8 and their down projections in bfloat16 round the inputs of the first two alone. A layer it lists as unconverted, a config with no activation scheme and ModelOpt's `W4A16_NVFP4` leave their inputs as they are. DeepSeek V4's fp4 experts do too, because its config states a scheme for its FP8 weights alone. Each product sums in fp32 and rounds once. Rounding takes extra work in every product. DeepSeek V3's form costs the most, because bfloat16 does not hold a code times an fp32 scale: Dew multiplies each value in two bfloat16 parts, twice the rows of the plain product.

`packed_weights=True` serves an FP8 release as the codes it stores. Each product then multiplies FP8 codes by FP8 codes and scales the fp32 sum of each 128 inputs, as vLLM's does, and the weights take half of bfloat16's memory. A load without it rounds each decoded weight to bfloat16, so its logits differ from the packed load's by that rounding. It packs a weight only where its inputs are rounded, so a load with `unrounded_inputs=True` keeps the weights in bfloat16. `save` writes back every byte you did not change.

`unrounded_inputs=True` loads such a release on its quantized weights alone, which is how transformers computes one on a CPU:

```python
import jax.numpy as jnp

from dew.interop import Pretrained

source = Pretrained.load("Qwen/Qwen3-0.6B-FP8", dtype=jnp.bfloat16, unrounded_inputs=True)
```

`save` writes a config that says what the model computes, so a source loaded this way saves without its activation scheme. An NVFP4 source that stores calibrated input scales loads without them too, and saves as the same weights with no input scales: `W4A16_NVFP4` for ModelOpt, no `input_activations` for compressed-tensors. ModelOpt's `FP8` has no way to say so, and `save` refuses it. A run states the option as `--source.unrounded-inputs true`.

## Placement

Inference places weights with `Layout.shardings` and its replication check, the same way the trainer does. Checkpoint restore gets explicit shardings for the current devices and does not reuse the topology that the writing process recorded.

Every process supplies its own rows. All cooperating processes must supply the same number of rows and the same tokenized shapes, and use the same execution controls, including the same number of continuations. Before any device collective runs, the processes check with each other for invalid inputs, conflicting controls and errors in prepared inputs, so an error on one process stops all of them.

Results hold global arrays sharded by row, including any filler rows that were added so the batch divides across the devices. `result.host()` returns the same record with NumPy arrays for this process's real rows; it does not gather rows from other processes. Filler rows are added as prompts, before any continuation exists, so all continuations of a prompt stay on the process that asked for them. Token generation and image prior noise use a key per global row. Canvas refinement and an explicitly sampled VAE posterior use keys for the whole batch, so changing the placed batch shape can change their draws.

### SSD-backed decoder banks

`SafetensorsBanks` and its `stream` run a decoder whose layer weights do not fit in device memory or in host RAM. The source reads a local Hugging Face safetensors checkpoint (a decoder, a media wrapper around one, or the native backbone of a decision release whose readout is stored apart) through read-only memory maps and `Pretrained.load`'s own native reader. The banked inference loop then fetches each layer when it runs, with one host read-ahead slot for the next layer, so the full decoder stack is never loaded or captured as a compiled constant.

```python
import jax
import jax.numpy as jnp

from dew.inference.banks import SafetensorsBanks
from dew.interop import translate_config
from dew.nn.backbones import CausalTransformer
from dew.sampling.text import Sampling, generate

with SafetensorsBanks("path/to/gpt-oss-20b-BF16",
                       cache_bytes=0, param_dtype="auto") as source:
    fields = {**translate_config(source.config), "max_seq_len": 128}
    model = CausalTransformer(**fields, dtype=jnp.bfloat16)
    variables = source.stream(model)
    generated = jax.block_until_ready(generate(
        model, variables, [[1, 2, 3, 4]], max_new_tokens=8,
        key=0, sampling=Sampling(temperature=0.0)))
```

The path is the local directory of a downloaded checkpoint snapshot. The loader accepts unquantized registered decoder families whose translation stays lazy, and refuses a quantized codec or a family preparation step that might materialize the model. It does not download a Hub repository or load a tokenizer, and it does not replace `dew.pipeline`'s resident loader. Tokenize inputs yourself, or put these variables in a `TextGeneration` with the matching processor.

`cache_bytes` bounds the retained host layers, not the whole process. Complete layers are admitted in read order while they fit and kept until the source closes. A sequential decoder visits every layer for each token, so keeping this prefix avoids the cyclic eviction that a smaller LRU cache would go through. Beside that cache, staging needs up to two host rows plus one leaf's conversion scratch, and the embeddings, the head, the KV cache and the runtime need memory of their own. Mapped pages are released after they are read, but this budget does not control the kernel's shared filesystem cache. Device storage must fit the resident entries, two layer rows, activations and the KV cache. Expert tensors stream as part of a whole layer, not only the experts one token selected. `read_ahead=False` turns off the host read-ahead slot.

When you size a container for a source's `place`, or any other pinned-host placement, leave room above the weights themselves. XLA's pinned-host allocator grows its regions in powers of two and keeps freed chunks, so it can reserve more than the live weights take.

Streaming is for single-device inference only. Its decoder scans the banks it streams, as any stack bound to banks does; under `dew.kernels.use(layer_scan="plain")` a streamed stack would run unrolled, which is refused. It needs a layout without host placement, and it refuses training, multi-device meshes and pipeline stages. Host callbacks need the CPU backend next to the accelerator, so if you set platforms explicitly, use `JAX_PLATFORMS=cuda,cpu` (or `<accelerator>,cpu`) before initializing JAX. Keep the source open until all executions have finished, and do not change its files in place. Its variables tree cannot be saved or exported; the original safetensors directory remains the checkpoint.

Reading the weights from disk takes almost all of the time. GPT-OSS-20B in bf16 (41.8 GB of weights) on an RTX 4080 with local NVMe decoded one token in 34 seconds, with 4.8 GB of host memory.

## Calls and results

A call takes `key`, either an integer seed or a JAX key; `key=n` means `jax.random.key(n)`.

| Control | Meaning |
|---|---|
| `max_new_tokens` | Continuation budget. A checkpoint can set a default in `generation_config.json`; if it declares only `max_length`, the budget is that total length minus the padded prompt width. A budget in the call wins. Without any, the call must pass one. |
| `n` | Continuations per prompt, a positive integer. The checkpoint's `num_return_sequences` becomes the default, whatever sampling policy you pass; otherwise 1. `n` in the call wins in both directions. |
| `sampling` | `Sampling`: temperature (default 1.0; 0 is argmax), top-k, top-p, min-p, typical-p, the repetition, presence and frequency penalties, `no_repeat_ngram_size`, `min_new_tokens`, `stop` strings, EOS IDs and the output padding ID. |

`task.sampling` holds the policy that a loaded checkpoint's `generation_config.json` declares. To change one control, replace it on that value, and the others, including the source's EOS IDs, still apply:

```python
from dataclasses import replace

policy = replace(task.sampling, repetition_penalty=1.1, stop=("\n\n",))
result = task("The capital of France is", 64, sampling=policy, key=0)
```

A fresh `Sampling(...)` in a call replaces the whole policy, except that any EOS or padding ID it leaves as `None` comes from the task, because those IDs belong to the model and its tokenizer. `stop` strings are compiled once against the task's processor, so a task needs a processor to use them. The controls run in Transformers' order, whatever order you name them in. `logits=` still overrides everything; to add a transform of your own to the chain the policy compiles to, pass `logits=policy.transforms() + (my_transform,)`.

Building a task from a source's defaults raises if an unsupported control is active, such as DoLa or wall-clock stopping. An LM run records its `sampling` value and `max_new_tokens` budget, and reloading the run keeps that preview policy. `TextToImage` has a default solver, guidance and step count. A call can override any of them, and `guidance=None` turns off classifier-free guidance.

Every result array has `n` rows per prompt, in prompt order, so `result.rows` is the number of this process's real prompts times `n`. `Generation.text` returns one string per row in the same order, and each row has its own length, termination flag and likelihoods (`behavior_log_probs`, and `raw_log_probs` for the raw policy). `Generation.text` and `CanvasGeneration.text` decode the first time they are read and cache the strings; a result with no processor raises when asked for text. A tokenizer without a pad token works as it is, because Dew tokenizes without padding and then pads the numeric rows and masks at the boundary that `RunProcessor` uses.

A `TextToImage` result's `pil()` returns the same real rows of an image batch as a list of 8-bit PIL images (RGB, or grayscale for one channel), converted to 8 bits the way `dew.artifacts.uint8_pixels` converts them. It refuses a video batch, and a result from `decode=False`, which has no images.

Each prompt is prepared, tokenized and prefilled once for all its continuations, and its media goes through the processor once per call. The continuations then run one after another on the device, so decode time grows with `n`. Each continuation reuses the cache working memory of the one before it, so only the output arrays grow. Continuation zero draws with the prompt's own key, so `n=1` and continuation zero of a larger request are the same draw. Continuation `j` folds `j` into the key, so asking for more continuations does not change the ones already drawn.

Repeated calls with the same shapes and controls reuse the compiled executables. Swapping in new weights with `bind` does not change what the model compiles to.

## Image initialization and latent handoff

`TextToImage.prepare` accepts normalized NHWC pixels or uint8 pixels through `image=`, and already-encoded images through `image_latents=`. Shapes follow the task's `InputSpec` and autoencoder. `times=` picks an explicit starting point on the source grid. The initial state is `alpha(t) * image_latents + sigma(t) * noise`, and `noise=` supplies the unit Gaussian noise.

A pixel mask has shape `[B, H, W, 1]`. Its masked-image conditions go to both guidance branches. `encode_key=None` uses the VAE posterior mean; an explicit key samples from the posterior. Condition encoders accept native prompt records as well as strings. `unconditional=` supplies one row, or one row per prompt, in place of the configured unconditional input.

`initial=` takes a latent state that is already noisy, and Dew does not add noise to it again. Prepared inputs keep their process and their concrete time grid. `task(prepared, key=..., decode=False)` skips the VAE and the image checker and returns unclipped `result.latents`, with `result.images` set to `None`. To hand off from a base model to a refiner, pass those latents to the refiner as `initial` with the matching partial grid. Normal calls return both the decoded images and the latents before decoding. Prepared inputs must belong to the task's mesh. A preparation on the source grid also records its step count, so to change the count, prepare a new initial state.

Diffusers' `strength`, `denoising_end` and `denoising_start` each choose a partial grid in this way. `strength=s` over `steps` starts where Diffusers' `get_timesteps` starts. `denoising_end=f` on a base and `denoising_start=f` on its refiner split the grid where the model time falls below `round(T * (1 - f))`, with `T` the scheduler's `num_train_timesteps`. The base runs to that point and stops, and the refiner starts from it. Both follow Diffusers' own pipelines:

```python
import dataclasses

import jax.numpy as jnp
import numpy as np

process, times = task.prepared_process(steps)
img2img = task.prepare(prompts, key=key, steps=steps, image=pixels,
                       times=times[steps - int(steps * strength):])

def split(task):
    process, times = task.prepared_process(steps)
    model_times = np.asarray(process.sampler_schedule.model_time(jnp.asarray(times[:-1])))
    return times, int(np.flatnonzero(model_times < round(T * (1 - f)))[0])

times, cut = split(base)
first = dataclasses.replace(base, final_denoise=False)
latents = first(first.prepare(prompts, key=key, steps=steps, times=times[:cut + 1]),
                key=key, decode=False).latents
times, cut = split(refiner)
images = refiner(refiner.prepare(prompts, key=key, steps=steps, initial=latents, times=times[cut:]),
                 key=key).images
```

## Serving

`Server.from_task(task, slots=, capacity=)` keeps `slots` cache rows of `capacity` positions resident, and it admits queued requests into free rows while the other rows keep decoding. Each step is one compiled program that prefills the prompts admitted in that step and draws one token for every occupied row, or a verified block of them where the task drafts speculatively (below). A request leaves its row at EOS or when its budget runs out, and the next request takes the slot. A served request draws with the key it was submitted with, folded the way a one-row `TextGeneration` call folds it, so it draws the tokens it would draw alone, except where the model's products round at boundaries that two programs' roundings cross (below, with the cache layouts).

```python
from dew.inference import PagedKV, Server

greedy = dataclasses.replace(task, sampling=Sampling(temperature=0.0))
server = Server.from_task(greedy, slots=4, capacity=128,
                          cache=PagedKV(page_size=16, pages=32, prefix_cache=True))
prompts = ["One day, Lily saw a big dog in", "One day, Lily saw a big dog in the park."]
served = server(prompts[:1], 20, key=0) + server(prompts[1:], 20, key=0)
alone = greedy(prompts, 20, key=0)
print([generation.text[0] for generation in served])
print("same as TextGeneration:", [g.text[0] for g in served] == list(alone.text))
print("prompt tokens read from shared pages:", server.prefix_hits)
```

```text
[' the park. The dog w', ' The dog wanted to p']
same as TextGeneration: True
prompt tokens read from shared pages: 16
```

The second call's prompt begins with the first call's, so its first full 16-token page comes from the prefix cache instead of a prefill.

Calling the server with a batch submits every prompt, steps until they all finish and returns one `Generation` per prompt. `server.submit(prompt, max_new_tokens, key=...)` queues one request and returns a ticket that resolves to its `Generation`. `step()` runs one device call, and `run()` steps until the queue and the rows are empty. The task's `n` must be one, and its strategy the row-wise sampler, with or without a grammar, or speculative blocks (`Speculative`): each iteration then drafts, verifies and emits a block in every row, drawing as the row-wise sampler draws. Speculative rows prefill in pieces, reuse prefixes and page as sampled rows do; on a mesh they serve as on one device (the step's checks below). `capacity` is rounded up to whole 64-slot tiles (and to whole pages, for a paged cache), and it may not exceed the model's context.

| Option | Meaning |
|---|---|
| `slots` | Rows decoded at once. |
| `capacity` | Cache positions per row; a request whose prompt and budget do not fit is refused at `submit`. |
| `admission` | The most prompts one step prefills. A step takes as many of the waiting prompts as that and as its devices have room for its compiled workspace beside the weights and the cache, the rest the steps after it, and a prompt too long for that alone goes in pieces, down to a token. Left out, a step takes as many, and as much of each, as cost them and the rows drawing beside them the least time, by what the server's own steps have taken and how soon the requests that ended were followed by others, so a burst's first prompts draw before its last ones are read, and on Rime's attention kernels it can lay prompts end to end in 64-token pieces. A prompt that does not fit continues in the next step. Where the model's layers cannot read a prompt in the rows' own forward (`Server.mixed_refusal`), prompts prefill in a second forward that holds every other row up. A step then takes prompts padded to one width together, the oldest prompt's, and counts the seconds of each forward once for every row that waits it out, so its fixed cost is shared by as many prompts as pay for it. When no row is drawing, such a step runs the prompts' forward alone and draws their first tokens from it. A hybrid decoder with gated delta net or Kimi delta attention layers compares this with padding one row per prompt, keeping whole rows for equal lengths; `admission=slots` reads them all at once, which ends a burst of one-token requests soonest. A request whose piece still does not fit, such as a block the model reads whole, fails with a `MemoryError`, and the rest run. The room is read at every admission, so memory another program takes or gives back counts: a cut holds for one step, and a prompt goes whole again once it fits. |
| `cache` | How the rows hold their cache. `DenseKV()`, each row's whole, the model's own layout unpaged. `PagedKV(...)`, one pool of pages every row draws from, in pages of its `page_size` (the model's own, else 64) and its pool of `pages`, with what the server keeps of the prompts' prefixes (below); `PagedKV(shared=True)` pages only for requests that repeat prompts (a group's samples, a session's turns), wherever the server keeps a prefix cache over the pages and the model's max_seq_len holds a row in whole pages, so each repeated prompt prefills once. Either lays a `layout` (`KVCache`) it names in place of the model's, exactly: its format (`quantized`, None unquantized), its offload and, paged, its page size (64 where it names none) and pool; `PagedKV`'s `page_size` and `pages` page the model's own layout instead. None, the default, keeps the model's own layout: over prompts that don't repeat, pages of 64 drew 13 to 21% fewer tokens a second than whole rows on an A100. |
| `chunk` | Prefill a long prompt in pieces of at most this many tokens, one piece a step. Over a dense cache it needs a model whose prompts prefill in the rows' own step (`Server.mixed_refusal`), or a `prefill_mesh`. |
| `PagedKV.prefix_cache` | Share the full prompt pages of an earlier request that began with the same tokens, and a finished request's whole history (its prompt and every draw its cache holds) with a later prompt that continues it, its full pages. Where rows keep a state beside their pages, as a recurrent layer's do, a prompt starts from the deepest state kept: each prompt leaves one at its own last full page, and one where it parts from the prompts before it, so of many questions after one system prompt the first two compute it and the rest start past it. Needs a paged cache. None, the default, keeps it wherever the layout pages and the model computes a split prompt as a whole one; a request draws what it draws without it. |
| `prefill_mesh` | Prefill the admitted prompts on a mesh of their own, as disaggregated serving does: the server keeps a copy of its weights there and moves each admission's prefilled rows to the decoding mesh, where they decode. Every cache takes it: a prompt that goes on from its own pieces (`chunk`) or an earlier prompt's pages is sent what its row holds so far, so a prompt cut into many pieces sends its earlier pages with each. Over several processes the two meshes span the same ones, and each process copies its shards between its own devices; an array laid out so that a process needs parts another holds is gathered to every host first, so give the two meshes the same split over processes. |
| `PagedKV.host_pages` | Keep that many prefix pages in host memory: a cached page the pool reclaims is copied to the host first, along with the next few to be reclaimed, and a request that shares it reads it back into a fresh page. A request waiting for a slot has its pages read back while it waits. Needs `prefix_cache`. A model whose rows keep a state beside their pages sends a state that gives way to the host too, as many states as the bytes of `host_pages` pages hold. |
| `PagedKV.prefix_store` | Keep prefix pages in files under this local directory, for this server and the next ones over the same model and weights. See [below](#keeping-prefixes-on-disk). Needs `prefix_cache`. |
| `PagedKV.store_bytes` | The most bytes `prefix_store` holds; the least recently read pages give way. Servers that share a store hold it to the smallest number any of them names while they run. By default it fills its disk up to 2 GiB of free space. |
| `PagedKV.session_ttl` | Close a [session](#sessions) once it has gone this many seconds with no request running or waiting. By default a session lasts until it is closed. Needs `prefix_cache`. |
| `decode_steps` | Decode iterations per device call that admits no prompt (default 1). |
| `repeatable` | Step each batch of requests, those a server serves until it is idle, as a new server would: no earlier batch's prefix is read, and every step is sized by the batch alone. Their likelihoods then repeat bit for bit where the device's arithmetic does (a CPU, or a GPU under `--xla_gpu_deterministic_ops`), and a step of a new size waits for its compile, which `Server.prepare` makes ahead. `with server.batch():` makes one batch of requests that come in turns. By default no step waits: a wider one already compiled runs meanwhile, with the same tokens and likelihoods rounded as its width rounds them. A served episode cohort is one repeatable batch by default (`EpisodeCollector.repeatable`). A `prefix_store` holds pages earlier runs left, which change the bits, so it needs `repeatable=False`. |

A server starts with one decoding step, which holds every row at any length, and compiles the step that takes its first prompts. Any prompt can then run in a step that is ready: padded to its width, or in pieces of it. It waits in its slot only where no ready step can take it, such as the first prompt that carries an image. A step made for fewer or shorter rows, for another number or width of prompts, or for prompts that come while no row draws, is faster. The server compiles one on another thread once running a larger step in its place has cost as much time as the compile takes, so a size your traffic only passes through compiles nothing. A server started again over the same compilation cache loads the steps an earlier one compiled as soon as it can use them. `server.prepare(prompts)` compiles before serving the steps your prompts would wait for, `prompts` the token counts to expect or prompts themselves. It compiles each length for one prompt and for as many as a step takes of a full burst, your lengths in turn. Where prompts prefill in a forward of their own it also compiles counts between those two, each a quarter of the next. A prompt that carries image or block groups compiles a step of its own, so name one of each kind you serve:

```python
server.prepare([128, 512, 2048])
```

A step pads its prompts to a power of two, 64 tokens at least, so name one length for each width your prompts come to: 512 covers every prompt of 257 to 512 tokens. Where the server keeps a prefix cache, that also prepares the narrower steps that finish a prompt whose first pages are cached. A model whose prompts prefill in a forward of their own gets a step for each count of whole prompts a step pads to, up to a full burst, so a burst and a trickle both find theirs ready.

Compiling shares the host with the steps, so a server draws more slowly until it has what it needs. To measure one, run your requests once and time them the second time.

A server that draws speculative blocks counts what became of them in `server.survival`. For each place of a block it holds how many rows were `offered` a candidate there, and how many `tested`, `kept` and `rejected` it. `kept / tested` is a place's acceptance given that every place before it was kept, so it shows where a longer `Speculative.block` stops paying. The first place holds the target's own token, which nothing tests. `bonus` counts the blocks whose row took one more token after keeping every candidate, and `emitted` the tokens the rows took. A mesh over several processes counts each process's own rows.

A pool that names no `pages` holds every row's whole `capacity`, or two thirds of the room the devices have beside the weights if that is less. The room is read once, as the server opens, and the pool keeps that size, so the server holds that memory until you release it. If something else will use the devices beside the server, such as a trainer's steps, name `pages` to hold less. When a row needs a page and none is left, the row seated last gives up its pages and prefills again later, with the same draws.

### Sessions

Name the conversation or agent a request belongs to, and the server keeps its pages until you say it is over:

```python
server = Server.from_task(task, slots=16, capacity=8192,
                          cache=PagedKV(prefix_cache=True, host_pages=4096, session_ttl=600))
ticket = server.submit(prompt, 256, key=0, session_id="chat-17")
server.run()
server.sleep_session("chat-17")  # its next request is a while off
server.close_session("chat-17")
```

Any string names a session, and there is nothing to open. The pages its requests read and wrote, including the whole history of a finished one, give way after every other cached page, on the device and in the host tier, so the next turn still finds them after a long tool call. `close_session` makes the pages only that session read the first to go, and copies none of them. A page another request read too, such as a shared system prompt's, stays like any cached prefix. A request of the session that is still running finishes as usual. `sleep_session` moves the session's pages to the host tier over the next steps and frees their room on the device; its next request reads them back. Both can be called from any thread and take effect at the next step.

A session changes what is kept, never what is drawn. A server without a prefix cache refuses `session_id`, because it has nothing to keep. Where rows keep a state beside their pages, a finished turn's state takes only room no prompt's state holds, so give a server of many conversations enough `prefix_states`.

### Keeping prefixes on disk

`PagedKV(prefix_store=path)` keeps the prefix cache in files, so it holds more than memory does and outlives the server:

```python
server = Server.from_task(task, slots=16, capacity=8192,
                          cache=PagedKV(prefix_cache=True, prefix_store="/mnt/ssd/prefixes", store_bytes=2**40))
```

A page is written the first time a second request reads it, and when the device needs its room, so prompts that never repeat are written only as they are pushed out. Writing happens behind the steps. If more pages wait than two calls can read out, the extra ones are skipped and offered again later.

A request whose prefix is on disk waits for its pages to be read, while the requests behind it take the other free slots. A request with nothing on disk doesn't wait. The host tier (`host_pages`) is optional: without one, pages go straight between the device and the disk.

Each set of weights has its own directory, named by the weights' values, the model's settings, the precision, the kernels named for its ops (`dew.kernels.use`) and the point of training it is served at, the kind of its devices, and the code that runs it. So a server never reads pages that other weights, settings, code or kinds of GPU computed, `Server.reload` switches directories, and an upgrade of Dew or jaxlib starts an empty one, as does serving on another kind of GPU. All CPUs count as one kind, so two CPU servers with different instruction sets share pages, whose values can differ in their last bits. Servers can share a store: an entry that another server evicted, or that a crash or a disk damaged, is computed again. Together they hold no more than `store_bytes`, and they never touch a file under the path that isn't the store's. A model with a setting no other process could name, such as a function typed into a notebook, is refused.

If you serve a decoder of your own, it can tell the server what its layers allow by implementing `dew.nn.protocols.Serving`. `CausalTransformer` does. Each member answers one question:

| Member | Question | Without `Serving` |
|---|---|---|
| `split_prefill_refusal` | Why must a prompt be computed whole? A reason turns off `chunk` and `prefix_cache`. | The server may split it |
| `mixed_admission_refusal` | Why can a prompt and running rows not share one forward? | They run as separate forwards |
| `cache_rebuild_position` | From which position are cached keys stale, as with LongRoPE? A position turns off paged and mixed serving. | Not checked |
| `inference_projection_groups` | Which projections can one matrix product compute together? | None |

So implement it if your decoder needs to see the whole prompt at once.

Packing projections, such as the query, key and value, saves work at each step. A task loaded from a checkpoint packs them once and keeps one copy. A task over a live objective's weights packs them for each call. Projections stay apart where a tensor-parallel layout splits the heads. `Server.reload` packs new weights the same way.

`KVCache` (`dew.nn.kv_cache`) sets a model's cache layout, a `CausalTransformer`'s `kv_cache` field, which `TextGeneration` decodes over and a server keeps unless its `cache` lays another:

| Field | Meaning |
|---|---|
| `page_size` | Pages the cache. All rows share one pool, and a request is admitted once the pool holds its prompt and budget, so the pool is sized to memory rather than to `slots * capacity`. A strategy that reparents its rows (`Regrouping`: `Beam`) decodes over the pool sized for its search, each regrouped row sharing its parent's written pages, so a prompt is held once across its beams; a model that rebuilds its cache past a position decodes unpaged, each row whole. A pool named smaller than the search needs is refused, with the least it can be. |
| `pages` | Size of the shared pool. `None` allocates one page per slot of every row, as much memory as the dense layout. Outside a server leave it unset: nothing hands out a smaller pool, and a row that would write past it fails its request. |
| `quantized` | `"int8"` stores keys and values in eight bits with one float32 scale per token and head, and rotates the keys by a Hadamard matrix first, which needs a power-of-two `head_dim`. `"float8_e4m3fn"` stores unrotated e4m3 at any `head_dim`. Either works dense or paged. |
| `groups` | Splits a paged pool into that many parts, one per equal group of rows. |

With the default dense cache, every served request draws the tokens it would draw alone, unless the model's products round at boundaries that two programs' roundings cross: a quantized decoder whose weights move at run time (a memory decoder's quantized heads) draws tokens whose likelihoods are on par with its full forward, not the lone task's tokens, and so does a paged prefill whose attention a device's paged kernel reads from the pool. `prefix_cache` hashes each page together with everything before it, and after `Server.reload(variables)` the server stops sharing the pages that the old weights wrote, and every running row prefills its prompt and the tokens it has drawn again under the new weights, so no token is drawn over another version's cache. To keep every draw inside a grammar, served or not, use `Sample(guided.json_schema(tokenizer, schema, eos_token_ids))` or `Sample(guided.regex(tokenizer, pattern, eos_token_ids))` as the task's strategy. The automaton comes from `outlines-core` (the `guided` extra), and a transform that forces a token the grammar forbids fails the request.

A paged cache decodes through a kernel that reads the pages in place where one takes the step: Rime's paged decode kernel on a GPU, and JAX's Pallas `paged_attention` for a bf16 cache on a TPU. Any other step gathers its pages first and runs the layer's own attention. `dew.nn.kv_cache.PAGED` holds the kernels and what each one takes.

Dense storage is the default. Paging is for pooled storage and prefix sharing. In bf16 a dense and a paged prefill can round differently, so a greedy continuation can change where the top logits are nearly tied.

### Cache quality

The table compares each cache format with the dense bf16 cache, on one A100 with bf16 weights over 51,100 wikitext-2 test tokens. Each sequence prefills its first half and decodes the second half one token at a time through the cache. The noise floor is the same dense cache under the `'xla'` attention kernel. Greedy agreement is over 32 continuations of 256 tokens:

| Checkpoint | Cache | Perplexity | Δ perplexity | mean \|Δ log p\| | max \|Δ log p\| | Greedy identical |
|---|---|---|---|---|---|---|
| SmolLM2-135M | dense bf16 | 20.397 | | | | |
| | noise floor (xla kernel) | 20.394 | -0.003 | 0.017 | 0.59 | 20/32 |
| | paged | 20.397 | 0.000 | 0.000 | 0.00 | 32/32 |
| | int8 | 20.398 | +0.001 | 0.022 | 1.04 | 16/32 |
| | float8 | 20.442 | +0.046 | 0.058 | 1.62 | 11/32 |
| Qwen3-0.6B | dense bf16 | 27.824 | | | | |
| | noise floor (xla kernel) | 27.832 | +0.008 | 0.019 | 0.80 | 15/32 |
| | paged | 27.824 | 0.000 | 0.000 | 0.00 | 32/32 |
| | int8 | 27.832 | +0.008 | 0.052 | 4.01 | 12/32 |
| | float8 | 27.798 | -0.025 | 0.087 | 3.29 | 3/32 |

int8 keeps perplexity within the kernel noise floor on both checkpoints and float8 does not, so prefer int8. Paged and dense int8 give identical numbers.

### Server throughput

These rates come from the same A100 and a 12-layer, 1024-wide bf16 decoder with random weights:

- 48 requests of 32 to 480 prompt tokens with 128 draws each ran at 6,360 tokens/s in 16 dense slots, and at 7,540 tokens/s in 48 slots over a paged pool of the same 192 MiB.
- int8 over a paged pool of 205 MiB ran 48 slots at 10,716 tokens/s.
- When six 1,800-token prompts arrived among 16 decoding rows, `chunk=256` cut the longest step from 31.5 ms to 7.6 ms.
- 32 requests with a shared 1,024-token prefix went from 1,927 to 2,562 tokens/s with `prefix_cache`.
- A guided step with GPT-2's vocabulary and a three-field JSON schema ran at 4,278 tokens/s, against 6,515 unguided.

### Serving on a mesh

A server runs on the mesh its task's weights are placed on. `Server.from_task` over such a task runs one step program over every device, and it places its own state with the same rule table that places the weights (`dew.mesh.DEFAULT_RULES`). The slots are split the way a batch's rows are (`activation_batch`: the data, expert and fsdp axes), so each group of devices keeps its own rows and their dense cache, or its own part of a paged pool. A request is seated in a group that has room for it and, with a prefix cache, in the group that already holds its prefix. The tensor axis splits the heads, the MLP and the vocabulary as in training, and the cache's heads are split over it too. The number of slots, the admission and a paged pool's page count must all be multiples of the number of groups.

On a mesh with a sequence or stage axis larger than one, the server decodes the model's stack and sequences whole (`dew.nn.sharding.whole`): the training forward splits a sequence's positions or pipelines the stack over microbatches, which one token a step leaves nothing to do, and the cache holds whole sequences. The mesh stays in context, so a mixture still exchanges its experts over the axes its experts split over beside those axes. On a mesh over several processes, each process seats and reads the rows of its own groups, and every process agrees each step's admission, its widest piece, the prompt fields its rows carry and the states it restores and captures before the step runs, so the pool steps one server together through `Server.run`; an `Engine`, which steps the kinds of one process, refuses such a server.

Serving on a mesh takes every decoding option: dense and paged caches, prefix sharing, chunked prefill, speculative decoding, and mixtures with either dispatch (`Mixture(dispatch='exchange')` included). Each step's checks come back with its values, and the host raises the earliest failure. `generate` runs under a mesh the same way (`jax.set_mesh`).

On four RTX 3090s, Qwen3-0.6B in float32 drew the same tokens on every mesh tried (data, tensor and FSDP axes, and their combinations) as `TextGeneration` draws on one device. An int8 or float8 cache rounds its keys and values, so its draws can differ between layouts as they differ between a batch and a single request on one GPU.

Qwen3-1.7B in bf16, with 256-token prompts and 128 greedy draws each, on the same machine. GPUs 0 and 1 share an NVLink bridge; the others talk over PCIe 3.0:

| Mesh | Slots | Output tokens/s |
|---|---:|---:|
| One GPU | 128 | 3,061 |
| tensor 2, on NVLink | 256 | 4,765 |
| tensor 2, on PCIe | 256 | 3,452 |
| data 2, on PCIe | 256 | 5,332 |
| data 4 | 256 | 4,859 |
| tensor 4 | 256 | 2,719 |
| tensor 2 × data 2 | 512 | 6,149 |

`decode_steps=k` runs k decode iterations in one device call, so the host launches the step once per k tokens. Requests are seated, and draws reach the host, only at call boundaries, so a request waits up to k iterations for its slot; the draws are the same for any k. A call that admits prompts runs one iteration, whatever k is, so the slots fill and a first token is read as early as at k=1. A larger k helps where the host's launches limit the step, as on a tensor axis. On the NVLink pair, k=4 cut a decode iteration from 20.9 ms to 13.8 ms at 128 slots. The time to first token grew from 0.17 s to 0.64 s in those runs, whose calls that admitted prompts ran k iterations too. The default is 1.

## Internals: paged pools, Hadamard rotation, 3-tier prefix sharing, and early-exit looped decode

### Physical paged KV pool and `SlotLeaf` co-migration

A dense KV cache allocates `[rows, capacity, kv_heads, head_dim]` up front, reserving memory for maximum length even when active requests are short. `PagedKV` (`dew.nn.kv_cache`) replaces per-row blocks with one shared physical pool shaped `[kv_heads, pages, page_size, head_dim]` indexed by a per-row table `page_table` of shape `[rows, capacity // page_size]`. Logical slot $s \in [0, \text{capacity})$ of row $r$ resolves to:

$$\text{physical page} = \text{page\_table}\bigl[r,\, \lfloor s / P \rfloor\bigr], \qquad \text{offset} = s \bmod P$$

where $P = \text{page\_size}$. When a server runs across a row-sharded mesh (`data`, `fsdp`, or `expert` axes), `KVCache.groups` partitions the physical pool into equal disjoint sub-pools indexed from each group's base, so every device shard reads and writes only its own local pages with zero cross-device pool gathers.

Hybrid and quantized models carry per-token metadata alongside keys and values: quantization scales (`key_scale`, `value_scale`), rotary positions (`cached_places`), document IDs (`cached_documents`), multimodal group IDs (`cached_image_groups`, `cached_block_groups`), and QSA sparse indexer state (`qsa_index_keys`, `qsa_index_places`, `qsa_index_starts`, `qsa_windows`, `qsa_window_firsts`). Every leaf in `POOLED` lives in the exact same page-indexed pool layout as `cached_key` and `cached_value`, so admitting pages, sharing prefix pages, beam regrouping, and evicting to host RAM move all per-slot state atomically together.

### Why Hadamard-rotated `int8` beats `float8` for KV quantization

Raw `int8` per-token-head absmax quantization (`scale = max_j |k_j| / 127`) fails on modern transformers (such as Qwen3) because a handful of key channels carry extreme outlier magnitudes, stretching the shared linear scale and crushing all remaining channels into coarse bins (+0.66 perplexity degradation on Qwen3-0.6B over WikiText-2).

Following QuaRot, Dew multiplies every `int8` key vector by the orthonormal Walsh-Hadamard matrix $H$ ($H H^\top = I$, requiring power-of-two `head_dim`) before quantization and applies the exact same rotation $H$ to incoming queries (`Append.query`):

$$(q H)(k H)^\top = q (H H^\top) k^\top = q k^\top$$

Because $H$ spreads channel outliers uniformly across all `head_dim` coordinates without changing dot products, rotated `int8` drops Qwen3-0.6B's perplexity shift from +0.66 down to +0.008 (inside the +0.008 kernel noise floor). Values and `float8_e4m3fn` keys are left unrotated: `e4m3` has its own per-element 4-bit exponent (relative precision per coordinate), so rotating `float8` keys actually mixes small and large channels into wider shared ranges and worsens perplexity (+1.03 rotated vs -0.025 unrotated).

### 3-tier prefix sharing and recurrent split-point states

Prefix sharing hashes each full $P$-token page recursively with its entire preceding prefix hash (plus weight digest, precision, kernel route, and device class for disk persistence) across three storage tiers:

1. **Tier 1 (`prefix_cache`, device HBM):** live and cached physical pages inside the shared KV pool; cache hits assign existing page indices directly into `page_table` with zero prefill FLOPs.
2. **Tier 2 (`host_pages`, pinned host RAM):** when device pages are reclaimed (or when `sleep_session` parks an idle conversation), pages copy asynchronously to pinned host memory and stream back into free device pages while a waiting request queues for a slot.
3. **Tier 3 (`prefix_store`, local NVMe/SSD):** content-keyed files written asynchronously on a page's second read or device eviction, persisting across server restarts up to `store_bytes` (or leaving 2 GiB free).

For hybrid decoders with linear recurrences (GDN, KDA, Mamba2), KV pages alone cannot resume a prefix because the recurrent hidden state $h_t$ summarizes all prior tokens. The server therefore saves recurrent snapshots (`prefix_states`) at two locations per prompt: its final full page and the exact split point where it diverges from earlier prompts. When many queries share a system prompt, the first two requests compute and snapshot the split point, and every subsequent query restores that recurrent state plus the shared KV pages directly past the prefix.

<!-- ILLUSTRATION: Paged KV Pool Mapping, Hadamard int8 Rotation, and 3-Tier Prefix Cache Hierarchy - Three-part serving diagram showing (1) per-row page_table[r, floor(s/P)] mapping logical slots of two requests sharing a system-prompt prefix onto physical pages in [kv_heads, pages, page_size, head_dim] alongside co-pooled SlotLeaf tensors, (2) Walsh-Hadamard rotation H spreading key outlier spikes evenly before int8 absmax quantization while preserving (qH)(kH)^T = qk^T, and (3) 3-tier page + recurrent prefix_states promotion/eviction across GPU HBM pool, pinned host_pages RAM, and content-keyed NVMe prefix_store. -->

### Speculative block survival and `RowStop` early-exit looped decode

Two serving mechanisms cut decode latency per generated token without altering the target distribution or wasting compute on finished rows:

- **Speculative block verification (`Speculative`):** each decode step drafts a block of $B$ candidate tokens per row and verifies the entire block in one parallel target forward pass. `server.survival` tracks per-position counters (`offered`, `tested`, `kept`, `rejected`, plus `bonus` full-block acceptances and total `emitted` tokens); the conditional acceptance curve `kept[j] / tested[j]` directly reveals the exact draft depth $j$ where additional speculation stops paying for verification work.
- **Early-exit looped decode (`dew.nn.backbones.loop_stopping.RowStop`):** a looped decoder (`Loop`) does not need to spend the maximum pass count on easy tokens. At each pass $p$, the model evaluates `early_exit_gate` on the active rows and stops any row whose gate clears `early_exit_threshold` (passes ineligible to exit emit `NEVER_EXITS = -1e4`). Instead of masking finished rows and still multiplying full `[slots, D]` matrices across later passes, `RowStop` packs only the still-looping rows into a compacted batch (`compacted`) dispatched through `sown_switch`, saving proportional FLOPs and KV-cache traffic on later passes while scattering finished representations back to their original row indices.

<!-- ILLUSTRATION: Speculative Block Survival and RowStop Early-Exit Looped Decode Compaction - Two-panel decode flow showing (Left) a speculative 4-token draft block verified in parallel with survival funnel (position 0 target token -> tested/kept/rejected per draft slot -> bonus token on full acceptance), and (Right) a 4-row looped decode batch where rows 1 and 3 clear early_exit_threshold at pass 2, leaving RowStop to compact only rows 0 and 2 into a half-width pass-3 batch via sown_switch before scattering outputs back. -->

## Other runtimes

To serve with vLLM or Ollama, export with `Pretrained.save` (for a model you trained, through `PretrainedDecoder.from_model`) and point the runtime at the directory. `OllamaCompletion` and `OpenAICompletion` (`dew.inference`) call those projects' official clients. Their results keep the backend's metadata, and they do not make up the raw-policy or behavior-policy likelihoods that Dew's own tasks compute.

Whether llama.cpp can make a GGUF file from an export depends on the tokenizer. llama.cpp's `convert_hf_to_gguf.py` (checked at v0.5.0) converts a decoder export whose tokenizer it recognizes. It reads a Llama-style byte-fallback BPE (byte pieces `<0x00>` to `<0xFF>` in the vocabulary, with `▁` marking word starts) directly. It recognizes a byte-level BPE only by its pre-tokenizer's hash, and it lists only published models' hashes, so any byte-level BPE trained from scratch, such as a custom tokenizer for a Dew run, stops the converter with `NotImplementedError: BPE pre-tokenizer was not recognized`. The converter's own pinned environment (transformers 4.57.6) also cannot read a `tokenizer_config.json` saved by transformers 5, which names its class `TokenizersBackend`, so run the converter with transformers 5 and `sentencepiece` installed.

For a byte-level tokenizer trained from scratch, use Ollama. `ollama create` with `FROM <export directory>` in the Modelfile runs Ollama's own converter, which accepts the tokenizer, and the result serves Dew's greedy continuation token for token. Ollama records the pre-tokenizer as `default`, which splits a run of digits into groups of three where a byte-level tokenizer keeps the run whole, so a prompt with long numbers can tokenize differently there.
