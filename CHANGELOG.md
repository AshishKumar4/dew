# Changelog

Dew's releases, newest first. The version is `dew.__version__`, and a
release's tag is that version with a `v` in front (`v0.1.0`). A release's
notes are frozen once it is cut: its section's sha256 is recorded in
tools/changelog_releases.json, and a new entry goes under `## Unreleased`.
- A decision request longer than any pass its server declares is refused as it is submitted
  (`dew.data.pipeline.Refused`). It failed its pass, and the requests beside it. A server's passes reach the
  layout's `max_len` whatever `Budget.tokens` is above it.
- A decision task whose head no release format holds, a loaded GLiDE among them, saves with `save_pretrained`
  as Dew's own release, which `dew.pipeline` reads back whole. It was refused.
- A request whose image is a `data:` URL with no payload is refused alone. It raised `IndexError`, and the
  batch's other requests went unanswered.
- A server an `Engine` steps compiles the programs its budget declares behind its first pass, and the engine's
  close waits for them. It compiled them only under `run()`.
- An image server refuses a request of more prompts than a pass holds (`TextToImage.scoring(images=...)`) as it
  is submitted, and serves a request whose key is an RBG's in a pass of its own, since its draws mapped over
  several keys are the first's alone.
- A Philox or threefry4x32 key draws wherever a typed key does. With the compilation cache on, the program it
  was handed to raised `KeyError`.
- `Autoguidance` and `prepare(conditions={})` need no unconditional branch. The latter prepares as many samples
  as its arrays hold, one for one sample's shape.
- `NativeRolloutServer` refuses a task of `n` above 1, whose other continuations a rollout's one draw lost.
- `EpisodeCollector` takes a sampling that names no EOS over a task that does, as it always drew. It was
  refused.
- `PromptSource.close` cancels the rollouts whose reward has not started and withdraws their draws. A draw that
  landed later raised, and a waiter on its rollout never returned. A rollout its holder cancels is done at
  once, whatever its draw does.
- `FlowRollout` marks the samples of filler rows, as `NFTRollout` does, so the reward a step logs leaves them
  out. Only process 0 copies every sample of a pool home, each process its own rows of the walks.
- A PPO run's fit plan prices its actor's vocabulary head tiled, as a GRPO run's does. It priced none.
- Raw likelihoods a server or an episode reports keep the width they were computed at, fp64 for an fp64 model.
- Requests that name their own `loop_passes` keep a paged server's steps as narrow as its busy rows.
- verl rows keep which of a session's calls recorded their expert routing. A call that recorded none read back
  another's, or lost the others'.
- A run validates on its own simulator where that rewinds (`dew.rl.simulator.Rewindable`), its rollout's
  environments left where they stood. It was refused.
- A `DreamerRollout(checkpointed_replay=True)` run in x64 resumes its running returns at fp64.
- A generation run holds the files of its source's media processor, so it reloads once the source is moved or
  gone. One saved with a user's subclass of `RunProcessor` reloads with that class, as `trust=` admits it, and
  one saved with a subclass of a source's processor says, as it loads, that it reads the base in its place.
- A masked-diffusion run over a model that names no mask token reloads, under its process's.
- A Qwen2, Qwen3, Qwen3-MoE, Ouro or Dream config that sets `use_sliding_window` and states no window loads with
  its class's, 4096. It was refused, or read with no window. A Qwen3-VL-MoE decoder slides no layer and a
  Qwen3-MoE one all or none, as their models do, whatever `layer_types` states.
- `Pretrained.load` reads a Gemma 4 config's `per_layer_config` by layer. An override of the sliding layers'
  heads was read as the full layers'. Layers of one kind that differ are refused, as transformers refuses them.
- A MiMo-V2.6 bundle's audio tokenizer loads without the key bias its release stores none of. A load drew a
  trainable zero there that no export could write. A run saved with one keeps it. A release that lacks a bias
  its audio encoder does store is refused.
- `Pretrained.load(..., fallback="torchax", trust_remote_code=True)` runs the source's own modeling code, and
  refuses a config that names a class in another repository before it runs any.
- `PretrainedAutoencoder` reads an AutoencoderKL stored in shards, at the one commit its revision names.
- A FLUX.2 pipeline bound to saved variables reads its latent statistics alone of its autoencoder's weights.
- A pipeline refuses a height or width that is no whole number of its latent tokens. FLUX.2 at 520 by 520
  decoded 512 by 512.

## Unreleased

- `mix(..., by="tokens", field=...)` weighs each member by the valid targets of the field it names. A row or a
  store that counted its targets from another field (its `text`) was weighed by that count.
- `compile(train, validation=...)` reads, loads and batches the validation chain as it states, a streamed
  validation beside a memory read included. It was read and loaded as the training chain.
- A step on `pool="processes"` runs where it is defined in a notebook or `python -c`, handed over as a loading
  worker's is. It was refused. A `images.fetch(threads=...)` asked to run on processes too is refused.
- A data step that raises `StopIteration` fails the read naming the step; the read ended there as if its data
  had. A `map_with_index` after a batched step that makes rows of its own is refused as the chain compiles.
- Phases that share a corpus continue it through a host step after the batch, such as a projection.
- `dew data export ./rows.json` reads a local JSON file of rows as the store it is; a chain's record still
  reads as the chain.
- A lone shard of `Files(url, format=...)` records in a store their reader cannot open (`s3://`, `https://`)
  is read by index off its mirrored copy, and only a directory of shards is offered provisioning. A mirror with no room for a new shard
  takes it back from any source's idle reader.
- A local cache on a small disk keeps an eighth of it free, at most 2 GiB. It kept 2 GiB of every disk.
- `dew.io.publish` carries the scores an evaluation published for the step late, so a downloaded run resumes
  with them; a run config's `Wandb(publish=True)` publishes the save the run ended on where `restore_best`
  returns an earlier model.
- A `TokenScores` artifact keeps its correctness mask beside its losses and weights, and an MLflow run keeps
  every preview reported at one step.
- A batch's document table and row counts stay whole over a sequence axis, and a preference pair's tokens
  split past its halves.
- `dew tpu` looks a TPU up in the configured zones and project alone; its cached zone only orders them.
- A flow RL reward of a metric where lower is better (`lpips`, `clip`) is maximized as its negative.

- `Trainer.fit` takes `eval_every="epoch"` and `checkpoint_every="epoch"` (and `"passes"`), as a recipe's
  `TrainerConfig` does, a suite's `every` too. It refused them. Both fall where each pass ends, a recipe's
  too, which counted its first pass's steps over and over: a batch ramp makes the first passes longer, and a
  pass of 80 rows in batches of 32 reads its last rows with the next pass's first.
- A run that checkpoints on no cadence keeps the best model its evaluations scored, beside its final state, so
  `restore_best=True` returns it. It kept the final model alone, and returned that.
- `RunConfig.load` of a run's directory that was moved or copied whole resumes and writes there, as
  `dew train run.json` does. It resumed where the record named, or started afresh where that was gone. A run
  renamed or given another `checkpoint_dir` still writes where it names. `RunConfig.found` is gone.
- `RunConfig.profile` and `dew profile` profile a run bounded in epochs, tokens or examples, or capped by
  `max_tokens`.
- A resumed sweep goes on by the search and the order of fields it started with: a grid asked for again with
  its fields in another order trained one point twice and missed another. A ledger names its search, a
  caller's by its code and what it was given, and another search is refused, as is a value of another type
  (`1` for `1.0`). A search nothing can state, such as one of a class a function made, runs and is refused
  on resume. An earlier ledger still resumes.
- A world-model dynamics run resumed by the same command reads the tokenizer step it started over, whatever
  the tokenizer's run has trained since. It was refused once that run saved a newer step.
- An LM run's `tokenizer` is its data's unless it states one, so a run over ids an HF tokenizer wrote need not
  repeat its name. The run's record names it.
- `dew.pipeline(source, options=SourceOptions(param_dtype=...))` stores the source in that dtype. It was
  ignored.
- `Pretrained.load` reads a run's native release by its Hub ID, as `dew.pipeline` does, its shapes from the
  weights' headers alone with `weights=False`.
- A source loads with a lookup table in host memory (`Layout(host_parameters=...)`), which every such load
  refused.
- `NativeRolloutServer.submit` and `VLLMGenerateServer.submit` take the `session_id` a draw goes on, and
  `close_session` ends it (`dew.inference.SessionServer`). `EnvironmentSource` draws each episode's turns on
  one session, so a vLLM fleet serves them from one replica and Dew's server keeps their pages until the
  episode ends. `VLLMGenerateServer.close_session` returns at once, and `drain`, a cohort's switch and the
  engines' sleep wait for every session ended before them. They replace `session_scope`, which is gone: no
  environment opened one, and `OpenAIRolloutServer` accepted it and sent nothing.
- `dew launch --processes-per-host N` refuses GPUs it cannot count unless `--devices-per-process` states the
  split. Every process opened every GPU.
- `resume="require"` with no `Checkpoints` is refused where a step is compiled ahead too, and where a fit
  starts.
- An ahead compile of a world-model dynamics run, or of a distillation from a saved run, reads the saved run's
  shapes and none of its weights.
- A run choosing between its layout and the streamed one prices an accumulated update's commit once an update.
  It was priced once a batch, which overpriced the devices' plan.
- A MiMo-V2-Flash decoder whose full or sliding layers turn under a YaRN ramp exports it from the model alone.
  The export was refused.
- An export in a record codec this Dew has no reader for is refused. Its records were read as raw bytes.
- The index of a published data generation is as long as its rows. An input that made k rows stored its whole
  completion k times. Generations already published read as they did.
- `dew.data.compile.compile` no longer takes `rejections`, which refused every value but its default.
- `RunConfig.profile` and `dew profile` report what each of the step's programs exchanges between its devices:
  each kind of collective, how often a call runs it, its bytes, and those the compile schedules compute beside.
  The report's exposed communication is measured; these are what the schedule leaves to hide.
  `dew.telemetry.instrumentation.exchanged` reads the same of any compiled step, and `collective_overlap`,
  which read less of it, is gone.
- An export through a writer of its own that writes record shards reads back. Its files have no row counts in
  the manifest, which every indexed read refused. A token export in a record codec this Dew has no reader for
  is refused, as any export's is.
- A source config that leaves out a field reads at its config class's default. Nineteen decoder families
  read some such field as another value: Gemma's heads at their share of the width, not 256, GPT-J at GPT-2's
  depth and context, Qwen3-MoE and Gemma 2 and 3 with a key head for every query head, and DeepSeek-V3.2
  without its router's groups and scale. A field stated under another name of its class's alone
  (`num_hidden_layers` in a GPT-2 or GPT-J config) reads as that field, where ten families read its default.
- A multimodal config whose text, vision or audio section names no `model_type` reads as the type its config
  class gives that section, as transformers reads it.

- Automatic loading starts a loading worker only where the host's memory holds the corpus it would be sent, as
  the worker unpickles it, for a run's validation as for its training. A read held in memory
  (`read="memory"`, `Memory`) is copied to each worker, and its first was started by what a worker's imports
  take: a large corpus could take the host out of memory before the first step or at the first evaluation.
  Such a read now runs in the training process.
- The kernel tuner is gone: `--diagnostics.tune-kernels`, `tools/kernel_picks.py` and the picks they stored.
  Every kernel it timed states one configuration, the one it derives, so a tuned run chose what an untuned run
  did. A run saved with `tune_kernels` still loads, resumes and exports.
- `dew.training.ahead.AheadOfTime` requires `target`, `built` and `plan`, which every step compiled ahead
  states. A step or program file saved by an earlier Dew with other fields is refused as it is read, naming
  them. It loaded before, then was refused for the jaxlib it was built with.
- `dew.GpuFacts` no longer states `bundles`, the thread counts of Pallas Mosaic GPU launches, which no kernel
  of Dew's makes, and `dew.nn.kernels.targets` no longer names them (`register_bundles`, `MMA`, `WGMMA` and
  their variants). A GPU's clocks, memories and instruction facts are as they were.
- `dew.nn.moe.paired_projections` is gone. `gated_experts` runs the gate and up products as one pair.
  `dew.nn.router_losses.sequence_router_losses` is gone too: `ExpertBalance(seq_aux=True)` takes the same
  loss, and `sequence_router_moments` with `global_router_loss` computes it.
- A mixture quantized for serving decodes reading its experts where their stack holds them: a scanned decode
  hands each layer the stacked banks whole, FP8 weights alone read in place by Rime's GEMM on Hopper and
  Blackwell (each code times its column's scale, as Qwix dequantizes it), where every step cut each layer's
  codes out of the stack and widened them into a bfloat16 bank. A stack's rules are read at the layers its
  scanned runs and pipeline stages stand for, a periodic run's positions and every stage's layer among them
  (they matched no rule); layers a pattern each quantize alike share a run, layers a policy selects otherwise
  run apart (a pipeline's stages repeating only layers it selects alike) and draw alike; a run serving its
  attention from the host reads its experts as stored; and an
  adapter's experts set into a served bank read through an expert exchange or from host arrays quantize by
  the bank's recipe.
- A mixture quantized for serving serves: its router's logits stay in float (a product no layer projects,
  whose top-k a rounded product reorders), where its kernel was stored quantized and no server of the model
  started; a scanned run of like layers reads the rule that names each of its layers (`layers_[0-9]+/...`),
  activations' rounding too, where the run's own name matched none and a float product read the banks stored
  quantized (a run whose layers read different rules is refused); an expert bank stored quantized keeps its
  rule's product wherever it is read; a layer the model calls twice reads the banks its first call stored; and
  an adapter training experts whole serves them quantized by their bank's recipe, as its merge would be.
- An FP8 release's matrix laid for its devices keeps one layout at its edges: a reload's laid planes are
  checked by the shapes they hold (one short of a share's scales was padded with zeros as a host table), a
  scanned server's whole banks reload from a run's laid rows a row at a time, a snapshot's planes come to the
  reload's own devices before they are read whole, a prefill mesh splitting a matrix otherwise takes it whole
  and lays it for itself, rows split over an Explicit axis are laid by each device within its product (a
  matrix laid on the host entering the product's map placed as its share), and a checkpoint records a laid
  matrix where its restore asks for it.
- An FP8 release's matrix laid for another count of devices than the step splitting it (a snapshot of
  another mesh) is laid for the step's devices before unrounded rows meet it, where its planes met rows laid
  otherwise; and a reload cuts each run's laid row where its participants read it before unlaying it, where
  it read the row off the run's whole bank.
- `quantize_for_serving` stores a mixture's experts quantized where its patterns name them, as it stores a
  Linear's kernel: each expert's matrix by its own columns (tiled along its depth where the spec tiles), each
  expert's rows multiplying it as a Linear's would, `ExpertMLP`'s banks, routed values' and GPT-OSS's alike.
  They stayed in float, Qwix's serving provider forming no grouped product; Qwix is pinned to 0.1.8.post13,
  whose serving provider forms one.
- A served FP8 release whose devices split a matrix's inputs inside its 128-deep blocks (Qwen3-30B-A3B's
  experts' 768 over four) lies laid for them once as it is placed (`Fp8Bank.laid`), each device's share of
  the codes and its blocks' scales as its launch reads them: every product laid them anew, its whole share of
  the codes copied into zeros a decode step, and a scanned stack's layer copied out first. A checkpoint, a
  decode of the matrix whole and a reload read it as it lies whole. It is laid for the devices a server's run
  splits it over, never over a sequence axis it reads whole, and every device copy a task holds lies laid:
  a run's load and a source's hold that one copy, a reload lays it as the weights it replaces lie and places
  one laid alike as it lies, a prefill mesh's copy lies laid for its own devices, and a checkpoint asked for
  it laid restores it so. A reload checks it by its shapes before any process moves a byte; rows no FP8 rounds
  read its planes as they lie, their rows laid alike; and a matrix short of a block's scale is refused as it
  is laid or read whole, never padded with a zero scale.
- A run's numerics are its one statement of its loss scaling and its parameters' storage:
  `Trainer(dynamic_scale=)` and `Trainer(param_dtype=)` are removed. `Trainer(numerics=Numerics(...))` scales
  the loss where its `loss_scaling` says so (`"dynamic"`, or `"auto"` at a float16 compute), at Flax's
  `DynamicScale` defaults, and stores the parameters it draws fresh in its `dtypes.params`. A trainer reads
  them at the compute dtype its model states as its own, saying so where the numerics state another, and at
  the numerics' own where the model states none or several; it refused both before. A run's kernel tuning
  and its lowering for another GPU are its launcher's (`--diagnostics.tune-kernels`, `dew lower`), no longer
  `Trainer` arguments.
- `gemm` of a stack of bf16 windows at a layer, which its window product does not take, decodes that layer's
  matrices alone, as a stack of FP8 or MXFP8 banks does, and takes its paired stack's at that layer alike: it
  decoded the whole stack, forward and again in its derivative. A call of an FP8 release's matrix beside a
  paired one reads the pair as the call lays it: it read it turned, as the release's values lie.
- A wide bf16 head (`CausalTransformer.wide_logits`) keeps its logits its products' fp32 sums wherever it is
  read: a fused loss that stores its logits in bf16 no longer takes its whole head or a tiled distillation's,
  and a `bf16-true` run's call returns them in fp32. It rounded them where those read them.
- `Server.prepare` tells a prompt prefilled whole by its piece from its first token to its end, its replay's
  too, where it read the widest width a prompt prefilled at as the one it began at.
- An attention layer's own gate, indexer, relative bias states and sinks ride the join of its query, key and
  value: beside a packed layer's one projection, or a query read alone, they join it where a launch or the
  run's recipe takes them, and are each their own call where none does, a run naming its projections joined
  too, which refused a bf16 run on a B300. So do Lightning's and a gated delta net's gates beside their one
  projection of query, key and value. An MLA layer's plain query and its latent keys and values, where they
  agree, are the join a run names, as its low-rank query's are, its gate riding it: a run naming its
  projections joined ran them apart unsaid where no launch took them.
- A trainer stores every parameter it draws fresh as its numerics state (`dtypes.params`) whatever compute
  its modules establish, a backbone stating its own storage beside a head stating none among them, and reads
  numerics naming their compute by an alias (`'f4'`) as the dtype it names, at a resume too. A resume that
  would store a parameter narrower than its checkpoint saved it is refused: it narrowed float32 masters
  unsaid, a decision run's kept under `bf16-true` by its record and resumed by a trainer handed those numerics
  alone.
- `dew.training` no longer exports `UpdateBatch` and `FitPolicy`, which no argument takes since a
  `Trainer` states `accumulation`, `update_tokens`, `split`, `remat` and `microbatches` itself; both stay in
  `dew.training.policy`. A trainer's and a run config's plumbing is private: `Trainer.stated_objective`,
  `state_mesh`, `placed_passes` and `passes_words`, `RunConfig.unrecorded`, `readied`, `check_process` and
  `reads_passes`, and `DecoderRunConfig.handed_passes`. `dew.telemetry.instrumentation.compiled_flops` is
  removed: `step_flops(executable).hardware` counts the same.
- A layer or `gemm` over a packed matrix its own product does not take (an FP8 release, an MXFP8 bank, a
  bf16 window under fp32 rows) decodes it inside the product and again in its derivative, which holds the
  matrix packed: it held the decoded values, every layer's of a scanned run training adapters over a frozen
  release.
- A mixture a Qwix rule trains under a checked `shard_map` of your own that splits its rows learns as on one
  device: each statistic spans an expert's rows on every device. A rule tiling each expert's rows
  (`bwd_weight_grad_tile_size`) under a map that hands a device several runs of the positions (a sequence
  split under a batch of several) reads their order from `dew.nn.moe.rows_placed(P(...))`, the map's
  `in_specs` of them, and is refused without it (`LayoutRefused`).
- A product declaring a dot algorithm over an FP8 release's codes or an MXFP8 bank multiplies their values
  whole, in fp32 unless the call names a `compute`, in every call form, and its derivative holds the codes. A
  run naming Rime's launch over an MXFP8 bank or a bf16 window under such a declaration is refused it. An FP8
  Linear multiplies at the precision its sum policy states, and one of its own sums refuses a rule or recipe
  over it (`RuleRefused`, `RecipeRefused`). A declared half or narrow sum over an FP8 depth a mesh splits is
  one accumulation.
- `Server.prepare` compiles the widths of the prompt lengths it is given. It also compiled every narrower width a
  cached prefix could leave and the widest a preempted row could replay at: 77 programs for one length of 4,096
  tokens, on a server of 64 slots and 64-token pages whose prompts prefill in a forward of their own, where it
  now compiles 7. Those prompts run in the steps it does compile, padded to their width or cut to it, and a width
  none of them takes still compiles. Name the length that follows a shared prefix to have its narrower step ready.
  Where prompts prefill in a forward of their own, the counts between one prompt and a full burst are each a
  quarter of the next. A server that takes the waiting prompts of one width together prepares for as many as come
  at that width.
- A bank's variables keep an empty collection their placement names (`batch_stats`), which a bank's read
  dropped, so the tree and its placement no longer paired.
- A server packs a block drafter's projections with the decoder's: each draft layer's query, key and value,
  its context's keys and values and its MLP's gate and up are one product each. A greedy draft takes each
  place's likeliest token in one walk of its logits, no log-softmax of them.
- A Markov block drafter sums each correction and its bias in fp32 and rounds once, and every rounding of its
  logits and its cell is one the compiler keeps. A server folds its readout into every row the head stores,
  its padding too, so the correction's product stores rows of whole vectors.
- `CausalTransformer.wide_logits` keeps a bf16 head's logits as its products' fp32 sums, through the soft cap,
  the draw and the losses. An Inkling 2 load sets it, as its release's unembedding returns fp32: its logits
  were rounded to bf16, where its likeliest tokens could tie and a greedy draw took the lowest id.
- An attention layer whose queries read a relative bias and sinks of their own (Inkling 2's) projects the
  bias's states and the sinks beside its query, key and value, one product where the run joins its projections:
  each ran as a product of its own. A call's visibility helpers, which `MultiHeadLatentAttention` reads too,
  are `dew.nn.mixers.visible_keys`'.
- A gated MLP or a mixture whose activation is a `Situ` (Kimi K3's, Inkling 2's) runs its gate and up products
  and its activation in one launch wherever the cost model prices that below the three apart, as SwiGLU's and
  GeGLU's do, and in an FP8 recipe's one chain. It ran them apart everywhere.
- On a Blackwell GPU, Inkling 2's NVFP4 and MXFP8 experts loaded with `packed_weights=True` multiply their input
  rows' own codes by their banks': the tokens coded once, the gate and up banks one product, and the hidden rows
  formed and coded in one launch. Their products read the rows' decoded values.
- A release that declares its inputs quantized as the model runs computes so on every device: FP8 with dynamic
  activations (DeepSeek V3's, Qwen3's and MiniMax M2's), compressed-tensors' dynamic FP8 a token, and NVFP4
  and MXFP8 expert banks (Inkling 2's). Each Linear and expert whose weight it stores quantized rounds its
  input rows at their own scales. An FP8 release loaded on its weights alone and said nothing, and
  compressed-tensors' was refused. `unrounded_inputs=True` keeps the weights alone, `Mixture.expert_inputs`
  names the experts' format, and `save` writes the config of what the model computes: an NVFP4 source's
  calibrated input scales stay out of the release of its weights alone. An output head whose inputs are
  rounded keeps fp32 logits. It takes a stated BF16_BF16_F32 precision where its input scales are powers of
  two, and refuses it where they are fp32.
- `Pretrained.load(packed_weights=True)` serves an FP8 release (DeepSeek V3's form, Qwen3's and MiniMax M2's) as
  its own codes: its experts and Linears hold the stored E4M3 blocks and their fp32 scales, and their products
  multiply codes by codes. Decoded, each weight of theirs rounds to bfloat16, and each input row is multiplied
  as two in it. Under a mesh each device multiplies its own share of the codes, wherever the split falls in a
  block. An FP8 release saves every block no edit changed in the codes and scales it was read in. A Linear
  held as packed codes is refused under a low-precision recipe that takes its role.
- A decoder with short convolutions over its keys, values and outputs (Inkling 2's) keeps each site's decode
  history as a ring in the cache. A step writes its own token's entry and convolves in one pass over the ring.
  It copied each history out of the cache, shifted it and wrote it back, four times a layer.
- A router whose kernel and states are both stored in bf16 multiplies them as they lie, in place of widening
  both to fp32 first. Its logits are summed in fp32 as before.
- A server whose prompts prefill in a forward of their own reads them together by width. A step takes the
  waiting prompts padded to the oldest one's width and weighs each forward's seconds once for every row that
  waits it out, where it padded unlike prompts to the widest and judged a step by its prompts' own wait. A
  server given an `admission` still fills each step with the prompts that wait, whatever their widths. With no
  row drawing it runs the prompts' forward alone and draws their first tokens from it: at once where
  `Server.prepare` compiled that step, else once the rows' idle forwards have cost what its compile does.
  `Server.prepare` compiles the counts of prompts between one and a full burst, each a quarter of the next.
- A server makes no call after the one that spends its rows' budgets. It launched one more, which drew
  nothing, before it read that call.
- `Server.survival` counts what became of a server's speculative blocks at each place: the candidates offered,
  tested, kept and rejected, the bonus tokens and the tokens emitted.
- Prediction depths of a server that lays prompts in lanes draft from their row's own places where its prompt
  shares a prefix's pages. Under a policy that reads no row's tokens, greedy decoding among them, the shared
  tokens were left out of the row's count and its drafts were placed that far before its keys: the same
  tokens, fewer of the drafts kept.
- A server sends its rows' prompts to their histories only where the policy reads a row's tokens, and one
  key for all the requests that name an integer seed. Each admission carried its rows' whole capacity and a
  transfer a row.
- A greedy speculative block is verified by the target's likeliest tokens alone, in two walks of the verified
  logits. Each of its slots built a point mass over the vocabulary and scored two distributions.
- A speculative block keeps no candidate the target gives no chance. One was kept where the row's uniform
  draw was exactly zero.
- A server folds a Markov block drafter's readout into the head in float64 and rounds the result to the
  states' dtype, its bias included, as vLLM does. The fold ran through the head's own product in fp32, as a
  TPU's, which has no float64, still does.
- A Markov block drafter reads its cached context where the store holds it on GPUs whose Rime decode takes the
  block. Each layer's launch walks the rows' own pages and goes on from the block's softmax. It copied every
  page of a layer's keys and values out of the pool once a block.
- A server packs a looped decoder's cross-pass merges once for the weights it serves. Each layer reads its
  bank once for all of its merges and runs its mixer's controllers as one batched product.
- A windowed layer's decode step splits its walk by the keys its window holds. The split was planned over
  every slot of the cache.
- `dew.nn.derived` holds the derived tangents alone. Its generated copies of the FP4, FP8 and MX codecs, the
  GEMM's quantizing epilogues, the rounding surrogates and classifier-free guidance
  (`format_cases`, `guidance_cases`, `acceptance` and their `shared` helpers) are gone with the generator's
  `StableForm`, `ComponentForm` and `SurrogateBodies`: no program ran them, and each copied a body that has a
  check of its own.
- `dew.nn.kernels.bits` states each low-precision encode and decode once, as arithmetic. Its instruction-form
  interpreter (`BitForm`, `BitStep`, `BitOp`, `encode_form` and the forms' PTX) is gone, with the scrambled
  NVFP4 word (`nvfp4_decoded`, `nvfp4_codes`) that `formats.NvFp4` stopped storing. A checkpoint an earlier
  Dew saved in that word still restores.
- Two functions and a record lose an input nothing read: `dew.objectives.rl.dreamer.lambda_return` its `value`,
  `dew.rl.quadrotor.hovering` its `quadrotor`, and `dew.interop.wrappers.WrapperLayout` its `tied_default`. A
  call that passes one is refused. Drop it, and the result is the same.

- `dew.nn.kernels.wkv4` (RWKV4's WKV) returns a carry of four parts, `[B, 4, C]`: fla's alpha and beta,
  then its eps as the key it came from and the tokens since, so a sequence split over calls gives the
  outputs and gradients of one call. Held as one sum, eps was rounded again in the next call and could tie
  a key the whole walk weighed below it, handing that key the frame and its gradient. The count is held as
  an integer's bits in the carry's dtype: pass the carry on as it is. fla's `[B, 3, C]` is still read, as a
  key of no age.

- `dew.algebra` is gone, with the e-graph derivation of a recurrence's chunk forms it ran. The portable
  route builds a chunk's forms directly from its token's affine update, the compact WY form fla's kernels
  compute (`dew.nn.kernels.recurrence_forms`, a coupled momentum's `recurrence_coupled.forms`), at the same
  cost; a chunk's decays and decayed pairs are `dew.nn.kernels.decays` and the scaled values `dew.nn.scaled`.
  Its `rules`, `carry` (`CARRIED`, `left_out`), `engine`, `extract`, `linear_scan`, `scan` and
  `coupled_scan` went with it, as did the `_cache.ALGEBRA` and `_cache.INLINE_DEFAULT` settings, the
  derivation records' rewrites and verdicts (`dew.telemetry.derivations` keeps its spans), the timing cases'
  algebra arms, and `recurrence.Hooks.inverse_bound` with the write gate's bound it read: `Hooks.write_bound`
  and `chunk_gated_delta_rule`'s `write_bound` are gone, a call passing one refused. Drop it; a coupled
  momentum no longer needs one.

- A relative-position bias (`RelativeBias`) that Rime's attention reads as a band holds `extent` columns a
  query, in training, prefill and decode. It held 1,280 at an extent of 256, because every 768 queries shared
  one start aligned to 256 keys. That was five times the memory for the band and its gradient, gathered from
  the products the band now is. `BandBias` is its values and origins alone, of any width, and takes no
  `extent`.
- A server whose `PagedKV` names no `pages` opens its pool once, at every page its rows could come to or two
  thirds of the room its devices have beside the weights and the states a hybrid decoder's prefixes keep, and
  keeps that size. It opened at 2,048 slots a row whatever its devices held (77 GB at 256 rows of an 8B
  decoder, which an 80 GB GPU refused), and compiled its steps again for each larger pool as its rows drew.
  Name `pages` where something else is to use the devices beside it; a served rollout takes them as
  `ServedRollout(pages=...)`.
- Hybrid servers can lay prompts of different lengths end to end when that saves time. Gated delta net
  and Kimi delta attention layers pass state between each prompt's 64-token pieces. Equal-length prompts
  still run one per row.
- A server's step that admits a prompt reads its drawing rows as a step that only draws does, by a launch
  of their own. They shared one with the prompts' tokens, each row's one query padded to a prompt tile's,
  so a few tokens admitted beside many drawing rows cost a step far more than the tokens did.
- A decision task saved from a live state (`objective.pipeline(state).save_pretrained`) loads again where the
  run's devices do not divide its vocabulary and hold its token table in host memory: the release holds the
  table's own rows. It held the padding too, in a release no model could read. An adapter that trains such a
  table whole (`LoRA.trained`) saves it alike, where the save raised.
- A server weighs every number of waiting prompts a step could read, at every width, before it takes one. It
  stopped at the first number that lost more than the one before it and missed a better one past that.
- A weight push (`NCCLPush`, `SafetensorsReload`) casts each tensor as it sends it, once an adapter is merged.
  It cast the whole model first, a second copy of it on the trainer's devices for the length of the push, and
  rounded an adapted model's base and factors before merging them. A weight its source stores quantized (FP8) is
  encoded from the values trained, not from their cast.
- A profile captured under Rime's PJRT plugin says where it lacks its GPUs' kernels, and keeps as many of them
  as one under XLA's client. It was reported whole with none at all, which reads as an idle GPU.
- A run whose layers trained in part loads again under a layout that keeps what is frozen whole
  (`Layout.frozen_whole`): a decode stacks like layers only where they lie alike, and runs the others one by
  one. The load was refused.
- A scan holds no more layers than `CausalTransformer.bank_layers` says, a decode's, a trainer's and a looped
  pass's reads' alike. The bound was dropped wherever a decoder's layers lay on its devices.
- `dew.jit` compiles a plain JAX or Flax program as written, through Dew's compile point. It no longer rewrites
  the program's matrix products and attention onto Dew's kernel templates, which are retired, and the algebra's
  compile-time passes (fusion, recognition and their hooks) are deleted. The Dew layers a program calls take
  the kernels their selectors give them, as before.
- A hyper-connection's written streams and the reverse of its streams' mix run as XLA's program; their
  Mosaic launches, which only those passes called, are deleted. Rime's fusion pass does not take them yet
  (row 20026).

- A run or release saved pinning the grouped matmul's `cutlass` kernel, or the retired `syrk` choice, loads
  as unpinned, its products taking Rime's GEMMs. Such records failed to load.
- Dew's grouped and dense products run on Rime's GEMMs; the Mosaic GPU and routed-vector launches are gone. A
  saved run or release pinning `Kernels(grouped_matmul="mosaic")` or `"vector"`, or `"mosaic"` for
  `blockwise_fp8`, `mxfp8` or `nvfp4_block`, loads as no pin, and its calls select as an unpinned run's; a
  live `Kernels` naming one is refused. The blockwise FP8, MXFP8 and NVFP4 recipes' products run Rime's
  step-scaled and block-scaled launches (`"rime"`).
- NVFP4 weights are stored with each word's eight codes in OCP's natural order, as Rime reads them in place.
  An `NvFp4` bank saved by an earlier Dew holds them in the staged order it decoded and must be packed again
  from its source weights (`dew.quantization`).
- An NVFP4 or ternary bank decodes in one pass, its codes made where the depths' order lays them; a ternary
  bank's codes were turned twice and an E2M1 code's value read from a table, each written whole between
  launches.
- Routed experts split over a tensor axis run the grouped matmul kernels on every device, each over its share
  of the hidden features. They fell to XLA's ragged product, which multiplies a layer's experts one at a time.
- NVFP4 expert banks serve packed at a decode's rows a matrix (32 a matrix in a 4096-row block over 128
  experts), and a matrix decoded whole lives for its one product: served steps held every layer's decoded
  bank at once and ran out of memory.
- A prompt's rows over NVFP4 experts read each layer's bank in the order it is decoded in. Every call past a
  decode's rows an expert also transposed the whole bank, the largest single cost of admitting prompts.
- A served or generating model whose steps loop over its layers, or bring them from host memory or disk one at a
  time, works out what the layers share once a step: its tokens' positions, their rotary angles and its cache's
  cursor and page table. Each layer did, a launch or more apiece.
- A multimodal model or DiffusionGemma under LoRA adapters that differ from layer to layer generates and serves
  over stacked layers. Its layers were stacked as if one adapter covered them all.
- A server opened under `dew.kernels.use(layer_scan="scanned")` over a task that loaded or drew without it reads
  a stacked copy of its weights. Each of its steps stacked them again. A run whose record pins the scan loads
  stacked, in one copy.
- A server that drafts through several prediction depths compiles one copy of a depth's block for each loop over
  them. With four depths and blocks of eight, a step held eleven copies.
- Models whose attention adds a relative position bias (Inkling 2) read each row's cached keys and values in
  place on a GPU. Every decoded token copied every layer's whole cache, and admitting 64 prompts of 512 tokens
  into a cache of 4096 asked for 48 GiB to index the bias.
- A GPU server whose heads split over devices runs its mixed and speculative steps a device at a time. Models of
  plain attention took a launch there that raises on a split mesh.
- A program that ends while a server still compiles a step behind the ones it runs waits for that compile to
  finish. The compile failed with `cannot schedule new futures`, which the exit logged.
- A load whose weights fill most of a GPU no longer runs out of memory as it stacks its layers, where each
  run's left gaps no stack fitted: a stack goes back to the device once its allocator has a block for it. The
  host holds one stack at a time where the device has room, and otherwise those that wait for a block, with as
  many of the ones already placed as it takes to free one.
- A server whose step moves a weight before its kernels read it compiles its later steps of that kind once.
  It compiled each of them twice and threw the first away. Its warning names the instruction that moves the
  weight.
- Generation and serving hold each run of like layers in a step's program once, stacked as the weights load,
  so the program a server compiles grows with the pattern that repeats and not with the depth. Each kernel
  reads its layer's weights where the stack holds them. This covers weights `dew.pipeline` or `from_run`
  loads, and host arrays; `dew.kernels.use(layer_scan="plain")` runs a decoder's layers one by one, and
  training is unchanged.
- A pool whose processes load a remote rollout engine at two versions at once, as threads of each may, is told
  so on every process (`PoolDiffers`) and pushes neither. Process 0 pushed its own, and the others' draws were
  stamped with the version they had asked for.
- The `cuda12` and `cuda13` extras no longer install `dew-cutlass`: no kernel of Dew's runs from it.
- What a server or a training run keeps for its next start is replaced in place, so a full compilation cache or a failed write no
  longer loses both the old program and the new one. This needs the `replace` of Dew's jax 0.12.2.post41.
  Machines pinned to an older one (Linux on Arm, a GH200 among them; macOS and Windows) keep nothing for a
  restart, say so once, and trace a restarted process's programs again.
- Cancelling a draw that runs on `VLLMGenerateServer` disconnects its request, so vLLM stops drawing it and no
  weight push waits for it; `OpenAIRolloutServer` ends a cancelled SGLang draw at its next chunk. Either ran to
  its budget's end.
- A rollout draw that has not begun when new weights load, behind other requests or in Dew's own server,
  reports the version that drew it. It reported the one it was submitted under, so an asynchronous scheduler
  could replace a fresh rollout as stale. A load waits until its engine has every draw sent before it, and for
  a load another thread began. Once a push of weights has failed, no draw is sent until one succeeds. A rollout
  still running is stale by the weights that drew its first call too. A session source of your own may state
  their version (`oldest_version`), and a rollout server of your own a pending draw's (`drawing_version`);
  without them a rollout counts from the version it was submitted under.
- A served request names the conversation or agent it goes on (`Server.submit(session_id=...)`): the prefix
  pages its requests read and wrote stay, on the device and in the host tier, after every other's, until
  `Server.close_session`, or `PagedKV(session_ttl=...)` seconds with no request. `Server.sleep_session` moves
  them to the host tier meanwhile.
- `PagedKV(host_pages=...)` keeps the copy of a page it reads back, so the page leaves the device again
  without another, copies the pages next to be reclaimed along with one that is, and reads a waiting
  request's pages back before its seat.
- A server's call that admits prompts runs one decode iteration at any `decode_steps`, so slots fill and first
  tokens come as early as at one, and a decoding call's iterations are one loop, the model compiled once a
  step where it was compiled twice.
- `Speculative(schedule=((rows, block), ...))` shortens a server's speculative blocks as more rows draw, and
  `Speculative(share_selection=True)` has a sparse-attention prediction depth choose its keys once a block.
- A server draws on while it compiles behind its steps: the thread that serves is given Python's lock within a
  hundredth of a millisecond, where each of a step's reads of the device could wait the interpreter's 5 ms for it.
  A step's draws come home in one copy, where they took eight.
- `PagedKV(host_pages=...)` copies a spilled page, or a recurrent row's state, by itself or with as many more
  as cost no more than the call that copies them, and no step waits for it. Each copy moved as many places as
  the server's whole capacity has pages.
- A paged server serves a block drafter some of whose layers read a window of their own (Inkling 2's), several
  requests at a time and with a prefix cache: each row's window is kept as its state is.
- A cold server on a device that states its memory compiles the one step that takes its first prompts, where it
  compiled two smaller ones first to judge its room by. Later, a prompt whose own step is not compiled yet runs
  at once in a compiled one, padded to its width or in pieces of it.
- A server that prefills on a mesh of its own compiles its prefills beside its steps, and traces its model once
  for each. It compiled them one after another, and traced the model again at each size of an admission for the
  shapes of the rows it leaves.
- A server compiles a step for fewer rows, shorter rows, or another number or width of prompts only once
  running a larger one in its place has cost as long as the compile takes. It compiled each size as its traffic
  first came to it, every product of the three. `Server.prepare` compiles the steps your prompts would
  otherwise wait for, not every size they could run in.
- A speculative server's step wider than `Speculative.schedule` gives its rows, run while the narrower one
  compiles, feeds each no more than the schedule does. It drafted the plan's whole block.
- A session put to sleep (`Server.sleep_session`) gives its idle pages up at once: a request seated beside it
  took other prefixes' first. Over several processes a server waited for a page's copy to the host it took to
  have landed.
- A speculative block's program holds each prediction depth, or the loop's passes that draft, once, however
  many tokens it drafts. It held one for every token drafted, each traced and compiled apart. A block copies no
  drafted layer's keys and values to keep them as they were before the draft.
- A served speculative block checks its drafts over the cache where it lies. Each layer copied every row's pages
  first, and sorted their slots to find what each draft reads.
- A mixture of experts finds how many tokens each expert takes in the ids it sorted them by, with no gather of
  the ids and no atomic count. On an H100 a speculative server's step over a looped mixture of 128 experts
  compiles to 920 launches a block where it took 962, 28 of them copies where it took 58.
- A Markov block drafter reads its target's head twice a block, for the block's places and for its own head's
  rows, where it read it again for each token drafted.
- A checkpoint lands where an update commits. With `accumulation` above one, or an optimizer that holds updates
  back (`optax.MultiSteps`), a save, an evaluation, a cooldown, a pause or a preemption that falls inside an
  update happens at the step that commits it, and a run with checkpoints whose steps or data end inside an
  update ends at the last step that committed; what an optimizer holds back is its own state's, saved whole. A
  step an earlier version saved inside an update is refused by an exact resume; under `data_resume='relaxed'`
  the update begins again from the saved data position.
- A rejected microbatch (an overflow under a dynamic loss scale) changes what its update trains: the window
  drops what it held, as before, and still closes `accumulation` steps after it opened, with the microbatches
  accepted after the rejection, where it began a full window over from the next microbatch. Every update ends
  at a step's end, and DiLoCo's groups stay on the same windows as each other.
- DiLoCo's groups meet at every `every`th update the run commits, where they met every `every` windows of
  attempts: a run that ends on a shortened update meets where that update is the `every`th, and a resume
  meets where the windows close. An update the first group rejects whole, or an inner optimizer holds back
  (`optax.MultiSteps`), does not count.
- A run handed a state inside an update (`fit(state=...)`) that ends inside that same update ends where it
  began; a rollout that carries state (`ControlRollout`) is saved as it stood where the run's last update
  committed; and `Trainer.place` refuses or warns of a step an earlier version saved inside an update, as a
  resume does.
- `dew.objectives.Summed` is gone: a metric that sums several ratios' means is a `Weighted` of them at
  weight one, which now pools over a step's microbatches as every `Pooled` statistic does.
- A server over several processes that reads a prefix store waits as one where none of them has a row to run:
  the first whose request can be seated has them all step. Each waited for its own store's reads, so a
  request on one waited out another's.
- Over a paged cache a server's steps run as many rows as are busy, the least power of two that holds them,
  where they ran every slot: a new request takes its group's lowest free slot, and once half the rows have
  ended the last ones move down. Each narrower step compiles behind the steps that come to it, as a shorter
  reach does.
- `Server.prepare` compiles the steps of one prompt width at once, as many as the host's cores compile well,
  and one width after another, where it compiled every step in turn, and logs each width as it is done. A
  server that was not prepared, but a repeatable one, compiles together every step its first prompts run
  before their first token. A compile a step waits on, one begun behind the steps with it, waits for no
  other behind them: on a host that compiles one program at a time it queued behind a larger pool's steps.
  Cancelling or preempting a row runs a program compiled with the server, where its first compiled three.
- A training run you resume, or start again in the same checkpoint directory, takes the step its last process
  compiled, and neither traces nor compiles it: the compilation cache keeps that step for the same run, Dew,
  packages, devices and settings. A run without checkpoints, a step whose run states no key, and one that runs
  on the host or under a profile are traced as before.
- A restarted server, scorer or generation task traces and rewrites no program it ran before, nor the draw a
  checkpoint's load is checked against: the compilation cache keeps each as JAX exports it, beside its
  executable, for the same Dew, packages, device and settings. Programs that hold your own code are traced by
  each process, as before. JAX writes an export with `flatbuffers`, which Dew now requires.
- A server whose caller names no `admission` lays the prompts a step takes end to end in pieces of 64
  tokens, on an attention-only model over Rime's kernels, one that drafts with its prediction depths over a
  paged cache among them, so only a prompt's last piece is padded. It padded every prompt of a step to the
  longest one's width. A prompt that does not fit goes on in the next step, and a server reads one a few
  pieces a step beside rows that draw where its steps' own times say those rows lose less. Any other model's
  prompts, padded a row each, are cut to a narrower width where that loses less.
- Prompts that begin with one system prompt start from the state a hybrid model's recurrent layers left
  after it. A state was kept at each prompt's own end alone, so every prompt but a repeated one computed the
  shared part again.
- A paged server that drafts with several prediction depths reads their keys where the pool keeps them.
  Every step copied each row's pages for every depth but the last.
- A prompt whose admitting step is not compiled yet waits in its slot while that step compiles behind, and the
  rows beside it draw on. They waited out the compile.
- `Server.draft_price` times the server's own steps, and asks for an idle server. It read XLA's cost analysis,
  which counts none of the work inside a GPU kernel's call; `telemetry.instrumentation.roofline`, which the
  training planner prices its plans by, now adds what each kernel states of its FLOPs and bytes.
- `Loop.share_selection`, off by default, has a looped block's QSA layers choose the keys their queries read
  on the first pass alone; each later pass reads that choice over keys and values of its own and runs no
  indexer. It approximates the loop that chooses on every pass, and computes the same where no query sees more
  keys than its layer's budget.
- A decision task whose rows lie in blocks (`block_bidirectional` attention) reads a request's state once for
  all its questions, where it read it once a question: the shared part ends where the question's block begins,
  and each question's own part is a block of its own. A run trains such rows a question a row, as it did,
  until it states `--rows.shared-state`. A dense latent attention layer reading blocks reads them whole in
  such a row too.
- A decision server's pass lays rows of different requests over one state together, over one copy of it.
- `Decide.scoring(kept_parts=n)` keeps the decode caches after the last `n` states on the device, a looped
  backbone's of every pass, so the next request over one of them runs its questions alone.
- A looped decision model whose exit gate pools whole rows (`Loop.exit_by='row'`) lays its requests a question
  a row; a request of several questions over one state failed as its pass ran.
- `examples/serve_decisions.py` takes the pass shapes to compile (`--batch-options`, `--batch-lengths`,
  `--batch-counts`), `--ahead` to compile them before it listens, `--passes`, `--confidence-exit` with
  `--exit-after`, `--shared-state`, `--kept-parts` and `--quantization mxfp8`. It pads a run's passes to the
  options the run recorded, which it dropped.
- Speculative decoding under a top-k drafts among exactly its `k` tokens, and holds those tokens' scores for
  each candidate where it held the whole vocabulary's, on a mesh that splits the vocabulary too; a rejected
  candidate is replaced by a draw that changes the target's own scores at those tokens alone. The law of the
  tokens is as it was; a seed's own tokens may differ from an earlier version's.
- MiMo-V2.6's image processor takes an image as a path, a URL, base64 or its encoded bytes, as Inkling 2's
  does, turns a photo upright by its EXIF orientation, and lays a transparent image over white, each as
  vLLM loads one. It took only arrays and PIL images, and read a rotated photo on its side.
- A served row takes its pages as its draws reach them, as vLLM's blocks are taken, so short requests hold
  short rows; a pool whose `PagedKV` names no `pages` starts at every slot's crossover of pages and doubles
  as its rows need, and a pool at its most preempts the row seated last, which prefills its prompt and draws
  again and draws on from them, its key, step, history and grammar as they were. `Server.from_task` with no
  `cache` pages a model's rows itself where they are at least the crossover's (`SHARED_PAGES_FROM`) and the
  model keeps keys to page. A decoding step reads each row to the power of two its slots reach, so a QSA
  layer within its budget decodes as plain paged attention and a longer context scores its own windows, not
  the capacity's. `Server.preempted` counts the rows preempted. Speculative blocks (`Speculative`) serve
  over pages too, a server's own or a named `PagedKV` without a prefix cache: each row takes the pages its
  call's blocks reach, a block's rejected keys left past its cursor in its own pages for its next block to
  write again, and a preempted row seats again holding its last draw unfed, as its next block feeds it. A
  request is admitted, seated and grown by its write footprint, its prompt and every draw but its last, so a
  prompt that fills a pool's pages with a budget of one fits them; each part of a pool lays one null page
  beside the pages `PagedKV` names, which every table entry past a row's pages names.
- A page pool grows without its steps waiting on a compile. `Server.prepare(prompts)` compiles before serving
  what the steps for prompts of those lengths run, at every reach and every size the pool grows to; otherwise
  the next size compiles on a background thread while the server serves, and a row that needs pages sooner
  preempts the one seated last. A QSA layer over a paged cache scores its windows where the pool keeps them,
  through each row's page table and up to its last key, where each decoding step gathered every row's first.
- A server step whose prompt pieces end no prompt, where no row draws, runs those pieces alone: a server drawing
  speculative blocks, or several iterations a call, drafted, verified and drew over rows that keep nothing
  until the first prompt ended. `Server.steps` counts the iterations that ran.
- A decoding QSA layer over a paged cache reads the keys each query keeps where the pool holds them, on a GPU
  through the paged decode kernels, a quantized pool's codes too: a request of few keys reads few, where every
  query's budget of keys and values was copied out of the pool first.
- A server drawing speculative blocks prefills prompts in pieces (`chunk`), reuses their prefixes
  (`PagedKV.prefix_cache`) and prefills on a mesh of their own (`prefill_mesh`), each of which it refused.
  Rows that draft with prediction depths share a page where the few tokens their depths read past it agree.
- `Server.reload` takes effect for the rows running, speculative ones among them: each prefills its prompt and
  its draws again under the new weights and draws on, where a sampled row drew on over the old weights' cache
  and a speculative server refused. A reload costs one prefill a running row.
- `Speculative(price=...)` lets each row draft as deep as its own blocks have paid for, `price` being what one
  more token of a block costs as a share of a block of one (`Server.draft_price()` reads it off a server's
  steps); a server then steps blocks as wide as its deepest row. A row's depth hangs on its own history alone,
  so a request draws the same tokens whatever it is served beside. 0, the default, drafts every block whole.
- A speculative block forms the target's and the draft's distributions again only at the slot a row's block
  ends on, where it held both over the whole vocabulary at every slot; its draws and likelihoods are the same.
- A served row that reaches further than any before it, or drafts deeper, waits on no compile: the decoding step
  for it compiles on a background thread while a step already compiled, which reads and feeds more, serves it.
- `Server.from_task`'s `admission` caps the prompts a step prefills and defaults to every slot: a step takes as
  many as its devices have room for its compiled workspace, and a prompt too long for that alone goes in
  pieces, where up to eight prompts of any length went together and could run out of memory.
- A server that draws speculative blocks prefills an admitted prompt in the forward that verifies its other
  rows' blocks, where it ran each prompt in a forward of its own: the projections read their weights once for
  both, and the prompt's drafting state is seeded from that forward as its own prefill seeds it. The row
  draws its first block an iteration later. A model whose layers take no mixed step keeps the two forwards
  (`Server.mixed_refusal`).
- A server over a mesh whose devices hold several groups of rows prefills its prompts in the forward its rows
  decode in, as one group's server does, and so takes `chunk` over a dense cache there, which it refused.
- An admitting step reads its rows' caches up to the slots they hold, as a decoding step does, where a prompt
  in pieces copied its row's whole capacity of keys and values for each piece.
- `Server.prepare` takes prompts as well as their lengths, compiles what a step admitting prompts of image
  groups, of block groups or of both runs, and compiles a `prefill_mesh`'s prefills without running any. A pool
  that grows behind the steps compiles the steps its waiting prompts need too.
- A server over several processes that prefills on a mesh of its own copies each process's shards of its
  weights and rows between that process's devices, at its start, at each reload and at each admission; and a
  process reads the prefix pages and row states it keeps on its host off its own devices. Each sent every
  array whole to every device and every host. On any mesh, a group's rows take and leave their kept states
  without an exchange between the groups' devices.
- `top_p`, `typical_p` and `top_h` sample over a mesh whose Explicit axes split the rows, and the last two
  over a vocabulary split so, which JAX refused.
- `Server.reload` and `ScoringServer.reload` write a stacked run's bank from its rows, cast as they are
  written, where they formed a copy of the weights cast, and another stacked, first.
- A server that reloads its weights with a `prefill_mesh` hands them to that mesh in the default layout, where
  a GPU server that lays them out for its own steps handed them over as they lay, which the prefill refused.
- `Server.from_task(prefill_mesh=...)` serves paged caches, reused prefixes and prompts in pieces, sampled or
  speculative, where it took only whole prompts over a dense cache: a piece is lent what its row holds on the
  decoding mesh and hands back the pages it wrote.
- A server never launches an admission it knows its devices have no room for: it reads the room at each one,
  works up from one prompt to as many as fit, compiling no program that does not come to fit, cuts the next
  piece of a prompt too long for it, down to a token, and takes prompts whole again once they fit. A request
  whose piece fits nowhere fails alone with a `MemoryError`.
- An admitting step of speculative rows feeds each row as few tokens as its deepest row drafts by, as the
  steps between do, and pieces of a prompt run as short as `chunk` asks.
- A speculative row that drafts less than the row beside it draws its next token by a chain that sees it still
  drawing: a grammar, a penalty or a forced token was dropped there.
- `Server.reload` places the new weights on every mesh before it serves any of them, so a reload that fails
  leaves the server as it was; and `Server.prepare` waits for what compiles behind the steps before it compiles.
- `Layout.host_parameters` may name a lookup table inside a layer (an n-gram or per-layer embedding's) on its
  own: the table stays in host memory, the host gathers the rows a call names and those alone cross to the
  device, where the layer copied the whole table at every step and no other weight was packed or scanned. A
  server reloads new weights into the same place.
- `PagedKV(prefix_store=path, store_bytes=n)` keeps a server's prefix cache in files, past what the host's
  memory holds and past the server: a page is written behind the steps the first time a second request reads
  it, or as the device reclaims it, with the row state and the drafter's keys it is read with, and a later
  request reads it back before it is seated, on this server or the next over the same model and weights.
  Files are named by what computed them, so other weights, settings or code read none of them; a missing or
  damaged one is computed again. Servers that share a directory hold it to the smallest `store_bytes` any of
  them names while they run, and one that waits for a read holds up no other server of its `Engine`. A kind
  of your own that an `Engine` serves states `Kind.awaiting`, False where it never waits.
- A served step that reads fewer slots than its cache holds runs with DeepSeek V3.2's sparse latent attention
  over pages and with a QSA model under an adapter over a dense cache, neither of which had a trace, and
  scores GLM-5.3-Flash's pools over those slots alone: a layer's selection is formed over the slots its keys
  are read at. Latent attention, DeepSeek V4's window and compressed entries and a block drafter's context
  work over those slots alone in a dense cache too, where a step of short rows expanded and scored every slot
  of it.
- Kernels traced in a served step, a decision model's or a watched training step, or a wrapped Torch model keep
  the prices, verdicts and lowerings other processes stored, and go to lowering workers: a setting those steps
  make for their own layers left every kernel in them priced and lowered again in each process. A setting
  that does so now warns once.
- A gathered loop whose step holds bf16 compute copies of its fp32 masters gathers each matrix's copy
  alone, its gradient still summed and reduce-scattered in fp32: the master gathered beside it, which no
  forward read, was a collective XLA kept (a 12-layer block's attention and feed-forward masters, whole in
  fp32, every step).
- An adapter over projections or expert banks a load serves packed (`packed_weights`: NVFP4, ternary or
  bfloat16-window codes) binds its factors to each packed matrix's shape, adds its update beside the packed
  product, trains, saves and loads as over dense weights, the codes left as they are; merging it into them
  is refused by name.
- `LoRA.trained` (`--lora.trained`, PEFT's `modules_to_save`) trains modules of the base whole beside
  the factors (a head, a looped decoder's `loop_bridge`): they train, merge, record, save under their own
  names with `modules_to_save` in the config, and load back. An adapter adapts an expert bank
  (`ExpertLinear`, `[experts, in, out]`), each expert its own factors (`[experts, in, r]`,
  `[experts, r, out]`, split over the experts' axis as the bank is) added through the dispatch's grouped
  products; a source that writes each expert apart (Mixtral's `experts.3.w1`) saves and loads each
  expert's factors under its own PEFT names, and merging adds each expert's update into its own matrix.
  Naming some of a bank's experts (`--lora.modules experts.3.w2`) adapts those alone: their factors train,
  save and load, and no other expert's do. Routed value experts (K2 Horizon's `self_attn.v_experts.3`) are
  expert banks too: an adapter adapts them, saves each expert's factors under its own PEFT names, and counts
  their work at each token's chosen experts. Shards of an n-gram table an adapter trains whole
  (`--lora.trained shard_2`) step under AdamW, as the table would, and sum their gradient at their master's
  width over a bfloat16 table. Training some of a bank's experts whole where a load serves the bank packed
  (`packed_weights`) is refused by name: no step trains its codes.
- `AdapterSet` serves adapters over expert banks: each routed token takes its own row's adapter's factors of
  its expert, and the experts that adapter trains whole.
- A speculative block's verify steps a recurrent layer (a gated delta net, Kimi delta attention, Mamba-2)
  through all its tokens in one launch on a GPU, its state read once, where it ran a launch a token.
- A residual-read loop's later evaluations can bridge from the pass before (`ResidualReads.bridge_init`,
  `bridge_rank`): each entry moves by its knots' gate toward the previous pass's end, aligned by a
  calibrated map its caller sets and a trainable low-rank refinement.
- How a batch's token fields lay out its rows moves from `dew.batch` to `dew.layout`: `Coordinates`,
  `coordinates`, `Forks`, `SegmentBound`, the document spans, starts and ranks, the prefix scans and
  blocks, the token-field readers (`token_layout`, `laid_coordinates`, `real_slots`, ...) and
  `scored_targets`. `dew.batch` keeps the batch contract, its types, its fields' names and the variables
  tree's paths, and imports nothing of Dew's.
- Dew's JAX build is 0.12.2.post17 across `jax`, `jaxlib` (Linux x86_64 and aarch64, macOS arm64,
  and Windows x86_64), and the Linux CUDA 12 and CUDA 13 plugins and PJRT plugins, built on
  upstream JAX of 2026-12-09 and its XLA. It keeps Pallas's Triton backend, which upstream removed
  that week, and the Python pytree registry Flax still imports. A process's lowering provider is
  asked for each Pallas Mosaic GPU kernel's lowering, in place of the earlier lowering cache, and
  Mosaic GPU's compiled kernels are cached by their module and the target they are compiled for,
  so one module compiled for two GPUs is two kernels. A multi-process program's processes can
  agree, program by program, whether to read it from the persistent cache
  (`jax_agree_cache_reads_between_hosts`), so peers never wait in a compile one of them skipped. A
  multi-weakref cache lists its keys without failing on a keyword whose value holds no strong leaf.
  Multi-GPU profiler traces larger than protobuf's 2 GiB single-message limit stream across the
  plugin C API boundary and write to Riegeli archives instead of failing collection or locking the profiler
  session. Concurrent GPU FFI instantiations run on a dedicated thread pool rather than the shared
  kernel compile pool, preventing compile deadlocks under the LLVM options lock, and a thunk's
  kernel emission releases that lock while it waits. The Pallas GPU and TPU interpreters run their
  load, store and synchronization callbacks on the host without entering device meshes or building
  unused log records. A GPU executable compiled ahead of time carries its thunks, those inside
  dynamic-slice fusions included, so a loaded executable names each kernel it launches. The Mosaic
  GPU lowering cache's seal is kept warm across processes yet still notices files edited in place,
  and a corrupt or deeply nested seal file is rehashed rather than failing the lowering. A
  compilation cache listener or logger may reset the cache from inside its own callback without
  deadlocking.

- A Dew kernel's reverse-mode derivative sums its cotangent routes in float32. Its forward is
  computed as the kernel's meaning computes it, with every rounding kept. Where routes meet (a row
  gathered twice, a value two products read), each route reaches the sum unrounded, the sum runs in
  float32, and the result rounds once, as a kernel's own pullback does. A token's row gathered twice
  with cotangents 256 and -255.5 now gets 0.5 in bf16, where it used to get 0. Work that feeds no
  such sum keeps the meaning's own precision, so a dense product's derivative and its memory are as
  before. A declared tangent rule's routes (the portable grouped projection's) and a kernel's second
  derivative (forward over reverse) sum the same way. Sums inside a collective (`psum`), a loop, or a
  custom VJP's backward keep the precision their program states. The derivative's matrix products still
  read their bf16 or float16 inputs and accumulate in float32, under `jax.jit` as under `dew.jit`.

- CI executes a GPU dry prepare to establish a missing baseline instead of copying cells from a cached run.

- Test scheduling uses measured pytest work across file recuts and execution-cache policy changes.

- GPU lane sizing lists the requested test files across recorded device classes instead of walking every test record.

- Dew's JAX build is 0.12.2.post12. On Linux, x86_64 and aarch64 alike, jaxlib and the CUDA and
  PJRT plugins are post11's; jaxlib on macOS and Windows stays post7. A `custom_vjp` whose forward
  rule is retraced for a new pattern of zero cotangents and raises no longer leaves a pullback kept
  from an earlier pattern raising `Store empty`. A checkpoint name on one result of a multi-result
  operation is kept, and a name on a call whose body launches a kernel marks that shared body
  rather than a copy of it, so a model naming a launch's result in every layer lowers the launch
  once. Mosaic GPU's named barriers take PTX's non-aligned forms, which PTX defines where roles meet
  a barrier from branches of their own, and a store may opt out of its automatic barriers. Mosaic
  GPU's max and min reductions take the parallelism budget its sums take and merge their partials
  pairwise, where layouts with two reductions a thread ran one serial chain. The Pallas GPU
  interpreter checks a repeated load's or store's transforms once.

- Checkpoints write the arrays Orbax refuses through Orbax's public API and TensorStore, no longer
  through Orbax's private writer. These are a pipeline stage's rows that one host holds alone, and
  local-tier layouts where Orbax would skip a shard. The files keep Orbax's own layout, so Orbax reads
  them as before. TensorStore is now a direct dependency (at least 0.1.84, which Orbax already requires),
  and Dew requires orbax-checkpoint 0.12.9 or later, up from 0.12.4.

- CI leaves a GPU prepare ungraded when its baseline storage cannot be listed. A prepare whose cached
  result disappears is scheduled again on its own, without losing other rows in the task.

- Editing documentation strings in CI's Python tools no longer invalidates every test result.
  Changing an executable constant still triggers a cold plan.

- Every phase on the step clock begins a stage where an update begins, and a phase that would begin
  inside an update is refused at the read's first batch. A data position records this rule. A run of
  phases an earlier Dew staged, whose positions record none, is refused where it resumes exactly, naming
  the ways it goes on, and starts its data again from its weights where it resumes relaxed.
- `dew launch` starts one process per host, driving every GPU the host has, where it started one per GPU;
  `--processes-per-host` with the host's GPU count still starts a process per GPU. Inside a Slurm allocation
  it runs one task per node with the node's CPUs, and a node's one task joins its pool with every GPU of
  the node, where JAX's own detection gives it the GPU at its `SLURM_LOCALID` alone. A process driving
  several GPUs keeps XLA's commands out of CUDA graphs, as before.

- Mounted test workers share JAX's native, per-key compilation cache. Starting a process no longer
  fetches or republishes its entire test group's executable bundles. JAX 0.12.2.post10 preserves
  the first concurrent writer of a key and passes NumPy inputs directly to TPU interpreter callbacks.
  Linux jaxlib and CUDA/PJRT remain post9; other platforms' jaxlib pin is unchanged.

- Grouped GEMM evaluates cross-row hooks with their whole-array semantics, including at ragged
  expert boundaries. Hooks that provably use only their tile's values still run in the kernel.
- A dense GEMM hook that needs its whole feature axis no longer runs on partial column tiles. A
  full-width tile can still compute it; recipe quantizers run at their own complete block widths.
- Muon's symmetric products, `symmetric_gram` and `symmetric_polynomial`, move from
  `dew.nn.kernels.gemm` to `dew.nn.kernels.symmetric` with their `SYRK` selector.
- Removed `images.MaxAspect`, `images.NotFlat` and `text.MinChars`: a predicate of your own counts its drops
  under the reason you give it (`Pipeline.filter(predicate, reason=...)`). `images.MinSide` stays.
- A trainable parameter a run loads stored narrower than its params dtype (its numerics' `dtypes.params`,
  float32 where it states none) is widened to it, so a bfloat16 release trains float32 masters unless the
  run's numerics store bfloat16 parameters; a wider one (float64, an adapter's float32 factors) stays.
  Frozen trees stay as stored.

- Restricting a grouped epilogue preserves an exact launch-key pin. A whole-program hook keeps its
  original gather and scatter tables instead of retrying on a second, untabled call.
- A one-tile grouped GEMM builds its expert table from one prefix sum instead of materializing a
  separate group-by-group reduction for each output field.
- Fusion discovery no longer builds discarded grouped products or reports their launches to callers;
  analysis of a direct region reuses its shape trace.
- Two-turn GEMM pricing no longer overlaps output writes with the first dense tile’s products before
  any output exists. Data-dependent grouped gradients retain their existing estimate.

- The native grouped kernel-gradient certificate checks fp32 promotions at the launch’s actual
  row boundaries, including Hopper groups that start between 64-row blocks.
- Grouped Mosaic GEMM reuses the bound hook’s side-order check across tile candidates and pins.
- K-major blockwise FP8 bank quantization no longer repacks the already-transposed codes into a
  second full-size buffer.
- Mosaic attention certification now distinguishes the same forward tile run with different
  scale-decision or rewalk modes. Identical configured walks still share assembler evidence.

- Grouped GEMM epilogues see every logical output row, including zero-product rows past the last expert.
  A hook that reads other rows runs whole; proven local epilogues still run in the kernel.
- A Blackwell GEMM can stage byte outputs in chunks that fit its 64-column accumulator reads.
- The GPU-free kernel gate checks PTX with the same assembler build as the deployed CUDA plugin.
- Hopper launch pricing distinguishes tensor-load coordinate setup, store-group commits, and waits.
  Batching several stores pays for one group commit rather than a flush per store.

- The Mosaic GPU cost model counts each fully unrolled scan trip in its own register layouts, including
  the L2 requests of an atomic store whose input changes layout between trips.

- GEMM shared-memory planning includes the scratch Mosaic allocates for the epilogue at the actual
  readout tile. Nonreducing hooks do not pay for a reduction buffer.

- Checkpointed expert layers reuse a gated activation requested by the forward's remat policy when
  computing the down projection's weight gradient, even if its pullback is traced outside that policy.
- Compensated sums use the same ties-to-even result rounding for float32 and float64, including
  at the boundary between subnormal and normal values.

- Split-attention merge pricing distinguishes the first read of each touched sector from repeated
  slice reads when the working set fits L2 and the device has a measured L2 rate.

- Short, unpacked recurrence calls no longer choose or autotune a states ring deeper than the number
  of chunks in one sequence. Explicit ring-depth pins remain available.

- Kernel traffic estimates preserve each proved loop count and no longer charge L2 rereads solely
  because unresolved loops on a warpgroup have different per-step reads.

- A memory learned at test time a mini-batch at a time is its own chunked form,
  `recurrence_inner.chunk(form, recurrence_inner.MiniBatch(...))`, its form TTT-Linear's (`recurrence_inner.TTT`)
  or Titans' linear memory's (`recurrence_inner.Titans`), each state's two leaves apart; `recurrence.Hooks.inner`,
  `recurrence.TTT` and `dew.nn.kernels.titans` are gone. Under the default route an in-context Titans linear
  memory's call of one document runs on its form where the form computes it (its views' widths, dtype and
  heads as the form reads them, no wrapper around its heads), its steps walked as the memory's general path
  walks them, and a TTT-Linear memory whose values are unprojected takes its form too.
  `Kernels(memory_form=...)` (`chosen(memory_form=...)`) names the route: "derived" (the default), "form"
  (a call the form does not take raises `KernelRefused`) or "general".
- A correctly rounded fp32 division compiles on a CPU through float64, in a fraction of its software form's
  operations and its correctly rounded results unchanged, and runs eagerly as one program rather than one
  an operation.
- Dew requires its JAX build 0.12.2.post9 over upstream JAX main of 2026-11-30. Linux jaxlib and the CUDA/PJRT
  plugins use post9: Mosaic picks the locked plugin's assembler and libdevice, not the host's other CUDA toolkit.
  macOS and Windows retain post7 jaxlib until their post9 wheels are available. Its fixes include
  four new ones: in a process driving more than one device, a command buffer's CUDA graph is created with its device
  idle; XLA:CPU's loop-fusion operand budget holds for a fusion pass that may not duplicate alone; XLA:CPU's YNNPACK
  fusion keeps a bfloat16 rounding the program states where excess precision is off; and XLA's deviceless CUB
  scratch-size estimates read tables for the CUB the build pins, on an A100, an H100 and a GH200. Two more since:
  XLA's simplifier, removing a reduce-precision that changes nothing, gives the value it passes on the checkpoint
  names the removed op carried, so a residual reduced to its own type before it is named keeps its name on a GPU;
  and a Mosaic GPU contiguous copy at a multidimensional boundary issues bulk copies only of what lies inside it. And
  in post8: a nested checkpoint forwards a residual that is its own known operand, so an outer
  `save_only_these_names` keeps that operand's checkpoint name.
- On Linux, Dew's build of egglog is 14.0.0.post2 from Dew's package index: a repeated run of the e-graph costs
  what is new to it (a wholly added ruleset returned at once, declarations' hashes kept), Dew's attention
  derivations 4.069 s to 3.599 s of CPU a round.
- A template's trace-time derivations are stored in Dew's cache across processes: a cold process reads a
  fixed tile's forms back instead of saturating them again (a cold attention step 25 s to 15 s on armada).
- Generated components share one helper module across declaring modules, so each family's components are
  declared on their own (`dew.algebra.attention_cases`, `format_cases`, `recurrence_cases`). Add checked
  NVFP4 block decode and the recurrence skip's pullback; production dispatch is unchanged.
- Add checked portable E4M3/E5M2 decoding and the selective scan readout; keep production dispatch
  unchanged. Split the slowest moment derivative checks by the derivative and draw they already held.

- Generate checked attention walk factors and finish, FP4/FP8 storage encoders, and quantization and
  guidance surrogates without changing production dispatch.

- Add checked MX scale-exponent reads, the MXFP8 block decode's portable scale application to FP32 and
  BF16, and the selective scan's token update, backward step lift and per-state tangent; production
  dispatch is unchanged. The dev-time chooser measures each distinct candidate program once.

- A generated surrogate now uses its written value and derivative when an unhashable static argument
  cannot select a generated case.

- Process-local algebra digests write each distinct abstract type once, using its exact encoding.
  Parameter encoding and persistent digest bytes are unchanged.

- Algebra encodes each binder and repeated source site once per digest and reuses the settled fact closure
  when nothing changes. Derivations batch floors and broadcasts, and no longer register twice that an
  opaque output is local. Persistent fingerprints and provenance are preserved.

- Algebra derivation registers axis movement facts in one batch and avoids rebuilding plain structural
  key tuples; literal bytes, opaque identities and rewrite cache admission are unchanged.

- A run's surface names its everyday settings plainly and once (API03). `Trainer(objective, Muon(), lr=3e-4)`
  takes an optimizer's spec with its rate, its schedule (`schedule=`, whose peak is `lr` where it names none)
  and its clip beside it, and `accumulation`, `update_tokens`, `split`, `remat` and `microbatches` as its own
  arguments, and every other setting (layout, numerics, rollout, data resume, custom step, ...) is a keyword
  of its own. A rate, schedule or clip beside an `OptimConfig` or an Optax transformation is refused.
  `OptimConfig` holds `lr`, `schedule`, `clip` and `decay_norms_and_biases` (off: norms and biases are spared,
  as before) where it held `learning_rate`, `clip_grads` and `spared`; `TrainerConfig` holds `steps`,
  `epochs`, `tokens`, `examples`, `max_tokens`, `accumulation`, `update_tokens`, `split`, `remat` and
  `microbatches` where it held `horizon`, `update` and `fit`, `keep` as a `Keep`, `best` as one `Best`, and
  `TrainerConfig.accumulation(dataset)` is `update_batches(dataset)`. On the command line each choice is a
  subcommand of plain flags, no JSON: `optim.optimizer:muon --optim.optimizer.consistent-rms 0.2`,
  `optim.schedule:cosine --optim.schedule.warmup-steps 100`, `trainer.precision:bf16-true`,
  `--trainer.best.metric val/accuracy`, `--diagnostics.kernels.attention xla`. A run saved before reads as
  it trained (`dew.config.earlier.earlier_surface`).

- Numerics change (rows 12024, 12025): `dew.nn.kernels.gemm.symmetric_polynomial` on its portable XLA route
  now accumulates `c0 * I + c1 * A + c2 * (A @ A)` in `at_least_fp32` and rounds once to `out_dtype`
  (matching native Mosaic SYRK instead of narrowing coefficients and `A @ A` to bfloat16; float32 and
  complex64 updates stay bit-equal). `dew.newton_schulz` AOL preconditioning now scales the Gram matrix via
  the bitwise-symmetric outer product `a * (scale[:, None] * scale[None, :])`.
- A beam search (`Beam`, any `Regrouping`) over a paged model decodes over its pool, sized for the search,
  each beam sharing its parent's written pages; only a pool split among groups, or a model that rebuilds
  its cache past a position, decodes unpaged. A pool named smaller than the search needs is refused.
- A host step's startup, a sampled streamed step's admission, a rollout's and a fetched executable's
  admission share the planner's paths: the streamed step of an inspecting run is admitted with its
  sampled step; a rollout's copy and generation are admitted as a step is (`memory.admitted`); an
  executable fetched to be called each step enters every `running` block; a startup's compiles are read
  from the one ledger of JAX's events, another thread's compiles none of them; a host step under AutoPGLE
  reports what its trial guided in its compile record, and its trial steps a window of its own.
- One rule for the dtype a model computes in (`dew.nn.protocols.computes_in`): a release of fp8 codes that
  states no dtype computes in its scales' dtype.
- `dew lower`'s check (`LowerFor`) lowers a step that keeps its variables on the host: its dry run's `Lowered`
  holds each program its steady steps call (`Lowered.programs`), the realizations' lowered for the GPU and
  the companion's for this host, none compiled. `Lowered.lowered` is a device step's one program.
- A run that keeps its variables on the host samples its rollout from a copy of its weights on its
  devices, made once a call; the copy and each program the rollout compiles beside it (a generation's KV
  cache and activations) are refused by name where the devices cannot hold them, and the copy's bytes are
  logged (`train/rollout_copied_gib`, on a run that copies any). The streamed layout's choice keeps a run with a rollout on its
  devices: its stream's first batch is the rollout's input, no step's, so no step is priced before a
  rollout runs.
- A step's fit counts the bytes placed beside its temporaries (its copies, its window, its batches) where a
  BFC allocator may put them, its largest free block among the places, and a fresh run's first step builds
  its narrow copies before it is judged on the allocator holding them. An H100's 4B run was admitted with
  its copies in the one block its temporaries needed, and refused on its first step.
- A fresh fit plans its step once over the batch its loop hands the step, where the layout's choice
  planned over the batch as read and the first compile planned and compiled it again, a ramped or phased
  run's too, whose choice planned before its stages were read; it compiles no streamed step where the
  device plan is priced no dearer than the streamed step's update on the host alone, or where it is not
  priced at all (a float32 or float16 step, which no datasheet rates), which keeps the devices' plan.
- A step's fit is agreed with each process's read of its devices in one exchange: a process whose read
  fails ends every process's check with its error, where its peers waited on it.
- A fresh run searches its first step before placing its state once, where a run whose devices held
  neither its step nor the streamed one searched it again in its start.
- Under AutoPGLE (`jax_enable_pgle`) a step that keeps its variables on the host is profiled on a trial
  after its startup and runs its accelerator programs guided by the profile, as a device plan does
  (`HostStartup.pgle` records it); the streamed layout's choice considers such a run.
- A TPU v6e states its host link (PCIe Gen5 x8 a chip, 32 GB/s each way), so its runs' streamed
  layout is priced.

- A run that keeps its variables on the host (`Layout(host=("variables",))`) can inspect
  (`Trainer(inspection=...)`): its sampled steps summarize what a device run's summarize, its watched
  outputs' activations and cotangents among them (their probes differentiated beside the parameters, under
  the loss scale its backward is seeded with), and its unsampled steps are the uninspected run's. Its
  startup compiles both bodies. A fit whose host steps compile past their startup passes counts it in its
  own record (`train/step_misses`), no other fit's; a fit of device steps logs no such count.

- A step that keeps its variables on the host (`Layout(host=("variables",))`) compiles every program it calls
  at its run's startup, over its state's and batch's shapes (`options.collecting`), its CPU companion's and
  its accelerator's alike, stepping on its own results' shapes until they settle; its steps then trace,
  lower and compile nothing, a window that replays included; a step that does (an input no pass
  foresaw) compiles, each program named in a warning and counted in the fit's record
  (`train/step_misses`). Its
  glue between the transaction's phases (an attempt's arithmetic, the replay's and the records', a
  microbatch's reading and its outcome) runs as programs of their own. The startup's programs and seconds
  are logged and kept (`StepCompiler.host_startup`). A program compiled over shapes within `collecting`
  serves a later call over arrays alike in shape, dtype, weak type, placement and static arguments
  (`OuterProgram`).

- A layout that keeps the variables on the host (`Layout(host=("variables",))`) reads each step's batch in
  the split the run states, each microbatch an attempt of its own, as a device step does; it read every
  step's batch whole, refusing a stated split.

- A step over several GPUs compiles without XLA's rematerialization pass (`dew.training.memory.COLLECTIVES`),
  as MaxText runs it: its plan fits it by Dew's ladder, and XLA's pass, against a limit of its own below the
  plan's, recomputed what it picked at a rung that already fit, a sharded weight's all-gather among them.
  Qwen3-8B over four H100s (fsdp 2 x tensor 2) at 48 GiB: 14 fewer re-gathered all-gathers, 11.7 GB gathered
  a step against 16.8, at the same rung and temporaries (row 1307).

- A fresh run that states no layout chooses whether to stream its parameters from the host
  (`Layout(host=("variables",))`, `dew.training.streaming`; row 1880): the plan its devices hold, priced as its
  compiled step's hardware FLOPs over the GPU's dense peak, against the streamed step, its own FLOPs or its host
  link's transfers whichever is longer, then its update over the host's memory. It streams where its devices
  hold only the streamed step, or where that step is the cheaper; the choice is said and kept
  (`Trainer.layout_choice`). A GPU's host link is a table fact of each part (`GpuTarget.host_links`,
  `host_link_rate`: PCIe's or NVLink-C2C's datasheet rate one way); a TPU states none yet. A resume
  lays out as its checkpoint trained. A process takes the streamed plan only where it was started with a CPU companion of its devices.

- A launch whose derived config spills certifies its ladder's rungs one after another and takes the first
  that holds, where it certified them in threaded rounds as wide as the host's cores: a rung's certification
  is its launch's trace and Mosaic GPU lowering, Python under the GIL, so a round of 13 rungs cost 13 rungs'
  work and every rung past the one that held was spent for nothing (M-MC-18). `report.certified_together`,
  `report.rung_round` and `Certification.round` are gone.

- A decision's context is an ordinary condition of its objective's inputs (`DecisionObjective.inputs`), and a
  run may configure its encoder as any registered condition encoder (`--context-text.encoder`,
  `--context-text.checkpoint`, as a diffusion run's text condition), in place of the backbone's own token table
  or pass: its tokenization reads the context, its states reach the context layers at its width, its weights
  are the model's `context` module, a run records it and its task rebuilds it.
- A fit's search climbs the remat ladder in its order where the step does not fit at its own rung and settles
  the first rung that fits, every lighter rung asked and missed in that start: what a rung keeps orders its
  residuals and not XLA's peak (a scanned delta decoder needed more recomputing its scans and convolutions
  too), so no rung is passed over, where the search galloped and bisected the ladder. On a GPU each attempt
  stops after buffer assignment past the devices' limit (`xla_gpu_memory_limit_early_exit_bytes`), so a miss
  costs no code generation, and its live set computes the split asked next at that rung: the buffers a
  microbatch's rows scale, by their dimensions' provenance. The log names every rung asked with what it was
  short by. A plan made before the state is placed is searched again where the placed devices' room covers one
  of its misses (a fine-tune's copied sources let go). A decoder whose layers scan keeps, with no rung or the
  one recomputing the delta rule's memory, the products and `minimal_with_scan_and_conv`'s residuals (with its
  layers updating in the backward, those residuals), where the recomputing rung kept every value, more than no
  rung.

- Programs a process keeps (`dew.training.ahead.keeping`) are kept and handed by their fingerprint: the
  digest of the lowered program, its trees and its arguments' types under the XLA options it compiled
  with (`dew.nn.kernels.options.program_digest`), with the target they were built for (`BuildTarget`).
  Within `kept(path)` every call traces and lowers as it would and runs the kept executable of the program
  it lowers to; a call of changed code, settings or facts lowers another program and compiles, and a file
  kept for another target hands nothing, every call compiling: nothing raises for a mismatch and no stale
  executable runs. This replaces the verify default an entry below states: the call identity and the
  process record that kept programs were handed by (`dew.training.identity`), `kept(path, verify=False)`,
  `NotTheKeptProgram`, `options.handing` and `generation.TRACED_FACTS` are gone. A run's warm start is
  JAX's persistent compilation cache with the rung records, which key a compile by the same lowered
  program, options and target.

- A run holds its Hugging Face tokenizer's files in itself (`<run>/tokenizer/<digest>`), each checked against
  the hashes its record states, so its loaders (`from_run`, `dew.pipeline`, `dew export`, a run started with
  `--pretrained <run>`) read the run's own copy on any host, with the place it was first read from gone. Runs
  and token stores are one tokenizer where their files hash alike, whatever each names it. A run saved before
  this that names its tokenizer by a hub cache snapshot directory resolves it by its repo and commit, and holds
  it from its next save. A run whose checkpoints hold a tokenizer this host cannot resolve is refused before
  its first step, naming it, where it trained to its first checkpoint.
- A decision's context longer than its cross-attention's room is now cut to its first tokens and the cut
  told, where it was refused: a run's data report counts it (`data/cut/<corpus>/context`), and a served
  answer states `usage.context_tokens` and `usage.context_kept`.
- A decision row whose schema is read as its context (`Schema(stream="context")`) now reads its example's or
  request's own context too, after the schema, where both were refused together. The schema stays whole; the
  context keeps its first tokens in the room the schema leaves under the cross-attention's `context_length`,
  and a context cut there is reported in the run's data report (`data/cut/<corpus>/context` rows,
  `data/cut_removed/<corpus>/context` tokens) and a server's usage. Records are unchanged.
- A decision layout is one class, `dew.decision.SegmentLayout`, whose `form` names the row it writes:
  `SegmentLayout.marker_row(...)` (Laya's, formerly `MarkerLayout(...)`), `state_first_row(...)` (formerly
  `StateFirstLayout(...)`) and `joint_row(...)` (formerly `JointLayout(...)`), each laying out the rows its class
  did, byte for byte. A saved run, step declaration or release that names one of the earlier classes reads as
  the segment layout it is now; code that builds or checks for the earlier classes moves to the constructors
  and to `layout.joint` and `dew.decision.layout.per_question`.
- A process holds the step executables its plans compiled (`dew.nn.kernels.options.hold`), by the program,
  its options and its devices: a later trainer of the same step plans on the earlier's executable, where
  each new trainer read it back from the persistent compilation cache (4.4 s of a small model's 11.9 s
  start on CPU). It still traces its step, whose kernel report its lowering gives; `options.release` drops
  them with every program's executables.

- A data step that reaches a dataclass or an attrs class (as the step itself, or one its code reads) is now
  stated by every part of each field (its annotation, keyword-only flag, comparison flags, factory's
  `takes_self`, converter, alias, ...) and by the options its generator records (an attrs class's frozen,
  slotted, hashability, ...), so editing any of them refuses an exact resume. This changes the statement of
  every such step once: a data position saved before this release under such a pipeline no longer resumes
  exactly. Resumed with `data_resume="relaxed"` it reads on, naming the step; resumed exactly it is refused,
  naming it. Positions of pipelines whose steps reach no such class are unaffected.
- `dew.training.ahead.kept(path)` verifies by default: each handed call's own program is lowered and held to
  the kept one's digest before the kept executable runs, so a kept program its call no longer lowers to is
  refused (`NotTheKeptProgram`), never run; it still compiles nothing. `kept(path, verify=False)` is the
  explicit opt-in that trusts the identity alone: a change it does not state (an installed distribution's
  file edited in place, or a wheel rebuilt at the same version, which it states by its version) ran its
  stale program by default.

- A fresh state's program draws on a GPU as rolled loops over threefry's rounds
  (`jax_threefry_rolled_lowering`, Dew's JAX build's, at its lowering alone, `dew.training.distributed.drawing`)
  in place of each draw's rounds unrolled: the same bits, and the program, a draw for nearly every leaf,
  compiles on a GH200 in 4.9 s where it took 23.8 s (a 142M DiT; a 4x1024 MoE decoder's, 5.4 s where it took
  26.5 s), its state placed in 7.6 s where it took 26.7 s (20.2 s where 41.5 s). A step keeps JAX's default,
  its draws fused into what reads them.

- A run refused before it takes its start, whose start program still compiles in its own thread, exits with
  its refusal's status once that compile ends: JAX's exit cleanup and the C runtime's exit tore XLA down under
  the running compile, and 12 of 48 such exits ended by a segmentation fault
  (`dew.nn.kernels.options.compiling`). A run's cooldown branches are checked before its start begins to
  compile, so only its step's planning, which runs beside the start's compile, can refuse it while that
  compile runs.

- Dew requires its JAX build 0.12.0.1.post123 and, on Linux x86_64 and aarch64, its own jaxlib build
  0.12.0.1.post120, with its CUDA and PJRT plugins 0.12.0.1.post120 (post96's until now). A GPU compile takes a
  device memory limit past which it stops after buffer assignment, emitting no code, and states the memory its
  whole compile does; a program's Mosaic GPU kernels compile in parallel, each once; the plugin serves its
  executables' buffer assignment, which jaxlib's client of it reads, so `Compiled.peak_live()` lists the buffers
  live at a GPU program's peak (bytes, shape, dtype, parameter, output or temporary, the instruction and its
  `op_name`, its checkpoint names and the axes each dimension descends from). jax adds
  `jax_threefry_rolled_lowering`, off unless set: GPU threefry lowered as rolled loops over its rounds, as on CPU.
  Four wrong results are fixed: XLA:CPU's YNNPACK unary kernels read a broadcast input past its end, a bfloat16
  conversion of a broadcast scalar differing from one process to the next (row 5495); XLA:GPU's Triton GEMM fusion
  of a residual add took the residual as its accumulator's start, a scanned stack's float32 error 1.2 to 1.9 times
  the unscanned one's (row 6759), which a Pallas Triton kernel's own accumulation still folds, as Triton does;
  Mosaic GPU converted an integer to a boolean by its low bit, 2 to False (row 6941), and negates a boolean as its
  integer's exclusive or with 1; and XLA's HLO evaluator left a float32 dot over an empty contraction
  uninitialized, zeros now (row 6942). Pallas Triton lowers an optimization barrier, a one-element slice, boolean
  reductions and hijax primitives (the attention's merge kernel), and which devices a process sees no longer
  splits a Mosaic GPU lowering's key (row 6717). Four faults are fixed with them: a staged `custom_jvp` call's
  shared output under `vmap` through a `shard_map` was summed, now refused as without one; a declared lowering-cache
  package holding an unreadable file failed the lowering, which now runs uncached; a named barrier's arrive-and-wait
  in a warp context could hang its block, now refused as its arrive is; and an interpreted Mosaic GPU kernel's
  shared memory admitted another execution's device beside the live one's, now one execution at a time. A Mosaic
  GPU kernel branches on whether any or every element of a boolean array holds (`jnp.any`, `jnp.all`) under either
  semantics, the warpgroup's threads agreeing through one `bar.red` predicate reduction. A Mosaic GPU row made a
  `[1, n]` one in its own layout broadcasts, where a kernel holding it through an optimization barrier failed to
  lower; Pallas TPU lowers an optimization barrier; a Mosaic GPU gather or scatter of four rows names the thread
  that issues it; and the GPU interpreter's race detection orders a copy into shared memory after the reads its
  thread's synchronization orders, as a ring refilled once its readers release a slot. A Pallas Mosaic GPU float
  add, subtract or multiply under `xla_no_contract` metadata rounds on its own, where each was contractible into a
  fused multiply-add, and the lowering cache keys that label; a tiled array, an accumulator's tile among them,
  reduces whole to a scalar under either semantics; `lax.optimization_barrier` states that it rearranges, so a
  traced work count reads a program holding one; Mosaic GPU names the provider that assembles a kernel's PTX; a
  deviceless capture with no CUDA plugin raises `NoCudaPlugin`; and Triton's pipeliner sizes a load's buffers by
  each wgmma reader's stage, where a wgmma a stage after a register use was one buffer short and the next copy
  overwrote a tile it still read. The Pallas fuser gives every unary elementwise primitive and the optimization
  barrier its block-spec rules, so a GEMM's SwiGLU or GELU epilogue fuses into it. XLA:CPU rounds a float add,
  subtract or multiply labeled `xla_no_contract` on its own, where it made each contractible, and HLO CSE keeps a
  labeled one apart from its unlabeled twin, so `jax.extend.backend.no_contract_attribute()` names the label on
  this jaxlib (rows 8554, 8638); XLA:GPU's small-dot rewrite multiplies as an F16, BF16, F64 or F8 precision
  algorithm states, where it refused such a dot (row 8554); and a program's Mosaic GPU kernels instantiating at
  once leave the compile threads free while they wait on LLVM's options lock (row 8602); and a Mosaic GPU kernel's
  lowering cache keys its placement only where the kernel reads it, so a kernel that reads no mesh is one cache entry
  under any mesh (row 8793), its equations' placement (a nested jit's context mesh, a broadcast's or a reshard's
  sharding) among it, so a launch certified alone and its program's per-shard lowering share one entry (row 6740: a
  hybrid decoder's cold step lowered 11 of 13 kernels again, 4 now); the Pallas fuser carries a cast along manual
  mesh axes through a fused stage, so a fused epilogue in a checked `shard_map` reads a value each device holds its
  own of (row 9808); and a CPU executable read back from the compilation cache keeps one collective communicator
  across a while loop's body, a call's and a conditional's branches and the sequence holding them, where ranks
  entered a loop's all-reduce and an all-gather beside it in different orders until their rendezvous timed out (row
  10128: a sharded Mamba step's cached program); and XLA shares a buffer between a value and an instruction that
  reads it only where every position it reads the value through allows it, where a fusion reading a value both
  directly and through a reversed view wrote its result over the value it still read, half such a sum wrong on a
  CPU and on a GPU (upstream openxla/xla#51490); a Mosaic GPU kernel's facts state the bytes ptxas says its
  launch spilled; XLA's reduction over degenerate dimensions alone is its inputs, where a compensated pair sum over a
  one-element axis was refused by XLA's own simplifier; a scatter's indices are flattened in their own type and a
  mixed-precision dot multiplies in one, where XLA:GPU refused a paged decode's gathered reference under
  deterministic ops; a thread map's body compiles once; and XLA:CPU's collectives wait for the last one to
  complete, where a CPU program of collectives in loops aborted on a rendezvous timeout; and a complex dot under an
  explicit algorithm keeps its imaginary parts, where F32_F32_F32 dropped them without a warning; a Mosaic GPU
  kernel's lowering-cache key reads the rules its lowering can reach alone, and an interpreted kernel's scoped
  allocation is one callback each way; a Triton kernel's lowering looks its dialects up once,
  a Mosaic GPU kernel's lowering-cache key holds its device and a custom derivative by identity, and a kernel's
  record is read through one typed reader. Elsewhere jaxlib stays the stock 0.12.0.1.

- A fit's plan parts the stacks its Newton-Schulz joins (Muon's, `dew.newton_schulz`) before it recomputes
  anything, where its run states no `ns_group`: a step that fits only with them joined one at a time takes
  that (`FitSearch.searched`, its rung's `ns_group`; 11.3 GB of a 4B step's peak for 82 ms a step), kept
  only where it brought the step nearer to fitting, as the narrow copies' drop is; a run that states its
  group keeps it. Its rung records it, which a resumed run compiles at.

- A fit searches its step's plan once: the search made before the state is placed keeps the plan it finds
  even where candidates missed on the way, and the run's first compile takes it, its executable compiled
  once, where a second search from the ladder's foot over the placed state lowered every candidate again
  (and on a GPU compiled several again): a 9B decision run on two H100s compiled its step 18 times, 71
  minutes, before its first step. Where no split fits at the step's own rung the search bisects the remat
  rungs instead of climbing them one compile a rung, then asks the head rungs of the remat rung it finds
  in the climb's order; the half rung that a split's miss once compiled at the same split is gone. The loss's shape-only trace runs once a split and rung.

- A pool resuming a local checkpoint step written before a state held its scheduled solvers' step horizons
  restores it, where every scheduled run's was refused as placed otherwise: a leaf the step never wrote is
  no step's to place. A supplied state (`fit(state=...)`) trains at the rates and within the bounds the run
  configures, as a resumed one does. A run refused before it takes the start it began compiling beside its
  planning exits at its refusal instead of waiting for that compile (97 s for a 4B start). A QK-Clip inside
  `optax.MultiSteps(...).gradient_transformation()`, which Optax builds as a transformation of no extra
  arguments and which runs its inner update at the window's last call alone, is clipped by the largest
  logits of every microstep of its window: each step's commit folds its maxima into the clip's state
  (`dew.optim.pooled_update`, `QKClipState.pooled`), where it stepped unclipped. Under `optax.apply_every`,
  which runs the clip every call, a post-step effect acts only where the update applied
  (`dew.optim.stepped`): the weights were rescaled on every call whose update it zeroes. A checkpoint saved before the
  clip's state held them restores with none pooled.

- A run handed a step file compiled without its GPU kind's tuned choices (`AheadOfTime.tuned` false: one
  compiled on compile-only GPUs outside a prepare) no longer runs it: it compiles its step on its own
  devices as a run without a file does, keeps their tuned choices beside its compilation cache, and says
  once why (`dew.training.ahead.UNTUNED`). On a GH200 such a file's 4096x4096 bf16 product ran at 8.32 ms
  a call against 0.174 ms compiled on the device (UB-4792-AHEAD-TIME). A run whose own compile tunes
  nothing either (its XLA_FLAGS setting the autotuner's level 0) takes it, and a file of another target is
  refused, tuned or not, as before. Such a file still writes, for its plan and its kernels; a file compiled
  over the GPU host's own topology (`--trainer.compile-ahead.topology`) is compiled with every tuned choice
  that host's runs left beside its compilation cache, or refused, and a run takes it.

- A compile-ahead target with no path (`--trainer.compile-ahead.topology $DEW_NODE_TOPOLOGY`, its generation
  and devices) compiles the run's first step and every later data phase's step into the run's persistent
  compilation cache and exits 0, as a job's prepare compiles its node's run, where it refused for want of a
  path; one with neither a path nor a host's topology is refused, as its compiles key entries no run reads.
  Those steps take every tuned choice a run on such a GPU left in the autotune cache beside it, or are said
  not preparable until one has; a step compiled on compile-only GPUs anywhere else is XLA's untuned
  program, which its record (`AheadOfTime.tuned`), its save and its load say. A step file saved before
  steps recorded this is refused at load; compile it ahead again.

- `SourceOptions` and its keyword types live in `dew.interop.source_options`, and the release contract
  (`Release`, `RELEASE_FILE`) in `dew.interop.release_record`, so a source's load imports no trainer;
  `dew.config`, `dew.config.trainer` and `dew.config.release` keep exporting them, and a saved run's record
  that names `dew.config.trainer:SourceOptions` reads as before.
- A run's plan search, past a candidate whose compile misses, asks for the split computed from the
  compile that missed (`dew.training.memory.MemoryMiss`): the first at which its temporaries, taken as scaled
  by a microbatch's rows, leave room for its shortfall. This replaces the forecast (`Forecast`) and the
  halving. A split that fits past one not asked is followed by the split before it until one misses, so
  the plan is still the fewest microbatches that fit; where none is computed to fit, the finest is asked
  before the search climbs a rung. A tight start compiles twice cold and once warm where the split
  computed is the next.

- The condition encoders that bind a released checkpoint are dew.interop's: `CLIPText`, `T5Text` and
  `HFAudio` in `dew.interop.encoders`, and `DiffusionConditioner`, `QwenImageConditioner`,
  `HiddenStatesConditioner` and `WanConditioner` in `dew.interop.conditioners`, each with its
  `from_pretrained`. `dew.inputs` still exports them by name, and its registry aliases (`clip_text`, `t5`,
  `hf_audio`, `diffusion_text`, …) are unchanged. A saved record that named them under `dew.inputs` (a
  run's record, a step's artifact, a data position) reads as naming their new paths
  (`dew._records.MOVED_PATHS`), and a data position saved before the move resumes; an import path given
  today names only the module it names. `dew.inputs` itself imports no interop.

- A run whose data phases run other steps (`phase_passes`) plans and compiles each later phase's step on a
  thread of its own once its first step is dispatched, so the phase's boundary takes the executable
  compiled off the loop and the GPUs no longer idle while it compiles. Its plan is still made at the
  boundary, against the devices as they stand. The separate `dew train` process a configured run started
  for this is removed, and so is `dew.registry.trusted_packages`, which only it read.

- On a CPU every process sums a bias's gradient, a broadcast's transpose (`dew.nn.precision.spread`), in
  blocks of about the square root of its positions, each an fp32 product sum: about N / B + B roundings
  where XLA:CPU's reduction took N in order, and what check 1 measures; it was the suite's alone.
  Accelerators keep the broadcast.
- Layering: `dew.inference.projections` is `dew.nn.projections`; a run's score names, `Summary` and
  `recorded_name`, are `dew.scores`'s (were `dew.training.evaluation`'s); the token count a state holds is
  `dew.state.TokenCount`; the adapted-class mark a reader below the adapters asks is
  `dew.nn.protocols.Adapted`; a saved run's migration that
  reads its checkpoints is its run class's `earlier_checkpointed`. A state, an objective, the
  configuration and a checkpoint's metrics import no trainer, inference or front end through them.

- A host's CPU devices stand in for the GPUs a run is checked for where JAX's CUDA plugin does not install
  (`dew.training.ahead.stand_in_gpus`, a block): `validate` holds the run's state to the allocator limits
  their stated GPU memory gives, as over compile-only GPUs. `dew.newton_schulz.spread_matrices` is removed:
  Muon's update FLOPs (`muon_update_flops`) are each stack's Newton-Schulz FLOPs, summed. A run compiled ahead
  over a host's topology (`AheadTarget.topology`), which states its GPUs' memory, refuses a `capacity_gib`
  beside it, which it ignored.

- The memory planner's predictor is gone: XLA's memory analysis of each compiled candidate judges whether
  it fits, on the devices' allocators (`step_fits`), where a traced walk of the gradient program judged it
  first. `dew.training.footprint` and `dew.training.compiled_program` are removed (`traced_loss` is
  `dew.training.transaction`'s), and a plan's record holds no `derived` table, and its probes no `derived`
  or `derived_headroom`. A compiled step's temporaries need one free block; the bytes beside them need the
  devices' free bytes in all, not that block, which refused a GH200's phase with 53.6 GiB free.

- A plan the devices refuse (`PlanRefused`) states what each local device's allocator read as it refused
  (`PlanRefused.allocators`, the tightest in its message: its limit, its bytes in use, its largest free
  block and its pool), so a refusal at a phase's boundary names what holds the device; each refused
  candidate states what it placed beside its temporaries (`Probe.beside`: its outputs no donated argument
  holds, and what the loop keeps outside the step), which its shortfall read.

- A run's start reaches its first step sooner and keeps what it states: a fresh state's init is traced once,
  its shapes, its layout (`Objective.drawn_shapes`, the shapes the objective's first draw recorded, which a
  config's trained modules and a traced update's work read too) and the program that builds it on the
  devices from that one trace; a fresh run's start compiled ahead compiles beside its step's planning, in a
  thread of its own (`dew.nn.kernels.options.compiling`), and a fresh run's first step is planned and
  compiled over its state's shapes before the state is placed, its start's program compiling beside it:
  judged on the devices' free bytes in all, not on a pool's largest free block, which placing the state
  reshapes, and on their allocators once the state is on them. A run that sets its remat keeps it where a
  compile misses: the plan climbs its head's rungs alone, as its derivation does, and refuses where none
  fits, where it compiled again under a remat the run did not ask for. A state given to `fit(state=)` is
  checked against its first batch, its accumulator among it, before it is placed, as a fresh or resumed one
  is. A run's sampled step compiled ahead is admitted by the plan as one compiled on its devices is.

- A post-step effect acts in the order its optimizer's chain declares, read from the chain itself
  (`dew.optim.post_step_order`), which `stepped` now takes: under `optax.MultiSteps` the chain's state came
  back sorted by name, and a clamp acted before the rescale it follows. A fresh run's first step, planned
  before its state is placed, counts the state as the layout places it, a field kept in host memory not
  among a device's bytes, and records its rung only once the devices hold it placed.

- A run's post-step effects act on its stepped weights in the order its chain declares them, a named chain's
  as named, where JAX's flattening of its state took them by their sorted names. A cosine's floor is formed
  from its solver's rate operands and an exponential's offset is always one, so a solver set to another end
  value or offset reaches it, where its program held the ones it was built at.

- A run whose data phases change its passes frees the outgoing step's narrow copies before it plans the
  next phase's step, and builds the next phase's window over the outgoing one's buffers, donated: they
  stayed live beside the new step's own until it returned, and a phase that fits was refused.

- `import dew` holds XLA's GPU pool to 95% of each GPU where you name no fraction, a notebook's first JAX
  computation after it included; a run that names its preallocation or allocator but no fraction is held
  to it too, where JAX held it to 75% (a GH200's plans were made against 70.88 GiB of its 94.5), a pool that
  grows sized for its communicators as a preallocated one is. A `Trainer` run in a process `prepare_process`
  did not set up sizes its pool as `prepare_process` does, before the backend opens; one whose backend
  opened before `import dew` keeps JAX's 75% and says once how to get Dew's. Every plan records its
  allocator's limit, the pool's share and its source (`pool`: named, dew, sized, jax, compile_only).

- A compile-only GPU states its memory once: `compile_only_gpus(generation, count, memory)` takes each GPU's
  memory, its total as the GPU states it, which XLA compiles for and every admission of a program compiled
  for it reads as the allocator's limit derived from it (`dew._devices.allocator_limit`, the run's pool
  share, as the GPU's own allocator states it); a host's own serialized topology (`host_gpus`) states its
  GPUs' memory itself. `compile_ahead` no longer takes `capacity`, and refuses before anything traces GPUs
  that state no memory, where it planned by compiling; `Trainer.validate` and `Layout.validate` no longer
  take `capacity`: a run is checked for GPUs on a host that holds none over compile-only GPUs of stated
  memory. `AheadTarget.capacity_gib` is that memory, and `AheadOfTime.capacity` the limit the plan held to.


- A published diffusion component, text encoder, vision tower or decision checkpoint is refused where its config
  states a field as another type (a string for a boolean, an interpolation mode the tower does not compute) or a
  tensor's name only resembles one the component holds. Such a config was read as whatever its value was taken
  for, and such a tensor was loaded onto a leaf it does not name.
- `Pretrained.load` refuses what a source cannot serve before it fetches a weight: packed weights, modeling
  overrides or DEX on a diffusion pipeline, DEX over a layer or a head the decoder lacks or does not extend,
  packed weights on a GGUF file, on a release that states no quantization or, computing in another dtype than
  bf16, on one that quantizes its inputs, or a source of another kind than the class it is called on. A GGUF
  file on the Hub is judged by its header. A saved run is judged by its record, before it is restored or
  exported, by `from_run` as by `load`; `Pretrained.from_run` of a decision run returns its
  `PretrainedDecision`, where it paired the backbone with the whole task's weights. `max_seq_len` on a
  pipeline and `text_only` with the transformers fallback were ignored and are refused. A `CompositeSource`
  names its bundle's class (`kind`), which a source kind registered outside Dew must state, and a saved
  task names its own (`SourcedTask.source_kind`) in place of building it (`ReleasedTask.source_of`). A
  `Pretrained` or `Decide` subclass with a `from_saved` of its own takes `max_seq_len` there, which a load
  that asks for a cache size passes it.
- `Decide.compile_scoring` is gone: compile the passes a workload runs with `Decide.compile_passes`, or a
  server's queue with `ScoringServer.compile_waiting`.
- Dew requires its JAX build 0.12.0.1.post97 and its CUDA and PJRT plugins 0.12.0.1.post96 (post81's until now). A
  compiled Mosaic GPU kernel's record keeps what ptxas noted of a loss of performance (`assembler_notes`), so
  certification refuses a kernel whose warpgroup MMAs ptxas serialized as it refuses a spilling one; XLA builds
  against cuDNN's frontend 1.32.3, whose plan for the packed attention backward at head width 256 holds 577 MiB of
  workspace at a 12,288-token call where 1.26.0's held 9.68 GB; and XLA:GPU promotes a 16-bit all-reduce whose
  reducer's root is a copy, where it aborted. A compile for compile-only GPUs caches as any other: post92's
  exception for an untuned one is gone, as the cache key keeps the two apart from post94 on.
- Dew requires its JAX build 0.12.0.1.post95 (Python alone; the CUDA and PJRT plugins stay post81's): a compile for
  compile-only GPUs is told apart as JAX builds their client (a `CompileOnlyPyClient` of the `gpu` platform), so
  one that states no tuning reads and writes no persistent cache entry as post92 meant, and one a host's own GPUs
  compile (and autotune) caches as any.
- Dew requires its JAX build 0.12.0.1.post94 (Python alone; the CUDA and PJRT plugins stay post81's): the persistent
  compilation cache keys a Mosaic GPU kernel without its source locations, its module read with its dialect, so a
  program holding one is read by another process that compiles it (it keyed apart wherever the kernel's locations
  were interned in another order).
- Dew requires its JAX build 0.12.0.1.post93 (Python alone; the CUDA and PJRT plugins stay post81's): the Pallas
  lowering cache keys no caller's metadata of a kernel (`CompilerParams.metadata`), which no lowering reads, so
  kernels that differ in it alone share one lowering, each call carrying its own.
- Dew requires its JAX build 0.12.0.1.post92 (Python alone; the CUDA and PJRT plugins stay post81's): a compile for
  compile-only GPUs that states no tuning (its options or XLA_FLAGS name neither autotune level 0 nor complete
  stored autotune results) neither reads nor writes JAX's persistent cache, so a program XLA compiled untuned is
  never stored under the key a device's tuned compile reads.
- Dew requires its JAX build 0.12.0.1.post90 (Python alone; the CUDA and PJRT plugins stay post81's): Mosaic GPU
  issues tcgen05's products of fp32 shared-memory operands as TF32 (`.kind::tf32`), which Dew's Blackwell kernels
  do not select yet, and a compile ahead that requires its autotune results keys its programs as its device's
  compile does.
- Dew requires its JAX build 0.12.0.1.post87 (Python alone; the CUDA and PJRT plugins stay post81's): a run under
  a profiler or dumping XLA's programs reads the Mosaic GPU lowerings and kernel certifications an unprofiled run
  stored, where it lowered and certified them afresh.
- Dew requires its JAX build 0.12.0.1.post86 (Python alone; the CUDA and PJRT plugins stay post81's): a Mosaic
  GPU kernel's identity reads its operations, not its source locations, so a kernel traced alone and again in a
  step's gradient compiles once; cuDNN's attention gates read the capability of the GPU a program is traced
  for, so compiling ahead for a compile-only GPU takes head dims past 128; the Mosaic GPU pipeline takes a
  prefetch of a step's first values under the step before's last products; the TPU pipeline carries a value
  across its steps.
- Dew requires its JAX build 0.12.0.1.post85 (Python alone; the CUDA and PJRT plugins stay post81's): the
  GPU interpreter checks a barrier wait that names its phase at its waits alone, so consumers that take
  alternate tiles of one ring over several rotations, warps among them, are checked rather than refused.
- `dew.optim_schedules` holds a solver's learning rate as operands of its state: `ScheduleBase`, `RateState`
  and `ProgressState`, `scheduled_solver`, `rates_of`, `with_rates`, `with_horizons`, `learning_rate`,
  `held_rates`, `scaled_rates`, `settable_rates`, `schedule_states`, `reclocked` and `stepped_rate` are
  imported from there, where `dew.optim` held them; the schedule kinds (`Cosine`, `Linear`, `Power`,
  `OneCycle`, `Exponential`) and `OptimConfig` stay in `dew.optim`.
- Dew requires its JAX build 0.12.0.1.post84 (Python alone; the CUDA and PJRT plugins stay post81's): the
  toolkit's ring waits name their phase, so the interpreter checks two consumers that take alternate tiles
  of one ring; a tcgen05 pair's step block over a partial depth lowers; the lowering cache keys a program
  4 to 5 seconds sooner on a 32-layer step.
- Dew requires its JAX build 0.12.0.1.post83 (Python alone; the CUDA and PJRT plugins stay post81's): a
  Pallas interpreter's thread map runs its threads on a CPU client of its own, so an interpreted kernel
  inside a host callback no longer deadlocks when the calling computation's client has a full device queue.
- Dew requires its JAX build 0.12.0.1.post82 (Python alone; the CUDA and PJRT plugins stay post81's): a
  Mosaic GPU kernel over operands on a concrete mesh lowers a reshard of a literal, so a bf16 template
  decode on an Ampere or Ada GPU whose operands sit on a `NamedSharding` lowers, where it failed with
  "Shaped arrays must be represented by ir.Values, got: 0".
- A resume treats its data relaxed by default (`TrainerConfig.data_resume`, `--set trainer.data_resume=exact`):
  the run's parameters, optimizer state, step, schedule and random state resume as saved, and its data reads
  on at its saved position where the saved plan makes the same rows; where the plan differs (a rule, a
  fact, the order, the sources or steps, the topology, or a plan version this Dew does not read), the data
  starts again from the beginning of its order, the log naming each part that differs and the run's
  records holding it (`DataRestarted`); data read in stages (phases, schedules, a batch ramp) starts again
  at the stage the run's progress stands in, that stage's own start, its boundaries where the run's progress
  places them, and a run bounded in examples ends at its own count. `exact` refuses any difference, as every
  resume did before.
  `compile(..., resume=)` takes `"relaxed"` where it took `"non-exact"`, and a plan's refusal is a
  `dew.data.plan.PlanChanged` naming what differs (`differs`).
- `WorkBalance` deals a step's rows one way, by row shard, and its `split` is gone. A data position a balanced
  read saved before 2026-12-21 names an earlier dealing: an exact resume refuses it by that name
  (`rules.balance`), a relaxed one keeps the weights and starts the data again.
- A position saved at the step that ended a phase on the committed-token clock, over phases read per share,
  states its data plan version, and an exact resume refuses one that states another or none (`version`): read
  under another version it drew other records. Every other position of phases resumes as before.
- A step saved by a run that adapts a level under `token_weights` before its record said whether the inner steps
  weigh their targets is refused as another computation, where a resume read it off the step's inference
  declaration; a weighted run with no adaptation reads no such declaration.

- Data plan version 19: a plan describes each step by its structure (its class and fields, a callable by
  its own identity, an array by its fingerprint, a mapping in its order) once, in its manifest, its order
  holding each stage by the place of the step that describes it, and records, by name, the rules its read
  takes its next rows by (`identity`, `shuffle`, `mix`, `dealing`, `grain`, `phases`) and the shards a
  stream reads, each one value beside the code that implements it (docs/design/data.md, the rules). A resume
  compares them and refuses a differing one by its name; a Grain upgrade refuses only a position whose
  iterator state its iterators cannot restore. Phases that share a corpus continue it from the draws the run
  trained. This Dew reads plans of its own version alone and refuses the others, naming both ways on: resume
  with the Dew that wrote it, or go on from its weights as a new run that reads its data afresh; a relaxed
  resume of one starts its data again.
  `Objective.bind_plan`, `dew.data.pipeline.earlier`, `Pipeline.at` and `ObjectiveData.earlier` are gone,
  `Source.manifest` takes no version, and the data layer reads by this Dew's alone: `compile`, `iterate`,
  `validation`, `publish`, `fitted`, `held` and `text.export_tokens` take no `plan_version`, nor `dew data
  export` and `dew data publish` a `--plan-version`. A run resolves its version once
  (`RunConfig.data_plan_version`), this Dew's, under which its positions are saved; a run saved under another
  is refused resumed exactly and started again relaxed.

- A schedule's step horizons (its warmup's and decay's lengths in steps) are operands of its solver's state
  (`RateState.horizons`) where a run builds it stated (`OptimConfig.build(stated=True)`), so a rehearsed run
  and the run itself step one program over the persistent compile cache whatever their lengths. A schedule
  states them through the new `ScheduleBase.horizons(steps)` hook, and `ScheduleBase.values` takes them
  as `values(horizons, rates)` where it took `values(steps, rates)`: a subclass that read the run's length
  in `values` overrides `horizons` to state the lengths it reads, or reads `{}`.

- Dew requires optax 0.2.8 or later (was 0.2.6): Muon iterates Newton-Schulz in Dew's own form, on the matrices
  as they are stored (no transposes), held to optax's iteration as its oracle; its layout, shape scalings,
  coefficient presets and preconditionings (AOL, Schatten), which 0.2.8 first ships, are optax's.

- A run resumes from what the current Dew and the one before it wrote, and refuses an earlier format by
  name with the ways on: a step that holds a decision run's projections packed (`q`, `k` and `v` in one
  array, as an earlier Dew stored them) where the run holds them apart, and a step that holds its whole
  train state as one item. `Checkpoints.restore(served=)` and `Objective.served_groups` are gone with the
  packed form's resume, and `Checkpoints.restore_profiles` refuses a step that holds its post-hoc EMA
  profiles in its optimizer's one-item state (read them with the Dew that wrote it). Such a step's weights
  still load (`Checkpoints.variables`, `Pretrained.from_saved`): start a fresh run from them, or resume it
  with the Dew that wrote it.


- On a GPU holding tensor memory (a B200, B300 or other SM 10.x/11.x part), a run refuses to start under a
  cuBLAS below 13.2 (`UnsafeCublas`), whose kernels free their tensor memory twice beside another kernel's
  (JAX's CUDA plugin warns of it at start), and the installer takes the cuda13 build there or none,
  refusing `--cuda 12`.

- A run's fit plan judges a head that keeps its whole logits by their fp32 bytes before it traces the step's
  gradient (`Objective.whole_head_table` names the head's table), and bounds the rung after a traced one
  from that trace, so a step whose whole logits leave no room is planned from one gradient trace and
  compiled once (on Qwen3.5-4B, 4 x 12,288 tokens on one 80 GB GPU: one trace where three ran). Each probe
  in a compiled step's plan records its candidate's traced, lowered and compiled seconds (`spent`).

- `GRPOObjective`, `PPOObjective`, `FlowGRPOObjective` and `DiffusionNFTObjective` mask repeated filler rows
  (`VALID_ROWS`) out of their losses, weights, critic terms and reported metrics, leaving an all-invalid
  batch with zero mass.

- An fp32 call that runs on the gated delta rule's, Kimi delta attention's or the SSD's port on a GPU (Dew's
  ports of fla's and mamba_ssm's kernels; the SSD's training takes its port on an A100 and an H100) under the
  default numerics multiplies its fp32 products in one TF32, as fla's and mamba_ssm's own kernels do, where it
  took an fp32 product's accuracy (BF16x6): its state is about 2^13 further from float64 than before, as its
  upstream's is. A run whose configured precision is above the default (`dew.nn.numerics.ACCURATE`'s
  'highest') is declined by the ports and trains on the portable math in IEEE float32, as before.

- `ControlPPOObjective` and `DreamerV3Objective` ignore repeated filler rows (`VALID_ROWS`), draw entropy,
  posterior and imagination noise from `Step`'s per-example update streams, and compute minibatch-wide
  advantage moments and return percentiles once across a split step's microbatches
  (`Objective.batch_statistics`, `Step.batch_statistics`, `Objective.real_rows`).

- `DreamerRollout` compiles its JAX environment reset once (`saved_shapes` reading shapes via
  `jax.eval_shape`), and `dew.rl.evaluation` fuses `episodes` into a single compiled program.

- `BatchNormLocal` normalizes partial trailing virtual groups over their valid rows, `DiffusionRunConfig`
  forwards all `SourceOptions` to `load_diffusion_source` (refusing unsupported `dex`, `scan_layers` and
  `packed_experts` before fetching weights), `fused_head_loss` selects zero-weight excluded targets away
  before multiplying, `twohot_bins` spaces even bin counts without duplicating zero, `DiscreteDenoiser`
  traces blockwise steps once, and `ControlRollout` and `DreamerRollout` fuse collection
  summaries/permutations and dynamic-length rollout loops.

- A paged `Server` keeps a prefix cache by default (`prefix_cache=None` derives it on wherever the layout pages,
  the rows sample a token a step on the server's own mesh and the model computes a split prompt as a whole
  one); a request draws what it draws without it. Pass `prefix_cache=False` to keep pages private. A
  finished request names its whole history's full pages, so a later prompt that continues it prefills what
  follows the last of them, a hybrid reading the state its rows were left in where the history ends at a
  page's end. `EpisodeCollector(kv_cache=KVCache(page_size=...))` runs a cohort's turns through the server
  in process, each turn reading its row's history from the cache.
- A DiffusionGemma run exports in transformers' DiffusionGemmaForBlockDiffusion layout where that class
  builds the model, and its native release, stating why, where it cannot. A native release, any token
  task's, is the source a run starts from (`--pretrained <run>`, `Pretrained.load(run)`), its model in Dew's
  own layout, whose export refuses with the layout's reason.

- A shared prefix is computed once in the backbone call (`dew.batch.Forks`): a row's documents may continue
  another, each reading its chain of ancestors as its own beginning, attention their keys and every recurrent
  mixer (gated delta net, Kimi delta attention, Mamba, Mamba-2, the short conv) the state and conv history
  they leave, each token at its own row's place. `dew.data.forked_rows.ForkedRows` packs rows that begin
  alike over one copy of their prefix and maps each row's outputs back. A decision layout asks a request's
  questions over one copy of its state by default (`QuestionLayout.shared_state` None: as many as a row
  holds; 1, a row a question), on hybrids too; `label_scores`, the lm-eval adapter and a GRPO pack
  (`share`) lay their prompts once; a flow rollout encodes each prompt once for its group. A tree verify
  states its tree as forks, so a hybrid verifies trees. `siblings`, `attention_tree`, `chain_lengths` and
  `rows_needed` are gone (`packed_rows` counts a pack's rows). DPO packs its pairs into windows of two halves'
  tokens, several pairs a window, a pair's shared prompt once (`presets.preferences`, `preferences.windows`):
  a batch is `[B, 2 * seq_len]` windows, its loss reduced per pair; `pad_id` is gone.

- FlashAttention's wrapper, `dew-flash-attn` 0.3.8, lowers its call for the GPU a host states (`targeting`), so a
  host with no GPU, the CPU lock's `kernel-compile` extra with the CUDA runtime its library loads, compiles a
  step ahead as the GPU's program with FlashAttention's kernel in it.
- A distillation under a host layout (`Layout(host=("variables",))`) keeps its frozen teacher as it keeps
  a frozen stack: each scanned run of the teacher's layers, its frozen split's beside its params, is one
  bank beside the accelerator, which the teacher's forward reads a layer at a time, where the whole
  teacher crossed to the device every step. Its checkpoints store the teacher banked (`layers_0_2`): a
  host-layout distillation saved before this keeps its teacher per layer (`layers_0` to `layers_2`) and
  does not restore into it; start such a run afresh from its teacher.
- Dew requires its JAX build 0.12.0.1.post81, its CUDA and PJRT plugins post81's on every machine: under
  deterministic ops XLA makes its GEMM fusions and keeps Triton's GEMMs, whatever the client states of
  `--xla_gpu_experimental_deterministic_ops_triton` (post80's default never reached the compiler), and the
  fork's audit fixes: staged custom-JVP outputs refused as shared through call and control-flow batching,
  the functional GPU interpreter's TMA windows before their buffers, while conditions and predicated
  copies, scaled-MMA race checks, TMEM load register limits and deviceless capture operands.
- Dew requires its JAX build 0.12.0.1.post80, its CUDA and PJRT plugins post80's on every machine: under
  deterministic ops XLA keeps Triton's GEMM fusions by default, whose sums are ordered and repeat, where
  post79 routed every fused dot to cuBLASLt, whose chain of small batched products did not repeat its bits
  on an A100; `--xla_gpu_experimental_deterministic_ops_triton=off` routes them to cuBLAS as post79 did.
- Dew requires its JAX build 0.12.0.1.post79, its CUDA and PJRT plugins post79's on every machine: under
  deterministic ops XLA makes no Triton GEMM fusion its autotuner cannot serve, so a dot compiles on cuBLAS
  where it failed ("No supported config found for HLO"), with a device or without one, and a process without
  deterministic ops compiles as before; the compile gate's lowerings, their resource estimates dumped, are
  cached; `FragmentedArray.row_shifted` and `plgpu.fresh_axis_index` join Mosaic GPU; and the GPU interpreter's
  loads and stores pass their indices as one vector.
- Dew requires its JAX build 0.12.0.1.post78, its CUDA and PJRT plugins post75's on every machine: a compile
  ahead takes the kernels its GPU runs or refuses the program, naming it, as no kernel lowers in another's
  place (cuDNN's fused attention compiles for a host's own GPUs with none attached; for a canonical target
  it is refused, as a cuDNN plan holds to its GPU's model); a compile-only client keeps the persistent
  cache's write and skips its read; Mosaic GPU's exponentials and tanh take lax's per-operation `accuracy`,
  lowering as before where none is stated; a TMA copy over a partial tile runs in place; `ragged_dot` maps
  under `vmap` with shared or non-leading batched operands; `checkify`
  checks a `shard_map` inside a loop or a cond; and the kernel facts Dew read from HLO text are JAX's own
  (`jax.extend.custom_call_targets`, `jax.extend.xla.instructions`, the primitives' stated facts).
- Dew requires its JAX build 0.12.0.1.post73, its CUDA and PJRT plugins post73's on every machine: XLA:GPU's
  GEMM fusion moves a bitcast across an operand only where the operand keeps its layout (upstream a22dec8093);
  `MOSAIC_GPU_DUMP_TO` dumps the kinds named beside it alone; `MOSAIC_GPU_CAPTURE_LAUNCHES` writes each Mosaic
  GPU launch as a spec a simulator runs bit-exactly; Pallas's Mosaic GPU interpreter has a functional mode; and
  the persistent compilation cache keys an executable by the PJRT plugin build that compiled it.
- `dew.telemetry.benchmark.exclusive_window(cores=None)` holds a job's measured region alone on its node's GPUs
  where a node's session runs the job. It asks the session for a window (`$OUT/window`, a byte to
  `$SESSION/wake`), waits for the grant, synchronizes the device and runs the block; on exit it synchronizes,
  gives the window back and waits for the session to take back what it gave. A session that cannot give it
  raises `WindowRefused`. Without `$SESSION` it does nothing. `tools/timing.py` runs each case's rounds, and its
  profiles, inside one, so a timing or profile job shares its node with other jobs through its builds and holds
  the GPUs alone only for what it measures.
- Dreamer 4's tokenizer (`CausalTokenizer`) reads its tokens' places by two-axis rotary positions
  (`positions="rotary"`, the default), as the paper does, and RMS-normalizes its latents before the
  squeeze; tutorial 12's tokenizer, trained 8,000 updates, now reconstructs its balls (held-out squared
  error 0.0067 against the mean frame's 0.14; at the 2,000 updates the tutorial as recorded trains,
  0.12). A run saved before reads `positions="learned"`, as it
  trained.
- Phases (`dew.data.phases`, `dew.data.schedule`) may each read batches of their own: a phase's end on the
  step clock is the records of the phases before it and its own steps in its own rows, each batch steps a
  program of its own, and under accumulation a phase of another batch than the one before it begins where
  an update does, refused where it would begin inside one. They were refused unless every phase
  batched alike.
- Every release Dew writes is planned once and written once (`dew.interop.releases.ReleasePlan`): `dew
  export`, `Pretrained.save`, `Decide.save_pretrained` and `SavedModel.save_pretrained` each write a plan of
  a model part, a decision head's files, the task's assets and one release record, and `export` returns the
  plan's tensors. A run whose model no family's layout writes (a Qwen3-MoE or Qwen2-MoE config, a decoder
  with cross-attention, a decision head with no release format) exports as its native release, stating why,
  where `dew export` refused some of them. Each decision release format is declared once, beside its reader
  (`dew.decision.formats`). `dew.decision.LayaCheckpoint` is removed: `Decide.save_pretrained` writes
  Laya's format.
- A decision release may state one temperature over every question type (`Temperatures.default`): Laya's
  `rl_agent_config.json` takes a number for `temperature` beside its per-type list, and a release record's
  calibration states it for formats whose files hold none.
- A decision run's question rows can ask a request's questions over one copy of its state (`--shared-state n`,
  `QuestionLayout.shared_state`): a row holds the state once and up to `n` questions after it, each read as
  its own row reads it, at its own row's positions, so a request of `q` questions reads its state once a row
  rather than `q` times. `--siblings` lets each question also read the questions before it in its row. A
  request that outgrows a row takes several, each repeating the state.
- A trained model whose objective declares no inference task (a JEPA encoder, a control policy, a DreamerV3
  agent) exports as a native release: `dew export` writes its weights as safetensors and its model, settings
  and numerics in the release record, and `dew.pipeline` loads it back from a directory or the Hub as the
  model and weights its run trained (`dew.inference.models.SavedModel`), its parameters stored in the
  `param_dtype` asked and its other state as written. Such a run saved before this release records no
  declaration and is refused.
- Every export states what its format's files cannot in one release record (`dew.config.Release`,
  `dew_release.json`): a decision task's layout, its calibration beyond temperatures, a slot readout's window
  and the numerics its task traces under, which the one decision loader reads back over the format's own files.
  `Decide.save_pretrained` writes the format its head is released in (`Head.release_format`: Laya's, the joint
  head's or the slot readout's), where only Laya's was written, so a task of any layout it trained with
  exports and loads as the task it is.
- A step compiled ahead may compile over a host's own GPUs as that host serialized their topology
  (`--trainer.compile-ahead.topology PATH`, `dew.training.ahead.host_gpus`): its programs key the persistent
  compilation cache as the host's own compiles do, so the host's run reads them. Compiled for a generation alone,
  they key other entries (the memory the generation's canonical target states, the least of its parts: an A100's
  40 GB, where a host's may hold 80 GB).
- A decision objective's "none of the above" draws no longer touch a yes-or-no choice by default
  (`none_of_the_above_options` defaults to 3); a run recorded before keeps its recorded floor.
- A profile window may convert its reports as it stops, in the run's own process (`ProfileWindow(wait=True)`),
  as `Profiler.stop(wait=True)` does: a short interactive run's, or one whose sandbox forbids it to create a
  process. By default a window's reports still convert in a process of their own while the run trains on.
- A streamed Parquet store reads file by file: its shards are its files, each read row group by row group,
  its footer read as its reader reaches it, so a stream's first record waits for one file's footer, where it
  waited for every one's (FineWeb-Edu's default configuration, 2410 files on the Hub: 196 s). This is data
  plan version 10; a run saved under 9 resumes by 9, and `compile(..., plan_version=9)` reads such a
  position. A raw Parquet store no longer states its row count in its facts, which took reading every
  file's footer: a configured step reading `facts["rows"]` off one finds none. Its count is
  `sum(shard.rows for shard in source.manifest(version).sized(threads).shards)`, read off the footers
  then, and a Dew export (`dew data export`) states its count as before.
- A decision tournament takes its round rule as a typed policy (`Decide.tournament(rounds=)`): `Knockout(group)`,
  Laya's groups whose winners meet in a final, or `Finalists`, a released engine's one round of near-equal
  groups whose best go to a final, the answer over every option with the knocked-out sharing a residual.
  `tournament(group=n)` is now `tournament(rounds=Knockout(n))`.
- A question row's segments write what released decision models write: a summary of the request in each
  question's row (`RequestSummary`), the question again past a long state (`Again`), a conversation state turn
  by turn (`State(turns=Turns(...))`), and value policies (`Values`: a long list indexed, an empty value
  substituted, option names normalized). Training and serving summarize the whole request alike.
- `Wandb(shared=True)` (`--trainer.wandb.shared`) opens a run's W&B run in shared mode as its primary writer, so other
  processes log into it on axes of their own (`WandbTracker(..., shared=True, primary=False, label=...)`), whose
  rows W&B drops from a run opened plainly. It needs wandb 0.19.9 or later and W&B Server 0.68 or later.
- `dew.clusters` names the scheduler a run's processes start under: `ClusterEnvironment` (a `name`, `detected()` and
  `joining()`), with Open MPI, Slurm, Cloud TPU, Kubernetes and `dew launch`'s pool built in. `prepare_process(cluster=...)`
  joins a scheduler's pool without `dew launch`, a scheduler of your own among them; `dew launch` reads the same
  environments, through public `jax.distributed.initialize` alone.
- The `cuda12` and `cuda13` extras install `dew-cutlass` 0.1.0 (`dew-cutlass-cu12` or `dew-cutlass-cu13`, on
  Linux x86_64 and aarch64), Dew's build of CUTLASS's grouped GEMMs, whose kernels are Hopper's. On an sm90
  GPU (an H100, an H200 or a GH200) a mixture of experts' projection now runs CUTLASS on the two grouped cells
  declared for it, the forward and the input gradient, where Dew's Mosaic GPU template ran them: on an H100
  the template took 1.019x CUTLASS's time on the forward and 1.018x on the input gradient (geomean of seven
  MoE rows). Hopper's grouped kernel gradient stays on the template, every other cell keeps the route it had,
  and a call CUTLASS cannot run (operands that are not bf16, a width that is not a multiple of 8, a fused hook,
  exact sums) takes the selector's next route, as before.
- A served GRPO rollout (`RolloutScheduler.served`, `--rollout.served`) runs over several processes: one
  server spans the trainer's mesh, each process's rows seated on its own devices, and every process steps
  it together on the run's thread as each call admits its groups (`NativeRolloutServer.waited`), where
  such a run was refused. Its draws run between the trainer's steps, not beside them.
- An adapter set's model (`dew.lora.AdapterSet`) names each row's adapter as its call's `adapters` field
  (`model.apply(variables, tokens, adapters=rows)`), which a decode carries for each row
  (`DecoderState.adapters`); the context `dew.lora.selected` is gone.
- A checkpoint step is Orbax items: `model` (the counters, variables and EMA), `profiles` (the post-hoc EMA
  averages) and `resume` (the rest). Each kept step keeps what its retention keeps it for:
  `Keep(weights_only=True)` keeps its periodic, interval and predicate steps past the latest as their model
  alone, a step a weights-only ranking keeps loses the rest once it falls out of the latest, and a post-hoc
  EMA snapshot kept for nothing else keeps its averages alone. `kept()` reports such steps as `"weights"` or
  `"profiles"`. A step an earlier Dew wrote reads as before. A step saved between two updates no longer holds
  the accumulation window, whose gradient sum no resume reads (about a third of a 9B run's checkpoint).
- A DiLoCo run's post-hoc EMA profiles, which its groups' optimizers keep, are recorded, retained and
  restored; `posthoc_ema` returns the groups' mean of each group's own reconstruction. Its groups' collections
  other than `params` go to the content-addressed store, and their EMA is stored as its difference from their
  weights, as the outer model's are.
- `Decide.save` writes the average's model alone.
- An environment run's record moves from `dew.objectives.rl.config` to `dew.config.env`, beside the other
  run kinds' records: `EnvRunConfig`, `EnvConfig`, `RolloutConfig`, `TeacherConfig`, `EpisodesConfig` and
  `idle`, with no alias left, so the objectives import no configuration. A record names its kind as before.
- Dew's support modules are private: `dew.accuracy`, `dew.builds`, `dew.cache`, `dew.cleanup`, `dew.devices`,
  `dew.files`, `dew.logging`, `dew.pool`, `dew.position` and `dew.cli` are now `dew._accuracy` and so on, with
  no alias left, and the API reference no longer lists `dew.cache`. `CPUOnlyJax`, which a run raises where JAX
  opened on the CPU of a GPU machine, is `dew.training.CPUOnlyJax`. The `dew` command is unchanged.
- `dew.algebra.extract` adds exact DAG extraction, an integer program over the e-graph's nodes with each shared
  node priced once. egglog's greedy DAG extraction stays the default: the exact one priced no template's forms
  lower and took twice as long. A template declaration can ask for exact extraction
  (`derive.Reduction(exact=True)`), and the test suite checks every derivation's greedy choice against the exact
  optimum.
- Dew requires its JAX build 0.12.0.1.post71: an interpreted Mosaic GPU kernel's shared memory admits its own
  devices alone, so a second kernel interpreted at once (a program's next execution under asynchronous dispatch,
  or one from another thread) waits for the live one's clean-up instead of joining its memory and failing.
- Dew's JAX build 0.12.0.1.post70: a serialized executable's output types unpickle with JAX's own
  `AutoLayout`, so a loaded executable's outputs trace as a fresh run's do (a nested `jit` fed them traced twice,
  and a step compiled ahead recompiled on the GPU).
- Dew's JAX build 0.12.0.1.post69: a `cond` whose lowering drops a platform's branch still passes
  that branch's ordered-effect tokens, and the Pallas lowering cache encodes each interned abstract value and dtype
  once per key. Its CUDA plugins are post67's on every machine: aarch64's are built (ledger row 5211), so a GH200
  that compiles for more than one GPU target assembles each object for its own capability too, and the `cuda12`
  and `cuda13` extras name one plugin for x86_64 and aarch64 alike.
- Dew's JAX build 0.12.0.1.post68: the Pallas lowering cache keys no setting a lowering never reads,
  and a process may declare packages of its own sealed by their tree's digest (`JAX_PALLAS_LOWERING_CACHE_SOURCES`),
  which Dew declares itself, so its kernels holding Dew's own code (an `inline_mgpu` body, a marked call) are
  kept and read back across processes. Its CUDA plugins are post67's, whose fixes follow.
- Dew's JAX build 0.12.0.1.post67: each Mosaic GPU object's PTX assembles for its own target, so a
  process that compiles kernels for two GPUs assembles each for its own capability (post67's x86_64 plugins;
  aarch64 keeps post45's until its own are built, ledger row 5211); a compile-only GPU client keys its platform
  by the loaded CUDA runtime, as a live client does, so a host's compile-ahead entries are the ones a live run
  there reads; a TMEM load takes the registers each transfer moves (`plgpu.async_load_tmem(..., max_registers=)`,
  32 by default), so an sm100 kernel whose grouped `tcgen05.ld` made ptxas spill loads in narrower transfers; a
  dumped Mosaic GPU resource estimate names its kernel and the hash its custom call carries; and Pallas's Mosaic
  GPU interpreter checks only the ending device's barriers, so a mesh's devices' kernels may end at different
  times; post66: a Mosaic GPU fragmented array's negation and copysign are float
  instructions, so a WGMMA accumulator negated or sign-copied in a Pallas kernel lowers; post65: a host callback returns its results at its program's lowered
  precision, so a float64 callback compiled under `jax.enable_x64` and run on another thread keeps float64;
  post64: Pallas Mosaic GPU keeps each kernel it lowers under a key of all
  the lowering reads, which another process reads back (a 400-op kernel's 43-46 s lowering about 1 s), and
  Dew's compilation cache keeps those lowerings beside its compiled programs (`<cache>/pallas`); post62:
  Pallas's Mosaic GPU interpreter runs a block-scaled tcgen05 MMA,
  its scales applied per block before the product, and copies scales to TMEM undoing their SMEM tiling; post61:
  Pallas's Mosaic GPU interpreter runs a thread map's role body with
  every argument it was traced with, so a Blackwell causal forward's role threads compile there; post60: Mosaic
  GPU's SMEM transfer check answers once per target, so one process compiling a kernel for two GPUs reads each
  one's answer (a kernel body still unplaced reads the device's), and `lax.ragged_all_to_all`'s gradient keeps
  its `axis_index_groups`; post58: a `custom_jvp` whose primal makes and frees its own refs
  discharges them inside a `jit`, its custom JVP kept (a grouped paged-KV decode's in-place kernel); post57: a
  `checkify` check reaching a partially manual `shard_map` partitions its errors over the manual axes alone;
  post56: `lax.ragged_all_to_all` lowers on the CPU; post55: Pallas Mosaic GPU's `multiple_of` lowers in a
  warp's code (`plgpu.warp_map`), so a persistent kernel's load or product warp aligns a slice start, as a
  tcgen05 GEMM's TMA rows do; post54: a program's compilation cache key reads each serialized kernel in
  an MLIR context of its own, so threads keying programs at once key them alike (two concurrent compiles of a
  model's steps had failed on an unregistered dialect); Mosaic GPU's `emit_pipeline` runs collectively over a
  thread axis; and a pre-Hopper pipeline's copy after a warpgroup barrier, and the GPU dialect's index reads,
  take no automatic barrier (post53: an A100 GEMM kernel's gradient 8% faster); under `vmap`, a staged
  `custom_jvp` call with a mapped input is batched alike in its primal and its JVP, and JAX takes as its CUDA root
  only a package that holds `ptxas` (post52). Earlier, post51: Mosaic GPU's layout inference computes each
  shared-memory-to-registers transfer check once, and a Pallas Mosaic GPU scratch ref can state that it is
  plain (`plgpu.PlainTransform()`), so Kimi delta attention's kernels lower and compile for sm90 in seconds
  where the layout search had run past ten minutes; and a step compiled ahead for an H100 on a host with
  another GPU attached (an A100) is held to the H100's shared memory, not the attached GPU's, which had
  refused its kernels; and a Pallas kernel's body may call a call primitive, a span Dew marks, which lowers as
  its body on every Pallas backend and is checked within its body under `checkify`; and a step compiled ahead
  for an A100 on a host with no GPU lowers its Mosaic kernels for the A100, not an H100 (docs/installation.md
  lists each fix). The `cuda12` and `cuda13` extras name post67's CUDA and PJRT plugins on x86_64 and keep
  post45's on aarch64, and the `kernel-compile` extra's (x86_64 only) are post67's: post46 to post66 changed
  Python alone, so the plugins' native code is post45's but for post67's assembly target. aarch64 therefore
  remains affected by the assembly-target defect for any process that compiles for more than one GPU target.
  The GPU locks (`locks/cuda12.txt`, `locks/cuda13.txt`) resolve for every machine at once, as `locks/cpu.txt`
  does, each carrying every machine's pins under its markers, so a GH200 installs the same file; the lock
  script no longer checks that aarch64 resolves the same pins.
- FlashAttention's wrapper, `dew-flash-attn` 0.3.7, folds a mapped kernel call (`jax.vmap` over attention,
  as a batched model's step maps it) into the kernel's own batch, one launch a group of calls within its
  grid, where 0.3.6 refused to map an FFI call.
- A step compiled ahead with its frontier (`--trainer.compile-ahead.frontier`) lists, where the plan or the
  frontier reaches the remat ladder's top ('full'), its sibling that keeps what 'minimal' saves in pinned host
  memory ('minimal_offloaded') at the same split. It holds as many device bytes as 'full', so the planner
  never climbs to it; it trades recompute for host transfers, which only the GPUs' timing can choose. On an
  H100, an 8-layer Qwen3.5-4B step at 2 x 2048 tokens ran 101.6 ms under 'full' and 113.6 ms offloaded.
- API change: a model's `init` returns each parameter whose logical axes its module names in Flax's
  partitioning box (`nn.LogicallyPartitioned`), declared where the module draws it
  (`nn.with_logical_partitioning`, `dew.nn.sharding.declared`, `Dense(kernel_axes=...)`), as Flax's
  partitioning and MaxText read them. Every Dew entry (the trainer, objectives, `Pretrained`, LoRA,
  generation, export, checkpoints) takes boxed and plain trees alike; code that reads the arrays of an
  `init` itself calls `nn.unbox(variables)` first. The process-wide `@logical_axes` table of trailing
  module names is gone: a parameter takes the axes its own module names, and no model's names place
  another's (a user model's own `gate` took Dew's MoE router's axes once that was imported). A run
  reads its objective's draw once for the table its placement and Muon read
  (`Objective.parameter_axes`); placements are unchanged for every catalogued model but where the old
  table named a parameter by another module's name (attention's qk-norm scales lost MLA's 'index',
  Gemma 4's router scale is 'embed', the hash router's token table is whole on every device).
- A program Dew compiles is keyed on the concrete mesh it is called under, so a mesh of one shape over
  other devices compiles its own and runs on its devices.
- A flat `NormalAttention`'s projections declare `[embed, heads]` and their output `[heads, embed]`,
  the matrices Muon steps, where they took the headed form's three axes.
- A model an adapter targets unlike along a scanned run of like layers draws afresh, each layer's
  factors at its own rank.
- A layout that keeps the optimizer state or the EMA in pinned host memory (`Layout(host=...)`) now brings
  it to the device a chunk at a time as the step commits: the leaves the commit reads together, under AdamW
  one parameter's moments and average, each chunk stored back as soon as it is updated. It used to fetch the
  whole state at once, and XLA held all of it beside the parameters and the gradient, so a whole
  Qwen3.5-4B's AdamW step with its moments on the host never fit a GH200. The memory planner's derived
  footprint counts what a commit stages.
- `ChunkAdaptation(carry="run")` keeps a continuum level's in-context steps across documents and updates: a
  row's documents step one level in turn, and each update carries its rows' mean step into the `carried`
  collection, which the run saves and resumes bit for bit. The per-document reset stays the default.
- A chain of continuum levels (`CausalTransformer(continuum=(ContinuumLevel(...), ...))`), Nested Learning's
  multi-frequency memory, steps each level in context at its own window and rate
  (`ChunkAdaptation(window=(16, 64), rate=(1e-2, 2e-3))`), damped or not. A chain's levels live in
  `continuum_0`, `continuum_1`, ...; a single level keeps `continuum`.
- `ChunkAdaptation(layers=...)` steps a pretrained decoder's own feed-forward blocks in context, chunk by chunk
  through its decode cache (`dew.objectives.lm.stacking`, section 7.3's ad-hoc level stacking), so continued
  pre-training trains the blocks' starts through their steps. A prefix run's blocks, and a batch's, are read
  whole: a chunk that a block crosses reads it to its end before the cache holds it. The blocks are read and
  written wherever the store keeps them, a run's bank included (`StackView.stored_layer`).
- `dew.eval.continual`: a continual run's accuracy matrix, forgetting and backward transfer, and a language
  model's label scores (`AccuracyMatrix`, `continual_run`, `label_scores`, `label_accuracy`).
- An evaluation's outputs, and every tree `collective_host` reads home on one process, come home through
  their devices' pinned host memory where they have it, in one transfer (`dew._coordination.pinned_get`).
- Tutorial 14 trains a first-person racing drone with SkyDreamer's recipe (DreamerV3 with an informed world
  model) from its camera image, the body rates and rotor speeds it senses and the flight plan's next gates,
  by collective thrust and body rates, and flies it against the untrained policy from the same starts. A SkyDreamer race takes a level of randomization per track (`SkyRace.ramp`, one
  level or a tuple in `Sky.tracks`' order), and a curriculum draws each of the scene's looks for its ramp's
  share of episodes (`dew.rl.flight.drawn_camera`). An environment run resumed under its name may change its
  rollout, and any run the settings its objective declares (`Objective.resumable`; DreamerV3's `entropy`), so
  a later phase of training resumes at longer windows and a lower entropy; a Dreamer rollout's checkpoint
  holds where it owes its updates from and its pace, and a step saved before it held them restores the rest.
  DreamerV3's two-hot, latent and continue losses are `dew.nn.categorical`'s and optax's.
- Dreamer 4's world model trains as a run over video, the run kind `world_model`
  (`dew.config.world_model.WorldModelRunConfig`): a tokenizer stage, then a dynamics stage over a saved
  tokenizer run, which no record could hold (`TokenizerConfig`, `--tokenizer.run DIR --tokenizer.step N`:
  the run's directory and a step the run pins as it starts). The run derives the tokenizer's frame from its
  clips and the dynamics' widths from the tokenizer and the clips' actions, and the objectives read uint8
  clips as the frames in [-1, 1] they encode (`dew.objectives.world_model.unit_frames`). The idle loader of
  an environment run is public (`dew.config.env.idle`), an episodic split flies the policy's draws
  in place of its mean with `drawn` (`EpisodesConfig`), the acceptance runs of PPO and DreamerV3
  (`tools/rl_acceptance.py`) train as environment runs, DreamerV3's `return` scored by its draws and its
  `greedy_return` beside it, and `LocalTracker.timed` reads a journal's reports with the second each was
  logged at.
- Every RL program compiles through Dew's compile point with the options its models and the run hold open
  (`compiled_with`, a quantized model's int8 GEMM option): a Dreamer or control rollout over an environment is
  its objective's program (`Objective.program`, which now takes `donate_argnames` and holds the environment it
  runs), so it is built again when the objective's model is replaced, and a gate race's, a renderer's and a
  simulator's programs take them too; `simulator_rollout` takes the `models` its policy runs. Their per-step
  host loops (a simulator's policy step, a race's step, views and scene, a renderer's poses, a server's row
  state moves) run the executable they fetched once (`dew.nn.kernels.options.Fetched`), building no dispatch
  key a step; a race keeps its programs for the curriculum it is at and makes them again where it changes.
  Source that builds an `OuterProgram` outside `dew.nn.kernels.options` is reported (SLOP025).
- A damped in-context step (`ChunkAdaptation(damped=True)`) now steps `down`, `up` or both, under an affine head,
  a logit softcap or a head transform: its rate d holds d <= rate / (1 + rate L(d)), L(d) its window's
  curvature bound along a step of that rate, settled toward the largest such d, so it never overshoots, and
  it stays non-expansive where the loss is convex (an affine head, `up` alone). A head transform's norm is
  bounded at the states the step can reach from the window's, not at a zero state (a norm declares its
  bounds through `dew.nn.protocols.BoundedNorm`, `RMSNorm`, `LayerNorm` and `OffsetLayerNorm` among them).
  Its terms read the level's inputs as its maps multiply them, a checkpoint's quantizer applied, and under
  Qwix's forward quantization every operand as its rounding can grow it (`dew.quantization.rounding_growth`,
  Qwix's unit scale for small float16 groups included), a step following Qwix's straight-through gradient:
  the bound holds for the surrogate's smooth part, and a step that crosses a rounding cell adds the
  quantization's own jump. Its rate is a constant of the step. Refused, as no curvature bounds them: a step
  of `down` under ReLU; a head map, or an `up` a step of `down` reads, that a method interceptor computes
  other than as a linear map (a checkpoint's quantizer of a head map's input, a frozen FP8 product, an
  adapter's dropout); a head norm that declares no bounds; a Qwix weight calibration other than absmax,
  clipped or not; and a Qwix rule that quantizes the backward, whose rounded gradient need not descend.
- API changes for a model that holds a continuum level: `dew.nn.continuum.Continuum` takes the residual
  stream's width as a required `features` field, as its maps are built in `setup`; the `SteppedInContext`
  hook `affine_head` is gone, replaced by `head_bounds(states)` (what bounds a slot loss's curvature and
  slope in the states the head reads, `dew.nn.continuum.HeadTerms`) and `level_terms` (what bounds a damped
  step of the level), which `CausalTransformer` and `MultimodalTransformer` implement. The functions
  `head_curvature`, `up_energy` and `damping` of `dew.objectives.lm.adaptation` are gone, private to a
  damped step now. `CausalTransformer`, `MultiHeadLatentAttention` and `InContextMemory` read their
  submodules' products through one mixin, `dew.quantization.LinearProducts` (`applied_kernel`,
  `nonlinear_input`, `linear_product`).
- A pipelined run's state is stage-local: over a stage axis of S, each device holds its own stage's layers
  of each run a pipeline repeats, with their optimizer state and EMA, about 1/S of the run, and every rule
  of Dew's optimizers reads a stacked leaf as its stored layers. An LM's decoder, a decision's backbone,
  PPO's policy and critic, a DiT's, a JEPA's and a UNet level's stacks are stage-local; an objective that
  declares no stack logs that its run keeps every layer whole. `fit` returns and an `Observe` reads the
  state as the run holds it, which the model reads off the mesh as its stored layers; `Trainer.stored`
  and `Trainer.staged` convert between that state and every layer whole. A checkpoint holds every layer
  as one device's would and resumes onto any stage count.
  `Layout(stage_local=False)` keeps every layer whole on every stage, as does a run whose optax
  transformation may read a parameter whole, a Gauss-Newton run and a DiLoCo run.
- A mixture a run bounds in examples counts each member's source examples where their rows are delivered,
  and what a step after the mix refuses of a member's rows under that member, through objective steps,
  batched steps, packs, windows and the shuffles after them (they were counted as the mix drew them, and
  refused under the mixture). A data position now records its counters' format. A position saved before
  counts its mixture's members afresh from the resume. The examples a counter, a causal window or a
  completion held in flight count in its total and on its clock as before, and complete no member's.
- A step compiled ahead for GPUs with none attached compiles with XLA's autotuning off, unless `XLA_FLAGS` sets it: its programs
  and their memory are the same, and its fit search compiles each rung about a third faster.
- A run of epochs over a read with no record count (an objective makes rows of its examples, a pack lays
  them out, a filter cuts them per share) counts an epoch as a pass over its source examples, and a
  memory read that packs them as it holds them bounds the passes with its pack. A run bounded in
  examples or epochs can shuffle the windows a concatenating pack or windows cut its examples across:
  each example counts once every window holding a piece of it is drawn (this was refused), and windows
  that overlap count each token at the last of them that holds it. A memory read that shuffles such
  windows holds the bound before the layout, and each share lays out its own examples. A version 7
  position that version 8 reads otherwise says why and how the run goes on.
- `Residuals` no longer takes `damping`: it states its Gauss-Newton system where the run's optimizer asks
  (`Step.equations`), and Gauss-Newton is an optimizer, `dew.gauss_newton.gauss_newton(learning_rate,
  damping)` or `OptimConfig(optimizer="gauss_newton", optimizer_opts={"damping": ...})`. A config that
  sets no learning rate takes the optimizer's own, Gauss-Newton's whole step (1.0), the rest's 2.7e-4;
  param groups scale their leaves of one solve, and `clip_grads` caps its step's norm. A run that set
  `damping` on its objective steps by its optimizer's rule instead, so give it this optimizer.
- A scoring server reports what its task's passes cost and what it admitted and refused
  (`ScoringServer.metrics`); the decision serving example serves them at `GET /metrics`.
- A corpus whose objective makes several rows of each example counts its examples as `data/rows`, not the
  rows or windows made of them: a run bounded in examples counts those whose last rows were delivered, an
  example a step refused or made no row of under `data/rejected`; any other run counts the examples read
  before the objective's step. A streamed read's examples bound and `.take(n)` read by loading workers take
  their count once across the workers (each worker took it of its own slice). A run bounded in examples
  trains with a rollout, and with a custom `step=` whose schedule decays over its own steps. In a pool, a
  read of the training stream after its first is agreed over the coordination service only where its
  shares may run out apart, so a global order, arrays handed whole and a handed map dataset step without a
  round a step.
- Dew depends on egglog 14.0.0, the e-graph engine of its algebraic rewrite pass (docs/design/algebra.md),
  on Linux Dew's build of it, 14.0.0.post1 from Dew's package index, which registers the facts of a deep term
  with shared subterms in linear time rather than cubic (a recurrence chunk's rewrite 243 s on 14.0.0, 9.2 s).
  egglog requires black, graphviz and anywidget unconditionally, so a core install of Dew gains 27 packages
  (127 to 154): those three with IPython and its stack (jedi, parso, prompt-toolkit, pexpect, stack-data,
  traitlets) and ipywidgets, jupyterlab-widgets, widgetsnbextension and comm.
- On a host of two or more GPUs, XLA's pool leaves NCCL's communicators their measured full-speed room:
  the share the run names (`dew._devices.pool_bound`) is the pool's upper bound, a child process measures
  the communicators, all-to-all and permute connections once per configuration into Dew's cache, and a
  program whose communicators need more than the room left is refused at Dew's one compile point, naming
  the bytes (`dew.communicators`). `import dew` sets `NCCL_RUNTIME_CONNECT=0`. A host's GPUs are counted
  through its CUDA driver, so a container without nvidia-smi counts them too (`dew._pool.local_gpu_count`).
- Dew requires its JAX build 0.12.0.1.post45, and its `cuda12` and `cuda13` extras install Dew's builds of
  the CUDA plugins and their PJRT plugins, which Dew's package index serves: Mosaic GPU honours a kernel's
  register raises (`setmaxnreg`) and a stated minimum of resident blocks per SM, copies untiled CP_ASYNC
  blocks by their strides, multiplies float32 as TF32 on `mma.sync`, and issues scoped atomics, fences and
  `griddepcontrol`, and Triton's pipeliner gives a tile a wgmma reads from shared memory, and another use
  reads in registers, a buffer of its own a stage, so Pallas Triton attention's dK on an H100 is right and the
  same every run (docs/installation.md lists each fix). The register raises hold from post43, whose PJRT
  plugin, where Mosaic GPU compiles a kernel, is Dew's build too.
- DiLoCo (`Trainer(diloco=DiLoCo(every=...))`, `--trainer.mesh.diloco N --trainer.diloco.every H`): the
  mesh's outermost axis holds replica groups, each training its own copy on its own rows, averaged into the
  outer model by Nesterov SGD every H windows of updates; a checkpoint holds every group's state.
- A step that fails on its first run raises `FirstRunFailed`, naming each GPU's bytes free outside XLA's
  pool, where its collectives' NCCL communicators take their buffers, as the fit check read them and
  after the failure; a first run that succeeds logs each GPU's free bytes there at the check and after.
- Dew no longer wraps JAX's `xla_bridge.backends`. XLA parses `XLA_FLAGS` once per runtime it loads,
  possibly before a backend opens, so a flag holds for certain where `XLA_FLAGS` carried it before the
  process loaded jaxlib (`dew._devices.flags_hold`). `import dew` sets its own flags before anything it
  imports loads jaxlib; `dew train`, `dew profile` and `dew inspect` run again from their start with a
  run's `trainer.xla_flags` set where they do not hold yet; `prepare_process` warns that flags it sets
  after jaxlib loaded are unproven, and still refuses flags asked for after the backend opened.
- A float64 `SafetensorsBanks` stream under `jax.enable_x64` no longer depends on the thread XLA runs a
  layer's fetch on. The setting is thread-local, and JAX narrows a callback's results by it on the thread
  that runs the callback, so a fetch on one of XLA's workers (a forward with a wide graph runs it there)
  was refused with "Incorrect output dtype for return value". A 64-bit leaf now crosses the callback as
  its 32-bit words and is bitcast back on the device.
- A token export's documents are the records its producer wrote, by its length index, not its tokens'
  EOS: an EOS a document's own text spells splits nothing, an export without an EOS packs, an empty
  record is no document, and no `train.documents.npy` is written or read. A plan saved before resumes
  where it read the same documents; where it read others, the store's fingerprint says how its documents
  are read now, and the plan is refused.
- A diffusion run derives its preset's resolution shift and EDM space where it builds its process, so a
  `data.images.size` or autoencoder override derives them afresh. A JEPA run's predictor computes in its
  built encoder's dtype and attention kernel.
- One capture path: `dew.telemetry.profile.CaptureOptions` replaces `capture_options()`, and a
  `ProfileWindow` holds it as `capture` in place of its `host_tracer_level`, `python_tracer_level` and
  `activity_cap` (a saved run's are read as its capture's). `Profiler(reports=False)` captures a trace a
  reader reads alone, with no XProf reports; the benchmarks and PGLE's guided profile capture through
  it. The fit's trace record is `ProfileTraced`.
- The step and data benchmarks rate MFU over the whole mesh's peak, as the trainer does, and report
  their compiled work as a lower bound beside the launches it left out.
- `from_grain`, `from_iter` and `from_hf` take a source's content version as `identity=`, as
  `from_torch` does; a saved chain's iterator `name` reads as its identity.
- A record's remote media path is read from Dew's mirror, refused (`Unmirrored`) where the mirror has no
  room for it.
- Muon's and MuonClip's AdamW group, the norms, biases and embeddings, keeps both moments in float32 by
  default (`state_dtype`), as AdamW does: under bfloat16 or float16 weights its second moment no longer
  underflows.
- A distillation's `teacher_run` is read as its run's task loads it (`dew.inference.SavedRun`): the
  model the run publishes, so a Flow-GRPO run's trained policy and not its KL reference; guidance
  distillation's teacher objective is the run's own sampling task.

- Environments and reinforcement learning for control, in `dew.rl` and `dew.objectives`:
  - Environments as two pure functions: an `Env`'s `reset` and `step`, batched, cut at a time limit, rolled
    out by one `lax.scan` (`dew.rl.env`). MuJoCo Playground's environments are Envs (`dew.rl.playground`,
    the `playground` extra).
  - Simulators outside JAX, stepped from the host with their arrays crossing by DLPack
    (`dew.rl.simulator`).
  - A device replay (`dew.rl.replay`).
  - Brax's PPO for continuous control (`dew.objectives.rl.control`).
  - DreamerV3 as its code computes it (`dew.objectives.rl.dreamer`): vector or image observations, bfloat16
    compute, privileged auxiliary heads, and pretraining from demonstrations with behaviour cloning.
  - DreamerV3's optimizer, LaProp after adaptive gradient clipping (`dew.laprop`), as the `laprop`
    optimizer of `dew.optim`, which `OptimConfig.optimizer` names.
  - TransDreamer's transformer dynamics (`dew.objectives.rl.tssm`).
  - Dreamer 4's shortcut-forcing world model (`dew.objectives.world_model`).
  - DiffusionNFT (`dew.objectives.rl.nft`).
  - `tools/rl_acceptance.py` runs these against their papers. `tutorials/12-world-models.ipynb` acts and
    imagines in one loop.
- A first-person drone gate race in JAX (`dew.rl.flight`), flown by a racing quadrotor's physics in JAX
  (`dew.rl.quadrotor`: a 5-inch racer at 12 times its weight, first-order motors, a Betaflight-form rate
  loop, rotor, body and vertical drag, ground effect, a LiPo pack's sag, disturbances and noise, each drawn
  per episode):
  - Progress-to-gate rewards, gates passed only through their openings, and frames, pillars and the ground
    solid along each physics step.
  - Courses of four families (published layouts, loops, Song's chained primitives with split-S and dives,
    figure-eights) under a difficulty curriculum, the next gate lit for the camera.
  - Each drone's physics, latency, camera and image randomized.
  - HyperLux draws its cameras (`dew.rl.hyperlux`, the `hyperlux` extra) over textured grounds, skies,
    pillars and props (`tools/fpv_assets.py`, CC0 textures).
  - `tools/fpv_race.py` runs the race's phases: a privileged PPO teacher, its demonstrations, and a
    DreamerV3 agent on the camera alone.
- A run's watched activations (`Inspection.modules`) name a module by its class or its path, and a language
  model's are summarized over its real tokens alone, its scorer's as it prepared them, through a pipelined
  stack's microbatches too; a preference pair lays out each half's real tokens (`real_mask`).
- `Inspection(cotangents=True)` logs the loss's cotangent at each watched output (`inspect/cotangents/...`),
  from a probe's gradient, every objective's model calls carrying the probes.
- A JEPA run's watched activations are named by the part that runs them, `context_encoder/...` (was
  `encoder/...`) and `predictor/...`.
- A step compiled ahead lists, past the plan it takes, each rung that recomputes more and fits at fewer
  microbatches than every plan before it (`compile_ahead(..., frontier=True)`,
  `--trainer.compile-ahead.frontier`), the plans `tools/benchmark_step.py` times on the GPUs; a run names
  the fastest by its remat, `--trainer.split` and `LMObjective.head_tile`.

- A training step logs the loss and metrics of the rows it consumed, whatever split the planner reads it
  in: a step that commits no update logs its own batch's loss, and a metric an objective states as a
  statistic (`Aux.metrics` given a `Ratio`, an `Exponentiated` perplexity, a `Summed` sum of ratios or a
  batch's `Moments`, all exported from `dew.objectives` with their base, `Pooled`) is pooled across the
  step's microbatches by it. `Aux.metrics` holds numbers to every caller, the stated statistics kept in the
  new `Aux.pooled`; a metric that states no pooling logs at a split step as
  `<name>/last_microbatch`. A data position holds what decides its rows and none of the checkout or the
  machine, which each checkpoint step records beside it (`Checkpoints.environment`) and a resume warns of; a
  relaxed resume names each step outside Dew whose code changed (`code.<step>`). Positions saved before read
  on.

## 0.2.0

The first release on Dew's own package index, `pip install dewml --extra-index-url
https://pypi.dewml.dev/simple`, beside Dew's JAX build, which PyPI does not hold. PyPI's `dewml` is a
pointer from now on: its 0.1.1 installs nothing and names the index.

- The fit search's derived first candidate counts what its gradient program holds at its peak, as JAX
  lowers it and the GPU's fusion keeps its values (a one-device `shard_map` inline, a Pallas kernel its
  outputs alone, a `platform_dependent` the platform's branch), and the GEMM workspace XLA gives each
  matmul (32 MiB from Hopper on, 4 MiB before; a compile-only GPU's 4 MiB, but a matmul fused with its
  loop's slice). A program with a ragged product states its peak as a bound from below. Every compile's plan record carries `derived_headroom` beside its measured `headroom`, and a
  compile the derivation judged otherwise logs a model miss.
- An inspection's `every` counts windows of the run's accumulation steps; MeanFlow's and LADD's sampled
  steps summarize the forward their loss trains, with no second forward. `dew inspect` views a run
  whose objective names its input alone. `RunConfig.prepare()` returns a `Prepared` holding the run's
  objective, data and what `train` takes beside them, with `train(name)` and `inspected(name)`.
- A run on the examples clock resumed with a larger examples bound trains on to it.
- A file an export's manifest or a source's `file_info` declares is never read as other bytes under
  that declaration, which a run's identity holds: an export records the version its store published
  each shard at (an S3 ETag, a GCS generation), and each read of a range of it is held to that version,
  refused (`dew.data.declared.Replaced`) where the store no longer holds it; Parquet and Arrow files on
  S3 or GCS keep Arrow's own clients, each read of a fragment between two reads of the file's version;
  an export on a Hub repository read by its branch is read at the commit the branch names as its
  manifest is read, every file it lists at that commit; a local or in-memory file is checked against its
  digest as a read opens it, and an indexed reader reads the file it checked while it holds it; any
  other remote file, and an ArrayRecord shard, which its reader opens by path, is read whole into Dew's
  mirror and checked there. A published cache generation's shards and lengths, and a token export's
  lengths, are read as declared too.
- A streamed Hub split reads the files of the configuration it names, or of the default its card
  states, as `datasets` resolves its card's `configs` (`data_files` under `data_dir`), and its Parquet
  conversion reads that configuration's directory: naming none, where a card states several and marks
  no default, is refused, as is naming one it does not state, where every configuration's split of
  that name was read before.
- MaxText's GPT-3 builds as a decoder: `scale_offset` on a `'layer'` norm stores its weight as its
  offset from one (`dew.nn.norms.OffsetLayerNorm`), beside learned positions, biased attention and MLP
  and tied logits; MaxText's Engram layer, from its bucket ids, is the PLE layer a decoder builds with
  biased projections (`Engram.ple_bias`). Each is held to MaxText 0.2.5's run
  (`tests/test_maxtext_gpt3.py`, `tests/test_maxtext_engram.py`). MaxText's hashing of tokens to buckets
  is not Dew's: its prime bases per n-gram order, its seed and its multipliers bounded for int32.
- A MoVA run saved while its value experts recorded their layer's dispatch loads again, and a trainer
  places a MoVA model's stacked value experts on the expert axis.
- A compilation cache directory a run names after its process first compiled (`prepare_process`,
  `trainer.compilation_cache_dir`, a second run in a notebook) holds the programs compiled after, where
  JAX kept the first directory.
- A decision run's summary states each question budget with where it came from beside the window's
  (`capacities["question"]`, `capacities["option"]`: stated, the release's, Laya's where a release
  states none, or whole), and a row a budget's cut refuses keeps that cut, which the run's data report
  counts beside the delivered rows' (`Rejected.cut`).
- A schedule's saved position holds the committed tokens each finished stage ended at, and a resume
  whose finished stage ends at other tokens is refused, where it read the next stage at once.
- An audio tower (`HFAudio`, `AudioCondition`) takes a `revision`, reads its configuration and feature
  extractor from one commit's files, and holds their hashes in its identity, so an extractor that moved
  under the checkpoint's name re-keys the encoded audio.
- A run whose optimizer holds its whole update back on some calls (`optax.MultiSteps`, or
  `optax.apply_every` last in a chain) counts its update count, EMA, committed tokens and
  `power_profiles`' averages by the updates the optimizer applies, as its state says, where it counted
  every call; the tokens of a held call wait in the state (`TrainState.deferred`) for the update that
  applies them, an input `MultiSteps`' skip predicate discards commits none, and each held call draws
  its examples afresh. A held update whose state does not say which call applied one is refused before
  any step, naming the composition and the supported one: `optax.apply_if_finite` (drop non-finite
  steps with `Trainer(dynamic_scale=...)`), `optax.conditionally_mask` anywhere but under
  `dew.held_updates.phased`, which says each update trains one of the networks it alternates (the
  consistency objective's phases), and a held update within another, under a mask, partition or
  condition, or before a later transform.
- Muon's and M3's Newton-Schulz multiply in the run's numerics: bfloat16 operands in its fast forms
  (the default) and float32 at `Numerics.matmul` in its accurate ones (`--trainer.precision accurate`:
  IEEE float32), each matrix whole on one device and the matrices spread over the mesh. A run states its
  products exactly with `--optim.optimizer-opts '{"ns_precision": "F32_F32_F32"}'` (a
  `jax.lax.DotAlgorithmPreset` by name), refused in JAX's own words where its platform has not the
  algorithm; a run saved with `ns_precision` as a precision level loads with its algorithm. Opt-in beside
  it: `per_head` (head widths by parameter pattern) orthogonalizes each head's block alone, as Kimi K3;
  `ns_coeffs: "polar_express"` takes Polar Express's coefficients; `neuron_beta2` normalizes each output
  neuron as NorMuon. Muon's Newton-Schulz lives in `dew.newton_schulz`, its coefficients
  (`NEWTON_SCHULZ`) exported there alone.
- An evaluation of a run on the examples clock records the examples it had consumed
  (`evaluation/examples_consumed`) beside its step; a cooldown branch's, scored at the step it branched
  at, records the branch's own count under `cooldown/examples_consumed`.
- An evaluation's counts are its split's: `evaluation/counts/<split>/coordinated_batches` and
  `evaluation/counts/<split>/records`, so splits scored at one step each keep their own. A cooldown
  branch's scores are named `cooldown/<split>/<metric>`, which no split's own name can take.
- A Gauss-Newton step (`Residuals(damping=...)`) takes every derivative order: its microbatch pullback and
  damped step are custom JVPs, so `jax.jvp`, `jax.linearize` and a Hessian-vector product run through it,
  and a parameter's step cotangent comes in the parameter's own dtype. The LM heads (whole, tiled and
  fused) take a gradient of their gradient and its forward derivative, a Hessian-vector product through
  the loss, on JAX 0.12.0.1.post40, whose variadic reduce differentiates beside a constant operand.

- A run's numerics are named where they are set: `--trainer.precision accurate` (or a Lightning dtype
  preset, "bf16-true", or a `Numerics` record's JSON), `"precision": "accurate"` in a run.json, and
  `Pretrained.load(precision=...)` and `dew.pipeline(source, precision=...)`, which load in their dtypes
  and serve under their precision and forms. The attention template's form is the run's numerics' alone
  (`run_precision`); `generation.chosen(attention_form=...)` is gone.
- A token layout is one `dew.batch.Coordinates` past a model's `__call__`: `hidden_states`, `logits`,
  `states_and_logits`, the prediction depths' methods, `draft` and `DiffusionGemma.encode` take
  `coordinates=` (`dew.batch.coordinates(shape, segments=..., valid=..., positions=...)`) where they
  took `segment_ids`, `attention_mask` and `positions`; `__call__` still takes the flat fields and
  converts them once. `ModelInputs.from_value` and `ModelInputs.kwargs` lay a request's flat fields out
  as its `coordinates`, `LMObjective.token_scores` takes `coordinates=`, and a field dict carrying both
  a `Coordinates` and a flat layout field is refused where it is read.
- A run's progress (`dew.nn.progress.Progress`, the updates committed before a step) is a declared
  input: a model whose computation changes over a run (`ReadsProgress`, a DEX decoder) takes it as its
  call's `progress=` keyword and carries it to its layers in `AttentionMetadata.progress`, so a compiled
  forward keys on it. A run's training loss passes it (`Objective.progress`); a call that passes none
  reads the run's end. `dew.nn.progress.progress()` and `stepping` are gone, and an objective that
  passes no progress (`Objective.passes_progress`) refuses a model that reads it, as the trainer does
  under a custom step (`Trainer(step=)`) unless its factory says it passes it
  (`dew.training.PassesProgress`).
- One entry point and one path for scoring decisions: `decide(state, questions)` answers a request and
  `decide([(state, questions), ...], contexts=...)` many, their rows packed into the passes a scoring
  server runs and over its compiled programs. `Decide.batch` and `Decide.fits` are gone; call the task
  with the sequence. A scoring server's pass now looks at every waiting request while its plan takes
  their rows (`ScoringServer(rows=None)`, the default), where it looked at 64 at most and left larger
  shapes' windows part empty.
- A float32 product with no stated precision follows JAX's configured precision
  (`jax_default_matmul_precision`), TF32 on recent GPUs as JAX documents, where Dew pinned it at
  `Precision.HIGHEST`; a model's `precision` field still sets its own. A float32 run on an A100 trained
  2.8 times slower for the pin. A router's logits, a vocabulary head's (the loss's) and a recurrence's
  state products keep IEEE float32 where nothing states a precision, each for its stated reason.
- One typed record of a run's numerics, `trainer.precision` (`dew.nn.precision.Numerics`), set once
  and recorded with the run: its dtypes (`Dtypes`: parameters, compute and outputs, Flax's
  `param_dtype` and `dtype`, the usual ones by Lightning's names in `DTYPE_PRESETS`: "bf16-mixed" by
  default, "32-true", "bf16-true", "16-mixed"), its matmul
  precision by JAX's own levels ("default", "high", "highest", or a `jax.lax.DotAlgorithmPreset`), and
  its ops' forms ("fast" or "accurate"). `ACCURATE` names the scientific one: "32-true", "highest" and
  the accurate forms. It replaces `trainer.attention_form`; a run saved with that field loads and
  resumes with it as its forms.
- DEX (arXiv 2505.16333): a learned differential on chosen heads' attention outputs, `O'_h = O_h -
  lambda(t) O_h W_D,h`, with lambda annealed from zero over the run's first updates
  (`dew.nn.dex.DifferentialExtension`). Attach it with `Pretrained.load(..., dex=...)` or
  `with_dex`, or from a run with `--source.dex '{"layers": [[layer, [heads...]], ...]}'`. By default
  it follows the paper's recipe: the attention's key, value and output projections train beside the
  extension, and the rest is frozen. Layers that choose as many heads scan as one run and split over
  pipeline stages, each holding its heads and `lambda_init` as constants of its own; `save` and
  `export` write each layer's differential at its learned lambda folded into its output projection.
- A decoder's cross-attention is any configuration that builds a block per layer (`CrossBlocks`), which
  `with_cross_attention` takes. `SharedCrossAttention` is a new one: each named layer reads the
  conditioning sequence through its own attention's projections and norms, and the read joins the
  residual through one tanh gate per layer, zero at the start, the only weight it adds.
  `CrossAttention`, IDEFICS's gated block, is the other.
- A request names its key: `TextGeneration`, `BlockGeneration` and `MaskedGeneration` calls and
  `Server.submit` and `Server.__call__` take `key=` as a required keyword, as every native sampler does,
  where a call without one raised `ValueError` at run time; it now raises `TypeError` at the call.
- RL rollout metrics report each data source's status shares and mean trained reward
  (`source/<source>/status/<name>`, `source/<source>/reward/mean`) where a step's prompts come from two or
  more (`Session.source`, the prompt's `PromptRecord.data_source`).
- A decoder whose family runs remote code (`LFM3`) saves with its release's code beside its config: the
  modules its `auto_map` names and every module they import, at the release's pinned revision, so the
  export opens through transformers' `trust_remote_code` as the release does.
- Muse Glimmer's processor reads videos (`pixel_values_videos`, `video_grid_thw`) as Qwen 3.5's does,
  each frame pair a temporal patch the tower attends within.
- LLaDA2.0 generates as its release does: `text_generation()`, `dew.pipeline` and an objective over the
  source walk its response 32 places at a time with `Confident`'s reveal (LLaDA2.1 alike, without its
  release's editing), and `MaskedSettings`, `MaskedGeneration` and `MaskedDiffusionObjective` take
  `Confident` and `block` for any masked model.
- Masked diffusion walks a block at a time, as LLaDA2's releases generate: `DiscreteProcess.generate(...,
  block=)` unmasks each block of counted places over its own steps, each position reading its document
  through its own block, and `dew.diffusion.discrete.Confident` reveals as LLaDA2 does (the draws past a
  confidence threshold, else a quota's most confident).
- Liquid's LFM3 (`lfm3`, LiquidAI/LFM3-1.7B and the text backbone of LFM3-VL and d1) loads, trains, decodes
  and saves: its gated short convolution layers are a mixer of their own (`short_conv`, its last inputs
  through the decode cache), and attention gates each head by its own sigmoid (`gate_projection='head'`).
- `NodePerturbation`, mixed into an objective, trains its model without backpropagation, by node
  perturbation of every Dense, DenseGeneral and Embed output as Dust does, the rest by weight-space
  evolution strategies, pooled over a split or accumulated update as its gradient is;
  `Objective.scored_units` states the units it credits.
- `Residuals` objectives train on the mean square of their residuals, by the gradient or by damped
  Gauss-Newton; `dew.nn.fourier.FourierPyramid` is a multi-resolution Fourier feature pyramid;
  `examples/pinn_burgers.py` solves the self-similar Burgers profile in float64.
- `Trainer.fit(resume=)` makes resuming explicit: `"auto"` continues the latest checkpoint where there
  is one, as before; `"require"` refuses a directory with none, for a job that must not start afresh;
  `"never"` refuses one that already holds a run (`Checkpoints.resumed`). A run configuration takes it
  as `trainer.resume` and refuses before writing its record over the directory's.
- `dew profile run.py --warmup 20 --steps 10` (`RunConfig.profile`) trains a run afresh in a directory of
  its own, traces a window of steps and prints where they spent their time (`ProfileReport`): step,
  input wait, compile, device time in collectives and the rest, analytic work and MFU.
  `Supervised(work=)` declares a batch's training FLOPs for a model Dew holds no count for.
- `Supervised(model, loss, inputs="x")` names the input field alone; the run reads its shape off its
  first batch as the model reads it, after the loader's device steps (`Objective.named_inputs`). An
  explicit `InputSpec` still states it.
- Under JAX's AutoPGLE (`JAX_ENABLE_PGLE=1`) the trainer guides its ahead-compiled step by a profile of
  its first runs, which JAX's jit never did for it, and records the profile in the step's plan.
- A token budget, a cadence of tokens and a schedule's stages read the committed-token count off the
  devices only where the steps since the last read could have reached what they read next
  (`Objective.row_tokens`), so the steps between dispatch without waiting on the one before.
- A schedule's stages each train at the row length their chain lays out, up to the model's
  `max_seq_len`, so a context-extension schedule (8k-token rows, then 64k) trains its later stage
  where the objective's one row length refused it.

- A tiled LM head's backward carries the state gradient over its vocabulary tiles as a compensated
  pair on every backend (`dew.nn.precision.paired_sum`), so its error is the tile products' own: on an
  H100 XLA took the plain sum's addition into each GEMM, which could then not split its sum, and the
  state gradient sat about twice as far from float64 as the whole head's.
- `divided`, IEEE division on every backend, moved from `dew.diffusion.schedules` to
  `dew.nn.precision`, beside the float32 algorithm it dispatches to; `dew.inputs.unit_range` and
  `dew.nn.mp.mp_silu` divide through it, where XLA took their division by a constant as a product
  with its rounded reciprocal.
- `dew.pipeline` is the one loader of a run published to the Hub: `TextToImage.from_pretrained` and the
  text tasks' `from_pretrained`, which pulled a run and loaded it with `from_run`, are gone; call
  `dew.pipeline(repo, revision=...)`, which pulls the run at the commit its metadata resolves and picks
  its task from the run's record. A saved run is pinned once: each task builds from the pinned run with
  `from_saved`, which `dew.pipeline`, `dew export` and a model soup (`dew.checkpoints.averaged_pinned`)
  call on the run they pinned, and `from_run` pins a directory and calls it. A plugin's saved task
  (`Objective.saved_task`) implements `from_saved`; deriving from `dew.inference.tasks.SavedRunTask`
  gives it `from_run` too.
- A server prefilling in pieces prefills a prefix block, or any group a layer reads whole, in one piece
  where the cut would split it, its members adjacent or not, where it refused a block longer than `chunk`.
  A served prompt carries its own image and block groups (`block_groups`, `image_groups`), slotted beside
  its tokens and kept in its row's cache, its own blocks standing over a prefix run's as `generate` keeps
  them; a prefix page is shared only between prompts that agree on their groups and their tokens up to
  the last grouped one. Disk banks read a
  family whose packed tensors split into views of themselves, fused experts among them.
- Every outer program Dew compiles goes through one seam (`dew.nn.kernels.options.program`): an image
  task's encode, noise and solver start, a bank's stacking, an autoencoder's encode and decode, LPIPS's
  and FID's networks and a host step's unstack, so two loads of one module share its programs. The seam
  holds placement trees by their structure and leaves. An objective's own programs and the serving
  kernel's donated step programs stay apart, as their docstrings say.
- The library holds no CPU-only algorithm (bible §5): a vocabulary row's fused logsumexp is one
  plain pass on every platform, which Dew's CPU test setting takes in float64 and rounds once
  (`dew.nn.precision.widened_reduction`, beside `accumulated`), in place of a CPU-only blocked
  reduction; a float64 schedule division is the plain division; and a plan over several devices is
  timed against the batch whole a rung up on every backend: it keeps the first plan unless the other's
  every sample beats it (`dew.training.planning.faster`), so samples that overlap never switch it (two
  runs timed apart may still keep different plans), and a resumed run continues its checkpoint's plan
  untimed. Dew's tests keep a frontier's first plan (`DEW_UNTIMED_FRONTIER`, a test setting like
  `DEW_WIDE_CPU_ARITHMETIC`).
- Gemma 4 Unified (`google/gemma-4-12B`, `model_type` `gemma4_unified`) loads as a native media wrapper:
  its encoder-free vision patches and raw audio frames project into the Gemma 4 decoder, either medium
  optional, and every attention kind reads each vision block whole. Its model FLOPs count its language
  model, as a vision projector's work is left out; a wrapper with an audio encoder refuses the count.
  A Gemma 4 audio clip's placeholders now read their valid frames by index, so a clip with masked frames
  between valid ones maps each placeholder to its own frame.
- `WeightLayout.source_array` assembles a source tensor in JAX at its compute dtype, traceable, as
  `export` lays it out; `export` keeps the host copy and the stored dtype.
- `record_case` takes no proxy: the recorded reference alone then sizes the count.
- `SafetensorsBanks` streams a media wrapper's language model and the native backbone of a decision
  release whose readout is stored apart (a slot release), besides a decoder: it reads the source through
  `dew.interop.pretrained.native_backbone`, `Pretrained.load`'s own translation and tree check over the
  safetensors alone. A wrapper's towers and projectors are read whole and stay resident. A config that
  states `expert_dtype` without a quantization config is no longer refused.
- `tools/slot_runtime_qualification.py` qualifies a released slot runtime against the authors' engine and
  its float64 truth, the truth's weights streamed from those banks: phases pool, native, environment,
  author, truth (`--partial` resumes a stopped phase) and verdict, one checkout's commit across them.
- A loaded decoder's pad row takes no gradient wherever its source's table pads it. Kimi Linear, Kimi K3,
  Ouro, Dream, LLaDA-MoE and LLaDA2 now pad `pad_token_id` as their released code does, at their config
  class's own default where a config states none; Dew trained that row before. Qwen 3.5's wrappers load
  a YaRN or Llama 3.1 rope record, their three-axis rotary turning by its ramp. Tier 2's probe runs past
  a rope ramp's original context and holds a convention's pad row to the source's table, a negative pad
  id counting back from the table's end. A verification of a repository's own code is recorded under
  the repository, Hub commit and folder it was fetched at, and a local directory's own code is verified
  at each load.
- A run trains its routers by one policy, `dew.objectives.routing.ExpertBalance`, which `LMObjective`, `MaskedDiffusionObjective`, `GRPOObjective` and `DPOObjective` take as `balance`, and `PPOObjective` takes as `balance` too and passes to its policy: the aux-loss-free balancing bias (`balance_rate`), DeepSeek V2's balance loss (`aux_loss_alpha`, `seq_aux`) and ST-MoE's router z-loss (`router_z_loss`), each optional. The policy adds its terms to the loss statistics and its bias counts to the step's effects, and the commit applies the counts once per update. `LMObjective`'s four balance arguments are replaced by `balance`; a run recorded with them is refused, as one recorded with any argument its objective no longer takes. A masked-diffusion run balances the routers of an LLaDA-MoE mixture as an LM does. A GRPO, DPO or PPO run counts the response tokens its loss trains, and a DPO pair's two halves both count. A record names `balance` as the `ExpertBalance` it is, so `--objective.balance` reads for each of these objectives. The decision objectives do not take the policy yet.
- Every token objective runs its vocabulary head by one policy (`dew.objectives.lm.head.HeadedObjective`):
  the masked- and block-diffusion objectives take `head_chunks` and `head_tile` as an LM's, keep the whole
  logits where they fit, and the fit ladder tiles them where they do not, where they scored a fixed
  1024 x 8192 tile before; GRPO's evaluation scores at its own tile. `head_cross_entropy` takes the tile it
  scores in, with no default.
- A prefix run trains and serves one mask: `LMObjective(prefix=N | "prompt")` makes each document's first
  tokens, or its prompt, a block the model's block-reading layers see whole, scores no target in its
  source's block, and gives a served prompt the same block (`TextSettings.prefix`, `TextGeneration`,
  `Server`). The data stage `dew.data.steps.blocks.Blocks` makes blocks for any chain from a prefix, a
  chat row's roles, or a user's per-token runs (`given=`), and a run with blocks refuses a model whose trunk
  reads none. A prediction depth reads blocks beyond its source, so a prefix run refuses `mtp_weight`, and
  blocks need a trunk layer that reads them with no attention chunk, which cuts a block at any origin. A
  prefix run's batch without blocks, a precompiled loader's, takes them at the scoring boundary, its
  documents' places counted over their real tokens across any hole in their validity, as the decoder
  counts them, in the data stage `Blocks` as in the loss; the stage a prefix run installs keeps a
  record's own blocks, as the loss keeps a batch's; `generate(..., prefix=)` refuses a model or a
  prefix the run would; lm-eval's likelihood (`dew.eval.harness`) scores a prefix run's continuation
  through the blocks a server makes of its context.
- MuonClip clips the attention of whatever objective a run trains, or refuses it: a run whose optimizer
  holds a QK-Clip (`dew.optim.clips_qk`, its state a `QKClipState`) asks its objective for the step's
  attention logit maxima (`Step.qk_stats`), so a masked- or block-diffusion run clips as an LM, RL or preference
  run does, and the run refuses a step whose objective returns none, where a decision run trained unclipped
  with no sign of it. `LMObjective`'s, `TokenScorer`'s and the RL objectives' `qk_stats`
  argument is removed: the run asks for them.
- Every run names its validation splits' metrics, `--val-metrics` (`RunConfig.val_metrics`), which only a
  diffusion run held: each metric scores the split it names (`MetricConfig.split`) or every split, so a
  decision run scores accuracy on `val` and the Brier score on `test`. Where it names none, each split
  scores the kind's own (`default_metrics`): a language model's perplexity, a decision run's accuracy,
  calibration error, risk-coverage area and log loss, a JEPA run's probes, an image run's CLIP.
  `DiffusionRunConfig.build_eval_metrics` is `validation_metrics(validates=...)`.
- A run weighs its splits' scores into named summaries, a board's weighted index (`--val-summaries`,
  `Trainer.fit(summaries=)`, `dew.training.evaluation.Summary`): each formed once a step, only where
  the step scored every split the summary weighs, logged as `evaluation/summary/<name>`, a namespace
  no split can take, and ranked by `Best` (`--trainer.best evaluation/summary/<name>`) and `Plateau`.
  A metric's name, like a split's, holds no '/'.
- A language-model run loops a `--pretrained` decoder as a decision run does: `--loop-steps`,
  `--loop-layers`, `--loop-backprop-steps` and `--loop-remat` are both runs' (`DecoderRunConfig`), and
  `looping` is `dew.config.looping`.
- Test-time training over the task loss: a decoder's continuum level (`CausalTransformer(continuum=ContinuumLevel(hidden))`) is stepped in context by the LM loss every `window` tokens of a document (`LMObjective(adaptation=ChunkAdaptation(...))`), Nested Learning's equation 71, each document from the trained start, training through every step.
- A label's cross-entropy derivative in its own logit is `p - 1` while the label holds at most half its row and minus the rest of the row past it (`dew.nn.categorical.label_entry`), for the whole-logits head and the tiled, fused and vocabulary-split heads alike; the rest alone sat two to three times as far from float64 on unconfident rows.
- `UNet2DCondition` stores its time embeddings' two maps flat, as `time_linear_1` and `time_linear_2`
  (and `additional_time_linear_1` and `_2`), where they were `time/in_proj` and `time/out_proj`; a
  published UNet loads as before. An AutoencoderKL's resnets are `dew.nn.blocks.ResidualBlock` called
  without a time embedding, and `dew.nn.autoencoders.vae.FlaxResnetBlock2D` is gone. `dew.nn.engram`
  draws its bucket primes with `sympy.nextprime`, so `sympy` is a dependency.
- A flow transition's density and KL hold at float32's edges: the density is JAX's isotropic
  `multivariate_normal.logpdf`, where `2 pi` times a variance near float32's largest overflowed, and the
  KL is one division of operands in range, the variance doubled where that fits and else the error
  halved, where 2 times such a variance or an error over a variance near float32's least overflowed and
  half an error near its least flushed to zero (a KL of 0 for 0.5); its derivative is each element's
  slope `(mean - reference) / variance` against the tangent, which neither overflows a tangent over a
  variance near float32's least nor flushes a cotangent over one near its largest.
  Schulman's k3 KL estimate is one helper through `expm1`
  (`dew.rl.surrogate.sampled_kl`), which a small log ratio's `exp(d) - 1` rounded away.
- A masked-diffusion row's reveals are its own under RBG keys too (`dew._distributions.counted`, the
  rest of ledger 1669), and TensorBoard histograms are its own `histogram_pb`'s, the plugin's tensor.
- The host CPU classifier is the CI's (tools/armada/host.py), not the library's: `dew._host` is gone.
- `OptimConfig` and `ScheduleSpec` move from `dew.config` to `dew.optim`, beside the optimizers and
  schedules they build; `Wandb` moves to `dew.training` (`dew.training.tracker`), beside the tracker that
  reads it; and
  `record_argument` moves from `dew.data.dataset` to `dew.registry`, beside the records it reads and
  writes. Import each from its new module.
- Every component record is the registry's class record, `{"class", "fields"}`, written by
  `dew.registry.to_record` and its class found by `dew.registry.component`. A component built around
  parameters states its record as `recorded_fields()` (`dew.registry.Recorded`): a condition encoder's
  `to_json` is now `recorded_fields`, and an autoencoder records its module and `record_arguments`, any
  subclass, no registration needed. `InputSpec.to_json`, `Condition.to_json` and `AutoEncoder.to_json`
  give way to `to_record(value, InputSpec)` and the like; `from_json` and `encoders.rebuild` to
  `InputSpec.bound`, `Condition.bound`, `AutoEncoder.bound` and `ConditionEncoder.bound`. A decision
  head records `{"class"}` for `{"name"}`; earlier runs' head and autoencoder records still load.
- The train state moves to `dew.state`, and a variables tree's operations (`Path`, `select`, `freeze`, `thaw`,
  `without`, `part`, `everything`, `under`, `PARAMETER_ROOTS`) from `dew.objectives.base` to `dew.batch`.
  `ModelConfig` moves from `dew.config` to `dew.registry`, the records' one owner; its wrappers are any
  `dew.registry.Wrapper`.
  `dew.coordination` becomes the private `dew._coordination`; a hook calls `dew.distributed` (`agreed`,
  `collective_host`, ...), whose `agreement_patience(seconds)` replaces `AGREEMENT_PATIENCE_SECONDS`.
  `dew.records` becomes the private `dew._records`. Import each name from its new module.
- Data plans are read by version 6 and cache generations by schema 2: a stream's
  shards are named by their files' places, which the same files mounted at
  another path keep, so a streamed cache fill serves there; and arrays are
  fingerprinted by their dtypes' names, so float8, int4 and other types of one
  byte layout no longer collide. A data position saved under plan version 5 is
  refused, and a generation or fill segment of schema 1 is refused as stale:
  fill the cache again.
- An earlier run's record is read through `dew.inference.tasks.earlier_shapes` at `SavedRun.pinned`, the one reader of earlier component shapes (a decision head or layout named by class name alone), carried to 1.0; `Head.from_record` reads an import path only, and `DecideSettings.of` is gone: a decision run's settings read as every task's do (`saved_settings`). An image run's input fields record through the registry.
- `dew.inference.tasks.SavedRun` is the one pinned context every run loader reads (a task's `from_run`, `Pretrained.from_run`, `Adapter.from_run`, `dew.pipeline`, `dew export`): `SavedRun.pinned(directory, step, trust)` replaces `run_record`, and `run.objective` and `run.variables(...)` replace each loader's own lookup and restore. `Pretrained.from_run` reads a run's task through its settings (`saved_settings`) instead of parsing their fields again. `Decide.from_run` and `DewLM.from_run` take `trust` as the other tasks do.
- A block- or masked-diffusion objective over a loaded source takes the source's
  end-of-sequence ids (`Pretrained.eos_token_ids`, or `eos_token_ids=`), and its
  task and saved run (`BlockSettings`, `MaskedSettings`) stop a response there,
  as the source's own task does; they generated past it.
- An LM, DPO, GRPO or PPO objective over a loaded source adds the source's
  end-of-sequence ids to every policy it builds whose sampling names none: its
  previews, task, saved run and the GRPO collector stop there.
- The batch contract moves to `dew.batch` and the mesh's axis names and rules to `dew.mesh`, so the
  data, models, objectives and trainer read them from one module below them all: `Batch`,
  `Variables`, `FROZEN`, `merge`, `VALID_ROWS`, `EXAMPLE_ROWS`, `Coordinates` and its token helpers
  (from `dew.objectives.base` and `dew.nn.inputs`) and `scored_targets` (from
  `dew.objectives.lm.objective`); the axis names, `DEFAULT_RULES`, `axis_rules`, `logical_spec`,
  `row_axes`, `batch_axes` and `LayoutRefused` (from `dew.nn.sharding`). Import them from their
  new modules; the old ones no longer hold them.
- A Hub split's shards are the files `datasets` resolves to it from the repository's listing, by its own
  default patterns (`dew.data.sources.hub.split_files`): `dev` and `valid` are `validation`'s, a sharded
  name's split is its own and a lone file is `train`'s, where a name match missed them. A listing of no
  file gives none. Every Hub call holds tqdm's bar lock first, so streamed sources discovered at once no
  longer delete it under each other's bars.
- An immutable upload's `retries` (`Cache.retry`) re-read only an object it created that reads back
  otherwise; a failed transfer raises after its transport's own retries, not Dew's on top of them.
- A decision run's calibration takes its probabilities through SciPy's `softmax` and fits each
  temperature with SciPy's bounded L-BFGS-B on its inverse, at least 1e-3, in place of a hand-written
  softmax and Newton loop; the grouping, ragged rows and soft targets are as before.
- An S3 store's conditional writes go through s3fs's own call (`call_s3`), as its reads and plain writes
  do, so a profile's server-side encryption (a KMS key, SSE-C) and its bucket's regional client reach
  them; a refused condition is still `PreconditionFailed`.
- On an Ampere GPU, the grouped GEMM's Mosaic launches run two programs a multiprocessor, eight warps as
  cuBLAS's kernels run, each in half its shared memory (`mosaic.Family.programs`, `Tiles.programs`): on an
  A100, 0.73 to 0.89 of one program's time (a product's geomean over 6 MoE and 4 dense rows), and the MoE
  forward runs the template by default, at 0.83 of Triton's time (CONSUMERS3).
- Dew's fused kernels, the delta rules' decay and memory products and the frozen FP8 product take
  their reverse mode through one `jax.experimental.hijax` linear map (`generation.linear_map`)
  instead of `linear_call`, which JAX deprecates in favour of hijax (jax-ml/jax#41782): their
  gradients still run the backward kernels, under a jit, a shard_map, a scan, a remat or a vmap.
  timed against the batch whole a rung up on every backend.
- 8-bit Adam state codes each moment value among the six codes around its estimate, its decade by its
  logarithm, instead of searching the whole map: on an A100, lm-dense's update takes 27.32 ms against
  60.39, its full-remat step 167.9 against 196.3 ms and compiles in 82.3 against 209.8 s, the codes
  the search's (`dew.optim.quantized`).
- `OptimConfig(state_dtype='int8')` stores adam's and adamw's moments blockwise in 8 bits
  (`dew.optim.int8_moments`, bitsandbytes' and torchao's 8-bit Adam): a quarter of float32's state, the
  update computed from the moments dequantized to fp32. On an A100, lm-dense's full-remat step peaks at
  5.88 GB against fp32 state's 8.09 and takes 196.3 ms against 151.7 (`tools/benchmark_kernels.py
  step --state-dtype int8`). bf16 and 8-bit Adam share one leafwise transform, and an 8-bit moment's
  codes and scales are placed by their parameters' axes.
- `Trainer.fit(examples=N)` and `--trainer.examples N` bound a run to the chain's
  first N records, counted before packing and each read once, its steps (and so
  its schedule) the ones the data plan counts for them. `Pause(fraction)`, as
  `stop=` or `--trainer.stop.fraction`, ends a run at that fraction of its
  budget, to resume as one that never paused. A training stream that runs out
  ends the run with its final checkpoint, on every process at the same step,
  instead of raising `StopIteration`.
- A JEPA run's target momentum ramps over its optimizer updates, the steps
  over its accumulation, where it ramped over its steps; its `--lora` adapts
  the encoder, which the run used to record and ignore. An LM run bounded by
  `--trainer.tokens` alone trains over data with no epoch length.
- `Plateau` counts an improvement as Flax's `EarlyStopping` does, which now runs its count: the best less the value must exceed `min_delta`. Its own test, the value below the best less `min_delta`, rounds that bound, so a best of 1 and a value of 1 - 2**-24 under a `min_delta` of 2**-24 - 2**-60 counted no improvement.
- A row drawn under its own key (text sampling's draw, masked diffusion's reveal) draws the same whatever rows it is drawn beside with an RBG key implementation (`rbg`, `unsafe_rbg`) too: `vmap` drew every row from the first key's stream, so each row key is made counter-based first, a key at a time. Threefry keys draw as before.
- A checkpoint ranking's best steps are Orbax's `BestN` over the steps it scored, and TensorBoard's text summaries are its own `text_pb`'s, each the same as before.
- A confident target's loss gradient is the rest of its row's probability summed directly, as arXiv:2610.31642's eq. 7 takes it, through every chunked head (the tiled, whole, fused and vocabulary-split heads) and the whole-logits loss (`logits_cross_entropy`). Each took the target's entry as its share less one, which rounds to 0 once the share rounds to 1, so the row's gradient stopped summing to zero by the rest mass, about 2e-9 at a margin of 20 and 4e-18 at 40. The forward pass reduces one more operand per row for it, and the loss values are unchanged.
- An autoencoder's latent normalization is one traced map, `dew.nn.autoencoders.LatentAffine`, which
  `AutoEncoder.encode` and `decode` apply through one hook, `latent_affine(params, dtype)`: a configured
  autoencoder's comes from its `LatentNormalization` (`affine`), a tuned REPA-E run's from its running
  statistics. `LatentNormalization.normalized`/`restored` and `TunedAutoEncoder.running_normalization` are
  gone: `latent_affine(...).normalized`/`restored` replace them.
- Two optimizers from Nested Learning (arXiv 2512.24695) as Optax transforms: `dew.optim.scale_by_m3`, M3's
  Muon over Adam's second moment with a slow momentum gathered once per chunk, and
  `dew.optim.delta_gradient_descent`, the step to eq. 56's minimizer given each kernel's input. M3
  orthogonalizes through optax's own Muon iteration (`optax.contrib.scale_by_muon` with no momentum).
- A filtered or packed read resumes on any number of readers once it is prepared: publish its rows (and
  a terminal pack's plan) as a generation with `dew data publish` and read it by index, and a new run
  lowers to the global order. A per-share read refused on another topology now says so.
- `dew.nn.attention.scaled_dot_product_attention(..., dropout_rate=..., dropout_rng=...)` drops attention
  weights on the selector's route (`generation.Route`): the reference path, or the attention template where
  it is named (`implementation='template'` or `generation.chosen(attention='template')`) and its plain-JAX
  mainloop runs the call: off a GPU, or on one before sm80. On an sm80 or later GPU the template's mainloops
  (the frozen Triton one and Mosaic's, whose weights hook comes next) take no dropout, so a dropping call
  takes the reference path there and a named template refuses it. The draw is the reference's mask, one hash
  of the call's seed and each weight's global batch row, query head, query and key
  (`dew.nn.kernels.templates.attention.Dropout`). A dropping call on a sharded sequence axis, or on an
  explicit fused kernel, is refused.
- A causal attention kind may read blocks whole: `AttentionMixer(bidirectional_blocks=True)` lets
  each token of a block (`block_groups=`, `AttentionMetadata.block_groups`, `[B, S]`, -1 outside
  any) see its whole block, whatever its window, as transformers' `block_sequence_ids` does, while
  `bidirectional_images` keeps Gemma's images, read whole within the window. A kind may read both,
  and every other kind stays causal. A cached call reads the groups of its own tokens, so no cache
  keeps them, and a layer that shares another's keys and values reads them too.
- `scaled_dot_product_attention(block_groups=, image_groups=)` reads blocks and images as the
  attention template's key spans, one interval a query, so an A100 runs a block or image layer on the
  template's fused kernels rather than xla's `[B, 1, S, S]` mask (268 MB a row a layer at 16k
  tokens), where it measured faster at every length; every other path takes the mask the spans mean. A window counts a call's places, padding
  inside a row skipped, in the spans too.
- `scaled_dot_product_attention(key_valid=, places=)` reads a call's real keys and the places its
  window counts as the template's spans, the invalid keys hidden as padding's document id hides
  them, so a row with padding inside it, a decoder's padded batch or a packed batch with holes, runs
  fused on a GPU rather than on xla's `[B, 1, S, S]` mask. Local attention's short windows and
  DeepSeek V4's window mask read the same spans.
- `dew.nn.attention.scaled_dot_product_attention(..., implementation='template')`
  runs the attention template's route
  (`dew.nn.kernels.templates.attention_route.attend`): causality, windows,
  documents, key lengths and starts, a softcap and sinks, differentiable in the
  query, key, value and sinks. It runs the Triton and Mosaic GPU mainloops on a
  GPU and the plain-JAX one elsewhere, per shard on a mesh. No target prefers it
  yet, so a call takes it only when it names it, or
  `generation.chosen(attention='template')` does.
- `dew.nn.moe.expert_projection` with `'pallas'` or `'auto'` runs its grouped
  matmuls through Dew's GEMM template and differentiates at every order:
  forward mode and higher-order derivatives no longer need `'xla'`. The old
  first-order-only path, `dew.nn.kernels.grouped_projection`, and
  `dew.nn.moe.grouped_matmul_kernel` are removed.
- The grouped GEMM's kernel gradient on Hopper streams its operand stages
  across a persistent tile loop, so the next tile's loads overlap this one's
  stores; it runs as fast as CUTLASS's grouped kernel gradient at the MoE
  shapes measured. A fused RMS norm's Mosaic GPU forward now lowers on Hopper.
- A causal attention kind may read blocks whole: `AttentionMixer(bidirectional_blocks=True)` lets
  each token of a block (`block_groups=`, `AttentionMetadata.block_groups`, `[B, S]`, -1 outside
  any) see its whole block, whatever its window, as transformers' `block_sequence_ids` does, while
  `bidirectional_images` keeps Gemma's images, read whole within the window. A kind may read both,
  and every other kind stays causal. A cached call reads the groups of its own tokens, so no cache
  keeps them, and a layer that shares another's keys and values reads them too.
- `dew.nn.categorical.cross_entropy` and `kl_divergence` differentiate by Barron,
  Gnanapragasam and Tschannen's fix (arXiv:2610.31642): a label whose margin
  rounds Optax's `p - 1` to 0 keeps its derivative, each row's derivative sums to
  zero, and a divergence from logits equal to its reference has derivative
  exactly zero. Their values are unchanged.
- A joint decision row's user turn is composed of segments, `JointLayout.segments`, a tuple of
  `Text`, `Media`, `State` and `Schema` in the order the row writes them: the default is the Laya
  joint release's turn, and another writes the schema before the state, or text of its own
  between the parts. A run records its layout and head by import path through `dew.registry`,
  so a layout or head of a package the run trusts reloads; a record of an earlier run, which
  names its class alone, reloads as before. `dew.decision.HEADS`, the closed table of heads a
  run could record, is removed.
- A joint row may read its schema as its context, `Schema(stream="context")`
  (`DecisionRunConfig.segments`): the backbone reads the schema in a pass of its own, with its own
  weights, its cross-attention layers read that pass beside the row, and the joint head pools the
  questions and options from it; the pass counts in `train/flops`.
- On a CPU, every float32 product a Dew model forms (the dot family, a bias's
  gradient, attention's reference path, which a CPU's attention now takes in
  every dtype) sums in float64 and rounds once (`dew.nn.precision.accumulated`),
  rather than XLA:CPU's float32 sum, whose order its shape and release choose.
  A CPU forward costs about 1.6 times, a training step 1.4 to 1.9 times;
  GPU and TPU programs are unchanged, and convolutions keep their float32 sum.
  `jax.default_matmul_precision("F32_F32_F32")` takes the float32 sum back.
- A run's W&B display name is its own, `Wandb.name` (`--trainer.wandb.name`), apart from the
  name its checkpoints are kept under; it shows the run's name where none is given.
- `Checkpoints.committed()` lists a run's committed steps at each call without opening or writing
  its store, so a process beside the one that trains (an evaluation worker) reads each step as it
  commits; the checkpoints guide shows the worker's loop.
- `dew.sampling.sample`'s `record` reads each step's clean prediction too,
  `record(x, state, denoised)`; a recorder written for two arguments takes a
  third.
- JEPA's `normalize_targets` is Flax's `LayerNorm` with no affine and exact
  variance. Its statistics are at least float32, as I-JEPA's `F.layer_norm`'s
  are, so a bfloat16 run's targets round once, and its epsilon is I-JEPA's,
  PyTorch's default 1e-5, where it was 1e-6.
- `Decide.systemone` takes a list of request bodies and answers each as it
  would alone, their rows scored together, a refused body's `ValueError` in its
  place. `dew.inference.ScoringServer` serves a task answered by one forward
  pass a batch (`Decide.scoring`), and `dew.inference.Engine` serves it and
  generation's `Server` from one thread; `examples/serve_decisions.py` answers
  concurrent requests in batches (`--batch-tokens`, `--batch-rows`) through it.
- `OptimConfig.learning_rate` is the learning rate, a number or a schedule's
  record, in place of the former `learning_rate` and `schedule` fields; on the
  command line it is one value, `--optim.learning-rate 3e-4` or a schedule's
  JSON record. A `ParamGroup`'s scale and shape of it is its `learning_rate`.
  The schedules name their rates as optax does: `peak_value`, `init_value` and
  `end_value` in place of `peak`, `init` and `end` (`Cosine`, `Power` and its
  `PowerTail`, `Linear`, `OneCycle`, `Exponential`), so a run record or a flag
  that names the old fields no longer reads.
- Module moves, each name at one path: the run configurations are
  `dew.config.lm.LMRunConfig`, `dew.config.jepa.JepaRunConfig` and
  `dew.config.diffusion.DiffusionRunConfig` (with `FlowRolloutConfig`); the
  condition records `TextCondition` and `AudioCondition` are `dew.inputs`';
  `PretrainedAutoencoder` is `dew.nn.autoencoders.pretrained`'s; the optimizers
  and schedules are `dew.optim`; the device facts and CUDA builds are
  `dew.devices` and `dew.builds`. A run's record names its run class by its
  alias (`"class": "diffusion"`, `dew.registry.runs`), so it reads back wherever
  the class moves; a run.json written before this names the old import path and
  no longer loads. A distillation's teacher run is the run config's
  `--teacher-run`, and the objectives take the loaded teacher
  (`teacher_variables=`, and guidance distillation's `teacher=`).
- A diffusion schedule's division of a state by a rate (`divided`: epsilon from a clean
  prediction, the clean sample from epsilon, a sigma solver's derivative) is IEEE's correctly
  rounded quotient whatever the backend's division flags, through the one correctly rounded
  divide the quantizers use (`dew.nn.precision.correctly_rounded_divide`, moved from
  `dew.nn.fake_quant`); a bfloat16 or float16 state's is the float32 quotient rounded to its
  dtype, as PyTorch's opmath gives it.
- `train/flops`, a step's analytical training work, is logged on every device,
  CPU and TPU included; `train/mfu` still needs a device with a known peak.
- `dew.figures` draws SVG figures for notebooks and docs. Their colors follow
  the page's light or dark theme (dewml.dev, Colab, JupyterLab, VS Code, and
  the system setting elsewhere), and their animations are CSS, so they play
  without script. `curve`, `bars`, `heatmap` and `tokens` draw charts from
  arrays; the tutorials use them for the figures their runs make.
- `train/mfu` now measures analytical model FLOPs over real row/segment lengths,
  rather than HLO model FLOPs. Old and new MFU values are not directly comparable;
  the old metric is `train/hlo_flops_util`, and hardware/remat work stays `train/hfu`.
  `train/tokens` counts real tokens per attempted microbatch and `train/tokens_per_s`
  reports their interval rate, independently of gradient accumulation.
- A `BlockDenoiser`'s call and `encode` take `positions`: block generation
  refines and commits each canvas at the logical positions that continue its
  prompt's, as text generation continues them.
- Data is one API, the chain: a store piped through the presets and steps
  (`dew.data.presets`), compiled by `dew.data.compile.compile`, and recorded in
  run.json as written (`dew.data.records`). `dew.config.data` (its recipes,
  `loader` and `Augment`) and `dew.data.load` are removed; a run config's
  `data=` is a chain, and `--set data.source.url=...` points it at another
  store. docs/design/data.md lists what each recipe chose and the chain that
  states it. A token store is a committed export (`dew data export
  --tokenizer`), one split each; a `train.bin`/`meta.json` directory is
  exported once. Every preset takes `batch=None`, and `prompts`,
  `preferences` and `canvas` take `cache=`.
- A committed export is named by what it holds, not where its writer put its
  shards, so hosts that each export the same rows read one store. A data
  position saved over a committed export before is refused as its source
  changed, and a cache or generation over one fills again.
- A holdout written before a published generation picks the inputs it picks
  without the cache: the generation stands in for the inputs each part keeps,
  by hash (by a field the cached step drops too) or by records, over missing
  rows and steps that drop or expand them. A records holdout over a
  generation a stream filled is served where the store states that its stream
  reads its records in index order (in-memory, token, TFDS, PyTorch, Grain
  and Arrow datasets, generations), and refused otherwise: publish those from
  a memory read, or an indexed one (`provision=True`). A step that reads its
  record's index there is refused, naming `Cache(url)`. A holdout part is named by
  what it selects of its source's identity, so selections stacked on one
  another stay apart; a data position saved over a holdout part before is
  refused as its source changed, and a generation published from one no
  longer stands in for it, where a `Cache(url)` over it fills again.
- A mixture reads its corpora by Grain's weighted selection and counts its
  epoch by it: until every corpus has come round once where the order reads
  on past the mix, and at its first corpus's end where a mix of corpora read
  once ends. Corpora that recur across phases continue where that selection
  left each, which reads other records after a phase switch for weights whose
  scaling Grain truncates (1, 10 and 15), so a data position saved by an
  earlier Dew is refused (data plan version 5).
- An epoch's steps count the step that reads its last records short of a
  batch where the order reads on into the next epoch (a training order that
  repeats for ever) or keeps its short last batch (`Loader.tail`): 39 windows
  in batches of 8 are 5 steps an epoch, not 4, so a run counted in epochs
  reads every record of each. An order that ends and drops its short last
  batch counts as before. A part of a mixture cut by a slice or a limit comes
  round once its cut records are read, and a packing's or token windows'
  facts keep none of the counts of the documents in them.
- `dew.data` and `dew.data.sources` export `from_torch`, `from_grain`,
  `from_hf` and `from_iter`, not the `Torch`, `Grain`, `HF` and `Iterated`
  classes they make, which a recorded chain still names by their modules. A
  Hugging Face stream saves its position through the iterator bridge every
  resumable iterator does, and a data position saved over one before is
  refused.
- A storage profile whose base is this host's disk (`file` or `local`) is
  that disk: an export commits to it, and ArrayRecord shards, offset indexes
  and Arrow files read there by their own readers.
- A text file is indexed by its lines' bytes, so a line that is not UTF-8 is
  refused when it is read, not when the file is provisioned.
- A packing plan a generation publishes is named by the digest a plan held
  in memory is (`dew.data.plan.fingerprint`). A generation published before
  keeps the name it stored, and a data position saved over it resumes; one
  published again from the same documents is named anew, and a position saved
  over the one before refuses it as its order changed.

## 0.1.0

The first release on PyPI, as `dewml`: `pip install dewml` for the CPU, with
the `cuda12`, `cuda13` and `tpu` extras for accelerators, on Python 3.12 or
newer.

- Training: one `Trainer` for every objective, on one device or a mesh
  (data, FSDP, tensor, sequence, expert and pipeline axes), with data and
  FSDP across hosts, gradient accumulation, EMA, checkpoints that resume the
  data position, time- or step-based checkpointing, validation over named
  splits each with its own metrics and cadence, LoRA, and quantized
  training.
- Diffusion: DiT, MMDiT, UNet and video backbones; flow matching, EDM and
  other processes; classifier-free guidance, CFG++, APG and autoguidance;
  few-step distillation (rCM, LADD, MeanFlow, shortcut models, guidance
  distillation); REPA and REPA-E.
- Language models: next-token training, masked and block diffusion language
  models, packed sequences, multi-token prediction, and Hugging Face decoders
  loaded into Dew's own modules.
- Post-training: GRPO, PPO, DPO, Flow-GRPO for diffusion models, and
  multi-turn tool episodes.
- Representation learning: image and video JEPA with linear and kNN probes.
- Decision models: classification heads on pretrained backbones with
  calibration and serving.
- Data: `dew.data.load` for Hugging Face text and image datasets and TFDS
  builders, with Grain and PyTorch datasets plugged in directly.
- Inference and serving: `dew.pipeline`, which loads a run, a source
  checkpoint or a Hub repository holding either as its task; samplers and
  solvers; a continuous-batching text server over a paged cache; and clients
  for Ollama and OpenAI-compatible servers.
- Interop: safetensors, GGUF and single-file diffusion checkpoints, export
  back to the source layout, and publishing to the Hugging Face Hub.
- The `dew` command trains a run from a Python file or its `run.json`,
  tokenizes a text corpus, exports a run to its family's published layout,
  starts a program on every accelerator of a cluster as one process pool
  (`dew launch`), and creates and reaches Cloud TPUs (`dew tpu`).
