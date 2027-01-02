# Performance

This page shows how to find out where a training step's time goes, what the speed numbers in a run's log mean, and which settings to change first. It ends with step times measured on multi-GPU nodes.

## Profile a run

`dew profile` trains a run for 20 warm-up steps, traces the next 10 and prints where their time went:

```bash
dew profile run.json
```

`run.json` is the record a run writes beside its checkpoints; a Python file that builds a `RunConfig` works too. `--warmup` and `--steps` change the window, and `--out` names the directory. The report is also saved as `report.json`, beside XProf's own reports, which need the `profile` extra. It gives, for each step:

- the step time, the time waiting for input and the first compile;
- the device's time in compute, in communication and idle;
- over several devices, what the step exchanges: each kind of collective, its bytes, and how many of them the compile schedules beside compute;
- MFU and tokens per second;
- the kernel each operation ran;
- the three largest losses, which is where to start.

Every run also traces two of its own steps soon after its first compile, and keeps the trace with its records. `run_profile=None` in `TrainerConfig` turns that off. To trace a `Trainer` you build yourself, pass it a `ProfileWindow`, or wrap any code in `dew.Profiler`.

## Read the numbers in the log

| Metric | Meaning |
|---|---|
| `train/step_time_ms` | Time per step since the last log line, without compilation. |
| `train/data_wait_ms` | Time a step waited for its batch. |
| `train/tokens_per_s` | Targets the loss scored per second. Use it to compare runs of one model. |
| `train/mfu` | Model FLOPs utilization: the model's own work over the step time and the mesh's peak bf16 FLOP/s. |
| `train/hfu` | Hardware FLOPs utilization: the compiled step's FLOPs over the same peak, recomputed work included. |
| `train/real_token_share` | The share of token slots that hold real tokens instead of padding. |

`train/mfu` counts the forward and backward passes on real tokens. Dew computes it from the model's configuration, with causal attention counted at half. It leaves out padding, rematerialization and the optimizer. An optimizer that multiplies matrices, such as Muon, reports its own work as `train/update_mfu`. A frozen weight, as in a LoRA run, counts for its forward and its input gradient only. When a step runs a kernel or a loop whose work XLA cannot count exactly, the log names `train/hfu` as a bound, for example `train/hfu_lower_bound`.

## What to change first

- If the step waits for input, give the data chain more workers with `.workers(n)`, or cache its slow steps ([Training data](../concepts/data.md)).
- If tokens per second are low but MFU looks normal, check `train/real_token_share`. Packing (`presets.lm` packs by default) removes padding.
- If the step recomputes activations, it gives up speed for memory. A smaller batch with `accumulation=n`, or a lighter `remat` policy, recomputes less ([Rematerialization](../concepts/distributed.md#rematerialization)).
- If communication dominates, compare mesh shapes. In the runs below, FSDP alone reached a higher MFU than FSDP with a tensor axis.
- If one kernel dominates, look at its route in the report. `dew.kernels.use(attention="xla")` runs a block with another kernel, so you can time the two against each other.
- If every start is slow, check that the compilation cache is on and in a directory that survives restarts ([Compilation cache](../installation.md#compilation-cache)).

Time a change with the same data, shapes and hardware on both sides, and leave out the first steps, which compile.

## Memory planning, layer-wise backward updates, and exact pooling

Training large models near peak HBM capacity usually forces trial-and-error tuning of microbatch sizes, activation checkpointing policies, and optimizer sharding. Dew automates memory fitting inside `OuterProgram` and pairs it with layer-wise backward updates and exact multi-microbatch loss normalization.

### Automatic memory-planner rung ladder (`FitSearch`)

When a training `Transaction` compiles for a new batch shape, `FitSearch` (`dew.training.planning`, `dew.training.ladder`) searches for the fastest configuration that fits device HBM without spilling registers:

1. **Microbatch splitting before recomputation (`splits`):** shrinking per-microbatch rows cuts activation memory linearly without adding forward recomputation FLOPs, while keeping the global batch size constant via gradient accumulation. `FitSearch` therefore tests legal microbatch splits that divide cleanly across the mesh's row shards before activating activation checkpointing.
2. **Structured `Rung` ladder:** if microbatch splitting alone still exceeds HBM, `FitSearch` walks a ranked ladder of `Rung` knobs:
   - **Selective `Residual` checkpoints:** saves only expensive, low-byte tensors rather than recomputing entire blocks (`NORMED`, `ATTENTION_KEPT`, `SCAN`, `GATED_PRODUCT`, `MX_CODES`).
   - **Vocabulary head tiling (`head_tile`):** tiles the `[B, S, V]` logit projection and cross-entropy backward pass across chunks so large vocabularies never materialize full `[B, S, V]` logits in HBM.
   - **Weight gathering and pipelining (`gathered`, `loop_gathered`, `pipelined`):** switches between gathering FSDP weights per layer vs per scan pass and enabling overlapped pipeline schedules.
3. **Cold forecasts and miss-driven jumps (`priced`, `predicted_short`):** rather than linearly compiling every rung one by one, `FitSearch` forecasts each rung's live-set byte savings from the traced `LiveProfile`. When XLA reports a concrete byte shortfall on a failing rung (`Shortfall`), `predicted_short` jumps straight over every intervening rung whose forecast cannot cover the deficit, typically landing on the winning rung on the second compile.
4. **Compile-time ELF spill rejection (`spill_record`):** even if an XLA executable fits in HBM, register spilling inside a compiled kernel can silently tank MFU. `OuterProgram` inspects the compiled ELF cubin's local-memory spill bytes before the first step launches and rejects spilling candidates as a planning miss.

### Layer-wise backward updates (`in_backward`)

Standard reverse-mode autodiff materializes a full-stack gradient tree `grads` (equal in size to all trainable parameters) before calling `optax.apply_updates`, holding weights, optimizer moments, and the entire gradient buffer simultaneously in HBM.

`dew.nn.in_backward` eliminates the full-stack gradient buffer for scanned decoder stacks on eligible leaf-local single-microbatch updates (`consumed_where_made` and `leaf_local` in `dew.training.transaction`: device-resident state, no dynamic loss scaling or `frozen` split, and an optimizer whose update reads each gradient leaf independently without cross-leaf reductions) by wrapping `scanned_run` in a custom VJP:

1. During the forward scan, layers run identically to a standard scanned stack.
2. During the reverse scan (walking top-down from layer $L - 1$ to $0$), as soon as layer $l$'s parameter gradients $g_l$ finish computing, the custom VJP immediately invokes the optimizer transform on layer $l$ alone, updates layer $l$'s weights, `MASTERS`, and optimizer `MOMENTS` in place, and drops $g_l$ before stepping to layer $l - 1$.
3. Global gradient-norm monitoring stays exact inside `in_backward` without keeping $g_0 \dots g_{L-1}$ alive: each layer records its scalar squared norm and non-finite flag into an `[L]` `NORMS` summary array. Global gradient clipping (such as `OptimConfig(clip=1.0)`) depends on the global norm across every leaf before any parameter can update, so `leaf_local` returns `False`, the step falls off leaf-local `in_backward`, and full-stack gradients are retained until the commit step.

For eligible leaf-local updates, peak HBM drops by nearly a full parameter copy on deep decoders while keeping the exact same single-layer weight updates.

![Left, a fit ladder: the first compile misses the device's memory and the search jumps to in_backward, the first rung forecast to fit. Right, memory through a backward pass: standard autodiff holds every layer's gradient until the update, in_backward updates and frees each in turn.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/perf-fitsearch-inbackward.svg)

### Single-pass exact loss and moment pooling (`Ratio`, `Weighted`, `Moments`)

In packed document training or multi-objective batches, different microbatches and devices hold different counts of real (non-padding, non-prompt) target tokens. Computing each microbatch's mean loss $\bar{\ell}_m = \text{total}_m / \text{mass}_m$ and averaging $\frac{1}{M}\sum_m \bar{\ell}_m$ silently overweights sparse microbatches and skews the gradient relative to an unsplit global batch.

Dew objectives (`dew.objectives.base`) prevent this bias structurally through three `Pooled` types:

- **`Ratio(total, mass)`:** carries numerator `total` and denominator `stop_gradient(mass)` separately across microbatches and mesh axes, summing both (`sum(total)` and `sum(mass)`) and performing exactly one division at the end:

$$\mathcal{L} = \frac{\sum_{m=1}^{M} \text{total}_m}{\sum_{m=1}^{M} \operatorname{stop\_gradient}(\text{mass}_m)}$$

  Gradients are identical to running the entire global batch in one pass regardless of how microbatches or devices partition the tokens.
- **`Weighted(terms, weights)`:** combines heterogeneous objective terms (for example main cross-entropy over real tokens, MTP losses over shifted depths, per-sequence router auxiliary losses over rows, and global z-losses) where each term carries its own `Ratio` mass, normalizing every term by its exact global mass in a single backward pass.
- **`Moments` (`joined_moments`):** merges running means, variances, and covariances across uneven shards or accumulation windows via the numerically stable Chan-Golub-LeVeque pairwise update:

$$n_{AB} = n_A + n_B, \qquad \delta = \mu_B - \mu_A, \qquad \mu_{AB} = \mu_A + \delta\,\frac{n_B}{n_{AB}}, \qquad M_{2,AB} = M_{2,A} + M_{2,B} + \delta^2\,\frac{n_A n_B}{n_{AB}}$$

![Micro-batches of 120 and 40 real tokens with mean losses 2.0 and 4.0. The mean of means is 3.0 and weighs a token of the second three times one of the first; Ratio pools totals and masses, 400 over 160, for 2.5, the whole batch's mean.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/perf-ratio-weighted.svg)

## XLA flags

`import dew` sets a few XLA flags before JAX starts its backend, unless `XLA_FLAGS` already names them. The main one is `--xla_allow_excess_precision=false`, which keeps every bf16 rounding the program states, so that one device and several compute the same forward. Import Dew before JAX so the flags take effect.

`TrainerConfig.xla_flags` adds flags of your own. XLA reads its flags once, when its library loads, and `dew train` restarts itself with them set if needed. In a script or notebook, set `XLA_FLAGS` before Python starts.

## Benchmark a step

`tools/benchmark_step.py`, in the repository, times complete training steps of Dew's architectures:

```bash
python tools/benchmark_step.py --preset small --architectures simple_dit --json-out bench.json
```

It reports milliseconds per step, percentiles, FLOPs, utilization, peak memory and compile time.

## Training Qwen3-8B on several GPUs

These runs trained Qwen3-8B's configuration (8.19B parameters) from random weights on rows of 4,096 random tokens, in bf16 with Adam. MFU is over the GPUs' summed bf16 peak, 312 TFLOP/s for an A100 and 989 for an H100.

| GPUs | Mesh | Batch | ms per step | Tokens/s | MFU | Peak memory per GPU |
|---|---|---|---:|---:|---:|---:|
| 8 × A100 40GB | FSDP 8 | 8 × 4096 | 1152.3 | 28,438 | 55.9% | 36.1 GiB |
| 8 × A100 40GB | FSDP 4 × tensor 2 | 4 × 4096 | 630.5 | 25,984 | 51.0% | 30.4 GiB |
| 4 × H100 80GB | FSDP 4 | 4 × 4096 | 391.3 | 41,873 | 51.9% | 60.6 GiB |
| 4 × H100 80GB | FSDP 2 × tensor 2 | 2 × 4096 | 253.4 | 32,329 | 40.1% | 46.1 GiB |

## Recurrence kernels

Device time of Dew's recurrence templates against the kernels they replace, on the same operands, in bf16 on one row of 4,096 tokens unless the shape says otherwise:

| Operation | GPU | Shape | Dew | Reference |
|---|---|---|---:|---:|
| Mamba-1 selective scan, forward | H100 | 8 × 2048 × 5120 | 0.742 ms | mamba_ssm 1.311 ms |
| Mamba-1 selective scan, forward | A100 | 8 × 2048 × 5120 | 1.389 ms | mamba_ssm 2.970 ms |
| Kimi delta attention, forward | A100 | Kimi Linear, 32 heads of 128 | 5.06 ms | fla 8.81 ms |
| Kimi delta attention, forward and gradient | A100 | Kimi Linear, 32 heads of 128 | 11.12 ms | fla 15.92 ms |
| Gated DeltaNet, forward | H100 | Qwen3.5-27B | 0.364 ms | fla 0.514 ms |
| Gated DeltaNet, forward and gradient | H100 | Qwen3.5-27B | 2.46 ms | fla 3.12 ms |

## Measurement records

The repository keeps the full records, with revisions, settings and commands: [performance measurements](../performance.md) for kernels, serving, XLA options and memory, and [step benchmarks](../benchmarks.md) for each architecture on one RTX 4080.
