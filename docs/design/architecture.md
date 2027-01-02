# How Dew works

Dew is a JAX and Flax library for training and serving language models, diffusion models, diffusion language models, decision models, JEPA encoders, and RL agents on one device or a multi-device mesh of GPUs or Cloud TPUs. You write standard Flax models, `Objective` definitions, and Grain-backed `Dataset` pipelines in Python. Beneath that API, Dew manages distributed sharding, automatic memory planning, compilation caching, native GPU kernel compilation through [Rime](https://rime.dewml.dev), continuous-batching serving, and lossless bit-plane checkpoints.

This page traces a run end to end through Dew's architecture and links out to each subsystem's deep dive.

<!-- ILLUSTRATION: End-to-End Dew System Architecture - Full-stack vertical diagram from User Python (Flax / dew.nn model, Objective, Grain Dataset, Trainer / RunConfig) -> Single OuterProgram Compile Seam + FitSearch Memory-Planner Rung Ladder -> Rime Stage 5 (librime_xla.so inside XLA:GPU) & Stage 6 (rime_cuda PJRT monolithic CUDA graphs) -> Continuous-Batching Server & PlaneCodec Checkpoints. -->

## 1. User layer: models, objectives, data, and `Trainer`

A Dew training run composes four orthogonal objects ([Key concepts](../key-concepts.md)):

```python
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew import Trainer
from dew.data import Memory
from dew.objectives.base import Aux, Objective


class Regression(Objective):
    def __init__(self, model):
        self.model = model

    def init(self, key, variables=None):
        return self.model.init(key, jnp.zeros((1, 1), dtype=jnp.float32))

    def loss(self, variables, batch, step):
        prediction = self.model.apply(variables, batch["x"])
        errors = (prediction - batch["y"]) ** 2
        loss = self.row_mean(errors, batch)
        mse, _ = loss.mean()
        return loss, Aux(metrics={"mse": mse})


x = np.linspace(-1, 1, 32, dtype=np.float32).reshape(32, 1)
data = Memory({"x": x, "y": 2 * x + 1}).shuffle(seed=0).repeat().batch(32)
trainer = Trainer(Regression(nn.Dense(1)), optax.sgd(0.1), key=jax.random.key(0))
state = trainer.fit(data, steps=100, log_every=50)
```

- **Models (`dew.nn` or plain Flax):** a model is a `flax.linen.Module`. Built-in backbones (`CausalTransformer`, `MultimodalTransformer`, DiT/MMDiT/Flux/Wan denoisers, JEPA encoders, world models) compose shared attention, MoE, linear-recurrence, normalization, and hyper-connection modules.
  - See [Language models](../concepts/language_models.md), [Mixture of experts](../concepts/moe.md), [Diffusion](../concepts/diffusion.md), [Diffusion language models](../concepts/diffusion_language_models.md), [Decision models](../guides/decision-models.md), and [JEPA](../guides/representation-learning.md).
- **Objectives (`dew.objectives`):** own variable initialization, loss math, evaluation metrics, and optional EMA copies (`LMObjective`, `DiffusionObjective`, `MaskedDiffusionObjective`, `BlockDiffusionObjective`, `DPOObjective`, `GRPOObjective`, `PPOObjective`). Objectives return `Ratio` or `Weighted(Ratio)` trees so variable real-token counts across packed microbatches and devices normalize accurately in one pass without skewing gradients ([Custom objectives](../concepts/objectives.md), [Post-training](../concepts/post_training.md)).
- **Data (`dew.data`):** deterministic, checkpointable Grain pipelines over local files, indexed token stores (`TokenFiles`), Hugging Face datasets, and TFDS, with document packing (`presets.lm`) that attaches aligned `Coordinates` (`segments`, `positions`, `real` validity) and `Forks` prefix trees ([Training data](../concepts/data.md)).
- **Trainer and `RunConfig`:** `Trainer.fit` places parameters onto a `MeshSpec` via `Layout` rules (`dew.mesh.DEFAULT_RULES`), compiles one training `Transaction` (`jax.vjp` of the loss + optimizer update + EMA), and manages checkpoints, telemetry, evaluation, and preemption recovery. `RunConfig` (`dew train run.json`) captures the entire run declaratively and feeds the exact same `Trainer.fit` path ([Distributed training](../concepts/distributed.md), [Recipes](../recipes.md)).

## 2. Single compile seam (`OuterProgram`) and automatic memory planning

Every compiled computation in Dew (training steps, evaluation passes, generation prefill/decode steps, RL rollouts) passes through one compile boundary: **`OuterProgram`** (`options.program` for process-cached functions, `owned_program` for trainer-bound closures).

When `Trainer.fit` encounters a batch shape for the first time:

1. **Trace once with autodiff:** `jax.jit` traces the forward and reverse-mode backward pass (`Transaction`) into StableHLO, where `dew.nn` layers emit typed `rime.*` composites alongside standard JAX/XLA operations.
2. **Automatic memory-planner rung ladder (`FitSearch`):** instead of crashing on OOM or forcing users to hand-tune microbatches and rematerialization flags, `FitSearch` walks a structured ladder of `Rung` configurations (splitting microbatches before adding recomputation, stepping through selective `Residual` checkpoints, head tiling, `in_backward` layer-wise parameter updates that eliminate full-stack gradient buffers, and weight-gathering options). Cold forecasts and miss-driven jumps land on a fitting rung in minimal compiles ([Performance](../guides/performance.md)).
3. **Compile-time binary inspection:** the compile seam inspects compiled binaries for register counts and local-memory spills; if a candidate configuration spills, `OuterProgram` rejects it and steps to the next clean configuration before the step ever executes.
4. **Persistent compilation and export cache:** compiled executables, traced `jax.export` artifacts, and ahead-of-time compiled steps (`compile_ahead`) persist across restarts keyed by canonical computation, device model, and `jaxlib` build ([Installation](../installation.md#compilation-cache)).

<!-- ILLUSTRATION: OuterProgram Compile Seam, FitSearch Memory-Planner Ladder, and Binary Spill Feedback - Flow diagram showing jax.jit tracing a Transaction into StableHLO, FitSearch walking microbatch splits and selective remat / in_backward rungs via XLA memory analysis, ELF binary spill inspection rejecting bad configs before launch, and persistent compilation cache reuse across restarts. -->

## 3. Native GPU compilation and algebra engine ([Rime](https://rime.dewml.dev))

Nothing in user Python code mentions CUDA, PTX, tile sizes, or shared-memory swizzles. Below `dew.nn`, Dew lowers matrix multiplications, MoE grouped projections, FlashAttention, QSA sparse attention, linear recurrences (GDN, KDA, Mamba), norms, SwiGLU, and fused row ops into **Rime**, a GPU tensor compiler written in `#![forbid(unsafe_code)]` Rust with Charon/Aeneas Lean 4 proofs on the compiler core and Verus SMT proofs on the FFI and runtime boundaries.

Four capabilities inside Rime work together beneath Dew (explained in full in [Compiler, algebra, and Rime](../concepts/compiler-engine.md)):

- **Typed e-graph saturation, HiGHS MILP, and Lean optimality certificates (`rime-algebra`, `rime-highs`):** explores algebraic rewrites, online walk decoupling (turning two-pass softmax into one-pass scans), and fusion boundaries globally without greedy pass-ordering traps while keeping Dew's `Protected` numerical spans (`two_sum`, `compensated_add`, `compensated_sum`) intact. Untrusted HiGHS MILP replies pass Lean-proved primal (`check_choice`) and Lagrangian dual (`check_optimal`) validators in exact 34-limb `ExactSum` arithmetic; faster valid schedules are never downgraded on proof timeout.
- **Physics-bounded cost model, [nvgpu-lean](https://nvgpu.dewml.dev), and 2-second online calibration (`rime-facts`):** anchors runtime predictions to exact `u128` hardware floors plus bounded residuals over 23 dimensionless ratios, resolves close finalists off-GPU via `nvgpu-lean`'s C++ `tsim` SASS cycle simulator using Bayesian posterior fusion, and adapts work slopes and launch gaps to live silicon via a 2-second startup probe (`online_cal`).
- **Unified layouts, scheduling, and `certify_kernel` (`rime-cute`, `rime-schedule`, `rime-ptx`, `rime-mosaic-tpu`):** lowers all kernel families through verified CuTe layout algebra (`B128` bank-conflict-free swizzles, `SmemStorage` overlays, Blackwell 128×4 FP4/MXFP8 scales) and device-agnostic `TiledProgram` schedules targeting both NVIDIA PTX (`sm_80` through `sm_120a`) via one SSA/PTX optimizer + happens-before protocol/overlap audit (`certify_kernel`) and Cloud TPU Mosaic MLIR (`v5e` through `tpu7x`).
- **Stage 5 (`librime_xla.so`) and Stage 6 (`rime_cuda` PJRT monolithic CUDA graphs):** on Dew's default GPU path (Stage 5), XLA:GPU dynamically loads `librime_xla.so` from the `rime` wheel after SPMD partitioning, folding `rime.*` composites and traced hooks into native `xla::gpu::CustomKernelThunk` launches while deferring to vendor libraries (`RIME_XLA_STATUS_REFERENCE`) wherever cuBLAS, cuDNN, or FlashAttention-3 remains faster. On CPU or TPU, XLA compiles each composite's plain StableHLO body for identical math everywhere. Stage 6 (`rime_cuda` PJRT) compiles entire multi-device steps into single shape-polymorphic CUDA graphs driven by a fixed-address 4 KiB `DynamicWorkHeader` (`<1 µs` host patch), persistent CTAs (~20 ns idle exit), device-side `WHILE`/`IF`/`SWITCH` + PDL edges, non-overlapping static workspaces (`Rime.Graph.Check`), and deadlock-free NCCL collectives (`Rime.Graph.Ranks`).

<!-- ILLUSTRATION: Dew to Rime Stage 5 (XLA:GPU) and Stage 6 (Monolithic CUDA Graphs) Execution Seam - Dual-path diagram showing Dew layers emitting stablehlo.composite ops + traced elementwise hooks into Stage 5 (librime_xla.so post-SPMD custom kernel thunks with portable CPU/TPU fallback and vendor deference) and Stage 6 (rime_cuda PJRT single CUDA graph with DynamicWorkHeader, PDL, and deadlock-free NCCL). -->

## 4. Runtime, serving, checkpoints, and numerical accuracy

- **Import-time backend defaults (`dew._devices`):** importing Dew before JAX initializes sets `--xla_allow_excess_precision=false` (preserving explicit BF16 roundings identically across single- and multi-device runs) and IEEE-rounded FP32 division on CUDA.
- **Unified serving (`dew.inference`):** `dew.pipeline` builds `TextGeneration`, `MaskedGeneration`, `BlockGeneration`, or `TextToImage` directly from a live training state, saved run directory, or Hugging Face checkpoint. `Server` serves continuous batches over resident dense or paged KV caches with 3-tier prefix sharing (GPU pool, host RAM, disk store), chunked prefill, speculative decoding, and early-exit looped decode ([Generation and serving](../concepts/inference.md)).
- **Lossless bit-plane checkpoints and exact resume (`dew.Checkpoints`):** saves `TrainState`, optimizer state, EMA, and exact data-iterator position on whole accumulation boundaries. Large floating arrays use `PlaneCodec` (`rotl1` exponent-plane splitting + adaptive Zstd mantissa bypass), EMA weights store ZigZag deltas from live weights, and unchanging collections (`frozen` bases, vision/audio towers, `constants`) deduplicate once per content digest in `frozen/` ([Checkpoints](../guides/checkpoints.md)).
- **Continuous profiling and float64 accuracy gate:** every run captures a short `ProfileWindow` automatically (and `dew profile run.json` reports compute, communication overlap, MFU, and top three bottlenecks; see [Performance](../guides/performance.md)). Every native kernel and derived algebraic form is verified against a float64 reference under one shared two-check numerical gate (no per-kernel ad-hoc tolerances).
- **Dew's JAX build (`AshishKumar4/jax`):** Dew ships matched Linux `x86_64` and `aarch64` wheels (`jax`, `jaxlib`, CUDA/PJRT plugins) on `pypi.dewml.dev` carrying upstream fixes for dynamic `librime_xla.so` loading, >2 GiB compilation cache entries, and distributed custom derivatives ([Installation](../installation.md#dews-jax-build)).

## Where to go next

| Topic | Page |
|---|---|
| Deep dive into Rime's e-graphs, MILP certificates, cost model, and Stage 5/6 | [Compiler, algebra, and Rime](../concepts/compiler-engine.md) |
| Hybrid LMs, `Loop` depth, `ResidualReads`, `mHC`, `QSA`, GDN/KDA, packed coordinates | [Language models](../concepts/language_models.md) |
| Memory-planner rung ladder, `in_backward` updates, profiling, and benchmarks | [Performance](../guides/performance.md) |
| Paged KV caches, prefix sharing, speculative and looped early-exit serving | [Generation and serving](../concepts/inference.md) |
| Lossless `PlaneCodec`, `frozen/` deduplication, and exact-resume checkpoints | [Checkpoints](../guides/checkpoints.md) |
| Rime compiler guides and Lean 4 / Verus proof architecture | [rime.dewml.dev](https://rime.dewml.dev/guides/architecture/) |
| `nvgpu-lean` Lean 4 GPU simulator, PTX memory model, and SASS lifter | [nvgpu.dewml.dev](https://nvgpu.dewml.dev/guides/formal-proofs/) |
