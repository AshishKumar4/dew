# Compiler, algebra, and Rime

You write standard Flax models, `Objective` definitions, and `Trainer` runs in Python without touching CUDA, PTX, or tuning tables. Below `dew.nn`, Dew lowers performance-critical operations into [Rime](https://rime.dewml.dev), a Rust GPU tensor compiler whose core crates forbid `unsafe` code and carry Lean 4 and Verus proofs. This page explains *why* Dew's compiler stack is built around e-graph saturation, certificate-checked MILP extraction, physics-bounded cost models backed by [nvgpu-lean](https://nvgpu.dewml.dev), and monolithic shape-polymorphic CUDA graphs.

## From Python layers to native kernels

When a model uses Dew's layers (`dew.nn.dense.Dense`, attention, MoE grouped projections, linear recurrences, norms, and SwiGLU), Dew emits each operation to Rime in two clean parts (`dew._rime.composites`, `dew._rime.hooks`):

- **A `stablehlo.composite` operation (`rime.<family>`):** carries the operand tensors, structured operation attributes, and a standard StableHLO reference body computing the exact same math. On a CPU, TPU, or any shape where a vendor kernel is faster, XLA compiles the reference body so the program produces identical results everywhere.
- **Traced elementwise hooks:** biases, gates, activations, pre/post norms, and block quantizers are traced from the plain JAX functions already held by the layer and passed as typed hook programs (`rime_ptx::codegen::hooks`) that fuse directly into the contraction's prologue or epilogue.

Nothing in a model or training script mentions kernel names, tile sizes, or shared-memory swizzles. See [How Dew works](../design/architecture.md) for the exact Python compile seam (`OuterProgram`) and layer contracts.

![From a layer to a kernel: Trainer.fit traces a Flax step with jax.jit, each Dew layer call emits a rime composite, and Stage 5 or Stage 6 builds a native kernel from its operands, attributes and hooks. On a CPU or a TPU, or where a vendor kernel is faster, XLA compiles its reference body.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/engine-lowering.svg)

## Algebraic optimization: escaping greedy compiler traps

Autodiff and plain model code produce mathematically valid graphs, not memory-efficient or numerically optimal ones. For example, a unit-norm backward pass (`precision.l2_normed`) reduces over each row; naive differentiation of `x * rsqrt(sum(x^2) + eps)` produces `r^3` terms that underflow float32 on large norms and forces multiple passes over each row. Similarly, standard softmax reads every row twice (once for the max, once for the exponential sum).

Traditional compilers fix these issues with a fixed sequence of greedy rewrite and fusion passes, which fails in three recurring ways:

1. **Myopic fusion triggers spills or distant copies.** Fusing two adjacent ops greedily can push a thread block past the SM's shared-memory or register budget, forcing local-memory spills or forcing a downstream consumer to materialize a multi-gigabyte intermediate in HBM.
2. **Phase ordering blocks multi-step identities.** Rewriting two-pass softmax into a one-pass online recurrence (`m' = max(m, x)`, `s' = s * exp(m - m') + exp(x - m')`) or lifting a per-row scalar out of a sum before fusing into a GEMM epilogue requires passing through an intermediate expression that looks costlier on its own. A greedy rewriter stops before the second law fires.
3. **Tree extractors double-count shared activations.** When one normalized activation feeds Q, K, V, and an MoE router, bottom-up tree DP charges the norm once per consumer instead of once for the DAG.

### E-graphs, HiGHS MILP, and Lean-proved optimality certificates

Dew bridges typed regions (`dew._rime.algebra`, hash-consed `Term` DAGs and iterative `O(V + E)` `TypedJobBuilder`) directly into Rime's native Rust engine (`rime-algebra`):

- **Equality saturation:** a typed relational e-graph packs exponentially many equivalent rewrites, fusions, rematerialization cuts, and layouts into compact equivalence classes simultaneously. Saturation stops at deterministic size-derived bounds (never wall-clock timers) and respects Dew's `Protected` numerical spans (`two_sum`, `two_product`, `compensated_add`, `compensated_sum`) so reassociation never cancels error-free compensation words.
- **Global DAG extraction via untrusted HiGHS:** choosing the cheapest shared DAG is NP-hard. Small regions solve natively in pure-Rust branch-and-bound; larger regions emit a sparse CSR MILP solved in process by MIT-licensed HiGHS (`rime-highs`).
- **Lean-proved primal and dual certificates (`check_choice`, `check_optimal`, `check_search_cover`):** HiGHS (~150k lines of C++) sits completely outside the trusted computing base. Every solver reply passes `O(|V| + |E|)` primal feasibility checking (`check_choice`: roots covered, acyclic DAG, JAX typing, no-good cuts, exact 34-limb `ExactSum` objective match) and a `BranchCert` optimality tree (`check_optimal`) whose leaves close each partition via violated linear rows or scaled integer Lagrangian dual weights verified in exact arithmetic. Both validators are extracted from safe Rust into Lean 4 via Charon and Aeneas with zero `sorry`.
- **Faster valid schedules are never downgraded:** if a large MILP exhausts its dual-proof budget before closing the last gap (`CertOutcome::Incomplete`), Rime keeps the strictly cheaper feasible DAG (`certified_global = false`) rather than falling back to a slower schedule just to claim a certificate.

Today Dew runs `rime-algebra`'s saturation and derivation at dev time to generate verified tangents (`dew.nn.derived.tangent_cases`, see [algebraic optimization](../design/algebra.md)), while calling Rime's Rust cost model (`dew._rime.pricing`) at compile time to price XLA regions and fusion candidates.

![A residual add, an RMSNorm and a SwiGLU fused two ways. The greedy pass fuses the first pair, overruns registers and shared memory, and sends the norm's output out to HBM and back. The e-graph plan fuses the norm into the SwiGLU, fits, leaves the protected two_sum span alone, and passes check_choice and check_optimal.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/engine-fusion.svg)

## Physics-bounded cost model, `nvgpu-lean`, and 2-second online calibration

Exact extraction only chooses good schedules if the underlying runtime estimates stay faithful across new shapes and GPUs. Pure black-box ML predictors extrapolate poorly on unseen dimensions (predicting impossible sub-roofline speeds that fool an optimizer), while textbook `max(FLOPs/peak, bytes/BW)` rooflines miss wave quantization, register occupancy cliffs, shared-memory bank conflicts, and kernel launch gaps.

Rime's cost engine (`rime-facts`, exposed via `dew._rime.cost` and `dew._rime.facts`) anchors every prediction to exact hardware physics:

$$\hat{t}(x) = \max\Bigl(t_{\text{floor}}(x),\; t_{\text{roofline}}(x) \cdot \exp\bigl(r_{\text{bounded}}(x)\bigr)\Bigr)$$

1. **Exact hardware floors and `ExactSum`:** `ExactRate` (`u128` GCD-reduced rational `units / cycles`) computes hard cycle floors across tensor pipes, L1/shared memory, L2 slices, DRAM channels, and TMA ports matching `nvgpu-lean`'s `NV.Bounds`. All objective sums accumulate in 34-limb `ExactSum` (exact multiples of $2^{-1074}$, rounded once to nearest-even and proved permutation-invariant in Lean 4) so traversal order never alters MILP tie-breaking.
2. **Bounded learned residuals on 23 dimensionless physics ratios:** `ResidualCalibrator` fits a deterministic bootstrap ensemble of L2-regularized regression trees (with optional pairwise LambdaMART ranking loss and split-conformal 80%/95% uncertainty widening) over 23 dimensionless ratios (`share_dram`, `share_l2`, `log_waves`, `tail`, `regs_pressure`, `smem_pressure`, etc., omitting raw `ptxas` covariates that hurt held-out generalization). Multi-launch graph ranking (`GraphScheduleRanker`) caps its residual via $\delta = B \cdot \tanh(\text{raw} / B)$ so out-of-distribution subgraphs can never explode or emit NaN/Inf.
3. **`nvgpu-lean` as spec source, SASS tie-breaker, and synthetic data engine:** `rime-facts` reads `nvgpu-lean`'s sourced `facts-*.json` hardware parameters, uses Monte Carlo finalist pruning (`bounds::select_candidates`) so only candidates with overlapping uncertainty bands are compiled to SASS and timed off-GPU in `nvgpu-lean`'s C++ `tsim` engine (fused via precision-weighted Bayesian updating in log space), and runs `nvgpu-lean` to generate cycle-accurate calibration receipts for Hopper and Blackwell off-GPU.
4. **Two-second online silicon calibration (`online_cal`):** real datacenter nodes vary in sustained boost clocks, thermal throttling, HBM throughput, and host launch gaps. A one-time ~2-second startup microbenchmark (`SiliconProbeReading`) measures sustained SM clock, HBM streaming bandwidth, L2 bandwidth, 16-bit tensor throughput, and empty-kernel launch gap, separating scaled work time (`work * mult`) from fixed per-launch gap (`launch_count * measured_gap`) so fusion decisions adapt automatically to live or newly released GPUs.

![A schedule's price on one axis of time: exact floors set by the slowest part of the chip, a capped residual learned over 23 ratios, close finalists timed in nvgpu-lean's tsim, and a two-second probe that stretches work by the live GPU's rates and adds its measured launch gap.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/engine-cost.svg)

## Unified kernel lowering (`rime-cute`, `TiledProgram`, and `certify_kernel`)

Instead of hand-coding separate raw-PTX strings per kernel family and GPU generation, Rime lowers GEMM, FlashAttention, linear recurrences, and row ops through three shared layers:

- **`rime-cute` layout and swizzle algebra:** hierarchical CuTe layouts (`compose`, `complement`, `logical_divide`), Hopper/Blackwell `B128` XOR swizzles (proved bank-conflict-free across every 8-row shared-memory tile in `Rime.Ptx.swizzle_banks`), non-overlapping `SmemStorage` overlays, and Blackwell 128x4 sub-byte FP4/MXFP8 block-scale bijections. Matrix descriptors are proved bit-for-bit consistent with `nvgpu-lean`'s `wgmma` and `tcgen05` decoders.
- **Device-agnostic `TiledProgram` (`rime-schedule`):** represents multi-CTA grid remaps (`SwizzleGroup` for L2 locality, `CausalBandPartition` for causal attention balance), disjoint output tile ownership, reductions, and prologue/epilogue hooks once, lowering to both NVIDIA PTX (`sm_80` through `sm_120a`) and Google Cloud TPU Mosaic MLIR (`rime-mosaic-tpu` for `v5e`, `v5p`, `v6e`, `tpu7x`).
- **One `certify_kernel` funnel (`rime-ptx`):** every emitted NVIDIA kernel runs through `codegen::opt::optimize_kernel` (a target-parameterized SSA/PTX optimizer performing idle-barrier pruning, prefix convergence, loop-invariant hoisting, dominated GVN, simplification, DCE, sinking, and live-interval register coalescing), static IR/ABI/TMA transaction verification (`check_transactions`), and abstract-interpreter happens-before protocol and pipeline-overlap auditing (`audit_protocol`, enforcing `needed-waits`, `loads-in-flight`, `live-buffers`, `release-before-store`, and `coalesced-stores`). On Dew's compile path, `OuterProgram` also parses compiled ELF cubins to reject spilling configs before execution.

## Stage 5 (`librime_xla.so`) and Stage 6 monolithic CUDA graphs

Dew integrates with Rime at two levels of execution:

### Stage 5: inside XLA:GPU (`librime_xla.so`)

Today's default GPU path loads `librime_xla.so` dynamically from the pinned `rime` wheel inside Dew's JAX/XLA build (updating Rime requires no `jaxlib` rebuild). After SPMD sharding, `RimeCompositeRewriter` hands `rime.*` composites and legal surrounding epilogues to Rime, which folds accepted regions directly into native `xla::gpu::CustomKernelThunk` launches. Wherever cuBLAS, cuDNN, or FlashAttention-3 remains faster on a shape or GPU, Rime returns `RIME_XLA_STATUS_REFERENCE` so XLA emits the vendor kernel while Rime's schedules close remaining gaps.

### Stage 6: standalone `rime_cuda` PJRT and shape-polymorphic CUDA graphs

Dynamic training workloads, looped decode steps, ragged KV caches, and MoE routing normally force either host-loop stalls between launches or duplicating separate CUDA graphs per shape bucket. Rime Stage 6 (`rime-graph`, `rime-runtime`, `rime-pjrt-cuda`, bundled in the `rime` wheel as the opt-in `rime_cuda` JAX PJRT plugin) compiles an entire multi-device StableHLO step into **one monolithic shape-polymorphic CUDA graph**:

- **4 KiB `DynamicWorkHeader` (`<1 µs` O(1) host patch):** a fixed-address mapped/pinned device page holding dynamic shapes and control state (`active_rows`, `num_tiles_{x,y,z}`, `decode_steps`, `loop_passes`, `early_exit_mask`, `branch_selector`, MoE active token/expert counts, plus pointers to variable-length `RowKv`, stage-tile, and aux tables). Before replaying the graph, the host writes the updated fields in `<1 µs` with zero graph duplication and zero per-node `cuGraphExecKernelNodeSetParams` overhead.
- **Persistent dynamic work scaling and ~20 ns idle-CTA exit:** persistent `TiledProgram` kernels launch at a fixed full-chip grid, read live tile counts from `DynamicWorkHeader` on entry, and exit excess CTAs immediately in ~20 ns.
- **Device-side `WHILE`/`IF`/`SWITCH` and PDL edges:** CUDA Graph conditional nodes drive loops and branches entirely on device, while Programmatic Dependent Launch (`griddepcontrol`) overlaps the next kernel's launch setup with the tail of the previous kernel.
- **Verified workspace packing and deadlock-free NCCL:** `rime-graph` computes minimal waits and packs transient tensors into non-overlapping static workspaces (proved in `Rime.Graph.Check`), and verifies identical branch conditions (`alike.rs`) plus cross-rank collective turn ordering (`Rime.Graph.Ranks`) so multi-GPU graphs never hang waiting on a diverging rank.

![One CUDA graph replayed for three batches. Each replay changes only the active rows, tiles and decode steps in DynamicWorkHeader: CTAs with a tile compute and the rest exit, kernel 2 sets up while kernel 1 ends, a SWITCH and a WHILE run on the GPU, NCCL runs in one order on every rank, and every tensor has its place in one workspace.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/engine-graph.svg)

## Where to go next

- Follow a training run from Flax code through `Trainer` and `OuterProgram` in [How Dew works](../design/architecture.md).
- Profile step times, MFU, and kernel routes in [Performance](../guides/performance.md).
- Inspect Rime's full guide series and verification boundaries on [rime.dewml.dev](https://rime.dewml.dev/guides/architecture/).
