# Dew's kernel templates: design

This document defines the algebra, hooks, structure, toolkit, mainloops and derivation for attention, linear recurrence and GEMM. The appendices map supported variants and consumer contracts to that design.

## 0. The vision

**The long-term goal is generated training megakernels**: a whole forward and backward pass as one persistent kernel, generated from the device's facts to be near-optimal on most GPUs. The megakernel is Dew's own persistent runtime in Pallas/Mosaic, never an XLA patch stack or a Dew-built jaxlib. The templates are its building blocks, so they come first, and the goal fixes two things about them:

- **They generate from facts.** A whole step's kernel cannot be looked up, enumerated or swept, least of all on a GPU nobody has measured. So each template derives its one kernel (tile shapes, stages, warpgroups, resources) directly from the device's and its Family's facts and the call's shape, and that derivation is written so it can extend from one op to a whole step's schedule. There are no lookup tables, no sweeps and no measured ranking of configs; what a derivation may price is §7's. A measured gap is fixed in the derivation, the cost model or the kernel (§7).
- **Their tile functions keep explicit operands, outputs and resources** (shared memory, registers, barriers, the warps each role takes), so the persistent runtime can later schedule them as instructions across a layer, a training step or a decode step.

No GPU time goes to the megakernel until the templates are done.

Three templates, attention, linear recurrence and GEMM, replace every hand kernel and every vendored kernel Dew uses, with no selector in the end. A template is one algorithm, written once as Tokamax Ops in Pallas, that generates a kernel tailored to the device it runs on, equal to or better than the kernels it absorbs.

- **The bar.** On every row it serves, on every architecture it claims, a template matches or beats the best existing kernel at that shape, in compute time and peak memory, while passing the accuracy gate and the stability invariant (no NaN or inf where the reference is finite). Matching the reference's accuracy is the minimum; where a cheap gain makes Dew more accurate, it takes it.

- **Today's gaps first**. A template first closes its gaps on the cells today's models use: every missing form there (forward, backward, decode) and every measured time or memory gap against the route it would replace, built together and measured together. New variants from its coverage table (Appendices A to C) follow. Speed comes on a covered cell, never instead of one. Progress is measured as a coverage matrix (rows: variants and consumers; columns: architecture families; each cell: supported, passing the gate, and its time and memory against the route it replaces), not as one shape's number.
- **One algebra, one toolkit, thin mainloops.** The math lives once in each template's algebra. Variants are hooks traced into the kernel, never per-model kernels. Everything that differs by architecture lives once in the shared Mosaic toolkit, as one Family bundle per architecture (operand loader, matrix-instruction issuer, accumulator home, barriers and roles), used by all three templates. A mainloop holds no math and no pipeline machinery, only the order of its bundle's steps around the algebra. One mainloop skeleton per template serves every architecture, its overlap structure the placement the bundle's roles and execution policy give the same steps. A separate mainloop is an open problem, never a permission: attention's FA4-style tcgen05 prototype, which no route ran, was deleted, and row 5368 places that schedule on the one mainloop.
- **Backends: Mosaic by default, Pallas-Triton maintained**. Each template has backends that share its algebra, its hooks and one resource derivation: Mosaic GPU, the default on every NVIDIA family (mma.sync, wgmma, tcgen05); Mosaic on TPU; and Pallas-Triton, a maintained backend for the NVIDIA cells where Mosaic isn't ahead and the path to other GPU vendors. A backend holds only its schedule and its resource model, its tile derived from the device's facts and stepped down where its compile spills (`compiling.compiled`), as every Mosaic launch's is. On the pinned JAX, portable Pallas programs lower to Triton IR for ROCm `gfx` targets, but Dew ships no matching ROCm plugin/PJRT pair and has not qualified native AMD execution. oneAPI has no Pallas GPU lowering in this pin. Neither target inherits a CUDA kernel's resource model.
- **One kernel from the device's facts.** Device attributes are read at runtime, and architecture facts follow the instruction family. Legality states the hard constraints (shared memory, registers held without spilling, TMEM, layout and instruction rules); the derivation builds the one kernel that meets them for the call's shape, or none, and then the launch refuses the call with its reason. A template claims instruction families, not devices, so a GPU nobody has measured (a B300, a future part of a known family) compiles a kernel derived from its own facts by default. A GPU outside every claimed family runs XLA; on a claimed family's GPU, the calls a reference runs until the template beats it are §7's default route.
- **New hardware is the maintainers' work, never the user's**: what a bundle and a device state, and a new generation's bring-up, are §6's.
- **The template is the default; vendored kernels and XLA are references until it beats them** (§7 states the routes).
- **Optional tuning.** The derived kernel remains the fast default. The separate tuner (`TrainerAdvanced(tune_kernels=True)`, `tools/kernel_picks.py`) uses one opt-in switch, off by default, with low overhead and no budget or search options. §7 defines its tested legal neighbors and stored picks. Fix a tuner win in the derivation for the whole family. Keep XLA's default autotuning enabled. An explicitly named config must be legal.
- **Comparison.** CONTRIBUTING.md defines the two optimization measures. §1 defines template comparisons at the derived kernel, on operator rows and the model step.
- **Fast by default, accurate one option away.** The default is the fastest form that passes the gate on ordinary inputs and stays finite at adversarial ones within FlashAttention's range; attention has that one form, Rime's launch (§1's backward), its query prologue and output gate in the launch. The accurate forms hold the gate at adversarial inputs too ([testing](testing.md#numerical-accuracy)'s fast and accurate forms): a run records its choice in its numerics (`trainer.precision`, whose `ACCURATE` also runs float32 throughout and multiplies every product that states no precision at "highest"), and code takes it in a block (`generation.run_precision(ACCURATE)`, or the forms alone, `generation.run_precision(Numerics(forms='accurate'))`). Deterministic mode is one flag away.
- **Fusion is the payoff.** A template pulls its neighbouring operations into its kernel through its hooks (§4): norms, activations, gating, routing weights, biases, LoRA's low-rank product. That is what makes a template more than XLA or a fixed vendored kernel can be.
- **Every accelerator, built in parallel.** Each template targets every supported NVIDIA and TPU family, built at once through the shared interfaces rather than one generation after another, with one scoreboard GPU per family. The maintainers' operating rules set landing and qualification timing. Hardware availability does not block writing or landing kernel work.

## 1. The bar, with the comparison defined

There are three templates: attention, linear recurrence and GEMM. Each one meets five requirements:

1. **It is the fastest:** at every shape it serves, on every generation it claims (§6: sm80, sm86, sm89, sm90, sm100, sm120 and TPU), it meets or beats the best existing kernel at that shape, measured in one session on one GPU of that generation.
   - The row is measured **at the kernel the template derives,** end to end: preprocessing, merges and hook gradients included. A named config that measures faster is shown beside it, as a defect of the derivation.
   - Every row names its comparator's mode (deterministic or atomic, D form, precision) and the template's.
2. **It is the most general:** it covers every row of its coverage table (§12). Any row marked a non-goal needs explicit approval.
3. **It is one algorithm:** the math is written once (§3). A backend contributes a mainloop built from a shared toolkit, with no math of its own (§6).
4. **There is no duplication:** every hand kernel and external route it replaces is deleted once its scoreboard row is met. One owner exists per math (§9).
5. **It meets the gate, both checks, as `tests/reference_error.py` states them ([Numerical accuracy](testing.md#numerical-accuracy)):** check 1 (parity against independent float64 truth) and check 2 (every element within its certified bound), for every form, hook and gradient on every target. Check 2 is required wherever the zero-element certificate covers the operations, and its coverage grows with the template rather than waiting. The reference is never changed to match an implementation ([testing](testing.md#numerical-accuracy)'s ban).

**The attention backward.** Rime's launch has one form, FlashAttention's arithmetic: the forward's online softmax in base 2 with a lazy rescale, and D = rowsum(dO·O) formed by the backward's own dP product over the output rounded as V is (the delta pre-pass, `attention_surface_delta`), a dropping call's from its keys' own weights (Σ P·z·dP), so a peaked row's score cotangents cancel as the truth's do; a float16 call's score-cotangent products are two scaled float16 products, which loss-scaled float16 training's cancelling cotangents do not overflow. It holds check 1 on ordinary draws and on the stability families (`tests/test_attention_stability.py`: peaked rows in bf16 and fp32, under dropout, rows that see no key, a sink beside one key, loss-scaled float16 cotangents). There is no accurate form. The template's headroom (a scaled walk for sums past fp32's range) and its fold's reach (a walk again in natural units past a folded logit of 2^16) are gone with it: no public model's call reaches either, as Rime's lazy rescale bounds a row's total by its keys times 2^8, so its sums pass fp32's range only at values near fp32's largest, and a folded logit of 2^16 takes queries and keys far past what a softcap, a QK-norm or a trained model's activations give. The FA2/FA3 routes stay until Rime's launch beats them at the gate, in time and in memory (§9).

## 2. Boundaries

```
  algebra     per template, once      pointwise and row functions between products; rounding points;
                                      hook application and hook-parameter reductions; residual dtypes
  hooks       per variant, values     traced callables with typed parameters; a load contract per kind
  structure   per call, data          Splash-style block info, Megablox group metadata, chunk indices, pages
  toolkit     per generation, shared  pipeline, tile scheduler, machine primitives JAX lacks, cost features
  mainloop    per template x gen.     which products, where accumulators live, the overlap, the launch DAG
  choice      per template, inside    the derivation: legality, then the one kernel derived from device and
                                      family facts and the call's shape; no tuning, no routing, no tables
```

The rule: a lower layer contains no decision an upper one owns. A mainloop never masks, applies a hook, narrows a dtype or does softmax or recurrence math. The algebra never issues a product or knows its GPU.

**Why a mainloop per template and not one schedule.** The three bodies share a carried state but little else. GEMM has one product a step. Attention has two dependent ones, and the first's accumulator becomes the second's register operand. Recurrence has five or more with a triangular solve, and fla and FlashQLA split it over launches. CUTLASS and FA3 draw this exact line: the pipeline, tile scheduler and warp roles are shared, and the collective mainloop is per kind. jax's own default Hopper attention is hand-scheduled beside its pipeline-emitter version. FlexAttention's one generic body reached about 60% of FA3. Nothing is duplicated as long as the toolkit is shared and the mainloops carry no math.

## 3. Algebra: functions between products

The algebra is a set of named, pure functions on tile values. It declares which products a step needs and on what operands. The mainloop issues and waits on them, so FA3's issue-early overlap, FA4's correction warpgroup and CUTLASS's ping-pong are placements of the same functions.

A template's online, tiled and combine forms, forward and backward, are to be derived from its declaration by Dew's algebraic optimizer, the hand-written algebra its oracle ([algebra.md](algebra.md) §2, template algebra).

Rounding points are algebra:
- narrowing to the operand dtype;
- dV's form by dtype;
- the storage dtype of every intermediate and residual.

Coordinates and row vectors come from the toolkit, because Mosaic GPU iotas need layouts. The algebra never builds one itself.

### Attention

Attention's arithmetic is Rime's launch's (`rime.attention`; `dew._rime.composites.attention`'s decompositions state it in XLA, the meaning a launch holds to and what a host lowering no composite runs):
- Products: S = Q·Kᵀ and O += P·V. Absorbed MLA's values are the keys' leading columns (`values="key"`).
- The online softmax in base 2: logits scaled in fp32 before the row's maximum is subtracted, the maximum and total carried from key tile to key tile with a lazy rescale, the statistics in base 2 (a natural log-sum-exp is Dew's division by log2(e)).
- A call's score modifications are attributes, not traced hooks: a softcap, a bias in one of its forms, a hidden key's fill. Sinks and a carried state enter once, before the first key; split-KV partials merge by their base-2 log-sum-exps, an empty split the merge's identity.
- The query prologue (QK-norm, then RoPE, or the reverse) runs before the scores and the output gate after the final normalization, in the launch (App. A, #20 and #29a).
- Backward: products dP = dO·Vᵀ, dV += Pᵀ·dO, dK += dSᵀ·Q and dQ += dS·K, D from the delta pre-pass (§1); a key tile's program sums its group's dK and dV, and dQ is summed in a fixed order under the deterministic flag.
- The contract is finite inputs: a non-finite K or V at a key a query does not see reaches the query no further than FlashAttention 2's does.

### Recurrence

The update is `S' = T·S·E + W`, with the transitions as values.

**Functions.**
- `decays(g, resets) -> pairs`: under the run's fast forms, the default, every decay is one fp32 exponent's, as fla's and mamba_ssm's chunk kernels raise `exp(g_s - g_t)` of their one fp32 cumulative sum: a pair's of its prefix's one difference, a range's and the decay from a chunk's start alike, forward and backward (`mainloop.plain_decays`, `recurrence_algebra.plain_decay`), the reference's accuracy at the reference's instructions. Under the accurate forms the log decay is cumulated as a compensated pair (hi, lo), and each pair of positions' decay is the exponential of its difference's two halves, each: an exponent rounded to one fp32 loses up to half its ulp, which put the decay's and the write gate's gradients under aligned keys 1.6 to 2.1 times the reference's distance from float64. Such a kernel takes a base-2 exponent as its fraction's exp2 times its integer's exact power of two (`recurrence_algebra.raised`, `decayed`). The decay from a chunk's start takes both halves too. A decay a key dimension's (Kimi delta attention's) template prefix is the pair's high half alone, rounded once (`intra._prefix`), the one fp32 cumulative sum fla_kda reads, where its layer bounds its decays so a chunk's prefix stays within 2^10 (`Hooks.decay_bound`, the layer's `lower_bound`) or its call is 16-bit, its log decays then clamped at -160 in base 2, below fp32's least subnormal, so a pair across a clamped token decays to zero as it would (`mainloop.prefix_limbs`, `LOG2_DECAY_FLOOR`); an unbounded fp32 call keeps both halves. Both halves stored doubled the decay's bytes at every launch reading it; the rounded half alone, unclamped, put a log decay of -2^26 and a later -1 at one fp32 value, that pair's decay one where it is exp(-1) (row 12067), and an uncompensated fp32 cumulative sum's accumulated rounding put the final memory 9.4 to 9.9 times fla's distance from float64 (a form matches its reference where a mismatch costs that much). A pair's decay is factored across sub-chunks only where each factor's exponent is at most zero: a later sub-chunk's rows gated down to its first token and every earlier key gated up to it (`recurrence_algebra.key_block_pairs`, fla_kda's inter-sub-chunk products); a sub-chunk's own pairs take each their own decay (`key_diagonal_bands`, fla_kda's token-parallel diagonal). The KDA port's factored intra backward put the decay gradient at its -5 floor 468 times the reference's, and a sub-chunk's own pairs factored on the tensor cores put a packed document's first token's output at 0.83 of its size from float64 where `q . k` cancels (row 5194).
- `intra(q, k, beta, pairs, erase=(a, b)) -> (A_kk, A_qk)`, one pass for both the solve and the readout. Untied erase vectors (RWKV7, GDN-2, Comba) are `erase=(a, b)`; tied ones pass k twice. `pairs` carries the value side too, for two-sided decay (GLA value gates), and `carry` and `readout` apply E.
- `factor(A_kk) -> L`: the triangular factorization (WY/UT). It is statically skipped for identity-inverse families (SSD, GLA, RetNet), which skip only the inverse, not their writes.
- `normalize(o, groups)`: Mamba2's grouped output norm across heads. It is a cross-head reduction, so it is algebra, not a hook.
- `apply(L, k, v, beta, g) -> (W, U)`: W = L·(kβ·exp(g)) and U = L·(vβ), as fla_gdn's `_w_u_kernel` computes them. Changing v changes U and not L.
- `carry(S, W, U) -> (S', v_new)`, the chunk's last real token's write by the token update itself (the WY write alone put the final memory under aligned keys 1.54 to 1.57 times the reference's distance).
- `readout(q, S, A_qk, v_new) -> o`, whose gradient in the memory and the corrected values sums the chunk's tokens from its last, the smallest terms first (`remembered`): from the first, the initial memory's gradient sat 1.8 to 1.9 times the reference's.
- `compose`: a chunk's transition as the factored triple (T, E, W), composed associatively by (T₂T₁, E₁E₂, T₂W₁E₂ + W₂). It serves sequence and context parallelism and parallel state passing at small B·H. Its cost comes from its actual products: T₂T₁, E₁E₂, T₂W₁ and its product with E₂, the write addition, and their bytes. Where transitions or writes are diagonal or low-rank, the factors simplify. Compose is used only where that cost measures below the sequential carry.
- Each function's backward, with its rounding and order stated: the delta rule's portable one is the recurrence's own adjoint a token at a time within every chunk at once (algebra.md §6.9's replay, `scan.Derived.replay`), the walk's entering memories kept from the forward or walked again (`recomputed`), the chunks' cotangents passed back one chunk at a time (`recurrence_chunk`'s derived walk). Differentiating the WY products instead cancelled independently rounded paths under aligned keys (the decay's gradient 1.9 to 2.9 times the reference's, now 0.99 to 1.07). The GVA sum is an in-program loop.
- The chunk length: the portable delta rule's at most twice the keys' width (`held_chunk`), a measured policy (64-token chunks of 16-wide keys lost 1.7 to 1.8 times over a long sequence on the portable math). The template's is priced by its launches: of its instruction's unit (`Family.role_rows`, `R`) times a power of two, up to the call's tokens (`template.longest_chunk`), `Mosaic.derived` takes, of each whose tiles and fast backward hold, the one whose launches price least (`Mosaic.priced_seconds`: each launch's work as its emission counts it from its traced body, at the programs a multiprocessor holds of it and the latency their warps hide, `cost.launch_seconds`), the training call's, and a forward alone's apart; a model of a chunk's work vetoes none, since it sees no launch's residency (a looped launch at a long chunk holding one program a multiprocessor at a thread's whole registers). Where a solve or a key dimension's decay couples a chunk's pairs (the delta rule, KDA) a launch holds the chunk's `[C, C]` whole and its work grows with `C`; fla-core chunks 64 tokens at any key width and the template's delta-rule cells hold to it. Where every pair is a decay a head's product of its two tokens (Mamba-2's SSD, lightning: `mainloop.paired`) every launch walks the chunk's pairs and its token contractions a block of `R` rows at a time (`Call.pair`), each program a chunk's, its operands read once and its registers a block's, `(C + R) / 2` pairs a token (no block past the diagonal computed), so no register tile grows with the chunk and a 64-token chunk is the one block of the same walk; a bf16 training call's boundaries pass in two bf16 limbs (`mainloop.limbed`: 64-token boundaries in one limb put the SSD's rate gradient 1.74 to 1.96 times the port's distance on an A100; every partial set of limbs 0.84 to 1.43 times, row 14301). The launches' price orders the A100's Nemotron-H chunks as they ran.

**Transition values:**
- T in two parts, in a stated order: the diagonal decay kind (none, scalar, per-key, per-value, two-sided, separable) times the erase kind (identity plus low rank, or additive DPLR). It has independent erase, write and read vectors.
- The write form: single, multi-write, previous-token or rank-r. Rank-2 covers RWKV7 and DPLR.
- Substeps, for DeltaProduct.
- State count and readout timing.
- The decay parameterization, as a typed parameter carrying its range bound.
- Prologue: conv with its cross-chunk halo state, l2norm, and the gates.
- Epilogue: the gated norm and the skip D.

Auxiliary scans (a normalizer z, LSE pre-passes) are an algebra extension point, not hooks. The T=1 token update is the definitional form. Decode is a mainloop over it that shares the transition values. The chunk functions are its reformulation.

**A forked call: a document entering an earlier document's final within one call.** A call over a forest of documents in one row (`dew.layout.Forks`: a request's questions over its shared state, a pair's halves over their prompt, a tree's candidates) runs in one walk over the row, whatever the forest's depth (`recurrence_chunk.Chunk.loads`). The walk keeps a table of memories: the call's given ones first (a row's start, a cache), then `held` it stores, held being the layout's bound on the documents another continues (`Forks.held`), never its documents bound. Each document enters one table slot (`loads[d]`, one-based; zero a zero memory) and, where another continues it, leaves its final in a stored slot (`stores[d]`). A parent is laid before its children, so the walk over the row's chunks in order stores a final before any child loads it. The backward walks back, summing each child's load cotangent into its parent's slot and adding it to the memory's cotangent where the parent stored it. The table and the loads are per document, independent of how a walk lays its documents. The portable walk, Mamba-1's portable scan and the TPU's SSD scan walk them in place: a document's memory is taken up at its first token wherever it falls in its chunk and stored after its last, each document's segment of a chunk a window of the chunk's own forms (`dew.algebra.scan`'s `window`, every other token the identity step), so a forked row's temporaries are its packed row's and its table's, equal at a documents bound of D and 4D (row 5353; `tests/test_forked_calls.py`). The Mosaic GPU template lays a forked call's documents as it lays a packed call's, each a sequence of its own chunks from a chunk's edge (fla's varlen layout, `chunked_launch.ForkedChunks`), each row walking its documents' sequences in turn: on the GPU a forked row costs its packed row at the same documents bound; walking documents in place there means walking every packed call in place, its varlen layout redone across its launches (row 5353's remaining half). Mamba-1's template walks a document's state in place a token at a time, its backward a block's documents alone. A document may also take an entry write with its load (`Chunk.entry_key`: Mamba-3's trapezoid writing its parent's last token again at the child's first), added to the memory it takes up at its first token, its gradient the entered memory's. The recurrence template's walks keep the table as the portable walk does: a chunk taking a document up reads its slot (a given memory, or a stored one each thread wrote back through global memory and reads back itself, behind a proxy fence where TMA wrote it) and adds its entry write, and the reverse walk writes each taken memory's cotangent and sums a stored slot's into it. A call whose documents run as sequences of their own in parallel cannot wait on a final, and one whose state passing takes a memory at a chunk's edge alone cannot take one mid-chunk: fla's varlen port and mamba_ssm's refuse a forked call, typed inherent refusals in selection.

A recurrence's memory is read through its decays within a stated range, within 2^100 of its values: there every form is on par with the recurrence a token at a time (check 1). Past it fp32's own token recurrence holds no such read (4e-6 from float64 at 2^110, 6e-2 at 2^124, its decays subnormal), and no form loses the read to zero: under a decay a head every form reads the memory output-side, `(q S) exp2(g)`, each within 2.5 times the fp32 recurrence's distance from float64 (row 2344); no form carries an exponent past fp32's range. A decay a key dimension's read past the range is unmeasured.

**Its backward's range is its upstream's.** The chunked backward forms each chunk's local scores' gradient `do vᵀ` before the key's product, as fla's does (`chunk_bwd_dqkwg`, which `chunk_gated_delta_rule` and `chunk_simple_gla` call: `ds = dot(do, vᵀ)` into fp32 first, then `dq += dot(ds, k)`; fla 0.5.2 fla/ops/common/chunk_o.py:226-267, 288-329) and mamba_ssm's (`dcb = dot(dout, xᵀ)` first; 2.3.2.post1 mamba_ssm/ops/triton/ssd_chunk_scan.py:828-871). A cotangent of 2^110 through values of 2^30 and a key of 2^-30 is infinite in all three, where the float32 token recurrence, forming `k vᵀ` first, gives 2^110 (row 6656); a cotangent's difference below bf16's precision, or TF32's, is lost in each (row 6655). The contract is finite where its upstream is finite. As in other frameworks, no performance is paid for a wider range: no scaling is paid for the float32 recurrence's range.

**A form's numbers are its release's.** Under the run's fast forms a form takes its upstream release's rounding and is held to that release's own code (testing.md): the delta rule fla's, Mamba-2's rated scan mamba_ssm's, and a decay a head without the delta rule or a write gate fla's simple GLA (lightning attention's, `recurrence_chunk.simple_gla`): its states and scores bf16 at each product, its sums fp32. Held whole in fp32's three parts there, lightning ran 4.9 times fla's forward and 2.6 times its training on a GH200 (row 6823). Under the accurate forms every form keeps its intermediates whole, its bar the recurrence a token at a time: a user who needs the portable math's accuracy declares them. A form no release holds (a write gate without the delta rule, Mamba-3's) keeps them whole under either. A form whose chunks are finer than its release's crosses more boundaries, each a rounding its release makes fewer of: the template's 64-token chunks cross four times mamba_ssm's 256, so a 16-bit rated scan's training call passes each boundary's memory, its gradient and its write's gated keys in two bf16 limbs, which its rate's gradient sums over the sequence (at one limb 1.7 to 2.0 times mamba_ssm's distance from float64, row 7877; `mainloop.Call.limbed`); its output reads the leading limb, rounded once as the release's, and a forward alone keeps one.

### GEMM

**Product declaration**, the same for every product in every template:
- the native JAX precision or `DotAlgorithm`;
- multiplication and accumulator dtypes;
- promotion frequency;
- scale granularity;
- cast sites.

Exact-sum promotion and FP8 block scales (DeepSeek-V3's 1×128 and 128×128; sm100's MX scales) are one mechanism, promoting the partial into the fp32 accumulator every block. Exact sums are what a precision above the default asks of an fp32 output, and every FP8 product's (`product.promoted`, `product.eight`): a partial covers a window of at most 128 deep (`product.SUMMED_DEPTH`, `Issuer.summed_window`) on mma.sync and tcgen05, and one step on wgmma, where a branch on the warpgroup accumulator serializes every wgmma. At the default precision a 16-bit product's fp32 sums are the tensor cores' own, as cuBLAS's are, which held its error (0.98-1.00 of cuBLAS's for a kernel gradient at 8192 tokens on an A100 and an H100); an underfilled wave splits the contraction (`pricing.best_splits`), shortening each sum as cuBLAS's split-K does. Exact sums rule out the tensor cores' truncating adds, not reassociation: a split's runs and a balanced tail's programs each sum exactly, and their fp32 partials are added by IEEE adds. Promotion can't recover mantissa bits a TF32 multiply discarded. At the default precision the grouped GEMM's launches take raw fp32 operands only on an issuer that rounds each to TF32 to nearest first, as XLA's TF32 product does (mma.sync's `cvt.rna`, `Family.rounds_tf32`); warpgroup MMA and tcgen05 read them unrounded (PTX: the low 13 bits ignored), a bias toward zero that can grow over the depth, so on a Hopper or Blackwell GPU an fp32 call runs on its mma.sync bundle (row 13735). So an fp32 product above default precision is computed with exactly the algorithm it declares, or routed to XLA until the template computes it, as the grouped selector's 'product' requirement does today (`grouped_matmul.GROUPED`). `F32_F32_F32` means fp32 multiplies. `TF32_TF32_F32_X3` is a distinct, cheaper algorithm, used only where it is declared and certified on its own error. It is never a substitute. The declaration is preserved through every mainloop and VJP.

**Functions.**
- `prologue(lhs_tile, side)` and `epilogue(acc..., side) -> outputs`. Several accumulators are allowed, for the paired gate|up. An output may be narrower than its tile, a divisor of its columns, as its form states (`quantized.Form.narrowed`): the wide gate|up's gated product.
- `prologue_vjp` and `epilogue_vjp`, which emit per-tile partials for side operands: dbias, a per-column scale, the norm weight.
- `reduce(partials)`, in a fixed order.

**Side operands and the backward.** Side operands carry an axis, which is groups for gpt-oss's per-expert biases, loaded at the tile's group. Per-row scales, including the MoE combine weights folded into the down GEMM, use a group-aware `reduce`. A prologue's backward is the transposed GEMM's epilogue: SwiGLU's (dg, du) is the dx GEMM's two-output epilogue, so it needs no separate kernel. A fused linear + cross-entropy reuses attention's Partial and merge, and is mapped later.

**Strategies.** Split-K and stream-K use `merge` as a fixed-order sum. The paired up-GEMM with a SwiGLU epilogue, and the down-GEMM with a SwiGLU prologue, are both expressible, and the derivation takes one per shape from facts (§7). So is the wide up-GEMM (`templates.gemm.wide.gated_product`): one product over the gate's and up's columns interleaved 32 at a time, one accumulator where the paired one holds two, its epilogue splitting the runs by selecting the registers that hold them (32 columns is the least run every family's accumulator layout holds a gate column and its up column in one thread for, and a tcgen05 read-out's 64 columns one pair of runs) and writing only their gated product. Which formulation a model's MLP takes is the algebra's choice, priced per target and shape. The backward is the template on transposed tile maps, plus the VJP functions.

**RMSNorm's row statistic** reduces over the whole depth, so it isn't a prologue hook. It is either an algebra pre-pass or the algebraic fold, `RMSNorm(x)·W = diag(inv)·x·(diag(w)·W)`. The fold moves rounding points (§13, question 2).

### Formulations: each written once, derived per device and shape

"Written once" means each template's algebra is a small set of equivalent formulations, each written once and available to every mainloop. The derivation (§7) takes one per device and shape from facts (the exponential unit's rate, the call's batch and heads, the depth against the output's tiles), never by a measured ranking (a few legal values priced by the one cost model are §7's), and each one passes both checks. Examples:
- attention: FA4's lazy rescale and partial software exp2, which pay where the exponential unit is the bottleneck, as on Blackwell; the D forms (§8);
- recurrence: the fused or split solve, and sequential or composed state passing;
- GEMM: split-K or stream-K, and two-level accumulation. A launch's fp32 partials (a split's slices, a stream-K tail's programs), one buffer, stay within its scratch budget: the output it writes, as stored, or the workspace XLA hands one cuBLAS GEMM (4 MiB before Hopper, 32 MiB from it, `GpuTarget.reference_workspace`) where that is more, a pinned or tuned tile's as a derived one's (`pricing.within_budget`; a split's slices, `splits` fp32 copies of the output, the workspace's alone). The cuBLAS figure is a baseline, not a device limit: held to it, a GH200's 33 MiB tail fell back to tiles 11.7-14.4% slower. Peak-memory parity (§1) stays a measured requirement of its own.

A device that needs a formulation the set lacks gets it added to the algebra once, for every backend, never as a device-specific kernel.

### Rules for every template
- Every structural choice is static: form, hook present, solve or identity. An absent feature emits no code.
- No inflation of a semantic group. GVA's 3 value heads per key head padded to 4 cost 36–43% today. A width that isn't a power of two is tiled into pieces the issuer takes (80 = 64 + 16), or padded neutrally in the final hardware tile where the Family's facts say a piece costs more than the padding. Logical widths, reduction denominators and outputs never change. The SSD width-80 loss (4–5×) was a different cause: a refusal routed it to XLA. wgmma's K granularity depends on the dtype (FP8 differs from bf16).
- FA4's lazy rescale and partial software exp2 are hypotheses. Each becomes an option only after it passes check 1 and measures faster.

## 4. Hooks

A hook is a traced JAX callable plus typed parameters (HEAD, QUERY, KEY, TILE, ROW, OUTPUT): one type for every template and the fuser, `templates.hooks.Hook(fn, sides)`, its side operands each a `hooks.Side(value, axes)` naming the launch axis each dimension follows (`templates/axes.py`'s vocabulary; attention's `Kind`s are such axes, a GEMM's `('rows', 'depth')` and `('rows', 'columns')`; a GEMM epilogue side's leading `'whole'` axis a few entries its launch stages entire with each tile, such as an interpolation's packed tables `('whole', 'columns')` or each row's weights `('whole', 'rows')`, which its hook takes as the tuple of its entries, XLA's program and its derivatives alike). A hook is a pytree: a launch flattens it, its leaves the side operands it loads tiles of, its structure the static hook its kernel traces. Attention's score, output and prologue hooks (`attention.Hooks`' `score`, `output`, `query`, `key`), a GEMM's prologue and epilogue (`gemm.gemm`'s `prologue`, `epilogue`) and the stages the Pallas fuser lifts off a product (`fused_gemm`) are each one; a site states how its sides reach the hook (attention's laid over its tile's axes, `hooks.laid`; a GEMM's squeezed to their own, Mosaic GPU's layouts taking no dimension of one), and whether a launch's kernel takes a hook is one check, a lowering rule for each of its primitives (`hooks.lowers`). Its backward is `jax.vjp` of the callable, traced inside the backward kernel: Flex's joint graph, done by JAX. Its parameter cotangents are the algebra's per-kind reductions, each owned by one scan (§3). A hook that needs a cross-tile reduction is algebra, not a hook.

A grouped GEMM hook acts on the logical rows after gathering; each group side is repeated on its rows.
Its tiled implementation derives a fragment from that whole program: each live input of one row and
output-form block must follow its declared coordinate independently of the tile's origin. Otherwise the
whole program runs. A fixed-shape hook identity or a sample tile lowering cannot prove row locality.
The epilogue still acts on zero accumulators beyond the final group's rows; those output rows and their
cotangents are not padding. A dense hook may instead use its complete logical domain. A row-independent
reduction may run on fewer rows when its entire feature axis is covered. The gate uses the issuer's real
fragment width, not the requested output width alone. Recipe-owned quantizers keep their native block
reader; their caller-provided activations are restricted separately before a fused route is admitted.

**A template's kernel is opaque to XLA; its hooks are how neighbouring work fuses** (row 5743: fused hooks are the design and the reason for templates: analysis at little cost, and neighbouring operations fused into the kernels). A hook is a JAX function the template lowers into its kernel's body: a neighbouring operation written as JAX joins the kernel as the program XLA would have run beside it, traced once with the template's own math. XLA fuses nothing into or across a Pallas launch, so an operation beside a template's products (a norm, an activation, a gate, a bias, a routing weight, a low-rank product) joins the kernel only as its prologue or epilogue hook; otherwise it runs as XLA's program around the launch. A neighbour is fused where the kernel with it still holds its residency and stays spill-free, as the derivation's models decide it from the device's facts and the hook's traced program, never by a timing run; where it does not, it stays outside the kernel. (Today this is the rule's target, not its practice: only the GEMM's epilogue is decided by a model, and by price alone, its fused against its unfused seconds (`fused_gemm.priced`), with no residency or spill rule; attention takes the score and output hooks a call passes, its derivation refusing the tiles that do not hold them, and nothing decides to pull a neighbour in. Most neighbours are not yet wired as hooks: the activation as the GEMM's epilogue and the norm as its prologue, row 1958; RoPE and QK-norm as attention's Q and K prologues, row 5743; hook operands loaded by the producer, row 5741.) Gaps in JAX's Pallas fuser (`jax.experimental.pallas.fuser`, through `kernels/fused_gemm.py`) are fixed in Dew's JAX fork.

**Hook identity is what it computes.** A hook is a plain JAX callable traced into the kernel, so its identity is its traced program: a structural digest of the jaxpr at a fixed tile (each equation's primitive, operands, parameters, types and context, sets and mappings in canonical order, never its printed form), its side operands' layouts and dtypes, and the hook's axes and output dtypes (`tuning.program`; `grouped_matmul._GroupedLaunch.traced`, `attention_launch.hook_program`, which adds a differentiated hook's pullback). Two hooks share an identity only where they lower to one program. Every launch reads it to name its kernels and key its refusals (`tuning.KernelOp.identified`), traced once for each of the hook's callables while they live, at the op's layouts and the trace's configuration (`_TRACED`): a model's layers share their hooks, so a step traces each once, never per launch. The opt-in tuner's stored picks key on the same digest, so picks persist across checkouts for hooks that compute the same program at that tile, and a hook whose program at that tile differs never takes another's.

A hooked kernel's name includes a digest of the body Pallas traced (`report.kernels_renamed`). Two hooks can agree at the fixed tile and differ on a rectangular tile. The body also includes staged hooks and the derivatives a backward launch actually computes. A different body gets its own name, emission count and lowering. The launch's certification, derivation and refusal keys still use the fixed tile before tracing. The enclosing program's compile decides acceptance (`report.kept`).

The lookup key alone does not authorize a timing for a Mosaic attention forward with an output hook. Opt-in tuning records the configured program at the candidate's actual tiles and precision in the timing metadata. A live call may reuse the timing only if the tile is legal there and the program matches. Records without that evidence remain readable, not usable for this call. This does not change the fixed-tile certification or derivation identities above.

**Load contract per kind.** On sm90, loads belong to the producer warpgroup:
- KEY and TILE ride the K stream's ring;
- QUERY and OUTPUT load once per query tile;
- HEAD is a scalar.
Tokamax streams bias and mask tiles exactly this way.

**The risk retired first:** traced hooks lowering on Mosaic GPU layouts, forward and backward. Tokamax's sm90 kernel takes only bias, mask and softcap. The proof is softcap, ALiBi, documents and sinks on an H100.

GEMM's prologue and epilogue graphs are traced the same way, through jax's Pallas fuser and Dew's existing adapter (`kernels/fused_gemm.py`, which already carries multiple outputs through `out_dtypes`). The fuser's real limits are one fusible call per fusion, no Ref arguments, and some combinations of output groups and Ref writes. A new mechanism is built only for a capability those limits block.

## 5. Structure: adopted types, one representation per call

Rule 0 applies: use Splash's MaskInfo, with its empty/partial/full classes and prefetched next lists, for attention blocks. Use Megablox's `make_group_metadata` for groups. Use fla's chunk indices for varlen recurrence. These grow into Dew's, and no new builder is written beside them.

Where Splash runs (TPU), its MaskInfo runs as is, built by its own builder from the descriptor Dew hands it. The GPU mainloops take MaskInfo's classes, not its arrays, because those arrays are the dense map this section forbids:
- `data_next`, `mask_next` and `block_mask` are each `[heads, q_blocks, kv_blocks]`.
- They are built from a mask: a concrete one on the host (`_process_mask`), or a dense `[heads, Q, K]` device array whose entire mask its `partial_mask_blocks` hold (`_process_dynamic_mask`). At 131072 tokens that is 2³⁴ entries a head.
- A row's document ids are data on device, which neither builder reads.

On a GPU a call's visibility is Rime's spans (`rime.attention`'s per-query runs, document ids and packed key bits, which `attention_rime.rime_spans` forms from `KeySpans`), which its launch walks tile by tile, no dense map built.

- **One representation per call.** The static form picks it:
  - full and causal store nothing; they derive their ranges from indices;
  - spans: O(query blocks), emitted as contiguous runs of partial, full and partial; a call's key runs, several
    disjoint intervals a query (a decision row's options, `KeySpans`' `[B, Q, R]`), keep R intervals a query, each
    query block reading its runs' tile envelope, whole where one run covers a tile for every query, each tile
    masked by the union of its queries' runs (the Mosaic mainloop and the plain-JAX one; the Pallas-Triton
    mainloop refuses them);
  - indexed (NSA, DSA, MoBA): partial and full lists, O(query blocks × selected blocks). DSA, NSA and MoBA select per query, so the indexed form also has a token-granular variant: per-query key lists gathered into tiles by the load (a layout hook);
  - causal carries its alignment, to the first or last key, as a form parameter;
  - spans plus a tail TILE mask, for speculative trees.
  
  Work items may carry their own K/V source, so one serving call can mix decode rows reading the paged cache with prefill rows reading fresh keys.
  
  Never a dense map.
- **Static facts for the derivation; runtime plans for the work.** The derivation runs at trace time, so it sees only static shape and form facts: causal's skip fraction is about one half, a window's is width over length, an indexed form's is its declared selection count. Data-dependent structure (document ids, lengths, NSA/DSA selections) is built on device per chosen tile configuration, plan/run style (FlashInfer), so serving can capture it in a graph. The runtime plan orders work and builds lists; it never feeds back into the trace-time derivation.
- **The work list is per CTA's K/V stream.** Two consumers share it. A consumer whose rows skip a step still drains the pipeline's barriers (jax's epilogue loop).
- **Transposed lists for the backward** are contiguous only while each query's interval is monotone in the query index in the actual order. That's a property of the representation, not of the pattern's name: causal, windows, chunks and sorted documents have it. CrossDocuments with independently ordered query ids, and ragged per-query lengths, don't. There the builder uses a reversible query permutation (today's `query_order`), the indexed transpose, or the superset range with the in-kernel predicate, whichever measures fastest.
- **LPT order:**
  - on sm80, free: launch the last query block first;
  - on sm90, through the persistent scheduler. FA4 measured 4–14%.
- **GQA packing is structure:** a query tile's rows are (query, head-in-group) pairs, one builder for prefill and decode.
- **Recurrence's readout row selector is structure,** for DeltaProduct's substeps (which rows read the state).
- **vmap and derivatives:** vmap folds into rows. A kernel's first derivative is a kernel, and higher orders go through the reference route automatically, as `derivatives.linear_tangent` does today, with no refusal. `generation.linear_map`'s batch (`lanes.batched_pullback`) maps its pullback's lanes under the batch's name, as JAX maps its apply; under a name a manual mesh axis in scope also bears, it maps them unnamed so the map's sums over the mesh read the mesh, and runs only where that program equals the one its lanes take under the name: a pullback reading the name (an axis index, a `lax.axis_size` folded as it traces, a collective over it) or summing over that mesh axis itself is refused (`lanes.ShadowedBatchRefused`): name the vmap's axis apart from the mesh's, or sum over the mesh outside the map (rows 14278, 14342).
- **Groups and pages are tile maps as data.** Dense, grouped and paired products differ only in their map.

## 6. Toolkit and mainloops

**Whole rows and packed blocks.** When a reduction crosses the columns of a contraction tile,
`templates.rows` owns the standalone launch. A consumer supplies the elementwise operations
and their rounding points. One warpgroup holds a complete row in `scan.blocked` order.
A wide row reduces every column step before the output pass. Programs sharing a periodic
weight accumulate partial gradients by residue. Block transforms apply a live-row limit per
matrix, then place codes and scales along the chosen axis. Inputs and results packed along
the last axis use separate column ranges in the original matrix. Masked GMEM and indexed
scatter use Pallas Triton where Mosaic GPU cannot express the accesses.

**Toolkit, per generation, shared by every template.** It reuses JAX's machinery directly, with no wrapper that renames a native API:
- **Pipelines:**
  - sm80, sm86 and sm89: Mosaic GPU's cp.async pipeline, the mma.sync bundle's walk; sm120, and mma.sync on every device Mosaic moves blocks by TMA on, rings its consumer fills by TMA (`bundles.MmaFed`);
  - sm90/100: the bundles' persistent TMA rings (`ring_family.RingFamily`), a producer warpgroup or the consumers filling them (`fed.ConsumerFed`), their barriers, register reallocation and clusters; it tied Mosaic GPU's `emit_pipeline_warp_specialized` wherever both ran (mma-sync-family.md §3.3);
  - TPU: Mosaic TPU's pipeline and DMA.
- **One tile scheduler:** persistent grid, LPT, rasterization and swizzle, and split-K, stream-K and split-KV work lists. A work scheduler yields each program's ranges and ownership; a separate reduction and fix-up primitive supplies the partials' workspace, their completion and the combine and store, the combine's arithmetic the algebra's. Today: the planar snake (`tail.planar_snake`), and the balanced last wave (`tail.Tail`: the tiles past whole waves have their steps shared out, each program leaving its partial of a tile and the last of them to arrive at the tile's counter merging them in the programs' order, `Family.fixed_up`) on the dense kernel gradient and the dense product.
- **Machine primitives, only where JAX has none:** layout-aware coordinates and row vectors; the promoted, scaled `mma`.
- **The derivation's shared steps (§7):** the rows a register share holds, the deepest ring a block holds, the raster band.
- **One cost vocabulary** (`dew._rime.facts.Work`): an operation's work by unit (tensor-core FLOPs by mode, 16-bit, TF32 and FP8; CUDA-core fp32 operations, a product at `Precision.HIGHEST` among them; SFU exponentials; conversions) and its bytes by level (device memory, shared memory, and what XLA's fusion keeps on chip between its kernels, `Work.kept_bytes`, a TPU's VMEM at its rate), over `GpuTarget`'s facts, each unit's rate from them (`rates`; a unit a target states no rate of priced by none, and a form cheaper only where it does no more of that work). A derivation prices with it as §7 states. A form a template's algebra takes is priced by the tile walk's schedule on its tile (`walked`: its units overlapped, the longest unit's time); how the compile-time algebra pass prices an XLA program is docs/design/algebra.md §6.5's. No other per-operation price is to exist. One does today: a bit form's own (`bits.BitForm.price`, algebra.md §7.2), its integer issues on pipes `Work` holds none of yet (row 5386).
- **A kernel's work is read from what it emits, never declared** (hand `Work(...)` formulas and cost estimates are an antipattern, and the count is Dew's own walker, not Pallas's estimator). A kernel's issued work by unit and its bytes are read from its body by Dew's own walker over what it emits, a rule for each Mosaic GPU primitive and loop a kernel lowers, so the price and the kernel cannot drift; a primitive no rule prices fails the read, never counts as zero. What a call states of its cost to XLA still goes through `pallas_call`'s `cost_estimate`, filled from that walk. Its live values are to be read from its body too, by the register proposer (§7). (Today the register model states them by hand per phase, with fixed constants: row 5896.) The body gives a step's work; a launch's steps are its walk's (its grid and, for a causal or ragged walk, its spans), which no jaxpr's trip count states. Issued work stays apart from the model's FLOPs, which MFU reads. What stays stated is what no program holds, the timing rule: which units overlap and what a dependent step costs (§7's analytic model). (Today 28 hand `Work(...)` formulas and 3 hand cost estimates state kernels' work instead: row 5895.)

**One mainloop per overlap structure, one bundle per family.** CUTLASS and FA3 share the pipeline, scheduler and warp roles and keep a collective mainloop per kind and architecture, because the overlap structures differ. Here everything per architecture that is not an overlap structure is a `Family` bundle in the toolkit, a mainloop holds no math and no pipeline machinery, only the order of the bundle's steps around the algebra, and a template has one mainloop for every family whose overlap structure is the same, a separate thin one only where it is not.

*The rings* (`templates/rings.py`) are the toolkit's TMA rings, which the families and walks compose: a stream's slots (`Ring`, allocated by `ring`), a step's turn round them (`Turn`), the views a step's block is copied from (`viewed`), a producer's loads and its drain of every ring it fills (`streamed`, `drain`), a consumer's passing of steps it reads none of (`passed`), a step's slots (`Slots`, `WholeSlots`) and those beside a walk's or tile's once streams (`Beside`, `besides`), and a once stream's one load (`loaded_once`).

*The bundle* (`templates/mosaic.py` declares `Family`; `mosaic_sm80.py` and `mosaic_sm90.py` each give one, reached through `bundles.of`; `mosaic_sm100.py` gives tcgen05's (its stages and tensor-memory accumulators, `Tcgen05Rings`; over a CTA pair, `Tcgen05PairRings`; read back in chunks, `Tcgen05Chunks`) and `mosaic_tpu.py` a TPU core's (`Mxu`), each registered once in `bundles.COMPOSITIONS`, which the templates' launches read through `bundles.groups` and a tile's name through `bundles.named`) holds only what the hardware decides: its facts, and the issue code the hardware requires (the instructions, their waits, the accumulator's home, operand movement). Launch and pipeline control that more than one family can share (the walk's streaming and scheduling, the roles' arrangement) is shared toolkit code driven by the bundle's facts, never repeated in a bundle. Bundles are not fully declarative: issuing an instruction is code.

*A family is an issuer and an accumulator home composed with an execution policy*. The issuer and home are the instruction family's: its products and their waits, the accumulator's home, operand movement, its register and geometry facts and its tile legality. The execution policy is composed beside them: who loads (a producer's TMA ring, the consumers' own, cp.async), the rings' completion (consumer arrivals, tensor-core-ordered release), the roles and their budgets. A new GPU family is a new composition registered once, never an edit across templates: a template reads facts and steps, never a concrete family's class or name (K40). In the toolkit an issuer and its home is an `Issuer` (`WgmmaIssuer`, `MmaIssuer`, `Tcgen05Issuer`, `Tcgen05ChunksIssuer`, `MxuIssuer`); a policy is a `Family` whose issuer half the issuer composed with it gives, since its walks read that issuer's home (`RingFamily` and `ConsumerFed`: TMA rings a producer or the consumers feed; `CpAsync`: `emit_pipeline`'s cp.async, its accumulators in the pipeline's carry); a bundle composes the two (`Wgmma`, `WgmmaFed`, `Mma`, consumer Blackwell's `bundles.MmaFed`: mma.sync's issuer on TMA rings its consumer feeds, sm120's, tcgen05's three and the TPU's `Mxu`, each composed in the registry and named by no template). A home is by default the walk's loop carrying register accumulators, which a ref home overrides (wgmma's accumulator ref). A tile's bundle is the one it names for a consumer's share of it (`Issuer.specialized`: mma.sync arranges its warps by the share), and a tile's legality reads the bundle's facts (its cluster, a role's rows, its widest product), not its name. sm100's tcgen05 bundle is not yet composed this way. A bundle holds:

*Each device composes its bundles from components it states* (rows 4727 and 4738). A bundle is one choice of each component: a loader (cp.async; TMA rings a producer fills, multicast across a cluster; TMA rings their consumers fill), an issuer (mma.sync, wgmma, tcgen05, a TPU core's MXU), its accumulator home (registers, tensor memory) and its execution (warps, warpgroups, a 2-CTA pair). Each device states the components it has (`generation.Architecture`: the issuers it issues, most capable first; whether Mosaic moves its blocks by TMA; the multiprocessors its multicast reaches; whether its tensor instructions read block-scaled operands; its multiprocessor's shared and register budgets), and never by a generation's number: a capability Dew states no rule for takes what PTX's forward compatibility gives every NVIDIA GPU (mma.sync, cp.async, TMA), never an architecture-specific instruction. `bundles.groups` composes each issuer the device has with every loader legal on it (`bundles.legal`), most capable first, and a launch takes the first issuer whose bundle takes its call, so a call the device's own issuer refuses runs on the next (a B200's recurrence, and its GEMM's kernel gradients, on mma.sync's TMA rings), and no CUDA device from sm80 leaves Mosaic. A composition reuses its components and overrides only what differs (`bundles.MmaFed`: mma.sync's issuer on consumer-fed TMA rings).

*What a bundle states, and what a device states* (minimal bundles, the analytical models predicting accurately from the device's and the family's facts and the spec sheet). A bundle states only what makes its family what it is: its issuer and the shape of its products, where its accumulator lives and how it is read out, and how operands reach it. A device states its spec-sheet numbers and the few known facts no model derives (the clock it holds under sustained load, for one), each once, with where it was read or measured; an attached device's own attributes (its L2, clock, bandwidth and multiprocessors) are read from its driver, and stated only for a target compiled for without one; what the driver states only as a peak (the stream's plateau, a launch's and a hand-off's cost, the loaded clock) is measured once per part and stated (`Measured`). A measured fact is keyed by the physics it measures (row 14183): a step's latencies on XLA's path and within a kernel, a waited product's and a barrier's round trip are a die's at its clock (`Clocked`, `GpuTarget.clocked`), every part of that die at that clock reading them (an A100-SXM4's 40 GB and 80 GB parts, one GA100 at one 1410 MHz boost) and no part of another clock or power limit (a Workstation RTX PRO 6000 beside the Server Edition measured, a GH200 beside an H100 SXM); the memory system's facts (the stream's fixed seconds and plateau, a waited tile copy, a launch, a hand-off, the loaded clock) are each part's own (`Measured`). A part no measurement names states none, and its prices read no such term until its own is measured. Every other number a derivation or a price uses is derived from those by the models: no model term is a per-generation constant or a family's special case. (Today per-family register constants and producer floors remain, row 5896, and the receipt route tables of §7.)

*Cross-program waits* (row 4732). No program of a launch waits at a GPU-scope semaphore for a peer of the same launch the GPU may not have scheduled: a launch's programs are not co-resident unless the launch makes them so. A merge of several programs' partials is the last arriver's (`mosaic.arrived`: one GPU-scope acquire-release atomic a program, the program whose ticket is the last merging every partial in the programs' order, the count reset by it), and no program waits on another's turn: a deterministic sum is a launch whose programs own their outputs, or per-program partials summed in order (attention's dQ, dK and dV).
- **Facts:** the MMA's row unit (sm80 16, sm90 64, sm100 128, TPU 8 by 128 lanes), the shared-memory (VMEM) budget (a GPU block's shared memory, the half of a TPU core's VMEM a Dew kernel may scope, `targets.GpuTarget.kernel_vmem`: `targets.shared_budget`; a scope's barriers and semaphores take none of it; a TPU kernel whose launch's statement passes XLA's default scoped VMEM states its own limit at that statement, `mosaic_tpu.VmemRings.kernel`, and one within it states none), the register budget per role where the family budgets registers (`budgets_registers`: a TPU core does not, so its launches state none and a core runs one program), the MMAs a role may have in flight, and the stages and consumers its loader and roles allow.
- **Roles** (`roles(consumers, consumer, producer)`): sm90 a producer warpgroup and one or two consumers at `setmaxnreg` budgets, each consumer raised to its share of the program's launch pool at the launch's residency less the producer's, at most 248 (`raised_registers`, `raise_ceiling`; its plan's programs a multiprocessor, which its compile's minimum blocks fit: a raise to the whole register file held one program where two fit); sm100 an issuing warpgroup (a load warp and an MMA warp) beside the compute warpgroups; sm80 and TPU one role, its loads its pipeline's.
- **The walk** (`walk(streams, segments, step, carry, accumulators)`) streams each operand through the family's loader. Hopper and Blackwell use TMA into mbarrier rings with multicast across a cluster. Ampere uses cp.async rings over segments whose bounds may be traced. TPU uses the DMA of `emit_pipeline`. For every `(lo, hi)` segment, the walk calls `step(index, slots, carry, accumulators)` over the runtime range, releases each slot once the MMAs have read it, drains the pipeline and returns the carry and accumulators. The bundle owns the ring counters, phases, barriers and waits. Counters advance across tiles in a persistent loop.
  - `rings.stepping` normally takes one step per trip. The counter determines the slot and parity through `rings.Turn.of`. When a step is small compared with its waits, as in grouped GEMM, `unrolled` takes one full rotation per trip. Each of the `stages` steps has a constant slot. One parity applies to the whole rotation. The prefix and suffix each take one step per trip so no guard separates warpgroup products. Such guards can make ptxas serialize the products (C7514).
  - `rings.opaque` forms barrier and tile addresses at the point of use. Hoisting every constant slot's address across the persistent loop holds registers through the epilogue and can cause spills. Attention and recurrence keep one step per trip because even with this barrier their unrolled copies spilled. Blackwell's operand rings and tensor-memory accumulators use the same turns and drain protocol (`rings.drained` and `mosaic.rotations`).
- **The accumulator's home** (`accumulators(shapes)` within the walk): a wgmma accumulator ref on sm90, a register carry on sm80, tensor memory on sm100, VMEM scratch on TPU.
- **The issuer** (`issue(acc, lhs, rhs, *, transpose_lhs, transpose_rhs)`): mma.sync, wgmma, tcgen05, the MXU's dot, in place into a home; `product(lhs, rhs, shape)` the same into a fresh one, its value returned (attention's S and dP).
- **Operand movement:** `relayout(value, dtype)`, an accumulator's value as the next product's left operand in registers where the family can (wgmma's register A; sm80 with the relayout patch), else None; `stage(value, buffer)`, registers to operand memory otherwise (shared memory, or tensor memory for sm100's P).
- **Vectors and stores:** the accumulator's layout and a row's and a column's in it (`zeros`, `iota`, row and column broadcasts, masks; a column's index split into the part a thread's lane decides and the part its register decides, `column_offsets`, so a mask compares a constant per element against one bound a row, as FA3's does), whole loads (`loaded`) and stores (`stored`: the TMA rung ladder on sm90 and sm100, register rungs on sm80, a BlockSpec out on TPU), a ragged tile's predicated load and row-count store.

*Seams beside the walk* (K40; each stated as it lands):
- **Launch edges (programmatic dependent launch).** A native Mosaic GPU launch on sm90 or later waits
  for the preceding grid's writes before consuming them and triggers dependents at the end of its work
  (`bodies.dependent`). Launch-private setup and address calculations can precede the wait. So can the
  dense GEMM's L2 prefetch hints for its first matrix blocks (`mosaic_gpu._prefetched`): a hint supplies
  no value to the program and does not make an unfinished producer's writes visible. In split decode,
  the merge must still read the preceding walk's partial outputs and statistics after the wait.
  The attention backward already prices its fused and two-launch forms (`MosaicBackward._cheaper`);
  it sums the separate launches' prices, not a predicted saving from overlap. Typed readiness and overlap
  pricing for a particular producer/consumer pair remain open (5487, 14190).
- **Memory effects.** Upstream Pallas's own: element-wise atomic adds into global memory (`plgpu.atomic_add`; a family's `added` on sm80, TMA's reduction from sm90 on), a tile's partials published to the program that merges them by an atomic ticket at the GPU's scope (`mosaic.arrived`, `fixed_up`), a deterministic add's turn by a semaphore (`plgpu.semaphore_signal` and `semaphore_wait`, `memory_scope="gpu"`, `ticketed`), and shared memory written by threads made visible to TMA's reads by `plgpu.commit_smem`'s async-proxy fence (sm90 on). No fork API of its own: the ticket is inline PTX through Pallas's `inline_mgpu`. The mainloop places the effect; the algebra supplies the combine.
- **Products in flight.** A walk keeps `Family.in_flight` steps' products running past their step (warpgroup MMA one, CUTLASS's `K_PIPE_MMAS`; synchronous products none), each holding its stage until done. A walk counts a step's product groups as it traces (`issuer.committed`, `commits`: its completion tokens) and waits until no more than `in_flight` steps' groups are pending, so a step that issues several products (a recurrence's, attention's) releases its slots only once all of its products are done, at any depth.
- **A tile's walk plan** (`mosaic.Walk`): its streams' views, its step or segments, a prologue whose own loads from global memory run beside the streams' and whose value each step takes, and its once streams (`Walk.once`), each loaded once and read by every step beside its own blocks. A launch runs it on its roles (`Transport.run`, its once streams' allocations `once`), a persistent launch's tile the same plan whole through `persist` (`Walk.persisted`: its segments, prologue, once streams and read; a tile's once views its schedule's, `persistent.Scheduled.once`, held one deep at the tile's turn across the tiles): one owner of how a template's walk executes. A family holds a walk's once streams apart, one deep (a TMA producer's, a consumer-fed bundle's), or folds them into its walked streams (a TPU core's); a cp.async pipeline refuses them, as do tcgen05's persistent tiles, whose products and read are two roles', and ping-pong tiles, whose partner passes them.
- **Barrier placement on cp.async.** A step waits once and fetches into the slot the previous step read, so the one barrier orders every copy (`mosaic_sm80._streamed`, Dew's own schedule, and no auto barrier before a copy a warpgroup barrier already orders).
- **Named axes** (`templates/axes.py`, the view vocabulary's first part): a template operand's axes by launch name, and what a launch takes of it axis by axis from facts it states by name (`named`: a block's extents or origins; `placed`: a view's slices, a step's block indices; `blocked`: a step's block of a view at its block indices, which a GPU ring's tile, `rings.viewed`, and a TPU core's copy, `mosaic_tpu.Streams.copy`, both read). Every GEMM backend's launch reads them (Mosaic GPU, Blackwell, TPU, Pallas-Triton).
- **Copy legality** (`templates/copies.py`, the view vocabulary's copies): what an asynchronous copy between global and shared memory takes, stated once: a row of whole 16-byte units (`ROW_BYTES`, `whole_rows`: a tensor map's inner box and its strides, cp.async's widest piece), at most 256 elements a dimension of a tensor map's box (`BOX_ELEMENTS`), shared addresses aligned to 128 bytes (`SHARED_ALIGNMENT`). A staged output's chunks (`stores`), a GEMM's partial loads (`grouped_matmul`), the selective scan's state rows (`recurrence_chunk`) and the register model's address patterns (`resources.addresses`) read them. Tilings and partitions (a block's extents by axis, a tile's shares by consumer and cluster) remain each template's own (row 6131).
- **Prepared operands** (`templates/operands.py`): one protocol a template's products take their operands by: a shared-memory tile as the parts its products take (`Parts`), or a register value staged into its product's buffers (an fp32 value as its formed parts, buffers reused by last use) or taken in registers where the family's products read them there (`Issuer`). The recurrence issues through it; attention's (array, exponent) parts and GEMM's promoted steps are to move onto it.
- **Collective topology** (`mosaic_sm100.Topology`): the CTAs one product spans. A pair's leader issues each tcgen05 product over both CTAs' rows into both's tensor memory (allocated together), each CTA loads its rows of one operand and its half of the other's (leader-tracked partitioned copies), commits arrive at both, and an accumulator is free once both have read theirs (a cluster read barrier). The ring, the accumulators and the launch take it; the Blackwell GEMM's pair tile is 256 x 256 (CUTLASS's 2-SM UMMA). Mosaic GPU's interpreter models no collective product, so a pair runs on a B200 alone.
- **Launch and allocation description** (row 6131). Each launch's planner and its emitter read one description of its allocations by lifetime, built once by the template: GEMM's `Allocations`, attention's `(scoped, streams, after)`, recurrence's `shared_allocation`, the selective scan's `forward_allocations` and `backward_scratch`. The planner sizes it as a `resources.Scope` (through `resources.plan` where a `resources.Launch` carries it, e.g. GEMM's; the selective backward's `staged_bytes`), and the emitter allocates it (through `Family.scoped`, e.g. attention's and recurrence's; the selective backward's `scratch=`). An extent rounded up to whole blocks is `axes.whole`, the partition vocabulary's one round-up.

*The mainloops by overlap structure.*
- **GEMM: one for every family** (`gemm/mosaic_gpu.py`): stream A and B, issue into the accumulator's home, finish into the epilogue; sm100's MMA-warp issue is the bundle's roles and issuer, its tensor-memory accumulator the bundle's home, the epilogue reading it back through the bundle.
- **Recurrence: one** (`recurrence/mainloop.py`): its chunk's product DAG through `issue`, the carried state in the bundle's home. Its training pass's launches are `recurrence/mainloop_backward.py`'s, on the same launch machinery; the plan of a call's launches, forward and backward, from which the template derives its tiles and decides what it takes, is the template's (`recurrence/template.py`: `planned`, `holds`, `backward_holds`).
- The duplicate gates run on every mainloop and bundle: no mainloop repeats toolkit code.

*Gotchas the bundles own* (measured): a ring's load is waited for once, a second wait taking the barrier's next phase (sm90); a walk of two loops into one wgmma accumulator, the first empty, faults on an H100 under jax 0.11.2, so a skeleton's masked and whole tiles are one walk chosen a tile at a time; an sm80 zero store needs an MMA-laid zero, and sub-8-row register loads have no layout; Mosaic's warpgroup lowering takes no `is_finite` (the algebra's `finite` is `|x| < inf`).

**Mainloop, per template per overlap structure.** It is built from the toolkit and the algebra, and its parameters are the derivation's outputs (§7), never a searched space:
- consumers;
- cooperative (split M, so register-A prologues need no duplication) or ping-pong (the epilogue overlaps the next tile);
- cluster shape and the multicast operand;
- stages;
- Dv split;
- the epilogue overlap;
- for recurrence, its launch DAG: a fused or split solve (FlashQLA's fused prologue and fused scan against fla's four launches), and sequential or parallel state passing, chosen by B·H. Its sm90 shape includes a compute-producer warpgroup role, like FA4's correction warpgroup.

**Every accelerator.** The templates target every accelerator Dew runs on, on par with the best framework on each. A mainloop claims an instruction family, never a list of devices: on any GPU of a family it has a mainloop for, seen or unseen (a B300, sm103, is in sm100's tcgen05 family), the template compiles the kernel it derives from that device's facts, and runs it by default. The family is the compute capability's (`generation.family`), and the facts are the device's own attributes, read free at runtime, with its family's (`generation.architecture`) and the device's stated facts (above). **A new generation's bring-up** follows, and is the maintainers' work, never the user's: its device facts stated with their provenance; its new resources as bundle facts the models read (a new instruction family's one bundle, and a thin mainloop only where its overlap structure differs); a whole-step table of its rows; and the template as its default, a faster measured reference declared only as an interim route (§7). Correctness on a new member comes from the hardware-free gates for that exact target: its deviceless compile, the resource check (§7) and the interpret checks. The scoreboard GPUs validate the family and the derivation, one measured row per family. Only a GPU outside every claimed family runs XLA.

| Mainloop | Backend | Claims (family) | Instructions it relies on | Scoreboard GPU of the family |
|---|---|---|---|---|
| Ampere | Mosaic GPU | mma.sync (sm80, sm86, sm89, sm120, every 8.x/12.x and every NVIDIA GPU past Dew's rules; beside wgmma and tcgen05 where a call refuses theirs) | mma.sync, ldmatrix, cp.async or TMA | A100; A10 or RTX 3090; L4 or RTX 4090; RTX 5090 or RTX PRO 6000 |
| Hopper | Mosaic GPU | wgmma (9.0) | wgmma, TMA, warp specialization, clusters | H100 |
| Blackwell | Mosaic GPU | tcgen05 (10.x/11.x: B200, B300, ...) | tcgen05, TMEM, 2-CTA | B200 |
| TPU | Mosaic TPU | v5e, v6e and later | MXU, DMA pipeline | one chip per generation |

The Pallas-Triton backend serves the mma.sync family's calls that its Mosaic mainloop refuses, and other vendors' GPUs, sharing the template's algebra and derivation (§0).

- **sm120 (consumer Blackwell: RTX 50, RTX PRO 6000) has no tcgen05 and no TMEM.** Its tensor cores take sm80's mma.sync forms (with FP8/FP4 additions), so it is in the mma.sync family and runs that family's mainloop, not the tcgen05 one.
- **sm86/sm89/sm120 differ from sm80 in shared memory per SM** (99–100 KB a block against the A100's 163 KB) and in SM count. So their derived tiles follow the device's own shared memory and SMs (`generation.shared_budget`, `runtime_facts`), and their family's scoreboard rows are measured, not inferred from the A100.
- **sm75 (T4) and older** are outside every claimed family: no bf16 tensor cores. They run XLA.

Each mainloop's shape comes from the fastest known kernel on its hardware, built rung by rung against it:

| Generation | Attention | GEMM | Recurrence |
|---|---|---|---|
| sm80, sm86, sm89, sm120 | jax mha and FA2 | CUTLASS's sm80 multistage kernels and cuBLASLt's choices | fla and FlashQLA |
| sm90 | Tokamax Mosaic first, then FA3's ping-pong and intra-warpgroup overlap | CUTLASS's cooperative and ping-pong with clusters | FlashQLA |
| sm100 | FA4 (the TMEM correction warpgroup, 2-CTA backward) | CUTLASS's sm100 (tcgen05, 2-CTA) | — |
| TPU | Splash, ragged paged attention | Megablox | the TPU chunked kernels |

On TPU, mainloops follow Splash, Megablox and ragged paged attention: no warp roles, MXU tile shapes, and shared structure and hooks.

**Pallas Triton is deprecated upstream** (jax 0.11.0, commit c486c9d98, 2026-07-13) and runs on Dew's pinned JAX fork, which carries it as Dew's maintained backend for hardware Mosaic GPU does not reach and for the NVIDIA cells where Mosaic isn't ahead (§0).

**Mosaic GPU has run on Ampere since jax 0.11.0**, through `plgpu.mma` (mma.sync), cp.async and ldmatrix layouts (verified in jax 0.11.2.post4). Its pre-Hopper limits:
- emit_pipeline handles inputs only, and they must be in bounds;
- cp.async doesn't predicate out-of-bounds accesses;
- there is no f64 MMA.

**Measured (A100-SXM4-40GB, jax 0.11.2.post4, 2026-10-21; one session, CUPTI):** Mosaic GPU on sm80 was not at par, and these are the gaps the mma.sync bundle closes. The probe used the plainest kernels jax's examples give on the Ampere path: one warpgroup a program, `emit_pipeline` with swizzled cp.async tiles, `plgpu.load` into the MMA layouts, `plgpu.mma`.

| Workload | Pallas Triton (best) | Reference | Mosaic sm80 (best) | Mosaic / best |
|---|---|---|---|---|
| Attention forward, Qwen3-8B 1×8192 causal | template 3.41 ms; jax mha 3.50 | FA2 3.43 | 3.94 | 1.16 |
| GEMM 4096³ | 0.515 | cuBLAS 0.53 | 0.715 | 1.39 |
| GEMM 8192×4096×24576 | 6.45 | cuBLAS 6.38 | 9.70 | 1.52 |
| GEMM 512×2048×1536 (MoE expert) | 0.0257 | cuBLAS 0.0274 | 0.0356 | 1.39 |
| GEMM 2048×2048×1536 | 0.0728 | cuBLAS 0.0726 | 0.0856 | 1.18 |

Mosaic lowers and compiles in 0.9–2.9 s against Pallas Triton's 0.4–0.8 s. The causes, as measured:
1. P can't move from the accumulator's layout to the left operand's in registers: Mosaic's layout inference finds no assignment for that cast. So P goes through SMEM every tile, where FA2 reuses the accumulator fragment as the A fragment.
2. One warpgroup a CTA. A two-warpgroup kernel fails because emit_pipeline's SMEM isn't a thread-collective allocation, and pre-Hopper emit_pipeline takes inputs only, so no larger CTA tile shares its B operand.
3. A GEMM at equal tile and warps runs 1.35× Pallas Triton (128×128×32, 4 warps, 3 stages). The schedule within a K-step (synchronous mma.sync, ldmatrix interleaving, cp.async waits) is the likely cause; unconfirmed without ncu.

**Decision:** every NVIDIA family's mainloop is Mosaic GPU, sm80 included. Causes 1 and 2 are fixable in Dew's JAX fork, since Mosaic GPU's layout inference and `emit_pipeline` are Python (`jax/experimental/mosaic/gpu`, `jax/_src/pallas/mosaic_gpu`). The fork is Python plus Dew's own builds of the CUDA plugin (Mosaic GPU's custom call and launch path); jaxlib is stock.

A second copy of the algebra written in triton.language is not an acceptable answer.

**Boundary tests.**
Two measures decide whether a mainloop lands and whether it replaces a route: the accuracy gate (check 1 against float64, and the stability suite), and performance, compute time and peak memory, on the operator rows and the model step. No code-equality or bitwise agreement between implementations is a gate; a bitwise comparison of two mainloops in interpret mode may stay as a cheap debugging aid, never blocking.

The same holds for a launch that joins several products' contractions end to end into one accumulator (`chained.Chained`: a multi-matrix input gradient, row 8282). Its contract is a GEMM's over the joined depth: check 1 against float64, and finiteness wherever float64 and the plain float32 program are finite, which its flagged tiles' bounded replay keeps (`chained.guarded_walk`). It is not each product's float32 sum combined in the plain program's order. A finite cancellation across a product boundary (1, then 2^30, then −2^30) comes out of the one accumulator as it would from a single GEMM over the same depth; that is the reassociation every contraction's walk makes, ruled no defect on 2026-11-19 (base review c3b97e20f F1).

1. **Check 1 per mainloop**, in interpret mode on a CPU and compiled on a GPU, and the stability suite.
2. **A same-schedule reproducibility test**: in deterministic mode, one mainloop, one schedule, the same bits run to run (determinism, not a comparison of implementations).
3. **Zero cost, per scoreboard row,** in compute time and peak memory: with no hooks, at a given configuration, the template runs within noise of its named comparator:
   - sm80: jax mha, then FA2;
   - sm90: Tokamax Mosaic, then FA3.

   A variant's scoreboard row also names the best kernel for that variant: FlagAttention's Triton kernels for MiniMax M3's sparse attention, parallel NSA, split-KV and paged decode (they run on NVIDIA, AMD, Intel and several other vendors' accelerators); FlashMLA for MLA and DSA.

   Today's A100 forward meets this at the best configuration (template 1.730 ms vs jax 1.709 ms, causal). It misses at some configurations: V loaded early stays live through the softmax, and the fix is being measured.

## 7. Choice: the one kernel each template derives

**No kernel tables, no config spaces and, in the end, no selector**. The end state is one implementation per operation, the template, and one kernel per call: the template derives it (tile shapes, stages, warpgroups, resources, and the formulations of §3) directly from the device's and its Family's facts and the call's shape. That derivation is the first piece of the megakernel's scheduler (§0). Scoreboards and profiles are evidence that finds a derivation's or a kernel's defect, never a derivation's input (fitted constants, a region a pick is bounded to); what a measurement routes is the interim default route's (below). No lookup table, sweep or measured ranking picks a config. A derivation may take the least-priced of the few legal values its rule leaves (a split count, a narrower tile), priced deterministically by the one cost model (§6) from the device's and the environment's facts: that pick is the derivation itself, not a ranked config space.

- **Interim:** today's typed selector (`selection`, `generation.route`) keeps serving the hand-kernel and external routes until each is deleted (§9), each on the cells the routes below declare. The Triton launches take one tile from facts, unextended, until their templates replace them.
- **A GPU outside every family the template claims** (§6) runs XLA by a fixed capability rule, not a measured choice. Where XLA beats the template on a claimed family's GPU, that's a template defect to fix (§6, "debug where XLA wins"); until it is fixed, XLA holds that cell by its receipt (the default route, below).
- **Legality is the hard constraints; the derivation meets them.** A config is legal where it fits shared memory, registers and TMEM, and respects layout and instruction rules (`Template.legal`). Registers are held: a consumer's threads hold their accumulator and fragments in the registers their role has, since a derived kernel never spills. The derivation returns one legal config for the call or none, and with none the launch refuses the call with its reason. A pin may name any legal config, and nothing else.
- **Registers: the model proposes, the assembler certifies** (certification is a second pass that must stay cheap, and it replaces the gate's register model-agreement checks). A launch's register model proposes its tile and ptxas certifies it at the kernel's own compile, refusing a config that spills or whose warpgroup MMAs ptxas serializes (`assembled.SERIALIZED`, read from the compiled call's notes) and deriving the next, each kernel assembled once on a start, so no register model is the run-time judge of a launch and none is held to agree with ptxas. A refusal steps its launch by retracing the outermost program, once a settle round with every launch it refused stepped at once (`refusals.settled_trace`; a program lowered at a refused config lowers afresh, `refusals.lowered_aside`, as it does where another caller commits a refusal after this trace took the config): the trace has bound each launch's config as its derivation read the refusals, and JAX's trace cache keys none of the registry those are read from, so nothing short of a fresh trace unbinds one. Before the program compiles again, each stepped launch's kernel compiles alone, stepping again past each that spills, so the program's one compile after them is the net (`report._stepped_alone`: an sm100 step's step-down took 18 s of its 30 recompiling the whole program at each step, row 5359; a launch that cannot compile alone steps at the program's compile). The retrace runs past JAX's trace cache with Dew's own caches warm: a fresh trace forced once after each outermost program's first (none refused) of a causal transformer's training step (2,048 wide, 16 heads, an 8,192-wide MLP, four sequences of 4,096 tokens), compiled ahead for a compile-only H100, took 3.6 s at 8 layers and 6.3 s at 2, against first traces of 12.4 and 28.6 s and whole compiles ahead, those forced traces among them, of 38 and 45 s. A start that already sees the stored refusal avoids the retry, reading it as it traces. Certification compiles a launch as its program runs it, a training call's forward with its outputs live beside its pullback, so it assembles the bodies the program does; where the program's compile still refuses a config, that refusal is the launch's stored verdict, the program's compile the authority over an alone compile's acceptance, so a later start refuses it at trace. The one exception (row 14178): a relowering that launches every refused config again (a launch whose derivation does not read its refusal, named as such, `report._untaken`) keeps the program it compiled, its spills misses not stepped and its refusals stored nowhere a running job reads (a compile-ahead replay and every process seeded from this one derive the program it keeps); that launch's derivation is the defect, and the CPU compile gate, compiling its derived kernel, refuses its spill. The CPU compile gate holds that certification: each emitted form a family runs, at its derived tile, compiles through ptxas at the cap its launch runs at (`RegisterModel.cap`: its role's `setmaxnreg` raise at that residency where the compile honors raises, its program's entry share where it does not), spills nothing and allocates no more registers than that cap, or the gate fails (`tests/kernel_compile.py`). ptxas is not monotone in the cap (a cap too small for a wide warpgroup MMA is ignored, and a kernel spill-free at 192 and 216 registers can spill at 208), so the gate compiles at the caps a launch runs at, never a searched least cap. No pass by declining calls: every form a family runs derives a tile at the gate's shapes.
  That is the safety check, and only that: a spill-free cap proves a kernel launches without spilling, not that it runs fastest there. Speed is the timing receipts' to say: wherever a model change moves a derived tile, the moved tile is checked against the receipts before it is called no slower.
- **The derivation's form, one for every template.** A launch states:
  - `Template.derived(ba, target) -> Config | None`: its one config, from the device's facts (`generation.GpuTarget`, read at runtime), its Family's facts and the call's shape. None refuses the call, and `eligible` reads it.
  - `Template.legal(ba, config, target) -> bool`: the hard constraints, the only check of an explicitly named config (a test's `launch.replace(config=...)`).
  - `variants(ba)`: the derived config first, then a few legal neighbours, the only configs the opt-in tuner times, each proven against the gate in the launch's tests.

  The steps every Mosaic GPU derivation shares live in the toolkit (`templates/mosaic.py`): the rows a consumer's register share holds (`held_rows`); the deepest ring a block holds, at least the walk's busy depth (`deepest`, CUTLASS's StageCountAutoCarveout rule); and the raster band (`band`). The Family facts they read are `consumers`, `role_rows`, `registers(consumers)`, `programs(consumers)`, `scalar_registers()`, `column_unit`, `depths`, `widest_product`, `copy_extent` and `operands_in_registers`; the shared memory a block holds is the device's (`generation.shared_budget`), not the family's. A fact a derivation needs that no Family states, and that no program, compiler or model can derive, is added to the bundle (§6: what a bundle states), never to a template.
- **Each rule of the derivation names the fact it reads.** GEMM's Mosaic launches are the first (`mosaic_gpu.derived`):
  - shape: the balanced tile within the consumers' registers. An accumulator of A elements the registers hold (`mosaic.held_area`) reads its operands 1/rows + 1/columns times a FLOP, least at rows = columns = √A, which whole roles and the Family's widths come near rather than reach (two wgmma consumers' 128 × 256 reads 9/768 a FLOP where 256 × 192 would read 7/768): so rows are √A in whole roles, at most the call's rows or, where the rows split into groups, half a group's (each group takes one partial tile more, which at half its rows adds at most a third of its work); columns the widest dividing the call's width, at most the Family's one product's, that A holds at those rows; rows then the most the registers hold at those columns. On today's families the rule comes to 128 × 128 for mma.sync's one warpgroup (its four warps split the rows, each reading the columns' block whole, so 64 × 256 read 1.7× the shared memory a FLOP) and 128 × 256 for warpgroup MMA's two: results of the rule, never its inputs. No table or measurement picks the shape: a tile that cannot stage busy gives way to the next narrower or shorter one;
  - step: the Family's widest depth that divides the call's, a shallower one before fewer rows;
  - programs: as many a multiprocessor as the register file holds at the Family's budget for its consumers (`Family.programs`), which comes to two of mma.sync's one-warpgroup programs, eight warps as cuBLAS's Ampere kernels run, and one of warpgroup MMA's, whose roles split the file. Each stages its share of the multiprocessor's shared memory (`mosaic.program_shared`), and the launch runs that many programs a multiprocessor;
  - stages: the deepest a program's share holds, at least those that keep the walk busy (one loading ahead beside the one consumed, and the one in flight where the Family keeps products in flight);
  - cluster: where the rows split into groups and a group averages a row tile's rows, as many multiprocessors a cluster as the Family's cluster takes (`cluster`: wgmma's TMA multicast to a pair, CUTLASS's grouped GEMM's and cuBLASLt's H100 choice), each running a row tile of one group, which load the group's matrix block once between them (a group spanning two row tiles alone reads it twice: 3.28 GB of DRAM against 2.72 GB at Kimi Linear's gate_up, NCUBYTES1-h100). Each multiprocessor's tile, stages, staged bytes and registers are as alone, so legality is unchanged; the band counts a cluster as one program of its row tiles;
  - band: the power of two nearest below the band that reads each operand fewest times over a wave of every program the multiprocessors run: √(programs · rows / columns) for balanced blocks, or wider, programs over a group's row tiles, while a wave still spans each group's row tiles whole. It is at most the call's column tiles;
  - walk: the tiles of one unscaled dense product walked alone are ranked by its launch's own walk (`pricing.SplitWalk`) rather than by reads a FLOP at a full wave: the last wave priced at a full wave's sharing, the epilogue's stores after a tile's products or, where its tiles take two accumulator turns, under the next tile's. Two consumers of a Family whose producer loads every tile (`takes_pingpong`) are derived both cooperative and ping-pong (each consumer a tile of its own, held in one consumer's registers, its epilogue under the other's products), and the walk priced less is taken.
  - turns: a family holding its accumulators in turns (tcgen05's two in tensor memory) and taking one too (`mosaic.Family.turned`) is derived at one turn beside its own where its tile is narrower than its widest product (`Tiles.turns`): tensor memory then holds the wider tile, its epilogue holding the products until it has read the turn (an exactly summed product's 256 columns beside their running sums, an MXFP8 pair's beside its scale rings, as CUTLASS's block-scaled 256-wide tiles take one accumulator stage). The walk priced less is taken (a grouped or block-scaled call of one product a step compared by its walk too), the family's turns at a tie or where no walk is priced.

  A TPU core's launch is the same launch on the MXU's bundle (`mosaic_tpu.MXU`), derived by the same rule from its facts: its accumulator area is what its VMEM budget holds of the fp32 accumulator and a step's product (`Issuer.held_area`), its steps doublings of the MXU's side to the deepest its rings hold, and the planner fits its two-slot rings (`Transport.ring_slots`) beside the values Mosaic TPU keeps in VMEM (`Issuer.value_scratch`). Its persistent walk pipelines across tiles: a tile's last step copies the program's next tile's first blocks into the slot it leaves (`mosaic_tpu.Ahead`), and a launch whose every store is a whole tile stages each output in two slots, a tile's copy out running under the next tile's walk and awaited at the next tile's store, after that one's copy starts, so the slot a store writes holds no copy in flight and its tile is written as computed (`mosaic_tpu._Copies`), which the planner counts; a tile's first copy and its store were otherwise each a wait of its own, the gap the v5e's short walks showed against XLA's dot.

  A rule that a measurement shows is wrong is corrected as a rule from facts, never by a table entry or a fitted constant.
- **The opt-in tuner times variants of the derived kernel**. `KernelOp.variants(ba)` states them: the derived config first, then a few legal neighbours. The tests prove each variant (the gate holds at every one at the tested shapes, `tests/tuned.py`'s `each_config`), so the tuner only times proven configs and makes no runtime accuracy check. Picks are stored per device kind beside the compilation cache. Ranked config spaces, fitted cost terms and route ranking stay deleted.
- **The analytic model's terms**, one schema for all templates; of them, a kernel's work per pipe, its bytes and its live values are read from its body (§6), and the rest is the timing rule no program holds:
  - work per pipe and bytes per memory level;
  - tile, stage, warp and cluster geometry;
  - residency from shared memory and registers, with hook register pressure;
  - Little's-law latency hiding;
  - waves and tail;
  - raster and L2 reuse;
  - epilogue overlap;
  - the skip fraction from structure;
  - serial chain length and independent chains, since the recurrence scan is latency-bound at few heads;
  - the GPU's facts as dimensionless ratios.
- **The template is the default route; vendored kernels and XLA are references until it beats them** (the fastest route stays until the template catches up, which it must; the template's shortfall is the work). A call's default on a generation is the fastest kernel measured for it there, declared from its receipt over the shapes the receipt timed; a declared route to a reference is interim, and ends where the template beats it. A declared cell is a device generation's, never an instruction family's (one family's generations part in speed against their references: an A100's dense forward at parity where an A10's is 1.28x behind), and a generation no receipt timed takes the template. A kind of call moves to the template whole where the products any receipt timed of it are at parity as a whole (their geometric mean within 5%), in time and peak memory where measured, a lagging product a cell of its own (a template replaces a reference route at parity: within `generation.PARITY`, 5% either way, its peak memory measured beside it); while it does not, the products it timed at parity are the template's, each a cell of its own over the rows it was timed at (`grouped_cells.Scoreboard`). A call whose arithmetic its program owns (a quantized model's rule over attention's products) runs the kernels its owners name ahead of any declared cell, whose receipts timed kernels of whole products (`selection.Op.owners`); a call that names its kernel, or orders its own, keeps it. A vendored kernel (CUTLASS, FlashAttention, cuDNN, the Triton references) declares its legality like any launch. Where it or XLA beats the template, the loss is the template's defect: the profile finds why and the template is fixed; the reference is deleted where the template matches it on the gate. CUTLASS's grouped GEMMs (`grouped_cutlass.CutlassGmm`, `CutlassTgmm`) are the first. The grouped GEMM's launches sit in one `selection.Op` (`grouped_matmul.GROUPED`) in a fixed order, the template first on every cell: Mosaic GPU, the TPU's launch, then XLA's ragged dot where they cannot run a call. An old route keeps a cell only where a receipt shows it faster, in one declared list, a field of the op (`selection.Op.declared`; the GEMM's `grouped_matmul.DECLARED`: device generation and kind of call, such as 'grouped forward' or 'dense input_gradient', each with its receipt), which shrinks as the template wins. CUTLASS's grouped GEMM is a production route on the cells where it measured faster, as FA3 is for attention (Hopper's grouped forward and input gradient), and runs elsewhere by name alone. A declared cell whose old route cannot run a call (CUTLASS not installed) runs the op's order. Nothing is ranked at runtime.
  - A receipt is evidence for the shapes it measured. Attention's fp32 cells were timed at 1 x 1024 tokens; an RTX PRO 6000's bf16 cell at 1 x 4096 and 2 x 8192, widths 64, 128 and 256, 32 query heads over 8, causal and full (its 1 x 4096 d64 causal call retained from an earlier sampled check), where the fastest qualified forward infers, FlashAttention-2's at 64 and 256 wide and cuDNN's at 128, and the template trains: every reference's training there failed check 1, did not compile (cuDNN's at 256) or planned past 40 GiB (xla's at 2 x 8192), and the template's held check 1, its training timed qualified at 64 and 128 wide and untimed at 256; a B200's from 256 to 32768 tokens. The A100's 16-bit cell holds its sweep exactly: its six (rows, tokens) pairs from 4 x 1024 to 1 x 32768, widths 64 and 128, 32 query heads over 8, causal and full; there FlashAttention-2's forward holds check 1 and its training does not, so the cell infers on it and trains on the template. The H100's holds the same pairs and widths from a GH200 sweep, where FlashAttention-3's forward and training both hold check 1 and are faster at every one. A call outside its kind's shapes is a cell of its own that none declares, and it takes the template (`attention_kernels.MEASURED`).
  - A route that holds a call's scores whole (jax.nn's xla attention) is preferred only where its footprint fits the device: its training step at the call's shapes as XLA's memory analysis of its compile states it (its arguments, its outputs past their aliases and its temporaries), within the device's memory (`attention_kernels._dense_fits`, `generation.device_memory`); a call within the device even with every value its traced step makes held at once fits with no compile (`_dense_bound`). That memory is an attached device's allocator limit, an assumed GPU's datasheet memory, or a CPU's share of the process's memory. Where both routes fit, the declared cell's time decides; where xla doesn't fit, 'auto' and a declared cell take the template, its temporaries growing with the tokens, not their square (row 5283). The fit is the route's preference, not the kernel's legality: a call naming xla runs it past the memory of the device it traces for, as a step compiled ahead for a larger device does (row 5323).

## 8. Determinism, D and the backward

- **The attention backward is Rime's launch's** (§3): dQ summed across key tiles by atomic adds by default, in a fixed order under the deterministic flag, each key tile's program summing its group's dK and dV.
- **The default is the fastest form that passes both checks, atomic where that is faster**. Deterministic mode is one flag away and gets the same accuracy and speed gates. The fused ticket form, once proven, makes deterministic mode cost what FA's 5 products cost. The scoreboard measures both modes.
- **D** is the delta pre-pass (§1).
- **Every reduction in §3** (hook parameters, dbias, norm weight, split-K, split-KV) takes the fastest merge that passes both checks by default, atomic where faster; deterministic mode takes a fixed-order merge.
- **FP8 products** promote as §3's product declaration states (`product.eight`, `Product.promoted`), held to testing.md's FP8 product contract.

## 9. One owner per math, and the deletions

- **The portable CPU and TPU path is the algebra, run by a plain-JAX reference mainloop,** not a second implementation. Each template exposes it as one public `xla_mainloop(config)`, held to check 1 as every mainloop is (§6). Check 2 holds the native kernels as built: a GEMM's output element by element within its exact products, summed as the tensor cores sum them and rounded once into the output (`tests/native_certificates.py`), and the recurrence template's launches record by record against its step (`tests/recurrence_witness.py`); attention's are Rime's own gates. Tests hold every template to independent oracles:
  - naive softmax attention;
  - the token-by-token recurrence update;
  - `jnp.dot` at float64;
  - the releases' own code.
  
  So no check compares the algebra with itself. `chosen(reference)` keeps meaning the naive oracle, never the algebra's plain-JAX mainloop.
- **One hook system** (`templates.hooks`, §4): attention's hooks, a GEMM's and the fuser's stages are each a `Hook(fn, sides)`, one identity tracer's and one lowering check's. A recurrence's `Hooks` are its transition's static forms (§12's transition values), algebra rather than hooks.
- **Deleted when each one's scoreboard row is met:**
  - `decode_attention.py`: deleted with the attention templates, Rime's decode the GPU default;
  - the hand Triton attention and the paged arms;
  - `fla_gdn.py`, `fla_kda.py`, `mamba_ssd.py`, `ssd.py`, and the portable chunk math as a separate algebra;
  - `ragged_dot.py` and the grouped Triton launches: deleted, XLA's ragged dot the grouped product's fallback;
  - `norm_swiglu.py` (once its callers outside GEMM move), and the per-template cost formulas;
  - `KeySpans`, when MaskInfo takes over;
  - each external route when its row is met, and with the last of them the typed selector itself: one implementation per operation remains, the template, with XLA by a fixed capability rule on a GPU outside every family it claims (§7).

## 10. Sharding, remat and compile

- **Sharding.** Kernels run per shard inside `shard_map` (`tests/sharded.py`'s contract). Context parallelism is attention's `merge` and recurrence's `compose`. Expert parallelism is GEMM's group metadata per shard.
- **Remat.** Which residuals are saved and in what dtype belongs to the algebra (lse, D, w, u, h). The saved-or-recomputed choice for recurrence's w, u and h is a choice-layer bit. Fusion changes which named residuals exist (`decoder_block.MLP_RESIDUALS`: 'gate_proj', 'up_proj', 'down_proj'), so each fused path declares the names it saves, and the remat policies read them, not today's fixed list.
- **A reverse mode's boundary.** `jax.checkpoint` binds a checkpointed layer's recomputation to its incoming cotangent with one optimization barrier (`jax._src.ad_checkpoint.remat_transpose`). Dew binds the outgoing side where a gradient is formed: a reverse mode that forms a parameter gradient returns its input's cotangent only with that gradient formed, each in the dtype it is stored in, through one optimization barrier (`dew.nn.derivatives.with_gradients_formed`; `with_tangents_formed` its dual for a tangent rule JAX transposes, `with_cotangent_arrived` its entry, `bind`'s launch arm an XLA path's last parameter operands, a biased projection's kernel and bias formed through one barrier). Every custom reverse mode that forms one binds it (row 6471's census: gemm, the XLA projection dense and batched, the recipe projections, the norms, the short conv, the SSD skip, the selective scan, the recurrence template, the sinks and every other). Without it XLA put each layer's kernel gradient off to the step's end, holding every layer's cotangents: a four-row Qwen3.5-4B step, compile-only on a GH200, held 80.50 GB of temporaries against 22.36 with it. It is not bound at a layer's boundary: there the same step held 28.35 GB, because a layer-level barrier frees the optimizer's per-parameter update (Muon's) to move into the backward and hold its outputs to the step's end. Its guard builds the step users run (`dew.training.Trainer`, its update after the backward) on two compile-only H100s over every instruction family a GPU target claims and each guarded mixer: what a device holds beside its arguments at the step's peak, as XLA's heap simulation states it, grows from two blocks to four by no more than what the forward saves and the added blocks' gradients in the dtype the update reads them (`tests/test_declared_cells_memory.py`, its files of a few mixers each `tests/step_memory.py` and `tests/test_step_memory.py`; rows 6027, 6017).
- **Compile.** Hooks are keyed by their traced programs, traced once for each hook object. Every static form, hook and configuration is a compile, so the derivation's shape facts are bucketed where a config would otherwise change with every size. Compile seconds are recorded beside step time.

## 11. How it gets built

Every family is built at once, through the shared interfaces. Accuracy, stability and scoreboard evidence (compute time and peak memory against the named comparators) qualify each claimed target and replacement cell.

## 12. Coverage tables

The tables are this document's appendix. A row the design absorbed into §3–§5 points to its signature there. Every proposed non-goal is supported, so each needs a signature before code:
- Mamba1's chunked form (two-axis decay);
- Mamba3's rotating basis (its key pairs turned each token, `Hooks.turns`);
- value-axis erase (Oja);
- probability dropout in attention (a weights hook with a counter-based RNG keyed by coordinates, so the backward regenerates the same mask);
- LoRA as structure (the low-rank product fused into the base GEMM's epilogue).

Auxiliary scans are expressed (a second recurrence of the same algebra).

Each template's table maps every variant it covers to one of the following, with signatures:
- an algebra value;
- a hook and its kind;
- structure;
- a mainloop parameter;
- or a non-goal, needing explicit approval.

A row that needs a signature change is designed now, not retrofitted: rank-2 W, two accumulators, scales in `mma`, Q/K prologues, the conv halo state, MLA's two score products, sigmoid attention, speculative tree masks, ragged chunked prefill mixed with decode in one batch.

**Plus one consumer-to-op map** covering every current dispatch: `attention_kernels.ATTENTION` and `DECODE`, `recurrence_chunk.kernel_routed`, `mixers/mamba2.chunk_ssd` and `_ssd`, `moe.expert_projection`, and `derivatives.linear_tangent`. For each, it names the contracts the template must keep:
- the Route and SUPPORTS reporting;
- `chosen(reference)`;
- cached-state dtype and rounding;
- paused rows and packed resets;
- expert-parallel dropped tails;
- master-gradient accumulation;
- jit, vmap and JVP, including higher-order derivatives.

Each entry also names the deletion it enables.

## Appendix A. Coverage: attention

**Source.** Rows are the attention variants Dew serves, and the features `AttentionCase` (`nn/attention_kernels.py`) and `PagedCase` (`nn/kv_cache.py`) carry. Each runs on Rime's launches, `rime.attention` (forward, its `delta` and its backward) and `rime.attention_decode_direct`, `_split_kv` and `_merge`, as `dew._rime.composites.attention` binds their attributes and `dew.nn.attention_rime` calls them, or as Dew's composition over them; a refusal is a typed requirement (`RIME_SUPPORTS`, `TF32_PRODUCTS`, `RIME_PAGED`) that takes the call to a reference.

### Table 1: variants → Rime's attributes

#### Masks and spans

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 1 | full | `mask="full"` | |
| 2 | causal, Q ≠ K | `mask="causal"`, or each query's span (`spans`) | A cache call's causality aligns to its last key through its spans (`KeySpans`). |
| 3 | sliding window, one- and two-sided | `mask="sliding_window"` with `window_size`, or spans | |
| 4 | chunked (Llama 4) | spans | |
| 5 | packed documents | spans and `ids` (`query_ids`, `key_ids`) | `max_segments` refuses nothing. |
| 6 | cross documents (another sequence's ids, aligned) | spans and `ids` | |
| 7 | key lengths and starts (varlen, ragged) | spans per batch row | |
| 8 | compositions of 2–7 | the intersection of spans, `runs` per query | `KeySpans` composes them; block groups widen a causal query's end to its block's end within its document. |
| 9 | arbitrary dense mask (`AttentionCase.mask`) | none: XLA's or the reference's | `RIME_SUPPORTS`' `mask` refuses it; a mask of packed words is `bits` (#10). |
| 10 | speculative tree masks | spans for the prefix, `bits` for the tree | |

#### Score modifications

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 11 | softcap (Gemma 2/3) | `softcap` | |
| 12 | ALiBi | `bias` "key" over the keys' logical places | |
| 13 | additive bias by key, query, tile or head | `bias` "key", "dense", "separable", "band" | Each term's gradient beside the backward's (`bias_grads`). |
| 14 | temperature | the queries' scale, folded into `scale` | Llama 4's temperature tuning after the rotation scales the queries in XLA before the launch. |

#### Softmax state

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 17 | sinks (gpt-oss) | `sinks` "head" or "query" | Gradient: `initial_gradients`, from D and the statistics. |
| 18 | resumed state | `initial` "carried" or "carried_values" (m, l, acc) | |
| 19 | split-KV decode, ring/CP, chunked prefill | `_split_kv` and `_merge`; a carried state | |

#### Output gate

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 20 | output gate (Qwen3.5, the 9B, Laguna, K2 Horizon) | `gate` "sigmoid", "silu", "softplus", "softplus2" over `[B, S, Hq, Dv]` or one a head `[B, S, Hq, 1]` | `activations.Gated`; the delta returns the gate's gradient and the cotangent through it (`dO_eff`). A paged decode gates after its launch. |
| 21 | output scale | `output_scale` | |

#### Layouts and prologues

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 22 | MHA / GQA / MQA | the query and key heads, GQA packed in a tile (`gqa_packed_q`) | |
| 23 | head widths | multiples of 16 up to 256, forward and backward | |
| 24 | Dv ≠ Dk (MLA prefill 192/128) | `value_dim` | |
| 25 | absorbed MLA (Dk 576 = 512 + 64, Dv 512) | `values="key"`, `value_dim` | The values the keys' leading columns, loaded once. |
| 26 | [B, S, H, D] | `layout="bshd"` | |
| 27 | paged caches | the decode's page table: TMA boxes where a page is a multiple of 8 rows, cp.async row gathers below | |
| 28 | quantized caches: int8 / fp8 e4m3, per-token-per-head or block-32 scales, int8 keys Hadamard-rotated | the decode's `kv_scales` "token" or "block32" over its codes | The rotation the queries take in XLA. |
| 29 | ragged batches (cu_seqlens) | spans per batch row | |
| 29a | QK-norm and RoPE | the queries' `query_norm` (`[D]`, `query_norm_eps`) and `query_rope` (`rope` "half" or "interleaved", `rotary_dim`, `rope_span`, `prologue_order`) in the launch; the keys normed in XLA and rotated before it, the backward rotating both gradients back (`key_rope`) | `rope.rime_prologues` reads `rotation_prologue`'s hooks; the norms' pullbacks run in XLA. |

#### Decode

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 30 | dense and paged decode | `attention_decode_direct` | fp32 decode multiplies in IEEE fp32 FMAs. |
| 31 | split-KV with a combine | `_split_kv` at the plan's count (`requested_splits=0`), then `_merge` | |
| 32 | speculative / multi-token | T > 1 queries a row; tree masks as #10 | |
| 33 | serving's mixed call (decode rows and prefill pieces, one batch) | a row per work item over its cache row (`sources`) or table, each query its spans | Queries that each have their own table bind as rows of one query. |
| 34 | sinks and softcap in decode | as #11 and #17 | |

#### Sparse

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 35 | DSA top-k (2048 keys a query, a query's own selection) | a decode row per query over its selected keys as one-key pages | `sparse_selection`. |
| 36 | NSA (compressed + selected + sliding, gated) | three calls; the gate combine in XLA | |
| 37 | MoBA | spans (`bits` or `runs`) per query | |
| 37a | MiniMax M3 sparse attention | the scoring pass on the GEMM's launch and XLA's `top_k`, then spans over the selected pages, or the decode's table | |

#### Backward

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 38 | dQ, dK, dV | the backward, its D from the `delta` direction | |
| 39 | parameter gradients | bias terms (`bias_grads`), sinks, the gate (`dgate`); the norms' weights in XLA | |
| 40 | initial state's gradients | `initial_gradients` | |
| 41 | accurate D | `accurate`; a dropping call's D from its keys' weights | |
| 42 | dV's form by dtype (FlashAttention's for bf16, the reference's order for fp16 and fp32) | the backward's rounding points | |
| 43 | deterministic option | `deterministic`: dQ summed in a fixed order over counters | |
| 44 | GQA reductions | each key tile's program sums its group's dK and dV, no atomics | |

#### FP8 and quantized products

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 45 | e4m3 Q/K/V with block scales; P quantized | `query_scales`, `key_scales` and `rounds` (A3) | `attention_quantized`. |
| 46 | fp8 KV cache | as #28 | |

#### Training features

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 47 | probability dropout | `dropout` with its seed and the call's global places (rows, heads, queries, keys) | The denominator takes the undropped weights. |
| 48 | `precision` / `force_fp32_for_softmax` / `arithmetic` | none where Rime does not compute the declaration: XLA's or the reference's | `TF32_PRODUCTS`: Rime multiplies fp32 operands in TF32. |
| 49 | sequence-parallel wrappers (stripe, exchanged heads, gathered keys) | per shard | `RIME_SUPPORTS`' `shards` refuses an automatic sequence split. |

#### Determinism and accuracy

| # | Variant | Holds |
|---|---|---|
| 50 | check 1 for every form, bf16 included | the attention matrices (`tests/attention_kernels_matrix.py`, decode's, sparse's); check 2 Rime's own gates |
| 51 | bitwise reproducible runs in deterministic mode | `deterministic` |

#### Survey additions (FlagAttention, fla and tokamax)

| # | Variant | Rime's launch | Notes |
|---|---|---|---|
| 52 | Forgetting Transformer (FoX) | `bias` "separable": `G_q` and `−G_k` | The prefix sum in XLA, its cotangent transposed there. |
| 53 | Differential attention | two calls over one value, combined in XLA (`dew.nn.differential_attention`) | |
| 58 | relative-position logits by offset | `bias` "band" beside its origins (`BandBias`) | |
| 59 | MiniMax Sparse Attention (MSA) | as #37a | |
| 60 | InfLLM-V2 | as #37a; dense below 8192 keys | |
| 61 | Compress and Attend (CAT) | two calls, merged by a carried state (#18) | |
| 63 | MLA over a sliding window of a paged latent cache, returning partials | #25, #3 and #27, the partials of `_split_kv` | |
| 64 | block-mask sparse prefill with FP8 operands | `bits` and #45 | |
| 65 | KV sharing across layers | a decode over another layer's cache (`DecodeCache`), read only | |

Not attention variants, so in other templates: BitAttention changes the projections (the GEMM's 1.58-bit weights), not attention; tokamax's DeepSeek-V4 compressor writes the cache. DeltaFormer and log-linear attention are Appendix B's (§App. B, C-class).

### Table 2: consumer → op map

Attention runs on Rime's launches: `rime.attention` (forward, backward and its `delta`) and `rime.attention_decode_direct`, `_split_kv` and `_merge`, bound by `dew.nn.attention_rime` over `dew._rime.composites.attention`. Rime enters each Op as one `Kernel('rime', ...)`, the GPU default (`_attention_preferred`, `_decode_preferred`, `kv_cache._paged_preferred`), its refusals typed Requirements with rows (`RIME_SUPPORTS`, `TF32_PRODUCTS`, decode's `PRODUCTS`, `RIME_PAGED`); nothing raises untyped. A reference stays where a declared receipt measures it ahead (`DECLARED`), until Rime's launch beats it at the gate, in time and in memory (§1), when it and its supports are deleted.

#### `ATTENTION` (`attention_kernels.ATTENTION`)

| Kernel | Role | Deletion once Rime's row is met |
|---|---|---|
| `rime` | the GPU default | — |
| `flash` (FA2/FA3 wheel), `flash_inference` (its forward beside Rime's backward) | reference; declared receipt cells | `flash_attention`, `FLASH_SUPPORTS`, `flash_architectures`/`flash_built_for`, `FLASH_PACKED_SEGMENTS`, the dew_flash_attn wheel and its build. |
| `triton` (tokamax Triton, reverse only) | reference | `triton_attention`, `TRITON_SUPPORTS`. |
| `cudnn`, `cudnn_inference` (its forward beside Rime's backward) | reference; declared receipt cells | `cudnn_attention`, `CUDNN_SUPPORTS`, `mask_kernel`, `kernel_for_materialized_mask`, `widen_value_heads`, `cudnn_max_head_dim`. |
| `tpu` (Splash, Pallas flash) | a TPU's kernel; Rime claims no TPU | — |
| `xla` (jax.nn) | the CPU's, fp32's declared GPU cells, and a call Rime's requirements refuse, its refusal on its route | — |
| `reference` | the independent oracle (naive softmax) | Never deleted: `chosen(attention='reference')` and `reference_only` calls keep the naive `reference_attention` (§9). |

#### `DECODE` (`attention_kernels.DECODE`)

| Kernel | Role |
|---|---|
| `rime` | the GPU default: direct where Rime's plan takes the keys in one split, else split and merged (`attention_rime.decode_splits`) |
| `cudnn` | reference, reverse only |
| `xla` (`folded_attention`) | the CPU's, and fp32's declared cells on an A100 and an H100 |
| `reference` | stays |

#### `PAGED_DECODE` (`kv_cache.PAGED`)

| Kernel | Role |
|---|---|
| `rime` | the GPU's: Rime's decode reads the pages through their table (`DecodeCache`), a page a multiple of 8 rows by TMA boxes, a shorter one by cp.async row gathers |
| `tpu` (jax paged attention) | a TPU's |
| `gathered` | the gathered rows through the layer's own kernel, where the layer names another |

#### Contracts every replacement keeps

1. **Route / SUPPORTS.**
   - `generation.route` reports 'rime' with its refusals.
   - `decodes(case)` keeps deciding the op.
   - An inherent limit carries `inherent`; a gap carries its ledger row.
2. **`generation.chosen(...)`.**
   - Naming a kernel forces it, and it raises (typed) where it doesn't take the call.
   - `chosen(attention='rime')`, `chosen(decode='rime')` and `chosen(paged_decode='rime')` force Rime's launch.
   - `chosen(decode='xla')` keeps the folded path while it exists.
   - 'reference' is the oracle (above).
3. **Cached-state dtype and rounding.**
   - Decode reads the cache in its storage dtype: bf16, or int8/fp8 with per-token-per-head fp32 scales, int8 keys rotated.
   - Dequantization happens at today's rounding points: the gathered path dequantizes to the compute dtype before attending. Keep that, or show check 1 on the new point.
   - Writes stay `write_tokens` (DROPPED, mapped paged writes; ledger 951).
4. **Paused rows.**
   - A decode row with no new token writes nothing (position −1 → DROPPED) and reads with its held length.
   - A query that sees no key outputs exactly 0, with lse 0 and a zero cotangent (`_read_nothing`, `visible_rows`), in Rime's walk and in its decode merge, where an empty split is the identity.
5. **Packed resets.**
   - Documents restart visibility (spans and ids) and positions (`coordinates`).
   - A mixed serving call's prefill pieces restart at their row's cursor (#33).
6. **jit, vmap and JVP.**
   - `jax.jit`: static forms and hooks key the compile.
   - `vmap`: through `lax.composite`'s batching, on every JAX build that lowers Rime's composites (`rime_composites_supported`).
   - Forward mode and higher orders: `forward_differentiable` gives the fused kernel's value (Rime's launch's among them) with the reference's JVP. Reverse mode of order ≥ 2 differentiates that JVP, as the cuDNN and TPU kernels do today (`forward_mode_attention`).
   - A flash-style JVP mainloop (for sCM/rCM) is a later rung, not a contract.
7. **Sharding.** It runs per shard inside `shard_map`, with `tests/sharded.py`'s contract: no operand moved and no boundary copy.
8. **Determinism flag.** Under `--xla_gpu_deterministic_ops` Rime's launch runs its deterministic form, its dQ and GQA sums in a fixed order. It never refuses on that flag, which removes FLASH/CUDNN's `deterministic` refusals.

## Appendix B. Coverage: linear recurrence

Notation: `S' = T·S·E + W` with S of shape K×V per value head. "Values" are §3's transition values, "hooks" are §4's traced callables, "structure" is §5's, and "DAG" is §6's mainloop parameter (fused/split solve; sequential/parallel carry).

Every family below runs on one Mosaic mainloop skeleton per overlap structure (§6), its Family bundle per architecture, the math only in the chunk algebra. The ports of fla's and mamba_ssm's kernels a row names (`fla_gdn`, `fla_kda`, `mamba_ssd`) multiply as their upstream does: under a run's numerics at the default precision (`dew.nn.numerics.Numerics()`) an fp32 product is one TF32, as fla's and mamba_ssm's Triton dots take it at their own default (`tl.dot`'s `input_precision`, fla's `SOLVE_TRIL_DOT_PRECISION`), the upstream run at that default its cells' reference (testing.md); a run whose configured precision is above the default (`ACCURATE`'s 'highest') is declined by the port (`recurrence_chunk._port_precision`) and takes the template or the portable math at that precision, IEEE, held to its own oracle, no port cell (TF32 by default, fp32 where accurate). The ports (and the TPU `ssd`, `short_conv`) stay production routes and speed references, unmaintained, until the row's cell on each family matches or beats them in time and memory with the gate passing; a deletion below happens in that head. Progress is the coverage matrix (§0): rows these families and consumers, columns sm80, sm90 and TPU.

### Table 1: families → template

| Family (models) | Transition values | Hooks (kind) | Structure | DAG / mainloop | Signatures it exercises | Status |
|---|---|---|---|---|---|---|
| Gated DeltaNet (Qwen3.5, Qwen3-Next) | decay=scalar, erase=I−βkkᵀ (tied), write=single, readout=after | prologue: conv (halo state), SiLU, l2norm(q,k), gates `−exp(A_log)·softplus(a+dt_bias)`, sigmoid(b) (HEAD params A_log, dt_bias); epilogue: gated RMS (OUTPUT z, weight) | GVA (value heads per key head, looped not padded); varlen chunk indices | split solve on sm80; fused on sm90 | decays/intra/factor/apply/carry/readout as designed | covered |
| KDA (Kimi Linear) | decay=per-key, **order: decay before erase**, erase tied | prologue: conv, l2norm, gates `lower_bound·sigmoid(exp(A_log)·(f_b(f_a x)+dt_bias))` (range bound = lower_bound × sub-chunk); epilogue: gated RMS (sigmoid) | GVA; varlen | as GDN; factored decays chosen from the bound | `decays` per-key pairs `[C,C,K]` | covered |
| Mamba2 SSD (Nemotron-H, Falcon-H1, Granite-4) | decay=scalar rated (A·dt), erase=none (identity inverse), write=single with β=dt, readout=after, skip D | prologue: conv over x‖B‖C, dt=softplus(dt+bias) clipped to the time-step limit; epilogue: skip D (HEAD), gated RMS over the whole head group (norm groups) | **grouped B/C** (key heads = groups), heads with **width 80** (looped/tiled, not padded); varlen with resets | factor skipped statically; carry sequential (or `compose` with diagonal T) | `factor` skipped; `apply` = (k·exp(g), vβ) only | covered; the gated norm over a *group of heads* (Mamba2 `norm_groups`), a reduction across heads, is §3's `normalize(o, groups)` |
| Mamba1 | decay=separable two-axis `exp(Δ_c A_cn)` (per V channel × per N state) | prologue: conv, dt projection; epilogue: skip D, gate | per-channel decays | sequential carry (no chunk solve in mamba_ssm); chunked form needs per-(c,n) pairs `[C,C,V,N]` | `decays` with two-axis pairs | in scope: the separable decay kind, `decays` over both axes (Mamba1, below); the launch DAG derives the chunked form or the T=1 scan mainloop from the shape, `compose` diagonal |
| RWKV7 | decay=per-key D, erase=additive DPLR `D − (kk⊙a)kkᵀ` with **independent erase key and write key**, write=single | prologue: token shift (previous-token mix, halo of 1), LoRA'd gates; epilogue: group norm, bonus | varlen | split solve | write form rank-2 (from the design) | covered: untied erase vectors are §3's `intra(..., erase=(a, b))` |
| GLA, Simple GLA, RetNet, Lightning, HGRN2 | decay=per-key (GLA), scalar (Simple GLA), fixed (RetNet/Lightning: constant), two-sided `D S E` (GLA with value gates), erase=none | prologue: gates, feature map (HGRN2 expansion) | — | factor skipped | two-sided decay → E in `carry`/`readout` | covered: **two-sided** decay is §3's value-side `pairs`, E applied in `carry` and `readout` |
| DeltaNet, DeltaProduct | substeps m with distinct (k_j, v_j, β_j) per token | as GDN | the m substeps interleave as m·C rows of a chunk | split solve over an m·C block | substeps value | covered by treating substeps as rows (chunk of C tokens = m·C rows); readout reads only every m-th row, by §5's readout row selector |
| GDN-2 | erase gate K-vector b, write gate V-vector w: `[I − k(b⊙k)ᵀ]·D·S + k(w⊙v)ᵀ` | gates | — | split solve | untied erase (as RWKV7) + value-gated write | covered, as RWKV7 (untied erase vectors) |
| Mamba3 | rotation (complex/phase basis), trapezoidal multi-write (current and previous token), MIMO rank r | prologue: phase scan (auxiliary), previous-token state | previous-token halo | — | write=multi/previous/rank-r (in the design); rotation of S | in scope: a rotating basis is block-diagonal 2×2 rotations per pair of state dims, its turns an operand beside a real decay a head (`Hooks.turns`), each chunk or document read in its own frame; with the `trapezoid` write (Mamba3, below) |
| RWKV6 | decay=per-key, readout **before** the update plus bonus u | token shift | — | factor skipped | readout timing (value) | covered |
| Linear attention, Based, Rebased, Hedgehog | erase=none, decay=none, feature map φ (state expansion K→φ dim), normalizer z | prologue: feature map (QUERY/KEY hook, expands width) | — | factor skipped; auxiliary scan for z | state count 2 (S and z) | covered (z is the auxiliary scan extension point) |
| Comba, IPLR/DPLR generalized delta, Gated Oja | untied low-rank (I − βkpᵀ), (D + baᵀ), erase on the **value axis** (Oja) | gates | — | split solve | erase axis | untied erase as RWKV7; value-axis erase in scope as the key-axis algebra on the transposed state (Gated Oja, below), no V-side `apply` |
| LightNet, ABC/GSA, PGDN/PKDA | auxiliary scans (log-normalizer, slot softmax), two slot states | — | — | composed stages | auxiliary scan extension | LightNet, GSA and ABC composed of the chunked op (`dew.nn.kernels.slots`: fla's additive gate an associative scan, GSA's first pass `value_decay`'s two-sided form), held to their token recurrences (check 1, tests/test_slots.py); one document a row; PGDN/PKDA the template's own |
| Log-linear, Mesa, TTT/Titans, DeltaFormer, MoM | C class: each an orchestrator over R and A ops (Table 3) | as their base recurrence's | per family (Table 3) | composed stages | the R and A signatures Table 3 names | in scope as composed consumers: their orchestration stays outside the recurrence tile (an architectural boundary, not a dropped family), and each is held to fla's op |
| Decode (T=1, all R rows) | the same transition values | the same hooks, inlined (today's `recurrence.step`) | paused rows (`active`), conv history, bf16 state rounding | decode mainloop: one launch per token | definitional token update | covered (exists) |
| Sequence/context parallel, chunked prefill | — | — | shard boundaries | `compose` (the design) | compose over (T, E, W) | covered; for the delta rule T is K×K dense — cost measured per §3 |

### Table 2: consumers → op, contracts to keep, deletion enabled (when the row's cells meet the port)

| Consumer (today) | Op it becomes | Contracts it must keep | Deletion it enables |
|---|---|---|---|
| `recurrence_chunk.kernel_routed` / `GatedDeltaNet.__call__` → `recurrence_chunk.chunk_gated_delta_rule` (→ `fla_rule` or `xla_mainloop`) | `recurrence.chunk(GDN values, operands)`; decode → `recurrence.step` (exists) | **Route reporting**: `route('gated_delta_rule', kernel, refusal)` and SUPPORTS; `chosen(gated_delta_rule='xla')` reaches the reference; forward mode: the routed op takes the portable math's tangent wherever a kernel's custom VJP gives none, however a jit, a scan or a remat stages the call (`recurrence_chunk._per_product`, `derivatives.linear_tangent`, row 2395); refusals: varying-axes shard_map, float64, key width. **Cached state**: `recurrent_state` in `state_dtype` (fp32, or bf16 rounded stochastically by `round_to_bf16` from the step's k, v); conv history in the projections' dtype; the first decode call allocates only. **Paused rows**: `valid=False` → g=0, β=0 (memory kept, no write), output masked. **Packed resets**: `starts` per row with `max_segments` bounding varlen grids. **Remat**: residual names `delta_decay`, `delta_inverse`, `delta_memory`; `recomputing(('delta_memory',))` recomputes the memory in the backward. **Mesh**: rows split by data/fsdp, value heads with their key heads by tensor (`grouped_heads`); a split that doesn't divide key heads keeps heads whole; zero states placed with `rows_like`. **Dtype contract**: the output in the operands' common dtype (ledger 730), the memory in ≥ fp32; with an epilogue, unrounded until after it. **jit/vmap/JVP**: jit everywhere; vmap — **not established today** (no test vmaps the port; the custom VJP and `manual_map` need a batching rule) — the template must state it; JVP via the portable route; higher-order derivatives — **not established** (custom VJP of the port; the portable math is plain JAX) | `fla_gdn.py`, `linear.chunk_delta_rule`'s duplicate algebra (rows 952–954), `on_the_port`'s selector (row 959) |
| `kda.KimiDeltaAttention` → `chunk_gated_delta_rule` with per-key g (→ `fla_kda`) | `recurrence.chunk(KDA values)`; decode → `linear.decode_delta_rule`, the shared `recurrence.step` where its route takes the token (vector decay is supported there) or the fused token step (`KimiDeltaAttention._fused_token`), else the portable step | as GDN, plus: the decay's **lower bound** (−5) is the range bound for the factored decays; forward mode and the float64 refusal as GDN; KDA's first-token decay gradient (`first_decay_grad`) exactly zero where no memory enters | `fla_kda.py`; `recurrent_delta_rule` (row 955) |
| `mixers/mamba2.chunk_ssd` | `recurrence.chunk(SSD values)` (already a row of `chunk`) | **Output unrounded** in ≥ fp32 for the sequence-shard correction added after it; **zero-start final state** (`recurrence_algebra.entering` composes shards: `out += C·exp(acs)·entering`, `final += exp(Σ log_decay)·entering`) — this is `compose` with scalar T and must stay exact under `RESET_DECAY` resets (−1e4, finite so a 0/1-triangle matmul never makes NaN); the rated decay's **contraction domain** (rate ≤ 0, dt ≥ 0) the port's clamp assumes; the port's requirements (`recurrence_chunk.SCAN`: forward mode, varying axes, float64, chunk power of two); TPU kernel route (`ssd_kernel_platform`); state layout `[B,H,P,N]` vs the template's `[B,H,N,P]` (a swap at the boundary, no copy at a kernel edge) | `mamba_ssd.py` (GPU), `ssd.py` (TPU), `_rated_scan`/`_ssd_ported`/`_ssd_tpu` in recurrence_chunk (rows 952, 954, 967, 971) |
| `mixers/mamba2._ssd` (the layer's scan: conv, dt, the time-step limit, `held` decode state, `valid`, sequence shards) | `recurrence.chunk` for the chunk, `recurrence.step(SSD values with Gates(write='step', limit))` for decode, `compose` for shards | **Cached state**: conv history (projections' dtype) and SSM state (`mamba_ssm_cache_dtype`, fp32 in Nemotron-H 30B); **paused rows**: a zero step (dt=0 where invalid) neither decays nor writes; **packed resets** as above; **sequence parallelism**: the shard correction (`_over_sequence`) composes shards by `recurrence_algebra.entering`, the shared affine span (`Span`, `compose`); **decode** runs `mamba2.decoded_ssd`, the shared step through `linear.decode_step` where its route takes the token or the fused token step, else the portable one (the step gates with `limit` gated on the launch, FORMED sites in tests/test_recurrence.py) | `recurrent_ssd`'s duplicate token step (row 955), `_entering_state` / `_over_sequence` duplicate carry (row 952) |
| `linear.causal_conv1d` / `held_conv1d` (prologue of all three) | the prologue hook's conv with its **halo state** (the design) | packed documents (`segments`: a tap reads only its own document), `valid`, the decode history (K−1 tokens, the projections' dtype), the split into q/k/v pieces with l2norm per head (`parts`), forward mode through XLA's conv (`short_conv.conv`, `derivatives.linear_tangent`), mesh rows | `short_conv.py` once the fused prologue meets its row (A100 0.74 ms, H100 0.35 ms: it beats fla today, so the template's bar is our own kernel) (row 963) |

### Reconciliation with the design

**Closed by signatures in the algebra:**
1. **Auxiliary scans** (normalizer z for linear attention/Based/Hedgehog; log-normalizer prepass for LightNet; slot states for ABC/GSA): **a signature in the design's algebra.** An auxiliary scan is a second recurrence with its own transition values, run as a stage before or beside the main one. `aux = chunk(values_aux, operands_aux)`, then the main recurrence's prologue or epilogue reads `aux` as an OUTPUT/TILE-kind parameter.
   - The normalizer z is the main recurrence with V = 1 (S → z, v → 1). It uses the same functions at the same width, so it is a **specialization of the state-count class** (state count 2: S and z share T).
   - The LSE prepass of LightNet is a decay-free R=0 recurrence over exp(k), the same.
   - ABC/GSA's slot softmax is a readout over two states, also state count 2, with an epilogue normalize over slots.
   - No new function is needed: the DAG gains a "stage depends on stage" edge, which §6's launch DAG already is.
2. **Mamba1's separable two-axis decay, Mamba3's rotating basis and Gated Oja's value-axis erase**: each a value or specialization of the algebra, below, with no new kernel.

With these and Table 3's compositions, every row of Table 1 is expressed in the design's signatures or mapped to a specialization (state count, separable per-key decay, a rotating basis's turns, transposition, scan mainloop), and the C class composes the same ops.


### Mamba1, Mamba3 and Gated Oja: their signatures

Every family is in scope. Each of these is a value or specialization of the design's algebra, with no new kernel, and each is held to its own independent reference.

#### Mamba1: separable two-axis decay, chunked
- **Transition value.** decay kind `separable(value_axis=Δ_c, state_axis=A_n)`, giving `T_t = diag(exp(Δ_{t,c} A_{c,n}))` over the state's (V, N). Erase none, write single (`B_t (Δ_t x_t)ᵀ`), readout after with skip D.
- **Algebra signature.** `decays(g, resets) -> pairs` with g of shape `[C, V, N]`. This is KDA's per-key form over a two-axis key. The state is laid out with (V, N) as KDA's (K, V) would be, and the decay applies per element of S.
  - `intra(q=C, k=B, beta=Δ, pairs, erase=None)` gives A_qk per (c, n). The readout contracts over n for each channel c: `o_{t,c} = Σ_s Σ_n C_{t,n} B_{s,n} Δ_{s,c} x_{s,c} exp(Σ_{s<r≤t} Δ_{r,c}A_{c,n})`.
  - Unlike KDA, the pairs cannot be factored out of the n-sum per channel, so the intra product is a batched (C × C) per (c, n) with a reduction over n. It is the same functions with the pairs tensor at rank 4.
  - `factor` is skipped (R = 0). `carry` is diagonal per element. `compose` is diagonal.
- **Launch DAG.** At Mamba1's widths (V = 2·d_model, N = 16), the chunked form's intra work is C²·V·N per chunk against the scan's C·V·N. The DAG derives one of these from the shape:
  - a short chunk (C = 16–32) with the intra stage, and
  - the T=1 scan mainloop over the same transition value (mamba_ssm's selective scan schedule: a sequential scan over tokens with V·N parallel).
  Both are the one algebra, the token update being the definitional form.
- **Reference.** mamba_ssm's `selective_scan_fn` (the CUDA selective scan) for forward and backward. The speed bar is mamba_ssm at every shape.
- **Precision.** The decay's exponential is the upstream's own: mamba_ssm takes each decay as `exp2f(dt * (A * log2(e)))` under `--use_fast_math`, the hardware's `ex2.approx` of the whole base-2 argument, about 2 ulp, and the template's launches compile with approx_math (`selective.Scan.approx_math`), so Mosaic GPU lowers each decay's `exp` to the same. On a GH200 the template sits 1.66 to 2.79 times the portable scan's distance from float64 in fp32; the portable scan, whose exponential is XLA's, is the more exact path. A GPU run of the template is held to mamba_ssm run live, a packed row's documents each a call from a zero state as the upstream takes them, and an interpreted one to the portable scan, whose arithmetic it then has: a port is asked no precision its upstream lacks (testing.md). A forked call (given states, stored slots) has no upstream form and is held to the portable scan on a GPU too: its launches compile without approx_math, each decay libdevice's expf (`ex2.approx` of a reduced argument and an exact power of two), at most 1.04 times the portable scan's distance at its sites on a GH200 and an A100, where the whole argument's sat 2.5 to 2.8 times. Taken at every call with B and C staged in fp32, libdevice's decays cost an A100's Mamba-2.8B forward 41% and its training step 11%, where the staging alone saves 6% and 1% (row 14282).

#### Mamba3: rotating basis and trapezoidal multi-write
- **Transition value.** A decay a head (`Hooks.decay` 'scalar') and the state's first `A` key pairs turned each token (`Hooks.turns`): `S_t = ρ_t R(−turn_t) S_{t−1} + W_t`, `R(−φ)` multiplying each pair `h_2j + i h_2j+1` by `e^{−iφ}` (`scan.turned`), `turn_t = dt_t θ_t`. The rotation stays out of the decay's class: the decays are real and scalar, the turns a separate operand (`Chunk.turn`), and every memory between chunks, calls and documents is in its own frame, the state after its last token's turn (`Carried` holds no angle).
  - Write form `trapezoid`: `W_t = α_t k_t v_tᵀ + γ_t k_{t−1} v_{t−1}ᵀ`, current and previous token, the previous token's term folded into its own write at the next token's weight. MIMO rank r is the rank-r write, a token's ranks `r` op tokens in turn (`Hooks.ranks`), its turn and decay on its first.
  - Erase none, and the readout apart from the token's own writes (`Hooks.reads` 'apart'): the scores strictly lower, a token's group of ranks' pairs left out (`i // R > j // R`), and the token's own writes added at `γ_t` beside the op on its unturned keys and queries, as mamba_ssm's SISO and MIMO kernels split them. Read after with the next token's trapezoid weight folded into each write and taken back off its own output, a document's first token cancelled to 22 times the recurrence's error (row 7402).
- **Forms.**
  - No kernel takes a turn, the portable math's and the template's alike (`templates.recurrence.turned`): each document is read in its own last token's frame, its queries and keys turned by its own turns from its first token less its last's (each turn within π, `scan.within_pi`, their prefix a double float taking whole turns off as it sums, `scan.rotation`), and the memory it enters turned in by minus its own turns, the walk's as it loads a forked document's slot (`Forked.turning`). No document reads another's turns, and each final memory is its document's last frame's, the recurrence's own: read in frames from a root's first token and turned back, the final memory's worst row was 9.6 times the recurrence's under a short memory, and a row's last token's frame let a later document move an earlier one's rotations (row 7419). A turn's gradient is formed in the crossing form, `Σ_{u<t≤s} dA_su (J q̃_s)·k̃_u` over the pairs the turn lies between: a chunk's own pairs by halves, the rest through the memories entering and leaving each chunk. Formed instead as a suffix sum of each token's frame cotangent (mamba_ssm's `angle_dt` backward), its terms cancel to the rounding of the keys' and queries' gradients, 120 times the recurrence's worst row from float64 (row 7419).
  - The decode step turns its state by the token's turn, then decays and writes it (`step_mamba3`).
- **Reference.** mamba_ssm's Mamba3 kernels, forward and backward: `mamba_ssm.ops.triton.mamba3` (SISO) and the TileLang MIMO kernel, which fla 0.5.2's `layers/mamba3.py` calls. They are the speed bar. The paper's recurrence written token by token in float64 is the exactness reference.

#### Gated Oja: value-axis erase
- **Transition value.** erase axis `value`: `S' = S(I − β v pᵀ)·D + write`, the erase acting on S's value side (E in `T·S·E`).
- **Algebra signature.** This is the key-axis algebra on the transposed state. With `Sᵀ' = (I − β p vᵀ) Sᵀ`, the roles swap: the erase vectors become (p, v) on Sᵀ's key axis, the readout becomes `(Sᵀ)ᵀ q`, and the decays act on the same side.
  - `intra(q, k=v, beta, pairs, erase=(p, v))`, `factor`, `apply`, `carry` and `readout` run unchanged on Sᵀ.
  - A static `transposed` flag in the transition value swaps the operand roles at the prologue and epilogue boundary. Inside the kernels it is not a code path.
- **Reference.** The token-by-token update in float64 (`S' = S(I − β v pᵀ)D + k vᵀ`, direct). The speed bar is fla 0.5.2's `ops/gated_oja_rule`, the tied form `S·D_v(I − β v vᵀ) + β k vᵀ` with a value-side decay.

These three, with the families already covered, put every row of Table 1 inside the design's algebra. The template's coverage tests hold each to its reference through check 1.

### Table 3: the C class, composed from R and A

Each is an orchestrator: its stages are launches of the recurrence's, attention's and GEMM's ops, and the orchestration (a solve's iterations, a router's gather, a level partition) stays outside the recurrence tile. The tile gives each the signatures named here. Each family is held to fla 0.5.2's op, forward and backward, which is also its speed bar.

| Family (fla op) | Composition | R signatures it calls | A / GEMM it calls |
|---|---|---|---|
| Log-linear Mamba2 and GDN (`ops/log_linear_attn`, `layers/log_linear_mamba2.py`) | The base recurrence with each token's prefix split into Fenwick buckets, ⌈log₂ T⌉ + 1 levels, each weighted by a per-token λ_t^(l). Within a chunk the pairs carry the level weights; above it, each level is a chunk-level carry, reset as its bucket closes | `intra` with the pairs times the level weights (a hook on `decays`' pairs); state count L with a per-state readout weight; per-state resets (the packed documents' resets at level boundaries) | — |
| MesaNet (`ops/mesa_net`) | Two states under one scalar gated decay, `H_kk = Σ γβ k kᵀ` and `H_kv = Σ γβ k vᵀ`. Each token's query is solved against `H_kk,t + Λ` by conjugate gradient (fla's reference takes at most 30 iterations), each iteration one readout of `H_kk` with the iterate as its query, and the output is `H_kv,t q*`. The backward's adjoint is another CG solve (fla's `chunk_cg_solver_bwd`) | state count 2 under one transition (as the auxiliary scan); a readout op over the forward's kept chunk states with a caller's query per token | — |
| TTT-Linear and Titans (`ops/ttt`, `ops/titans`) | Mini-batch gradient descent on an inner loss: each chunk's write is the loss's gradient at the chunk's entering state, `u_t` from `k_t·M_start` through a LayerNorm's backward, written as `−θ_t k_t u_tᵀ`. Titans adds momentum `S_t = η_t S_{t−1} − θ_t ∇` and forgetting `M_t = (1 − α_t) M_{t−1} + S_t`: two states under a 2×2 scalar transition, whose pairs are cumulative products of η and 1 − α (fla's `combine_params`). TTT-Linear has neither, and a bias state beside the weight (fla's `hb`). A deep memory (TTT-MLP, Titans' MLP) takes its gradient by backprop through the inner MLP at the chunk's start | the write from a hook on the entering state's readout (q = k); `factor` skipped within a chunk (the erase reads the chunk's start, not the running state); coupled states: state count 2 with a scalar 2×2 transition in `decays` and `carry`; an epilogue LayerNorm | GEMM for a deep memory's inner forward and backward per chunk |
| DeltaFormer (`ops/deltaformer`) | The delta rule's erase in the softmax kernel's space, `u_i = v_i − β_i Σ_{j<i} softmax_j(q_i·k_j) u_j`, then `o` = causal softmax attention over `(q, k, u)`. The solve runs chunk by chunk: the rows' normalizers over their strict prefix from an attention pass, the right side `v − β·(attention over earlier chunks with values u)`, and the chunk's own rows by a unit lower-triangular solve (fla's `invcum`) | `factor` and `apply` on a caller's lower-triangular block (β times the softmax block, not β·kkᵀ) | A with the strictly causal mask and values u, its row statistics kept between the two passes |
| MoM (`layers/mom.py`) | A router (a GEMM and top-k) sends each token to k of M memories. Each (sequence, memory) pair's tokens are gathered into a packed document (`transform`), every memory runs GDN over its documents (`chunk_gated_delta_rule` with `cu_seqlens`), an optional shared memory runs over all tokens, and `reconstruct` scatters back and sums the k readouts by their router weights | none new: packed documents and `step` per memory, the decode cache holding M states | GEMM for the router |

## Appendix C. Coverage: GEMM

### Notation
The signatures below use the design's §3 names:
- `Product`: the product declaration (precision or `DotAlgorithm`, multiplication and accumulator dtypes,
  `promote_every`, `scales`, `casts`).
- `TileMap`: data mapping output tiles to rows, columns and groups, as Megablox's `make_group_metadata` gives them.
- `prologue(lhs_tile, *sides)`, `epilogue(*accs, *sides) -> outs`, `prologue_vjp` and `epilogue_vjp` (which emit
  per-tile partials), `reduce(partials, axis)` in a fixed order, and `merge`.
- Side operands are named by the launch axes they index: `rows`, `depth`, `columns`, `None` (broadcast), and a new
  `groups`.
- `Mainloop(...)`: §6's parameters.

Status is each row's highest qualification on base/kernels as of 766585d2bc (row 3965): implemented (code, no test), interpreted (its values and gradients checked on a CPU), compiled (a compile-only GPU gate holds it), native (a test runs it on a GPU), measured (a timing receipt, named). Partial names what the row's design still lacks. A head that changes a row's qualification changes its cell.

### Table 1: product rows

| # | Row | Maps to | Signature / note | Status |
|---|---|---|---|---|
| 1 | Dense forward `x·W` | `TileMap.dense`, no hooks | `gemm(x, w, None, out_dtype, precision)` | measured (DENSE1) |
| 2 | Dense input gradient `dy·Wᵀ` | `TileMap.dense` with the RHS layout as data | `rhs_layout ∈ {KN, NK}` is operand data, not a launch class (row 966 deletes `*Transposed`) | measured (DENSE1) |
| 3 | Dense kernel gradient `xᵀ·dy` | `TileMap.dense_t` (contraction over rows) + `Mainloop.scheduler ∈ {static, split_k(s), stream_k}` | `merge = sum`, atomic where faster by default and in a fixed order under the deterministic flag (§8) | measured (DENSE1, FSRING1-h100); partial: the balanced tail is dense-only, no grouped stream-K |
| 4 | Batched (einsum batch dims; MLA's absorbed per-head weights) | `TileMap.grouped` with uniform static group sizes | the batch is the group axis | not built: no caller maps einsum batch dims or MLA's absorbed weights to groups |
| 5 | Grouped forward and input gradient (MoE), ragged sizes, empty groups | `TileMap.grouped(group_metadata)` | Megablox metadata on device; block-aligned tiles skip empty slots | measured (GMM-h100-2, PAIR1-h100, FSCELLS1-a100) |
| 6 | Grouped kernel gradient (tgmm) | `TileMap.grouped_t` + split-K/stream-K over a group's rows | Mixtral's few large groups need the split; fine MoE needs it least | measured (FSCELLS1) |
| 7 | Unrouted tail rows (`sum(sizes) < rows`: capacity drops, exchange receive buffers) | tile map: rows past the routed total are a zero-accumulator group | composition contract: `gemm(..., epilogue=e) == e(gemm(...))` on every row; cotangents of unrouted rows are zero, and their local derivative never reaches a shared side operand (taken at row 0) | native (`test_gpu_gemm`'s fused projection: an empty group, unrouted rows) |
| 8 | Expert parallelism | structure per shard: each shard's own metadata inside `shard_map`, no cross-shard work in the template | `tests/sharded.py`'s contract | interpreted (`test_moe_exchange` on a CPU mesh); the template runs per shard, no collective in it |
| 9 | Column bias, rounded once (ledger 634) | epilogue side `(bias, ("columns",))`; `epilogue_vjp` → per-tile column sums → `reduce(axis=row tiles)` | `acc_fp32 + bias` → one cast | native (`test_gpu_gemm`'s fused projection bias); partial: `Dense` still adds its bias in XLA |
| 10 | Per-expert bias `[G, N]` (gpt-oss's gate_up and down biases) | epilogue side `(bias, ("groups", "columns"))`, loaded at the tile's group from the `TileMap` | **new side axis `groups`**; `dbias[g]` partials keyed by (group, column tile), reduced over that group's row tiles | native (`test_gemm_template`'s per-group side operand on an A100); compiled (`test_lowering`: `[G, N]` reaches the sm80 and sm90 launches whole, read at each tile's group); GPT OSS's expert biases through it |
| 11 | Residual add `[M, N]` | epilogue side `(r, ("rows", "columns"))` | VJP passes the cotangent through; no reduction | native (`test_gpu_gemm`'s fused projection); compiled (`test_kernel_configs`) |
| 12 | Per-row scale (FP8 dequant; **MoE combine weights on the down projection**) | epilogue side `(s, ("rows",))`; `d_s = rowwise⟨d_out, acc⟩` → per-tile partials → `reduce(axis=column tiles)` | folds `slots * weights` into the down GEMM; the sum over top-k stays the unpermute | compiled (`test_kernel_configs`' row-scaled forward); partial: MoE's combine weights and FP8's scales applied after the product, the scale's gradient a full-array program |
| 13 | Per-column scale | epilogue side `(s, ("columns",))`; `d_s` via `reduce(axis=row tiles)` | | compiled (`test_kernel_configs`' scaled forward); partial: its gradient as row 12's |
| 14 | Several outputs and casts | `epilogue -> tuple`, `out_dtypes` | e.g. a bf16 output plus an fp32 pre-activation residual for remat | measured |
| 15 | RMSNorm on the LHS | algebra pre-pass `row_statistic(x[, branch]) -> (stream?, ms)`, a saved residual; prologue `apply(x_tile, ms_row, w_depth)` with sides `("rows",)`, `("depth",)` | `prologue_vjp` emits the dx row term's partials Σ_k(dn·x·w) per depth tile → `reduce(axis=depth tiles)` → an elementwise correction; dw partials → `reduce(axis=row tiles)`. Keeps norm_swiglu's rounding points: stored dtype, `offset` (1+w), `after_cast`, the inverse rounded once, the mean square saved | native (`test_gpu_gemm`'s normed projection); partial: no model calls `fused_gemm.product`, its backward outside the kernel |
| 16 | Residual-stream norm (`stream_rms_norm`: `s = x + branch`, returns `s` and the normed) | the pre-pass writes `s` (rounded) and `ms` together (`norms.stream_rms_normalized`); `fused_gemm` splits stream sum + statistics into XLA and fuses scaling into the GEMM prologue | the prologue can't write the stream, so the pre-pass does | fused analysis (`test_grouped_gemm`, rows 6104, 12137); partial: models still call `stream_rms_norm` separately |
| 17 | SwiGLU/GeGLU/clamped/gpt-oss gate as the down GEMM's prologue | prologue over the LHS `g` plus side `(u, ("rows", "depth"))`; **its backward is the dx GEMM's epilogue**: `(dg, du) = swiglu_vjp(g, u, dh)` with sides g, u in dx's output space and two outputs | keeps activations.py's rounding (projections rounded, the activation rounded before the product; dh rounded before the VJP). Clamps (`swiglu_limit`, gpt-oss's 7.0) are pointwise | compiled (`test_kernel_configs`' gated forward and kernel gradient); partial: production applies SwiGLU in XLA, the prologue's backward outside the dx product |
| 18 | Paired gate\|up up GEMM with a SwiGLU epilogue | `rhs = (W_g, W_u)` sharing the TileMap → `accs = (acc_g, acc_u)`; or one weight with `layout = interleaved` (gpt-oss: even/odd columns) or `concatenated` (a packed `gate_up_proj`: halves) → output tile width `bn/2` | the backward needs `g, u` (saved 2N or recomputed): the choice layer picks between rows 17 and 18 per shape | measured on an H100; partial: SwiGLU after the paired product, not as its epilogue |
| 19 | relu², GeLU (erf), tanh-GeLU, sigmoid | pointwise epilogue or prologue | the fuser needs fork rules for `erf`/`erfc`/`reduce_precision` (the GEMM design review's finding 8); Pallas Triton's 16-bit division, `logistic` and negative powers go through fp32 (fix/gemm-tests-a100) | interpreted (relu's fused gradient); partial: relu², the GeLUs and sigmoid untested as hooks, production runs them in XLA |
| 20 | fp32 outputs at 'highest' (IEEE sums) | `Product(promote_every=64)` | the same mechanism as FP8 block scales; an fp32×fp32 product above default precision is computed at it or routed to XLA (`grouped_matmul.GROUPED`) | native (`test_gpu_gemm`'s exact-sums cell); no timing receipt |
| 21 | FP8 E4M3/E5M2: per-tensor, per-row/column, 1×128 and 128×128 block scales (DeepSeek-V3) | `product.eight`, each 128-deep step promoted; per-tensor/row/column scales are epilogue sides (rows 12/13); block scales are step scales: each exactly summed step's partial times its rows' and columns' scales before its add (`mosaic_gpu.gmm`'s `step_scales`, `Issuer.summed_apart`'s `scale`; `gemm.blockwise_fp8_product`, selector `blockwise_fp8`, its portable branch `xla_products.step_scaled`) | built against the FP8 gate contract (§8; testing.md, FP8 products); the step-scaled product is a forward, a recipe's gradients its own products of requantized operands (row 2513): the input gradient the same product of dY and a K-major Wᵀ, the kernel gradient `gemm.blockwise_fp8_kernel_gradient` (`mosaic_tgmm.tgmm`'s rows-contiguous `k_major` form with step scales, groups of whole 128-row blocks); the recipe whole, quantizing and differentiable, `projections.blockwise_fp8_projection` | measured (858 µs, cuBLASLt's 622); block scales interpreted (`test_gemm_blockwise`), native in tests/blockwise_matrix.py's cells; on a GH200 the template's forward took 0.020-0.038x XLA's time for DeepSeek-V3's routed gate, up and down and Qwen3-30B-A3B's gate, so the selector takes a forward's template walk wherever it plans a tile (row 4518); the kernel gradient and a fused epilogue unmeasured, XLA's unless named |
| 22 | MXFP8/NVFP4 & sm80 FP8 | NVFP4 weights decoded stage by stage in the mainloop (`mosaic_gpu.gmm`'s `scales`, `gemm.nvfp4_product`, selector `nvfp4`); frozen FP8 weights are `dew.quantization`'s (W8A8, row 12455); quantizing FP8/NVFP4 epilogue (`quantized.gemm_quantized`, row 8547); a delayed-scaling NVFP4 MLP's chain, its up projection's block-scaled tcgen05 epilogue scaling its sums and quantizing the down projection's rows at the delayed tensor scale, its codes stored two a byte from the registers holding each pair (`gemm.nvfp4_block_finished`, `quantized.Form`'s `packed`, rows 12721, 12743; interpreted as a B200's and compiled for sm100 in `test_gemm_nvfp4_chain`, its B200 time an intention); MXFP8 through tcgen05's block-scaled MMA (`gemm.mxfp8_product`, software `MxFp8.decoded` on `bits.E8M0_SCALE_FORM`, row 9040), one CTA's, or a pair's at 64 columns a CTA (an MXFP8 tile the derivation offers where two accumulator turns at 128 a CTA fill tensor memory), the pair's rows' scales split between its CTAs and its matrix's held whole in each, the leader copying both to tensor memory (`mosaic_sm100.PairedScaleRing`, row 16506) | NVFP4's packed kernel declared for A100 and H100 decode (`NVFP4_CELLS`); MXFP8's and sm80 FP8's templates named until measured | NVFP4 native on sm90/sm80 (`tests/nvfp4_matrix.py`); sm80 FP8 & NVFP4 quantizing epilogue interpreted and compiled (`test_gemm_nvfp4`, rows 8547, 8548); MXFP8 interpreted (`test_gemm_mxfp8`), compiled, native in `tests/mx_matrix.py` (row 4519); the pair's MXFP8 projection at its derived tile compiled for sm100 (`test_gemm_tcgen05`), its native check an intention (no interpreter models a collective product) |
| 23 | Mixed dtypes, fp32 master | operands cast to compute outside; dW written at the master dtype by `out_dtype`; accumulation fp32 | `Q(kernel)` rounding stays the caller's (`rounded_operand`) | native (`test_gpu_gemm`'s fp32-master projection, `test_moe_precision`) |
| 24 | vmap | folds dense `[B,M,K]@[K,N]` into one `[B*M,K]@[K,N]` launch and `[B,M,K]@[B,K,N]` (or batched non-row side / `gemm_t`) into one grouped launch with `group_sizes=[M]*B` via `jax.custom_batching.custom_vmap` (`templates/gemm/batched.py`, row 6104) | `generation.linear_map`'s batch rule calls `vmap(apply)` and `vmap(pullback)` so forward, VJP, `vmap(grad)`, `grad(vmap)`, and nested `vmap` fold cleanly without touching `platform_dependent`/interpreter IO-effect `cond`s; unfoldable grouped/tabled calls vmap the portable branch | interpreted (`tests/test_grouped_gemm.py`, row 6104) |
| 25 | Fused linear + cross-entropy (LM head; vocab ≫) | `objectives/lm/chunked._forward` kernel arm (`templates.gemm.linear_ce.MOSAIC_LINEAR_CE`, `linear_ce.mosaic_linear_ce`, its own choice `linear_ce`, row 12457) emits online-softmax summaries `(loss, peak, mass, rest)` merged via `categorical.rescaled`/`target_loss`; `chunked._bounded_head_bwd` owns the recomputing backward | never materializes `[M, V]` logits in forward or backward; `objectives/lm/chunked.chunked_cross_entropy` is the single owner of portable forward, backward, bf16 algorithm, paired sums, and tie rules | interpreted and compiled on sm80/sm90 (`tests/test_gemm_linear_ce.py`, rows 6103, 12136); unmeasured on native GPU |
| 26 | LoRA (`x·W + s·(x·A)·B`), supported | two strategies, both expressible, one derived from the rank and the shape (§7): **(a)** an extra operand pair: the template computes `t = x·A` (`[M, r]`, small r) in the same launch as `acc = x·W`, sharing x's loaded tiles, and the epilogue adds `s·(t·B)` with B a `("rank", "columns")` side tile (`epilogue(acc, t_row_tile, B_tile, s)`); **(b)** K-concatenation: `[x | s·x·A] · [W ; B]`, one product of depth K + r on the LHS `[x | t]` and the stacked weight. Backward: dW and dB as `gemm_t` over the same tile map; dA = xᵀ·(dy·Bᵀ)·s; dx gains `s·(dy·Bᵀ)·Aᵀ` (a second small pair in the dx launch, or the K-concatenated transpose). `t` is saved (r columns) or recomputed by the choice layer. Frozen W: no dW launch. | strategy (b) built: `kernels.low_rank.low_rank` via `gemm.joined_depths` walks the base `(x, W)` and adapter `(t, B)` in place through `mosaic_gpu.gmm`'s `chained` launch (`templates/gemm/chained.joined_in_place`, zero copy of base operands, only tiny unaligned adapters padded to a step, with automatic `guarded_walk` overflow replay) where Mosaic takes it, else joins along depth; its reverse through declared products (`dx` via `joined_depths`, `dA` and `dB` rank-wide); selector `low_rank.LOW_RANK` named until measured on GH200/A100 (ledger 1304) |
| 27 | Sharded weights (fsdp all-gather, tensor-parallel splits) | outside the template: per shard in `shard_map` | | interpreted (`test_moe_precision`'s expert and fsdp layouts); collectives outside the template by design |
| 28 | Mainloop parameters | `Mainloop(consumers, mode ∈ {cooperative (split M), ping_pong}, cluster=(m, n), multicast ∈ {A, B}, stages, block=(m, n, k), raster, swizzle, scheduler, epilogue_overlap, registers=(40, 232))` | the cooperative tile splits M: each consumer's half of the rows is one MMA a step, CUTLASS's split, so a prologue rewrites only its own half (2–7% faster than splitting N on the H100 rows, bitwise equal) | measured (PAIR1-h100, FSRING1-h100); partial: no ping-pong, no (40, 232) register split, no epilogue overlap |
| 29 | BitNet b1.58 ternary weights + per-token int8 activations (`fla` `fused_bitlinear`) | 2-bit packed `formats.TernaryWeights` (`{-1, 0, +1}`, 16 codes/uint32, absmean `scale`) + `gemm.ternary_weight_product` (`MosaicTernaryPackedGmm` inline mainloop decode, exact int8 bf16 activations with STE, row 1464) | 256-depth staged groups (`16` uint32 words/col) decode bit-exact into bf16 `{-1, 0, +1}` with zero LUT, multiplying exact int8 bf16 activations in fp32 and scaling once by `act_scale * weights.scale` | built + check 1 + sm80/sm90 compile (`test_gemm_ternary.py`) |
| 30 | A frozen bfloat16 matrix's lossless 13-bit window (row 5387) | `formats.Bf16Window` (each column's 128-deep group a base exponent and four exact escapes, each weight its sign, mantissa and a 4-bit offset of a 15-binade window) + `gemm.window_product` (`MosaicWindowPackedGmm`: its three sixteen-word blocks a group and its meta halves, `gmm`'s `scales`, streamed in 256-deep steps, each stage decoded in place by `formats.window_bits`, one decode with the whole-matrix one, which unpacks its planes by shifts and reshapes alone; selector `window`, measured, row 13647; a launch reads its planes whole, so planes placed across devices take XLA's decoded product, row 13724) | every weight its bits again, signed zeros, subnormals and escapes among them; bf16 rows, each product exact, fp32 sums rounded once; a staged matrix alone (a swapped call's rows stream no columns' meta); frozen, its gradient the rows' through the decoded matrix | built + interpreted check (`test_bf16_window.py`), every order (`test_contracts_gemm.py`); native check and timing pending |

On the dense paired path, a rung explicitly retaining the gated product without recomputing gate or up feeds its rounded rows
straight to down. At Ampere's ordinary unclamped SwiGLU rung, the wide candidate uses its packed
SwiGLU VJP on interleaved column runs and plain dense projection derivatives. For the paired producer,
down dW reads its hidden rows and plain down dX writes their cotangent. The paired producer's
pullback reads its saved gate and up; inference stores neither. At the ordinary unclamped rung, the paired
producer can expose gate and up to the usual SwiGLU and plain down, preserving their checkpoint names
and leaving the activation's saved values and pullback to SwiGLU. Rungs recomputing individual values
keep the formed-operand path. Grouped epilogues keep their row-and-column-local VJP and zero unrouted tails. A scatter
changes the cotangent's row order, not the kept operand's; dW still pairs them in expert order. The apart
and wide forms mark the same down input. A recipe keeping only quantized tiles in registers takes its
separate projections when a policy explicitly requests a materialized gated residual. The Ampere `wide`
candidate uses one accumulator but held the same
eight resident warps as two accumulators at the production width: 255 vs 236 registers and 81,920 shared
bytes in the compile probes. Only native whole-MLP receipts change the default. On a GH200, the BF16
SwiGLU (8192×2560→9216→2560) took 0.914× apart in forward and 1.004× in full training. Fresh allocator
peaks (apart → paired, bytes) were 805,306,368 → 536,870,912 forward and 1,248,855,296 → 1,097,860,096
training. The first Ampere wide form took 0.989× forward but 1.148× in training; it stays off.

### Table 2: consumer-to-op map

| Consumer (origin/main) | Uses | Contracts the template must keep | Deletion it enables |
|---|---|---|---|
| `moe.expert_projection`, from `moe.ExpertProjection` (gate, up, down; relu² variant; `swiglu_limit`) and `gpt_oss.GptOssProjection` (interleaved gate_up + per-expert biases, gpt-oss activation, down + bias), via `expert_dispatch` global and exchange | rows 5–8, 10, 12, 17/18, 20, 23 | **Precision:** operands cast to the compute dtype, accumulation in at least fp32, one rounding; dk in the master dtype, dx in the input dtype, both accumulated over the widest of compute/input/kernel; 'highest' fp32 exact or XLA. **Dropped tails:** rows past `sum(sizes)` are zero with zero cotangents; empty groups. **Expert parallelism:** per-shard metadata inside `shard_map`; fsdp layouts; a launch takes operands no automatic mesh axis splits (`dew.nn.sharding.automatic_axes`), its outputs typed by its operands' varying axes inside a checked `shard_map` (`dew.nn.kernels.launches._typed`). **Master gradient:** fp32 dk feeding the optimizer (the MoE precision suite: float64 sums and three Adam steps on every expert/fsdp layout). **Routes:** `route('grouped_matmul', kernel, target)`, `ran_kernel`'s reason, `chosen(grouped_matmul='xla'\|'mosaic'\|'cutlass')`, `kernel_refusal` codes; CUTLASS's grouped GEMMs (dew-cutlass) are a reference, named with `generation.chosen(grouped_matmul='cutlass')`, until the template's launch beats them (§7). **AD:** every order, jit and vmap (row 24's status says what vmap's qualification is). **Remat:** `checkpoint_name` residuals 'gate_proj'/'up_proj'/'down_proj' (`decoder_block.MLP_RESIDUALS`) survive fusion: a fused row saves residuals under those names or the policy names the template's | `grouped_projection`'s custom_vjp and its 'pallas' first-order-only limit; `_projection`/`_projection_jvp` as an implementation (it becomes the plain-JAX reference mainloop, §9); the six launch classes in `grouped_matmul.py` become one mainloop's configurations; vendored `ragged_dot.py`; `gather_expert_bias` + the activation passes in gpt-oss and ExpertMLP (rows 10, 17/18); `jnp.sum(slots * weights)` in gpt-oss (row 12) |
| `dense.Dense` and `dense.DenseGeneral`'s product (`projections.dot_general`): every dense projection a model builds (GatedMLP's gate, up and down, GatedDeltaNet's and attention's projections), a matrix product of one dtype | rows 1–3 | the layer's own XLA program where no launch takes any of the product's forward, input or kernel gradient (a declared cell's XLA, a mesh axis splitting the operands, a CPU), differentiated by JAX as before, each product's route reported; an interceptor's `dot_general_cls` (a quantized product) untouched; flax's promotion, rounding and bias (`biased`) | none until a dense cell leaves `DECLARED` at parity; then XLA's dot on that cell |
| `derivatives.linear_tangent` in `norm_swiglu.rms_norm` (from `norms.rms_normalized`: attention, linear, dc_ae) | rows 15, 1/2 | stored dtype, `offset` (Gemma's 1+w), `after_cast` (Llama vs Gemma order), `epsilon`, fp32 statistics, the inverse rounded once, the mean square saved (2bc2bcf5e); JVP of every order through `linear_tangent`; `axes` sharding; route `rms_norm` | norm_swiglu's `RmsForward`/`RmsBackward` launches where a GEMM follows (the norm becomes row 15's pre-pass plus prologue). Norms followed by no GEMM (Gemma's post-attention and post-feedforward norms, sandwich norms) keep the algebra's row functions, run by a toolkit row loop or XLA's fusion, whichever measures faster |
| `linear_tangent` in `norm_swiglu.stream_rms_norm` (from `norms.stream_rms_normalized`) | row 16 | as above, plus the summed stream stored rounded and its cotangent joined to the branch's | the stream-norm launch, replaced by the pre-pass writing `s` and `ms` |
| `linear_tangent` in `norm_swiglu.gated_rms_norm` (from `norms.gated_rms_normalized`: linear/Mamba2 out-norm) | row 15 with a gate side | the gate activation (silu/sigmoid) and its rounding; `precision.rms_statistics` owns its statistics and `precision.rms_weighted` the normalize–weight–gate arithmetic, shared with recurrence's epilogue | the gated-norm launch when its GEMM prologue is fused; the portable norm, fused norm and recurrence epilogue already share their arithmetic (row 962) |
| `linear_tangent` in `norm_swiglu.swiglu` and packed `swiglu` (from `activations.gated_product`: mlp, decoder_block, flux2, diffusion_gemma, dc_ae, attention, moe; and mlp's packed `gate_up_proj`) | rows 17, 18 | activations.py's rounding points; the Torch fixture's bitwise forward (test_causal_transformer's expert-gated product); a packed `gate_up_proj` = row 18's concatenated layout; JVP of every order | norm_swiglu's `Swiglu`/packed launches; mlp's gate and up side by side (`joined.side_by_side`); with rows 15 to 17, the whole `norm_swiglu.py` once its no-GEMM norms move (row above) |
| `derivatives.linear_tangent` in `kv_cache` paged attention | (attention's, not GEMM's) | — | — |
