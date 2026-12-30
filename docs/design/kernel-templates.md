# Dew's kernel templates: design

This document defines the algebra, hooks, structure, toolkit, mainloops and derivation for attention, linear recurrence and GEMM. The appendices map supported variants and consumer contracts to that design.

## 0. The vision

Dew describes attention, recurrence, GEMM and the row operations around them as JAX programs.
A GPU operation crosses the compiler boundary as a named `rime.*` composite with typed operands,
static attributes and a JAX decomposition. Rime chooses a legal schedule for the target and emits the
native kernels. Dew still owns the model, the rounding points, the derivative contract and the shard
on which each call runs.

The long-term goal is to generate a persistent kernel for a whole training step. A compiler that combines
a layer's operations needs to know which values live across them, which work can overlap and how much
register, shared and tensor memory each tile holds. Keep these facts explicit at each launch.
The compiler must be able to derive a schedule from the call and hardware even on a GPU with no timing
history.

- **Performance.** Measure hardware peak utilization, time and peak memory against the single best
  eligible implementation for the same work. Keep that reference as the default wherever Rime still
  trails it beyond the parity band in §7.
- **Coverage.** Qualify forward, backward and decode on the shapes models use. Compare the entire
  fused region, including preprocessing, saved values, partial reductions and hook gradients. Check
  whole-step performance as well as the individual operation.
- **Numerics.** The default is the fastest form that passes the accuracy and stability gates. Preserve
  the requested precision and deterministic reduction order. Higher precision remains available through
  the accurate policy.
- **Fusion.** Trace each variant's prologues and epilogues as hooks. A projection can consume normalized
  rows and a product can apply a gate, bias, route weight or block quantizer before storing its output.
  A reduction spanning several output tiles requires an owner for the complete row.
- **Backends.** Rime owns NVIDIA kernel generation. Dew retains independent Pallas Triton implementations
  and TPU kernels, including Splash. An optional Pallas tuning run can time legal configurations.
  The ordinary forward pass and the first training step require no tuning.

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
- Each function's backward, with its rounding and order stated: the delta rule's portable one is the recurrence's own adjoint a token at a time within every chunk at once (algebra.md §6.9's replay, `recurrence_forms.Forms.replay`), the walk's entering memories kept from the forward or walked again (`recomputed`), the chunks' cotangents passed back one chunk at a time (`recurrence_chunk`'s derived walk). Differentiating the WY products instead cancelled independently rounded paths under aligned keys (the decay's gradient 1.9 to 2.9 times the reference's, now 0.99 to 1.07). The GVA sum is an in-program loop.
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

**A forked call: a document entering an earlier document's final within one call.** A call over a forest of documents in one row (`dew.layout.Forks`: a request's questions over its shared state, a pair's halves over their prompt, a tree's candidates) runs in one walk over the row, whatever the forest's depth (`recurrence_chunk.Chunk.loads`). The walk keeps a table of memories: the call's given ones first (a row's start, a cache), then `held` it stores, held being the layout's bound on the documents another continues (`Forks.held`), never its documents bound. Each document enters one table slot (`loads[d]`, one-based; zero a zero memory) and, where another continues it, leaves its final in a stored slot (`stores[d]`). A parent is laid before its children, so the walk over the row's chunks in order stores a final before any child loads it. The backward walks back, summing each child's load cotangent into its parent's slot and adding it to the memory's cotangent where the parent stored it. The table and the loads are per document, independent of how a walk lays its documents. The portable walk, Mamba-1's portable scan and the TPU's SSD scan walk them in place: a document's memory is taken up at its first token wherever it falls in its chunk and stored after its last, each document's segment of a chunk a window of the chunk's own forms (`recurrence_forms.Forms.prepare`'s `window`, every other token the identity step), so a forked row's temporaries are its packed row's and its table's, equal at a documents bound of D and 4D (row 5353; `tests/test_forked_calls.py`). The Mosaic GPU template lays a forked call's documents as it lays a packed call's, each a sequence of its own chunks from a chunk's edge (fla's varlen layout, `chunked_launch.ForkedChunks`), each row walking its documents' sequences in turn: on the GPU a forked row costs its packed row at the same documents bound; walking documents in place there means walking every packed call in place, its varlen layout redone across its launches (row 5353's remaining half). Mamba-1's template walks a document's state in place a token at a time, its backward a block's documents alone. A document may also take an entry write with its load (`Chunk.entry_key`: Mamba-3's trapezoid writing its parent's last token again at the child's first), added to the memory it takes up at its first token, its gradient the entered memory's. The recurrence template's walks keep the table as the portable walk does: a chunk taking a document up reads its slot (a given memory, or a stored one each thread wrote back through global memory and reads back itself, behind a proxy fence where TMA wrote it) and adds its entry write, and the reverse walk writes each taken memory's cotangent and sums a stored slot's into it. A call whose documents run as sequences of their own in parallel cannot wait on a final, and one whose state passing takes a memory at a chunk's edge alone cannot take one mid-chunk: fla's varlen port and mamba_ssm's refuse a forked call, typed inherent refusals in selection.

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

A hook pairs a JAX function with its side operands. The kind of each side identifies its coordinate.
A head scalar is shared across the sequence. Query and output sides follow the query tile, while
key and score sides follow the key stream. A grouped product may also read a value at the current
group. In reverse, a side shared by several coordinates receives the sum of their contributions.

For entrywise programs, `dew._rime.hooks.program` traces the function on abstract lanes and translates
its equations with `rime.HookBuilder`. The program distinguishes floating values, predicates and unsigned
words. It records casts and rounding explicitly. `hook_program_info` decodes the canonical program once,
so argument placement, result shapes and the JAX decomposition all read the same nodes and axes.
A side read needs its axis, span, entry index and entry count. A partial last run still contributes
its live columns.

A grouped GEMM hook acts on the logical rows after gathering; each group side is repeated on its rows.
Its tiled implementation derives a fragment from that whole program: each live input of one row and
output-form block must follow its declared coordinate independently of the tile's origin. Otherwise the
whole program runs. A fixed-shape hook identity or a sample tile lowering cannot prove row locality.
The epilogue still acts on zero accumulators beyond the final group's rows; those output rows and their
cotangents are not padding. A dense hook may instead use its complete logical domain. A row-independent
reduction may run on fewer rows when its entire feature axis is covered. The gate uses the issuer's real
fragment width, not the requested output width alone. Recipe-owned quantizers keep their native block
reader; their caller-provided activations are restricted separately before a fused route is admitted.

**Hook identity and fusion.** A compiled launch depends on the traced program, its static attributes
and the layouts, dtypes and axes of the operands. A backward launch also depends on the pullback and
its saved values. Changing any of these can change the legal tile, the result aliases or the work a
candidate must perform. Reuse a lowering or a timing only for a matching program on a compatible target.

A function that reads across a tile may require a separate operation. For example, a sum across all
columns of a wide row needs the contributions of every column tile. Use a row composite where its
reduction and epilogue describe that operation. If the launch cannot express the function, keep the
complete function in the surrounding JAX program and report the route. A fused and a separate
implementation must agree on the output shape, dtype, rounding and derivative of every live result.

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

**Whole rows and packed blocks.** When a reduction crosses the columns of a contraction tile, Rime's
rows composites own the standalone launch: the norms (`rime.row_norm_fwd`/`_bwd`,
`rime.mhc_collapsed_norm`), a depth read (`rime.mixed_sources`), a block quantization
(`rime.block_quantize`, its prologue an element program over a joined product's parts) and any
elementwise row program (`rime.row_map`, an entrywise prologue's pullback). A consumer supplies the
element program and its rounding points; each composite's decomposition is the launch's meaning.

**From a call to a launch.** `dew._rime.composites.launch` captures the callable, its operands as
abstract shapes and dtypes, and its static attributes. The planner sees one shard's work. The
decomposition defines the results and gives the compiler a portable computation. The native contract
includes operand order, result shapes and dtypes, aliases and any outputs that must start at zero.
A split decode, for instance, supplies the cache scales before the sinks and passes its partial values
and log-sum-exp statistics to the merge. A packed attention backward must keep the gate's actual
cotangent dtype when budgeting its tiles.

Rime's compiler owns device instructions, legality, pipelining and allocation. Its GPU code generator
(`rime-ptx`) separates the shared machine, pipeline, memory and synchronization machinery from
`attention`, `gemm`, `recurrence` and `rows`. The planner and emitter must agree on the lifetime
and size of every allocation, including alignment and double buffering. The epilogue and quantizer
use the same `rime.block_scale_layout()` for packed scales. Dew does not reconstruct a second GPU
schedule from a JAX trace.

| Target | Product and storage | Scheduling constraints | Representative hardware |
|---|---|---|---|
| sm80, sm86, sm89 | `mma.sync`, register accumulators | Warp tiling, asynchronous copies and shared-memory barriers | A100, A10, L4 |
| sm90 | `wgmma`, register accumulators | TMA, warpgroup roles, cluster and multicast legality | H100 |
| sm100, sm103 | `tcgen05`, tensor memory | Collective issue, tensor-memory lifetime and role synchronization | B200, B300 |
| sm120 | `mma.sync`, register accumulators | Derive the tile and stages from the part's own memory budget | RTX PRO 6000 |
| TPU | MXU, VMEM | Lane alignment, DMA and scoped VMEM | v5e, v6e |

An instruction family determines the operand layouts and accumulator locations it supports. The device
determines which combinations are legal and how many programs fit. In particular, sm120 has neither
`tcgen05` nor tensor memory. Its shared-memory budget differs from the A100's, as do those of sm86 and
sm89. A new generation needs explicit support for any architecture-specific instruction it uses.
Older hardware without bf16 tensor cores, such as sm75, lies outside these GPU families.

**Pipeline and scheduling invariants**

- A producer fills a slot only after the last reader releases it. A consumer waits once for the
  correct phase and releases the slot after outstanding matrix products finish reading it.
  A second wait on a reused barrier can consume the next phase. A skipped block must still respect
  the producer's and consumers' shared progression through the ring.
- A tile plan specifies the load origin and extent of each operand, including masks for partial
  tiles. An asynchronous copy must respect its alignment and bounds. A shared-memory store visible
  to other threads may still need a fence before a TMA read.
- A collective product reserves storage across its participating CTAs. Each CTA owns its input
  contribution, observes completion and finishes reading its results before the allocation can be
  reused. In a two-CTA tensor-memory product, release requires both readers.
- A program cannot wait for a peer that the device may never schedule while the program is resident.
  Assign each output to one program, combine partials in a dependent launch or let the final arrival
  perform a merge. Deterministic reductions must combine the same partials in the same order on every run.
- Grouped and ragged launches must account for unequal work, including empty groups and the last
  partial wave. Persistent schedules can distribute the longest ranges first. Evaluate raster order,
  swizzle, split depth, split keys and the cost of the workspace and final reduction together.
- A dependent launch may prepare addresses early. It must observe the producer's writes before
  reading its partials. A prefetch hint supplies no such ordering. Only credit overlap that the
  producer and consumer can actually achieve.

The mainloop sets the overlap structure. GEMM streams the operands through the reduction and delivers
the accumulator to the epilogue. A chained product may accumulate across several consecutive depth
ranges. Its accuracy contract applies to the combined contraction. Attention carries the online
softmax state and the weighted values through the live key tiles. Recurrence orders the chunk's
products around the carried state and the dependencies between chunks. A fused solve saves intermediate
traffic where its live state fits. A split solve pays the extra traffic and may improve residency.

**Work and device facts.** The cost model must account for issued work on each pipe, memory traffic
at each level and occupancy. Separate matrix products by input and accumulation mode. Include scalar
arithmetic, exponentials, conversions, masked tiles, hook instructions and the partials consumed by
later launches. Model FLOPs for utilization are a separate quantity. Counting issued instructions as
model work would reward redundant computation.

Device facts include the instruction set, multiprocessor count, clock, memory rates, cache sizes and
allocation limits. Use the running device's attributes or the requested compile target's facts.
Keep measured latencies tied to the die and clock where they apply. A bandwidth plateau or handoff
cost measured on one part cannot establish that cost on another part. Missing evidence remains
unknown.

**Pallas launches.** The Triton backend runs on Dew's pinned JAX stack. The first Pallas launch
registers the marked call, correctly rounded divide and reduced-precision lowering together.
`dew._rime.triton.launch` reads the actual grid and static loop counts from a Triton program and
prices the work of the slices its instructions read and write. An operation with no price cannot
contribute zero by omission. Tuning must measure the resulting candidate when it cannot price the
complete program. TPU schedules use the chip's own tile, DMA and scoped-memory constraints.

**Qualification.** Check each mainloop against an independent high-precision oracle and the stability
suite, including hooks, partial tiles and training gradients. Exercise deterministic mode repeatedly
on one schedule. Check emitted code and resource use on the target architecture. A successful
compile establishes that a kernel fits the compiler's constraints. A native comparison establishes
its time and peak memory.

## 7. Choice: the one kernel each template derives

**Admission.** Resolve a call from its concrete shape, target, arithmetic, sharding and mode.
`selection.selected` returns the implementation, `decided` retains the reason and `select` also
publishes the decision to the trace. Ask the planner only when considering its candidate.
Use the actual shard dimensions, hook programs and precision for both the probe and dispatch.
Check the backward launches as well when training. An explicit implementation request keeps its
contract. Report an unsupported request with the reason the chosen kernel cannot run it.

On CUDA, a declined Rime composite cannot silently inline its decomposition in place of the
requested native kernel. Automatic selection can choose a supported implementation and records
the decision. For a dense alternative that materializes the scores, account for arguments,
non-aliased outputs and temporary storage before preferring it. A call may be portable even when
the device used for planning could not hold that dense execution.

**Scheduling.** Choose from legal schedules on the target. Account for registers per role, resident
blocks, shared and tensor memory, copy widths, stage depth, in-flight products and cluster size.
Select tile dimensions together with the reduction depth and the number of consumers. More stages
can hide latency while reducing the number of resident blocks. A smaller tile can improve the tail
of a ragged launch. Price these effects with the actual calls, including independent chains, serial
dependencies, raster order, L2 reuse and epilogue overlap. Use the assembler's register allocation
and spill report to check the resource estimate. A spill-free configuration can still be slower.

**Timing and defaults.** Report utilization against the target's hardware peak and compare with
the single best eligible reference for that operation, GPU, shape and phase. Examples include
FlashAttention or cuDNN for attention, cuBLAS or CUTLASS for products and FLA for recurrence.
A portable XLA implementation provides a correctness path. It is outside this performance comparison.

Use the same inputs, precision, deterministic settings and required outputs in both arms. Include
the work needed to prepare the operands and combine results. Interleave warmed measurements on
the same device, retain the samples and report peak memory with time. A named arm that handed off
to a different implementation supplies no timing for the requested kernel. Compare revisions only
where the same implementation ran in both arms.

Rime takes a measured cell at parity (within 5%) or better. Where Rime trails by more than 5%,
keep the best eligible reference as the default. A modest operation-level loss of up to about 15%
can be justified only by a faster fused region confirmed by the whole training step. A result
belongs to the specific shape, generation, dtype and phase measured. Timings from a retired kernel
do not establish the performance of its successor. An unmeasured call uses the eligible default
for its family and still needs qualification.

**Optional Pallas tuning.** A `KernelOp` supplies the legal configurations for the launches it
owns. The tuner measures proven configurations outside the program trace, keyed by the device,
shapes and program identity. It uses the same precision and placement as the run. A pinned choice
takes precedence. Reuse a measured choice only where the launch still accepts it. Keep contexts
isolated when workers compile different placements and precision policies concurrently.

## 8. Determinism, D and the backward

- **The attention backward is Rime's launch's** (§3): dQ summed across key tiles by atomic adds by default, in a fixed order under the deterministic flag, each key tile's program summing its group's dK and dV.
- **The default is the fastest form that passes both checks, atomic where that is faster**. Deterministic mode is one flag away and gets the same accuracy and speed gates. The fused ticket form, once proven, makes deterministic mode cost what FA's 5 products cost. The scoreboard measures both modes.
- **D** is the delta pre-pass (§1).
- **Every reduction in §3** (hook parameters, dbias, norm weight, split-K, split-KV) takes the fastest merge that passes both checks by default, atomic where faster; deterministic mode takes a fixed-order merge.
- **FP8 products** promote as §3's product declaration states (`product.eight`, `Product.promoted`), held to testing.md's FP8 product contract.

## 9. One owner per math, and the deletions

- **The portable CPU and TPU path is the algebra, run by a plain-JAX reference mainloop,** not a second implementation. Each template exposes it as one public `xla_mainloop(config)`, held to check 1 as every mainloop is (§6). Check 2 holds the native kernels as built: a GEMM's output element by element within its exact products, summed as the tensor cores sum them and rounded once into the output (`tests/native_certificates.py`); the recurrence's and attention's launches are Rime's, held by Rime's own gates. Tests hold every template to independent oracles:
  - naive softmax attention;
  - the token-by-token recurrence update;
  - `jnp.dot` at float64;
  - the releases' own code.
  
  So no check compares the algebra with itself. `chosen(reference)` keeps meaning the naive oracle, never the algebra's plain-JAX mainloop.
- **One hook system** (`hooks`, §4): attention's hooks, a GEMM's and the fuser's stages are each a `Hook(fn, sides)`, one identity tracer's and one lowering check's. A recurrence's `Hooks` are its transition's static forms (§12's transition values), algebra rather than hooks.
- **Deleted when each one's scoreboard row is met:**
  - `decode_attention.py`: deleted with the attention templates, Rime's decode the GPU default;
  - the hand Triton attention and the paged arms;
  - `fla_gdn.py`, `fla_kda.py`, `ssd.py`, and the portable chunk math as a separate algebra (`mamba_ssd.py` is deleted: Rime's linear rule runs the rated scan in 16-bit and fp32);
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
| 48 | `precision` / `force_fp32_for_softmax` / `arithmetic` | Rime's at its highest precision for an fp32 call declaring IEEE fp32 products (`attention.fp32_products`), where its plan admits fp32 products (mma.sync's families); else XLA's or the reference's | — |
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

Attention runs on Rime's launches: `rime.attention` (forward, backward and its `delta`) and `rime.attention_decode_direct`, `_split_kv` and `_merge`, bound by `dew.nn.attention_rime` over `dew._rime.composites.attention`. Rime enters each Op as one `Kernel('rime', ...)`, the GPU default (`_attention_preferred`, `_decode_preferred`, `kv_cache._paged_preferred`), its refusals typed Requirements with rows (`RIME_SUPPORTS`, `TF32_PRODUCTS`, decode's `PRODUCTS`, `RIME_PAGED`); nothing raises untyped. A reference returns as a call's default across the generation a receipt of Rime's own launch measured it ahead on (sm8x FlashAttention-2, sm9x FlashAttention-3, sm10x cuDNN: `attention_kernels.REFERENCES`, the one owner of the rule `_attention_preferred`, the attention benchmark and a release's timings read, `reference_for`), on every shape and card of that generation the reference takes, each slice of capability, phase, dtype and width dropped back to Rime's as Rime's launch beats it there (`RIME_KEPT`), until it beats it at the gate everywhere, in time and in memory (§1), when it and its supports are deleted.

#### `ATTENTION` (`attention_kernels.ATTENTION`)

| Kernel | Role | Deletion once Rime's row is met |
|---|---|---|
| `rime` | the GPU default where no reference measured ahead of it takes the call, and on every generation measured against none | — |
| `flash` (FA2/FA3 wheel), `flash_inference` (its forward beside Rime's backward) | reference; sm8x's and sm9x's default where it takes the call (`REFERENCES`); declared receipt cells | `flash_attention`, `FLASH_SUPPORTS`, `flash_architectures`/`flash_built_for`, `FLASH_PACKED_SEGMENTS`, the dew_flash_attn wheel and its build. |
| `triton` (tokamax Triton, reverse only) | reference | `triton_attention`, `TRITON_SUPPORTS`. |
| `cudnn`, `cudnn_inference` (its forward beside Rime's backward) | reference; sm10x's default where it takes the call and the program is one host's own (`REFERENCES`, `_held_to_one_gpu`); declared receipt cells | `cudnn_attention`, `CUDNN_SUPPORTS`, `mask_kernel`, `kernel_for_materialized_mask`, `one_head_width`, `cudnn_max_head_dim`. |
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
   - `vmap`: through `lax.composite`'s batching on Dew's JAX fork.
   - Forward mode and higher orders: `forward_differentiable` gives the fused kernel's value (Rime's launch's among them) with the reference's JVP. Reverse mode of order ≥ 2 differentiates that JVP, as the cuDNN and TPU kernels do today (`forward_mode_attention`).
   - A flash-style JVP mainloop (for sCM/rCM) is a later rung, not a contract.
7. **Sharding.** It runs per shard inside `shard_map`, with `tests/sharded.py`'s contract: no operand moved and no boundary copy.
8. **Determinism flag.** Under `--xla_gpu_deterministic_ops` Rime's launch runs its deterministic form, its dQ and GQA sums in a fixed order. It never refuses on that flag, which removes FLASH/CUDNN's `deterministic` refusals.

## Appendix B. Coverage: linear recurrence

Notation: `S' = T·S·E + W` with S of shape K×V per value head. "Values" are §3's transition values, "hooks" are §4's traced callables, "structure" is §5's, and "DAG" is §6's mainloop parameter (fused/split solve; sequential/parallel carry).

Every family below runs on one Mosaic mainloop skeleton per overlap structure (§6), its Family bundle per architecture, the math only in the chunk algebra. The ports of fla's kernels a row names (`fla_gdn`, `fla_kda`) multiply as their upstream does: under a run's numerics at the default precision (`dew.nn.numerics.Numerics()`) an fp32 product is one TF32, as fla's and mamba_ssm's Triton dots take it at their own default (`tl.dot`'s `input_precision`, fla's `SOLVE_TRIL_DOT_PRECISION`), the upstream run at that default its cells' reference (testing.md); a run whose configured precision is above the default (`ACCURATE`'s 'highest') is declined by the port (`recurrence_chunk._port_precision`) and takes the template or the portable math at that precision, IEEE, held to its own oracle, no port cell (TF32 by default, fp32 where accurate). The ports (and the TPU `ssd`, `short_conv`) stay production routes and speed references, unmaintained, until the row's cell on each family matches or beats them in time and memory with the gate passing; a deletion below happens in that head. Progress is the coverage matrix (§0): rows these families and consumers, columns sm80, sm90 and TPU.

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
| `mixers/mamba2.chunk_ssd` | `recurrence.chunk(SSD values)` (already a row of `chunk`) | **Output unrounded** in ≥ fp32 for the sequence-shard correction added after it; **zero-start final state** (`recurrence_algebra.entering` composes shards: `out += C·exp(acs)·entering`, `final += exp(Σ log_decay)·entering`) — this is `compose` with scalar T and must stay exact under `RESET_DECAY` resets (−1e4, finite so a 0/1-triangle matmul never makes NaN); the rated decay's **contraction domain** (rate ≤ 0, dt ≥ 0) the TPU scan's clamp assumes; the kernels' requirements (`recurrence_chunk.SCAN`: Rime's planner, varying axes, the TPU tiling); TPU kernel route (`ssd_kernel_platform`); state layout `[B,H,P,N]` vs the template's `[B,H,N,P]` (a swap at the boundary, no copy at a kernel edge) | `ssd.py` (TPU), `_rated_scan` in recurrence_chunk (rows 952, 954, 967, 971); the GPU's scan is Rime's linear rule (`mamba_ssd.py` deleted) |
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
  - No kernel takes a turn, the portable math's and Rime's alike (`recurrence_turned.frames`): each document is read in its own last token's frame, its queries and keys turned by its own turns from its first token less its last's (each turn within π, `scan.within_pi`, their prefix a double float taking whole turns off as it sums, `scan.rotation`), and the memory it enters turned in by minus its own turns, the walk's as it loads a forked document's slot (`Forked.turning`). No document reads another's turns, and each final memory is its document's last frame's, the recurrence's own: read in frames from a root's first token and turned back, the final memory's worst row was 9.6 times the recurrence's under a short memory, and a row's last token's frame let a later document move an earlier one's rotations (row 7419). A turn's gradient is formed in the crossing form, `Σ_{u<t≤s} dA_su (J q̃_s)·k̃_u` over the pairs the turn lies between: a chunk's own pairs by halves, the rest through the memories entering and leaving each chunk. Formed instead as a suffix sum of each token's frame cotangent (mamba_ssm's `angle_dt` backward), its terms cancel to the rounding of the keys' and queries' gradients, 120 times the recurrence's worst row from float64 (row 7419).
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
| 11 | Residual add `[M, N]` | epilogue side `(r, ("rows", "columns"))` | VJP passes the cotangent through; no reduction | compiled (`test_lowering`'s epilogue intermediates, `test_kernel_configs`) |
| 12 | Per-row scale (FP8 dequant; **MoE combine weights on the down projection**) | epilogue side `(s, ("rows",))`; `d_s = rowwise⟨d_out, acc⟩` → per-tile partials → `reduce(axis=column tiles)` | folds `slots * weights` into the down GEMM; the sum over top-k stays the unpermute | compiled (`test_kernel_configs`' row-scaled forward); partial: MoE's combine weights and FP8's scales applied after the product, the scale's gradient a full-array program |
| 13 | Per-column scale | epilogue side `(s, ("columns",))`; `d_s` via `reduce(axis=row tiles)` | | compiled (`test_kernel_configs`' scaled forward); partial: its gradient as row 12's |
| 14 | Several outputs and casts | `epilogue -> tuple`, `out_dtypes` | e.g. a bf16 output plus an fp32 pre-activation residual for remat | measured |
| 15 | RMSNorm on the LHS | algebra pre-pass `row_statistic(x[, branch]) -> (stream?, ms)`, a saved residual; prologue `apply(x_tile, ms_row, w_depth)` with sides `("rows",)`, `("depth",)` | `prologue_vjp` emits the dx row term's partials Σ_k(dn·x·w) per depth tile → `reduce(axis=depth tiles)` → an elementwise correction; dw partials → `reduce(axis=row tiles)`. Keeps norm_swiglu's rounding points: stored dtype, `offset` (1+w), `after_cast`, the inverse rounded once, the mean square saved | partial: Rime's fusion pass (Stage 5) forms it; Dew's JAXpr fusion engine that formed it is retired |
| 16 | Residual-stream norm (`stream_rms_norm`: `s = x + branch`, returns `s` and the normed) | the pre-pass writes `s` (rounded) and `ms` together (`norms.stream_rms_normalized`); Rime's fusion pass (Stage 5) splits stream sum + statistics into XLA and fuses scaling into the GEMM prologue | the prologue can't write the stream, so the pre-pass does | partial: models still call `stream_rms_norm` separately |
| 17 | SwiGLU/GeGLU/clamped/gpt-oss gate as the down GEMM's prologue | prologue over the LHS `g` plus side `(u, ("rows", "depth"))`; **its backward is the dx GEMM's epilogue**: `(dg, du) = swiglu_vjp(g, u, dh)` with sides g, u in dx's output space and two outputs | keeps activations.py's rounding (projections rounded, the activation rounded before the product; dh rounded before the VJP). Clamps (`swiglu_limit`, gpt-oss's 7.0) are pointwise | compiled (`test_kernel_configs`' gated forward and kernel gradient); partial: production applies SwiGLU in XLA, the prologue's backward outside the dx product |
| 18 | Paired gate\|up up GEMM with a SwiGLU epilogue | `rhs = (W_g, W_u)` sharing the TileMap → `accs = (acc_g, acc_u)`; or one weight with `layout = interleaved` (gpt-oss: even/odd columns) or `concatenated` (a packed `gate_up_proj`: halves) → output tile width `bn/2` | the backward needs `g, u` (saved 2N or recomputed): the choice layer picks between rows 17 and 18 per shape | measured on an H100; partial: SwiGLU after the paired product, not as its epilogue |
| 19 | relu², GeLU (erf), tanh-GeLU, sigmoid | pointwise epilogue or prologue | the fuser needs fork rules for `erf`/`erfc`/`reduce_precision` (the GEMM design review's finding 8); Pallas Triton's 16-bit division, `logistic` and negative powers go through fp32 (fix/gemm-tests-a100) | interpreted (relu's fused gradient); partial: relu², the GeLUs and sigmoid untested as hooks, production runs them in XLA |
| 20 | fp32 outputs at 'highest' (IEEE sums) | `Product(promote_every=64)` | the same mechanism as FP8 block scales; an fp32×fp32 product above default precision is computed at it or routed to XLA (`grouped_matmul.GROUPED`) | native (`test_gpu_gemm`'s exact-sums cell); no timing receipt |
| 21 | FP8 E4M3/E5M2: per-tensor, per-row/column, 1×128 and 128×128 block scales (DeepSeek-V3) | `product.eight`, each 128-deep step promoted; per-tensor/row/column scales are epilogue sides (rows 12/13); block scales are step scales: each exactly summed step's partial times its rows' and columns' scales before its add (`mosaic_gpu.gmm`'s `step_scales`, `Issuer.summed_apart`'s `scale`; `gemm.blockwise_fp8_product`, selector `blockwise_fp8`, its portable branch `xla_products.step_scaled`) | built against the FP8 gate contract (§8; testing.md, FP8 products); the step-scaled product is a forward, a recipe's gradients its own products of requantized operands (row 2513): the input gradient the same product of dY and a K-major Wᵀ, the kernel gradient `gemm.blockwise_fp8_kernel_gradient` (`mosaic_tgmm.tgmm`'s rows-contiguous `k_major` form with step scales, groups of whole 128-row blocks); the recipe whole, quantizing and differentiable, `projections.blockwise_fp8_projection` | measured (858 µs, cuBLASLt's 622); block scales interpreted (`test_gemm_blockwise`), native in tests/blockwise_matrix.py's cells; on a GH200 the template's forward took 0.020-0.038x XLA's time for DeepSeek-V3's routed gate, up and down and Qwen3-30B-A3B's gate, so the selector takes a forward's template walk wherever it plans a tile (row 4518); the kernel gradient and a fused epilogue unmeasured, XLA's unless named |
| 22 | MXFP8/NVFP4 & sm80 FP8 | NVFP4 weights decoded stage by stage in the mainloop (`mosaic_gpu.gmm`'s `scales`, `gemm.nvfp4_product`, selector `nvfp4`); frozen FP8 weights are `dew.quantization`'s (W8A8, row 12455); quantizing FP8/NVFP4 epilogue (`quantized.QuantizedRows`, row 8547); a delayed-scaling NVFP4 MLP's chain, its up projection's block-scaled tcgen05 epilogue scaling its sums and quantizing the down projection's rows at the delayed tensor scale, its codes stored two a byte from the registers holding each pair (`gemm.nvfp4_block_finished`, `quantized.Form`'s `packed`, rows 12721, 12743; interpreted as a B200's and compiled for sm100 in `test_gemm_nvfp4_chain`, its B200 time an intention); MXFP8 through tcgen05's block-scaled MMA (`gemm.mxfp8_product`, software `MxFp8.decoded` on `bits.E8M0_SCALE_FORM`, row 9040), one CTA's, or a pair's at 64 columns a CTA (an MXFP8 tile the derivation offers where two accumulator turns at 128 a CTA fill tensor memory), the pair's rows' scales split between its CTAs and its matrix's held whole in each, the leader copying both to tensor memory (`mosaic_sm100.PairedScaleRing`, row 16506) | NVFP4's packed kernel declared for A100 and H100 decode (`NVFP4_CELLS`); MXFP8's and sm80 FP8's templates named until measured | NVFP4 native on sm90/sm80 (`tests/nvfp4_matrix.py`); sm80 FP8 & NVFP4 quantizing epilogue interpreted and compiled (`test_gemm_nvfp4`, rows 8547, 8548); MXFP8 interpreted (`test_gemm_mxfp8`), compiled, native in `tests/mx_matrix.py` (row 4519); the pair's MXFP8 projection at its derived tile compiled for sm100 (`test_gemm_tcgen05`), its native check an intention (no interpreter models a collective product) |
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
| `moe.expert_projection`, from `moe.ExpertProjection` (gate, up, down; relu² variant; `swiglu_limit`) and `gpt_oss.GptOssProjection` (interleaved gate_up + per-expert biases, gpt-oss activation, down + bias), via `expert_dispatch` global and exchange | rows 5–8, 10, 12, 17/18, 20, 23 | **Precision:** operands cast to the compute dtype, accumulation in at least fp32, one rounding; dk in the master dtype, dx in the input dtype, both accumulated over the widest of compute/input/kernel; 'highest' fp32 exact or XLA. **Dropped tails:** rows past `sum(sizes)` are zero with zero cotangents; empty groups. **Expert parallelism:** per-shard metadata inside `shard_map`; fsdp layouts; a launch takes operands no automatic mesh axis splits (`dew.nn.sharding.automatic_axes`), its outputs typed by its operands' varying axes inside a checked `shard_map` (`dew.nn.kernels.launches._typed`). **Master gradient:** fp32 dk feeding the optimizer (the MoE precision suite: float64 sums and three Adam steps on every expert/fsdp layout). **Routes:** `route('grouped_matmul', kernel, target)`, `ran_kernel`'s reason, `chosen(grouped_matmul='xla'\|'mosaic')`, `kernel_refusal` codes; **AD:** every order, jit and vmap (row 24's status says what vmap's qualification is). **Remat:** `checkpoint_name` residuals 'gate_proj'/'up_proj'/'down_proj' (`decoder_block.MLP_RESIDUALS`) survive fusion: a fused row saves residuals under those names or the policy names the template's | `grouped_projection`'s custom_vjp and its 'pallas' first-order-only limit; `_projection`/`_projection_jvp` as an implementation (it becomes the plain-JAX reference mainloop, §9); the six launch classes in `grouped_matmul.py` become one mainloop's configurations; vendored `ragged_dot.py`; `gather_expert_bias` + the activation passes in gpt-oss and ExpertMLP (rows 10, 17/18); `jnp.sum(slots * weights)` in gpt-oss (row 12) |
| `dense.Dense` and `dense.DenseGeneral`'s product (`projections.dot_general`): every dense projection a model builds (GatedMLP's gate, up and down, GatedDeltaNet's and attention's projections), a matrix product of one dtype | rows 1–3 | the layer's own XLA program where no launch takes any of the product's forward, input or kernel gradient (a declared cell's XLA, a mesh axis splitting the operands, a CPU), differentiated by JAX as before, each product's route reported; an interceptor's `dot_general_cls` (a quantized product) untouched; flax's promotion, rounding and bias (`biased`) | none until a dense cell leaves `DECLARED` at parity; then XLA's dot on that cell |
| `derivatives.linear_tangent` in `norm_swiglu.rms_norm` (from `norms.rms_normalized`: attention, linear, dc_ae) | rows 15, 1/2 | stored dtype, `offset` (Gemma's 1+w), `after_cast` (Llama vs Gemma order), `epsilon`, fp32 statistics, the inverse rounded once, the mean square saved (2bc2bcf5e); JVP of every order through `linear_tangent`; `axes` sharding; route `rms_norm` | Rime's row norm launches (`rime.row_norm_fwd`/`_bwd`) where a GEMM follows (the norm becomes row 15's pre-pass plus prologue). Norms followed by no GEMM (Gemma's post-attention and post-feedforward norms, sandwich norms) run Rime's row norm or XLA's fusion, whichever its selector takes |
| `linear_tangent` in `norm_swiglu.stream_rms_norm` (from `norms.stream_rms_normalized`) | row 16 | as above, plus the summed stream stored rounded and its cotangent joined to the branch's | the stream-norm launch, replaced by the pre-pass writing `s` and `ms` |
| `linear_tangent` in `norm_swiglu.gated_rms_norm` (from `norms.gated_rms_normalized`: linear/Mamba2 out-norm) | row 15 with a gate side | the gate activation (silu/sigmoid) and its rounding; `precision.rms_statistics` owns its statistics and `precision.rms_weighted` the normalize–weight–gate arithmetic, shared with recurrence's epilogue | the gated-norm launch when its GEMM prologue is fused; the portable norm, fused norm and recurrence epilogue already share their arithmetic (row 962) |
| `linear_tangent` in `norm_swiglu.swiglu` and packed `swiglu` (from `activations.gated_product`: mlp, decoder_block, flux2, diffusion_gemma, dc_ae, attention, moe; and mlp's packed `gate_up_proj`) | rows 17, 18 | activations.py's rounding points; the Torch fixture's bitwise forward (test_causal_transformer's expert-gated product); a packed `gate_up_proj` = row 18's concatenated layout; JVP of every order | norm_swiglu's `Swiglu`/packed launches; mlp's gate and up side by side (`joined.side_by_side`); with rows 15 to 17, the whole `norm_swiglu.py` once its no-GEMM norms move (row above) |
| `derivatives.linear_tangent` in `kv_cache` paged attention | (attention's, not GEMM's) | — | — |
