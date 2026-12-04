# Algebraic optimization: Dew derives the cheapest form of its own math

Design record, 2026-11-01. This is the binding design for how Dew rewrites the math of its programs and kernels
into cheaper or more accurate equivalent forms. Work items live in the [roadmap](../roadmap.md). It builds on
[the kernel templates](kernel-templates.md), [training](training.md) and [testing](testing.md).

## 0. The idea in one paragraph

Autodiff and plain code produce correct math, not cheap or stable math. A unit norm's backward, for example, reduces
over each row; a norm of norms makes those reductions wait on each other, so the backward reads every row several
times. Three algebraic laws (linearity of sums, pulling a per-row scalar out of a sum, distributivity) make every
reduction independent, so all of them run in one pass. Today such rewrites are derived by hand as custom VJPs or
template algebra. Dew instead holds every equivalent form of a computation in an e-graph, applies declared rules
until no new form appears (equality saturation), and extracts the cheapest form whose error meets the precision
policy. Today saturation also stops at limits derived from the region's size (§6.6). Extraction uses
egglog's greedy DAG extractor under Dew's model, checked against exact extraction where the oracle is on
(§6.5). Compile-time admission uses each rule's static rounding class. For declared stable forms, the
dev-time generator measures candidates' error (§1.5) and emits reviewed Python. The compile-time pass rewrites
the program a user composed, including its autodiff output. Nothing runs at runtime.

## 1. The engine: `dew.algebra`

### 1.1 Two modes

**The dev-time mode** (§6.11) generates stable numeric forms (`StableForm`, including §1.5's acceptance
cases) and checks flat component pilots. Production still derives a template's forms at trace time and
traces each surrogate's written bodies, not its pilot's generated functions.

| Mode | When | Input | Rule sets | Output |
|---|---|---|---|---|
| Dev time | `python -m dew.algebra.generate` | stable forms and flat component pilots | search and sample stable forms; check components as written (§1.5) | checked-in modules with a shared accuracy and regeneration suite |
| Compile time | the program pass, once per program Dew compiles at its seam (§2) | the traced jaxpr of a training step, an evaluation, a rollout or a serving program, a step's backward included | `identities`, `contracted`, `linear`, `joined`: small and fast, admitted by rounding class (§1.4) | the rewritten jaxpr, compiled under the program's own options |
| Runtime | never | — | — | — |

- **Dev time** searches and checks stable numeric forms. It emits flat template and surrogate component
  pilots as written, without searching them for alternatives. Both write checked-in `*_derived.py`
  alongside their declarations. They are dev-time checked twins of the written math, never run in
  production (rows 3272, 6109, by measurement: §6.11).
- **Compile time** covers only what Dew cannot know in advance: the composition a user's model, objective and
  optimizer make, and the backward JAX's autodiff traces for it. It runs on every program Dew compiles at its
  seam: training steps, and the forwards of evaluation, rollouts, sampling and serving, which gain from it too,
  serving above all. Inside a program, the bodies Dew owns are marked (§6.10): a protected
  body stays as written, a surrogate's and kernel glue's are rewritten within their own marked call, and an
  algebra span with no effects over arrays opens into the region around it (any other is rewritten within its
  call); the pass rewrites the composition and its autodiff output
  around them. Its rule sets are the ones whose saturation
  is fast and whose rounding class is static, so its cost is bounded by the program's size (§6.6) and it needs no
  sampling.
- **Runtime** runs nothing of the engine: a compiled program is ordinary XLA, and a generated module is ordinary
  Python.

### 1.2 Language, leaves and regions

- **E-graphs:** [egglog](https://github.com/egraphs-good/egglog), used through its Python bindings, not forked.
  Saturation stops at limits derived from the input's size (§6.6), never at a wall-clock limit, so the same input
  gives the same output in any process. Dew writes one piece itself: extraction that prices shared values once (a
  DAG cost), since a reduction read once and used twice costs one pass. Extraction under that cost is egglog's
  greedy DAG extractor by default; Dew's exact extractor is its oracle (§6.5).
- **Language:** the arithmetic core of a jaxpr:
  - elementwise operations, casts, broadcasts, reshapes and transposes;
  - reductions (sum, max, min), `dot_general` and select;
  - rsqrt, sqrt, exp, log, log1p, expm1, abs and sign.
- **Opaque leaves,** never rewritten: Pallas kernels, collectives, sharding constraints, random numbers,
  callbacks and effects.
- **A manual mesh's body** (`jax.shard_map`'s, each device's program) is a boundary, not a leaf: the pass
  rewrites inside it in the map's recorded context (its newly manual axes bound, its abstract mesh manual,
  its variance checked as the map checks it), each traced value typed by the manual axes it varies over, and
  nothing moves across it. No constant reaches its body: JAX stages a map's body, as a checkpoint's, without
  constants, and their replay and lowering pass none, so a form whose program holds one is not spliced
  (`program._splices`) and an `Algebra` span closing over one is rewritten within its call (row 6578, its
  review's F1; rows 10692, 10720).
- **Marked regions** (§6.10): Dew brackets a span of a computation with a marker primitive whose JVP and
  transpose rules bracket the span's tangent and cotangent too, so a span keeps its marker through autodiff. A
  marker carries its kind as an object, never a name string:
  - `Protected`: the error-free transforms of `dew.nn.precision` (`two_sum`, `two_product`, `compensated_add`,
    `compensated_difference`; `compensated_sum` with its site's declaration, row 4026; `widened_reduction`'s
    widened path, a span of its own whatever its caller's)
    and the numerics bodies of custom derivatives (§1.3). A protected span is a boundary no region crosses: it is
    opaque to both the compile-time pass and the dev-time search. The generator searches separately declared
    stable forms (§1.5), whose results land only as reviewed generated code.
  - `Surrogate`: a declared surrogate gradient's forward or backward body (§1.3). Rules rewrite inside it, and no
    rule relates it to anything outside it.
  - `KernelGlue`: the XLA glue of a kernel's custom derivative around its Pallas launches, which rules rewrite as
    any other math; the launches stay opaque leaves.
  - `Activation`: an activation's gated or ungated product (the fusion seam its epilogue reads), which rules
    rewrite within, as a `Surrogate` span's body.
  - `Algebra`: a derivative written only to restructure algebra (§1.3), which the pass rewrites freely: a span
    with no effects over arrays whose body holds no constant opens into the region around it, and any other is
    rewritten within its call, as a control-flow body is (its constants at hand, its inputs arrays). A span
    closing over an array opens nowhere, a top-level program's or a nested jit's included: opened, its
    constants would be the enclosing program's, which a manual mesh's body and a checkpoint's bind none of
    (`program._opening`).
- **Control flow:** the bodies of `scan`, `while`, `cond`, nested `jit` (`pjit`) and checkpoint (remat) are regions
  of their own, rewritten in place and recursively (a body whose constants are not all at hand, or one of
  whose inputs is no array, is left as traced). Bodies are never unrolled, so a step's program depth stays
  fixed. Nothing moves across a body boundary or a loop carry.

Reassociation would cancel exactly the residual the error-free transforms exist to keep: `compensated_add`'s low
word, or the compensated sum that holds Mamba's D gradient inside check 1 (a plain sum puts it at 1.60 times the
reference's error, past the gate's 1.5).

### 1.3 Custom derivatives and surrogate gradients

Dew holds 58 custom-derivative sites (the inventory of 2026-11-01, by class: 24 kernel, 26 numerics, 8 surrogate),
and two more since, retired again: nGPT's join and normed hidden (`ngpt.stepped`, `ngpt.normed_hidden`, row
1308) reversed in two passes only to restructure the norm's algebra (§0's example). Since row 11940 JAX
differentiates `ngpt.stepped` and `ngpt.normed_hidden` as written, and neither declares a derivative rule, so no
hand-written algebra derivative is left in `src/dew`. Both call `precision.l2_normed`, whose `Protected`
range-safe tangent (a Numerics site, below) the pass leaves as written. Their contract
(`test_ngpts_join_and_normed_hidden_hold_every_order`) checks every order finite at the normal, least-normal and
largest input scales wherever the float64 reference is a normal float32, the plain formula is finite and no sum
overflows (`tests/contract_support.py`).

The engine sees through every site (a `Protected` body it reads and leaves as written): it rewrites inside each
custom VJP's and JVP's forward and backward bodies, by the site's declared class:

- **Kernel** (the norm and SwiGLU kernels, the GEMM and attention templates, the recurrence kernels, the paged and
  Splash attention kernels): the launches are opaque leaves and their XLA glue is `KernelGlue`, rewritten freely.
  A kernel site's `linear_tangent` portable tangents are ordinary math and are rewritten as well.
- **Numerics** (`nn.categorical`'s label, soft-label and divergence tangents, `sampling.flow`'s range-safe KL,
  `nn.precision`'s compensated and correctly rounded functions, the recurrence algebra's decay prefix and readout,
  `exact_gelu`, the grouped projection's widened sums, among them): both bodies
  are `Protected`. They exist to restructure math for accuracy, often at a cost (the decay prefix costs 4–26% more
  for 3.6–4.5 times less error), so no compile-time rule undoes them. At dev time the generator searches the
  alternatives of a body declared as a stable form (`generate.StableForm`; today §1.5's two acceptance cases,
  no Numerics site's) and proposes one only where its sampled error meets the body's own (§1.5).
- **Surrogate** (`Objective.with_gradients`' rules, node perturbation, the quantized convolution's
  straight-through backward, `rounded_operand`'s straight-through tangent, among them): a declared
  form, `surrogate(forward, derivative)` (row 3271), whose derivative is a rule, not the forward's. The engine
  optimizes inside each body (`Surrogate`) and never replaces the rule with autodiff's derivative of the forward,
  nor equates the two.

Each site declares its class where it defines its derivative (`dew.nn.derivatives`: `declared_derivative` or
`declared_tangent` with its kind, or `surrogate`; §6.10), so the class is read from the site, never inferred. A
bare custom derivative in `src/dew` fails a slop check (SLOP026), it takes no default. Each declaring function wraps
`jax.custom_vjp` or `jax.custom_jvp` around its primal and its rules, each one marked call of its kind
(`dew.nn.derivatives.bound_span`: its arrays the operands, its other arguments and its `nondiff_argnums` bound
in), the custom rule outermost, so a differentiated call traces its rules alone, each where it runs, and the
check (SLOP026, row 4012) refuses `jax.custom_vjp` and
`jax.custom_jvp` anywhere in `src/dew` but `dew/nn/derivatives.py` (a reference to JAX's `custom_vjp_call_p` is
no application). A custom call of another library's, which declares nothing, has its bodies rewritten as any
glue is (§6.2), reorderings over its values held by the dominance rule alone (§6.3).

### 1.4 Facts and rules

- **Facts about each value** (e-class analyses): shape, scalar dtype, and magnitude where the program
  proves it (§6.3). The region's traced types and parameter table seed dtype propagation (§6.3).
  Constant and sharded axes and a rounding class per value are not built: a hoisting rule reads a
  broadcast's laid axes, no price reads a link, and a rule set states its rounding class (§6.4).
  Error is measured per candidate, never held as a fact (§1.5).
- **Rules,** in declared sets in one place, each set tagged with the modes it runs in:
  - **linear algebra** (compile time and dev time): join sums of floating counts when their partial
    counts fit the dtype exactly (`joined`); keep ordinary rounded reductions separate (row 13161).
    Hoist a laid factor out of a sum, distribute, or factor a shared operand out of two products.
    A scalar power of two crossing a contraction needs a proof that the reordered intermediates
    neither flush nor overflow (row 13162); that move is not admitted today. A row or column scale
    can be lifted along the axis a product keeps (`(diag(s) X) Yᵀ ≡ diag(s) (X Yᵀ)`). An extremum
    stays over its written rounded products: scaling can collapse distinct values into a tie and
    change how its cotangent is shared. A derivation whose forms nothing differentiates (a template's
    own walk, `derive.Reduction.undifferentiated`) of the fast class takes a positive literal scale out of
    it (`rules.UNDIFFERENTIATED`, the same bits): attention's forward takes its raw products' maximum and
    scales it once a row, as FA3 does (M-NA-95b); an accurate form's scaled tile is formed anyway for the
    comparison that holds its largest weight to one.
    The direct transposed byte product distinguishes the RHS kept axis. It lifts a positive dyadic
    scale only over exact byte casts and full float32 accumulation with at most 256 contracted entries
    (row 13172): every integer partial sum fits, and the shift stays normal for each nonzero term.
    The enclosing proof follows literal scales through broadcasts and selection. Arbitrary scales,
    unproven modes and explicit/manual placements do not take this transposed rewrite.
  - **identities** (compile time and dev time): commutativity, two float32 negations, and a proved
    float16 or bfloat16 round trip through float32. A matched cast pair can start its own window.
    Both casts must preserve the original abstract value and carry no explicit or manual placement.
    The narrow value must be known to contain only zeros or normal magnitudes (including infinities),
    without assuming finite program
    inputs. CPU casts independently quiet float16 signaling NaNs and erase bfloat16 NaN payloads;
    a combined XLA round trip can hide this by deleting both casts. Narrow subnormals remain as
    written until preservation is known for every lowering; a bfloat16 subnormal is subnormal in float32
    too. A reciprocal square root's form and a magnitude's magnitude remain XLA's simplifier's.
  - **reuse** (`reuse`, `reorders`, row 9035): a value the forward already computed. The set is
    dev-only: on the GH200's default-route SimpleDiT-B step (M-AL-2, row 9777) it changes the native
    program and holds check 1, but its device time is within the A/A's spread, so it buys no speed for
    the reordering it costs. An equal term is one e-class and extraction prices a shared
    one once, so a value written twice is read once without a rule. The rules relate a new value to another
    the program holds or hoist a division past a broadcast or square root: a quotient by a value whose
    reciprocal the program holds, `a / y` as `a (1/y)`, also for a held `integer_pow(y, -1)`. Admission
    depends on the divisor's range facts, whether it was clamped, selected, or made another way. A quotient
    by a broadcast divisor can be hoisted to a per-row
    reciprocal, `a / broadcast(y)` as `a * broadcast(y^-1)`, and a quotient by a root (directly or
    broadcast), `a / sqrt(v)` as `a rsqrt(v)` (merging into any sibling `rsqrt(v)` when present).
    An explicit reuse arm runs at the compile point after AD, not in a transformable primal: otherwise
    sharing can sum two large cotangents before the reciprocal's transpose scales either of them.
    Over benchmark_step's and the parallelism matrix's step programs (2026-11-05, bodies included) the
    only pattern of note was a divisor shared by several quotients (42 to 452 of 423 to 794 divisions a
    suite). A shared or hoisted reciprocal unguarded overflows where `a / y` is finite (a subnormal `y`),
    makes a NaN of a zero `a`, and flushes to zero where a large `y`'s quotient keeps its value, so each rule
    fires only where its divisor is held away from zero (its floor, `rules.log2_floor`: an epsilon's, or
    `_SoftmaxTrack`'s `sum(exp(x - max(x))) >= 1` for finite `x`) and bounded (`log2_bound`: the reciprocal a
    normal float above the narrowest float's least normal power, `rules.least`) and either `|y| >= 1`
    (`floor >= 0`, so `0 < |1/y| <= 1` can never overflow any finite dividend, with positivity required for
    reciprocal-root reuse) or the dividend is bounded with the product under the reach (§6.3). Window
    formation (`program._windows`) pulls sibling `rsqrt`, unit divisions and negative powers sharing a division
    head's radicand or divisor into the window;
  - **decoupled reductions** (declared forms and dev-time rules): dependent nonlinear reductions broken
    with correction terms. Stateful softmax and log-sum-exp merges use their own rescale; weighted or
    masked variance and bilinear covariance use the declared Chan–Golub–LeVeque merge in `moments.py`
    (row 9036), with independently ranged directional sums carried as described in §6.12. A Boolean
    mask excludes a sample before the centered square, including in its derivative;
  - **stable forms** (`stable`, dev time; §1.5; row 9037): `log1p` and `expm1`, a sum's logarithm taken out
    of its exponent (the log-sum-exp fold), logarithms of exponentials in log space (`log(exp(a) / exp(b))`
    as `a - b`, a KL's divergence of two softmaxes; `log(exp(a) exp(b))`, `log(exp(a))`), differences of
    near-equal sums rearranged to cancel exactly (`(x + y) - (x + z)` as `y - z`, `(x + y) - x` as `y`),
    products and quotients regrouped to stay in range (`(a b) / c` as `a (b / c)`, `a / (b c)` as `(a / b) /
    c`), a scale along a contraction moved to the other operand (§1.5's dV case), and a narrow float's sum
    added in float32 (widened sums: bfloat16's and float16's, `terms.WIDENED`). Each is measured before it is
    taken (§1.5);
  - **linear scans** (dev time; §6.9), built as the derivation's own sets; **error-free transforms** (dev
    time; §6.9), applied by the compensated candidate's printer. TwoSum writes a sum or difference as
    a rounded word and residual, TwoProduct does the same for a float32 or float64 multiply read directly
    by an elementwise sum, difference, or sum reduction. A compensated reduction takes an existing residual
    with its value into the same accumulator, before either word has to be rounded into the other.
    Inlined calls do not hide the connection between a product and its sum. The generated word operations
    differentiate the written sum or product, not its split, with no second cotangent through the residual.
    The transforms use the protected operations of `dew.nn.precision` and are admitted on the case's
    measured range by Check 1. Residuals are not alternate terms in the real-valued e-graph: there they
    are mathematically zero, so extraction would erase the rounding information.
  - **contracted** (compile time and dev time): a multiply its add or subtract reads first, as the fused
    multiply-add the compiler makes of the pair, a pricing aid that rounds as the form it replaces.
- **Rounding:** a rewrite that rounds identically (`exact`) always applies. (Today its set is always
  admitted, and it fires where a window opens at its head and its region saturates within its limits, §6.6,
  §6.7; a region whose admitted sets are all aids is not saturated at all.) One that reorders rounding (`reorders`:
  linearity, hoisting, distributivity) applies at compile time under default numerics and never under
  the accurate numerics (`precision="accurate"`). The compile-time pass estimates no error per program: a `reorders` rule is admitted
  under default numerics on the strength of its own gate, the default form's contract for its rounding class
  (§3), and a program's error is otherwise unknown, so nothing at compile time compares it to a parity. At dev
  time a reordering form is admitted under accurate numerics only where its sampled error meets the declared
  accuracy (§1.5), and it lands as reviewed code.

### 1.5 Error-aware extraction

The generator takes the first candidate that meets the precision policy's declared accuracy, in the order below,
as Herbie weighs error against cost for floating-point expressions:

- **Error is a property of a candidate, not of an e-class.** The forms an e-class holds are equal in ℝ and differ
  in error, and a form's error depends on which form of each operand it reads, so the estimate belongs to a
  concrete candidate: an extracted DAG, every child chosen. Extraction proposes candidates in order of price,
  every uncompensated candidate before every compensated one, and each is measured before it is admitted
  (§6.5), the form as written the reference each is measured against, admitted as it
  stands. Each program is proposed once: an extraction that prints as
  an earlier candidate does (a variant that is the form as written) is the same measurement. Error is never an
  e-class fact.
- **Dev time measures each candidate** by sampling: the candidate evaluated in its dtype against the declaration
  at float64 on its declaration's draws and the adversarial families it states as its domain holds them
  (`generate.Cases.families`: cancellation, wide ranges, near-equal operands, one-key rows), each judged
  apart, as check 1 measures error; the generated form is held on each again (tests/test_algebra_generate.py).
- **The declared accuracy** is the precision policy's (`dew.nn.precision`), read once:
  - default numerics: check 1 at the gate's parity (§3) against the form as written;
  - the accurate numerics (`precision="accurate"`): check 1 at the gate's parity against the form as written
    and every other candidate as exact as it (§6.5; the gate is pairwise, so no single most accurate candidate
    is ranked, and none may be admitted; a proposal not as exact as the form as written, one past the
    float's range where it is finite, raises no bar).
- **Among the candidates that meet it,** the generator takes the first in that order (§6.5): the cheapest by
  time (§1.6) of the uncompensated ones, else a compensated one, tried in the price order of the uncompensated
  forms they compensate (`Candidate.seconds` is the uncompensated form's price). A candidate that misses it is
  never chosen, however cheap.
- **At compile time no candidate is measured;** admission is by rounding class alone (§1.4).
- **Stable rewrites** come mostly from dev time: `log(1 + x)` to `log1p(x)`, a KL in log space, a compensated or
  widened sum, `a − b` rearranged where `a` and `b` are near-equal sums. Two equal forms whose choice is decided by
  error alone, from the derived attention backward (feat/attention-derived 12f9398ba, check 1 against float64):
  - a scale moved through a contraction: normalizing before the contraction put causal queries-first dV at 1.64
    times the oracle's error, past 1.5, and the other side passes;
  - log-sum-exp folding: `exp(s − lse)` rounds `log(total)` into a value as large as the logits (1.6–1.7 times on
    mapped dK and dQ), while `exp(s − m) / total` is on par. The quotient is the bounded form where the total
    is at least one, as a softmax's is (it holds its maximum's unit weight); under a smaller total
    `exp(s − m)` falls below float32's normal range where the folded exponent does not.

  They are the generator's first acceptance cases, declared in `dew.algebra.acceptance` and generated beside it
  (`acceptance_derived.py`): the fold under the accurate policy holds no logarithm, and dV's normalization is
  proposed on either side of its contraction (the stable set's moved scale), its side chosen by the measured
  error (tests/test_algebra_generate.py).
- **Each candidate's sums compensated** (the error-free derivation, §1.4) are proposed after every
  uncompensated candidate, each at its form's price: a form the e-graph cannot hold, chosen where every
  uncompensated form rounds a sum's terms away (`(a + b) + c` of `c = -a` large).

### 1.6 Cost

Each form is priced in time from the device facts Dew already owns, never from facts of its own:

- the program model reads `dew.nn.kernels.generation.gpu_target()` (memory bandwidth, dense peaks by precision,
  the part's measured latencies: a kernel's fixed seconds, a loop's and an in-kernel step's), so every process of a pool prices with the same numbers (each given the
  same target: one the pass is told, one a process assumes, or the interpreted templates' on a host of no
  accelerator, `setting.target`). No price reads
  links: every registered rule either keeps a reduction's axes and count or joins two reductions into one
  (`joined`; `linear`'s shared operand out of two products), which the device price already prefers, so a
  collective's bytes over `dew.training.distributed.link_figure` would only agree with it. A rule that moves a
  reduction onto or off a sharded axis brings that price with it;
- the kernel model is the templates' own (`dew.nn.kernels.templates.cost.walked`), a template kernel's work read
  from its body (docs/design/kernel-templates.md §6);
- a fact a price needs and no owner holds, such as a reduction's latency, is added to `GpuTarget` or its
  `Architecture`.

A region's seconds are computed once, from its composed terms over the chosen DAG (§6.5): bytes over bandwidth,
FLOPs over the dtype's rate, each kernel XLA's fusion makes of it (a reduction's
and a product's, each a fusion's root, as `cost.fused` restates XLA's fusion, which XLA states nothing of before a
compile: §6.5, whose table measures where the restatement over-counts) at the part's measured fixed latency (its launch and first byte; a part no measurement holds pays none, and
its kernels are counted as work no rate prices, §6.5), so a
chain of dependent reductions pays a kernel's latency a link, and the span of a loop XLA lowers at its
iteration's latency (§6.5), combined as `templates.cost` combines a launch's. On a TPU, what XLA's fusion keeps on
chip between its kernels moves through VMEM (`Work.kept_bytes`: a leaf read once into the vector registers, a
reduction's and a product's result written once and read once, elementwise work fused into a kernel none), priced at
the TPU's measured VMEM rate (`GpuTarget.vmem_rate`; a TPU no one measured leaves it work no rate prices); a GPU's
XLA keeps it on chip at no price (row 7283). Row
4072's validation priced 1,580 profiled kernels: without a kernel's fixed latency an H100's XLA fusions came
to 0.02 of their measured time, with it 0.51 (p10 0.40). Prices are checked against measured profiles, not
fitted to them, and a rule set ships only with measured receipts.

## 2. Where it applies

- **Programs (compile time):** the pass runs where a function is jitted, so lowering, tracing, compiling and
  relowering all read one program:
  - An `OuterProgram` (`dew.nn.kernels.options`) rewrites the trace its jit makes (`_traced`,
    `dew.algebra.rewritten_program`), and its eager call runs `dew.algebra.rewritten(fn)`. Every outer program Dew
    builds gets the pass: `options.program` for evaluation and loads, `Objective.program` for the
    host-master step's forward and the evaluation, rollout and sample programs, and the serving kernel's step and
    decode programs, whose tuner lowers and compiles the same function.
  - The resident training step, `step_program`'s `owned_program(step, …)` (`dew.training._candidates`), which every
    default `dew train` runs and the planner compiles through `compiled_if_it_fits`, is such an outer program, and so does every objective's step it builds, an RL update's included.
  - The host-master phases (`dew.training.transaction`) and the RL rollouts (`dew.objectives.rl.control`,
    `dreamer`, `dew.rl.simulator`, `dew.rl.flight`, `dew.rl.hyperlux`) jit theirs the same way: the rollout over
    an environment through `Objective.program`, the rest through `options.program` and `owned_program`, so none
    is built as an `OuterProgram` outside that one seam (SLOP025).
  - A training step's traced jaxpr already holds the backward, since autodiff runs at trace time.
  - Rewrites stay within checkpoint (remat) regions and never change what a step saves.
  - The planner judges each candidate by XLA's memory analysis of the program it compiles, which the pass has
    rewritten inside its lowering (docs/design/training.md §3), so the planner judges what it runs.
  - `dew.algebra.rewritten(fn)` is a public transform, and the seam's switch (`dew.algebra.passes`, §6.7) lets the
    accuracy gate run Dew's own programs with the pass on or off per arm (§3).
- **Template hooks (compile time):** a hook is user code Dew cannot know in advance, a jaxpr, so it and its
  derivative pass through the same pass before the Pallas fuser places them in a kernel: a stage that runs
  inside a launch is rewritten where the fuser takes it, and a derivative's XLA glue by the outer pass, as
  `KernelGlue` (§1.3): the GEMM's producer and consumer each traced once rewritten
  (`fused_gemm._split`, `_rewritten_consumer`), its prologue's JVP and epilogue's VJP the glue.
- **Template algebra (trace time):** a template's online, tiled and combine forms, forward and backward, are
  derived from a declaration as a program traces it (§6.9; a reduction's tile derivations stored and shipped,
  §6.8):
  - attention's score function, mask and reduction;
  - a recurrence's state update.

  The hand-written algebra modules are the reference a generated form is held to. It need not equal them. It
  replaces one when it meets both bars §4 states.
- **Stable numeric forms and surrogate bodies (dev time):** §1.3 and §1.5.
- **Fusion:** a search over algebraic forms, fusion boundaries and template compositions for a region of a step
  (a norm, a projection and an activation, for example), built from the toolkit's composed primitives and its work
  scheduler. Applied to a whole decoder layer, its output is a generated megakernel, checked in as a dev-time
  output. Built today (`dew.algebra.fusion`): each product the GEMM template takes (x @ W, dy @ Wᵀ, xᵀ @ dy, and
  `ragged_dot_general`'s grouped forms), alone or with its elementwise consumers, is substituted at the compile
  point where its selector gives the template the launch, its consumers into the epilogue where fused prices
  less; where a stage refuses or does not pay, the product is weighed with fewer (without its prologue,
  without its epilogue, alone), the stage left as the program wrote it, so a refused consumer leaves no
  product a plain dot (row 8996); so a plain JAX program compiled through Dew runs the templates its products
  match (row 3450). A search that weighs a region's variants itself (row 9038's whole-layer search) reads them,
  over one `fusion.Index` a body, through `fusion.regions` (each product region as the pass finds it, before `fused_program` sets aside those an
  attention or recurrence region holds; `fusion.eligible`, those it weighs beside the calls that excluded the
  others), `fusion.fewer` (every region of fewer of its stages, the region itself
  not among them, in the order the pass weighs them, one walk with it), `fusion.analyzed` (the analysis the pass
  weighs a region by) and `fusion.product_form` (a product's form), and reads the pass's own choice through
  `fusion.decided` (its decision of a region, the analysis it priced it by held with it,
  `RegionDecision.analysis`) and `fusion.taken` (the region of a product it selects, before its written call's
  type check) and the bodies it weighs regions in through
  `program.fused_bodies` (each body it rewrites as a region of its own, as it reads it, weighed in the
  context it weighs it in, a manual mesh's; for a platform, a platform choice's branch its lowering runs
  alone), never a copy of their rules.
  The [paired gated MLP](kernel-templates.md#appendix-c-coverage-gemm) places its activation pullback at the
  producer or at down according to the rung's retained operands. The wide form checks and runs its own
  Mosaic products unless the caller names a product backend. Standalone GEMM receipts do not choose
  an MLP formulation; its default needs a native whole-MLP receipt. Ampere's ordinary unclamped SwiGLU
  wide producer can save rounded gate/up as contiguous pairs of column runs. Its packed SwiGLU pullback
  reads those runs in place; the kernel and input gradients and the plain down projection use dense products.
  A shape-only region price can survive a process restart (row 5556). The sealed decision store keys the
  sized region, target capacities and rates, and its typed selection context; opaque values, unregistered
  contexts, and unstated fact readers stay in-process only. A hit re-asks the recorded facts before taking
  the price, so the current lowering records the same dependencies. The store checks the key against the
  whole decision and its facts; an incomplete or mismatched entry misses. A rewrite writes its new prices
  as one batch per target store and does not require write access to use its computed decisions. Writing the
  selected region still traces and type-checks the executable separately.
  Within one fit, probes of an unchanged typed body share its graph, region discovery, structural keys,
  and range proofs with constants treated as binders. The table has weak trace owners and shares reboxed
  bodies only when their equation sequence and binders are the same. A changed graph gets its own analysis.
  Constant contents, selection, and the written program still use their existing live facts and context.
  Reboxed bodies also read the existing admitted digest from the live owner and a fit spells each plain
  abstract value key once. Opaque parameters keep their original admission and exact identity checks.
  A region's written program, Dew's call traced over its inputs' types, is traced once a process for the region's
  identity in the context a kernel is chosen in (`fusion.choice_context`: the state a trace reads,
  `dew.nn.kernels.options.trace_context`, XLA's deterministic-ops flag among it, complete by default: a value it leaves
  out costs a trace, never a stale program; per-launch compile refusals are recorded and re-validated per cached
  entry through `_cache.holding` and `report.refusals_of`, so a refusal on one launch invalidates only entries
  that read it), and written into each later lowering holding the region, reporting the
  kernels' routes and launches its trace reported: a step's relowerings and its planner's candidates traced
  every region again, 1,724 traces and 144 seconds of a Qwen3.5-4B decision step's start on a GH200.
  The dense gated MLP also offers a named wide form: the gate and up weights are interleaved, the product's
  epilogue splits the accumulator and applies the gate, then one down product consumes the narrowed result.
  The paired form and the products apart are its comparisons. At model width, check the output and the
  input and three weight cotangents against float64 truth; a target uses a fused form by default only on
  native parity or better and with timing separated from the session's A/A noise where a gain is claimed.
- **Recognition (compile time, rows 3450, 4783):** a region of a program is written as one of Dew's calls (its
  attention, chunked linear recurrence, RMSNorm, stream and gated norms, SwiGLU) only where the region is
  proven to compute that call, by its normal form's identity or in the e-graph (`dew.algebra.recognize`). Each
  call's math is declared once, as the call itself on its portable path (`implementation='xla'`, attention's
  `'reference'`, a recurrence's `step_reference`), the arithmetic its kernels are held to; no account of a
  spelling is written anywhere. Around an equation of the primitive every declaration of a family holds
  (`exp`, `scan`, `rsqrt`, `logistic`), the family names its candidates: the values the call would read and
  make, its static arguments read from the region's own constants (an epsilon, a softcap, a mask's fill,
  which the kernels take as the program holds it), each choice the call takes tried, within the search's bounds
  (`REACH` equations from an anchor, `SPAN` a region, no barrier crossed, the first region one of whose
  candidates is proven equal taken). A body without a local unclaimed anchor does not search for candidates.
  Control-flow bodies are searched separately. Recognition reuses a body digest already proven safe for
  whole-body reuse, without adopting that cache's output or source locations (rows 5556, 13020). Otherwise
  it reads the candidate regions directly: their decisions do not need a key for unrelated work. The region's
  equations and each candidate's declaration are traced over the same operands as one program and brought to
  a normal form
  (`normal_form.canonical`: nested programs inlined, constants of masks and divisors folded, a square a
  product, a narrow float's correctly rounded arithmetic its float32 arithmetic rounded once, axes of one
  element erased, equal equations once). An explicit reduce-precision keeps its own operation; narrowing
  and widening can change observable NaN payload bits. Identical canonical results match without an
  e-graph. Otherwise the program enters one term
  region and saturates under exactly the rule sets the call's numerics admit (`rules.admitted`: the exact
  sets alone under the accurate forms), and the region is the call's where each of its results shares its
  declaration's e-class. Either way the call's selector must give it a kernel of Dew's, and for attention
  one that reads each row as the declaration does (`attention_kernels.keeps_reference_rows`: a row of no
  mass, its every logit -inf as written by a mask, a fill or a bias, NaN where the reference's softmax
  reads it NaN, and an excluded row as the reference excludes it; a product of finite operands that
  overflows is each kernel's own range, which this does not certify; a kernel this host cannot lower for
  the target is weighed as the target takes it, and its call, written, refuses a compile ahead). A
  different constant, cast, axis, statistic or rounding point is another program and stays as traced: a
  reordering matches only where the fast forms admit it and the engine can bound what it makes (§6.3).

## 3. Verification

All accuracy checks are the [accuracy gate](testing.md)'s, with no tolerance of their own:
- check 1 is `assert_as_exact` as it applies `src/dew/parity.py` today: each tensor's pooled RMS distance
  to the float64 truth against the reference's at `PARITY`, its worst row at `ROW_FACTOR`, and narrow rows at
  `NARROW_FACTORS`. This doc names those constants and never restates them, so it cannot drift from the gate.
- check 2 (testing.md's, "never wrong"): where a rewritten operation has a certified bound (`tests/certified.py`),
  every element holds within it, at each rule's site and wherever the gate already runs check 2 for a program
  site.

- **Each rule,** by its rounding class, on the gate's terms for that class (testing.md's fast and accurate forms):
  - `exact` and `bounded` sets: the accurate form's contract, check 1 on every drawn and adversarial family;
  - `reorders` sets: the default form's contract, check 1 on drawn inputs, and on the adversarial families finite
    and keeping exact zeros.

  The rule's left side is the reference arm, the left side at float64 the truth, and the right side the
  candidate; `assert_certified` is added where a bound applies. Each rule's check 1 site names the rule.
  Each rule of the registered sets and of the carried set, every layout and direction a rule of its own, is
  held to check 1 at the first instantiation its conditions admit over shapes taken largest first, its two
  sides computed from the rule as egglog holds it, and is proven an identity over the reals at every
  instantiation its conditions admit over a universe of shapes, its stated magnitudes at least the bound the
  magnitude table proves (itself proven, tests/test_algebra_bounds.py) at its first 64 instantiations and
  each assignment of its operands' stated powers 2^3, 2^5 and 2^0
  (tests/test_algebra_rules_sound.py). A registered rewrite's adversarial families and its check 2 are its
  family's instance's (`rules.instances`), one a family. (Today the decoupled set's rules, a derivation's
  own, are held through the forms they derive (tests/algebra_laws.py), not rule by rule.)
- **Each program site the pass changes,** in one of two ways:
  - at a site the gate compiles itself: `assert_as_exact(rewritten(fn), fn, draw, label, seeds=...)`, its truth
    `fn` on the inputs widened to float64;
  - at a site running Dew's own programs (`dew_programs`, `as_given` trainer steps): the same arm under
    `dew.algebra.passes(on=True, target=…)` against `passes(on=False)`.

  The truth is the unrewritten program at float64 in both. The gate holds `passes(on=False)` by default for the
  reference arm and the float64 truth alone; the candidate runs as users run it, the pass on, priced at the gate's
  lowering target, as an arm is measured as its users run it (testing.md). A site that compares a program with its
  unrewritten self passes one function as both arms. A reference that is one of Dew's own paths
  (`reference_error.dew_path`: the same model packed against alone, under a remat policy against none) claims
  invariance under what differs, not the rewrite, and runs under the rewrite as the candidate does, so one
  function at one shape is one program; the rewrite is held by the sites whose references are written apart.
  Only a site whose claim is invariance (Dew's model run two ways) may declare its reference so: a declaration
  anywhere else drops the reference's independence, and the head review checks each declaring site against
  that. The gate cannot derive it: the same function passed as both arms is the rewrite's own check, its
  reference unrewritten, and an invariance site's arms are different programs (a packed run and a host loop
  over rows) that call one function inside. The pass prices for the named target's facts (the generation
  the gate's lowering traces for), so a CPU lane checks the form a GPU of that target extracts.
- **Rewritten backwards:** `rewritten(jax.grad(fn))` under check 1 against `jax.grad(fn)`: a rule that only
  fires on a backward's patterns is caught there, as JAX's derivative of a rewritten forward never exercises
  it. A backward is a program like any other to the pass. It sees equal-shape ordinary floating cotangent
  sums without explicit or manual placement and replays their original `add_any` primitive; other
  cotangent sums stay opaque (§6.2, row 13132). `tests/test_algebra.py`'s `NEAR_LARGEST` holds the
  dominance rule against rewrites that would overflow a finite value (§6.3).
- **Marked regions:** protection is the marker's, whatever its body, so one test holds it: a `Protected` span
  of a program the pass rewrites unmarked stays as traced however often the pass runs, and an error-free
  transform's residual (`compensated_add`'s low word) is what a rewritten program computes. A test a
  transform would repeat the marker's with another body. A `Surrogate` test requires its backward to stay
  the declared rule, not autodiff's.
- **Generated modules:** each ships its gate sites and its stability suite (testing.md's fast and accurate
  forms); `generate --check` holds the checked-in output to the generator's.
- **Determinism:** one jaxpr in gives a bytewise-identical rewritten program out, compared as its lowered
  StableHLO, across fresh processes with different `PYTHONHASHSEED`s, checked on the multi-process CPU lane. Multi-controller JAX needs every
  process to compile the same program, and one process repeating itself cannot catch an ordering that follows
  object identity or string hashing. The e-graph is built in equation order and runs with one thread, and the
  prices read only pool-agreed facts (§1.6).
- **Compile time:** the pass's seconds per program are recorded (`report.passes`, §6.8) and measured on the 4B
  and 9B steps' compiles. A step compiled ahead records its planning's seconds by part
  (`AheadOfTime.planned_parts`: JAX's traces, the algebra's passes, JAX's lowerings and XLA's compiles, each
  summed over the planning's threads) beside their whole (`planned_seconds`), for the perf gate's compile
  rows to report (row 5339; their columns are Platform's, row 6108). It is a reported measurement, not a
  gate.
- **Report:** each region's rule sets that fired and each program's whole pass's seconds go in the one kernel
  report (`dew.nn.kernels.templates.report`: `report.rewrites`, `report.passes`; §6.8).

## 4. What it replaces, and what it leaves

- **It replaces** custom derivatives that exist only to restructure algebra where its rules reach their form
  under the dominance rule (nGPT's join and normed hidden do not, §1.3), and hand-derived template algebra and numeric forms wherever a generated form meets both bars:
  - efficiency (CONTRIBUTING.md's two measures, compared as kernel-templates.md §1 defines): at least as efficient
    on every scoreboard row and GPU type the route serves, at the derived default, in operator rows and the
    `benchmark_step` step;
  - accuracy (testing.md's numerical accuracy): the template's stability suite on both forms, and check 1 and
    check 2 against the float64 truth.
- **It leaves:**
  - the templates' schedules, the toolkit and the families;
  - custom derivatives that implement kernels, and numerics and surrogate bodies except as §1.3 allows;
  - the planner's contract and the precision policy's meaning;
  - JAX, jaxlib and XLA, unchanged: the pass reads a fact a library states from the library (CONTRIBUTING.md's
    Code: a fact from its one source):
    `program`'s static arguments by JAX's own inference, `nn.programs`' precision presets by JAX's own
    conversion.
- **XLA keeps** fusion and code generation, and its algebraic simplifier and constant folding still rewrite some
  floating-point forms the pass hands it (tests/arm_arithmetic.py's `AS_WRITTEN`: `(A/B)/C` as `A/(B*C)`, a
  division by a broadcast through its reciprocal, a constant folded into a scale), so a chosen form is not
  guaranteed to reach code generation as chosen. Two things hold that: a candidate is admitted by its error as
  XLA compiles it (`generate.admits`, the gate running each form through the compile point), and a form whose
  roundings must stand as written holds them itself, a `Protected` span's error-free transforms and an
  `optimization_barrier` where no marking stands in for one (`dew.nn.blocks`' Fourier table).

## 5. Prior art

- egg and egglog (equality saturation);
- SPORES (sum-product rewriting for linear algebra);
- Tensat and TASO (verified tensor-graph rewrites);
- Herbie (rewriting for floating-point accuracy, error estimated by sampling);
- Neptune (fusing dependent reductions with correction terms, deriving FlashAttention-style forms);
- Mirage (joint search over algebra, schedules and kernels, with randomized equivalence checks);
- Constable (equality saturation inside XLA, costed against the real compiler's fusion);
- FlexAttention (variants as declared functions).

## 6. Interface

Draft, 2026-11-01. Every part of the work builds against this section, so a change to it is a change to the design.
The engine runs egglog 14.0.0 (MIT; wheels for CPython 3.12–3.14 on Linux, macOS and Windows; on Linux Dew's
own build of that release from its package index, the post release pyproject.toml pins), pinned exactly,
because its Python API is still marked as subject to change.

### 6.1 Modules

| Module | Holds |
|---|---|
| `dew.algebra.terms` | The term language and its conversion to and from jaxprs |
| `dew.algebra.rules` | The shape of each value a rule makes (`FACTS`, an e-class analysis; the magnitude bound is the region's, `terms.Region.magnitudes`, §6.3), `Rules` and `RuleFamily`, the registry and the sets registered: `identities`, `contracted`, `stable`, `reuse`, `linear`, `joined`, each declared as its rewrites with their instances (the error-free transforms are `error`'s derivation, no set, §1.4; `decoupled` and `carried` are the derivations' own sets, never registered) |
| `dew.algebra.linear_scan` | A recurrence's token update read as an affine map by rules, and its chunk form derived by identities and extracted under the work-span model (§6.9) |
| `dew.algebra.coupled_scan` | A coupled pair's chunk forms (`Scan.state` a pair: Momentum DeltaNet's memory and momentum), its 2x2 triangular transition read from the update by `linear_scan.coupled_parts`, its decayed sums and the terms they weigh in scaled arithmetic past float32's range (§6.9) |
| `dew.algebra.cost` | A node's work in the cost vocabulary (`work`, `templates.cost.Work`), the two schedules (`fused`, `walk`) that turn it into seconds, and the DAG cost models extraction reads (`model`, `stable`) |
| `dew.algebra.extract` | Extraction: egglog's greedy DAG (`cheapest`) and the exact one, its oracle (§6.5) |
| `dew.algebra.error` | Dev time: a function's candidate forms in order of price, each one's sums compensated after them (`compensated`, the error-free derivation), and the first its caller's admission takes (`choose`, §6.5) |
| `dew.algebra.printed` | A jaxpr written back as a plain JAX function (`source`, `loaded`), its sums compensated where asked: what the generator writes and what dev time measures, one text |
| `dew.nn.derivatives` | Below the engine, so every model module can import it: the marker primitive, its kinds, and the custom-derivative declarations (`declared_derivative`, `declared_tangent`, each of a kind, and `surrogate`, row 3271) |
| `dew.algebra.program` | The compile-time pass (`rewritten`, `rewritten_program`), its switch (`passes`) and its report |
| `dew.algebra.fusion` | The compile point's kernels (§2): `fused_program(jaxpr)`, a program with each region a kernel of Dew's takes written as that kernel (an attention, a product the GEMM template takes with its consumers, a norm or SwiGLU), the program itself where none is |
| `dew.algebra.recognize` | Recognition (§2): a `Family` of calls names its `Candidate`s around an anchor equation, and `recognized(jaxpr, index, families)` returns the regions proven to compute a family's call whose selector gives it a kernel of Dew's |
| `dew.algebra.normal_form` | `canonical(closed)`, the normal form recognition compares programs in (§2): nested programs inlined, constants of masks and divisors folded, each equation in the one form every spelling of its arithmetic takes |
| `dew.algebra.derive` | A monoid walk's declaration (`Reduction`) and its derived forms as terms, stored and keyed by this module's code (`stored.key`); the derivation context every derivation keys on (`context`) |
| `dew.algebra.walks` | A walk's derived forms as the functions a template calls (`derive`), each form's terms evaluated over a tile as Dew computes them (`evaluator`, `value_of`); read where a form runs, never by the derivation, so no change to it keys a stored entry |
| `dew.algebra.scan`, `dew.algebra.carry` | A recurrence's declaration (`Scan`) and its chunk forms, split into what every chunk computes at once and what its carry runs in sequence |
| `dew.algebra.forms` | What every derivation shares: the derived forms (`Derived`), their refusal and a declaration traced with Dew's products as one each (`inlined`) |
| `dew.algebra.generate` | The dev-time generator (§6.11): `Cases`, `StableForm`, `DECLARATIONS`, `generate` and its `--check` |
| `dew.algebra.acceptance` | §1.5's acceptance cases, declared stable forms, generated beside it (`acceptance_derived.py`) |
| `dew.algebra.bits` | Bit-level forms (§7): a declared GF(2)-linear transform of a stored word, its cheapest instruction form over the integer pipes and its proof |
| `dew.algebra.scaled` | The scaled value (§6.12): a float32 as its significand in [1, 2) and its int32 exponent, its products, quotients, sums, landing and compensated sum, each bound proven as it is formed |
| `dew.algebra.means` | The convex mean (§6.12): finished states' merge, finish and resumption over scaled values, and its derivative |
| `dew.algebra.moments` | Declared walks and merges for variance and covariance, with range-safe directional derivatives (§6.12) |
| `dew.algebra.ratios`, `dew.algebra.windows`, `dew.algebra.bands` | Scaled products of sums: closed JVP and transpose rules, windowed reduction, and the occupied dyadic bins of independent directions (§6.12) |

### 6.2 Terms

`Term` is one egglog sort, `class Term(Expr)`. Each kind of operation of the language in §1.2 is one
constructor (`terms.WRITTEN`: a binary, a comparison, a unary and a layout operation each hold their
primitive's symbol; a reduction its monoid; a cast, a selection, a clamp and a product have one operation
each), beside
the constructors that write no operation (a leaf, a literal, a bundle of roots, a derivation's state):

- a reduction's axes as `Vec[i64]`;
- every other parameter of an equation (its dtype, shape, permutation, a product's dimension numbers and
  precision) by its index in the region's table of them (`Region.params`, interned by a structural key);
- literals by their index in the region's table of them (`Term.literal`), each held as the program holds
  it and keyed by its dtype, shape and bits (`terms.literal_key`).

```python
class Term(Expr):
    @classmethod
    def leaf(cls, index: i64Like) -> Term: ...                 # an input, or an equation outside the language
    @classmethod
    def literal(cls, index: i64Like) -> Term: ...              # by its index in the region's literals
    @classmethod
    def bundle(cls, roots: Vec[Term]) -> Term: ...             # a region's roots, extracted together
    def binary(self, name: StringLike, other: Term, params: i64Like) -> Term: ...  # add, sub, mul, div, max, ...
    def compare(self, name: StringLike, other: Term, params: i64Like) -> Term: ...  # lt, le, eq, ne, ge, gt
    def unary(self, name: StringLike, params: i64Like) -> Term: ...  # neg, exp, exp2, log, log1p, sqrt, ...
    def select(self, false: Term, true: Term) -> Term: ...
    def convert(self, params: i64Like) -> Term: ...
    def shaped(self, name: StringLike, params: i64Like) -> Term: ...  # broadcast_in_dim, reshape, transpose, ...
    def reduce(self, monoid: StringLike, axes: Vec[i64], params: i64Like) -> Term: ...  # sum, max or min (§6.3)
    def dot(self, other: Term, params: i64Like) -> Term: ...   # dot_general
    # the derivation's readings (§6.9), rewritten into the language and never extracted themselves
    @classmethod
    def state(cls, index: i64Like, side: i64Like) -> Term: ...
    def held(self, side: i64Like) -> Term: ...
    def stepped(self) -> Term: ...
    def merged(self) -> Term: ...
    def finished(self) -> Term: ...
```

- A term's `params` index the region's table of its equation's parameters (`terms.parameter_key`'s structural
  key, `Region.params`), so a rule reads a parameter as a fact of its own (a product's dimension numbers; a
  literal's value by its own table, `Region.literals`) and an equation's every parameter rebuilds it as interned: as traced, but a product whose
  preferred type is its operands' own held as one of none, and consecutive broadcasts composed.
- The error-free transformations (`two_sum`, `two_product`, the correctly rounded divide's significand) are
  `Protected` spans (§6.10): one leaf of the region each, no rule touching them, rather than a `semantic`
  constructor. An `iota`, a prefix sum (`cumsum`, `cummax`) and every other primitive outside the language are
  leaves; a recurrence's prefix is the scan derivation's (`linear_scan`, §6.9), which reads the token update,
  not a prefix term.
- The language's operations are declared, one declaration an operation, on JAX's primitive objects
  (`terms.OPERATIONS`, an `Operation` each): its symbol in the language, the term it is written as,
  and what its value proves of its operand's magnitude and sign (§6.3); its cost is the kernels' counter's
  (`emission`, `cost.work`, §6.5). An equation is
  of the language by its primitive object, never its name. A foreign primitive is opaque. A JAX tangent
  sum (`add_any`) is written as `add` for equal-shape float16, bfloat16, float32 and float64 arrays
  without explicit placement or manual mesh variation. Replay keeps JAX's original primitive. On
  those meshes, changes in the operands' placement as a rule moves the add are not proven, so the
  sum stays opaque. This exposes a shared reduction in a norm-of-norms backward (row 13132), not a
  single pass for every normalization backward. What JAX itself states of a
  primitive (a call's program, an entrywise operation, a reduction) every reader takes from `dew.nn.programs`.
- `terms.region(closed) -> Region` converts a window's equations (`program._windows`):
  - every equation outside the language becomes a `leaf` for each of its outputs;
  - a `Protected` span (§6.10) is one marked call, a `leaf` for each of its outputs, its equations kept as
    they are;
  - every value the window reads but does not compute becomes a `leaf`.
- `walks.forms_value(region, forms, values)` evaluates the extracted roots together. A splice rebuilds
  each shared equation once from its interned parameters (`program._splices`).
- A surviving custom-derivative call (`custom_jvp_call`, `custom_vjp_call`, in a program no transform has traced
  through) is a region of its own: its `call_jaxpr` is rewritten in place (a declared site's body is a marked
  call of its kind within it, read as §6.10 reads one), and the call, its rules and their derivative programs
  are rebuilt as they were, so the custom derivative stays the site's. Its
  rules are rewritten where autodiff materializes them, as marked bodies (§6.10).
- A region holds equations of the language alone; the pass's regions are its window clusters (§6.7), not
  every maximal set. It never crosses:
  - a checkpoint (remat) boundary;
  - an opaque equation;
  - a marker (§6.10): a `Protected` span is a leaf, and a `Surrogate`, `KernelGlue` or `Activation` span a region of its own
    (an `Algebra` span with no effects over arrays is no boundary: it opens into the region around it, §6.10);
  - a `scan`, `while`, `cond` or `pjit` body (those are regions of their own).

### 6.3 Facts

Each fact of a value is an egglog `@function` from `Term` to a primitive sort, and its rules derive it from
its arguments' facts (`rules.FACTS`, the magnitudes' rules beside the reorderings they hold). Beside them the
rules read facts of an equation's parameters and layout, functions of a parameter index or an extent
(`along`, `plain`, `lifted`), and each new reduction's length (`contracted_length`, `sum_length`, below).

| Fact | Sort | Join | Read by |
|---|---|---|---|
| `shape(t)` | `Vec[i64]` | the first stated (every member's is one shape) | every rule that names an axis |
| `dtype(t)` | `String`, the scalar dtype | the first stated (equivalent terms keep their dtype) | elementwise and conversion prices |
| `log2_bound(t)` | `i64`, a power of two over the value's magnitude | the first stated (each a true bound of every member) | the dominance rule: a reordering's new intermediates |
| `reach()` | `i64`, the narrowest float's largest power of two | — | the dominance rule |
| `log2_floor(t)` | `i64`, a power of two under a number's magnitude, `2**floor <= |x|` (`terms.Apart.floor`, the region's `floors`) | the first stated | a guarded reuse's divisor (§1.4) |
| `positive(t)` | `Unit`, a value above zero (`terms.Apart.positive`) | — | a root's operand in its domain |
| `least()` | `i64`, the narrowest float's least normal power | — | a guarded reuse: no reciprocal a flushing lane reads as zero |
| `narrowed(t)` | `i64`, the conversion back to a value's own narrow float (`stock`'s `convert_<dtype>`) | the first stated | a widened sum's result |

The region states the traced dtypes and the parameters that fix a result's dtype (a cast or a product).
The fact rules propagate them through equivalent forms, including new elementwise terms. Pricing uses
the operands and parameter type facts; missing evidence does not select a measured fp32 form.
Not built, and read by nothing: constant axes (a hoisting rule reads a broadcast's laid axes),
sharded axes (no price reads a link, §1.6), a walked axis (the derivation's own `walked` fact, `derive.py`),
per-token, decay and structure facts (`linear_scan`'s affine forms hold them), and a rounding class per value
(each rule set states its own, §6.4).

The magnitude bound (`log2_bound`, `terms.Magnitude`): a number, `|x| <= 2**log2`, proved from the program's
constants, its declared ranges and its equations, or none. The region states it as it traces a program (`terms.Region.magnitudes`). A
constant's bound is its largest element's magnitude (a complex one's modulus), and a declared operand's is its
range (`scan.Scan.ranges`, `derive.Reduction.ranges`, by input, the program's constants apart: l2-normalised
keys 1, a sigmoid's gate 1, a recurrence's decays 1). An operand with no declared range, and an equation
outside the language, has none. Each equation in the language composes its operands' bounds (today those whose
transfer is stated here do, `terms._real_bound`; the others prove none, and a comparison or a bounded function
proves its own): sums take twice
the larger, products add their powers, contractions and sums along an axis add their length's, and a bounded
function (`tanh`, `sin`, `logistic` of a real operand) is 2, one power past the reals' 1 because no native
implementation is certified within its range, a comparison or `sign` 1, a complex operand's sine
or tangent none (`sin(pi/2 + 89j)` is 2.2e38), and a rounding to an integer (`floor`, `ceil`, `round`) its
operand's or 1 (`ceil(2**-126)` is 1). Each bound is its output dtype's too: a boolean is at most 1 whatever
made it (a tiny float converted is 1); an integer at most its dtype's range, within which a sum or a product
wraps, and at that range for a bitwise operation and where an unsigned result may wrap from below zero
(`uint32(0) - 1`, a negation, int32's -1 converted: `2**32 - 1`). A conversion keeps a value at most 0 only
into a floating dtype from a floating or signed one, or between signed integers no narrower.

A quotient, a root, a logarithm and a power are bounded where the operand they need away from zero is held
there (`terms.Apart`). Beside each value's bound the region's trace carries four facts (read as it is built,
`terms._region`; the region keeps the bounds), each proven from the program's
inputs taken as finite reals within their declared ranges: a floor `2**l <= |x|`, the side of zero `x` lies
on, that `x` is no NaN, and that it is finite. They come from a constant's elements, a declared interval that
holds no zero, and each equation's own (`terms._apart`): a sum of values on one side of zero keeps the largest
floor, a product adds them, a quotient's is its dividend's less its finite divisor's bound, a square and an
absolute value are at least 0, an exponential of a bounded value is at least its reciprocal bound, a layout, a
conversion between floats and a maximum or minimum along an axis of at least one element keep theirs. Each
floor is a normal power of its dtype, which rounding to nearest keeps, and the powers are exact: a constant's
and a declared interval's are read from the float's exponent, not a rounded logarithm. A zero of either sign
is at least 0 and at most 0, so a reciprocal's sign is read only of an operand with a floor. A side and a floor
are stated of a number alone (a maximum with a positive constant is not at least 0 where its other operand may
be a NaN), and a value is a number where its operands are and its operation makes no NaN of them (an infinity
less an infinity, a zero times one, a root of a value that may be negative). A value is finite where its
operands are and its own bound is under its dtype's largest power; one that may have overflowed is not, nor
is a value an equation makes by keeping or scaling it, a conversion to a wider float or to an integer among
them (XLA saturates an infinity to an integer its bound says nothing of), whatever its bound reads there; a
value is finite again where its operation bounds it whatever its operand is (a comparison, a zeroth power; a
logistic of any number) or makes a zero of an infinity.
The bounds these facts prove read an operand's magnitude of a finite one alone, and a divisor, a reciprocal
root's operand and a negative power's base by their floor, which an infinite one holds too, its result a zero
(`terms._apart_bound`): `x / y` is at most
`2**(a - l)`, `sqrt` at most `2**ceil(a / 2)`, `rsqrt` at most `2**(1 - l // 2)`, a logarithm of
`2**l <= x <= 2**a` at most `max(|l|, |a|)` and a power more, a power `x**y` at most
`2**(2**b max(|l|, |a|) + 1)`, and an integer power of a negative exponent `2**(y l)` where the positive power
is a float: a normalization's `x * rsqrt(mean(x**2) + eps)` is bounded by its `eps`. A bound is stated of a
value proven finite alone (`terms.Apart.finite`), whatever its rule composes over the reals: a rewrite's side
condition may not read a bound of a value that may be a NaN or an infinity (owner, 2026-11-14, of algebra
bounds against float finiteness, row 5780: "yes"). A quotient by a value nothing holds away from zero may be a
NaN, so its tanh states no bound, and a product of a value that overflowed its dtype states none, its real
factors' bound notwithstanding; a program that leans on such a bound states what makes the value finite (a
declared range away from zero). A window the pass cuts from a program (`program._windows`) takes each value
it reads from the program as the program proves it (`terms.Proven`: its bound and these facts,
`program._declared`), not as an input of the program is taken: a NaN's tanh made outside the window bounds
nothing within it. A tanh or an erf of a number is finite (an infinity's is its side's 1, XLA clamping
the operand before its polynomial), so a product that may overflow still bounds its tanh.

An exponential of an operand with neither a bound nor a sign, and a quotient by a value nothing holds apart
from zero, has no bound; an exponential of an operand at most 0 is at most 2, its native implementation's rounding given one
power past 1 (`ex2.approx`'s error is more than an ulp of 1). Every bound holds under its arithmetic's
contract: IEEE rounding to nearest, a contraction's mode one that rounds each operand once (its real bound)
or splits it into parts (bf16 x3 to x9, TF32 x3, `Precision.HIGH`: one more power), and none for a mode
whose rounding no source states (FP8 fast accumulation). The mode is read once (`terms.contraction_slack`, from
JAX's own lowering of a preset, `dew.nn.programs.dot_arithmetic`), for a traced product's bound and for every
product a rule makes: a product's parameters state their mode's power (`rules.mode_power`), which
`rules.contracted_length` holds beside a traced product's length's and which the rules that bound a new
product from its operand's shape add (a scale lifted out of a product, the carried set's associations,
distributions and factorings); a product of a mode with no stated rounding states neither, nor that it is
plain or a matrix product, so no rule factors it or makes another in its mode.

The dominance rule decides which reorderings fire. Its contract is the default form's (testing.md's fast and
accurate forms): no infinity where the reference is finite. A reordering is admitted only when every new intermediate it makes, and the value it gives in the written one's place, has a number
bound under the program's reach, the narrowest float's largest power of two, taken exactly (`math.frexp`: float64's `log2` of
its largest rounds to 1024) (`rules.reach`; `rules.dominated`): a number bound
under the float's largest is a finite value's wherever the program's values are. A value no number bounds
admits nothing: the reference's value may sit far below any bound over it while the new intermediate
overflows: `0.5 x + 0.5 y` at `x = y = 3e38` is finite, and `0.5 (x + y)` is not. The value a rule gives is
held too, as it rounds what it factors before the product: float32's `a x + a y` at `a = (2**24 - 4) 2**104`,
`x = 1`, `y = 3 2**-24` rounds to the largest, where `a (x + y)` rounds `x + y` to `1 + 2**-22` and overflows,
so distributivity is admitted only where `a`'s bound and the sum's, `max(x, y) + 1`, add to at most the reach
(a row scalar out of a sum, a scale lifted out of a product and the carried set's distributed sum alike). A
window reads the bounds the program proves of the values it takes from outside it (`program._held`, its
inputs' declared ranges): a rule's operand made more than `WINDOW` equations below its head is bounded as the
program bounds it. Each rule computes its new
intermediates' bounds from its operands' (`rules.log2_bound`) and states them for the rules after it
(`rules.made`); a new reduction bounds its new sum of terms and itself, its length's power above them
(`rules.sum_length`): `sum(x) + sum(y)` of `x = [2**126, 2**126]` and `y = [2**126 - 2**102, 2**126 - 2**103]`
is float32's largest, while `sum(x + y)` overflows. A scan's solve inverse, a prepared operand, is bounded by
`(1 + a)^(C - 1)` over a chunk of `C` tokens, `a` an overlap's bound: the corrections' elementwise bounds'
product times the keys' count it contracts (two tokens of 16 unit keys overlap by 16), or a declared overlap
(unit-norm keys under a write gate at most `b`: `b`); a bound past float64's range is none.

So `a*x + a*y -> a*(x + y)` fires only where `x` and `y` carry declared ranges that keep their sum under what
the program reaches. The delta rule's carry does not distribute its solve over `U - W h`, which is fla's WY
form (two state products a chunk where the derivation keeps three): the values have no declared range, so
`L U` is no number bound. A dequant scale folds out of a matrix product where its codes are declared (FP8's
448), and not over unbounded operands. Error-aware extraction then checks precision against float64 (§1.5).

Notes on the table:
- Every fact is invariant under equality, as congruence requires. Error is not: it is measured per candidate
  (§1.5, §6.5).
- The inputs' facts come from the traced avals and a declaration's roles (§6.9); a sharding is no fact of a
  value here (it keys the trace's context alone).

A reduction names its monoid in the language (`Term.reduce`'s name), from the closed set the language holds
(the reductions' declarations, `terms.OPERATIONS`: `sum`, `max`, `min`). There is no open registry: the derivation reads each monoid's
algebra in its own rules (`derive.py`'s `summed` and `peaked` facts, the walked merge's `max` and `add`, the
softmax's rescaling by `exp(k_carried - k_new)`) and its identity in `walks._identity` (a sum's zero, a
maximum's least value), so a new reduction is a new declaration with the rules and the identity that read
it, each held by the laws (`tests/test_algebra_laws.py`). An open `Monoid` registry, whose
combine and identity were jaxprs a rule could read, was the earlier draft: no reduction the templates take
needs one, and a monoid's rules cannot be written from its combine alone (the softmax's rescaling is a rule
about `exp`, not about the monoid).

### 6.4 Rules

```python
@dataclass(frozen=True)
class RuleFamily:
    name: str                                # one rewrite of a set
    rules: tuple                             # its egglog rules, each direction and layout of it
    instance: Instance                       # the rewrite written as JAX, its accuracy test's (§3)

@dataclass(frozen=True)
class Rules:
    name: str                                # "identities", "contracted", "stable", "reuse", "linear", "joined"
    rounding: Literal["exact", "reorders", "bounded"]   # the rounding class each of its rewrites gives
    ruleset: egglog.Ruleset                  # its families' rules (`Rules.declared`)
    receipt: str                             # the measurement it ships with: a ledger row and its receipts
    families: tuple[RuleFamily, ...] = ()
    dev: bool = False                        # dev time alone (stable: each candidate's error measured first;
                                             # reuse: buys no speed), unless a scope enables it
    aid: bool = False                        # only aids saturation (identities, contracted)

RULES: Mapping[str, Rules]                   # every registered set, by name
def register(rules: Rules) -> None: ...
def admitted(accurate: bool, *, dev: bool = False) -> tuple[Rules, ...]   # the sets numerics and a mode allow
def admits(sets: Rules) -> bool: ...         # whether the pass runs it: none an arm leaves out

ARMS: tuple[Rules, ...]                      # dew.algebra.program: a derivation's own sets an arm may leave out
def nameable() -> frozenset[str]: ...        # dew.algebra.program: every registered non-dev set and each of ARMS
```

- A set's rules are egglog `rewrite`/`birewrite`/`rule` objects in its `ruleset`.
- Each rule's check 1 site names the rule (§3).
- A rewrite's rounding class is its set's (`Rules.rounding`); no term or family carries one (§6.3).
- At compile time, under default numerics, the compile-time sets are admitted; under the accurate numerics
  (`precision="accurate"`), only the `exact` ones, since the pass estimates no error. The pass reads the run's
  numerics where it traces (`generation.numerics`, in JAX's trace context), so a program held across the two
  traces afresh.
- At dev time every set is admitted, and the declared accuracy (§1.5) decides which forms extraction may take.
- A set's measured receipt (§1.6) compares programs with the set and without it: a receipt's arm leaves sets
  out (`passes(without=...)`, §6.7), any of `nameable()`: a registered set but a dev-time one, which runs at
  dev time alone, and a derivation's own set where the derivation still makes a program without it
  (`ARMS`: the carry split's, which then extracts its traced forms). A derivation's defining set (the
  attention derivation's `decoupled`, a scan's own identities, `linear_scan`'s, which no `Rules` holds)
  makes its program, which no arm has without it, so no arm names it. Every nameable set's saturation reads
  `admits`, and every derivation keys on the sets left out (`setting.context`), so arms share no derivation.

### 6.5 Cost and extraction

```python
def work(graph: EGraph, node, region: Region, held: dict | None = None) -> templates.cost.Work: ...
    # a node's work alone: device and shared bytes at its dtypes' sizes, tensor-core and CUDA-core FLOPs by
    # mode, operations, exponentials, conversions, and the kernels XLA's fusion makes of it

class Schedule(Protocol):            # how a chosen DAG's composed work becomes seconds
    def pieces(self, done: Work) -> tuple[float, ...]: ...    # each linear in the work, summed node by node
    def spanned(self, done: Work) -> float: ...               # its span's seconds
    def __call__(self, done: Work) -> float: ...              # the larger of its pieces and its span
    def tiebreak(self, done: Work) -> float: ...              # what tells two works of one time apart
    def unpriced(self, done: Work) -> tuple[float, ...]: ...  # work at a rate its target states none of
def fused(facts: GpuTarget) -> Fused: ...  # the compile-time pass: XLA's fusion
def walk(facts: GpuTarget) -> Walk: ...    # a template's interface: the tile walk

def model(region: Region, schedule: Schedule) -> DagCostModel[Seconds]: ...  # egglog's DAG cost model
def cheapest(graph, root, model, *, exact=False, checked=False): ...  # extract.py: greedy-dag, each shared node once
def extracted(graph, root, model): ...          # the exact extractor (a MILP), the oracle under `checked`
```

Cached forms share a target's pricing facts (`cost.pricing_key`), excluding only the allocator's memory
capacity. Bandwidth, on-chip limits, and every other hardware fact remain part of the price key. The
actual capacity still governs which compiler and training plans fit; it is not changed while tracing.

- A cost model gives a node's work alone. Extraction composes it over the chosen DAG: bytes and FLOPs add up
  with each shared e-class counted once, and a span is the largest any chosen node states (`extract.Level`'s
  peak), extraction's composition being additive; a derivation that prices a path's length composes it itself
  (`linear_scan`'s candidates, their critical path). Seconds are computed once from the composed work, as
  `templates.cost` combines a launch's, so a span stays a latency and never becomes a count.
- A candidate is admitted at compile time where every rule set it drew on is (§6.4). At dev time
  `dew.algebra.error.choose` proposes candidates cheapest first (the form as written, the cheapest and the most
  stable extractions, and each root's variants) and takes the first its caller's `admits(candidate,
  reference)` passes, the gate's check of the two against the float64 truth (§1.5): under default numerics
  against the form as written, which is always a candidate. Under accurate numerics the same gate first
  admits candidates against the written form, then compares only those survivors with one another; if none
  meets every surviving reference, it refuses. Neither mode compares a program with itself: a proposal whose
  printed program, or compensated print, is an earlier candidate's is dropped before measurement. Each
  uncompensated candidate precedes every compensated candidate, with each group ordered by seconds where
  the GPU target states its rates. The stable-form generator calls `choose` for each registered
  case, precision policy and target (§6.11).
- A product's dot algorithm for the accuracy its site asks (`dew.algebra.error.product_precision`, row 5473)
  is chosen from JAX's presets for the operands as stored (`dew.nn.programs.dot_algorithms`). Filter for
  the site's lowering before pricing: `stated` is the admitted set, or a mapping to what that lowering
  runs; absent `stated`, use the XLA target's algorithms, including its TPU restrictions (row 11738).
  `cost.product_work` prices the actual lowering; legal unpriced work sorts after priced work. The
  chooser takes the cheapest algorithm the site's gate admits on its own family (a
  three-pass TF32 product where one pass misses the accuracy and IEEE fp32 costs more); none admitted is
  refused. A gate stated as an algorithm (`error.at_least`) admits one at least as exact: as many significand
  digits of each operand (`DotArithmetic.digits`, its parts times the narrower side's), as wide an
  accumulation, an imprecise accumulation only where the asked algorithm's is, and parts of as wide a range as
  the asked algorithm's hold of the operands (`DotArithmetic.largest`, each side's largest finite value, row
  11878): a split whose part's format tops out beneath the operand's rounds an operand near its largest to an
  infinity. So a gate at least IEEE fp32's refuses BF16x6 and x9, whose digits match, by their bfloat16
  parts' range, and TF32x3 on both counts: its digits (two parts of 11) and its range, TF32's largest
  `(2 - 2^-10) 2^127` beneath float32's `(2 - 2^-23) 2^127` for all their exponents' width. Consumers
  include Triton ports (`error.triton_dot_precision`), Mosaic TPU fp32 products
  (`error.mosaic_tpu_fp32_precision`), and the GEMM template's fp32 split count
  (`templates.product.bf16_part_count`). An XLA recurrence state dot still states `Precision.HIGHEST`:
  XLA routes by shape and its CPU elemental emitter took no named algorithm at a `[1, 1]` dot
  (F64 and BF16x6 alike, M-JS-159).
- Extraction is egglog's `greedy-dag` (`dew.algebra.extract.cheapest`), each shared node priced once; its
  exact counterpart (`extract.extracted`) is the oracle (exact as a mixed integer program is: solved to a
  relative gap of zero within the solver's feasibility tolerance, each price level held at its least within
  that tolerance before the next is read). The exact extraction finds the roots' forms whose nodes
  together cost least as a mixed integer program, solved by HiGHS through SciPy: one binary choice per node; a
  used class takes one node, a used node's child classes are used, and an order over each cyclic class keeps the
  choice a DAG. The nodes and their prices are the model's own, read through one `greedy-dag` pass that records
  every node it prices, and the chosen DAG is extracted by egglog with every chosen node free. Over the
  algebra's and the templates' test derivations it priced no template's form below greedy's and took twice its
  time, so greedy stays the default. The test suite holds each derivation's greedy choice to the exact optimum
  (`dew._cache.Passes.checked`); a declaration greedy prices dearer is refused there until it is extracted
  exactly (`derive.Reduction.exact`).
- A price states itself as levels compared in order (`extract.Linear`). Each level is the larger of its
  pieces, each a sum over the chosen nodes, and its nodes' largest peak (a span), plus what the nodes add
  beside it. A schedule's seconds are exactly such a level (`Schedule.pieces`, `spanned`), and its tiebreak
  the next. Each level is solved in turn with the ones before it held at their optimum; a level whose
  additions are infinite on every DAG (a reading the derivation left) ties, as its prices compare.
- `fired` counts each set's rule matches (egglog's `num_matches_per_rule`), summed over its runs.
- The facts are the owners' (§1.6): `gpu_target()` for bandwidth, peaks by precision and latencies, so every
  process prices with the same numbers. A fact no owner holds is
  added to `GpuTarget` or its `Architecture`, never to the engine. Prices are checked against measured profiles,
  never fitted to them; a form whose price and profile disagree is a finding against the cost model.
- One cost vocabulary, two schedules. Every price is told in one vocabulary, the toolkit's `templates.cost.Work`,
  whose units kernel-templates.md §6 states. A term's arithmetic is priced by the rule the kernels' counter
  prices a kernel body's equation by (`emission.operation_work`, row 5901), its primitive's over its operands'
  shapes: a product's FLOPs in the mode and passes it multiplies in on the price's target
  (`product.product_mode`, from its operands' dtypes and its precision as the product declaration reads them, a
  dot algorithm's passes counted, a TPU's fp32 product its bfloat16 passes); a reduction's operations; a special
  function's exponentials, a conversion's conversions, any other elementwise operation's operations (a clamp's
  two), a layout change nothing; and a primitive no rule prices (an atan2, an erf_inv) its elements as work no
  rate prices (`Work.unpriced_operations`), so no form is cheaper for taking more of it. `cost.work` adds XLA's
  fusion's own accounting beside it: a leaf's bytes, read once, a product's staged operand bytes, each
  reduction's and product's kernel and what its result keeps on chip, a contracted multiply nothing. A template
  kernel's issued work is read from its body into the same record (docs/design/kernel-templates.md §6; today
  stated by hand, row 5895). The one other per-operation price, a bit form's own, is kernel-templates.md §6's gap (row 5386).
- A schedule turns summed work into seconds over `GpuTarget`'s facts, the one source of device facts, each
  unit's rate from them (`templates.cost.rates`); a unit a target states no rate of (a TPU's vector and
  transcendental units, which no primary source states) is priced by none, and a form is cheaper only where it
  takes fewer seconds and no more of that work (`cost.cheaper`), so it is cheaper whatever the rate. A process
  of no accelerator prices as the interpreted templates' H100 (or the device an interpreted check assumes), a GPU no row names by its family's and its
  runtime's facts (`setting.target`):
  - XLA's fusion (`cost.fused`), for the compile-time pass over a program, error-aware extraction and the
    derived scan's carry split (`carry.split`, whose carry runs as a loop XLA lowers, a chunk an iteration, its
    work that reads the state spanning that loop's one iteration, priced at the loop's step,
    `GpuTarget.step_seconds`). A program's operands are read from device memory once, however many
    reductions read them (XLA's fusion reads a sibling reduction's inputs once), and elementwise work fuses
    into its consumer. Each unit's work runs at the whole device's rate, in series with the memory traffic.
    Each reduction and each product is a kernel of its own, a fusion's root.
  - `fused` restates XLA's fusion, since XLA states nothing of it before a compile (§4's rule, that a fact XLA
    holds is read from XLA, has no reading to take here; row 5897, measured on compile-only GPUs, jax
    0.11.2.post3). Its HloCostAnalysis of an unoptimized module is refused on a compile-only client ("implemented
    for a PjRt-compatible backend only"). `Lowered.cost_analysis()` and a compile-only
    `Compiled.cost_analysis()` are None. A program's fusion is read only from its optimized module, after a
    compile of 111 to 401 ms for a small program: a compile a candidate. The restatement over-counts a chain of
    reductions over one row's values, which XLA makes one kernel, and once it under-counts. The table measures
    rows 1 to 5 on sm80, sm90 and sm100 at 4096 rows of 128, 1024 and 16384 float32 columns, and rows 6 to 8 on
    sm90 at 1024 and 16384. A price that counts such a chain once needs the chosen DAG's reductions, which no
    node's own price holds: fusion-aware extraction, row 6009 (Main, 2026-11-14).

    | program | its reductions and products: `fused`'s kernels | XLA's kernels |
    |---|---|---|
    | a row's sum; its exp-sum; a sum, then the row scaled by it | 1 | 1 (kInput; kInput; kCustom) |
    | two sums of one row | 2 | 1 (kInput) |
    | softmax; a two-pass logsumexp | 2 | 1 (kCustom) |
    | rms norm; layer norm | 1; 2 | 1 (kCustom) |
    | a row's sum, then a column sum of it; a row's sum and x's column sum; a row's max, then a column sum of x less it | 2 | 2 |
    | a row's sum, a product by it, a row sum of that | 3 | 3 |
    | the row means of x and of x·x, both outputs | 2 | 3 (kInput, kLoop, kLoop) |
  - The template's tile walk (`cost.walk`, `templates.cost.walked`), for a form a template's algebra interface
    takes (`derive`). A tile's work runs on its program with its units overlapped, the longest
    unit's time. Its operands are staged by the walk, so its device bytes are the launch's.
- Either schedule's time is the work-span model's (Brent's): the larger of a form's work at its units'
  rates and its span, its critical path's dependent steps, at one step's latency. On XLA's path a step is
  an iteration of a loop XLA lowers, its launches and its predicate (`GpuTarget.step_seconds`, each GPU's
  measured as the slope of a loop's time over its iterations, its receipt beside it); a token loop's tokens
  and a substitution's rows are a step each. On the template's path a step is a dependent reduction inside a
  program, measured as one (`GpuTarget.kernel_step_seconds`: a Pallas program's 128-lane reduction read by the
  next, its receipt beside it). The algebra's terms state no span of their own, extraction composing a span as
  its largest node's (`extract.Level`), so a derived tile form's span is the derivation's to state. A whole
  launch's step, its tile's load and products where its ring does not hide them, is the launch model's (row
  4123).
- Every rule is the pass's own, applied wherever its cost model prices the rewrite cheaper (today: wherever a
  window opens at one of its heads, within the window's saturation limits and its greedy extraction, §6.6,
  §6.7), with no
  condition on XLA: where XLA would make the same rewrite the result is the same, and where XLA's factoring
  and reassociation are held to integers, powers of two or fast math, the pass's fire on floats wherever the
  range facts admit them. A study of the pinned pipeline (an H100's and the CPU's optimized programs with the
  pass off and on) informs the cost model and conditions nothing: XLA's programs keep every
  rewrite the reordering sets made where they fired (a tensor factor's `a x + a y`, a shared product
  operand's `a@x + a@y` and `x@a + y@a`, a laid factor out of a sum, two sums joined), and its
  `AlgebraicSimplifier::HandleAdd` factored `a c + b c` itself by a power-of-two constant. Commutativity
  only aids saturation (`Rules.aid`), changing no program on its own, so a pass whose admitted sets are all
  aids (the accurate numerics') does not run.
- The pass saturates and extracts each window cluster in an e-graph of its own (§6.7); two clusters whose
  union passes `CLUSTER` stay apart though they share an equation, and a value both yield takes the first's
  form. One e-graph of a program's every window grew its extraction with the program: a gemma3n training
  step's took past 500 seconds, 14 million cost additions in one extraction. A term keys a dictionary by its
  declaration (`terms.key`), not its text, which egglog formats through black at about a millisecond a term.
- Extraction for a template's interface (`derive`) prices candidates through the tile walk; the compile-time
  pass and the derived scan's carry split price them through XLA's fusion. Each shared term is priced once either way.
- The tile walk reads no registers or rings when pricing a candidate: both are properties of a whole chosen DAG
  at a tile size the derivation does not yet know. The template's derivation sizes its tiles to the form
  chosen, its registers as kernel-templates.md §7 holds them.

### 6.6 Saturation

The engine's e-graph is one module (`dew.algebra.engine`): its graph made fresh for each saturation, a
region's terms and facts stated in it, its sets run to their limits and its forms extracted, each saturation's
report (`AlgebraReport`) beside them. The program pass (§6.7) and the derivations (§6.9) each saturate through
it, and it imports neither the pass nor the kernels' report (`dew.algebra.records` holds what the algebra
records, §6.8).

```python
@dataclass(frozen=True)
class Saturation:
    growth: int             # nodes allowed a region, per equation of it
    depth: int              # iterations allowed, per level of the region's longest chain

    def limits(self, region) -> tuple[int, int]: ...   # (nodes, iterations) for this region
```

- The limits are derived from the region's size where they are set (`limits`): nodes at `growth` times its
  equations, iterations at `depth` times its longest chain, each of them at least one (`Saturation` refuses a limit
  below one where it is built; a region of no
  equation or no chain keeps `growth` nodes and `depth` iterations). egglog has no node limit of its own, so
  the count (every row of the graph's tables) is checked between iterations: a graph past its nodes, or one
  that has run its iterations, stops there, so one iteration may pass the count before it is read.
- `growth` and `depth` are measured per mode. At compile time they sit above the largest the compile-time sets
  reach at their fixpoint on Dew's step programs: none of 756 windows (a UNet's fsdp2 x tensor2 matrix cell,
  benchmark_step's cpu-smoke steps) reached either of 64 and 4, the largest using under a quarter of each,
  and none priced lower at four times both (`SATURATION`'s receipt). At dev time they are measured on the
  declarations when the generator resumes. They are re-measured when a set changes.
- A scan's two derivations stop at the same limits (`Saturation.sized`, `engine.run_within`): the token
  programs' affine form and the chunk's forms each saturate within `growth` times the rows their e-graph holds
  as registered and `depth` times their longest chain. Measured over the shipped scans' declarations (the scan,
  join, recurrence and Kimi Linear tests' 164 derivations, as this sizing landed): the fullest graph reached 613
  rows of its 1,536 (40%), the longest run 9 iterations of its 24 (38%), and none stopped. A token program a limit stops before its affine form is refused, the refusal
  naming the limits; a chunk graph a limit stops is extracted as it stands, each form in it the chunk's own.
- A region a limit stops keeps the cheapest form found so far (as extraction prices the forms it holds,
  §6.5), and the report says so; one that reaches its
  fixpoint first was not stopped by a limit.
- Sets run in registry order, one iteration each, until no set changes the graph or a limit is reached.
- The e-graph runs with one thread and is built in equation order, so the same input gives the same output in any
  process (§3).
- Each saturation (a derivation's, a window's, a carry's, a price's, a recognition's) runs on an e-graph
  holding no term or fact of another (`engine.fresh_graph`): an e-graph of its thread's with the block's rule
  sets declared, taken for the block (a block within it prepares its own), pushed and popped after it,
  dropped where a block raises and after `BLOCKS_HELD` blocks (egglog's pop keeps each run's report on the
  graph it returns to), the thread's `IDLE_HELD` latest kept between blocks. Declaring every rule of every
  set on an e-graph made afresh for each was most of a cold derivation's egglog work (PF03).

### 6.7 The program pass

```python
def rewritten_program(closed: jax.extend.core.Jaxpr, *, saturation: Saturation = SATURATION
                      ) -> jax.extend.core.Jaxpr: ...
    # a jit's own trace at the compile point, rewritten where the switch is on, its regions written as
    # Dew's kernels where they take them (§2's fusion and recognition); the same inputs, outputs, avals and
    # shardings, and `closed` itself where neither changes it (the numerics read from the trace context, the
    # prices from `setting.target`)

def rewritten(fn: Callable, *, saturation: Saturation = SATURATION, static_argnums=None,
              static_argnames=None, kernels: bool = False) -> Callable: ...
    # fn traced over its dynamic arguments, its static ones bound first as jit binds them, rewritten by the
    # rules and evaluated, its outputs' pytree as fn's; with `kernels`, the compile point's own setting, its
    # regions are written as Dew's kernels too, as the seam's are, which a program a kernel itself traces
    # (a fused prologue's producer, a score hook) never is; at `SATURATION` unless a caller gives its own
    # (`dew.algebra.rewritten`, `dew.algebra.rewritten_program`)

@dataclass(frozen=True)
class Passes:                         # dew._cache
    on: bool = True                   # the pass runs
    target: str | None = None         # the GpuTarget whose facts it prices for; None: the process's own
    checked: bool = False             # each derivation's greedy extraction held to the exact optimum
    without: frozenset[str] = frozenset()   # the sets a receipt's arm leaves out (program.nameable, §6.4)
    dev: frozenset[str] = frozenset()       # cost-qualified dev-time sets enabled (rules.enabling_dev)

ALGEBRA = jax.make_user_context(default_value=Passes())   # dew._cache, in JAX's trace context

@contextlib.contextmanager
def passes(on: bool = True, target: str | None = None,
           without: Collection[str] = ()) -> Iterator[None]: ...   # sets ALGEBRA; refuses a name not nameable

@dataclass(frozen=True)
class Rewrite:                        # one region's
    region: terms.Region
    picked: Mapping[Hashable, terms.Term]   # each root's cheaper form by its key; empty where none is
    report: AlgebraReport
```

- `rewritten(fn)` binds `fn`'s static arguments as the jit around it does (the same `static_argnums` and
  `static_argnames`), traces it over the dynamic ones with `jax.make_jaxpr`, rewrites the result with the
  compile-time sets, and returns a function that evaluates the rewritten jaxpr (`jax.extend.core` and
  `eval_jaxpr`) and rebuilds the output pytree. Where it is jitted, the jit options and shardings stay the
  program's own; a static argument keeps the program's Python control flow concrete (a rollout's length, a
  policy's `random`).
- The pass sits where a function is jitted (§2): an `OuterProgram` rewrites the trace its jit makes
  (`_traced`, `rewritten_program`), so `lower`, `trace`, `compiled` and every relowering read one program;
  `dew.training._candidates.step_program`'s step, the host-master phases and the rollouts are such programs.
- A region is a window cluster (`program._windows`): each head a rule may lower the price at with the
  equations of the language that make its operands, `WINDOW` deep, windows that share an equation joined up to
  `CLUSTER` equations, each saturated and extracted in an e-graph of its own (§6.5), its cheaper roots' forms
  spliced where their equations stood. A region whose only bounded terms are its literals builds no e-graph
  (`rules.reorderable`): every reordering makes its new intermediate of an operand the program bounds (§6.3),
  and commutativity alone leaves every price as it was (a positive literal scale's fact, `positive_scale`,
  serves a derivation's own rules, §6.9, not a region of the pass). Most of a training step's regions are
  its own math
  over unbounded values: a gemma3n step's 2879 each fired commutativity alone.
- A region's rewrite is derived once per structure in a process while its entry is held (`program._derived`,
  bounded by `WINDOWS_HELD`; two traces that miss together each derive it): keyed by what its derivation reads (`program.structure`: its values' avals, their
  placement included, each equation's primitive, parameters as the region holds them, protection,
  operands by position or literal value, and the values it yields), the numerics' forms, the saturation
  and the target it is priced for.
  Every layer of a stack and every compile of one step (the planner's candidates, a resumed run's
  relowering) take the first derivation, spliced into each program apart.
  In-process body keys assign opaque parameters their slots while normalizing ordered parameter trees,
  without a second walk of the same tuples. Unordered parameters are sorted before slots are assigned;
  identities, const-free admission and the stored derivation digest are unchanged.
- `passes` is the seam's switch. `ALGEBRA` lives in JAX's trace context, so every jit and every executable map
  that keys on `trace_context` (jit's own, `OuterProgram.key_of`) retraces when it changes: a program already held
  never runs a form traced under another switch or priced for another target. The gate opens it per arm: off for
  the reference and the float64 truth, on for the candidate, priced at a named target (§3). Outside any `passes`,
  the pass is on and prices for the process's own GPU. Tests hold a retained step to a new executable when the
  switch or the target changes.
- The admitted set names key the program beside its compiler options, never inside them (XLA refuses a key it
  does not know): the switch's state is in the trace context, and the sets are fixed per Dew version, so a
  rewritten program and an unrewritten one never share an executable.

### 6.8 The report

`AlgebraReport` joins the one kernel report (`dew.nn.kernels.templates.report.rewrites`), beside the kernels'
misses, as each program traces, recorded by the algebra (`dew.algebra.records`), whose records the report reads
and scopes; a relowering's rewrites join it only where its replacement compiles. A compiled
step records its search's rewrites with its kernels (`StepCompiled.plan`'s `kernels`: its `rewrites`, and
beside them `passes`, the seconds of each traced program's whole pass, `report.passes`). It is one record a
region the pass read (`report.rewrites`), each holding:
- the count of the region's equations, and of the roots whose cheaper form the program took;
- the price before and after, none for a region no rule may fire in (`rules.reorderable`), which is never
  built and so never priced: a missing price stays missing, never zero;
- the rule sets admitted and each one's matches;
- the saturation's iterations and node count, its limits, and whether a limit stopped it;
- the seconds its derivation took, and whether an earlier window of its structure derived it.

Each program's whole pass, its walks of the program among them, is recorded beside them in seconds
(`report.passes`), by both entries (`program._passed`: a jit's trace at the compile point and
`rewritten(fn)`'s own), and kept through a relowering's commit as its rewrites are.

### 6.9 Derived template forms

A walk's derivation (`derive.py`) runs through the e-graph. The declaration, traced at one tile, enters as
terms. Facts saturate first: each value's walked axis, which values read no walked reduction, which reductions
sum or take the maximum along the walk, and which values scale as `exp(-k)` with a function `k` of walked
maxima. The derivation's readings (`Term.stepped`, `merged`, `finished`, `held`) distribute over the language
under its rules (`decoupled`). At a walked reduction a monoid's identity holds, a sum that scales with a maximum
rescaled by `exp(k_carried - k_new)` first. A carried state is `Term.state(index, side)`. The engine's sets the
numerics admit saturate in the same e-graph, so a form is extracted from the language and the engine's rewrites
together, under the tile walk's cost (`cost.walk`: a kernel's mainloop, not an XLA program's fusions; a scan's
chunk and carry are priced as the program, `cost.fused`). The readings cost without bound: a value no rule rewrites leaves its form
unpriced, and the declaration is refused. Each tile shape's rewrite joins the kernel report (§6.8).

A scan's chunk forms are split by extraction (`carry.py`). The chunk function, traced at one chunk, enters
the e-graph with the values that read the state marked. The products' linear algebra saturates over them: a
transposed operand's product as a plain product of its transpose, a product distributed over a sum that reads
the state, two products associated so the state is last, two products of one operand factored. The carried
outputs are extracted under a two-part price, the work that reads the state first and the rest second, so the
carry reads the state through the fewest products (what is minimized is the modeled seconds of the work that
reads the state, which is the fewest products where its products are of one size); the emitted outputs take the program's cost. The forms'
largest terms that read no state are the walk's prepared values (`Derived.prepare`), computed for every chunk
at once; the carry alone runs in sequence. The delta rule's carry is one product of the state by a matrix the
chunk prepared, its solve against the state off the carry.

The chunk function's algorithm is derived by rules (`linear_scan.py`); nothing of its form is written (its
algebraic form: how its decays' pairs and its compensated prefixes are evaluated is written arithmetic, the
representations the template keeps, below). The
token's update and readout, traced at one token, enter an e-graph as their algebra over the state
(`Token`): scalars, vectors along the keys or the values laid as columns or rows, products, sums,
exponentials, and a vector's contraction with a matrix over the keys. A value free of the state whose
equation the language has no constructor for is a leaf. The algebra's identities saturate: products and
sums commute and associate, products distribute and factor, and a contraction is linear in each operand.
Where the update is affine, its class then holds the form: a decay `exp(z)` (or `exp2`) on the state, a
scalar's or each key's, a rank-one input `B U^T`, and corrections along `B` that read the decayed state
(`Affine.decayed`, `corrected`: `D h + B (U + X^T D h)^T`) or the state the token enters (`corrected_before`:
`D h + B (U + X^T h)^T`, whose decay a read after it would take twice), or an erase along a vector of its own
beside the write, reading the state the token enters (`erased_before`: `D h + A (X^T h)^T + B U^T`, RWKV7's),
`X` the reader each traces.
The pre-decay forms' WY system reads each earlier write and the entering state through the decays a token
back, to the token before the reader's (`entering_before`, `between_before`: `entering` and `between` shifted
a row, never a token's exponent taken away), cut at a document's start alone (a key whose decay vanishes at
the reader is read whole, as the recurrence reads it); where a decay a head's commutes into the read, the
after-decay form is the cheaper and is extracted. One sign convention holds every corrected form: the reader the update
traces, `X` (`U + X^T D h`, `A (X^T h)^T`), is negated into the solve's `C = -X` at strength `s = 1`, so the
transitions are `(I - s B C^T) D`, `D - s B C^T` and `D - s A C^T`. The erase's system solves for its erased
values alone, `W_i = s_i C_i^T h_{i-1}` of the state each token enters, its writes known:
`(I + diag(s) strictly_lower(gram(C, A))) W = diag(s) ((C * gamma') h_in + strictly_lower(gram(C, B)) U)`,
`gamma'` and the pairs' decays a token back; its outputs are `(Q * gamma) h_in + lower(gram(Q, B)) U -
lower(gram(Q, A)) W + R` and its state `gamma_last h_in + sum_j (B_j * exp(G_last - G_j)) U_j^T - sum_j
(A_j * exp(G_last - G_j)) W_j^T`, the writes' less the erases'. The readout's form is a contraction of the
state with a vector plus a free part, over the keys
(`Affine.readout`, `reader^T h + free`, a vector along the values) or over the values (`Affine.applied`,
`h reader + free`, a vector along the keys). An update or readout that reaches no such form is refused. The affine update then
enters a second e-graph as its chunk's token loop, and the identities of affine scans hold every equal
chunk algorithm side by side:
- `wy`: the corrections' loop is a plain loop over the inputs that a unit lower-triangular system solves;
- `dual`: a plain loop is its outputs' masked quadratic form plus its state's decayed sum;
- a solve is its inverse by doubling or a forward substitution;
- a solve is linear in its given values, so the part of the system that reads the state is off it.

The cheapest under the work-span model is the chunk's form, which `scan.py` evaluates and `carry.py`
splits; a forward substitution of values that read the entering state is priced past every form, its row
walk over the state no equation of the program's language and so no split's, so the linearity's two solves
are taken (a 128-wide gated delta net's chunk on an A10, an L4, a T4 or a B300, whose pricing had made the
state's substitution the cheapest and its split refused). At a kernel's chunk on an A100 or an H100 (64 tokens, 128 keys and values) the extraction is the
compact WY form with its inverse by doubling, the hand-written chunk's form. Both rule sets are proven
sound over the reals from their declarations (tests/test_linear_scan.py), at every chunk size by
induction: each identity holds exactly at a symbolic chunk of three tokens (so at one, two and three, each
output reading its own and earlier tokens alone), and each right side as declared, evaluated blockwise
with each constructor's meaning at symbolic sizes, composes as its loop does over two blocks of `m` and `n`
tokens (the dual form, along the state's keys or its values, and the WY form, the chunk's decays factoring
at the split), so a chunk of any size is its loop. The inverse
by doubling is proven from the template's own implementation (`recurrence_algebra.doubled`, evaluated over
SymPy at two, four and eight rows) and its level's join at every block size (the block inverse over
symbolic sizes), so at every chunk size.

A derived algebra's laws are proven before its forms ship, in the suite (tests/algebra_laws.py; today at the
extents it walks, two and three keys a tile over every kernel tile shape, for the attention forward's and
backward's declarations at each dtype and the recurrence's tiles, their fast forms; that the laws at those
extents carry to every chunking is the induction the laws state, which the suite does not itself prove): identity, associativity, consistency
(a tile folded into a state is a walk of it merged), and the declared function (a walk of two tiles finishes
as the function of them joined, an output along the walk each tile's own joined). Together they make a
walk's result independent of its chunking and its merge tree. The proof is over the reals: the forms traced
and evaluated over SymPy symbols, a float's largest read as a finite value below every other (the empty
state's anchor), each comparison decided both ways and each maximum by each order of its arguments, and
the two sides' difference zero as a rational function of exponentials. A declaration that carries no state
(a tile's) is certified tile by tile. Extraction is priced, so a declaration's forms can take another
structure at another tile. The suite enumerates every tile the mainloops' derivations emit for an A100, an
H100 and an RTX PRO 6000 and certifies each distinct structure at a small tile of it, at two and at three
walked elements, each other axis's extent past one and the kernel tile's equal extents equal
(tests/test_algebra_laws.py). No proof runs at trace time.

The templates compute by their derived forms where the declarations state the walk; each hand-written form a
derived one replaced is deleted with it, check 1 holding the derived forms to XLA's reference:

- The attention forward. Every mainloop's step, merge and finish take the declaration's forms, with the sums
  in the mainloop's own accumulator and every product through its own issuer. (Today a finish of a state
  already normalized, a merge of finished states (`finished_merged`), takes its sums as its output by hand,
  `finish`'s `normalized`.) The declaration covers
  natural and base-2 exponents, keys-first tiles, initial states, dropout and score hooks; its products sum
  in fp32. Every forward step, dropping calls included, takes the derived forms
  (`attention_algebra.plain_step`). A walk's merge and finish name
  the forms they read by the walk's tiles (`Derived.merge`, `finish`: a state's values alone name no walk, a
  bf16 walk's fp32 sums being an fp32 walk's too); the attention state's merge and finish read the same
  forms at any keys a tile or values' dtype, so the template names its base's walk at the state's rows and
  width (`attention_algebra._stated`), whatever walk came before, over every row of states of any leading
  axes (a split decode's, `_rows`).
- The attention backward. The plain-JAX mainloop walks dQ over the keys and dK and dV over the queries by
  the backward declaration's forms, each launch's tile reader and hook gradients shared with its
  hand-written algebra; its dP sums in fp32, its score cotangents are masked where the tile's queries see
  no key, before and after a hook's derivative (`softmax_cotangents`, `pulled`: an empty query's product or
  a padded query's hook derivative need not be finite), and they take the scale before their products, the
  reference's order. Every Mosaic backward launch takes its tiles' weights and score cotangents from the
  tile declaration (`softmax_cotangents`) over its own products. Both cover hooks' slopes, dropout, the
  first pass's D and initial states.
- The recurrence. The plain-JAX path runs `derive_scan`'s chunk forms with their carry split
  (`recurrence_chunk.xla_mainloop`), differentiated at every order through `generation.linear_tangent` by the
  token update's replay (reverse mode the forms' `backward`, forward mode and every higher order their
  `replay`, below; never the forms' own derivative), its
  carries typed as every operand varies, its decays' prefix restarting at a token whose decay vanishes in
  its dtype (`dew.nn.precision.vanishing`, a segmented compensated scan: a span through it is zero, and no later span's sum
  holds its exponent: a prefix of -2**127 twice is -inf, one of -2**70 loses a later -1), a pair no decay
  joins selected away before its decay multiplies it. The Mosaic mainloop takes its system's pairs and its readout's scores from the derived forms of tile
  declarations (`recurrence_algebra.pairs_of`, `scores_of`) over its own products and its compensated
  prefix's decays, the one path: the derived forms are the hand-written ones' arithmetic, which they replace.
  Today that holds for a decay a head; a decay a key dimension runs hand-written per-key arithmetic
  (`key_block_pairs`, `key_diagonal_bands` and their backward) no tile declaration states, an open gap of the
  recurrence's.

The template's own forms, kept by hand rather than derived, run on every mainloop, the portable plain-JAX
one among them, in three places:
- the accurate forms' anchor split and keyed sums (the accurate exponential, its rescale, the largest weight
  held to 1 and raw logits' scale the declaration states, `declaration`'s `natural` and `raw`, which the
  derivation evaluates as written, its step, merge and output derived around them);
- compensated running sums and the scaled walk's sums at each row's power of two (`SCALED_WALK`);
- representations the template keeps: the compensated prefix, the inverse by doubling, the launch structure.
Those are rounding and representation choices the fast class does not make. The replacement rule holds:
a derived form replaces a hand-written one only where it states the walk, passes check 1 and is no slower.

**Drift to fix.**
- The accurate forms (row 4228, theme AL03) are the declaration's numerics, not rewrites: the accurate
  numerics admit only the `exact` sets, so no rule could reach them. A declaration states its exponential's
  implementation (`Reduction.exponential`) and the rescale a carried state takes from one anchor to the next
  (`Reduction.rescale`, the language's binary `rescale`, `terms.RESCALE`, which no rule rewrites), and may
  hold its largest weight to 1 by a select (`exp(where(x < b, x - b, 0))`, `b` the broadcast of `x`'s own
  maximum). A compensated walk's running sums are the mainloop's own additions over the derived forms
  (`Derived.step`'s `stepped`, the mainloop's one step over each sum's parts, `Accumulated` and `Added`). The
  attention template runs these forms: its step, its merge and its output are the derived ones
  (`attention_algebra.plain_step`, `merge` and `finish`, through `plain_step`, `_derived_merge` and
  `_derived_output`), compensated, scaled and dropping walks among them. One hand branch remains: a
  normalized state's output, whose sums are its output already. The guard's shifted sums follow, its
  control flow the template's. Error-aware
  extraction (§1.5) waits for a cell whose cheapest form fails check 1 where an equal one passes: row 3310's
  was the test's schedule, not a form.
- The chunk's decays (`scan._decays`: the compensated prefix and its exponentials) and a gram's evaluation
  by decay kind (`scan._paired`) are written, not extracted. The compensated prefix is the declaration's
  numerics, not a candidate: a plain prefix loses about 1e-6 of a deep decay, which no price weighs.
- A Mosaic launch built from the derived chunk forms' terms is the generator's work (§6.11). Until then the
  Mosaic recurrence takes derived tile algebra inside its own launches.
- The derived forms run at trace time. A template derivation's forms at one tile (`derive._derived`) are
  stored across processes in Dew's cache (`dew.algebra.stored`), keyed by everything they read: the
  declaration's traced program (its structural digest and its captured constants), its walked axes, the
  tile's shapes and dtypes, its numerics' class and limits, the context it is priced and traced in
  (`setting.context`, in a canonical form), the rule sets it saturates with (by name, each as `rules.py`'s
  source registers it), the algebra's code and egglog's and JAX's versions. The program's digest states a
  primitive by its name, so a program is keyed only where each primitive it holds, at every depth, is the
  one JAX binds to that name (`jax.lax`, `jax.extend.core.primitives`): a region tells primitives apart by
  identity, and a user's primitive under a JAX name is not keyed. An entry holds each chosen term as the
  Term language's constructors write it, each distinct term once in a table its forms index (a term shared
  along a chain is written once, not once per path), and the parameters and literals the derivation
  appended to its region (each appended literal shaped as it is, which a derivation that appends other
  shapes is not stored past), the region itself traced again. Its text is digested with its name, and one whose digest is
  not its own is not decoded; it is checked against that region, each value of its kind and its finishes
  and merges as a derivation holds them, before any of it is taken, and the region is extended only once
  all of it has read. One that
  fails to read is derived afresh past, a program or value the key or codec does not state, or an entry that
  cannot be written, is not stored, and the extractor's oracle (`Passes.checked`) derives without the store;
  both derive from the one live set of rules. A registered rule set is immutable once built
  (`Rules.declared`, from its families' immutable rules): changing a built set's egglog ruleset in place is
  unsupported, as monkeypatching is, and a set registered at run time stores nothing. Each outcome is
  counted in the kernel report (`report.stored`) and a plan's kernel record, the plan's search's own
  (`report.recording`). A cold attention step's 20
  forms (9 s of 25 s on armada) read back in a fresh process with the store alone warm, the step 15 s, its
  program the same.
- A declaration's tiles of one class of sizes take one derivation: the class's canonical sizes'
  (`derive._classed`). A class is its region's structure with each extent past one a symbol and what a
  derivation reads of the sizes beside it (`derive._shape_of`): each extent's power of two (`rules.log2_of`),
  the order of their values, each reduction's length's power and whether it counts exactly, each product's
  contracted length's power and whether it is at most 256 (`engine.reduced`, `engine.contracted`, the facts'
  own), and every other value as it is (an extent of none or one, a literal, a bound, a captured constant a
  host holds) beside what every derivation reads (`setting.context`, 64-bit values and JAX's promotion modes
  among it); every rule reads an extent only as that (equal to another, ordered, its power), so forms derived
  at one size of a class compute the declaration at every other. A class is taken only under the source's rule
  sets (`rules.sourced`: a set registered at run time states no such contract). Its canonical sizes are the
  class's alone (`derive._canonical`: each extent the top of its power of two's range, distinct extents of one
  power just below it in their order), traced once a class and held to the class's key and to those sizes (a
  declaration's own test of a size, or a reshape of its sizes, derives that size at its own), derived and
  stored as any sizes are, and the class's record held by its key (never by the canonical sizes alone, whose
  trace may read what a shape does not) with the facts its canonical trace read, checked wherever it is taken
  (`_cache.holding`): each size of the class is bound from it as a stored entry is, its appended parameters'
  extents mapped (`derive.SIZED_PARAMETERS`), at its own trace's cost, and its forms are its class's whichever
  size a process (or an earlier one, through the store) derived first. They are priced at the canonical sizes,
  not at each size's own: each extent of a class lies within twice another's, a price over several extents
  further apart. The oracle derives each classed size afresh beside it and holds the tables it appends to the
  class's (`derive.Diverged`).
- A released package ships the entries of the derivations its declared steps' templates request
  (`tools/derived_catalogue.py`, run by the release CI's derived job for the CUDA generations it configures
  and handed to the package's build, `tools/ci/package.sh`'s `DEW_DERIVED`, its output the package data under
  `dew/algebra/derived`, never in the tree; a package built from source without it ships none and derives each
  on first use), so a first process on a fresh install reads them where Dew's cache holds none: Dew's cache is
  read first, the read-only entries after it (`stored.shipped`: the package's, or a store a site built for its
  own GPUs and meshes, `DEW_DERIVATIONS`), never written, each through the same checks. A key holds egglog's
  and JAX's exact builds, so a shipped entry is read only where the package's builds are installed (Linux's
  patched egglog); elsewhere a derivation is derived afresh. A key states every mesh by its axes' names and
  types and none of their sizes (`terms.unsized`), beside its region's own interning (each use's parameter
  slot and the normalized slot table): a derivation reads whether an axis is explicit or manual (a tangent
  sum's add, an fp32-exact product, a cast's round trip, `terms.unplaced_equation`), never its size, so a step
  on one device and on eight read one entry. It states the target its forms are priced for
  (`cost.pricing_key`): the shipped entries, derived for each generation's canonical GPU, are read where a
  step is priced by the table's facts (a step compiled or lowered ahead for a generation, on any host); a run
  on its own GPU prices by the facts the driver reports (`generation.runtime_facts`) and derives its first
  step's forms into its own cache.

Production derives these forms at trace time (`walks.derive`, `scan.derive_scan`). The component pilots
in §6.11 emit checked-in cases without replacing the launches. Generating and taking a complete template
still needs its own qualification (row 3272). A declaration states semantics only: plain JAX on whole
operands, or token functions along a walked axis. It never states a hand-written form.

```python
@dataclass(frozen=True)
class Reduction:                     # attention, and any walk whose state is a monoid's
    function: Callable               # the math on whole operands: softmax_keys(where(seen, score(q, k), -inf)) @ v
    operands: Mapping[str, Axes]     # each operand's named axes: q (rows, d), k (keys, d), v (keys, e)
    walked: str                      # the axis the kernel walks in tiles: "keys"
    exponent: Literal[2, "e"]        # stated by each template per call (a scale folded with log2(e)), never found
    ranges: Mapping[str, float] = {} # operands' magnitude bounds by name (§6.3)
    exact: bool = False              # extracted exactly where greedy prices dearer (§6.5)
    exponential: Callable | None = None   # (x, scale=1.0) -> exp(x scale), its exponential's implementation
    rescale: Callable | None = None  # (carried, now) -> exp((carried - now) c), c its weights' literal or 1

@dataclass(frozen=True)
class Scan:                          # a recurrence
    update: Callable                 # (h, **token) -> h, read as h <- A_t h + B_t U_t^T by rules; a pair's
                                     # ((h, m), **token) -> (h, m), read as the coupled map (§6.9)
    readout: Callable                # (h, **token) -> o_t, the token's operands by name; a pair's of (h, m)
    operands: Mapping[str, Axes]
    walked: str                      # "time"
    state: State | tuple[State, State]   # the state's shape (keys by values) and dtype, or a coupled
                                     # pair's two of one shape and dtype (`coupled_scan`)
    reset: str | None = None         # an operand whose tokens start a document: each takes the finite
                                     # exponent `scan.RESET_DECAY` for its own (the state entering it
                                     # decays to exactly 0 in fp32), the replaced exponent given no gradient
    ranges: Mapping[str, float | tuple[float, float]] = {}   # bounds, "state" and "overlap" among them
    reads: Literal["after", "before", "apart"] = "after"   # the state after the token, entering it (RWKV-6),
                                     # or after its decay less its group's writes (Mamba-3's ranks)
    group: int = 1                   # the tokens a readout "apart" reads none of the writes of
    readout_stride: int = 1          # every m-th update row emits an output (readout-only operands of length
                                     # T // m along walked; DeltaProduct substeps, untied erase, row 9715)

class Derived(NamedTuple):           # dew.algebra.forms
    init: Callable                   # shapes -> the empty state
    step: Callable                   # (state, tiles) -> state; a scan's (state, prepared) -> (state, kept),
                                     # kept what its chunk solved for its outputs (a pair's inputs, else None)
    merge: Callable                  # two states of disjoint walks joined: split walks, the work scheduler's
                                     # fix-up (a coupled pair's refused: its walks are walked whole)
    finish: Callable                 # (state, operands) -> the outputs the walk reduces
    mapped: Callable                 # a tile's outputs along the walked axis; a scan's (prepared, state, kept)
    report: Mapping                  # what the derivation decoupled and its rounding class
    backward: Callable | None = None # a scan's chunk adjoint, its replay's derivative; a reduction's backward is a declaration of its own
    prepare: Callable = ...          # a tile's values that read no state, for every tile at once
    slots: Callable | None = None    # a reduction's carried states' roles (max, sum, contraction) and shapes
    replay: Callable | None = None   # a scan's chunk walked token by token: (outputs, state leaving) from (chunk, h)

def derive(declaration: Reduction, *, accurate: bool, saturation: Saturation) -> Derived: ...
def derive_scan(declaration: Scan, *, saturation: Saturation, splits_held: int = FORMS_HELD) -> Derived: ...
```

- `step` takes the walk's tile as the template forms it: logits scaled, coordinates, and the mask and score
  hook applied. Places and tile layouts are the schedule's, not the algebra's.
- A scan derives its update and readout from the operand types of one token, including JAX weak types.
  The walked length affects chunk geometry and the coupled range bound, not the token program.
  A rotating state uses the [recurrence template's document frames](kernel-templates.md#appendix-b-coverage-linear-recurrence)
  (`recurrence.Hooks.turns`), outside the scan declaration.
- The hand-written forms (`attention_algebra`, `recurrence_algebra`) are adapted to the same coarse interface.
- A generated form replaces the hand-written one when it meets both bars of §4, its efficiency and its
  accuracy. Its internals need not decompose into the hand-written functions. The replacement deletes
  what it replaces in the same change: no switch keeps a hand form beside its derived one.
- The coupled walk keeps its ordinary local dot when finite. If that dot exceeds the format, its
  scaled readout carries the score's exponent through the chunk weight and corrected value before landing.
  A subnormal static reader scale stays in the scaled sum of its memory, momentum and local reads;
  the token replay likewise carries it into the whole contraction.
- Scaled sums align broadcast operands through `dew.nn.sharding.placed_alike` on Explicit meshes. Independent
  splits on different dimensions survive together; without an Explicit split, the decay keeps its own
  shape until it meets the value. Scaled arithmetic widens operands before taking pending sums: a float32
  partial sum uses float64 so its collective cannot overflow before the decay or scale reduces it.
  The casts use the operands' bits so a subnormal scale or rounded result is not flushed; JAX transposes
  the reshardings outside the nonlinear derivative, back to the original operands.
- The rule sets derivation needs beside §6.4's:
  - `decoupled`: dependent reductions split with correction terms; a running maximum chosen by `range`;
    log-sum-exp and moment merges;
  - `linear_scan`: a token's algebra over its state and its affine forms; the chunk's identities, compact
    WY, the state-space dual, a solve's inverse by doubling or its substitution, and a solve's linearity.
    A scan's adjoint is its token update's, replayed per chunk (the owner, 2026-11-07): from each chunk's
    entering state, a checkpoint a chunk, its tokens walked by the update's affine parts and differentiated,
    each token's state cotangent erased before its decay's is formed. Forward mode and every higher order
    take the same replay; the forward's value stays the forms'. The forms' own derivative cancelled
    independently rounded inverse, decay and readout paths (row 1966);
    A subnormal static readout scale stays in the unlanded contraction, including in transpose:
    the prepared chunk uses the token loop with each step's split decay applied to the live state,
    rather than landing either its decay or its reader's scale early.
  - no `error_free` set: the e-graph's equality is the reals', in which a transform's error term is zero, so
    extraction would cancel what a rule wrote. A derivation's compensated form is the declaration's own
    numerics (`Reduction.exponential`, `rescale`: the natural exponent through `two_product` and `2**k`) or
    the mainloop's own step over the derived parts (`Derived.step`'s `stepped`: the compensated and the
    guarded sums, an argmax anchor's split); a dev-time stable form's is the chooser's error-free derivation
    (`error.compensated`, §1.4), each candidate's sums compensated, measured as every candidate is.

### 6.10 Marked regions and custom derivatives

These live in `dew.nn.derivatives`, below `dew.algebra`, `surrogate` (row 3271's declaration) among them. What exists: the seven kinds, `marked_call_p` with its transform rules and their prototype test,
`surrogate`, the precision transforms marked `Protected`, and the pass reading a marked call's kind
(`program._within`, `program._opened`: a protected call, a kernel walk's step and a rare span's verdict opaque
leaves, a surrogate's, a kernel glue's and an activation's body rewritten within its call (`program.WITHIN`),
an Algebra span opened into the region around it, its call kept where no form lands), the declaring functions (`declared_derivative`, `declared_tangent`, `surrogate`), and the slop check
(SLOP026): every custom derivative in `src/dew` is declared through them.

```python
class Protected: ...                  # error-free transforms and numerics bodies (§1.2, §1.3)
class Surrogate: ...                  # a declared surrogate gradient's bodies
class KernelGlue: ...                 # a kernel derivative's XLA around its launches
class Algebra: ...                    # a derivative written only to restructure algebra: rewritten freely, and
                                      # retired once the engine derives its form
class WalkStep: ...                   # a kernel walk's step index, which a count of its work by emission reads
                                      # as one step; inlined, its index
class TileVisit: ...                  # a persistent kernel's tile counter, which the count reads as one tile;
                                      # inlined, its counter
class Issued: ...                     # whether a consumer's share issues its products, which the count reads as
                                      # the predicate its launch states the steps of; inlined, its value
class Activation: ...                 # an activation's region (name, gated): it ends the pass's region, and a
                                      # gated one a fusion replays as a matmul's epilogue (§1.2)
class Rare: ...                       # the verdict a kernel's rare span runs by, which a count of its work
                                      # reads as its common value; inlined, its value

Kind = Protected | Surrogate | KernelGlue | Algebra | WalkStep | TileVisit | Issued | Activation | Rare
TangentKind = Protected | KernelGlue | Algebra   # what a tangent rule is declared as (`declared_tangent`)

marked_call_p: jax.extend.core.Primitive   # a call: params call_jaxpr (a ClosedJaxpr) and kind (a Kind instance)

def marked(kind: Kind, function: Callable) -> Callable: ...   # function traced as one marked_call of its body

def declared_derivative(kind, primal, forward, backward, *, nondiff_argnums=(),
                        symbolic_zeros=False) -> Callable: ...  # a custom_vjp; symbolic_zeros as defvjp takes it
def declared_tangent(kind: TangentKind, primal, tangent, *, nondiff_argnums=(),
                     symbolic_zeros=False) -> Callable: ...     # a custom_jvp; with symbolic_zeros an operand
                                                                # no tangent reaches is a SymbolicZero in the rule
def surrogate(forward, derivative, *, nondiff_argnums=()) -> Callable: ...
    # row 3271: the value forward's exactly; derivative(primals, tangents, value) the declared output tangent,
    # linear in the tangents, so reverse mode transposes it and higher orders differentiate it
```

- A marked body is one call equation carrying its body's jaxpr and its kind, as `closed_call` carries a body, so
  it stays atomic through every transform; two sentinel equations would not, since partial evaluation splits a
  body's primal, residual and tangent parts and dead-code elimination drops an unused end. Its rules are
  registered through `jax.interpreters`' registries as `closed_call`'s are: its JVP is a marked call of the
  body's JVP, its partial evaluation splits the body into a known and an unknown marked call of the same kind
  (the residuals among the known one's outputs), its transpose is a marked call of the transposed body, and its
  batching rule a marked call of the batched body. Its lowering inlines the body, so a marked call costs nothing
  with the pass off.
- A body's forward, its tangent (`jvp`, `linearize`) and its cotangent (`jax.grad`, under `jax.checkpoint` too)
  each arrive as marked calls of their kind, as do its batched (`vmap`), sharded (`shard_map`) and checked
  (`checkify`) forms.
- The pass reads `kind` as an object (`isinstance`), never a name or a scope string, and the pass opens an
  `Algebra` span where a rewrite across its boundary lands (`dew.nn.programs.inlined`, through
  `program._opened`); every other marked call stays a call in the program the pass returns, and JAX's lowering
  of the call inlines its body, so the compiled program holds none.
- `dew.nn.precision`'s error-free transforms are `marked(Protected(), …)`, replacing the name scope the first cut
  reads.
- Every custom-derivative site declares itself through one of the three declarations, in place of a bare
  `jax.custom_vjp` or `jax.custom_jvp`. `linear_tangent` takes its caller's declared kind: `KernelGlue` at a
  kernel site, `Protected` at a numerics one (`sampling.flow`'s KL, `nn.precision`'s products), and `Algebra`
  where a derivative is written only to restructure algebra, which no site in `src/dew` is since row 11940
  (§1.3). A bare custom
  derivative in `src/dew` fails the slop check (SLOP026), so the inventory of §1.3 stays complete.
- `surrogate(forward, derivative)`: the forward runs as written and its tangent is `derivative`'s, both bodies
  `Surrogate`. No rule set holds a rule relating a `Surrogate` span to autodiff's derivative of its forward, so the
  engine optimizes inside each body and never replaces the rule.

### 6.11 The generator

The registry covers stable forms (`StableForm`, rows 9035 and 9037) and flat components (`ComponentForm`,
rows 6109 and 6110). Attention pilots cover the unscaled online step and split-KV merge, the backward's
overlapped weight and dropped anchored cotangent phases in both tile orientations, the accurate query
cotangent, the key-first weight consumer and the value-gradient tile. Recurrence pilots cover scores,
compensated prefix differences, chunk carry and reverse carry, the strict-lower solver's doubling, weighted
value application and inverse adjoint, KDA's memory-decay cotangent, and the selective scan's packed and
unpacked decay. A paired surrogate declaration checks both BF16 and FP16 rounded-operand bodies and
preserves their written higher-order rule. Other cases cover the masked softcap hook and its slope,
projected sink state, document-aware sliding visibility, GDN value pullback, KDA's strict intra-chunk band,
the selective adjoint, Mamba-SSD chunk forward and pullback, GEMM partial scaling, and FP8 and MXFP8
epilogues. Exact byte witnesses also cover the MX scale exponent, all E4M3 block-scale codes and the NVFP4
packed payload. The forward walk emits the pure weights and rescale in either layout without owning its dot;
finalization reads the walk's existing named slots. The straight-through quantizer and classifier-free
guidance have separately checked value and tangent bodies. Independent code witnesses cover the portable
saturating FP4 and FP8 encoders (signed zeros, midpoints and their adjacent words), and the standalone E8M0
decoder's 256 codes. The portable attention-cache E4M3 and E5M2 decodes check every byte, including signed
zeros, infinities where represented, and the specified signed quiet NaNs. The selective scan's readout uses
its written balanced tree over the named per-state values. The MX block read covers every E8M0 byte's
exponent, and the MXFP8 block decode's portable scale application lands each E4M3 code and each scale byte
of every draw in FP32 and BF16 with one rounding, their pairings sampled across the draws, subnormals and
signed NaNs included. The selective scan's token stage composes its per-state decay and update as the
template steps it; its backward's subnormal-step lift and one state's turn of the tangent sums are checked
as the block's loop takes them. NVFP4's block decode lands each code and each finite E4M3 scale byte of
every draw in BF16, and the recurrence skip's pullback is checked beside the gated values'. Both written and
generated components check their primitives on the CPU; an FP8 code's exact widening to FP32 is the one FP8
conversion check 2 admits. Production still uses the written bodies (row 3272).

```python
@dataclass(frozen=True)
class Generated:
    declarations: tuple[str, ...]     # the declaring module's declarations it holds, each module and name
    module: str                       # the generated module, beside the declaring one: *_derived.py
    tests: str                        # the one suite that holds every generated module (`TESTS`)
    rules: tuple[str, ...]            # the rule sets it was saturated with
    egglog: str                       # the pinned version

@dataclass(frozen=True)
class Cases:                          # where a declaration is generated and checked
    operands: tuple[tuple[jax.ShapeDtypeStruct, ...], ...]   # each case's operands, by dtype and shape
    draw: Callable[[int, tuple[jax.ShapeDtypeStruct, ...]], tuple]   # the gate's drawn and adversarial families
    seeds: int                        # the declared seeds of its check 1 site
    policies: tuple[str, ...]         # the precision policies it is generated for: "default", "accurate"
    targets: tuple[str, ...]          # the GpuTargets it is priced for

@dataclass(frozen=True)
class StableForm:                     # a numeric function of Dew's own
    function: Callable                # its math as written: the form as written and, at float64, the truth
    cases: Cases

DECLARATIONS: dict[str, StableForm | ComponentForm]

def declare(module: str, name: str, form: StableForm | ComponentForm): ...
def generate(*, check: bool = False) -> tuple[Generated, ...]: ...
```

**Template and surrogate generation (rows 3272, 6109).** A `ComponentForm` names one flat function,
its independent reference and its cases. The registry emits its traced arithmetic. Matching contiguous
primitive bindings share a helper before source is rendered, across every declaring module at once, the
helpers one generated module of their own (`dew.algebra.shared_derived`), so a declaring module splits
along its seams without writing a helper twice; every declaration therefore generates together. Geometry,
integer literals and their dtypes, and logical shift direction are static arguments; callers keep their
own layout and live results. The
generator admits the final emitted entrypoint, including its case dispatch and shared helpers, against
the written trace and independent truth. Sharing and case selection add no run-time branch to the program.

- **Templates.** A case builds an existing `derive.Reduction` or `scan.Scan` and states the tile's
  operands, static numerics flags, and target. Use the existing derivation to choose state slots and their
  order. Print value-taking components of `forms.Derived` (prepare, step, merge, finish, mapped, and
  backward where present) over a flat array signature. The wrapper restores the named state and operand
  trees. The existing initializer still owns the actual slot values, including reduction floors and
  corrected scans' identity matrices; slot metadata records their order and types. For a template with
  a product issuer, emit its pure factors and finish expressions; the template still owns the dot, tile
  schedule and accumulation callbacks. A callback that cannot be separated from its math is not a
  printable case. Declared reduction backward tiles use their own declarations; scan
  backward retains its incoming state, output cotangent and outgoing state cotangent inputs. Do not use a
  derivative of the generated forward in place of either.
- **Surrogates.** A `SurrogateBodies` entry names the forward and tangent bodies passed to
  `dew.nn.derivatives.surrogate`, their separate cases and their nondifferentiable arguments. A tangent
  component traces over primals, active tangents and the original forward value; the case key includes
  static arguments and which tangents are symbolic zeros. Generate each body against its own reference.
  The opt-in assembly uses the existing surrogate wrapper for the value dependency at higher orders and
  restores the declared output PyTree from the flat body.
  An unknown static, activity or array case still uses its written body. CPU checks hold both BF16 and
  FP16 of `dew.nn.precision.rounded_operand`: the value preserves its rounding barrier and its tangent
  remains the input tangent, including after another differentiation. Production has not switched.
- **Admission and cutover.** Use the existing `printed.source` and reject effects, unprintable
  primitives, or a changed component's state layout, output tree or placed types. Key by component, target,
  precision policy, operand shapes and dtypes, and only the declared static flags that change its program.
  Unknown cases continue through the current implementation; a named case not generated is a regeneration
  error. Stage one of the ordinary attention reduction cells from M-ET-85 first: compare two different
  tilings, an online walk and a merged walk, and all backward outputs with the trace-time and independent
  float64 references. Then run Check 1 and Check 2 at the real launch, and compare latency and memory
  against the existing template on the same device before activating it (§4). The checked-in module,
  typed case manifest and `--check` share the stable-form writer and its gate suite; no receipt means
  no replacement. Production integration of later components needs those receipts, not just a generated file.
- **Production stays written, by measurement.** The generated components run in no production program; they
  are the written math's checked twins, regenerated and held to Check 1 and Check 2 by the dev-time suite.
  On the GH200 the generated components held Check 1 and native Check 2 at their written bodies' host wall
  (M-AL-5: 62 cases, dispatch-dominated, no device-time claim), and an opt-in seam that ran them where a
  call's exact case was declared reached, in the portable Mamba selective scan
  (`dew.nn.mixers.mamba.selective_scan`), one site at a case no declaration held (M-AL-6: its decay's step
  operand at (2, 64, 1536, 1)), running no generated body: an exact-case table holds only the sizes
  declared, and a table keyed by pattern would run a body checked at other sizes, for no measured gain. The
  seam was removed (rows 3272, 6109). A template's trace-time derivation at its fixed tiles remains a cold
  process's first- step cost (9 s of a 26 s cold attention step), which these twins do not remove.

- `python -m dew.algebra.generate [--check]` traces every declared case. For a stable form it
  saturates with the dev-time sets, measures error against the declaration at float64 and selects
  by accuracy and price (`dew.algebra.error.choose`). For a component it checks the printed arithmetic
  against the traced form and its declared reference, without searching for an alternative form. The
  shared writer emits one function per declaration, keyed by policy, target and operand shapes and
  dtypes. `tests/test_algebra_generate.py` holds Check 1 and checks regeneration in both processes.
- The output is ordinary Python (`dew.algebra.printed`): each equation its primitive bound at its own
  parameters (`lax.<name>_p.bind`), so it computes bit for bit what the chosen candidate computed when it was
  measured, with a compensated form's sums through `dew.nn.precision`. Its only Algebra-package
  dependencies are `dew.algebra._generated`, which selects the checked case by shape, dtype, policy and
  target without importing the registry, rules or extractor, and the generated shared helpers. Generated modules are linted and typed
  as usual; their headers name the declarations, rule sets, receipts and egglog version. The writer
  refuses equations it cannot print as plain calls, such as a call with a custom derivative rule.
- `--check` regenerates in memory and fails where the checked-in output differs; it runs as a test
  (`generate(check=True)`) on every train, so a changed rule, chooser or declaration lands as a reviewed diff of
  generated code, with no step of the lint lane's own.
- Sampling is seeded and its families fixed, so generation is deterministic on one platform; the module
  records the platform it was measured on (armada's CPU, the one CI pins).

### 6.12 Scaled values and the convex mean

A form whose terms' factors span more than its format's range, where its value does not, is written over
**scaled values** (`dew.algebra.scaled`): a float carried as its significand in [1, 2) (zero for zero), of its
own format (float32, or float64 where a truth runs the same form, `Format`), and its int32 exponent. A product
or quotient multiplies or divides the significands (within [1, 4) or (1/2, 2)) and adds or subtracts the
exponents; a sum aligns its operands to the larger exponent by an exact power of two, at most the format's
`shift` places (float32's 64), past which the shifted operand lies inside half a unit of the sum's last place;
a value becomes a float once, at its landing (`landed`), or as the product of a float by it (`applied`), each
a chain of factors of one direction, so no intermediate leaves the normal range where the result does not.
Each value carries the bound its exponent is proven within (`Scaled.reach`), formed with it: a float32's 150, a
product's its operands' sum and two, a sum's the larger, the format's shift and its significand's bits and two;
a form past `REACH` (2^24) is refused, never emitted, so every int32 sum of two exponents it computes is exact.
A divisor's significand has a normal reciprocal, so no compiler's rewrite of a division through its reciprocal
(XLA:CPU's, openxla/xla#51148) flushes it, and (A/B)/C rewritten as A/(B C) divides by a product below 4. The
construct is values alone: no program differentiates through a scaled value. A float tangent of a scaled value
is lost wherever it leaves the format, in either reading of it: in its significand's units (`dx 2^-e`) it
overflowed where a tangent passed its primal by the format's range and flushed where it fell below, in its
value's a coefficient's tangent flushed beside the terms it cancels against (the degenerate sweep,
tests/test_algebra_scaled_edges.py, found the class at about thirty cells an operation). A law over scaled
values states its derivatives as one of its own operations whose derivative is that operation again.

The merge of finished states is its first user (`dew.algebra.means`). A finished state of a row is `(o, m, l)`:
its output, a mean over its channels, its anchor and its total there. States of disjoint walks join as

    merged((o_k, m_k, l_k)_k) = (sum_k w_k o_k / W, M, W),   w_k = l_k f_k,   W = sum_k w_k,

`M` the largest anchor of a state holding mass (of a row none holds mass in, the largest finite anchor,
`means._joined_anchor`; a landing may move it after) and `f_k = exp(s (m_k - M))` the walk's own
factor from `m_k` to it in its units
(`means.Units`), a scaled value aligned once: its base-2 exponent, the anchors' difference taken exactly and
converted in two words in the accurate form (a fold's rounded as its kernels round it; a difference past
the format whose scaled value fits is taken at half each and doubled after). In the top binade the
conversion doubles its two result words, not the input, to avoid intermediate overflow. The exponent's
nearest integer gives the power of two; its remainder in [-1/2, 1/2] through exp2 gives the significand. A
factor is held exactly above `2^-65536` and is zero at and below it (`windows.FLOOR`, a strict comparison of
its exponent's high word). The law is one **ratio of sums of
products** of its float operands (`ratios.ratio_p`, its form `ratios.Ratio`):
`sum_k o_k l_k f_k / sum_k l_k f_k`. A term is a double float at a power of two: each factor's
significand times the running product by an exact product (`two_product`), its residual carried.
The sum streams a bounded chunk of terms at a time, sharing the factors it reads within the chunk.
Terms of a window are placed at the power of two that puts the sum of their magnitudes a binade beneath
their format's largest power
(so no partial sum passes the format, and a term `2^-252` of that sum keeps its value: V4's tiny output beside
its cancelling neighbours at its own power; float64's, a truth's, at float64's), summed compensated
(`compensated`, Ogita, Rump and Oishi's Sum2), the numerator's sum divided by the denominator's with the
quotient's residual carried, and landed once. The mean is held to the hull of the outputs of positive mass
(its value alone). The merged total is the ratio of no denominator at the anchor it lands at (`merged_total`),
that anchor read off the same ratio's sum at the joined anchor, as it would land there (one sum: a sequential
rounded one lost masses the ratio keeps and landed it past the format), a walk's own finish `o = acc / l` and a
resumed state's `acc = o l` ratios of one state each.
An empty walk has a nonfinite anchor; its stored total, output and all derivative directions are ignored.
A finite anchor with zero weight still has its own derivative along that weight.
The window's working words are at least float32. A half or bfloat16 result rounds its two words
directly to its declared format, including a tail at a tie or overflow midpoint; it does not first
round the sum to float32. A subnormal static unit scale applies its power of two to the anchors before
the normalized significand participates in the difference or anchor relocation.

**The law's domain.** A merge's mass at its joined anchor lies within the format at that anchor's resolution:
where the masses' sum passes the format's largest, the anchor moves to land it (`_landing`), and an anchor's
next float is at most the move the total needs. Its one caller is attention (`attention_algebra.merged_state`,
the split walk's and the decode's merge), whose every total is a softmax denominator: a sum of factors
`exp(s (x - m)) <= 1` over its keys, at most their count, so a merge's mass is at most a sequence's length,
far inside the format at any anchor. Outside the domain (two totals of `2^127` at an anchor of `2^31`, whose
next float 256 past it flushes their mass) the merged total lands infinite, never a finite wrong mass, so a
run's finiteness checks catch it (`_in_domain`, the base review's F2); a caller whose mass could pass it
carries an exponent of its own beside the total. A ratio's numerator is in general a sum of products of sums,
`P = sum_t c_t prod_j S_tj` (`Ratio.products`, each sum a `Summed` over the states or a state at a time), over
its denominator's sum raised, `D^q`; one sum alone is the law's own forms. Its derivative is a ratio again, over
its operands and their tangents, by the products' rule and, where the denominator moves, the quotient's closed
rule, no quotient in it:

    d (P / D^q) = (dP D - q P dD) / D^(q+1),   dP = sum_t c_t sum_j dS_tj prod_(l != j) S_tl,

each term's derivative its product rule's (an exponential's `s f` times its anchor's tangent, the units' scale a
factor of its own so its powers multiply exactly), each sum formed once and unlanded (`_products_summed`: a
double float at its power of two, the products multiplied and joined so, `_times`). The work of an ordinary
product of sums is linear in their states. No quotient, nor a tangent of one, is landed apart from the
terms it cancels against (a quotient of `2^-156`, landed, lost a derivative of `-2^-66`; the merge P0's base reviews 4
and 9). Every term of it holds one tangent, so it is linear in them and its transpose is a ratio again
(`_ratio_jvp`, `_ratio_transpose`), its tangent's sum taken a state at a time, summed over the axes its operand
is broadcast along and landed once: within that sum where the form sums its terms each over its own extent
(`Ratio.over`, every other factor one along them), else its quotients' sum, `sum_c N_c / D_c`, each quotient
unlanded until the sum lands (`Ratio.across`). A derivative keeps its operands' whole domain, an operand none of
its terms reads kept where it alone spans it (`_compacted`). Every order of the law,
forward and reverse, is so one ratio, no tangent a float formed apart from its sum: terms past the format
that cancel are its value (masses along a common scaling of themselves under outputs `c +- s`, `s` 2^100: terms
2^199 apart, the derivative 0; a zero total's derivative along its total through a second merge, -1/4), the
anchor `M` reading no tangent (the mean is the same at any anchor). The ratio lowers through XLA as its value,
batches along its axis, keeps its operands' weak type and sharding, and runs eagerly as one dispatch.

**Independent moment directions.** Products in a mixed covariance derivative can hold independent
directional sums. A single active sum combines each direction with all its signed coefficients before
reducing states. When a product holds independent active sums, or a pullback subtracts an active sum from
an entrywise value, the sums hold their dyadic bins separately (`dew.algebra.bands`). Each bin accumulates
signed integer digits and becomes a significand with its power of two; a large total that needs two floating
words is normalized before joining a product. The evaluator visits the occupied bin combinations in bounded
chunks and reduces the signed products before dividing and landing. This preserves lower terms when a
stationary coefficient cancels without materializing a grid of sample pairs (row 13063).
Weighted moments exclude nonfinite observations of exactly zero weight, including their weight
directions. A finite observation at zero weight retains its one-sided weight derivative.
For a finite row with a nonzero stored subnormal weight, weighted moments keep the mass and its
weighted products unlanded in the same ratios used for their derivatives. Other rows keep their
ordinary path. The float-mass monoid requires zero or normal weights. A generic declaration may
substitute the protected weighted law only after proving that domain, not as a bitwise rewrite or
canonical recognition. A selection can prove every weight zero or normal even when its zero arm
prevents any strict positive bound.

Direct covariance returns each variable's own marginal mean, independent of the other marginal's shape
or missing observations. Its covariance term centers and differentiates only pairs that are present.

**The proof of the emitted arithmetic.** With `u = 2^-24` and `gamma_n = n u / (1 - n u)`: each term is within
`gamma_(K+5)` of its real value (a mass's three products, the total's `K - 1` sums, the correctly rounded
quotient, the product by the output and its landing); the compensated sum `S` of the terms is within `u |S| +
gamma_(K-1) sum |e_i|` of their exact sum, `e_i` its partial sums' exact errors, each within `u` of its partial
sum; landed at `2^s` and back, the terms and the sum move by an exact power of two, so the bound is the
same, `S` read at `2^s`. The power `2^s` is each output element's own, from its terms' magnitudes summed, a
binade beneath the format's largest, so no channel moves by another's; the terms it places beneath the
format's normals are summed apart at their own power and the two sums joined, so no term is read as zero for
its place beside larger ones (a least-normal output beside a pair of `+-2^127` that cancel exactly was, row
7980). An LSE-scaled combine (FlashAttention's split-KV) scales
each split by one scalar, so each channel keeps its own exponent but rounds each split's product and each
partial sum, and XLA:CPU flushes its subnormal products; the law keeps every bit it keeps. A power shared by
a row's channels, or taken from its coefficients alone, would not: at eight and sixteen equal-LSE splits, a
channel near the least normal beside one near the largest lost 20 to 30% of itself, its terms left subnormal
(tests/test_algebra_scaled.py's edge witnesses hold each channel to one rounding, jitted and as written).
The real terms' sum is the mean, within the outputs' hull, so `S` lies
within the hull widened by
`B = gamma_(K+5) sum_k s_k |o_k| + u |S| + gamma_(K-1) (K - 1) u (1 + gamma_(K+5)) sum_k s_k |o_k|` (`s_k` the
real shares), and the hull clip moves it by no more than `B`. Exactly opposite terms (equal masses, exactly
opposite outputs) round to exactly opposite floats; where the compensated sum adds no more than one other
term's error beside them (V4's three states), their errors' sum is exact and the others' sum one rounding of
itself in any order, V4's `t / 3` beside `+-L / 3` kept within `gamma_(K+5)` of itself (and, the least normal's
own place beneath the pair's, by the band summed apart: `+-2^127 (1 + 2^-23)` beside `3 2^-126` merge to
`2^-126`, tests/test_algebra_scaled_edges.py's cancelling states); where more errors meet, their plain sum
rounds, and the others' sum is held within the compensated sum's bound alone (`[2^100, 1, 2^-30, -1, -2^100,
-2^-30]` sums to `-2^-30`, the law's review of row 7980). Terms that cancel without being exactly opposite keep their residual within `B`, as
any arithmetic that rounds its terms does. Each order of the derivative is exact at its stated inputs (its
operands, its factors as formed, and the order beneath it as landed) to within `u^2` of its terms before its
one landing: so within `u |d| + gamma_n u sum |terms| / |W|` of that, plus `u |R| |dW / W|` an order where the
order beneath it is read as landed (`R`). A landing below the least normal is read as zero where XLA:CPU
flushes it, op by op: within `K 2^-126` of the bound. tests/test_algebra_scaled.py holds the
merge's review cases (V1-V8, D1-D13), jitted and op by op, forward and reverse: each finite and within its
outputs' hull, and the cases with an exact law (a finished or resumed state past the range, a cancelling
compensated sum) to it; any drawn merge finite and within its hull. tests/test_algebra_scaled_edges.py holds
each of the law's operations at its degenerate inputs (zero, minus zero, a subnormal, the least normal, the
format's largest, past its range, zero and subnormal totals, mixed scales, outputs an ulp apart, an inexact
scale's products feeding a compensated sum under a jit), value and first two derivatives, certified against
its contract (`assert_certified`), and the construct's listed operations against their truth bit for bit;
the template's check-1 cells hold them through the gate.

## 7. Bit-level forms

Design record, 2026-11-05 (theme T82). The e-graph engine derives real-valued forms; this part derives the
cheapest instruction form of a declared bit-level transform, a low-precision format's decode first, over a
GPU's integer pipes, and proves it exact on every input. Its output is a form a template takes, so nothing
about it is an estimate.

### 7.1 What it derives

- **A transform** (`BitTransform`) maps a stored word of at most 32 bits to registers, each with a mask: the
  bits its consumer reads, every other bit zero. It is GF(2)-linear, each bit read the parity of some input
  bits (`rows`), so a format's decode is one: its codes' fields placed where the consumer's multiply reads
  them (`BitTransform.placed`), the exponent's bias folded into the block scale's multiply (an E2M1 code at a
  bfloat16's mantissa's top bit and its exponent's two low bits is the code's value times 2^-126). A transform
  that is not linear is not declarable as a `BitTransform`. The nonlinear encoder search instead starts
  from a traced reference; it uses the separate solver and exhaustive encoder proofs described in §7.3
  (row 4050). Taking new rounding packs on a native route still needs that consumer's receipts.
- **Its layout** is fixed (the stored word is the input) or free: the stored word may be any invertible
  re-encoding of the input, chosen with the form. The encoder runs once where the weights are stored (Dew's
  quantization codec), the decoder each time they are read. Its `units` are the pipes its form may issue on:
  the ALU always (every LOP3's), the FMA pipe unless the consumer's own math holds it.
- **A form** (`BitForm`) is a list of instructions over the stored word, the register each output is, and the
  encoder (its bit `j` the parity of the input's bits `encoder[j]` names).

### 7.2 Vocabulary and price

- The instructions the linear search composes are those a decode needs, each GF(2)-linear (the `linear`
  ones of `BitOp`, whose other members the nonlinear references below use): a logical right shift and a left shift
  (SHF on the ALU, or IMAD.HI and IMAD.SHL, a multiply by a power of two, on the FMA pipe), a rotation (SHF's
  funnel shift, the ALU's alone), and LOP3 masking the XOR of one or two values (the mask an immediate). Every
  architecture from sm75 to sm120 issues them alike.
- **Price** (`BitForm.price`), the search's objective among a decode's forms: the busiest pipe's issues, then
  the instruction count. A consumer is to price the form it takes through `Work` (§7.4). Nsight Compute's Kernel
  Profiling Guide (its pipelines) puts logic, shifts and every integer instruction but IMAD and IMUL on the
  ALU, and IMAD and IMUL on the FMA pipe; the CUDA C++ Best Practices Guide 13 (Table 5) gives a shift, a
  bitwise operation and an integer multiply-add 64 results a clock per multiprocessor on every compute
  capability from 7.5 to 12.1. A decoder's words are many and independent, so throughput prices it, not its
  chain's latency, and a shift goes on whichever pipe balances the two. A form is checked against measured
  kernels where a consumer takes it, never against instruction counts alone (§7.4).

### 7.3 Search and proof

- **Search** (`synthesized`): one LOP3 per output register, `mask & (u ^ v)` or `mask & u`, over the stored
  word, at most one right shift or rotation of it by any amount, and up to `lefts` left shifts of it or of
  that, each by at most `reach` places; a register may read an earlier one, and a fixed layout's mask leaves
  out the bits its transform holds zero. Shapes (which shifts) are walked in increasing price,
  so the first form found is the cheapest the vocabulary holds, within the search's shape (one LOP3 an
  output, one right move at most, left shifts and reach bounded as stated). A free layout's registers need only be
  independent over GF(2) (an invertible read), checked row by row as each register is chosen, after a
  necessary count (each register's bit a parity of the sources' bits at its place) rejects most shift sets
  before any; a fixed layout's must equal the transform's rows. Every shift must be read, else a cheaper
  shape reads the same. The encoder is the form's map inverted, after the transform.
- **Proof** (`proven`): every instruction is GF(2)-linear, so a form and its encoder are linear maps, and two
  linear maps that agree on each basis word agree on all 2^width; a word of 16 bits or fewer is checked on
  every word besides. A fixed layout's encoder must be the identity: its form reads the input as stored. A
  form not proven is never returned, and a checked-in form is proven again by its consumer's tests. That
  proof replaces the sampled checks a real-valued form gets.
- The fp4 challenge, the evidence for the technique, searched this space in C: its NVFP4 decode into
  bfloat16 pairs takes 4 LOP3 + 1 SHF + 3 IMAD.SHL against the 7 + 2 before, bit-identical, +0.4% end to end.
  The search here re-derives it from the decode's declaration (2026-11-05, one armada core): at left shifts of
  up to 31 places it walks every shape of four issues on the busiest pipe and finds none, then returns a form
  of the challenge's price, a rotation by 6, shifts by 2 and 6 and the rotation's by 2 and four masked XORs,
  in 27 seconds (left shifts to 6 places: 2.3 seconds, the test's). No form without a right-moving shift
  exists within three left shifts.
- **Transforms that are not linear** (row 4050): an encode's rounding and saturation is no GF(2)-linear map,
  so its form takes the integer pipes' arithmetic beside the linear instructions (`BitOp`'s others: LOP3 of
  any table, IADD3, IMAD, minima and maxima, an arithmetic shift, shifts by a value, a compare and a select,
  PRMT's literal byte selection), each with its PTX (`_written`). Its reference is a jax.numpy function of
  uint32 words (`encoded`: fp32 to e4m3, e5m2 or e2m1, round to nearest even, saturated finite, a NaN as
  its format's NaN code, and e2m1, which has none, as its largest finite code of the NaN's sign), proven
  exhaustively over every fp32 word against ml_dtypes' cast. Its form is found at
  development time by `tools/superoptimize_bits.py` (Z3 its dependency, not Dew's): the reference's jaxpr
  traced into the vocabulary (a shift by a value a logical one: an arithmetic one by a value is refused), then
  each window of up to three steps that only its last step leaves and that reads at most three values from
  outside it replaced by a cheaper program of one or two, its operations, operands, immediates and tables unknowns, by
  counterexample-guided synthesis, a replacement taken only where Z3 proves it equal on every value of the
  window's inputs. For the three encodes it finds the same program, 41 issues to 37 (`x != 0` as
  `min(x, 1)`, two adds as one IADD3, a select and a mask as one), its constants the minifloat's:
  `encode_form`, proven against `encoded` on every fp32 word by its test, and its E4M3 and E5M2 PTX, inline
  in the quantize epilogue compiled on an H100 and an A100, `encoded` bit for bit (tests/test_gpu_gemm.py's
  encode cells). Windows of four steps into three found nothing further (2026-11-06, one round within
  its bounds). Whether its PTX beats the compiler's lowering of `encoded` is its consumer's measurement
  (sm80's FP8 and FP4 epilogue, row 3733).
- **Decodes searched** (2026-11-06, the tool's `e4m3-decode-*`, `e5m2-decode-*` and `e8m0` references): an FP8
  word's four codes into two bfloat16 pairs in their natural byte order take 13 steps a register (11 issues on
  the ALU, two IMADs placing two fields in one multiply), from a seed of 15 or 16; the free layout's linear
  form takes 2 a register (the linear search, a shift and a masked XOR), so a consumer of FP8 weights would
  store them in its free layout once (`BitForm.encoded` where it packs them), as NVFP4's does, and no natural-
  order form is checked in. MX's E8M0 scale has an exact seven-instruction form (row 9040), including
  the 2^-127 and NaN endpoints. It is a standalone decode, not the production MX path: the exact
  portable `formats.MxFp8` decoder applies the stored exponent to each code before rounding to
  the destination format. A free-layout FP8 weight decoder is not served by sm80's W8A8 GEMM yet
  (row 8548); the sm80 attention-cache path is separate (row 8549).
- **Not in the linear search**: PRMT and LOP3's other tables as a register's combiner. A register's LOP3
  must zero its other bits, and a three-way XOR with a mask takes four operands, which LOP3 does not; a
  byte selection adds nothing a free layout's encoder does not, and a fixed layout's byte moves are the
  non-linear vocabulary's (the e4m3 and e5m2 decodes in their natural byte order need three classes of bits
  in a half, which one LOP3 under one mask does not separate).

### 7.4 Interface with the GEMM template (its first consumer, row 3733)

Agreed with the GEMM template's owner (2026-11-03):

- A declaration names the fragment layout the family's MMA reads, which the family bundle supplies: on sm90
  the wgmma A-operand fragment, the weight taken as A and swapped onto M at decode shapes so the decoder writes
  straight into it; on sm100 the tcgen05 and tensor-memory layouts. A thread's input is the packed words it
  loads: a 32-bit word holds 8 E2M1 codes. A declaration names it for each consumer by the consumer's name,
  the MMA that issues its registers (`BitTransform.fragments`: `NVFP4_BFLOAT16`'s `{"wgmma": "wgmma"}`, which
  the packed GEMM reads as `packed.CONSUMER`, whatever family feeds it), a missing entry refused; a new
  consumer's fragment is a new entry, no second declaration.
- Block scales (NVFP4's 1×16, MX's 1×32) are a separate transform of a fixed layout, which feeds the
  template's promotion and epilogue: a form may re-encode the codes, never the scales. NVFP4's E4M3 scale is
  `bits.E4M3_SCALE`, its fields placed at a float32's own (the code's value times 2^-120,
  `E4M3_SCALE_OWED`), its form `E4M3_SCALE_FORM` (the search's: one right and two left shifts and a masked
  XOR), restored by the one integer rule an NVFP4 code's restore shares (`dew.nn.float_bits.raised_exactly`,
  the owed 2^120 from its bits: a subnormal scale as its mantissa's integer times 2^-9, never through a
  flushing lane), `scales_decoded` the
  two together, the format's integer decode
  (`bits.decoded`) on every code.
- Each decode a template takes is declared and checked in once, in `dew.algebra.bits`, the one source the
  engine's and the consumer's tests prove: `NVFP4_BFLOAT16`, eight E2M1 codes of a word in their natural order
  (code `i` at bits `4i`, a byte's low nibble the earlier element) into four bfloat16 pairs, each the code's
  value times 2^-126, and its form `NVFP4_BFLOAT16_FORM`, the search's at shifts of up to 6 places. The codec
  stores the codes in the form's layout once, where it packs them (`bits.packed` applies the form's encoder to
  an e2m1 word, `BitForm.encoded` a naturally packed word's), so a consumer receives stored words and never
  encodes again; its portable path reads a word tile `[r, c]` back as `[r, 8c]` elements in depth order
  (`BitForm.values`). The scaled codec a GEMM takes is declared beside the form: `nvfp4_quantized(x)` gives a
  tile's stored words, its block scales (e4m3, one for each sixteen along the depth) and its tensor scale, and
  `nvfp4_decoded(words, scales)` the tile in bfloat16, each value its code times its block scale over
  `NVFP4_OWED` (2^8), exactly: the code is restored to float32 from the form's decode (the code times 2^-126)
  by integer exponent arithmetic, multiplied by the block scale over 2^8 in float32 and narrowed to bfloat16,
  every such product within its range, and the epilogue's fp32 scale takes the owed factor with the tensor
  scale. An E2M1 subnormal (±0.5) decodes to a bfloat16 subnormal, so the portable path scales it in integer
  exponent arithmetic, never through a lane that flushes subnormals.
- The consumer records the form it takes: its encoder and the encoder's version (`BitForm.version`, a digest
  of its encoder, in the checkpoint, a load refusing words of another), the decoder's live registers per thread (which `resources.py` prices before a tile is admitted)
  and its issues by pipe (`BitForm.issues`). `BitForm.work` counts ALU operations and FMA-pipe integer
  multiply-adds separately (row 5386). The consumer's tests prove the form again.
- A form has two emitters, both reading one declaration of each step (`BitStep`). `BitForm.traced` computes
  its registers in `jax.numpy`, by the evaluator `proven` checks (`bits._run`), which a compiled kernel lowers
  as the interpreter runs it. `BitForm.ptx_registers()` writes every output register as one PTX block over
  the stored word (`$N`, N the outputs) into `$0` to `$N-1`, each step as its pipe's instruction (`shr`,
  `shl` and `shf` on the ALU, `mul.lo` and `mul.hi` by a power of two on the FMA pipe, `lop3` for a mask),
  for a kernel's inline assembly of several results (`inline_forms.registers`); each step is its emitter's
  (`bits._written`). The form's tests compile the block through ptxas for sm80 and sm90; what it computes
  on a GPU is held where a kernel consumes it, the epilogue's packing. PTX fixes the arithmetic, not the
  SASS: ptxas chooses the instructions, which the consumer's compile report shows.
- The NVFP4 packed GEMM's mainloop decodes at its matrix-operand hook (row 3621) by `traced`, compiled and
  interpreted (row 3733): the inline PTX ran slower on both GPUs measured, output bits equal (1.138x at 64
  rows and 1.069x at 4096 of a Llama-3-8B up projection on a GH200, M-FS-88; 1.006-1.037x on an A100,
  M-EM-17). A compiled epilogue's packing encodes by the PTX (`gemm.quantized.encode_tile`, row 8547).
- Scope: NVFP4 and MXFP4 on sm90 and sm80; FP8 on sm80, which has no FP8 MMA; FP8 and FP4 packing in the
  epilogue. FP8 on sm90 needs no decode: wgmma multiplies E4M3 and E5M2 from shared memory.
- A form is taken only where it is bit-identical over its whole domain and timed no slower on the real GEMM.

### 7.5 Prior art

- Massalin's superoptimizer (ASPLOS 1987): exhaustive search over short instruction sequences, which this
  generalises.
- STOKE (Schkufza, Sharma and Aiken, "Stochastic Superoptimization", ASPLOS 2013): long sequences explored by
  MCMC and verified by a solver; forms this short are found exhaustively, their optimum included.
- Souper (Sasnauskas et al., arXiv 1711.04422): LLVM IR rewrites synthesized with SMT, on IR rather than target
  instructions, with no layout freedom.
- Rosette (Torlak and Bodik, Onward! 2013 and PLDI 2014): bit-vector synthesis by symbolic evaluation into
  SMT, the kind of query a non-linear transform's search would make.
- New here: the search is joint with a free invertible re-encoding of the stored word, which none of the above
  search, and it is priced per pipe for a GPU's ALU and FMA.
