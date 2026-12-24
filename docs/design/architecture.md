# Dew's architecture

Design record. Besides explaining how Dew works, this page owns the cross-cutting code boundaries, in its [shared contracts](#shared-contracts). [Training](training.md), [data](data.md) and [post-training](post-training.md) own their topic contracts, [algebraic optimization](algebra.md) and [kernel templates](kernel-templates.md) the two engines described here, and [testing](testing.md) behavioral qualification. The [roadmap](../roadmap.md) lists work still to complete or qualify.

This page follows one training run through Dew: the model and data you write, the step Dew builds from it, the point where that step is compiled, the rewrite Dew applies to its math, the kernel each operation runs, and how those kernels become machine code and run. Most of it is about the two parts that are Dew's own: the algebra engine, which rewrites a program's math into a cheaper equal form, and the kernels, which Dew's templates and [Rime](https://rime.dewml.dev) generate from the device's facts. Rime is a GPU tensor compiler in Rust. Dew runs its e-graph, its price model and a growing set of its kernels.

This page describes Dew's code as it stands. Parts the specs plan and the code does not have yet say so where they come up, and where the code and the specs disagree, the page follows the code and says so.

![One training run, top to bottom. Teal marks the algebra pass and the templates, this page's subject; the trainer and the run config are Dew's too.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/architecture-flow.svg)

*Figure 1. One training run, top to bottom. Teal marks the algebra pass and the templates, this page's subject; the trainer and the run config are Dew's too.*

## The user's view

You write a plain Flax model, give it data, and train it from a Python script or a notebook. Here is a whole run: a one-layer model fitting a line.

```python
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew import Trainer
from dew.data import Memory
from dew.objectives.base import Aux, Objective

x = np.linspace(-1, 1, 32, dtype=np.float32).reshape(32, 1)
y = 2 * x + 1
data = Memory({"x": x, "y": y}).shuffle(seed=0).repeat().batch(32)
```

```python
class Regression(Objective):
    def __init__(self, model):
        self.model = model

    def init(self, key, variables=None):
        sample = jnp.zeros((1, 1), dtype=jnp.float32)
        return self.model.init(key, sample)

    def loss(self, variables, batch, step):
        prediction = self.model.apply(variables, batch["x"])
        errors = (prediction - batch["y"]) ** 2
        loss = self.row_mean(errors, batch)
        mse, _ = loss.mean()
        return loss, Aux(metrics={"mse": mse})


model = nn.Dense(features=1)
objective = Regression(model)
```

```python
trainer = Trainer(objective, optax.sgd(learning_rate=0.1),
                  key=jax.random.key(0))
state = trainer.fit(data, steps=100, log_every=50)
```

A model is any Flax module. An objective connects it to the trainer: `init` makes the variables and `loss` returns the quantity to minimize. Dew ships objectives for the common jobs, such as `LMObjective` (with its SFT path on chat data), `DiffusionObjective`, `DPOObjective` and `GRPOObjective`, so most runs write none. The data is any Dew `Dataset`: in memory as here, or files, Hugging Face or TFDS, read through Grain. `Trainer` takes the objective, an Optax optimizer and a key; `fit` places the variables on the device mesh, compiles one training step and runs it. Inside, one step is one `Transaction`: `jax.vjp` of the objective's loss, then the optimizer's update and the EMA. The step is compiled the first time `fit` sees each batch shape, and every step after that calls the executable directly, once per micro-batch.

The same run can come from a config. A `RunConfig` records the model by its import path and fields, the objective, the optimizer and the trainer's settings, in a `run.json` or a Python file whose `run()` returns it. `dew train run.json` runs it as recorded; a run changes in its file or its record (`RunConfig.override` sets a field by its dotted path). The command holds the XLA flags the run needs, re-executing the process if they change; `RunConfig.run` turns on the persistent compilation cache, builds the model and the objective around it, and constructs the same `Trainer`. Both paths then meet in `Trainer.fit`, and from there the step is compiled at the same point and takes the same algebra pass.

Which kernels run depends on the model, not on the path. Dew picks its templates inside its own layers: `dew.nn.dense.Dense` and `DenseGeneral` send their product to the GEMM template (`nn/dense.py`), and Dew's attention, mixer and recurrence modules send theirs to the attention and recurrence templates. Nothing intercepts Flax's own ops, so a plain `flax.linen.Dense`, like the quickstart's, runs through XLA. A plain Flax model with any data gets the trainer, the pass and XLA; a model built from `dew.nn` layers gets the template kernels too.

Nothing in the user's code refers to kernels or the algebra engine. A model built from Dew's layers asks for attention, a projection or a norm through them, and which kernel runs, and in what algebraic form, is decided below that line. The few user-facing options that reach it are a run's precision (`trainer.precision` in its config: fast or accurate numerics), its kernel choices (`diagnostics.kernels`, the selectors' own by default) and the opt-in kernel tuner, `tune_kernels`, which is off by default.

*Where it lives: `dew.Trainer` (`fit`, `_training_loop`, `_compiled_for`, `compile`), `dew.objectives`, `dew.data`, `dew.training.transaction`; the config path in `dew.config.RunConfig` (`run`, `build_run`, `train`) and `dew._cli.main`. The [quickstart](../getting-started.md) walks through a first run step by step.*

## The compile point

Dew compiles its programs at one seam. Every program is an `OuterProgram`, whose `_jitted` jits `algebra.rewritten(function)`, so the algebra pass sits on that seam. The resident training step is one: `dew.training._candidates.step_program` returns `owned_program(step, in_shardings=…, out_shardings=…, donate_argnums=0)`. So are a host-master step's phases, an evaluation, a load, a sampler, a serving step and an RL rollout. A lint rule (SLOP025) keeps it that way: the one other jit in the library, `dew.nn.nested`, only marks a sub-program inside an enclosing trace and compiles nothing at the top level.

- `options.program(function, *models, step=None, **jit_arguments)`: The process-wide factory: one `OuterProgram` per function, compiler options and jit arguments, cached, so every call with the same inputs reuses it. Its compiler options come from the models it runs (`compiler_options`) and, for part of a training step, the step's own.
- `owned_program(...)`: The same program, kept by no cache of Dew's. A closure or bound method that a run makes, such as the training step, its placement's programs or its host phases, takes this form, because a process-wide cache would keep the trainer it closes over alive for good.
- `OuterProgram`: A jitted function whose compiles all go through the kernel report (`compiling.compiled`). When a launch's kernel spills registers, the report refuses that config and relowers the program once, traced afresh past JAX's trace cache, so the derivation takes its next config. Where the derivation has no next config, the compile raises (`Exhausted`), naming the kernels that spill; a replacement that spills too is recorded, not retried. It keys its executables the way jit does: static arguments, the others' structure, shapes, dtypes and placements, and JAX's trace context.

The order of events for a training step is:

1. The program's `jax.jit` traces the step. The traced function is `algebra.rewritten(step)`, which binds static arguments as jit does, calls `jax.make_jaxpr` on the step, and so produces a `ClosedJaxpr`. Autodiff runs during tracing, so this jaxpr already holds the backward pass.
2. The algebra pass rewrites that jaxpr (next section), and the result is evaluated with `eval_jaxpr` inside the outer trace. The outer jit sees the rewritten program as its body, with the same inputs, outputs and output tree.
3. The outer jit lowers to StableHLO. Each Pallas kernel appears there as a custom call.
4. The planner compiles candidate steps: one per split and rematerialization rung, each lowered and compiled under the step's XLA options (`step_compiler_options`). It keeps one that fits in memory. Compiling goes through `compiling.compiled`, which reads each Mosaic kernel's binary from the executable and relowers once on a spill.
5. The persistent compilation cache, on by default, saves XLA's work across runs. It also keeps each program a server, scorer or generation task traced, as JAX exports it (`jax.export`), with the facts its trace read (`dew.nn.kernels.restarts`), so one that restarts traces and rewrites nothing it ran before. A training run keeps its step there too, compiled (`dew.training.kept_steps`): started again or resumed, it runs that step and traces none. Its other programs still trace on every start, and read their executables from the cache. A step compiled ahead of a run (`compile_ahead`) is taken the same way where its key matches, and traced and checked against the run's own program where it does not.

### The algebra pass

Autodiff and plain code produce correct math, but not always cheap math. The spec's example is a unit norm's backward: a norm of norms makes its reductions wait on each other, so the backward reads each row several times, while three algebraic laws make every reduction independent, so they can all run in one pass. Dew holds every equal form of a region in an e-graph, applies declared rules until no new form appears, and extracts the cheapest one. The e-graph is Rime's (`rime-algebra`, in the `rime` wheel that `pyproject.toml` pins). Dew writes each region's terms and facts out once, and the saturation, the pricing and the extraction all run in Rust.

![The compile-time pass. It runs while jax.jit traces, on the jaxpr, before anything is lowered. Its price comes from Dew's own model of the device.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/architecture-pass.svg)

*Figure 2. The compile-time pass. It runs while `jax.jit` traces, on the jaxpr, before anything is lowered. Its price comes from Dew's own model of the device.*

**Terms.** Each equation the language covers becomes a term: binary and unary arithmetic, comparisons, reductions, layout operations, casts, three-way select and two-operand `dot_general`, each named in `dew.algebra.terms` ([algebra §6.2](algebra.md#62-terms)). Everything else becomes an opaque leaf the rules never touch: Pallas kernels, collectives, sharding constraints, random numbers, callbacks, effects, and anything inside a protected name scope, such as the error-free transforms of `dew.nn.precision`. Those transforms exist to keep a rounding residual, and reassociation would cancel exactly that residual.

**Windows.** The pass does not saturate a whole program. It finds heads where a rule can lower the price: a sum of two reductions, products or contractions of one kind, a reduction of a product, or a scaled contraction. Each head takes two levels of its producers, because no rule's left side is deeper than three. Windows that share equations merge, up to 64 equations, which bounds each region's work however long the program's chains are. Each cluster is saturated in an e-graph of its own; where two clusters share an equation, a value both yield takes the first cluster's form. The rest of the jaxpr stays as traced.

**Rules.** Three sets run at compile time. `identities` rounds exactly; today it holds only the commutativity of add and multiply. `linear` reorders rounding. Its rules factor `a·x + a·y` into `a·(x + y)`, join two contractions that share an operand into one contraction of the summed others, move a power-of-two scale onto either operand of a contraction, take a broadcast factor out of a sum, take a row or column scale (a dequantization's) out of a matrix product, and take a positive scalar out of a maximum or a minimum ([algebra §6.4](algebra.md#64-rules)). `joined` also reorders: it turns two sums along one axis into one sum of their terms. Every rule applies wherever the pass's cost model prices its rewrite cheaper, with no condition on XLA: where XLA would make the same rewrite the result is the same, and the pass's fire on floats where XLA's are held to integers, powers of two or fast math. `identities` only aids saturation (`Rules.aid`). A third set, `stable` (log1p, expm1, the log-sum-exp rearrangement), is registered for dev time only. A set is admitted by its rounding class: `exact` always, `reorders` under default numerics, never under accurate numerics.

**Range facts.** Each term carries a magnitude bound as an integer exponent e, meaning |value| ≤ 2^e (`terms.Magnitude`). A sum's exponent is one more than its larger term's, a product's is the sum of its factors', a contraction's adds the ceiling of log2 of its length, and `exp` is bounded only where its input's exponent is at most 6, at one power above its exact bound for XLA's rounding. Every bound is its output dtype's too: a boolean's at most 1, an integer's within its dtype's range and at it where an unsigned result wraps or a bitwise operation makes it; a conversion keeps a value at most 0 only where it keeps every such value's sign. A generated check (`tests/test_algebra_bounds.py`) proves each integer claim at every width, exhaustively at 8 bits and at the box's corners and critical points above, and checks each float claim differentially at its bound's edges. A reordering may fire only if every new intermediate's bound stays under a bound the program reaches as a number: one over its constants and declared ranges alone, with no unbounded operand in it, and at most the narrowest float's largest power of two. A bound over an unbounded operand bounds nothing, as the program's value may sit far below it while a new intermediate overflows, so a reordering whose new intermediate sums unbounded operands is refused. That keeps `0.5·x + 0.5·y` at `x = y = 3e38` as it is, where `0.5·(x + y)` would overflow; the tests hold each reordering rule finite wherever the program is.

**Saturation.** Each round runs each admitted set once, with the shape facts before each set and once more after, until nothing changes or a limit is hit. The limits come from the region's size, never from the clock: a budget of 64 nodes per equation, checked between rounds (so a round can pass it), and 4 rounds per level of the region's longest chain. A region that hits a limit keeps the cheapest form found so far, and the report says so. Because the limits come from the input, the same jaxpr gives the same program in any process. Multi-controller JAX needs that, since every process must compile the same program.

**Extraction and splicing.** Rime picks each root's form under the device's prices, counting a shared value once, and checks the chosen form's types and its lack of cycles before it returns it. The pass prices each region before and after saturating, and splices the region's new forms only if the region as a whole is cheaper (`cost.cheaper`). No rewrite is left to XLA's cost analysis: the pass's cost model decides each. Each picked form is traced back into JAX primitives with their original parameters, checked for shape and dtype, and put in place of the equation that produced the old value. Each program's rewrites (the regions, prices before and after, the sets that fired and whether a limit stopped saturation) join the kernel report.

**The switch.** `dew.algebra.passes(on, target)` sets `dew._cache.ALGEBRA`, a JAX user context that is on by default. Because it lives in JAX's trace context, any program held under one setting retraces under another. The run's numerics reach the pass: under accurate numerics only the exact sets are admitted, and since those only aid saturation, the pass then leaves the program as it is. The accuracy gate runs its reference arm and float64 truth with the pass off and the candidate with it on ([accuracy](#accuracy)).

*Where it lives: `dew.nn.kernels.options` (`program`, `owned_program`, `OuterProgram`), `dew.training._candidates.step_program`, `dew.training.transaction.Transaction.step`, `dew.algebra.program` (`rewritten`, `rewrite`, `_windowed`, `_region`, `_splices`), `dew.algebra.terms`, `dew.algebra.rules`, `dew.algebra.cost`, `dew._cache.ALGEBRA`.*

## Kernel routing

When one of Dew's layers calls an operation, a selector decides which kernel runs, while the program traces, from static facts alone: each operation is an `Op`, a list of kernels in order, and a kernel takes a call only if all of its requirements hold. Nothing is timed or ranked at runtime. An op's order can hold Dew's template, a Rime kernel, a vendor's kernel and XLA. Where Rime has a kernel for an op, its planner says from the call's shape and dtypes whether it takes the call, and the op's template or XLA takes the rest. Which kernel takes which call, on which device, and what each route is held to are [kernel-templates.md](kernel-templates.md)'s to say, with its coverage tables (Appendices A to C); this page keeps no list of them.

*Where it lives: `dew.nn.kernels.selection` (`Op`, `Kernel`, `select`), `dew.nn.kernels.generation` (`architecture`, `route`, `chosen`), `dew.nn.attention_kernels` (`ATTENTION`, `DECLARED`), `templates/attention_route.py`, `grouped_matmul.GROUPED`, `recurrence_chunk` (`GATED_DELTA`, `SCAN`, `SELECTIVE`), `norm_swiglu`.*

## The template engine

A template is one algorithm, written once, that generates the kernel for the device it runs on. Dew has three: attention, linear recurrence and GEMM. The spec's long-term goal is a whole forward and backward pass as one persistent kernel generated from the device's facts. That fixes two things about the templates: each derives its one kernel from facts, with no lookup tables and no sweeps, and each keeps its operands, outputs and resources explicit, so a later scheduler can place them.

![A template's layers. By design a lower layer holds no decision an upper one owns: a mainloop never masks, applies a hook, narrows a dtype or does softmax math, and the algebra never issues a product or knows its GPU. The recurrence mainloop does not meet that yet: it still splits products, casts and adds the skip term itself.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/architecture-template.svg)

*Figure 3. A template's layers. By design a lower layer holds no decision an upper one owns: a mainloop never masks, applies a hook, narrows a dtype or does softmax math, and the algebra never issues a product or knows its GPU. The recurrence mainloop does not meet that yet: it still splits products, casts and adds the skip term itself.*

### The algebra interface

The math of a template lives once, as named pure functions on tile values. For attention, the state carried along the keys is a `Partial`: the running maximum, the running denominator and the accumulator. `empty` gives the identity state, `plain_step` folds in one tile of scores and values, `merge` combines two partial states from a split walk, and `finish` returns the output, the maximum and the denominator. The spec calls these four `init`, `step`, `merge` and `finish`, and that is the shape the derived forms take ([derived forms](#derived-forms)). Rounding points are algebra too: where values narrow to the operand dtype, and the dtype of every saved residual. The hand-written recurrence algebra has no such protocol yet. Its tile functions (`intra`, `carried`) take an `issue` callable that the mainloop supplies.

### Mainloops, toolkit and bundles

Everything that differs by GPU architecture lives once, in the shared Mosaic toolkit, as one `Family` per instruction family. A family is an `Issuer` composed with a `Transport`. The issuer owns the matrix instructions, their waits, where accumulators live and the register facts. The transport owns loading and the pipeline: the roles and their register budgets, the walk that streams each operand's blocks through rings, persistent loops, loads, stores and the fix-up of split tiles. A mainloop holds only the order of its bundle's steps around the algebra. A template has one mainloop for every family whose overlap structure is the same, and a separate thin one only where it differs.

The bundles are `templates/bundles.py`'s, each naming the roles, the loads and the accumulator home it composes for one family and overlap structure. Which families a template's program runs on is read from their capabilities (attention's Mosaic program takes every family that issues its products in its consumers, `Family.issues_in_consumers`, mma.sync and the TPU's among them), never from a list kept here; the one-template, thin-mainloop rule they serve is [kernel-templates.md](kernel-templates.md)'s.

### Configs from device facts

Each template is a `Template`, Dew's launch protocol: its `derived(call, target)` returns the one config for the call from the device's facts, or None, and None refuses the call with its reason. What is legal, where the facts come from and how a compiled kernel is held to its derived config are [kernel-templates.md](kernel-templates.md)'s.

*Where it lives: `templates/base.py` (`Template`), `templates/mosaic.py` (`Transport`, `Family`, `kernel`, `dependent`), `templates/issuer.py` (`Issuer`, `Product`), `mosaic_sm80.py`, `mosaic_sm90.py`, `mosaic_sm100.py`, `bundles.py`, `resources.py`, `dew._rime.facts`, `attention_algebra.py`, `attention_mosaic.py`, `templates/recurrence/`, `templates/gemm/`, `generation.py` (`GpuTarget`, `Architecture`).*

## Derived forms

A template's algebra is derived from a declaration of what the operation computes, by the same e-graph engine as the algebra pass, and both uses of the engine price their candidates in one cost vocabulary. The declarations, the derivation, what is bound and what is still written by hand, and the cost model are [algebra.md](algebra.md)'s (§6.9 Derived template forms; §1.6 and §6.5, cost).

*Where it lives: `dew.algebra.derive` (`Reduction`, `derive`), `dew.algebra.scan` (`Scan`, `derive_scan`),
`dew.algebra.carry`, `dew.algebra.forms` (`Derived`, `derived`), `dew.algebra.cost` (`work`, `fused`,
`walk`), `dew._rime.facts` (`Work`, `walked`), `attention_algebra` (`declaration`, `plain_step`),
`recurrence_chunk.xla_mainloop`.*

## Lowering to machine code

A Dew template kernel goes through these stages, top to bottom:

1. **Pallas.** The template builds its kernel with `mosaic.kernel`, which calls JAX's `plgpu.kernel` under warpgroup lowering semantics, with the minimum resident blocks per multiprocessor and a kernel name the report can find. The body is wrapped for dependent launch ([runtime](#runtime)).
2. **Mosaic GPU.** Pallas lowers the kernel to the Mosaic GPU MLIR dialect. A kernel that uses the grid-dependency primitives carries the PDL effect, and the launch is marked for it. The serialized module and its hash go into the program as a custom call, `mosaic_gpu_v2`.
3. **Dew's JAX.** Dew runs JAX from its fork (AshishKumar4/jax), published on pypi.dewml.dev, with Dew's builds of jaxlib and of its CUDA and PJRT plugins, for the platforms [installation](../installation.md#dews-jax-build) lists. `pyproject.toml` and `constraints.txt` pin them, and the fork's release branch holds its fixes, one commit a family, each kept until upstream JAX carries it. Most are Mosaic GPU fixes the templates need: barriers at explicit parity, TF32 mma.sync, scoped atomics and fences and `griddepcontrol` through NVVM, the pre-Hopper pipeline's barrier placement, minimum blocks per multiprocessor, WGMMA descriptors formed at their instructions, TMA coordinates ptxas cannot fold, the MMA accumulator relaid out as the next product's operand on sm80.
4. **PTX, then ptxas, in the PJRT plugin.** The PJRT plugin (`xla_cuda_plugin.so`) links the Mosaic GPU custom call. When XLA builds the executable, the call's instantiate stage runs the Mosaic passes down to NVVM and PTX, then compiles the PTX with ptxas through XLA's compilation provider: in process where the build has the ptxas library, otherwise as the ptxas binary. The fork's patch that turns nvJitLink off sits in Dew's PJRT plugin, so this compile is whole-program and ptxas honours `setmaxnreg`, where a relocatable compile ignored it. The result is cached per kernel hash.
5. **The cubin in XLA's executable.** The custom call keeps the cubin. It loads it with `cuModuleLoadData` before the first execution and launches it with `cuLaunchKernelEx`, with the cluster shape and programmatic stream serialization as launch attributes.

Dew then reads the cubin back. The kernel report walks the compiled executable's thunks and parses each Mosaic launch's ELF `.nv.info` section for its register count and stack frame. This is how a spill is caught and a config refused, on the compile path, before the step ever runs. The same lowering can target a GPU that is not attached: `generation.gpu_mesh` lowers Mosaic kernels for a named sm target through an abstract device, which the compile-only gate and ahead-of-time compiles use.

A Rime kernel takes another route. Dew writes the operation as a `rime.*` StableHLO composite (`dew._rime.composites`), whose body is the same computation in plain JAX. On an NVIDIA GPU under Linux x86-64, XLA hands each composite to the compiler library in the `rime` wheel (`librime_xla.so`), which emits its PTX and launches it as a native kernel of the executable. On a CPU, a TPU or a call Rime declines, XLA compiles the composite's body instead, so a program gives the same result on every platform.

The other kernel paths are shorter. A Pallas-Triton kernel goes through XLA's Triton to a cubin inside the PJRT plugin; Dew routes to it where it measures faster. FlashAttention 2 and 3 and CUTLASS's grouped GEMMs are compiled ahead of time into Dew-built wheels and called through `jax.ffi.ffi_call`. cuBLAS and cuDNN are reached through XLA and JAX.

*Where it lives: `templates/mosaic.py` (`kernel`, `compiler_params`), `templates/report.py` (`compiled`, `binaries`), `pyproject.toml` and `constraints.txt` (the pins), the fork's release branch (its fixes); in the fork, `jaxlib/mosaic/gpu/custom_call.cc` and `target.cc`, and `jax_plugins/cuda/BUILD.bazel`.*

## Runtime

A resident training step, the default, is one XLA executable. Kernels are custom calls inside it, so one kernel hands off to the next on the device, with no trip to the host, and the trainer calls the executable directly, once per micro-batch part. A host-master step instead runs its compiled phases from a Python loop. Importing Dew before JAX initializes its backend supplies four XLA flags the run has not set itself: `--xla_allow_excess_precision=false`, so XLA keeps the roundings the program states, `--xla_cpu_experimental_ynn_fusion_type=-individual_dot`, so a CPU's single dot products sum as XLA's own dot does, and on CUDA, allocator spatial partitioning off and IEEE-rounded fp32 division in PTX. An import after the backend is up changes nothing.

### Dependent launches

On sm90 and later (sm90, sm100, sm103, sm120), every Mosaic launch is a programmatic dependent launch. `mosaic.dependent` wraps the kernel body so that it calls `griddepcontrol.wait` before touching any memory, so it is ordered against the launch before it exactly as without the feature. Once its work is done, it calls `griddepcontrol.launch_dependents`, which lets the next launch start its setup while this launch's last programs finish; whether they overlap is up to CUDA's scheduler and the free resources. The trigger sits at the end of the work, not at entry. On an H100's recurrence launches, a trigger at entry let the next launch's programs take multiprocessors this launch's later waves needed, and measured 0.6 to 1.0% slower than no dependent launch at all. CUTLASS triggers after its mainloop for the same reason. There is no switch. The wrapper passes the body through unchanged on sm80 to sm89, on TPUs and when interpreted. Triton and XLA launches do not overlap this way.

### Profiling

`dew profile run.json` runs a run's step for 20 warmup steps, captures 10 with XProf (through `dew.Profiler` over `jax.profiler`) and writes a `ProfileReport` beside XProf's own reports. Every run also captures its own window during training (`TrainerConfig.run_profile`: two steps traced once ten have run past its first compile, where the process can take a capture); `TrainerConfig.profile` names another window in its place, and `run_profile=None` takes none. Region markers for the step, evaluation, compile and logging cost nothing without a capture. The kernel report records the route each operation took, every algebra rewrite and each Mosaic kernel's registers and spills.

*Where it lives: `templates/mosaic.dependent`, `generation.Architecture.dependent_launch`, `dew._devices` (the import-time flags), `dew.telemetry.profile`, `dew.training.profiling`, `dew._cli.main.Profile`.*

## Accuracy

Every numerical acceptance in Dew goes through one gate, two checks against float64, with no tolerance of its own anywhere else: its contract is [testing.md](testing.md)'s (Numerical accuracy). A run's numerics, the `Numerics` set with `trainer.precision`, are [training.md](training.md)'s.

*Where it lives: `dew.nn.precision` (`Numerics`, `Dtypes`, `ACCURATE`, `numerics_of`), `generation.run_precision`, `tests/reference_error.py` (`assert_as_exact`), `src/dew/parity.py`, `tests/certified.py` (`assert_certified`), `docs/design/testing.md`.*

## Shared contracts

A model is a plain Flax module. An objective defines variables, loss and validation. The trainer runs the objective with an Optax optimizer and owns execution, placement, checkpoints and logging. Sources and transforms compose through Grain. Post-training composes Dew's own objectives, rollouts and session sources.

### One owner per fact

| Fact or operation | Code owner | Contract |
|---|---|---|
| Device capabilities and peaks | `GpuTarget`, `TARGETS`, `Architecture` and `architecture`, `src/dew/nn/kernels/generation.py`, interim | Device-specific choices read these until the device facts read at runtime replace them ([kernel templates](kernel-templates.md#7-choice-the-one-kernel-each-template-derives)). A second hardware table is a second source of truth. |
| Kernel selection and routes | `Op` and `select`, `src/dew/nn/kernels/selection.py`; `Route` and `route`, `generation.py`, interim | A layer requests an operation; `select` picks its kernel by the operation's order and declared cells ([kernel routing](#kernel-routing)), and `route` records the implementation that ran and the reason for any generic route. Kernel modules declare support as data, and nothing is picked or ranked at runtime. Each template's derivation from device and family facts, with each op's declared old-route cells, replaces the selector ([kernel templates](kernel-templates.md#7-choice-the-one-kernel-each-template-derives)). |
| Launch configuration | `src/dew/nn/kernels/tuning.py`, on Tokamax's public API | Each launch takes the config its template derives from device facts (or its heuristic). An opt-in tuner times a few tested variants of it per device and shape and stores picks; a tuner win is a derivation gap. |
| Numerical acceptance | `tests/reference_error.py` | Every numerical consumer uses the [testing contract](testing.md#numerical-accuracy). No local tolerance policy. |
| Model work and MFU | `src/dew/nn/flops.py` and `WorkloadWork`, `src/dew/telemetry/workload.py` | One analytic FLOP formula per operation. MFU uses real, unpadded work over wall time and the measured device's peak. |
| Memory plan | `src/dew/training/memory.py` and `planning.py` | One search chooses a fitting micro-batch, rematerialization and head plan for the model and mesh. |
| Compilation cache | `src/dew/_cache.py` | One cache dir and one autotune dir per (GPU model, jaxlib). A program's identity follows its computation and environment. |
| The batch contract | `src/dew/batch.py` | `Batch` and `Variables`, the frozen split and every variables-tree operation (`FROZEN`, `merge`, `freeze`, `thaw`, `select`, `part`), the rows a batch carries (`VALID_ROWS`, `EXAMPLE_ROWS`, `padded_rows`) and its token fields' names live here alone, below every package that reads a batch; it imports nothing of Dew's (`tools/lint_layers.py`). |
| The token layout | `src/dew/layout.py` | How a batch's token fields lay out its rows (`Coordinates` and its token helpers, `Forks`, the document spans and prefix scans, `scored_targets`), over the batch contract and the mesh's automatic axes. |
| Mesh axes and rules | `src/dew/mesh.py` | The axis names (`MESH_AXES`, `BATCH_AXES`), the default rule table (`DEFAULT_RULES`), the spec rules give an array (`logical_spec`) and the axes a batch's rows split over (`row_axes`, `batch_axes`), below the models and the data alike; it imports no Dew feature package (`tools/lint_layers.py`). |
| Train state | `src/dew/state.py` | `TrainState` and the accumulation record a step takes and returns, read by objectives, checkpoints and the trainer from below them all. |
| Pool agreement | `src/dew/_coordination.py`, public through `dew.distributed` | One engine for host agreements, collective hosting and failure publication, below nn and data (`tools/lint_layers.py`); hooks call `dew.distributed`. |
| Data execution | `src/dew/data/pipeline.py`, `analysis.py` and `lowering.py` | One `Dataset` chain, one analyzed plan, and the lowering that plan declares. |
| Weight layout | `src/dew/interop/` | One reversible source-to-model binding plan serves loading and export. Family adapters describe a source's schema. |
| Model capabilities | `src/dew/nn/protocols.py` | Objectives, tasks, serving and export ask for capabilities and call through Flax `apply`. |
| Training state and checkpoints | The training-state schema and `src/dew/checkpoints/` | Save and restore derive fields from the state. Casting and placement happen once. |
| Run configuration | `RunConfig.record()`, `src/dew/config/__init__.py` | A record pins every value its run built with. Resume and export read it rather than reconstructing a second configuration. |
| Outcomes and telemetry | `src/dew/telemetry/records.py` | Trackers, display and reports consume the same outcome records. |
| Environments and suite selection | Project extras and lock files; `.armada.json` + `tools/armada/ci.py` | Installers and CI read their package and test selections from these owners. No other package list anywhere. |
| Reinforcement-learning imports | `src/dew/rl` | `dew.rl` imports nothing from `dew.training`. Nothing under `src/dew` outside `src/dew/rl` and `src/dew/objectives/rl` may import `dew.rl`; `tools/lint_layers.py` holds both. |
| Staged training | `Recipe` and `Stage`, `recipes/chain.py` | Stages compose existing data, objectives and rollouts. `Objective.model_variables` defines what passes to the next stage. |

### Interfaces stay shared

Activations cross every layer-to-kernel boundary physically as `[batch, time, heads, head_dim]`. A kernel adapts its tiling to that interface. Its callers do not carry layout conversions for it. Physical layout checked in optimized HLO (no copies at the edge). Other tensors keep their own meaning.

Coordinates carry validity, positions, document identity and cache extent. Layers use those facts directly. A layer or kernel that receives a contract argument (segments, masks, validity, positions, cache, mesh) either uses it, refuses by name when it is set, or is independent of it by construction (a position-wise MLP needs no segments; say so in one comment). Refuse only where the alternative is a silent wrong result at a trust boundary (user input, files, external APIs). It is never silently dropped. Kernel-route qualification follows every registered model, target, mode and cache layout.

Layer identity survives fusion, scans and pipeline stages. The shared LM head owns logits, loss and scoring, including quantized and sharded forms. Guidance has one denoising interface; checkpoint restoration has one state schema. The guarantees exposed by these interfaces are described in [training's shared seams](training.md#9-the-shared-seams-as-a-user-sees-them).

A new family configures the shared attention, MLP, MoE, normalization, position and quantization modules. A missing capability belongs in the shared module. A source adapter maps source configuration and weight paths; it does not implement a second model. A new objective composes existing math and leaves model placement and execution to the trainer.

Tests enumerate implementations from the registry that declares them. A new implementation joins the standing behavioral contracts in the same change, and its siblings are checked against the same contracts.
