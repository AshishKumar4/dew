# Dew's architecture

Design record. Besides explaining how Dew works, this page owns the cross-cutting code boundaries, in its [shared contracts](#shared-contracts). [Training](training.md), [data](data.md) and [post-training](post-training.md) own their topic contracts, [algebraic optimization](algebra.md) and [kernel templates](kernel-templates.md) the two engines described here, and [testing](testing.md) behavioral qualification. The [roadmap](../roadmap.md) lists work still to complete or qualify.

This page follows one training run through Dew: the model and data you write, the step Dew builds from it, the point where that step is compiled, the kernel each operation runs, and how those kernels become machine code and run. Most of it is about the two parts that are Dew's own: the algebra engine, which derives a kernel's math in its cheapest equal form, and the kernels, which [Rime](https://rime.dewml.dev) generates from the device's facts. For an intuition-first deep dive into Rime's e-graph and MILP optimality certificates, physics-bounded cost model, `nvgpu-lean` tie-breaking, and Stage 5/6 monolithic CUDA graphs, see [Compiler, algebra, and Rime](../concepts/compiler-engine.md).

This page describes Dew's code as it stands. Parts the specs plan and the code does not have yet say so where they come up, and where the code and the specs disagree, the page follows the code and says so.

![One training run, top to bottom. Teal marks the kernels, this page's subject; the trainer and the run config are Dew's too.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/architecture-flow.svg)

*Figure 1. One training run, top to bottom. Teal marks the kernels, this page's subject; the trainer and the run config are Dew's too.*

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

The same run can come from a config. A `RunConfig` records the model by its import path and fields, the objective, the optimizer and the trainer's settings, in a `run.json` or a Python file whose `run()` returns it. `dew train run.json` runs it as recorded; a run changes in its file or its record (`RunConfig.override` sets a field by its dotted path). The command holds the XLA flags the run needs, re-executing the process if they change; `RunConfig.run` turns on the persistent compilation cache, builds the model and the objective around it, and constructs the same `Trainer`. Both paths then meet in `Trainer.fit`, and from there the step is compiled at the same point.

Which kernels run depends on the model, not on the path. Dew picks its native kernels inside its own layers: `dew.nn.dense.Dense` and `DenseGeneral` send their product to the GEMM kernels (`nn/dense.py`), and Dew's attention, mixer and recurrence modules send theirs to the attention and recurrence kernels. Nothing intercepts Flax's own ops, so a plain `flax.linen.Dense`, like the quickstart's, runs through XLA. A plain Flax model with any data gets the trainer and XLA; a model built from `dew.nn` layers gets the native kernels too.

Nothing in the user's code refers to kernels or the algebra engine. A model built from Dew's layers asks for attention, a projection or a norm through them, and which kernel runs, and in what algebraic form, is decided below that line. The few user-facing options that reach it are a run's precision (`trainer.precision` in its config: fast or accurate numerics) and its kernel choices (`diagnostics.kernels`, the selectors' own by default).

*Where it lives: `dew.Trainer` (`fit`, `_training_loop`, `_compiled_for`, `compile`), `dew.objectives`, `dew.data`, `dew.training.transaction`; the config path in `dew.config.RunConfig` (`run`, `build_run`, `train`) and `dew._cli.main`. The [quickstart](../getting-started.md) walks through a first run step by step.*

## The compile point

Dew compiles its programs at one seam. Every program is an `OuterProgram`, whose `_jitted` jits its function. The resident training step is one: `dew.training._candidates.step_program` returns `owned_program(step, in_shardings=…, out_shardings=…, donate_argnums=0)`. So are a host-master step's phases, an evaluation, a load, a sampler, a serving step and an RL rollout. A lint rule (SLOP025) keeps it that way: the one other jit in the library, `dew.nn.nested`, only marks a sub-program inside an enclosing trace and compiles nothing at the top level.

- `options.program(function, *models, step=None, **jit_arguments)`: The process-wide factory: one `OuterProgram` per function, compiler options and jit arguments, cached, so every call with the same inputs reuses it. Its compiler options come from the models it runs (`compiler_options`) and, for part of a training step, the step's own.
- `owned_program(...)`: The same program, kept by no cache of Dew's. A closure or bound method that a run makes, such as the training step, its placement's programs or its host phases, takes this form, because a process-wide cache would keep the trainer it closes over alive for good.
- `OuterProgram`: A jitted function whose compiles all go through the kernel report (`compiling.compiled`). When a launch's kernel spills registers, the report refuses that config and relowers the program once, traced afresh past JAX's trace cache, so the derivation takes its next config. Where the derivation has no next config, the compile raises (`Exhausted`), naming the kernels that spill; a replacement that spills too is recorded, not retried. It keys its executables the way jit does: static arguments, the others' structure, shapes, dtypes and placements, and JAX's trace context.

The order of events for a training step is:

1. The program's `jax.jit` traces the step. Autodiff runs during tracing, so the traced program already holds the backward pass.
2. The jit lowers to StableHLO. Each of Dew's kernels appears there as a custom call.
3. The planner compiles candidate steps: one per split and rematerialization rung, each lowered and compiled under the step's XLA options (`step_compiler_options`). It keeps one that fits in memory. Compiling goes through `compiling.compiled`, which reads each Triton kernel's binary from the executable and relowers once on a spill.
4. The persistent compilation cache, on by default, saves XLA's work across runs. It also keeps each program a server, scorer or generation task traced, as JAX exports it (`jax.export`), with the facts its trace read (`dew.nn.kernels.restarts`), so one that restarts traces nothing it ran before. A training run keeps its step there too, compiled (`dew.training.kept_steps`): started again or resumed, it runs that step and traces none. Its other programs still trace on every start, and read their executables from the cache. A step compiled ahead of a run (`compile_ahead`) is taken the same way where its key matches, and traced and checked against the run's own program where it does not.

## Kernel routing

When one of Dew's layers calls an operation, a selector decides which kernel runs, while the program traces, from static facts alone: each operation is an `Op`, a list of kernels in order, and a kernel takes a call only if all of its requirements hold. Nothing is timed or ranked at runtime. An op's order can hold a Rime kernel, a Pallas kernel of Dew's, a vendor's kernel and XLA. Where Rime has a kernel for an op, its planner says from the call's shape and dtypes whether it takes the call, and the next kernel in the order takes the rest. Which kernel takes which call, on which device, and what each route is held to are [kernel-templates.md](kernel-templates.md)'s to say, with its coverage tables (Appendices A to C); this page keeps no list of them.

*Where it lives: `dew.nn.kernels.selection` (`Op`, `Kernel`, `select`), `dew.nn.kernels.generation` (`architecture`, `route`, `chosen`), `dew.nn.attention_kernels` (`ATTENTION`, `DECLARED`), `dew.nn.attention_rime`, `grouped_matmul.GROUPED`, `recurrence_chunk` (`GATED_DELTA`, `SCAN`, `SELECTIVE`), `norm_swiglu`.*

## Native kernels

Dew's native GPU kernels come in three families, attention, linear recurrence and GEMM, with row maps beside them for norms, gates and routed sums. Rime generates them. Each family is one algorithm that derives its configuration from the device's facts and the call's shape, with no lookup tables and no sweeps. What each family covers, where its facts come from and what a kernel is held to are [kernel-templates.md](kernel-templates.md)'s.

Dew states an operation to Rime in two parts:

- **A composite.** `dew._rime.composites` writes the operation as a `rime.*` StableHLO composite: its operands, attributes that say what to compute, and a body that is the same computation in plain JAX.
- **Its hooks.** A bias, a gate, an activation or a quantizer reaches the kernel as an element program (`dew._rime.hooks`), traced from the plain JAX function the layer holds. A hook no program can say keeps its call on XLA, and the route says why.

*Where it lives: `dew._rime.composites`, `dew._rime.hooks`, `dew._rime.facts`, `dew.nn.kernels.generation` (`GpuTarget`, `Architecture`).*

## Recurrence chunk forms

A recurrence's portable chunk algebra is the compact WY form written from its token's affine map: nothing is traced, saturated or extracted to find it. The map, the forms, their replayed adjoint and the decay arithmetic they keep are [algebra.md](algebra.md)'s (§6.9 Recurrence chunk forms). Rime's e-graph (`rime-algebra`, in the `rime` wheel that `pyproject.toml` pins) runs at dev time alone, for the derived tangents, and prices XLA programs (§1.6 and §6.5, cost).

*Where it lives: `recurrence_forms` (`Transition`, `forms`), `recurrence_coupled` (a coupled pair's forms), `decays`, `recurrence_mainloop.xla_mainloop`, `dew._rime.cost` (`work`, `fused`), `dew._rime.facts` (`Work`).*

## Lowering to machine code

Most native kernels are Rime's. On an NVIDIA GPU under Linux x86-64 or aarch64, XLA hands each `rime.*` composite (and legal surrounding epilogues) to `librime_xla.so` from the `rime` wheel. Inside Rime, `rime-cute` layouts and `TiledProgram` schedules lower through the unified `codegen/opt/` SSA/PTX optimizer and `certify_kernel` funnel into native `xla::gpu::CustomKernelThunk` launches. On a CPU, a TPU, or any shape where Rime declines or returns `RIME_XLA_STATUS_REFERENCE` because a vendor kernel is faster, XLA compiles the composite's reference body instead so every platform produces the same math. Beyond Stage 5 inside XLA:GPU, Rime Stage 6 (`rime_cuda` PJRT) compiles whole multi-device StableHLO steps into single shape-polymorphic CUDA graphs driven by a 4 KiB `DynamicWorkHeader`; see [Compiler, algebra, and Rime](../concepts/compiler-engine.md) for the full mechanics.

![Dew's compile seam: an OuterProgram lowers to StableHLO with rime composites, which go by default to librime_xla.so inside XLA:GPU, Stage 5, or opt-in to rime_cuda, Stage 6, as one CUDA graph. Dew reads the compiled cubins back, and a spill refuses the config and lowers the program once more.](https://raw.githubusercontent.com/AshishKumar4/dew/main/docs/assets/architecture-seam.svg)

The other kernel paths are shorter. A Pallas-Triton kernel goes through XLA's Triton to a cubin inside the PJRT plugin; Dew routes to it where it measures faster. FlashAttention 2 and 3 are compiled ahead of time into Dew-built wheels and called through `jax.ffi.ffi_call`. cuBLAS and cuDNN are reached through XLA and JAX.

Dew reads a compiled program's cubins back. The kernel report walks the executable's thunks and parses each Triton launch's ELF `.nv.info` section for its register count and stack frame. This is how a spill is caught and a config refused, on the compile path, before the step ever runs. The same lowering can target a GPU that is not attached: `generation.gpu_mesh` lowers for a named sm target through an abstract device, which the compile-only gate and ahead-of-time compiles use.

Dew runs JAX from its fork (AshishKumar4/jax), published on pypi.dewml.dev, with Dew's builds of jaxlib and of its CUDA and PJRT plugins, for the platforms [installation](../installation.md#dews-jax-build) lists. `pyproject.toml` and `constraints.txt` pin them, and the fork's release branch holds its fixes, one commit a family, each kept until upstream JAX carries it.

*Where it lives: `dew._rime.composites`, `dew.nn.kernels.report` (`kept`), `dew.nn.kernels.assembled` (`binaries`), `pyproject.toml` and `constraints.txt` (the pins), the fork's release branch (its fixes).*

## Runtime

A resident training step, the default, is one XLA executable. Kernels are custom calls inside it, so one kernel hands off to the next on the device, with no trip to the host, and the trainer calls the executable directly, once per micro-batch part. A host-master step instead runs its compiled phases from a Python loop. Importing Dew before JAX initializes its backend supplies four XLA flags the run has not set itself: `--xla_allow_excess_precision=false`, so XLA keeps the roundings the program states, `--xla_cpu_experimental_ynn_fusion_type=-individual_dot`, so a CPU's single dot products sum as XLA's own dot does, and on CUDA, allocator spatial partitioning off and IEEE-rounded fp32 division in PTX. An import after the backend is up changes nothing.

### Dependent launches

Rime can emit a kernel as a programmatic dependent launch on sm90 and later: it waits with `griddepcontrol.wait` before touching any memory and lets the next launch start its setup once its own work is done. Every composite states this as `uses_pdl`. No launch of Dew's asks for it today, so each launch starts after the one before it ends.

### Profiling

`dew profile run.json` runs a run's step for 20 warmup steps, captures 10 with XProf (through `dew.Profiler` over `jax.profiler`) and writes a `ProfileReport` beside XProf's own reports. Every run also captures its own window during training (`TrainerConfig.run_profile`: two steps traced once ten have run past its first compile, where the process can take a capture); `TrainerConfig.profile` names another window in its place, and `run_profile=None` takes none. Region markers for the step, evaluation, compile and logging cost nothing without a capture. The kernel report records the route each operation took, and each Triton kernel's registers and spills.

*Where it lives: `dew._devices` (the import-time flags), `dew.telemetry.profile`, `dew.training.profiling`, `dew._cli.main.Profile`.*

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
| Launch configuration | `src/dew/nn/kernels/tuning.py` | Each Pallas launch takes the config it derives, or the next its relief steps to where a compile finds its kernel spilling. Rime derives its own launches'. |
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
