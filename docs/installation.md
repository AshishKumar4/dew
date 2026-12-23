# Installation

Dew's package name is `dewml` and its import name is `dew`.

<!-- BEGIN least Python (site/scripts/gen_install.py) -->
Dew needs Python 3.12 or newer, and CI tests 3.12 and 3.14.
<!-- END least Python -->

## The install script

```bash
curl -LsSf https://dewml.dev/install.sh | sh
```

The script shows the hardware it found (an NVIDIA GPU with its driver and the CUDA build that driver runs, a TPU VM, Apple silicon or the CPU) and the Python environment that is active. It asks one question, where to install: the active environment, a new `.venv` in the current directory, a conda environment when conda is installed, or another path. Enter takes the first. It installs [uv](https://docs.astral.sh/uv/) with uv's own installer if uv is missing, prints the install command and runs it, then prints the dewml and JAX versions it installed, a command that lists the devices JAX sees, and how to activate the environment.

With `-y`, or `DEW_YES=1`, or no terminal to ask on, it takes every default. Options choose for it: `--cuda 12` or `--cuda 13`, `--tpu`, `--cpu`, `--venv PATH`, `--conda NAME`, `--version X`, and `--pip` to use pip instead of uv. They follow `sh -s --`:

```bash
curl -LsSf https://dewml.dev/install.sh | sh -s -- -y --venv ~/envs/dew --cuda 12
```

## uv or pip

Dew runs on its own build of JAX ([Dew's JAX build](#dews-jax-build)), which Dew's package index serves, so every install names it:

```bash
uv pip install dewml --extra-index-url https://pypi.dewml.dev/simple
```

Each command installs that JAX build and the matching accelerator build of jaxlib for the hardware:

<!-- BEGIN install commands (site/scripts/gen_install.py) -->
| Hardware | uv | pip |
|---|---|---|
| CPU | `uv pip install dewml --extra-index-url https://pypi.dewml.dev/simple` | `pip install dewml --extra-index-url https://pypi.dewml.dev/simple` |
| NVIDIA GPU, driver 580+ (CUDA 13) | `uv pip install "dewml[cuda13]" --extra-index-url https://pypi.dewml.dev/simple` | `pip install "dewml[cuda13]" --extra-index-url https://pypi.dewml.dev/simple` |
| NVIDIA GPU, driver 525+ (CUDA 12) | `uv pip install "dewml[cuda12]" --extra-index-url https://pypi.dewml.dev/simple` | `pip install "dewml[cuda12]" --extra-index-url https://pypi.dewml.dev/simple` |
| Google TPU VM | `uv pip install "dewml[tpu]" --extra-index-url https://pypi.dewml.dev/simple` | `pip install "dewml[tpu]" --extra-index-url https://pypi.dewml.dev/simple` |
<!-- END install commands -->

<!-- BEGIN pip (site/scripts/gen_install.py) -->
Use pip 26.2.2 or newer and uv 0.13.4 or newer: older ones trust the roots of eMudhra's compromised certificate authorities (October 2026). Update pip from its wheel by hash, so the update holds whatever the older pip trusts, and uv through the system's certificates once they are updated:

```bash
python -m pip install "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70"
UV_SYSTEM_CERTS=true uv self update
```
<!-- END pip -->

Without the index the install stops before it installs anything: dewml's releases are on Dew's index beside [Dew's JAX build](#dews-jax-build), which PyPI does not hold, and PyPI's `dewml` is a pointer whose build stops with `dewml is not installed from PyPI.` and the command to run. Add `--extra-index-url https://pypi.dewml.dev/simple` and run it again.

[Which CUDA build](#which-cuda-build) explains the choice between the two. With uv, make an environment first:

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install dewml --extra-index-url https://pypi.dewml.dev/simple
```

To install the current revision of the repository instead of the release, name it: `uv pip install "dewml @ git+https://github.com/AshishKumar4/dew" --extra-index-url https://pypi.dewml.dev/simple`, and pin a commit, `"dewml @ git+https://github.com/AshishKumar4/dew@<commit>"`, to reproduce a run later. A source or git install builds Rime's Rust core (`_rime`), which requires rustup's `cargo` on `PATH` on macOS and Windows; Linux installs the pinned toolchain automatically. An install that names dewml resolves its dependencies afresh, unpinned and unhashed; one whose every file is verified installs a lock from a checkout instead, `sh tools/install_environment.sh cpu` (or `cuda12`, `cuda13`), which requires every hash and installs the checkout itself last, the one part no hash holds. Dew installs its JAX build and the Flax release pyproject.toml's dependencies allow.

The CPU install is enough for the [Quickstart](getting-started.md).

## Checking the environment

```python
import jax
import flax
import dew

print("Dew:", dew.__version__)
print("JAX:", jax.__version__)
print("Flax:", flax.__version__)
print("Devices:", jax.devices())
```

`jax.devices()` lists the devices this process can use, which can be fewer than the accelerators in the machine.

## GPUs and TPUs

The `cuda13`, `cuda12` and `tpu` extras each install the accelerator build of jaxlib that matches Dew's JAX build; they are JAX's own extras of the same names. A later `-U "jax[...]"` would replace it with a release Dew isn't tested on. Extras combine, as in `dewml[cuda13,interop,streaming]`.

### Which CUDA build

The driver and the GPU decide the build, newest first:

<!-- BEGIN CUDA builds (site/scripts/gen_install.py) -->
| Build | CUDA | NVIDIA driver | GPU (SM) |
|---|---|---|---|
| `cuda13` | 13.0 or later | 580 or later, or an older one under NVIDIA's cuda-compat | 7.5 or later |
| `cuda12` | 12.0 or later | 525 or later, or an older one under NVIDIA's cuda-compat | 5.2 or later |

A GPU that holds tensor memory (SM 10.x and 11.x: a B200, a B300) runs `cuda13` or newer alone: an older build's cuBLAS frees a kernel's tensor memory twice beside Dew's own kernels there, so Dew and the installer take no older one.
<!-- END CUDA builds -->

`nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader` prints both; with several GPUs the oldest SM counts. These are the minimums in the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) and in Table 3 of NVIDIA's [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html). The CUDA version is the one the driver library a process loads supports: a driver's own, or a newer one under NVIDIA's [forward-compatibility package](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) (`cuda-compat`), which runs the `cuda13` build on a 570 driver; Dew reads it from the library (`cuDriverGetVersion`). Neither build runs on an older GPU. The [dewml.dev install script](https://dewml.dev/install.sh) chooses by the driver alone.

A run applies it too: on a machine with an NVIDIA GPU, `prepare_process`, or the first `Trainer.fit` of a program that never called it, raises `dew.training.CPUOnlyJax` when JAX opened on the CPU, naming the install that fixes it where no CUDA build is installed or the installed one can't run on this driver. `import dew` asks nothing of the hardware, so the check runs once the process's XLA flags are set. `JAX_PLATFORMS` selects the backend before JAX is imported. `JAX_PLATFORMS=cpu python train.py` runs on the CPU on a GPU machine, and the check leaves it alone. On Colab the tutorials install `dewml[cuda13]`. [Cloud TPUs](tpu.md) covers TPU provisioning.

### Dew's JAX build

<!-- BEGIN JAX requirement (site/scripts/gen_install.py) -->
Dew requires `jax>=0.12.2.post36,<0.12.3; sys_platform == 'linux' and platform_machine == 'x86_64'`.
<!-- END JAX requirement -->

It is upstream JAX's 0.12.2, which no JAX release has yet, with fixes no release has either, built from [AshishKumar4/jax](https://github.com/AshishKumar4/jax) and served by Dew's package index, the one every install above names, which serves Dew's JAX build, dewml's releases and the forks Dew carries, Qwix's build among them (the `quantization` extra). The CUDA plugins the `cuda12` and `cuda13` extras install (`jax-cuda12-plugin`, `jax-cuda13-plugin`) and their PJRT plugins (`jax-cuda12-pjrt`, `jax-cuda13-pjrt`, where Mosaic GPU compiles a kernel's PTX) are Dew's builds of its native code, carrying the Mosaic GPU fixes below that live in them, and the index serves them too.

<!-- BEGIN Dew's JAX builds (site/scripts/gen_install.py) -->
Dew's CUDA and PJRT plugins are post36's on x86_64 and post31's on aarch64 (a GH200's Grace), and the `kernel-compile` extra's (x86_64 only) are post36's. jaxlib is Dew's build too, post36's on Linux x86_64 and post31's on every other machine. These pins cover Linux x86_64 and aarch64, macOS arm64 and Windows x86_64. No JAX release has that version: the plugin client reads its native metadata, and libtpu 0.0.53 loads into it as into the stock one.
<!-- END Dew's JAX builds -->

Each GPU lock (`locks/cuda12.txt`, `locks/cuda13.txt`) carries each machine's pins under its markers, so a GH200 installs the same file. Every other package comes from PyPI.

The build is upstream jax main of 2026-12-09 (11e69865ff, version 0.12.2) on upstream XLA 4816cb7877, the revision upstream jax main pins on 2026-12-13 (0.12.2.post36), oldest first:

- Pallas Triton, which upstream deleted, carried while Dew's kernels use it.
- XLA: optimizer, precision and numerical correctness (an operation labeled `xla_no_contract` rounds on its own; a strength-reduced dot multiplies in its accumulator's type).
- XLA: the GPU runtime, collectives and executable metadata (a compile under a memory limit stops with its bytes stated; a rank whose collective fails tells its peers).
- Core JAX: transforms, effects, sharding and numerical contracts.
- Core JAX: a persistent artifact's identity and the cache's lifecycle (a CPU program keyed by its target, a plugin's build in every key).
- Core JAX: compiler inspection (`Compiled.buffer_assignment()`, `Compiled.entry_arguments()`) and extension facts.
- Mosaic GPU: its kernels' semantics and device-targeted assembly, with its predicated Blackwell matrix multiply on its own.
- Pallas: primitive dispatch and the host interpreter.
- Mosaic GPU and Pallas: deterministic emission, compiled facts, and the Mosaic GPU lowering cache.
- A nested checkpoint forwards a residual that is its own known operand; a GPU executable's thunks are read one at a time; a Mosaic GPU lowering is asked of the process's provider, its kernels cached by target; a multi-process program's processes agree whether to read it from the persistent cache; a product whose shared operands hold K in swizzle atoms steps K by its instructions; a flattened cache key reads its arguments' strong leaves.
- 0.12.2.post18's own: Mosaic GPU's assembler failures as statuses and its toolkit chosen by the plugin, with native kernel records and explicit lowering inputs; XLA's fixes for this release; one canonicalization of the cache-read vote, which every host follows; a staged `custom_jvp`'s synthetic outputs refused as shared under `vmap`; a checkpoint name on the edge that makes its value; Pallas's interpreter keying thread-map bodies by the compiler's identity; Pallas Triton as an explicit backend with a real barrier; `jax.extend`'s jit options, per-platform no-contract attribute and GPU facts for a GPU XLA's table names no version of; and the release's cohort bounds read from the build.
- 0.12.2.post19's own, Python alone over post18's native release: a staged `custom_vjp` whose forward states another residual tree at another pattern of perturbed inputs differentiates there again; a Mosaic GPU partial predicate reduction across warps lowers again.
- 0.12.2.post20's own, native, its Python post19's but for its version: a cuDNN convolution compiled without its GPU keeps no algorithm, which its execution resolves on the first deterministic engine cuDNN gives it that takes no workspace (post18 aborted a compile ahead of one with no GPU attached), and the native emitter configures fusions alone; XLA's strength reduction's tests state what it does. Linux x86_64 and aarch64 take it.
- 0.12.2.post21's own, native and Python: a ragged all-to-all barriers on a signal window and counter of its own, a captured loop waits for its streams' open asynchronous work, and control flow around a ragged all-to-all is decided on the host (an expert-parallel step no longer deadlocks at its first exchange); multi-output fusion keeps its reachability map in order as it fuses rather than building it again after each fusion (a long unrolled step's fusion pass took over an hour); a profile past 2 GiB reads each event's metadata once; a checkpoint name's key is one XLA's HLO parser reads back; interpreted warpgroups build their threads once a process; a lowered or compiled program's inputs skip every input ahead of its arguments, and lowering refuses a tracer that escaped its trace; `vmap` maps an input whose sharding names reduced axes; and the fork's dead version gates and compatibility reads of its own natives are gone. Every machine takes it: Linux x86_64 and aarch64, macOS arm64 and Windows x86_64.
- 0.12.2.post22's own, native and Python: five upstream XLA fixes carried until a rebase holds them (a ragged all-to-all stripes each update's copy across blocks, so one large update a peer no longer copies on one block; the GPU TopK kernel merges after every warp has written and addresses rows past 2^32 elements, and its passes keep bounded-dynamic shapes; a division is reassociated under fast math only; an unevenly sharded scatter's padded indices are no longer marked sorted); multi-phase fusion keeps a reachability map linear in the computation, in order as it fuses (a large unrolled step's fusion no longer takes tens of GB); a GPU executable holds each kernel its thunks carry once, and the optimized program each backend config once, and any serialized executable or optimized program splits into records under 1 GiB (an unrolled step's executable is cached, and `hlo_modules()` reads one past 2 GiB); a Mosaic GPU kernel a lowering provider keeps is named by the bytes its call carries; TMEM block scales slice along rows in whole tiles; an unreduced dot's expansion binds its local dot at the recorded type.
- 0.12.2.post23's own, native and Python: its XLA is upstream's 4816cb7877, which holds the five fixes post22 carried, with the fork's patches replayed onto it and upstream jax's two adapters to it; a large ragged all-to-all spreads its copy over four blocks a multiprocessor of its GPU; a convolution compiled without its GPU runs no TF32 engine its precision forbids (a HIGHEST-precision convolution prepared on a compile-only GPU ran TF32 on an H100); Mosaic GPU plans a tiled transfer, and strips a kernel for its cache key, once a process; a misaligned bulk copy traps on its warp's vote, so ptxas no longer serializes a persistent kernel's wgmmas around it; a staged custom_jvp or custom_vjp keeps no trace that staged it alive. Linux x86_64 takes its natives; every other machine keeps post22's under post23's Python until its build is verified.
- 0.12.2.post24's own, Python alone over post23's native release: a Mosaic TPU kernel is serialized at a version the installed libtpu reads, on a TPU VM or not (version 20 below libtpu 0.0.55, upstream jax's gate), where post23's Python wrote its XLA's version 22 for a compile-only TPU, which libtpu 0.0.53 refuses.
- 0.12.2.post25's own, native and Python: CopyFusion fuses a fill's copies into it in every computation, not the entry alone, so the copies of a zero a conditional's branches share are written by the fill's kernel, not read back by a device-to-device copy each; an all-reduce moves out of a loop through a negation, a zero padding and a multiply by a replicated factor, to each of its stores, and with the compatible all-reduces a store sums with it (a scanned layer's all-reduces leave its scan); Mosaic GPU slices TMEM block scales wider than a tile of columns along rows in whole tiles, through the dialect too; mpmd_map, `pl.kernel` and `plgpu.kernel` take `input_output_aliases`, checked and batched as `pallas_call`'s. A program's cache digests read a canonical module whose alike private functions are one, named by their place in its call graph, so every process of a program states it alike however often each traced its nested jits, and their persistent-cache reads agree; a read vote that times out names its program and the votes held.
- 0.12.2.post26's own, native and Python: a refusal for want of device memory or of a kernel's resources states what was refused as a status payload of its own key (an allocation, an autotuner's every config's outcome, a kernel's shared or tensor memory, a launch the driver refused), read as `JaxRuntimeError.payloads`; a compiled module is read one instruction at a time through the HLO bindings, past the 2 GiB a protobuf holds, and an all-reduce a loop's store hoists is bounded alone; a program's private functions are named for its cache digests by a native pass; Mosaic GPU drops repeated collective barriers in a native pass and reads a lowering's shared memory bound from its held inputs; an interpreted Pallas kernel's threads run under a checked `shard_map`.
- 0.12.2.post27's own, native and Python: a dynamic slice fusion takes a slice only where every offset it starts at is aligned, clamped as the slice clamps it, so a token shift's unaligned targets no longer reach a Mosaic GPU kernel as an unaligned buffer; jaxlib states the schema of a runtime error's payloads, and the HLO bindings whether a schedule holds a computation's sequence; a pickled literal array unpickles with its type. Every machine takes its natives.
- 0.12.2.post30's own, Python: on a mesh of Auto and Explicit axes, a shard_map's residual names the Explicit axes first, as the type the forward made it with, so XLA moves it with no collective permute between the forward and the transpose. Its natives are post29's.
- 0.12.2.post36's own, native and Python (Linux x86_64 natives; non-x86_64 platforms keep post31's natives): upgrades `librime_xla.so` to ABI v4 (`rime` 0.2.3) supporting multi-launch composites with shared scratch buffers and `MemzeroThunk` command-buffer capture, adds in-memory singleflight and optional persistent disk CUBIN cache hooks, and extends `WhileLoopAllReduceCodeMotion` to hoist nested zero-init accumulations and summed compatible all-reduces across commuting ops.
- 0.12.2.post35's own, native and Python (Linux x86_64 natives; non-x86_64 platforms keep post31's natives): dynamically loads `librime_xla.so` (ABI v3) from the installed `rime` wheel with pinned SHA-256 cache keying and multi-host digest agreement, accepts `S(7)` collective-memory operands in Rime custom kernels, preserves `stablehlo.composite` across size-1 `vmap` under explicit meshes and `shard_map`, keeps `HostExecute`-to-`HostExecute` intermediates in `S(5)` host memory without a device round-trip, emits structured non-blocking rendezvous-stall notifications on `XLA_RENDEZVOUS_STALL_FD`, and raises typed `jax.profiler.ProfilerBusyError` on profiler lock contention.
- 0.12.2.post34's own, native and Python (Linux x86_64 natives; non-x86_64 platforms keep post31's natives): propagates `manual_axes` into `stablehlo.composite` decompositions during Shardy `shard_map` export and preserves composite shardings/metadata through `mlir_hlo_to_hlo`; adds `checkify` and `vmap` batching rules for `lax.composite_p` so `rime.*` composites trace cleanly inside `Server` steps and pipelined `MeshSpec(stage=...)` training.
- 0.12.2.post33's own, native and Python (Linux x86_64 natives; non-x86_64 platforms keep post31's natives): flattens multi-output `stablehlo.composite` calls under `flatten_computation_args_result` during HLO-to-StableHLO import so Shardy propagation handles multi-output `rime.*` composites across Auto and Explicit meshes.
- 0.12.2.post32's own, native and Python (Linux x86_64 natives; non-x86_64 platforms keep post31's natives): integrates `@rime_xla` (`librime_xla.a` v0.1.4) directly in-process in XLA:GPU so post-SPMD `rime.*` StableHLO composites lower straight to native `KernelThunk`s with TMA, PDL, and cluster launches while preserving portable decompositions on CPU/TPU; and caches prevalidated `const_args` XLA layouts once per compiled executable in `jaxlib/pjit.cc` to eliminate per-dispatch Python `_to_xla_layout` calls.
- 0.12.2.post31's own, native and Python: synchronous CPU executions run host-blocking thunks (custom calls, infeeds, outfeeds) on the calling thread through a dedicated host-callback runner with on-demand overflow workers instead of holding threads in XLA:CPU's intra-op Eigen pool, so interpreted Pallas gangs larger than the intra-op pool cannot deadlock on barrier waits while independent compute stays parallel on the pool. Every machine takes its natives: Linux x86_64 and aarch64, macOS arm64 and Windows x86_64.
- 0.12.2.post29's own, native: XLA says an allocation the device refused as a typed `MemoryAllocationFailure` payload on the error, the device's apart from the pinned host's, where a CUDA module load, graph instantiation, the device allocator or a VMM allocation ran out of memory, so Dew reads a device out of memory from the error's payloads, never its message.
- 0.12.2.post28's own, native and Python: a Mosaic GPU kernel whose shared memory exceeds what a block may use raises `SharedMemoryExceeded` (a `ValueError`) holding the bytes it asked for and the bytes available; a compiled kernel's record keeps the scratch a Pallas lowering estimated (shared memory bytes, tensor memory columns), read by `jax.extend.mosaic_gpu.kernel_record`; `jax.extend.mosaic_gpu.assembly_report` states what a ptxas makes of a kernel's PTX (its binary, its entry's registers, its spilled bytes, its notes of a loss of performance); a 2-CTA pair's blocks each gather their own rows (a collective, partitioned TMA gather4); XLA's patches restated one for each fix and its tests, its applied tree unchanged. Every machine takes its natives.

Each commit on the fork's release branch (`release/0.12.2.post36`) states its fixes and why Dew needs them. A fix goes from the build once a JAX release has it, and Dew then returns to that release.

## Optional extras

The plain install includes Transformers, the Hugging Face Hub client and the image libraries. These extras add more:

<!-- BEGIN extras (site/scripts/gen_install.py checks them against pyproject.toml) -->
| Extra | Adds |
|---|---|
| `cuda12`, `cuda13` | JAX's CUDA build and Dew's FlashAttention wheel for that CUDA major ([Which CUDA build](#which-cuda-build)) |
| `tpu` | libtpu, for [Cloud TPUs](tpu.md) |
| `interop` | safetensors reading and writing |
| `torch` | PyTorch on the host, to read `pytorch_model.bin` files and to check unregistered decoders against Transformers |
| `diffusers` | Loading original-format single-file diffusion checkpoints (`Pretrained.load(..., single_file=)`) |
| `gguf` | Loading GGUF files (`Pretrained.load(..., gguf_file=)`) |
| `wan` | ftfy, which cleans Wan 2.1's prompts as its pipeline does |
| `torchax` | Tier 3 of `Pretrained.load`, which runs a Transformers PyTorch model lowered to JAX: an unregistered causal LM, or any checkpoint with `fallback="torchax"` |
| `guided` | Regex and JSON-schema guided decoding (`dew.sampling.guided`) |
| `streaming` | Hugging Face `datasets` and online sources |
| `delta` | deltalake, to read Delta tables |
| `curation` | DataTrove's language, quality, fastText and decontamination filters with spaCy's word splitting (`dew.data.text.Language`, `Quality`, `Classifier`, `Decontaminated`) |
| `tfds` | Reading prepared TFDS ArrayRecords without TensorFlow |
| `av` | Video readers (moviepy, with ffmpeg) |
| `vision` | Hugging Face image processors, run with torchvision on the host |
| `augment` | Albumentations pipelines as a seeded random step (`dew.data.images.Albumentations`) |
| `metrics` | requests, which downloads FID's Inception weights |
| `wandb`, `mlflow`, `tensorboard` | Experiment trackers |
| `inference-clients` | The Ollama and OpenAI Python clients, including vLLM-compatible endpoints |
| `serve` | Starlette and uvicorn, for serving a decision model in Jev's wire format (`examples/serve_decisions.py`) |
| `environments` | Agent environments and remote sandboxes for rollouts: OpenEnv and the Modal, E2B and Daytona SDKs |
| `playground` | MuJoCo Playground's MJX environments as Dew environments (`dew.rl.playground`) |
| `hyperlux` | HyperLux's ray tracer drawing the gate race's cameras (`dew.rl.hyperlux`), on an NVIDIA GPU with OptiX |
| `hpo` | Optuna, for `dew.config.sweep` |
| `eval-harness` | lm-evaluation-harness tasks through `dew.eval.harness.DewLM` |
| `profile` | The xprof profiler |
| `quantization` | Qwix, for quantized training and serving (`dew.quantization`) |
| `test` | The test suite's dependencies and pinned reference libraries |
| `ci` | The test suite's whole environment: `test` and every extra a test file imports |
| `kernel-compile` | JAX's CUDA plugin, CUDA's compiler and libtpu, to compile every kernel config on a host with no accelerator |
| `notebooks` | nbclient, nbformat and an IPython kernel, to execute notebooks |
| `tutorials` | The tutorial notebooks' environment outside Colab: `streaming`, `interop`, `notebooks` and matplotlib |
| `live` | The live site container's bridge: its WebSocket release, the kernel gateway, an IPython kernel and ipywidgets |
<!-- END extras -->

```bash
uv pip install 'dewml[interop,streaming] @ git+https://github.com/AshishKumar4/dew' --extra-index-url https://pypi.dewml.dev/simple
```

The `vision` extra expects CPU builds of PyTorch and torchvision, installed first, so that no CUDA PyTorch sits beside JAX's accelerator runtime. Without it the native multimodal checkpoints still load, but their processors raise an error when given images.

```bash
uv pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install 'dewml[interop,vision] @ git+https://github.com/AshishKumar4/dew' --extra-index-url https://pypi.dewml.dev/simple
```

Run the first command even if CPU torch is already installed. Installing `vision`
from PyPI alone can add a CUDA-enabled torchvision beside it on Linux. Its
torch requirement accepts the CPU build, but its extension cannot load and importing
it fails with `operator torchvision::nms does not exist`. Resolving both from the
CPU index gives them the same build flavor; `--upgrade` also replaces an existing
torchvision from the wrong index. A package extra cannot select an index.

The `profile` extra installs XProf, never 2.23.2. XProf 2.23.2 declares `setuptools<70`, and PyTorch 2.13 and later declare `setuptools>=77.0.3`, so 2.23.2 can't be installed beside the `torch`, `vision`, `diffusers`, `torchax` or `test` extras. Don't upgrade XProf to 2.23.2 by hand in such an environment.

FlashAttention comes as Dew's own wheel, `dew-flash-attn-cu12` or `dew-flash-attn-cu13` (kernels/flash_attn), for the CUDA major of your jax: FlashAttention-2 for sm8x and sm120, and FlashAttention-3 for Hopper (sm90). The `cuda12` and `cuda13` extras install it on Linux x86_64 and aarch64 (a GH200). With it installed, `"auto"` runs it on the GPUs whose measured kernel it is, for the calls its requirements admit (`FLASH_SUPPORTS` in `dew.nn.attention_kernels`); a call it turns down on such a GPU is logged once, with why.

CUTLASS's grouped GEMMs come as Dew's own wheel too, `dew-cutlass-cu12` or `dew-cutlass-cu13` (kernels/cutlass), from Dew's package index, with the `cuda12` and `cuda13` extras on Linux x86_64 and aarch64: a mixture of experts' projection placed on CUTLASS runs it on the GPUs whose grouped kernels the installed build holds (`dew_cutlass.ARCHITECTURES`: from 0.2.0, Ampere's, which every compute capability 8.x runs, and Hopper's), and records each kernel as the build states it (`dew_cutlass.KERNELS`).

tokamax comes with Dew: Dew's Pallas kernels take the config they derive from the GPU's facts, which is fast without tuning. The opt-in tuner (`dew.nn.kernels.tuning`), `python tools/kernel_picks.py` or `Trainer(..., advanced=TrainerAdvanced(tune_kernels=True))`, times a few tested variants of the config of each of Dew's own kernels that declares them (its templates, norms, SwiGLU and decode attention; tokamax's flash kernel, the attention kernel `triton`, runs at tokamax's heuristic) on a GPU it has to itself and stores the fastest for the GPU model; a later compile that tunes too takes the pick stored for each launch's own shapes, else the derived config. A run that does not tune reads no picks: every launch takes its derived config. Which kernel `"auto"` runs for a call is the selectors' ([kernels and precision](concepts/distributed.md#kernels-and-precision)). Earlier releases pin `typeguard==2.13.3`, which tyro excludes, so installing one by hand breaks every recipe's command line.

## Development install

```bash
git clone https://github.com/AshishKumar4/dew.git
cd dew
uv venv --python 3.14
source .venv/bin/activate
sh tools/install_environment.sh cpu   # cuda12 or cuda13 on a GPU host
```

The `ci` extra is the test suite's environment, every package a test file imports. `tools/lock_environment.sh` locks it in `locks/`, every file with its sha256, and CI, the GPU nodes and the GPU fleet's jobs all install the lock for their host (`tools/install_environment.sh`, which requires each hash, so a file whose bytes changed under its name and version fails to install by name), with the same JAX build CI uses: `constraints.txt` names Dew's JAX build, which the multi-process cache tests need. PyTorch is used only by the reference tests and the image processors; Dew's model computation runs in JAX.

## Bumping JAX

Before accepting a new pin, install its CUDA 13 lock in a fresh Linux environment from the checkout
(`sh tools/install_environment.sh cuda13`). On a host with no GPU allocated, run:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' PYTHONPATH=src:tests:tools python tests/qualify_cuda13_ptxas.py
```

This compiles a B200 gathered input gradient with the installed plugin, then independently assembles
the fresh PTX for the same launch. Missing register or spill evidence, or disagreement between the two
assemblies, fails the qualification.

CI runs on CPUs. Two diagnostics read a new JAX release on a GPU when you want them, Colab's among them:

- `tests/test_gpu_recurrence.py`'s cell "a gated delta net decodes on its step kernel" and `tests/test_decode_attention.py::test_the_decode_kernel_reads_each_row_to_its_length_at_every_config`: the gated delta net's and the decode attention's kernels are on the Pallas Triton backend JAX 0.11 deprecates, and each one's `fits` is its off switch;
- `python tools/gpu_profile_check.py --out out/profile-check`, about a minute: a warmed step captured under `dew.Profiler` with command buffers on and off. It fails unless the capture with them off attributes device time to HLO ops and every capture's device time a step is positive and within its wall time. It records whether the default capture attributes ops (none on 0.11.2) and whether XLA ran its command buffers op by op for the session, so a release that changes either shows.

## XLA:CPU open items

Quirks of XLA's CPU backend that Dew records rather than works around (CONTRIBUTING.md's one exception): the same computation in float64 shows Dew's own arithmetic right in each.

- A reduction split across CPU devices, a bias gradient summed over the positions a layout splits among them, takes none of the YNNPACK fusion the same reduction takes on one device: each shard sums with XLA's own reduction, so the split result is the unfused one's, 1.57 times one device's error from float64 for a `[8192, 3]` float32 sum and 5.7 times for a split `Dense` bias gradient. With `xla_cpu_experimental_ynn_fusion_type=""` the two agree (ledger row 4520).
- A float32 dot whose output is narrower than 16 runs through YNNPACK's generic `dot_1x1x1`, which rounds each product before it adds it; from width 16, and in XLA's own dot, each product is fused into its sum (ledger row 4522).
- An attention's weighted sum over many keys is one plain float32 dot (`dot_f32_f32_f32`), where PyTorch's CPU kernel sums in blocks: over the 1,296 keys of a decision head's evidence cross-attention, Dew's CPU error at that sum is 2.4 to 2.9 times PyTorch's, and the same products summed in float64 are 0.55 times (ledger row 4610).

## Compilation cache

A run, a recipe's or a library `Trainer.fit`'s, and a loaded task keep JAX's persistent compilation cache on by default, so a restart reads the programs the last run compiled instead of compiling them again. Dew stores compiled executables in `~/.cache/dew/xla/python3.X`, or `$XDG_CACHE_HOME/dew/xla/python3.X` when `XDG_CACHE_HOME` is set, and the GPU autotuner's picks beside them for each jaxlib and installed CUDA PJRT plugin build. Dew's JAX build keys each executable by the PJRT plugin build that compiled it, so a rebuilt plugin reads none of an earlier build's. Hosts that share a home directory share it whatever their CPU: XLA compiles a CPU program for the host that compiles it, and Dew's JAX build keys the program by that host's CPU, so no host reads one that would not link there. A directory named in `JAX_COMPILATION_CACHE_DIR` is used as it is. `JAX_ENABLE_COMPILATION_CACHE=false` turns the cache off. JAX writes entries from process 0 alone, so a process pool caches only where every process reads the cache directory as one, which Dew checks as the pool forms: a pool on one host, or on hosts that share a home directory, caches by default, and a pool whose hosts each keep their own compiles every run unless it names a directory on storage they share (`compilation_cache_dir`). Caches apart would find a step on one process and compile it on another, which waits for ever for its peers. JAX keeps every entry (`jax_compilation_cache_max_size` is unbounded by default); set it, or clear the directory, to bound its size. Each Python minor version has its own directory because JAX 0.11 on Python 3.14 compresses entries with `compression.zstd` while its cache key still says `zlib`, and an older interpreter cannot read them. A run that passes its own `compilation_cache_dir` uses that path as given, so do not share one explicit directory between Python versions. A bucket's (`gs://...`) is JAX's to read and write; the autotuner's picks and the kernels' lowerings, files of the host's, then stay in Dew's local directory where the process can write it. A cache keeps every program, small and fast ones too, a directory you name as well as Dew's own, unless you set JAX's thresholds (`jax_persistent_cache_min_compile_time_secs`, `jax_persistent_cache_min_entry_size_bytes`), and any of JAX's cache settings you set, in the environment or on `jax.config`, are kept.

## Preparing TFDS data

Training reads prepared TFDS ArrayRecords and does not import TensorFlow. Preparing a dataset does need TensorFlow and sometimes dataset-specific packages (Oxford Flowers reads its label files with SciPy). TFDS 4.9.10 also imports `importlib_resources` while it prepares a dataset but only declares it for Python before 3.9, so the command installs it too.

Preparation is explicit: call TFDS.provision(), pass provision=True to load, or run dew data provision tfds://mnist. Those choices can download data. Indexed reads otherwise require prepared ArrayRecords and name the missing artifact. TensorFlow 2.21.0 has no Python 3.14 wheels, so prepare in a separate Python 3.13 environment when needed:

```bash
uv venv --python 3.13 .venv-tfds-prepare
uv pip install --python .venv-tfds-prepare/bin/python \
    tensorflow-datasets==4.9.10 tensorflow==2.21.0 scipy importlib_resources
export TFDS_DATA_DIR="$HOME/tensorflow_datasets"
.venv-tfds-prepare/bin/python - <<'PY'
import shlex
import tensorflow_datasets as tfds

builder = tfds.builder("oxford_flowers102", try_gcs=False)
builder.download_and_prepare(
    file_format="array_record",
    download_config=tfds.download.DownloadConfig(try_download_gcs=False),
)
print("export DEW_FLOWERS_PATH=" + shlex.quote(str(builder.data_dir)))
PY
```

The script prints the prepared version directory. Run that export line in the training shell and bind it as the TFDS Source's path:

```python
import os
from dew.data import TFDS, images, presets

flowers = TFDS("oxford_flowers102", split="all", path=os.environ["DEW_FLOWERS_PATH"])
train, val = flowers.holdout(records=16)
caption = images.caption("a photo of a {label}")
data = train.shuffle(seed=0).repeat().pipe(presets.images, 64, batch=4, augment=True, caption=caption)
held = val.pipe(presets.images, 64, batch=4, caption=caption)
```

The `images` preset takes its caption's class names from TFDS's class-label metadata. Missing shards are named errors. Non-local, non-GCS TFDS stores currently require an explicit local provision mirror; they are not silently materialized.

## Building the documentation

The site at [dewml.dev](https://dewml.dev) is built from `docs/`, the notebooks in `tutorials/` with their recorded outputs, and API pages generated from the docstrings in `src/dew`. It needs the Node release `engines` names in `site/package.json`, [pnpm](https://pnpm.io) and uv:

```bash
cd site
pnpm install
pnpm build
pnpm preview
```

`pnpm build` fails on a broken link, a notebook that records an error it does not declare, a public module without an API page, or a model family the supported-models page does not list; a notebook cell that recorded no output is shown without one, and named in the build's log. `pnpm dev` serves the site with live reload.
