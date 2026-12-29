# Installation

Dew's package name is `dewml` and its import name is `dew`.

<!-- BEGIN least Python (site/scripts/gen_install.py) -->
Dew runs on Linux x86_64 and Linux aarch64 with Python 3.12 or newer. CI tests Python 3.12 and 3.14.
<!-- END least Python -->

## The install script

```bash
curl -LsSf https://dewml.dev/install.sh | sh
```

The script shows the hardware it found (an NVIDIA GPU with its driver and the CUDA build that driver runs, a TPU VM or the CPU) and the Python environment that is active. It asks one question, where to install: the active environment, a new `.venv` in the current directory, a conda environment when conda is installed, or another path. Enter takes the first. It installs [uv](https://docs.astral.sh/uv/) with uv's own installer if uv is missing, prints the install command and runs it, then prints the dewml and JAX versions it installed, a command that lists the devices JAX sees, and how to activate the environment.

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

To install the current revision of the repository instead of the release, name it:

```bash
uv pip install "dewml @ git+https://github.com/AshishKumar4/dew" --extra-index-url https://pypi.dewml.dev/simple
```

Pin a commit, `"dewml @ git+https://github.com/AshishKumar4/dew@<commit>"`, to reproduce a run later. These installs resolve Dew's dependencies afresh. To install exact versions with every file's hash checked, run `sh tools/install_environment.sh cpu` (or `cuda12`, `cuda13`) in a checkout, which installs the lock CI uses and then the checkout.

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

`nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader` prints both. With several GPUs, the oldest SM counts. The minimums are those of the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) and of Table 3 in NVIDIA's [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html). NVIDIA's [forward-compatibility package](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html) (`cuda-compat`) lets an older driver run a newer CUDA, so a 570 driver with it runs the `cuda13` build. The [install script](https://dewml.dev/install.sh) chooses by the driver alone.

On a machine with an NVIDIA GPU, a run stops with `dew.training.CPUOnlyJax` if JAX opened on the CPU. The error names the install command that fixes it. To run on the CPU of a GPU machine on purpose, set `JAX_PLATFORMS=cpu` before Python starts. [Cloud TPUs](tpu.md) covers TPU provisioning.

### Dew's JAX build

<!-- BEGIN JAX requirement (site/scripts/gen_install.py) -->
Dew requires `jax>=0.12.2.post57,<0.12.3`.
<!-- END JAX requirement -->

Dew runs on its own build of JAX: upstream JAX's main branch plus fixes that Dew's kernels and compile path need and no JAX release has yet. The source is [AshishKumar4/jax](https://github.com/AshishKumar4/jax), and Dew's package index serves `jax`, `jaxlib` and the CUDA and PJRT plugins that the `cuda12` and `cuda13` extras install, all built from it. The index also serves Dew's releases, [Rime](https://rime.dewml.dev) and Dew's builds of Flax, Qwix and tokamax.

<!-- BEGIN Dew's JAX builds (site/scripts/gen_install.py) -->
Dew's CUDA and PJRT plugins are post57's on x86_64 and aarch64 (a GH200's Grace) alike, and the `kernel-compile` extra's (x86_64 only) are post57's. Dew ships jaxlib post57 on Linux x86_64 and post57 on Linux aarch64. The plugin client reads its native metadata, and libtpu 0.0.53 loads into it as into the stock one.
<!-- END Dew's JAX builds -->

The build is upstream JAX main of 2026-12-09 (`11e69865ff`) on XLA `4816cb7877`. It adds:

- Mosaic GPU kernels that launch as clusters and overlap with the kernel before them, compile for a GPU that is not attached, and report their registers, spills and shared memory.
- On Linux x86_64 and aarch64, XLA compiles each `rime.*` operation for the GPU with the compiler library in the installed `rime` wheel.
- Pallas Triton, which upstream removed and some of Dew's kernels still use.
- XLA fixes for rounding, fusion, ragged all-to-alls and out-of-memory errors, and faster fusion of long training steps.
- A persistent compilation cache whose keys agree across processes and change with the plugin build, and programs larger than 2 GiB.
- Fixes to staged custom derivatives, `shard_map` and `vmap` over mesh axes.

On Linux, post52 preserves GPU operations when a program also reads host tables. It keeps reduced and unreduced axes through `vmap`, preserves memory placement in DLPack transfers, and lets an active CUPTI reader finish before detaching.

With post53, `Device.memory_stats()` states `peak_allocated_bytes`, the most a device's client held at once, where its plugin reports it, and a CPU program read from the compilation cache can be serialized again.

With post54, a compiled program larger than 2 GiB is read back from the compilation cache; the builds before stored it, and the next process could abort reading it. A CPU program that sorts can be serialized after it has run.

With post55, a norm or a grouped product you choose to run on XLA keeps that choice for its own operations alone: the products around it still fuse on Rime, and the choice holds where XLA rewrites a grouped product as a loop.

With post56, the warning about composites declined after partitioning names only the ones Rime could not launch. A plain bfloat16 product, which Rime leaves to XLA by design on some GPUs, no longer appears in it.

With post57, two programs that differ only in the names they were traced under no longer share an entry of the compilation cache, so a profile or an HLO dump shows the names of the program you ran. Each program compiles once more the first time it runs under this build.

Each commit on the release branch (`release/<version>`) says what it fixes and why Dew needs it. A fix leaves the build once a JAX release has it.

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

The `vision` extra needs the CPU builds of PyTorch and torchvision, installed first and from the same index. From PyPI alone, Linux can get a CUDA build of torchvision beside a CPU PyTorch, and its import fails with `operator torchvision::nms does not exist`. Without the extra, multimodal checkpoints still load, but their processors raise an error when given images.

```bash
uv pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install 'dewml[interop,vision] @ git+https://github.com/AshishKumar4/dew' --extra-index-url https://pypi.dewml.dev/simple
```

The `profile` extra excludes XProf 2.23.2, which cannot be installed beside PyTorch 2.13 or later: it needs `setuptools<70` and PyTorch needs `setuptools>=77.0.3`.

On Linux, the `cuda12` and `cuda13` extras also install a kernel wheel that Dew builds: `dew-flash-attn-cu12` or `-cu13` holds FlashAttention-2 for SM 8.x and 12.0 GPUs and FlashAttention-3 for Hopper (SM 9.0). Dew runs it where it is the fastest kernel measured on that GPU and the call meets its requirements, and logs once when a call does not.

Dew derives each kernel's configuration from the GPU's facts and the call's shape, so no tuning is needed. An opt-in tuner times a few variants of each kernel on a free GPU and keeps the fastest for that GPU model: `python tools/kernel_picks.py`, or `Trainer(..., advanced=TrainerAdvanced(tune_kernels=True))`. Only runs that turn tuning on read its picks. [Kernels and precision](concepts/distributed.md#kernels-and-precision) says how Dew chooses the kernel for each call.

Dew needs its own build of tokamax. Upstream's releases pin `typeguard==2.13.3`, which tyro excludes, so installing one by hand breaks the command line of every recipe.

## Development install

```bash
git clone https://github.com/AshishKumar4/dew.git
cd dew
uv venv --python 3.14
source .venv/bin/activate
sh tools/install_environment.sh cpu   # cuda12 or cuda13 on a GPU host
```

The script installs `locks/cpu.txt` (or the CUDA lock), which pins every package of the `ci` extra with its hash, and then the checkout. CI and Dew's GPU machines install the same locks, and `tools/lock_environment.sh` regenerates them. PyTorch is there for the reference tests and the image processors only.

## Bumping JAX

Install the new pin's CUDA 13 lock in a fresh Linux environment (`sh tools/install_environment.sh cuda13`).

On a GPU, `python tools/gpu_profile_check.py --out out/profile-check` takes about a minute and checks that XProf still attributes device time to HLO operations.

## Compilation cache

Training runs and loaded tasks keep JAX's persistent compilation cache on by default, so a restart reads the programs the last run compiled. The cache is in `~/.cache/dew/xla/python3.X`, or `$XDG_CACHE_HOME/dew/xla/python3.X` when `XDG_CACHE_HOME` is set. It also holds the GPU autotuner's picks.

A server, a scorer and a generation task keep their programs as traced too, so a restart traces none of them again. A training run with a checkpoint directory keeps the step it compiled, so one you resume or start again there reaches its first step without tracing or compiling it. A program that runs code of your own, such as a model class or a sampling function you wrote, is traced by each process, which then reads its executable from the cache.

| To | Set |
|---|---|
| Use another directory or a bucket (`gs://...`) | `JAX_COMPILATION_CACHE_DIR`, or the run's `compilation_cache_dir` |
| Turn the cache off | `JAX_ENABLE_COMPILATION_CACHE=false` |
| Bound its size (it is unbounded by default) | `jax_compilation_cache_max_size` |
| Skip small or fast programs, which are kept by default | `jax_persistent_cache_min_compile_time_secs`, `jax_persistent_cache_min_entry_size_bytes` |

Hosts with different CPUs or CUDA plugins can share one directory, because each program's key includes both. Python versions cannot share one: JAX compresses its entries differently on Python 3.14, which is why the default directory names the version. With a bucket, the autotuner's picks and lowered kernels stay in the local directory.

In a pool of processes, only process 0 writes the cache, so every process must read the same directory. Dew checks this when the pool forms. Processes on one host, or on hosts with a shared home directory, cache by default. Hosts with separate disks compile on every run unless `compilation_cache_dir` names storage they share.

## Preparing TFDS data

Training reads prepared TFDS ArrayRecords and does not import TensorFlow. Preparing a dataset does need TensorFlow and sometimes dataset-specific packages (Oxford Flowers reads its label files with SciPy). TFDS 4.9.10 also imports `importlib_resources` while it prepares a dataset but only declares it for Python before 3.9, so the command installs it too.

`Trainer.fit` prepares the datasets it reads, which can download data and needs TensorFlow installed. To prepare one ahead of time, run `dew data provision tfds://mnist` or call `TFDS(...).provision()`. TensorFlow 2.21.0 has no Python 3.14 wheels, so on Python 3.14 prepare the data in a separate environment:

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

The script prints an `export` line with the prepared directory. Run it in the training shell, and pass the directory as the source's `path`:

```python
import os
from dew.data import TFDS, images, presets

flowers = TFDS("oxford_flowers102", split="all", path=os.environ["DEW_FLOWERS_PATH"])
train, val = flowers.holdout(records=16)
caption = images.caption("a photo of a {label}")
data = train.shuffle(seed=0).repeat().pipe(presets.images, 64, batch=4, augment=True, caption=caption)
held = val.pipe(presets.images, 64, batch=4, caption=caption)
```

The caption's class names come from TFDS's own label metadata. A TFDS dataset on remote storage other than Google Cloud Storage is copied to a local directory before it is read.

## Building the documentation

The site at [dewml.dev](https://dewml.dev) is built from `docs/`, the notebooks in `tutorials/` with their recorded outputs, and API pages generated from the docstrings in `src/dew`. It needs the Node release `engines` names in `site/package.json`, [pnpm](https://pnpm.io) and uv:

```bash
cd site
pnpm install
pnpm build
pnpm preview
```

`pnpm build` fails on a broken link, a notebook that records an error it does not declare, a public module without an API page, or a model family the supported-models page does not list; a notebook cell that recorded no output is shown without one, and named in the build's log. `pnpm dev` serves the site with live reload.
