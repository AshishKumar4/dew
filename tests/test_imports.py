"""Every module of dew imports as the first thing a fresh interpreter does.

An import cycle only shows when a module is the first of its cycle to load:
`import dew.nn.multimodal` in a fresh process met `dew.nn.backbones`,
whose diffusion transformers imported `dew.diffusion`, whose masked-token
process imported `dew.nn.multimodal` again, half initialized. Imports from
inside the suite never hit it, since `dew` is already loaded.
"""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import dew
from tools import gen_exports

SOURCE = Path(dew.__file__).parent.parent


STORES = ("gcsfs", "s3fs", "aiobotocore", "botocore", "aiohttp", "huggingface_hub", "pyarrow", "pandas")
"""The stores' clients and Arrow, which a run's configuration, the data layer's types among it, imports none
of (`FOREIGN`): a run imports them where it first reads a store of theirs (`dew.data.storage`'s
`is_filesystem` asks of a filesystem stating its protocol alone), a file through Arrow
(`dew.data.sources.files`) or a URL (`dew.data.sources.urls`) (row 5556: a second or more of `import
dew.config` before any data is read)."""


IMAGE_GENERATION = ("dew.data.images", "dew.data.audio", "dew.data.video", "dew.diffusion.presets",
                    "dew.nn.vision", "dew.nn.autoencoders", "dew.objectives.diffusion",
                    "dew.inference.images",
                    *(f"dew.nn.backbones.{name}" for name in (
                        "dit", "edm2", "flux", "flux2", "mmdit", "qwen_image", "sd3", "ssm_dit", "unet",
                        "unet3d", "unet_condition", "uvit", "video_dit", "wan", "z_image")))
"""Image generation's and media's modules: shared diffusion math (`dew.diffusion.process`, its schedules)
and text encoders are any domain's."""

LAUNCH_MACHINERY = ("dew.nn.kernels.tuning",)
"""What a kernel's launch runs on, Dew's launch base over tokamax's ops (`tuning.KernelOp`): loaded where a
kernel first launches or derives its config, never by a run's configuration (row 5556: `import dew.config`
loaded it through ten launch modules). tokamax itself is `import dew`'s, which makes its JAX user contexts
beside Dew's before any trace (`dew._cache._tokamax_contexts`, row 6133)."""

FOREIGN = {
    "dew.config": (*IMAGE_GENERATION, "dew.objectives.lm", "dew.decision",
                   "dew.nn.backbones.causal_transformer", *LAUNCH_MACHINERY, *STORES),
    "dew.config.lm": IMAGE_GENERATION,
    "dew.config.diffusion": ("dew.nn.backbones.causal_transformer", "dew.nn.mla", "dew.objectives.lm",
                             "dew.data.chat"),
    "dew.decision.config": tuple(name for name in IMAGE_GENERATION if name != "dew.nn.vision"),
}
"""Each run configuration's module and the modules outside its domain it must not import: an LM's no image
diffusion, vision tower, autoencoder or media data; a diffusion model's no decoder language model or chat
data, its text encoders' decoder blocks its own; a decision task's no image generation or autoencoder,
the vision towers its multimodal reader reads its own (row 2042); and the shared modules an objective, a
sampler or a model imports (row 2043): a LoRA reads a stack's layer names, not its plan's mixers; a
sampler's tokens and rounding stream and a saved run's record are the categorical's, the precision's and
the records' own, not an objective's; and a source's causality walk reads the programs an equation runs
as `dew.nn.programs` reads them, not as training's compiled program does (row 3959)."""
FOREIGN |= {"dew.lora": ("dew.nn.backbones.layer_plan", "dew.nn.mixer_base", "dew.objectives"),
            "dew.sampling.text": ("dew.objectives",),
            "dew.sampling.strategies": ("dew.objectives",),
            "dew.inference.tasks": ("dew.objectives",),
            "dew.interop.sequence_causality": ("dew.training",)}
# The one table of component kinds, typed by its members' bases under TYPE_CHECKING alone, imports no feature
# package as it runs: a member is its import path, imported when it is read (row 4266).
FOREIGN |= {"dew.registry": (
    "dew.nn", "dew.data", "dew.inputs", "dew.objectives", "dew.training", "dew.inference", "dew.interop",
    "dew.rl", "dew.decision", "dew._cli", "dew.config", "dew.checkpoints", "dew.diffusion", "dew.sampling",
    "dew.eval", "dew.lora", "dew.quantization", "dew.telemetry", "dew.io", "dew._cleanup", "dew.figures",
    "dew.optim")}
# A model's quantization, which loading, adapters and serving read, starts no trainer; the conditioning inputs
# read no release's storage, the encoders that bind a released checkpoint dew.interop's (row 5996).
# A Dense layer's projection routes its launch by its selector, which imports the template toolkit where a
# launch runs, not as it loads: an edit to the toolkit re-runs none of a Dense layer's tests (the test cache's
# executed units; train 1108 re-ran 3,891 rows for one, 518 of 759 files loading the toolkit).
FOREIGN |= {"dew.nn.dense": tuple(f"dew.nn.kernels.templates.{name}" for name in (
    "mosaic", "bundles", "fed", "rings", "bodies", "mosaic_sm80", "mosaic_sm90", "mosaic_sm100", "mosaic_tpu",
    "gemm.mosaic_gpu"))}
FOREIGN |= {"dew.quantization": ("dew.training",),
            **dict.fromkeys(("dew.inputs.condition", "dew.inputs.diffusion", "dew.inputs.encoders",
                             "dew.inputs.spec"), ("dew.interop",))}

# The targets' facts are a leaf (`dew.nn.kernels.targets`): a derivation priced by them reads no device,
# choice or report, so its code digest is the facts' and not the kernels' dispatch's (the derivation
# store's, `dew._code`).
FOREIGN |= {"dew.nn.kernels.targets": ("dew.nn.kernels.generation", "dew.nn.kernels.templates",
                                       "dew.nn.kernels.tuning", "dew.nn.projections", "dew.nn.precision")}
# An equation's work (`templates.operation_work`) is priced by the target a caller resolves, a correctly
# rounded division's by its stated count, without the counter, the dispatch or the division's own closure.
FOREIGN |= {"dew.nn.kernels.templates.operation_work": ("dew.nn.kernels.templates.emission",
                                                        "dew.nn.kernels.generation", "dew.nn.division",
                                                        "dew.nn.derivatives", "dew.nn.precision"),
            "dew.nn.division_primitive": ("dew.nn.division", "dew.nn.binades", "dew.nn.derivatives")}
FOREIGN |= {"dew.nn.kernels.templates.cost": ("dew.nn.kernels.generation",
                                              "dew.nn.kernels.templates.resources")}
# A product's mode (`templates.product_modes`) is priced from the targets' facts and JAX's precision values
# (`dew.nn.precision_values`) alone, without the precision seams or the kernels' dispatch.
FOREIGN |= {"dew.nn.precision_values": ("dew.nn.precision", "dew.nn.kernels"),
            "dew.nn.kernels.templates.product_modes": ("dew.nn.precision", "dew.nn.kernels.generation",
                                                       "dew.nn.kernels.templates.product",
                                                       "dew.nn.kernels.templates.emission")}
# A marked span's kinds and its primitive (`dew.nn.derivative_kinds`) and the placements a walk reads as the
# identity (`templates.placements`) are leaves of their own, read without the declarations or layout rules.
FOREIGN |= {"dew.nn.derivative_kinds": ("dew.nn.derivatives", "dew.nn.programs", "dew.nn.kernels"),
            "dew.nn.kernels.templates.placements": ("dew.nn.kernels.templates.layout", "dew.nn.derivatives",
                                                    "dew.nn.programs", "dew.nn.kernels.generation")}

# An activation's every user (a schedule's flow among them) loads no kernel until it asks a fused product
# (`dew.nn.activations.gated_product`), so a toolkit edit re-keys none of its tests (row 6740's cache warmth).
FOREIGN |= {"dew.nn.activations": ("dew.nn.kernels",)}
# Attention routing and linear layers load no GPU template mainloop or ring machinery on import: the
# mainloops import inside the functions that derive or launch them (FS-IMPORT-CHAIN).
_ATTENTION_MAINLOOPS = (
    "dew.nn.kernels.templates.mosaic",
    "dew.nn.kernels.templates.bundles",
    "dew.nn.kernels.templates.rings",
    "dew.nn.kernels.templates.bodies",
    "dew.nn.kernels.templates.attention_mosaic",
    "dew.nn.kernels.templates.attention_decode",
    "dew.nn.kernels.templates.attention_triton",
    "dew.nn.kernels.templates.attention_portable",
)
FOREIGN |= dict.fromkeys(
    ("dew.nn.attention", "dew.nn.attention_kernels", "dew.nn.kernels.templates.attention_route",
     "dew.nn.kv_cache"),
    _ATTENTION_MAINLOOPS,
)


# The bundles a GPU launch composes load no TPU toolkit: Mosaic TPU's bundle loads where a TPU launch composes
# it, so a TPU template's edit re-keys none of the GPU and CPU tests that compose a GPU bundle (2,592 of them
# in train 1126's cache keys).
FOREIGN |= {"dew.nn.kernels.templates.bundles": ("dew.nn.kernels.templates.mosaic_tpu",)}


@pytest.mark.parametrize("module", sorted(FOREIGN))
def test_a_module_imports_its_own_domain_alone(module):
    """A run configuration's or a shared module's module imports, in a fresh interpreter, none of the
    modules outside its domain (`FOREIGN`): a change there re-runs none of its tests."""
    script = f"""
import json, sys
import {module}
print(json.dumps(sorted(sys.modules)))
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    loaded = json.loads(run.stdout.splitlines()[-1])
    foreign = FOREIGN[module]
    assert [name for name in loaded
            if name in foreign or name.startswith(tuple(f"{prefix}." for prefix in foreign))] == []


@pytest.mark.parametrize("module", ["dew.nn.precision", "dew.nn.derivatives"])
def test_a_primitive_owner_registers_no_triton_lowering_as_it_is_imported(module):
    """A module owning primitives, imported in a fresh interpreter, leaves Pallas Triton's lowering rules
    holding none of Dew's primitives: their Triton lowerings register on a launch's first pallas_call
    (`dew.nn.kernels.launches`, row 9794), so no Triton kernel lowers only where another module was imported
    first. Read from the registry itself, which `import dew` loads with tokamax (row 6133)."""
    script = f"""
import json, sys
import {module}
from jax.extend.core import Primitive
from jax._src.pallas.triton import lowering
# Each primitive a Dew module holds, by itself or in a table of them (`dew.algebra.scaled.MADE`).
owned = {{id(value): f"{{loaded}}.{{value.name}}" for loaded, held in list(sys.modules.items())
          if loaded.startswith("dew") for each in list(vars(held).values())
          for value in (each.values() if isinstance(each, dict) else (each,))
          if isinstance(value, Primitive)}}
print(json.dumps(sorted(owned[id(rule)] for rule in lowering.triton_lowering_rules if id(rule) in owned)))
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == []


def test_a_lazy_packages_listing_names_what_it_exports():
    """Each lazily exporting package, every one that declares its exports (`gen_exports.packages`), lists
    every name it exports to `dir()`, which an editor and an interpreter complete from, though it has
    imported none of them (rows 3206, 3217)."""
    packages = [".".join(path.parent.relative_to(SOURCE).parts)
                for path in gen_exports.packages(SOURCE / "dew")]
    script = (f"import importlib\nmissing = {{}}\nfor package in {packages!r}:\n"
              "    module = importlib.import_module(package)\n"
              "    missing[package] = sorted(set(module.__all__) - set(dir(module)))\n"
              "assert not any(missing.values()), missing\n")
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)})


DIVIDED = """
import os, sys
if sys.argv[1]:
    # A program naming its platforms on JAX's live config before it imports Dew (row 12070).
    import jax
    jax.config.update("jax_platforms", sys.argv[1])
import dew
from dew._devices import flags_hold
flags = os.environ.get("XLA_FLAGS", "")
print("-nvptx-prec-divf32=2" in flags, flags_hold(flags) if flags else None)
"""
"""`import dew` in a process of its own, printing whether XLA's backend options ask exact GPU fp32 division
and whether its flags hold for every runtime XLA loads (`dew._devices.flags_hold`)."""


@pytest.mark.parametrize(("platforms", "configured", "tpu"), [
    ({"JAX_PLATFORMS": "tpu,cpu"}, "", True), ({"JAX_PLATFORMS": "tpu"}, "", True),
    ({"JAX_FORCE_TPU_INIT": "1"}, "", True), ({}, "tpu,cpu", True),
    ({"JAX_PLATFORMS": "cuda,cpu"}, "", False), ({"JAX_PLATFORMS": "cpu"}, "", False),
    ({"TPU_LIBRARY_PATH": "libtpu"}, "", None)],
    ids=["tpu-and-cpu", "tpu", "forced-tpu-vm", "tpu-on-jax-config", "cuda", "cpu-compiling-for-cuda",
         "libtpu-detected-on-the-bus"])
def test_importing_dew_asks_exact_division_of_the_cuda_compiler_alone(tmp_path, platforms, configured, tpu):
    """`import dew` passes XLA's backend options its GPU fp32 division (`-nvptx-prec-divf32=2`,
    `dew._devices.divide_exactly`) where the CUDA plugin is installed and compiles the process's programs:
    a GPU's, a CPU process's compiling ahead for compile-only GPUs, and one with libtpu where no TPU chip is
    on this host's bus (None: whether one is, read as the process reads it, row 12084), Cloud TPU's
    detection read from the hardware without importing JAX, so the flags it passes hold for every runtime
    (rows 12069, 12071); never where a TPU opens, its platforms named in the environment or on
    JAX's live config (row 12070), or forced, whose LLVM has no NVPTX backend and exits the process on the
    unknown option as it compiles a host-offloaded step (row 12017: main's v5e and v6e tiers died there, no
    traceback). Without the CUDA plugin (an install off Linux x86_64) it asks none anywhere."""
    from dew._devices import cuda_plugin

    if tpu is None:
        from dew.clusters import tpu_chips

        tpu = tpu_chips() > 0

    environ = {name: value for name, value in os.environ.items()
               if name not in ("JAX_PLATFORMS", "JAX_FORCE_TPU_INIT", "TPU_LIBRARY_PATH", "XLA_FLAGS")}
    if "TPU_LIBRARY_PATH" in platforms:
        library = tmp_path / "libtpu.so"
        library.write_bytes(b"")
        platforms = {"TPU_LIBRARY_PATH": str(library)}
    run = subprocess.run([sys.executable, "-c", DIVIDED, configured], capture_output=True, text=True,
                         timeout=120, env={**environ, **platforms, "PYTHONPATH": str(SOURCE)})
    assert run.returncode == 0, run.stderr
    divided, held = run.stdout.split()[-2:]
    assert divided == str(cuda_plugin() and not tpu), run.stdout
    if divided == "True" and not configured:
        assert held == "True", run.stdout


def test_the_release_version_is_read_from_a_module_import_dew_does_not_run():
    """`dew.__version__` comes from `dew._version`, imported when the version is first read, and the package
    metadata takes it from there: a release's bump then changes no module `import dew` executes, whose top
    level every test file's CI key covers (train 396: the 0.1.0 to 0.2.0 line in src/dew/__init__.py re-keyed
    every row of its suite, 0.0% reused, where nothing a test reads had changed)."""
    script = ("import sys\nimport dew\n"
              "assert 'dew._version' not in sys.modules, 'import dew ran the version module'\n"
              "version = dew.__version__\n"
              "assert sys.modules['dew._version'].__version__ == version\n")
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    metadata = tomllib.loads((SOURCE.parent / "pyproject.toml").read_text())
    assert metadata["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "dew._version.__version__"}




POOLED = """
import json, os
import dew
from absl import flags
from dew._devices import FRACTIONS, cuda_plugin, preallocate_gpu_pool
imported = [os.environ.get(name) for name in FRACTIONS]
parsed = flags.FLAGS.is_parsed()
preallocate_gpu_pool()
print(json.dumps([cuda_plugin(), imported, [os.environ.get(name) for name in FRACTIONS], parsed]))
"""
"""`import dew` in a process of its own on a host with JAX's CUDA plugin, printing the GPU pool's fraction and
whether Abseil's flags read as parsed after it, then the fraction a training process's preparation writes."""


def test_importing_dew_leaves_the_gpu_pool_and_abseils_flags_as_the_process_had_them(tmp_path):
    """`import dew` writes no GPU pool fraction where JAX's CUDA plugin is installed (row 15456: it held every
    importing process to 95%, one that trained nothing or shared its GPU among them) and marks no Abseil
    flag parsed (row 15457: it parsed them for the whole process, for Grain, which reads its own); a training
    process's preparation writes Dew's 95% (`preallocate_gpu_pool`)."""
    plugin = tmp_path / "plugins" / "jax_plugins" / "xla_cuda12"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("def initialize():\n    pass\n")
    env = {name: value for name, value in os.environ.items()
           if name not in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_CLIENT_MEM_FRACTION", "DEW_POOL_WRITTEN")}
    env |= {"JAX_PLATFORMS": "cpu", "PYTHONPATH": os.pathsep.join((str(SOURCE), str(tmp_path / "plugins")))}
    ran = subprocess.run([sys.executable, "-c", POOLED], env=env, capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    plugged, imported, prepared, parsed = json.loads(ran.stdout.splitlines()[-1])
    assert plugged and imported == [None, None] and not parsed
    assert sorted(prepared, key=str) == ["0.95", None]


WORKERS = """
import json
import sys
import grain._src.core.profiler as profiler
import grain.python as grain
from absl import flags
from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.handed import native_loader
from dew.data.pipeline import Pipeline

# As a jaxlib whose profiler has subprocess hooks loads Grain's profiler (grain 0.2.18 core/profiler.py).
profiler._framework, profiler._subprocess_hooks_loaded = "jax", True
rows = [{"x": index} for index in range(8)]
if sys.argv[1] == "chain":
    pipeline = Pipeline(Memory(rows)).workers(2).batch(4)
    reader = compile(pipeline, read="memory", loading=Loading(workers=0)).train(DataPartition())
else:
    handed = grain.MapDataset.source(rows).batch(4).to_iter_dataset().mp_prefetch(
        grain.MultiprocessingOptions(num_workers=2))
    reader = native_loader(handed).train(DataPartition())
print(json.dumps([sorted(next(reader)["x"].tolist()), flags.FLAGS.is_parsed()]))
"""
"""A program that never parsed Abseil's flags reading Grain's worker processes' batches, Grain's profiler
loaded with JAX's subprocess hooks: a Dew chain's loader that starts them (`chain`), or a Grain dataset of the
caller's own that starts its own (`mp_prefetch`), handed to a run as it is (`native_loader`); printing its
first batch and whether the flags read as parsed after."""


@pytest.mark.parametrize("started", ["chain", "handed"])
def test_a_loader_starts_grains_workers_in_a_program_that_never_parsed_abseils_flags(started):
    """A loader that reads Grain's worker processes' batches reads them in a program that never parsed
    Abseil's flags, where JAX's profiler has subprocess hooks and Grain reads its worker-profiling flag as it
    starts them: a Dew chain's loader that starts them, and a run's reader of a Grain dataset handed to it as
    it is that starts its own, mark the flags parsed first (row 15457's review: a four-host gang's every
    rank stopped at UnparsedFlagAccessError once `import dew` no longer parsed them; row 15509: a handed
    dataset's still did)."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}
    ran = subprocess.run([sys.executable, "-c", WORKERS, started], env=env, capture_output=True, text=True,
                         timeout=300)
    assert ran.returncode == 0, ran.stderr[-3000:]
    batch, parsed = json.loads(ran.stdout.splitlines()[-1])
    assert len(batch) == 4 and parsed
