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
# Native Rust hardware facts and pricing (`dew._rime.facts`) stay JAX-free and independent of kernel
# dispatch or templates; equation work and product modes (`dew._rime.op_work`) stay independent of the
# counter, precision seams, division closures, and template emitters.
FOREIGN |= {"dew._rime.facts": ("dew.nn.kernels.generation", "dew.nn.kernels.templates.resources",
                                "dew.nn.kernels.templates", "dew.nn.kernels.tuning"),
            "dew._rime.op_work": ("dew.nn.kernels.templates.emission", "dew.nn.kernels.generation",
                                  "dew.nn.division", "dew.nn.derivatives", "dew.nn.precision",
                                  "dew.nn.kernels.templates.product"),
            "dew.nn.division_primitive": ("dew.nn.division", "dew.nn.derivatives"),
            "dew.nn.precision_values": ("dew.nn.precision", "dew.nn.kernels")}
# A marked span's kinds and its primitive (`dew.nn.derivative_kinds`) and the placements a walk reads as the
# identity (`templates.placements`) are leaves of their own, read without the declarations or layout rules.
FOREIGN |= {"dew.nn.derivative_kinds": ("dew.nn.derivatives", "dew.nn.programs", "dew.nn.kernels"),
            "dew.nn.kernels.templates.placements": ("dew.nn.kernels.templates.layout", "dew.nn.derivatives",
                                                    "dew.nn.programs", "dew.nn.kernels.generation")}

# A launch's base, its derivations, its kernels' naming, Dew's program runner and a step's lowering load no
# kernel certification (`report`: a launch's kernels compiled alone), no reader of their binaries
# (`assembled`), and no opt-in tuning run (`tuning_run`), each loaded where a launch is certified, a binary is
# read or a run is tuned: an edit to any re-runs none of a model's tests.
FOREIGN |= dict.fromkeys(("dew.nn.kernels.tuning", "dew.nn.kernels.templates.base", "dew.nn.kernels.options",
                          "dew.nn.kernels.templates.refusals", "dew.nn.kernels.templates.compiling",
                          "dew.nn.kernels.templates.launch_names", "dew.nn.kernels.lowered",
                          "dew.training._lowering"),
                         ("dew.nn.kernels.templates.report", "dew.nn.kernels.templates.assembled",
                          "dew.nn.kernels.tuning_run"))
# The opt-in tuner loads no binary reader until a GPU candidate's binaries are read: a server settling its
# picks (`serving.resident_formats`) or a CPU run tunes nothing that reads one.
FOREIGN |= {"dew.nn.kernels.tuning_run": ("dew.nn.kernels.templates.assembled",)}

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


def with_cuda_plugin(tmp_path: Path, script: str, platform: str = "") -> list:
    """What `script` prints last, as JSON, from a process of its own on the CPU, JAX's CUDA plugin installed
    beside it and no pool's fraction named: put there by JAX_PLATFORMS, or by `platform`, which the script
    is given in its place."""
    plugin = tmp_path / "plugins" / "jax_plugins" / "xla_cuda12"
    plugin.mkdir(parents=True)
    (plugin / "__init__.py").write_text("def initialize():\n    pass\n")
    env = {name: value for name, value in os.environ.items()
           if name not in ("XLA_PYTHON_CLIENT_MEM_FRACTION", "XLA_CLIENT_MEM_FRACTION", "DEW_POOL_WRITTEN")}
    env |= {"JAX_PLATFORMS": "cpu", "PYTHONPATH": os.pathsep.join((str(SOURCE), str(tmp_path / "plugins")))}
    if platform:
        del env["JAX_PLATFORMS"]
    ran = subprocess.run([sys.executable, "-c", script, *([platform] if platform else [])], env=env,
                         capture_output=True, text=True, timeout=120)
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout.splitlines()[-1])


def test_importing_dew_leaves_the_gpu_pool_and_abseils_flags_as_the_process_had_them(tmp_path):
    """`import dew` writes no GPU pool fraction where JAX's CUDA plugin is installed (row 15456: it held every
    importing process to 95%, one that trained nothing or shared its GPU among them) and marks no Abseil
    flag parsed (row 15457: it parsed them for the whole process, for Grain, which reads its own); a training
    process's preparation writes Dew's 95% (`preallocate_gpu_pool`)."""
    plugged, imported, prepared, parsed = with_cuda_plugin(tmp_path, POOLED)
    assert plugged and imported == [None, None] and not parsed
    assert sorted(prepared, key=str) == ["0.95", None]


ELSEWHERE = """
import json, logging, sys
import jax
from dew._devices import cuda_plugin, pool_statement
from dew._process import pooled
warned = []
class Kept(logging.Handler):
    def emit(self, record):
        warned.append(record.getMessage())
logging.getLogger("dew").addHandler(Kept(logging.WARNING))
if sys.argv[1:]:
    jax.config.update("jax_platforms", sys.argv[1])
opened = jax.devices()
pooled(joins=False)
print(json.dumps([cuda_plugin(), pool_statement(opened[0]), warned]))
"""
"""A process whose backend opened before Dew prepared it, on the platform it names by argument or its
environment's, printing what it says of its GPU pool and what Dew warned of."""

BESIDE = """
import json, logging, sys
import jax
from jax._src import xla_bridge
from dew._process import pooled
from dew.training.memory import pool_record
warned = []
class Kept(logging.Handler):
    def emit(self, record):
        warned.append(record.getMessage())
logging.getLogger("dew").addHandler(Kept(logging.WARNING))
# JAX opens no backend of this name on a host whose GPUs it sees none of.
xla_bridge.hardware_utils.has_visible_nvidia_gpu = lambda: True
xla_bridge.register_backend_factory("cuda", xla_bridge.make_cpu_client)
jax.config.update("jax_platforms", sys.argv[1])
opened = jax.devices()
class Gpu:
    platform, device_kind, runtime_type = "gpu", "a stand-in", "stand-in"
    client = property(lambda self: self)
    def __init__(self, built):
        self.platform_version = built
    def local_devices(self):
        return [self]
    def memory_stats(self):
        return {"bytes_limit": 8, "bytes_in_use": 0}
pooled(joins=False)
print(json.dumps([*(pool_record([Gpu(built)]) for built in ("cuda 13", "rocm 60400")),
                  pool_record(opened[:1]), len(warned)]))
"""
"""A process that opened a CUDA backend, here a stand-in, beside the CPU's before Dew prepared it, in the
order its argument names them, printing what a plan over a GPU of CUDA's, one over a GPU of ROCm's and one
over the CPU record of their pool, and how often Dew warned."""


@pytest.mark.parametrize("named", [True, False], ids=["by its environment", "by JAX's own setting"])
def test_a_process_off_the_cuda_backend_states_no_pool_of_its_whatever_is_installed(tmp_path, named):
    """A process on another backend than XLA's CUDA (the CPU, as Rime's plugin) states that platform and no
    pool's share, and is not warned that its plans are held to JAX's 75% of each GPU, though JAX's CUDA
    plugin is installed: the backend JAX opened took no pool of XLA's, whatever chose it."""
    plugged, stated, warned = with_cuda_plugin(tmp_path, ELSEWHERE, "" if named else "cpu")
    assert plugged and stated == {"share": None, "source": "cpu"} and not warned


@pytest.mark.parametrize("platforms", ["cpu,cuda", "cuda,cpu"])
def test_a_plan_states_the_pool_of_its_own_devices_whichever_backend_is_the_default(tmp_path, platforms):
    """A plan over CUDA's devices in a process whose default backend is another it opened beside CUDA's
    states the share of each GPU JAX's pool took, and the process is warned its plans are held to it: read
    from the default backend, it stated the CPU's and no share, and warned of nothing (row 20098). A plan
    over the CPU's devices there, or over ROCm's, which JAX calls `gpu` too (row 20104), states no pool of
    CUDA's, though its plugin is installed."""
    gpus, rocm, cpus, warnings = with_cuda_plugin(tmp_path, BESIDE, platforms)
    assert gpus == {"limit": 8, "share": 0.75, "source": "jax"} and warnings == 1
    assert rocm == {"limit": 8, "share": None, "source": "rocm"}
    assert cpus == {"limit": None, "share": None, "source": "cpu"}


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
