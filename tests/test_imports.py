"""Every module of dew imports as the first thing a fresh interpreter does.

An import cycle only shows when a module is the first of its cycle to load:
`import dew.nn.multimodal` in a fresh process met `dew.nn.backbones`,
whose diffusion transformers imported `dew.diffusion`, whose masked-token
process imported `dew.nn.multimodal` again, half initialized. Imports from
inside the suite never hit it, since `dew` is already loaded.
"""
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import dew
from tools import gen_exports

SOURCE = Path(dew.__file__).parent.parent


def test_unconditional_sampling_and_weight_io_need_no_optional_backends(tmp_path):
    """Image sampling and safetensors round-trip run with optional imports refused."""
    script = r'''
import importlib.abc
import sys

class Unavailable(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'transformers', 'torch', 'tokenizers', 'cv2', 'grain', 'orbax'}:
            raise ImportError(f'optional backend {fullname} is unavailable')

sys.meta_path.insert(0, Unavailable())
import dew
import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
from dew.inputs import Field, InputSpec
from dew.interop import load_params, save_params
from dew.inference import TextToImage
from dew.sampling import Euler

class Zero(nn.Module):
    def __call__(self, x, time, train=False):
        return jnp.zeros_like(x)

weights = {'params': {'weight': np.arange(8, dtype=np.float32)}}
save_params(weights, sys.argv[1])
restored = load_params(sys.argv[1])
np.testing.assert_array_equal(restored['params']['weight'], weights['params']['weight'])
pipe = TextToImage(Zero(), Process(FlowMatchingScheduler(), DirectPredictionTransform()),
                   InputSpec(Field('image', (2, 2, 1))),
                   {}, steps=1, guidance=None, solver=Euler())
result = pipe('', key=0).host()
assert result.images.shape == (1, 2, 2, 1)
np.testing.assert_array_equal(result.images, np.zeros((1, 2, 2, 1), np.float32))
'''
    run = subprocess.run([sys.executable, "-c", script, str(tmp_path / "weights.safetensors")],
                         capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=60)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("named", ["DEW_STORAGE_CONFIG", "DEW_CONFIG_DIR"])
def test_importing_the_data_layer_reads_no_configuration_and_its_workers_run(tmp_path, named):
    """Importing dew.data reads no storage configuration, so a broken one, named by its own variable
    or found in Dew's configuration directory as every configuration of Dew's is, fails the first
    store that resolves, not the import, yet registers Dew's bounded cache, through which fsspec reads
    a file before any store resolves; and a data pass with worker processes runs in a program that
    never parsed absl's flags (`import dew` marks them parsed, as absl.app would)."""
    broken = tmp_path / "storage.toml"
    broken.write_text("this is not toml [")
    script = r"""
import numpy as np
import dew.data
import fsspec
import tempfile
fsspec.filesystem("memory").pipe("/dewcache-probe/value", b"cached bytes")
with fsspec.open("dewcache::memory://dewcache-probe/value", "rb",
                 dewcache={"cache_storage": tempfile.mkdtemp()}) as file:
    cached = file.read().decode()
from dew.data.pipeline import Pipeline
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.sources import Memory
from dew.data.storage import Store
import json
try:
    Store("memory://x").resolve()
except Exception as error:
    refused = type(error).__name__
data = compile(Pipeline(Memory([{"id": np.int32(i)} for i in range(8)])).repeat(1).batch(2),
               read="memory", loading=Loading(workers=2, threads=1, read_buffer=0, worker_buffer=1))
reader = data.train(DataPartition())
print(json.dumps({"refused": refused, "cached": cached,
                  "ids": sorted(int(v) for batch in reader for v in batch["id"])}))
reader.close()
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=600,
                            env={**os.environ, "PYTHONPATH": str(SOURCE), "JAX_PLATFORMS": "cpu",
                                 named: str(broken if named == "DEW_STORAGE_CONFIG" else tmp_path)})
    assert result.returncode == 0, result.stderr[-2000:]
    reported = json.loads(result.stdout.splitlines()[-1])
    assert reported == {"refused": "TOMLDecodeError", "cached": "cached bytes", "ids": list(range(8))}


def test_the_data_layer_registers_its_cache_protocol_without_importing_storage_and_over_another():
    """Importing dew.data registers `dewcache::` by its class's name and imports no storage module, which a
    URL naming the protocol imports; where another class was registered under the name first, Dew's takes
    its place."""
    script = r"""
import json, sys
import fsspec
from fsspec.implementations.memory import MemoryFileSystem
if sys.argv[1] == "before":
    fsspec.register_implementation("dewcache", MemoryFileSystem, clobber=True)
import dew.data
imported = "dew.data.storage" in sys.modules
print(json.dumps({"storage": imported, "class": fsspec.get_filesystem_class("dewcache").__name__}))
"""

    def run(order: str) -> dict:
        result = subprocess.run([sys.executable, "-c", script, order], capture_output=True, text=True,
                                timeout=300, env={**os.environ, "PYTHONPATH": str(SOURCE),
                                                  "JAX_PLATFORMS": "cpu"})
        assert result.returncode == 0, result.stderr[-2000:]
        return json.loads(result.stdout.splitlines()[-1])

    assert run("none") == {"storage": False, "class": "BoundedFileCache"}
    assert run("before") == {"storage": True, "class": "BoundedFileCache"}


def test_a_chain_that_packs_nothing_compiles_and_reads_importing_no_packer(tmp_path):
    """A chain that packs nothing, read from its store and from a generation it published, compiles and
    reads without importing the packer or its placements, whose changes then reach none of its tests (the
    test cache keys the modules a test imports)."""
    script = r"""
import json, sys
import numpy as np
from dew.data.cache import Cache
from dew.data.compile import publish, validation
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline
from dew.data.sources import Memory
loading = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)
prefix = Pipeline(Memory([{"id": np.int32(i)} for i in range(8)]))
generation = publish(prefix, Cache(sys.argv[1]), read="indexed", loading=loading)
read = []
# One pass each, in order (a validation read's).
for chain in (prefix, prefix.cache(generation)):
    reader = validation(chain, batch=2, read="indexed", loading=loading)(DataPartition())
    read.append(sorted(int(value) for batch in reader for value in batch["id"]))
    reader.close()
print(json.dumps({"read": read, "imported": sorted(name for name in ("dew.data.packing", "dew.data.placement")
                                                   if name in sys.modules)}))
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path / "cache")], capture_output=True,
                            text=True, timeout=600, env={**os.environ, "PYTHONPATH": str(SOURCE),
                                                         "JAX_PLATFORMS": "cpu"})
    assert result.returncode == 0, result.stderr[-2000:]
    assert json.loads(result.stdout.splitlines()[-1]) == {"read": [list(range(8))] * 2, "imported": []}


@pytest.mark.parametrize("module", ["dew.config", "dew.training.budget"])
def test_a_config_or_a_package_imports_no_trainer_until_a_run_trains(module):
    """A run's configuration reads its dataclasses' types and none of the trainer, which a run reads
    where it trains (`RunConfig.train`), and a module of the training layer reads that module, its
    package's names imported as they are used: each imports in a fresh interpreter without
    `dew.training.trainer`."""
    script = f"""
import json
import sys
import {module}
print(json.dumps("dew.training.trainer" in sys.modules))
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) is False



STORES = ("gcsfs", "s3fs", "aiobotocore", "botocore", "aiohttp", "huggingface_hub", "pyarrow", "pandas")
"""The stores' clients and Arrow, which a run imports where it first reads a store of theirs, an Arrow table
or a URL (row 5556: a second or more of `import dew.config` before any data is read)."""


def test_a_run_configuration_imports_no_stores_client_until_a_run_reads_one():
    """A run's configuration, the data layer's types among it, imports none of the stores' clients or Arrow
    (`STORES`), in a fresh interpreter: they load where a run reads a store of theirs (`dew.data.storage`'s
    `is_filesystem` asks of a filesystem stating its protocol alone), a file through Arrow
    (`dew.data.sources.files`) or a URL (`dew.data.sources.urls`)."""
    script = f"""
import json
import sys
import dew.config
print(json.dumps(sorted(name for name in sys.modules if name.partition(".")[0] in {STORES!r})))
"""
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) == []

IMAGE_GENERATION = ("dew.data.images", "dew.data.audio", "dew.data.video", "dew.diffusion.presets",
                    "dew.nn.vision", "dew.nn.autoencoders", "dew.objectives.diffusion",
                    "dew.inference.images",
                    *(f"dew.nn.backbones.{name}" for name in (
                        "dit", "edm2", "flux", "flux2", "mmdit", "qwen_image", "sd3", "ssm_dit", "unet",
                        "unet3d", "unet_condition", "uvit", "video_dit", "wan", "z_image")))
"""Image generation's and media's modules: shared diffusion math (`dew.diffusion.process`, its schedules)
and text encoders are any domain's."""

LAUNCH_MACHINERY = ("tokamax", "dew.nn.kernels.tuning")
"""What a kernel's launch runs on, tokamax's ops and Dew's launch base over them (`tuning.KernelOp`): loaded
where a kernel first launches or derives its config, never by a run's configuration (row 5556: `import
dew.config` loaded tokamax through ten launch modules, about 1.3 s of a start)."""

FOREIGN = {
    "dew.config": (*IMAGE_GENERATION, "dew.objectives.lm", "dew.decision",
                   "dew.nn.backbones.causal_transformer", *LAUNCH_MACHINERY),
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
                             "dew.inputs.spec"), ("dew.interop",)),
            # Primitive owners register Pallas Triton lowerings lazily on first pallas_call (row 9794).
            **dict.fromkeys(("dew.nn.precision", "dew.nn.derivatives"), ("jax._src.pallas.triton",))}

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


@pytest.mark.parametrize(("package", "read"), [("dew.sampling", "text.Sampling"),
                                               ("dew.nn.backbones", "dit.SimpleDiT"),
                                               ("dew.data", "images.DecodeImage"),
                                               ("dew.data", "presets.sft"),
                                               ("dew.diffusion", "presets.EDM"),
                                               ("dew.diffusion", "discrete.DiscreteProcess")])
def test_a_lazy_packages_modules_read_through_it_as_an_eager_packages_did(package, read):
    """A lazily exporting package (`dew._exports`) reads each of its modules that defines an export as
    its attribute, in a fresh interpreter that imported the package alone, as its eager imports bound
    them: `dew.sampling.text.Sampling` after `import dew.sampling`."""
    module, name = read.split(".")
    script = (f"import importlib, {package}\n"
              f"assert getattr({package}.{module}, {name!r}) is getattr(importlib.import_module("
              f"'{package}.{module}'), {name!r})\n")
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)})


@pytest.mark.parametrize(("package", "modules"), [("dew.data", ("audio", "chat", "images", "preferences",
                                                                "presets", "prompts", "text", "video")),
                                                   ("dew.diffusion", ("discrete", "presets"))])
def test_a_lazy_packages_star_import_binds_its_modules_as_its_eager_one_did(package, modules):
    """`from package import *` binds each module the package exported when it imported them eagerly, each
    the module itself, in a fresh interpreter."""
    script = (f"import importlib\nfrom {package} import *\n"
              f"assert all(globals()[name] is importlib.import_module('{package}.' + name)\n"
              f"           for name in {modules!r})\n")
    subprocess.run([sys.executable, "-c", script], check=True,
                   env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)})


@pytest.mark.parametrize("package", [".".join(path.parent.relative_to(SOURCE).parts)
                                     for path in gen_exports.packages(SOURCE / "dew")])
def test_a_lazy_packages_listing_names_what_it_exports(package):
    """Each lazily exporting package, every one that declares its exports (`gen_exports.packages`), lists
    every name it exports to `dir()`, which an editor and an interpreter complete from, though it has
    imported none of them (rows 3206, 3217)."""
    script = (f"import importlib\nmodule = importlib.import_module({package!r})\n"
              "missing = sorted(set(module.__all__) - set(dir(module)))\nassert not missing, missing\n")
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
              "assert sys.modules['dew._version'].__version__ == version\n"
              "print(version)\n")
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    metadata = tomllib.loads((SOURCE.parent / "pyproject.toml").read_text())
    assert metadata["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "dew._version.__version__"}
    assert re.fullmatch(r"\d+\.\d+\.\d+", run.stdout.strip())


def test_a_process_that_never_loads_the_algebra_pass_never_loads_egglog():
    """egglog loads with the algebra pass, not with `import dew`: a process that
    imports Dew and its data layer, and never a kernel, holds no egglog."""
    script = "import json, sys\nimport dew, dew.data\nprint(json.dumps('egglog' in sys.modules))\n"
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=120)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) is False


def test_egglogs_declarations_hold_no_frame_of_the_call_that_first_loads_the_pass():
    """The first import of the algebra pass from inside a call (a training step's first trace, a kernel's
    options) leaves egglog's builtin declarations holding none of that call's frame: a value only the call's
    locals held is freed once it returns. A bare `import egglog` in a call keeps it (each builtin class's
    declarations hold the importing frame until first used); the pass's own import, with egglog 14.0.0,
    keeps none."""
    script = r'''
import gc, json, weakref
import dew

class Held:
    pass

def compiling():
    held = Held()
    import dew.algebra  # noqa: F401
    return weakref.ref(held)

ref = compiling()
gc.collect()
print(json.dumps(ref() is None))
'''
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(SOURCE)}, timeout=240)
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout.splitlines()[-1]) is True
