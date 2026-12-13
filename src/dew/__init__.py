"""Dew: one objective, one trainer.

Each name exported here is imported from its own module when you first
access it, not at `import dew`. So `import dew.training` loads only the
training layer, with no modality, encoder or tracker backend. Importing
`dew` opens no JAX backend and loads no optional dependency; encoders,
decoders and datasets load what they need when they are built.

`import dew` does set XLA flags, before anything it imports loads jaxlib, so
they hold for every XLA runtime the process loads (`dew._devices.flags_hold`):
two everywhere but a TPU's and, when JAX's CUDA plugin is installed, one more.
`--xla_allow_excess_precision=false` makes XLA round values declared in a
narrow dtype such as bf16 where the program rounds them,
`--xla_cpu_experimental_ynn_fusion_type=-individual_dot` sums a CPU's single
dot products with XLA's own dot, not YNNPACK's, which rounds them further
from exact (not on a TPU, whose libtpu reads XLA_FLAGS too). On CUDA,
`--xla_gpu_enable_allocator_spatial_partitioning=false` keeps a preallocated
GPU pool in one piece for a step's temporaries. Dew leaves command buffer
kinds at XLA's defaults, which omit loops. Capturing a loop with a conditional
ragged all-to-all can deadlock multiple GPUs. An explicit
`--xla_gpu_enable_command_buffer=+WHILE` runs a while loop's trips as a CUDA
graph's, with no host read of its predicate between them. If you set any of them
yourself in XLA_FLAGS, your value is kept. A division whose accuracy needs the GPU to
round to the nearest float asks it in its own program
(`dew.nn.division.divided_exactly`), the one program compiled so.

`import dew` also has XLA's GPU client run each call from a thread of its own
(`PJRT_GPU_ENABLE_ASYNC_DISPATCH=1`, `dew._devices.dispatch_asynchronously`), so
a training step's host work between its calls runs while the GPU computes. Set
`PJRT_GPU_ENABLE_ASYNC_DISPATCH=0` before importing Dew to keep XLA's default.

`import dew` leaves XLA's GPU pool at JAX's own 75%. A training process holds it
to 95% of each GPU (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`,
`dew._devices.preallocate_gpu_pool`) where it prepares itself before its first
JAX computation: `dew.training.prepare_process`, `dew train` and `dew launch`, or a
Trainer's first run in a process that has computed nothing yet. A training step's
plan is made against the pool's limit, and at 75% plans split and recompute where
the GPU holds the step (a GH200's were made against 70.88 GiB of its 94.5). Your
own fraction, in either of JAX's names, is kept, and the platform's allocator,
which holds no pool, gets none. A training process whose JAX backend opened first
keeps 75%; its plans record that limit as JAX's, and its run says once how to get
Dew's. A process that shares its GPU with another program (an inference engine
beside it, as examples/train_rlvr.py's vLLM and SGLang backends do) names the
trainer's share before its first JAX computation (`dew.training.share_pool`). Where jax was
imported before Dew, XLA may have parsed its flags already and Dew's are
unproven; where the JAX backend has already opened, they cannot take effect,
and Dew logs a warning.

`import dew` also makes the JAX user contexts the kernel autotuner and kernel
choices key traces on (`dew._cache.KERNEL_TUNES`, `KERNEL_PINS`,
`KERNEL_CHOICES`), and tokamax's, by importing it: JAX makes one only beside no
other JAX call, so before any thread starts or any trace imports tokamax.

`import dew` leaves the process's loggers alone and asks nothing of its
hardware. Dew's log handler, and the refusal of a machine with an NVIDIA GPU
whose JAX opened on the CPU, come with the process's setup: `prepare_process`,
or the first `Trainer.fit` of a program that never called it
(`dew._process.ready_process`).

`import dew` leaves absl's flags as the program has them: Grain reads its own
whether or not they are parsed, in a loader's process and in its workers'.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from dew._devices import (
    connect_at_creation as _connect_at_creation,
    dispatch_asynchronously as _dispatch_asynchronously,
    keep_roundings as _keep_roundings,
    unpartition_gpu_pool as _unpartition_gpu_pool,
)
from dew._exports import lookup as _lookup

_keep_roundings()
_unpartition_gpu_pool()
_dispatch_asynchronously()
_connect_at_creation()


if TYPE_CHECKING:  # written from _EXPORTS (tools/gen_exports.py)
    from dew import kernels
    from dew._version import __version__
    from dew.artifacts import ImageGrid, Representations, TextSamples, TokenScores, VideoGrid
    from dew.data import Dataset
    from dew.diffusion import Process
    from dew.distributed import Layout, MeshSpec
    from dew.eval import Mean
    from dew.inference import pipeline
    from dew.inputs import Condition, Field, InputSpec
    from dew.nn.kernels.generation import GpuFacts, gpu_facts
    from dew.nn.kernels.options import jit
    from dew.objectives import Objective
    from dew.objectives.base import Aux, EMASpec, Step
    from dew.objectives.supervised import Supervised
    from dew.registry import register
    from dew.sampling import CFG, sample
    from dew.state import TrainState
    from dew.telemetry.profile import Profiler
    from dew.training import (
        Best,
        Checkpoints,
        EvalSuite,
        Evaluation,
        Keep,
        LocalTracker,
        MLflowTracker,
        Observe,
        Pause,
        Plateau,
        ProfileWindow,
        TensorBoardTracker,
        Tracker,
        Trackers,
        Trainer,
        WandbTracker,
    )

_EXPORTS = {
    "Best": "dew.training", "Keep": "dew.training", "Plateau": "dew.training", "EvalSuite": "dew.training",
    "Observe": "dew.training", "Pause": "dew.training",
    "Trainer": "dew.training", "TrainState": "dew.state", "Step": "dew.objectives.base",
    "Aux": "dew.objectives.base", "EMASpec": "dew.objectives.base", "MeshSpec": "dew.distributed",
    "Layout": "dew.distributed", "Checkpoints": "dew.training", "Tracker": "dew.training",
    "WandbTracker": "dew.training", "LocalTracker": "dew.training", "Trackers": "dew.training",
    "MLflowTracker": "dew.training", "TensorBoardTracker": "dew.training",
    "Evaluation": "dew.training",
    "ProfileWindow": "dew.training",
    "Objective": "dew.objectives", "Supervised": "dew.objectives.supervised",
    "Dataset": "dew.data",
    "Process": "dew.diffusion",
    "Mean": "dew.eval",
    "InputSpec": "dew.inputs", "Field": "dew.inputs", "Condition": "dew.inputs",
    "sample": "dew.sampling", "CFG": "dew.sampling",
    "pipeline": "dew.inference",
    "Profiler": "dew.telemetry.profile",
    "gpu_facts": "dew.nn.kernels.generation", "GpuFacts": "dew.nn.kernels.generation",
    "kernels": "dew.kernels", "jit": "dew.nn.kernels.options",
    "ImageGrid": "dew.artifacts", "VideoGrid": "dew.artifacts",
    "TextSamples": "dew.artifacts", "Representations": "dew.artifacts",
    "TokenScores": "dew.artifacts",
    "register": "dew.registry",
    "__version__": "dew._version",
}


__getattr__, __dir__ = _lookup(__name__, _EXPORTS)


# Written from _EXPORTS (tools/gen_exports.py), so a type checker, an editor
# and `from dew import *` can all read the public surface without running
# the lazy lookup above.
__all__ = [
    "CFG",
    "Aux",
    "Best",
    "Checkpoints",
    "Condition",
    "Dataset",
    "EMASpec",
    "EvalSuite",
    "Evaluation",
    "Field",
    "GpuFacts",
    "ImageGrid",
    "InputSpec",
    "Keep",
    "Layout",
    "LocalTracker",
    "MLflowTracker",
    "Mean",
    "MeshSpec",
    "Objective",
    "Observe",
    "Pause",
    "Plateau",
    "Process",
    "ProfileWindow",
    "Profiler",
    "Representations",
    "Step",
    "Supervised",
    "TensorBoardTracker",
    "TextSamples",
    "TokenScores",
    "Tracker",
    "Trackers",
    "TrainState",
    "Trainer",
    "VideoGrid",
    "WandbTracker",
    "__version__",
    "gpu_facts",
    "jit",
    "kernels",
    "pipeline",
    "register",
    "sample",
]

if TYPE_CHECKING:
    from dew import _cache as _cache
else:
    # `dew._cache` makes JAX's user contexts at `import dew`, before any thread starts, and its `import jax`
    # loads jaxlib: after Dew's flags are in XLA_FLAGS, where every runtime XLA loads parses them
    # (`dew._devices`).
    _import_module("dew._cache")
