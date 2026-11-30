"""Dew: one objective, one trainer.

Each name exported here is imported from its own module when you first
access it, not at `import dew`. So `import dew.training` loads only the
training layer, with no modality, encoder or tracker backend. Importing
`dew` opens no JAX backend and loads no optional dependency; encoders,
decoders and datasets load what they need when they are built.

`import dew` does set XLA flags, before anything it imports loads jaxlib, so
they hold for every XLA runtime the process loads (`dew._devices.flags_hold`):
three everywhere but a TPU's and, when JAX's CUDA plugin is installed, two more.
`--xla_allow_excess_precision=false` makes XLA round values declared in a
narrow dtype such as bf16 where the program rounds them,
`--xla_cpu_experimental_ynn_fusion_type=-individual_dot` sums a CPU's single
dot products with XLA's own dot, not YNNPACK's, which rounds them further
from exact, and `--xla_backend_extra_options=xla_cpu_max_fusion_operands=0`
leaves XLA:CPU's loop fusions to its duplication check, not an operand budget
that splits long chains into fusions recomputing their inputs (not on a TPU,
whose libtpu reads XLA_FLAGS too). On CUDA,
`--xla_gpu_enable_allocator_spatial_partitioning=false` keeps a preallocated
GPU pool in one piece for a step's temporaries, and
`--xla_backend_extra_options=-nvptx-prec-divf32=2` divides fp32 to the nearest
float, as a CPU and the references Dew is held to do (`dew._devices`). If you
set any of them yourself in XLA_FLAGS, your value is kept.

With JAX's CUDA plugin installed, `import dew` also holds XLA's GPU pool to 95%
of each GPU (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`, `dew._devices.preallocate_gpu_pool`)
where JAX would take 75%: a training step's plan is made against the pool's
limit, and at 75% plans split and recompute where the GPU holds the step (a
GH200's were made against 70.88 GiB of its 94.5). Your own fraction, in either
of JAX's names, is kept, and the platform's allocator, which holds no pool, gets
none. A process whose JAX backend opened before `import dew` keeps 75%; its plans
record that limit as JAX's, and its run says once how to get Dew's. A process that
shares its GPU with another program (an inference engine beside it, as
examples/train_rlvr.py's vLLM and SGLang backends do) names the trainer's share
before its first JAX computation (`dew.training.share_pool`). Where jax was
imported before Dew, XLA may have parsed its flags already and Dew's are
unproven; where the JAX backend has already opened, they cannot take effect,
and Dew logs a warning.

`import dew` also makes the JAX user contexts the kernel autotuner and kernel
choices key traces on (`dew._cache.KERNEL_TUNES`, `KERNEL_PINS`,
`KERNEL_CHOICES`): JAX makes one only beside no other JAX call, so before any
thread starts.

`import dew` leaves the process's loggers alone and asks nothing of its
hardware. Dew's log handler, and the refusal of a machine with an NVIDIA GPU
whose JAX opened on the CPU, come with the process's setup: `prepare_process`,
or the first `Trainer.fit` of a program that never called it
(`dew.training.runtime.ready_process`).

`import dew` marks absl's flags parsed when nothing has parsed them, as
`absl.app` would: Grain's worker processes read absl flags as they start, and
a program that never ran `absl.app` would stop them there. A program that
parses its flags itself, through `absl.app` or `FLAGS(argv)`, still does.
"""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from absl import flags as _flags

from dew._devices import (
    connect_at_creation as _connect_at_creation,
    divide_exactly as _divide_exactly,
    keep_roundings as _keep_roundings,
    preallocate_gpu_pool as _preallocate_gpu_pool,
    unbudget_cpu_fusion as _unbudget_cpu_fusion,
    ungraph_multi_gpu as _ungraph_multi_gpu,
    unpartition_gpu_pool as _unpartition_gpu_pool,
)
from dew._exports import lookup as _lookup

_keep_roundings()
_unbudget_cpu_fusion()
_divide_exactly()
_unpartition_gpu_pool()
_ungraph_multi_gpu()
_preallocate_gpu_pool()
_connect_at_creation()


def _parse_absl_flags() -> None:
    """Mark absl's flags parsed where nothing has parsed them, as `absl.app` would, for Grain,
    which reads its own flags as it starts worker processes."""
    if not _flags.FLAGS.is_parsed():
        _flags.FLAGS.mark_as_parsed()


_parse_absl_flags()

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
