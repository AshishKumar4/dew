"""Whether a training step fits its devices, and the rungs that make it fit.

The trainer compiles a step, reads its memory from the executable and each
device's free bytes, and climbs the objective's recomputation ladder or
splits the step's batch until the step fits everywhere
(`dew.training.planning`); these are those measurements and the ladder.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import functools
import heapq
import json
import logging
import math
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax._src import config as jax_config
from jax.sharding import AbstractMesh, Mesh, NamedSharding

from dew import communicators
from dew._cache import outside_pricing
from dew._devices import (
    attached,
    device_memory,
    gpu_free_bytes,
    is_gpu,
    pool_at,
    pool_share,
    pool_statement,
    stated_share,
    xla_flag,
)
from dew._records import JSON, integer, integers, json_value, listed, record
from dew.batch import FROZEN, Batch, Variables
from dew.data.dataset import rows_of
from dew.distributed.placement import parameter_axes
from dew.mesh import LogicalAxes, batch_axes, mesh_axes
from dew.nn.backbones.decoder_recompute import rung_of
from dew.nn.backbones.layer_names import LAYERS, StoredRow, group_layers, stored_layers
from dew.nn.expert_parameters import over_experts
from dew.nn.expert_routes import exchange_axes, expert_axes
from dew.nn.kernels.generation import backend, device_generation, gpu_target, xla_lowers
from dew.nn.kernels.options import Option, compiler_options, merged
from dew.nn.kernels.templates import compiling
from dew.nn.protocols import UPDATE_SCOPE, OffloadsResiduals, Recomputing, RematChoosing, TritonGemm
from dew.nn.sharding import declared_axes, declared_dispatch, looked_up, spec_partitions
from dew.objectives.base import Objective, head_fused_of, head_tile_of
from dew.state import TrainState
from dew.telemetry.instrumentation import compiled_memory
from dew.telemetry.room import admission, available, spare_bytes, unclaimed
from dew.training.live_buffers import UNPLACED, Fused, LiveInterval, assignment_of

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_block import RematPolicy

_log = logging.getLogger(__name__)


OVERLAP_LIMIT = 'xla_gpu_experimental_parallel_collective_overlap_limit'
"""How many collectives XLA's scheduler runs at once (`COLLECTIVES`: two). An expert-parallel step runs them
one at a time (`step_compiler_options`): at two, a ragged all-to-all inside a while loop's conditional
overlapped an outer one still in flight, with no edge between them, on the one barrier counter their
communicator holds, which neither orders."""

EFFORT = 'optimization_level'
"""The effort XLA compiles a step over several GPUs at where its plan's place reads it so
(`dew.training.planning.Rung.pipelined`; `COLLECTIVES`: O1). XLA turns on several collective optimizations
together by its own rule (`IsPassEnabledAtOptimizationEffort`, xla/backends/gpu/hlo/utils/flag_utils.h): the
collective pipeliner for all-gathers and all-reduces, beside the reduce-scatters it pipelines at any effort (a
loop's next trip's gather issued in this one, its last trip's reduction carried into the next); host-offload
pipelining (a trip's residual moved to the host while the next computes); and the unrolling of every loop that
holds a collective twice (`DoubleBufferLoopUnrolling`'s auto rule), so its scheduler overlaps one trip's
collectives with the other's compute. The pipeliner reaches only the outermost loops, while a looped decoder
nests each pass's layer scan inside its passes' loop. Unrolled twice, that scan reduces one layer's gradient
while the next layer computes. Compiled for eight sm103 devices, a looped decoder's synchronous
reduce-scatters fell from 20 of 30 launches to 8 of 26 at O1, while a looped block read sharded peaked 4 to
5% higher (docs/performance.md, "Collectives over several GPUs"). So the plan reads each place at O1 first and
without it next, before XLA's defaults (`FitSearch.own_defaults`). A run that states its own effort
(`jax_optimization_level`) keeps it."""

COLLECTIVES = {
    EFFORT: 'O1',
    'xla_gpu_enable_latency_hiding_scheduler': True,
    OVERLAP_LIMIT: 2,
    'xla_gpu_all_reduce_combine_threshold_bytes': 1 << 30,
    'xla_gpu_all_gather_combine_threshold_bytes': 1 << 30,
    'xla_gpu_reduce_scatter_combine_threshold_bytes': 1 << 27,
    'xla_gpu_enable_all_gather_combine_by_dim': False,
    'xla_gpu_enable_reduce_scatter_combine_by_dim': False,
    'xla_disable_hlo_passes': 'rematerialization',
    'xla_gpu_experimental_scheduler_memory_fencing_threshold_bytes': -1,
    'xla_while_loop_all_reduce_dus_code_motion_max_size_bytes': 1 << 30,
}
"""NVIDIA JAX-Toolbox's collective options for a GPU step over several devices: the scheduler overlaps
each collective with compute, loops pipeline theirs where the plan's place compiles at XLA's effort
(`EFFORT`), and the collectives combine into few large ones. Measured in
docs/performance.md, "Collectives over several GPUs". A step that gathers its layers' parameters combines
its all-gathers up to one layer's instead (`gathered_layer_bytes`).

XLA's rematerialization pass is off, as MaxText runs it (row 1307): the plan fits a step to the devices'
room by its own ladder (`dew.training.planning.FitSearch`), and XLA's pass, against a limit of its own below
the plan's, recomputes what it picks at a rung that already fits, a sharded weight's all-gather among them.
Qwen3-8B's step over four compile-only H100s (fsdp 2 x tensor 2, two 4096-token rows a data shard, 48 GiB
stated) settled at `minimal` either way, 19.2 GB of temporaries; with the pass on it gathered 14
rematerialized all-gathers more, 16.8 GB a step against 11.7, 78 of them synchronous against 66.

The scheduler's memory fencing is off for the same reason: XLA turns it on from JAX 0.12.1 (a limit of 1% of
its own), and against it a four-H100 step stating 1.2 times its need gathered a layer's down projection
twice, 4 MiB more a step than the same step at 80 GiB (tests/test_tensor_parallel_remat.py).

A loop storing each trip's all-reduced gradient (a scanned layer's replicated scale's, written into the
scan's stacked output) reduces the stack once after it, up to 1 GiB of it (XLA's all-reduce code motion,
whose default of 10 KiB kept a [2560] scale's two trips inside): on 8 x B300 a 4B looped hybrid's sharded
step moved 51 of them out of its layers' scans (row 16816)."""

GATHER_THRESHOLD = 'xla_gpu_all_gather_combine_threshold_bytes'
"""The bytes XLA combines a step's all-gathers up to (`COLLECTIVES`, `step_compiler_options`)."""

def gathered_layer_bytes(objective, variables: Variables, *,
                         copies: Mapping[tuple[str, ...], jnp.dtype] | None = None) -> int | None:
    """The bytes a device gathers for the largest layer's split parameters (`splits_parameter`), every
    collection's (a frozen split's too) but a table its layer reads rows of (`looked_up`, which no step
    gathers whole: row 16550, a layer's lookup table larger than every layer's weights had all of a step's
    layers' gathers combined into one) and a bank its dispatch exchanges rows over, split along its experts
    alone (`_split_along_experts`, read where its experts lie: row 16509), sized at each leaf's canonical
    gathered dtype: when `copies` gives the traced per-leaf compute-copy dtypes (`narrow.program_reads` /
    `Candidate.copies`), each copied leaf
    is sized at its narrowed copy dtype before `stored_layers` unfolds stacked layers, while leaves read as
    stored (norms, biases, FP32 routers, Mamba `A_log`, frozen masters) stay at their stored dtype. A layer
    is a stack module's `layers_N`, every run the objective's networks store stacked (a
    stage-local or periodic run, a host-owned state's bank of its frozen trees, a distillation teacher's
    among them) read back onto its layers first (`stored_layers`, the networks' own views, as their exports
    read them); None where no layer's leaf is split. A step whose all-gathers
    combine up to one layer's gathers each layer at once (`step_compiler_options`): on 2 x H100 at fsdp 2,
    Qwen3.5-4B's 1 GiB combined about 4.7 layers' 215 MiB each in its forward and held 5 GiB more at its
    peak than 128 MiB did, in the same time (IG-SCALING-2XH100), and a Llama-3.1-8B's 128 MiB split its 0.44
    GB layers and lost 2.6% (docs/performance.md)."""
    def marked(path, leaf) -> jnp.dtype:
        # uint8: no step gathers it (unsplit, or a table read by its rows); int16: a bank split along its
        # experts alone over its exchange's axes; int32: split where its declared axes are unread (a run
        # banked under a name no declaration holds), a bank among them read off the per-layer view
        # (`exchanged_banks`); int8: gathered whole for each use.
        if not splits_parameter(leaf) or looked_up(path, leaf.ndim):
            return jnp.dtype(jnp.uint8)
        laid = _split_along_experts(path, leaf)
        return jnp.dtype(jnp.int32 if laid is None else jnp.int16 if laid else jnp.int8)

    def leaf_dtype(path, leaf) -> jnp.dtype:
        if copies:
            keys = tuple(str(key.key) for key in path if isinstance(key, jax.tree_util.DictKey))
            if keys and keys[0] == "params" and (narrowed := copies.get(keys[1:])) is not None:
                return jnp.dtype(narrowed)
        return jnp.dtype(leaf.dtype)

    # Two trees cut alike: the leaves' canonical gathered dtypes (overlaying traced compute copies before
    # `stored_layers` unfolds stacked layers, row 18762), and a mark of which a step gathers whole, read
    # where each is stored, as its placement read its axes.
    sized = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jax.ShapeDtypeStruct(leaf.shape, leaf_dtype(path, leaf)), variables)
    with objective.boxes():
        marks = jax.tree_util.tree_map_with_path(
            lambda path, leaf: jax.ShapeDtypeStruct(leaf.shape, marked(path, leaf)), variables)
    sized, marks = jax.eval_shape(lambda sized, marks: (layer_view(objective, sized),
                                                        layer_view(objective, marks)), sized, marks)
    meshes = {leaf.sharding.mesh for leaf in jax.tree.leaves(variables)
              if isinstance(getattr(leaf, "sharding", None), NamedSharding)}
    exchanged = frozenset().union(*(exchanged_banks(objective, sized, mesh) for mesh in meshes))
    layers: dict[tuple[str, ...], int] = {}
    for (path, leaf), mark in zip(jax.tree_util.tree_flatten_with_path(sized)[0], jax.tree.leaves(marks),
                                  strict=True):
        names = [str(key.key) for key in path[1:] if isinstance(key, jax.tree_util.DictKey)]
        found = [index for index, name in enumerate(names) if group_layers(name) is not None]
        if found and (mark.dtype == jnp.int8 or (mark.dtype == jnp.int32 and _keys(path) not in exchanged)):
            layer = tuple(names[:found[-1] + 1])
            layers[layer] = layers.get(layer, 0) + leaf.size * leaf.dtype.itemsize
    return max(layers.values(), default=None)


def splits_parameter(leaf) -> bool:
    """Whether a parameter axis splits `leaf`, a placed array (`parameter_axes`): a step gathers it whole
    for its use."""
    sharding = leaf.sharding
    return isinstance(sharding, NamedSharding) and any(
        sharding.mesh.shape[axis] > 1 for assignment in spec_partitions(sharding.spec)
        for axis in parameter_axes(mesh_axes(assignment)))


def _split_along_experts(path, leaf) -> bool | None:
    """Whether `leaf`, a placed parameter a parameter axis splits, is a bank split along its experts alone
    (its leading declared dimension past its stack's, `expert_parameters.over_experts`), over the axes its
    dispatch exchanges rows over (`expert_routes.exchange_axes`, its mixture's stated dispatch,
    `declared_dispatch`, resolved by its placement as the dispatch resolves it): its rows read where they lie,
    none gathered. A bank the rules split on another dimension too (six experts on two expert devices by two
    fsdp, its width over fsdp), or one its mixture dispatches globally (row 19577), is gathered for each use
    (`dew.nn.expert_parameters._read_parameter`). None where its declared axes are unread here
    (`declared_axes`, a run banked under a name no declaration holds)."""
    axes = declared_axes(path, leaf.ndim)
    if axes is None:
        return None
    stacked = _expert_dimension(axes)
    if stacked is None:
        return False
    mesh, partitions = leaf.sharding.mesh, spec_partitions(leaf.sharding.spec, leaf.ndim)
    split = [index for index, assignment in enumerate(partitions) if index >= stacked
             and any(mesh.shape[axis] > 1 for axis in parameter_axes(mesh_axes(assignment)))]
    placed = mesh_axes(partitions[stacked])
    exchanged = exchange_axes(declared_dispatch(path), leaf.shape[stacked], placed, mesh)
    return split == [stacked] and placed == exchanged


def _expert_dimension(axes: LogicalAxes) -> int | None:
    """The dimension of a parameter of declared `axes` that holds a bank's experts, its leading one past its
    stack's (`declared_axes` names no stacked dimension; `expert_parameters.over_experts`), of a matrix's
    two or more; None for any other parameter."""
    stacked = next((index for index, axis in enumerate(axes) if axis is not None), len(axes))
    return stacked if len(axes) - stacked >= 2 and over_experts(axes[stacked:]) else None


def layer_view(objective, tree):
    """`tree` as the objective's networks read each layer (`stored_layers`, its stacked runs and banks
    unfolded onto their layers), a bank's rows sized where they lie (`StoredRow`): traced abstractly
    (`jax.eval_shape`)."""
    return jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype) if isinstance(leaf, StoredRow)
                        else leaf, stored_layers(objective, tree, banks=True))


def _keys(path) -> tuple[str, ...]:
    """A tree path's dictionary keys, its collection's first."""
    return tuple(str(key.key) for key in path if isinstance(key, jax.tree_util.DictKey))


def exchanged_banks(objective, layers: Variables, mesh: Mesh | AbstractMesh) -> frozenset[tuple[str, ...]]:
    """The paths (`_keys`) of `layers`' banks, a tree as its networks read each layer (`layer_view`), whose
    experts' rows a step exchanges on `mesh`: a parameter its modules declare an entry of each expert leads
    (`expert_parameters.over_experts`; a router's per-expert bias, which the router reads whole, none),
    whose experts the rules split over axes of more than one device (`expert_routes.expert_axes`), which its
    mixture's dispatch exchanges them over (`expert_routes.exchange_axes`, its stated dispatch read as
    `declared_dispatch` reads it, row 19577): each device reads its own experts where they lie, no step
    gathers them (rows 16442, 16509). Read per layer, as a run stacked or banked holds a layer's experts past
    its stack's dimensions."""
    with objective.boxes():
        return frozenset(
            _keys(path) for path, leaf in jax.tree_util.tree_flatten_with_path(layers)[0]
            if leaf.ndim > 1 and over_experts(declared_axes(path, leaf.ndim) or ())
            and exchange_axes(declared_dispatch(path), leaf.shape[0], expert_axes(leaf.shape[0], mesh), mesh))


def layer_gathers(objective, variables: Variables, devices: int, *,
                  copies: Mapping[tuple[str, ...], jnp.dtype] | None = None) -> int | None:
    """The bytes a step over `devices` combines its all-gathers up to (`gathered_layer_bytes`) where it
    takes the collective options (`collects`), None elsewhere: a fact of the run's plan, which its compiles'
    options read (`step_compiler_options`)."""
    return gathered_layer_bytes(objective, variables, copies=copies) if collects(devices) else None


def xla_gpu() -> bool:
    """Whether XLA's GPU compiler compiles the step (`generation.xla_lowers`): the one reader of the XLA
    options a step's plan takes (`step_compiler_options`), its effort (`pipelines`) and the places its
    ladder asks under them (`FitSearch.own_defaults`). Rime's PJRT plugin reads none of them
    (rime-pjrt's `Options::read`), so a step it compiles takes none and its ladder asks no place apart by
    them, where each was another compile of the same plan."""
    return backend() == 'gpu' and xla_lowers()


def collects(devices: int) -> bool:
    """Whether a step over `devices` takes the collective options (`COLLECTIVES`): XLA's GPU compiler's
    (`xla_gpu`) over several."""
    return xla_gpu() and devices > 1


def pipelines(devices: int) -> bool:
    """Whether a step over `devices` compiles at XLA's effort (`EFFORT`) where its plan's place reads it so
    (`Rung.pipelined`): one taking the collective options (`collects`) whose run states no effort of its
    own."""
    return collects(devices) and _stated(EFFORT) is None


def at_effort(options: jax.stages.CompilerOptions | None, *, pipelined: bool
              ) -> jax.stages.CompilerOptions | None:
    """`options`, a step's own (`step_compiler_options`), as a place of its plan compiles them: at XLA's
    effort (`EFFORT`) where the place is `pipelined`, else at XLA's default effort, which holds less."""
    if pipelined or options is None or EFFORT not in options:
        return options
    return {name: value for name, value in options.items() if name != EFFORT} or None


def _stated(name: str) -> str | None:
    """What the run itself states for the collective option `name` (`COLLECTIVES`): JAX's compile effort
    where it sets one (`jax_optimization_level` past its default), else XLA_FLAGS' (`xla_flag`)."""
    if name == EFFORT:
        level = str(jax_config.optimization_level.value)
        return None if level == 'UNKNOWN' else level
    return xla_flag(name)


def step_compiler_options(objective, tokens: float, frozen: bool, devices: int, *,
                          gathered: int | None = None, experts: bool = False
                          ) -> jax.stages.CompilerOptions | None:
    """Return the XLA options for this objective's training step on this device.

    Each option applies unless the run set that flag itself. `tokens` is the
    number of tokens one device steps (`device_tokens`), `frozen` says
    whether the step trains next to frozen weights, and `devices` is how
    many the step spans: over several GPUs it takes `COLLECTIVES`, its
    all-gathers combined up to the `gathered` bytes of its largest layer in
    whole MiB where it gathers its layers (`layer_gathers`, the plan's), its
    collectives one at a time where it exchanges experts' rows (`experts`,
    `exchanges_experts`, `OVERLAP_LIMIT`).

    On a GPU generation whose steps measured faster without XLA's dot merger, or that none measured
    (`GpuTarget.dot_merger`: sm80 and sm90 keep it, an A100's and a GH200's steps on par either way), dots
    that share an input (q, k and v; gate and up) run separately.
    XLA's dot merger would run them as one GEMM over their weights, concatenated
    again every step, which costs 4.0 ms of Qwen3-0.6B's step at 1 x 1024. A step
    next to frozen weights (a LoRA adapter's) with 128 tokens or fewer per device
    keeps the merger, as decoding does, because 32-token GEMMs ran 5-15% faster
    merged. On an RTX 4080, bf16, ms per step (docs/performance.md has every row):

        step                       tokens    merged   apart
        Qwen3-0.6B, LoRA r16       1 x 32     15.92   16.48
        Qwen3-0.6B, LoRA r16       4 x 32     18.64   18.99
        Qwen3-0.6B, LoRA r16       2 x 64     18.59   18.89
        Qwen3-0.6B, LoRA r16      1 x 128     20.79   19.18
        Qwen3-0.6B, LoRA r16       8 x 32     24.02   22.97
        Qwen3-0.6B, LoRA r16     1 x 1024     60.61   59.19
        Qwen3-0.6B widths, full    1 x 32     46.83   44.93
        Qwen3-0.6B widths, full  1 x 1024     97.7    94.1
        3-layer decoder, full      1 x 32      5.01    4.89

    At 128 tokens the shapes disagree: 1 x 128 runs faster apart, while 2 x 64
    and 4 x 32 run faster merged. The boundary includes 128, so no step runs
    slower than XLA's default, and 1 x 128 gives up the 1.6 ms it would gain apart.

    Only an objective whose rows hold tokens gives them (`Objective.row_tokens`), so any other
    objective's frozen step runs apart. Triton GEMM fusions are turned off where
    the GPU measured a win without them (`GpuTarget.triton_gemm_fusions`) and no module the step
    runs keeps them (`TritonGemm`), and wherever a module the step runs computes in int8
    (`compiler_options`).
    """
    generation = device_generation()
    options: dict[str, Option] = {}
    if collects(devices):
        options.update({name: value for name, value in COLLECTIVES.items() if _stated(name) is None})
        if experts and xla_flag(OVERLAP_LIMIT) is None:
            options[OVERLAP_LIMIT] = 1
        if gathered and xla_flag(GATHER_THRESHOLD) is None:
            options[GATHER_THRESHOLD] = -(-gathered // 2 ** 20) * 2 ** 20
    small = tokens <= 128
    xla = xla_gpu()
    if (xla and xla_flag('xla_gpu_dot_merger_threshold_mb') is None
            and not gpu_target(generation).dot_merger and not (frozen and small)):
        options['xla_gpu_dot_merger_threshold_mb'] = 0
    if (xla and _uses_host_offload(objective)
            and xla_flag('xla_gpu_enable_pipelined_host_offloading') is None):
        options['xla_gpu_enable_pipelined_host_offloading'] = True
    modules = [entry.module for entry in objective.program_key()]
    if (xla_lowers() and not gpu_target(generation).triton_gemm_fusions
            and xla_flag('xla_gpu_enable_triton_gemm') is None
            and modules and not any(isinstance(module, TritonGemm) and module.keeps_triton_gemm
                                    for module in modules)):
        options['xla_gpu_enable_triton_gemm'] = False
    return merged(options, compiler_options()) or None


def admitted_or_missed(take: Callable[[], jax.stages.Compiled],
                       refusals: list[Exception]) -> jax.stages.Compiled | None:
    """`take()`'s executable, a program compiled or loaded at a fit candidate (`compiled_if_it_fits`,
    `dew.training.ahead.Executable.taken`), or None where its admission refuses it
    (`dew.communicators.CommunicatorRoom`: its communicators and load have no room outside XLA's pool), the
    refusal kept: the search asks the next candidate, as for a step that misses, and a search that finds
    none raises naming it (row 12131's review: a losing rung's admission ended the search)."""
    try:
        return take()
    except communicators.CommunicatorRoom as room:
        _log.info("the step's communicators and load have no room outside XLA's pool: %s", str(room))
        refusals.append(room)
        return None


def compiled_if_it_fits(program: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
                        refusals: list[Exception], *, relower: Callable[[], jax.stages.Lowered],
                        first: compiling.Attempt | None = None) -> jax.stages.Compiled | None:
    """Return `program` compiled under `options`, or None if XLA refuses it for device memory
    (`compiling.OutOfDeviceMemory`).

    It compiles through the kernel templates' reports (`compiling.compiled`): where a launch's kernel
    spills, its config is refused and the step lowered afresh (`relower`), its derivation taking the
    next config, and compiled once more. A refusal is appended to `refusals`. XLA:TPU checks a
    program's temporaries against HBM while it compiles and raises RESOURCE_EXHAUSTED instead of
    returning an executable whose memory `step_fits` could read, so the refusal means the step does
    not fit. For example, on a v6e, Qwen3-0.6B at 16 x 1024
    tokens asked for 38.47G of temporaries next to 31.24G of HBM. A GPU left a fraction of its memory for a
    decoder's step refuses it at the whole head's GEMM, every autotuned config short of room: the step at a
    rung that holds less compiles. A program its admission refuses is a miss too (`admitted_or_missed`). Any
    other compile error is raised, what a compile's audits raise once XLA has compiled the program among
    them (row 16010: `report.Uninspected`). `first` is its first compile where another thread made it
    (`compiling.attempts`).
    """
    try:
        return admitted_or_missed(lambda: compiling.compiled(program, options, relower=relower, first=first),
                                  refusals)
    except compiling.OutOfDeviceMemory as error:
        _log.info("the step's compiler refused it for memory: %s", str(error))
        refusals.append(error)
        return None


def split_share(params: Variables) -> float:
    """The share of the bytes of `params`, placed arrays, every collection a
    frozen split keeps among them, that a parameter axis splits
    (`parameter_axes`): a mesh can name fsdp or tensor and still
    split nothing of a model whose parameters all sit below `Layout`'s
    `min_shard`, and the run's banner says how much it does."""
    total = split = 0
    for leaf in jax.tree.leaves(params):
        total += leaf.nbytes
        if splits_parameter(leaf):
            split += leaf.nbytes
    return split / total if total else 0.0


def step_options[LossT, EffectsT](objective: Objective[LossT, EffectsT], micro: Batch, variables: Variables,
                                  mesh: Mesh | AbstractMesh, gathered: int | None = None
                                  ) -> jax.stages.CompilerOptions | None:
    """The options a step over microbatches of `micro` on `mesh` compiles with
    (`step_compiler_options`): by the tokens one device steps of a microbatch split over the
    mesh's batch axes, whether `variables` hold frozen weights it trains beside, and the plan's
    `gathered` bytes (`layer_gathers`)."""
    shards = math.prod(mesh.shape[axis] for axis in batch_axes(mesh))
    return step_compiler_options(objective, device_tokens(objective, micro, shards), FROZEN in variables,
                                 mesh.size, gathered=gathered,
                                 experts=exchanges_experts(objective, variables, mesh))


def exchanges_experts[LossT, EffectsT](objective: Objective[LossT, EffectsT], variables: Variables,
                                       mesh: Mesh | AbstractMesh) -> bool:
    """Whether a step of `objective` over `variables` exchanges experts' rows on `mesh`: a bank of its (its
    experts' dimension past its stack's, `_expert_dimension`, a stored run's layer read as its first layer,
    `_first_layer`) whose experts the rules split over axes of more than one device, which its mixture's
    dispatch exchanges them over (`expert_routes.exchange_axes`, as `exchanged_banks` reads a layer's). Read
    off the stored leaves' names, declared axes and shapes, tracing nothing: a step compiled ahead reads its
    options where a process traces no program (`telemetry.compiles.ExecutableOnly`)."""
    with objective.boxes():
        for path, leaf in jax.tree_util.tree_flatten_with_path(variables)[0]:
            layer, stacked = _first_layer(path)
            axes = declared_axes(layer, leaf.ndim - stacked)
            at = None if axes is None else _expert_dimension(axes)
            experts = None if at is None else leaf.shape[stacked + at]
            if experts is not None and exchange_axes(declared_dispatch(layer), experts,
                                                     expert_axes(experts, mesh), mesh):
                return True
    return False


def _first_layer(path: tuple) -> tuple[tuple, int]:
    """A stored leaf's path as its first layer's, and the leading dimensions that stack its layers: a run held
    as one array under the run's name (`layers_3_7`, `group_layers`, a scanned or banked store's) stacks them
    over one; any other leaf none (a stage-local run's, whose stacked dimensions `declared_axes` names none
    of)."""
    for index, entry in enumerate(path):
        layers = isinstance(entry, jax.tree_util.DictKey) and group_layers(str(entry.key))
        if layers and len(layers) > 1:
            return (*path[:index], jax.tree_util.DictKey(f"{LAYERS}{layers.start}"), *path[index + 1:]), 1
    return path, 0


def device_tokens[LossT, EffectsT](objective: Objective[LossT, EffectsT], batch: Batch, shards: int) -> float:
    """The tokens one device steps of `batch`, split over `shards` row shards, or infinity where its
    rows hold no token geometry (`Objective.row_tokens`), an image's. Rows are counted only then, so
    another objective's batch, one that holds no rows among them, is never asked."""
    per_row = objective.row_tokens(batch)
    return math.inf if per_row is None else rows_of(batch) // shards * per_row


def climb_to[LossT, EffectsT](objective: Objective[LossT, EffectsT], rung: Mapping[str, object]) -> None:
    """Move `objective` up to the head tile, its fusion and the remat recorded in a checkpoint's `rung`
    (`Trainer._rung`).

    Each setting is raised only where it is below the recorded one
    (`Recomputing.restore_recompute`). This takes the ladder `recompute_more`
    climbs in one move.
    """
    tile = rung.get('head_tile')
    if tile is not None and head_tile_of(objective) is None:
        rows, columns = integers(tile, 'rung head_tile')
        objective.tile_head((rows, columns))
    if rung.get('head_fused') is False:
        objective.unfuse_head()
    entries = objective.program_key()
    modules = _climbed(objective, rung)
    if any(module is not entry.module for module, entry in zip(modules, entries, strict=True)):
        objective.substitute(modules)


def _climbed[LossT, EffectsT](objective: Objective[LossT, EffectsT], rung: Mapping[str, object]) -> list:
    """The objective's modules, in program order, each trained one at the remat `rung` records where that is
    above its own (`Recomputing.restore_recompute`), the objective left as it is."""
    entries = objective.program_key()
    trained = [index for index, entry in enumerate(entries) if entry.trained]
    recorded = json_value(rung.get("remat"), "rung remat")
    # One trained module records its rung alone, several a list in program order.
    records = [recorded] if len(trained) == 1 else recorded if isinstance(recorded, list) else []
    rungs = dict(zip(trained, records, strict=False))
    return [entry.module.restore_recompute(rungs[index])
            if index in rungs and isinstance(entry.module, Recomputing) else entry.module
            for index, entry in enumerate(entries)]


def recompute_record[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> JSON:
    """What the modules the objective trains recompute in their backward
    pass, as a checkpoint records it (`Recomputing.recompute_record`): one
    module's record, a list of several in program order, None for a module
    that does not say and for an objective that trains none."""
    records = [entry.module.recompute_record() if isinstance(entry.module, Recomputing) else None
               for entry in objective.program_key() if entry.trained]
    return records[0] if len(records) == 1 else records or None


def remat_stated[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Whether any module the objective trains sets its own remat (`recompute_record`'s rung, `rung_of`: an
    `auto` loop's passes its search's), which a run compiles at alone: its ladder is its head's rungs
    (`dew.training.planning.FitSearch.ladder`)."""
    record = recompute_record(objective)
    return any(rung_of(entry) is not None for entry in (record if isinstance(record, list) else [record]))


def rung_record[LossT, EffectsT](objective: Objective[LossT, EffectsT], xla_defaults: bool, *,
                                 narrow: bool, ns_group: int | None = None, gathered: bool = False,
                                 loop_gathered: bool = False, pipelined: bool = True) -> dict[str, JSON]:
    """The rung of the fit ladder a step compiles at, as a checkpoint records it: the objective's head tile
    and whether that head is fused, its trained modules' remat (`recompute_record`), whether the step keeps
    XLA's default options, beside each head (`dew.training.planning.FitSearch.ladder`), whether it reads the
    parameters through narrow copies (`dew.training.narrow`), and the stacks of one shape its Newton-Schulz
    joins at a time where the run states none (`ns_group`, `dew.newton_schulz.released`: None joins them all),
    and, where it does, that it keeps each layer's gathered compute weights from its forward for its backward
    (`gathered`, `dew.nn.residuals.keeping_gathered`; absent where it does not, as every record before it),
    and, where it does, that its looped decoder reads its block gathered once (`loop_gathered`,
    `dew.nn.backbones.loop_gathering.planned_gathering`; absent where it does not), and, where it does, that
    its own options compile at XLA's effort (`pipelined`, `EFFORT`; absent where they do not, as every record
    before it, which compiled at XLA's default effort). Each decides the program a step runs."""
    tile = head_tile_of(objective)
    found: dict[str, JSON] = {'head_tile': None if tile is None else list(tile),
                              'head_fused': head_fused_of(objective), 'remat': recompute_record(objective),
                              'xla_defaults': xla_defaults, 'narrow': narrow, 'ns_group': ns_group}
    found = {**found, 'loop_gathered': True} if loop_gathered else found
    found = {**found, 'pipelined': True} if pipelined else found
    return {**found, 'gathered': True} if gathered else found


def step_headroom(executable: jax.stages.Compiled, devices: Sequence, held: int = 0,
                  built: int = 0, *, placed: bool = True) -> int | None:
    """Return the bytes the tightest of `devices` has to spare once the step's memory is placed.

    The step's temporaries and new outputs are placed next to `held` more bytes
    that the loop keeps outside the step. The result is None if the executable or
    a device reports no memory, a compile-only GPU reading as its stated memory holds them
    (`device_memory`). The arguments (the state and the batch) are
    already resident and counted as in use, and the donated state's buffers are
    reused for the outputs that alias them; on a stated device, `built` bytes of them, which `held`
    counts as the step's first call builds them, are not yet.

    XLA's GPU step takes all its temporaries in one allocation, so it needs one
    free block that large, not that many free bytes in total (`placeable`). Where the state is not `placed`
    yet, `held` counting it, the devices' free bytes in all hold the step (`available`).
    """
    return step_admitted(executable, devices, held, built, placed=placed)[0]


def step_admitted(executable: jax.stages.Compiled, devices: Sequence, held: int = 0, built: int = 0, *,
                  placed: bool = True) -> tuple[int | None, tuple[int, int, int] | None]:
    """`step_headroom` of `executable` and the terms it admitted by (`admission`), each None where the
    executable states no memory: one reading of its compiled memory for both."""
    stats = compiled_memory(executable)
    if stats is None:
        return None, None
    terms = admission(stats, held, built)
    return admitted(devices, *terms, placed=placed), terms


MEMORY_STATS = ('bytes_limit', 'bytes_in_use', 'bytes_reserved', 'pool_bytes', 'largest_free_block_bytes',
                'peak_bytes_in_use')


def peak_memory_gib() -> float | None:
    """The largest local device allocator high-water mark, in GiB.

    The logging tick reads this on process zero. It is the allocator's
    lifetime peak, not an interval delta or a cross-process maximum. CPU
    backends and allocators without peak_bytes_in_use report nothing.
    """
    peaks = [stats['peak_bytes_in_use'] for device in jax.local_devices()
             if 'peak_bytes_in_use' in (stats := device_memory(device))]
    return max(peaks) / 1024 ** 3 if peaks else None


def admitted(devices: Sequence, resident: int, beside: int, temporaries: int, *,
             placed: bool = True) -> int | None:
    """The allocator's admission of a compiled step (`step_headroom`): the bytes the tightest of `devices`
    has to spare once the step's `temporaries` and `beside` more bytes are placed, with `resident` bytes in
    use already (`spare_bytes`); None where a device states no memory. A compile-only GPU's stated memory
    holds `resident` as it would (`device_memory`)."""
    memory = [device_memory(device, resident) for device in devices]
    return spare_bytes(devices, memory, beside, temporaries, placed=placed)


def ceiling_headroom(devices: Sequence, resident: int, beside: int, temporaries: int) -> int | None:
    """The headroom `admitted` reads of a step of its admission's terms (`admission`: `resident`, `beside`,
    `temporaries`) beside a state not placed yet, at each allocator's own ceiling (`bytes_limit -
    bytes_in_use`), no GPU's free bytes capping a growing pool's (`unclaimed`, which another process may give
    back between readings): the most room a later reading of the devices can give the step while this
    process holds what it holds now."""
    memory = [device_memory(device, resident) for device in devices]
    return spare_bytes(devices, memory, beside, temporaries, placed=False, ceiling=True)


def _least_admitting(device, resident: int, beside: int, temporaries: int) -> int:
    """The least allocator limit at which a fresh pool on a GPU like `device` (`dew._devices.pool_at`), with
    `resident` bytes in use and `beside` more placed, admits a step of `temporaries` through the one
    admission (`spare_bytes`): zero or more bytes to spare there, and none one byte fewer, the inverse of
    `admitted`, which a pool of GPUs is sized by. Searched in the limit's own terms, which a pool states
    whatever share of whatever GPU it holds, so it reads no share (row 8709: a compile for a generation's
    canonical GPUs, which state none, read this process's, which XLA's platform allocator holds none of,
    and was refused)."""

    def headroom(limit: int) -> int:
        spare = spare_bytes([device], [pool_at(limit, resident)], beside, temporaries)
        assert spare is not None
        return spare

    # The headroom grows with the limit: double to a limit that admits, then halve to its least.
    low, high = 0, max(1, resident + beside + temporaries)
    while headroom(high) < 0:
        low, high = high + 1, 2 * high
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if headroom(middle) >= 0 else (middle + 1, high)
    return low


def least_limit(device, terms: Iterable[tuple[int, int, int]]) -> int:
    """The least allocator limit admitting each of `terms` on a GPU like `device`: each a program's
    admission triple (`admission`: resident, beside, temporaries), its least limit (`_least_admitting`),
    the most of them; a limit, whatever share of the GPU's memory takes it, so no share is read. The one
    reading of a program's need the planner's compile ahead (`programs_need`), the GPU lane's measured
    units (tools/armada/measures.py) and its test share (row 8708). No terms admit no program, and are
    refused."""
    limits = [_least_admitting(device, *each) for each in terms]
    if not limits:
        raise ValueError("least_limit: no admission terms, so no program to admit and no least limit")
    return max(limits)


def local_devices(mesh: Mesh) -> list:
    """This process's devices of `mesh`, whose memory the fit check reads."""
    process = jax.process_index()
    return [device for device in mesh.devices.flat if device.process_index == process]


class FirstRunFailed(RuntimeError):
    """A newly compiled step's first run its devices refused: what they said (`refusal`, the error it is
    raised from, its text first in its own, so a reader of its message alone tells an out-of-memory from
    any other failure), the record of the check that said it fits (`fitted`, `memory_record`) and what this
    process's devices of its mesh hold now (`now`), each GPU's bytes free outside its pool
    (`outside_pool`) among it."""

    def __init__(self, step: int, refusal: BaseException, fitted: JSON, now: list[JSON]):
        self.fitted, self.now = fitted, now
        super().__init__(
            f"the training step compiled for step {step} failed on its first run: "
            f"{type(refusal).__name__}: {refusal}. It was checked to fit: "
            f"{json.dumps(fitted)}; the devices now hold {json.dumps(now)}. 'outside' is a GPU's bytes free "
            "outside XLA's pool, whose limit is its bytes_limit (XLA_PYTHON_CLIENT_MEM_FRACTION of the GPU): "
            "a collective's communicators (NCCL) take their buffers there, beside cuBLAS's workspaces and "
            "the kernels loaded, and a lower fraction leaves them more")


def first_run_failed(error: BaseException, step: int, fitted: JSON,
                     mesh: Mesh) -> FirstRunFailed:
    """A newly compiled step's first run's `error` on its devices, as the step's (`FirstRunFailed`): with
    the record of the check that said it fits (`fitted`) and what each device holds now, wherever the step
    raised it, at its own wait (`first_run`) or at a program's that waits on it before
    (`dew.communicators.called`)."""
    now: list[JSON] = [{"id": device.id, "outside": outside_pool(device),
                        **{key: value for key, value in device_memory(device).items()
                           if key in ('bytes_in_use', 'bytes_reserved', 'pool_bytes',
                                      'largest_free_block_bytes')}}
                       for device in local_devices(mesh)]
    return FirstRunFailed(step, error, fitted, now)


def first_run(loss: jax.Array, step: int, fitted: JSON, mesh: Mesh) -> dict[str, dict[int, int]]:
    """Wait for a newly compiled step's first run, and raise its failure on the devices as the step's
    (`FirstRunFailed`). A first run that succeeds returns, and logs, each GPU's bytes free outside XLA's
    pool as the fit check read them (`fitted`) and now: what the devices took there since, every
    process's and a pool's growth counted, the step's collectives' communicators (NCCL) among it."""
    devices = local_devices(mesh)
    try:
        loss.block_until_ready()
    except jax.errors.JaxRuntimeError as error:
        raise first_run_failed(error, step, fitted, mesh) from error
    read = () if fitted is None else listed(record(fitted, "fitted")["devices"], "devices", read=record,
                                            what="each device's memory as the fit check read it")
    checked = {integer(device["id"], "id"): outside for device in read
               if isinstance(outside := device.get("outside"), int)}
    current = {device.id: free for device in devices
               if device.id in checked and (free := outside_pool(device)) is not None}
    observed = {"checked": {device: checked[device] for device in current}, "now": current}
    if current:
        _log.info("the GPUs' free bytes outside their pool: %s as the step's fit check read them, %s after "
                  "its first run, which takes its collectives' communicators there", observed["checked"],
                  current)
    return observed


def noted_outside(mesh: Mesh, after: str) -> None:
    """Log each of this process's GPUs' bytes free outside their pool (`outside_pool`) after `after`: what
    the programs that ran first since took there, their collectives' communicators (NCCL) and their CUDA
    graphs among it. A host's measurement cannot include another host's network transport."""
    free = {device.id: room for device in local_devices(mesh) if (room := outside_pool(device)) is not None}
    if free:
        _log.info("the GPUs' free bytes outside their pool after %s: %s", after, free)


def outside_pool(device) -> int | None:
    """The bytes free on a GPU of this process outside its pool, XLA's or Rime's plugin's (`is_gpu`), as its
    CUDA driver reports them (`gpu_free_bytes`), every process's allocations counted; None for any other
    device."""
    if not is_gpu(device.platform) or not attached(device):
        return None
    return gpu_free_bytes(device.local_hardware_id)


def memory_record(executable: jax.stages.Compiled, devices: Sequence, held: int, *, fits: bool) -> JSON:
    """What the fit check read for a compiled step, as `step_headroom` reads
    it, and its answer `fits`: XLA's memory analysis of the step, `held`, and
    each of `devices`' allocator stats and free GPU bytes, in bytes. A step
    the check passed and the devices then refused is read from it, with the
    pool Dew sized for the host's communicators (`dew.communicators.held`)."""
    stats = compiled_memory(executable)
    analysis: JSON = None if stats is None else stats._asdict()
    devices_stats: list[JSON] = []
    for device in devices:
        memory = device_memory(device)
        reported: dict[str, JSON] = {key: int(memory[key]) for key in MEMORY_STATS if key in memory}
        devices_stats.append({"id": int(device.id), **reported,
                              "unclaimed": None if not memory else unclaimed(device, memory),
                              "outside": outside_pool(device)})
    sizing = communicators.held()
    return {"analysis": analysis, "held": int(held), "devices": devices_stats, "fits": fits,
            **({} if sizing is None else {"pool": json_value(sizing.record(), "pool")})}


@dataclasses.dataclass(frozen=True)
class MemoryMiss:
    """A measured shortfall and its estimate of bytes that split with the rows."""

    split: int
    scaled: int
    shortfall: int
    profile: LiveProfile | None = None
    _peaks: dict[int, int] = dataclasses.field(default_factory=dict, init=False, compare=False, repr=False)

    def room_at(self, split: int) -> int:
        """Predicted headroom with scaled buffers at their new share."""
        freed = self.scaled - self.scaled * self.split // split
        if self.profile is not None and split > self.split:
            # Shrinking the first peak can expose a later one, for example the optimizer's workspace.
            # The subsequent keep decision reuses the room quoted by the walk.
            if split not in self._peaks:
                self._peaks[split] = self.profile.peak(split=split, forecast_from=self.split)
            freed = min(freed, self.profile.most - self._peaks[split])
        return freed - self.shortfall


LIMIT_EXIT = "xla_gpu_memory_limit_early_exit_bytes"
"""A GPU compile's limit (Dew's JAX build's, from post99): past it, the arguments, new outputs and
temporaries XLA assigns (argument + output - alias + temp), the compile stops after buffer assignment, its
executable stating its memory and its live set and refusing to run; within it, it compiles whole. Each
attempt of a plan is one compile, whole where the step can fit and stopped where it cannot."""


def compile_limit(devices: Sequence, held: int, built: int,
                  resident: Mapping[Hashable, int] | None = None) -> int | None:
    """The bytes past which no step fits `devices` (`LIMIT_EXIT`), as XLA sums a step (its arguments, its
    outputs that write over none of them and its temporaries): the fit check's own arithmetic
    (`spare_bytes`' margin over all the bytes the allocator can give, `available`) solved for that sum,
    from the allocators' reading as the compile starts (`step_room`). The check places the step's
    temporaries and new outputs beside its arguments, `built` of them not yet resident, and the `held`
    bytes the loop keeps beside it, `built` among them; so the most a fitting step's sum reaches is the
    least device's room less what is held beside the step outside its arguments (`held - built`: the
    prefetched batches). A step XLA stops past it fits nowhere the check admits; one within it is compiled
    whole and the check judges it. A reading of what else the devices hold (a borderline step beside
    another program's buffers, row 12465) stops a step the check would refuse at its buffer assignment,
    before its whole codegen. A 4.8B multimodal transformer's step on a GH200 (row 5805): the limit less all
    of `held`, the arguments it builds among it counted twice, stopped a step the check admitted, which its
    first run then refused. None where a device states no limit."""
    rooms = [step_room(device, (resident or {}).get(device, 0)) for device in devices]
    if not rooms or None in rooms:
        return None
    return min(room for room in rooms if room is not None) - (held - built)


def step_room(device, resident: int = 0) -> int | None:
    """The most a step's sum (its arguments, its new outputs, its temporaries) can take of `device` before
    what the loop holds beside it: the bytes its allocator can give (`available`, as the fit check reads
    them, `spare_bytes`), and the step's own arguments' `resident` bytes among those in use given back, as
    the step reuses them; None where the device states no limit. `resident` over what the allocator holds
    in use counts as all of it: a reading never gives back more than it holds."""
    memory = device_memory(device)
    if "bytes_limit" not in memory:
        return None
    return available(memory, unclaimed(device, memory)) + min(resident, memory.get("bytes_in_use", 0))


def resident_on(*trees: TrainState | Batch) -> dict[Hashable, int]:
    """The bytes the arrays of `trees` hold in each device of this process's own memory now, by device: a
    placed state's and batch's shards, read before they are abstracted to the shapes a step is lowered over
    (`dew.training._candidates`); an abstract, host or donated leaf holds none, nor one placed in its host's
    memory (`Layout(host=...)`'s pinned banks), which no allocator of the device holds (row 12883: counted,
    a host-offloaded run's limit gave back bytes its device never held)."""
    held: dict[Hashable, int] = {}
    for leaf in jax.tree.leaves(trees):
        if (isinstance(leaf, jax.Array) and not leaf.is_deleted()
                and (leaf.sharding.memory_kind or "device") == "device"):
            for shard in leaf.addressable_shards:
                held[shard.device] = held.get(shard.device, 0) + shard.data.nbytes
    return held


def limit_exited(executable: jax.stages.Compiled | None) -> bool:
    """Whether `executable` is a compile XLA stopped past the limit it compiled under (`LIMIT_EXIT`), as it
    states (`CompiledMemory.stopped`): after its buffer assignment, its memory stated as a whole compile's,
    or before optimizing where its arguments alone are over, those alone stated; it runs nowhere and is no
    plan's nor any held step's. A whole binary (one held, compiled ahead or read from the persistent cache,
    which keys no limit) runs whatever limit a later compile asks, and is judged by its memory alone."""
    memory = None if executable is None else compiled_memory(executable)
    return memory is not None and memory.stopped


def unlimited(options: jax.stages.CompilerOptions | None) -> jax.stages.CompilerOptions | None:
    """`options` without a compile's limit (`LIMIT_EXIT`): the program's own, as an executable's key and a
    guided compile read them."""
    return {name: value for name, value in (options or {}).items() if name != LIMIT_EXIT} or None


HELD_CODE_BYTES = 1 << 30
"""The device code a run holds for its refits at most (`CodeBounded`): 1 GiB, a few dozen of a large model's
steps (a 4B decoder's is 20 to 40 MiB of code on an H100), which device code past the allocator's pool holds
as long as anything references it (row 12131), so a run meeting shape after shape holds no step of a shape
it left long ago beyond it (row 12385)."""


def code_bytes(*executables: jax.stages.Compiled | None) -> int:
    """The bytes of device code `executables` hold, each distinct one once (`CompiledMemory.generated_code`),
    none for one whose backend states none: a step's, and its sampled step's where it summarizes what the
    run inspects."""
    distinct = {id(executable): executable for executable in executables if executable is not None}
    stated = [compiled_memory(executable) for executable in distinct.values()]
    return sum(memory.generated_code for memory in stated if memory is not None)


class CodeBounded[K: Hashable, V]:
    """What a run holds of its compiled steps by key, bounded by the device code they hold (`budget`, by
    default `HELD_CODE_BYTES` as it reads at construction): the executables its searches hold for each
    other and its refits (`dew.training.planning.FitSearch.executables`) and the step runners its fit holds
    by batch signature (`dew.training._fit.FitRun.compiled`). Each read or held marks its key as the latest
    used, and holding one past the budget lets the least recently used go first, never the one just held,
    each one let go handed to `released` (its key) once the table's lock is let go. One lock orders every
    read and write, so a later phase's search off the loop (`dew.training.ahead.LaterPlans`) and the loop
    share one table. `made` counts the entries held; no key let go is kept."""

    def __init__(self, budget: int | None = None, released: Callable[[K], None] | None = None):
        self.budget = HELD_CODE_BYTES if budget is None else budget
        self.bytes = self.made = 0
        self._released = released
        self._held: OrderedDict[K, tuple[V, int]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: K) -> V | None:
        """The value held at `key`, marked the latest used; None where none is held."""
        with self._lock:
            if key not in self._held:
                return None
            self._held.move_to_end(key)
            return self._held[key][0]

    def __getitem__(self, key: K) -> V:
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def hold(self, key: K, value: V, charge: int) -> None:
        """Hold `value` at `key` as the latest used, charged `charge` bytes of device code, letting the least
        recently used go past the budget."""
        with self._lock:
            if key in self._held:
                self.bytes -= self._held.pop(key)[1]
            self._held[key], self.bytes = (value, charge), self.bytes + charge
            self.made += 1
            gone = []
            while self.bytes > self.budget and (oldest := next(iter(self._held))) != key:
                self.bytes -= self._held.pop(oldest)[1]
                gone.append(oldest)
        if self._released is not None:
            for oldest in gone:
                self._released(oldest)

    def pop(self, key: K, default: V | None = None) -> V | None:
        """Let `key`'s value go, returned, or `default` where none is held."""
        with self._lock:
            if key not in self._held:
                return default
            value, charge = self._held.pop(key)
            self.bytes -= charge
            return value

    def __contains__(self, key: K) -> bool:
        with self._lock:
            return key in self._held

    def __iter__(self) -> Iterator[K]:
        with self._lock:
            return iter(list(self._held))

    def __len__(self) -> int:
        with self._lock:
            return len(self._held)


@dataclasses.dataclass(frozen=True)
class LiveSet:
    """What a compile's live set at its peak (`dew.training.live_buffers.peak_live`: each buffer's dimensions'
    provenance among the step's arguments) says of the step: the bytes of the buffers a microbatch's rows
    scale (`scaled`: a dimension descends from a batch argument's row axis), and those whose provenance no
    op states (`unknown`: an opaque kernel's). An argument's buffer (the state, the batch) is neither: no
    split changes it."""

    scaled: int
    unknown: int
    made: tuple[tuple[int, str, tuple[str, ...], str], ...] = ()
    """Each buffer not an argument's and no library call's scratch (`LiveBuffer.role`'s `workspace`, which a
    recomputation frees none of): its bytes, the `op_name` of the op that made it and the `checkpoint_name`
    names it carries, which a search reads what a remat rung or a release frees by (`forward_bytes`), and the
    HLO instruction defining it, which a miss names where no op name does (`heaviest`). A workspace is held in
    `scaled` and `unknown` all the same: it is live at the peak."""
    profile: LiveProfile | None = None
    """Its compile's whole schedule (`LiveProfile`), where it was read (`of`'s `profiled`) and its backend
    states one: what a rung frees of its peak wherever that peak moves (`frees`)."""
    allocation: Mapping[str, int] = dataclasses.field(default_factory=dict)
    """Physical temporary reservation and logical peaks. Only traced arrays inform a remat saving."""

    @staticmethod
    def of(executable: jax.stages.Compiled, rows: frozenset[tuple[int, int]], *,
           profiled: bool = False) -> LiveSet | None:
        """The live set of `executable`, `rows` the (argument, axis) pairs of the batch's rows, with its
        whole schedule where `profiled` (a search reads one for the misses it prices alone: `FitSearch`'s
        start); None where the backend states none."""
        read = assignment_of(executable)
        if read is None:
            return None
        scaled = unknown = 0
        made = []
        live, allocation = read.peak()
        allocation.update(scaled=0, unknown=0, fixed=0)
        for buffer in live:
            if buffer.kind == "parameter":
                continue
            if buffer.role != "workspace":
                made.append((buffer.bytes, buffer.op_name, tuple(buffer.names), buffer.instruction))
            scales = buffer.scales(rows)
            if scales is None:
                category = "unknown"
                unknown += buffer.bytes
            elif scales:
                category = "scaled"
                scaled += buffer.bytes
            else:
                category = "fixed"
            # Outputs can also scale, but only temporaries reconcile to the assignment's array bytes.
            if buffer.kind == "temporary":
                allocation[category] += buffer.bytes
        profile = LiveProfile.of(read.intervals(), rows) if profiled else None
        return LiveSet(scaled, unknown, tuple(made), profile, allocation)

    def forward_bytes(self, dropped: Callable[[str, tuple[str, ...]], bool]) -> int:
        """The bytes of the values its step's forward made (its op name's first scope under the step and the
        control flow it runs in a `jvp(`: a replayed window's forward inside its conditional and loop
        among them, row 12884) that `dropped` (an op name and the names its value carries) says a rung would
        not keep: those a backward reads, never the backward's own temporaries, which recomputation does not
        free."""
        return sum(size for size, op_name, names, _ in self.made
                   if forward_made(op_name) and dropped(op_name, names))

    def heaviest(self, count: int) -> list[tuple[int, int, str, tuple[str, ...]]]:
        """Its peak's buffers (`made`) grouped by the op that made them and the names they carry, heaviest
        first, the first `count`: each group's bytes, its buffers, the op (where none states one, the kind of
        HLO instruction defining it, `<copy>`, `<fusion>`: its maker) and the names."""
        groups: dict[tuple[str, tuple[str, ...]], list[int]] = {}
        for size, op_name, names, instruction in self.made:
            group = groups.setdefault((op_name or f"<{instruction.split('.')[0]}>", names), [0, 0])
            group[0] += size
            group[1] += 1
        ranked = sorted(groups.items(), key=lambda grouped: grouped[1][0], reverse=True)[:count]
        return [(size, buffers, op_name, names) for (op_name, names), (size, buffers) in ranked]

    def updating(self) -> int:
        """The bytes its peak holds of values its optimizer's update made (`UPDATE_SCOPE` in their op),
        where its working values (a Newton-Schulz iteration's joined stacks) lie: none of a peak within the
        forward or the backward, and none of a value no op states (an unknown phase's, never counted as the
        update's)."""
        return sum(size for size, op_name, _, _ in self.made if UPDATE_SCOPE in op_name)

    def frees(self, dropped: Callable[[str, tuple[str, ...]], bool]) -> int:
        """What a rung that does not keep the forward's values `dropped` says it does not keep frees of the
        step's peak: priced over its whole schedule where its compile states it (`LiveProfile.frees`: the
        peak a rung leaves need not be this one, a 4B decoder's moving from its layers' backward to its head
        once its activations are recomputed), else those values' bytes at its peak (`forward_bytes`)."""
        return self.forward_bytes(dropped) if self.profile is None else self.profile.frees(dropped)


@dataclasses.dataclass(frozen=True)
class Held:
    """One buffer of a compile's schedule as its buffer assignment's heap simulation states it
    (`dew.training.live_buffers.LiveInterval`): its bytes and shape, the op that made it and its checkpoint
    names (`LiveSet.made`'s), whether a microbatch's rows scale it (`LiveSet.of`'s provenance), whether it is
    a residual, the forward's value live into the backward (what a recomputation can drop: a buffer the
    forward makes and frees within it is made again by a rung recomputing it, and a library call's scratch
    by any), and the positions [start, end) of the schedule it is live over in the memory of `storage` (its
    own `buffer` where it took memory of its own; another buffer's where XLA placed it there, an in-place
    fusion's output over its operand, or a buffer freed before it), of trace `trace` (a heap's page)."""

    bytes: int
    op_name: str
    names: tuple[str, ...]
    scaled: bool | None
    """Unknown dimensions count towards an optimistic split forecast only."""
    residual: bool
    trace: int
    start: int
    end: int
    buffer: int
    storage: int
    shape: tuple[int, ...] = ()
    until: int | None = None
    """For a residual, the position past the last at which the forward reads it (`LiveInterval.uses`):
    where a rung recomputing it holds it until (`LiveProfile.peak`); its start's next where the forward
    reads it nowhere."""
    stack: tuple[int, int] | None = None
    """The scan's stack it is a buffer of (`LiveInterval.stack`), where the backward alone reads it past its
    loop (`LiveProfile.of`): the zeros its loop fills, its state, each step's write and the loop's output
    are one stack, which a rung recomputing every buffer of it the backward reads builds none of
    (`LiveProfile.peak`)."""
    filling: bool = False
    """Whether it is one of the values its loop fills its stack through (`LiveInterval.filling`), which
    neither asks for the stack nor drops it."""
    fused: tuple[tuple[Fused, bool], ...] = ()
    """The checkpoint-named values the fusions reading it make from it, held by no buffer of their own
    (`LiveInterval.fused`), each with whether a microbatch's rows scale it, by its own provenance (unknown,
    not): what a rung saving one of those names and recomputing this buffer holds in its place
    (`dew.training.planning.priced`, row 15547)."""


@dataclasses.dataclass(frozen=True)
class LiveProfile:
    """What a compile holds across its whole schedule (`Held`, each buffer's interval of the module-wide
    simulation): the one reading that prices another rung of the same step, whose peak need not be this
    one's (a 4B decoder's step peaked in its layers' backward without recomputation and at its head with
    it), by the buffers that rung would not make (`peak`). A buffer XLA places in its allocation unsimulated
    (a reused or combined temporary heap) has no interval here, so what the rest's peak falls by (`frees`) is
    a difference no such buffer enters."""

    held: tuple[Held, ...]

    @staticmethod
    def of(intervals: Sequence[LiveInterval], rows: frozenset[tuple[int, int]]) -> LiveProfile | None:
        """Build a profile only if the whole execution shares one clock. A set of independently
        scheduled heaps cannot establish the incremental peak of a gathered loop."""
        whole = [interval for interval in intervals if interval.whole and interval.kind != "parameter"]
        if len({interval.timeline for interval in whole}) != 1:
            return None
        backward = min((interval.start for interval in whole if backward_made(interval.op_name)),
                       default=None)

        def within(interval: LiveInterval) -> list[tuple[int, str]]:
            # Its reads while it holds the value: a read past its interval is another call of the
            # computation reading it (a conditional's branch, a loop's body), whose events repeat.
            return [(position, op_name) for position, op_name in interval.uses
                    if position == UNPLACED or interval.start <= position <= interval.end]

        def residual(interval: LiveInterval) -> bool:
            # A forward value live into the backward: held across the backward's first buffer, or read by a
            # backward while it holds it (a replayed forward's value its own pullback reads).
            return (interval.role != "workspace" and forward_made(interval.op_name)
                    and ((backward is not None and interval.start < backward < interval.end)
                         or any(backward_made(op_name) for _, op_name in within(interval))))

        def until(interval: LiveInterval) -> int:
            # Held through its forward's last read of it; to its end where a read is placed nowhere. A value
            # made before the backward began is read by its forward before then: a read at or past the
            # backward's start is taken as the backward's, whatever op name its fusion took. An estimate, the
            # compile its judge: a forward branch XLA schedules after another's backward is read so too, and
            # charging every such read prices the miss-driven decoder's save_dot_except_mlp at 41 MB freed
            # where XLA frees 210 MB, this rule at 209 MB.
            uses = within(interval)
            # A read placed nowhere, or of no op name to tell its phase by (a fusion naming none), holds it
            # to its end: which phase read it is not known, and freeing it earlier would credit a release
            # the compile may not make (train 1406).
            if any(position == UNPLACED or not op_name for position, op_name in uses):
                return interval.end
            ends = backward if backward is not None and interval.start < backward else interval.end + 1
            read = [position for position, op_name in uses if forward_made(op_name) and position < ends]
            if interval.stack is not None:
                # A scan's stack is its loop's, recomputed by no rung: every read of it but the backward's,
                # past the backward's start too, is one the stack is built for (train 1497's F2: a forward's
                # read inside the backward cut, a 90-byte peak priced at 70).
                read = [position for position, op_name in uses if not backward_made(op_name)]
            return max(read, default=interval.start) + 1

        def read_by(interval: LiveInterval, backward: bool) -> bool:
            # Read while it holds the value by the backward's ops (each read placed and named), or by any
            # other: the forward's, the update's, an op no phase is told of or a read placed nowhere.
            return any((position != UNPLACED and backward_made(op_name)) == backward
                       for position, op_name in within(interval))

        # A stack its loop writes alone (`LiveInterval.stack`) is one a rung recomputing it builds none of
        # only where the backward reads it past its loop and nothing else does: its values the loop fills
        # it through read by nothing but the loop (`LiveInterval.filling`), the loop's output read by the
        # backward alone. A read by the forward past the backward's start, by the update or by an op no
        # phase is told of keeps it built (review of row 12463).
        read = [interval for interval in whole if interval.stack is not None and not interval.filling]
        unbuilt = ({interval.stack for interval in read if read_by(interval, backward=True)}
                   - {interval.stack for interval in read if read_by(interval, backward=False)})
        return LiveProfile(tuple(
            Held(interval.bytes, interval.op_name, tuple(interval.names), interval.scales(rows),
                 residual(interval), interval.trace, interval.start, interval.end, interval.buffer,
                 interval.storage, interval.shape, until(interval),
                 interval.stack if interval.stack in unbuilt else None, interval.filling,
                 tuple((value, value.dims is not None and any(dimension is not None and dimension & rows
                                                              for dimension in value.dims))
                       for value in interval.fused))
            for interval in whole))

    @functools.cached_property
    def _events(self) -> list[tuple[int, int, int]]:
        """Each buffer's start and end, in the schedule's order: (position, whether it starts, its index);
        ends before starts at one position, as an interval is half-open."""
        return sorted(event for index, buffer in enumerate(self.held)
                      for event in ((buffer.start, 1, index), (buffer.end, 0, index)))

    @functools.cached_property
    def most(self) -> int:
        """Its peak, every buffer kept (`peak`)."""
        return self.peak()

    def peak(self, kept: Callable[[Held], bool] = lambda buffer: True, split: int = 1,
             added: Sequence[Held] = (), recomputed: Callable[[Held], bool] = lambda buffer: False,
             *, forecast_from: int | None = None) -> int:
        """The most bytes the schedule holds at any position, of the buffers `kept` keeps and those `added`
        in their place (a tiled head's tile over the positions its whole logits held): each storage of each
        trace once, at the most bytes of the buffers kept in it that are live there, a buffer a microbatch's
        rows scale at its share of `split` (rounded up), as the heap simulation counts the memory it occupies
        (a storage reused after it was freed held again where a buffer reusing it is live). A buffer it does
        not keep and `recomputed` says a rung recomputes is held through its forward's last read of it
        (`Held.until`): the rung frees its span past that alone, its forward making and reading it all the
        same; one it does not keep otherwise (a tiled head's whole logits, the copies' casts) is made none.
        A scan's stack the backward alone reads past its loop (`Held.stack`), whose every buffer the backward
        reads a rung recomputes, is never built: every buffer of it, the zeros its loop fills and each
        step's write among them, is made none; one its loop fills it through neither asks for it nor drops
        it (`Held.filling`)."""
        held = self.held + tuple(added)
        # A value its loop fills a stack through is no residual a rung recomputes: held whole while its stack
        # is built, made none with it where it is not (review of row 12463).
        keeps = [buffer.filling or kept(buffer) for buffer in self.held] + [True] * len(added)
        # A residual not kept ends where its forward last reads it, ahead of any end at that position.
        remade = [not keeps[index] and recomputed(buffer) for index, buffer in enumerate(self.held)]
        # A stack held for the backward alone, a row a step, is built by no rung that recomputes it (row
        # 12463: a cold 4B start's forward held 167 GiB of its stacks' in-loop values, none a residual, and
        # no remat was priced to free them).
        unbuilt = ({buffer.stack for buffer in self.held if buffer.stack is not None}
                   - {buffer.stack for index, buffer in enumerate(self.held)
                      if buffer.stack is not None and not buffer.filling and not remade[index]})
        for index, buffer in enumerate(self.held):
            if buffer.stack is not None and buffer.stack in unbuilt:
                keeps[index] = remade[index] = False
        cut = sorted((buffer.start + 1 if buffer.until is None else buffer.until, -1, index)
                     for index, buffer in enumerate(self.held) if remade[index])
        extra = sorted(event for at, buffer in enumerate(added, len(self.held))
                       for event in ((buffer.start, 1, at), (buffer.end, 0, at)))
        events: Iterable[tuple[int, int, int]] = (self._events if not added and not cut
                                                  else heapq.merge(self._events, extra, cut))
        covering: dict[tuple[int, int], collections.Counter[int]] = {}
        live = most = 0

        def moved(index: int, starts: bool) -> None:
            nonlocal live, most
            buffer = held[index]
            size = buffer.bytes
            if buffer.scaled or (forecast_from is not None and buffer.scaled is None):
                size = -(-size * (forecast_from or 1) // split)
            sizes = covering.setdefault((buffer.trace, buffer.storage), collections.Counter())
            before = max(sizes, default=0)
            sizes[size] += 1 if starts else -1
            if not sizes[size]:
                del sizes[size]
            live += max(sizes, default=0) - before
            most = max(most, live)

        for _, starts, index in events:
            if starts < 0:
                moved(index, starts=False)
            elif keeps[index]:
                moved(index, bool(starts))
            elif starts and index < len(remade) and remade[index]:
                moved(index, starts=True)
        return most

    def frees(self, dropped: Callable[[str, tuple[str, ...]], bool], split: int = 1) -> int:
        """What its schedule's peak would fall by at `split` without the residuals (`Held.residual`) that
        `dropped` says a rung would not keep: the peak of every buffer less the peak of the rest, wherever in
        the schedule each falls."""
        def recomputed(buffer: Held) -> bool:
            return buffer.residual and dropped(buffer.op_name, buffer.names)

        return ((self.most if split == 1 else self.peak(split=split))
                - self.peak(lambda buffer: not recomputed(buffer), split, recomputed=recomputed))


CONTROL_SCOPES = re.compile(r"cond|while|body|body_fun|cond_fun|branch_\d+_fun")
"""The scopes JAX names a step's control flow by in an op's name (`jax.lax.cond`'s branches, a loop's body
and condition), under which a replayed window's forward stands (`Transaction.step`'s replay)."""


def _first_scope(op_name: str) -> str:
    """The first scope of the op `op_name` names under the step's own and the control flow it runs in
    (`CONTROL_SCOPES`)."""
    return next((scope for scope in op_name.split("/")[1:] if not CONTROL_SCOPES.fullmatch(scope)), "")


def forward_made(op_name: str) -> bool:
    """Whether the op `op_name` names was made by a step's forward: its first scope (`_first_scope`) a
    `jvp(`, where a backward's is a `transpose(` (`backward_made`)."""
    return _first_scope(op_name).startswith("jvp(")


def backward_made(op_name: str) -> bool:
    """Whether the op `op_name` names was made by a step's backward: its first scope a `transpose(`."""
    return _first_scope(op_name).startswith("transpose(")


def extent(shape: Sequence[int]) -> tuple[int, ...]:
    """`shape`'s sizes past its unit axes, by size: a parameter's and its buffers' however laid out."""
    return tuple(sorted(size for size in shape if size != 1))


def gathered_rise(profile: LiveProfile, span: tuple[int, int], copied: int, summed: int,
                  gathered: frozenset[tuple[int, ...]] = frozenset()) -> int:
    """What a sharded compile's peak (`profile`, XLA's buffer assignment) rises by where its looped block of
    layers `span` is read gathered once: its copy (`copied`) held from the block's first forward buffer to
    its last backward one and its partial sum (`summed`) over its backward, at the most held anywhere (a peak
    may move into the loop), the block's buffers those its layers' scopes or a scanned run's holding them
    name. Where `gathered` names parameters' extents (`extent`), the block's buffers of
    one (each pass's gathered weights and unreduced gradient, which the copy and sum alias) are dropped: a
    bound below, for an ask its own compile measures. Whole where no buffer states the block, the partial
    sum whole where none of its backward does."""
    def within(op_name: str) -> bool:
        # The stack's own scope of a buffer: its first naming layers, a layer's own or a scanned run's
        # holding it (`layers_3_7`, `group_layers`), past which a periodic run's body names its period's
        # layers from its own first (`PipelineStage`).
        layers = next((run for scope in op_name.split("/") if (run := group_layers(scope)) is not None), None)
        return layers is not None and layers.start < span[1] and span[0] < layers.stop

    block = [buffer for buffer in profile.held if within(buffer.op_name)]
    forward = [buffer.start for buffer in block if forward_made(buffer.op_name)]
    if not forward:
        return copied + summed
    end = max(buffer.end for buffer in block)
    backward = [buffer.start for buffer in block if backward_made(buffer.op_name)]
    spans = [(copied, min(forward))]
    if backward:
        spans.append((summed, min(backward)))
    added = [Held(held, "", (), scaled=False, residual=False, trace=0, start=first, end=end, buffer=~index,
                  storage=~index) for index, (held, first) in enumerate(spans)]
    apart = {id(buffer) for buffer in block if extent(buffer.shape) in gathered}
    rise = max(profile.peak(lambda buffer: id(buffer) not in apart, added=added) - profile.most, 0)
    return rise + (0 if backward else summed)


def fits_everywhere(read: Callable[[], int | None], refusals: list[Exception]) -> tuple[bool, int | None]:
    """A local memory miss rejects just this candidate everywhere. Carry the reason in the same round
    as the verdict, so a sibling losing its admission cannot strand a peer or discard an earlier fit."""
    from dew._coordination import agreed_values

    def measured() -> int | str | None:
        try:
            return read()
        except communicators.CommunicatorRoom as error:
            refusals.append(error)
            return str(error)

    room, votes = agreed_values("a step's fit", measured, lambda value: (
        value if isinstance(value, str) else value is None or value >= 0))
    for rank, vote in enumerate(votes):
        if isinstance(vote, str):
            if not isinstance(room, str):
                refusals.append(RuntimeError(f"process {rank}: {vote}"))
            return False, None
    return all(votes), room if isinstance(room, int) else None


def step_fits(executable: jax.stages.Compiled | None, mesh: Mesh, held: int = 0,
              built: int = 0, *, placed: bool = True) -> tuple[bool, int | None]:
    """Whether the compiled step fits in the free memory of every device of `mesh`,
    and this process's headroom (`step_headroom`), None where it reads none.

    Each device must also hold `held` more bytes, `built` of them among the step's arguments
    (`step_headroom`), and the processes that hold them agree on the answer. A step that XLA
    refused for memory (`compiled_if_it_fits`) does not fit, and its process still takes part in
    the agreement. Where the state is not `placed` yet, the devices' free bytes in all hold the step
    (`available`).
    """
    fit, headroom, _ = step_fits_admitted(executable, mesh, held, built, placed=placed)
    return fit, headroom


def step_fits_admitted(executable: jax.stages.Compiled | None, mesh: Mesh, held: int = 0, built: int = 0,
                       *, placed: bool = True, options: jax.stages.CompilerOptions | None = None,
                       refusals: list[Exception] | None = None
                       ) -> tuple[bool, int | None, tuple[int, int, int] | None]:
    """`step_fits`, with the terms this process admitted the step by (`step_admitted`), read within the
    one agreement, so a process whose read fails ends every process's check with its error. A compile XLA
    stopped past the limit it compiled under (`CompiledMemory.stopped`) runs nowhere: its headroom is at most
    that limit, as `options` state it, less its sum, and never zero or more, whatever the allocator reads or
    where it reads none, so no process admits it; a whole binary is judged by its memory alone."""
    local = [device for device in mesh.devices.flat if device.process_index == jax.process_index()]
    errors = [] if refusals is None else refusals
    if executable is None:
        return fits_everywhere(lambda: -1, errors)[0], None, None
    terms: list[tuple[int, int, int] | None] = [None]

    def read() -> int | None:
        headroom, terms[0] = step_admitted(executable, local, held, built, placed=placed)
        memory, limit = compiled_memory(executable), (options or {}).get(LIMIT_EXIT)
        if memory is not None and memory.stopped:
            # Short by its sum past the limit it stopped at, where `options` state it; refused whatever the
            # allocator reads, or where it reads none.
            short = min((limit if isinstance(limit, int) else 0) - memory.summed, -1)
            headroom = short if headroom is None else min(headroom, short)
        elif headroom is None or headroom >= 0:
            communicators.admit_pool_program(executable, mesh)
        return headroom

    fit, headroom = fits_everywhere(read, errors)
    return fit, headroom, terms[0]


def refuse_wide_floats(state: TrainState, mesh: Mesh) -> None:
    """Refuse parameters stored in float64 or complex128 on a TPU mesh.

    XLA's TPU backend has no 64-bit floats. It rewrites them into pairs of
    32-bit ones, which are not IEEE doubles (0.02 came back as
    0.01999999999999999 on a v6e), and the rewrite has no case for nextafter,
    which a truncated normal initializer runs. Parameters stored in float64
    ask for exactly the bits that rewrite loses, and their optimizer
    moments and EMA copy follow them. Other state that x64 makes float64,
    such as a dynamic loss scale's power of two, is exact in the pairs and
    trains as it did."""
    if mesh.devices.flat[0].platform != "tpu":
        return
    wide = [jax.tree_util.keystr(path) for path, leaf in jax.tree_util.tree_leaves_with_path(state.variables)
            if leaf.dtype in (jnp.float64, jnp.complex128)]
    if wide:
        others = f" and {len(wide) - 1} more parameters" if len(wide) > 1 else ""
        raise ValueError(
            f"params{wide[0]}{others} are stored in 64-bit floats, and a TPU has no float64: XLA "
            "rewrites it into pairs of float32, which are not IEEE doubles and have no "
            "nextafter. Store the parameters in float32 on a TPU, or train them on a CPU or a GPU.")



def tiled_start[LossT, EffectsT](objective: Objective[LossT, EffectsT], templated: Callable[[], bool]
                                 ) -> tuple[tuple[int, int] | None, bool] | None:
    """Move a cold fit search's start, `objective`'s head, to its tile (`Objective.tile_head`, fused where its
    loss fuses) where the start's loss trace found the head it scores whole would take the template's
    gradients tiled (`templated`, `dew.training._candidates.head_templated`), before the search lowers any
    step (row 16062: it lowered the whole head's step to read it, then let it go): the fused linear-CE tile,
    faster than the whole logits and holding a tile of them, which the template's selector decides per head,
    operands and platform, not a rule (row 16822), as the objective takes it (`Objective.tiles_first`, which
    asks `templated` of a head it would move alone). The head it moved to, its tile and fusion, its search's
    base and its compiler's later layouts' start from then; None where it moved none."""
    if not objective.tiles_first(templated):
        return None
    _log.info("starting at %s: the head's tiled gradients take the template", objective.tile_head())
    return head_tile_of(objective), head_fused_of(objective)

def recompute_more[LossT, EffectsT](objective: Objective[LossT, EffectsT],
                                    base: tuple[int, int] | None = None) -> bool:
    """Move the objective one rung up its ladder, and return whether there was a rung to move to.

    At each remat rung a head that keeps its whole logits for the backward
    pass, or the run's own tile `base`, comes first, then the generation's
    tile (`LMObjective.head_tile`), fused where the step takes the head's
    gradient in its forward, then that tile unfused (`unfuse_head`); after
    that, each module the objective trains recomputes one rung more
    (`remat_more`), with the head back at `base`, fused. A tiled head costs
    less than recomputing more, and more than the whole logits:
    Llama-3.1-8B at 2 x 4096 on two H100s ran 563.0 ms a step tiled under
    'minimal' and 540.0 ms whole, at the same 66.5 GiB peak. The fused head
    is the faster tiled head, its chunk holding a whole vocabulary's logits
    where a tile holds a tile's: at an 8B's head on an A100 (4096 tokens in
    one chunk) 58.4 ms against 64.9.
    """
    if head_tile_of(objective) == base and objective.tile_head() is not None:
        return True
    if objective.unfuse_head() is not None:
        return True
    if not remat_more(objective):
        return False
    objective.restore_head(base, fused=True)
    return True


def remat_more[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Move each module the objective trains one rung up its own remat ladder
    where it goes on (`Recomputing.recompute_more`), and return whether any
    moved."""
    return moved(objective, lambda module: module.recompute_more() if isinstance(module, Recomputing)
                 else None)


def remat_topped[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> int:
    """How many modules the objective trains stand at the top of their remat ladders (`Recomputing`, whose
    `recompute_more` is None there): their whole recomputation, which a "selective" run's search stops short
    of (`dew.training.policy.FitPolicy.remat`)."""
    return sum(1 for entry in objective.program_key()
               if entry.trained and isinstance(entry.module, Recomputing)
               and entry.module.recompute_more() is None)


def remat_topmost[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> None:
    """Climb every module the objective trains to the top of its remat ladder (`remat_more`), its whole
    recomputation: where a "full" run's step starts (`dew.training.policy.FitPolicy.remat`), its search's and
    its lowering's alike."""
    while remat_more(objective):
        pass


def unclimbed[Module: nn.Module](module: Module, policy: RematPolicy | None = None) -> Module:
    """`module` at the remat its run configures, `policy` (None, its class's own): a decoder's layer policy
    (`RematChoosing`), or its class's default where its recomputation is a field of its own (`remat`, a DiT's
    `RematChoice`). A saved step's model records the rung its run's planner climbed it to (`remat_more`),
    which a resume's plan takes back from its rung record (`remat_admits`), never as the model's own: a resume
    that builds the model a step declares builds it here first (rows 14435, 15515: built as recorded, it
    stated its remat beside the run's, which `Trainer` refuses)."""
    if isinstance(module, RematChoosing):
        return module.with_remat(policy)
    field = {field.name: field for field in dataclasses.fields(module)}.get("remat")
    if field is None or field.default is dataclasses.MISSING:
        return module
    return module.clone(remat=field.default)


def remat_admits[LossT, EffectsT](objective: Objective[LossT, EffectsT], rung: Mapping[str, object],
                                  remat: str) -> bool:
    """Whether the remat a saved `rung` records (an ahead step's plan, a checkpoint's) is one the run's
    policy takes (`dew.training.policy.FitPolicy.remat`), its objective climbed to it and not moved: any under
    "auto" and "full", which climbs on to the ladders' tops; none recomputing under "none"; no module more at
    its ladder's top than the run's configuration puts there under "selective"."""
    if remat in ("auto", "full"):
        return True
    trained = [entry.trained for entry in objective.program_key()]
    climbed = [module for module, held in zip(_climbed(objective, rung), trained, strict=True)
               if held and isinstance(module, Recomputing)]
    if remat == "none":
        return all(module.recompute_record() is None for module in climbed)
    return sum(module.recompute_more() is None for module in climbed) <= remat_topped(objective)


def remat_offloaded[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Move each module the objective trains at the top of its ladder to its sibling that offloads the
    residuals it would recompute (`OffloadsResiduals.recompute_offloaded`), and return whether any
    moved."""
    return moved(objective, lambda module: module.recompute_offloaded()
                 if isinstance(module, OffloadsResiduals) else None)


def _uses_host_offload[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Whether any trained module of `objective` actively configures host-memory residual offloading."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES

    rec = recompute_record(objective)
    # Each module's rung, an `auto` loop's resolved passes beside it set aside (`rung_of`).
    entries = [rung_of(entry) for entry in (rec if isinstance(rec, list) else [rec])]
    for entry in entries:
        if isinstance(entry, Mapping) and entry.get("offload"):
            return True
        if isinstance(entry, str) and (policy := REMAT_POLICIES.get(entry)) is not None and policy.offload:
            return True
    return False


def offloads[LossT, EffectsT](objective: Objective[LossT, EffectsT]) -> bool:
    """Whether a module the objective trains is at the top of its ladder with a sibling that offloads the
    residuals it recomputes (`OffloadsResiduals.recompute_offloaded`), which `remat_offloaded` moves to."""
    return any(isinstance(entry.module, OffloadsResiduals) and entry.module.recompute_offloaded() is not None
               for entry in objective.program_key() if entry.trained)


def moved[LossT, EffectsT](objective: Objective[LossT, EffectsT],
          step: Callable[[nn.Module], nn.Module | None]) -> bool:
    """Put each module the objective trains where `step` takes it (None leaves it), and return whether
    `step` took any."""
    entries = objective.program_key()
    stepped = [step(entry.module) if entry.trained else None for entry in entries]
    if all(module is None for module in stepped):
        return False
    objective.substitute([entry.module if module is None else module
                          for module, entry in zip(stepped, entries, strict=True)])
    return True




DENSE = {"bfloat16": "bf16", "float8_e4m3fn": "fp8", "float8_e5m2": "fp8"}
"""The dense peak (`GpuTarget.peaks`, by its datasheet's name) a step computing in each dtype runs its
products at; a dtype no datasheet rates (float32 among them) prices nothing."""


@dataclasses.dataclass(frozen=True)
class StepPrice:
    """A plan's step in seconds on its devices, priced from its compile (`device_price`, `streamed_price`):
    `compute`, its device's hardware FLOPs (a remat's recompute counted where it runs) over the part's dense
    peak; `link`, the bytes a step that streams its parameters from the host moves over the host link, at
    the link's rate (`GpuTarget.host_link_rate`); `host`, its update's bytes over the host's memory, the
    optimizer's on the host. The overlap rule: a streamed step fetches each layer's rows while it computes
    the last, forward and backward alike, so its link costs only what it runs past the compute; the update
    runs after the backward, beside nothing (`seconds`). Datasheet peaks, both sides alike: what ranks the
    two plans, not what either takes."""

    compute: float
    link: float = 0.0
    host: float = 0.0

    @property
    def seconds(self) -> float:
        return max(self.compute, self.link) + self.host

    def record(self) -> dict[str, JSON]:
        return {"compute": self.compute, "link": self.link, "host": self.host, "seconds": self.seconds}


class Unpriced(ValueError):
    """A plan no step price ranks (`StepPrice`): its part states no dense peak for its dtype or no host link,
    or its compile states no FLOPs. Said by name where the plans are chosen (`streamed_plan`)."""


def dense_rate(target, dtype) -> float:
    """The dense FLOPs a second `target`'s part runs a step computing in `dtype` at (`DENSE`); refused
    (`Unpriced`) where its datasheet rates none."""
    name = DENSE.get(jnp.dtype(dtype).name)
    rate = None if name is None else target.peaks.get(name)
    if rate is None:
        raise Unpriced(f"{target.device_kind} states no dense peak for {jnp.dtype(dtype).name} "
                       "(`GpuTarget.dense_peaks`)")
    return rate


def device_price(flops, target, dtype) -> StepPrice:
    """A plan's step on its devices alone (`StepPrice`): its compiled program's hardware FLOPs, a rung's
    recompute among them, over the dense rate."""
    if flops is None:
        raise Unpriced("the step's compile states no FLOPs (a loop of unstated length)")
    return StepPrice(flops.hardware / dense_rate(target, dtype))


def streamed_price(flops, target, dtype, parameters: int, update: float, *, read_once: int = 0) -> StepPrice:
    """A step that streams its `parameters` bytes, a device's shards, from the host each step
    (`Layout(host=("variables",))`): its device's program's FLOPs (`device_price`); over the link, every
    layer's rows fetched for the forward and again for the backward, which recomputes the forward from
    them, and the gradient back (three times the parameters' bytes), and `read_once` bytes more the forward
    reads and nothing differentiates (an EMA reference's weights); on the host, its `update` seconds, the
    update reading and writing its process's bytes (its parameters, their gradient and the optimizer's
    state) at its host's memory rate (`host_update_seconds`, `host_memory_rate`)."""
    link = target.host_link_rate
    if link is None:
        raise Unpriced(f"no host-link rate stated for {target.device_kind} (`GpuTarget.host_links`)")
    return dataclasses.replace(device_price(flops, target, dtype), link=(3 * parameters + read_once) / link,
                               host=update)


def host_update_seconds(updated: int, host_rate: float) -> float:
    """A streamed step's update on its host (`StepPrice.host`): its `updated` bytes read and written at
    `host_rate`. A streamed step is never priced under it, its link and compute aside (`StepPrice.seconds`):
    a device plan priced no dearer is chosen before the streamed step compiles
    (`dew.training.streaming.laid_start`)."""
    return 2 * updated / host_rate


_HOST_RATE: contextvars.ContextVar[float | None] = outside_pricing(
    contextvars.ContextVar("dew_host_memory_rate", default=None))


def host_memory_rate() -> float:
    """This host's memory in bytes a second, read once a process: the least of three copies of a 256 MiB
    array's time, a read and a write of each byte. A host's memory is no GPU part's (the GPU's table states
    its link, `GpuTarget.host_links`), so it is measured where the run is, or the rate a block states for
    the host a run is priced for (`host_memory_stated`)."""
    stated = _HOST_RATE.get()
    return _host_memory_rate() if stated is None else stated


@contextlib.contextmanager
def host_memory_stated(rate: float) -> Iterator[None]:
    """Within the block, the host a run is priced for moves `rate` bytes a second (`host_memory_rate`): a
    host other than the one measuring, as a stated GPU is another than the one compiling
    (`dew.training.ahead.stand_in_gpus`)."""
    token = _HOST_RATE.set(rate)
    try:
        yield
    finally:
        _HOST_RATE.reset(token)


@functools.cache
def _host_memory_rate() -> float:
    import time

    import numpy as np

    source = np.ones(2 ** 25, np.float64)
    target = np.empty_like(source)
    seconds = []
    for _ in range(3):
        began = time.perf_counter()
        np.copyto(target, source)
        seconds.append(time.perf_counter() - began)
    return 2 * source.nbytes / min(seconds)


def pool_record(devices: Sequence) -> dict[str, JSON]:
    """The allocator's limit a plan was made against, its tightest device's (`device_memory`), with the pool's
    share and its source (`dew._devices.pool_statement`): a plan held to JAX's 75% of the device, its backend
    opened before Dew sized the pool, is visible as such. Devices this process does not attach plan against
    the memory stated for them (`compile_only`), at the share their loading run takes; a process with none of
    the plan's states its own backend's."""
    limits = [limit for device in devices if (limit := device_memory(device).get("bytes_limit")) is not None]
    # Devices this process does not attach plan at the share their loading run states (`stated_share`).
    shares = [pool_share() if (share := stated_share(device)) is None else share
              for device in devices if not attached(device)]
    stated = ({"share": min(shares), "source": "compile_only"} if shares else
              pool_statement(next(iter(devices or jax.local_devices()))))
    return {"limit": min(limits, default=None), **stated}

def rewrite_record(made) -> dict[str, JSON]:
    """A region the algebra pass rewrote as a compile traced its program (`dew.algebra.engine.AlgebraReport`,
    `records.rewrites`): its equations, the sets admitted and the matches each fired, its iterations, nodes
    and limits, its price before and after, its seconds, the roots its splice took, and whether an earlier
    window of its structure derived it."""
    fired: dict[str, JSON] = dict(made.fired)
    limits: list[JSON] = list(made.limits)
    admitted: list[JSON] = list(made.admitted)
    return {"equations": made.equations, "admitted": admitted, "fired": fired, "iterations": made.iterations,
            "nodes": made.nodes, "limits": limits, "limited": made.limited, "before": made.before,
            "after": made.after, "seconds": made.seconds, "spliced": made.spliced, "reused": made.reused}
