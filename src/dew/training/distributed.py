"""The trainer's side of placement: the step's batch arguments (`STEP_BATCH`, `step_reads`), a stream's
checks and microbatch staging (`check_stream`, `stage_microbatches`), the links a run measures between
processes, and a run's first state traced and placed (`traced_draw`, `placed_start`). Where arrays live
is `dew.distributed.placement`'s."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import hashlib
import math
import statistics
import sys
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, NamedTuple, Protocol

import jax
import numpy as np
from jax.ad_checkpoint import checkpoint_name
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P, Sharding

from dew import _facts, communicators
from dew._cache import holding, keep, kept_beside, read_kept
from dew._coordination import from_every_process
from dew._devices import device_memory
from dew._records import JSON, number, record
from dew.batch import EXAMPLE_ROWS, PHASE, Batch, Variables
from dew.data.dataset import (
    Checkpointable,
    DataPartition,
    Loader,
    PhasedStream,
    StepPhases,
    rows_of,
    stream_identity,
)
from dew.data.ramp import RampedStream
from dew.distributed.batches import Signature
from dew.distributed.host import transfer, transferred
from dew.distributed.placement import Layout, Placement, link_topology, placed_shapes
from dew.mesh import (
    FSDP_AXIS,
    STAGE_AXIS,
    LayoutRefused,
    batch_axes,
    bound_rules,
    mesh_axes,
    spec_axes,
    spec_partitions,
)
from dew.nn.backbones.layer_names import over_rows
from dew.nn.host_memory import bank_row
from dew.nn.kernels.begun import Compiling, compiling
from dew.nn.kernels.options import OuterProgram, Placements, owned_program
from dew.nn.numerics import Numerics
from dew.nn.sharding import Link, microbatched
from dew.objectives.base import Initializer
from dew.objectives.drawn import Held, Parts, drawing, drawn_rest, reassembled
from dew.state import TrainState, apart, together
from dew.telemetry import room
from dew.telemetry.benchmark import samples
from dew.telemetry.instrumentation import GRANULE, compiled_memory

if TYPE_CHECKING:
    from dew.training.rollout import Rollout


def stage_microbatches(mesh: Mesh, asked: int | None) -> int:
    """The microbatches a pipelined step feeds through `mesh`'s stage axis: as
    `asked`, else one a stage. A mesh without a stage axis has one stage."""
    stages = mesh.shape.get(STAGE_AXIS, 1)
    if asked is None or asked == stages:
        return stages
    if stages == 1:
        raise ValueError(f"microbatches ({asked}) feed the stage axis, which this mesh does not split; "
                         f"give it stages or leave microbatches unset")
    if asked < stages or asked % stages:
        raise ValueError(f"microbatches must be a positive multiple of the stage axis's {stages}, "
                         f"got {asked}")
    return asked


class Ruled(Protocol):
    layout: Layout


def ruled[Owner: Ruled, **Arguments, Result](
        method: Callable[Concatenate[Owner, Arguments], Result]
) -> Callable[Concatenate[Owner, Arguments], Result]:
    """`method`, run under its owner's layout's rules: they place a batch's
    rows (`batch_axes`) and a run's data shares as they place the activations
    its trace constrains."""
    @functools.wraps(method)
    def run(owner: Owner, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with bound_rules(owner.layout.axis_rules):
            return method(owner, *args, **kwargs)
    return run


class Scoped(Protocol):
    """A trainer as its scope reads it (`trainer_scope`): its numerics and its rollout."""

    @property
    def numerics(self) -> Numerics | None: ...

    @property
    def rollout(self) -> Rollout | None: ...


@contextlib.contextmanager
def trainer_scope(trainer: Scoped) -> Iterator[None]:
    """The block every program `trainer` traces is traced within: its state storing its decoders' runs
    stacked as their scan reads them (`decoder_stages.trained`), under its numerics where it holds any
    (`TrainerAdvanced.numerics`, `generation.run_precision`): their products, forms, recipe and outputs. A
    run sampling its rollouts from its state (`TrainerAdvanced.rollout`) keeps it on its layers: a decode's
    scan copies every layer's matrices out of a stacked store for a kernel XLA has no FFI handler for, on
    each step admitting a prompt or drawing more rows than XLA's product takes (row 19991: 2.51 ms against
    1.73 ms a step at one row). Its entry points take it (`in_trainer_scope`), and the preamble a step
    compiled ahead shares (`ahead._targeted`)."""
    from dew.nn.backbones.decoder_stages import trained
    from dew.nn.kernels.generation import run_precision

    numerics = trainer.numerics
    with (trained() if trainer.rollout is None else contextlib.nullcontext(),
          contextlib.nullcontext() if numerics is None else run_precision(numerics)):
        yield


def in_trainer_scope[Owner: Scoped, **Arguments, Result](
        method: Callable[Concatenate[Owner, Arguments], Result]
) -> Callable[Concatenate[Owner, Arguments], Result]:
    """`method`, every program it traces traced as its owner's (`trainer_scope`)."""
    @functools.wraps(method)
    def run(owner: Owner, *args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        with trainer_scope(owner):
            return method(owner, *args, **kwargs)
    return run


GATHERED = 1 << 28
"""The bytes of the result an all-gather measuring a link gathers where its devices hold the room
(`link_probe`): the size of the collectives the link's decisions price where they matter."""


class LinkProbe(NamedTuple):
    """The all-gather a link's figure is measured by (`link_probe`): its `executable`, the one admitted, its
    `source`, sharded over the link's axis, and the bytes of the whole result it `gathered`."""

    executable: jax.stages.Compiled
    source: jax.Array
    gathered: int


def _granules(size: int) -> int:
    """`size` bytes as an allocation of the allocator's takes them, whole granules (`GRANULE`)."""
    return -(-size // GRANULE) * GRANULE


def _admitted(memory: Sequence[Mapping[str, int]], grows: Sequence[int | None], shard: int, gathered: int,
              temporaries: int) -> bool:
    """Whether every device, its allocator read as `memory` and `grows` (`room.unclaimed`), gives a gather
    its `shard`, then the whole array it `gathered`, then the `temporaries` its compile states, each an
    allocation of its own as room places them in turn (`room.placeable_in_turn`): the two arrays as any
    array, the gathered one in one piece, and the bytes a device holds for its programs' temporaries
    (`room.reserved`, Rime's workspace) crediting the temporaries alone, which no array is placed in."""
    return all(room.placeable_in_turn(
        held, free, [shard, gathered, max(temporaries - room.reserved(held), 0)])
        for held, free in zip(memory, grows, strict=True))


def probe_size(memory: Sequence[Mapping[str, int]], grows: Sequence[int | None], ways: int,
               workspace: int = 0) -> int:
    """The bytes of the result an all-gather measuring a link over `ways` devices gathers (`link_bandwidth`),
    read off the devices' allocators alone (`memory`, `device_memory`; `grows`, what each pool can still
    take, `room.unclaimed`), nothing compiled or placed: the most whole elements, `GATHERED` at most, whose
    shard and result, each whole granules, and a `workspace` of temporaries room gives in turn on every
    device (`_admitted`), whatever the allocator: a pool of blocks, one that grows, or one that states its
    free bytes alone; `GATHERED` where no device states its memory."""
    unit = 4 * ways
    most = GATHERED // unit
    if not room.stated(memory):
        return most * unit

    def fits(units: int) -> bool:
        size = units * unit
        return _admitted(memory, grows, _granules(size // ways), _granules(size), workspace)

    low, high = 0, most
    while low < high:  # The most elements room admits: admitting is monotone in them.
        middle = (low + high + 1) // 2
        low, high = (middle, high) if fits(middle) else (low, middle - 1)
    return low * unit


def link_probe(mesh: Mesh, axis: str, size: int, memory: Sequence[Mapping[str, int]],
               grows: Sequence[int | None]) -> LinkProbe | None:
    """The all-gather of a `size`-byte result (`probe_size`) that measures `mesh`'s `axis`'s link, admitted
    on the local devices' allocators as `memory` and `grows` read them: compiled, and its argument, outputs
    and temporaries as its executable states them given in turn (`_admitted`), every process alike. Where
    they are not, compiled again at the size room gives beside the temporaries it states, and admitted
    alike. Its communicators are admitted beside XLA's pool as a step's are (`_pooled`; row 21221: a sized
    pool of several processes gathered without). Its source is placed only once the executable it runs is
    admitted; None where none is."""
    ways, sharding = mesh.shape[axis], NamedSharding(mesh, P(axis))
    program = owned_program(jax.shard_map(
        lambda shard: jax.lax.all_gather(shard, axis, tiled=True), mesh=mesh,
        in_specs=P(axis), out_specs=P(), axis_names={axis}, check_vma=False))

    def admitted(count: int) -> tuple[jax.stages.Compiled, bool, int]:
        """The gather of `count` elements compiled, whether every process gives it room, and the
        temporaries it states, the pool's most."""
        executable = program.compiled(jax.ShapeDtypeStruct((count,), np.float32, sharding=sharding))
        stats = compiled_memory(executable)
        assert stats is not None, "a device whose allocator states its memory states its programs'"
        fits = not room.stated(memory) or _admitted(memory, grows, _granules(stats.argument),
                                                    room.placed_beside(stats, 0), _granules(stats.temp))
        return executable, all(from_every_process(fits)), max(from_every_process(_granules(stats.temp)))

    count = size // 4
    executable, fits, workspace = admitted(count)
    if not fits:
        count = min(from_every_process(probe_size(memory, grows, ways, workspace))) // 4
        if not count:
            return None
        executable, fits, _ = admitted(count)
    if not fits or not _pooled(executable, mesh):
        return None
    source = jax.make_array_from_callback(
        (count,), sharding, lambda index: np.zeros(sharding.shard_shape((count,)), np.float32))
    return LinkProbe(executable, source, count * 4)


def _pooled(executable: jax.stages.Compiled, mesh: Mesh) -> bool:
    """Whether every process admits `executable`'s communicators beside XLA's pool: a sized pool of several
    processes's inside one agreement, as a step's are (`communicators.admit_pool_program`,
    `memory.fits_everywhere`), a refusal on any process the pool's; a program a compile admitted already
    (`communicators.admit`) where the pool is unsized or one process's."""
    from dew.training.memory import fits_everywhere

    def admit() -> int:
        communicators.admit_pool_program(executable, mesh)
        return 0

    return fits_everywhere(admit, [])[0]


def link_bandwidth(mesh: Mesh, axis: str) -> float | None:
    """What one device receives a second in an all-gather over `mesh`'s
    `axis` of a `size`-byte result, with every group along the axis
    gathering at once as a step's do: (N - 1) / N of the result over the
    median of five gathers, after two that warm the collective. Every
    process takes the pool's lowest figure, so every process decides from
    the same number and compiles the same program; the slowest group bounds
    the step anyway. None where no device holds room for the gather or
    its communicators (`link_probe`), every process alike.

    `dew.nn.sharding.down_projection` reads the tensor axis's to decide
    whether a down-projection of the residual runs on each tensor shard's
    own tokens, and `dew.nn.sharding.split_positions` the sequence axis's.
    The result, 256 MiB (`GATHERED`), of which a device receives at least half,
    is the size of the collectives those decisions price where they matter
    (DeepSeek-V3's residual gradient over 16384 tokens is 235 MB in bf16),
    past the sizes where a collective's latency counts: on 4x RTX 3090 an
    NVLink pair's all-gather moved 8.2 GB/s a device at 4 MiB and 31.0 at
    128 MiB. A device whose allocator has room for less gathers what its
    room admits (`probe_size`, `link_probe`): a small share's figure, which
    latency weighs on, prices its gathers slower, never faster.

    A pool keeps its figure beside the persistent compilation cache, by the
    axis and the devices it spans, and a later pool on them takes it, a
    resume among them: the decisions from it shape the step, and a figure
    measured again moves by noise, across a threshold one time in some. A
    figure kept is taken only where the pool that kept it asked for no
    less than this pool would (`probe_size`), whatever its admission gathered."""
    topology, ways = link_topology(mesh, axis), mesh.shape[axis]
    local = [each for each in mesh.devices.flat if each.process_index == jax.process_index()]
    memory = [device_memory(device) for device in local]
    # What each pool can still take, of an allocator that states its limit (`room.stated`); a CPU's none.
    grows = ([room.unclaimed(device, held) for device, held in zip(local, memory, strict=True)]
             if room.stated(memory) else [None] * len(local))
    size = min(from_every_process(probe_size(memory, grows, ways)))
    if not size:
        return None
    record = _link_record(topology)
    # Every process gathers, or none does: a pool measures unless each of its processes reads the figure,
    # kept for exactly this placement; a record no process can read (another writer's truncated file) is
    # one it does not see, never an error one process raises while its peers wait in the gather.
    kept = None if record is None else read_kept(record)
    figure = (kept.get("bytes_per_second") if isinstance(kept, dict) and kept.get("topology") == topology
              and isinstance(asked := kept.get("requested"), int) and asked >= size else None)
    # Compare before converting: JSON integers can exceed the range of a float.
    seen = (float(figure) if isinstance(figure, int | float) and not isinstance(figure, bool)
            and 0 < figure <= sys.float_info.max else None)
    figures = from_every_process(seen)
    if all(each is not None for each in figures):
        return min(each for each in figures if each is not None)
    probe = link_probe(mesh, axis, size, memory, grows)
    if probe is None:
        return None

    def gathered(source: jax.Array) -> jax.Array:
        """One gather, its first run, whose load and communicators the pool's room is charged, through the
        boundary every program Dew runs crosses (`communicators.called`), as a step's first run is."""
        return communicators.called(probe.executable, lambda: probe.executable(source))

    seconds = samples(gathered, probe.source, warmup=2, repeats=5)
    received = min(from_every_process((ways - 1) / ways * probe.gathered / statistics.median(seconds)))
    if record is not None and jax.process_index() == 0:
        keep(record, {"topology": topology, "bytes_per_second": received, "requested": size,
                      "bytes": probe.gathered}, "the link's figure")
    return received


def link_axes(mesh: Mesh, shardings: TrainState) -> list[str]:
    """The axes of `mesh` a step's weight gathers may cross, in one order: those its placement of a state
    (`shardings`, `Stepping.shardings`) shards the variables over, each wider than one device."""
    axes = {axis for sharding in jax.tree.leaves(shardings.variables) if isinstance(sharding, NamedSharding)
            for axis in spec_axes(sharding.spec)}
    return sorted(axis for axis in axes if mesh.shape[axis] > 1)


def stated_gathers(links: Mapping[str, Link]) -> dict[str, float | None]:
    """The bytes a second of the FSDP link of `links`, a run's stated ones, by its axis, none where they
    state none: what a step kept for a later process and one compiled ahead are known by beside their rung,
    whatever another process measures of it; a tensor or sequence link's figure, which a step's trace reads,
    its pretrace key holds apart (`ahead.pretrace_key_for`), an ahead step's own taken over the run's."""
    return {axis: link.bytes_per_second for axis, link in links.items() if axis == FSDP_AXIS}


def placed_figures(mesh: Mesh, rates: Mapping[str, float | None]) -> dict[str, float | None]:
    """`rates`, the figures of `mesh`'s links by axis, by the placement each spans (`link_topology`): what
    a plan priced at them is kept under (row 21137)."""
    return {link_topology(mesh, axis): rate for axis, rate in rates.items()}


def link_figures(bandwidths: Mapping[tuple[Mesh, str], float | None]) -> dict[str, JSON]:
    """The link figures a checkpoint's rung keeps (`StepCompiler.checkpoint_rung`): each figure of
    `bandwidths` a step traced with, by mesh and axis, under the placement it was taken on
    (`link_topology`), None where a step compiled ahead took none (`AheadOfTime.links`)."""
    return {link_topology(mesh, axis): figure for (mesh, axis), figure in bandwidths.items()}


def link_figure(mesh: Mesh, axis: str, resumed: Mapping[str, float | None]) -> float | None:
    """The bandwidth a step over `mesh` decides `axis`'s projections by: the one a resumed checkpoint
    traced with on this very placement (`resumed_link_figures`), None where it was unmeasured, else the
    one measured there (`link_bandwidth`)."""
    topology = link_topology(mesh, axis)
    return resumed[topology] if topology in resumed else link_bandwidth(mesh, axis)


def resumed_link_figures(rung: JSON) -> dict[str, float | None]:
    """`link_figures` as a checkpoint's rung recorded them; none where it recorded none."""
    links = record(record(rung, 'rung').get('links', {}), 'rung links')
    return {topology: None if figure is None else number(figure, f'link of {topology}')
            for topology, figure in links.items()}


def _link_record(topology: str) -> Path | None:
    """Where `link_bandwidth` keeps the figure of `topology` (`link_topology`): beside the persistent
    compilation cache it is configured with (`kept_beside`), or nowhere where the process keeps none or
    keeps it in a bucket."""
    directory = kept_beside("dew-links", configured=True)
    return None if directory is None else directory / f"{hashlib.sha256(topology.encode()).hexdigest()}.json"


def batch_divisor(mesh: Mesh | AbstractMesh, microbatches: int) -> int:
    """Return the row count every global batch must be a multiple of.

    A batch's rows are sharded over the row axes (`batch_axes`) as whole
    rows, and a pipelined step cuts each device's rows again into
    `microbatches`: microbatch m takes rows m, m + M, ..., which is a share
    of every device's rows only where M divides them. A batch that divides
    by neither is refused where it is placed or traced.

    `Trainer.fit` checks a batch against this before it places anything,
    and a batch ramp's every stage, since a later stage would otherwise fail
    an hour in.
    """
    return math.prod(mesh.shape[axis] for axis in batch_axes(mesh)) * microbatches


def check_batch(batch: int, mesh: Mesh, microbatches: int) -> None:
    """Refuse, before anything is placed, a global batch `mesh` cannot split
    (`batch_divisor`): its rows shard over the row axes as whole rows, and a
    pipeline cuts each device's rows again into `microbatches`, where a
    device that holds none of a microbatch's rows computes another's again.
    The message names the row shards, and the batches and the microbatch
    counts that fit."""
    divisor = batch_divisor(mesh, microbatches)
    if batch % divisor == 0:
        return
    count, stages = microbatches, mesh.shape.get(STAGE_AXIS, 1)
    shards = divisor // count
    suggestions = [f"a batch that is a multiple of {divisor} rows, {-(-batch // divisor) * divisor} "
                   f"the nearest above {batch}"]
    rows = batch_axes(mesh)
    axes = " x ".join(f"{axis} {mesh.shape[axis]}" for axis in rows)
    if count == 1:
        raise LayoutRefused(
            f"a global batch of {batch} rows over the {shards} row shards of {axes} leaves some "
            f"device without whole rows; use {suggestions[0]}, or a mesh whose row axes "
            f"({' x '.join(rows)}) divide {batch}")
    if batch % shards == 0:
        fitting = [m for m in range(stages, batch // shards + 1, stages)
                   if (batch // shards) % m == 0]
        if fitting:
            suggestions.append(f"microbatches={fitting[-1]}, the most that divide the "
                               f"{batch // shards} rows a device holds")
    raise LayoutRefused(
        f"a global batch of {batch} rows over {shards} row shards and {count} microbatches "
        f"leaves some microbatch without rows on some device, which then computes another "
        f"microbatch's again; use {' or '.join(suggestions)}")


def check_stream(source, mesh: Mesh, microbatches: int, batch: int, *, rows: bool,
                 resumed: int | None) -> None:
    """Refuse a training stream a run cannot resume or cannot shard.

    `resumed` is the step a resume restored from a checkpoint without a data
    position, which no stream can continue: with no position to restore, one
    that keeps positions (`Checkpointable`) and one declared to replay alike
    would read its data again from the start, so past step 0 it is refused.
    A `batch` the mesh cannot divide fails where it is placed or
    traced (`check_batch`), unless the stream's rows are not the step's
    (`rows`; a rollout's are its own, checked where its step traces), and a
    ramp stage's or a later phase's (`PhasedStream.batches`, `StepPhases.batches`), an hour in. A ramp
    reads each stage's
    batch whole; an accumulation window pools its stages' batches as it pools
    any, but for a loss that replays its window's batches (`dew.training._candidates.prepared_for`).
    """
    if resumed:
        kept = isinstance(source, Checkpointable)
        why = ("it was saved without one (Checkpoints.save's `saved`)" if kept
               else f"{stream_identity(source)} keeps none")
        remedy = ("save the stream's position with the state, as Trainer.fit does" if kept else
                  "give the stream get_state and set_state, read it through dew.data, or declare that "
                  "it reads the same batches each time it opens (dew.data.dataset.replayed, "
                  "from_iter(replay=True))")
        raise ValueError(f"step {resumed}'s checkpoint holds no data position, as {why}, so resuming "
                         f"would read its data again from the start; {remedy}")
    if isinstance(source, PhasedStream | StepPhases):
        if rows:
            for read in sorted(set(source.batches)):
                check_batch(read, mesh, microbatches)
        return
    if not isinstance(source, RampedStream):
        if rows:
            check_batch(batch, mesh, microbatches)
        return
    divisor = batch_divisor(mesh, microbatches)
    refused = [stage.batch for stage in source.stages if stage.batch % divisor]
    if refused:
        raise ValueError(
            f"the batch ramp reads {refused} records a step at some of "
            f"its stages, and {dict(mesh.shape)} with "
            f"{microbatches} microbatch(es) "
            f"holds a batch that is a multiple of {divisor}")


def microbatch(batch: Batch, part: jax.typing.ArrayLike, split: int) -> Batch:
    """The `part`th of the `split` microbatches a step reads `batch` in
    (`Trainer.compile`): every `split`th row from row `part` (`microbatched`),
    a share of each device's rows where `split` divides them, so no row
    crosses devices. A field with no rows is the whole step's, and every
    microbatch reads it whole; one microbatch is the batch as it came,
    whatever its fields' rows (a rollout's groups). Each array the step reads of it is named as its
    microbatch's (`keeping.MICROBATCH_ROWS`), where a keep's pricing reads the rows' provenance from."""
    from dew.training.keeping import MICROBATCH_ROWS

    def part_of(leaf):
        if not np.ndim(leaf):
            return leaf
        sliced = leaf if split == 1 else jax.lax.dynamic_index_in_dim(
            microbatched(leaf, 0, split), part, 0, keepdims=False)
        return checkpoint_name(sliced, MICROBATCH_ROWS)

    return jax.tree.map(part_of, batch)


def microbatch_shapes(batch: Batch, split: int) -> Batch:
    """The fields of `microbatch`'s microbatches, as a trace reads them: the
    batch itself for one, whose placed fields' types carry their Explicit
    axes, else their shapes."""
    if split == 1:
        return batch
    part = jax.ShapeDtypeStruct((), np.dtype(np.int32))
    return jax.eval_shape(functools.partial(microbatch, split=split), batch, part)


STEP_BATCH = 2
"""Where a compiled train step takes its batch among its arguments: after the moving state and the
frozen tree (`dew.state.apart`, `dew.training._candidates.step_program`), before the part of the step
it runs."""


def step_reads(executable: jax.stages.Compiled, signature: Signature, *,
               prepare: jax.stages.Compiled | None = None) -> tuple[bool, ...]:
    """Which leaves of its batch (`STEP_BATCH`) a compiled step (and optional split `prepare` companion;
    row 18946) reads, in the leaf order of the batch's own `signature` (`batch_signature`): those any
    consuming executable kept, where JAX pruned the rest (`jax.stages.Compiled.input_shardings` names no
    sharding for those). A field the batch holds as None, as an optional part of `Coordinates`, is None in
    the shardings too and no leaf of the batch, so the batch's tree, not the shardings', says where its
    leaves are."""
    tree, _ = signature
    fetched = tree.unflatten(range(tree.num_leaves))

    def _mask(compiled: jax.stages.Compiled, arg_index: int) -> tuple[bool, ...]:
        arguments, _ = compiled.input_shardings
        placed = arguments[arg_index]
        # A field the step adds to the batch it fetched (`LOOP_PASSES`) is none of its leaves.
        if isinstance(placed, dict) and isinstance(fetched, dict):
            placed = {name: placed[name] for name in fetched}
        return tuple(sharding is not None for sharding in tree.flatten_up_to(placed))

    step_mask = _mask(executable, STEP_BATCH)
    if prepare is None:
        return step_mask
    return tuple(a or b for a, b in zip(step_mask, _mask(prepare, 0), strict=True))


@dataclasses.dataclass
class Produced:
    """What a training stream declares it hands each step, checked on each batch before its transfer
    (docs/design/training.md, the producer's contract; row 5724): its share's rows of a step, one of the
    global batches its loader states (`Loader.batch`, a schedule's phases' `Loader.batches`, a ramp's
    stages'), and each field its chain fixes at its per-row shape (`Loader.fields`; row 9017), the chain of
    the phase it was read in where the run reads phases (`Loader.each_fields`, its host `PHASE`), whose
    chains may fix other fields. A batch of other rows is refused naming both, where it would compile as
    another step, as is one missing a fixed field or holding it at another shape, naming the field; its
    fields' dtypes may change, each its own step's (a mixed-precision stream's). A batch measured in tokens
    (`Loader.batch_tokens`) holds rows as its tokens fit, and states none."""

    rows: frozenset[int] | None
    fields: tuple[Mapping[str, tuple[int | None, ...]], ...] = ({},)

    @classmethod
    def of(cls, loader: Loader, partition: DataPartition) -> Produced:
        if loader.batch_tokens is not None or any(tokens is not None for tokens in loader.token_batches):
            return cls(None, loader.each_fields)
        ramp = loader.ramp
        ramped = () if ramp is None else tuple(
            stage.batch for stage in ramp.stages(loader.batch, partition.window))
        batches = {loader.batch, *loader.batches, *ramped}
        return cls(frozenset(partition.rows(batch) for batch in batches), loader.each_fields)

    def checked(self, batch: Batch) -> Batch:
        rows = rows_of(batch)
        if self.rows is not None and rows not in self.rows:
            raise ValueError(f"the training stream handed a step {rows} rows on this share, where its loader "
                             f"states {sorted(self.rows)}: a step after the batch changed its rows, which "
                             "would compile another step; batch where the rows are made")
        fixed = self.fields[batch[PHASE].index if len(self.fields) > 1 else 0]
        for name, shape in fixed.items():
            held = batch.get(name)
            if held is None:
                raise ValueError(f"the training stream handed a step no field {name!r}, which its chain "
                                 "states each row holds: a step after it dropped the field")
            if isinstance(held, np.ndarray) and not _fits(held.shape[1:], shape):
                raise ValueError(f"the training stream handed a step field {name!r} at {held.shape[1:]} a "
                                 f"row, where its chain states {shape}: a step after it changed the shape, "
                                 "which would compile another step")
        return batch


def _fits(held: tuple[int, ...], shape: tuple[int | None, ...]) -> bool:
    """Whether a row's shape `held` is `shape`, each axis it leaves free (None) any length."""
    return len(held) == len(shape) and all(axis is None or axis == size for size, axis in zip(held, shape,
                                                                                               strict=True))


def marked(partition: DataPartition, prepare: Callable[[Batch], Batch] | None = None
           ) -> Callable[[Batch], Batch]:
    """A training batch's host preparation: `prepare`'s, then each row's place among its step's
    records (`EXAMPLE_ROWS`). A share (`DataPartition.of`) reads the records `index :: count`, so its
    `j`th row is the step's record `j * count + index` at every count: a record draws what it draws
    however many processes read it (`Step.sample`)."""
    def prepared(batch: Batch) -> Batch:
        batch = batch if prepare is None else prepare(batch)
        rows = np.arange(rows_of(batch), dtype=np.int32)
        return {**batch, EXAMPLE_ROWS: rows * partition.count + partition.index}

    return prepared


def placed_held[Held](held: Held, variables: Variables, shardings: Placement[Variables],
                      mesh: Mesh, shared: Mapping[int, NamedSharding] | None = None,
                      owned: frozenset[int] = frozenset()) -> tuple[Held, Held]:
    """A copy of `held` on `mesh` as two trees, each None where the other holds
    an array: the arrays a state of `variables` placed by `shardings` takes
    over, each where the state keeps the variable of its path and shape
    (`Objective.held_variables`), and the rest, replicated, which no output of
    the state takes.

    Handed to the state's JIT as they are, the arrays land below the state it
    builds and leave a hole the checkpoint's size once freed, which splits
    the free memory a step's temporaries need in one block
    (`memory.step_admitted`). Placed where the state keeps them and donated
    (`placed_start`), they become the state's buffers. The copy leaves the
    objective's own arrays alone. The held leaves whose positions among its
    leaves `shared` maps to where the state keeps them, which it keeps as they
    are and no step donates (its frozen tree, `apart`, wherever its init moves
    them), are placed there as they are, the same arrays where they are placed
    already, and kept: no copy of them is made. The leaves at the positions
    `owned` names, the caller's own arrays no one else holds (a frozen model's
    banks the start made, `dew.training.execution.held_initializer`), are
    taken over as they are, where they lie already."""
    where, takes = _placements(held, variables, shardings, mesh, shared)
    shared = shared or {}
    copies: dict[tuple[int, Sharding], jax.Array] = {}

    def placed(position: int, leaf, target, take: bool):
        if position in shared or not isinstance(leaf, jax.Array):
            return transfer(leaf, target)
        if take:
            # Donated to the state (`placed_start`): each its own buffers, as no buffer is donated twice.
            return leaf if position in owned else transferred_copy(leaf, target)
        if leaf.sharding == target:
            return leaf  # Read where it lies, by a program that takes nothing of it over.
        # An array the tree keeps at several places copied once: a bank whose rows a placed run left its
        # objective (`dew.objectives.drawn.held_traced`), each row the bank whole beside its index.
        copied = copies.get((id(leaf), target))
        if copied is None:
            copied = copies[id(leaf), target] = transferred_copy(leaf, target)
        return copied

    leaves, structure = jax.tree.flatten(held)
    return _split(takes, structure.unflatten([
        placed(position, *each) for position, each in enumerate(zip(
            leaves, jax.tree.leaves(where), jax.tree.leaves(takes), strict=True))]))


_put_apart = functools.partial(jax.device_put, may_alias=False)
"""A leaf put where it is in buffers of its own: one function, as `over_rows` tells copies by."""


def transferred_copy(leaf: jax.Array, target: NamedSharding | None = None) -> jax.Array:
    """A copy of `leaf` in buffers of its own, made by a transfer (`may_alias=False`), placed by `target`, or
    where `leaf` is as it is, committed to its devices or not, where None: `jax.device_put` otherwise reuses
    a buffer the target shares with the source, which a step's donation would free, and `jax.Array.copy`
    compiles a program for each shape and placement, so a run handed its programs compiled ahead would
    compile at its start (row 4779). Dew's JAX build copies a resharded source too (from post77; JAX's own
    reshard path dropped the forced copy). The one copy a state takes of an array it does not own: a held
    array (`placed_held`; `Trainer.initial_state`, whose arrays a step then places as it places any
    uncommitted one), and the parameters its average starts from and the loss scale it is given."""
    if target is None:
        return over_rows(_put_apart, leaf)
    return transferred(leaf, target, borrow=False, phase="placing a held input")


def held_shapes[Held](held: Held, variables: Variables, shardings: Placement[Variables], mesh: Mesh,
                      shared: Mapping[int, NamedSharding] | None = None) -> tuple[Held, Held]:
    """`placed_held`'s two trees as the shapes, dtypes and placements of their arrays, none placed: what a
    start compiled ahead compiles over (`start_compiled`)."""
    where, takes = _placements(held, variables, shardings, mesh, shared)
    return _split(takes, placed_shapes(held, where))


def _placements[Held](held: Held, variables: Variables, shardings: Placement[Variables], mesh: Mesh,
                      shared: Mapping[int, NamedSharding] | None) -> tuple[Held, Held]:
    """Where each leaf of `held` goes (`placed_held`), and whether the state takes it over: a leaf of a
    variable's path and shape, placed where the state keeps it, that `shared` does not keep as it is, by its
    position among `held`'s leaves. A bank the tree holds rows of (`BankRow`) is no variable's: it stays as it
    lies (`_bank_lies`), and the start reads the rows it keeps."""
    shared = shared or {}
    kept = {path: (sharding, leaf.shape) for (path, leaf), sharding in zip(
        jax.tree_util.tree_leaves_with_path(variables), jax.tree.leaves(shardings), strict=True)}
    replicated = NamedSharding(mesh, P())

    def variable(path, leaf) -> NamedSharding | None:
        # An initializer binds the checkpoint as `variables`
        # (`Objective.initializer`), so a leaf's path below that keyword
        # is its variable's.
        keys = [key.key if isinstance(key, jax.tree_util.DictKey) else None for key in path]
        sharding, shape = kept.get(path[keys.index('variables') + 1:] if 'variables' in keys else (),
                                   (None, None))
        return sharding if shape == np.shape(leaf) else None

    leaves, structure = jax.tree_util.tree_flatten_with_path(held)
    targets = [variable(path, leaf) for path, leaf in leaves]
    # A row's one leaf is its bank, so the tree's leaves and its rows go in one order.
    banks = [bank_row(node) for node in jax.tree.leaves(held, is_leaf=bank_row)]
    where = [shared.get(i) or target or (_bank_lies(leaves[i][1], mesh) if banks[i] else replicated)
             for i, target in enumerate(targets)]
    takes = [target is not None and i not in shared for i, target in enumerate(targets)]
    return structure.unflatten(where), structure.unflatten(takes)


def _bank_lies(bank, mesh: Mesh) -> NamedSharding:
    """Where a start over `mesh` reads a held bank's rows from: the bank as it lies, split as it is and in its
    own memory, where it lies on `mesh`; else laid over that in that memory, each dimension split over those
    of the axes that split it which `mesh` has and which split it evenly there, each beside those before it
    (row 21009: a bank in host memory split over a pipeline's stages was copied whole into every device's
    memory, for the rows of it one of them holds). Another mesh over the same devices is another (row
    21055)."""
    source = getattr(bank, "sharding", None)
    if not isinstance(source, NamedSharding):
        return NamedSharding(mesh, P())
    if source.mesh == mesh:
        return source

    def split(part, extent: int) -> tuple[str, ...] | None:
        kept: tuple[str, ...] = ()
        for axis in mesh_axes(part):
            if axis in mesh.shape and extent % math.prod(mesh.shape[each] for each in (*kept, axis)) == 0:
                kept = (*kept, axis)
        return kept or None

    shape = np.shape(bank)
    return NamedSharding(mesh, P(*map(split, spec_partitions(source.spec, len(shape)), shape)),
                         memory_kind=source.memory_kind)


def banks_traced[Held](held: Held, mesh: Mesh) -> Held:
    """`held` as the trace of a start over `mesh` takes it: each bank it holds rows of (`BankRow`) that lies
    on another mesh by its shape alone, where the start reads it from (`_bank_lies`). A trace maps a bank's
    stages by its type, so one over the bank as another run left it read it by that run's axes (row 21055)."""
    def lying(leaf):
        source = getattr(leaf.bank, "sharding", None) if bank_row(leaf) else None
        if not isinstance(source, NamedSharding) or source.mesh == mesh:
            return leaf
        return dataclasses.replace(leaf, bank=jax.ShapeDtypeStruct(
            leaf.bank.shape, leaf.bank.dtype, sharding=_bank_lies(leaf.bank, mesh)))

    return jax.tree.map(lying, held, is_leaf=bank_row)


def _split[Held](takes: Held, placed: Held) -> tuple[Held, Held]:
    """`placed` as the leaves the state takes over (`takes`) and the rest, each tree None where the other
    holds a leaf."""
    taken = jax.tree.map(lambda take, leaf: leaf if take else None, takes, placed)
    return taken, jax.tree.map(lambda one, leaf: leaf if one is None else None, taken, placed,
                               is_leaf=lambda leaf: leaf is None)


def _held_leaves(tree) -> list:
    """One of the held tree's two trees as its places' leaves, None where the other holds the leaf."""
    return jax.tree.leaves(tree, is_leaf=lambda leaf: leaf is None)


START_PROGRAM = "joined"
"""The name a fresh state's start program traces and compiles under (`start_program`), by which a plan's
seconds tell its work from the step's (`dew.training.ahead.AheadOfTime.planned_parts`' `start`)."""


def start_program[Held, Result](function: Callable[[Held, jax.Array], Result], shardings: Placements,
                                like: Held) -> OuterProgram:
    """The program `placed_start` runs, over the held tree's two trees as their leaves (`_held_leaves`) and
    the key, the tree rebuilt within it in the structure of `like`, either of the two: one program
    whichever arrays or shapes it is called or compiled over (`start_compiled`), whose arguments' structure
    holds none of the held tree's own, which an initializer's functions may be part of, so a start compiled
    ahead saves whole (`AheadOfTime.starts`)."""
    structure = jax.tree.structure(like, is_leaf=lambda leaf: leaf is None)

    def joined(taken: list, kept: list, key: jax.Array) -> Result:
        return function(jax.tree.unflatten(structure, [other if one is None else one
                                                       for one, other in zip(taken, kept, strict=True)]), key)

    assert joined.__name__ == START_PROGRAM

    return owned_program(joined, out_shardings=shardings, donate_argnums=0)


@dataclasses.dataclass(frozen=True)
class StartBuild:
    """How a fresh state is built and placed (`start_build`), whether its arrays or their shapes are placed:
    the function its program runs over the held tree and the key, where that program puts its results, the
    held leaves the state keeps as they are (`shared`, by their positions among its leaves, where it keeps
    them: any held tree of its shapes, a start's drawn over a frozen model's banks' shapes and placed over the
    banks, `dew.training.execution.held_banks`), and where the init
    passes some frozen leaves through (`through`), the frozen tree's placements and structure and the
    leaves the program builds (`built`, by index among the frozen tree's leaves). Its program is built once
    (`program`), so the start a run compiles beside its step (`start_compiling`) and the one it places
    (`placed_start`) are one program, whose lowering the compile point keeps."""

    function: Callable[[Initializer, jax.Array], Any]
    out_shardings: Any
    shared: Mapping[int, NamedSharding]
    through: Mapping[int, int]
    frozen: tuple[list[NamedSharding], Any] | None = None
    built: tuple[int, ...] = ()
    programs: dict = dataclasses.field(default_factory=dict, compare=False, repr=False)

    def program(self, like) -> OuterProgram:
        """The start's program (`start_program`) over a held tree split as `like` is (its arrays or their
        shapes), built the first time it is asked for."""
        structure = jax.tree.structure(like, is_leaf=lambda leaf: leaf is None)
        if structure not in self.programs:
            self.programs[structure] = start_program(self.function, self.out_shardings, like)
        return self.programs[structure]


def start_build(initial_state: Callable[[Initializer, jax.Array], TrainState],
                shardings: Placement[TrainState], through: Mapping[int, int], built: tuple[int, ...], *,
                kept: bool) -> StartBuild:
    """The one way a fresh state is built and placed, which a run's start runs (`placed_start`) and a run
    compiled ahead compiles (`start_compiled`): where its init passes no frozen leaf through, one program
    builds the state; where it does, the passed leaves are the held arrays placed where the state keeps them,
    and the program builds the rest (`drawn_rest`), the frozen leaves at `built` among it (`traced_draw`'s
    `TracedDraw.built`). One build a process keeps for each init it `kept` (a refit's start traced once,
    `traced_draw`; by the object itself, held weakly, `Held`, `_cache.holding`), placement and held leaves'
    positions it passes through, so a trainer's refits compile and lower its program once (PF03): their
    start's program keeps the executable their call runs (`start_compiling`). An init no process keeps is
    traced afresh each fit, so its build is read once and kept by none, where it took a kept one's place among
    the `KEPT_STARTS`."""
    if not kept:
        return _built(initial_state, shardings, through, built)
    where = jax.tree.flatten(shardings)
    return holding(_BUILDS, (Held(initial_state), where[1], tuple(where[0]), tuple(sorted(through.items()))),
                   lambda: _built(initial_state, shardings, through, built), KEPT_STARTS)


def _built(initial_state: Callable[[Initializer, jax.Array], TrainState],
           shardings: Placement[TrainState], through: Mapping[int, int], built: tuple[int, ...]
           ) -> StartBuild:
    """`start_build`'s build, made."""
    moving, frozen = apart(shardings)
    if not frozen or not through:
        return StartBuild(initial_state, shardings, {}, through)
    where, structure = jax.tree.flatten(frozen)
    # Each passed leaf is placed once, where the state keeps it, whatever path the init moves it to.
    return StartBuild(drawn_rest(initial_state, HELD_APART, built),
                      (moving, tuple(where[index] for index in built)),
                      {given: where[index] for index, given in through.items()}, through,
                      (where, structure), built)


def start_compiled(start: StartBuild, initializer: Initializer, key: jax.ShapeDtypeStruct,
                   abstract: TrainState, shardings: Placement[TrainState], mesh: Mesh) -> jax.stages.Compiled:
    """The program `placed_start` runs to build a fresh state on `mesh` (`start_build`), compiled through
    Dew's compile point over the shapes of its arguments (`held_shapes`, `key`'s): what a run compiled ahead
    compiles of its start, whose devices compile none of it (`dew.training.ahead.AheadOfTime.starts`)."""
    program, arguments = _start_shapes(start, initializer, abstract, shardings, mesh)
    with drawing():
        return program.compiled(*arguments, key)


def start_compiling(start: StartBuild, initializer: Initializer, key: jax.ShapeDtypeStruct,
                    abstract: TrainState, shardings: Placement[TrainState], mesh: Mesh) -> Compiling | None:
    """`start_compiled`'s program lowered and its compile begun in a thread of its own (`compiling`): a run
    compiled ahead compiles its start beside its step's planning, which reads none of it, and takes it
    where `start_compiled` lowers it (`attempting`). A Qwen3.5-4B's start took 97 s to compile for an
    H100 after its step's 110 s. None where the program keeps an executable already (`OuterProgram.keeps`):
    a refit's, whose build its process kept (`start_build`). A build's program is called over one shape
    alone, its build's arguments' (the held tree its key states, placed as its placement states, and the
    key), so the executable it keeps is the one its call runs, nothing lowered or compiled (PF03; a program
    released keeps none, `options.release`)."""
    program, arguments = _start_shapes(start, initializer, abstract, shardings, mesh)
    if program.keeps():
        return None
    with drawing():
        return compiling(program, *arguments, key)


def _start_shapes(start: StartBuild, initializer: Initializer, abstract: TrainState,
                  shardings: Placement[TrainState], mesh: Mesh) -> tuple[OuterProgram, tuple[list, list]]:
    """The start's program (`StartBuild.program`) and its held tree's two trees' shapes (`held_shapes`):
    what `start_compiled` compiles over them and the key."""
    taken, kept = held_shapes(initializer, abstract.variables, shardings.variables, mesh, start.shared)
    return start.program(taken), (_held_leaves(taken), _held_leaves(kept))


KEPT_STARTS = 4
"""The start builds a process keeps for a refit to read (`start_build`), the latest of them."""

HELD_APART: Parts[TrainState, TrainState, dict[str, Variables]] = Parts(apart, together)
"""A fresh state's parts as a draw reads them (`dew.objectives.drawn.Parts`): its moving trees and its frozen
tree, whose leaves may be held arrays its init passes through."""

_BUILDS: collections.OrderedDict[Hashable, _facts.Held[StartBuild]] = collections.OrderedDict()


def placed_start(start: StartBuild, initializer: Initializer, key: jax.Array, abstract: TrainState,
                 shardings: Placement[TrainState], mesh: Mesh, owned: frozenset[int] = frozenset()
                 ) -> TrainState:
    """A fresh state on `mesh`, built by `initial_state` from the objective's held tree (`placed_held`).
    The frozen leaves the objective's init passes through as they are (`through`, `traced_draw`),
    which no step donates (`apart`), are the held arrays themselves, placed where the state keeps
    them, the same arrays where they are placed already: the run and the objective then hold one
    frozen tree between them. One program builds the rest, a frozen leaf the init builds among it,
    taking the other held arrays over (`start_build`), the program the start compiled beside the step
    where it did (`StartBuild.program`); the held leaves at the positions `owned` names, the caller's own
    (`placed_held`), taken over as they are."""
    taken, kept = placed_held(initializer, abstract.variables, shardings.variables, mesh, start.shared, owned)
    program = start.program(taken)
    with drawing():
        built = program(_held_leaves(taken), _held_leaves(kept), key)
    if start.frozen is None:
        return built
    state, made = built
    where, structure = start.frozen
    placed = jax.tree.leaves(jax.tree.map(lambda one, other: other if one is None else one, taken, kept,
                                          is_leaf=lambda leaf: leaf is None))

    def held_at(index: int) -> jax.Array:
        # A held leaf an init passes through at two places of other shardings is placed at the second too.
        held = placed[start.through[index]]
        return held if held.sharding == where[index] else jax.device_put(held, where[index])

    return reassembled(HELD_APART, state, made, start.built, structure.unflatten, len(where), held_at)
