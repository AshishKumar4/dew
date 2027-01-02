"""The mean of runs' weights: a model soup of runs trained apart from one start, any objective's,
read as their loaders read them (`averaged`, `averaged_pinned`)."""

from __future__ import annotations

import dataclasses
import functools
import math
import os
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from etils import epath

from dew.batch import Path, Variables

if TYPE_CHECKING:
    from dew.distributed.host import Held
    from dew.inference.tasks import SavedRun
    from dew.lora import AdapterRecord
    from dew.registry import ModelConfig

type _Factors = tuple[jax.Array, jax.Array, float]


@dataclasses.dataclass(frozen=True)
class Averaged:
    """The fp32 mean of runs' weights (`averaged`).

    `variables` is the tree their model applies with, its frozen leaves back in `params`; `model` the
    first run's model record with linear LoRA updates merged, which builds the model the mean applies
    to: the runs' fields that say what it computes are one (`_computing.computing_differences`), and the
    ones that say how it runs or trains (`dew._records.RUNS`: remat, dropout, dtype, kernels), in which
    runs on other devices differ, are the first run's; and `runs` each run's directory, step and whether
    its average (EMA) was read."""

    variables: Variables
    model: ModelConfig
    runs: tuple[tuple[str, int, bool], ...]


class NotOneModel(ValueError):
    """Runs whose weights are not one model's to average, a model soup's refusal (`averaged_pinned`,
    `dew.decision.Decide.averaged`): another model, other variables, an integer or boolean variable that
    differs, or a task's other settings, the run and how it differs named. A caller dropping a candidate
    from a soup catches it alone, no other error taken for it (row 15394)."""


def averaged(runs: Sequence[str | os.PathLike[str]], *, step: int | str | None = None,
             ema: bool | None = None, mesh=None, layout=None, trust: Sequence[str] = ()) -> Averaged:
    """The fp32 mean of `runs`' effective weights, each run's at `step`, its latest where None
    (`SavedRun.at`, with `trust`), and `ema` as its loaders read them (`averaged_pinned`)."""
    from dew.inference.tasks import SavedRun

    return averaged_pinned([SavedRun.at(str(epath.Path(run)), step, trust) for run in runs], ema=ema,
                           mesh=mesh, layout=layout)


def averaged_pinned(runs: Sequence[SavedRun], *, ema: bool | None = None, mesh=None, layout=None) -> Averaged:
    """The fp32 mean of the pinned `runs`' effective weights (`SavedRun.pinned`), each read with `ema`
    as its loaders read it (its average where None and it keeps one): a model soup of runs trained
    apart from one start, any objective's.

    A run's weights are its model's tree (`SavedRun.variables`, read onto `mesh` as `layout`
    places it, as a run's loaders take them) in fp32 with its frozen leaves back in `params`, a LoRA
    run's factors merged into their kernels first (`Adapter.merge`), as the mean of two runs' factors
    is not the mean of the weights they make: a LoRA run, a partly frozen one and a whole fine-tune of
    one base average. The runs are of one model: their model classes and wrappers, adapters aside, the
    same, their fields that say what it computes the same (`_computing.computing_differences`), whatever
    remat, dropout or numerics each trained under, and their trees of the same leaves and shapes; any
    other run is refused (`NotOneModel`), naming it and the fields it differs in. Where
    each run started is the caller's to know: runs drawn from other initial weights average to no
    model of either. The mean is elementwise, so each process takes it over the shards it holds, on
    the host in fp32 (`_taken`), one run's shards beside it at a time, a subnormal kept as float64's
    mean rounds it where a device may flush it, and assembles its leaves as the first run's are
    placed: a pool averages runs no one process holds whole. An integer or boolean leaf must agree
    across the runs, including the codes of a ternary projection. Its scales average in place, keeping
    the per-token int8 input quantization. Its LoRA updates remain linear in the original input, so
    their mean is a single adapter beside the projection (`_Branches`)."""
    if len(runs) < 2:
        raise ValueError(f"an average is of two or more runs, got {len(runs)}")
    from dew._coordination import together

    return together("averaging runs", lambda: _averaged(runs, ema, mesh, layout))


def _averaged(runs: Sequence[SavedRun], ema: bool | None, mesh, layout) -> Averaged:
    """`averaged_pinned`'s mean, a round a run (`dew._coordination.together`)."""
    from dew._coordination import agreed, from_every_process
    from dew.distributed.host import place_leaf
    from dew.inference.tasks import saved_model

    means: list = []
    configs = [saved_model(run.record, None) for run in runs]
    branches = _Branches(configs)
    structure, firsts, model, read = None, [], None, []
    for count, (run, config) in enumerate(zip(runs, configs, strict=True), start=1):
        tree, base, entry = _effective_weights(run, config, ema, mesh, layout, branches)
        if model is None:
            model = base
        else:
            _refuse_another(model, base, entry[0], read[0][0])
        leaves, shape = jax.tree.flatten(tree, is_leaf=_encoded)
        del tree
        if structure is None:
            structure = shape
            for index, leaf in enumerate(leaves):
                value = _value(leaf)
                firsts.append(getattr(value, "sharding", None))
                means.append(_held(value, firsts[-1]))
                leaves[index] = None
                del value, leaf
            del leaves
            read.append(entry)
            continue
        if shape != structure or any(np.shape(leaf) != tuple(held.shape) for held, leaf in zip(
                means, leaves, strict=True)):
            raise NotOneModel(f"the run in {entry[0]} holds other variables than {read[0][0]}")

        # Every process places the run's leaves as the first run's before any compares them: a placement
        # is a collective, which no process may be left in because a peer refused. Then a process whose
        # shards refuse the run reports it where every process agrees on the run, so none of them reads
        # the next one alone.
        for index, placement in enumerate(firsts):
            leaf = _value(leaves[index])
            if placement is not None and not (isinstance(leaf, jax.Array) and leaf.sharding == placement):
                leaf = jax.device_put(leaf, placement)
            leaves[index] = _held(leaf, placement)
            del leaf
        refused = agreed(f"averaging {entry[0]}", functools.partial(_taken_in, means, leaves, count,
                                                                    entry[0], read[0][0]))
        # A refusal one process's shards found, every process's: each raises it alike (`NotOneModel`), as a
        # refusal read off the records is raised, where `agreed` would give its peers another error.
        found = next((said for said in from_every_process(refused) if said is not None), None)
        if found is not None:
            raise NotOneModel(found)
        del leaves
        read.append(entry)
    assert structure is not None and model is not None
    placed = [held if sharding is None else place_leaf(held, sharding)
              for held, sharding in zip(means, firsts, strict=True)]
    variables, model = branches.finish(jax.tree.unflatten(structure, placed), model)
    return Averaged(variables, model, tuple(read))


class _Branches:
    """Keep the final host shards of each packed projection's concatenated ranks.
    Every contribution uses its own scale and the count of all runs, including
    those with no adapter at this site. No donor device buffers survive its read."""

    def __init__(self, configs: Sequence[ModelConfig]):
        from dew.lora import recorded_adapter

        self.count = len(configs)
        self.ranks: Counter[str] = Counter()
        for config in configs:
            if (adapter := recorded_adapter(config.wrappers)) is not None:
                self.ranks.update({site: target.rank for site, target in adapter.targets.items()})
        self.offsets: Counter[str] = Counter()
        self.fields: dict[Path, tuple[Held, jax.sharding.Sharding]] = {}
        self.layouts = {}
        self.owner: tuple[int, str | None] | None = None

    def take(self, index: int, scope: str | None, adapter: AdapterRecord,
             packed: dict[Path, _Factors]) -> None:
        from dew.lora import FACTORS

        if self.owner is not None and self.owner != (index, scope):
            raise NotOneModel("the runs apply their packed adapters to different model layers")
        self.owner = (index, scope)
        for path, (a, b, scale) in packed.items():
            site = "/".join(path)
            if site in adapter.layouts:
                self.layouts.setdefault(site, adapter.layouts[site])
            prefix = path if scope is None else (path[0], scope, *path[1:])
            start, rank = self.offsets[site], self.ranks[site]
            self._write((*prefix, FACTORS[0]), a, a.ndim - 1, start, rank, 1.0)
            self._write((*prefix, FACTORS[1]), b, 0, start, rank, scale / self.count)
            self.offsets[site] += adapter.targets[site].rank

    def _write(self, path: Path, value: jax.Array, axis: int, start: int, rank: int, scale: float) -> None:
        from dew.distributed.host import Held
        from dew.distributed.regions import bounds, deposit, local_parts, local_source
        from dew.mesh import mesh_axes, spec_partitions, with_partitions

        shape = (*value.shape[:axis], rank, *value.shape[axis + 1:])
        if path not in self.fields:
            target = value.sharding
            if isinstance(target, jax.sharding.NamedSharding):
                parts = list(spec_partitions(target.spec, value.ndim))
                if rank % math.prod(target.mesh.shape[name] for name in mesh_axes(parts[axis])):
                    parts[axis] = None
                    spec = with_partitions(target.spec, tuple(parts))
                    target = jax.sharding.NamedSharding(target.mesh, spec, memory_kind=target.memory_kind)
            indices = set(target.addressable_devices_indices_map(shape).values())
            shard_shape = target.shard_shape(shape)
            shards = {key: np.empty(shard_shape, np.float32) for key in indices if key is not None}
            self.fields[path] = Held(shape, shards, np.dtype(np.float32)), target
        held, placement = self.fields[path]
        if shape != held.shape:
            raise NotOneModel(f"the runs have different adapter shapes for {'/'.join(path)}")
        origin = tuple(start if i == axis else 0 for i in range(value.ndim))
        parts_here = local_parts(value, placement, shape, local=local_source(value, present=False),
                                 phase="averaging a packed adapter", origin=origin)
        for key, shard in held.shards.items():
            deposit(shard, bounds(key, shape), parts_here, scale=scale)

    def finish(self, variables: Variables, model: ModelConfig) -> tuple[Variables, ModelConfig]:
        from flax.traverse_util import unflatten_dict

        from dew.batch import merge
        from dew.distributed.host import place_leaf
        from dew.lora import AdapterRecord, Target

        if self.owner is None:
            return variables, model
        if any(self.ranks[name] != rank for name, rank in self.offsets.items()):
            raise NotOneModel("the runs use different packed projections")
        targets = {name: Target(rank, float(rank)) for name, rank in self.offsets.items()}
        wrappers = list(model.wrappers)
        combined = AdapterRecord(targets, rslora=False, dropout=0.0, layouts=self.layouts)
        wrappers.insert(self.owner[0], combined)
        leaves = {path: place_leaf(*field) for path, field in self.fields.items()}
        return merge(variables, unflatten_dict(leaves)), dataclasses.replace(model, wrappers=tuple(wrappers))


def _refuse_another(model: ModelConfig, base: ModelConfig, directory: str, first: str) -> None:
    """Refuse the run in `directory`, whose model record is `base`, where it is another model than the
    first run's (`model`): another class or wrappers, or a field that says what it computes or what it
    trains toward (`_computing.computing_differences`, `TRAINS` kept) otherwise, each named."""
    from dew import _records
    from dew._computing import computing_differences

    if (base.name, base.wrappers) != (model.name, model.wrappers):
        differing = [f"its class {base.name}" if base.name != model.name else "its wrappers"]
    else:
        differing = [f"{name} {theirs!r} where it has {ours!r}" for name, (ours, theirs) in
                     computing_differences(model.member, model.arguments, base.arguments,
                                           kept=(_records.TRAINS,), saved=(True, True)).items()]
    if differing:
        raise NotOneModel(f"the run in {directory} trains another model than {first}'s, so their weights "
                          f"are not one model's to average: {'; '.join(differing)}")


def _taken_in(means: list, leaves: list, count: int, directory: str, first: str) -> str | None:
    """`means` with the `count`th run's `leaves` taken in (`_mean_of`), each let go in turn, so the run's
    tree leaves as the mean takes it; the refusal its shards found (`NotOneModel`'s words), else None."""
    for index, leaf in enumerate(leaves):
        try:
            means[index] = _mean_of(means[index], leaf, count, directory, first)
        except NotOneModel as refusal:
            return str(refusal)
        leaves[index] = None
    return None


def _encoded(leaf) -> bool:
    from dew.quantization import LINEAR_FORMATS

    return isinstance(leaf, LINEAR_FORMATS)


def _decode(matrix):
    from dew.nn.host_memory import fetched, on_host
    from dew.nn.kernels.formats import CodedRows, NvFp4
    from dew.quantization import packed_values

    if on_host(matrix):
        matrix = fetched(matrix)
    if isinstance(matrix, CodedRows):
        return matrix.decoded()
    if isinstance(matrix, NvFp4):
        return packed_values(matrix)
    return matrix.admitted().decoded(jnp.float32)


def _value(leaf):
    """Decode one global bank where its planes lie. Only this process's resulting
    shards go to the host. The next bank can reuse its device storage."""
    if not _encoded(leaf):
        return leaf
    from dew.mesh import mesh_axes, spec_partitions, with_partitions
    from dew.nn.kernels.formats import CodedRows
    from dew.nn.kernels.options import program

    # A lookup stores its own rows, a matrix its output columns first.
    # Only a padded bank's original depth can lose a physical partition.
    lookup = isinstance(leaf, CodedRows)
    main = leaf.codes if lookup else leaf.placement_leaf
    target = getattr(main, "sharding", None)
    if not lookup and isinstance(target, jax.sharding.NamedSharding):
        *leading, columns, depth = spec_partitions(target.spec, main.ndim)
        if leaf.shape[-2] % math.prod(target.mesh.shape[name] for name in mesh_axes(depth)):
            depth = None
        spec = with_partitions(target.spec, (*leading, depth, columns))
        target = jax.sharding.NamedSharding(target.mesh, spec, memory_kind=target.memory_kind)
    return program(_decode, out_shardings=target)(leaf)


def _held(leaf, sharding):
    """`leaf`, placed as the first run's (`averaged` places it), on the host as the shards this process
    holds of it (`dew.distributed.host.Held`, which holds a replicated block once), a floating one in fp32;
    a host leaf whole. It reads this process's shards alone, no collective."""
    from dew.distributed.host import Held

    if sharding is None:
        return _on_host(leaf)
    held = Held.of(leaf)
    shards = {index: _on_host(block) for index, block in held.shards.items()}
    return dataclasses.replace(held, shards=shards, stored=_mean_dtype(held.stored))


def _mean_of(mean, taken, count: int, directory: str, first: str):
    """The running mean `mean` with the `count`th run's `taken` (`_held`'s), block by block (`_taken`)."""
    if isinstance(mean, np.ndarray):
        return _taken(mean, taken, count, directory, first)
    shards = {index: _taken(block, taken.shards[index], count, directory, first)
              for index, block in mean.shards.items()}
    return dataclasses.replace(mean, shards=shards)


def _effective_weights(run: SavedRun, config: ModelConfig, ema: bool | None, mesh, layout, branches: _Branches
                       ) -> tuple[Variables, ModelConfig, tuple[str, int, bool]]:
    """The pinned run's model tree as `averaged_pinned` takes it, its model record with any adapter
    merged away, and its directory, step and average read: the adapter's factors merged where the
    recorded model's tree is (`Objective._recorded_part`), beside any part its record leaves out, and
    the frozen leaves back in `params` (`thaw`). What the merge holds goes as this returns."""
    from dew.batch import part, thaw
    from dew.lora import Adapter, AdapterRecord, recorded_adapter
    from dew.objectives.base import joined
    from dew.quantization import LINEAR_FORMATS, _decoded_matrices, decoded_frozen_fp8, decoded_stored

    directory, pinned, objective = run.directory, run.step, run.objective
    tree = run.variables(ema=ema, mesh=mesh, layout=layout, param_dtype=jnp.float32)
    adapter = recorded_adapter(config.wrappers)
    # Match runs by the effective parameter, not its physical representation.
    # Keep banks intact until the mean consumes each one. An adapter, however,
    # adds its delta to the decoded kernel before that kernel enters the mean.
    tree = _decoded_matrices(tree, LINEAR_FORMATS, lambda _, bank: bank)
    tree = decoded_stored(decoded_frozen_fp8(tree))
    if adapter is not None:
        name = objective._recorded_part
        own = tree if name is None else part(tree, name)
        own = jax.tree.map(_value, own, is_leaf=_encoded)
        merged, packed = Adapter.recorded(config.build(), own, adapter)._merged_weights(own)
        if packed:
            branches.take(config.wrappers.index(adapter), name, adapter, packed)
        if name is None:
            tree = merged
        else:
            others = {key for collection in tree.values() for key in collection} - {name}
            tree = joined({name: merged, **{other: part(tree, other) for other in sorted(others)}})
    base = dataclasses.replace(config, wrappers=tuple(
        wrapper for wrapper in config.wrappers if not isinstance(wrapper, AdapterRecord)))
    return thaw(tree), base, (directory, pinned, run.averaged(ema))


def _mean_dtype(dtype: np.dtype) -> np.dtype:
    """Accumulate real and imaginary components in fp32 even on a rank with no shards."""
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return np.dtype(np.complex64)
    return np.dtype(np.float32) if jnp.issubdtype(dtype, jnp.inexact) else dtype


def _on_host(leaf) -> np.ndarray:
    value = np.asarray(leaf)
    return value.astype(_mean_dtype(value.dtype), copy=False)


def _taken(held: np.ndarray, leaf: np.ndarray, count: int, directory: str, first: str) -> np.ndarray:
    """`held`, the fp32 mean of a leaf over `count - 1` runs, with the `count`th run's `leaf` taken in,
    in NumPy's fp32, which keeps subnormals: for a second run `(held + leaf) / 2` below 2**126, a sum
    that cannot overflow (and is exact wherever its half could round), and `held / 2 + leaf / 2`
    above, exact halves, one rounding either way, so float64's mean rounded to fp32; for a later one
    `held + (leaf - held) / count` where both share a sign, whose difference cannot overflow, and
    `held * (1 - 1/count) + leaf / count` where they differ, whose terms cannot. A complex leaf's real
    and imaginary parts are each so averaged. An integer or boolean leaf must equal `held`."""
    if jnp.issubdtype(held.dtype, jnp.complexfloating):
        # Each component as a real leaf of the same shape, a scalar's included.
        real, imaginary = (_taken(np.array(part(held)), np.array(part(leaf)), count, directory, first)
                           for part in (np.real, np.imag))
        averaged = real.astype(np.complex64)
        averaged.imag = imaginary
        return averaged
    if not jnp.issubdtype(held.dtype, jnp.inexact):
        if not np.array_equal(held, leaf):
            raise NotOneModel(f"an integer or boolean variable of the run in {directory} differs from "
                              f"{first}'s, which no mean of their weights reconciles")
        return held
    two = np.float32(2)
    # Each branch is computed whole and the other's lanes discarded: an overflow there is never read.
    with np.errstate(over="ignore"):
        if count == 2:
            small = np.maximum(np.abs(held), np.abs(leaf)) < np.float32(2.0**126)
            midpoint = np.where(small, (held + leaf) / two, held / two + leaf / two)
            return midpoint.astype(np.float32, copy=False)
        same = np.sign(held) == np.sign(leaf)
        moved = held + (leaf - np.where(same, held, np.float32(0))) / np.float32(count)
        weighted = held * np.float32((count - 1) / count) + leaf / np.float32(count)
        return np.where(same, moved, weighted).astype(np.float32, copy=False)
