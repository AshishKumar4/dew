"""A saved Dew run as the source another run starts from.

A source names a saved run by its directory, and `pinned_run` resolves it, for every loader, to the
run's checkpoint at the step its selection pins. `dew export` writes that checkpoint as a release
(`export_run`, `run_plan`): a task that publishes its own released layout writes it (a decision run's,
`ReleasedTask`), any other run its model in the source layout its family reads
(`Pretrained.from_saved`), and a run whose model no layout states its native release. A language
model or decision run that starts from a saved run reads that release (`released_run`): every loader
takes a source by its directory, so the run's load options (its compute and storage dtypes, its mesh,
its source options, an adapter) apply to it as to any release, and its first weights are the export's.
Dew writes no release of a diffusion run (`samples_images`), and a diffusion run starts from the parts
and policy of the run's own sampling task instead (`pipeline_of_run`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

import jax
from etils import epath
from jax.sharding import Mesh

from dew._builds import dew_cache_dir
from dew._code import whole_digest
from dew._coordination import agreed_same, from_every_process, seen_by_every_process, together
from dew._files import is_uri, local_directory, staged, write_atomically
from dew._records import JSON, class_record, json_value, mapped_strings, strings_of
from dew.checkpoints import RUN_FILE
from dew.collective import agreed_reading, reading_home
from dew.registry import ModelConfig, from_record, to_record, trust_sources, trusts_source

if TYPE_CHECKING:
    from flax import linen as nn
    from jax.typing import DTypeLike

    from dew.batch import Variables
    from dew.data.text import HFTokenizer, Tokenizer
    from dew.diffusion.process import Process
    from dew.diffusion.schedules.source import SourceGrid
    from dew.distributed.placement import Layout, MeshSpec
    from dew.inference.tasks import SavedRun
    from dew.inputs import InputSpec
    from dew.interop.layouts import SourceLayout, Unwritable
    from dew.interop.pretrained import Pretrained, RecordedBundle
    from dew.interop.releases import ReleasePlan
    from dew.lora import LoRA
    from dew.nn.autoencoders import AutoEncoder
    from dew.sampling.guidance import Guidance
    from dew.sampling.solvers.common import Solver


def refused_stores(destination: str | Path) -> None:
    """Refuse an export to a store's location (`dew._files.local_directory`, row 14124) by every process of a
    pool alike, each naming its own destination, before any other round of its export, any release its run
    names fetched or a write: what `export_run` and `dew export` ask once, first."""
    for named_by in from_every_process(str(destination)):
        local_directory(named_by, "release")


def export_run(run: SavedRun, destination: str | Path, *, ema: bool | None = None,
               mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
               publishes: bool | None = None, staging: bool = False, built: RunModel | None = None) -> None:
    """`export_admitted` of `run` where `destination` is no store's location, refused by a pool alike first
    (`refused_stores`): the one entry of a saved run's export. `dew export` refuses the destination before
    it pins the run and writes through `export_admitted`."""
    refused_stores(destination)
    export_admitted(run, destination, ema=ema, mesh=mesh, layout=layout, publishes=publishes,
                    staging=staging, built=built)


def export_admitted(run: SavedRun, destination: str | Path, *, ema: bool | None = None,
                    mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None,
                    publishes: bool | None = None, staging: bool = False,
                    built: RunModel | None = None) -> None:
    """Write `run`'s pinned checkpoint (`SavedRun.pinned`) to `destination` as its release (`run_plan`),
    its EMA weights where `ema`, `destination` one `refused_stores` admitted, from one process or every
    process of a pool. Its weights restore where `mesh` and `layout` place them, so no device holds more of
    them than a load does, and the writer reads them home a tensor at a time as it writes them, one shard of
    the release at a time (`save_sharded`). On a pool every process runs this same writer, reading each
    tensor that spans the pool's processes home together (`reading_home`), so each host holds a shard of
    the release, not the model (ledger 2874). The process that `publishes` writes the release; another
    reads every tensor as it does and writes only the release's small files, to a destination of its own
    (`releases.pooled_destination`). Where `publishes` is None, a pool that shares the destination, every
    process naming the one and seeing one directory, publishes it from its first process, the others'
    small files written to a directory discarded, and elsewhere each process publishes its own. A
    `staging` export publishes through `staged`, which keeps a release written already, and states the
    saved run it holds (`HELD_FILE`); another replaces the release in one call (`ReleasePlan.write`).
    Every process returns once the release is published, the pool agreeing its commit (ledgers 2874,
    2992), and an interrupt one takes ends the export on every one of them or on none (`together`)."""
    from dew.interop.releases import pooled_destination

    def exported() -> None:
        named, shared, publishing = Path(destination), False, publishes
        if publishing is None:
            shared = (jax.process_count() > 1 and len(set(from_every_process(named.name))) == 1
                      and all(seen_by_every_process(str(named.parent))))
            publishing = not shared or jax.process_index() == 0
        # Restored before the writer reads its tensors home, each as the writer reaches it.
        plan = run_plan(run, ema=ema, mesh=mesh, layout=layout, built=built)

        def written(target: str | Path) -> None:
            # A staging's one publication is `staged`'s: the export writes it in place.
            plan.write(target, fresh=staging and publishing)
            if staging:
                # A cache release states the saved run it holds, which a run that reads it carries, in a
                # round the pool agrees as its others.
                agreed_reading(lambda: _write_held(Path(target), run, ema) if publishing else None)

        with reading_home("saved run export", writes=publishing):
            pooled_destination(destination, written, publishes=publishing, shared=shared,
                               stage=staged if staging else None)

    together("saved run export", exported)


def family_model(run: SavedRun, built: RunModel | None = None
                 ) -> tuple[RunModel, SourceLayout] | Unwritable:
    """`run`'s model, `built` where its caller built it, and its family's source layout
    (`dew.interop.layouts.source_layout`), where that is what its release is written in; else why it is not:
    its task publishes a release of its own (`ReleasedTask`), it records no model of Dew's, or no family's
    layout states the one it records. Read off its record before its weights are: what the release is written
    as (`run_plan`) and what a load of it reads it as (`saved_source`)."""
    from dew.interop.layouts import Unwritable
    from dew.objectives.base import ReleasedTask

    task = run.objective.saved_task
    if task is not None and issubclass(task, ReleasedTask):
        return Unwritable("its task publishes a release of its own")
    if "model" not in run.record:
        return Unwritable("its run records no model of Dew's: its task rebuilds its own")
    built = RunModel.of(run) if built is None else built
    layout = built.layout
    return layout if isinstance(layout, Unwritable) else (built, layout)


def run_plan(run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
             layout: Layout | None = None, built: RunModel | None = None) -> ReleasePlan:
    """`run`'s release (`dew.interop.releases`): its task's own where it publishes one that states the run's
    model (`ReleasedTask.unstated`, a decision task's format), else the model in its family's source layout
    where the family's layout states it (`family_model`, `Pretrained.from_saved`), else the run's native
    release, its step's declaration and variables beside the files its task keeps by the step, which
    `dew.pipeline` loads as the run, and which states why no layout writes the model. Which of them is read
    off the run's record before its weights are, its model `built` where its caller built it."""
    from dew.interop.layouts import Unwritable, unwritten_products
    from dew.interop.releases import ReleasePlan, native_plan
    from dew.objectives.base import ReleasedTask

    task = run.objective.saved_task
    restored = None
    plan: ReleasePlan | Unwritable
    if task is not None and issubclass(task, ReleasedTask):
        why = task.unstated(run)
        # Under the numerics its step trained in, as every load of the run builds it (`SavedRun.formed`).
        plan = why if why is not None else run.formed(
            lambda: task.from_saved(run, ema=ema, mesh=mesh, layout=layout)).release_plan()
    elif isinstance(written := family_model(run, built), Unwritable):
        plan = written
    else:
        model, _ = written
        bundle = model.bundle.kind.from_built(model, ema=ema, mesh=mesh, layout=layout, param_dtype=None,
                                              on_host=False)
        # A model's fields choose the family. Its restored tree can
        # additionally carry operations a family tensor cannot state.
        restored = bundle.variables
        why = unwritten_products(restored)
        plan = bundle.release_plan() if why is None else why
    if isinstance(plan, ReleasePlan):
        return plan
    records = step_records(json_value(run.record, "artifact"), run.directory, run.step)
    if restored is None:
        restored = run.variables(ema=ema, mesh=mesh, layout=layout)
    return native_plan(None, restored, run.record, run.step,
                       why=plan.reason, averaged=run.averaged(ema),
                       records=[(path, path.relative_to(run.directory)) for path in records])


RELEASES = "saved_runs"
"""The folder of Dew's cache that holds each saved run's release, one directory a key (`released_run`)."""

HELD_FILE = "dew_saved_run.json"
"""A cache release's own record of the saved run it holds (`released_run`): the run's directory, and the
step and EMA choice it was exported at, which a run that reads the release carries beside the paths it names
within it (`release_sources`)."""

RELEASE_SOURCES = "releases"
"""The field of a step's inference declaration mapping each cache release its paths lie within to the saved
run that release holds (`release_sources`), which a host lacking the release writes its own from
(`releases_here`)."""


def is_saved_run(name_or_dir: str | Path) -> bool:
    """Whether `name_or_dir` is a saved Dew run's directory, on this host or remote storage
    (`etils.epath`): one holding its run record (`RUN_FILE`)."""
    path = epath.Path(name_or_dir)
    return path.is_dir() and (path / RUN_FILE).is_file()


def step_records(artifact: dict[str, JSON] | list[JSON] | str | int | float | bool | None, directory: str,
                 step: int) -> tuple[epath.Path, ...]:
    """The files the task of the objective `artifact`, a step's inference declaration
    (`Checkpoints.artifact`), names keeps by the `step` of the run in `directory`
    (`SavedRunTask.step_records`), and each source the run holds a copy of (`held_sources`: its tokenizer,
    its media processor's source; `dew.data.text.held_place`), which a release carries at the same place
    (row 15512: a native release carried the tokenizer's alone); none for a step that declares no objective,
    an objective that names no task, or a task that keeps none."""
    from dew.data.text import held_files
    from dew.inference.tasks import SavedRunTask, declared_objective

    if not isinstance(artifact, dict) or "objective" not in artifact:
        return ()
    # One copy a set of files: a processor whose files are its tokenizer's shares its copy.
    copies = {tuple(sorted(hashed.items())): hashed for _, hashed in held_sources(artifact)}
    held = tuple(path for hashed in copies.values() for path in held_files(directory, hashed))
    task = declared_objective(artifact).saved_task
    if task is None or not issubclass(task, SavedRunTask):
        return held
    return (*task.step_records(directory, step), *held)


def _fingerprint(run: SavedRun, ema: bool | None) -> str:
    """What an export of `run`'s pinned step with `ema` is a function of: the run's location, its step,
    the EMA choice, the code that writes it (`dew._code.whole_digest`, ledger 2775), the contents of the run's
    own records beside its checkpoints (its run record and a task's assets, a decision task's
    calibration among them) and those its task keeps by the step (`SavedRunTask.step_records`), and the
    step's metadata files, by size and write time, which a new save of the step rewrites."""
    root = epath.Path(run.directory)
    digest = hashlib.sha256(json.dumps([str(root), run.step, ema, whole_digest()]).encode())
    for path in sorted((path for path in root.iterdir() if path.is_file()), key=str):
        digest.update(f"{path.name}\0".encode() + path.read_bytes())
    for path in step_records(json_value(run.record, "artifact"), run.directory, run.step):
        digest.update(f"{path.relative_to(root)}\0".encode() + path.read_bytes())
    for path in sorted((root / str(run.step)).iterdir(), key=str):
        if path.is_file():
            stat = path.stat()
            digest.update(f"{path.name}\0{stat.length}\0{stat.mtime}\0".encode())
    return digest.hexdigest()[:24]


def pinned_run(name_or_dir: str | Path, *, step: int | str | None = None, ema: bool | None = None,
               trust: Sequence[str] = (), mesh: MeshSpec | Mesh | None = None,
               layout: Layout | None = None) -> SavedRun | None:
    """The saved Dew run `name_or_dir` names (`is_saved_run`) at its checkpoint `step` (`SavedRun.pinned`:
    a step, `latest`, `best`, `best:<metric>`, or the one its task loads by default), on which every
    process of a pool agrees; None for a source that is no saved run, beside which a step or an EMA
    choice is refused: it selects nothing. Every loader that takes a saved run resolves it here."""
    from dew.inference.tasks import SavedRun

    if not is_saved_run(name_or_dir):
        if step is not None or ema is not None:
            raise ValueError(f"{name_or_dir} is no saved Dew run (no {RUN_FILE}), so a step or an EMA choice "
                             "selects nothing of it; name a run's directory, or drop them")
        return None
    # The pool agrees on the step from its records alone, then writes what that step reads (`SavedRun.here`)
    # where the load places the weights.
    agreed = agreed_same("saved run step", lambda: SavedRun.selected(str(name_or_dir), step, trust).step)
    return SavedRun.pinned(str(name_or_dir), agreed, trust, mesh=mesh, layout=layout)


def samples_images(run: SavedRun) -> bool:
    """Whether `run` is a diffusion run, its task a `TextToImage`: Dew writes no release of one, and a run
    starts from its task's parts (`pipeline_of_run`)."""
    from dew.inference.images import TextToImage

    task = run.objective.saved_task
    return task is not None and issubclass(task, TextToImage)


@dataclass(frozen=True)
class RunPipeline:
    """A saved diffusion run as the source a diffusion run starts from (`pipeline_of_run`): its sampling
    task's denoiser `model`, `variables`, `process`, `inputs` and `autoencoder`, and the `solver`,
    `steps`, `guidance` and `grid` it samples by, which a `DiffusionObjective` trains as it trains a
    published pipeline (`PipelineSource`). Its variables are held as given, so an adapter's split of
    them stays split for training, where a task reads a split tree whole."""

    model: nn.Module
    variables: Variables
    process: Process
    inputs: InputSpec
    autoencoder: AutoEncoder | None
    solver: Solver
    steps: int
    guidance: Guidance | None
    grid: SourceGrid | None
    grid_process: bool
    """Whether `process` is `grid`'s own training process at its tokens, as the run's record states
    (`ImageSettings.grid_process`)."""

    def adapt(self, lora: LoRA, *, key: int | jax.Array) -> RunPipeline:
        """This source with `lora` attached to its denoiser and its factors drawn (`LoRA.apply`), as
        `Pretrained.adapt` adapts a pipeline: the factors under `params` and the denoiser's weights under
        `frozen`, so an objective over it trains the factors alone, and since B starts at zero it computes
        what this source does."""
        adapter = lora.apply(self.model, self.variables, key=key)
        return replace(self, model=adapter.model, variables=adapter.variables)


def pipeline_of_run(run: SavedRun, checkpoint: str, *, dtype: str, param_dtype: str | None,
                    revision: str | None, size: tuple[int, ...] | None,
                    variables: Variables | None, mesh: MeshSpec | Mesh | None, layout: Layout | None,
                    text: bool, ema: bool | None) -> RunPipeline:
    """The diffusion run `run` (`checkpoint`) as a diffusion run starts from it: its own task's parts and
    policy (`TextToImage.from_saved`), computing in `dtype`, over its tree as its checkpoint holds it
    (`restored_tree`: an adapter's split of it kept, so its base stays frozen), stored in `param_dtype` (as
    saved where None) where `mesh` and `layout` place it, or over supplied `variables`, the starting run's
    own tree, held as given.

    A run of another task, a revision of a directory, and `text=False`, which the restore of a run's
    tree cannot skip, are refused. A
    `size` other than the run's own binds its inputs, conditioning, grid and process at it, as a published
    pipeline's are bound (`pipeline_assembly.bound_at_size`, ledger 2792). A run that tuned its autoencoder
    (`end_to_end`) is started from with its tuned autoencoder, which the started run records and holds
    (`TunedAutoEncoder`, ledger 2791)."""
    from dew._records import record
    from dew.diffusion.schedules.source import SourceGrid
    from dew.inference.images import ImageSettings, TextToImage, restored_tree
    from dew.inference.tasks import saved_settings
    from dew.interop.pipeline_assembly import bound_at_size
    from dew.objectives.diffusion.objective import without_loss_heads

    if not samples_images(run):
        raise ValueError(f"{checkpoint} is a {run.objective.__name__} run, which Pretrained.load reads; a "
                         "diffusion run starts from a published pipeline or a saved diffusion run")
    if revision is not None:
        raise ValueError(f"{checkpoint} is a saved run's directory, which has no revision {revision!r}")
    if not text:
        raise ValueError(f"{checkpoint} is a saved run, whose tree restores its text encoder with its "
                         "denoiser; text=False skips none of it")
    settings = saved_settings(run.record, ImageSettings)
    if variables is None:
        restored = restored_tree(run, ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype)
        task = TextToImage.from_saved(run, dtype=dtype, variables=restored)
        # The tree as the checkpoint holds it (an adapter's frozen base split from its factors), its loss
        # heads the run's own; a tuned autoencoder as the task holds it, its weights and running
        # statistics under `autoencoder` (`EndToEnd.tuned`).
        tree = without_loss_heads(restored)
        if settings.end_to_end is not None:
            tree = {**tree, "autoencoder": task.variables["autoencoder"]}
    else:
        # The starting run's own tree, which holds the task's published form.
        task = TextToImage.from_saved(run, dtype=dtype, variables=variables, published=True)
        tree = variables
    model = task.model
    # The grid as its record states it, the one `from_saved` built the task's from.
    grid = None if settings.grid is None else from_record(SourceGrid, record(settings.grid, "grid"))
    inputs, process = task.inputs, task.process
    if size is not None:
        # At the size the run's data has, as a published pipeline binds its own (ledger 2792).
        inputs, process, grid = bound_at_size(inputs, process, grid, task.autoencoder, tuple(size),
                                              grid_process=task.grid_process)
    return RunPipeline(model, tree, process, inputs, task.autoencoder, task.solver, task.steps, task.guidance,
                       grid, task.grid_process)


def released_run(name_or_dir: str | Path, *, step: int | str | None = None, ema: bool | None = None,
                 trust: Sequence[str] = (), mesh: MeshSpec | Mesh | None = None,
                 layout: Layout | None = None, kind: type[Pretrained] | None = None) -> str | Path:
    """`name_or_dir` as a language model's or a decision task's loader reads it: itself, or where it is a
    saved Dew run (`pinned_run`), the release its checkpoint at `step` with `ema` exports to
    (`export_run`), written once under Dew's cache by what the export reads (`_fingerprint`) and read
    again by every later load of it. A diffusion run, which has no release (`samples_images`), and a run
    whose release is no `kind` of source, where given (`saved_source`), are refused before anything is
    restored.

    Every process of a pool agrees on whether any of them lacks the release, and then all of them export
    it, each writing its own cache, as a restore is collective; the export restores where the load
    would place it (`mesh`, `layout`), so it holds no more of the weights on a device than the load
    does. A load without weights (a resume's, which its restore fills) reads the release's records and
    headers, so a host whose cache lacks the release (a resumed job on another node, a cleared cache, a
    run whose records changed) writes it as the first load did (ledger 2774)."""
    run = pinned_run(name_or_dir, step=step, ema=ema, trust=trust, mesh=mesh, layout=layout)
    if run is None:
        return name_or_dir
    if samples_images(run):
        raise ValueError(f"{name_or_dir} is a diffusion run, which Dew writes no release of: a diffusion run "
                         "starts from it (load_diffusion_source), and TextToImage.from_run serves it")
    built = None
    if kind is not None:
        built = saved_source(run, kind, name_or_dir, "load", released=True).built
    release = Path(dew_cache_dir()) / RELEASES / _fingerprint(run, ema)

    def filled() -> None:
        if any(from_every_process(not release.is_dir())):
            # One that holds the release already keeps it (`staged`). A key reads each host's own checkpoint
            # files (`_fingerprint`), which copies of one checkpoint on several hosts may stamp apart, so a
            # pool shares a release only where every process asks for the one.
            export_run(run, release, ema=ema, mesh=mesh, layout=layout, staging=True, built=built)
        elif not (release / HELD_FILE).is_file():
            # A release written before releases recorded what they hold: its key is a function of the run,
            # the step and the EMA choice (`_fingerprint`), so it holds these.
            _write_held(release, run, ema)

    # What the pool found missing it fills together, no process leaving between the two (row 21034).
    together("a saved run's release", filled)
    return release


@dataclass(frozen=True)
class Held:
    """The saved run a cache release holds, as its own record states it (`HELD_FILE`): the run's directory,
    and the step and EMA choice it was exported at (`released_run`)."""

    run: str
    step: int
    ema: bool | None

    @classmethod
    def of(cls, run: SavedRun, ema: bool | None) -> Held:
        """What `run`'s release with `ema` holds, its directory absolute where it is local."""
        return cls(run.directory if "://" in run.directory else os.path.abspath(run.directory), run.step, ema)

    @classmethod
    def read(cls, value: JSON) -> Held:
        """A release's record `value` (`record`), read by its fields' declarations (`registry.from_record`,
        each scalar of its declared type), refused where it is not one."""
        return from_record(cls, value)

    def record(self) -> JSON:
        """This as a release's record (`registry.to_record`, which `read` reads)."""
        return to_record(self, Held)


def _write_held(release: Path, run: SavedRun, ema: bool | None) -> None:
    """Write `release`'s own record of the saved run it holds (`HELD_FILE`, `Held`), whole or not at all."""
    write_atomically(release / HELD_FILE, json.dumps(Held.of(run, ema).record()))


def held_names(record: Mapping[str, object], run: str | None = None) -> frozenset[str]:
    """The paths `record`, a step's inference declaration, names that its run holds a copy of: each source it
    names beside its files' hashes (`held_sources`: its tokenizer, its media processor's source), which each
    save of the run copies into it (`hold_sources`) and every load reads from there by
    those hashes, on any host (`dew.data.text.held_copy`); where `run` is given, those the run in `run` holds
    whole (`held_place`, its `HELD_FILES` written last). A release such a path lies within serves the run
    nothing it does not hold (rows 15377, 15383)."""
    from dew.data.text import HELD_FILES, held_place

    return frozenset(name for name, files in held_sources(record)
                     if run is None or (held_place(run, files) / HELD_FILES).exists())


def held_sources(record: Mapping[str, object]) -> list[tuple[str, dict[str, str]]]:
    """Each source `record`, a step's inference declaration, names beside its files' hashes, by the name it
    records and those hashes: its tokenizer (`tokenizer`, `tokenizer_files`) and its media processor's
    source (`processor`'s name, `processor_files`)."""
    processor = record.get("processor")
    tagged = class_record(processor) if isinstance(processor, Mapping) else None
    fields = tagged[1] if tagged is not None else processor
    named = ((record.get("tokenizer"), record.get("tokenizer_files")),
             (fields.get("name") if isinstance(fields, Mapping) else None, record.get("processor_files")))
    return [(name, {str(path): str(digest) for path, digest in files.items()}) for name, files in named
            if isinstance(name, str) and isinstance(files, Mapping)]


def release_sources(record: Mapping[str, object]) -> dict[str, JSON]:
    """The cache releases `record`, a step's inference declaration, names paths within, each mapped to the
    saved run it holds as its own record states it (`HELD_FILE`): a path within a directory of this host's
    cache's `RELEASES` that holds that record names it; any other path names none, nor does one the run
    holds a copy of (`held_names`: its tokenizer, which a load reads from the run itself). A run's
    checkpoints carry it (`RELEASE_SOURCES`, `with_release_sources`), so a host lacking a release writes its
    own of the same saved run (`releases_here`)."""
    cache = Path(dew_cache_dir()) / RELEASES
    sources: dict[str, JSON] = {}
    named = {key: json_value(field, key) for key, field in record.items() if key != RELEASE_SOURCES}
    held = held_names(record)
    for name in strings_of(named):
        if name in held:
            continue
        path = Path(name)
        if not path.is_absolute() or not path.is_relative_to(cache) or path == cache:
            continue
        root = cache / path.relative_to(cache).parts[0]
        if str(root) not in sources and (root / HELD_FILE).is_file():
            sources[str(root)] = Held.read(json.loads((root / HELD_FILE).read_text())).record()
    return sources


def with_release_sources(artifact: JSON) -> JSON:
    """`artifact`, a step's inference declaration, with the cache releases it names paths within mapped to
    the saved runs they hold (`release_sources`), where it names any: what a run's checkpoint carries
    (`Trainer`)."""
    match artifact:
        case {"objective": _} if sources := release_sources(artifact):
            return {**artifact, RELEASE_SOURCES: sources}
        case _:
            return artifact


def releases_here(record: Mapping[str, object], *, mesh: MeshSpec | Mesh | None = None,
                  layout: Layout | None = None, trust: Sequence[str] = (),
                  run: str | None = None) -> Mapping[str, object]:
    """`record`, a step's inference declaration, with each path it names within a cache release its map
    lists (`RELEASE_SOURCES`) that this host lacks named within this host's release of the saved run that
    release holds, which `released_run` writes here as the first load did, where the load places it
    (`mesh`, `layout`): a run's processor and tokenizer lie in the release of the saved run it started from,
    under its training host's cache, which a resume on another host, or a host serving it, lacks. The
    processes of a pool agree on which releases any of them lacks, and then all write theirs of those, in
    one order; a release every process holds is read where it lies. A saved run a lacking release holds
    that this host lacks too is refused, naming it; a path within a release the map does not list is the
    record's as it stands. A release whose every path the record names is one the step's run (`run`) holds
    a copy of (`held_names`: a tokenizer a run warm-started from a saved run read within its release, which
    a checkpoint written before such paths were left out lists) is not lacking: the path is read from the
    run (row 15377: a fresh host needed the parent's whole 30 GB run to rebuild tokenizer files the run
    held)."""
    return together("a record's releases", lambda: _releases_here(record, mesh, layout, trust, run))


def _releases_here(record: Mapping[str, object], mesh: MeshSpec | Mesh | None, layout: Layout | None,
                   trust: Sequence[str], run: str | None) -> Mapping[str, object]:
    """`releases_here`'s record, a round a release it lists (`together`)."""
    listed = record.get(RELEASE_SOURCES)
    if not isinstance(listed, dict):
        return record
    named = list(strings_of({key: json_value(field, key) for key, field in record.items()
                             if key != RELEASE_SOURCES}))
    held = frozenset() if run is None else held_names(record, run)

    def served(root: str) -> bool:
        return all(name in held for name in named if Path(name).is_relative_to(root))

    lacking = [root for root in sorted(listed)
               if any(from_every_process(not Path(root).is_dir() and not served(root)))]
    if not lacking:
        return record
    held = {root: Held.read(json_value(listed[root], root)) for root in lacking}
    missing = sorted(f"{source.run} at step {source.step} (EMA {source.ema})"
                     for source in held.values() if not is_saved_run(source.run))
    if any(from_every_process(bool(missing))):
        raise FileNotFoundError(
            f"this step reads the releases of saved runs that this host lacks, and the runs as well "
            f"({missing or 'on another process of the pool'}): place each run where its record names it")
    fields = {key: json_value(field, key) for key, field in record.items() if key != RELEASE_SOURCES}
    names = named
    renamed: dict[str, str] = {}
    sources = {root: json_value(source, root) for root, source in listed.items() if root not in held}
    for root, source in held.items():
        # The trust its recorded release had, or its run has, taken before the release is written (an
        # absent path's trust is a Hub name's, `dew.registry.trusts_source`).
        trusted = root in trust or trusts_source(root) or trusts_source(source.run)
        here = Path(released_run(source.run, step=source.step, ema=source.ema, trust=trust, mesh=mesh,
                                 layout=layout))
        if trusted:
            trust_sources((str(here),))
        sources[str(here)] = source.record()
        if str(here) != root:
            renamed.update({name: str(here / Path(name).relative_to(root)) for name in names
                            if Path(name).is_relative_to(root)})
    def here_named(text: str) -> str:
        return renamed.get(text, text)

    return {**{key: mapped_strings(field, here_named) for key, field in fields.items()},
            RELEASE_SOURCES: sources}


def native_release(source: str | Path) -> bool:
    """Whether `source` is a local directory holding a run's native release (`dew.inference.loading.
    released_model`), whose files no family's loader reads: a saved run's export where no family's layout
    states its model (`run_plan`) among them."""
    from dew.inference.loading import released_model

    return Path(source).is_dir() and released_model(epath.Path(source))


def release_snapshot(repo: str, metadata: Path, *, weights: bool = True) -> Path:
    """The run or native release the Hub repository `repo` holds, whole at the commit of its snapshot
    `metadata` (`sources.snapshot(weights=False)`), or without `weights` every file but its tensors', whose
    headers a load of their shapes reads on the Hub (`ReleasedRun.hub`)."""
    from huggingface_hub import constants, snapshot_download

    return Path(snapshot_download(repo, revision=metadata.name, local_files_only=constants.HF_HUB_OFFLINE,
                                  ignore_patterns=None if weights else ["*.safetensors"]))


def native_source[Loaded: Pretrained](kind: type[Loaded], source: str | Path, *, mesh: MeshSpec | Mesh | None,
                                      layout: Layout | None, dtype: DTypeLike | None,
                                      param_dtype: DTypeLike | Literal["auto"] | None, on_host: bool,
                                      weights: bool, max_seq_len: int | None,
                                      building: Mapping[str, object], revision: str | None = None,
                                      commit: Path | None = None) -> Loaded:
    """The native release in the directory `source`, or the Hub repository whose metadata snapshot `commit` is
    (`release_snapshot`), as the `kind` of source a run starts from: its run's step
    (`dew.inference.models.ReleasedRun`) as the bundle its record names (`saved_source`; a model in its native
    layout where no family's writes it, row 4785), placed on `mesh` under `layout`, or on the host
    (`on_host`), every tree of it, computing in `dtype` and stored in `param_dtype` ("auto": as the release
    stores it), its weights read where `weights` asks, else their shapes alone from the files' headers
    (`ReleasedRun.shapes`). The load's `max_seq_len` is the cache the model is reloaded at, as every task
    sizes it (`dew.inference.tasks.cache_sized`: a learned position table keeps its rows). A load option that
    builds a family's model another way (`building`, set where neither None nor False, a 0 among them) is
    refused, as the release builds the model its run recorded, and so is a bundle of another kind than
    `kind`."""
    from dataclasses import replace

    from dew.inference.models import ReleasedRun

    given = [name for name, value in {"revision": revision, **building}.items()
             if value is not None and value is not False]
    if given:
        raise ValueError(f"{source} is a run's native release, which builds the model its run recorded; "
                         f"load it without {', '.join(given)}")
    directory = source if commit is None else release_snapshot(str(source), commit, weights=weights)
    run = replace(ReleasedRun.of(str(directory)), shapes=not weights,
                  hub="" if commit is None else str(source))
    # On the host, read into host arrays from storage, so no accelerator holds the weights on the way.
    return saved_source(run, kind, source, "load", dtype=dtype, max_seq_len=max_seq_len).loaded(
        run, ema=None, mesh=mesh, layout=layout, dtype=dtype,
        param_dtype=None if param_dtype == "auto" else param_dtype, on_host=on_host and weights,
        max_seq_len=max_seq_len)


@dataclass(frozen=True)
class RunModel:
    """A saved run's model as its record builds it, built once for every reader of its step: the kind it is a
    source as, its layout, the loader of its weights and its release (`saved_source`, `run_plan`)."""

    run: SavedRun
    config: ModelConfig
    model: nn.Module

    @classmethod
    def of(cls, run: SavedRun, dtype: DTypeLike | None = None, max_seq_len: int | None = None) -> Self:
        """`run`'s, computing in `dtype` and decoding through a cache of `max_seq_len` slots where given, as
        every task sizes it (`dew.inference.tasks.cache_sized`: a learned position table keeps its rows)."""
        from dew.inference.tasks import cache_sized, saved_model

        config = saved_model(run.record, dtype)
        model = config.build()
        if max_seq_len is None:
            return cls(run, config, model)
        model = cache_sized(model, max_seq_len)
        sized = to_record(ModelConfig.from_model(model), ModelConfig)
        return cls(run, saved_model({"model": sized}, None), model)

    @functools.cached_property
    def layout(self) -> SourceLayout | Unwritable:
        """What its family's release writes it in, or why none does (`dew.interop.layouts.source_layout`)."""
        from dew.interop.layouts import source_layout

        return source_layout(self.model)

    @functools.cached_property
    def bundle(self) -> RecordedBundle:
        """The bundle it loads as (`dew.interop.pretrained.recorded_bundle`)."""
        from dew.interop.pretrained import recorded_bundle

        return recorded_bundle(self.run, self.model)


class SavedSource[Loaded: Pretrained](NamedTuple):
    """The bundle a saved run's step is a source as (`saved_source`): its `kind`, and its model as reading the
    record built it, which its loader takes; None for a kind its task names (`SourcedTask`), whose own
    `from_saved` builds it."""

    kind: type[Loaded]
    built: RunModel | None

    def loaded(self, run: SavedRun, *, ema: bool | None, mesh: MeshSpec | Mesh | None, layout: Layout | None,
               dtype: DTypeLike | None, param_dtype: DTypeLike | None, on_host: bool,
               max_seq_len: int | None) -> Loaded:
        """`run`'s step as this kind (`Pretrained.from_saved`), its model `built` at the cache it was asked
        already, else built by the kind's own loader, which is asked for `max_seq_len` slots only where the
        load is: one that sizes none refuses it."""
        if self.built is None:
            sized = {} if max_seq_len is None else {"max_seq_len": max_seq_len}
            return self.kind.from_saved(run, ema=ema, mesh=mesh, layout=layout, dtype=dtype,
                                        param_dtype=param_dtype, on_host=on_host, **sized)
        return self.kind.from_built(self.built, ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype,
                                    on_host=on_host)


def saved_source[Loaded: Pretrained](run: SavedRun, kind: type[Loaded], source: str | Path, reader: str, *,
                                     dtype: DTypeLike | None = None, max_seq_len: int | None = None,
                                     released: bool = False) -> SavedSource[Loaded]:
    """The bundle `run`'s step is a source as, told by its record before any of its weights is read, its model
    computing in `dtype` through a cache of `max_seq_len` slots where given: its task's own where its task
    names one (`SourcedTask.source_kind`, a decision task's), else its model's (`RunModel.bundle`); or,
    `released`, the bundle its release loads as: where its family's layout is that release (`family_model`),
    whatever its task names, its model's, one attending both ways as the config the layout writes reads back,
    a plain decoder where the family states no mask id. Every reader of a saved run asks it, `source` and
    `reader` the ones a refusal names: a run that is no `kind`, or whose record names no model of Dew's."""
    from dew.interop.hf_decoders import translate_config
    from dew.interop.layouts import Unwritable
    from dew.interop.pretrained import decoder_kind
    from dew.objectives.base import SourcedTask

    task = run.objective.saved_task
    found: type[Pretrained]
    built = None
    if task is not None and issubclass(task, SourcedTask):
        found = task.source_kind(run)
    elif "model" in run.record:
        built = RunModel.of(run, dtype, max_seq_len)
        found = built.bundle.kind
    else:
        raise ValueError(f"{source} is a {run.objective.__name__} run, which records no model of Dew's and "
                         "declares no task a run starts from")
    # A causal decoder's release reads as its run does, so it is not laid out, its tree traced, to be asked.
    if released and (built is None or vars(built.model).get("causal") is False) and not isinstance(
            written := family_model(run, built), Unwritable):
        built, layout = written
        found = (decoder_kind(translate_config(layout.config))
                 if vars(built.model).get("causal") is False else built.bundle.kind)
    if not issubclass(found, kind):
        raise another_kind(found, kind, source, reader)
    return SavedSource(found, built)


def of_kind[Loaded: Pretrained](bundle: Pretrained, kind: type[Loaded], source: str | Path,
                                reader: str) -> Loaded:
    """`bundle`, as `kind`'s `reader` read it from `source`; refused, naming the kind that reads it, where it
    is another's."""
    if not isinstance(bundle, kind):
        raise another_kind(type(bundle), kind, source, reader)
    return bundle


def another_kind(found: type[Pretrained], kind: type[Pretrained], source: str | Path,
                 reader: str) -> TypeError:
    """The refusal of `source`, a `found` source, by `kind`'s `reader`."""
    return TypeError(f"{source} is a {found.__name__} source, not a {kind.__name__}; load it with "
                     f"{found.__name__}.{reader} or Pretrained.{reader}")


def released_source(name_or_dir: str | Path, asked: bool | None, **release) -> tuple[str | Path, bool]:
    """The source a load reads, itself or a saved run's release (`released_run`), and whether the load
    runs its own code (`_runs_code`): a trusted run's release is trusted with it, as the processor's
    record names the release."""
    runs = _runs_code(str(name_or_dir), asked)
    released = released_run(name_or_dir, **release)
    if runs and released != name_or_dir:
        trust_sources((str(released),))
    return released, runs


def _runs_code(name: str, asked: bool | None) -> bool:
    """Whether a load of `name` runs the source's own code: as `asked`, or, where None, as the process
    trusts the source (`dew.registry.trusts_source`). A load asked to run it trusts the source for the
    process, so a processor reloaded from its record runs that code too (`load_processor`)."""
    if asked is None:
        return trusts_source(name)
    if asked:
        trust_sources((name,))
    return asked


def declared_tokenizer(artifact: JSON,
                       tokenizer: Tokenizer | None) -> tuple[HFTokenizer, Mapping[str, str]] | None:
    """The tokenizer a checkpoint declaring `artifact` holds, beside the files' hashes `artifact` states
    (`tokenizer_files`): `tokenizer`, an objective's run tokenizer (`Objective.run_tokenizer`), whose files
    must be those; None where `artifact` states none. One whose files are not the declared ones is refused
    (TypeError), naming the objective's want: a wrapper that records another objective's task holds that
    one's tokenizer. The rule a save holds by (`hold_sources`) and a fit checks before its first step."""
    from dew.data.text import HFTokenizer

    match artifact:
        case {"tokenizer_files": dict(files)}:
            hashed = {str(path): str(digest) for path, digest in files.items()}
            if not isinstance(tokenizer, HFTokenizer) or tokenizer.pinned.files != hashed:
                raise TypeError("the run's record states a tokenizer's files its objective's run_tokenizer() "
                                "does not hold: an objective recording another's task returns that one's "
                                "tokenizer from run_tokenizer()")
            return tokenizer, hashed
        case _:
            return None


def hold_sources(artifact: JSON, run: str, declared: tuple[HFTokenizer, Mapping[str, str]] | None) -> None:
    """Hold in the run in `run` (`held_place`), once, each source `artifact`, the step's inference declaration
    a checkpoint of the run carries, records the files of, as the one writer of such a checkpoint does
    before it writes the step (`Checkpoints.save`): the tokenizer `declared` (`declared_tokenizer`, the
    objective's own, where it records its files and a run hands it; a save handed none, a direct one, holds
    none); and a media processor's source, where it records its files (`processor_files`,
    `dew.interop.processors.Processor.source_files`), read from its source where this process reads it
    (`sources.snapshot`). Each copied by the first process (`dew.data.text.copy_checked`), `HELD_FILES`
    written last, a local run's directory published whole (`dew._files.staged`), and never resolved by its
    name again: the record keeps each source's name and files as they are, and a load finds the held copy by
    them (`dew.data.text.held_copy`) on any host, the source a run started from gone (row 15383)."""
    if jax.process_index() != 0:
        return
    if declared is not None:
        held, hashed = declared
        _hold(run, lambda: epath.Path(held.pinned.directory), hashed)
    match artifact:
        case {"processor": dict(source), "processor_files": dict(files)}:
            _hold(run, lambda: epath.Path(processor_root(source)),
                  {str(path): str(digest) for path, digest in files.items()})


def processor_root(source: Mapping[str, object]) -> Path:
    """The directory a media processor's recorded `source` (`DecideSettings.processor`) reads its files
    from on this host: its snapshot's root, its subfolder within (`sources.snapshot`)."""
    from dew.interop.sources import SourceReference, snapshot
    from dew.registry import from_record

    reference = from_record(SourceReference, source)
    return snapshot(reference.name, reference.revision, weights=False)


def _hold(run: str, source: Callable[[], epath.Path], hashed: Mapping[str, str]) -> None:
    """The files `hashed` names copied from `source()`'s directory into the run in `run` (`held_place`), once:
    a place holding them whole (its `HELD_FILES`) is left, its source never read."""
    from dew.data.text import HELD_FILES, copy_checked, held_place

    target = held_place(run, hashed)
    if (target / HELD_FILES).exists():
        return
    if is_uri(run):
        copy_checked(source(), target, hashed)
        (target / HELD_FILES).write_text(json.dumps(hashed, sort_keys=True))
        return
    def held(building: Path) -> None:
        copy_checked(source(), epath.Path(building), hashed)
        (epath.Path(building) / HELD_FILES).write_text(json.dumps(hashed, sort_keys=True))

    staged(Path(target), held)
