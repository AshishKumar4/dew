"""The native release of a trained model: any objective's model, its variables and what its loader cannot
read off them (row 4313).

An objective that declares a task of its own (`TextGeneration`, `Decide`, `TextToImage`...) loads as that
task. One that trains a model with no inference task in Dew (a JEPA encoder, an environment policy, a world
model) had no release: its checkpoints recorded no declaration, `SavedRun.at` refused them, and the weights
could only be read raw (`Checkpoints.variables`) by a reader that rebuilt the model itself. `SavedModel` is
the task such an objective's run loads as: the model its record names (`dew.registry.ModelConfig`), the
variables the objective selects of its trained tree (`Objective.model_tree`), the settings its record keeps
beside them (`ModelSettings`) and the numerics the run traced under. It is a `ReleasedTask`, so `dew export`
writes it as a release of its own, the weights as safetensors and the rest in the release record
(`dew.config.Release`), and `dew.pipeline` of that directory loads it back, to the model and weights the run
trained.

An objective takes this release by mixing in `ReleasesModel`; the model it records is
`Objective.recorded_model` and the tree it releases `Objective.model_tree`, which an objective that nests its
model beside other networks (a JEPA encoder beside its predictor) selects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Self

import jax
from flax import linen as nn

from dew._records import integer, record as named_fields, text
from dew.batch import PARAMETER_ROOTS, Variables
from dew.inference.tasks import SavedRun, SavedRunTask, read_dtypes, saved_model, saved_settings
from dew.interop.safetensors_io import MAX_SHARD_SIZE, read_specs, read_weights, unflatten
from dew.nn.numerics import Numerics

if TYPE_CHECKING:
    from _typeshed import DataclassInstance
    from jax.sharding import Mesh
    from jax.typing import DTypeLike

    from dew.distributed.host import HostPlacement
    from dew.distributed.placement import Layout, MeshSpec
    from dew.interop.layouts import Unwritable
    from dew.interop.releases import ReleasePlan
    from dew.interop.weights import Storage
    from dew.objectives.base import Objective, SavedTask


@dataclass(frozen=True, kw_only=True)
class ModelSettings:
    """What a native release records of a model beside its record: the facts its loader cannot read off the
    model, a field each (`dew.objectives.rl.control.ControlSettings`). Most models state theirs in their own
    fields, and record none."""


@dataclass(frozen=True)
class SavedModel(SavedRunTask):
    """A trained model as its run released it: the module its record names, the variables its objective
    selects (`Objective.model_tree`) at the step and average loaded, the settings it records
    (`ModelSettings`) and the numerics the run traced under, with the objective class that trained it.

    `dew export` writes it (`save_pretrained`) and `dew.pipeline` loads it back from that directory or from
    the run (`from_pretrained`, `from_saved`), either as the model and weights the run trained; its
    `model.apply(variables, ...)` is what the objective's own loss applied, with the objective's run
    configuration (`settings`) beside it."""

    model: nn.Module
    variables: Variables
    settings: ModelSettings
    objective: type[Objective]
    numerics: Numerics | None = None
    kernels: tuple[tuple[str, str], ...] = ()
    """The kernel choices its run pinned (`SavedRun.kernels`), which its release records beside its
    numerics (`release_plan`)."""

    @classmethod
    def from_saved(cls, run: SavedRun, *, ema: bool | None = None, mesh: MeshSpec | Mesh | None = None,
                   layout: Layout | None = None, dtype: DTypeLike | None = None,
                   param_dtype: DTypeLike | None = None) -> Self:
        """The model `run` records, over the variables its objective selects of the step pinned, placed on
        `mesh` under `layout`, its average where `ema` (`SavedRun.variables`), computing in `dtype` and
        stored in `param_dtype` where given."""
        objective = run.objective
        settings = objective.settings
        if settings is None or not issubclass(settings, ModelSettings):
            raise TypeError(f"{objective.__name__} records {settings!r} as its task settings, not a "
                            "ModelSettings: it declares a task of its own")
        model = saved_model(run.record, dtype).build()
        variables = run.for_model(model, ema=ema, mesh=mesh, layout=layout, param_dtype=param_dtype)
        return cls(model, variables, saved_settings(run.record, settings), objective, run.precision,
                   run.kernels)

    @classmethod
    def unstated(cls, run: SavedRun) -> Unwritable | None:
        """None: its own release states every model, its run's native release."""
        return None

    @classmethod
    def from_pretrained(cls, directory: str | Path, *, mesh: MeshSpec | Mesh | None = None,
                        layout: Layout | None = None, dtype: DTypeLike | None = None,
                        param_dtype: DTypeLike | None = None) -> Self:
        """The model the release in `directory` states (`save_pretrained`), its weights read from the
        safetensors beside it and placed on `mesh` under `layout`, computing in `dtype` and stored in
        `param_dtype` where given: its run's step as the release holds it (`ReleasedRun`)."""
        return cls.from_saved(ReleasedRun.of(directory), mesh=mesh, layout=layout, dtype=dtype,
                              param_dtype=param_dtype)

    def release_plan(self) -> ReleasePlan:
        """Its run's native release (`dew.interop.releases.native_plan`): its variables and, in the release
        record, the inference declaration a run of its objective records of it (its model, its settings and
        the numerics it traced under), which `from_pretrained` rebuilds it from."""
        from dew.interop.releases import native_plan
        from dew.registry import ModelConfig, import_path, record_fields, to_record

        record = {"objective": import_path(self.objective),
                  "model": to_record(ModelConfig.from_model(self.model), ModelConfig),
                  **record_fields(self.settings, type(self.settings)),
                  **({} if self.numerics is None else {"precision": to_record(self.numerics, Numerics)}),
                  **({"kernels": dict(self.kernels)} if self.kernels else {})}
        return native_plan(self.model, self.variables, record, 0)

    def save_pretrained(self, directory: str | Path, *, max_shard_size: int | str = MAX_SHARD_SIZE) -> None:
        """Write this model as its run's native release (`release_plan`)."""
        self.release_plan().write(directory, max_shard_size=max_shard_size)


@dataclass(frozen=True)
class ReleasedRun(SavedRun):
    """A run's step as its native release holds it (`dew.interop.releases.native_plan`): the step's inference
    declaration and the files its task keeps by the step, read from the release's directory, and its
    variables from the safetensors beside them, the average its export chose. Every task loads it as it
    loads its run (`SavedRunTask.from_saved`), so a release reads as the run it was written of."""

    average: bool = False
    """Whether its variables are the run's average (`SavedRun.averaged`)."""
    packed: Mapping[str, object] = field(default_factory=dict)
    """The checkpoint descriptors of typed weights, keyed by their paths in the release."""
    unstated: str = ""
    """Why no family's layout writes its model, as its export found (`dew.interop.layouts.source_layout`);
    empty where its export asked none (a model's own native release)."""
    shapes: bool = False
    """Whether `variables` gives its tensors' shapes and dtypes alone, read from the files' headers and
    placed nowhere, as a load that asks no weights takes them (`Pretrained.load(weights=False)`)."""
    hub: str = ""
    """The Hub repository the release's snapshot is of, where its `shapes` are read off its weights' headers
    there, none of their bytes fetched; empty for a directory that holds them."""

    @classmethod
    def of(cls, directory: str | Path, trust: Sequence[str] = ()) -> Self:
        """The run step the release in `directory` holds, the packages `trust` names that its record imports
        imported first (`dew.registry.import_trusted`), as a run's are (`SavedRun.at`); a directory that
        holds none is refused."""
        from dew.inference.tasks import earlier_shapes, scanned_artifact
        from dew.interop.release_record import Release
        from dew.registry import import_trusted

        release = Release.load(directory)
        task = None if release is None else release.task
        if task is None or "run" not in task:
            raise ValueError(f"{directory} holds no native release: its release record states no run "
                             "(`dew export` of a run writes one)")
        record = named_fields(task["run"], "run")
        import_trusted(scanned_artifact(record), trust)
        held = cls.declared(str(directory), earlier_shapes(record), integer(task.get("step", 0), "step"))
        return replace(held, average=task.get("averaged") is True,
                       packed=named_fields(task.get("packed", {}), "packed"),
                       unstated=text(task.get("unstated", ""), "unstated"))

    def averaged(self, ema: bool | None) -> bool:
        """Whether its variables are the run's average, as its export wrote them; an `ema` asked is
        refused (`variables`)."""
        if ema is not None:
            raise ValueError("a release holds the weights its export chose (`dew export --ema`); load the "
                             "run itself to choose its average")
        return self.average

    def stored(self, *, ema: bool | None) -> Variables:
        """The release's variables as stored, each its shape and dtype, read off its files' headers
        (`SavedRun.stored`)."""
        return replace(self, shapes=True).variables(ema=ema)

    def variables(self, *, ema: bool | None, mesh: MeshSpec | Mesh | None = None,
                  layout: Layout | None = None, param_dtype: DTypeLike | Storage | None = None,
                  parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS,
                  on_host: bool = False) -> Variables:
        """The release's variables, placed on `mesh` under `layout`, or the host arrays it reads with
        `on_host`, the collections `parameter_roots` names stored in the storage `param_dtype` names where
        given (`dew.interop.weights.Storage`) and the others as written, as a run's load stores them
        (`Checkpoints.materialized`), or, where it holds
        their `shapes` alone, each a `jax.ShapeDtypeStruct` placed nowhere. It holds the one average its
        export chose: an `ema` asked is refused."""
        if ema is not None:
            raise ValueError("a release holds the weights its export chose (`dew export --ema`); load the "
                             "run itself to choose its average")
        from dew.checkpoints import host_or_placed
        from dew.checkpoints._packed import typed_tree
        from dew.distributed.host import host_cast

        host_or_placed(on_host, mesh, layout)
        stored = unflatten(self._specs()) if self.shapes else unflatten(read_weights(self.directory))
        variables = typed_tree(stored, {"packed": self.packed})
        stored_dtype = read_dtypes(param_dtype, parameter_roots)
        if self.shapes:
            return jax.tree_util.tree_map_with_path(
                lambda path, leaf: jax.ShapeDtypeStruct(leaf.shape, stored_dtype(path, leaf.dtype)),
                variables)
        if on_host:
            return jax.tree_util.tree_map_with_path(host_cast(stored_dtype), variables)
        # The files' memory-mapped reads, each read and cast a leaf at a time as it is placed, never whole.
        return self.placement(mesh=mesh, layout=layout).place(variables, dtypes=stored_dtype, in_place=True)

    def _specs(self) -> dict[str, jax.ShapeDtypeStruct]:
        """Each of its tensors' stored shape and dtype, read off its files' headers, or on the Hub (`hub`)."""
        if not self.hub:
            return read_specs(self.directory)
        from dew.interop.sources import StoredWeights

        held = StoredWeights(self.hub, Path(self.directory)).specs("")
        if held is None:
            raise FileNotFoundError(f"the headers of {self.hub}'s weights were never read online, and "
                                    "offline they are read from the files alone; load it online "
                                    "once, or with its weights")
        return {name: spec for name, (_, spec) in held.items()}

    def placement(self, *, mesh: MeshSpec | Mesh | None = None, layout: Layout | None = None
                  ) -> HostPlacement:
        """Where `variables` places the release's weights (`dew.distributed.host.HostPlacement`): on the
        mesh asked under `layout`, else on JAX's default device, uncommitted, as a family's load places
        them (ledger 4798)."""
        from dew.distributed.host import HostPlacement
        from dew.distributed.placement import MeshSpec as DefaultMesh, device_mesh

        if mesh is None and layout is None:
            return HostPlacement()
        return HostPlacement(device_mesh(DefaultMesh() if mesh is None else mesh), layout,
                             axes=self._axes if "model" in self.record else None)

    def _axes(self, variables: Variables):
        """A decoder's weights, a packed one's planes among them, placed under the axes its model declares,
        as its run's checkpoint places them, including when serving places the host tree after loading it:
        at the part its objective nests the recorded model under (`Objective._recorded_part`, a decision's
        backbone), beside its others.
        """
        from dew.interop.decoder_parts import decoder_axes
        from dew.nn.protocols import ReplacesTokens, TokenModel
        from dew.quantization import bank_axes

        model = saved_model(self.record, None).build()
        if isinstance(model, TokenModel | ReplacesTokens):
            nested = self.objective._recorded_part
            table = {(collection, *(() if nested is None else (nested,)), *path): axes
                     for (collection, *path), axes in decoder_axes(model).items()}
            return bank_axes(table, variables)
        return {}


class ReleasesModel:
    """An objective that releases its model as a `SavedModel`: it records its `recorded_model` and
    `task_settings` (`ModelSettings`, which an objective with facts of its own subclasses) and loads a saved
    run as the native release. Mixed in before `Objective`: `class JepaObjective(ReleasesModel,
    Objective[Ratio])`."""

    saved_task: ClassVar[type[SavedTask] | None] = SavedModel
    settings: ClassVar[type[DataclassInstance] | None] = ModelSettings

    def task_settings(self) -> ModelSettings:
        """The facts a loader cannot read off the model: none, unless the objective states some."""
        return ModelSettings()


__all__ = ["ModelSettings", "ReleasedRun", "ReleasesModel", "SavedModel"]
