"""The diffusion run as one typed record, and the one function that builds it.

`DiffusionRunConfig` is what a diffusion recipe parses from its command line
and writes as `run.json` next to the checkpoints. `build()` is the single
function that turns it into a `DiffusionObjective`: the recipe trains the
objective it returns, and `TextToImage.from_run` samples from the objective it
returns for the same file.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, TypedDict

import jax
import numpy as np
import tyro

from dew._records import number, record
from dew.batch import Variables, merge
from dew.config import MetricConfig, ObjectiveConfig, Prepared, RunConfig
from dew.config.media import media_field
from dew.diffusion.presets import EDM, Flow, build_process
from dew.diffusion.process import Process
from dew.inputs import AudioCondition, Field, InputSpec, TextCondition
from dew.inputs.condition import SOURCE_SHAPES
from dew.interop.autoencoders.pretrained import PretrainedAutoencoder
from dew.nn.autoencoders import AutoEncoder
from dew.nn.protocols import IntervalModel, TimeScaled
from dew.objectives.base import TEACHER, Metric
from dew.objectives.diffusion.alignment import Alignment
from dew.objectives.diffusion.end_to_end import AUTOENCODER
from dew.objectives.diffusion.few_step import SMOOTH_TIME_SCALE, MeanFlowObjective
from dew.objectives.diffusion.guidance_distillation import GuidanceDistillationObjective
from dew.objectives.diffusion.objective import (
    LOSS_HEADS,
    DiffusionObjective,
    FlowDistillationObjective,
    teacher_weights,
)
from dew.registry import (
    Configured,
    DtypeName,
    ModelConfig,
    dtype_name,
    encoders,
    from_record,
    metrics,
    models,
    objectives,
    presets,
    resolve_dtype,
)
from dew.sampling.solvers import EulerAncestral

if TYPE_CHECKING:
    from dew.data.pipeline import Dataset
    from dew.diffusion.presets import Preset
    from dew.nn.backbones.unet import Unet
    from dew.objectives.rl.flow import FlowGRPOObjective, FlowRollout
    from dew.objectives.rl.nft import DiffusionNFTObjective, NFTRollout

    # A kind's `union` imports every aliased class, so the run builds it at
    # the end of the module, where the annotations, read when a command line
    # is parsed, find it. Statically the fields are typed as the kinds' base
    # classes, which a reader and a checker need.
    PresetSpec = Preset

# Every other dial of a stage is `dew.nn.attention_blocks.Stage`'s own default, and
# a stage that names one restates it.
ATTENTION = {"heads": 8}

# The default unet has attention everywhere but the full-resolution stage,
# where it costs the most, and computes in bf16 over float32 parameters: half
# the activations' memory and the convolutions on the tensor cores, as
# mixed-precision training keeps it. Every other architecture takes its own
# kwargs as JSON.
DEFAULT_MODEL_CONFIG = {
    "attention_configs": [None, ATTENTION, ATTENTION, ATTENTION],
    "precision": "default",
}


def _unet() -> functools.partial[Unet]:
    """A diffusion run's model from scratch, the U-Net at its default widths, read where a run is made."""
    from dew.nn.backbones.unet import Unet

    return functools.partial(Unet, **DEFAULT_MODEL_CONFIG)

@dataclasses.dataclass(frozen=True)
class FlowRolloutConfig:
    """A run's flow RL rollout: `groups` samples of each prompt over `steps` time points, each scored by
    the image metric `reward` names, an alias or an import path, against its own row (`clip_score`, its
    prompt), a metric whose lower value is better (`lpips`) by its negative. Flow-GRPO trains the first
    `train_steps` transitions of each trajectory (all of them when None) and DiffusionNFT each clean sample
    at the first `train_steps` times of its sampler's grid (the released 9 when None). `build` makes the
    objective's rollout, a `FlowRollout` or an `NFTRollout`."""

    reward: str = "clip_score"
    groups: int = 4
    steps: int = 11
    train_steps: int | None = None

    def __post_init__(self) -> None:
        if ":" not in self.reward and self.reward not in metrics:
            raise ValueError(f"reward names {self.reward!r}, which no metric alias names; the aliases are "
                             f"{sorted(metrics)}, or name a metric by its import path")

    def build(self, objective: FlowGRPOObjective | DiffusionNFTObjective) -> FlowRollout | NFTRollout:
        """The rollout over `objective`, scoring each sample with the metric's per-sample measure."""
        from dew.artifacts import ImageGrid
        from dew.eval.common import ImageMetric, metric_device
        from dew.objectives.rl.flow import FlowRollout
        from dew.objectives.rl.nft import DiffusionNFTObjective, NFTRollout

        metric = metrics[self.reward]()
        if not isinstance(metric, ImageMetric):
            raise ValueError(f"reward {self.reward!r} is a {type(metric).__name__}, and Flow-GRPO "
                             "scores each sample with an image metric's per-sample measure")

        def reward(images, batch):
            with metric_device():
                scores = np.asarray(metric.fn(ImageGrid(images), batch))
            return scores if metric.better == "higher" else -scores

        if isinstance(objective, DiffusionNFTObjective):
            trained = {} if self.train_steps is None else {"train_steps": self.train_steps}
            return NFTRollout(objective, reward, groups=self.groups, steps=self.steps, **trained)
        return FlowRollout(objective, reward, groups=self.groups, steps=self.steps,
                           train_steps=self.train_steps)


class TeacherArguments(TypedDict, total=False):
    """What a distillation objective takes of its teacher's run (`DiffusionRunConfig.teacher_run`)."""

    teacher_variables: Variables
    """The tree the teacher's run published, where the starting tree holds no teacher."""
    teacher: DiffusionObjective
    """Guidance distillation's teacher, its objective rebuilt from the run's record."""


@dataclasses.dataclass(frozen=True)
class DiffusionRunConfig(RunConfig):
    """A diffusion run's configuration: the shared run fields plus the diffusion objective's own settings."""


    model: ModelConfig = dataclasses.field(
        default_factory=lambda: ModelConfig(_unet()))
    preset: PresetSpec | None = dataclasses.field(default_factory=EDM)
    """The convention the model is trained and sampled with.

    None uses the one the `pretrained` pipeline's scheduler reads, which a preset
    may restate.
    """
    objective: ObjectiveConfig = dataclasses.field(default_factory=lambda: ObjectiveConfig(
        functools.partial(DiffusionObjective, solver=EulerAncestral())))
    """The objective and its arguments: the denoising loss (`diffusion`) with its
    EMA, condition dropout and validation sampling (its `ema_decay`,
    `guidance` and `steps` fields), or a loss of its own in its
    place, as `ObjectiveConfig(functools.partial(MeanFlowObjective, omega=2))`, or an `rcm` objective's
    with `--teacher-run runs/teacher`. Each objective refuses a preset or a
    guidance its loss cannot train or sample with.
    """
    text: TextCondition | None = dataclasses.field(default_factory=TextCondition)
    """The text condition, passed under its encoder's keyword (`ConditionEncoder.keyword`).

    None trains unconditionally, or on `audio`.
    """
    audio: AudioCondition | None = None
    """The audio condition, passed under its encoder's keyword in place of text.

    It needs `text` to be None and a chain of clips that hold their audio
    (`dew.data.presets.clips(sample_rate=)`).
    """
    autoencoder: PretrainedAutoencoder | None = None
    """The autoencoder for latent diffusion; None trains in pixel space."""
    pretrained: str | None = None
    """A published diffusion pipeline to fine-tune, or a saved diffusion run to start from.

    It is a Hub repo, `repo@revision` or a local directory in the diffusers layout,
    or a saved Dew run's directory, which loads as its own sampling task at the step
    `--source.step` selects (`load_diffusion_source`). The checkpoint decides the
    model, its text conditioning and its autoencoder, so `--model` holds only the
    precision settings and `text` and `autoencoder` stay unset.
    """
    teacher_run: str | None = None
    """The run directory a distillation's teacher trained in. Its published weights are the frozen
    teacher's (`teacher_variables=`), unless the starting tree holds the teacher; guidance distillation
    also rebuilds the teacher's objective from the run's record (`teacher=`). Only a distillation
    takes one."""
    rollout: Annotated[FlowRolloutConfig, tyro.conf.subcommand("rollout")] | None = None
    """The rollout a Flow-GRPO run trains on: its reward metric, group size, time points and trained
    transitions, `--rollout.reward clip_score --rollout.groups 4`. A Flow-GRPO run without one takes
    `FlowRolloutConfig()`, which its record then states; another objective trains on its data and
    takes none."""
    def __post_init__(self) -> None:
        super().__post_init__()
        if not issubclass(objectives[self.objective.name], DiffusionObjective):
            raise ValueError(f"the objective {self.objective.name} trains no diffusion model")
        from dew.objectives.rl.flow import FlowGRPOObjective
        from dew.objectives.rl.nft import DiffusionNFTObjective

        flow = issubclass(objectives[self.objective.name], (FlowGRPOObjective, DiffusionNFTObjective))
        if flow and self.rollout is None:
            object.__setattr__(self, "rollout", FlowRolloutConfig())
        if not flow and self.rollout is not None:
            raise ValueError(f"--rollout configures a flow RL run's rollout, and the objective "
                             f"{self.objective.name} trains on its data")

        if self.pretrained is not None:
            # The pipeline's own denoiser trains; the model flag it reads is its compute dtype (its
            # attention kernel the run's, `diagnostics.kernels`).
            scratch = ModelConfig(_unet())
            reads = ("dtype",)
            chosen = [name for name, named in (
                ("model", self.model.name != scratch.name or any(
                    self.model.fields.get(key) != scratch.fields.get(key)
                    for key in set(self.model.fields) | set(scratch.fields) if key not in reads)),
                ("text", self.text not in (None, TextCondition())),
                ("audio", self.audio is not None),
                ("autoencoder", self.autoencoder is not None)) if named]
            if chosen:
                raise ValueError(
                    f"{self.pretrained} decides the model, its text conditioning and its "
                    f"autoencoder; leave {', '.join(chosen)} unset")
            object.__setattr__(self, "text", None)
        elif self.preset is None:
            raise ValueError("preset None trains on the convention a pretrained pipeline's "
                             "scheduler reads; name a preset or --pretrained")
        if self.audio is not None and self.text is not None:
            raise ValueError(
                "the models take one context under textcontext, and this run names both "
                "text and audio; set text to None to condition on audio")
        if self.audio is not None and self.data is not None and "audio" not in record(
                self.chain().facts()["fields"], "the chain's fields"):
            raise ValueError("audio conditioning reads its clips' audio, and this chain's clips carry none "
                             "(dew.data.presets.clips(sample_rate=))")

    def derived_preset(self) -> Preset | None:
        """The run's preset as it builds its process, what it leaves to the run derived from the run as it
        stands, so an override of what it derives from (the images' size, `data.images.size`, or the
        autoencoder) derives it afresh, where the run records the preset as given: EDM's sigma draw the
        space's, pixels without an autoencoder and latents with one, and a Flow resolution shift's token
        count the data's images' (`ResolutionShift.at`). A regime, sigmas or token count the preset states
        wins, a model whose grid is not the 16-pixel one stating its own."""
        preset = self.preset
        # A regime or sigmas the preset states win.
        if isinstance(preset, EDM) and preset.regime is None and (
                preset.P_mean is None or preset.P_std is None):
            latent = self.autoencoder is not None or self.pretrained is not None
            return dataclasses.replace(preset, regime="latent" if latent else "pixel")
        shift = preset.resolution_shift if isinstance(preset, Flow) else None
        if isinstance(preset, Flow) and shift is not None and shift.tokens is None and self.data is not None:
            height, width = self.sample_field().shape[-3:-1]
            return dataclasses.replace(preset, resolution_shift=shift.at(height, width))
        return preset

    def sample_field(self) -> Field:
        """Return the batch field the model generates, at the resolution the data comes in
        (`Dataset.facts`): a clip's video, else an image. Raises ValueError for a chain of neither, or
        one whose size varies."""
        return media_field(self.chain(), "diffusion")

    def mask_field(self, sample: Field, wanted: Field, chain: Dataset | None = None,
                   name: str = "the chain") -> Field:
        """The batch field an inpainting pipeline reads its mask from (`wanted`, the pipeline's own): the
        chain's `wanted.key` (the run's data, or `chain`, a validation split `name`) at the samples' height
        and width, one channel, as `dew.data.images.RandomMask` draws one or a dataset's own column decodes
        one. A chain that carries none is refused, naming RandomMask: an inpainting pipeline paints the
        region its mask marks, and a plain image chain marks none."""
        fields = record((self.chain() if chain is None else chain).facts()["fields"], f"{name}'s fields")
        shape = fields.get(wanted.key)
        expected = (*sample.shape[:-1], 1)
        if shape is None:
            recipe = ("images(..., augment=RandomMask())" if chain is None else
                      "images(..., augment=RandomMask(), rejects=False), whose random steps draw by each "
                      "record's own index, which a dropped record would shift")
            raise ValueError(f"{self.pretrained} is an inpainting pipeline, which paints the region a mask "
                             f"marks in each image; {name} carries no {wanted.key!r} field: draw one per "
                             f"image with dew.data.images.RandomMask() ({recipe}), or decode a dataset's "
                             f"own into {wanted.key!r}")
        if not isinstance(shape, list | tuple) or tuple(shape) != expected:
            raise ValueError(f"{name}'s {wanted.key!r} field is {shape!r}, and an inpainting pipeline "
                             f"over {sample.key} of {sample.shape} reads a mask of {list(expected)}")
        return Field(wanted.key, expected)

    def model_fields(self, autoencoder: AutoEncoder | None) -> dict[str, Configured]:
        """Return the fields the run derives for the model, which `ModelConfig.build`
        takes over the model's `arguments`.

        These are the channels the model denoises when the architecture takes them
        as `output_channels`. The published families name theirs as their sources
        do, in `model.fields`. On the model those build, an `IntervalModel` embeds
        the duration under an interval process, and MeanFlow, whose loss
        differentiates in time, turns a `TimeScaled` model's time features at
        `SMOOTH_TIME_SCALE` unless `model.fields` names a scale.
        """
        fields: dict[str, Configured] = dict(self.numerics_fields())
        if "output_channels" in {field.name for field in dataclasses.fields(models[self.model.name])}:
            fields["output_channels"] = (self.sample_field().shape[-1] if autoencoder is None
                                         else autoencoder.latent_channels)
        model = self.model.build(**fields)
        if isinstance(model, IntervalModel) and (preset := self.derived_preset()) is not None:
            built = preset()
            fields["interval"] = isinstance(built, Process) and built.interval
        if (issubclass(objectives[self.objective.name], MeanFlowObjective) and isinstance(model, TimeScaled)
                and "time_scale" not in self.model.fields):
            fields["time_scale"] = SMOOTH_TIME_SCALE
        return fields

    @property
    def context(self) -> TextCondition | AudioCondition | None:
        """Return the condition the model reads, text or audio, if any."""
        return self.text if self.text is not None else self.audio

    def build(self, *, variables: Variables | None = None) -> DiffusionObjective:
        """Build the objective, with each component built around its parameters.

        Supplied variables are the authoritative saved snapshot. The encoders and the
        VAE read only configuration and tokenizer metadata, and use their subtrees of
        the supplied variables without loading source weights or casting storage.

        A `lora` goes on the denoiser that `pretrained` loads, or, from scratch, on a
        fresh draw of it from the run's key. The objective then trains the adapter's
        factors and any loss head of its own.
        """
        if self.lora is not None and variables is not None:
            raise ValueError("a --lora run's saved variables hold its factors, which "
                             "TextToImage.from_run binds through the run's own adapter record")
        objective = self._objective(variables)
        if self.lora is None or self.pretrained is not None:
            return objective
        # The objective's own init draws the denoiser beside its heads and
        # towers; the adapter freezes the denoiser's weights, and the heads
        # stay under `params` to train, beside their own `constants`. The
        # adapted denoiser takes the drawn one's place (`substitute`), and the
        # towers, the autoencoder and any frozen teacher stay as built.
        drawn, key = self.trainer.adapter_draw(
            lambda initialize, draw: initialize(draw), objective.initializer)
        adapter = self.lora.apply(objective.model, objective.model_variables(drawn), key=key)
        heads = {collection: {name: tree for name, tree in drawn[collection].items() if name in LOSS_HEADS}
                 for collection in ("params", "constants") if collection in drawn}
        objective.substitute((adapter.model, *(entry.module for entry in objective.program_key()[1:])))
        objective.variables = merge({**drawn, **adapter.variables}, heads)
        return objective

    def _objective(self, variables: Variables | None) -> DiffusionObjective:
        """The configured objective over `variables`."""
        mask = None
        own = None if self.pretrained is None else self.resumed_own()
        if self.pretrained is None:
            self.built_fresh()
            model, conditions, autoencoder = self._scratch(variables)
            sample, convention = self.sample_field(), None
        elif own is not None:
            from dew.inference.images import ImageSettings, TextToImage
            from dew.inference.tasks import saved_settings
            from dew.objectives.diffusion.end_to_end import TunedAutoEncoder
            from dew.training.memory import unclimbed

            # Resumed, the run trains the pipeline its own step declares (`TextToImage.from_saved`), as it
            # recorded it, its adapter among it, its denoiser at the remat the run configures (`unclimbed`),
            # over that step's shapes, which its restore fills: its source neither read nor exported (row
            # 15383). A REPA-E run trains the KL autoencoder its task serves through the tuned statistics
            # (`TunedAutoEncoder`), as its start trained it (row 15527); a run that started from a tuned run
            # trains over that run's tuned autoencoder, frozen, as it started.
            variables = own.shapes if variables is None else variables
            task = TextToImage.from_saved(own.run, variables=variables)
            task = dataclasses.replace(task, model=unclimbed(task.model))
            autoencoder = task.autoencoder
            # The step's own end-to-end tuning, which bound the wrapper (`from_saved`), not a parent's.
            tuned = saved_settings(own.run.record, ImageSettings).end_to_end is not None
            if tuned and isinstance(autoencoder, TunedAutoEncoder):
                autoencoder = autoencoder.autoencoder
            model, conditions = task, dict(task.inputs.conditions)
            sample, convention = task.inputs.sample, task.process
            mask = None if task.inputs.mask is None else self.mask_field(sample, task.inputs.mask)
        else:
            # A REPA-E run keeps its tuned autoencoder under `params`, where the pipeline's
            # metadata binds it at the pipeline's own `autoencoder`; the trained tree is kept whole.
            trained = variables
            source = self._source(None if variables is None else
                                  {**variables, "autoencoder": self._autoencoder_params(variables)})
            if self.lora is not None:
                # The adapter binds to the denoiser and the pipeline's
                # weights, so the objective trains its factors alone.
                source = source.adapt(self.lora, key=self.trainer.key)
            if source.inputs is None:
                raise ValueError(f"{self.pretrained} loads no diffusion inputs to train on")
            # The objective is built over the pipeline itself, which brings the sampling policy it
            # samples by (`DiffusionObjective`'s `model`); the run's own process, inputs and tree
            # stand over the pipeline's.
            model, conditions, autoencoder = source, dict(source.inputs.conditions), source.autoencoder
            variables, convention = source.variables if trained is None else trained, source.process
            # The data's geometry, in the autoencoder's own pixel channels:
            # Qwen-Image 2.1's are RGBA.
            sample = source.inputs.sample
            mask = None if source.inputs.mask is None else self.mask_field(sample, source.inputs.mask)
        inputs = InputSpec(sample=sample, conditions=conditions, mask=mask)
        objective = self.objective.build(model=model, process=self._process(convention), inputs=inputs,
                                         autoencoder=autoencoder, variables=variables,
                                         **self._teacher(variables))
        assert isinstance(objective, DiffusionObjective)
        return objective

    def _teacher(self, variables: Variables | None) -> TeacherArguments:
        """The teacher a distillation reads from `teacher_run`, its step the one its task loads by
        default (`SavedRun.pinned`): the model its run publishes (`SavedRun.variables`: the trained
        policy, not a reference its average holds), unless the starting tree holds the teacher
        (`TEACHER`), and for guidance distillation the teacher's objective over the run's own sampling
        task (`TextToImage.from_saved`: its model, adapters included, its process and its inputs) bound
        to the tree the student holds frozen (`teacher_weights`)."""
        from dew.inference.images import TextToImage
        from dew.inference.tasks import SavedRun

        if self.teacher_run is None:
            return {}
        kind = objectives[self.objective.name]
        if not issubclass(kind, FlowDistillationObjective | GuidanceDistillationObjective):
            raise ValueError(f"teacher_run names a distillation's teacher, and {self.objective.name} "
                             f"distills none")
        # A student that holds its teacher reads its run for guidance distillation's components alone.
        fresh = variables is None or TEACHER not in variables
        if not fresh and not issubclass(kind, GuidanceDistillationObjective):
            return {}
        run = SavedRun.pinned(self.teacher_run)
        # A run prepared for its shapes alone, an ahead compile's, reads none of the teacher's weights.
        published = None if not fresh else (run.stored if SOURCE_SHAPES.get() else run.variables)(ema=None)
        given: TeacherArguments = {} if published is None else {"teacher_variables": published}
        if issubclass(kind, GuidanceDistillationObjective):
            task = TextToImage.from_saved(run, variables=teacher_weights(variables, published, whole=True))
            given["teacher"] = DiffusionObjective(task.model, task.process, task.inputs,
                                                  autoencoder=task.autoencoder, ema_decay=None)
        return given

    def build_run(self) -> Prepared:
        """The objective `build` makes, with the run's Hub sources pinned
        (`pinned`), on its data, whose captions the objective's conditions
        tokenize. `val_metrics` score each validation, and Flow-GRPO samples
        the batches it trains on (`rollout`)."""
        from dew.objectives.rl.flow import FlowGRPOObjective
        from dew.objectives.rl.nft import DiffusionNFTObjective

        run = self
        objective = run.build()
        mask = objective.inputs.mask
        if mask is not None and run.validation is not None:
            # Each evaluation scores its splits through their masks, as the run trains through its own.
            splits = run.validation if isinstance(run.validation, Mapping) else {"validation": run.validation}
            for name, split in splits.items():
                run.mask_field(objective.inputs.sample, mask, split, f"the {name!r} split")
        # Compiled once: `train` reads the run's length and cadences off this loader and trains on it.
        dataset, held = run.compiled(objective.data(), run.chain(), run.validation)
        metrics = run.validation_metrics(validates=bool(held))
        rollout = None
        if isinstance(objective, (FlowGRPOObjective, DiffusionNFTObjective)) and run.rollout is not None:
            rollout = run.rollout.build(objective)
        return Prepared(run, objective, dataset, metrics=metrics, rollout=rollout, validation=held)

    def pinned(self) -> DiffusionRunConfig:
        """Return this run with its Hub sources pinned to the commits they resolve to now: an imported
        adapter's (`RunConfig.pinned`), `pretrained` and the alignment's encoder, so the record names
        the weights the run started from.
        """
        from dew.interop.sources import pinned_source

        objective = self.objective
        stated = objective.fields.get("alignment")
        if isinstance(stated, Mapping):
            # Held as its record (`ObjectiveConfig` holds records), read to pin its source.
            alignment = from_record(Alignment, stated)
            if alignment.source is not None:
                objective = objective.with_fields(
                    alignment=dataclasses.replace(alignment, source=pinned_source(alignment.source)))
        if self.pretrained is not None and (resumed := self.resumed_run()) is not None:
            # A resume's source pinned as its record names it, its source read nowhere.
            return dataclasses.replace(super().pinned(), objective=objective).pinned_as_resumed(
                resumed, "source.step", "pretrained")
        pretrained = None if self.pretrained is None else pinned_source(self.pretrained)
        return dataclasses.replace(super().pinned().with_pinned_run(self.pretrained), objective=objective,
                                   pretrained=pretrained)

    def _scratch(self, variables: Variables | None):
        """The registry's model, the run's text or audio condition and its
        autoencoder."""
        autoencoder = (None if self.autoencoder is None else self.autoencoder.build(
            params=None if variables is None else self._autoencoder_params(variables)))
        conditions = {}
        if self.context is not None:
            keyword = encoders[self.context.encoder].keyword
            params = None if variables is None else variables["encoders"][keyword]
            if self.text is not None:
                conditions[keyword] = self.text.build(params=params, dtype=self._compute)
            else:
                assert self.audio is not None
                seconds = number(self.chain().facts().get("audio_seconds"), "the clips' audio_seconds")
                conditions[keyword] = self.audio.build(seconds, params=params, dtype=self._compute)
        model = self.model.build(**self.model_fields(autoencoder))
        return model, conditions, autoencoder

    def _autoencoder_params(self, variables: Variables) -> Variables:
        """The autoencoder's weights in a saved tree: frozen beside the
        model, or trained under `params` when REPA-E tuned it."""
        if self.objective.fields.get("end_to_end") is not None:
            return variables["params"][AUTOENCODER]
        return variables["autoencoder"]

    @property
    def _compute(self) -> DtypeName | None:
        """The compute dtype the model's record names, which the text and audio encoders compute in
        too; None where it names none, each encoder its own, as its data plan records it (its
        tokenizer's identity holds its dtype)."""
        held = self.model.fields.get("dtype")
        return None if held is None else dtype_name(resolve_dtype(held))

    def _source(self, variables: Variables | None):
        """The `pretrained` pipeline, or saved run's task, at the data's resolution: its own
        weights, or `variables` bound over its metadata."""
        from dew.interop.pretrained import load_diffusion_source
        from dew.interop.sources import SourceReference

        assert self.pretrained is not None
        reference = SourceReference.parse(self.pretrained)
        # An adapter keeps the pipeline's weights as they are: they load where the start keeps them. A
        # resumed run reads their shapes alone, which its checkpoint's restore fills (`source_placement`).
        keywords = self.source_keywords(frozen=self.lora is not None)
        return load_diffusion_source(
            reference.name, revision=reference.revision,
            dtype=dtype_name(jax.numpy.dtype(self.compute_dtype())), param_dtype=keywords["param_dtype"],
            size=self.sample_field().shape[:-1],
            variables=variables, mesh=keywords.get("mesh"), layout=keywords.get("layout"),
            weights=keywords.get("weights", True), **self.source.keywords())

    def _process(self, convention: Process | None) -> Process:
        """The preset's process, which must be of the kind the pretrained
        pipeline's scheduler reads: the same schedule family and the same
        prediction. None is that scheduler's own."""
        if self.preset is None:
            assert convention is not None
            return convention
        preset = self.derived_preset()
        assert preset is not None
        process = build_process(preset)
        if convention is not None and (
                type(process.schedule) is not type(convention.schedule)
                or type(process.prediction) is not type(convention.prediction)):
            raise ValueError(
                f"{self.pretrained}'s scheduler reads {type(convention.schedule).__name__} with "
                f"{type(convention.prediction).__name__}, and preset "
                f"{type(self.preset).__name__} is "
                f"{type(process.schedule).__name__} with {type(process.prediction).__name__}; "
                "name a preset of its kind, or none for the scheduler's own")
        return process

    def default_metrics(self, *, validates: bool) -> tuple[MetricConfig, ...]:
        """CLIP for an image run whose data `validates`, and nothing otherwise."""
        from dew.eval.images import CLIPDistance

        return ((MetricConfig(functools.partial(CLIPDistance)),)
                if validates and len(self.sample_field().shape) != 4 else ())

    def metric(self, config: MetricConfig) -> Metric:
        """`config` built, loading its own weights: a video run scores a `VideoGrid` against its `video`
        field, which a PSNR or SSIM that states no field of its own reads there, and an image-only
        metric raises a ValueError naming it here, before the trainer starts."""
        from dew.artifacts import ImageGrid, VideoGrid

        video = len(self.sample_field().shape) == 4
        member = metrics[config.name]
        if video and member in (metrics["fid"], metrics["clip"], metrics["clip_score"]):
            raise ValueError(
                f"metric {config.name!r} reads an ImageGrid and this run samples video; "
                "validate a video run with psnr or ssim")
        grids = member in (metrics["psnr"], metrics["ssim"])
        return config.build(**({"field": "video" if video else "image",
                                "reads": VideoGrid if video else ImageGrid} if grids else {}))

if not TYPE_CHECKING:
    PresetSpec = presets.union


__all__ = ["DiffusionRunConfig", "FlowRolloutConfig"]
