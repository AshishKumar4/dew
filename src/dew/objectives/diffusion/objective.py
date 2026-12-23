"""The denoising diffusion objective.

Sample a noise level, corrupt, predict, weight. The convention (schedule,
parameterization, weighting) is the `Process`; the sample field and the
conditions are the `InputSpec`; every draw comes from the step's key. The
frozen encoders' weights live in the tree's `encoders` collection, so they
reach the compiled step as arguments and the optimizer never sees them. The
unconditional branch is a pure function of those frozen weights and a fixed
prompt, so the objective encodes it once, on first use, and the step reads
that: the tower runs over the batch and nothing else, once a step.

Evaluation samples one image per validation row from its conditions, with the
averaged weights when the run keeps them, through the same `sample` inference
uses; the preview hook limits itself to the display count.
"""

from __future__ import annotations

import json
import math
from abc import abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

from dew._coordination import agreed
from dew.artifacts import ImageGrid, VideoGrid
from dew.batch import FROZEN, Batch, Variables, dicts, merge, thaw, unboxed, under
from dew.collective import collective_host
from dew.diffusion.presets import Preset, build_process
from dew.diffusion.process import Process, aligned_conditions
from dew.diffusion.schedules import FlowMatchingScheduler, expand
from dew.diffusion.schedules.source import SourceGrid
from dew.diffusion.transforms import FlowMatchPredictionTransform, broadcast_rates
from dew.inference.images import ImageSettings, TextToImage
from dew.inputs import InputSpec, encode_conditions, unit_range
from dew.inputs.condition import ConditionEncoder
from dew.lora import unadapted
from dew.mesh import mesh_axes
from dew.nn.autoencoders import AutoEncoder
from dew.nn.autoencoders.kl import posterior_latent
from dew.nn.flops import ConditionWork, MissingFlopsCount
from dew.nn.inputs import DenoisingCondition
from dew.nn.kernels.options import collected
from dew.nn.mp import Uncertainty
from dew.nn.programs import on_host
from dew.nn.protocols import (
    REFINEMENT,
    CountedCondition,
    CountedConditionedSpatial,
    CountedConditionLayout,
    CountedImages,
    CountedMultimodal,
    CountedSequences,
    CountedSpatial,
    CountedVideo,
    RequiresText,
)
from dew.nn.sharding import LogicalAxes, drawn_axes, explicit_spec
from dew.objectives.base import (
    OMITTED,
    TEACHER,
    Aux,
    EMASpec,
    Objective,
    Omitted,
    Pooled,
    ProgramModule,
    Ratio,
    Step,
    TracedSetting,
    model_rngs,
)
from dew.objectives.diffusion.alignment import ALIGNMENT, REPRESENTATION, Alignment
from dew.objectives.diffusion.end_to_end import AUTOENCODER, LATENT_STATS, PERCEPTUAL, EndToEnd
from dew.objectives.refinement import (
    QueriesSites,
    Query,
    RefinementLoss,
    estimate,
    query_rngs,
    rows_refined,
    walks,
)
from dew.sampling.guidance import CFG, Guidance
from dew.sampling.solvers import DDIM, Consistency, Solver
from dew.sampling.walks import sampling_modules, walk_and_decode

if TYPE_CHECKING:
    from dew.data.pipeline import ObjectiveData
    from dew.inference.tasks import Processor

# Samples a validation batch draws, conditioned or not.
VALIDATION_SAMPLES = 4

UNCERTAINTY = "loss_uncertainty"
"""Where the learned loss weighting's head lives in the `params` and
`constants` collections, beside the model's own modules."""


FAKE_SCORE = "fake_score"
"""Where rCM's fake score network lives in `params` and `constants`."""

DISCRIMINATOR = "discriminator"
"""Where an adversarial objective's discriminator heads live in `params`."""

SPECTRAL = "spectral"
"""The collection of an adversarial objective's spectral-norm vectors."""

LOSS_HEADS = (UNCERTAINTY, ALIGNMENT, AUTOENCODER, FAKE_SCORE, DISCRIMINATOR)
"""What trains beside the model under `params` and the model never reads."""


def _own_loss(name: str, kwargs: dict) -> None:
    """Refuse the denoising loss's extras, which an objective with its own
    loss would leave unused, and a guidance: its model samples unguided, the
    few steps it learns or the guidance it was trained with standing in."""
    unused = sorted(key for key in ("uncertainty", "alignment", "end_to_end", "guidance")
                    if kwargs.get(key) is not None)
    if unused:
        raise ValueError(f"{name} trains on its own loss and samples unguided, which reads none of {unused}")
    kwargs["guidance"] = None


def teacher_weights(variables: Variables | None, given: Variables | None, *,
                    whole: bool = False) -> Variables:
    """A distillation's frozen teacher: the starting tree's `TEACHER` when it
    holds one, as a saved student's does; else the teacher's tree `given`, as
    a run config reads it from the teacher's run (`DiffusionRunConfig.teacher_run`);
    else the model the starting tree holds, which the student then starts as.
    The model's own collections alone (`model_part`) unless `whole`."""
    if variables is not None and TEACHER in variables:
        return variables[TEACHER]
    if given is not None:
        tree = given
    elif variables is not None and "params" in variables:
        tree = variables
    else:
        raise ValueError(f"the teacher's weights come from the starting tree's {TEACHER!r}, the teacher's "
                         f"tree (teacher_variables=) or the model the starting tree holds, and none is given")
    return thaw(tree) if whole else model_part(tree)


def without_loss_heads(variables: Variables) -> Variables:
    """`variables` without what the model never reads: the uncertainty head,
    the alignment projector, the frozen representation encoder, an
    autoencoder trained end to end with its latent statistics, perceptual
    network and discriminator, a fake score and a teacher."""
    return {name: ({key: value for key, value in tree.items() if key not in LOSS_HEADS}
                   if name in ("params", "constants") else tree)
            for name, tree in variables.items()
            if name not in (REPRESENTATION, LATENT_STATS, PERCEPTUAL, TEACHER, SPECTRAL)}


def model_part(tree: Variables) -> Variables:
    """The model's own collections of `tree`, a frozen split merged back: the
    frozen towers and the loss's own heads left out."""
    return without_loss_heads({name: value for name, value in thaw(tree).items()
                                if name not in ("encoders", "autoencoder")})


def sampling_grid(process: Process, steps: int, grid: SourceGrid | None = None) -> tuple[Process, jax.Array]:
    """The process and the concrete descending times `steps` steps sample on: a loaded pipeline's
    own (`grid`, `SourceTask.grid`), else `process`'s grid."""
    with on_host():
        return (process, process.times(steps)) if grid is None else grid(steps)


def check_solver(process, solver, steps: int, grid: SourceGrid | None = None) -> None:
    """Trace a solver's start and step on the objective's actual sampling grid (`sampling_grid`), by their
    shapes alone, the grid read on the host: an objective made runs no program on the default device, so
    one made where that device runs none (a GPU tier's prepare, over compile-only GPUs) is made as anywhere
    (a MeanFlow arm's eager zeros and slice of the grid would compile for a compile-only GPU, which JAX
    cannot run)."""
    if isinstance(solver, str):
        raise TypeError(f"solver={solver!r} names a solver; pass the solver itself, as Euler()")
    x = jax.ShapeDtypeStruct((1, 1), jnp.float32)
    process, times = sampling_grid(process, steps, grid)
    state = jax.eval_shape(lambda x: solver.init(x, times, process, key=jax.random.PRNGKey(0)), x)
    if times.shape[0] < 2:
        return
    with on_host():
        t, t_next = times[:1], times[1:2]
    key = jax.ShapeDtypeStruct((2,), jnp.uint32)
    jax.eval_shape(
        lambda x, key, state: solver.step(x, t, t_next, x, x, state, key, process,
                                           lambda x_t, t_: (x_t, x_t)),
        x, key, state)


def _check_end_to_end(end_to_end: EndToEnd | None, alignment: Alignment | None,
                      autoencoder: AutoEncoder | None, inputs: InputSpec) -> None:
    """Refuse an end-to-end tuning the objective cannot train, and masked-image inputs without the
    autoencoder that encodes them."""
    if end_to_end is not None:
        if alignment is None or autoencoder is None or inputs.mask is not None:
            raise ValueError("end-to-end tuning trains a KL autoencoder through REPA's loss; it "
                             "needs `alignment`, a KL autoencoder and no masked-image input")
        # An autoencoder without the posterior the step trains through refuses it by name.
        jax.eval_shape(autoencoder.moments, autoencoder.params, jnp.zeros((1, *inputs.sample.shape)))
    if inputs.mask is not None and autoencoder is None:
        raise ValueError("Masked-image conditioning requires an autoencoder")


class TunedLatents(NamedTuple):
    """An end-to-end step's latents: the autoencoder's raw draw, the
    normalized samples and the running statistics after the pass,
    the autoencoder's regularizer, the discriminator's hinge
    loss, and their terms."""

    raw: jax.Array
    samples: jax.Array
    statistics: Variables
    regularizer: jax.Array
    hinge: jax.Array
    terms: dict[str, Pooled]


_DEFAULT_SOLVER = DDIM()
_DEFAULT_GUIDANCE = CFG(3.0)
_DEFAULT_STEPS = 200
_CONSISTENCY = Consistency()


@runtime_checkable
class PipelineSource(Protocol):
    """A loaded diffusion pipeline a `DiffusionObjective` can train in place
    of a bare denoiser: its denoiser `model`, starting `variables`, `process`,
    `inputs` and `autoencoder`, and how it samples, its `solver`, `steps`,
    `guidance` and `grid`. `dew.interop.PretrainedPipeline` is one, and a
    sampling task (`TextToImage`, a saved run's) is another; the protocol keeps
    `dew.objectives` from importing `dew.interop`."""

    @property
    def model(self) -> nn.Module: ...

    @property
    def variables(self) -> Variables: ...

    @property
    def process(self) -> Process: ...

    @property
    def inputs(self) -> InputSpec: ...

    @property
    def autoencoder(self) -> AutoEncoder | None: ...

    @property
    def solver(self) -> Solver: ...

    @property
    def steps(self) -> int: ...

    @property
    def guidance(self) -> Guidance | None: ...

    @property
    def grid(self) -> SourceGrid | None: ...

    @property
    def grid_process(self) -> bool:
        """Whether `process` is `grid`'s own training process at the grid's tokens: a published
        pipeline's, as it assembles it at its size, and a saved run's where its record says so
        (`DiffusionObjective.grid_process`)."""
        ...


def _trains_its_grid(source: PipelineSource, process, grid) -> bool:
    """Whether an objective over `source` given `process` and `grid` trains its process over its grid
    (`DiffusionObjective.grid_process`): each the source's own object, None or omitted where the source
    supplies it, and the source's process its grid's."""
    return (source.grid_process and (process is None or process is source.process)
            and (grid is OMITTED or grid is source.grid))


def _averaged(decay: float | optax.Schedule | None) -> EMASpec | None:
    """A diffusion objective's average of its parameters at `decay`, a constant one stating itself
    (`EMASpec.stated`), so the trace keys by it (row 6297); a schedule, a function, states none."""
    if decay is None:
        return None
    if callable(decay):
        return EMASpec(decay=decay, select=under("params"))
    return EMASpec(decay=optax.constant_schedule(decay), select=under("params"),
                   stated=("constant", decay, "params"))


def _keyed_inputs(inputs: InputSpec) -> TracedSetting:
    """`inputs` as a trace key states it (`DiffusionObjective.traced_by`): its sample, its mask and each
    condition's field and unconditional datum by value, its encoder by its class and record
    (`_encoder_value`), its weights the step's arguments."""
    return (inputs.sample, inputs.mask,
            tuple(sorted((name, condition.field, condition.unconditional, _encoder_value(condition.encoder))
                         for name, condition in inputs.conditions.items())))


def _encoder_value(encoder: ConditionEncoder) -> tuple[str, str]:
    """`encoder` as a trace key states it: its class and the record a run keeps of it (`recorded_fields`).
    Its parameters are the step's arguments (the state's `encoders`, `encode_conditions`), which the held
    trees' shapes key, so no digest of them is part of the key (row 9692: one host-copied and hashed every
    encoder's weights each fit, and a non-addressable shard of a multi-process run's raised)."""
    return (f"{type(encoder).__module__}.{type(encoder).__qualname__}",
            json.dumps(encoder.recorded_fields(), sort_keys=True, default=repr))


class DiffusionObjective(Objective[Ratio]):
    """Trains a denoising diffusion model: draw a noise level, corrupt, predict, and weight the loss."""

    untraced: ClassVar[Mapping[str, str]] = {
        "_grid": "derived from `_inputs`' sample shape, which the key holds"}

    saved_task = TextToImage
    settings = ImageSettings
    # A pipeline's own sampling policy, else DDIM, CFG(3.0) and `_DEFAULT_STEPS`.
    resolved = ("solver", "guidance", "steps")

    counts_tokens = False

    grid_process: bool
    """Whether it trains its pipeline's own process over its grid, read once as it is built: the source's
    process and grid objects themselves (each None or omitted, or the source's own given back, as a run
    naming no preset passes its process) where its process is its grid's (`PipelineSource.grid_process`).
    A process or grid given over the source's, even an equal one, is the run's own, its process kept as
    it is at another size (`dew.interop.pipeline_assembly.bound_at_size`)."""

    def data(self, tokenizer=None) -> ObjectiveData:
        """Each batch's captions tokenized for the conditions, on the host, as
        the step reads them, and kept beside as host strings, which a metric
        or a reward reads with its own tokenizer (`dew.eval.images.CLIPScore`),
        under `CAPTIONS`; and the fields other conditions read (a clip's sound)
        encoded."""
        from dew.data.images import CAPTIONS, EncodeCaptions, EncodeFields
        from dew.data.pipeline import ObjectiveData

        conditions = self.inputs.conditions.values()
        steps = (EncodeCaptions(self.inputs.tokenize if conditions else None, keep=CAPTIONS),
                 *((EncodeFields(self.inputs.encode_fields),)
                   if any(not condition.encoder.reads_captions for condition in conditions) else ()))
        return ObjectiveData(train_batch=steps, evaluate_batch=steps)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """The denoiser's real patch-token lengths from the objective's latent shape."""
        rows = np.shape(batch[self.inputs.sample.key])[0]
        if isinstance(self.model, CountedVideo):
            frames, patches = self.model.video_lengths(self.latent_shape, rows)
            return frames * patches
        if not isinstance(self.model, CountedImages | CountedSequences | CountedMultimodal):
            raise MissingFlopsCount(f"{type(self.model).__name__} has no declared image_lengths geometry")
        return self.model.image_lengths(self.latent_shape, rows)

    def model_flops(self, model, batch: Batch) -> float:
        """Assemble the denoiser's patch/time/text projections and its layers."""
        denoiser, encoder = self._forward_flops(model, batch)
        return denoiser + encoder

    def training_flops(self, model, batch: Batch) -> float:
        """The denoiser trains, and the refinement term's one query where the objective states one
        (`refinement`); the frozen condition encoder executes only forward."""
        denoiser, encoder = self._forward_flops(model, batch)
        return 3 * denoiser + encoder + self._query_flops(model, batch)

    def _query_flops(self, model, batch: Batch) -> float:
        """The refinement term's query's forward work (`refinement`), none without the term: a spatial
        U-Net's query of each looped site at its level's tokens, a transformer's over its patch tokens."""
        if self.refinement is None:
            return 0.0
        model = self.model if model is None else model
        rows, context, work, _ = self._geometry(model, batch)
        if isinstance(model, QueriesSites):
            given = {"context_lengths": context, "text_features": None if work is None else work.features}
            once = model.refined_flops(self.latent_shape, rows, **given)
            if self.refinement.target_passes is None:
                return (3 + self.refinement.extra_target_passes) * once
            return 2 * once + model.refined_flops(self.latent_shape, rows, **given,
                                                  target_passes=self.refinement.target_passes)
        return self.refinement.work(model, model.image_lengths(self.latent_shape, rows))

    def _forward_flops(self, model, batch: Batch) -> tuple[float, float]:
        model = self.model if model is None else model
        rows, context, work, encoded = self._geometry(model, batch)
        features = None if work is None else work.features
        if isinstance(model, CountedConditionedSpatial) and work is not None:
            return model.conditioned_spatial_flops(self.latent_shape, rows, work), encoded
        if isinstance(model, CountedSpatial):
            return model.spatial_flops(self.latent_shape, rows, context, features), encoded
        if isinstance(model, CountedVideo):
            frames, patches = model.video_lengths(self.latent_shape, rows)
            return model.spatiotemporal_flops(frames, patches, self.latent_shape[-1], features), encoded
        if isinstance(model, CountedMultimodal):
            lengths = model.image_lengths(self.latent_shape, rows)
            return model.multimodal_flops(lengths, np.zeros(lengths.shape, np.int64)
                                          if context is None else context,
                                          self.latent_shape[-1], features or 0), encoded
        if isinstance(model, CountedSequences):
            if context is None or work is None or features is None:
                raise MissingFlopsCount(f"{type(model).__name__} needs real text context lengths")
            lengths = model.image_lengths(self.latent_shape, rows)
            return model.multisequence_flops(lengths, context, input_channels=self.latent_shape[-1],
                                             text_features=features,
                                             pooled_features=work.pooled_features), encoded
        if not isinstance(model, CountedImages):
            raise MissingFlopsCount(f"{type(model).__name__} has no declared image_flops geometry")
        return model.image_flops(model.image_lengths(self.latent_shape, rows),
                                  self.latent_shape[-1], features), encoded

    def _geometry(self, model, batch: Batch) -> tuple[int, np.ndarray | None, ConditionWork | None, float]:
        """The batch's rows, its condition's context lengths and work where it reads one, and that work's
        forward FLOPs: what the denoiser's count (`_forward_flops`) and the refinement query's
        (`_query_flops`) read; refused where no count is declared."""
        if type(self) is not DiffusionObjective or self.alignment is not None or self.end_to_end is not None:
            raise MissingFlopsCount(f"{type(self).__name__} needs counts for its "
                                    "additional forwards and heads")
        if self.autoencoder is not None or self.uncertainty is not None:
            raise MissingFlopsCount("DiffusionObjective needs auxiliary autoencoder/uncertainty work")
        if len(self.inputs.conditions) > 1:
            raise MissingFlopsCount("DiffusionObjective needs the composition "
                                    "of multiple condition geometries")
        if isinstance(model, RequiresText) and not self.inputs.conditions:
            raise MissingFlopsCount(f"{type(model).__name__} needs real text context lengths")
        # One condition at most (above): its encoder's work, once, where it is counted, its forward FLOPs
        # those of the conditions it read, before any is dropped.
        condition = next(iter(self.inputs.conditions.values()), None)
        work, context, encoded = None, None, 0
        if condition is not None:
            encoder = condition.encoder
            if not isinstance(encoder, CountedCondition):
                raise MissingFlopsCount(f"{type(encoder).__name__} has no conditioning_flops(tokens)")
            work = encoder.conditioning_flops(batch[condition.field])
            encoded = work.flops
            if not isinstance(model, CountedConditionLayout):
                raise MissingFlopsCount(f"{type(model).__name__} has no condition_lengths layout declaration")
            context = model.condition_lengths(work.lengths, work.spans)
            if self.unconditional_prob:
                blank = encoder.conditioning_flops(encoder.tokenize([condition.unconditional]))
                dropped = replace(work, lengths=np.broadcast_to(blank.lengths, work.lengths.shape))
                blank_context = model.condition_lengths(dropped.lengths, dropped.spans)
                if self.unconditional_prob == 1:
                    work, context = dropped, blank_context
                elif np.any(context != blank_context):
                    raise MissingFlopsCount("DiffusionObjective needs post-dropout context lengths; "
                                            "the host count does not know the conditioning-dropout draw")
        return np.shape(batch[self.inputs.sample.key])[0], context, work, encoded

    def traced_by(self, settings: TracedSetting) -> Hashable | None:
        """`Objective.traced_by` with its inputs (`_inputs`) keyed as its loss reads them (`_keyed_inputs`):
        each condition's encoder by the object itself, whose parameters its encoding closes over (row
        6297: an encoder's arrays stated no value, and no key was kept)."""
        match settings:
            case {"_inputs": InputSpec() as inputs}:
                settings = {**settings, "_inputs": _keyed_inputs(inputs)}
        return super().traced_by(settings)

    @property
    def inputs(self) -> InputSpec:
        if self._inputs is None:
            raise ValueError("a diffusion objective requires an InputSpec")
        return self._inputs

    @inputs.setter
    def inputs(self, inputs: InputSpec | None) -> None:
        self._inputs = inputs

    def __init__(
        self,
        model: nn.Module | PipelineSource,
        process: Process | Preset | None = None,
        inputs: InputSpec | None = None,
        *,
        autoencoder: AutoEncoder | None | Omitted = OMITTED,
        unconditional_prob: float = 0.12,
        ema_decay: float | optax.Schedule | None = 0.999,
        solver: Solver = _DEFAULT_SOLVER,
        guidance: Guidance | None = _DEFAULT_GUIDANCE,
        steps: int | None = None,
        variables: Variables | None | Omitted = OMITTED,
        uncertainty: int | None = None,
        alignment: Alignment | None = None,
        end_to_end: EndToEnd | None = None,
        grid: SourceGrid | None | Omitted = OMITTED,
        refinement: RefinementLoss | None = None,
    ):
        """Build a denoising objective over `model` for the `inputs` field.

        `process` is a preset or a custom `Process`; a preset is built once here.
        `solver`, `guidance` and `steps` set how evaluation samples, by default DDIM,
        `CFG(3.0)` and 200 steps. `guidance` None samples the plain conditional
        prediction.

        `variables` is the tree training starts from. It is the denoiser's variables
        next to its frozen towers (`encoders`, `autoencoder`), as a loaded pipeline
        holds them, or an adapter's split of them. A split tree is kept as given, so
        the optimizer updates only what is in `params`. None draws the denoiser and
        uses the towers as built.

        `model` may be a loaded pipeline instead of the denoiser
        (`DiffusionObjective(flux)`), or a saved run's sampling task
        (`TextToImage.from_run`, `PipelineSource`). The pipeline then supplies the denoiser,
        `variables`, `process`, `inputs`, `autoencoder` and its own sampling policy,
        and any of them passed here overrides the pipeline's, an explicit None
        included (`autoencoder=None` trains in pixel space, `variables=None` draws
        the denoiser). Evaluation and the published task sample on the pipeline's
        own grid and end as its solver does (`PipelineSource.grid`), whatever process
        trains. `grid` names that grid for a denoiser built apart from its
        pipeline, as a run config builds one; None samples on the process's own
        times with a closing denoise. The pipeline's text encoder trains nothing but encodes every
        caption, so a pipeline loaded without it is refused.

        `ema_decay` is the EMA's decay, either a number or a schedule over the number
        of updates so far, such as EDM2's power EMA
        (`dew.averaging.power_decay`). None keeps no EMA.

        `uncertainty` learns EDM2's loss weighting (equation 21 of Karras et al.
        2024). It adds a head u of the model time, `dew.nn.mp.Uncertainty` with this
        many Fourier channels, and replaces the loss w ||D - y||^2 with
        w / e^u ||D - y||^2 + u, halved as Dew's L2 loss is. The loss is smallest
        when u is the log of the weighted error each noise level leaves, so every
        level contributes about equally. The head trains next to the model under
        `params`, as `UNCERTAINTY`, and a published task drops it. None keeps the
        preset's fixed weighting.

        `alignment` adds REPA's or iREPA's representation alignment (`Alignment`)
        between the model's hidden tokens at one layer and a frozen encoder's
        features of the clean sample. Its projector trains under `params` as
        `ALIGNMENT`, the encoder's weights stay frozen under `REPRESENTATION`, taken
        from `variables` when it holds them and from the alignment's source
        otherwise, and a published task drops both.

        `end_to_end` trains the autoencoder together with the model, as REPA-E does
        (`EndToEnd`). It needs `alignment` and a KL autoencoder. The autoencoder's
        weights then train under `params` as `AUTOENCODER`, and a batch norm
        normalizes its latents, with the running statistics in the `LATENT_STATS`
        collection. A published task includes the tuned autoencoder, with those
        statistics as its latent normalization.
        """
        grid_process = isinstance(model, PipelineSource) and _trains_its_grid(model, process, grid)
        if isinstance(model, PipelineSource):
            source = model
            model = source.model
            process = source.process if process is None else process
            inputs = source.inputs if inputs is None else inputs
            autoencoder = source.autoencoder if autoencoder is OMITTED else autoencoder
            variables = source.variables if variables is OMITTED else variables
            solver = source.solver if solver is _DEFAULT_SOLVER else solver
            guidance = source.guidance if guidance is _DEFAULT_GUIDANCE else guidance
            steps = source.steps if steps is None else steps
            grid = source.grid if grid is OMITTED else grid
            held = source.variables.get("encoders", {})
            if any(keyword not in held for keyword in inputs.conditions):
                raise ValueError("this pipeline was loaded without its text encoder (text=False), and "
                                 "training encodes its captions; load it with its text encoder")
        grid = None if grid is OMITTED else grid
        if process is None or inputs is None:
            raise ValueError("a denoiser needs its `process` and `inputs`; a loaded pipeline carries both")
        if isinstance(model, RequiresText) and model.text_keyword not in inputs.conditions:
            raise ValueError(f"{type(model).__name__} reads text as {model.text_keyword!r} on every call and "
                             f"cannot run unconditionally; its inputs give {sorted(inputs.conditions)}")
        autoencoder = None if autoencoder is OMITTED else autoencoder
        variables = None if variables is OMITTED else variables
        steps = _DEFAULT_STEPS if steps is None else steps
        self.model = model
        self.process = build_process(process)
        self.inputs = inputs
        self.autoencoder = autoencoder
        # A held tree enters plain: a draw's boxes (`nn.with_logical_partitioning`) are its table's.
        self.variables = dicts(unboxed(variables))
        self.uncertainty = None if uncertainty is None else Uncertainty(uncertainty)
        self.refinement = refinement.require_scores() if refinement is not None else None
        _check_end_to_end(end_to_end, alignment, autoencoder, inputs)
        check_solver(self.process, solver, steps, grid)
        # Refusals come first: resolving the alignment's encoder may download its weights.
        self.alignment, self.representation = (None, None) if alignment is None else alignment.network(
            None if variables is None else variables.get(REPRESENTATION))
        self.end_to_end = end_to_end
        self.unconditional_prob = unconditional_prob
        self.solver = solver
        self.guidance = guidance
        self.steps = steps
        self.grid = grid
        self.grid_process = grid_process
        self.ema = _averaged(ema_decay)
        self._grid = VideoGrid if len(inputs.sample.shape) == 4 else ImageGrid

    @property
    def final_denoise(self) -> bool:
        """Whether a sample ends on a closing denoise: on the process's own times, and not on a
        pipeline's grid, whose solver ends the walk itself (`PretrainedPipeline.text_to_image`)."""
        return self.grid is None

    @property
    def _sample(self):
        return self.program('sample', self._sample_impl, static_argnames=("count",),
                            holds=tuple(held for held in (self.guidance, self.autoencoder)
                                        if held is not None),
                            modules=sampling_modules(self.model, self.guidance, self.autoencoder))

    def task_settings(self) -> ImageSettings:
        """The process, input encoders, autoencoder and sampling convention."""
        from dew.registry import to_record
        return ImageSettings(self.process, to_record(self.inputs, InputSpec),
                             None if self.autoencoder is None else to_record(self.autoencoder, AutoEncoder),
                             self.solver, self.guidance, self.steps,
                             # A tuned autoencoder's weights and statistics sit in the run's own tree.
                             None if self.end_to_end is None else to_record(self.end_to_end, EndToEnd),
                             grid=None if self.grid is None else to_record(self.grid, SourceGrid),
                             grid_process=self.grid_process)

    def build_task(self, variables: Variables, *,
                   processor: Processor | None | Omitted = OMITTED) -> TextToImage:
        """Return the model over `variables`' published weights as a `TextToImage` task.

        The task samples the same way this objective's evaluation does. Its
        conditions are encoded by the run's own towers, so it takes no processor.
        """
        from dew.inference.images import TextToImage

        if processor is not OMITTED:
            raise TypeError("a text-to-image task encodes its conditions with the run's own towers, "
                            "so it takes no processor")
        return TextToImage.from_objective(self, thaw(variables))

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """The per-example shape the model denoises.

        That is the sample field's shape, or its latent's shape when an autoencoder
        sits in front of the model.
        """
        shape = self.inputs.sample.shape
        return shape if self.autoencoder is None else self.autoencoder.latent_shape(shape)

    def encoder_params(self) -> dict:
        if self.variables is not None and "encoders" in self.variables:
            return dict(self.variables["encoders"])
        return {keyword: condition.encoder.params
                for keyword, condition in self.inputs.conditions.items()}

    def encode(self, encoders, tokens: dict | None = None) -> dict:
        """Encode the conditions with the given parameters.

        A condition whose tokens are omitted uses its configured unconditional input.
        """
        if tokens is None:
            tokens = {keyword: condition.encoder.tokenize([condition.unconditional])
                      for keyword, condition in self.inputs.conditions.items()}
        return encode_conditions(self.inputs.encoders, encoders, tokens, path="DiffusionObjective.encode")

    def blank_conditions(self, params, like: dict) -> dict:
        """The configured unconditional conditions, encoded by `params`' own towers and cast to the
        conditional branch's dtypes in `like`: the one function a task over these weights encodes
        its blank with too, so a step and the task read the same branch."""
        return jax.tree.map(lambda blank, value: blank.astype(value.dtype),
                            self.encode(params["encoders"]), like)

    def held_variables(self, *, beside: Variables | None = None) -> Variables:
        """Return every array `init` starts from instead of drawing: the starting tree, or the frozen towers.

        A text tower and a VAE are released weights of hundreds of megabytes, which a
        trace without arguments would compile into the state executable as
        constants. The loss's frozen networks ride beside a starting tree without them.
        This is one mapping, so an objective that starts from more than the towers
        extends both this and `init`. A part `beside` holds, a caller's own, is
        taken as given and not built: LPIPS's published weights are not fetched for
        a caller that brings its own.
        """
        held: dict[str, Any] = {**(self.variables or {}), **(beside or {})}
        if "params" not in held:
            # Parts a draw goes beside: the towers they leave out are the built ones.
            held.setdefault("encoders", self.encoder_params())
            if self.autoencoder is not None:
                held.setdefault("autoencoder", self.autoencoder.params)
        if self.representation is not None:
            held.setdefault(REPRESENTATION, self.representation)
        if self.end_to_end is not None and self.end_to_end.perceptual_weight and PERCEPTUAL not in held:
            from dew.eval.lpips import LPIPSNetwork

            held[PERCEPTUAL] = LPIPSNetwork.published()[1]
        return held

    def optimizer(self, tx: optax.GradientTransformation) -> optax.GradientTransformation:
        """Return `tx`, or under `end_to_end` one copy of it per network.

        REPA-E updates the model (with its alignment projector), the autoencoder and
        the discriminator with three optimizers, each clipping its own gradient, so
        each gets its own copy of `tx` with its own clip, moments and update count.
        """
        if self.end_to_end is None:
            return tx

        def network(params):
            return {name: name if name in (AUTOENCODER, DISCRIMINATOR) else "model" for name in params}

        return optax.multi_transform({"model": tx, AUTOENCODER: tx, DISCRIMINATOR: tx}, network)

    # The held tree is the starting tree or the frozen towers a draw goes beside.
    _held_parts = True

    def tower_axes(self) -> dict[tuple[str, ...], LogicalAxes]:
        """Each frozen encoder's table under the `encoders` collection at its keyword."""
        return {("encoders", keyword, *path): axes for keyword, condition in self.inputs.conditions.items()
                for path, axes in condition.encoder.parameter_axes().items()}

    def denoiser_axes(self, encoders) -> dict[tuple[str, ...], LogicalAxes]:
        """The axes the denoiser draws each parameter in over what `encoders`' parameters, arrays or their
        shapes, encode, traced for shapes alone (`drawn_axes`): the table a pipeline's load places its
        denoiser by."""
        return drawn_axes(self._drawn_denoiser, encoders)

    def _drawn_denoiser(self, key: jax.Array, encoders) -> Variables:
        """The denoiser drawn over the conditions `encoders` encode, mask and masked image beside them
        where the inputs hold a mask. Encoders held as their shapes alone (a resumed run's start, which its
        restore fills) encode as the shapes they make, zeros of them: a draw reads its inputs' shapes."""
        if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(encoders)):
            conditions = jax.tree.map(lambda shape: jnp.zeros(shape.shape, shape.dtype),
                                      jax.eval_shape(self.encode, encoders))
        else:
            conditions = self.encode(encoders)
        if self.inputs.mask is not None:
            conditions = {**conditions, "mask": jnp.zeros((1, *self.latent_shape[:-1], 1)),
                          "masked_image": jnp.zeros((1, *self.latent_shape))}
        return self.model.init(key, jnp.ones((1, *self.latent_shape)), jnp.ones((1,)), **conditions)

    def fresh_variables(self, key: jax.Array, held: Variables | None) -> Variables:
        """Draw the denoiser beside the held frozen towers."""
        held = self.held_variables() if held is None else held
        drawn = self._drawn_denoiser(key, held["encoders"])
        state = {**drawn, "encoders": held["encoders"]}
        built: Variables | None = None
        for frozen in ("autoencoder", REPRESENTATION, PERCEPTUAL, DISCRIMINATOR, TEACHER):
            # The frozen weights are state, like the encoders'. They ride in
            # as an argument to the compiled step for the layout to place.
            # A caller holding only some towers takes the rest as built, and
            # a pretrained discriminator and a teacher ride in the same way.
            if frozen in held:
                value = held[frozen]
            else:
                built = self.held_variables(beside=held) if built is None else built
                value = built.get(frozen)
            if value is not None:
                state[frozen] = value
        return state

    def complete_variables(self, key: jax.Array, tree: Variables) -> Variables:
        """Add the loss's own heads the tree lacks: EDM2's uncertainty head,
        REPA-E's tuned autoencoder, statistics and discriminator, and REPA's
        projector. A split is kept: the optimizer moves what it leaves in `params`."""
        state: dict[str, Any] = dict(tree)
        head_key = jax.random.fold_in(key, 1)
        if self.uncertainty is not None and UNCERTAINTY not in state["params"]:
            head = self.uncertainty.init(head_key, jnp.ones((1,)))
            for collection, value in head.items():
                state[collection] = {**state.get(collection, {}), UNCERTAINTY: value}
        if self.end_to_end is not None and AUTOENCODER not in state["params"]:
            assert self.autoencoder is not None
            state["params"] = {
                **state["params"],
                AUTOENCODER: state.pop("autoencoder", self.autoencoder.params),
            }
            state[LATENT_STATS] = self.end_to_end.initial_statistics(
                self.autoencoder.latent_shift, self.autoencoder.latent_scale, self.autoencoder.latent_channels
            )
            network = self.end_to_end.discriminator
            if network is not None:
                given = state.pop(DISCRIMINATOR, None)
                if given is None:
                    given = network.init(jax.random.fold_in(key, 3),
                                         jnp.zeros((2, *self.inputs.sample.shape)), {})
                state["params"] = {**state["params"], DISCRIMINATOR: given["params"]}
        if self.alignment is not None and ALIGNMENT not in state["params"]:
            state["params"] = {**state["params"], ALIGNMENT: self._projector_init(
                jax.random.fold_in(key, 2), state)}
        return state

    def _projector_init(self, key, state) -> Variables:
        """The projector's parameters, shaped by the model's hidden tokens at
        the aligned layer and the encoder's feature width: shapes alone are read, the towers' blank
        conditions among them, so a tree of shapes (a resume's, `dew.inference.tasks.ResumedStep`, row
        15527) shapes it as its weights do."""
        alignment = self.alignment
        assert alignment is not None

        def hidden(variables, encoders):
            conditions = jax.tree.map(lambda value: value[:1], self.encode(encoders))
            _, captured = self.model.apply(
                variables, jnp.ones((1, *self.latent_shape)), jnp.ones((1,)), **conditions,
                capture_intermediates=alignment.captures, mutable=["intermediates"])
            return self._captured(captured)

        tokens = jax.eval_shape(hidden, self.model_variables(state), state["encoders"])
        features = jax.eval_shape(alignment.targets, state[REPRESENTATION],
                                  jnp.zeros((1, *self.inputs.sample.shape)))
        return alignment.init(key, tokens.shape[-1], tokens.shape[1], features.shape[-1])["params"]

    def _captured(self, captured) -> jax.Array:
        assert self.alignment is not None
        kept = captured.get("intermediates", {}).get(self.alignment.layer)
        if kept is None:
            raise ValueError(f"the model has no submodule {self.alignment.layer!r} to align")
        return kept["__call__"][0]

    def model_variables(self, variables: Variables) -> Variables:
        """Return the model's own collections (`model_part`)."""
        return model_part(variables)

    def encoded_conditions(self, params, batch) -> dict:
        """Encode each condition's own batch field with the tree's frozen towers."""
        tokens = {keyword: batch[condition.field]
                  for keyword, condition in self.inputs.conditions.items()}
        return self.encode(params["encoders"], tokens)

    def clean_samples(self, variables, batch, key, step: Step | None = None) -> jax.Array:
        """Return the batch's samples in [-1, 1], or under an autoencoder their latents drawn with `key`:
        in a step, each example's posterior draw its own (`Step.sample`)."""
        samples = unit_range(batch[self.inputs.sample.key])
        if self.autoencoder is None:
            return samples
        return self.autoencoder.encode(variables["autoencoder"], samples, key,
                                       noise=self._posterior_noise(step, "posterior", samples))

    def _posterior_noise(self, step: Step | None, name: str, pixels) -> jax.Array | None:
        """Each example's standard normal draw for its latent's posterior (`posterior_latent`), None
        outside a step or for a deterministic encoder (`AutoEncoder.stochastic`)."""
        if step is None or self.autoencoder is None or not self.autoencoder.stochastic:
            return None
        shape = self.autoencoder.latent_shape(tuple(pixels.shape[1:]))
        return step.sample(name, jax.random.normal, shape, dtype=jnp.float32, rows=pixels.shape[0])

    def denoiser(self, params, given, unconditional, process: Process | None = None):
        """Build `process`'s denoiser, the training process's by default, over the model's own
        collections.

        The unconditional branch is passed only when this objective is
        guided; without guidance the solver never evaluates it.
        """
        return (self.process if process is None else process).denoiser(
            self.model, self.model_variables(params), given, None if self.guidance is None else unconditional)

    def _conditions(self, params, batch, key, step: Step | None = None):
        """The batch's conditions and the blank ones, the blank aligned to and
        broadcast over the batch's rows."""
        given = self.encoded_conditions(params, batch)
        unconditional = jax.tree.map(lambda value, null: jnp.broadcast_to(null, value.shape),
                                     given, aligned_conditions(given, self.blank_conditions(params, given)))
        spatial = self._spatial(params, batch, key, step)
        return {**given, **spatial}, {**unconditional, **spatial}

    def _spatial(self, params, batch, key, step: Step | None = None) -> dict[str, jax.Array]:
        """The masked-image inputs an inpainting model reads in both guidance branches
        (`latent_image_conditions`), none where the inputs name no mask: in a step, each example's
        posterior draw of its masked image its own (`Step.sample`)."""
        if self.inputs.mask is None:
            return {}
        from dew.inputs.diffusion import latent_image_conditions

        pixels = unit_range(batch[self.inputs.sample.key])
        return latent_image_conditions(self.autoencoder, params["autoencoder"], pixels,
                                       batch[self.inputs.mask.key], jax.random.fold_in(key, 1),
                                       noise=self._posterior_noise(step, "masked image posterior", pixels))

    def _dropped(self, given, blank, batch, step: Step):
        """`given` with a drawn share of the batch's rows `blank`, classifier-free guidance's training
        dropout, each example's own draw (`Step.sample`)."""
        count = batch[self.inputs.sample.key].shape[0]
        # A float32 draw, as the step's others are, at any precision.
        probability = jnp.float32(self.unconditional_prob)
        dropped = step.sample("condition dropout", lambda key: jax.random.bernoulli(key, probability),
                              rows=count)
        # Which rows go unconditioned is a choice the model's computation starts from.
        dropped = step.boundary("unconditioned", dropped)
        return jax.tree.map(lambda value, null: jnp.where(expand(dropped, value), null, value), given, blank)

    def _sampling_batch(self, batch):
        fields = [condition.field for condition in self.inputs.conditions.values()]
        if self.inputs.mask is not None:
            fields.extend((self.inputs.sample.key, self.inputs.mask.key))
        return {name: batch[name] for name in fields}

    def loss(self, variables, batch, step: Step):
        images = unit_range(batch[self.inputs.sample.key])
        # The times, the noise, the posterior's draws and the dropped conditions are each example's own
        # (`Step.sample`); the model's dropout is the attempt's (`Step.key`).
        encode_key, drop_key, _, _, dropout_key = jax.random.split(step.key, 5)
        given, blank = self._conditions(variables, batch, drop_key, step)
        conditions = self._dropped(given, blank, batch, step)
        schedule = self.process.schedule
        count = images.shape[0]
        t = step.sample("times", lambda key: schedule.sample_t(key, 1)[0], rows=count)
        end_to_end = None
        if self.end_to_end is not None:
            end_to_end = self._end_to_end_latents(variables, images, encode_key, step, batch)
            samples = end_to_end.samples
        else:
            samples = self.clean_samples(variables, batch, encode_key, step)
        noise = step.sample("noise", jax.random.normal, samples.shape[1:], dtype=jnp.float32, rows=count)
        # The times are drawn in float32 and read at the samples' precision,
        # so a float64 run interpolates in float64.
        t = t.astype(jnp.promote_types(samples.dtype, t.dtype))

        call = {**conditions, "train": step.training, "rngs": model_rngs(dropout_key, training=step.training)}
        # The representation's features of the clean images, which both alignments read.
        targets = (None if self.alignment is None
                   else self.alignment.targets(variables[REPRESENTATION], images))
        refining = step.training and self.refinement is not None
        losses, aligned, (qk, inspected, amax), walked = self._denoised(
            variables, self.model_variables(variables), samples, t, noise, call, targets, batch, step,
            refine=refining)
        weighted = losses * expand(step.boundary("loss weights", self.process.weight(t)), losses)
        if self.uncertainty is not None:
            head = {collection: variables[collection][UNCERTAINTY] for collection in ("params", "constants")}
            logvar = expand(self.uncertainty.apply(head, schedule.model_time(t)), losses)
            weighted = weighted * jnp.exp(-logvar) + logvar / 2
        denoising = self.row_mean(weighted, batch)
        metrics: dict[str, jax.Array | Pooled] = {}
        if refining:
            assert walked is not None and self.refinement is not None
            # Each example its own document, weighed by its row's share of the denoising mean's mass: its
            # elements.
            denoising, metrics["refinement"], _ = rows_refined(
                denoising, self._query(self.model_variables(variables), conditions, t, step), walks(walked),
                step, self.row_weights(batch, count) * math.prod(losses.shape[1:]),
                self.refinement, self.model)
        total, mass = denoising.total, denoising.mass
        if self.alignment is not None and aligned is not None:
            # REPA adds proj_coeff times its mean to the denoising mean; the
            # denoising term here is halved, as Dew's L2 is, and so is this.
            metrics["alignment"] = aligned
            total = total + self.alignment.weight / 2 * aligned.mean()[0] * mass
        if self.end_to_end is None or end_to_end is None:
            return Ratio(total, mass), Aux(metrics=metrics, qk_stats=qk, inspected=inspected, amax=amax)
        # The autoencoder's update: its regularizer and the alignment of its
        # latent, read through the frozen model and projector in evaluation
        # mode (the batch norm on its running statistics, no condition
        # dropped), as REPA-E's `align_only` pass reads them, on the same
        # times and noise. That pass draws nothing, and its noised input and
        # target are its own, so its step marks no boundary a tape replaces.
        latents = self.end_to_end.normalized(end_to_end.raw, variables[LATENT_STATS])
        frozen = jax.lax.stop_gradient(variables)
        _, through, _, _ = self._denoised(frozen, self.model_variables(frozen), latents, t, noise,
                                       {**given, "train": False}, targets, batch,
                                       Step(step.step, step.key, None))
        assert through is not None
        metrics.update(end_to_end.terms, autoencoder_alignment=through)
        autoencoder = end_to_end.regularizer + self.end_to_end.align_weight * through.mean()[0]
        total = total + (autoencoder + end_to_end.hinge) * mass
        updates = {LATENT_STATS: end_to_end.statistics} if step.training else None
        return Ratio(total, mass), Aux(metrics=metrics, variables=updates, qk_stats=qk, inspected=inspected,
                                       amax=amax)

    def _denoised(self, params, variables, samples, t, noise, call, targets, batch: Batch, step: Step, *,
                  refine: bool = False):
        """The per-element denoising loss at `(t, noise)`; under `alignment`, the REPA loss of the
        model's hidden tokens against the representation's `targets`; what the watched modules sowed
        where the step watches (`Step.watched`, else None); and the walk the forward ran where `refine`
        asks for it (`REFINEMENT`, else None). The noised input and the target are where the model's
        computation starts (`Step.boundary`)."""
        schedule = self.process.schedule
        noisy, _, target = self.process.prediction.forward_diffusion(
            samples, noise, broadcast_rates(schedule, t, samples))
        noisy, target = step.boundary("noised input", noisy), step.boundary("target", target)
        # The model's conditioning is read off the times past where its computation starts, at the
        # precision its parameters hold, so a float64 twin conditions in float64 on the times the run
        # drew, and a run conditions on them as it always has.
        held = [leaf.dtype for leaf in jax.tree.leaves(variables.get("params", {}))
                if jnp.issubdtype(leaf.dtype, jnp.floating)]
        t = step.boundary("model times", t)
        t = t.astype(jnp.result_type(t.dtype, samples.dtype, *held))
        rates = broadcast_rates(schedule, t, samples)
        c_in = self.process.prediction.get_input_scale(rates)
        inputs = (variables, noisy * c_in, schedule.model_time(t))
        aligned = None
        opened = step.sown(*(["intermediates"] if self.alignment is not None else []),
                           *([REFINEMENT] if refine else []))
        preds, captured = self.model.apply(*inputs, **call, mutable=opened, capture_intermediates=(
            False if self.alignment is None else self.alignment.captures))
        if self.alignment is not None:
            aligned = self.alignment.statistics({"params": params["params"][ALIGNMENT]},
                                                self._captured(captured), targets, batch)
        observed = step.observed(captured)
        preds = self.process.prediction.pred_transform(noisy, preds, rates, t)
        return optax.l2_loss(preds, target), aligned, observed, captured.get(REFINEMENT) if refine else None

    def _query(self, variables, conditions: Mapping[str, object], t: jax.Array, step: Step) -> Query:
        """The model's refinement query (`dew.objectives.refinement`): a spatial U-Net's at each looped site,
        reading its text context (`DenoisingCondition.context`), the noise time no part of it; a transformer's
        modulated by the noise time `t` and the forward's own conditions, its dropout a stream of its own."""
        time = self.process.schedule.model_time(t)
        if isinstance(self.model, QueriesSites):
            held = conditions.get("conditioning")
            context = held.context if isinstance(held, DenoisingCondition) else None

            def at_site(site, anchor, at, tau):
                def asked(module, *point):
                    return module.refined(*point, context, site=site)
                return estimate(self.model.apply(variables, anchor, at, tau, method=asked), at)
            return at_site
        given = {name: conditions[name] for name in ("textcontext", "duration") if name in conditions}

        def query(_site, anchor, at, tau):
            def asked(module, *point):
                return module.refined(*point, temb=time, train=True, **given)
            return estimate(self.model.apply(variables, anchor, at, tau, rngs=query_rngs(step.key),
                                             method=asked), at)
        return query

    def _end_to_end_latents(self, params, images, key, step: Step, batch: Batch) -> TunedLatents:
        """The trained autoencoder's posterior draw of `images` and what the
        step reads of it."""
        assert self.end_to_end is not None and self.autoencoder is not None
        weights = params["params"][AUTOENCODER]
        moments = self.autoencoder.moments(weights, images)
        # Its posterior's draw as every encode of the run draws it (`_posterior_noise`); end-to-end tuning
        # trains a KL autoencoder alone (`_check_end_to_end`), whose posterior is stochastic.
        raw = posterior_latent(moments, key, self._posterior_noise(step, "posterior", images))
        reconstruction = self.autoencoder.decode_raw(weights, raw)
        discriminator = params["params"].get(DISCRIMINATOR)
        regularizer, hinge, terms = self.end_to_end.regularizer(
            images, reconstruction, moments, perceptual=params.get(PERCEPTUAL),
            discriminator=None if discriminator is None else {"params": discriminator}, step=step.step,
            batch=batch)
        samples, statistics = jax.lax.stop_gradient(raw), params[LATENT_STATS]
        if step.training:
            samples, statistics = self.end_to_end.batch_normalized(samples, statistics, batch)
        else:
            samples = self.end_to_end.normalized(samples, statistics)
        return TunedLatents(raw, samples, statistics, regularizer, hinge, terms)

    def published_autoencoder(self, variables: Variables) -> tuple[AutoEncoder | None, Variables]:
        """Return the autoencoder a task over `variables` decodes with, and its weights under `autoencoder`.

        That is the frozen autoencoder, or under `end_to_end` the tuned one, with its
        latents normalized by the running statistics.
        """
        if self.end_to_end is None or self.autoencoder is None:
            return self.autoencoder, variables
        return self.end_to_end.tuned(self.autoencoder, variables)

    def _sample_impl(self, params, batch, key, *, count: int):
        # The batch's first `count` rows, cut where the program traces them: a call over shapes (`collecting`,
        # a preview compiled ahead) compiles the program a call over arrays runs (`_first_rows`).
        batch = jax.tree.map(lambda value: _first_rows(value, count), batch)
        given, unconditional = self._conditions(params, batch, key)
        process, times = sampling_grid(self.process, self.steps, self.grid)
        noise_key, sample_key = jax.random.split(key)
        x_T = process.noise(noise_key, (count, *self.latent_shape))
        denoise = self.denoiser(params, given, unconditional, process)
        autoencoder, published = self.published_autoencoder(params)
        images, _ = walk_and_decode(denoise, autoencoder, published, x_T, solver=self.solver,
                                    guidance=self.guidance, key=sample_key, times=np.asarray(times),
                                    final_denoise=self.final_denoise)
        return images

    def _rows(self, batch) -> int:
        """How many samples a batch draws, one per real row: its images' count."""
        return batch[self.inputs.sample.key].shape[0]

    def _draw(self, params, batch, step: Step, limit: int | None = None) -> tuple[jax.Array, dict]:
        """Sample the batch's conditions on every rank, agreeing at each phase.

        The weights are the EMA copy when the step carries one and it is not
        the objective's reference (`ema_is_reference`), else the live ones.
        `limit` caps the rows drawn, which is what a preview takes, the sample program cutting them
        (`_sample_impl`). Returns the samples and the batch's condition tokens, its first rows behind them.
        """
        weights = self.evaluation_variables(params, step)

        def setup() -> tuple[int, dict]:
            count = self._rows(batch)
            return count if limit is None else min(limit, count), self._sampling_batch(batch)

        count, selected = agreed("diffusion sample setup", setup)
        samples = agreed("diffusion sample generation",
                         lambda: self._sample(weights, selected, step.key, count=count))
        return samples, {keyword: selected[condition.field]
                         for keyword, condition in self.inputs.conditions.items()}

    def evaluate(self, params, batch, step: Step):
        """Generate one sample for every real row, without decoding for display."""
        samples, _ = self._draw(params, batch, step)
        return self._grid(samples)

    def preview(self, params, batch, step: Step, *, scored=None):
        """Draw a separate small batch for display.

        It draws up to `VALIDATION_SAMPLES` rows on every process and gathers them to
        the host, and process zero decodes the captions; the other processes return
        None.
        """
        drawn = self._draw(params, batch, step, VALIDATION_SAMPLES)
        if collected():
            # Its programs compiled ahead of the evaluation that draws it (`collecting`), nothing drawn.
            return None
        hosted = collective_host(drawn, phase="diffusion preview", held_by="first")
        if hosted is None:
            return None
        samples, tokens = hosted
        captions = ()
        for keyword, condition in self.inputs.conditions.items():
            captions = condition.encoder.captions(
                jax.tree.map(lambda value: value[:len(samples)], tokens[keyword]))
            if captions:
                break
        return self._grid(samples, captions)

    def preview_programs(self, params, batch, step: Step, *, scored: bool) -> None:
        """Its sampler's programs (`Objective.preview_programs`): its own preview's, which draws nothing while
        they compile (`collected`), whatever a subclass's `preview` reads."""
        DiffusionObjective.preview(self, params, batch, step)


def _first_rows(value: jax.Array, count: int) -> jax.Array:
    """`value`'s first `count` rows, placed as `value`'s are where the cut keeps that placement: every row (a
    whole batch's evaluation), or a count the split of an Explicit axis divides (`explicit_spec`), whose slice
    keeps the split. A count it does not divide, which JAX's Explicit slice refuses, is cut from the rows held
    whole, every other dimension placed as it was (rows 19794, 19830: every cut gathered the rows whole)."""
    if count == value.shape[0]:
        return value
    placed = explicit_spec(value)
    if placed is None or placed.spec[0] is None:
        return value[:count]
    split = math.prod(placed.mesh.shape[axis] for axis in mesh_axes(placed.spec[0]))
    if count % split == 0:
        return value[:count]
    whole = jax.sharding.PartitionSpec(None, *placed.spec[1:])
    return jax.sharding.reshard(value, jax.sharding.NamedSharding(placed.mesh, whole))[:count]


class FlowDistillationObjective(DiffusionObjective):
    """A few-step student of a flow teacher's model, trained on a loss of its own: rCM's and LADD's.

    `teacher` is the teacher's model, by default the student's own without
    its adapter. Its weights, frozen under `TEACHER`, are the starting tree's
    when it holds them, else `teacher_variables`, as a run config reads them
    from the teacher's run, else the model the starting tree holds
    (`teacher_weights`). A
    tree that lacks the loss's own `network` starts the student as the
    teacher, in buffers the step may donate, the weights under `FROZEN` in an
    adapter's split, which freezes all but its factors, beside that network
    (`network_variables`). Sampling runs
    `Consistency`, unguided.
    """

    network: ClassVar[str]
    """The network the loss trains beside the student under `params`."""

    untraced: ClassVar[Mapping[str, str]] = {
        "teacher_variables": "the teacher's tree, which the held tree the key states by its shapes holds "
                             "under its own name (`held_variables`'s `TEACHER`), its arrays passed as "
                             "arguments"}

    def __init__(self, model: nn.Module, process: Process | Preset, inputs: InputSpec, *,
                 teacher: nn.Module | None = None, teacher_variables: Variables | None = None,
                 solver: Solver = _CONSISTENCY, **kwargs):
        name = type(self).__name__
        _own_loss(name, kwargs)
        super().__init__(model, process, inputs, solver=solver, **kwargs)
        if not (isinstance(self.process.schedule, FlowMatchingScheduler) and not self.process.interval
                and isinstance(self.process.prediction, FlowMatchPredictionTransform)):
            raise ValueError(f"{name} distills a velocity model on the linear path; build the process with "
                             "presets.Flow()")
        self.teacher = unadapted(self.model) if teacher is None else teacher
        self.teacher_variables = dicts(teacher_weights(self.variables, teacher_variables))

    def program_key(self) -> tuple[ProgramModule, ...]:
        """The student, then the frozen teacher."""
        return (*super().program_key(), ProgramModule(self.teacher, None, trained=False))

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        self.model, self.teacher = modules

    def held_variables(self, *, beside: Variables | None = None) -> Variables:
        return {**super().held_variables(beside=beside), TEACHER: self.teacher_variables}

    def complete_variables(self, key: jax.Array, tree: Variables) -> Variables:
        """Start the student as the tree's teacher and add the loss's `network`, unless the tree holds it."""
        state = super().complete_variables(key, tree)
        if self.network in state["params"]:
            return state
        copied = dict(jax.tree.map(jnp.copy, dict(state[TEACHER])))
        if FROZEN in state:
            copied[FROZEN] = copied.pop("params")
        state = merge(state, copied)
        return merge(state, self.network_variables(key, state))

    @abstractmethod
    def network_variables(self, key: jax.Array, state: Variables) -> Variables:
        """Return the loss's `network`'s variables by collection, beside `state`'s student started
        as the teacher."""
