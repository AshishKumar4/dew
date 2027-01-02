"""PPO with a separate trainable critic, clipped value loss and episode GAE."""

import contextlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, struct

from dew._coordination import agreed, from_every_process
from dew.batch import Batch, Variables, part
from dew.distributed.batches import shard_batch
from dew.inference.tasks import Processor, TextGeneration, TextSettings
from dew.layout import Coordinates, token_coordinates
from dew.nn.backbones.decoder_stack import DecoderBank, nested_sites, part_stage_sites
from dew.nn.backbones.loop_gathering import planned_gathering
from dew.nn.dense import Dense
from dew.nn.flops import MissingFlopsCount, counted_flops, forked_flops, projection_flops
from dew.nn.inputs import ModelInputs, local_rows, mesh_of
from dew.nn.inspection import component, in_parts
from dew.nn.precision import at_least_fp32, widened
from dew.nn.progress import END, Progress, ReadsProgress, progressed
from dew.nn.protocols import (
    BankedStacks,
    Counted,
    CountedTraining,
    ForkedCalls,
    HiddenStates,
    HiddenWidth,
    LoopGathering,
    OutputTable,
)
from dew.objectives.base import (
    OMITTED,
    Aux,
    EMASpec,
    Objective,
    Omitted,
    ProgramModule,
    Ratio,
    Shown,
    Step,
    joined,
    projected_draw,
    projected_parts,
)
from dew.objectives.routing import ExpertBalance, RoutedStatistics
from dew.rl.advantage import gae_advantages, masked_whiten
from dew.rl.surrogate import clipped_value_loss_terms
from dew.sampling.text import Generation, Sampling
from dew.state import TrainState

from ..lm.objective import _predicted, _target_predecessors
from .episodes import EpisodeCollector, EpisodeInference
from .grpo import GRPOObjective, onto_ids
from .scheduler import RolloutScheduler, SchedulerRecord, Synchronous, task_ids
from .sessions import (
    ADVANTAGES_KEY,
    CALL_INDEX_KEY,
    IDS_KEY,
    RESPONSE_MASK_KEY,
    SESSION_INDEX_KEY,
    TOKEN_REWARDS_KEY,
    packed_coordinates,
)

if TYPE_CHECKING:
    from dew.data.text import Tokenizer
    from dew.objectives.base import SavedTask, Task

OLD_VALUES_KEY = "old_values"
RETURNS_KEY = "returns"


class ValueHead(nn.Module):
    """Projects a decoder's hidden states to one value per position, at least float32: a bf16 or
    float32 backbone's in float32, a float64 twin's in float64.

    Packed rows pass their chains' layout, as `coordinates` or as their
    `segment_ids` and `positions`, which the call converts once
    (`token_coordinates`), so no hidden state sees another chain.
    """

    backbone: HiddenStates

    @nn.nowrap
    def fork_refusal(self, train: bool = False) -> str | None:
        """Why its backbone would not read a call over forks as each document's own row (`ForkedCalls`):
        its own reason, or that it states none."""
        if not isinstance(self.backbone, ForkedCalls):
            return "the critic's backbone states no reading of a call over forks"
        return self.backbone.fork_refusal(train)

    @nn.nowrap
    def prefix_sharing_refusal(self, train: bool = False) -> str | None:
        """Why its rows should not be packed over their shared prefixes (`ForkedCalls`): its backbone's
        reason, or that it states no reading of a call over forks."""
        if not isinstance(self.backbone, ForkedCalls):
            return "the critic's backbone states no reading of a call over forks"
        return self.backbone.prefix_sharing_refusal(train)

    @nn.nowrap
    def projected(self, params: Variables, *, updated: bool) -> Variables:
        """The backbone's projection of its own parameters (`ProjectsParameters`); the value map's
        as they are."""
        return projected_parts(params, {"backbone": self.backbone}, updated=updated)

    @nn.nowrap
    def reads_progress(self) -> bool:
        """Whether its backbone's computation changes over a run (`dew.nn.progress.ReadsProgress`)."""
        return isinstance(self.backbone, ReadsProgress) and self.backbone.reads_progress()

    @nn.nowrap
    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """The backbone's runs a pipeline over `stages` stacks, under `backbone` (`StagedStacks`)."""
        return part_stage_sites("backbone", self.backbone, store, stages)

    @nn.nowrap
    def bank_sites(self, store: Variables) -> tuple[DecoderBank, ...]:
        """The backbone's stacks a store may hold banked, under `backbone` (`BankedStacks`); none for one
        that declares none."""
        if not isinstance(self.backbone, BankedStacks):
            return ()
        return nested_sites("backbone", self.backbone.bank_sites(part(store, "backbone")))

    @nn.nowrap
    def _backbone_width(self) -> int:
        if not isinstance(self.backbone, HiddenWidth):
            raise MissingFlopsCount(
                f"{type(self.backbone).__name__} does not expose hidden width for ValueHead")
        return self.backbone.emb_features

    @nn.nowrap
    def model_flops(self, lengths: np.ndarray) -> float:
        """Forward work of the critic backbone plus its scalar value projection (row 17758)."""
        if not isinstance(self.backbone, Counted):
            raise MissingFlopsCount(f"{type(self.backbone).__name__} has no declared model FLOPs")
        return counted_flops(self.backbone, lengths) + projection_flops(lengths, self._backbone_width(), 1)

    @nn.nowrap
    def training_flops(self, lengths: np.ndarray) -> float:
        """Training work of the critic backbone (adapted or dense) plus scalar value head (row 17758)."""
        if isinstance(self.backbone, CountedTraining):
            backbone = self.backbone.training_flops(lengths)
        elif isinstance(self.backbone, Counted):
            backbone = 3.0 * counted_flops(self.backbone, lengths)
        else:
            raise MissingFlopsCount(f"{type(self.backbone).__name__} has no declared model FLOPs")
        return backbone + 3.0 * projection_flops(lengths, self._backbone_width(), 1)

    @nn.compact
    def __call__(self, tokens: jax.Array, *, segment_ids: jax.Array | None = None,
                 positions: jax.Array | None = None, coordinates: Coordinates | None = None,
                 progress: Progress = END) -> jax.Array:
        """Each token's value, the backbone's states over `tokens` laid out by their `coordinates`, or
        by their flat `segment_ids` and `positions` converted once (both refused, `token_coordinates`),
        at the run's `progress` where the backbone reads it (`dew.nn.progress`)."""
        laid = token_coordinates(tokens.shape[:2], coordinates, segments=segment_ids, positions=positions)
        # A backbone that reads the run's progress takes it; any other is called as it always is.
        hidden = (self.backbone.hidden_states(tokens, train=False, coordinates=laid, progress=progress)
                  if self.reads_progress() else
                  self.backbone.hidden_states(tokens, train=False, coordinates=laid))
        return Dense(1, dtype=at_least_fp32(hidden.dtype), name="value")(hidden)[..., 0]


@dataclass(frozen=True)
class _Policy:
    task: EpisodeInference

    def bind(self, variables: Variables, /, progress: Progress | None = None) -> EpisodeInference:
        return self.task.bind(part(variables, "policy"), progress)

    def __call__(self, inputs: ModelInputs | Sequence[Sequence[int]], max_new_tokens: int, /,
                 *, key: jax.Array, sampling: Sampling, loop_passes: int | None = None) -> Generation:
        return self.task(inputs, max_new_tokens, key=key, sampling=sampling, loop_passes=loop_passes)


@struct.dataclass
class PPOStatistics:
    """The actor's loss statistics, with the router terms its policy adds where it balances, and the
    critic's independently normalized value error."""

    actor: Ratio | RoutedStatistics
    critic: Ratio


class PPOObjective(Objective[PPOStatistics | Ratio, Variables]):
    """Trains a policy and a critic together, each over its own loss mass.

    The `params` collection holds a `policy` subtree and a `critic` subtree,
    and the ordinary `Trainer` optimizes both. The frozen reference, an EMA
    at unit decay, tracks only the policy leaves. Rollout targets are
    detached.

    The policy is a `GRPOObjective` built from `model`, `seq_len`, `balance` and the remaining keyword
    arguments, so its aggregation, sequence masks, `beta` and clip settings work as they do there.
    `balance` (`ExpertBalance`, `dew.objectives.routing`) is named here rather than left to
    `policy_options`, so a run's record and its flags read it as the `ExpertBalance` it is. The critic
    always averages over the response tokens, independently of the actor's weighting.
    `value_coefficient` weights verl's half-squared, clipped value error, and
    `value_clip` is that error's clip range.

    `critic` reads packed token rows laid out by their `coordinates`
    (`dew.layout.Coordinates`) and returns `[B, T]` values; `ValueHead` gives a
    decoder that interface, and takes flat `segment_ids` and `positions` too.
    """

    # The loss is a policy-gradient surrogate plus the critic's, so only the
    # critic's own has a direction.
    shown: Mapping[str, Shown] = {"loss": Shown(), "critic/loss": Shown(better="lower")}

    saved_task = TextGeneration
    settings = TextSettings
    ema_is_reference = True
    # The actor's loss passes its policy the run's progress (`GRPOObjective.loss`), and the critic's its
    # critic (`_critic_scores`).
    passes_progress = True
    _model_part = "policy"

    def __init__(self, model, seq_len: int, *, critic: nn.Module,
                 value_coefficient: float = .5, value_clip: float = .2,
                 balance: ExpertBalance | None = None, **policy_options):
        for name, value in (("value_coefficient", value_coefficient), ("value_clip", value_clip)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        self.actor = GRPOObjective(model, seq_len, balance=balance, **policy_options)
        self.critic, self.seq_len = critic, seq_len
        self.value_coefficient, self.value_clip = value_coefficient, value_clip
        self.inputs = self.actor.inputs
        reference = self.actor.ema
        self.ema = None if reference is None else EMASpec(reference.decay,
            lambda path: len(path) > 1 and path[1] == "policy" and reference.select((path[0], *path[2:])),
            stated=None if reference.stated is None else ("policy", reference.stated))

    def stage_sites(self, store: Variables, stages: int) -> tuple[DecoderBank, ...]:
        """The policy's runs a pipeline over `stages` stacks, under `policy`, and the critic's, under
        `critic`, each as its module declares them."""
        return (*nested_sites("policy", self.actor.stage_sites(part(store, "policy"), stages)),
                *part_stage_sites("critic", self.critic, store, stages))

    def program_key(self) -> tuple[ProgramModule, ...]:
        """The actor's modules, then the critic."""
        return (*self.actor.program_key(), ProgramModule(self.critic, None, trained=True))

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        *actor, self.critic = modules
        self.actor.substitute(actor)

    def row_tokens(self, batch: Batch) -> int | None:
        """The actor's tokens a row, of the rows the actor and the critic both read."""
        return self.actor.row_tokens(batch)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """Real input tokens per packed document for actor and critic forwards (row 17758)."""
        return self.actor.real_lengths(batch)

    def scored_tokens(self, batch: Batch) -> np.ndarray:
        """Scored next-token targets per row for the actor policy (row 17758)."""
        return self.actor.scored_tokens(batch)

    def model_flops(self, model, batch: Batch) -> float:
        """Forward work of the GRPO actor (plus optional reference) and the PPO critic (row 17758)."""
        if not isinstance(self.critic, Counted):
            raise MissingFlopsCount(
                f"{type(self.critic).__name__} has no declared model_flops for the PPO critic")
        lengths, ancestors = self.actor._document_geometry(batch)
        return self.actor.model_flops(model, batch) + forked_flops(
            self.critic, lengths, ancestors, training=False)

    def training_flops(self, model, batch: Batch) -> float:
        """Training work of the GRPO actor (plus 1x frozen reference) and PPO critic (row 17758)."""
        if not isinstance(self.critic, Counted):
            raise MissingFlopsCount(
                f"{type(self.critic).__name__} has no declared model_flops for the PPO critic")
        lengths, ancestors = self.actor._document_geometry(batch)
        critic = forked_flops(self.critic, lengths, ancestors, training=True)
        return self.actor.training_flops(model, batch) + critic

    def admit(self, batch: Batch) -> None:
        """The actor's admission (`GRPOObjective.admit`) of the batch its policy and its critic read."""
        self.actor.admit(batch)

    @property
    def clocked_admission(self):
        return self.actor.clocked_admission

    def admit_shapes(self, batch: Batch) -> None:
        """Delegate post-`DeviceStep` shape admission to the actor (`GRPOObjective.admit_shapes`)."""
        self.actor.admit_shapes(batch)

    def admit_device(self, batch: Batch) -> jax.Array | None:
        """Delegate post-`DeviceStep` value admission to the actor (`GRPOObjective.admit_device`)."""
        return self.actor.admit_device(batch)

    def loop_input_shape(self, batch: Batch) -> tuple[int, int] | None:
        """The actor's `[rows, tokens]` per microbatch from packed rollout ids
        (`Objective.loop_input_shape`)."""
        return self.actor.loop_input_shape(batch)

    def looped(self, variables: Variables) -> tuple[LoopGathering, Variables] | None:
        """The actor's looped decoder and policy subtree (`Objective.looped`); the critic runs separately."""
        return self.actor.looped(part(variables, "policy"))

    def projected(self, params: Variables, *, updated: bool) -> Variables:
        """The actor's projection of the policy's tree, and the critic's of its own."""
        return projected_parts(params, {"policy": self.actor, "critic": self.critic}, updated=updated)

    def tile_head(self, tile: tuple[int, int] | None = None) -> str | None:
        """Tile the actor's head, the vocabulary head this objective trains."""
        return self.actor.tile_head(tile)

    def restore_head(self, tile: tuple[int, int] | None, *, fused: bool) -> None:
        self.actor.restore_head(tile, fused=fused)

    def tiled_logits(self, whole: tuple[int, int], tile: tuple[int, int], fused: bool, itemsize: int, *,
                     product: jax.lax.PrecisionLike | None) -> int | None:
        """The bytes of logits the actor's head holds tiled (`HeadedObjective.tiled_logits`)."""
        return self.actor.tiled_logits(whole, tile, fused, itemsize, product=product)

    def held_variables(self) -> Variables | None:
        """Return the actor's held variables, such as a loaded policy checkpoint, or None.

        The critic is initialized from the key, so the actor's tree is the
        only held data. It reaches the trainer's state JIT as the
        initializer's argument, not as a captured constant.
        """
        held = self.actor.held_variables()
        return None if held is None else joined({"policy": held})

    def init(self, key: jax.Array, variables: Variables | None = None) -> Variables:
        # Bind the actor where the state stores it, so a held leaf and its result
        # have the same path during both abstract and concrete placement.
        held = None if variables is None else part(variables, "policy") or variables
        return joined({"policy": self.actor.init(key, held), "critic": self._critic_drawn(key)})

    def fresh_variables(self, key: jax.Array, held: Variables | None) -> Variables:
        """The actor's fresh tree under `policy` beside the critic's under `critic`, as `init` joins them."""
        return joined({"policy": self.actor.fresh_variables(key, held), "critic": self._critic_drawn(key)})

    def _critic_drawn(self, key: jax.Array) -> Variables:
        """The critic's tree drawn afresh, the actor's key folded, projected as its training reads it."""
        return projected_draw(self.critic, self.critic.init(jax.random.fold_in(key, 1),
                                                            jnp.zeros((1, self.seq_len), jnp.int32)))

    def bank_sites(self, store: Variables) -> tuple[DecoderBank, ...]:
        """The policy's stacks under `policy` and the critic's under `critic`, each as its module declares
        them, as `stage_sites` lays them (row 17565: a host layout banked neither)."""
        critic = (nested_sites("critic", self.critic.bank_sites(part(store, "critic")))
                  if isinstance(self.critic, BankedStacks) else ())
        return (*nested_sites("policy", self.actor.bank_sites(part(store, "policy"))), *critic)

    @property
    def reads_pass_counts(self) -> bool:
        """Whether the actor's loss runs its loop at the count a batch gives its rows; the critic runs its
        own passes."""
        return self.actor.reads_pass_counts

    def counted_forward(self, module: nn.Module) -> str | None:
        """The actor's method reading `module` at a row's count of passes; none of the critic's."""
        return self.actor.counted_forward(module)

    def output_table(self, variables: Variables) -> OutputTable | None:
        """The actor's head over the policy's tree, the vocabulary head this objective trains."""
        return self.actor.output_table(part(variables, "policy"))

    def tiles_first(self, templated: Callable[[], bool]) -> bool:
        """Whether a cold fit search starts the actor's head at its tile, as its own does."""
        return self.actor.tiles_first(templated)

    def unfuse_head(self) -> str | None:
        """The actor's head moved from its gradient in the forward to the tiled head's backward."""
        return self.actor.unfuse_head()

    def shares_prefixes(self, train: bool = False) -> bool:
        """Whether its rows are packed over one copy of the prompt a group's chains begin with: where its
        actor shares (`TokenScorer.shares_prefixes`) and its critic reads a call over forks as each chain's
        own row at no more work than the rows laid whole (`ForkedCalls.prefix_sharing_refusal`)."""
        return (self.actor.shares_prefixes(train) and isinstance(self.critic, ForkedCalls)
                and self.critic.prefix_sharing_refusal(train) is None)

    def rollout_actor(self) -> tuple[GRPOObjective, str | None]:
        """Expose the underlying `GRPOObjective` actor and its `"policy"` variable subtree so
        `RolloutScheduler` honors `sampling_temperature`, `score_centering`, and `reward_kl` (row 17805)."""
        return self.actor, self._model_part

    def policy(self, variables: Variables) -> EpisodeInference:
        """Return the actor's episode inference task, whose `bind` reads only a tree's `policy` subtree."""
        return _Policy(self.actor.policy(part(variables, "policy")))

    def task_settings(self) -> TextSettings | None:
        """The actor's decoder settings; a loader rebuilds the decoder from them under PPO's
        own record and takes the policy half of the saved tree."""
        return self.actor.task_settings()

    def run_tokenizer(self) -> "Tokenizer | None":
        """The actor's tokenizer, whose files its settings state (`task_settings`) and a checkpoint
        holds."""
        return self.actor.run_tokenizer()

    def recorded_model(self) -> nn.Module:
        """The actor's decoder, without the critic."""
        return self.actor.recorded_model()

    def build_task(self, variables: Variables, *,
                   processor: Processor | None | Omitted = OMITTED) -> "Task | SavedTask":
        """Return the trained actor's task, its `TextGeneration`, without the critic or the frozen KL
        reference."""
        return self.actor.build_task(part(variables, "policy"), processor=processor)

    def values(self, variables: Variables, batch: Mapping[str, object],
               progress: Progress = END) -> jax.Array:
        """Return the critic's value of each packed id's prefix, at least float32, each read at its
        predecessor's slot where a pack shares a group's prompt (`_target_predecessors`), placed by
        `onto_ids`, at the run's `progress` where the critic reads it: a rollout's baseline at the updates
        the run committed (`PPORollout`), as the loss scores it at the step's, and `END` outside a run.

        A critic that does not return one value per input position raises
        `ValueError`.
        """
        return self._critic_scores(variables, batch, progress=progress)[0]

    def _critic_scores(self, variables: Variables, batch: Mapping[str, object], *, opened: Sequence[str] = (),
                       progress: Progress = END) -> tuple[jax.Array, Variables]:
        """The critic's values and what that same forward sowed into the `opened` collections (the step's
        `Step.sown`: its attention logit maxima, its watched activations), at the run's `progress` where the
        critic reads it."""
        from dew.nn.scatter import slice_sequence
        from dew.nn.sharding import stored_at

        ids = jnp.asarray(batch[IDS_KEY], jnp.int32)
        inputs = slice_sequence(ids, None, -1)
        # The rollout's packed columns laid out once (`Coordinates`), the layout the backbone reads, its
        # groups' shared prompts among them (`packed_coordinates`).
        laid = packed_coordinates(batch, -1)
        with component("critic"), stored_at("critic"), planned_gathering(gathered=False):
            values = self.critic.apply(part(variables, "critic"), inputs, coordinates=laid,
                                       mutable=list(opened) or False, **progressed(self.critic, progress))
        values, sown = values if opened else (values, {})
        if not isinstance(values, jax.Array) or values.shape != inputs.shape:
            raise ValueError("PPO critic must return one scalar value per input position")
        # Each action's value its prefix's, read at its predecessor's slot as a token's score is
        # (`_target_predecessors`): a branch's first action follows its shared prompt's last token, not the
        # branch packed before it.
        before = _target_predecessors(packed_coordinates(batch))
        values = values if before is None else _predicted(values, before)
        return onto_ids(batch, widened(values)), sown

    def loss(self, variables: Variables, batch, step: Step) -> tuple[PPOStatistics, Aux[Variables]]:
        """Return independent statistics for the actor and the clipped value error.

        The batch must hold `old_values` and `returns` from the rollout,
        aligned with `response_mask`, or the loss raises `ValueError`.
        """
        for column in (OLD_VALUES_KEY, RETURNS_KEY):
            if column not in batch or jnp.shape(batch[column]) != jnp.shape(batch[RESPONSE_MASK_KEY]):
                raise ValueError(f"PPO requires response-aligned {column} from the rollout")
        from dew.nn.sharding import stored_at

        policy_step = replace(step, ema=None if step.ema is None else part(step.ema, "policy"))
        with component("policy"), stored_at("policy"):
            pg, aux = self.actor.loss(part(variables, "policy"), batch, policy_step)
        raw_mask = jnp.asarray(batch[RESPONSE_MASK_KEY])
        real = self.real_rows(batch, raw_mask.shape[0])[:, None]
        mask = jnp.where(real, raw_mask, 0)
        values, critic_sown = self._critic_scores(variables, batch, opened=step.sown(),
                                                  progress=self.progress(step))
        critic_qk, critic_inspected, critic_amax = step.observed(critic_sown)
        returns = jnp.where(real, jnp.asarray(batch[RETURNS_KEY], values.dtype), 0)
        old_values = jnp.where(real, jnp.asarray(batch[OLD_VALUES_KEY], values.dtype), 0)
        terms = clipped_value_loss_terms(values, returns, old_values, self.value_clip)
        critic = Ratio(jnp.sum(jnp.where(mask != 0, terms, 0) * mask), jnp.sum(mask))
        # The actor's statistics as it states them (`Aux.pooled`), so a split step pools them as its own.
        metrics = {**aux.metrics, **aux.pooled, "critic/loss": critic}
        qk = None if aux.qk_stats is None else {"policy": aux.qk_stats}
        if critic_qk is not None:
            qk = {**(qk or {}), "critic": critic_qk}
        # The actor's and the critic's watched activations each under its part of the variables
        # (`dew.nn.inspection.in_parts`), which the log names them by (`policy/...`, `critic/...`).
        inspected = None if critic_inspected is None else in_parts({"policy": aux.inspected or {},
                                                                    "critic": critic_inspected})
        # The actor's and the critic's recorded largest magnitudes each under its part, as their histories
        # lie (`part`).
        amax = None if critic_amax is None else {"policy": aux.amax or {}, "critic": critic_amax}
        return PPOStatistics(pg, critic), Aux(metrics, qk_stats=qk, effects=aux.effects, inspected=inspected,
                                              amax=amax)

    def reduce_loss(self, stats: PPOStatistics | Ratio) -> tuple[jax.Array, jax.Array]:
        """Combine the independently normalized actor and weighted critic losses, or the validation NLL."""
        if isinstance(stats, Ratio):
            return stats.mean()
        actor, actor_active = self.actor.reduce_loss(stats.actor)
        critic, _ = stats.critic.mean()
        critic_active = self.value_coefficient * stats.critic.mass > 0
        return actor + self.value_coefficient * critic, actor_active | critic_active

    def apply_effects(self, variables: Variables, effects: Variables) -> Variables:
        """The policy's router counts applied (`GRPOObjective.apply_effects`), in the policy's own
        collections and the critic's left as they are."""
        policy = self.actor.apply_effects(part(variables, "policy"), effects)
        return {name: {**variables[name], "policy": tree} for name, tree in policy.items()}

    def _policy_eval(self, fn: Callable, variables: Variables, batch, step: Step):
        from dew.nn.sharding import stored_at

        with stored_at("policy"):
            return fn(part(variables, "policy"), batch, replace(step, ema=None))

    def validation_loss(self, variables: Variables, batch, step: Step):
        """Score source prompts under the live actor, without rollout targets or the critic."""
        return self._policy_eval(self.actor.validation_loss, variables, batch, step)

    def _validation_scores(self, params: Variables, batch, step: Step):
        return self._policy_eval(self.actor._validation_scores, params, batch, step)

    def evaluate(self, params: Variables, batch, step: Step):
        return self._policy_eval(self.actor.evaluate, params, batch, step)

    @property
    def draws_preview(self) -> bool:
        """The actor's, whose preview this one is."""
        return self.actor.draws_preview

    def preview_refusal(self) -> str | None:
        """The actor's, whose preview this one is."""
        return self.actor.preview_refusal()

    def preview(self, params: Variables, batch, step: Step, *, scored=None):
        return self.actor.preview(part(params, "policy"), batch, replace(step, ema=None), scored=scored)

    def preview_programs(self, params: Variables, batch, step: Step, *, scored: bool) -> None:
        self.actor.preview_programs(part(params, "policy"), batch, replace(step, ema=None), scored=scored)


def _over_processes(moments: jax.Array) -> jax.Array:
    """`moments` summed over every process of the pool (`from_every_process`), in float64."""
    shared = from_every_process(np.asarray(moments, np.float64).tolist())
    return jnp.asarray(np.sum(np.asarray(shared, np.float64), axis=0), moments.dtype)


@dataclass(frozen=True)
class PPORollout:
    """Collects episodes through `rollout`, then adds critic baselines and targets from verl's masked GAE.

    `episodes` collects `groups` episodes of each task through the
    rollout scheduler (`RolloutScheduler`, `Synchronous`), its policy
    `objective.policy({})`, which binds each step's policy subtree; `log`
    receives the scheduler's record of each call. GAE runs across the
    action tokens of all turns in one episode, wherever the packer placed
    them. Tool observations and padding are
    outside the mask, so they get no targets. The rewards are the packed
    `token_rewards`: each step reward the environment paid
    (`Observation.reward`) on the last action id of the call it paid for,
    and the verifier's terminal reward on the episode's last action, with no
    bootstrap value after it, which matches the input convention of the
    pinned verl GAE. The packer masks truncated episodes, so they take no
    targets either.

    A cohort with no trainable token at all returns zero targets and zero
    mass. A cohort with a single trainable token raises `ValueError`,
    because whitening is undefined for one token.

    `gamma` and `lam` are GAE's discount and lambda, each in [0, 1]. The
    objective's `seq_len` must equal the episodes' `max_prompt_tokens` plus
    `max_new_tokens` minus one.
    """

    objective: PPOObjective
    episodes: EpisodeCollector
    groups: int = 2
    gamma: float = 1.
    lam: float = .95
    log: Callable[[SchedulerRecord], None] | None = None
    rollout: RolloutScheduler = field(init=False)

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (self.gamma, self.lam)):
            raise ValueError("PPO gamma and lam must be finite values in [0, 1]")
        if self.objective.seq_len != self.episodes.width - 1:
            raise ValueError("PPO objective and episode token budgets must agree")
        object.__setattr__(self, "rollout", RolloutScheduler(
            Synchronous(self.episodes),
            groups=self.groups, log=self.log, scorer=self.objective, estimates_advantages=False))

    def reads_reference[LossT, EffectsT](self, objective: Objective[LossT, EffectsT],
                                       updates: int = 0) -> bool:
        """Delegate reference-weight requirement (`reward_kl`) to the underlying scheduler (row 17805)."""
        return self.rollout.reads_reference(objective, updates)

    def draws_passes(self, draw: Callable[[int], int] | None) -> None:
        """Draw each PPO episode at the same loop depth as its policy step."""
        self.rollout.draws_passes(draw)

    @property
    def metrics(self) -> Mapping[str, float]:
        return self.rollout.metrics

    @property
    def shown(self) -> Mapping[str, Shown]:
        return self.rollout.shown

    @property
    def splits_rows(self) -> bool:
        """As its scheduler packs its rows (`RolloutScheduler.splits_rows`, `dew.training.rollout.RowSplit`):
        the critic's values and targets it adds are one entry a packed row's position, its advantages
        whitened over the whole batch before any step reads them."""
        return self.rollout.splits_rows

    def branch(self, name: str) -> contextlib.AbstractContextManager[None]:
        """The cooldown branch `name`'s calls (`dew.training.rollout`), as its scheduler draws them
        (`RolloutScheduler.branch`)."""
        return self.rollout.branch(name)

    def _order(self, batch: Mapping[str, np.ndarray], count: int) -> np.ndarray:
        """Per episode, the flat packed positions of its action ids in the order they were drawn.

        `[episodes, max_turns * max_new_tokens]`, padded with -1. A call's ids
        sit in one chain in order, so sorting by call then position reads an
        episode's actions across its chains and rows.
        """
        mask = np.asarray(batch[RESPONSE_MASK_KEY]).reshape(-1) != 0
        owner = np.asarray(batch[SESSION_INDEX_KEY]).reshape(-1)
        call = np.asarray(batch[CALL_INDEX_KEY]).reshape(-1).astype(np.int64)
        order = np.full((count, self.episodes.max_turns * self.episodes.max_new_tokens), -1, np.int64)
        where = np.flatnonzero(mask)
        for episode in range(count):
            mine = where[owner[where] == episode]
            mine = mine[np.lexsort((mine, call[mine]))]
            order[episode, :mine.size] = mine
        return order

    def _targets(self, values: np.ndarray, batch: Mapping[str, np.ndarray],
                 count: int) -> dict[str, np.ndarray]:
        """Run verl's masked GAE over each episode's actions, then whiten over every process.

        GAE runs across the actions of all an episode's turns at once, on
        the packed `token_rewards`. Whitening reads the global action count
        and moments, as it did over one device batch.
        """
        order = self._order(batch, count)
        keep = order >= 0
        flat = values.reshape(-1)
        placed = np.maximum(order, 0)
        baselines = np.where(keep, flat[placed], 0).astype(np.float32)
        token_rewards = np.where(keep, np.asarray(batch[TOKEN_REWARDS_KEY]).reshape(-1)[placed], 0
                                 ).astype(np.float32)
        raw = np.asarray(gae_advantages(jnp.asarray(token_rewards), jnp.asarray(baselines),
                                        jnp.asarray(keep, jnp.float32), self.gamma, self.lam))
        returns = raw + baselines
        advantages = np.asarray(masked_whiten(jnp.asarray(raw), jnp.asarray(keep), _over_processes))
        shape = values.shape
        placed_advantages = np.zeros(flat.shape, np.float32)
        placed_returns = np.zeros(flat.shape, np.float32)
        placed_advantages[order[keep]] = advantages[keep]
        placed_returns[order[keep]] = returns[keep]
        return {OLD_VALUES_KEY: values.astype(np.float32), ADVANTAGES_KEY: placed_advantages.reshape(shape),
                RETURNS_KEY: placed_returns.reshape(shape)}

    def __call__[LossT, EffectsT](self, state: TrainState, batch: Batch, key: jax.Array, *,
                                  objective: Objective[LossT, EffectsT]) -> Batch:
        """Collect one cohort of episodes for a step of `objective`, the one the step trains (its phase's,
        `dew.training.phase_passes`), and return its packed rows with its critic's targets. The rows' values
        come from the objective's critic (`PPOObjective.values`), so a step training an objective of another
        kind is refused (`dew.training.rollout.Rollout`)."""
        if not isinstance(objective, PPOObjective):
            raise TypeError(f"PPORollout samples for a PPOObjective's step, not a "
                            f"{type(objective).__name__}'s: its rows' values are that objective's critic's")
        projected = self.rollout(state, batch, key, objective=objective)
        episodes = len(task_ids(batch)) * self.groups
        count = sum(from_every_process(min(2, int(np.count_nonzero(projected[RESPONSE_MASK_KEY])))))
        if int(count) == 0:
            # Every episode was masked (truncated): zero mass, so the step makes no update.
            zeros = np.zeros(projected[IDS_KEY].shape, np.float32)
            return {**projected, OLD_VALUES_KEY: zeros, ADVANTAGES_KEY: zeros, RETURNS_KEY: zeros}
        if int(count) < 2:
            raise ValueError("PPO GAE whitening requires at least two action tokens globally")
        mesh = mesh_of(state.variables)
        device = agreed(
            "PPO critic inputs", lambda: projected if mesh is None else shard_batch(mesh, projected)
        )
        critic = objective.program("values", objective.values)
        # The critic at the run's committed updates, the progress its loss trains it at (ledger 3008).
        values = agreed("PPO critic values",
                        lambda: local_rows(critic(state.variables, device, Progress(state.updates))))
        return {**projected, **self._targets(np.asarray(values), projected, episodes)}
