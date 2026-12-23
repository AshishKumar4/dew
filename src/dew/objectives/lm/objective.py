"""The autoregressive language-modelling objective.

It trains next-token prediction over packed token ids. A batch row holds
`seq_len + 1` ids, or as many as its chain lays out within the model's context;
the model sees all but the last, and the targets are the same row shifted by
one. The causal mask is in the backbone, so this module does not need to know
how the model hides the future from a prediction.

Cross entropy is computed in float32 even when the model runs in bfloat16,
because a bf16 logsumexp over a large vocabulary loses enough precision to
change the loss and, through it, the gradient. It is also computed one
vocabulary chunk at a time, because the full `[tokens, vocab]` logits tensor is
the largest array in a step and every pass over it costs memory bandwidth;
`chunked` holds the arithmetic and the reasoning. Padding is excluded only when
the run names the pad id. Packed token files have no padding, and masking a
real id would drop those tokens from the average.

The auxiliary terms use the same batch: PaLM's z-loss on the log partition,
DeepSeek's router balancing and balance loss, the multi-token prediction
depths, and V3.2's lightning indexer, whose KL the attention layers compute and
record when the objective opens their `indexer` collection (`IndexerTraining`
names the phase). `predict` returns the scores, the logits and named layers'
states for a distillation. Evaluation returns teacher-forced per-token scores
for streaming perplexity. The separate preview hook writes text from a fixed
prompt once per event.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.typing import ArrayLike

from dew._coordination import agreed
from dew._records import JSON
from dew.artifacts import Artifact, TextSamples, TokenScores
from dew.batch import (
    BLOCKS_FIELD,
    COORDINATES_FIELD,
    DOCUMENTS_FIELD,
    FROZEN,
    LOOP_PASSES,
    TEXT_KEY,
    VALID_ROWS,
    Batch,
    PathFilter,
    Variables,
    counted_passes,
    freeze,
    leaves_by_path,
    loop_passes_given,
    merge,
    sown_calls,
    sown_nodes,
    thaw,
)
from dew.collective import collective_host
from dew.data.chat import ROLES_KEY, Role
from dew.inference import TextGeneration
from dew.inference.tasks import Processor, TextSettings, processor_settings
from dew.inputs import Field, InputSpec
from dew.layout import (
    Coordinates,
    field_coordinates,
    laid_coordinates,
    prefix_groups,
    real_slots,
    scored_targets,
    shifted_span,
    token_layout,
    token_positions,
)
from dew.nn.backbones.loop_gathering import query_weights
from dew.nn.backbones.loop_stopping import never_exiting
from dew.nn.categorical import TokenGate
from dew.nn.continuum import feedforward_levels
from dew.nn.cross_attention import crosses_alone
from dew.nn.flops import MissingFlopsCount, counted_flops, frozen_training_flops, parameter_flops
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs, pad_token_rows, rotate_rows
from dew.nn.inspection import INDEXER_COLLECTION, current_positions, watched_positions
from dew.nn.mla import INDEXER
from dew.nn.moe import ROUTER_COLLECTION
from dew.nn.precision import at_least_fp32
from dew.nn.progress import END, Progress, progressed
from dew.nn.protocols import (
    EXITS,
    REFINEMENT,
    BankedStacks,
    Bounded,
    CountedLogits,
    CountedLogitsTraining,
    CountedPredictions,
    CountedPredictionTraining,
    CountedSelectedLogits,
    CountedSelectedLogitsTraining,
    CrossAttending,
    DecoderTraining,
    ExitPasses,
    ForkedCalls,
    Generating,
    Lacks,
    LayerStates,
    Looped,
    LoopGathering,
    PositionCapacity,
    SteppedFeedForward,
    SteppedInContext,
    TokenModel,
    head_table,
    refuse_block_reading,
    refuse_prefix,
)
from dew.nn.scatter import slice_sequence
from dew.nn.sharding import LOGITS, abstract, constrain
from dew.objectives.base import (
    OMITTED,
    Aux,
    EMASpec,
    Exponentiated,
    Omitted,
    Pooled,
    Prediction,
    Ratio,
    Shown,
    Step,
    ended,
    merge_totals,
    model_rngs,
    observation_collections,
    read_observations,
)
from dew.objectives.lm.adaptation import (
    CARRIED,
    ChunkAdaptation,
    InContext,
    _carried_start,
    _carried_update,
    adapted_scores,
    decoded_alone,
)
from dew.objectives.lm.chunked import (
    Distilled,
    HeadRead,
    ProbabilityWeights,
    final_read,
    fused_head_loss,
    logits_cross_entropy,
    logits_support_log_probs,
    model_logits,
    read_method,
    refuse_without_logits,
    support_log_probs,
)
from dew.objectives.lm.head import HeadedObjective
from dew.objectives.lm.stacking import stacked_scores
from dew.objectives.passes import (
    PassReports,
    PassWeighting,
    PassWeights,
    ce_gate_values,
    combine_ce_terms,
    exiting,
    exits_weighed,
    map_val_passes,
    primary_val_depth,
    reported_exit_passes,
    validate_val_passes,
    with_primary_pass,
)
from dew.objectives.refinement import (
    RefinementLoss,
    mass_weighted,
    owned_masses,
    owners,
    query_at,
    query_rngs,
    refinement_metrics,
    refinement_sums,
    terms_of,
    times,
    token_documents,
    walks,
    with_term,
)
from dew.objectives.routing import ExpertBalance, RoutedStatistics, apply_routed, reduce_routed
from dew.sampling.text import Sampling

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_stack import DecoderBank

BLOCKS_KEY = "text_block_groups"
"""Batch key `[B, seq_len + 1]` int32 block ids are read under, written by `dew.data.steps.blocks.Blocks`."""


@dataclass(frozen=True)
class IndexerTraining:
    """One stage of training DeepSeek-V3.2's lightning indexer.

    These are the two stages of the continued pre-training (arXiv 2512.02556,
    section 2.1.1):

    - `warmup` trains a fresh indexer alone. The model runs dense attention with
      the indexer scoring next to it (an mla mixer with the indexer's heads and no
      top-k), every other weight is frozen, and the loss is the KL of the indexer's
      softmax from the dense attention distribution over every allowed key.
    - `sparse` trains everything. The model selects its top-k keys (a mixer with
      `index_topk`), the cross entropy trains the main weights, and the KL over the
      selected keys alone trains the indexer, whose inputs are detached so that
      neither loss reaches the other's weights.

    `weight` scales the KL term (MaxText's `indexer_loss_scaling_factor`), the KL
    per counted query, which the loss adds beside the cross entropy per counted
    target, each over its own count (row 13705). The reference sets the
    indexer's pace with its learning rate: 1e-3 for the 1000 warm-up steps and
    7.3e-6 for the sparse stage.

    MSA's index branch (block-selected attention, `selection="msa"`, arXiv
    2606.13392) trains in the sparse phase alone, by the same KL over the
    tokens it selected, its main branch the detached target
    (`block_sparse.msa_query_kls`, the paper's auxiliary loss); `weight` is that
    loss's coefficient. It has no dense warm-up.
    """

    phase: Literal["warmup", "sparse"]
    weight: float = 1.0

    def __post_init__(self):
        if self.phase not in ("warmup", "sparse"):
            raise ValueError(
                f"the indexer trains in the 'warmup' or the 'sparse' phase, "
                f"not {self.phase!r}")
        if self.weight <= 0:
            raise ValueError(
                f"weight scales the indexer's KL, so it is positive, got "
                f"{self.weight}")


def _check_reads(model: nn.Module) -> None:
    """Refuse a model next-token scoring cannot read.

    A state may see only the tokens up to its own, so a model that says its
    states attend both ways (`TokenModel`) is refused, and so is a loop whose
    row's exit pools its tokens (`Loop.exit_by='row'`). The loss scores the
    final states through the head (`chunked.reads_states`), or else the
    logits a model gives from its tokens (`Logits`).
    """
    if isinstance(model, TokenModel) and not model.causal:
        raise Lacks("causal", "LMObjective requires a causal model for next-token likelihoods")
    loop = model.loop if isinstance(model, Looped) else None
    if loop is not None and loop.exit_gate and loop.exit_by == "row":
        raise ValueError("a row's exit pools its later tokens into its earlier tokens' passes, and an LM "
                         "scores each token causally: exit by token (Loop.exit_by='token')")
    refuse_without_logits(model, "LMObjective")


def _streamed_depths(model: nn.Module) -> bool:
    """Say whether the prediction depths carry their own residual streams (`DecoderTraining`)."""
    return isinstance(model, DecoderTraining) and model.mtp_hyper_connections is not None


ADAPTATION_WEIGHTED = "adaptation_token_weights"
"""Training-record key versioning probability-weighted inner `ChunkAdaptation` steps (rows 18771, 18849):
explicitly recorded as a boolean on new checkpoints; for markerless pre-version checkpoints, resolved from
explicitly bound migration provenance, saved `artifact["adaptation"]` (`InContext.token_weights`), or saved
checkpoint `environment["revision"]` ancestry, and refused only when none identifies the arithmetic."""

def _needs_adaptation_entry(entry: JSON) -> bool:
    return (isinstance(entry, dict) and entry.get("token_weights") is not None
            and ADAPTATION_WEIGHTED not in entry)


def needs_adaptation_provenance(training: JSON) -> bool:
    """Whether a saved `training` record has `token_weights` without `ADAPTATION_WEIGHTED`."""
    return isinstance(training, dict) and (
        _needs_adaptation_entry(training) or _needs_adaptation_entry(training.get("student"))
    )


_CLEAN_ADAPTATION_REVISIONS: Mapping[str, bool] = MappingProxyType({
    # Clean published `main` commits with weighted markerless inner `ChunkAdaptation`.
    "1cab4e936271c6d5a0cbc4a10dbe5a0437fe04a7": True,
    "ef38cf5613dc1c973d6c77fe8269670b7746611e": True,
    "c6edd9628db3deb8659f9e37f4a1a22e3b662c0c": True,
    "6360f0bc5367076cd91901f2a8989d3780c0586e": True,
    "6286a2a27c5cfe3a99430f534331929ad36273f8": True,
    "44441ff3e8e83aaa4cae58fdb04848061fd3ebae": True,
    # Clean published `main` commits with `ProbabilityWeights` before inner `ChunkAdaptation` weighting.
    "155e95badca45e8922a2e47de73a6941f62341ba": False,
    "637e14ef558983325562f01986dfa53053fbd7b9": False,
    "7ec6c5f61200bf5a3f00bb8294892039d6accbf6": False,
    "715f348e0e8fdd0db98ef4e546f3b7c1bbf670eb": False,
    "395869f74ad271e117398a883abc65723040fa07": False,
    "edaf169a24cff4149694134b3f7644928511e264": False,
    "e4bdb401dcb03d85037412fe8c2f79739aeb4b2b": False,
    "dda2d07c682b679f90c8c3e179ba508215dcdb8a": False,
    "fd1e25618feca44c6927f4990b688b8fd76da107": False,
    "9cd0865edc5592ea7205d73eccfa553b3373c0aa": False,
    "364bc026fafb3ceb5803e2486f1bcb82267f1087": False,
    "c73e05f1fc586c6b77565bed7483f135db0df4f1": False,
    "7b4d6c33c8130499e1bd56c0167df51533881b20": False,
    "4fd70027f2f7e33171d8283d34fed3160539799f": False,
    "201198ffeba66a4097ff8d0e9638bb713112d308": False,
    "8e97ace5a7985760ff8353394cfc74bf839b1aa5": False,
    "a3976003263adbc2bda70d1be9ccac7a51d743de": False,
    "20cc44bc1b7beee10b8848acb08043af7672e71e": False,
    "a65015736d00cfbdb588f45d67b30c788ed9e80a": False,
    "f50ed6cd12ca5ce64dbfde45ed56119041f04031": False,
    "a96e48b1fd54d56ca556450d54599d8953de902c": False,
    "520589e9283c066552656834dde4db6075246a7c": False,
    "13a72165c267f7bf4d6514424c8564faca215b0d": False,
})
"""Known clean published revisions spanning markerless `ProbabilityWeights` + `ChunkAdaptation` saves,
resolved without shelling out to Git so wheel installs and checkouts behave identically (row 18947)."""


def with_adaptation_provenance(training: JSON, artifact: JSON, *,
                               weighted: bool | None = None,
                               clean_revision: str | None = None) -> JSON:
    """Populate missing `ADAPTATION_WEIGHTED` on a markerless saved `training` record strictly from
    save-owned evidence: (1) a generation-bound explicit provenance declaration (`weighted`,
    `bind_adaptation_weighted`), (2) saved `artifact["adaptation"]` (`InContext.token_weights`), or
    (3) a verified clean saved writer revision (`clean_revision` in `_CLEAN_ADAPTATION_REVISIONS`); leave
    absent for dirty, unknown, or unversioned writers so exact resume refuses until explicitly bound
    (rows 18771, 18849, 18947)."""
    if not needs_adaptation_provenance(training):
        return training
    authoritative: bool | None = None
    if (isinstance(artifact, dict) and "unrecorded" not in artifact
            and isinstance(artifact.get("adaptation"), dict)):
        from dew.registry import from_record

        from .adaptation import InContext

        authoritative = from_record(InContext, artifact["adaptation"]).token_weights is not None
    if authoritative is None and clean_revision is not None:
        authoritative = _CLEAN_ADAPTATION_REVISIONS.get(clean_revision)
    if authoritative is not None:
        if isinstance(weighted, bool) and weighted != authoritative:
            raise ValueError(
                f"explicit adaptation_weighted binding ({weighted}) conflicts with save-owned "
                f"adaptation provenance ({authoritative})"
            )
        resolved: bool | None = authoritative
    else:
        resolved = weighted if isinstance(weighted, bool) else None
    if resolved is None:
        return training
    assert isinstance(training, dict)
    out: dict[str, JSON] = dict(training)
    if _needs_adaptation_entry(out):
        out[ADAPTATION_WEIGHTED] = resolved
    if _needs_adaptation_entry(out.get("student")):
        student = out["student"]
        assert isinstance(student, dict)
        out["student"] = {**student, ADAPTATION_WEIGHTED: resolved}
    return out

RECORDED_SINCE: Mapping[str, JSON] = MappingProxyType({
    "token_weights": None, "ce_gate": "none", "additive": False, "shared_frozen": []})
"""The settings a token scorer's training record states (`Objective.training_record`) that a record written
before it states none of, each the value such a run had: its targets' weighting, none
(`dew.training.startup.predated`)."""


type Weighs = Callable[[Callable[[jax.Array], jax.Array]], jax.Array]
"""How a loss combines its cross entropies into its per-token term, given what each is weighed by (a language
model's `_targets_weighed`)."""


def _check_terms(model: nn.Module, *, mtp_weight: float | None, z_loss: float) -> None:
    """Refuse a weight the term it scales cannot carry.

    The checks run in the order the constructor takes the arguments. The
    prediction depths' cross entropy is weighted positively or left out. The
    depths have to exist for a weight on them to move anything. The log
    partition's weight is finite and nonnegative.
    """
    if mtp_weight is not None:
        depths = model.num_nextn_predict_layers if isinstance(model, DecoderTraining) else 0
        if depths < 1:
            raise ValueError(
                "mtp_weight scales the prediction depths' cross entropy, so "
                "the model needs num_nextn_predict_layers above zero")
        if mtp_weight <= 0:
            raise ValueError(
                f"mtp_weight is a positive weight on the term, got {mtp_weight}; "
                "None leaves the term out")
    if not (0 <= z_loss < float("inf")):
        raise ValueError(
            f"z_loss weights the squared log partition, so it is finite and "
            f"nonnegative, got {z_loss}; 0 adds nothing")


def _check_indexer(model: nn.Module, indexer: IndexerTraining,
                   lm_terms: Mapping[str, object]) -> None:
    """Refuse an indexer phase the model or the other terms cannot serve.

    Each phase names the attention it trains against: the warm-up learns
    the indexer beside dense attention, so its mixers carry no `index_topk`,
    and the sparse phase trains the model on the selection, so they do.
    The warm-up moves the indexer alone, so any term of the main loss asked
    for beside it would weight leaves the optimizer does not touch.
    """
    mixers = model.indexed_mixers if isinstance(model, DecoderTraining) else ()
    if not mixers:
        raise ValueError(
            "indexer training needs a mixer that carries an indexer: an mla mixer with the indexer's "
            "index_n_heads and index_head_dim, or block-selected attention by MSA's selection")
    sparse = {mixer.sparse for mixer in mixers}
    if indexer.phase == "warmup" and sparse != {False}:
        raise ValueError(
            "the warm-up keeps dense attention while the indexer "
            "learns it, so its mixers name no index_topk")
    if indexer.phase == "sparse" and sparse != {True}:
        raise ValueError(
            "the sparse phase trains the model on its selection, so "
            "its mixers name an index_topk")
    if indexer.phase == "warmup":
        asked = sorted(name for name, value in lm_terms.items() if value is not None)
        if asked:
            raise ValueError(
                f"the warm-up trains the indexer alone, so {', '.join(asked)} "
                "would move nothing")


def _is_indexer(path: tuple[str, ...]) -> bool:
    return INDEXER in path


def _indexer_kls(sown: Variables) -> list[jax.Array]:
    """Collect every attention layer's sown per-query indexer KL.

    Each is `[B, S]`, and they come back in the tree's key order.
    """
    kls: list[jax.Array] = []
    for _, node in sown_nodes(sown, "kl"):
        (kl,) = node["kl"]
        kls.append(kl)
    return kls


def _with_columns(prepared: ModelInputs, columns: Mapping[str, jax.Array | np.ndarray | Coordinates]
                  ) -> dict[str, jax.Array | np.ndarray | Coordinates]:
    """`prepared`'s token fields with a batch's packing `columns` beside them, a field named both ways
    refused; a layout given both as coordinates and as flat fields is refused where it is read
    (`dew.layout.laid_coordinates`)."""
    for name in columns:
        if name in prepared.token_fields:
            raise ValueError(f"{name} must come from either ModelInputs or the packing column")
    return {**prepared.token_fields, **columns}


def _predicted(states: jax.Array, before: jax.Array) -> jax.Array:
    """`states` `[B, S, ...]` read at each target's predecessor's slot `before` `[B, T]`
    (`Forks.predecessors`, a row's first token's -1 read as its first slot, which scores nothing), using
    `gather_positions` so Explicit sequence-split `states` gather cleanly onto `before`'s placement
    (row 18806)."""
    from dew.nn.scatter import gather_positions

    return gather_positions(states, jnp.maximum(before, 0), like=before)


def _target_predecessors(laid: Coordinates | None) -> jax.Array | None:
    """Each target's predecessor's slot among the inputs `[B, S - 1]` of the rows `laid` lays out where they
    carry forks or a tail of finals (`_predicted_by_slot`, `Coordinates.predecessors`: a document's first
    target its parent's last), read from its states by `_predicted`; None where the ids shift by one."""
    if laid is None or not _predicted_by_slot(laid):
        return None
    from dew.nn.scatter import slice_sequence

    return slice_sequence(laid.predecessors(), 1)


def _finals(fields: Mapping[str, jax.Array | np.ndarray | Coordinates]) -> int:
    """The trailing slots of the rows `fields` lay out that hold targets alone (`Coordinates.finals`): 1
    for rows whose ids shift by one. Every slot before them is an input, every slot after the first a
    target, the one reading of a row's inputs."""
    laid = laid_coordinates(fields)
    return 1 if laid is None else laid.finals


def _predicted_by_slot(laid: Coordinates | None) -> bool:
    """Whether each target of rows laid out by `laid` is scored from its predecessor's slot
    (`Coordinates.predecessors`): where they carry forks or a tail of finals, not where ids shift by one."""
    return laid is not None and (laid.forks is not None or laid.finals > 1)


def _inputs(prepared: ModelInputs) -> ModelInputs:
    """The rows' inputs: their slots before their finals (`_finals`), with every token field."""
    return prepared.slice_tokens(stop=-_finals(prepared.token_fields))


def _prepared(tokens: ModelInputs | jax.Array, coordinates: Coordinates | None = None,
              block_groups: jax.Array | None = None) -> ModelInputs:
    """The rows as `ModelInputs`, bare ids cast to int32, their packing among the token fields, their
    layout one `coordinates` field (`ModelInputs.laid`).

    A packed batch from a data pipeline carries its windows' `coordinates`
    (`dew.layout.Coordinates`, the packer's), and a rollout's its rows'. A
    batch's `block_groups` (a prefix run's blocks) come the same way. Either
    comes beside the ids or in the `ModelInputs` (`_with_columns`).
    Everything after reads the packing off what this returns
    (`dew.layout.token_layout`).
    """
    prepared = tokens if isinstance(tokens, ModelInputs) else ModelInputs(jnp.asarray(tokens, jnp.int32))
    columns = {name: column for name, column in ((COORDINATES_FIELD, coordinates),
                                                 (BLOCKS_FIELD, block_groups)) if column is not None}
    return dataclasses.replace(prepared, token_fields=_with_columns(prepared, columns)).laid()


def prompt_batch(prompt: Sequence[int] | Sequence[Sequence[int]]) -> ModelInputs:
    """One prompt's ids, or several prompts of any lengths, as one left-padded
    request (`pad_token_rows`): its rows, and an attention mask where they differ."""
    rows = ([np.asarray(prompt).tolist()] if np.ndim(prompt[0]) == 0
            else [np.asarray(row).tolist() for row in prompt])
    tokens, fields = pad_token_rows(rows)
    return ModelInputs(jnp.asarray(tokens), {name: jnp.asarray(value) for name, value in fields.items()})


@dataclass(frozen=True)
class Samples:
    """Settings for the text preview drawn once per event.

    Prompts hold token IDs; several prompts may differ in length, and are
    left-padded together (`pad_token_rows`). This display
    count does not limit the teacher-forced scoring population. A budget of 0
    draws no preview but keeps `sampling` as the policy the run records and
    publishes.
    """
    prompt: Sequence[int] | Sequence[Sequence[int]]
    max_new_tokens: int
    sampling: Sampling = dataclasses.field(default_factory=Sampling)
    decode: Callable[[list[int]], str] = lambda ids: str(ids)


def _unpadded(values: jax.Array, padding: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Undo a left alignment on scored rows, and mark the slots that scored.

    `values` were scored over rows whose real tokens had been moved down to
    position zero by `padding` places. They come back to the columns they
    were scored for, beside a mask that is true where the row held a real
    token rather than padding.
    """
    restored = rotate_rows(values, -padding)
    valid = jnp.arange(restored.shape[1])[None, :] >= padding[:, None]
    return restored, valid


def text_columns(batch) -> dict[str, jax.Array | np.ndarray | Coordinates]:
    """The packing columns a batch carries beside its `text` rows, by the token field each is: its
    `text_coordinates` and `text_block_groups`, a column the batch leaves out or holds as None absent. The
    one reading of them, which the loss (`batch_text`) and the host's counts (`_token_geometry`) convert
    each its own way; a batch laid out in the flat fields of old is refused."""
    stale = sorted({"text_segment_ids", "text_positions"} & set(batch))
    if stale:
        raise ValueError(f"a packed batch lays its documents out in text_coordinates "
                         f"(dew.layout.coordinates), not {', '.join(stale)}")
    named = ((COORDINATES_FIELD, "text_coordinates"), (BLOCKS_FIELD, BLOCKS_KEY))
    return {name: batch[key] for name, key in named if batch.get(key) is not None}


def batch_text(batch) -> ModelInputs:
    """The batch's `text` rows as `_prepared` gives them, its packing columns (`text_columns`) folded in."""
    columns = text_columns(batch)
    laid, blocks = columns.get(COORDINATES_FIELD), columns.get(BLOCKS_FIELD)
    return _prepared(batch[TEXT_KEY], coordinates=None if laid is None else jax.tree.map(jnp.asarray, laid),
                     block_groups=None if blocks is None else jnp.asarray(blocks, jnp.int32))


def prefixed_fields(fields: Mapping[str, jax.Array | np.ndarray | Coordinates], shape: tuple[int, ...],
                    prefix: int | Literal["prompt"] | None, roles, *,
                    xp=jnp) -> Mapping[str, jax.Array | np.ndarray | Coordinates]:
    """`fields` with the blocks a prefix run reads where they carry none: each document's first `prefix`
    places (`prefix_blocks`), or under "prompt" its tokens before its first assistant token, read from the
    rows' `roles` (`role_blocks`). A run's prefix is its loss's mask whatever built the batch, a precompiled
    loader or a raw stream included, so the blocks it trains on are the ones it serves; the data stage
    `Blocks` writes the same. `shape` is the rows' `[B, S]`, `xp` the array module (the host's counts read
    numpy, the loss jax.numpy)."""
    if prefix is None or BLOCKS_FIELD in fields:
        return fields
    _, documents = token_layout(fields, xp=xp)
    real = real_slots(fields, shape, xp=xp)
    if prefix == "prompt" and roles is None:
        raise ValueError(f"a prompt prefix run reads each row's roles ({ROLES_KEY}) to find its "
                         "prompt, and this batch has none")
    positions = token_positions(fields, xp=xp)
    groups = prefix_groups(xp.ones(shape, xp.int32) if documents is None else documents, real, prefix,
                           positions=positions, roles=roles, assistant=Role.ASSISTANT, xp=xp)
    return {**fields, BLOCKS_FIELD: groups}


def text_preview[S](phase: str, setup: Callable[[], S | None],
                     generate: Callable[[S], tuple[ArrayLike, ArrayLike | None, ArrayLike | None]],
                     decode: Callable[[list[int]], str] | None) -> TextSamples | None:
    """A text preview, on every process: agree on `setup`, generate from what
    it returns the rows, which of their slots are real (None for all), and the
    ids of the prompt they continue (None for none), gather them to process
    zero's host (`collective_host`, held by the first), and decode each row's
    real ids into `TextSamples` there. The other processes return None, as
    every process does when `setup` returns None, which draws no preview.
    Without `decode`, the artifact holds the ids alone."""
    prepared = agreed(f"{phase} setup", setup)
    drawn = agreed(f"{phase} generation", lambda: None if prepared is None else generate(prepared))
    drawn = collective_host(drawn, phase=phase, held_by="first")
    if drawn is None:
        return None
    tokens, real, prompt = drawn
    rows = np.asarray(tokens)
    if decode is None:
        return TextSamples(tokens=rows)
    kept = np.ones(rows.shape, bool) if real is None else np.asarray(real, bool)
    return TextSamples(tokens=rows, prompt="" if prompt is None else decode(np.asarray(prompt).tolist()),
                       texts=tuple(decode(row[keep].tolist()) for row, keep in zip(rows, kept, strict=True)))


def _global_qk_max(qk) -> jax.Array | None:
    """Return the largest per-head maximum anywhere in the sowed `qk` dict, every call of a layer's
    (`sown_calls`, a looped layer's passes).

    None when no layer sowed one.
    """
    found = [jnp.max(logged) for _, (logged,) in sown_calls(qk, "max_logits")]
    return jnp.max(jnp.stack(found)) if found else None


_ROUTED = "routed"
"""Where a run that carries its continuum level holds the router counts among its effects, beside what
the level moved (`CARRIED`)."""


class _Scored(NamedTuple):
    """One scoring of a batch (`LMObjective._scored_loss`): the loss's statistics and reports, the
    token scores they came from, and each token's share of the prediction's total, `[B, seq_len]`,
    before its row's weight: its counted cross entropy and z-loss and the prediction depths' terms at
    the position that predicts them, each weighted as the total weighs it."""

    statistics: Ratio | RoutedStatistics
    aux: Aux[Variables]
    scores: Scores
    units: jax.Array


class Scores(NamedTuple):
    """The per-token results `LMObjective.token_scores` computes over a `[B, seq_len + 1]` batch.

    `losses`, `weights` and `log_z` are `[B, seq_len]`: the next-token cross
    entropy, 1 where the target counts, and the log partition of each prediction's
    distribution (what PaLM's z-loss squares). `correct` is 1 where the argmax was
    the target, and None unless the objective reports `token_accuracy`. `hidden` is
    the `[B, seq_len, D]` final states the head scored, or the `[B, seq_len, vocab]`
    logits of a model that gives them only from its tokens (`chunked.reads_states`),
    and `layers` the states of
    the layers `token_scores` was asked for, in that order. `routing` is what the
    routers recorded, `depths` the prediction depths' (losses, weights, total)
    triples, `qk` the attention layers' per-head logit maxima, and `indexer`
    their per-query indexer KL; each is None or empty unless its flag asked for
    it. `total` is the weighted sum of the losses and the z-loss
    (`chunked.fused_head_loss`), and a depth's total its losses' weighted sum,
    where `token_scores` was asked for the sums alone (`z_loss`): then only
    the totals carry a gradient. Otherwise they are None. `logits` is the
    `[B, seq_len, vocab]` logits the losses were scored from, where
    `token_scores` was asked for them, else None. `moved` is how far a
    continuum level that a run carries moved in context (`Adapted.moved`), else
    None. `exits` is a looped decoder's per-pass losses `[B, seq_len]`, the last
    pass's `losses`, its exit gate's logits `[B, seq_len, 1]` (none without a
    gate) and, where `correct` is, whether each pass's prediction was right, where
    `token_scores` was asked for them, else None.
    """

    losses: jax.Array
    weights: jax.Array
    log_z: jax.Array
    correct: jax.Array | None
    hidden: jax.Array
    layers: tuple[jax.Array, ...]
    routing: dict | None
    depths: list
    qk: Variables | None
    indexer: dict | None
    total: jax.Array | None = None
    logits: jax.Array | None = None
    inspected: Variables | None = None
    moved: Mapping | None = None
    exits: tuple[tuple[jax.Array, ...], tuple[jax.Array, ...], tuple[jax.Array, ...] | None,
                 tuple[jax.Array | bool, ...]] | None = None
    amax: Variables | None = None
    """What the delayed-scaling NVFP4 projections recorded (`dew.nn.dense.NVFP4_AMAX`), where `token_scores`
    was asked for it (`amax`), else None."""
    refinement: dict | None = None
    """What the forward sowed of its residual-read walk (`dew.nn.protocols.REFINEMENT`), where `token_scores`
    was asked for it (`refinement`), else None."""
    distilled: Distilled | None = None
    """A frozen teacher's reading its caller's head scoring gave beside the losses (`token_scores`'
    `terms`, `chunked.head_distillation`), else None."""


def _refuse_stacked(collections: Sequence[str], *, depths: bool, layers: Sequence[int], routes,
                    conditioned: bool) -> None:
    """Refuse what a decoder stepping its own feed-forward blocks in context (`ChunkAdaptation.layers`)
    cannot score: its trunk runs chunk by chunk through its decode cache (`dew.objectives.lm.stacking`),
    which gathers no collection (`routing`, `qk_stats`, `indexer`, `watched`), keeps no layer's states
    and no prediction depth's inputs, replays no rollout's experts and reads no conditioning. Its head
    reads the whole logits, a summed loss's z-loss from their log partition (`_scored_loss`)."""
    asked = [name for name, given in (("collections", bool(collections)), ("depths", depths),
                                      ("layers", bool(layers)), ("routes", routes is not None),
                                      ("conditioning", conditioned)) if given]
    if asked:
        raise ValueError(f"a decoder stepping its own feed-forward blocks in context runs chunk by chunk "
                         f"through its decode cache, which gathers no collection, keeps no layer's or "
                         f"prediction depth's states, replays no experts and reads no conditioning: "
                         f"{asked} are asked")


def _phase_filter(model: nn.Module, indexer: IndexerTraining | None,
                  terms: Mapping[str, object]) -> PathFilter | None:
    """The leaves an indexer phase trains, once it is checked against the
    main loss's `terms`: the warm-up trains the indexer alone and refuses
    every term. None trains what the starting variables leave in `params`."""
    if indexer is None:
        return None
    _check_indexer(model, indexer, terms)
    return _is_indexer if indexer.phase == "warmup" else None


_DEFAULT_SAMPLING = Sampling()


def _replayed(routes: tuple[jax.Array | Mapping[str, jax.Array], jax.Array | None], finals: int) -> dict:
    """A rollout engine's expert choices `routes` (`TokenScorer.token_scores`') as the model replays them: the
    last id is never forwarded, so its row drops with it, from each site's record where the record is keyed by
    site (`dew.nn.inputs.LayerInputs.experts`), and from the covered ids' marks where given."""
    routed, covered = routes
    replay = {"routed_experts": jax.tree.map(lambda record: jnp.asarray(record)[:, :-finals], routed)}
    return replay if covered is None else {**replay, "routed": jnp.asarray(covered, bool)[:, :-finals]}


class TokenScorer(HeadedObjective[Ratio | RoutedStatistics, Variables]):
    """Scores a causal decoder's tokens: the machinery the LM, preference and
    policy losses share, without a loss of its own. Each loss passes `token_scores` the run's progress
    (`passes_progress`).

    It holds the decoder (`model`, a loaded source among them, with
    `variables` and `processor` overriding its own through
    `Objective.bind_model`), the row length `seq_len`, which a batch's rows may exceed up to the
    model's own context (`context`), and how the head is scored: `head_chunks` and `head_tile`, the
    head policy every token objective takes (`dew.objectives.lm.head`; `LMObjective` describes each).
    `samples` draws previews. `balance` trains the routers of a mixture as
    `ExpertBalance` describes (`dew.objectives.routing`), which every scorer
    composes. A loss built on it keeps no average unless it sets `ema`;
    `LMObjective` adds the language-model terms and loss, and the options
    only they read, `pad_id` and `token_accuracy`.
    """

    resumable: ClassVar[tuple[str, ...]] = ("seq_len", "context")
    """Its rows' length, which a later phase of a run may raise (a curriculum's longer rows), and the context
    it derives from it (`context`)."""

    untraced: ClassVar[Mapping[str, str]] = {
        "samples": "its preview's budget and sampling (`preview`, `task_settings`), which its loss, draw and "
                   "optimizer do not read",
        "_prompt": "its preview's prompt (`preview`), which its loss, draw and optimizer do not read"}

    saved_task = TextGeneration
    settings = TextSettings
    shown: Mapping[str, Shown] = {"ce": Shown(better="lower"), "perplexity": Shown(better="lower"),
             "token_accuracy": Shown(better="higher", percent=True)}

    counts_tokens = True
    passes_progress = True
    _counts_own_flops: ClassVar[bool] = False

    loss_role: Role | None = None
    """The role whose targets alone count (`LMObjective`); None counts every target."""

    token_weights: ProbabilityWeights | None = None
    """Its weighting of each target's cross entropy by that target's probability (`ProbabilityWeights`);
    None weighs none."""

    prefix: int | Literal["prompt"] | None = None
    """The prefix run's blocks (`LMObjective`): a document's first tokens, or its prompt; None is causal."""

    exit_entropy: float | None = None
    """The exit objective's entropy weight (`LMObjective`), under which the head scores every pass of a looped
    decoder; None scores its last pass alone."""

    pass_weights: PassWeights | None = None
    """How the loss weighs a looped decoder's passes (`LMObjective`), the head scoring each pass's exit;
    None scores its last pass alone."""

    mtp_weight: float | None = None
    """The multi-token prediction depths' weight (`LMObjective`); None trains none."""

    pad_id: int | None = None
    """The id whose targets never count (`LMObjective`); None counts every id."""

    token_accuracy: bool = False
    """Whether `token_scores` marks each prediction by default (`LMObjective`'s token accuracy).
    A policy or preference loss reports none, and asks for the marks where it scores them."""

    adaptation: ChunkAdaptation | None = None
    """How the model's continuum level steps in context by the loss it scores (`LMObjective`);
    None reads the level as it is trained."""

    _adaptation_weighted: bool = True
    """Whether inner `ChunkAdaptation` steps read `self.token_weights` (False only when resuming a legacy
    checkpoint saved without `ADAPTATION_WEIGHTED`, row 18771)."""

    refinement: RefinementLoss | None = None
    """The residual-read loop's refinement term beside the prediction (`dew.objectives.refinement`); None
    trains none."""

    scored_fields: ClassVar[tuple[str, ...] | None] = None
    """The batch fields `_evaluation_scores` reads, which alone enter its compiled program (`evaluate`),
    so a batch's other fields (rollouts, rewards) neither enter it nor key it; None passes the batch whole."""

    def evaluate(self, params, batch, step: Step):
        """The base's scores (`Objective.evaluate`) over the `scored_fields` of `batch`."""
        if self.scored_fields is not None:
            batch = {name: batch[name] for name in self.scored_fields}
        return super().evaluate(params, batch, step)

    def __init__(self, model, seq_len: int, *, head_chunks: int = 4,
                 head_tile: tuple[int, int] | Literal['whole', 'tiled'] | None = None,
                 samples: Samples | None = None, variables: Variables | None | Omitted = OMITTED,
                 balance: ExpertBalance | None = None,
                 processor: Processor | None | Omitted = OMITTED):
        """Bind the decoder and set how its tokens are scored; the class docstring describes each argument."""
        self.eos_token_ids = ended(model, OMITTED)
        model = self.bind_model(model, variables=variables, processor=processor)
        _check_reads(model)
        self.model = model
        self.seq_len = seq_len
        # A row longer than its positions cover would read past a learned table, which clamps silently.
        capacity = model.position_capacity if isinstance(model, PositionCapacity) else None
        if capacity is not None and seq_len > capacity:
            raise ValueError(f"{seq_len}-token rows read past the {capacity} places {type(model).__name__}'s "
                             "positions cover")
        # A schedule's later stage may read longer rows, up to what the model declares it holds and no
        # further than its learned positions cover: a cache resized past a learned table
        # (`with_cache_capacity`) keeps the table's rows.
        declared = model.max_seq_len if isinstance(model, Bounded) else None
        context = seq_len if declared is None else max(seq_len, declared)
        self.context = context if capacity is None else min(context, capacity)
        self.use_head(head_chunks, head_tile)
        self.samples = samples
        self.balance = balance
        self.inputs = InputSpec(sample=Field.indexing(TEXT_KEY, (self.context + 1,), self.model,
                                                      variable_axes=(0,)))
        if samples is not None and samples.max_new_tokens > 0:
            self._prompt = prompt_batch(samples.prompt)

    @property
    def reads_pass_counts(self) -> bool:
        """Its loss runs its model at a microbatch's count (`token_scores`' `loop_passes`), but where an
        adaptation steps the decoder's own layers chunk by chunk (`ChunkAdaptation.layers`) through its decode
        cache, whose loop runs no count given per call (row 12300)."""
        return ((self.adaptation is None or not self.adaptation.layers)
                and not (self.refinement is not None and self.refinement.needs_fixed_count))

    def counted_forward(self, module: nn.Module) -> str | None:
        """The method its loss reads `module` by (`chunked.read_method`), which takes a call's count."""
        return read_method(module)

    def reduce_loss(self, stats: Ratio | RoutedStatistics) -> tuple[jax.Array, jax.Array]:
        """The objective value of the statistics, with the router terms `balance` adds (`reduce_routed`)."""
        return reduce_routed(self.balance, stats)

    def apply_effects(self, variables: Variables, effects: Variables) -> Variables:
        """`variables` with the router counts `balance` took applied, once per committed update, and what
        a run that carries its continuum level carries on (`_carried_update`)."""
        if CARRIED not in effects:
            return apply_routed(self.balance, variables, effects)
        routed = effects.get(_ROUTED)
        return {CARRIED: _carried_update(variables[CARRIED], effects[CARRIED]),
                **({} if routed is None else apply_routed(self.balance, variables, routed))}

    def _missing_flops(self, model) -> str | None:
        """What the forward and training counts both lack, or None."""
        if not self._counts_own_flops:
            return f"{type(self).__name__} needs counts for its auxiliary model forwards"
        if not isinstance(model, CountedLogits):
            return f"{type(model).__name__} does not declare logits_flops for the LM head"
        if self.mtp_weight and not isinstance(model, CountedPredictions):
            return f"{type(model).__name__} does not declare prediction_flops for its MTP depths"
        if self.adaptation is not None:
            return "a continuum level stepped in context has no count of its windows' gradients"
        return None

    @staticmethod
    def _text_layout(batch: Batch):
        raw = batch[TEXT_KEY]
        prepared = raw if isinstance(raw, ModelInputs) else ModelInputs(raw)
        return prepared.tokens, _with_columns(prepared, text_columns(batch))

    def loop_input_shape(self, batch: Batch) -> tuple[int, int] | None:
        if self.inputs is None or self.adaptation is not None:
            return None
        if self.inputs.sample.key != TEXT_KEY:
            return self._input_shape(np.shape(batch[self.inputs.sample.key]), 1)
        tokens, fields = self._text_layout(batch)
        return self._input_shape(np.shape(tokens), _finals(fields))

    def _token_geometry(self, batch: Batch
                        ) -> tuple[np.ndarray, Mapping[str, jax.Array | np.ndarray | Coordinates]]:
        tokens, fields = self._text_layout(batch)
        return np.asarray(tokens), fields

    def _counted_tokens(self, tokens, fields):
        """Host input geometry: each real token, and the documents."""
        valid = real_slots(fields, tokens.shape, xp=np)
        if self.pad_id is not None:
            valid = valid & (tokens != self.pad_id)
        return valid, token_layout(fields, xp=np)[1]

    def scored_tokens(self, batch: Batch) -> np.ndarray:
        """Each row's targets the loss scores (`scored_targets`), its `loss_role`'s alone."""
        return self._prediction_lengths(batch)

    def row_tokens(self, batch: Batch) -> int | None:
        """Each row's targets, of the ids under the field the scorer reads (`inputs`): every sequence a
        row holds (a preference pair's two) has one fewer than its ids."""
        if self.inputs is None:
            return None
        *sequences, ids = self.inputs.sample.held(batch)
        return math.prod(sequences) * (ids - 1)

    def real_lengths(self, batch: Batch) -> np.ndarray:
        """Count inputs before the finals by document, separately on each row."""
        tokens, fields = self._token_geometry(batch)
        valid, documents = self._counted_tokens(tokens, fields)
        finals = _finals(fields)
        return self._row_lengths(valid[:, :-finals], None if documents is None else documents[:, :-finals])

    @staticmethod
    def _row_lengths(valid, documents) -> np.ndarray:
        if documents is None:
            return np.sum(valid, axis=-1, dtype=np.int64)
        lengths = []
        for row, visible in zip(documents, valid, strict=True):
            _, counts = np.unique(row[visible], return_counts=True)
            lengths.extend(counts)
        return np.asarray(lengths, np.int64)

    def _counted_trunk(self, model):
        """The trunk a count reads (`model`, the objective's where None) as the loss runs it: every pass
        leaving through the coda where the loss scores each exit. A trunk the counts cannot cost is
        refused (`MissingFlopsCount`)."""
        model = self.model if model is None else model
        missing = self._missing_flops(model)
        if missing is not None:
            raise MissingFlopsCount(missing)
        return self._scored_trunk(model)

    def _scored_trunk(self, model):
        """An exit-scored walk and its queries must accept the same held parameters: `model` as a training
        step runs it (`_weighing`)."""
        return exiting(model, self._weighing(train=True)) if self._reads_exits(model) else model

    def _weighing(self, *, train: bool) -> PassWeights | None:
        """The weights whose passes a step's exits run (`exits_weighed`), a validation's every pass."""
        return exits_weighed(self.pass_weights, every=not train, exit_entropy=self.exit_entropy,
                             refinement=self.refinement)

    def model_flops(self, model, batch: Batch) -> float:
        """Hidden states plus predictions within real documents; never padded logits."""
        model = self._counted_trunk(model)
        crossed = self._context_flops(model, batch)
        lengths = self._prediction_lengths(batch)
        heads = self._head_passes(model) * model.logits_flops(lengths)
        count = counted_flops(model, self.real_lengths(batch)) + heads + crossed
        return count + (model.prediction_flops(self.real_lengths(batch),
                                               prediction_lengths=self._prediction_rows(model, batch))
                        if self.mtp_weight else 0)

    def training_flops(self, model, batch: Batch) -> float:
        """The adapted trunk and prediction head on actual token geometry."""
        model = self._counted_trunk(model)
        crossed = self._context_flops(model, batch)
        targets = self._prediction_lengths(batch)
        lengths = self.real_lengths(batch)
        if self._trains_cross_attention_alone(model):
            if self.mtp_weight or self.refinement is not None:
                raise MissingFlopsCount("a frozen trunk's prediction depths and refinement query have no "
                                        "frozen training count")
            # Every trunk and head matrix frozen: its forward and its input's gradient, no weight's; so
            # too a block's reads through its layer's own matrices (`CrossBlocks.held_flops`).
            trunk = counted_flops(model, lengths)
            head = self._head_passes(model) * model.logits_flops(targets)
            return (frozen_training_flops(trunk, parameter_flops(model, lengths))
                    + frozen_training_flops(head, head)
                    + frozen_training_flops(crossed, self._context_flops(model, batch, held=True)))
        if not isinstance(model, CountedLogitsTraining):
            return super().training_flops(model, batch) + self._refinement_flops(model, lengths)
        # Every cross-attention matrix trains: its forward, its input's gradient and its own.
        heads = self._head_passes(model) * model.logits_training_flops(targets)
        count = model.training_flops(lengths) + heads + 3 * crossed
        if self.mtp_weight:
            if not isinstance(model, CountedPredictionTraining):
                raise MissingFlopsCount(f"{type(model).__name__} has no prediction_training_flops "
                                        "for adapted depths")
            count += model.prediction_training_flops(
                lengths, prediction_lengths=self._prediction_rows(model, batch))
        return count + self._refinement_flops(model, lengths)

    def _refinement_flops(self, model, lengths) -> float:
        """The refinement term's one query's training work (`refinement`): its forward and its two backward
        products, the model's `refined_flops` thrice; none without the term."""
        return 0.0 if self.refinement is None else self.refinement.work(model, lengths)

    def _head_forward_flops(self, model: CountedLogits, lengths: np.ndarray) -> float:
        return self._head_passes(model) * model.logits_flops(lengths)

    def _head_training_flops(self, model: CountedLogits, lengths: np.ndarray) -> float:
        per_pass = (model.logits_training_flops(lengths)
                    if isinstance(model, CountedLogitsTraining) else 3.0 * model.logits_flops(lengths))
        return self._head_passes(model) * per_pass

    def _head_uses_full_logits(self, model) -> bool:
        return not isinstance(model, CountedSelectedLogits) or not model.admits_output_table(self.variables)

    def _selected_head_flops(self, model: CountedLogits, lengths: np.ndarray, columns: np.ndarray, *,
                             training: bool) -> float:
        """Selected-column head FLOPs (row 17758), falling back to full head when `OutputTable` is unused."""
        if not self._head_uses_full_logits(model):
            if training and isinstance(model, CountedSelectedLogitsTraining):
                return model.selected_logits_training_flops(lengths, columns)
            if isinstance(model, CountedSelectedLogits):
                return (3.0 if training else 1.0) * model.selected_logits_flops(lengths, columns)
        return (self._head_training_flops(model, lengths) if training
                else self._head_forward_flops(model, lengths))

    @staticmethod
    def _trunk_training_flops(model: CountedLogits, lengths: np.ndarray) -> float:
        return (model.training_flops(lengths)
                if isinstance(model, CountedLogitsTraining) else 3.0 * counted_flops(model, lengths))

    def _head_passes(self, model) -> int:
        """How many passes' states the head scores: each pass's where the loss reads every exit
        (`_reads_exits`), the last's alone otherwise."""
        return self._scored_trunk(model).loop.exiting_passes + 1 if self._reads_exits(model) else 1

    def _weights_over(self, model, count: int, ran: Sequence[jax.Array | bool] = (),
                      dtype: jax.typing.DTypeLike = jnp.float32) -> Sequence[float | jax.Array]:
        """The weights of `count` exits' terms in the loss over `model`'s passes (`PassWeights.scored`), where
        it weighs them; where a count given per call ran some of them (`ran` traced), over those that ran, in
        the terms' `dtype` (`PassWeights.ran`)."""
        assert self.pass_weights is not None
        if not all(isinstance(each, bool) for each in ran):
            return self.pass_weights.ran(ran, dtype)
        return self.pass_weights.scored(model.loop.steps, count)

    def looped(self, variables: Variables) -> tuple[LoopGathering, Variables] | None:
        """`Objective.looped`: its decoder, every pass exiting where the loss scores each exit
        (`_reads_exits`), over its own tree, the objective's."""
        model = self.model
        if not isinstance(model, LoopGathering) or model.loop_gathered() is None:
            return None
        return self._scored_trunk(model), variables

    def _reads_exits(self, model) -> bool:
        """Whether the loss scores each pass's exit of `model`: under the exit objective (`exit_entropy`), or
        pass weights that weigh a pass before the last (`PassWeights.over`)."""
        if not isinstance(model, Looped) or model.loop is None:
            return False
        return self.exit_entropy is not None or (
            self.pass_weights is not None and self.pass_weights.over(model.loop.steps) is not None)

    def _prediction_rows(self, model: CountedPredictions,
                          batch: Batch) -> list[tuple[np.ndarray, np.ndarray]]:
        """A depth's real fusion inputs and scored targets differ at document boundaries.

        Every intervening input must be real; the targets are the ones the
        loss scores (`scored_targets`). Counting totals and subtracting a depth
        would join across pad holes.
        """
        tokens, fields = self._token_geometry(batch)
        valid, documents = self._counted_tokens(tokens, fields)
        depth_rows = []
        for depth in range(1, model.num_nextn_predict_layers + 1):
            span = valid.shape[1] - 1 - depth
            admitted = shifted_span(valid.shape, depth, valid=valid, segments=documents, xp=np)[
                :, :-_finals(fields)]
            segments = None if documents is None else documents[:, :span]
            scored = self._scored(np, tokens, fields, self._batch_roles(batch, np), depth)
            depth_rows.append((self._row_lengths(admitted, segments), self._row_lengths(scored, segments)))
        return depth_rows

    def _trains_cross_attention_alone(self, model) -> bool:
        """Whether this objective trains a decoder's cross-attention blocks and nothing else: its
        variables split (`FROZEN`) with every trained leaf a block's (`dew.nn.cross_attention`), as
        `Pretrained.with_cross_attention` splits a source."""
        held = self.variables
        if held is None or FROZEN not in held or not isinstance(model, CrossAttending) or (
                model.cross_attention is None):
            return False
        return crosses_alone(held["params"])

    def _context_flops(self, model, batch: Batch, held: bool = False) -> float:
        """The forward work of the cross-attention blocks over the batch's context
        (`CrossAttending.cross_flops`), each row's real tokens reading its context's, or with `held`
        the part of it done by the decoder's own matrices (`held_cross_flops`); none without
        conditioning. Media needs its own count, which raises `MissingFlopsCount`."""
        raw = batch[TEXT_KEY]
        conditioning = raw.conditioning if isinstance(raw, ModelInputs) else {}
        if not conditioning:
            return 0.0
        if (set(conditioning) - {CONTEXT, CONTEXT_LENGTHS} or not isinstance(model, CrossAttending)
                or model.cross_attention is None):
            raise MissingFlopsCount("LMObjective needs its conditioning tower's multi-sequence geometry")
        tokens, fields = self._token_geometry(batch)
        valid, _ = self._counted_tokens(tokens, fields)
        context = np.asarray(conditioning[CONTEXT])
        lengths = conditioning.get(CONTEXT_LENGTHS)
        lengths = (np.full(context.shape[:1], context.shape[1]) if lengths is None
                   else np.asarray(lengths)).astype(np.int64)
        counted = model.held_cross_flops if held else model.cross_flops
        inputs = valid[:, :-_finals(fields)]
        return float(counted(np.sum(inputs, axis=-1, dtype=np.int64), lengths))

    def _prediction_lengths(self, batch: Batch, depth: int = 0) -> np.ndarray:
        """Each row's targets the loss scores at `depth` (`scored_targets`)."""
        tokens, fields = self._token_geometry(batch)
        scored = self._scored(np, tokens, fields, self._batch_roles(batch, np), depth)
        return np.sum(scored, axis=-1, dtype=np.int64)

    def bank_sites(self, store: Variables) -> tuple[DecoderBank, ...]:
        # A model that declares no stacks (`BankedStacks`: a user's, an NNX module's) has none to bank.
        return self.model.bank_sites(store) if isinstance(self.model, BankedStacks) else ()

    def fresh_variables(self, key: jax.Array, held: Variables | None) -> Variables:
        return self.model.init(key, jnp.zeros((1, self.seq_len), jnp.int32))

    def sampled(self, sampling: Sampling) -> Sampling:
        """`sampling` with the end-of-sequence ids of the source this objective was built over where it
        names none (`ended`), so a policy drawn from a loaded source stops where the source's own task
        does; a bare model's objective names none to add."""
        if sampling.eos_token_ids is not None or not self.eos_token_ids:
            return sampling
        return dataclasses.replace(sampling, eos_token_ids=self.eos_token_ids)

    @property
    def _inner_token_weights(self) -> ProbabilityWeights | None:
        return self.token_weights if self._adaptation_weighted else None

    def _in_context(self) -> InContext | None:
        return (None if self.adaptation is None
                else InContext(self.adaptation, self.pad_id, self._inner_token_weights))

    def policy(self, params: Variables, sampling: Sampling = _DEFAULT_SAMPLING, progress: Progress = END
               ) -> TextGeneration:
        """Return the model over this training tree as a generation task, under `sampling` (`sampled`), at
        the run's `progress` (`dew.nn.progress`), the updates a collection's step committed, so it draws
        from the policy its loss reads at that step.

        A rollout uses one snapshot of the policy and draws every completion from it;
        the result records the actual and raw-policy likelihoods that the objective's
        ratio needs. An objective that steps its level in context (`adaptation`) draws with its level
        stepped as its training forward steps it (`InContextDecoder`, row 9066), and one whose steps no
        generation takes (`_undrawn`) refuses (ValueError) rather than draw from the level it starts with.
        """
        refused = self._undrawn()
        if refused is not None:
            raise ValueError(f"{refused}: a generation would read the level it starts with")
        in_context = self._in_context()
        model = self.model if in_context is None else in_context.decoder(self.model)
        return TextGeneration(model, params, sampling=self.sampled(sampling), prefix=self.prefix,
                              progress=progress)

    def _undrawn(self) -> str | None:
        """Why no generation steps this objective's continuum level as its training forward does
        (`InContextDecoder`), None where one does or none steps: the adaptation's own reason
        (`decoded_alone`), or a loss of one role's targets, whose role no generation's tokens name."""
        if self.adaptation is None:
            return None
        if self.loss_role is not None:
            return "its level steps on one role's targets alone, a role no generation's tokens name"
        return decoded_alone(self.adaptation)

    def task_settings(self) -> TextSettings | None:
        """The decoder's row length, preview budget, sampling policy (`sampled`), tokenizer or source
        processor, and how its level steps in context (`adaptation`'s record, and the padding id whose
        targets it never takes), which its saved run's task steps as its training forward does (row
        9066). None where no generation steps it so (`_undrawn`): its saved runs restore their trained
        state, and build no task."""
        from dew.registry import to_record

        if self._undrawn() is not None:
            return None
        samples = self.samples
        in_context = self._in_context()
        return TextSettings(seq_len=self.seq_len,
                            max_new_tokens=0 if samples is None else samples.max_new_tokens,
                            sampling=self.sampled(Sampling() if samples is None else samples.sampling),
                            **processor_settings(self.processor), prefix=self.prefix,
                            adaptation=None if in_context is None else to_record(in_context, InContext))

    def _refuse_blocks(self, prepared: ModelInputs, depths: bool) -> None:
        """Refuse a batch's blocks where no trunk layer reads them, where prediction depths would read
        them beyond their source, which `scored_targets` does not account for, or where a layer's chunk could
        cut one (`refuse_block_reading`): a batch's blocks are runs of any place in a row, a prefix run's
        among them, since its batch may carry blocks of its own. The check is static, since a trace cannot
        read the runs' places."""
        if BLOCKS_FIELD not in prepared.token_fields:
            return
        if depths:
            raise ValueError("a batch's blocks train the trunk's targets alone: a prediction depth reads "
                             "blocks beyond its own source, so depths are refused with blocks")
        refuse_block_reading(self.model, "a batch's blocks")

    def shares_prefixes(self, train: bool = False) -> bool:
        """Whether rows that begin alike are scored over one copy of their prefix (`token_scores` of rows
        whose coordinates carry forks, `dew.data.forked_rows.ForkedRows`): where the model computes each
        document over its ancestors as its own row does, at no more work than the rows laid whole
        (`ForkedCalls.prefix_sharing_refusal`; in a training step with `train`, no dropout drawing)."""
        return (self.adaptation is None
                and isinstance(self.model, ForkedCalls) and self.model.prefix_sharing_refusal(train) is None)

    def token_scores(self, params, tokens, train: bool = False, rngs=None,
                     coordinates: Coordinates | None = None, routing: bool = False,
                     depths: bool = False, roles=None, qk_stats: bool = False,
                     indexer: bool = False, layers: Sequence[int] = (), watched: bool = False,
                     routes: tuple[jax.Array | Mapping[str, jax.Array], jax.Array | None] | None = None,
                     predict: bool | None = None, z_loss: float | None = None, logits: bool = False,
                     progress: Progress = END, rows: jax.Array | None = None, exits: bool = False,
                     loop_passes: jax.Array | None = None, amax: bool = False, refinement: bool = False,
                     refined_at: jax.Array | None = None, terms: HeadRead | None = None):
        """Score per-token next-token cross entropy over a `[B, seq_len + 1]` batch.

        Returns `Scores`: the losses, the weight of each target, whether each prediction was right, the states
        behind them, and what `routing`, `depths`, `qk_stats`, `indexer`, `layers`, `amax` (the
        delayed-scaling NVFP4 projections' recorded largest magnitudes, `Step.amax`) and `refinement` (the
        residual-read walk the forward ran, `REFINEMENT`, with the estimate its refined query sowed at each
        token's time `refined_at`, `[B, seq_len]`, where given) asked for. `layers` names the model's layers
        whose output states to keep, `layers_N` in its tree, as a feature distillation reads them. `rows`
        weighs each row (`Objective.row_weights`), a filled row's targets at nothing.

        A packed batch carries its rows' `coordinates` (`dew.layout.coordinates`),
        their documents and per-document positions. The last token of a
        document does not predict the first of the next one, so that
        transition is dropped from the loss and the accuracy, and the model
        reads the per-document positions for its rotary angles. A chat batch
        carries `roles` for the same rows; with `loss_role` set, only the
        targets whose role matches keep their weight.

        `routes` replays a rollout engine's expert choices: `[B, seq_len + 1,
        layers, top_k]` ids aligned with `tokens`, one such array a routed
        site keyed by its path where the layers route at several
        (`dew.nn.inputs.LayerInputs.experts`), and `[B, seq_len + 1]`
        booleans marking the ids the record covers (None for all). Every
        router selects those experts instead of its own top-k and still
        weights them from its scores (`dew.nn.protocols.Routes`); the stack slices
        the record by layer however it runs.

        `z_loss` asks for the weighted sums alone (`Scores.total`, PaLM's z-loss at that weight included, and
        each depth's), the caller's loss being linear in the per-token cross entropies: a head the model holds
        as a table and tiles (`head_tile`, where its whole logits do not fit) then takes them with their
        gradient in its forward (`chunked.fused_head_loss`, while `head_fused`), a tile's tokens at most a
        chunk, and the per-token results carry none. With `exits` each pass's sum is at its pass weight, the
        z-loss the last pass's (`_exit_scores`). A chunk scores the whole vocabulary, which the tiled head
        bounds to a tile, so the fit ladder moves a fused head that does not fit to the tiled head
        (`unfuse_head`) before it recomputes more: at an 8B's head on an A100 (4096 wide,
        vocabulary 128256, 4096 tokens in one chunk) the fused head took 58.4 ms against the tiled head's
        64.9. Where the whole logits fit, they are kept: three products either way, and on an H100 the whole
        head ran Qwen3.5-0.8B's 4 x 3072 step at 36.1% MFU against the fused head's 34.6%.

        `logits` scores the losses from the whole `[B, seq_len, vocab]`
        logits and returns them (`Scores.logits`), for a caller that reads
        every column, so the head is applied once. `terms` scores the final states through the head in
        its caller's own pass (a distillation's over both heads, `chunked.head_distillation`), whose reading
        `Scores.distilled` holds; a prediction depth or an earlier pass is scored as ever.

        `progress` is the run's progress a model whose computation changes over
        a run reads (`dew.nn.progress`), which a training loss passes
        (`Objective.progress`); the run's end by default.

        Rows whose `coordinates` carry forks (`dew.layout.Forks`, a shared
        prefix laid out once) score each token from its predecessor's state
        (`_predecessors`), as each document's own row of its ancestors scores it.
        """
        prepared = _prepared(tokens, coordinates)
        self._refuse_blocks(prepared, depths)
        inputs, targets = self._rows(prepared)
        packing = _inputs(prepared).kwargs()
        finals = _finals(prepared.token_fields)
        params = thaw(params)
        replay = {} if routes is None else _replayed(routes, finals)
        collections = observation_collections(qk_stats, watched, amax)
        extra = ((ROUTER_COLLECTION, routing), (INDEXER_COLLECTION, indexer), (REFINEMENT, refinement))
        collections.extend(name for name, asked in extra if asked)
        stream_depth = depths and _streamed_depths(self.model)
        opened = [*collections, *(['prediction_inputs'] if stream_depth else []), *([EXITS] if exits else [])]
        adaptation = self.adaptation
        if adaptation is not None and adaptation.layers:
            # The decoder's own blocks step chunk by chunk through its cache, which runs the trunk itself.
            _refuse_stacked(opened, depths=depths, layers=layers, routes=routes,
                            conditioned=bool(prepared.conditioning))
            return self._stacked_scores(params, prepared, inputs, targets, roles, rows, adaptation,
                                        predict=predict, logits=logits, train=train, rngs=rngs)
        given = (("loop_passes", loop_passes), ("loop_refining", refined_at))
        passes = {name: value for name, value in given if value is not None}
        hidden, gathered, kept, before = self._trunk(
            params, prepared, inputs, train=train, rngs=rngs, opened=opened,
            packing={**packing, **replay, **passes}, layers=layers, progress=progress,
            model=exiting(self.model, self._weighing(train=train)) if exits else None, depths=depths,
            watched=watched)
        predict = self.token_accuracy if predict is None else predict
        table = self.fused_head(params) if z_loss is not None else None
        weights = self._target_weights(prepared, roles, at_least_fp32(hidden.dtype), rows)
        exited, shares = self._exited(gathered, table, weights.dtype) if exits else (None, None)
        total, (losses, predicted, log_z), whole, moved, distilled = self._head_scores(
            params, hidden, targets, weights, prepared, table, predict=predict, z_loss=z_loss, logits=logits,
            share=None if shares is None else shares[-1], terms=terms)
        weights = weights.astype(losses.dtype)
        correct = None if predicted is None else (predicted == targets).astype(losses.dtype)
        depth_scores = []
        if depths:
            with self._watched(prepared, watched):
                source = gathered['prediction_inputs']['states'] if stream_depth else hidden
                depth_scores, gathered = self._depth_scores(params, source, inputs, targets, prepared, roles,
                                                           losses.dtype, table, rows, train, rngs, packing,
                                                           collections, gathered)
        qk, inspected, recorded = read_observations(gathered, collections)
        sown = gathered.get(ROUTER_COLLECTION, {}) if routing else None
        kls = gathered.get(INDEXER_COLLECTION) if indexer else None
        walked = gathered.get(REFINEMENT, {}) if refinement else None
        passes, total = (None, total) if exited is None else self._exit_scores(
            params, exited, targets, (losses, correct, total), before, table, weights, shares)
        return Scores(losses, weights, log_z, correct, hidden, kept, sown, depth_scores, qk, kls, total,
                      whole, inspected, moved, passes, recorded, walked, distilled)

    def _trunk(self, params, prepared, inputs, *, train: bool, rngs, opened: list[str], packing, layers,
               progress: Progress, model, depths: bool, watched: bool):
        """The trunk's forward over `inputs` (`_hidden_states`): the final states each target is scored
        from, a target's its predecessor's state where forks give them (`_predecessors`), the collections
        it gathered, the states of `layers` and the predecessors; the one forward a token's scores and a
        frozen teacher's states (`final_states`) read."""
        with self._watched(prepared, watched):
            hidden, gathered = self._hidden_states(params, inputs, train, rngs, opened, packing, layers,
                                                   progress, model)
        before = self._predecessors(prepared, depths)
        if before is not None:
            # Each target's state its predecessor's, a document's first token's its parent's last.
            hidden = _predicted(hidden, before)
        kept = tuple(self._layer_states().layer_state(gathered, index) for index in layers)
        return hidden, gathered, kept, before

    def _predecessors(self, prepared, depths: bool) -> jax.Array | None:
        """Each target's predecessor's slot among the inputs where the rows' coordinates carry forks or a
        tail of finals (`Coordinates.predecessors`), None where the ids shift by one."""
        before = _target_predecessors(laid_coordinates(prepared.token_fields))
        if before is not None and (depths or self.adaptation is not None):
            raise ValueError("prediction depths and in-context steps read a row's tokens in its order, which "
                             "forks and a tail of finals do not lay out; lay the rows whole")
        return before

    def _exited(self, gathered, table, dtype) -> tuple[ExitPasses, Sequence[float | jax.Array] | None]:
        """A looped decoder's exits as its forward gathered them (`Looped.exit_passes`), and each pass's share
        of a loss a fused head (`table`) sums over them, its pass weights on an earlier pass (`pass_weights`,
        `_exit_scores`), in `dtype`; no shares where no fused head sums them, or the exits are read beside the
        last pass's sum alone (no pass weights, or the exit objective's gate)."""
        exited = self._looped().exit_passes(gathered)
        weighed = table is not None and self.exit_entropy is None and self._reads_exits(self.model)
        count = len(exited.states) + 1
        return exited, self._weights_over(self.model, count, exited.ran, dtype) if weighed else None

    def _exit_scores(self, params, exited: ExitPasses, targets, last, before=None, table=None,
                     weights=None, shares=None):
        """A looped decoder's per-pass losses, each earlier pass's states as its forward gathered them
        (`exited`, `Looped.exit_passes`) through the head as the last pass's go (`_head_scores`), each
        target's from its predecessor's state where forks give them (`before`), the last pass's from `last`
        (its losses, whether it was right and its head's sum); every pass's exit-gate logit; and, where the
        last pass's correctness is asked for, each pass's. Beside them the loss's sum: where a fused head
        sums the passes (`table`, a loss linear in them, `fuses_head`), each earlier pass's cross entropy
        at its share of the loss (`shares`, `pass_weights`) through it, a chunk at a time as the last's,
        added to the last pass's, which `_head_scores` took at its own share beside the z-loss whole (the
        z-loss stays the last pass's); the last pass's sum as it is otherwise."""
        states, logits, ran = exited.states, exited.logits, exited.ran
        if before is not None:
            states = tuple(_predicted(state, before) for state in states)
        losses, correct, total = last
        predict = correct is not None
        if total is None or table is None or shares is None:
            earlier = [self.head_terms(self.model, params, state, targets, predict=predict)
                       for state in states]
        else:
            summed = [fused_head_loss(state, table, targets, weights * share, tile=self.head_tile,
                                      predict=predict, probability=self.token_weights)
                      for state, share in zip(states, shares[:-1], strict=True)]
            earlier = [terms for _, terms in summed]
            total = sum((each for each, _ in summed), total)
        right = None if not predict else (
            *((predicted == targets).astype(losses.dtype) for _, predicted, _ in earlier), correct)
        # A pass the call's count left unrun exits at no chance (`never_exiting`; row 11951's design: one
        # program at the loop's cap).
        return ((*(terms[0] for terms in earlier), losses), never_exiting(logits, ran), right, ran), total

    def _looped(self) -> Looped:
        """The model as the looped decoder the exit objective weighs (`Looped`)."""
        return self._as(Looped, "runs no loop (dew.nn.protocols.Looped), which the exit objective weighs")

    def _target_weights(self, prepared, roles, dtype, rows):
        """Each target's weight in the loss (`_row_weights`), a filled row's (`rows`) at nothing, so a fused
        head's sum counts each real row once."""
        weights = self._row_weights(prepared, roles, dtype)
        return weights if rows is None else jnp.where(rows[:, None] > 0, weights, 0)

    def _stacked_scores(self, params, prepared, inputs, targets, roles, rows, adaptation: ChunkAdaptation, *,
                        predict, logits: bool, train: bool, rngs) -> Scores:
        """`token_scores` of a decoder stepping its own feed-forward blocks in context
        (`ChunkAdaptation.layers`, `dew.objectives.lm.stacking`), which runs its trunk chunk by chunk
        through its decode cache: no collection, layer's states or prediction depth (`_refuse_stacked`)."""
        predict = self.token_accuracy if predict is None else predict
        dtype = at_least_fp32(jnp.dtype(self.model.dtype or jnp.float32))
        weights = self._target_weights(prepared, roles, dtype, rows)
        hidden, adapted = stacked_scores(self.model, params, inputs, targets, weights,
                                         _inputs(prepared).token_fields, adaptation,
                                         predict=predict, logits=logits, train=train, rngs=rngs,
                                         probability=self._inner_token_weights)
        losses = adapted.losses
        correct = None if adapted.predicted is None else (adapted.predicted == targets).astype(losses.dtype)
        return Scores(losses, weights.astype(losses.dtype), adapted.log_z, correct, hidden, (), None, [],
                      None, None, None, adapted.logits, None, adapted.moved)

    def _depth_scores(self, params, source, inputs, targets, prepared, roles, dtype, table, rows, train,
                      rngs, packing, collections, gathered):
        """Each prediction depth's `(losses, weights, total)` from its states, depth d's targets the row's
        from d on, a filled row's (`rows`) at nothing, through the fused head where `table` is given.
        Its requested collections join the trunk's, except for refinement, which walks the trunk."""
        states = self.model.apply(params, source, inputs, train=train, rngs=rngs, method="mtp_hidden_states",
                                  mutable=collections or False, **packing)
        if collections:
            states, sown = states
            gathered = {**gathered, **{name: {**gathered.get(name, {}), **sown.get(name, {})}
                                       for name in collections if name != REFINEMENT}}
        scores = []
        for depth, state in enumerate(states, start=1):
            depth_weights = self._scored(jnp, prepared.tokens, prepared.token_fields, roles, depth)
            depth_weights = depth_weights.astype(dtype)
            if rows is not None:
                depth_weights = jnp.where(rows[:, None] > 0, depth_weights, 0)
            depth_total = None
            if table is not None:
                depth_total, (depth_losses, _, _) = fused_head_loss(
                    state, table, targets[:, depth:], depth_weights, tile=self.head_tile, predict=False)
            else:
                depth_losses, _, _ = self.head_terms(self.model, params, state, targets[:, depth:],
                                                     predict=False)
            scores.append((depth_losses, depth_weights, depth_total))
        return scores, gathered

    def _head_scores(self, params, hidden, targets, weights, prepared, table, *, predict: bool,
                     z_loss: float | None, logits: bool, share: jax.Array | float | None = None,
                     terms: HeadRead | None = None):
        """The head's scores of `targets` from final states `hidden`: the weighted sum where a fused
        head took it (`table`), its cross entropy at its `share` of a loss over a looped decoder's passes
        beside its z-loss whole (`_exit_scores`), each target's loss, top-1 column and log partition, and
        the whole logits where asked; through the continuum level stepped in context (`adaptation`), the
        whole logits, its caller's pass (`terms`, with the reading it gives), the fused head or the tiled
        head; how far a carried level moved (`Adapted.moved`)."""
        if self.adaptation is not None:
            # The level steps window by window over these targets, weighted as the loss weighs them.
            adapted = adapted_scores(self.model, params, hidden, targets, weights,
                                     _inputs(prepared).token_fields, self.adaptation,
                                     predict=predict, logits=logits, probability=self._inner_token_weights)
            return (None, (adapted.losses, adapted.predicted, adapted.log_z), adapted.logits, adapted.moved,
                    None)
        if logits:
            whole = model_logits(self.model, params, hidden)
            return None, logits_cross_entropy(whole, targets, predict=predict), whole, None, None
        if terms is not None:
            scored, distilled = terms(hidden, targets, weights, predict)
            return None, scored, None, None, distilled
        if table is not None:
            total, scores = fused_head_loss(
                hidden, table, targets, weights if share is None else weights * share,
                z_loss=float(z_loss or 0.0), z_weights=None if share is None else weights,
                tile=self.head_tile, predict=predict, probability=self.token_weights)
            return total, scores, None, None, None
        return None, self.head_terms(self.model, params, hidden, targets, predict=predict), None, None, None

    def _row_weights(self, prepared, roles, dtype):
        """Weight the targets the row itself scores (`scored_targets`), and
        with `loss_role` one role's targets alone."""
        if roles is not None and roles.shape != prepared.tokens.shape:
            raise ValueError(
                f"text_roles has shape {tuple(roles.shape)} for "
                f"{tuple(prepared.tokens.shape)} ids; the roles align with the input "
                "tokens, one per token")
        return self._scored(jnp, prepared.tokens, prepared.token_fields, roles).astype(dtype)

    def _scored(self, xp, tokens, fields, roles, depth: int = 0):
        """The targets this objective scores at `depth` (`scored_targets`), its `loss_role`'s alone,
        in `xp`: the loss's weights on the device and the FLOP count's on the host read one rule."""
        mask, documents = token_layout(fields, xp=xp)
        laid = laid_coordinates(fields)
        return scored_targets(xp, tokens, self.pad_id, mask, documents, depth, roles=roles,
                              role=None if self.loss_role is None else int(self.loss_role),
                              blocks=fields.get(BLOCKS_FIELD),
                              predecessors=(laid.predecessors(xp=xp)
                                            if laid is not None and _predicted_by_slot(laid) else None))

    def _layer_states(self) -> LayerStates:
        """The model as the reader of its layers' states that a request for `layers` needs."""
        return self._as(LayerStates, "keeps no layer states (dew.nn.protocols.LayerStates), which reading "
                        "named layers needs")

    def _as[P](self, protocol: type[P], refusal: str) -> P:
        """The model as `protocol` names it, or a TypeError saying it is not one (`refusal`)."""
        if not isinstance(self.model, protocol):
            raise TypeError(f"{type(self.model).__name__} {refusal}")
        return self.model

    def _hidden_states(self, params, inputs, train, rngs, collections: list[str],
                       packing: dict[str, jax.Array | Mapping[str, jax.Array] | Coordinates],
                       layers: Sequence[int] = (), progress: Progress = END, model=None):
        """Run the model, or `model` in its place (its every pass exiting, `passes.exiting`), over `inputs`
        and return what a loss scores (`chunked.final_read`).

        Beside them come whatever the open `collections` gathered, empty
        when none was opened, and the model's layers' states (`LayerStates`)
        when `layers` asks for any.
        """
        model = self.model if model is None else model
        opened = [*collections, *self._layer_states().layer_collections] if layers else collections
        capture = self._layer_states().capture_layers if layers else False
        hidden = final_read(model, params, inputs, train=train, rngs=rngs, mutable=opened or False,
                            capture_intermediates=capture, **packing, **progressed(model, progress))
        if not opened:
            return hidden, {}
        return hidden

    def per_token_log_probs(self, params: Variables, tokens: jax.Array | ModelInputs, *,
                            left_padding: jax.Array | None = None) -> jax.Array:
        """Score raw policy likelihoods aligned to next-token targets.

        Explicit left-padding counts move real context to position zero before
        scoring. Returned slots whose input is padding are zero and unscored.
        """
        if left_padding is None:
            return -self.token_scores(params, tokens).losses
        prepared = _prepared(tokens)
        padding = jnp.asarray(left_padding, jnp.int32)
        aligned = prepared.align_left(padding)
        losses = self.token_scores(params, aligned).losses
        restored, valid = _unpadded(losses, padding)
        return jnp.where(valid, -restored, 0.0)

    def sampled_log_probs(self, params: Variables, scores: Scores, tokens: jax.Array,
                          support: tuple[jax.Array, jax.Array] | None = None,
                          temperature: float = 1.0) -> jax.Array:
        """Return each next-token target's likelihood as the sampler that drew it saw it.

        `scores` is `token_scores` over `tokens`, `[B, S + 1]`, and the result is
        `[B, S]`. At unit temperature without `support`, that is the raw policy,
        `-scores.losses`. `temperature` divides the capped logits (`OutputTable.logits`).
        `support` is the per-row ragged `(ids, columns)` pair that `sessions.pack`
        builds, each `[B, C]`, where `columns` is the column in `tokens` of the id
        each kept id belongs to; a target with entries is renormalized over them
        (`support_log_probs`, or `logits_support_log_probs` over the whole
        logits of a head no matrix gives, as an adapter's on `lm_head`).
        """
        log_probs = -scores.losses
        if temperature == 1.0 and support is None:
            return log_probs
        from dew.nn.scatter import slice_sequence, token_placed

        targets = slice_sequence(tokens, 1)
        if temperature != 1.0:
            losses, _, _ = self.head_terms(self.model, params, scores.hidden, targets, predict=False,
                                           temperature=temperature)
            log_probs = -losses
        if support is not None:
            ids, columns = (jnp.asarray(value, jnp.int32) for value in support)
            # The id at column c is the target the state at c - 1 predicts.
            owners = jnp.where(columns > 0, columns - 1, -1)
            head = head_table(self.model, params)
            if head is not None:
                filtered, present = support_log_probs(scores.hidden, head, targets, ids, owners,
                                                      temperature=temperature)
            else:
                logits = model_logits(self.model, params, scores.hidden)
                filtered, present = logits_support_log_probs(logits, targets, ids, owners,
                                                             temperature=temperature)
            log_probs = jnp.where(token_placed(present, log_probs), token_placed(filtered, log_probs),
                                  log_probs)
        return log_probs

    def _batch_roles(self, batch, xp=jnp):
        """Read the batch's `text_roles` column as an `xp` array, or None on a
        run that counts every target.

        A `loss_role` run on a batch without the column raises, naming it.
        """
        if self.loss_role is None:
            return None
        if ROLES_KEY not in batch:
            raise ValueError(
                f"loss_role={self.loss_role.name} counts only "
                f"{self.loss_role.name.lower()} targets, but the batch carries "
                f"no {ROLES_KEY} column; train this objective on the chat data path")
        return xp.asarray(batch[ROLES_KEY])

    def _watched(self, prepared: ModelInputs, watched: bool):
        """Where the step watches, the positions a watched layer's summary reads in the model call over
        `prepared` (`watched_positions`): its real queries (`_query_weights`), and of them those a caller
        names around the scorer (a preference pair's real tokens)."""
        if not watched:
            return contextlib.nullcontext()
        real, named = self._query_weights(prepared, bool), current_positions()
        return watched_positions(real if named is None else real & named)

    def _query_weights(self, prepared: ModelInputs, dtype):
        """Mark every real query whose router statistics and indexer KL count.

        A query counts when its token is real (`real_slots`), and not the pad id.
        """
        finals = _finals(prepared.token_fields)
        real = slice_sequence(real_slots(prepared.token_fields, prepared.tokens.shape), None, -finals)
        if self.pad_id is not None:
            real = real & (slice_sequence(prepared.tokens, None, -finals) != self.pad_id)
        return real.astype(dtype)

    def _input_shape(self, shape, finals: int) -> tuple[int, int]:
        rows, width = shape
        if width - finals > self.context:
            raise ValueError(
                f"rows of {width} ids hold {width - finals} inputs, more than the "
                f"{self.context}-token context of the objective's seq_len and the model's max_seq_len")
        return rows, width - finals

    def _rows(self, prepared: ModelInputs) -> tuple[jax.Array, jax.Array]:
        """All slots before the finals are inputs. Positions after the first are targets."""
        from dew.nn.scatter import slice_sequence

        tokens = prepared.tokens
        _, inputs = self._input_shape(tokens.shape, _finals(prepared.token_fields))
        return slice_sequence(tokens, None, inputs), slice_sequence(tokens, 1)

    @property
    def draws_preview(self) -> bool:
        """Whether the preview samples: it names `samples` of a budget of new tokens."""
        return self.samples is not None and self.samples.max_new_tokens > 0

    def preview_refusal(self) -> str | None:
        """The model's generation refusal (`generation_refusal`, a block-sparse selection reading a row's own
        tokens uncached) where the preview samples (`draws_preview`), None otherwise."""
        if not self.draws_preview:
            return None
        return self.model.generation_refusal() if isinstance(self.model, Generating) else None

    def preview(self, params, batch, step: Step, *, scored=None):
        """Sample the configured prompt once, then decode only on process zero.

        An objective whose EMA holds a frozen reference draws from the live
        policy instead, which is what `ema_is_reference` says.
        """
        settings = self.samples

        def setup():
            if settings is None or not self.draws_preview:
                return None
            weights = self.evaluation_variables(params, step)
            return self.policy(weights, settings.sampling), self._prompt, settings.max_new_tokens

        def generate(prepared: tuple[TextGeneration, ModelInputs, int]
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            policy, prompt, max_new_tokens = prepared
            tokens = np.asarray(policy(prompt, max_new_tokens, key=step.key).host().tokens)
            ids = np.asarray(prompt.tokens)
            asked = real_slots(prompt.token_fields, ids.shape, xp=np)
            # The prompt's padding is no text; every drawn column is shown, as it was drawn.
            drawn = np.ones((ids.shape[0], tokens.shape[1] - ids.shape[1]), bool)
            return tokens, np.concatenate([asked, drawn], axis=1), ids[0][asked[0]]

        return text_preview("LM preview", setup, generate, None if settings is None else settings.decode)


class LMObjective(TokenScorer):
    """Trains a next-token model with shifted cross entropy, teacher-forced scoring and optional previews.

    `LMObjective(model, seq_len, ...)` scores `seq_len`-token rows, and the rows a chain lays out
    itself at another length up to the model's `max_seq_len`, as the stages of a context-extension
    schedule do (8k-token rows, then 64k), each length compiled once. Every
    auxiliary term below is off until its argument is set; the other options
    trade memory for time.

    `head_tile` is the head's backward tile (`chunked_cross_entropy`'s
    `tile`), or 'whole' or 'tiled'. None, the default, is 'whole' on an
    objective that keeps the whole logits (`keeps_whole_logits`) and
    the generation's tile on one that does not. Whole logits save the
    backward's recomputation at the cost of their memory: on one A100, a
    Qwen3-0.6B step at 4 x 1024 tokens took 142 ms against 163 ms tiled, at
    5.3 GiB more peak memory, where an RTX 4080's step at 4096 tokens ran
    faster tiled under XLA's Triton GEMM fusions (`chunked_cross_entropy`).
    A trainer whose compiled step does not fit the devices moves it to the
    generation's tile (`chunked.chunked_tile`) before it recomputes any block.
    A pass with no backward (evaluation, scoring) runs the tiled forward
    either way, so it never holds the logits whole.

    `head_chunks` is the number of vocabulary slices a tiled head scores in.
    Four slices cost 2.2% of the step and save 1.2 GiB of peak memory at
    vocabulary 50,304 on one RTX 4080 (docs/benchmarks.md), and one slice is
    the full pass. It also slices the forward pass of an evaluation or a
    scoring pass.

    `ema_decay` keeps an exponential moving average of the trained leaves
    at that decay, and evaluation and previews then read the average. None,
    the default, keeps no average, so there is no second copy of the weights
    and validation scores the weights that trained.

    The trainer takes its whole initial state from `init`, which starts
    from `variables` (described below).

    `balance` trains the routers of a mixture as `ExpertBalance` describes (`dew.objectives.routing`): the
    aux-loss-free balancing bias, DeepSeek V2's balance loss and ST-MoE's router z-loss, each optional. The
    bias needs a mixture with `bias=True`. None, the default, adds no router term and leaves the routers'
    bias where it is.

    `loss_role` counts only the targets whose `text_roles` entry matches
    it, for SFT on the chat data path (`dew.data.chat.Role`). None
    counts every target the pad and segment weights keep. A batch
    without the `text_roles` column raises.

    `mtp_weight` scales DeepSeek V3's multi-token prediction loss
    (arXiv 2412.19437, eq. 24). The loss adds this weight times the
    mean cross entropy over the model's prediction depths, so the
    model needs `num_nextn_predict_layers` above zero. Unset leaves
    the term out and the depths untrained.

    A step whose optimizer clips by the attention logit maxima (`Step.qk_stats`,
    a QK-Clip such as `muonclip`'s) opens the `qk` collection where the
    attention layers record their per-head maxima, reports the largest as
    `qk/max_logit` and returns them for the clip. Otherwise the collection
    stays closed and costs no extra matmul.

    `indexer` trains DeepSeek-V3.2's lightning indexer, one
    `IndexerTraining` phase at a time, on a model whose mla mixer has the
    indexer. The warm-up phase keeps only the indexer in
    the `params` collection and the rest of the model under `frozen`,
    which is what `init` returns and a checkpoint stores. A
    starting tree for that phase may omit the indexer's weights, as
    a dense checkpoint does, and the fresh init fills them. The sparse
    phase reads a whole tree, either layout. The warm-up trains nothing
    but the indexer, so the terms of the main loss (`balance`, `mtp_weight`, `loss_role`, `z_loss`,
    `token_weights`) are refused there.

    `z_loss` adds PaLM's auxiliary to the cross entropy: this
    coefficient times the squared log partition of every counted
    prediction (MaxText's `z_loss_multiplier`; PaLM used 1e-4). It
    keeps the logits from drifting away from normalised log
    probabilities. Zero adds nothing.

    `exit_entropy` β trains a looped decoder's exit gate as Ouro does (arXiv
    2510.25741): each token's loss is its cross entropy at each pass weighted
    by the probability it exits there (`looping.exit_objective`, from the
    gate's hazards, the last pass taking the rest), less β times that
    distribution's entropy. Every pass's states are scored through the head
    as the last pass's are, the gate's hazards and the passes' states all
    taking the gradient. The loss is that expected cross entropy less the
    entropy term, plus a `z_loss` on the last pass's logits, and validation's
    loss is the same term, as it is the z-loss's and the depths' too: one loss
    the run trains and validates, its parts reported beside it. `ce` stays the
    last pass's cross entropy, the decoder's output, and `exit_ce` and
    `exit_entropy` report the expectation and the entropy, the first
    comparable across β where the loss is not. None trains the
    last pass alone, as any decoder trains; it needs the model's loop to
    gate its exits (`Loop.exit_gate`).

    `pass_weights` trains every pass count of a looped decoder at once
    (`dew.objectives.passes.PassWeights`): "mean", or one weight a pass
    summing to one, each pass's term its cross entropy, its exit run through
    the coda and the final norm to the head as the last pass's is (no exit
    gate needed), so with no cut the loss is what each `with_passes(k)`
    model's would be, weighed; under a cut each term is the cut loop's exit
    (`PassWeights`). The z-loss stays the last pass's. A validation that scores metrics
    reports each pass's and its cross entropy under `pass_<k>/` beside the run's, which stay
    the last pass's. None, or weights all on the last pass, trains the last
    pass alone; the exit objective weighs the passes its own way, so the two
    are refused together.

    `prefix` trains a prefix run: the blocks a layer that reads blocks sees whole
    (`AttentionMixer.bidirectional_blocks`). Each document's first `prefix` tokens, or with "prompt" its
    tokens before the first assistant token (a chat row's roles), form one block, and each token of a block
    sees the block's later tokens too. The loss scores no target in its source's block, which the state
    would read off; every other target counts as usual. Serving reads the same blocks (`TextGeneration`'s
    `prefix`): a prompt's first `prefix` tokens, or the whole prompt under "prompt", are one block. None, the
    default, trains causally. A model none of whose trunk layers reads blocks is refused, as is an int above
    `seq_len`, and `mtp_weight`, whose prediction depths read blocks beyond their source. A batch carrying
    `text_block_groups` (the data stage `dew.data.steps.blocks.Blocks`) trains the same way, whatever
    `prefix` says, so a run's blocks may be any runs of a row: a layer's attention chunk (`LayerKind.chunk`)
    would cut one, and the loss would drop a target its source never saw. A run reads blocks only where a
    trunk layer that reads them has no chunk, and a prefix run on any other model is refused where it is
    built.

    `model` may be a loaded source (`LMObjective(qwen, seq_len=512)`), and
    `variables` and `processor` override its own (`Objective.bind_model`).

    `token_accuracy` reports the argmax accuracy; False skips the pass
    over every logit it costs (0.77 ms of the head's 8.0 on a TPU v6e).

    `token_weights` weighs each target's cross entropy by the target's probability held still, dynamic
    fine-tuning's `-sg(p) log p` (`ProbabilityWeights`, Wu et al. arXiv 2508.05629), at least its `floor`:
    each pass's of a looped decoder's that weighs its passes by that pass's own, the z-loss and the
    prediction depths by none. Its loss is over the targets' count, or with `normalized` their weights
    summed, every term it adds over that one mass. The weight is read from the losses the head already
    scores, a fused head's in the chunk that scores it: no pass of its own. `ce` and `perplexity` stay
    the unweighted cross entropy. A distillation of a student that states it weighs the student's own
    loss so (Anchored SFT with a frozen base as its teacher, `dew.objectives.distillation`).

    `adaptation` steps the model's continuum level (`CausalTransformer.continuum`) in context by
    this loss's own next-token targets, Nested Learning's test-time training over the task loss
    (`dew.objectives.lm.adaptation.ChunkAdaptation`): every `window` tokens of a document, the level
    steps by `rate` times the summed gradient of their weighted losses, and the next window reads
    it; training learns the level's start through every step. Evaluation and validation score the
    same way, and a preview, a rollout policy and a saved run's task draw with the level stepped as
    the forward steps it (`InContextDecoder`). A damped or stacked adaptation, or a loss of one role's
    targets (`loss_role`), steps it where no generation can (`TokenScorer._undrawn`): such an objective
    takes no `samples`, refuses `policy` and records no task.
    """

    _counts_own_flops = True
    resumable: ClassVar[tuple[str, ...]] = ("token_accuracy", "val_passes", "val_primary_pass")
    """Validation-only and reporting settings that no training step reads."""

    untraced: ClassVar[Mapping[str, str]] = {
        "phase": "the parameters its draw freezes (`_phase_filter`), a function of its indexer, its model "
                 "and the settings the key holds"}

    def training_record(self) -> dict[str, JSON]:
        record = super().training_record()
        if self.adaptation is not None and self.token_weights is not None:
            record[ADAPTATION_WEIGHTED] = self._adaptation_weighted
        return record

    def resumed(self, training: JSON) -> Self:
        """Apply explicit `ADAPTATION_WEIGHTED` checkpoint provenance (either written directly or inferred
        from saved `InContext` artifact provenance via `with_adaptation_provenance`); never silently flip
        markerless checkpoints whose provenance is absent (row 18771)."""
        if self.adaptation is None or self.token_weights is None:
            return self
        if not isinstance(training, dict):
            return self
        weighted = training.get(ADAPTATION_WEIGHTED)
        if not isinstance(weighted, bool):
            return self
        if weighted == self._adaptation_weighted:
            return self
        variant = copy.copy(self)
        variant._adaptation_weighted = weighted
        return variant

    def resumed_training(self, training: JSON) -> JSON:
        """Canonical resume binding for inner `ChunkAdaptation` + `ProbabilityWeights` (row 18771)."""
        if type(self).resumed is not LMObjective.resumed:
            return super().resumed_training(training)
        if self.adaptation is None or self.token_weights is None:
            return {}
        if isinstance(training, dict) and isinstance(training.get(ADAPTATION_WEIGHTED), bool):
            return {ADAPTATION_WEIGHTED: training[ADAPTATION_WEIGHTED]}
        return {}

    def __init__(
        self,
        model,
        seq_len: int,
        *,
        ema_decay: float | None = None,
        pad_id: int | None = None,
        head_chunks: int = 4,
        head_tile: tuple[int, int] | Literal['whole', 'tiled'] | None = None,
        samples: Samples | None = None,
        variables: Variables | None | Omitted = OMITTED,
        balance: ExpertBalance | None = None,
        loss_role: Role | None = None,
        prefix: int | Literal["prompt"] | None = None,
        mtp_weight: float | None = None,
        exit_entropy: float | None = None,
        pass_weights: PassWeighting | None = None,
        z_loss: float = 0.0,
        indexer: IndexerTraining | None = None,
        token_accuracy: bool = True,
        processor: Processor | None | Omitted = OMITTED,
        adaptation: ChunkAdaptation | None = None,
        refinement: RefinementLoss | None = None,
        token_weights: ProbabilityWeights | None = None,
        val_passes: Sequence[int] = (),
        val_primary_pass: int | None = None,
    ):
        """Build the objective; the class docstring describes each argument."""
        super().__init__(model, seq_len, head_chunks=head_chunks, head_tile=head_tile, samples=samples,
                         variables=variables, balance=balance, processor=processor)
        self.pad_id = pad_id
        self.token_accuracy = token_accuracy
        refuse_prefix(self.model, prefix, longest=seq_len)
        if prefix is not None and mtp_weight is not None:
            raise ValueError("a prefix run trains the trunk's targets alone: a prediction depth reads "
                             "blocks beyond its own source, so mtp_weight is refused with prefix")
        self.prefix = prefix
        _check_terms(self.model, mtp_weight=mtp_weight, z_loss=z_loss)
        if exit_entropy is not None:
            looped = self.model
            loop = looped.loop if isinstance(looped, Looped) else None
            if loop is None or not loop.exit_gate or not 0 <= exit_entropy < float("inf"):
                raise ValueError("exit_entropy weighs the entropy of a looped decoder's exit distribution: a "
                                 "finite nonnegative weight on a loop that gates its exits, got "
                                 f"{exit_entropy}")
        self.exit_entropy = exit_entropy
        score_first = refinement is not None and refinement.target == "endpoints"
        self.pass_weights = PassWeights.of(pass_weights, score_first=score_first)
        if self.pass_weights is not None:
            if exit_entropy is not None:
                raise ValueError("pass_weights and exit_entropy each weigh a looped decoder's passes; "
                                 "state one")
            self.pass_weights.of_model(self.model)
        if adaptation is not None:
            # The model as its protocol names it, apart from `self.model`, which stays a module.
            stepped: object = self.model
            if adaptation.layers and not isinstance(stepped, SteppedFeedForward):
                raise ValueError("adaptation steps the decoder's own feed-forward blocks, which this model "
                                 "does not name (`SteppedFeedForward`)")
            if not adaptation.layers and not (isinstance(stepped, SteppedInContext) and stepped.in_context):
                raise ValueError("adaptation steps a continuum level, which this model does not have "
                                 "(CausalTransformer.continuum, `SteppedInContext`)")
        self.adaptation = adaptation
        if refinement is not None and adaptation is not None and adaptation.layers:
            raise ValueError("a refinement term reads the walk the decoder's own block runs, and adaptation "
                             "steps its blocks chunk by chunk through its cache; state one")
        if refinement is not None and refinement.target != "last":
            refinement.require_scores(self._reads_exits(self.model), self._looped().loop)
        self.refinement = refinement
        self.loss_role = loss_role
        if samples is not None and self._undrawn() is not None:
            # A preview's generation steps the level as the forward does (`InContextDecoder`) where it can.
            raise ValueError(f"{self._undrawn()}; train it without samples")
        self.mtp_weight = mtp_weight
        self.z_loss = z_loss
        self.token_weights = token_weights
        self.indexer = indexer
        self.val_passes = tuple(val_passes)
        self.val_primary_pass = val_primary_pass
        validate_val_passes(self.model, self.val_passes, self.val_primary_pass,
                            has_layer_adaptation=bool(adaptation is not None and adaptation.layers))
        self.phase = _phase_filter(self.model, indexer, {
            "balance": balance, "mtp_weight": mtp_weight, "loss_role": loss_role,
            "z_loss": z_loss or None, "exit_entropy": exit_entropy, "pass_weights": pass_weights,
            "token_weights": token_weights})
        self.ema = EMASpec.constant(ema_decay)

    @property
    def _warmup(self) -> bool:
        return self.indexer is not None and self.indexer.phase == "warmup"

    def scored_tokens(self, batch: Batch) -> np.ndarray:
        """Each row's targets the loss scores, or in an indexer's warm-up, which scores its KL alone,
        each row's real queries (`_query_weights`)."""
        if not self._warmup:
            return super().scored_tokens(batch)
        tokens, fields = self._token_geometry(batch)
        valid, _ = self._counted_tokens(tokens, fields)
        return np.sum(valid[:, :-_finals(fields)], axis=-1, dtype=np.int64)

    def complete_variables(self, key: jax.Array, tree: Variables) -> Variables:
        """Split the tree as the indexer phase trains it.

        An indexer phase decides its own split, the warm-up the indexer alone
        and the sparse phase the whole tree, so it starts from the tree
        whole. The warm-up may start from a dense checkpoint that has no
        indexer yet, and a fresh init supplies exactly those weights.
        """
        adaptation = self.adaptation
        if adaptation is not None and adaptation.carry == "run" and CARRIED not in tree:
            # A run that carries its level starts with nothing carried.
            # The level as the model reads it, its frozen leaves among it; the tree keeps its split.
            if adaptation.layers:
                # The decoder's own blocks of those layers are the levels (`dew.objectives.lm.stacking`).
                thawed = thaw(tree)
                level = (feedforward_levels(self.model.stored_view(thawed), thawed, adaptation.layers)
                         if isinstance(self.model, SteppedFeedForward) else None)
            else:
                level = (self.model.in_context_level(thaw(tree)) if isinstance(self.model, SteppedInContext)
                         else None)
            if level is None:
                raise ValueError("the model has no continuum level or feed-forward block to step in context")
            tree = {**tree, CARRIED: _carried_start(level)}
        if self.indexer is not None:
            tree = thaw(tree)
            drawn = abstract(self.fresh_variables, key, None)
            missing = leaves_by_path(drawn["params"]).keys() - leaves_by_path(tree["params"]).keys()
            if self._warmup and missing:
                outside = sorted("/".join(path) for path in missing if not _is_indexer(path))
                if outside:
                    raise ValueError(
                        "the warm-up initialises the indexer and nothing else, but the "
                        f"starting tree lacks {outside[:3]}{'...' if len(outside) > 3 else ''}")
                tree = merge(self.fresh_variables(key, None), tree)
        return tree if self.phase is None else freeze(tree, self.phase)

    def _text(self, batch) -> ModelInputs:
        """The batch's rows (`batch_text`) with the prefix's blocks where the batch carries none
        (`prefixed_fields`)."""
        prepared = batch_text(batch)
        fields = prefixed_fields(prepared.token_fields, jnp.shape(prepared.tokens), self.prefix,
                                 batch.get(ROLES_KEY))
        return (prepared if fields is prepared.token_fields
                else dataclasses.replace(prepared, token_fields=fields))

    def _token_geometry(self, batch: Batch
                        ) -> tuple[np.ndarray, Mapping[str, jax.Array | np.ndarray | Coordinates]]:
        """`TokenScorer._token_geometry`, with the prefix's blocks where the batch carries none, so the
        host counts the targets the loss scores (`prefixed_fields`)."""
        tokens, fields = super()._token_geometry(batch)
        roles = batch.get(ROLES_KEY)
        return tokens, prefixed_fields(fields, tokens.shape, self.prefix,
                                       None if roles is None else np.asarray(roles), xp=np)

    def data(self, tokenizer=None):
        from dew.data.pipeline import ObjectiveData
        from dew.data.steps.blocks import Blocks
        from dew.data.steps.text import CountTargets, FixedTokens

        geometry = FixedTokens(self.seq_len, extra=1)
        blocks: tuple[Blocks, ...] = ()
        if self.prefix == "prompt":
            blocks = (Blocks(prompt=True, fills=True),)
        elif self.prefix is not None:
            blocks = (Blocks(prefix=self.prefix, fills=True),)
        if self.loss_role is None and self.pad_id is None and self.prefix is None:
            return ObjectiveData(geometry=geometry)
        counted = CountTargets(
            role=None if self.loss_role is None else int(self.loss_role), pad_id=self.pad_id
        )
        return ObjectiveData(train=(*blocks, counted), evaluate=(*blocks, counted), geometry=geometry)

    def _indexer_term(self, sown, prepared: ModelInputs, batch: Batch) -> tuple[jax.Array, jax.Array]:
        """Sum the batch's indexer KL over the layers that sowed one, with
        the number of queries it counted.

        A prediction depth's layer sows one query fewer per depth; its leading queries are the rows' leading
        positions, so the weights are cut to match."""
        kls = _indexer_kls(sown)
        if not kls:
            raise ValueError(
                "no attention layer sowed an indexer KL, though the model's mla "
                "mixer carries the indexer")
        # The KL's own width, at least fp32: a float64 model's KL is summed in float64.
        width = at_least_fp32(jnp.result_type(*kls))
        weights = self._query_weights(prepared, width)
        total = jnp.sum(jnp.stack([
            self.row_mean(kl.astype(width), batch,
                          weights=slice_sequence(weights, None, kl.shape[1])).total for kl in kls]))
        mass = jax.lax.stop_gradient(self.row_mean(weights, batch).total)
        return total / len(kls), mass

    def _warmup_loss(self, params, batch, step: Step) -> tuple[Ratio, Aux[Variables]]:
        """Score the dense warm-up: the indexer's KL alone.

        The main loss is never scored, since nothing it reaches moves.
        """
        assert self.indexer is not None
        prepared = self._text(batch)
        inputs, _ = self._rows(prepared)
        collections = step.sown(INDEXER_COLLECTION)
        packing = {**_inputs(prepared).kwargs(), **counted_passes(batch)}
        with self._watched(prepared, step.watched is not None):
            _, gathered = self._hidden_states(
                thaw(params), inputs, train=step.training, rngs=model_rngs(step.key, training=step.training),
                collections=collections, packing=packing, progress=self.progress(step))
        statistics, kl = self._warmup_statistics(gathered[INDEXER_COLLECTION], prepared, batch)
        reported: dict[str, jax.Array | Ratio] = {"indexer_kl": kl}
        qk, inspected, amax = step.observed(gathered)
        if step.qk_stats:
            peak = _global_qk_max(qk)
            if peak is not None:
                reported["qk/max_logit"] = peak
        return statistics, Aux(reported, qk_stats=qk, inspected=inspected, amax=amax)

    def _warmup_statistics(self, sown, prepared: ModelInputs, batch: Batch) -> tuple[Ratio, Ratio]:
        """The warm-up's loss, the indexer's weighted KL over the queries it
        counted, and the KL per query it reports."""
        assert self.indexer is not None
        total, mass = self._indexer_term(sown, prepared, batch)
        return Ratio(self.indexer.weight * total, mass), Ratio(total, mass)

    def fuses_head(self) -> bool:
        """The training loss takes a tiled head's gradient in its forward (`token_scores`' `z_loss`),
        outside an indexer's warm-up, which scores no head, and the exit objective (`exit_entropy`), whose
        loss weighs each pass's per-token terms by the gate's own trained chances: a loss linear in its
        passes' terms (`pass_weights`) sums each exit's at its pass weight (`_exit_scores`)."""
        return not self._warmup and (self.exit_entropy is None or not self._reads_exits(self.model))

    def scored_units(self, variables: Variables, batch: Batch,
                     step: Step) -> tuple[Ratio | RoutedStatistics, jax.Array] | None:
        """The loss's statistics, scored as `loss` scores them (its mode, its draws, its configured
        terms), with each token's share of the prediction's total, `[B, seq_len]`: its counted cross
        entropy and z-loss and the prediction depths' terms at the position that predicts them, each
        weighted as the total weighs it. The router terms of a routed decoder and an indexer's KL are
        statistics of their own mass (`RoutedStatistics`). None in an indexer's warm-up, whose KL is no
        token's prediction: its whole statistics credit every unit."""
        if self._warmup:
            return None
        scored = self._scored_loss(variables, batch, step, train=step.training)
        return scored.statistics, scored.units * self.row_weights(batch, scored.units.shape[0])[:, None]

    def loss(self, variables, batch, step: Step) -> tuple[Ratio | RoutedStatistics, Aux[Variables]]:
        if self._warmup:
            return self._warmup_loss(variables, batch, step)
        statistics, aux, _, _ = self._scored_loss(variables, batch, step, train=step.training,
                                                  summed=step.training)
        return statistics, aux

    @property
    def predicts_by_head(self) -> bool:
        """Its scores its head's alone where no adaptation scores through more (`ChunkAdaptation`)."""
        return self.adaptation is None

    def predict(self, params, batch, step: Step, *, train: bool, layers: Sequence[int] = (),
                logits: bool = True, terms: HeadRead | None = None,
                ce_gate: TokenGate = "none", correct: bool = False,
                ) -> tuple[Ratio | RoutedStatistics, Aux[Variables], Prediction]:
        """Return the loss with the logits, target weights and `layers` outputs behind it.

        A teacher compares these (`Objective.predict`). The logits are the whole
        `[B, seq_len, vocab]` fp32 tensor that the chunked loss never holds, because a
        distillation's KL reads every column; without `logits` the loss is scored as `loss` scores
        it, its head a tile at a time where its policy tiles it, and the prediction holds none (a
        distillation reading the sampled ids' likelihoods alone). The balance loss's and the router
        z-loss's terms normalize per router, so they come beside the token statistics (`RoutedStatistics`),
        which a distillation keeps apart from its own mass (row 9071: refused). The indexer warm-up scores
        no tokens, so it has nothing to distill. With `correct`, each target's top-1 correctness from the
        scores behind its loss (a validation's metrics, `DistillationObjective._validation_scores`).
        """
        self._refuse_unpredicted()
        statistics, aux, scores, _ = self._scored_loss(params, batch, step, train=train, layers=layers,
                                                       logits=logits, terms=terms, ce_gate=ce_gate,
                                                       predict=True if correct else None)
        assert scores.logits is not None or not logits
        assert scores.correct is not None or not correct
        whole = None if scores.logits is None else constrain(scores.logits, LOGITS)
        # Its final states and their head where its scores are the model's head's alone; an adaptation scores
        # through more than that head (`ChunkAdaptation`), which a caller reading the states would leave out.
        return statistics, aux, Prediction(whole, scores.losses, scores.weights, scores.layers,
                                           final=scores.hidden if self.predicts_by_head else None,
                                           distilled=scores.distilled,
                                           correct=scores.correct if correct else None)

    def final_states(self, params, batch, step: Step, *, layers: Sequence[int] = ()
                     ) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        """The final states its head scores `batch`'s targets from in evaluation mode at `step`, each target's
        its predecessor's where forks give them, and the states of `layers`, no head applied
        (`Objective.final_states`)."""
        self._refuse_unpredicted()
        prepared = self._text(batch)
        self._refuse_blocks(prepared, depths=False)
        inputs, _ = self._rows(prepared)
        hidden, _, kept, _ = self._trunk(thaw(params), prepared, inputs, train=False, rngs=None, opened=[],
                                         packing=_inputs(prepared).kwargs(), layers=layers,
                                         progress=self.progress(step), model=None, depths=False,
                                         watched=False)
        return hidden, kept

    def _refuse_unpredicted(self) -> None:
        """Refuse a prediction where its loss scores no token: the indexer warm-up's."""
        if self._warmup:
            raise ValueError("the indexer warm-up scores no token, so it has no prediction")

    def _scoring_explicit_depth(self, *, train: bool) -> bool:
        """Whether validation scores explicit single pass depths (`val_passes`/`val_primary_pass`) rather
        than combining passes via training `pass_weights`."""
        return (not train and self.exit_entropy is None
                and bool(self.val_passes or self.val_primary_pass is not None))

    def _scored_loss(self, params, batch, step: Step, *, train: bool, layers: Sequence[int] = (),
                     summed: bool = False, logits: bool = False, predict: bool | None = None,
                     terms: HeadRead | None = None, ce_gate: TokenGate = "none") -> _Scored:
        """Score real rows and compute each token's contribution at its target weight.
        Training also includes refinement, whether the caller reads only summed losses,
        full logits, or a student's predictions."""
        prepared = self._text(batch)
        balance = self.balance
        # A batch that marks its real rows weighs its filled ones at nothing (`token_scores`'s `rows`),
        # so a summed loss counts each real row once.
        rows = (self.row_weights(batch, jnp.shape(prepared.tokens)[0]) if VALID_ROWS in batch else None)
        exits = self._reads_exits(self.model) and not self._scoring_explicit_depth(train=train)
        refining = train and step.training and self.refinement is not None
        drawn = refined_at = None
        if refining:
            params, drawn, refined_at = self._query(params, prepared, batch, step)
        scores = self.token_scores(
            params, prepared, train=train, rngs=model_rngs(step.key, training=train),
            progress=self.progress(step),
            routing=balance is not None,
            depths=self.mtp_weight is not None, roles=self._batch_roles(batch),
            qk_stats=step.qk_stats, indexer=self.indexer is not None, layers=layers,
            watched=step.watched is not None,
            z_loss=self.z_loss if summed and self.fuses_head() else None, logits=logits,
            predict=predict, rows=rows, exits=exits, loop_passes=loop_passes_given(batch), amax=step.amax,
            refinement=refining, refined_at=refined_at, terms=terms)
        losses, weights, log_z, correct, routing, depths = (
            scores.losses, scores.weights, scores.log_z, scores.correct, scores.routing, scores.depths)
        qk, kls, sums, passes = scores.qk, scores.indexer, scores.total, scores.exits
        width, length = at_least_fp32(losses.dtype), losses.shape[1]

        def shares(values: jax.Array, counts: jax.Array) -> jax.Array:
            # A target of weight 0 is selected away before its product, as `row_mean` selects it; a
            # term of the leading positions, a depth's or a query's, at the positions that score it.
            counted = jnp.where(counts > 0, values.astype(width), 0) * counts.astype(width)
            return jnp.pad(counted, ((0, 0), (0, length - counted.shape[1])))

        gate = ce_gate_values(ce_gate, losses, scores.logits, scores.distilled, width)
        ce_weights = weights if gate is None else weights * gate
        held, counted, mass_of, normalized = self._targets_weighed(weights, batch, width)
        gated, ce_mass_of = gate is not None and normalized, None  # gated CE of its gated mass (row 19305)
        if gated:
            held, _, ce_mass_of, _ = self._targets_weighed(ce_weights, batch, width)
        ce = Ratio(self.row_mean(losses, batch, weights=weights).total, counted)
        reported: dict[str, jax.Array | Pooled] = {"ce": ce, "perplexity": Exponentiated(ce.total, ce.mass)}
        if correct is not None:
            reported["token_accuracy"] = self.accuracy(correct, batch, weights)
        prediction, mass, mass_weights, units, non_ce, ce_reported = combine_ce_terms(
            losses, weights, ce_weights, batch, passes=passes, exit_entropy=self.exit_entropy,
            pass_over=lambda count, ran: self._weights_over(self.model, count, ran, width),
            held=held, mass_of=mass_of, row_mean=self.row_mean,
            shares=shares, gate=gate, width=width, counted=counted, ce_mass_of=ce_mass_of)
        reported.update(ce_reported)
        if self.z_loss:
            z_total = self.z_loss * self.row_mean(jnp.square(log_z), batch, weights=weights).total
            units = units + self.z_loss * shares(jnp.square(log_z), weights)
            reported["z_loss"] = Ratio(z_total, counted)
            if sums is None:
                non_ce.append(z_total)
        if sums is not None:
            prediction = Ratio(sums, mass)
        if self.mtp_weight is not None:
            mtp_total = jnp.mean(jnp.stack([
                self.row_mean(depth_losses, batch, weights=depth_weights).total if depth_sum is None
                else depth_sum
                for depth_losses, depth_weights, depth_sum in depths]))
            units = units + self.mtp_weight / len(depths) * sum(
                shares(depth_losses, depth_weights) for depth_losses, depth_weights, _ in depths)
            reported["mtp_ce"] = Ratio(mtp_total, counted)
            non_ce.append(self.mtp_weight * mtp_total)
        ungated = (Ratio(sum(non_ce[1:], non_ce[0]), mass),) if non_ce and gated else ()
        if non_ce and not gated:
            prediction = Ratio(prediction.total + sum(non_ce[1:], non_ce[0]), mass)
        if scores.refinement is not None:  # a gated loss's its own term over the ungated mass (row 19305)
            joined, units, refined = self._refined(
                params, prepared, scores.refinement, drawn, weights, mass_weights, step,
                Ratio(jnp.zeros_like(prediction.total), mass) if gated else prediction, units,
                passes and passes[0], rows)
            prediction, ungated = (prediction, (*ungated, joined)) if gated else (joined, ungated)
            reported.update(refined)
        indexed = None
        if self.indexer is not None:
            # The KL per counted query, the paper's quantity, which the loss weighs by its own count: the
            # queries a step reads, every real token's, not the targets its role counts (row 13705: one
            # assistant target among a hundred queries weighed the KL a hundredfold). A term of its own
            # mass, beside the prediction (`RoutedStatistics.auxiliary`), no token's share of it (`units`).
            assert kls is not None, "an indexer's scores hold its KL"
            total, queries = self._indexer_term(kls, prepared, batch)
            reported["indexer_kl"] = Ratio(total, queries)
            indexed = Ratio(self.indexer.weight * total, queries)
        statistics: Ratio | RoutedStatistics = prediction
        effects = None
        if balance is not None:
            queries = (self._query_weights(prepared, bool)
                       & (self.row_weights(batch, weights.shape[0]) > 0)[:, None])
            statistics, effects, metrics = balance.compose(
                params, prediction, routing or {}, batch, queries, prepared.token_fields)
            reported.update(metrics)
        if indexed is not None or normalized:  # each its own mass: an indexer's KL, a normalized prediction
            apart, routed = () if indexed is None else (indexed,), (
                statistics if isinstance(statistics, RoutedStatistics) else RoutedStatistics(statistics))
            statistics = dataclasses.replace(routed, auxiliary=(*routed.auxiliary, *apart),
                                             prediction_terms=(*routed.prediction_terms, *ungated))
        if scores.moved is not None:
            # What a carried level moved (a run that carries it, `Adapted.moved`), beside the router counts,
            # which an update sums and carries on.
            effects = {CARRIED: scores.moved, **({} if effects is None else {_ROUTED: effects})}
        if step.qk_stats:
            peak = _global_qk_max(qk)
            if peak is not None:
                reported["qk/max_logit"] = peak
        return _Scored(statistics, Aux(reported, qk_stats=qk, effects=effects, inspected=scores.inspected,
                                       amax=scores.amax), scores, units)

    def _targets_weighed(self, weights: jax.Array, batch: Batch, width) -> tuple[
            Callable[[jax.Array], jax.Array], jax.Array,
            Callable[[Weighs], tuple[jax.Array, jax.Array]], bool]:
        """How its loss weighs its targets' cross entropies (`token_weights`): a cross entropy's weighing, at
        its probability's weight where it weighs them so (`ProbabilityWeights`), read from that cross entropy
        alone; the targets' count; the loss's per-token mass weights and total mass, from how its term
        combines its cross entropies (each pass's at its share or its exit's chance, a weighing given each):
        raw `weights` and their count, or where it normalizes them their probability weights combined so,
        held still, and their sum; and whether it normalizes them, its prediction then a term of that mass
        apart from any its holder adds over their count (a distillation's teacher's terms,
        `RoutedStatistics`)."""
        probability = self.token_weights

        def held(values: jax.Array) -> jax.Array:
            wide = values.astype(width)
            return values if probability is None else wide * probability.held(wide)

        counted = jax.lax.stop_gradient(self.row_mean(weights, batch).total)

        def mass_of(combined: Weighs) -> tuple[jax.Array, jax.Array]:
            if probability is None or not probability.normalized:
                return weights, counted
            weighing = probability
            chances = combined(lambda values: weighing.held(values.astype(width)))
            effective = jax.lax.stop_gradient(weights.astype(width) * chances)
            return effective, jax.lax.stop_gradient(self.row_mean(effective, batch).total)

        return held, counted, mass_of, probability is not None and probability.normalized

    def _query(self, params, prepared: ModelInputs, batch: Batch, step: Step):
        """Draw one time per document. Defer the query only if it depends on the
        scored exits or needs to continue the detached trajectory."""
        assert self.refinement is not None
        self.refinement.check_count(batch)
        inputs = self._rows(prepared)[0]
        documents, segments = token_documents(batch.get(DOCUMENTS_FIELD),
                                              field_coordinates(_inputs(prepared).token_fields, inputs.shape))
        query_times = times(step, inputs.shape[0], documents)[0]
        drawn = query_times, documents, segments
        if self.refinement.separate_query(self.model):
            return query_weights(self.model, params, inputs.shape), drawn, None
        at = query_times if documents is None else query_at(
            query_times, inputs.shape[0], inputs.shape[1:], documents, segments)
        return params, drawn, at


    def _refined(self, params, prepared: ModelInputs, walked, drawn: tuple | None, weights: jax.Array,
                 mass_weights: jax.Array, step: Step, prediction: Ratio, units: jax.Array, losses,
                 row_weights: jax.Array | None
                 ) -> tuple[Ratio, jax.Array, dict[str, Ratio]]:
        """Join the document-weighted refinement term, each token's share at its effective target mass."""
        term = self.refinement
        assert term is not None
        assert drawn is not None, "the refinement query draws times before the forward"
        query_times, documents, segments = drawn
        rows = weights.shape[0]
        owned = owners(rows, documents, weights if segments is None else segments)
        masses = owned_masses(mass_weights, owned, rows if documents is None else rows * documents.shape[1])
        inputs = _inputs(prepared)

        def query(_site, anchor, at, tau):
            model = self._scored_trunk(self.model)
            return model.apply(thaw(params), anchor, at, tau, inputs.tokens, train=True,
                               rngs=query_rngs(step.key), method="refined", **inputs.kwargs(),
                               **progressed(model, self.progress(step)))

        real = real_slots(inputs.token_fields, weights.shape)
        if row_weights is not None:
            real = real & (row_weights[:, None] > 0)
        field = query if term.separate_query(self.model) else None
        cand_losses = losses
        cand_weights = None
        if losses is not None and self.token_weights is not None:
            prob = self.token_weights
            width = at_least_fp32(losses[0].dtype)
            if prob.normalized:
                cand_weights = tuple(
                    jax.lax.stop_gradient(weights.astype(width) * prob.held(loss.astype(width)))
                    for loss in losses)
            else:
                cand_losses = tuple(loss.astype(width) * prob.held(loss.astype(width)) for loss in losses)
        sums = refinement_sums(field, walks(walked), step, rows=rows, documents=documents,
                               segments=segments, real=real,
                               query_times=query_times, term=term, model=self.model,
                               best=term.best(cand_losses, mass_weights, owned, masses,
                                              pass_weights=cand_weights))
        terms = terms_of(sums)
        # Each token's share of its document's term, at its effective target mass (`_Scored.units`).
        shared = jnp.where(owned >= 0, jnp.take(terms, jnp.maximum(owned, 0)), 0)
        shared = shared * mass_weights.astype(terms.dtype)
        units = units + term.weight * jnp.pad(shared, ((0, 0), (0, units.shape[1] - shared.shape[1])))
        refined = mass_weighted(terms, masses)
        drawn_times = (query_times if documents is None else query_times[:, 1:]).reshape(-1)
        return with_term(prediction, refined, term.weight), units, {
            "refinement": refined, **refinement_metrics(sums, terms, masses, drawn_times)}

    def evaluate(self, params, batch, step: Step):
        """Score the complete batch teacher-forced, using EMA when present; the
        rows and roles are read outside the compiled scoring."""
        prepared: Batch = {TEXT_KEY: self._text(batch), ROLES_KEY: self._batch_roles(batch)}
        if LOOP_PASSES in batch:
            prepared[LOOP_PASSES] = batch[LOOP_PASSES]
        return super().evaluate(params, prepared, step)

    def validation_loss(self, variables: Variables, batch: Batch, step: Step):
        return super().validation_loss(
            variables, with_primary_pass(batch, self.val_passes, self.val_primary_pass), step)

    def _validation_pass_losses(self, params, batch, step: Step):
        def score_depth(depth: jax.Array):
            dated = {**batch, LOOP_PASSES: depth}
            if self._warmup:
                return self._warmup_loss(params, dated, dataclasses.replace(step, training=False))[0]
            return self._scored_loss(params, dated, step, train=False, predict=False)[0]

        main, by_depth, depths = map_val_passes(self.val_passes, self.val_primary_pass, score_depth)
        return main, PassReports(tuple((by_depth[d], None) for d in depths), depths=depths)

    def _validation_report(self, variables: Variables, batch: Batch, step: Step, *, loss: bool,
                           evaluate: bool):
        if loss and not evaluate and self.val_passes:
            return self.program('val_pass_losses', self._validation_pass_losses)(
                self.evaluation_variables(variables, step), batch, step)
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)

    def _evaluation_scores(self, params, batch, step) -> TokenScores | tuple[TokenScores, PassReports]:
        """The batch's token scores, with per-pass `PassReports` for `pass_weights` or `val_passes`."""
        if self.val_passes:
            def score_depth(depth: jax.Array) -> TokenScores:
                sc = self.token_scores(params, batch[TEXT_KEY], roles=self._batch_roles(batch), predict=True,
                                       loop_passes=depth)
                assert sc.correct is not None
                return TokenScores(sc.losses, sc.weights, sc.correct)

            main, by_depth, depths = map_val_passes(self.val_passes, self.val_primary_pass, score_depth)
            return main, PassReports(tuple((None, by_depth[d]) for d in depths), depths=depths)
        depth_arg = loop_passes_given(batch)
        if depth_arg is None and (primary := primary_val_depth(self.val_passes, self.val_primary_pass)):
            depth_arg = jnp.asarray(primary, jnp.int32)
        weighed = (self.pass_weights is not None and self._reads_exits(self.model)
                   and not self._scoring_explicit_depth(train=False))
        scores = self.token_scores(params, batch[TEXT_KEY], roles=batch[ROLES_KEY], predict=True,
                                   exits=weighed, loop_passes=depth_arg)
        return reported_exit_passes(scores, batch, pass_weights=self.pass_weights,
                                    row_mean=self.row_mean, token_scores_cls=TokenScores, losses=False)

    def _warmup_depth_scores(self, params, batch, depth: jax.Array | None):
        prepared = self._text(batch)
        scores = self.token_scores(params, prepared, roles=self._batch_roles(batch), indexer=True,
                                   predict=True, loop_passes=depth)
        statistics, _ = self._warmup_statistics(scores.indexer, prepared, batch)
        return statistics, scores

    def _validation_scores(self, params, batch, step: Step) -> tuple[
            Ratio | RoutedStatistics, TokenScores | tuple[TokenScores, PassReports]]:
        """The validation loss and the batch's scores, from one scoring of it (`val_passes` scores each
        explicit depth once via `lax.map` and labels `PassReports.depths`)."""
        if self.val_passes:
            def score_depth(depth: jax.Array):
                if self._warmup:
                    stats, sc = self._warmup_depth_scores(params, batch, depth)
                else:
                    stats, _, sc, _ = self._scored_loss(params, {**batch, LOOP_PASSES: depth}, step,
                                                        train=False, predict=True)
                assert sc.correct is not None
                return stats, TokenScores(sc.losses, sc.weights, sc.correct)

            (main_stats, main_scores), by_depth, depths = map_val_passes(
                self.val_passes, self.val_primary_pass, score_depth)
            return main_stats, (main_scores, PassReports(tuple(by_depth[d] for d in depths), depths=depths))
        dated = with_primary_pass(batch, self.val_passes, self.val_primary_pass)
        if self._warmup:
            statistics, scores = self._warmup_depth_scores(params, dated, loop_passes_given(dated))
        else:
            statistics, _, scores, _ = self._scored_loss(params, dated, step, train=False, predict=True)
        return statistics, reported_exit_passes(
            scores, dated, pass_weights=self.pass_weights, row_mean=self.row_mean,
            token_scores_cls=TokenScores, losses=True)


class Perplexity:
    """Reports exp of the cross entropy per counted target over a whole pass.

    Each batch is weighted by its own count of counted targets, so a packed or
    padded pass whose batches differ in size is scored per token, and a batch with
    no counted target contributes nothing.
    """

    name = "perplexity"
    reads = TokenScores
    shown = Shown(better="lower")

    def __call__(self, artifact: Artifact, batch: Batch, /) -> tuple[float, float]:
        assert isinstance(artifact, TokenScores), "the trainer hands a metric the artifact it reads"
        weights = np.asarray(artifact.weights, dtype=np.float64)
        losses = np.asarray(artifact.losses, dtype=np.float64)
        # A target of no weight is selected away before its product, so a padded target's infinite
        # loss adds nothing (`Objective.row_mean`'s `weights`).
        return float(np.sum(np.where(weights != 0, losses, 0.0) * weights)), float(np.sum(weights))

    merge = staticmethod(merge_totals)

    def finalize(self, accumulated: tuple[float, float]) -> float:
        total, count = accumulated
        if count == 0:
            raise ValueError("no counted target in the validation pass")
        return float(np.exp(total / count))
