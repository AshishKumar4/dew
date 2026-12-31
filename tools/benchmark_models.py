"""Build Dew objectives, trainers and fixed host batches for benchmark cases."""

import contextlib
import dataclasses
import functools
import gc
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, TypedDict

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from benchmark_cases import (
    TEXT_FEATURES,
    TEXT_TOKENS,
    Case,
    _count,
    canvas_split,
    images_per_row,
    media_pixels,
    token_rows,
)
from jax.sharding import Mesh

import dew.nn.backbones
import dew.nn.backbones.jepa  # noqa: F401  (registers the kind)
from dew.batch import Variables
from dew.data import Memory, preferences
from dew.data.chat import ROLES_KEY, Role
from dew.data.compile import compile as compile_data
from dew.data.dataset import Closeable, DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import Choice, DecisionObjective, Example, Specials, decisions
from dew.decision.layout import SegmentLayout
from dew.diffusion import presets
from dew.diffusion.discrete import MDLM
from dew.distributed.batches import DevicePrefetchIterator
from dew.inputs import CharTable, Condition, Field, InputSpec
from dew.inputs.condition import ConditionEncoder
from dew.layout import Coordinates, SegmentBound, coordinates
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.flux import FluxTransformer
from dew.nn.backbones.flux2 import Flux2Transformer
from dew.nn.backbones.qwen_image import QwenImageTransformer
from dew.nn.backbones.sd3 import SD3Transformer
from dew.nn.backbones.unet_condition import UNet2DCondition
from dew.nn.backbones.wan import WanTransformer
from dew.nn.backbones.z_image import ZImageTransformer
from dew.nn.diffusion_gemma import DiffusionGemma
from dew.nn.inputs import DenoisingCondition, ModelInputs
from dew.nn.kernels.generation import compile_only_gpus
from dew.nn.multimodal import MultimodalTransformer, VisionConditioner
from dew.nn.vision import ProjectorBase, TowerBase
from dew.objectives.base import Objective
from dew.objectives.diffusion import BlockDiffusionObjective, DiffusionObjective
from dew.objectives.diffusion.masked import MaskedDiffusionObjective
from dew.objectives.jepa import JepaObjective, MultiBlockMask
from dew.objectives.lm import LMObjective
from dew.objectives.rl import DPOObjective, GRPOObjective, sessions
from dew.optim import OptimConfig
from dew.registry import models, optimizers, projectors, read_arguments, resolve_dtype, towers
from dew.state import TrainState
from dew.telemetry.benchmark import carried
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.ahead import AheadOfTime, compile_ahead, step_batch
from dew.training.guided import Trials

Batch = dict[str, np.ndarray | Mapping[str, np.ndarray] | ModelInputs | Coordinates | SegmentBound]

_DECISION_SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
_DECISION_QUESTION = Choice("Team?", {"a": "alpha", "b": "bravo", "c": "delta"})
_DECISION_LABELS = ("a", "b", "c")


@dataclasses.dataclass(frozen=True, eq=False)
class _DenoisingTextTable(ConditionEncoder[str]):
    """Synthetic token and pooled features for native diffusion models."""

    table: CharTable
    params: Variables
    features: int
    pooled_features: int | None
    guidance: float | None
    masked: bool = False
    """Whether the condition marks the real tokens, as Z-Image reads them."""

    @classmethod
    def from_pretrained(cls, checkpoint: str = "char_table", *, params: Variables | None = None,
                        tokens: int = TEXT_TOKENS, features: int = TEXT_FEATURES,
                        pooled_features: int | None = None, guidance: float | None = None,
                        masked: bool = False,
                        vocab: int = 130, seed: int = 0, dtype=None):
        table = CharTable.from_pretrained(checkpoint, params=params, tokens=tokens, vocab=vocab, seed=seed,
                                          dtype=dtype, features=max(features, pooled_features or 0))
        return cls(table, table.params, features, pooled_features, guidance, masked)

    def tokenize(self, texts: Sequence[str]) -> Mapping[str, np.ndarray]:
        return self.table.tokenize(texts)

    def encode(self, params: Variables, tokens) -> DenoisingCondition:
        text = self.table.encode(params, tokens)
        hidden = text.hidden
        pooled = None if self.pooled_features is None else hidden[:, 0, :self.pooled_features]
        guidance = None if self.guidance is None else jnp.full((hidden.shape[0],), self.guidance)
        return DenoisingCondition(hidden[..., :self.features], pooled, guidance=guidance,
                                  mask=jnp.asarray(text.mask, bool) if self.masked else None)

    def recorded_fields(self) -> dict:
        return {**self.table.recorded_fields(), "features": self.features,
                "pooled_features": self.pooled_features, "guidance": self.guidance, "masked": self.masked}


class TrainerMesh(TypedDict):
    """The trainer's fields a case's mesh record names (`trainer_mesh`)."""

    mesh: MeshSpec
    split: int
    microbatches: int | None


def trainer_mesh(mesh: Mapping[str, int | tuple[str, ...]]) -> TrainerMesh:
    """The trainer's `mesh`, `split` and `microbatches` a case's mesh record names: its MeshSpec fields (its
    axes' sizes and the axes it makes explicit), its step read whole (`split=1`) and, under pipeline stages,
    the microbatches its pipeline feeds (`Trainer`'s `microbatches`), one a stage where it names none.
    Refuses a field it lacks, and microbatches where it stages none."""
    fields = {f.name for f in dataclasses.fields(MeshSpec)}
    unknown = sorted(set(mesh) - fields - {"microbatches"})
    if unknown:
        raise ValueError(f"mesh has no field {unknown}; it names MeshSpec's fields {sorted(fields)} "
                         f"and microbatches")
    microbatches = mesh.get("microbatches")
    if not (microbatches is None or isinstance(microbatches, int)):
        raise ValueError(f"a mesh's microbatches are a count, not {microbatches!r}")
    sizes = {name: value for name, value in mesh.items() if name != "microbatches"}
    spec = dataclasses.replace(MeshSpec(), **sizes)
    if microbatches is not None and spec.stage == 1:
        raise ValueError(f"a mesh's microbatches are its pipeline's, and it stages none: {mesh}")
    # A case's step is read whole, climbing the remat ladder where it must, never split to fit; a pipeline
    # feeds the microbatches its record names, else one a stage.
    return {"mesh": spec, "split": 1, "microbatches": microbatches}


def media_values(case: Case) -> tuple[str, TowerBase, ProjectorBase, int]:
    """The wrapper's media fields as built values: the checkpoint family, the
    tower and projector its records name, and the placeholder token id."""
    media = case.media or {}
    family = media.get("family")
    if not isinstance(family, str) or not family:
        raise ValueError(f"a media case names its checkpoint family, got {family!r}")
    tower, projector = media.get("tower"), media.get("projector")
    if not isinstance(tower, Mapping):
        raise ValueError(f"a media case's tower is a record, got {tower!r}")
    if not isinstance(projector, Mapping):
        raise ValueError(f"a media case's projector is a record, got {projector!r}")
    token = media.get("image_token_id")
    if type(token) is not int or token < 0:
        raise ValueError(f"a media case's image_token_id is an id, got {token!r}")
    return family, towers.from_record(tower), projectors.from_record(projector), token


def image_tokens(case: Case) -> int:
    """Text slots one image fills: the soft tokens this case's own projector
    emits for it.

    Read off the tower and projector instead of declared beside them, so a
    row cannot mark a width the modules do not produce. The trace is
    abstract: no parameter is allocated and no kernel compiles.
    """
    _, tower, projector, _ = media_values(case)
    conditioner = VisionConditioner(tower, projector)
    features = jax.eval_shape(
        lambda pixels: conditioner.init_with_output(
            jax.random.key(0), {"pixel_values": pixels})[0],
        jax.ShapeDtypeStruct((1, 1, *media_pixels(case)), np.float32))
    return features.shape[1]


def objective_keywords(case: Case, constructor: type) -> Mapping[str, Any]:
    """The case's own objective keywords (`Case.objective`), with its head chunking where it names one:
    what every language-model objective it builds, a decoder's or a canvas's, is given, each read against
    `constructor`'s arguments as a run's record is (`dew.registry.read_arguments`)."""
    chunks: dict[str, Any] = {} if case.head_chunks is None else {"head_chunks": case.head_chunks}
    return read_arguments(constructor, {**chunks, **case.objective})


def _decision_objective(case: Case, model) -> DecisionObjective:
    """`DecisionObjective` over `model` using `ByteTokenizer` and `SegmentLayout.state_first_row` unless
    `case.objective` supplies its own layout, head, pass weighting, or packing segments."""
    vocab = _count(case.trunk_fields(), "vocab_size", case.architecture)
    if vocab < 256:
        raise ValueError(f"{case.label} trains a decision objective with ByteTokenizer, which requires "
                         f"vocab_size >= 256, got {vocab}")
    if case.head_chunks is not None:
        raise ValueError(f"{case.label} trains a decision objective, which takes no head_chunks")
    keywords: dict[str, Any] = dict(read_arguments(DecisionObjective, case.objective))
    if case.packed_documents and "segments" in keywords and keywords["segments"] != case.packed_documents:
        raise ValueError(
            f"{case.label} states conflicting packing: packed_documents={case.packed_documents} "
            f"and objective['segments']={keywords['segments']!r}")
    keywords.setdefault("tokenizer", ByteTokenizer())
    keywords.setdefault("specials", _DECISION_SPECIALS)
    keywords.setdefault("segments", max(1, case.packed_documents))
    keywords.setdefault("layout", SegmentLayout.state_first_row(max_len=case.seq_len))
    return DecisionObjective(model, **keywords)


def decoder_objective(
    case: Case, model,
) -> LMObjective | DPOObjective | GRPOObjective | MaskedDiffusionObjective | DecisionObjective:
    """What the case's decoder trains over its rows (`Case.decoder_objective`),
    with its own head chunking where it names one and its further objective
    keywords. Masked diffusion corrupts to the vocabulary's last id, which
    `global_batch` never draws."""
    match case.decoder_objective:
        case "lm":
            return LMObjective(model, case.seq_len, **objective_keywords(case, LMObjective))
        case "sft":
            return LMObjective(model, case.seq_len, loss_role=Role.ASSISTANT,
                               **objective_keywords(case, LMObjective))
        case "dpo":
            return DPOObjective(model, case.seq_len, **objective_keywords(case, DPOObjective))
        case "grpo":
            return GRPOObjective(model, case.seq_len, **objective_keywords(case, GRPOObjective))
        case "mdlm":
            vocab = _count(case.trunk_fields(), "vocab_size", case.architecture)
            return MaskedDiffusionObjective(model, MDLM(mask_id=vocab - 1)(), case.seq_len,
                                            **objective_keywords(case, MaskedDiffusionObjective))
        case "decision":
            return _decision_objective(case, model)


def decoder_trunk(case: Case, trunk: nn.Module) -> CausalTransformer:
    """`trunk`, the decoder a canvas or a media wrapper takes, refused where the case's trunk builds
    another."""
    if not isinstance(trunk, CausalTransformer):
        raise TypeError(f"{case.label}'s trunk {case.trunk} builds a {type(trunk).__name__}, not the decoder "
                        "a canvas or a media wrapper takes")
    return trunk


def build_objective(case: Case, *, widened: bool = False) -> Objective[Any, Any]:
    """The objective a recipe would train for this case.

    The case's dtype and matmul precision go into the model's own fields, as a recipe's model record names
    them (its attention kernel the run's, `generation.chosen(attention=...)`); a unet's
    stages compute in the model's dtype. With `widened` every model computes
    in float64 throughout under x64: layout_parity's fp64 step.

    A composite takes built values rather than a flat record, so its trunk
    takes the fields and the wrapper takes it, the way the pretrained loader
    assembles the same two models (dew.interop.pretrained and
    dew.interop.diffusion_gemma.build).
    """
    if widened:
        dtype = "float32"
    elif case.dtype is None:
        raise ValueError(f"{case.label} names no dtype; build_cases gives it the run's --dtype")
    else:
        dtype = case.dtype

    def built(architecture: str, config: Mapping[str, object]):
        declared = {field.name for field in dataclasses.fields(models[architecture])}
        settings = {"precision": case.matmul_precision}
        return models.build(architecture, {**config, "dtype": jnp.float64 if widened else dtype,
                                           **{key: value for key, value in settings.items()
                                              if value is not None and key in declared}})

    sample_key = "video" if case.frames else "image"
    fields = case.trunk_fields()
    trunk = built(case.trunk, fields)

    if case.canvas is not None:
        prompt, width, count = canvas_split(case)
        model = DiffusionGemma(text=decoder_trunk(case, trunk), canvas_length=width)
        if case.decoder_objective != "lm":
            raise ValueError(f"{case.label} trains canvases, which BlockDiffusionObjective scores; "
                             f"it names decoder_objective={case.decoder_objective!r}")
        objective = BlockDiffusionObjective(
            model, prompt_length=prompt, canvas_size=width, num_canvases=count,
            **objective_keywords(case, BlockDiffusionObjective))
    elif case.media is not None:
        if case.decoder_objective == "decision":
            raise ValueError(f"{case.label} combines media with decoder_objective='decision', which does not "
                             "build synthetic media batches")
        family, tower, projector, token = media_values(case)
        # The decoder carries the attention kernel; the wrapper reads none.
        model = MultimodalTransformer(decoder_trunk(case, trunk), tower, projector, family, token,
                                      dtype=jnp.float64 if widened else resolve_dtype(dtype))
        objective = decoder_objective(case, model)
    elif case.is_lm:
        objective = decoder_objective(case, trunk)
    elif case.predictor is not None:
        model = trunk
        patch = fields.get("patch_size", 16)
        if not isinstance(patch, int):
            raise ValueError(f"{case.architecture}'s patch_size is {patch!r}, not an int")
        grid = (case.image_size // patch, case.image_size // patch)
        objective = JepaObjective(
            model, built("jepa_predictor", {**case.predictor, "grid": grid}),
            MultiBlockMask.for_grid(grid, num_targets=2, scale=(0.2, 0.3)),
            sample=Field(sample_key, case.sample_shape))
    else:
        model = trunk
        preset = presets.EDM(regime="pixel")
        if isinstance(model, QwenImageTransformer):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained())
            preset = presets.Flow()
        elif isinstance(model, WanTransformer):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained(features=model.text_dim))
            preset = presets.Flow()
        elif isinstance(model, ZImageTransformer):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained(features=model.cap_feat_dim,
                                                                      masked=True))
            preset = presets.Flow()
        elif isinstance(model, Flux2Transformer):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained(
                features=model.joint_attention_dim, guidance=3.5 if model.guidance_embeds else None))
            preset = presets.Flow()
        elif isinstance(model, (SD3Transformer, FluxTransformer)):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained(
                features=model.joint_attention_dim, pooled_features=model.pooled_projection_dim,
                guidance=3.5 if isinstance(model, FluxTransformer) and model.guidance_embeds else None))
            preset = presets.Flow()
        elif isinstance(model, UNet2DCondition):
            keyword = "conditioning"
            condition = Condition(_DenoisingTextTable.from_pretrained())
        else:
            keyword = "textcontext"
            condition = Condition(CharTable.from_pretrained(tokens=TEXT_TOKENS, features=TEXT_FEATURES))
        inputs = InputSpec(Field(sample_key, case.sample_shape),
                           {keyword: condition})
        objective = DiffusionObjective(model, preset, inputs)
    return objective


def build_trainer(case: Case, optimizer: optax.GradientTransformation | None = None,
                  ahead: AheadOfTime | None = None, devices: Sequence | None = None) -> Trainer:
    """The trainer a recipe would build for this case, minus the tracker and the
    checkpoints, its mesh over `devices`, this host's where none are given, in the
    case's device order, stepping the optimizer `dew train` builds for the case's
    at 1e-4 (`OptimConfig.build`). A case measures its own
    batch, so the step reads it whole and climbs the remat ladder where it must.
    `ahead`, its step compiled ahead (`ahead_of`), runs as its first step where it
    is that program, so the GPU compiles nothing for it."""
    fields = trainer_mesh(case.mesh)
    if case.device_order is not None:
        by_id = {device.id: device for device in (jax.devices() if devices is None else devices)}
        devices = [by_id[index] for index in case.device_order]
    return Trainer(build_objective(case),
                   optimizer or OptimConfig(
                       optimizer=optimizers.build(case.optimizer, case.optimizer_options),
                       lr=1e-4).build(None),
                   key=0, accumulation=case.accumulation, split=fields["split"],
                   microbatches=fields["microbatches"],
                   mesh=fields["mesh"] if devices is None else fields["mesh"].build(devices),
                   advanced=TrainerAdvanced(layout=Layout(min_shard=case.fsdp_min_param_size), ahead=ahead),
                   checkpoints=None, tracker=None)


def ahead_of(case: Case, generation: str, capacity: int, devices: int = 1,
             platform: str = "cuda") -> AheadOfTime:
    """Case `case`'s step planned and compiled ahead of its run for `devices` compile-only GPUs of the CUDA
    `generation`, its mesh over them, each of `capacity` bytes of memory, on `platform`'s compiler, XLA's or
    Rime's (`dew.training.ahead.compile_ahead`), on any host: what a GPU node's prepare hands its run
    (`build_trainer`'s `ahead`), and what perf_gate's compile rows time."""
    gpus = compile_only_gpus(generation, devices, capacity, platform=platform)
    return compile_ahead(build_trainer(case, devices=gpus), global_batch(case))


def media_row(case: Case, tokens: np.ndarray, rng: np.random.Generator) -> ModelInputs:
    """One media batch in the numeric form a processor hands the model: the
    placeholder run the images fill, the feature each of those slots reads,
    and the pixels themselves.

    Every row marks `image_tokens` slots for each of its images, so every
    feature the tower computes is read by a slot. A shorter run would pay for
    features the decoder never sees, and a longer one would read a feature
    twice.
    """
    _, _, _, token = media_values(case)
    images = images_per_row(case)
    vocab = case.trunk_fields().get("vocab_size")
    if not isinstance(vocab, int) or token >= vocab:
        raise ValueError(
            f"a media row marks its slots with token {token}, which is not in "
            f"{case.architecture}'s vocabulary of {vocab!r}")
    slots = images * image_tokens(case)
    if slots > tokens.shape[1]:
        raise ValueError(
            f"{images} images fill {slots} slots of {case.architecture}'s "
            f"{tokens.shape[1]}-token row, which has no room for them")
    tokens = tokens.copy()
    tokens[:, :slots] = token
    indices = np.full(tokens.shape, -1, np.int32)
    indices[:, :slots] = np.arange(slots)
    pixels = rng.normal(size=(case.batch_size, images, *media_pixels(case)))
    # The host's arrays, as the case's other batches are: a step compiled ahead reads their shapes alone.
    return ModelInputs(*jax.tree.map(np.asarray, (tokens, {"image_indices": indices},
                                                  {"pixel_values": pixels.astype(np.float32)})))


def _decision_batch(case: Case, rng: np.random.Generator, seed: int) -> Batch:
    """One deterministic decision batch built through `DecisionObjective.data()`, packing the objective's
    `segments` (or `max(1, case.packed_documents)` when unbounded) labelled examples into each window."""
    built = build_objective(case if case.dtype is not None else dataclasses.replace(case, dtype="float32"))
    if not isinstance(built, DecisionObjective):
        raise TypeError(f"{case.label} expected DecisionObjective, got {type(built).__name__}")
    docs = built.segments if built.segments is not None else max(1, case.packed_documents)
    asked = {"team": _DECISION_QUESTION}
    probe_state = built.layout.state(built.tokenizer, built.specials, "a")
    laid = built.layout.rows(built.tokenizer, built.specials, "a", asked, tokens=probe_state, request=asked)
    overhead = max(len(row.tokens) for row in laid) - len(probe_state)
    per_doc = built.layout.max_len // docs
    if overhead >= per_doc:
        raise ValueError(f"{case.label}: seq_len={built.layout.max_len} cannot pack {docs} decision rows "
                         f"(row overhead is {overhead} tokens, room per row is {per_doc})")
    slack = 24 if built.none_of_the_above > 0 else 1
    state_bytes = max(1, per_doc - overhead - slack)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz ", dtype=np.uint8)
    count = case.batch_size * docs * 2
    examples = [
        Example(
            rng.choice(alphabet, size=state_bytes).tobytes().decode("ascii"),
            asked,
            {"team": _DECISION_LABELS[index % len(_DECISION_LABELS)]},
        )
        for index in range(count)
    ]
    chain = Memory([{"example": ex} for ex in examples]).pipe(decisions).batch(case.batch_size)
    opened = compile_data(chain, read="memory", objective=built.data(), seed=seed).train(DataPartition())
    try:
        return dict(next(opened))
    finally:
        if isinstance(opened, Closeable):
            opened.close()


def global_batch(case: Case, seed: int = 0) -> Batch:
    """The case's whole batch, drawn the same on every process: draw `seed` of it, seed 0 the one a
    benchmark runs."""
    rng = np.random.default_rng(seed)
    batch: Batch = {}
    if case.is_lm:
        vocab = case.trunk_fields()["vocab_size"]
        if not isinstance(vocab, int):
            raise ValueError(f"{case.architecture}'s vocab_size is {vocab!r}, not an int")
        width = case.seq_len + 1
        prompt = width // 2
        match case.decoder_objective:
            case "decision":
                return _decision_batch(case, rng, seed)
            case "mdlm":
                # Rows of seq_len tokens, none of them the mask id, the
                # vocabulary's last.
                return {"text": rng.integers(0, vocab - 1, size=(case.batch_size, case.seq_len))
                        .astype(np.int32)}
            case "dpo":
                # Pairs that share their prompt, the completions after it counting, a pair a window as
                # a DPO run's batches lay them (`preferences.pair_windows`).
                pairs = rng.integers(0, vocab, size=(case.batch_size, 2, width)).astype(np.int32)
                pairs[:, 1, :prompt] = pairs[:, 0, :prompt]
                completion = np.zeros(pairs.shape, np.int32)
                completion[:, :, prompt:] = 1
                return dict(preferences.pair_windows(pairs, completion, count=case.batch_size))
            case "grpo":
                # One rollout a row, a prompt and the response the mask counts:
                # each row's advantage on its response tokens, and the
                # sampler's likelihood near a fresh model's, so the ratios stay
                # inside the clip and every token moves the gradient.
                response = np.zeros((case.batch_size, width), np.float32)
                response[:, prompt:] = 1
                behavior = (rng.normal(-np.log(vocab), 0.05, size=response.shape) * response).astype(
                    np.float32)
                return {
                    sessions.IDS_KEY: rng.integers(0, vocab, size=response.shape).astype(np.int32),
                    sessions.SEGMENT_IDS_KEY: np.ones(response.shape, np.int32),
                    sessions.POSITIONS_KEY: np.tile(np.arange(width, dtype=np.int32), (case.batch_size, 1)),
                    sessions.RESPONSE_MASK_KEY: response,
                    sessions.ADVANTAGES_KEY: (rng.normal(size=(case.batch_size, 1)) * response).astype(
                        np.float32),
                    sessions.BEHAVIOR_LOG_PROBS_KEY: behavior,
                }
        # A canvas row's target masks are read off the pad id, so a drawn zero
        # would move the objective's own target support with the seed. Every
        # other row takes it as an ordinary token.
        lowest = 1 if case.canvas is not None else 0
        tokens = token_rows(rng, vocab, case.batch_size, width, lowest)
        batch["text"] = tokens if case.media is None else media_row(case, tokens, rng)
        if case.decoder_objective == "sft":
            # A user's turn, then the assistant's, which alone the loss counts.
            roles = np.full((case.batch_size, width), Role.USER, np.int8)
            roles[:, prompt:] = Role.ASSISTANT
            batch[ROLES_KEY] = roles
        if case.packed_documents:
            # Equal documents tiling the row. A packed row from the loader is
            # ragged and can end in padding; what the mask and the kernel cost
            # see is how many segments the row carries, and equal ones make
            # the case reproducible.
            per_document = -(-width // case.packed_documents)
            document = np.repeat(np.arange(case.packed_documents), per_document)[:width]
            rows = (case.batch_size, 1)
            # As the packer lays a batch out (`dew.data.steps.generic.Coordinated`).
            positions = np.arange(width) - document * per_document
            batch["text_coordinates"] = coordinates(
                segments=np.tile(document + 1, rows), positions=np.tile(positions, rows),
                max_segments=case.packed_documents + 1, right_padded=True, xp=np)
    else:
        sample_key = "video" if case.frames else "image"
        batch[sample_key] = rng.integers(
            0, 256, size=(case.batch_size, *case.sample_shape)).astype(np.float32)
        if not case.is_jepa:
            batch["text"] = CharTable.from_pretrained(tokens=TEXT_TOKENS).tokenize(
                ["a flower"] * case.batch_size)
    return batch


def batches(case: Case, mesh: Mesh) -> Iterator[Batch]:
    """This process's share of one host batch, reused: the loader is
    benchmarked by benchmark_data.py. Every process draws the same global
    batch and keeps the rows of the share `DataPartition.of` names, as many
    as a loader would read."""
    partition = DataPartition.of(mesh)
    rows = partition.rows(case.batch_size)
    start = partition.index * rows
    mine = jax.tree.map(lambda leaf: leaf[start:start + rows], global_batch(case))
    while True:
        yield mine


Step = Callable[[TrainState], tuple[TrainState, jax.Array, jax.Array]]
"""One measured training step: the next state, the loss and whether it was finite."""


@dataclasses.dataclass(frozen=True)
class CompiledStep:
    """A case's trainer step compiled on its first placed batch.

    `state` is the placed initial state, `step` runs one compiled step, and
    `compile_seconds` is what compiling it took.
    """

    state: TrainState
    step: Step
    compile_seconds: float
    # Each step's loss and finiteness as it ran, kept on the device (no wait inside a timed window), read by
    # `nonfinite` after it.
    taken: list = dataclasses.field(default_factory=list)

    def nonfinite(self) -> int:
        """How many of the steps run since the last read went non-finite (the step's own finiteness, or its
        loss not finite): read once a window is over, so a timing is never kept from a window any of whose
        steps was invalid, whichever step it was (audit, 2026-11-14: only the last step's was read)."""
        taken = list(self.taken)
        self.taken.clear()
        if not taken:
            return 0
        losses, finite = zip(*taken, strict=True)
        valid = jnp.logical_and(jnp.stack(finite), jnp.isfinite(jnp.stack(losses)))
        return int(jnp.sum(~valid))


@contextlib.contextmanager
def compiled_step(case: Case, trainer: Trainer, *, fixed_batch: bool = False) -> Iterator[CompiledStep]:
    """Place the case's state as a run does (`Trainer.place`), compile its step on the first placed batch
    with the trials a run's compile takes (`Trials`), which profile only its admitted step where
    JAX's AutoPGLE asks, on a copy of the state, and yield it. Each batch is the one `fit` hands its step
    (`step_batch`: its rows marked, its work counted, its host fields apart), so the step is the program a
    run's first step compiles.

    Each step reads the next placed batch, or with `fixed_batch` the first
    one again. The batches stay placed until the block ends.

    What the compile left of the heap is collected before the first step, as a fit collects it
    (`dew.training._fit.settled_heap`): Python's collector otherwise did so among the steps, 0.4 to 1.1 s in
    one window of 0.35 s, which then read as a step 2 to 8 times slower.
    """
    with DevicePrefetchIterator(batches(case, trainer.device_mesh), trainer.device_mesh,
                                prepare=functools.partial(step_batch, trainer)) as source:
        state, _, _ = trainer.place()
        first = next(source)
        jax.block_until_ready((state, first))
        start = time.perf_counter()
        trials = Trials(state, first)
        compiled = trainer.compile(state, first, trials)
        compile_seconds = time.perf_counter() - start
        gc.collect()
        state = trials.state

        def step(state: TrainState) -> tuple[TrainState, jax.Array, jax.Array]:
            state, loss, _, finite, _, _ = compiled(state, first if fixed_batch else next(source))
            found.taken.append((loss, finite))
            return state, loss, finite

        found = CompiledStep(state, step, compile_seconds)
        yield found


def timed_steps(step: Step, state: TrainState, steps: int
                ) -> tuple[TrainState, jax.Array, jax.Array, float]:
    """Run `steps` steps, at least one, dispatched as a run dispatches them, waiting once at the end
    (`dew.telemetry.benchmark.carried`).

    Returns the last state, loss and finiteness, and the seconds the window took.
    """
    (state, loss, finite), (seconds,) = carried(lambda carry: step(carry[0]),
                                                (state, jnp.zeros(()), jnp.zeros((), bool)), steps)
    return state, loss, finite, seconds
