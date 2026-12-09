"""Benchmark cases and presets shared without importing either framework."""

import dataclasses
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from flax import linen as nn

    from dew._records import JSON
    from dew.interop.sources import SourceReference

# The CLIP-L/14 context's shape, from the library's table encoder: a benchmark
# of the model should not spend its first minute downloading a text tower, and
# the step cost depends only on the context's shape.
TEXT_TOKENS = 77
TEXT_FEATURES = 768


def routed(rng: np.random.Generator, rows: int, experts: int) -> np.ndarray:
    """A Dirichlet routing of `rows` rows over `experts` experts, its group sizes summing to `rows`."""
    sizes = np.floor(rng.dirichlet(np.ones(experts)) * rows).astype(np.int32)
    sizes[-1] += rows - sizes.sum()
    return sizes


def token_rows(rng: np.random.Generator, vocab: object, batch: int, width: int,
               lowest: int = 0) -> np.ndarray:
    """A language model benchmark's token rows `[batch, width]` int32 drawn uniformly from `lowest` to the
    vocabulary's size from `rng`, the same bytes in every framework's run of the case."""
    if not isinstance(vocab, int):
        raise ValueError("the decoder preset needs an integer vocabulary size")
    return rng.integers(lowest, vocab, size=(batch, width)).astype(np.int32)


def grouped_operands(rows: int, experts: int, width: int, features: int):
    """A grouped projection's operands in float64, one draw every framework's benchmark casts from:
    seed 0's routing (`routed`), then the input `[rows, width]`, the experts' fan-in-scaled weights
    `[experts, width, features]` and the cotangent `[rows, features]`, in that order."""
    rng = np.random.default_rng(0)
    sizes = routed(rng, rows, experts)
    x = rng.normal(size=(rows, width))
    kernel = rng.normal(size=(experts, width, features)) / np.sqrt(width)
    return sizes, x, kernel, rng.normal(size=(rows, features))

# The two decoders the performance gate and the kernel benchmarks step: a
# dense one 24 layers deep and 1024 wide, and a 12-layer, 768-wide one whose
# every second layer routes eight experts top-2, Qwen3-MoE's
# decoder_sparse_step 2.
LM_DENSE: dict[str, object] = {"vocab_size": 50304, "emb_features": 1024, "num_layers": 24, "num_heads": 16,
                               "mlp_features": 2816, "max_seq_len": 1024}
FINETUNE_4B: dict[str, object] = {
    "vocab_size": 151936, "emb_features": 2560, "num_layers": 36, "num_heads": 32, "num_kv_heads": 8,
    "head_dim": 128, "mlp_features": 9728, "max_seq_len": 2048, "rope_theta": 1000000.0, "norm_eps": 1e-6}
"""A 4B dense decoder at Qwen3-4B's shape: a full fine-tune's model on an 80 GB GPU, fp32 parameters and
AdamW's two moments with remat (`perf_gate`'s fine-tune rows)."""
FINETUNE_1_7B: dict[str, object] = {
    "vocab_size": 151936, "emb_features": 2048, "num_layers": 28, "num_heads": 16, "num_kv_heads": 8,
    "head_dim": 128, "mlp_features": 6144, "max_seq_len": 2048, "rope_theta": 1000000.0, "norm_eps": 1e-6}
"""A 1.7B dense decoder at Qwen3-1.7B's shape: the fine-tune that fits a 40 GB A100 (a 4B one's fp32
parameters, gradients and two moments alone take 64 GB)."""
LM_MOE: dict[str, object] = {
    "vocab_size": 50304, "emb_features": 768, "num_layers": 12, "num_heads": 12, "mlp_features": 2048,
    "max_seq_len": 1024,
    "mixture": {"experts": 8, "top_k": 2, "layers": [1, 3, 5, 7, 9, 11], "dispatch": "global"}}
LM_HYBRID: dict[str, object] = {
    "vocab_size": 50304, "emb_features": 1024, "num_layers": 16, "num_heads": 16, "num_kv_heads": 4,
    "mlp_features": 2816, "max_seq_len": 1024,
    "layer_types": ["linear_attention"] * 3 + ["attention"] + ["linear_attention"] * 3 + ["attention"]
    + ["linear_attention"] * 3 + ["attention"] + ["linear_attention"] * 3 + ["attention"],
    "kinds": {"attention": {}, "linear_attention": {"mixer": {"class": "gated_delta_net", "fields": {
        "linear_num_key_heads": 8, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4}}}}}
"""A Qwen3.5-style hybrid decoder, 16 layers 1024 wide: three gated delta nets of Qwen3.5's head widths to
each attention layer. Its step's compile row gates the time to a hybrid step's first update, the recurrence
template's kernels lowered once each however many layers call them (row 2102: a Qwen3.5-4B step waited 30
minutes while each layer lowered its own)."""
DIT_B: dict[str, object] = {"patch_size": 4, "emb_features": 768, "num_layers": 12, "num_heads": 12,
                            "mlp_ratio": 4}
"""DiT-B/4: the large, compute-dominated SimpleDiT the parity study and the performance gate step."""

@dataclass(frozen=True)
class Case:
    """One measurement: what to build, how much to feed it, how to shard it."""

    architecture: str
    config: dict[str, object] = field(default_factory=dict)
    """The fields of the model the case builds (`trunk`'s), over the checkpoint config's where it names
    one."""
    hf_config: str | None = None
    """A checkpoint, a local directory (or its config.json) or a Hub repo (`repo@revision` pins one,
    `dew.interop.sources.SourceReference.parse`), whose config's translation is the decoder's fields,
    `config`'s over them (`trunk_fields`, `checkpoint_fields`)."""
    dtype: str | None = None
    """Compute dtype, written into the model's `dtype` field; None takes the run's --dtype."""
    matmul_precision: str | None = None
    """What every matmul asks XLA for, written into a model that declares
    `precision`; None keeps the model's own."""
    batch_size: int = 8
    accumulation: int = 1
    """Microbatches of `batch_size` rows the trainer pools into one optimizer
    step; a timed step is one microbatch."""
    optimizer: str = "adam"
    """The optimizer the case's trainer steps by its name (`dew.registry.optimizers`): Adam, AdamW, Muon,
    or any registered optimizer."""
    optimizer_options: dict[str, object] = field(default_factory=dict)
    """Further keywords of the case's optimizer (`dew.registry.optimizers[optimizer]`), such as Muon's
    `weight_decay`, `ns_steps` or `state_dtype`."""
    loop: dict[str, object] | None = None
    """A `dew.nn.backbones.decoder_stack.Loop` record applied to a decoder trunk (`trunk_fields`), such as
    `{"steps": 4, "layers": [4, 28], "implicit": True, "step_norm": False}`."""
    mesh: dict[str, int] = field(default_factory=dict)
    """`MeshSpec` fields, `{"fsdp": 2, "tensor": 2}`; the empty record is
    data parallelism over every device."""
    device_order: list[int] | None = None
    """The global device ids, in the order the mesh lays them out; None is
    `jax.devices()`'s. The innermost axis takes consecutive entries, so
    `[0, 2, 1, 3]` puts a size-2 inner axis across the pairs `[0, 1]` would
    keep together."""
    image_size: int = 32
    channels: int = 3
    """Input channels, including four-channel latent diffusion inputs."""
    frames: int = 0
    """Video models take (frames, H, W, C) samples; 0 means images."""
    predictor: dict[str, object] | None = None
    """Set for JEPA: the architecture is an encoder and this builds its predictor."""
    canvas: dict[str, object] | None = None
    """Set for a block-diffusion decoder: `prompt_length` and `canvas_size`.
    The architecture is the shared encoder/decoder trunk `config` builds, and
    the row of `seq_len + 1` tokens splits into a clean prompt and whole
    canvases the way recipes/lm/train.py's block objective splits it."""
    media: dict[str, object] | None = None
    """Set for a vision-conditioned decoder: the `tower` and `projector`
    records, the `family` and `image_token_id` the wrapper carries, `images`
    per row and the `pixels` shape the checkpoint's processor emits. The
    architecture is the decoder `config` builds and the images ride the batch
    beside the tokens, as they do on the loaded multimodal path."""
    seq_len: int = 0
    """Set for language models: batches are token windows of this length, not images."""
    packed_documents: int = 0
    """Set for language models: documents packed into every row, with the
    segment ids and positions the packed loader emits; 0 feeds a fixed
    window, the form a stream of tokens gives."""
    head_chunks: int | None = None
    """For language models, canvases among them, the vocabulary slices the
    loss scores a batch in; None is the objective's own default."""
    objective: dict[str, object] = field(default_factory=dict)
    """For language models, further keywords of the decoder's objective, such as LMObjective's `balance`
    (an `ExpertBalance` record), or of a canvas's BlockDiffusionObjective, such as `encoder_loss_weight`."""
    decoder_objective: Literal["lm", "sft", "dpo", "grpo", "mdlm", "decision"] = "lm"
    """For language models, what the decoder trains: next-token cross entropy
    ("lm"), the same over the assistant's turns only ("sft"), DPO over
    preference pairs ("dpo"), GRPO's clipped surrogate over rollouts
    ("grpo"), masked diffusion's negative ELBO over a bidirectional
    decoder ("mdlm", MDLM's process), or labelled questions through
    `dew.decision.DecisionObjective` ("decision")."""
    fsdp_min_param_size: int = 2 ** 16

    @property
    def trunk(self) -> str:
        """The architecture whose fields `config` holds: the decoder a canvas or a media case wraps, else the
        case's own."""
        wrapped = self.canvas is not None or self.media is not None
        return "causal_transformer" if wrapped else self.architecture

    def trunk_fields(self) -> dict[str, object]:
        """The fields `trunk` is built from: the checkpoint's (`checkpoint_fields`) where the case names one
        (`hf_config`), at the layers `config` states (`first_layers`), `config`'s fields over them, plus
        `loop` where stated."""
        if self.hf_config is None:
            fields = dict(self.config)
        else:
            from dew.interop.sources import SourceReference

            # A checkpoint's config.json names the directory holding it; no other file names a checkpoint.
            named = Path(self.hf_config)
            if named.is_file() and named.name != "config.json":
                raise ValueError(f"{self.hf_config} is no checkpoint's config.json; name its checkpoint's "
                                 f"directory, or a Hub repo")
            source = SourceReference.parse(str(named.parent) if named.is_file() else self.hf_config)
            fields = {**first_layers(checkpoint_fields(source), self.config.get("num_layers")), **self.config}
        if self.loop is not None:
            if "loop" in fields:
                raise ValueError(f"{self.label} states a loop in both Case.loop and Case.config['loop']")
            fields["loop"] = self.loop
        return fields

    def resolved(self) -> "Case":
        """The case with its checkpoint's fields and `loop` in `config` (`trunk_fields`), naming no
        checkpoint: what a cache of its results is keyed by, whatever the checkpoint's file holds later."""
        return dataclasses.replace(self, config=self.trunk_fields(), hf_config=None, loop=None)

    def record(self) -> "dict[str, JSON]":
        """The case as the JSON object `benchmark_step.cases_from_json` reads back: each field as it is but
        `config`, `optimizer_options` and `loop`, whose values are written as the records of their declared
        fields (`dew.registry.argument_records`): a translated config's records and its values already built
        (a family's mixer) alike, which `dataclasses.asdict` cannot write."""
        from dew.nn.backbones.decoder_stack import Loop
        from dew.registry import argument_records, models, optimizers

        fields = {name.name: getattr(self, name.name) for name in dataclasses.fields(self)}
        loop = None if self.loop is None else argument_records(Loop, self.loop)
        return {
            **fields,
            "config": argument_records(models[self.trunk], self.config),
            "optimizer_options": argument_records(optimizers[self.optimizer], self.optimizer_options),
            "loop": loop,
        }

    @property
    def is_jepa(self) -> bool:
        return self.predictor is not None

    @property
    def is_lm(self) -> bool:
        return self.seq_len > 0

    @property
    def packs_documents(self) -> bool:
        """Whether --packed-documents means anything for this case: a plain
        token window packs, a canvas row is the objective's own fixed
        geometry, a media row is what a processor emitted, and pairs,
        rollouts and a masked-diffusion row have their own columns."""
        return (self.is_lm and self.canvas is None and self.media is None
                and self.decoder_objective in ("lm", "sft", "decision"))

    @property
    def sample_shape(self) -> tuple[int, ...]:
        square = (self.image_size, self.image_size, self.channels)
        return square if self.frames == 0 else (self.frames, *square)

    @property
    def label(self) -> str:
        mixture = self.config.get("mixture")
        experts = f" x{mixture['experts']}experts" if isinstance(mixture, dict) else ""
        loop_spec = self.loop if self.loop is not None else self.config.get("loop")
        loop_steps = (loop_spec.get("steps") if isinstance(loop_spec, Mapping)
                      else getattr(loop_spec, "steps", None))
        looped = f" x{loop_steps}loop" if loop_steps else ""
        canvases = f" x{canvas_split(self)[2]}canvas" if self.canvas else ""
        images = f" x{images_per_row(self)}img" if self.media else ""
        kind = " decision" if self.decoder_objective == "decision" else ""
        opt = "" if self.optimizer == "adam" else f" {self.optimizer}"
        order = "" if self.device_order is None else " order" + "".join(map(str, self.device_order))
        pooled = "" if self.accumulation == 1 else f" x{self.accumulation}acc"
        return (f"{self.architecture}{experts}{looped}{canvases}{images}{kind}{opt} "
                f"b{self.batch_size}{pooled} {mesh_label(self.mesh)}{order}")


def checkpoint_fields(source: "SourceReference") -> dict[str, object]:
    """The decoder fields Dew builds from a checkpoint's Hugging Face config, a local directory's or a Hub
    repo's at its revision (`source`), of which nothing else is read but its tensors' names, from their
    headers, where a quantized wrapper's selection needs them: a decoder's own, a wrapper's language model
    as a text-only load reads it (`decoder_config`: its head policy and overrides, its quantized selection
    renamed with its tensors, ledgers 3006, 3138), or DiffusionGemma's trunk, the causal text tower its
    assembly builds (`diffusion_gemma.text_config`), which a text-only load does not take."""
    from dew.interop import diffusion_gemma, sources
    from dew.interop.hf_decoders import decoder_config, translate_config

    # One snapshot, the config's and the headers' commit alike (`snapshot(weights=False)`).
    root = source.metadata()
    config = json.loads((root / "config.json").read_text())

    def inventory():
        stored = sources.stored_tensors(source, root)
        return None if stored is None else stored.keys()

    trunk = (diffusion_gemma.text_config(config) if config.get("model_type") == "diffusion_gemma"
             else decoder_config(config, inventory))
    return dict(translate_config(trunk))


PER_LAYER = ("layer_types", "mlp_features", "activation_sparsity_pattern")
"""A decoder's fields that state one value a layer (`CausalTransformer`'s: its pattern, a width a layer, a
sparsity a layer), where they are lists."""


def first_layers(fields: Mapping[str, object], layers: object) -> dict[str, object]:
    """A checkpoint's decoder `fields` at its first `layers` where a case states fewer than it holds: each
    per-layer list (`PER_LAYER`) cut to them, as a checkpoint truncated to those layers states it (row
    15656: Qwen3-8B's 36-entry pattern beside a case's 3 layers was refused when its model was built)."""
    depth = fields.get("num_layers")
    if not isinstance(layers, int) or not isinstance(depth, int) or not 0 < layers < depth:
        return dict(fields)

    def cut(name: str, value: object) -> object:
        if name in PER_LAYER and isinstance(value, list | tuple) and len(value) == depth:
            return value[:layers]
        return value

    return {name: cut(name, value) for name, value in fields.items()}


def mesh_label(mesh: Mapping[str, int | tuple[str, ...]]) -> str:
    """`fsdp2-tensor2`, the mesh's sharded axes in MeshSpec order, then the
    axes it makes Explicit (`fsdp2-explicit_data`); `data` for none."""
    named = [f"{name}{mesh[name]}"
             for name in ("fsdp", "expert", "tensor", "sequence", "stage", "microbatches", "replicas")
             if mesh.get(name) not in (None, 1)]
    explicit = mesh.get("explicit")
    if isinstance(explicit, tuple):
        named += [f"explicit_{axis}" for axis in explicit]
    return "-".join(named) or "data"


def _count(record: Mapping[str, object], key: str, owner: str) -> int:
    value = record.get(key)
    if type(value) is not int or value < 1:
        raise ValueError(f"{owner} needs a positive integer {key}, got {value!r}")
    return value


def canvas_split(case: Case) -> tuple[int, int, int]:
    """A block-diffusion row as (prompt_length, canvas_size, num_canvases).

    The row holds `seq_len + 1` tokens, the width the token-windows loader
    emits, and splits the way recipes/lm/train.py splits it for the official
    fine-tuning objective: a clean prompt, then whole canvases.
    """
    canvas = case.canvas or {}
    prompt = _count(canvas, "prompt_length", "a canvas case")
    width = _count(canvas, "canvas_size", "a canvas case")
    response = case.seq_len + 1 - prompt
    if response < width or response % width:
        raise ValueError(
            f"{case.architecture}'s row of {case.seq_len + 1} tokens is not "
            f"{prompt} prompt tokens followed by whole canvases of {width}")
    return prompt, width, response // width


def images_per_row(case: Case) -> int:
    return _count(case.media or {}, "images", "a media case")


def media_pixels(case: Case) -> tuple[int, ...]:
    """One processed image's (channels, height, width), as a processor emits it."""
    shape = (case.media or {}).get("pixels")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 3
            or any(type(size) is not int or size < 1 for size in shape)):
        raise ValueError(
            f"a media case's pixels is [channels, height, width], got {shape!r}")
    return tuple(shape)


def cpu_smoke_cases() -> list[Case]:
    """Tiny enough to run anywhere, real enough to compile the same step.

    The last two are the composites at a size a CPU compiles in seconds: the
    same wrappers, the same objectives and the same media and canvas work as
    --preset small, on a single-layer decoder.
    """
    tiny_decoder: dict[str, object] = {"vocab_size": 64, "emb_features": 16,
                                       "num_layers": 1, "num_heads": 2,
                                       "mlp_features": 32, "max_seq_len": 16}
    return [
        Case("simple_dit", {"patch_size": 4, "emb_features": 16, "num_layers": 1,
                            "num_heads": 2, "mlp_ratio": 2},
             batch_size=8, image_size=8, fsdp_min_param_size=256),
        Case("unet_2d_condition", {"stages": [{"features": 16, "heads": 2}, {"features": 32, "heads": 2}],
                                    "norm_groups": 8, "blocks_per_level": 1,
                                    "in_channels": 4, "out_channels": 4},
             batch_size=8, image_size=8, channels=4, fsdp_min_param_size=256),
        Case("sd3_transformer", {"in_channels": 4, "out_channels": 4, "num_layers": 2,
                                  "heads": 2, "head_dim": 8, "joint_attention_dim": 16,
                                  "caption_projection_dim": 16, "pooled_projection_dim": 32,
                                  "sample_size": 8, "pos_embed_max_size": 4},
             batch_size=8, image_size=8, channels=4, fsdp_min_param_size=256),
        Case("flux_transformer", {"in_channels": 16, "out_channels": 16,
                                   "num_layers": 1, "num_single_layers": 1, "heads": 2,
                                   "head_dim": 8, "joint_attention_dim": 8,
                                   "pooled_projection_dim": 8, "axes_dims_rope": (2, 2, 4),
                                   "guidance_embeds": True},
             batch_size=8, image_size=8, channels=4, fsdp_min_param_size=256),
        Case("jepa_encoder", {"patch_size": 4, "emb_features": 16, "num_layers": 1,
                              "num_heads": 2, "mlp_ratio": 2},
             predictor={"grid": (2, 2), "emb_features": 16, "predictor_features": 8,
                        "num_layers": 1, "num_heads": 2, "mlp_ratio": 2},
             batch_size=8, image_size=8, fsdp_min_param_size=256),
        Case("causal_transformer", tiny_decoder,
             batch_size=8, seq_len=16, fsdp_min_param_size=256),
        Case("multimodal_transformer", tiny_decoder,
             media={"family": "gemma3", "image_token_id": 63, "images": 1,
                    "pixels": [3, 8, 8],
                    "tower": {"class": "siglip", "fields": {"hidden_size": 16, "intermediate_size": 32,
                              "num_layers": 1, "num_heads": 2, "image_size": 8,
                              "patch_size": 4}},
                    "projector": {"class": "gemma", "fields": {"text_width": 16,
                                  "patches_per_side": 2, "tokens_per_side": 2}}},
             batch_size=8, seq_len=15, fsdp_min_param_size=256),
        Case("diffusion_gemma", {**tiny_decoder, "layer_scalar": "frozen"},
             canvas={"prompt_length": 8, "canvas_size": 4},
             batch_size=8, seq_len=15, fsdp_min_param_size=256),
    ]


def small_cases(dtype: str) -> list[Case]:
    """Every registry architecture at a size that fits one 16 GB card in bf16.

    Sized so the whole sweep takes minutes: real token counts (256 image
    tokens at 64px/patch 4) and real widths, but few layers.
    """
    dit: dict[str, object] = {"patch_size": 4, "emb_features": 384, "num_layers": 6,
                              "num_heads": 6, "mlp_ratio": 4}
    unet: dict[str, object] = {"emb_features": 256, "feature_depths": [64, 128, 256],
                               "attention_configs": [None, {"heads": 4}, {"heads": 4}],
                               "num_res_blocks": 2, "num_middle_res_blocks": 1}
    encoder: dict[str, object] = {"patch_size": 4, "emb_features": 384, "num_layers": 6,
                                  "num_heads": 6, "mlp_ratio": 4}
    predictor: dict[str, object] = {"grid": (16, 16), "emb_features": 384,
                                    "predictor_features": 192, "num_layers": 3,
                                    "num_heads": 6, "mlp_ratio": 4}
    # GPT-2 small's width and heads at a quarter of its depth, on 512-token
    # rows. The two composites wrap this same decoder, so their rows are the
    # plain decoder's rows plus the work their wrapper adds.
    decoder: dict[str, object] = {"vocab_size": 50304, "emb_features": 768, "num_layers": 3,
                                  "num_heads": 12, "mlp_features": 3072, "max_seq_len": 512}

    cases = [
        Case("unet", unet, batch_size=16, image_size=64),
        # EDM2's magnitude-preserving U-Net at the plain U-Net's widths.
        Case("edm2_unet", {"model_channels": 64, "channel_mult": [1, 2, 4], "num_blocks": 2,
                           "attn_resolutions": [16], "channels_per_head": 64},
             batch_size=16, image_size=64),
        Case("unet_2d_condition", {"stages": [{"features": 64, "heads": 4}, {"features": 128, "heads": 4},
                                              {"features": 256, "heads": 8, "cross_attention": False}],
                                    "blocks_per_level": 1, "in_channels": 4, "out_channels": 4},
             batch_size=4, image_size=32, channels=4),
        Case("sd3_transformer", {"num_layers": 6, "heads": 6, "head_dim": 64,
                                  "caption_projection_dim": 384, "sample_size": 32,
                                  "pos_embed_max_size": 16},
             batch_size=4, image_size=32, channels=16),
        Case("flux_transformer", {"num_layers": 3, "num_single_layers": 3, "heads": 6,
                                   "head_dim": 64, "axes_dims_rope": (16, 24, 24),
                                   "guidance_embeds": True},
             batch_size=4, image_size=32, channels=16),
        Case("qwen_image_transformer", {"in_channels": 16, "out_channels": 16, "num_layers": 3,
                                         "heads": 6, "head_dim": 64, "axes_dims_rope": (16, 24, 24)},
             batch_size=4, image_size=32, channels=16),
        # FLUX.2 reads three stacked encoder layers, so its context is three
        # text widths wide. Each rotary splits the 64 head channels.
        Case("flux2_transformer", {"num_layers": 3, "num_single_layers": 3, "heads": 6, "head_dim": 64,
                                    "joint_attention_dim": 3 * TEXT_FEATURES,
                                    "axes_dims_rope": (16, 16, 16, 16)},
             batch_size=4, image_size=32, channels=128),
        Case("z_image_transformer", {"dim": 384, "n_layers": 3, "n_refiner_layers": 1, "n_heads": 6,
                                      "cap_feat_dim": TEXT_FEATURES, "axes_dims": (16, 24, 24)},
             batch_size=4, image_size=32, channels=16),
        # Wan 2.1's text-to-video transformer at the 1.3B's head width and a
        # tenth of its depth, over 1 + 4k latent frames of its VAE's 16 channels.
        Case("wan_transformer", {"num_attention_heads": 6, "attention_head_dim": 64,
                                  "text_dim": TEXT_FEATURES, "ffn_dim": 1536, "num_layers": 3},
             batch_size=4, image_size=32, channels=16, frames=5),
        Case("uvit", dit,
             batch_size=16, image_size=64),
        Case("simple_udit", {**dit, "num_layers": 6}, batch_size=16, image_size=64),
        Case("simple_dit", dit, batch_size=16, image_size=64),
        Case("simple_mmdit", dit, batch_size=16, image_size=64),
        Case("hierarchical_mmdit",
             {"base_patch_size": 2, "emb_features": (192, 384, 576),
              "num_layers": (2, 2, 2), "num_heads": (3, 6, 9), "mlp_ratio": 4},
             batch_size=16, image_size=64),
        Case("hybrid_dit", {**dit, "ssm_state_dim": 64, "ssm_attention_ratio": "3:1"},
             batch_size=16, image_size=64),
        Case("video_dit", {**dit, "num_layers": 4}, batch_size=4, image_size=64, frames=8),
        Case("unet_3d", {**unet, "temporal_heads": 4},
             batch_size=4, image_size=64, frames=8),
        Case("jepa_encoder", encoder, predictor=predictor, batch_size=16, image_size=64),
        Case("jepa_video_encoder", {**encoder, "num_layers": 4},
             predictor={**predictor, "num_layers": 2, "factorized": True},
             batch_size=4, image_size=64, frames=8),
        Case("causal_transformer", decoder, batch_size=16, seq_len=512),
        # The same decoder with an 8-expert, top-2 feed-forward on every second
        # layer, which is the sparse shape the 4.7 acceptance run trains
        Case("causal_transformer",
             {**decoder, "mixture": {"experts": 8, "top_k": 2, "layers": (1,)}},
             batch_size=16, seq_len=512),
        # The same decoder as a vision-conditioned one: SigLIP-so400m's widths
        # at four layers over a 448px crop, pooled to the 256 soft tokens
        # Gemma 3 gives an image, so half of every 512-token row is media. One
        # image a row keeps the tower's cost the per-row cost a caption batch
        # pays, and the batch is halved because each row carries one. The trunk
        # is the plain decoder, so the row is the tower, the projector, the
        # fusion and a causal decoder; Gemma 3's bidirectional-over-image mask
        # is a per-family attention setting this case does not turn on.
        Case("multimodal_transformer", decoder,
             media={"family": "gemma3", "image_token_id": 50303, "images": 1,
                    "pixels": [3, 448, 448],
                    "tower": {"class": "siglip", "fields": {"hidden_size": 1152,
                              "intermediate_size": 4304, "num_layers": 4,
                              "num_heads": 16, "image_size": 448, "patch_size": 14}},
                    "projector": {"class": "gemma", "fields": {"text_width": 768,
                                  "patches_per_side": 32, "tokens_per_side": 16}}},
             batch_size=8, seq_len=512),
        # The same decoder read both ways by the official DiffusionGemma
        # fine-tuning loss: one encoder pass over the whole row into the
        # cache, then two decoder passes over the response for the
        # self-conditioning branch. `frozen` is the published scalar policy
        # the objective migrates to a trained one. The published vocabulary is
        # 262144 and this loss holds whole `[B, S, vocab]` logit tensors, so
        # the case keeps the other rows' vocabulary and a quarter of their
        # batch.
        Case("diffusion_gemma", {**decoder, "layer_scalar": "frozen"},
             canvas={"prompt_length": 256, "canvas_size": 128},
             batch_size=4, seq_len=511),
    ]
    return [dataclasses.replace(case, dtype=dtype) for case in cases]


def parity_case(model: str, size: str, *, batch_size: int | None = None,
                vocab_size: int | None = None) -> Case:
    """The case the framework parity study steps (tools/benchmark_torch.py, research/benchmark-parity.md).

    `size="small"` is `small_cases`' case of `model` at 64-pixel images,
    the size the torch command line reports even for its token-only case;
    `size="large"` is the larger, compute-dominated case, which the U-Net
    lacks. `batch_size` replaces the case's batch, and `vocab_size` the
    decoder's vocabulary, an ablation only the language model takes. The
    dtype is left for the caller.
    """
    if model not in ("causal_transformer", "simple_dit", "unet"):
        raise ValueError(f"the parity study steps causal_transformer, simple_dit and unet, not {model}")
    if vocab_size is not None and model != "causal_transformer":
        raise ValueError("--vocab-size applies only to causal_transformer")
    if size == "small":
        small = next(case for case in small_cases("bfloat16") if case.architecture == model)
        case = dataclasses.replace(small, image_size=64, dtype=None)
    elif model == "causal_transformer":
        case = Case(model, {"vocab_size": 50304, "emb_features": 768, "num_layers": 12, "num_heads": 12,
                            "mlp_features": 3072, "max_seq_len": 1024},
                    batch_size=8, seq_len=1024, image_size=64)
    elif model == "simple_dit":
        case = Case(model, dict(DIT_B), batch_size=32, image_size=64)
    else:
        raise ValueError("the unet has no large parity case")
    config = case.config if vocab_size is None else {**case.config, "vocab_size": vocab_size}
    return dataclasses.replace(case, config=config, batch_size=batch_size or case.batch_size)


# Forward passes of inference modules at their published sizes, with random weights: the cost depends only
# on the shapes. Each factory imports the framework when called, so this module still imports neither.
def _siglip() -> "tuple[nn.Module, tuple[int, ...]]":
    import jax.numpy as jnp

    from dew.nn.vision import SiglipVision

    # google/siglip-so400m-patch14-384, the tower Gemma 3 and PaliGemma 2 read.
    tower = SiglipVision(hidden_size=1152, intermediate_size=4304, num_layers=27, num_heads=16,
                         image_size=384, patch_size=14)
    return tower.build().clone(dtype=jnp.bfloat16), (8, 3, 384, 384)


def _qwen35() -> "tuple[nn.Module, tuple[int, ...]]":
    import jax.numpy as jnp

    from dew.nn.vision import Qwen35Vision

    # Qwen3.5's tower at its released width and depth, a 448px image a row.
    return Qwen35Vision().build().clone(dtype=jnp.bfloat16), (8, 3, 448, 448)


def _gemma4() -> "tuple[nn.Module, tuple[int, ...]]":
    import jax.numpy as jnp

    from dew.nn.vision import Gemma4Vision

    # Gemma 4's tower at its released width and depth, 42x42 patches a row.
    return Gemma4Vision().build().clone(dtype=jnp.bfloat16), (4, 3, 672, 672)


def _sd_decoder() -> "tuple[nn.Module, tuple[int, ...]]":
    import jax.numpy as jnp

    from dew.nn.autoencoders.vae import FlaxDecoder

    # stabilityai/sd-vae-ft-mse's decoder: a 64x64x4 latent to a 512px image.
    return FlaxDecoder(block_out_channels=(128, 256, 512, 512), dtype=jnp.bfloat16), (4, 64, 64, 4)


FORWARD: "dict[str, Callable[[], tuple[nn.Module, tuple[int, ...]]]]" = {
    "vision siglip-400m 384px b8": _siglip,
    "vision qwen3.5 448px b8": _qwen35,
    "vision gemma4 672px b4": _gemma4,
    "vae decode sd 512px b4": _sd_decoder,
}
"""The forward cases tools/benchmark_forward.py times and the performance gate rows, by name."""
