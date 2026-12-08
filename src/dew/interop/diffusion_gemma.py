"""Assemble a DiffusionGemma for the shared pretrained-model loader.

The checkpoint stores its text weights under two prefixes, the encoder's and
the decoder's, and both map into one Flax subtree. The vision and projection
weights keep subtrees of their own. This module opens no checkpoint or
processor, and it adds no public loading function for this family; the
shared loader calls it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from flax.traverse_util import flatten_dict

from dew import _records
from dew.batch import Variables
from dew.diffusion.block import BlockProcess
from dew.interop.config_records import NativeFields
from dew.interop.generation_config import eos_field
from dew.interop.hf_decoders import (
    NOTHING_CHECKED,
    Checked,
    export_config,
    refuse_another_class,
    refuse_lossy_export,
    translate_config,
    translate_denoiser_weights,
)
from dew.interop.layouts import ConfigField, ConfigLayout, ConfigPart, Route, Table
from dew.interop.safetensors_io import LazyTensors, tensor_specs
from dew.interop.streaming import WeightLayout
from dew.interop.towers import tower_layout, tower_variables as vision_variables
from dew.interop.towers.gemma4 import (
    gemma4_projector_layouts,
    gemma4_tower_layouts,
    translate_gemma4_projector_config,
    translate_gemma4_projector_weights,
    translate_gemma4_vision_config,
)
from dew.interop.unread import Stored
from dew.interop.weights import Tree, nested, placed
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import layer_scalar_mode
from dew.nn.diffusion_gemma import DiffusionGemma
from dew.nn.multimodal import VisionConditioner
from dew.nn.vision.gemma4 import Gemma4Projector, Gemma4Vision
from dew.registry import from_record, projectors, towers

if TYPE_CHECKING:
    from flax import linen as nn

    from dew.interop.layouts import SourceLayout, Unwritable

VISION_PREFIX = "model.encoder.vision_tower."
PROJECTION_PREFIX = "model.encoder.embed_vision."
"""Where a DiffusionGemma checkpoint keeps its Gemma 4 tower's and embedder's tensors: under its
encoder, by the names a Gemma 4 wrapper gives them (`dew.interop.towers.gemma4`'s `GEMMA4_VISION`,
`GEMMA4_PROJECTOR`)."""


# The wrapper config states these three with a default this assembly supplies
# when the file omits them, so each reads `config.get` and narrows the answer.
def _section(config: Mapping[str, object], name: str) -> Mapping[str, object]:
    return _records.record(config[name], name)


def _integer(config: Mapping[str, object], name: str, default: int | None = None) -> int:
    return _records.integer(config.get(name, default), name)


def _number(config: Mapping[str, object], name: str, default: float) -> float:
    return _records.number(config.get(name, default), name)


def text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    if config.get("model_type") != "diffusion_gemma":
        raise ValueError("the DiffusionGemma assembly requires a diffusion_gemma wrapper")
    return _section(config, "text_config")


def build(config: Mapping[str, object], *, dtype: str | None = "bfloat16",
          max_seq_len: int | None = None) -> DiffusionGemma:
    """Build the native `DiffusionGemma` module from a checkpoint's config, without allocating parameters.

    `config` is the `diffusion_gemma` wrapper config; any other config, or
    one with an audio encoder, raises ValueError. `canvas_length` is 256
    when the config omits it.
    """
    fields = translate_config(text_config(config))
    fields["causal"] = True
    if max_seq_len is not None:
        fields["max_seq_len"] = max_seq_len
    precise = NativeFields(CausalTransformer, {**fields, "dtype": dtype})
    text = from_record(CausalTransformer, precise)
    conditioner = None
    if config.get("vision_config") is not None:
        tower = translate_gemma4_vision_config(_section(config, "vision_config"))
        projector = translate_gemma4_projector_config(tower["fields"], text.emb_features)
        conditioner = VisionConditioner(
            vision=towers.from_record(tower),
            projection=projectors.from_record(projector), dtype=text.dtype,
            precision=text.precision)
    if config.get("audio_config") is not None:
        raise ValueError("DiffusionGemma publishes no audio encoder")
    return DiffusionGemma(text=text, canvas_length=_integer(config, "canvas_length", 256),
                          conditioner=conditioner)


SELF_CONDITIONING = Table(Route("pre_norm.weight", "params/pre_norm/scale"),
                          *(Route(f"{projection}.weight", f"params/{projection}/kernel")
                            for projection in ("gate_proj", "up_proj", "down_proj")))
"""The self-conditioning block's tensors below its `self_conditioning.` (a release's
`model.decoder.self_conditioning.`) and their leaves below the model's `self_conditioning`, both ways: the
norm's gain its scale, each projection's weight its kernel."""


def translate_self_conditioning(
    hf_tensors: Mapping[str, Stored], *, param_dtype: str = "float32"
) -> Tree[Stored]:
    """Self-conditioning parameters (`SELF_CONDITIONING`), cast per weight before the layout copy."""
    modules = {route.leaf.split("/")[1] for route in SELF_CONDITIONING.entries
               if isinstance(route, Route) and route.leaf is not None}
    seen = set()

    def path_of(name: str) -> tuple[str, ...]:
        found = SELF_CONDITIONING.read(name.removeprefix("self_conditioning."), {})
        if found is None or found.path is None:
            raise ValueError(f"unknown tensor name {name!r}")
        path = found.path[1:]
        if path[0] in seen:
            raise ValueError(f"duplicate self-conditioning tensor {name!r}")
        seen.add(path[0])
        return path

    params = placed(hf_tensors, path_of, param_dtype)[0]
    missing = modules - seen
    if missing:
        raise ValueError(f"missing self-conditioning tensors for {sorted(missing)}")
    return params


def _self_conditioning_name(path: tuple[str, ...]) -> str:
    """The release's name of the self-conditioning leaf at `path` (`SELF_CONDITIONING`), its collection
    first and the block's own `self_conditioning` after it."""
    written = SELF_CONDITIONING.write((path[0], *path[2:]), {})
    if written is None:
        raise ValueError(f"{'/'.join(path)} is no self-conditioning tensor")
    return f"model.decoder.self_conditioning.{written}"


def translate_weights(
    tensors: Mapping[str, Stored],
    config: Mapping[str, object],
    *,
    param_dtype: str = "float32",
    lazy: bool = False,
    checked: Checked = NOTHING_CHECKED,
) -> tuple[Variables, tuple[WeightLayout, ...]]:
    """Map a DiffusionGemma checkpoint's tensors into its variables tree, with the layouts its
    vision readers placed the tower's and the embedder's tensors by, under their source names, which
    `export_weights` writes them back through.

    Text weights route through the shared decoder map, vision and projection
    weights through their own. Each component casts its own leaves to
    `param_dtype` as it binds them, so no full FP32 tree is built and narrowed.
    """
    text: dict[str, Stored] = {}
    vision: dict[str, Stored] = {}
    projection: dict[str, Stored] = {}
    for name, tensor in tensors.items():
        if name.startswith(VISION_PREFIX):
            vision[name.removeprefix(VISION_PREFIX)] = tensor
        elif name.startswith(PROJECTION_PREFIX):
            projection[name.removeprefix(PROJECTION_PREFIX)] = tensor
        else:
            text[name] = tensor
    fields = translate_config(text_config(config))
    mapped = translate_denoiser_weights(text, fields, param_dtype=param_dtype, lazy=lazy, checked=checked)
    params = {"text": mapped["text"]["params"],
              "self_conditioning": mapped["self_conditioning"]["params"]}
    variables = {"params": params}
    for collection, tree in mapped["text"].items():
        if collection != "params":
            variables[collection] = {"text": tree}
    layouts: tuple[WeightLayout, ...] = ()
    if config.get("vision_config") is not None:
        if not vision or not projection:
            raise ValueError("vision_config requires both vision_tower and embed_vision tensors")
        tower_variables, tower_layouts = vision_variables("gemma4", vision, param_dtype)
        projector, projector_layouts = translate_gemma4_projector_weights(projection, param_dtype=param_dtype)
        params["conditioner"] = {"tower": tower_variables["params"], "projector": projector}
        if "constants" in tower_variables:
            variables.setdefault("constants", {})["conditioner"] = {"tower": tower_variables["constants"]}
        layouts = _named(VISION_PREFIX, nested(tower_layouts, 1, "conditioner", "tower")) + _named(
            PROJECTION_PREFIX, nested(projector_layouts, 0, "params", "conditioner", "projector"))
    elif vision or projection:
        raise ValueError("vision weights require vision_config")
    return variables, layouts


def _named(prefix: str, layouts: tuple[WeightLayout, ...]) -> tuple[WeightLayout, ...]:
    """`layouts` under the checkpoint names their component's tensors carry below `prefix`."""
    return tuple(dataclasses.replace(layout, name=prefix + layout.name) for layout in layouts)


_SAMPLER = "EntropyBoundSamplerConfig"
"""The one sampler a DiffusionGemma generation config names, entropy-bounded sampling."""


def _sampler() -> ConfigPart[BlockProcess]:
    """`sampler_config`'s entropy bound, both ways: an entropy-bounded sampler's, at 0.1 where the config
    states none (DiffusionGemmaGenerationConfig's), any other sampler refused."""
    def read(generation: Mapping[str, object], used: set[str],
             record: NativeFields[BlockProcess]) -> NativeFields[BlockProcess]:
        used.add("sampler_config")
        bound: object = 0.1
        if generation.get("sampler_config") is not None:
            sampler = _section(generation, "sampler_config")
            kind = sampler.get("_cls_name", _SAMPLER)
            if kind != _SAMPLER:
                raise ValueError(f"DiffusionGemma sampler {kind!r} is not entropy-bounded sampling")
            bound = sampler.get("entropy_bound", bound)
        record["entropy_bound"] = _records.number(bound, "entropy_bound")
        return record

    def write(process: BlockProcess) -> Mapping[str, object]:
        return {"sampler_config": {"_cls_name": _SAMPLER, "entropy_bound": float(process.entropy_bound)}}
    return ConfigPart(read, write, keys=("sampler_config",))


GENERATION_CONFIG: ConfigLayout[BlockProcess] = ConfigLayout(
    ConfigField("max_denoising_steps", "max_steps", 48, _records.integer),
    ConfigField("t_min", "t_min", 0.4, _records.number, spell=lambda value: _records.number(value, "t_min")),
    ConfigField("t_max", "t_max", 0.8, _records.number, spell=lambda value: _records.number(value, "t_max")),
    ConfigField("stability_threshold", "stability_threshold", 1, _records.integer),
    ConfigField("confidence_threshold", "confidence_threshold", 0.005, _records.number,
                spell=lambda value: _records.number(value, "confidence_threshold")),
    _sampler())
"""The `BlockProcess` fields a DiffusionGemma generation_config.json states, both ways, each at
DiffusionGemmaGenerationConfig's default where the file omits it, a real written as a float where the
process also takes an int, as transformers' reader requires (generation_diffusion_gemma.py:181-183, 333).
The canvas and vocabulary are the model's (`generation_process`)."""


def generation_process(config: Mapping[str, object], generation: Mapping[str, object]) -> BlockProcess:
    """Build the block-diffusion process the published generation config describes
    (`GENERATION_CONFIG`), over the model's canvas and vocabulary."""
    model = NativeFields(BlockProcess, {"canvas_length": _integer(config, "canvas_length", 256),
                                        "vocab_size": _integer(text_config(config), "vocab_size")})
    return GENERATION_CONFIG.read(generation, set(), model).value


def generation_config_of(process: BlockProcess, *, max_new_tokens: int | None = None,
                         pad_token_id: int | None = None, eos_token_ids: Sequence[int] = ()
                         ) -> dict[str, _records.JSON]:
    """The generation_config.json transformers' DiffusionGemmaGenerationConfig
    reads, and `generation_process` reads back as `process`: its inverse
    (`GENERATION_CONFIG`). The canvas and vocabulary are the model's in both,
    as a block run's process takes them from its model
    (`BlockDiffusionObjective`)."""
    values: dict[str, _records.JSON] = {
        name: _records.json_value(value, name) for name, value in GENERATION_CONFIG.write(process).items()}
    values.update(eos_field(eos_token_ids))
    if max_new_tokens:
        values["max_new_tokens"] = max_new_tokens
    if pad_token_id is not None:
        values["pad_token_id"] = pad_token_id
    return values


def scalar_placement(text: CausalTransformer, variables: Variables) -> CausalTransformer:
    """Return `text` with its layer-scalar policy set to the one `variables` keeps.

    Google makes the per-layer skip scale a parameter and Transformers calls
    the same tensor a buffer, so a source declares which it is and the export
    reads the collection that policy names. `BlockDiffusionObjective` trains
    the scalar, which moves every one into `params`, so a finished SFT's tree
    disagrees with the source it loaded. The tree being written decides, so an
    exported run and a saved source agree.
    """
    if text.layer_scalar is None:
        return text
    mode = layer_scalar_mode(variables, ("layers_0", "layer_scalar"))
    return text if mode in (None, text.layer_scalar) else text.clone(layer_scalar=mode)


# Gemma 4 text fields DiffusionGemma's text config has none of: its modules
# fix them (keys read as values on full layers, a routed mixture beside every
# dense MLP, the 30 softcap) or never build them (per-layer inputs, shared KV
# layers, the double-wide MLP).
_GEMMA4_ONLY = ("architectures", "use_cache", "attention_k_eq_v", "enable_moe_block",
                "final_logit_softcapping", "hidden_size_per_layer_input", "vocab_size_per_layer_input",
                "num_kv_shared_layers", "use_double_wide_mlp")


def published_config(model: DiffusionGemma) -> Mapping[str, object]:
    """The config transformers' DiffusionGemmaForBlockDiffusion reads for
    `model`: its text stack in diffusion_gemma_text's fields, its Gemma 4
    tower's vision_config and its canvas length.

    Dew places images by position and keeps no image token ids, so the config
    names none and transformers' defaults stand. A model the written fields
    would rebuild differently is refused, naming the fields that differ
    (`refuse_lossy_export`), and so is a subclass of DiffusionGemma, which the
    config reads back as DiffusionGemma itself (`refuse_another_class`). The
    text record is the decoder view, as `causal` is fixed by the classes on
    both sides: Dew's text stack is the causal encoder view DiffusionGemma
    requires, and transformers' encoder attends causally unless
    use_bidirectional_attention is "all", which this config never writes,
    while its decoder never does (modeling_diffusion_gemma.py:281, :383,
    5.16.1).
    """
    refuse_another_class(model, DiffusionGemma, "diffusion_gemma")
    text = {name: value for name, value in export_config(model.text).items() if name not in _GEMMA4_ONLY}
    text.update(model_type="diffusion_gemma_text",
                use_bidirectional_attention=None if model.conditioner is None else "vision")
    refuse_lossy_export(model.text.clone(causal=False), text)
    config: dict[str, object] = {"model_type": "diffusion_gemma",
                                 "architectures": ["DiffusionGemmaForBlockDiffusion"],
                                 "text_config": text, "canvas_length": model.canvas_length,
                                 "tie_word_embeddings": model.text.tie_embeddings}
    if model.conditioner is not None:
        tower, projection = model.conditioner.vision, model.conditioner.projection
        # transformers builds the tower from vision_config and the projector
        # from the tower's epsilon and the text width.
        expected = Gemma4Projector(text_width=model.text.emb_features,
                                   norm_eps=tower.rms_norm_eps if isinstance(tower, Gemma4Vision) else 1e-6)
        if not (isinstance(tower, Gemma4Vision)
                and projection.clone(parent=None, name=None, dtype=None, precision=None) == expected):
            raise ValueError("DiffusionGemma's vision_config describes a Gemma 4 tower and its projector, "
                             f"not {tower!r} with {projection!r}")
        config["vision_config"] = tower_layout("gemma4").vision_config(tower)
    return config


def release_layout(block: DiffusionGemma, model: nn.Module,
                   config: Mapping[str, object] | None = None) -> SourceLayout | Unwritable:
    """The layout a DiffusionGemma `block` (`model` itself, or the adapter over it whose factors its export
    merges) is written in (`dew.interop.layouts.source_layout`): transformers'
    DiffusionGemmaForBlockDiffusion's, its config the one `published_config` writes (or `config`, a loaded
    source's own) and its tensors the bundle's own export (`export_weights`), where that class builds what
    the model publishes; else what it cannot hold: a field it would rebuild otherwise, or a part it builds
    that the model has none of (`_unbuildable`), which exports as the run's native release
    (`dew.interop.releases.native_plan`)."""
    from dew.interop.layouts import SourceLayout, Unwritable

    try:
        published = published_config(block)
    except ValueError as error:
        return Unwritable(f"transformers' DiffusionGemmaForBlockDiffusion does not hold this DiffusionGemma: "
                          f"{error}")
    missing = _unbuildable(published)
    if missing:
        return Unwritable(_unreadable(missing))

    def tensors(variables: Mapping[str, object]) -> Mapping[str, np.ndarray]:
        # The bundle's own export: its storage read as layers, the factors merged, the published writer.
        from dew.interop.pretrained import PretrainedBlockDecoder

        bundle = PretrainedBlockDecoder(block, variables, None, published, None, {},
                                        export_adapter=export_weights)
        return bundle.bound(model, variables).export()

    return SourceLayout(published if config is None else config, {}, tensors)


def _unbuildable(config: Mapping[str, object]) -> list[str]:
    """What `config` lacks of what the published implementation, transformers'
    DiffusionGemmaForBlockDiffusion (5.16.1), builds: a routed mixture on every layer and a vision tower
    (modeling_diffusion_gemma.py:616, 1019), so files written in its layout without them would be read by
    no one."""
    text = config.get("text_config")
    return [name for name, present in (
        ("text_config.num_experts", isinstance(text, Mapping) and text.get("num_experts")),
        ("vision_config", config.get("vision_config"))) if not present]


def _unreadable(missing: Sequence[str]) -> str:
    """Why transformers' class cannot read an export of a DiffusionGemma that has none of `missing`."""
    return (f"this DiffusionGemma has no {' or '.join(missing)}, and transformers' "
            "DiffusionGemmaForBlockDiffusion, the implementation its checkpoint layout is for, builds "
            "both, so it cannot read an export of it; keep training it from the run's checkpoint "
            "(dew.checkpoints) rather than a published directory")


def _refuse_unreadable(config: Mapping[str, object]) -> None:
    """Refuse a config transformers' class cannot build (`_unbuildable`)."""
    missing = _unbuildable(config)
    if missing:
        raise ValueError(_unreadable(missing))


def export_weights(
    model: DiffusionGemma, variables: Variables, config: Mapping[str, object],
    vision: tuple[WeightLayout, ...] | None = None,
) -> LazyTensors:
    """Return the checkpoint tensors for a DiffusionGemma, keyed by source name.

    The decoder half goes through `export_decoder_weights` and is renamed under
    the reference's `model.decoder.` and `model.encoder.` prefixes. The tower
    and the embedder go back through `vision`, the layouts their readers placed
    a loaded checkpoint's tensors by (`translate_weights`); a model built in Dew
    has none, and writes them through the layouts its own tree gives. A config
    the published implementation cannot build is refused (`_refuse_unreadable`).
    """
    from dew.interop.decoder_parts import layout_tensors, leaf_layouts
    from dew.interop.hf_decoders import export_decoder_weights

    _refuse_unreadable(config)
    params = variables["params"]
    text_variables = {collection: tree["text"] for collection, tree in variables.items()
                      if "text" in tree}
    text = scalar_placement(model.text, text_variables)
    decoded = export_decoder_weights(text, text_variables, text_config(config))
    names = {}
    specs = {}
    for name, spec in tensor_specs(decoded).items():
        target = "model.decoder." + name.removeprefix("model.") if name.startswith("model.") else name
        names[target] = name
        specs[target] = spec
        if name.endswith(".layer_scalar"):
            encoder = target.replace("model.decoder.", "model.encoder.language_model.")
            names[encoder], specs[encoder] = name, spec
    leaves: dict[tuple[str, ...], object] = {}
    for path, leaf in flatten_dict(dict(params["self_conditioning"])).items():
        leaves[("params", "self_conditioning", *(str(part) for part in path))] = leaf
    layouts = leaf_layouts(leaves, _self_conditioning_name)
    if "conditioner" in params:
        if vision is None:
            tower = {collection: tree["conditioner"]["tower"] for collection, tree in variables.items()
                     if "tower" in tree.get("conditioner", {})}
            projector = params["conditioner"]["projector"]
            vision = (_named(VISION_PREFIX, nested(gemma4_tower_layouts(tower), 1, "conditioner", "tower"))
                      + _named(PROJECTION_PREFIX, nested(gemma4_projector_layouts(projector),
                                                         1, "conditioner", "projector")))
        layouts.update({layout.name: layout for layout in vision})
    auxiliary = layout_tensors(layouts, variables)
    specs.update(tensor_specs(auxiliary))

    def read(name: str) -> np.ndarray:
        if name in names:
            return decoded[names[name]]
        return auxiliary[name]

    return LazyTensors(specs, read)


__all__ = ["build"]
