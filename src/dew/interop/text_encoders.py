"""CLIP's and T5's text and vision towers as a release stores them: their configs' fields and their
tensors' names, both ways where a writer needs them, the component loaders that bind a release's tensors
onto the towers `dew.nn.text_encoders` computes, and `CLIPModel`, both CLIP towers loaded as the image
metrics call them."""

import functools
import re
from collections.abc import Callable, Mapping
from typing import TypedDict

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype

from dew import _records
from dew.batch import unboxed
from dew.inputs.condition import SOURCE_SHAPES
from dew.interop.components import bind_component, component_source
from dew.interop.config_records import NativeFields
from dew.interop.layouts import (
    NORMS,
    SCALE,
    TABLE,
    WEIGHT,
    Route,
    Table,
    block_routes,
    config_fields,
    modules,
    parameter_at,
    same,
    unplaced,
)
from dew.interop.unread import Stored
from dew.interop.weights import equal
from dew.nn.kernels.options import owned_program
from dew.nn.sharding import abstract_draw
from dew.nn.text_checkpoints import DEFAULT_MODEL
from dew.nn.text_encoders import CLIP, CLIPTextTransformer, CLIPVisionTransformer, T5EncoderTransformer
from dew.registry import resolve_dtype


class CLIPFields(TypedDict):
    """A full CLIP config: one record per tower, and the shared head width."""

    text: NativeFields[CLIPTextTransformer]
    vision: NativeFields[CLIPVisionTransformer]
    projection_dim: int


def translate_config(hf_config: Mapping[str, object]) -> NativeFields[CLIPTextTransformer]:
    """A CLIP config into `CLIPTextTransformer` fields.

    Reads a full CLIP config, which nests the tower's fields under
    `text_config`, or a `CLIPTextConfig` on its own. Only the fields that shape
    a forward pass are read. The rest of a CLIPTextConfig is generation and
    initialization metadata, and openai's configs carry the whole transformers
    4.16 dump of it; the loaded tree is checked against the module afterwards,
    so a config that disagrees with its weights fails there.
    """
    return _TEXT_CONFIG.fields(CLIPTextTransformer, _records.record(
        hf_config.get("text_config", hf_config), "text_config"))


def translate_vision_config(hf_config: Mapping[str, object]) -> NativeFields[CLIPVisionTransformer]:
    """A CLIP config into `CLIPVisionTransformer` fields, read the way
    `translate_config` reads the text ones: from `vision_config` of a full
    config or from a `CLIPVisionConfig` on its own."""
    return _VISION_CONFIG.fields(CLIPVisionTransformer, _records.record(
        hf_config.get("vision_config", hf_config), "vision_config"))


_CLIP_KEYS = {"num_layers": "num_hidden_layers", "num_heads": "num_attention_heads",
              "activation": "hidden_act"}
_TEXT_CONFIG = config_fields(
    CLIPTextTransformer, "vocab_size", "hidden_size", "intermediate_size", "num_layers", "num_heads",
    "max_position_embeddings", under=_CLIP_KEYS, layer_norm_eps=1e-5, eos_token_id=49407,
    activation="quick_gelu")
_VISION_CONFIG = config_fields(
    CLIPVisionTransformer, "hidden_size", "intermediate_size", "num_layers", "num_heads", "image_size",
    "patch_size", under=_CLIP_KEYS, num_channels=3, layer_norm_eps=1e-5, activation="quick_gelu")


def translate_clip_config(hf_config: Mapping[str, object]) -> CLIPFields:
    """A full CLIP config into the two towers' fields and the width both
    projection heads share."""
    return {
        "text": translate_config(hf_config),
        "vision": translate_vision_config(hf_config),
        "projection_dim": _records.integer(hf_config["projection_dim"], "projection_dim"),
    }


CLIP_LAYER_NORMS = {"layer_norm1": "input_layernorm", "layer_norm2": "post_attention_layernorm"}
CLIP_LAYER_MAPS = {**same("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                   "self_attn.out_proj": "self_attn/o_proj", "mlp.fc1": "mlp/up_proj",
                   "mlp.fc2": "mlp/down_proj"}
"""A CLIP encoder layer's norms and maps, as `clip_layer`'s decoder block names them (`block_routes`)."""


def _tower_routes(stored: str, leaf: str, block: str, tables: Mapping[str, str],
                  norms: Mapping[str, str]) -> Table:
    """A CLIP tower's names under `stored` and `leaf`: its embedding tables, its norms outside the layers and
    its encoder's layers. position_ids is a buffer of `arange`, not a parameter."""
    return Table(unplaced(re.escape(stored) + r"embeddings\.position_ids"),
                 modules(tables, stored + "embeddings.", leaf, tensors=TABLE),
                 modules(norms, stored, leaf, tensors=NORMS),
                 block_routes(CLIP_LAYER_MAPS, CLIP_LAYER_NORMS, prefix=stored + "encoder.layers",
                              block=leaf + block))


def _text_tower(stored: str, leaf: str = "") -> Table:
    return _tower_routes(stored, leaf, "layers", same("token_embedding", "position_embedding"),
                         same("final_layer_norm"))


_CLIP_ROUTES = Table(
    _text_tower("text_model.", "text_model/"),
    # The reference spells the vision tower's first norm `pre_layrnorm`.
    _tower_routes("vision_model.", "vision_model/", "blocks", {"position_embedding": "position_table"},
                  {"pre_layrnorm": "pre_norm", "post_layernorm": "post_norm"}),
    Route("vision_model.embeddings.class_embedding", "params/vision_model/class_token"),
    Route("vision_model.embeddings.patch_embedding.weight", "params/vision_model/patch_embed/kernel"),
    modules(same("text_projection", "visual_projection"), tensors=WEIGHT),
    # The contrastive temperature, which no forward pass here reads.
    unplaced("logit_scale"))
"""A full CLIP checkpoint's tensor names, as the `CLIP` tree holds them."""

clip_path = functools.partial(parameter_at, _CLIP_ROUTES)
"""One tensor of a full CLIP checkpoint, by its name, into its path in a `CLIP` tree."""

text_path = functools.partial(parameter_at, Table(
    unplaced(r"(?:vision_model|visual_projection|text_projection)\..+|logit_scale"),
    _text_tower("text_model."), _text_tower("")))
"""One tensor of a CLIP checkpoint, by its name, into its path in a `CLIPTextTransformer` tree. A full
checkpoint nests the tower under text_model and carries the vision tower and the projection heads beside it,
none of which is part of what a diffusion model conditions on; a checkpoint of the tower alone has neither
the prefix nor the rest."""


def bind_text_tower[Tower: nn.Module](
    name: str, translate: Callable[[Mapping[str, object]], NativeFields[Tower]],
    path_of: Callable[[str], tuple[str, ...] | None], name_or_dir: str, revision: str | None,
    variables: Mapping[str, object] | None, dtype: Dtype | None, param_dtype: str, *,
    validate: Callable[[Mapping[str, Stored]], None] | None = None,
) -> tuple[Tower, Mapping[str, object]]:
    """A text tower at `dtype` and the variables it accepts: those supplied,
    bound unchanged with only the configuration read, or the checkpoint's at
    `param_dtype`, FP32 masters by default whatever the checkpoint stores."""
    abstract = variables is None and SOURCE_SHAPES.get()
    directory, stored_config = component_source(name_or_dir, revision,
                                                weights=variables is None and not abstract)
    config = translate(_records.record(stored_config, "config.json"))
    transformer = config.value.clone(dtype=resolve_dtype(dtype))
    inputs = (jax.ShapeDtypeStruct((1, 2), jnp.int32),)
    if abstract:
        storage = resolve_dtype(param_dtype)
        shapes = unboxed(abstract_draw(transformer.init, *inputs))
        return transformer, jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, storage), shapes)
    params = None
    if variables is not None:
        params = variables["params"]
        if not isinstance(params, Mapping):
            raise ValueError(f"{name} variables require a params collection")
    bound, _, _, _ = bind_component(
        directory, name, stored_config, transformer, lambda name, rank: path_of(name),
        lambda bound: (transformer, variables if variables is not None else {
            "params": jax.tree.map(jnp.asarray, bound)}),
        prefix=(), params=params, param_dtype=param_dtype, validate=validate,
        inputs=inputs)
    return bound


class CLIPModel:
    """Both CLIP towers with their weights, callable the way the metrics call
    them.

    `dew.eval.images` holds one of these. `get_image_features` takes the
    checkpoint's image processor output and `get_text_features` the
    tokenizer's ids and mask; both return the projected embeddings,
    unnormalized, as the reference methods of those names do.
    """

    def __init__(self, module: CLIP, variables, config):
        self.module = module
        self.variables = variables
        self.config = config
        self._image_features = owned_program(
            functools.partial(module.apply, method=CLIP.get_image_features))
        self._text_features = owned_program(
            functools.partial(module.apply, method=CLIP.get_text_features))

    @classmethod
    def from_pretrained(cls, name_or_dir: str = DEFAULT_MODEL, *,
                        dtype: Dtype | None = None, param_dtype: str = "float32",
                        revision: str | None = None) -> "CLIPModel":
        """Load full CLIP with independent compute and parameter precision."""
        directory, stored_config = component_source(name_or_dir, revision, weights=True)
        config = translate_clip_config(_records.record(stored_config, "config.json"))

        module = CLIP(
            text_model=config["text"].value.clone(dtype=dtype),
            vision_model=config["vision"].value.clone(dtype=dtype),
            projection_dim=config["projection_dim"], dtype=dtype)
        vision = config["vision"].value
        bound, _, _, _ = bind_component(
            directory, "clip", stored_config, module, lambda name, rank: clip_path(name),
            lambda bound: cls(module, {"params": jax.tree.map(jnp.asarray, bound)}, config),
            prefix=(), param_dtype=param_dtype, inputs=(
                jax.ShapeDtypeStruct(
                    (1, vision.num_channels, vision.image_size, vision.image_size), jnp.float32),
                jax.ShapeDtypeStruct((1, 2), jnp.int32)))
        return bound

    def get_image_features(self, pixel_values) -> jax.Array:
        return self._image_features(self.variables, jnp.asarray(pixel_values))

    def get_text_features(self, input_ids, attention_mask=None) -> jax.Array:
        if attention_mask is not None:
            attention_mask = jnp.asarray(attention_mask)
        return self._text_features(self.variables, jnp.asarray(input_ids), attention_mask)


def translate_t5_config(hf_config: Mapping[str, object]) -> NativeFields[T5EncoderTransformer]:
    """A T5 or UMT5 config into `T5EncoderTransformer` fields; a `umt5`
    model gives every layer its own relative bias."""
    fields = _T5_CONFIG.fields(T5EncoderTransformer, hf_config)
    fields["per_layer_bias"] = hf_config.get("model_type") == "umt5"
    return fields


_T5_CONFIG = config_fields(
    T5EncoderTransformer, "vocab_size", "d_model", "d_ff", "num_layers", "num_heads", "head_dim",
    under={"head_dim": "d_kv", "num_buckets": "relative_attention_num_buckets",
           "max_distance": "relative_attention_max_distance"},
    num_buckets=32, max_distance=128, feed_forward_proj="relu", dropout_rate=0.0, layer_norm_epsilon=1e-6)


# The names a published T5 stores its one tied token embedding under.
_T5_EMBEDDING = ("shared.weight", "encoder.embed_tokens.weight")


_T5_LAYER = "encoder.block.{index}.layer."


t5_path = functools.partial(parameter_at, Table(
    # The decoder and the lm_head are not this tower.
    unplaced(r"(?:decoder|lm_head)\..+"),
    *(Route(name, "params/embed_tokens/embedding") for name in _T5_EMBEDDING),
    modules({"encoder.final_layer_norm": "final_layer_norm"}, tensors=SCALE),
    modules({f"0.SelfAttention.{name}": f"self_attn/{name}_proj" for name in "qkvo"}, _T5_LAYER,
            "layers_{index}/", tensors=WEIGHT),
    modules({"0.layer_norm": "input_layernorm", "1.layer_norm": "post_attention_layernorm"}, _T5_LAYER,
            "layers_{index}/", tensors=SCALE),
    # T5's feed-forward maps as the decoder block's `GatedMLP` names them, gated or not.
    *(modules(maps, f"{_T5_LAYER}1.{dense}.", "layers_{index}/mlp/", tensors=WEIGHT)
      for dense in ("DenseReluDense", "DenseGatedGeluDense")
      for maps in ({"wi": "up_proj", "wo": "down_proj"}, {"wi_0": "gate_proj", "wi_1": "up_proj"})),
    Route(_T5_LAYER + "0.SelfAttention.relative_attention_bias.weight",
          "params/relative_attention_bias_{index}/embedding")))
"""One tensor of a T5 checkpoint, by its name, into its path in a `T5EncoderTransformer` tree. A published T5
ties its embedding and stores it as `shared.weight`, as `encoder.embed_tokens.weight`, or as both: all of
them are the one native embedding, so both names map to it and both are bound for export, and `t5_embedding`
checks that a file carrying two copies carries the same one. A block's relative position table is the
stack's table of that index."""


def t5_embedding(hf_tensors: Mapping[str, Stored]) -> None:
    """Check the token embedding a T5 encoder stores under its two names.

    Both names are the same tied tensor, and a checkpoint may ship either or
    both. A file whose two copies disagree is refused rather than loaded as
    whichever the iteration order reached last, and a file with neither is
    refused rather than initialized.
    """
    present = [name for name in _T5_EMBEDDING if name in hf_tensors]
    if not present:
        raise ValueError("A T5 encoder stores its token embedding as "
                         + " or ".join(_T5_EMBEDDING))
    if len(present) == 2 and not equal(hf_tensors[present[0]], hf_tensors[present[1]]):
        raise ValueError(f"{present[0]} and {present[1]} are one tied embedding, and this "
                         f"checkpoint's two copies differ")
