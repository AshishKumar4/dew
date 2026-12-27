"""A released joint-head checkpoint, read into Dew's backbone and `JointSchemaHead`.

Such a release ships its Qwen 3.5 backbone as a standard Hugging Face
checkpoint and its joint schema head beside it, as `joint_head_config.json`
(the head's sizes) and `joint_head.safetensors`, with the head's tensors
named by its own modules (the release and the commit the parity fixtures
reproduce are in tests/fixtures/joint_checkpoint/tiny/source.json).
The metadata codec in `decision.sources` describes those files to
`Pretrained.load`; this module owns their tensor names and native shapes,
read and written.
"""

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew._files import write_atomically
from dew.batch import unboxed
from dew.decision.calibration import Calibration
from dew.decision.formats import beyond_default
from dew.decision.inputs import DecisionInputs
from dew.decision.laya import IN_PROJ
from dew.decision.layout import Layout
from dew.interop.decoder_parts import layout_tensors, packed_layouts
from dew.interop.layouts import NORMS, TABLE, Table, modules, one_of, same, tensor_routes, written
from dew.interop.releases import HeadFiles
from dew.interop.safetensors_io import LazyTensors
from dew.nn.sharding import abstract_draw

if TYPE_CHECKING:
    from dew.decision.sources import PretrainedDecision

HEAD_CONFIG = "joint_head_config.json"
HEAD_WEIGHTS = "joint_head.safetensors"

_LAYERS = {"stored": "{stack}.{index}.", "leaf": "{stack}_{index}/",
           "stack": one_of("evidence_layers", "layers")}
ROUTES = Table(
    *tensor_routes({name: (name,) for name in ("prior_logit_scale", "joint_logit_scale", "residual_gate")}),
    modules(same("type_embedding"), tensors=TABLE),
    modules({"residual_scorer.0": "scorer_hidden", "residual_scorer.3": "scorer_out",
             **same(*(f"{name}_projection" for name in (
                 "memory", "question", "option_question", "global", "option_context", "option_lexical")))}),
    modules(same("hidden_norm", "option_summary_norm", "field_norm", "option_norm"), tensors=NORMS),
    modules({"feedforward.0": "feedforward/up_proj", "feedforward.3": "feedforward/down_proj",
             "linear1": "mlp/up_proj", "linear2": "mlp/down_proj",
             **{f"{attention}.{part}": f"{attention}/{native}"
                for attention in ("attention", "self_attn", "multihead_attn")
                for part, native in (("q_proj", "to_q"), ("k_proj", "to_k"), ("v_proj", "to_v"),
                                     ("out_proj", "to_out_0"))}}, **_LAYERS),
    modules(same("query_norm", "memory_norm", "feedforward_norm", "norm1", "norm2", "norm3"), **_LAYERS,
            tensors=NORMS))
"""The head's tensors, as joint_schema_model.py's modules name them, and `JointSchemaHead`'s parameters."""


def _shaped(width: int, head: nn.Module, params: dict) -> dict:
    """`params` reshaped to the head's own shapes: its attention projections
    hold their heads apart, `[in, heads, head_width]` and `[heads, head_width, out]`."""
    spec = jax.ShapeDtypeStruct
    tokens = spec((1, 2), jnp.int32)
    inputs = jax.eval_shape(DecisionInputs, tokens=tokens, segments=tokens, kinds=spec((1, 1), jnp.int32),
                            questions=spec((1, 1), bool), spans=spec((1, 1, 2), jnp.int32),
                            option_spans=spec((1, 1, 1, 2), jnp.int32), options=spec((1, 1, 1), bool))
    shapes = unboxed(abstract_draw(head.init, spec((1, 2, width), jnp.float32), inputs,
                                   spec((3, width), jnp.float32)))["params"]
    flat_shapes = dict(jax.tree_util.tree_leaves_with_path(shapes))
    reshaped = {path: leaf.reshape(flat_shapes[path].shape)
                for path, leaf in jax.tree_util.tree_leaves_with_path(params)}
    missing = set(flat_shapes) - set(reshaped)
    if missing:
        unset = sorted(map(jax.tree_util.keystr, missing))
        raise ValueError(f"the stored head's weights leave {unset} unset")
    return jax.tree_util.tree_unflatten(jax.tree.structure(shapes), [reshaped[path] for path in flat_shapes])


SIZES = ("hidden_size", "width", "routing_layers", "layers", "heads", "feedforward")
"""The head's sizes `joint_head_config.json` states, which `decision.sources` reads back."""


def _stored(path: tuple[str, ...], leaf: object) -> np.ndarray | jax.Array:
    """`leaf` with the attention heads `_shaped` holds apart joined again, as the release stores it, where it
    is (a host array, or an array on devices, read home only as a tensor of it is read)."""
    if not isinstance(leaf, (np.ndarray, jax.Array)):
        raise TypeError(f"the joint head's parameter at {'/'.join(path)} is a {type(leaf).__name__}, not an "
                        "array")
    *module, name = path
    if module and module[-1] in ("to_q", "to_k", "to_v"):
        return leaf.reshape(leaf.shape[0], -1) if name == "kernel" else leaf.reshape(-1)
    if module and module[-1] == "to_out_0" and name == "kernel":
        return leaf.reshape(-1, leaf.shape[-1])
    return leaf


def head_tensors(params: Mapping[str, object]) -> LazyTensors[np.ndarray]:
    """`JointSchemaHead`'s parameters under the release's tensor names and shapes, each built as it is
    read: its leaves read home then (`WeightLayout.export`, `read_home`: the pool's processes together
    where a leaf spans them, inside the writer's `reading_home`), its name, shape and dtype known before
    any is, as a weight push plans its chunks (ledger 4370)."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    # The leaves where they are, in the shapes the release stores, none read.
    variables = {"params": unflatten_dict({path: _stored(path, leaf)
                                           for path, leaf in flatten_dict(dict(params)).items()})}
    layouts = packed_layouts({layout.name: layout for layout in written(ROUTES, variables)}, IN_PROJ)
    return layout_tensors(layouts, variables)


def head_files(bundle: "PretrainedDecision") -> HeadFiles:
    """The joint head in its release (`dew.decision.formats`): its sizes (`joint_head_config.json`) and its
    tensors under the release's names (`joint_head.safetensors`), beside the backbone's standard checkpoint
    and tokenizer."""
    sizes = json.dumps({name: getattr(bundle.head, name) for name in SIZES}, indent=1) + "\n"
    return HeadFiles(head_tensors(bundle.head_variables["params"]), HEAD_WEIGHTS,
                     files={HEAD_CONFIG: lambda path: write_atomically(str(path), sizes)})


def stated(bundle: "PretrainedDecision") -> tuple[Layout, None, Calibration | None]:
    """What the joint release states beside its files: the layout its rows are laid out by, which the head's
    files state none of, and a calibration, which they hold none of."""
    return bundle.layout, None, beyond_default(bundle.calibration)
