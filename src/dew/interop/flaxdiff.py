"""FlaxDiff checkpoints as Dew models.

FlaxDiff (github.com/AshishKumar4/FlaxDiff) is the project Dew grew out of.
Its trainer saved an orbax tree at every checkpoint step, `{"state":
{"params", "ema_params", "opt_state", ...}, "best_state": {...}, ...}`, and
logged the run's config to wandb, so the architecture lives in the config and
not in the tree. `TextToImage.from_flaxdiff` reads one step and that config
and returns the run as a `TextToImage` over Dew's own model, built with the
fields that compute what FlaxDiff computed. This module maps names and config
and nothing else.

It knows `simple_udit`, the U-shaped DiT, and `hybrid_dit`, the S5-attention
DiT. Both project the conditioning vector without a SiLU and average the
text over every position, so Dew builds them with
`adaln_silu=False, text_pooling="all"`. FlaxDiff drew the Fourier
table of its time embedding with `jax.random.normal` at PRNGKey(42) and never
saved it, and jax 0.5.0 changed that stream, so the loader draws the table
the way the run's jax did. From then on the table is the `constants` variable
every Dew checkpoint of the model carries.
"""

from __future__ import annotations

import functools
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from dew import _records
from dew._coordination import Admitted, admitting, every_process
from dew.interop.config_records import NativeFields
from dew.interop.layouts import ConfigLayout, config_fields
from dew.nn.backbones.ssm_dit import HybridSSMAttentionDiT
from dew.nn.backbones.uvit import SimpleUDiT

if TYPE_CHECKING:
    from dew.diffusion.process import Process
    from dew.inference.images import TextToImage
    from dew.registry import DtypeName

# FlaxDiff 0.2's DiTs held these at their root; Dew nests them under the
# conditioning embed and the output head.
_MOVED = {"time_embed": ("conditioning", "time_embed"),
          "text_proj": ("conditioning", "text_context_proj"),
          "hilbert_projection": ("patch_embed", "Conv_0"),
          "final_norm": ("output", "final_norm"),
          "final_proj": ("output", "final_proj")}
_MLP_LAYERS = {"layers_0": "up_proj", "layers_2": "down_proj"}
SCAN_PROJECTION = "hilbert_projection"
"""The dense layer FlaxDiff projected a scan order's raw patches with, `[p * p * C, D]` in patchify's
(row, column, channel) order. Dew embeds every order through the patch convolution and gathers the
tokens after (`scan_projection`)."""


def scan_projection(kernel: np.ndarray, patch_size: int) -> np.ndarray:
    """FlaxDiff's scan-order projection kernel (`SCAN_PROJECTION`) as Dew's patch convolution's,
    `[p, p, C, D]`: the same matrix reshaped."""
    return kernel.reshape(patch_size, patch_size, -1, kernel.shape[-1])

_HYBRID_MOVED = {"time_embed": ("conditioning", "time_embed"),
                 "text_context_proj": ("conditioning", "text_context_proj"),
                 "hilbert_projection": ("embed", "patch_embed", "Conv_0"),
                 "patch_embed": ("embed", "patch_embed"),
                 "final_norm": ("output", "final_norm"),
                 "final_proj": ("output", "final_proj")}

_SIZES = ("output_channels", "patch_size", "emb_features", "num_layers", "num_heads")
_SIMPLE = config_fields(SimpleUDiT, *_SIZES, mlp_ratio=4, norm_epsilon=1e-5)
_HYBRID = config_fields(HybridSSMAttentionDiT, *_SIZES, mlp_ratio=4, norm_epsilon=1e-5, ssm_state_dim=64,
                        ssm_attention_ratio="3:1", use_2d_fusion=False)
# Model config keys FlaxDiff 0.2's DiTs computed nothing with on a CPU
# or GPU: its blocks take `dropout_rate` and never apply it, and it reads
# none of the others.
_UNREAD = frozenset({"dropout_rate", "activation", "norm_groups", "use_flash_attention",
                     "dtype", "precision"})
# FlaxDiff's learned-variance head doubles its output channels, which Dew's DiTs don't predict.
_REFUSED = ("learn_sigma",)


def read_checkpoint(directory: str | os.PathLike, *, ema: bool = True, best: bool = False) -> dict:
    """The model weights from one FlaxDiff checkpoint step holding `default/`.

    Read the averaged weights of the last state by default; `ema=False`
    selects live weights and `best=True` selects `best_state`. Return the
    parameter dict under FlaxDiff's model names as host arrays. Only that
    copy is restored, without allocating the optimizer or other states.

    The older 2024 aggregate format, one `default/checkpoint` file, is refused by name: its trees
    predate the models Dew reads.
    """
    import orbax.checkpoint as ocp
    from etils import epath

    if (Path(directory) / "default" / "checkpoint").is_file():
        raise ValueError(f"{directory} holds FlaxDiff's 2024 aggregate checkpoint (default/checkpoint), "
                         "whose models predate the simple_udit and hybrid_dit runs Dew reads; load it with "
                         "FlaxDiff at the revision that wrote it")
    path = epath.Path((Path(directory) / "default").resolve())
    state = "best_state" if best else "state"
    weights = "ema_params" if ema else "params"
    pytree = ocp.PyTreeCheckpointHandler()

    def read(admitted: Admitted) -> dict:
        # Orbax ends the restore at a barrier of every process, so none enters it past another's failure.
        with ocp.Checkpointer(pytree) as checkpointer:
            metadata = pytree.metadata(path)
            selected = {state: {weights: metadata.tree[state][weights]}}
            restore_args = jax.tree.map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), selected)
            admitted("the restore")
            return checkpointer.restore(path, args=ocp.args.PyTreeRestore(
                item=selected, restore_args=restore_args, partial_restore=True))

    tree = admitting("FlaxDiff checkpoint read", None, read, among=every_process())
    return dict(tree[state][weights]["params"])


def fourier_table(features: int, jax_version: str, scale: float = 16) -> np.ndarray:
    """The frequencies FlaxDiff's FourierEmbedding drew under `jax_version`,
    `jax.random.normal(PRNGKey(42), (features // 2,)) * scale`, drawn on the
    backend this runs on.

    jax 0.5.0 made the partitionable threefry stream the default, which
    changed every draw; a run's own `requirements.txt` names its version.
    The stream's bits are the same on every backend, but the normal
    transform (`erf_inv`) rounds its last bit the backend's way, so a table
    drawn on a GPU can differ from a CPU's by an ulp in an entry, as
    FlaxDiff's own draw followed the device the run trained on. A run
    trained on a TPU or a GPU drew its table there, so loading it on
    another backend can hand it a table one ulp off the one it trained
    with in an entry.
    """
    release = tuple(int(part) for part in jax_version.split(".")[:2])
    with jax.threefry_partitionable(release >= (0, 5)):
        draw = jax.random.normal(jax.random.PRNGKey(42), (features // 2,), dtype=jnp.float32)
    return np.asarray(draw * scale)


def _dit_fields[Model](owner: type[Model], layout: ConfigLayout[Model], scans: Mapping[str, str],
                       model: Mapping[str, object]) -> NativeFields[Model]:
    """`owner`'s fields that compute what FlaxDiff 0.2's DiT did, from the `model` entry of its run config.
    Each of `scans` is a flag naming a scan order, of which FlaxDiff refuses to set two."""
    unknown = set(model) - {*layout.names(), *scans} - _UNREAD - set(_REFUSED)
    if unknown:
        raise ValueError(f"unknown FlaxDiff config keys {sorted(unknown)}")
    for name in _REFUSED:
        if _records.boolean(model.get(name, False), name):
            raise ValueError(f"a FlaxDiff run with {name} has no Dew counterpart")
    orders = [order for name, order in scans.items() if _records.boolean(model.get(name, False), name)]
    if len(orders) > 1:
        raise ValueError(f"a FlaxDiff DiT scans in one order, not {orders}")
    fields = layout.fields(owner, model)
    fields.update(adaln_silu=False, text_pooling="all", scan_order=orders[0] if orders else "raster")
    return fields


def simple_udit_variables(weights: Mapping, model: Mapping[str, object], *,
                          jax_version: str) -> dict:
    """FlaxDiff 0.2 SimpleUDiT weights as the variables of Dew's model: the
    params under Dew's names and the Fourier table the run's jax drew."""
    return _variables(weights, model, _MOVED, jax_version)


def hybrid_dit_variables(weights: Mapping, model: Mapping[str, object], *,
                         jax_version: str) -> dict:
    """FlaxDiff 0.2 hybrid DiT weights and Fourier table under Dew's names."""
    return _variables(weights, model, _HYBRID_MOVED, jax_version)


def _gated(tree, mlp: bool = False):
    """A FlaxDiff tree with each block's MLP, an `nn.Sequential`, under
    `GatedMLP`'s names (`_MLP_LAYERS`)."""
    if not isinstance(tree, Mapping):
        return tree
    return {(_MLP_LAYERS.get(name, name) if mlp else name): _gated(value, name == "mlp")
            for name, value in tree.items()}


def _variables(weights: Mapping, model: Mapping[str, object],
               moved: Mapping[str, tuple[str, ...]], jax_version: str) -> dict:
    params: dict = {}
    patch = _records.integer(model["patch_size"], "patch_size")
    for name, value in weights.items():
        if name == SCAN_PROJECTION:
            value = {**value, "kernel": scan_projection(value["kernel"], patch)}
        *parents, leaf = moved.get(name, (name,))
        branch = params
        for parent in parents:
            branch = branch.setdefault(parent, {})
        branch[leaf] = _gated(value)
    table = fourier_table(_records.integer(model["emb_features"], "emb_features"), jax_version)
    return {"params": params,
            "constants": {"conditioning": {"time_embed": {"layers_0": {"frequencies": table}}}}}


_ARCHITECTURES = {
    "simple_udit": (functools.partial(_dit_fields, SimpleUDiT, _SIMPLE, {"use_hilbert": "hilbert"}),
                    simple_udit_variables),
    "hybrid_dit": (functools.partial(_dit_fields, HybridSSMAttentionDiT, _HYBRID,
                                     {"use_hilbert": "hilbert", "use_zigzag": "zigzag"}),
                   hybrid_dit_variables)}


def _condition(input_config: Mapping[str, object]) -> tuple[str, str, str]:
    """The one text condition of a FlaxDiff run: the keyword the model takes
    it under, the CLIP checkpoint that encodes it, and the unconditional text."""
    conditions = input_config.get("conditions")
    if not isinstance(conditions, list) or len(conditions) != 1:
        raise ValueError(f"a FlaxDiff run conditions on one text; got {conditions!r}")
    condition = _records.record(conditions[0], "conditions")
    encoder = _records.record(condition["encoder"], "encoder")
    return (_records.text(condition.get("model_key_override") or "textcontext", "model_key_override"),
            _records.text(encoder["modelname"], "modelname"),
            _records.text(condition.get("unconditional_input", ""), "unconditional_input"))


def _towers(clip: str, unconditional: str, vae: str, dtype: DtypeName):
    """A run's CLIP condition and SD VAE, computing in `dtype`; FlaxDiff read
    the VAE's main branch."""
    from dew.inputs import TextCondition
    from dew.interop.autoencoders.pretrained import PretrainedAutoencoder

    return (TextCondition(checkpoint=clip, dtype=dtype, unconditional=unconditional).build(),
            PretrainedAutoencoder(modelname=vae, revision="main", dtype=dtype).build())


def text_to_image(directory: str | os.PathLike, config: Mapping[str, object], *, jax_version: str,
                  ema: bool = True, best: bool = False, dtype: DTypeLike | None = None) -> TextToImage:
    """A FlaxDiff text-to-image run as a Dew `TextToImage` (`TextToImage.from_flaxdiff`).

    `directory` is one checkpoint step, `config` the run config FlaxDiff's
    trainer logged (`wandb.Api().run(path).config`), and `jax_version` the jax
    the run trained under, from its `requirements.txt`. `ema` and `best` pick
    the weights (`read_checkpoint`); `dtype` is the model's compute dtype.

    The text tower and the VAE load from the Hub under the names the config
    records, both computing in bfloat16 as FlaxDiff's did. A call samples the
    way FlaxDiff's trainer previewed the run: Euler ancestral with
    classifier-free guidance 3 over FlaxDiff's own grid of the Karras
    schedule, 200 steps unless the call names another count.
    """
    from dew.diffusion.presets import EDM
    from dew.inference.images import TextToImage
    from dew.inputs import Field, InputSpec
    from dew.interop.weights import check_tree
    from dew.nn.dit import TextContext
    from dew.nn.sharding import abstract_draw
    from dew.registry import models, resolve_dtype
    from dew.sampling import CFG, EulerAncestral

    architecture = _records.text(config.get("architecture"), "architecture")
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"from_flaxdiff knows simple_udit and hybrid_dit runs, not {architecture!r}")
    arguments = _records.record(config.get("arguments") or {}, "arguments")
    schedule = config.get("noise_schedule") or arguments.get("noise_schedule")
    if schedule != "edm":
        raise ValueError(f"a FlaxDiff {architecture} run trains on the EDM schedule, not {schedule!r}")
    autoencoder = config.get("autoencoder")
    if autoencoder != "stable_diffusion":
        raise ValueError(f"from_flaxdiff knows latent runs on the SD VAE, not {autoencoder!r}")
    options = config.get("autoencoder_opts") or {}
    options = _records.record(json.loads(options) if isinstance(options, str) else options,
                             "autoencoder_opts")

    input_config = _records.record(config["input_config"], "input_config")
    keyword, clip, unconditional = _condition(input_config)
    height, width, channels = _records.integers(input_config["sample_data_shape"], "sample_data_shape")
    model_config = _records.record(config["model"], "model")
    fields, convert = _ARCHITECTURES[architecture]
    model = models.build(architecture, fields(model_config), dtype=resolve_dtype(dtype))
    variables = convert(read_checkpoint(directory, ema=ema, best=best),
                         model_config, jax_version=jax_version)

    # FlaxDiff's encoders ran in bfloat16.
    condition, vae = _towers(clip, unconditional, _records.text(options["modelname"], "modelname"),
                             "bfloat16")
    encoder = condition.encoder
    context = jax.eval_shape(encoder.encode, encoder.params, encoder.tokenize([unconditional]))
    if not isinstance(context, TextContext):
        raise TypeError(f"{clip} encodes to {type(context).__name__}, not a TextContext")
    factor = vae.downscale_factor
    image = jax.ShapeDtypeStruct((1, height // factor, width // factor, vae.latent_channels), jnp.float32)
    check_tree(variables, abstract_draw(model.init, image, jax.ShapeDtypeStruct((1,), jnp.float32), context))

    inputs = InputSpec(sample=Field("image", (height, width, channels)), conditions={keyword: condition})
    params = {**variables, "encoders": {keyword: encoder.params}, "autoencoder": vae.params}
    process = EDM(regime="latent")()

    def grid(steps: int) -> tuple[Process, jax.Array]:
        # FlaxDiff's `get_steps(1000, 0, steps)` truncates an evenly spaced
        # per-mille grid to int16 and `scale_steps` maps it back onto the
        # schedule's [0, 1], so its times sit up to a thousandth below an
        # even ramp's.
        return process, jnp.linspace(0, 1000, steps, dtype=jnp.int16)[::-1] * (1 / 1000)

    return TextToImage(model, process, inputs, params, vae, steps=200, guidance=CFG(3.0),
                       solver=EulerAncestral(), grid=grid)
