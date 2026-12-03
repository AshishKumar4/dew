"""Frozen-base and trainable-factor work, including the actual gradient matrix shapes."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.diffusion import presets
from dew.inputs import Field, InputSpec
from dew.lora import LoRA
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.dit import SimpleDiT
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.flops import MissingFlopsCount, ssd_flops
from dew.nn.mixers.mamba import Mamba
from dew.nn.mixers.mamba2 import Mamba2, Mamba2Mixer
from dew.nn.mixers.mlp import MLPMixer
from dew.objectives.diffusion import DiffusionObjective


def test_adapted_image_geometry_refuses_inherited_native_work_without_matrix_usage():
    model = SimpleDiT(emb_features=8, num_layers=1, num_heads=2, patch_size=2)
    image, time = jnp.ones((1, 4, 4, 3)), jnp.ones((1,))
    variables = model.init(jax.random.key(410), image, time)
    adapted = LoRA(rank=2, alpha=4, modules=("final_proj",)).apply(model, variables, key=510)
    objective = DiffusionObjective(adapted.model, presets.Flow(), InputSpec(Field("images", (4, 4, 3))),
                                   variables=adapted.variables, autoencoder=None, ema_decay=None)
    for count in (objective.model_flops, objective.training_flops):
        with pytest.raises(MissingFlopsCount):
            count(None, {"images": np.asarray(image)})


def test_mamba2_layers_learn_their_maps_and_conv_and_not_their_scan():
    """A Mamba-2 mixer's learned work is its two maps and its depthwise conv:
    in_proj's [z, x, B, C, dt], out_proj back to the residual and the conv's
    taps over x, B and C; the scan's state contractions are the rest. An
    adapted Nemotron-H-shaped hybrid, Mamba-2 and MLP mixers with no second
    feed-forward, charges its frozen work twice, its scan three times, and
    its rank-2 factors three times, as many as its in_proj kernels' widths
    make them."""
    lengths = np.array([4])
    mixer = Mamba2(8, 2, 4, state_size=3, chunk_size=1)
    width, groups_state = 2 * 4, 3
    per_token = (2 * 8 * (2 * width + 2 * groups_state + 2) + 2 * width * 8
                 + 2 * 4 * (width + 2 * groups_state))
    assert mixer.parameter_flops(lengths) == 4 * per_token
    assert mixer.model_flops(lengths) == 4 * per_token + ssd_flops(lengths, 2, 3, 4)
    # Mamba's in_proj [x, z], x_proj [dt, B, C], dt_proj, out_proj and conv over x.
    first = Mamba(8, 16, state_size=3, chunk_size=1)
    rank, inner = first.time_step_rank, 16
    maps = 2 * 8 * 2 * inner + 2 * inner * (rank + 2 * 3) + 2 * rank * inner + 2 * inner * 8 + 2 * 4 * inner
    assert first.parameter_flops(lengths) == 4 * maps
    assert first.model_flops(lengths) == 4 * maps + ssd_flops(lengths, 1, 3, inner)
    model = CausalTransformer(
        vocab_size=64, emb_features=8, num_layers=3, num_heads=2, num_kv_heads=1, head_dim=4, mlp_features=0,
        layer_types=("linear_attention", "mlp", "linear_attention"),
        kinds={"linear_attention": LayerKind(mixer=Mamba2Mixer(num_heads=2, head_dim=4, state_size=3,
                                                                n_groups=1, norm_groups=1, chunk_size=1)),
               "mlp": LayerKind(mixer=MLPMixer(intermediate_size=16))})
    tokens = jnp.ones((1, 4), jnp.int32)
    variables = model.init(jax.random.key(413), tokens)
    adapted = LoRA(rank=2, alpha=4, modules=("in_proj",)).apply(model, variables, key=513)
    kernels = [leaf.shape for path, leaf in jax.tree_util.tree_leaves_with_path(variables["params"])
               if "in_proj" in jax.tree_util.keystr(path) and leaf.ndim == 2]
    assert len(kernels) == 2
    factors = sum(2 * 2 * (inputs + outputs) * 4 for inputs, outputs in kernels)
    native, learned = model.model_flops(lengths), model.parameter_flops(lengths)
    assert 0 < learned < native
    assert adapted.model.training_flops(lengths) == 3 * native - learned + 3 * factors
