"""Gemma 4's routed experts beside the dense MLP (the 26B-A4B size).

`Gemma4TextDecoderLayer` with `enable_moe_block` (modeling_gemma4.py) runs
the dense MLP and a routed branch on the same residual and sums them after a
norm each: `post_feedforward_layernorm_1(mlp(x))` plus
`post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x)))`,
where the router reads the raw residual. `Gemma4TextRouter` norms that
residual without a scale, multiplies by its own scale and `1 / sqrt(hidden)`,
projects, softmaxes in fp32, keeps the top k renormalised to one and scales
each choice by `per_expert_scale`. The experts are the plain gated MLPs of
`dew.nn.moe.ExpertMLP`, weighted on their outputs.
"""


import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.nn.activations import GatedActivation
from dew.nn.coded_rows import ExpertForms
from dew.nn.dense import Dense
from dew.nn.flops import projection_flops
from dew.nn.kernels.router import renormalized_softmax
from dew.nn.moe import (
    ROUTER_COLLECTION,
    ROUTER_INDICES,
    ROUTER_RAN,
    ExpertMLP,
    chosen_experts,
    fixed_router,
    weighs_one,
)
from dew.nn.norms import RMSNorm
from dew.nn.numerics import projection_role
from dew.nn.precision import float32_dot_general, widened
from dew.nn.protocols import Routes
from dew.nn.sharding import declared


class Gemma4TextRouter(nn.Module):
    """Which experts a token takes and with what weight, `[..., k]` of each."""

    num_experts: int
    top_k: int
    norm_eps: float = 1e-6
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, x, routes: Routes | None = None):
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError(
                f"top_k selects among the experts, so it is between 1 and "
                f"{self.num_experts}, got {self.top_k}")
        hidden = x.shape[-1]
        normed = RMSNorm(epsilon=self.norm_eps, with_scale=False, dtype=self.dtype,
                         name='norm')(x)
        # The router's input scale is as wide as the hidden state, where the registry's suffix named it
        # an expert axis.
        scale = self.param('scale', declared(nn.initializers.ones, ('embed',)), (hidden,), jnp.float32)
        scaled = normed * (scale * (hidden ** -0.5)).astype(normed.dtype)
        with projection_role("router"):  # The router keeps the run's dtypes under a recipe.
            logits = Dense(self.num_experts, use_bias=False, dtype=self.dtype, kernel_axes=("embed", "exp"),
                           precision=self.precision, name='proj', dot_general=float32_dot_general)(scaled)
        logits = widened(logits)
        indices = chosen_experts(lambda: jax.lax.top_k(jax.nn.softmax(logits, axis=-1), self.top_k)[1],
                                 (*logits.shape[:-1], self.top_k), routes)
        # The experts it chose, written only where a caller opens the 'router' collection (`moe.Router`'s
        # record): a routing a replay feeds back (`routes`), a run's own or a float64 truth's (row 4739).
        if not self.is_initializing():
            self.sow(ROUTER_COLLECTION, ROUTER_INDICES, indices)
            self.sow(ROUTER_COLLECTION, ROUTER_RAN, jnp.ones(indices.shape[:1], bool))
        weights = renormalized_softmax(logits, indices)
        if weighs_one(self.top_k, normalized=True, single_softmax=self.num_experts == 1):
            # Its input scale's and projection's scores reach nothing; the per-expert scales still train.
            fixed_router(self.path, {'scale': scale, 'proj': self.variables['params']['proj']})
        per_expert = self.param('per_expert_scale', declared(nn.initializers.ones, ('exp',)),
                                (self.num_experts,), jnp.float32)
        return weights * per_expert[indices], indices


class Gemma4Experts(nn.Module):
    """The routed branch summed with the dense MLP's output.

    Takes the block's residual `x` and the dense MLP's output `mlp_out` and
    returns what `post_feedforward_layernorm` then norms; the three norms
    keep the names of what they normalise, as the block's own sandwich norms
    do, and the router and experts keep the reference's.
    """

    num_experts: int
    top_k: int
    hidden_features: int
    out_features: int
    activation: GatedActivation = 'geglu'
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    expert_inputs: ExpertForms = None
    """The formats its experts round their input rows to (`ExpertMLP.input_format`)."""
    norm_eps: float = 1e-6
    scale_offset: bool = False
    scale_after_cast: bool = False
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The routed branch beside the dense MLP, whose caller counts it separately."""
        experts = ExpertMLP(num_experts=self.num_experts, hidden_features=self.hidden_features,
                            out_features=self.out_features, activation=self.activation,
                            capacity_factor=self.capacity_factor, parent=None)
        return (projection_flops(lengths, self.out_features, self.num_experts)
                + self.top_k * experts.model_flops(lengths)
                + projection_flops(lengths, self.top_k, self.out_features))

    @nn.compact
    def __call__(self, x, mlp_out, routes: Routes | None = None):
        def norm(name: str) -> RMSNorm:
            return RMSNorm(epsilon=self.norm_eps, scale_offset=self.scale_offset,
                           scale_after_cast=self.scale_after_cast, dtype=self.dtype, name=name)

        weights, indices = Gemma4TextRouter(
            num_experts=self.num_experts, top_k=self.top_k, norm_eps=self.norm_eps,
            dtype=self.dtype, precision=self.precision, name='router')(x, routes)
        routed = ExpertMLP(
            num_experts=self.num_experts, hidden_features=self.hidden_features,
            out_features=self.out_features, activation=self.activation,
            implementation=self.implementation, dispatch=self.dispatch,
            capacity_factor=self.capacity_factor, input_format=self.expert_inputs, dtype=self.dtype,
            precision=self.precision, name='experts')(norm('experts_input_norm')(x), weights, indices)
        return norm('mlp_branch_norm')(mlp_out) + norm('experts_output_norm')(routed)


