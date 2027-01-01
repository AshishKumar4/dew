"""GPT OSS's biased router and interleaved experts with the clamped SwiGLU.

`dew.interop.codecs` reads and writes the MXFP4 checkpoints these experts ship in.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew import quantization
from dew.mesh import LogicalAxes
from dew.nn.activations import quick_gelu, swiglu_clamped
from dew.nn.copies import read_narrow
from dew.nn.dense import Dense, amax_history, noted_amax, packed_matrix
from dew.nn.expert_rules import served_bank
from dew.nn.flops import MissingFlopsCount, projection_flops
from dew.nn.gated_mlp import named_gated_product
from dew.nn.kernels.formats import MxFp8, NvFp4
from dew.nn.kernels.router import renormalized_softmax
from dew.nn.moe import (
    Projected,
    Routes,
    admitted_amax,
    chosen_experts,
    delayed_scales,
    expert_compute_dtype,
    expert_dispatch,
    expert_projection,
    fixed_router,
    narrowed_before_dispatch,
    pass_change,
    pass_weights,
    weighs_one,
)
from dew.nn.numerics import projection_role
from dew.nn.parameters import stored_param
from dew.nn.precision import exact_float32, float32_dot_general, widened
from dew.nn.residuals import Residual, gate_up_apart
from dew.nn.served_weights import expert_leaf_axes
from dew.nn.sharding import declared

FUSED_EXPERT_AXES: Mapping[str, LogicalAxes] = {
    "gate_up_proj": ("exp", "embed", "mlp"),
    "gate_up_proj_bias": ("exp", "mlp"),
    "down_proj": ("exp", "mlp", "embed"),
    "down_proj_bias": ("exp", "embed"),
}
"""The fused expert leaves' axes, in the order `GptOssExperts` creates them."""


@dataclasses.dataclass(frozen=True)
class GptOssProjection:
    """`GptOssExperts`' projections of its dispatched rows (`moe.expert_dispatch`'s `project`), a record of
    what they read, so the dispatch's span keys every layer's alike (`moe.ExpertProjection`, row 16953): its
    grouped products' implementation and precision, the compute dtype, and which of its two banks hold a
    delayed-scaling NVFP4 history (row 12721), whose tensor scales the parameters it is handed hold after its
    banks and biases."""

    implementation: str
    precision: PrecisionLike
    dtype: Dtype
    delayed: tuple[bool, bool]
    accepts_mxfp8: ClassVar[bool] = True
    accepts_wide_copy: ClassVar[bool] = True

    def __call__(self, tokens: jax.Array | MxFp8, sizes: jax.Array, _expert_ids: jax.Array,
                 parameters: tuple) -> Projected:
        # Each bias is added to its expert's rows' sums before their one rounding (`expert_projection`);
        # a slot of no expert, past the routed rows, comes back zero from the dispatch. Each bank holding a
        # delayed-scaling NVFP4 history quantizes at its scale.
        gate_up, gate_bias, down, down_bias, *held = parameters
        scales = iter(held)
        gate_scale, down_scale = (next(scales) if delayed else None for delayed in self.delayed)
        projected = jnp.asarray(expert_projection(
            tokens, gate_up, sizes, self.dtype, self.implementation, self.precision, bias=gate_bias,
            tensor_scale=gate_scale, weight_axes=FUSED_EXPERT_AXES['gate_up_proj']))
        # The dense MLP's residual names, the interleaved gate and up one product as a packed MLP's
        # (mlp.py), so one remat policy covers every MLP (residuals.RESIDUALS); its halves each under its
        # own where the rung places them apart (`gate_up_apart`).
        if gate_up_apart():
            gate = checkpoint_name(projected[..., ::2], Residual.GATE_PROJ)
            up = checkpoint_name(projected[..., 1::2], Residual.UP_PROJ)
        else:
            projected = checkpoint_name(checkpoint_name(projected, Residual.GATE_PROJ), Residual.UP_PROJ)
            gate, up = projected[..., ::2], projected[..., 1::2]
        gate, up = swiglu_clamped(gate, up, 7.0)
        activated = named_gated_product((up + 1) * quick_gelu(gate))
        output = jnp.asarray(expert_projection(
            activated, down, sizes, self.dtype, self.implementation, self.precision, bias=down_bias,
            tensor_scale=down_scale, weight_axes=FUSED_EXPERT_AXES['down_proj']))
        observed = tuple(admitted_amax(rows, sizes, self.dtype)
                         for rows, delayed in zip((tokens, activated), self.delayed, strict=True) if delayed)
        return checkpoint_name(output, Residual.DOWN_PROJ), observed


class GptOssExperts(nn.Module):
    """Interleaved gate/up matrices with the reference's clamped 1.702 SwiGLU.

    `implementation` names the grouped matmul, as `moe.expert_projection` takes it;
    `dispatch` and `capacity_factor` move the tokens, as `moe.expert_dispatch` takes them, which weighs
    and sums each token's routes (`combined`).
    """

    hidden_size: int
    intermediate_size: int
    num_local_experts: int
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Three maps per expert assignment; lengths count dispatched rows."""
        if self.capacity_factor is not None:
            raise MissingFlopsCount("GptOssExperts needs admitted expert counts when capacity drops tokens")
        return 3 * projection_flops(lengths, self.hidden_size, self.intermediate_size)

    @nn.compact
    def __call__(self, x: jax.Array, weights: jax.Array, indices: jax.Array) -> jax.Array:
        initializer = nn.initializers.variance_scaling(
            1.0, "fan_in", "truncated_normal", in_axis=-2, out_axis=-1, batch_axis=(0,))
        # A served checkpoint's packed banks stand in for the matrices where the module's collection holds
        # them (`dew.nn.dense.packed_matrix`: a 4-bit checkpoint's experts as their codes, row 4516).
        gate_up = packed_matrix(self, "gate_up_proj", lambda: stored_param(
            self, "gate_up_proj", declared(initializer, FUSED_EXPERT_AXES["gate_up_proj"], self.dispatch),
            (self.num_local_experts, self.hidden_size, 2 * self.intermediate_size)))
        gate_bias = stored_param(self, "gate_up_proj_bias",
                                 declared(nn.initializers.zeros, FUSED_EXPERT_AXES["gate_up_proj_bias"],
                                          self.dispatch),
                                 (self.num_local_experts, 2 * self.intermediate_size))
        down = packed_matrix(self, "down_proj", lambda: stored_param(
            self, "down_proj", declared(initializer, FUSED_EXPERT_AXES["down_proj"], self.dispatch),
            (self.num_local_experts, self.intermediate_size, self.hidden_size)))
        down_bias = stored_param(self, "down_proj_bias",
                                 declared(nn.initializers.zeros, FUSED_EXPERT_AXES["down_proj_bias"],
                                          self.dispatch),
                                 (self.num_local_experts, self.hidden_size))
        # One compute dtype for every operand, inferred from the stored ones; each bank it narrows cast
        # before the dispatch, through the step's copy where it holds one, as `ExpertMLP`'s are
        # (`moe.narrowed_before_dispatch`), its biases added in their own dtype.
        compute_dtype = expert_compute_dtype(x, gate_up, gate_bias, down, down_bias, dtype=self.dtype)
        gate_up, down = (read_narrow(self, name, bank, compute_dtype)
                         if narrowed_before_dispatch(bank, compute_dtype) else bank
                         for name, bank in (("gate_up_proj", gate_up), ("down_proj", down)))
        if weights.shape != indices.shape:
            raise ValueError(f"routing {indices.shape} does not describe weights {weights.shape}")
        # Each bank as the serving rule over its products stores it, as `ExpertMLP`'s are where its dispatch
        # reads them (`expert_rules.served_bank`, `kept_slices.BankReads`, row 21493).
        gate_up, down = (served_bank(bank, functools.partial(quantization.stored_quantized, self, name))
                         for name, bank in (("gate_up_proj", gate_up), ("down_proj", down)))
        parameters = (gate_up, gate_bias, down, down_bias)
        # Each unpacked bank's amax history under a delayed-scaling NVFP4 recipe that takes the experts
        # (`dense.amax_history`, row 12721), declared here, where the module's variables are; a packed bank,
        # its checkpoint's own codes, none.
        with projection_role("experts"):
            histories = tuple(None if isinstance(bank, NvFp4) else amax_history(self, name, shape)
                              for name, bank, shape in (
                                  ("gate_up_proj", gate_up, (self.hidden_size, 2 * self.intermediate_size)),
                                  ("down_proj", down, (self.intermediate_size, self.hidden_size))))
        scales = delayed_scales(histories)
        # Each leaf's axes: a packed bank's four its own (`served_weights.expert_leaf_axes`), a scale's none.
        axes = (*(leaf for parameter, named in zip(parameters, FUSED_EXPERT_AXES.values(), strict=True)
                  for leaf in expert_leaf_axes(parameter, named)), *((),) * len(scales))
        project = GptOssProjection(self.implementation, self.precision, compute_dtype,
                                   (histories[0] is not None, histories[1] is not None))
        # Each token's routes weighed and summed by the dispatch (`combined`), in one wide sum rounded once
        # to the rows' dtype promoted with their weights' (`slots * weights`'), so a dispatch over devices
        # each holding some of a token's experts sums its own into the token before they add
        # (`own_experts.OwnExperts`), a row a token, not a row a route.
        out, observed = expert_dispatch(
            project, x.astype(compute_dtype), indices, (*parameters, *scales), axes,
            num_experts=self.num_local_experts,
            dispatch=self.dispatch, output_dtype=compute_dtype, initializing=self.is_initializing(),
            input_weights=weights, combined=True,
            summed_dtype=jnp.promote_types(compute_dtype, weights.dtype),
            capacity_factor=self.capacity_factor, wire_dtype=compute_dtype)
        # What each bank holding a history quantized, recorded here, outside the dispatch's transformations.
        held = [name for name, history in zip(("gate_up_proj", "down_proj"), histories, strict=True)
                if history is not None]
        for name, amax in zip(held, observed, strict=True):
            noted_amax(self, name, amax)
        return out


class GptOssMLP(nn.Module):
    """Softmax over the selected biased logits, then the selected expert sum.

    The experts keep the reference's fused leaves, stacked on the expert
    dimension the expert mesh axis splits, like `moe.SparseMLP`'s.
    """

    hidden_size: int
    intermediate_size: int
    num_local_experts: int
    num_experts_per_tok: int
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    pass_rows: int = 0
    """Its router's rows of change on a loop's later passes (`Loop.router_deltas`, as
    `moe.Router.pass_delta`), none outside a loop: `router_pass_delta` `[rows, hidden, experts]`, drawn at
    zero, beside the router's own `router/kernel` and `router/bias`."""

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Router and only the selected experts' three projections."""
        if self.capacity_factor is not None:
            raise MissingFlopsCount("GptOssMLP needs admitted expert counts when capacity drops tokens")
        expert = GptOssExperts(self.hidden_size, self.intermediate_size, self.num_local_experts, parent=None)
        return (projection_flops(lengths, self.hidden_size, self.num_local_experts)
                + self.num_experts_per_tok * expert.model_flops(lengths)
                + projection_flops(lengths, self.num_experts_per_tok, self.hidden_size))

    @property
    def routes_experts(self) -> bool:
        """It takes a layer's replayed experts (`RoutesExperts`)."""
        return True

    @nn.compact
    def __call__(self, x: jax.Array, routes: Routes | None = None) -> jax.Array:
        with projection_role("router"):  # The router keeps the run's dtypes under a recipe.
            logits = Dense(self.num_local_experts, use_bias=True, dtype=self.dtype,
                           kernel_axes=("embed", "exp"), precision=self.precision, name="router",
                           dot_general=float32_dot_general)(x)
        scored = {"router": self.variables["params"]["router"]}  # The parameters its scores read.
        if self.pass_rows:
            # A row a later pass of a loop, drawn at zero: a pretrained router routes every pass as it routed
            # the first, its biased logits' change the pass's (`moe.pass_change`), summed in fp32 and
            # rounded once to the logits' own dtype, which the experts' weights and the layer's output keep.
            axes = ('groups', 'embed', 'exp')
            delta = self.param('router_pass_delta', declared(nn.initializers.zeros, axes),
                               (self.pass_rows, self.hidden_size, self.num_local_experts), jnp.float32)
            scored["router_pass_delta"] = delta
            if (weights := pass_weights()) is not None:
                wide = widened(x)
                change = pass_change(wide, delta, weights, precision=exact_float32(self.precision))
                logits = (logits + change).astype(logits.dtype)
        k = self.num_experts_per_tok
        if weighs_one(k, normalized=True):  # Its weights renormalize over the chosen experts.
            fixed_router((*self.path, "router"), scored)
        indices = chosen_experts(lambda: jax.lax.top_k(logits, k)[1], (*logits.shape[:-1], k), routes)
        return GptOssExperts(
            self.hidden_size, self.intermediate_size, self.num_local_experts,
            implementation=self.implementation, dispatch=self.dispatch,
            capacity_factor=self.capacity_factor, dtype=self.dtype,
            precision=self.precision, name="experts")(x, renormalized_softmax(logits, indices), indices)
