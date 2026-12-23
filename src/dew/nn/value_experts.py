"""Routed value experts: an attention layer whose values come from a mixture of projections.

K2 Horizon's MoVA (IFM/K2-Horizon-MoVA-36B-A4B, modeling_k2_horizon.py at cca48b66,
`K2HorizonMoVAAttention`, :351-512) replaces the value projection of its sparse layers with
`experts` projections of the hidden state, `top_k` of them per token chosen by a router: each chosen
expert's projection passes a SiLU and the results are summed under the router's weights, the
selection biased by the router's bias and the weights the unbiased scores', normalized and scaled
(`calc_router_weights` and `combine_routed_experts`, :136-200). The router is `dew.nn.moe.Router`, the
experts one stacked kernel run as grouped matmuls (`expert_dispatch`), as a routed MLP's are.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar, Self

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew import quantization
from dew.nn.activations import silu
from dew.nn.residuals import Residual

from .dense import noted_amax
from .expert_low_rank import LowRankSite
from .expert_parameters import VALUE_EXPERT_AXES
from .expert_routes import Gathered, expert_sizes
from .kept_slices import BankReads, KeptSite, beside_kept, stated_updates
from .moe import (
    ExpertLinear,
    Layered,
    Projected,
    Router,
    adapted_rows,
    admitted_amax,
    delayed_scales,
    expert_compute_dtype,
    expert_dispatch,
    expert_projection,
    low_rank_added,
)
from .precision import at_least_fp32, float32_einsum

if TYPE_CHECKING:
    from .backbones.decoder_block import Mixture


@dataclasses.dataclass(frozen=True)
class ValueExperts:
    """A layer's routed value experts: `experts` projections, `top_k` per token, chosen and weighted by a
    router of `score_function` whose weights are normalized over the chosen (`norm_topk_prob`) and
    scaled by `scaling`, a learned `bias` entering the selection alone (`Router.expert_bias`)."""

    experts: int
    top_k: int
    score_function: str = 'sigmoid'
    norm_topk_prob: bool = True
    scaling: float = 1.0
    bias: bool = False

    def __post_init__(self):
        if not 0 < self.top_k <= self.experts:
            raise ValueError(f"value experts choose top_k of their experts, got {self.top_k} of "
                             f"{self.experts}")


@dataclasses.dataclass(frozen=True)
class ValueProjection:
    """`RoutedValues`' projection of its dispatched rows (`moe.expert_dispatch`'s `project`), a record of
    what it reads, so the dispatch's span keys every layer's alike (`moe.ExpertProjection`, row 16953): its
    grouped product's implementation and precision, the compute dtype, and whether its one kernel holds a
    delayed-scaling NVFP4 history (`delayed`, row 12721), whose tensor scale the parameters it is handed
    hold after it."""

    implementation: str
    precision: PrecisionLike
    dtype: Dtype
    delayed: tuple[bool, ...]
    updates: tuple[LowRankSite | None, ...] = ()
    """An adapter's update of its bank (`ExpertLinear.low_rank`), its factors past the scale; () for none
    (`kept_slices.stated_updates`)."""
    kept: KeptSite | None = None
    """The experts an adapter trains whole (`ExpertLinear.kept`), their matrices last."""
    variants: int = 1
    """The groups an expert its dispatch counts, an adapter set's one an adapter (`moe.ExpertProjection`)."""
    accepts_mxfp8: ClassVar[bool] = True

    def plain(self) -> Self:
        """The projection of rows no adapter's own experts take (`kept_slices.beside_kept`)."""
        return dataclasses.replace(self, kept=None)

    def alone(self, updates: tuple[LowRankSite | None, ...]) -> Self:
        """The projection of rows an adapter's own experts take, a matrix a group, with those groups'
        `updates`."""
        return dataclasses.replace(self, kept=None, variants=1, updates=stated_updates(updates))

    def __call__(self, tokens, sizes, expert_ids, parameters) -> Projected:
        if self.kept is not None:
            return beside_kept(self, self.kept, tokens, sizes, expert_ids, parameters)
        (delayed,), held = self.delayed, iter(parameters)
        kernel, scale = next(held), next(held) if delayed else None
        site = self.updates[0] if self.updates else None
        update = None if site is None else site.bound(held)

        def adapted(_, rows, out: jax.Array, landed: jax.Array | None) -> jax.Array:
            return low_rank_added(out, rows, update, sizes, self.dtype, self.implementation, self.precision,
                                  landed)

        def product(landed: jax.Array | None) -> jax.Array:
            return jnp.asarray(expert_projection(tokens, kernel, expert_sizes(sizes, self.variants),
                                                 self.dtype, self.implementation, self.precision,
                                                 scatter=landed, tensor_scale=scale,
                                                 weight_axes=VALUE_EXPERT_AXES))

        # Rows naming where they land (a part's of the dispatch's, `beside_kept`) come back there.
        projected = adapted_rows(adapted, 0, tokens, product,
                                 tokens.slots if isinstance(tokens, Gathered) else None)
        # The largest magnitude among the rows it quantizes, the dispatch's to return.
        observed = (admitted_amax(tokens, sizes, self.dtype),) if delayed else ()
        return silu(checkpoint_name(jnp.asarray(projected), Residual.V_PROJ)), observed


class RoutedValues(nn.Module):
    """`spec`'s value experts over hidden states `[..., in_features]`: each token's `top_k` chosen
    projections to `features`, each through a SiLU, summed under the router's weights in fp32, run as
    the layer's routed MLP runs its own (`mixture`, `dew.nn.backbones.decoder_block.Mixture`): its
    kernel, its dispatch and its capacity, so an expert-parallel model places both sets of experts
    alike."""

    spec: ValueExperts
    in_features: int
    features: int
    mixture: Mixture
    init_std: float | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        spec = self.spec
        self.router = Router(num_experts=spec.experts, in_features=self.in_features, top_k=spec.top_k,
                             score_function=spec.score_function, normalize_weights=spec.norm_topk_prob,
                             routed_scaling_factor=spec.scaling, expert_bias=spec.bias,
                             init_std=self.init_std, precision=self.precision, name='v_router')
        self.projection = ExpertLinear(num_experts=spec.experts, in_features=self.in_features,
                                       features=self.features, init_std=self.init_std, name='v_proj',
                                       kernel_axes=VALUE_EXPERT_AXES, dispatch=self.mixture.dispatch)

    def __call__(self, x: jax.Array) -> jax.Array:
        weights, indices = self.router(x)
        kernel = self.projection.kernel
        compute = expert_compute_dtype(x, kernel.stack if isinstance(kernel, Layered) else kernel,
                                       dtype=self.dtype)
        history = self.projection.history
        scales = delayed_scales((history,))
        reads = BankReads.of((self.projection,), (kernel,), self.spec.experts)
        project = ValueProjection(self.mixture.implementation, self.precision, compute,
                                  (history is not None,), reads.sites, reads.site, reads.each)
        slots, observed = expert_dispatch(
            project, x, indices, (*reads.kernels, *scales, *reads.leaves()),
            (*quantization.expert_leaf_axes(reads.kernels[0], VALUE_EXPERT_AXES), *((),) * len(scales),
             *reads.axes((VALUE_EXPERT_AXES,))),
            num_experts=self.spec.experts, dispatch=self.mixture.dispatch,
            capacity_factor=self.mixture.capacity_factor, initializing=self.is_initializing(),
            output_dtype=compute, wire_dtype=compute, variants=reads.variants)
        # What its projection quantized, recorded here, outside the dispatch's transformations.
        for amax in observed:
            noted_amax(self.projection, 'amax_history', amax)
        wide = at_least_fp32(slots.dtype)
        return float32_einsum('...ke,...k->...e', slots.astype(wide), weights.astype(wide),
                              precision=self.precision).astype(slots.dtype)
