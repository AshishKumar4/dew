"""The decoder block that `CausalTransformer` stacks, and the parts it is built from.

The parts are the gated MLP, the mixture of experts, the block's wiring and
remat policies, and the multi-token prediction depth.
"""

import contextlib
import contextvars
import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, Self, overload, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew import _cache
from dew._model_types import LAYER_SCALAR_COLLECTIONS
from dew._records import ADDED, JSON, scoped
from dew.nn.dense import Dense, intercepting, observed
from dew.nn.dropout import Dropout

from ..activations import GatedActivation, gated_product, logistic
from ..attention_residuals import (
    DepthAttention,
    PassRead,
    ResidualSite,
    closed,
    shifted_input,
    sources,
    zero_read_eps,
)
from ..coded_rows import ExpertForms, expert_forms
from ..cross_attention import NAME as CROSS_ATTENTION, AttendsContext, LayerReads
from ..cross_pass import MERGE_PREFIX, CrossPass, CrossPassMerge, merged_sites, served_messages
from ..engram import Engram
from ..expert_routes import EXPERT_DISPATCHES, exchange_axes
from ..flops import counted_flops, parameter_flops, projection_flops
from ..gemma3n import AltUp, AltUpLayer, LaurelBlock
from ..gemma4_moe import Gemma4Experts
from ..gpt_oss import GptOssMLP
from ..hyper_connections import (
    Carried,
    DeferredWrite,
    GatedResidual,
    HyperConnection,
    HyperConnections,
    carried_parts,
    collapse_streams,
    deferred_write,
    enter_streams,
    gated_write,
    leave_streams,
    materialize_streams,
    mix_streams,
    stream_head,
)
from ..inputs import (
    FEEDFORWARD_ROUTES,
    MIXER_ROUTES,
    REFERENCE_START,
    AttentionMetadata,
    CrossContext,
    LayerInputs,
    MixerCall,
    PredictionPhase,
    Reference,
    routing_blocks,
)
from ..kernels.router import WEIGHT_SUM_EPSILON
from ..kv_cache import CacheSpec, cache_of
from ..kv_rings import later_cache_of
from ..mlp import GatedMLP
from ..moe import GROUPED_MATMULS, SparseMLP
from ..ngpt import NGPT, stepped
from ..norms import (
    DecoderNorm,
    GatedRMSNorm,
    Injected,
    LayerNorm,
    NormSite,
    OffsetLayerNorm,
    RMSNorm,
    Squared,
)
from ..numerics import projection_role, recipe_role
from ..precision import at_least_fp32, float32_dot_general, float32_matmul, rms_statistics, scaled
from ..protocols import (
    RUNG_SCOPE,
    InputSites,
    ProjectionGroup,
    ReadsReference,
    ReadsTrain,
    declared_groups,
    partitioned_routes,
    routed_children,
)
from ..residuals import (
    ATTENTION_CONTEXT_RESIDUALS,
    ATTENTION_RESIDUALS,
    MLP_RESIDUALS,
    QKV_RESIDUALS,
    RESIDUALS,
    Residual,
    forward_policy_decisions,
    recomputing,
    with_gathered,
)
from ..sharding import RESIDUAL, STREAMS, constrain, declared, residual_axes, within_scanned_run
from ..short_conv_site import ShortConvSite

if TYPE_CHECKING:
    from .causal_transformer import CausalTransformer
    from .layer_plan import LayerSpec


@dataclasses.dataclass(frozen=True)
class NormSpec:
    """How one of a decoder's norms differs from the model's others: its
    epsilon, whether it has a weight, whether an RMS norm's weight is stored
    as (1 + w), and the groups an RMS norm's statistics take
    (`RMSNorm.groups`). None is the model's own (`norm_eps`, `scale_offset`)."""

    eps: float | None = None
    scale: bool = True
    offset: bool | None = None
    groups: int = 1
    gate_rank: int | None = None
    """Where set, an RMS norm's output scaled by its own low-rank sigmoid gate this wide
    (`dew.nn.norms.GatedRMSNorm`, A.X-K2's), on the layers `gated_layers` names: 'every' layer, or the
    'routed' ones alone (A.X-K2 gates its feed-forward's norm where it routes), a layer's norm's choice;
    a norm outside the layers (the final one's, the embedding's, the head's) gates wherever it runs."""
    gated_layers: Literal['every', 'routed'] = 'every'


def norm_gated(spec: NormSpec, name: str, routed: bool | None) -> bool:
    """Whether the norm `name` of `spec` is gated (`NormSpec.gate_rank`): on every layer, or on the
    `routed` layers alone; a norm outside the layers (`routed` None) on 'every' only, as it has no
    layer to route."""
    if spec.gate_rank is None:
        return False
    if spec.gated_layers == 'routed' and routed is None:
        raise ValueError(f"{name} runs outside the layers, so it has no routed layers to gate on; "
                         "gate it on 'every' layer")
    return spec.gated_layers == 'every' or bool(routed)


def gate_flops(specs: Mapping[str, NormSpec] | None, sites, width: int, lengths, *,
               routed: bool | None) -> float:
    """The work of the gated norms among `sites` (`norm_gated`), each gate's map down to its rank and
    back (`dew.nn.norms.NormGate`)."""
    held = specs or {}
    return sum(2 * projection_flops(lengths, width, held[site].gate_rank or 0)
               for site in sites if site in held and norm_gated(held[site], site, routed))


def decoder_norm(kind: Literal['rms', 'layer'], *, epsilon: float | None,
                 bias: bool, scale_offset: bool, scale_after_cast: bool,
                 dtype: Dtype | None, precision: PrecisionLike = None,
                 specs: Mapping[str, NormSpec] | None = None,
                 routed: bool | None = None, weight_dtype_reads: bool = False) -> Callable[..., DecoderNorm]:
    """The decoder's norm factory, building each norm by its `name` as
    `specs` changes it there, a gated one (`NormSpec.gate_rank`) gated where
    `norm_gated` says: a layer's on the layers it names, the `routed` layer's
    among them or not, and a norm outside the layers (`routed` None) wherever
    it runs, its gate's maps at the model's `precision`. 'layer' is
    `dew.nn.norms.LayerNorm`, its rows shifted by their mean before their
    mean and mean square reduce in one pass, as near float64 as torch's exact
    variance. An `epsilon` of None is an RMS norm's input dtype's
    (`RMSNorm.epsilon`); a layer norm states its own. `weight_dtype_reads` gives an RMS norm's output its
    weight's dtype where no `dtype` is set (`RMSNorm.weight_dtype_reads`)."""

    def build(*, name: str, spec_of: str | None = None) -> DecoderNorm:
        # A site's own name, a plain string (`NormSite`'s value): the module's path holds no enum. A norm
        # built as another site's (`spec_of`: a mixer site's own input norm, its layer's input norm's) takes
        # that site's spec and gate under its own name.
        name = str(name)
        site = name if spec_of is None else str(spec_of)
        spec = (specs or {}).get(site, NormSpec())
        eps = epsilon if spec.eps is None else spec.eps
        gated = norm_gated(spec, site, routed)
        if kind == 'rms':
            norm = functools.partial(
                RMSNorm, epsilon=eps, scale_offset=scale_offset if spec.offset is None else spec.offset,
                scale_after_cast=scale_after_cast, with_scale=spec.scale, groups=spec.groups, dtype=dtype,
                weight_dtype_reads=weight_dtype_reads)
            if gated and spec.gate_rank is not None:
                return GatedRMSNorm(spec.gate_rank, norm, dtype=dtype, precision=precision, name=name)
            return norm(name=name)
        offset = scale_offset if spec.offset is None else spec.offset
        if eps is None:
            raise ValueError(f"{name}, a {kind} norm, states its epsilon; its input dtype's is an RMS norm's")
        if spec.gate_rank is not None:
            raise ValueError(f"{name}, a {kind} norm, takes no gate; a gated norm is an RMS norm's")
        if spec.groups != 1 or (offset and (kind != 'layer' or not spec.scale)):
            raise ValueError(f"{name}, a {kind} norm, takes its statistics over the whole axis and a "
                             f"weight offset from one only as a scaled 'layer' norm, not {spec}")
        if kind == 'layer' and offset:
            return OffsetLayerNorm(epsilon=eps, use_bias=bias, dtype=dtype, name=name)
        return LayerNorm(epsilon=eps, use_bias=bias, use_scale=spec.scale, dtype=dtype, name=name)

    return build


@runtime_checkable
class SeamNorm(Protocol):
    """A pre-norm that owns a block's residual seam (`dew.nn.norms.RMSNorm`):
    it adds a sublayer's branch to the stream it reads and hands that stream
    back beside the norm, `(x + branch, normed)`, so one fused pass takes the
    add, the norm and, in reverse, the stream's own cotangent; called alone, it
    reads its input's axes (`axes`) as the seam does."""

    def seam(self, x, branch=None, *, axes=None) -> tuple[jax.Array, jax.Array]: ...

    def __call__(self, x, *, axes=None) -> jax.Array: ...


@runtime_checkable
class CollapsingNorm(Protocol):
    """A pre-norm that reads a hyper-connection's read in its own pass (`dew.nn.norms.RMSNorm.collapsed`):
    `(read, normed)` of the streams `[..., H, D]` collapsed by their weights `[..., H]`, the read placed by
    its logical `axes`."""

    def collapsed(self, streams, pre, *, axes=None) -> tuple[jax.Array, jax.Array]: ...


def residual_normed(norm: Callable[..., jax.Array], x: jax.Array) -> jax.Array:
    """`norm` of the residual-shaped `x`: a seam norm's input placed as a residual is (`residual_axes`, a
    token's stack of them too), which its fused kernel reads to run on each shard of an automatic mesh, where
    an unplaced call is XLA's (row 822); another norm, which has no kernel to place, as it is."""
    rows = x.rows if isinstance(x, Squared) else x
    return norm(x, axes=residual_axes(rows)) if isinstance(norm, SeamNorm) else norm(x)


@runtime_checkable
class WritesSquares(Protocol):
    """A sublayer accepting `_squares` to emit its projection's row statistic."""

    @property
    def writes_squares(self) -> bool: ...


@runtime_checkable
class ReadsSquares(Protocol):
    """A norm accepting `Squared` in place of its rows where its form `reads_squares`, bound to rows by
    `square_read`."""

    @property
    def reads_squares(self) -> bool: ...

    def square_read(self, rows): ...


def _output_statistics(producer: nn.Module, norm: nn.Module, rows, *, direct: bool) -> dict:
    """Request a sum of squares across a sublayer's edge into its output norm, which takes them where the edge
    is `direct` (nothing changes the rows between), the producer returns its projection's rows unchanged and
    the norm reads their sums. Whether its launch stores them is the stage selector's (`fused_gemm.EPILOGUE`),
    which refuses a stage named fused where it cannot, told here of an edge of another form; unnamed, one
    reads nothing more. Capturing or modifying either module must see its original array, which the edge then
    keeps, the norm's parameters unread. A block being created runs no launch to choose."""
    from ..dense import intercepting, observed
    from ..kernels import fused_gemm
    from ..kernels.generation import Choice, kernel_named
    from ..kernels.selection import selected

    if producer.is_initializing():
        return {}
    own = direct and isinstance(producer, WritesSquares) and producer.writes_squares
    read = norm.square_read if isinstance(norm, ReadsSquares) and norm.reads_squares else None
    if (not own or read is None) and kernel_named(Choice.GEMM_EPILOGUE) != 'fused':
        return {}
    kept = any(intercepting(module) or observed(module) for module in (producer, norm))
    if own and read is not None and not kept:
        return {"_squares": read(rows)}
    selected(fused_gemm.EPILOGUE, fused_gemm.StoredConsumer(own, read is not None, kept))
    return {}


def prenormed(normed: jax.Array) -> jax.Array:
    """A pre-norm's output as its sublayer reads it, named (`Residual.NORMED`): a rung keeping it hands the
    backward the rows its projections' weight gradients read, where any other replays the norm for them."""
    return checkpoint_name(normed, Residual.NORMED)


def _read_prenormed(norm: DecoderNorm, read: jax.Array) -> jax.Array:
    """`read` through its pre-norm `norm` (`decoder_norm`'s) as its sublayer reads it (`prenormed`), placed as
    a residual (`residual_normed`), on a mesh as on one device."""
    return prenormed(residual_normed(norm, read))


@runtime_checkable
class ReadsMixing(Protocol):
    """A token mixer's declaration of the `MIXING` fields of its call it reads
    (`dew.nn.inputs.MixerCall`), or `TOKENWISE` for one that reads no other
    token. One that declares nothing reads none."""

    @property
    def reads(self) -> frozenset[str]: ...


@dataclasses.dataclass(frozen=True)
class Mixture:
    """The experts that some layers route to, and how the router chooses among them.

    `layers` lists the sparse layers by index; a source's cadence, such as
    Qwen3-MoE's decoder_sparse_step, translates to this list. None makes every
    layer sparse (Mixtral). The routing fields are passed unchanged to
    `Router`, which documents them. `parallel` is Gemma 4's placement
    (`enable_moe_block`): the experts run beside the dense feed-forward on the
    same residual, each output is normed, and the two are summed. That
    placement routes with `Gemma4TextRouter`, which refuses the routing fields.

    `expert_features` is the experts' width; None takes `mlp_features`.
    `shared_features` is the width of the one dense gated MLP that every token
    goes through, 0 for none (`DeepseekV3MoE`'s `n_shared_experts` times its
    expert width). `shared_gate` adds a learned per-token sigmoid to that
    shared branch (Qwen3.5 MoE). `implementation` names the kernel of
    `moe.expert_projection`. `dispatch` and `capacity_factor` are passed to
    `moe.expert_dispatch`: `'auto'`, the default, exchanges tokens over the mesh
    axes the rules split the experts over (`expert_routes.expert_axes`: the expert
    axis, fsdp, or both) where they hold more than one device and dispatches globally
    on any other mesh (`expert_routes.resolved_dispatch`); `'exchange'` and `'global'` name one.
    `hash_layers` route by DeepSeek V4's token table, `latent_features` gives Kimi K3's latent MoE, and
    `media_bias` is DeepSeek-V4.1's image-span bias (`SparseMLP`, `Router`).
    `bias_in_weights` gates on the balancing bias as LLaDA-MoE does, and
    `routing_block` with `block_experts` is LLaDA2.2's block routing.
    `weight_sum_epsilon` is the term a renormalization of non-softmax weights
    adds to their sum (`kernels.router.WEIGHT_SUM_EPSILON`, DeepSeek's; LFM2-MoE's 1e-6),
    and `weight_sum_min` the least it divides by (ERNIE 4.5's `moe_norm_min`,
    `Router.weight_sum_min`). `router_softcap` caps the gate logits (Laguna's,
    `Router.logit_softcap`), and `excluded_group_score` is what an expert outside
    a token's best groups is chosen by (`Router.excluded_group_score`).
    `expert_inputs` is the format the experts round their input rows to before each product
    (`coded_rows.row_format`: 'nvfp4', 'fp8_128'), or each projection's own by name where a release rounds
    some of them alone (`coded_rows.expert_forms`: its gate and up projections stored FP8, its down one
    not), as a release quantized in its inputs declares and its load sets, one for every sparse layer or one
    a decoder layer by index; None leaves the rows as they are.
    """

    experts: int
    top_k: int = 2
    layers: tuple[int, ...] | None = None
    score_function: str = 'softmax'
    norm_topk_prob: bool = True
    scaling: float = 1.0
    groups: int = 1
    groups_per_token: int = 1
    group_score: str = 'top2'
    bias: bool = False
    bias_in_weights: bool = False
    weight_sum_epsilon: float = WEIGHT_SUM_EPSILON
    weight_sum_min: float = 0.0
    router_softcap: float | None = None
    excluded_group_score: float | None = None
    routing_block: int | None = None
    block_experts: int | None = None
    scale_inputs: bool = False
    parallel: bool = False
    expert_features: int | None = None
    shared_features: int = 0
    shared_gate: bool = False
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    hash_layers: tuple[int, ...] | None = None
    latent_features: int | None = None
    latent_norm: bool = False
    media_bias: bool = False
    expert_inputs: str | Mapping[str, str] | tuple[str | Mapping[str, str] | None, ...] | None = None

    def __post_init__(self):
        if self.layers is not None:
            object.__setattr__(self, "layers", tuple(self.layers))
        # Each layer's formats held hashable and checked (`expert_forms`), a layer's apart.
        stated = self.expert_inputs
        object.__setattr__(self, "expert_inputs", tuple(map(expert_forms, stated))
                           if isinstance(stated, list | tuple) else expert_forms(stated))
        if self.hash_layers is not None:
            object.__setattr__(self, "hash_layers", tuple(int(index) for index in self.hash_layers))
            if self.groups != 1 or self.parallel or self.routing_block is not None:
                raise ValueError(
                    "hash routing selects by the token table alone, so it has no "
                    "expert groups, no routing blocks and is not Gemma 4's parallel branch")
        if self.experts < 1:
            raise ValueError(
                f"a mixture needs experts to route to, got {self.experts}; a "
                "dense model has no mixture at all")
        if self.expert_features is not None and self.expert_features < 1:
            raise ValueError(
                f"expert_features is the routed experts' width, got "
                f"{self.expert_features}; None takes the model's mlp_features")
        if self.shared_features < 0:
            raise ValueError(
                f"shared_features is the shared branch's width, got "
                f"{self.shared_features}; 0 is a layer without one")
        if self.shared_gate and not self.shared_features:
            raise ValueError("shared_gate requires shared_features")
        if self.latent_norm and self.latent_features is None:
            raise ValueError("latent_norm norms the latent experts' output, which needs latent_features")
        if self.implementation not in GROUPED_MATMULS:
            raise ValueError(
                f"implementation is the experts' grouped matmul, one of "
                f"{list(GROUPED_MATMULS)}, got {self.implementation!r}")
        if self.dispatch not in EXPERT_DISPATCHES:
            raise ValueError(f"dispatch must be one of {EXPERT_DISPATCHES}, got {self.dispatch!r}")
        if self.capacity_factor is not None and not self.capacity_factor > 0:
            raise ValueError(
                f"capacity_factor scales each expert's share of a sequence, so it is "
                f"positive, got {self.capacity_factor}; None keeps every slot")
        if self.bias_in_weights and not self.bias:
            raise ValueError("bias_in_weights gates on the balancing bias, which bias holds")
        if (self.routing_block is None) != (self.block_experts is None):
            raise ValueError("block routing names its block of tokens and the experts a block may use, "
                             f"got routing_block={self.routing_block} and block_experts={self.block_experts}")
        if self.parallel and (
                self.score_function != 'softmax' or not self.norm_topk_prob
                or self.scaling != 1.0 or self.groups != 1 or self.bias
                or self.bias_in_weights or self.routing_block is not None
                or self.scale_inputs or self.shared_features or self.latent_features is not None
                or self.weight_sum_epsilon != WEIGHT_SUM_EPSILON or self.weight_sum_min
                or self.router_softcap is not None or self.excluded_group_score is not None):
            raise ValueError(
                "a parallel mixture routes with Gemma 4's router, which has no "
                "score function, scaling, groups, balancing bias, routing blocks, input scaling, "
                "shared branch, renormalization bounds or logit cap to set")

    @property
    def beside_dense(self) -> bool:
        """Whether its routed feed-forward runs beside a layer's dense one, on the same residual,
        rather than in its place: Gemma 4's parallel branch (`build`)."""
        return self.parallel

    def inputs_at(self, index: int) -> ExpertForms:
        """The formats the decoder layer at `index` rounds its experts' inputs to (`expert_inputs`, held as
        `coded_rows.expert_forms` holds them since construction)."""
        held = self.expert_inputs
        return held[index] if isinstance(held, tuple) else held

    def fork_refusal(self) -> str | None:
        """Why the layers this mixture builds would not compute a document over its ancestors
        (`dew.layout.Forks`) as its own row does, or None. Two of its settings read tokens beyond the one
        routed, in the row's order: block routing chooses a block's experts from every token in it, and a
        fork puts a block's earlier tokens in the prefix and its later ones in each branch; a capacity
        bounds each expert's slots by the tokens of the row routed before (`moe.capacity_positions`), and a
        window of forks holds other rows' tokens before a branch's and its prefix once for every branch.
        Each token's own routing reads nothing else, so every other mixture computes forks exactly."""
        if self._routes_by_block:
            return "block routing chooses a block's experts from every token in it, which a fork splits"
        if self.capacity_factor is not None:
            return ("a capacity counts the row's tokens routed before each, which a window of forks "
                    "counts otherwise")
        return None

    def exchange_axes(self, placed: tuple[str, ...], mesh: jax.sharding.Mesh | jax.sharding.AbstractMesh
                      ) -> tuple[str, ...]:
        """The mesh axes its layers exchange their tokens over on `mesh`, their banks' experts placed over
        `placed` (a bank's leading dimension's axes), under the rules in context: the leading part of the
        axes the rules split the experts over that they lie on, where `dispatch` exchanges there
        (`expert_routes.exchange_axes`, the one decision its layers, a run's memory and its placement
        read); none where it dispatches globally."""
        return exchange_axes(self.dispatch, self.experts, placed, mesh)

    @property
    def _routes_by_block(self) -> bool:
        """Whether a token's experts depend on the other tokens of its block: blocks of several tokens,
        each limiting its tokens to fewer than every expert. A block of one token, or one keeping every
        expert, routes each token as its own."""
        return (self.routing_block is not None and self.block_experts is not None and self.routing_block > 1
                and self.block_experts < self.experts)

    def generation_refusal(self) -> str | None:
        """Why a generation loop cannot run the layers this mixture builds, or None: block routing, which a
        cached decode step cannot reproduce. Either dispatch generates, the exchange under the mesh its
        experts sit on (its rows' keys folded on it, row 13493; jax-ml/jax#40907 fixed in Dew's pinned JAX
        build)."""
        if self._routes_by_block:
            return ("block routing chooses each block's experts from every token in it, which a cached "
                    "decode step, holding one token of its block, cannot: the step's routing would differ "
                    "from the full forward's. Generate by refining whole sequences (dew.diffusion.discrete) "
                    "or route without blocks")
        return None

    def build(self, *, out_features: int, hidden_features: int, activation: GatedActivation,
              dense: Callable[..., nn.Module], norm_eps: float, scale_offset: bool = False,
              scale_after_cast: bool = False, swiglu_limit: float | None = None,
              init_std: float | None = None, output_init_std: float | None = None,
              dtype: Dtype | None = None, precision: PrecisionLike = None) -> Callable[..., nn.Module]:
        """Build the routed feed-forward of decoder blocks and independent MLP mixers: GPT OSS's
        experts and router under 'swigluoai' (`GptOssMLP`), Gemma 4's branch beside the dense
        feed-forward where `parallel` (`Gemma4Experts`, `beside_dense`), else `SparseMLP`. The
        experts are `expert_features` wide, else `hidden_features`, the dense width. `norm_eps`,
        `scale_offset` and `scale_after_cast` are the block's RMS norm, which a latent mixture's
        output and Gemma 4's branch take."""
        width = hidden_features if self.expert_features is None else self.expert_features
        if activation == 'swigluoai':
            # GPT OSS's experts and router are its own: a knob they do not read is refused.
            plain = Mixture(experts=self.experts, top_k=self.top_k)
            ignored = [name for name in ('score_function', 'norm_topk_prob', 'scaling', 'groups',
                                         'groups_per_token', 'group_score', 'bias', 'bias_in_weights',
                                         'routing_block', 'block_experts', 'scale_inputs',
                                         'parallel', 'shared_features', 'hash_layers',
                                         'latent_features', 'latent_norm', 'media_bias',
                                         'weight_sum_epsilon', 'weight_sum_min', 'router_softcap',
                                         'excluded_group_score', 'expert_inputs')
                       if getattr(self, name) != getattr(plain, name)]
            ignored += ['swiglu_limit'] if swiglu_limit is not None else []
            if ignored:
                raise ValueError(f"swigluoai's experts take no {', '.join(ignored)}: GPT OSS routes with its "
                                 f"own biased softmax and clamps at 7.0")
            return functools.partial(
                GptOssMLP, hidden_size=out_features, intermediate_size=width,
                num_local_experts=self.experts, num_experts_per_tok=self.top_k,
                implementation=self.implementation, dispatch=self.dispatch,
                capacity_factor=self.capacity_factor, dtype=dtype, precision=precision)
        held = self.expert_inputs
        inputs = None if isinstance(held, tuple) else held
        if self.parallel:
            return functools.partial(
                Gemma4Experts, num_experts=self.experts, top_k=self.top_k, hidden_features=width,
                out_features=out_features, activation=activation, implementation=self.implementation,
                expert_inputs=inputs,
                dispatch=self.dispatch, capacity_factor=self.capacity_factor, norm_eps=norm_eps,
                scale_offset=scale_offset, scale_after_cast=scale_after_cast, dtype=dtype,
                precision=precision)
        return functools.partial(
            SparseMLP, num_experts=self.experts, top_k=self.top_k,
            hidden_features=width,
            out_features=out_features, activation=activation,
            implementation=self.implementation, dispatch=self.dispatch, capacity_factor=self.capacity_factor,
            score_function=self.score_function, normalize_weights=self.norm_topk_prob,
            routed_scaling_factor=self.scaling, expert_groups=self.groups,
            groups_per_token=self.groups_per_token,
            group_score=self.group_score, expert_bias=self.bias, bias_in_weights=self.bias_in_weights,
            weight_sum_epsilon=self.weight_sum_epsilon, weight_sum_min=self.weight_sum_min,
            router_softcap=self.router_softcap, excluded_group_score=self.excluded_group_score,
            media_bias=self.media_bias, routing_block=self.routing_block,
            block_experts=self.block_experts,
            scale_inputs=self.scale_inputs, swiglu_limit=swiglu_limit,
            expert_inputs=inputs,
            shared=None if not self.shared_features else functools.partial(
                dense, hidden_features=self.shared_features),
            shared_gate=self.shared_gate, init_std=init_std, output_init_std=output_init_std,
            latent_features=self.latent_features, latent_norm=functools.partial(
                RMSNorm, epsilon=norm_eps, scale_offset=scale_offset, scale_after_cast=scale_after_cast,
                dtype=dtype) if self.latent_norm else None,
            dtype=dtype, precision=precision)


def layer_scalar_mode(variables: Mapping[str, object], path: tuple[str, ...]) -> str | None:
    """The mode whose collection holds the layer scalar at `path` within it, or None where neither does:
    a tree being written decides, so an export agrees with whichever collection training left it in."""
    for mode, collection in LAYER_SCALAR_COLLECTIONS.items():
        node: object = variables.get(collection)
        for part in path:
            node = node.get(part) if isinstance(node, Mapping) else None
        if node is not None:
            return mode
    return None


@dataclasses.dataclass(frozen=True)
class BlockWiring:
    """How a block norms its two sublayers, and whether it scales its output.

    `pre_norms` norms each sublayer's input and `output_norms` norms its
    output. The input norms alone give the plain pre-norm block, both give
    Gemma's sandwich block, and the output norms alone give OLMo 3's post-norm
    block. `residual_norms` norms the stream itself after each sublayer joins it,
    the original Transformer's post-LN block (OPT-350m's), through the same two
    norms the pre-norm block reads its sublayers' inputs with. `ngpt` gives the
    normalized transformer's block, which has neither: each sublayer reads the
    unit residual and joins it by a learned step along
    the sphere (`dew.nn.ngpt.stepped`), `attn_alpha` and `mlp_alpha` its rates.
    `normed_residual` makes each sublayer's normed input the stream its output
    joins, and `stream_multiplier` scales that stream as it does, the branch
    scaled by the model's `residual_multiplier`: MiniMax-Text-01's `postnorm`
    block and its alpha factors (modeling_minimax_text_01.py at a7351bf2,
    :1024-1058), `x <- alpha norm(x) + beta f(norm(x))` a sublayer.
    The output norms are separate modules named for the sublayer outputs, so
    the input norms keep their names, and a checkpoint without
    output norms loads with two fewer leaves per layer. `layer_scalar` selects
    the reference's frozen or trainable output scalar. One wiring applies to
    every layer, so it is not part of the per-layer specs that the scan
    groups by.
    """

    # OLMo 3's post-norm block: modeling_olmo3.py:249-266.
    pre_norms: bool = True
    output_norms: bool = False
    residual_norms: bool = False
    parallel_residual: bool = False
    shared_parallel_norm: bool = False
    layer_scalar: Literal["frozen", "trainable"] | None = None
    branch_scale: float | None = None
    """Initial value of learned per-feature attention and feed-forward residual scales."""
    normed_residual: bool = False
    stream_multiplier: float = 1.0
    residual_in_fp32: bool = False
    """Whether the stream sums in at least fp32 whatever the compute dtype
    (`CausalTransformer.residual_in_fp32`): with no compute dtype, each norm reads it in its weight's dtype
    (`dew.nn.norms.RMSNorm.weight_dtype_reads`), as mamba_ssm's Block does."""
    ngpt: NGPT | None = None

    def __post_init__(self):
        if self.shared_parallel_norm and not self.parallel_residual:
            raise ValueError('shared_parallel_norm requires parallel_residual')
        if self.ngpt is not None and (self.pre_norms or self.output_norms or self.parallel_residual
                                      or self.layer_scalar is not None):
            raise ValueError("an nGPT block normalizes its residual itself: it takes no pre- or output "
                             "norms, parallel residual or layer scalar")
        if self.layer_scalar not in (None, "frozen", "trainable"):
            raise ValueError("layer_scalar must be None, frozen or trainable")
        if self.residual_norms and (self.pre_norms or self.output_norms or self.parallel_residual
                                    or self.ngpt is not None):
            raise ValueError("a post-LN block norms its stream after each sublayer joins it: it takes no "
                             "pre- or output norms, parallel residual or nGPT step")
        if self.normed_residual and (not self.pre_norms or self.parallel_residual or self.ngpt is not None):
            raise ValueError("normed_residual joins each sublayer's output to its normed input: it needs pre "
                             "norms, and takes no parallel residual or nGPT step")
        if self.stream_multiplier != 1.0 and (self.residual_norms or self.parallel_residual
                                              or self.ngpt is not None):
            raise ValueError("stream_multiplier scales the stream each sublayer joins: a post-LN block's, a "
                             "parallel residual's and an nGPT step's joins take no factor")


def _expand_residuals(names: Sequence[str]) -> tuple[str, ...]:
    """Normalize residual names so legacy aggregate `Residual.DELTA_PROJ` expands to both
    `(Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ)` in order without duplicates."""
    expanded: list[str] = []
    for name in names:
        members = ((Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ)
                   if name == Residual.DELTA_PROJ else (name,))
        for residual in members:
            if residual not in expanded:
                expanded.append(residual)
    return tuple(expanded)


@dataclasses.dataclass(frozen=True)
class RematPolicy:
    """What a recomputed block keeps for its backward pass, and where it keeps it.

    A block under remat saves its inputs and recomputes its forward pass.
    `save` names the residuals (from `RESIDUALS`) to keep in device memory, and
    `offload` names those to move to pinned host memory. Both empty is
    MaxText's `full`. `recompute` instead names the only residuals recomputed,
    each by the layer that computes it (a delta rule its memory,
    `dew.nn.residuals.RECOMPUTED`), the block running without remat and keeping
    every other value; it takes neither list. A checkpoint policy cannot
    say it: one that saves anything but a name saves the value the name
    marks from the op that made it.
    `REMAT_POLICIES` holds MaxText's recipes under this decoder's names:
    `q_proj`... for MaxText's `query_proj`..., and
    `gate_proj`/`up_proj`/`down_proj` for `mlpwi_0`/`mlpwi_1`/`mlpwo`.
    MaxText's fused `qkv_proj`/`mlpwi` and AQT `quantization` have no
    counterpart here. A config gives a policy name or its fields' record.
    """
    save: tuple[str, ...] = ()
    offload: tuple[str, ...] = ()
    recompute: tuple[str, ...] = ()
    spanned_local: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether a spanned run's reverse (`spanned.spanned_run`), which recomputes each sub-block from its kept
    endpoint and differentiates it at once, runs the sub-block's layers outside this checkpoint: its forward
    once there, not once and again in its pullback, every residual of one sub-block's layers held while its
    pullback runs. The span's forward, which keeps its endpoints alone, runs them as this rung computes them
    under no checkpoint either, the one program its reverse replays (`span_forward`). A save list's, the full
    rung's empty one among them, whose checkpoint the reverse skips alike (row 17128); `recompute` and
    `offload` keep by rules of their own. Off the ladder (`decoder_recompute.standing`)."""
    spanned_chunk: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """Optional physical replay chunk size (layers per local chunk) within a `spanned_local` periodic
    sub-block (`spanned.spanned_run`): retains one intermediate stream per chunk boundary inside
    `SPANNED_ENDPOINTS` so the reverse replays and differentiates `spanned_chunk` layers at a time without
    altering logical sub-block boundaries or adding extra layer forwards."""
    spanned_offload: bool = dataclasses.field(default=False, repr=False, metadata={ADDED: True})
    """Whether a loop recomputing its passes (`Loop.checkpoints`) keeps what it holds of them in pinned host
    memory: each pass's spans' endpoints (`spanned.recomputed_pass`), and where a cut window keeps one history
    of them (`loop_window._dedup_window_passes`), each pass's inputs beside them, as an `offload` list keeps
    them, the residuals of `save` staying on the device; a loop keeping its passes holds nothing it moves
    (`spanned.offloads`).
    Off the ladder (`decoder_recompute.standing`)."""

    def __post_init__(self):
        object.__setattr__(self, 'save', _expand_residuals(self.save))
        object.__setattr__(self, 'offload', _expand_residuals(self.offload))
        object.__setattr__(self, 'recompute', _expand_residuals(self.recompute))
        if not isinstance(self.spanned_local, bool):
            raise TypeError(f"spanned_local is a bool, got {self.spanned_local!r}")
        if not isinstance(self.spanned_offload, bool):
            raise TypeError(f"spanned_offload is a bool, got {self.spanned_offload!r}")
        if self.spanned_chunk is not None:
            if isinstance(self.spanned_chunk, bool) or not isinstance(self.spanned_chunk, int):
                raise TypeError(f"spanned_chunk is a positive int or None, got {self.spanned_chunk!r}")
            if self.spanned_chunk < 1:
                raise ValueError(f"spanned_chunk must be >= 1, got {self.spanned_chunk!r}")
            if not self.spanned_local:
                raise ValueError("spanned_chunk requires spanned_local=True")
        if self.spanned_local and self.recompute:
            raise ValueError("spanned_local cannot combine with a recompute list")
        if self.recompute and (self.save or self.offload):
            raise ValueError("a remat policy recomputes named residuals and keeps the rest, or keeps "
                             "named residuals and recomputes the rest, not both")
        unknown = sorted(set(self.save + self.offload + self.recompute) - set(RESIDUALS))
        if unknown:
            raise ValueError(
                f"a remat policy names residuals from {list(RESIDUALS)}, got {unknown}")
        both = sorted(set(self.save) & set(self.offload))
        if both:
            raise ValueError(
                f"a residual is saved on device or offloaded to the host, not both: {both}")

    @property
    def listed(self) -> bool:
        """Whether its save and offload lists say all it keeps: no recompute list, nor a spanned run's
        reverse keeping more (`spanned_local`), nor a loop's passes kept on the host beside them
        (`spanned_offload`). A fit's walk extends such a list (`keeping.saved`) and a ladder's rung bases it
        (`decoder_recompute.standing`)."""
        return not self.recompute and not self.spanned_local and not self.spanned_offload

    def checkpoint_policy(self):
        """Return the policy that `nn.remat` runs the block under, or None to recompute everything: `save`
        on device, and the gathered weights beside it where the step's plan keeps them (`with_gathered`)."""
        save = with_gathered(self.save)
        if self.offload:
            return jax.checkpoint_policies.save_and_offload_only_these_names(
                names_which_can_be_saved=save,
                names_which_can_be_offloaded=self.offload,
                offload_src='device', offload_dst='pinned_host')
        if save:
            return jax.checkpoint_policies.save_only_these_names(*save)
        return None


@runtime_checkable
class Rematted(Protocol):
    """A module recomputing its backward by a remat policy (`RematPolicy`), None for none: a decoder's, read
    by a fit's walk (`dew.training.keeping`) and by a loop recomputing its passes (`spanned.offloads`)."""

    remat: RematPolicy | None

    def clone(self, **updates) -> Self: ...


_SCANNED_REMAT: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("dew_scanned_remat", default=False))
"""Whether a block traces inside a scanned run whose forward and backward are separate loops
(`scanned_remat`), so `nn.remat` may set `prevent_cse=False`."""


def scanned_remat() -> contextlib.AbstractContextManager[None]:
    """Trace a scanned run's block with `prevent_cse=False` on its `nn.remat` boundary (`_SCANNED_REMAT`)."""
    return scoped(_SCANNED_REMAT, value=True)


_SPAN_FORWARD: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("dew_span_forward", default=False))
"""Whether a block traces in the forward of a spanned sub-block whose reverse recomputes it
(`span_forward`)."""


def span_forward() -> contextlib.AbstractContextManager[None]:
    """Trace the forward of a spanned sub-block (`spanned.spanned_run`) whose reverse recomputes it, its
    blocks under a policy saying so (`RematPolicy.spanned_local`) outside their checkpoint, each computing as
    its rung does (`_SPAN_FORWARD`): the span's rule keeps its endpoints alone, so a checkpoint around it
    would recompute nothing the reverse reads, only have a pass's checkpoint recompute the layers twice. The
    reverse replays the one program staged so, which differentiates it at once and recomputes the endpoints
    the forward kept exactly."""
    return scoped(_SPAN_FORWARD, value=True)


def in_span_forward() -> bool:
    """Whether a block is currently tracing inside an active `spanned.spanned_run` sub-block forward."""
    return _SPAN_FORWARD.get()


_MOE_BODY_WEIGHT = 4
_UNROLL_WORK_LIMIT = 4


def scan_unroll(specs: Sequence["LayerSpec"], iterations: int, *, allow_in_span: bool = False) -> int:
    """Unroll factor (`iterations` or `1`) for a device-resident CUDA training scan over `specs`
    (`decoder_stack._scanned_run`, `spanned.spanned_run`). Unrolls only on CUDA targets when total unrolled
    body work (`iterations * sum(4 if spec.routed else 1 for spec in specs)`) stays within
    `_UNROLL_WORK_LIMIT`, keeping wide periodic runs, routed MoE spans, TPU/CPU traces, and inner scans
    inside an active spanned sub-block (`in_span_forward`) rolled."""
    from dew.nn.kernels import generation

    if iterations <= 1 or (not allow_in_span and in_span_forward()):
        return 1
    if generation.capability(generation.device_generation()) is None:
        return 1
    body_work = sum(_MOE_BODY_WEIGHT if spec.routed else 1 for spec in specs)
    return iterations if 0 < iterations * body_work <= _UNROLL_WORK_LIMIT else 1


_DELTA_PROJ_SAVES = (Residual.DELTA_PROJ, Residual.SCAN, Residual.CONV, *MLP_RESIDUALS)

_STRENGTH_START = math.log(REFERENCE_START / (1 - REFERENCE_START))
"""The logit of a looped pass's differential attention's starting strength `λ₀` (`DecoderBlock._reference`),
which its bias is drawn at."""
"""What 'minimal_with_delta_proj_scan_and_conv' keeps after the attention's names, which the rungs above it
keep after the norms' outputs, each recipe's names in the order its name records (`remat_record`)."""

def _offloaded(base: RematPolicy, *names: str) -> RematPolicy:
    """`base` holding `names` in pinned host memory in place of the device: moved from its saves to its
    offloads, in the order given, every other field its own (`REMAT_POLICIES`' host presets)."""
    moved = _expand_residuals(names)
    return dataclasses.replace(base, save=tuple(name for name in base.save if name not in moved),
                               offload=(*base.offload, *moved))


_CONTEXT_MEMORY = RematPolicy(save=(
    *ATTENTION_CONTEXT_RESIDUALS, Residual.NORMED, Residual.MIXER_NORMED, *_DELTA_PROJ_SAVES,
    Residual.DELTA_INVERSE, Residual.DELTA_MEMORY))
_CONTEXT_DELTA = RematPolicy(save=(*ATTENTION_CONTEXT_RESIDUALS, *_DELTA_PROJ_SAVES))
_MINIMAL = RematPolicy(save=ATTENTION_RESIDUALS + MLP_RESIDUALS)
_MINIMAL_WITH_CONTEXT = RematPolicy(save=(*ATTENTION_CONTEXT_RESIDUALS, *MLP_RESIDUALS))
"""The device presets the host presets move names of (`_offloaded`)."""

REMAT_POLICIES: Mapping[str, RematPolicy] = {
    'full': RematPolicy(),
    'all_but_delta_memory': RematPolicy(recompute=(Residual.DELTA_MEMORY,)),
    'all_but_recurrence_memory': RematPolicy(recompute=(Residual.DELTA_MEMORY, Residual.LOG_LINEAR_LEVELS)),
    'minimal_with_context_mixer_normed_delta_proj_scan_conv_and_memory': _CONTEXT_MEMORY,
    'minimal_with_context_mixer_normed_delta_proj_scan_and_conv': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.NORMED, Residual.MIXER_NORMED, *_DELTA_PROJ_SAVES)),
    'minimal_with_context_delta_proj_scan_and_conv': _CONTEXT_DELTA,
    'minimal_with_context_delta_proj_scan_conv_offload_mlpwi': _offloaded(
        _CONTEXT_DELTA, Residual.GATE_PROJ, Residual.UP_PROJ),
    'minimal_with_mixer_normed_delta_proj_scan_and_conv': RematPolicy(save=(
        *ATTENTION_RESIDUALS, Residual.NORMED, Residual.MIXER_NORMED, *_DELTA_PROJ_SAVES)),
    'minimal_with_normed_delta_proj_scan_and_conv': RematPolicy(save=(
        *ATTENTION_RESIDUALS, Residual.NORMED, *_DELTA_PROJ_SAVES)),
    'minimal_with_delta_proj_scan_and_conv': RematPolicy(save=(*ATTENTION_RESIDUALS, *_DELTA_PROJ_SAVES)),
    'minimal_with_scan_and_conv': RematPolicy(save=(*ATTENTION_RESIDUALS, Residual.SCAN, Residual.CONV,
                                                     *MLP_RESIDUALS)),
    'minimal_with_scan': RematPolicy(save=(*ATTENTION_RESIDUALS, Residual.SCAN, *MLP_RESIDUALS)),
    'minimal_with_conv': RematPolicy(save=(*ATTENTION_RESIDUALS, Residual.CONV, *MLP_RESIDUALS)),
    'minimal': _MINIMAL,
    'minimal_with_context': _MINIMAL_WITH_CONTEXT,
    'minimal_with_context_offload_q_proj': _offloaded(_MINIMAL_WITH_CONTEXT, Residual.Q_PROJ),
    'minimal_with_context_offload_gate': _offloaded(_MINIMAL_WITH_CONTEXT, Residual.GATE_PROJ),
    'minimal_with_context_offload_mlpwi': _offloaded(
        _MINIMAL_WITH_CONTEXT, Residual.GATE_PROJ, Residual.UP_PROJ),
    'minimal_with_context_offload_all': _offloaded(_MINIMAL_WITH_CONTEXT, *_MINIMAL_WITH_CONTEXT.save),
    'minimal_with_context_mixer_normed_delta_proj_scan_conv_memory_offload': _offloaded(
        _CONTEXT_MEMORY, *ATTENTION_CONTEXT_RESIDUALS, Residual.NORMED, Residual.MIXER_NORMED,
        Residual.DELTA_PROJ, Residual.SCAN, Residual.CONV, Residual.DELTA_INVERSE, Residual.DELTA_MEMORY,
        Residual.GATE_PROJ, Residual.UP_PROJ),
    'save_dot_except_mlp': RematPolicy(save=ATTENTION_RESIDUALS),
    'save_dot_with_context_except_mlp': RematPolicy(save=ATTENTION_CONTEXT_RESIDUALS),
    'save_dot_with_context_except_mlpwi': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.DOWN_PROJ)),
    'save_dot_with_context_conv_except_mlpwi': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.CONV, Residual.DOWN_PROJ)),
    'save_dot_with_context_mixer_normed_except_mlpwi': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.MIXER_NORMED, Residual.DOWN_PROJ)),
    'save_dot_with_context_delta_proj_scan_conv_except_mlpwi': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.DELTA_PROJ, Residual.SCAN, Residual.CONV,
        Residual.DOWN_PROJ)),
    'save_dot_with_context_delta_in_proj_scan_except_mlpwi': RematPolicy(save=(
        *ATTENTION_CONTEXT_RESIDUALS, Residual.DELTA_IN_PROJ, Residual.SCAN, Residual.DOWN_PROJ)),
    'save_dot_with_scan_except_mlpwi': RematPolicy(save=(
        *ATTENTION_RESIDUALS, Residual.SCAN, Residual.DOWN_PROJ)),
    'save_dot_except_mlpwi': RematPolicy(save=(*ATTENTION_RESIDUALS, Residual.DOWN_PROJ)),
    'save_qkv_proj': RematPolicy(save=QKV_RESIDUALS),
    'save_out_proj': RematPolicy(save=(Residual.O_PROJ,)),
    'minimal_offloaded': _offloaded(_MINIMAL, *_MINIMAL.save),
    'q_proj_offloaded': RematPolicy(offload=(Residual.Q_PROJ,)),
    'qkv_proj_offloaded': RematPolicy(offload=QKV_RESIDUALS),
}
"""MaxText's remat recipes (nnx_decoders.py, get_remat_policy), fastest and
largest first, and Dew's `all_but_delta_memory`, which recomputes only a
delta rule's memory (a config's name; the ladder's rung is the next, which
`RETIRED_RUNGS` restores it as), `all_but_recurrence_memory`, which recomputes
it and log-linear attention's level reads a level at a time,
`minimal_with_context_delta_proj_scan_and_conv`, which keeps every product's output and the attention's
context and recomputes only the norms (`Residual.NORMED`, `Residual.MIXER_NORMED`), elementwise values of what
it keeps, and its sibling that keeps the MLP's gate and up projections' outputs in pinned host memory in place
of the device (`..._offload_mlpwi`: a host whose link to the device hides the copies, an NVLink-C2C one, takes
it by name; no rung, as a PCIe link's copies stall a step an in-device rung runs without them). Each host
preset moves the names it holds on the host from its device preset's saves (`_offloaded`); one moving the
gate's alone splits a packed feed-forward's value, each half where the preset places it
(`residuals.gate_up_apart`),
`minimal_with_mixer_normed_delta_proj_scan_and_conv`, which keeps a mixer's own norm's output
(`Residual.MIXER_NORMED`) beside the next one's saves,
`minimal_with_normed_delta_proj_scan_and_conv`, which keeps each pre-norm's output (`Residual.NORMED`)
beside the next one's saves, `minimal_with_delta_proj_scan_and_conv`, which keeps a
gated delta net's projections' outputs beside `minimal_with_scan_and_conv`'s,
and `minimal_with_scan_and_conv` and `minimal_with_conv`, which keep a
recurrence's scan output and its conv, or the conv alone, beside `minimal`'s.
The context recipes keep a mixer's output of either kind, attention's context
or a recurrence's scan, and beside an attention's context what its kernel route
kept for its backward (`ATTENTION_CONTEXT_RESIDUALS`), which would otherwise
replay the attention's whole forward to recover it. `full` keeps nothing but
the block's inputs."""


def recomputed_inside(remat: RematPolicy | None) -> tuple[str, ...]:
    """The residuals the layers recompute in their own backwards under `remat`, the one statement
    `DecoderBlock.__call__` runs its layers by and the ladder reads (`CausalTransformer.recompute_more`): a
    rung that names its recompute (`RematPolicy.recompute`) those, no remat none; a rung recomputing the
    block, besides it, on the heaviest rung, which keeps nothing (`full`), an in-context memory's chunks
    (`memory_chunk`), whose scan's backward would otherwise stack them all inside the block's recompute, a
    layer's at a time (row 6577); a lighter rung keeps them, each step that fits as fast as it ran, so the
    ladder recomputes them last."""
    if remat is None:
        return ()
    if remat.recompute:
        return remat.recompute
    kept = (*remat.save, *remat.offload)
    gated = () if Residual.GATED_PRODUCT in kept else (Residual.GATED_PRODUCT,)
    return gated if kept else (*gated, Residual.MEMORY_CHUNK)


def remat_policy(
        value: RematPolicy | str | Mapping[str, Sequence[str] | bool | int | None] | None
) -> RematPolicy | None:
    """Return `value` as the `RematPolicy` it names, or None.

    `value` is a `RematPolicy`, a name in `REMAT_POLICIES`, a record of
    its fields (`remat_record`'s), or None for no recomputation at all. A config's
    record arrives here untyped, so a value of any other kind raises
    `ValueError` and is not passed on.
    """
    if value is None or isinstance(value, RematPolicy):
        return value
    if isinstance(value, str):
        if value not in REMAT_POLICIES:
            raise ValueError(
                f"remat names one of {sorted(REMAT_POLICIES)} or is a record of "
                f"a policy's fields, got {value!r}")
        return REMAT_POLICIES[value]
    if isinstance(value, Mapping):
        fields = [field.name for field in dataclasses.fields(RematPolicy)]
        unknown = sorted(set(value) - set(fields))
        if unknown:
            raise ValueError(f"a remat record holds a policy's fields, {fields}, got {unknown}")
        return dataclasses.replace(RematPolicy(), **value)
    raise ValueError(
        f"remat is a RematPolicy, its name, its record, or None, not {value!r}")


DECODER_REMAT: tuple[RematPolicy | None, ...] = (
    None, REMAT_POLICIES['all_but_recurrence_memory'],
    REMAT_POLICIES['minimal_with_context_mixer_normed_delta_proj_scan_and_conv'],
    REMAT_POLICIES['minimal_with_context_delta_proj_scan_and_conv'],
    REMAT_POLICIES['minimal_with_delta_proj_scan_and_conv'],
    REMAT_POLICIES['minimal_with_scan_and_conv'], REMAT_POLICIES['minimal_with_conv'],
    REMAT_POLICIES['minimal'], REMAT_POLICIES['save_dot_except_mlpwi'], REMAT_POLICIES['full'])
"""What a decoder recomputes in its backward pass when its step does not fit,
weakest first; each rung is slower and holds less on the device (docs/performance.md).
'all_but_recurrence_memory' recomputes a delta rule's memory, as fla's
backward always does, and log-linear attention's level reads a level at a
time (a call's peak a level's reads, for each level's formed twice), the one
recurrence rung, so a model with either takes it where its step does not fit
unrecomputed;
'minimal_with_context_mixer_normed_delta_proj_scan_and_conv' keeps every
projection's output, the attention's context, the norms' outputs and a
recurrence's scan and conv by name, the rest of a layer recomputed: its backward
recomputes no product, the values it drops a layer's elementwise ones and the
memory the rung above recomputes (row 19633: a 35B-A3B hybrid step that fit at
it with 28 GiB to spare took 'full' for want of it, recomputing every expert's
products). Each rung recomputes all the one above it does, so a rung keeping
the delta rule's memory, which 'all_but_recurrence_memory' recomputes, has no
place on it;
'minimal_with_context_delta_proj_scan_and_conv' drops the norms' outputs (each
pre-norm's and a mixer's own) and keeps the rest: its backward still recomputes
no product and replays no attention, its norms formed again from values it
keeps. A layer's norms' outputs, two [tokens, width] values and a delta net's
gated norm's, hold more than an attention's context, so a rung keeping the
norms without the context, which replays every attention's forward for it,
holds more and recomputes more than this one (`RETIRED_RUNGS`);
'minimal_with_delta_proj_scan_and_conv' keeps
a gated delta net's projections' outputs beside the next rung's saves, so a
step that fits with them recomputes no GEMM of those layers, where the next
rung recomputes every delta-net layer's projections in the backward;
'minimal_with_scan_and_conv' keeps a
recurrence's scan output and its short conv output beside 'minimal''s, so a
step that does not fit recomputes the rest of a layer before its scan, faster
than 'minimal_with_conv' for a little more held (docs/performance.md);
'minimal_with_conv' keeps the conv alone.
Every rung holds on the device alone, as a PCIe link's copies stall a step a
rung that fits in device memory runs without them; the presets that hold
residuals in pinned host memory are named, no rung.
'save_dot_except_mlpwi' keeps attention's residuals and the MLP's down
projection's output, a [tokens, width] value, and recomputes its gate and up
projections, two [tokens, width] x [width, hidden] dots, whose [tokens,
hidden] outputs are the MLP's largest: it holds what 'save_dot_except_mlp'
holds, whose down projection's dot it does not recompute, so the ladder
climbs to it in that one's place. A decoder
without a recurrence skips the recurrence's rungs, as it would compile 'minimal''s step. A
decoder's own remat is where it starts, and it moves up one rung at a time
(`CausalTransformer.recompute_more`),
past a rung that keeps nothing more of its layers' names than the next, never
past a policy the ladder names."""


RETIRED_RUNGS: Mapping[RematPolicy, RematPolicy] = {
    REMAT_POLICIES['save_dot_except_mlp']: REMAT_POLICIES['save_dot_except_mlpwi'],
    REMAT_POLICIES['all_but_delta_memory']: REMAT_POLICIES['all_but_recurrence_memory'],
    REMAT_POLICIES['minimal_with_mixer_normed_delta_proj_scan_and_conv']:
        REMAT_POLICIES['minimal_with_context_delta_proj_scan_and_conv'],
    REMAT_POLICIES['minimal_with_normed_delta_proj_scan_and_conv']:
        REMAT_POLICIES['minimal_with_context_delta_proj_scan_and_conv']}
"""Each rung an earlier `DECODER_REMAT` climbed to that this one does not hold, by the rung that took its
place: a checkpoint's recorded climb to it restores it as itself (`decoder_recompute.restored`), so the run
computes what the run it continues did, and climbs on from where its successor stands (`more`)."""


def remat_record(remat: RematPolicy | None) -> JSON:
    """`remat` as a record stores it: a policy's name in `REMAT_POLICIES` if
    it has one, its lists and every field added since that it sets otherwise
    (`remat_policy` reads either back), and None for no remat."""
    if remat is None:
        return None
    names = [name for name, policy in REMAT_POLICIES.items() if policy == remat]
    if names:
        return names[0]
    lists: dict[str, JSON] = ({'recompute': list(remat.recompute)} if remat.recompute
                              else {'save': list(remat.save), 'offload': list(remat.offload)})
    # Each field added since records were first saved (`ADDED`) where it holds other than its default.
    return {**lists, **{field.name: getattr(remat, field.name) for field in dataclasses.fields(remat)
                        if field.metadata.get(ADDED) and getattr(remat, field.name) != field.default}}


class _Plain(NamedTuple):
    """The plain residual `[B, S, D]` inside a block, and Gemma 3n's AltUp
    predictions of every copy when the block runs AltUp."""

    x: jax.Array
    predictions: jax.Array | None


def _shifted_by(state, passed: PassRead | None):
    """`state` (a `_Plain`) its stream plus its feed-forward's read's departure (`DecoderBlock._pass_read`,
    where its sublayers read apart), and the shift the stream retained (`shifted_input`); as it is, and None,
    without one."""
    if passed is None or passed.bank is None:
        return state, None
    applied = shifted_input(state.x, passed.departure(state.x))
    return state._replace(x=applied.shifted), applied


def _unshifted_by(state, applied):
    """`state` its feed-forward's read's shift `applied` (`_shifted_by`) taken back off its stream, so the
    stream keeps the feed-forward's own update; as it is where none was applied."""
    return state if applied is None else state._replace(x=applied.unshifted(state.x))


class _Streams(NamedTuple):
    """mHC's streams `[B, S, hc_mult, D]` inside a block, and under Single-Pass
    the fp32 `pre` the next site collapses them by. `written` is a gated
    attention's write `(output, injection)` the feed-forward's site adds in its
    norm (`GatedResidual`'s `branch`), not yet in `streams`."""

    streams: jax.Array
    pre: jax.Array | None
    written: tuple[jax.Array, jax.Array] | None = None


class _Depth(NamedTuple):
    """Kimi K3's depth state inside a block: the block slots `[B, S, blocks, D]`,
    the partial sum `[B, S, D]` and how many slots are finished; and the query
    site's read where the feed-forward reads it (`ResidualSite.query_fed`).

    `finished` is a Python int, static per layer (`ResidualSite.finished`), so
    a `_Depth` lives only inside one block's forward and never crosses a jax
    transform, where it would become a traced leaf."""

    blocks: jax.Array
    partial: jax.Array
    finished: int
    query: jax.Array | None = None


_BlockState = _Plain | _Streams | _Depth


class DecoderBlock(nn.Module):
    """Pre-norm decoder block: a token mixer, then a feed-forward, each added to the residual.

    `mixer` and `feedforward` are factories that take only a name. The mixer
    becomes self_attn, called (x, call) with one `MixerCall`, its tokens'
    places and documents the call metadata's `Coordinates`. The
    feed-forward becomes mlp and takes the normalized
    states, plus the token ids on a `hash_routed` block. A `feedforward` of
    None gives Mamba-2's block, which has the mixer alone. `wiring` places the
    norms (`BlockWiring`).

    The `kv_store` call argument passes one dict down the stack for
    KV-sharing mixers. `per_layer_input` is the layer's slice of
    `LayerInputs`: its per-layer residual signal and, on a `routed` block, the
    replayed experts (`dew.nn.protocols.Routes`).

    The residual takes one of four forms:

    - the plain stream;
    - `altup`, Gemma 3n's `[num_inputs, B, S, D]` copies. The block predicts
      them, runs on the active copy and corrects them, then adds the
      per-layer residual to the copies past the first;
    - `hyper_connections`, mHC's `[B, S, hc_mult, D]` streams with
      Sinkhorn-mixed residuals, passed as `Carried(streams, pre)` under
      Single-Pass;
    - `residual_site`, Kimi K3's `[B, S, blocks + 1, D]` depth state.

    `laurel_rank` adds LAuReL over the attention's normed input; the sum with
    the attention residual is divided by sqrt(2).

    `engram` first writes the layer's n-gram lookup into the streams, reading
    the metadata's `engram_ids` at `engram_index`. `cross` is the layer's gated
    cross-attention factory (`dew.nn.cross_attention`): its block reads the
    metadata's `context` and joins the residual, in its form, before the mixer
    reads it. A DSpark target layer
    (`prediction_target`) sows the mean of the streams its attention reads, or
    of those it hands on when `prediction_site` is 'output', as
    `prediction_inputs/draft_context`; under 'visits' a block drafter's target
    layer (`dew.nn.block_draft`) appends the residual it receives at each of its
    runs, a looped layer's once a pass (`prediction_inputs/visits`): the mean of
    its streams, or under depth residuals the partial block it is handed.
    """
    # Upstream references. Mamba-2's mixer-only block: modeling_mamba2.py:608-632.
    # AltUp: Gemma3nTextDecoderLayer.forward. mHC's residuals:
    # modeling_glm5_next.py:1293-1327. Engram's write: V4.1 inference/model.py:1261-1263.
    mixer: Callable[..., nn.Module]
    feedforward: Callable[..., nn.Module] | None
    emb_features: int
    wiring: BlockWiring
    norm_eps: float | None = 1e-5
    """None: each RMS norm's input dtype's (`RMSNorm.epsilon`)."""
    norm_type: Literal['rms', 'layer'] = 'rms'
    norm_bias: bool = False
    norms: Mapping[str, NormSpec] | None = None
    scale_offset: bool = False
    scale_after_cast: bool = False
    per_layer_input_dim: int = 0
    # modeling_gemma4.py, Gemma4TextDecoderLayer.
    gate_activation: GatedActivation = 'swiglu'
    """The activation of the per-layer residual's gated product. Gemma 3n/4 use
    the feed-forward's activation here too."""
    parallel: Callable[..., nn.Module] | None = None
    """A branch summed with the feed-forward's output before its output norm,
    called with the residual and that output (Gemma 4's routed experts)."""
    altup: AltUp | None = None  # Gemma 3n's stack of residual copies
    laurel_rank: int | None = None  # Gemma 3n's learned augmented residual
    hyper_connections: HyperConnections | None = None  # mHC's stack of residual streams
    streams_at_ends: tuple[bool, bool] = (False, False)
    """Whether the block enters the streams from the plain residual it receives (copies of it) and
    whether it leaves them collapsed by their mean, the ends of streams over a range of layers
    (`HyperConnections.hc_layers`, `LayerSpec.streams`)."""
    hash_routed: bool = False  # the feed-forward routes by the token ids the metadata carries
    residual_multiplier: float = 1.0  # each sublayer's output scaled before it joins the residual
    residual_site: ResidualSite | None = None  # Kimi K3's place in the depth mixture
    depth_sites: bool = False  # each mixer input site its own depth query and norm (`LayerKind`)
    mixer_conv: int | None = None  # taps of a short convolution over its mixer's output
    feedforward_conv: int | None = None  # taps of a short convolution over its feed-forward output
    cross_pass: CrossPass | None = None
    """The messages a looped pass merges into the block's sublayer inputs (`Loop.messages`): a merge for
    each of its mixer's input sites and its feed-forward's (`CrossPassMerge`), which a call reads given the
    bank the pass before left (`prior_bank`); None for a block outside such a loop."""
    differential: bool = False
    """Whether the block is in a looped block whose later passes difference their attention against the
    stream before their reads (`ResidualReads.differential_attention`): where its mixer differences
    (`ReadsReference`), it holds each token's and head's strength `λ` of the difference, a sigmoid of the
    stream's normalized rows (`differential_strength`, `differential_bias`), which a call reads given the
    layer's read (`PassRead`)."""
    routed: bool = False  # the feed-forward, or the parallel branch, routes over experts
    media_routed: bool = False  # the feed-forward routes a media span by its own bias
    engram: Engram | None = None
    engram_index: int | None = None
    cross: Callable[..., nn.Module] | None = None  # the layer's GatedCrossAttention factory
    prediction_target: bool = False  # records its streams' mean for DSpark or a block drafter
    prediction_site: Literal['input', 'output', 'visits'] = 'input'  # where `prediction_target` records
    attention_norm: bool = True  # False: the attention reads its input unnormed (ModernBERT's first block)
    dropout_rate: float = 0.0
    remat: RematPolicy | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Compose the declared mixer and MLPs, independent of remat and storage."""
        count = self._submodule_flops(lengths, counted_flops)
        if self.altup is not None:
            count += AltUpLayer(self.altup, self.emb_features, parent=None).mixing_flops(lengths)
        if self.hyper_connections is not None and not self.hyper_connections.gated:
            site = HyperConnection(self.hyper_connections, self.emb_features, parent=None)
            count += (1 + (self.feedforward is not None)) * site.mixing_flops(lengths)
        if self.residual_site is not None:
            count += DepthAttention(self.emb_features, rectified=self.residual_site.rectified,
                                    parent=None).value_flops(lengths, self.residual_sources)
        return count

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """The same submodules' learned matrices, as PEFT's frozen base work."""
        return self._submodule_flops(lengths, parameter_flops)

    @property
    def residual_sources(self) -> int:
        """The sources the layer's depth reads mix, summed over its reads: its attention's, once a site
        under `depth_sites`, unless it takes the partial as it is, and its feed-forward's own unless the
        feed-forward reads the query's read (`ResidualSite.query_fed`)."""
        site = self.residual_site
        if site is None:
            return 0
        mixer = self.mixer(parent=None) if self.depth_sites else None
        reads = len(mixer.input_sites) if isinstance(mixer, InputSites) else 1
        attention = 0 if site.reads_alone() else reads * site.attention_sources
        return attention + (site.feedforward_sources if self.feedforward is not None
                            and not site.query_fed else 0)

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """The block's own per-layer residual maps; its sublayers own theirs."""
        return {} if not self.per_layer_input_dim else {
            'per_layer_input_gate': (self.emb_features, self.per_layer_input_dim),
            'per_layer_projection': (self.per_layer_input_dim, self.emb_features)}

    @nn.nowrap
    def _built_norms(self) -> tuple[str, ...]:
        """The norms the block builds, which its setup and its count of their gates share: the mixer's
        where its wiring norms the stream and the layer norms its attention's input, the feed-forward's
        where it has one that no norm shared with the mixer reads, the sublayers' outputs' where its
        wiring norms them, and the per-layer input's where it reads one."""
        normed = self.wiring.pre_norms or self.wiring.residual_norms
        return tuple(site for site, built in (
            (NormSite.INPUT, normed and self.attention_norm),
            (NormSite.POST_ATTENTION, normed and self.feedforward is not None
             and not self.wiring.shared_parallel_norm),
            (NormSite.ATTENTION_OUTPUT, self.wiring.output_norms),
            (NormSite.MLP_OUTPUT, self.wiring.output_norms and self.feedforward is not None),
            (NormSite.PER_LAYER_INPUT, bool(self.per_layer_input_dim))) if built)

    @nn.nowrap
    def _submodule_flops(self, lengths, counter) -> float:
        count = counter(self.mixer(parent=None), lengths)
        for factory in (self.feedforward, self.parallel):
            if factory is not None:
                count += counter(factory(parent=None), lengths)
        count += sum(projection_flops(lengths, *shape) for shape in self.projections().values())
        count += gate_flops(self.norms, self._built_norms(), self.emb_features, lengths, routed=self.routed)
        if self.depth_sites and self.residual_site is not None and NormSite.INPUT in self._built_norms():
            # Each mixer site past the first norms its own read as the input norm does, its gate among it.
            mixer = self.mixer(parent=None)
            later = len(mixer.input_sites) - 1 if isinstance(mixer, InputSites) else 0
            count += later * gate_flops(self.norms, (NormSite.INPUT,), self.emb_features, lengths,
                                        routed=self.routed)
        if self.laurel_rank is not None:
            count += LaurelBlock(self.emb_features, self.laurel_rank, parent=None).model_flops(lengths)
        if self.altup is not None:
            count += AltUpLayer(self.altup, self.emb_features, parent=None).parameter_flops(lengths)
        if self.hyper_connections is not None:
            if self.engram is not None:
                count += self.engram.flops(lengths, self.emb_features, self.hyper_connections.hc_mult,
                                            parameters=counter is parameter_flops)
            site = (GatedResidual if self.hyper_connections.gated else HyperConnection)(
                self.hyper_connections, self.emb_features, parent=None)
            count += (1 + (self.feedforward is not None)) * site.parameter_flops(lengths)
            if self._leaving_head:
                count += counter(stream_head(self.hyper_connections, self.emb_features,
                                             self._stated_eps("mHC's collapse head"), parent=None), lengths)
        if self.residual_site is not None:
            count += DepthAttention(self.emb_features, parent=None).depth_parameter_flops(
                lengths, self.residual_sources)
        return count

    @nn.nowrap
    def message_flops(self, lengths, blocks: int, *, trained: bool) -> float:
        """Its work in a looped pass that reads a bank of `blocks` summaries (`cross_pass`): a merge at each
        of its mixer's input sites and its feed-forward's (`CrossPass.merge_flops`), and its input
        norm run again at each site past the first and at a shared parallel norm's feed-forward, each
        normed apart (`trained` counting learned matrices' work alone)."""
        spec = self.cross_pass
        if spec is None:
            return 0.0
        mixer = self.mixer(parent=None)
        sites = len(mixer.input_sites) if isinstance(mixer, InputSites) else 1
        merges = sites + int(self.feedforward is not None)
        count = merges * spec.merge_flops(lengths, self.emb_features, blocks, trained=trained)
        if NormSite.INPUT in self._built_norms():
            reruns = sites - 1 + int(self.feedforward is not None and self.wiring.shared_parallel_norm)
            count += reruns * gate_flops(self.norms, (NormSite.INPUT,), self.emb_features, lengths,
                                         routed=self.routed)
        return count

    @nn.nowrap
    def _stream_sites(self, spec: HyperConnections):
        """The attention's and the MLP's sites over the streams, set up under `attn_hc` and `ffn_hc`:
        mHC's (`HyperConnection`), or Qwen4-Exp's gated ones (`GatedResidual`)."""
        if (self.wiring.pre_norms == spec.gated or self.wiring.output_norms or self.wiring.layer_scalar
                or self.parallel is not None or self.altup is not None
                or self.laurel_rank is not None or self.per_layer_input_dim
                or self.residual_multiplier != 1.0):
            raise ValueError(
                "hyper_connections runs the mHC block, a plain pre-norm block whose "
                "residual is the stream stack, or Qwen4-Exp's gated one, which norms in its read "
                "and takes no pre norms: no output norms, layer scalar, parallel branch, altup, "
                "laurel, per-layer inputs or residual multiplier")
        sites = {'spec': spec, 'emb_features': self.emb_features, 'norm_eps': self.norm_eps}
        if spec.gated:
            gated = functools.partial(GatedResidual, **sites, dtype=self.dtype, precision=self.precision)
            self.attn_gated, self.ffn_gated = gated(name='attn_hc'), gated(name='ffn_hc')
        else:
            self.attn_hc = HyperConnection(**sites, name='attn_hc')
            self.ffn_hc = HyperConnection(**sites, name='ffn_hc')
        if self._leaving_head:
            # The range's last layer collapses the streams by the head the stack's end would.
            self.hc_head = stream_head(spec, self.emb_features, self._stated_eps("mHC's collapse head"),
                                       dtype=self.dtype, precision=self.precision, name='hc_head')

    @property
    def _leaving_head(self) -> bool:
        """Whether the block leaves the streams by a learned head (`HyperConnections.head`, V4's or
        Qwen4-Exp's), which it holds as `hc_head`."""
        spec = self.hyper_connections
        return spec is not None and self.streams_at_ends[1] and spec.head in ('weighted', 'gated')

    def _stated_eps(self, where: str) -> float:
        """The block's epsilon for a part of it that states one (`where`, the attention residuals'
        unweighted RMS norm, which takes no epsilon of its input's): the block's norms of None take each
        input's dtype's (`RMSNorm.epsilon`)."""
        if self.norm_eps is None:
            raise ValueError(f"{where} states its epsilon; a block whose norms take their input's (norm_eps "
                             "None) runs none")
        return self.norm_eps

    def setup(self):
        projections = self.projections()
        # A stream summing in fp32 with no compute dtype is read in each norm's weight's dtype
        # (`BlockWiring.residual_in_fp32`).
        norm = decoder_norm(
            self.norm_type, epsilon=self.norm_eps, bias=self.norm_bias,
            scale_offset=self.scale_offset, scale_after_cast=self.scale_after_cast,
            dtype=self.dtype, precision=self.precision, specs=self.norms, routed=self.routed,
            weight_dtype_reads=self.wiring.residual_in_fp32 and self.dtype is None)
        if self.wiring.parallel_residual and (
                not self.wiring.pre_norms or self.wiring.output_norms
                or self.feedforward is None or self.hyper_connections is not None
                or self.altup is not None or self.residual_site is not None
                or self.laurel_rank is not None or self.parallel is not None):
            raise ValueError('parallel_residual requires a plain pre-norm attention and feed-forward block')
        built = self._built_norms()
        if NormSite.INPUT in built:
            self.input_layernorm = norm(name=NormSite.INPUT)
        self.self_attn = self.mixer(name='self_attn')
        if NormSite.POST_ATTENTION in built:
            self.post_attention_layernorm = norm(name=NormSite.POST_ATTENTION)
        if self.wiring.residual_norms and (self.hyper_connections is not None or self.altup is not None
                                           or self.residual_site is not None or self.laurel_rank is not None
                                           or self.parallel is not None or not self.attention_norm):
            raise ValueError("a post-LN block norms the plain stream: it takes no hyper-connections, AltUp, "
                             "depth residuals, LAuReL or parallel experts")
        if ((self.wiring.normed_residual or self.wiring.stream_multiplier != 1.0)
                and (self.hyper_connections is not None or self.altup is not None
                     or self.residual_site is not None or self.laurel_rank is not None
                     or self.parallel is not None or not self.attention_norm or self.cross is not None)):
            raise ValueError("normed_residual and stream_multiplier join the plain stream: they take no "
                             "hyper-connections, AltUp, depth residuals, LAuReL, parallel experts, "
                             "cross-attention or an unnormed attention")
        if NormSite.ATTENTION_OUTPUT in built:
            self.attention_output_norm = norm(name=NormSite.ATTENTION_OUTPUT)
        if NormSite.MLP_OUTPUT in built:
            self.mlp_output_norm = norm(name=NormSite.MLP_OUTPUT)
        if self.feedforward is not None:
            self.mlp = self.feedforward(name='mlp')
        elif self.parallel is not None or self.laurel_rank is not None:
            raise ValueError(
                "a block without a feed-forward has no branch for a parallel "
                "routed one to sum with and no LAuReL residual to average")
        if self.parallel is not None:
            self.moe = self.parallel(name='moe')
        if self.wiring.ngpt is not None:
            self._ngpt_rates(self.wiring.ngpt)
        self._residual_scales()
        if self.per_layer_input_dim:
            dense = functools.partial(
                Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                dot_general=float32_dot_general)
            self.per_layer_input_gate = dense(projections['per_layer_input_gate'][1],
                                              name='per_layer_input_gate', kernel_axes=('embed', 'mlp'))
            self.per_layer_projection = dense(projections['per_layer_projection'][1],
                                              name='per_layer_projection', kernel_axes=('mlp', 'embed'))
            self.post_per_layer_input_norm = norm(name=NormSite.PER_LAYER_INPUT)  # in `_built_norms`
        if self.altup is not None:
            if not self.wiring.pre_norms or self.parallel is not None or self.wiring.layer_scalar:
                raise ValueError(
                    "altup runs Gemma 3n's block, which has its pre-norms and "
                    "neither a parallel branch nor a layer scalar")
            self.altup_layer = AltUpLayer(
                spec=self.altup, emb_features=self.emb_features, norm_eps=self.norm_eps,
                dtype=self.dtype, precision=self.precision, name='altup')
        if self.laurel_rank is not None:
            if self.laurel_rank < 1 or not self.wiring.pre_norms:
                raise ValueError(
                    f"laurel_rank is the width of the learned augmented residual "
                    f"over the attention's normed input, got {self.laurel_rank} "
                f"with {self.wiring}")
            self.laurel = LaurelBlock(
                rank=self.laurel_rank, emb_features=self.emb_features,
                norm_eps=self.norm_eps, dtype=self.dtype, precision=self.precision,
                name='laurel')
        if self.hyper_connections is not None:
            self._stream_sites(self.hyper_connections)
        if self.residual_site is not None:
            self._depth_reads(self.residual_site, norm)
        if self.engram is not None:
            if self.hyper_connections is None or self.engram_index is None:
                raise ValueError("an engram lookup gates into mHC's residual streams and reads "
                                 "one engram layer's bucket ids, so it needs both")
            self.engram_layer = self.engram.layer(
                self.engram_index, hc_mult=self.hyper_connections.hc_mult, emb_features=self.emb_features,
                norm_eps=self.norm_eps, dtype=self.dtype, precision=self.precision, name='engram')
        if self.cross is not None:
            self.cross_attention = self.cross(name=CROSS_ATTENTION)
        self.dropout = Dropout(rate=self.dropout_rate)
        if self.cross_pass is not None:
            self.cross_pass_merges = self._cross_pass_merges(self.cross_pass)
        if self.differential and isinstance(mixer := self.self_attn, ReadsReference):
            # λ = sigmoid(W · RMSNorm(h) + b) a token and head, W drawn at zero and b at λ₀'s logit.
            self.differential_strength = self.param(
                'differential_strength', declared(nn.initializers.zeros, ('embed', 'heads')),
                (self.emb_features, mixer.reference_heads), jnp.float32)
            self.differential_bias = self.param(
                'differential_bias', nn.initializers.constant(_STRENGTH_START), (mixer.reference_heads,),
                jnp.float32)
        self._output_convs()

    @nn.nowrap
    def _references(self) -> bool:
        """Whether a later pass differences its mixer's attention against the stream before the layer's read
        (`differential`, `ReadsReference`): a linear attention's block in a hybrid's loop reads none."""
        return self.differential and isinstance(self.self_attn, ReadsReference)

    def _reference(self, passed: PassRead | None, read) -> Reference | None:
        """What a later pass's differential attention reads beside its own input (`Reference`): the stream
        before the layer's read (`PassRead.stream` of the stream `read`), normed as the mixer's input is, and
        each token's and head's strength `λ = sigmoid(W · RMSNorm(h) + b)` less its drawn start's rounding
        off `λ₀` (`REFERENCE_START`), so a pass whose reads depart from nothing is its own exactly; None where
        the call or its mixer reads none."""
        if passed is None or not passed.differential or not self._references():
            return None
        stream = passed.stream(read)
        wide = at_least_fp32(stream.dtype)
        stream_wide = stream.astype(wide)
        inverse = rms_statistics(stream_wide, self._stated_eps('a differential attention'))[1]
        logits = (float32_matmul(stream_wide, self.differential_strength.astype(wide)) * inverse
                  + self.differential_bias.astype(wide))
        start = logistic(jnp.asarray(_STRENGTH_START, wide)) - jnp.asarray(REFERENCE_START, wide)
        return Reference(self._attention_input(stream), logistic(logits) - start)

    def _output_convs(self):
        """Its short convolutions over its mixer's and feed-forward's outputs on the residual's width
        (`LayerKind.mixer_conv`, `feedforward_conv`), each its own decode history."""
        if self.mixer_conv is not None:
            self.attn_conv = ShortConvSite(self.emb_features, self.mixer_conv, dtype=self.dtype,
                                           name='attn_conv')
        if self.feedforward_conv is not None:
            if self.feedforward is None:
                raise ValueError("a feed-forward's convolution convolves its output: the layer has none")
            self.mlp_conv = ShortConvSite(self.emb_features, self.feedforward_conv, dtype=self.dtype,
                                          name='mlp_conv')

    def _depth_reads(self, residual_site: ResidualSite, norm: Callable[..., DecoderNorm]):
        """The layer's depth mixtures over Kimi K3's blocks (`residual_site`): its attention's, each of its
        mixer's input sites' under `depth_sites` with its own norm, and its feed-forward's."""
        if (not self.wiring.pre_norms or self.wiring.output_norms or self.wiring.layer_scalar
                or self.parallel is not None or self.altup is not None
                or self.laurel_rank is not None or self.per_layer_input_dim
                or self.hyper_connections is not None or self.residual_multiplier != 1.0):
            raise ValueError(
                "attention residuals run Kimi K3's block, a plain pre-norm block whose "
                "residual is the depth mixture: no output norms, layer scalar, parallel "
                "branch, altup, laurel, per-layer inputs, hyper-connections or residual multiplier")
        eps = zero_read_eps(self._stated_eps('attention residuals'), reads_zeros=residual_site.windowed)
        site = functools.partial(DepthAttention, emb_features=self.emb_features, norm_eps=eps,
                                 normalize_values=residual_site.normalize_values,
                                 scaled=residual_site.scaled, gained=residual_site.gained,
                                 rectified=residual_site.rectified)
        self.attention_res = site(name='attention_res', sources=residual_site.attention_sources)
        if self.depth_sites:
            # The first site's query and norm the layer's own (`attention_res`, `input_layernorm`).
            later = self._mixer_sites()[1:]
            self.site_reads = {name: site(name=f'attention_res_{name}',
                                          sources=residual_site.attention_sources) for name in later}
            # Each a norm as the layer's input norm is (its spec, its gate), under a name of its own.
            self.site_norms = {name: norm(name=f'{NormSite.INPUT}_{name}', spec_of=NormSite.INPUT)
                               for name in later}
        if self.feedforward is not None and not residual_site.query_fed:
            self.mlp_res = site(name='mlp_res', sources=residual_site.feedforward_sources)

    @nn.nowrap
    def _cross_pass_merges(self, spec: CrossPass) -> dict[str, CrossPassMerge]:
        """A message merge for each of its mixer's input sites and its feed-forward's (`cross_pass`), on the
        one residual stream its model's checks hold it to (`decoder_fields._messaged_blocks`)."""
        eps = spec.norm_eps if spec.norm_eps is not None else self._stated_eps('cross-pass messages')
        return {site: CrossPassMerge(spec, self.emb_features, eps, name=f'{MERGE_PREFIX}{site}')
                for site in (*self._mixer_sites(), *(('mlp',) if self.feedforward is not None else ()))}

    @nn.nowrap
    def _mixer_sites(self) -> tuple[str, ...]:
        """The sites its mixer reads its input at (`InputSites`), one where it declares none."""
        return self.self_attn.input_sites if isinstance(self.self_attn, InputSites) else ('mixer',)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """The packed groups its mixer and its feed-forward declare (`ProjectionSites`). A mixer whose
        sites read inputs of their own, in a looped pass (`cross_pass`) or each from the depth state
        (`depth_sites`), declares its group only where its tree holds it packed already, so a server packs
        none anew (each site reads its members' columns, `joined.members_apart`) and a packed tree still
        unpacks and reloads."""
        mixer = declared_groups(self.self_attn)
        if (self.cross_pass is not None or self.depth_sites) and len(self._mixer_sites()) > 1:
            held = self.self_attn.variables.get('params', {})
            mixer = tuple(group for group in mixer if group.packed in held)
        other = []
        if self.feedforward is not None:
            other.append(self.mlp)
        if self.hyper_connections is not None and self.hyper_connections.gated:
            other.extend((self.attn_gated, self.ffn_gated))
        if self.engram is not None:
            other.append(self.engram_layer)
        return (*mixer, *declared_groups(*other))

    @nn.nowrap
    def later_cache_spec(self, rows: int) -> CacheSpec:
        """The layer's decode cache in a loop's later pass: its mixer's there (`kv_rings.later_cache_of`)."""
        return self.cache_spec(rows, later=True)

    @nn.nowrap
    def cache_spec(self, rows: int, *, later: bool = False) -> CacheSpec:
        """The layer's decode cache for `rows` rows, each holder's under its name (`cache_of`): its
        mixer's (in a loop's `later` pass, `later_cache_of`'s), its engram's convolution's and its
        cross-attention's, a holder that keeps none left out."""
        holders = {'self_attn': self.self_attn,
                   **({'engram': self.engram_layer} if self.engram is not None else {}),
                   **({CROSS_ATTENTION: self.cross_attention} if self.cross is not None else {}),
                   **({'attn_conv': self.attn_conv} if self.mixer_conv is not None else {}),
                   **({'mlp_conv': self.mlp_conv} if self.feedforward_conv is not None else {})}
        held = {name: (later_cache_of if later and name == 'self_attn' else cache_of)(holder, rows)
                for name, holder in holders.items()}
        return {name: spec for name, spec in held.items() if spec}

    @overload
    def __call__(self, x: jax.Array, train: bool = False, decode: bool = False, kv_store=None,
                 per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: Literal[False] = False) -> jax.Array: ...

    @overload
    def __call__(self, x: jax.Array, train: bool = False, decode: bool = False, kv_store=None,
                 per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: bool) -> jax.Array | DeferredWrite: ...

    @overload
    def __call__(self, x: Carried, train: bool = False, decode: bool = False, kv_store=None,
                 per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: bool = False) -> Carried: ...

    @overload
    def __call__(self, x: DeferredWrite, train: bool = False, decode: bool = False, kv_store=None,
                 per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: Literal[False] = False) -> jax.Array: ...

    @overload
    def __call__(self, x: DeferredWrite, train: bool = False, decode: bool = False, kv_store=None,
                 per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: bool) -> jax.Array | DeferredWrite: ...

    @nn.nowrap
    def defers_gated_write(self) -> bool:
        """Whether this block can leave its FFN gated write deferred (`DeferredWrite`) for the next site."""
        return (self.hyper_connections is not None and self.hyper_connections.gated
                and self.feedforward is not None and not self.streams_at_ends[1]
                and not (self.prediction_target and self.prediction_site == 'output')
                and not self.wiring.parallel_residual and not self.is_initializing()
                and not observed(self) and not intercepting(self))

    @nn.nowrap
    def accepts_deferred_write(self) -> bool:
        """Whether this block consumes a `DeferredWrite` directly in its attention `RMSNorm.seam`."""
        return (self.hyper_connections is not None and self.hyper_connections.gated
                and not self.streams_at_ends[0] and self.engram is None and self.cross is None
                and not (self.prediction_target and self.prediction_site in ('input', 'visits'))
                and self.cross_pass is None)

    @nn.nowrap
    def defers_scanned_carry(self, x) -> bool:
        """Whether a scanned run of this block can carry `DeferredWrite` across iterations from `x`."""
        return (self.defers_gated_write() and self.accepts_deferred_write()
                and (isinstance(x, DeferredWrite)
                     or (isinstance(x, jax.Array)
                         and (self.dtype is None or jnp.dtype(self.dtype) == x.dtype)
                         and self.wiring.branch_scale is None)))

    def __call__(self, x: jax.Array | Carried | DeferredWrite, train: bool = False, decode: bool = False,
                 kv_store=None, per_layer_input=None, attention_metadata=None,
                 prediction_phase: PredictionPhase = "ordinary", prior_bank=None,
                 *, defer_write: bool = False) -> jax.Array | Carried | DeferredWrite:
        """The residual the next block reads, in the form `x` came in: an array (the plain stream,
        AltUp's copies, mHC's streams, the depth state), or single-pass mHC's `Carried`. `prior_bank` is
        the bank of block summaries the looped pass before left (`cross_pass`), None in a first pass."""
        # Under the scope its rung's values are told by (`RUNG_SCOPE`), whichever rung it runs at; in a
        # spanned run whose reverse recomputes it, outside its checkpoint where its policy says so
        # (`spanned_local`), as the rung computes, in its forward and its reverse's replay of it alike, an
        # offloading rung's host placement the span's own (`spanned.recomputed_pass` offloads its endpoints,
        # `SPANNED_ENDPOINTS`): a checkpoint of its own there would recompute in the replay what the replay
        # recomputes (row 19293).
        policy = self.remat
        spanned = policy is not None and policy.spanned_local and _SPAN_FORWARD.get()
        retained = () if policy is None or decode else (*policy.save, *policy.offload)
        offloaded = () if policy is None or decode else policy.offload
        # Ordinary training already saves the down projection's input. Its producer
        # can return that product directly instead of launching a separate activation.
        if policy is None and train and not decode and not self.is_initializing():
            # Recipe-owned MLPs quantize the down input inside their own chain.
            recipe = recipe_role()
            if recipe is None or "mlp" not in recipe[0].roles:
                retained = (Residual.GATED_PRODUCT,)
        remat = (None if policy is None or policy.recompute or spanned or self.is_initializing() or decode
                 else policy)
        defer = defer_write and self.defers_gated_write()
        with (recomputing(recomputed_inside(policy), retained=retained, offloaded=offloaded),
              jax.named_scope(RUNG_SCOPE)):
            if remat is None:
                return self._forward(x, train, decode, kv_store, per_layer_input, attention_metadata,
                                     prediction_phase, prior_bank, defer_write=defer)
            return self._rematted(remat, x, train, kv_store, per_layer_input, attention_metadata,
                                  prediction_phase, prior_bank, defer_write=defer)

    def _rematted(self, remat: RematPolicy, x, train: bool, kv_store, per_layer_input, attention_metadata,
                  prediction_phase: PredictionPhase, prior_bank=None, *, defer_write: bool = False):
        """`__call__` under a rung that keeps named residuals (`RematPolicy.save`, `offload`): the block's
        forward recomputed in its backward but for those."""

        def run(module, x, kv_store, per_layer_input, attention_metadata, prior_bank):
            # Providers write K/V into a dict; scanned consumers only read it.
            # Return writes explicitly, keeping consumer values out of the
            # scan result so its tracers cannot replace the outer store.
            store = None if kv_store is None else dict(kv_store)
            out = module._forward(
                x, train, decode=False, kv_store=store, per_layer_input=per_layer_input,
                attention_metadata=attention_metadata, prediction_phase=prediction_phase,
                prior_bank=prior_bank, defer_write=defer_write)
            changed = {} if kv_store is None or store is None else {
                name: value for name, value in store.items()
                if value is not kv_store.get(name)}
            return out, changed
        # Unlike DiT remat_block, this boundary returns the sharing store.
        # The policy decides which named residuals the backward pass reads
        # back instead of recomputing; train stays a static closure value and
        # Linen lifts variables and RNGs with the call. Inside a scanned run's
        # separate forward and backward scans (`scanned_remat`), XLA cannot CSE
        # across the two loops, so `prevent_cse=False` drops the barriers that
        # otherwise hold extra temporaries in the scan body.
        out, store = nn.remat(run, policy=remat.checkpoint_policy(),
                              prevent_cse=not _SCANNED_REMAT.get())(
            self, x, kv_store, per_layer_input, attention_metadata, prior_bank)
        if kv_store is not None:
            kv_store.update(store)
        return out

    def _forward(
        self,
        x,
        train: bool,
        decode: bool,
        kv_store,
        per_layer_input,
        attention_metadata,
        prediction_phase: PredictionPhase = "ordinary",
        prior_bank=None,
        *,
        defer_write: bool = False,
    ):
        """The block's one forward over whichever residual form it runs.

        `_enter` turns the received residual into the form's state, each sublayer
        `_read`s its input and `_write`s its output back, and `_leave` hands the
        next block its residual; the sublayers, norms and branches are the same for
        every form. Given `prior_bank` (`cross_pass`), each sublayer's input at each of its sites merges
        the bank in before its norm (`CrossPassMerge`), the stream itself left as it is.
        """
        state = self._enter(x, train, attention_metadata, decode)
        if self.cross is not None:
            held = AttentionMetadata() if attention_metadata is None else attention_metadata
            state = self._crossed(state, held.context, decode, train, held.progress,
                                  CrossContext.queries_of(held.coordinates))
        state, taken, site, prenormed_read = self._site_read(state, "attention")
        # Each mixer site's own depth read under `depth_sites`, the first site's the layer's read.
        sites = self._mixer_sites()
        site_reads = taken if isinstance(taken, dict) else None
        read = taken[sites[0]] if isinstance(taken, dict) else taken
        passed = self._pass_read(prior_bank, state)
        bank = prior_bank if self.cross_pass is not None and passed is None else None
        if self.cross_pass is not None and bank is None and self.is_initializing():
            # A first pass reads no bank; its merges' parameters are declared all the same, so a decoder
            # initialized at one pass resumes at more.
            for merge in self.cross_pass_merges.values():
                merge.declare()
        site_inputs = messages = None
        if bank is not None:
            # Each site's input its own merge of the bank, normed as the block norms its attention's input;
            # a seam norm's fused stream would norm the stream, which no merge reads.
            # The sites' merges read the bank once together (`merged_sites`), where a server packed them the
            # feed-forward's with them (`served_messages`).
            reads = read if site_reads is None else tuple(site_reads[name] for name in sites)
            messages = served_messages(tuple(self.cross_pass_merges.values()), bank,
                                       jax.tree.leaves(reads)[0].dtype)
            merged = merged_sites(tuple(self.cross_pass_merges[name] for name in sites), reads, bank,
                                  messages)
            normed, *rest = (self._site_input(name, each) for name, each in zip(sites, merged, strict=True))
            site_inputs = dict(zip(sites[1:], rest, strict=True)) or None
        elif site_reads is not None:
            normed, *rest = (self._site_input(name, site_reads[name]) for name in sites)
            site_inputs = dict(zip(sites[1:], rest, strict=True)) or None
        elif not (self.wiring.pre_norms and self.attention_norm):
            normed = read
        elif isinstance(state, _Plain) and isinstance(self.input_layernorm, SeamNorm):
            state, normed = self._stream_normed(self.input_layernorm, state, None)
        else:
            normed = self._attention_input(read) if prenormed_read is None else prenormed_read
        if self.wiring.normed_residual:
            state = state._replace(x=normed)
        mixer_routes, routes = self._routes(per_layer_input)
        mixed = self._mix(
            normed, decode, kv_store, attention_metadata, prediction_phase, train,
            mixer_routes, None if per_layer_input is None else per_layer_input.depth, site_inputs,
            self._reference(passed, read))
        if self.mixer_conv is not None:
            # On the residual's width past its projection, behind its own history (Inkling 2's `attn_sconv`).
            mixed = self.attn_conv(mixed, MixerCall(attention_metadata, decode))
        if self.wiring.output_norms:
            mixed = residual_normed(self.attention_output_norm, mixed)
        attention_branch = self._branch(mixed, train, "attention")
        # The MLP's merged input (`bank`) and a stream a feed-forward's read shifts are normed apart.
        joined = None if bank is not None or (passed is not None and passed.apart) else self._joined(state)
        if not (self.wiring.parallel_residual or joined):
            state = self._write(state, "attention", attention_branch, site)
        if self.laurel_rank is not None:
            # Only the plain form admits LAuReL (setup refuses the rest).
            assert isinstance(state, _Plain)
            state = state._replace(
                x=(state.x + self.laurel(normed)) * jnp.asarray(1 / math.sqrt(2), state.x.dtype)
            )
        if self.feedforward is not None:
            state, applied = _shifted_by(state, passed)
            if joined is not None:
                state, mlp_input = self._stream_normed(*joined, attention_branch)
                state, read, site = self._read(state, "mlp")
            else:
                state, read, site, prenormed_read = self._site_read(state, "mlp")
                # Only a mixer's sites read their own depth (`depth_sites`); the feed-forward reads one.
                assert not isinstance(read, dict), "a feed-forward reads one input"
                if bank is not None:
                    # The feed-forward's site (and a parallel branch's, which reads it unnormed).
                    read = self.cross_pass_merges['mlp'](read, bank, messages)
                if self.wiring.shared_parallel_norm:
                    # The attention's norm, of the feed-forward's own merged input where it has one.
                    mlp_input = normed if bank is None else self._attention_input(read)
                elif prenormed_read is not None or not self.wiring.pre_norms:
                    mlp_input = read if prenormed_read is None else prenormed_read
                else:
                    mlp_input = _read_prenormed(self.post_attention_layernorm, read)
                if self.wiring.normed_residual:
                    state = state._replace(x=mlp_input)
            hidden = self._feedforward(mlp_input, read, routes, train, attention_metadata, decode)
            mlp_branch = self._branch(hidden, train, "mlp")
            if self.wiring.parallel_residual:
                # GPT-NeoX adds the two branches first, then the residual;
                # both norms read the block's original stream.
                mlp_branch = mlp_branch + attention_branch
            state = self._write(state, "mlp", mlp_branch, site, defer=defer_write)
            state = _unshifted_by(state, applied)
        return self._leave(state, train, per_layer_input)

    def _crossed(self, state: _BlockState, context, decode: bool, train: bool,
                 progress: jax.Array | None, queries: jax.Array | None) -> _BlockState:
        """The state after the cross-attention block joins it: the plain stream (AltUp's active
        copy among them, nGPT's unit one), mHC's streams through their mean, or the depth
        state's partial block through the mixture the attention reads. `queries` are the call's
        tokens' documents (`CrossContext.queries_of`), which a cached call without its context reads the
        kept one's documents by."""
        # A block that reads through the layer's own attention is handed it, with the layer's attention
        # input from the states a sublayer reads (`LayerReads`).
        layer = {}
        if self.cross_attention.reads_layer:
            if not isinstance(self.self_attn, AttendsContext):
                raise ValueError(f"this layer's mixer ({type(self.self_attn).__name__}) has no attention of "
                                 "its own for its cross-attention block to read a context through")
            layer = {"layer": LayerReads(self._attention_input, self.self_attn, progress)}
        joined = functools.partial(self.cross_attention, decode=decode, train=train, queries=queries, **layer)

        def cross(*arguments, **options):
            # Its attention's projections are a mixer's, its feed-forward's a feed-forward's.
            with projection_role("mixer"):
                return joined(*arguments, **options)

        if isinstance(state, _Plain):
            return state._replace(x=constrain(cross(state.x, context), RESIDUAL))
        if isinstance(state, _Streams):
            streams = cross(state.streams, context, read=lambda streams: collapse_streams(streams, None))
            return state._replace(streams=constrain(streams, STREAMS))

        def mixture(partial):
            # As the layer's attention reads the state (`ResidualSite.reads_alone`).
            assert self.residual_site is not None
            if self.residual_site.reads_alone():
                return partial
            return self.attention_res(sources(state.blocks, state.finished, partial))
        return state._replace(partial=cross(state.partial, context, read=mixture))

    def _site_input(self, name: str, read: jax.Array) -> jax.Array:
        """Mixer input site `name`'s states from its `read`: through its own input norm where its depth
        read is its own (`depth_sites`, a site past the first), else as the layer's attention reads them."""
        if self.depth_sites and name in self.site_norms and self.wiring.pre_norms and self.attention_norm:
            return _read_prenormed(self.site_norms[name], read)
        return self._attention_input(read)

    def _attention_input(self, read: jax.Array) -> jax.Array:
        """The states a sublayer reads, `read`, as the layer's attention reads them: through its
        input norm where it pre-norms its attention (`prenormed`), else as they are."""
        if not (self.wiring.pre_norms and self.attention_norm):
            return read
        return _read_prenormed(self.input_layernorm, read)

    @nn.nowrap
    def _joined(self, state: _BlockState) -> tuple[SeamNorm, _Plain] | None:
        """The MLP's pre-norm and the plain stream, where that norm adds the
        attention branch to the stream itself (`_stream_normed`): no other
        sublayer reads the stream between the attention and the MLP."""
        if (self.feedforward is None or not self.wiring.pre_norms or self.laurel_rank is not None
                or self.wiring.parallel_residual or self.wiring.shared_parallel_norm
                or self.wiring.normed_residual or self.wiring.stream_multiplier != 1.0):
            return None
        norm = self.post_attention_layernorm
        return (norm, state) if isinstance(norm, SeamNorm) and isinstance(state, _Plain) else None

    def _stream_normed(self, norm: SeamNorm, state: _Plain, branch) -> tuple[_Plain, jax.Array]:
        """The plain stream plus `branch` (None for none) and its norm, as the
        state after the add and the normed input. The norm returns the stream
        it read and the block carries that one on, so the norm's kernel adds
        the branch in its forward and the stream's cotangent in its reverse;
        the values are `_write`'s and the norm's."""
        stream, normed = norm.seam(state.x, branch, axes=RESIDUAL)
        return state._replace(x=constrain(stream, RESIDUAL)), prenormed(normed)

    def _residual_scales(self):
        """Initialize the output scalar and the learned vectors on the two residual branches."""
        if self.wiring.layer_scalar == "frozen":
            self.output_scalar = self.variable(LAYER_SCALAR_COLLECTIONS["frozen"], "layer_scalar", jnp.ones,
                                               (1,), jnp.float32).value
        elif self.wiring.layer_scalar == "trainable":
            self.output_scalar = self.param("layer_scalar", nn.initializers.ones, (1,), jnp.float32)
        if self.wiring.branch_scale is not None:
            start = nn.initializers.constant(self.wiring.branch_scale)
            self.attention_scale = self.param("attention_scale", start, (self.emb_features,))
            if self.feedforward is not None:
                self.mlp_scale = self.param("mlp_scale", start, (self.emb_features,))

    def _branch(self, output, train: bool, site: Literal["attention", "mlp"]):
        """A sublayer's output as it joins the residual: times
        `residual_multiplier` (lm-engine's m_residual, GraniteMoeHybrid's
        residual_multiplier) in its own dtype, then dropped out."""
        if self.wiring.branch_scale is not None:
            output = output * (self.attention_scale if site == "attention" else self.mlp_scale)
        return self.dropout(scaled(output, self.residual_multiplier), deterministic=not train)

    def _enter(self, residual, train: bool, attention_metadata, decode: bool = False) -> _BlockState:
        """The residual the block received, as the state its sublayers read."""
        if self.hyper_connections is not None:
            written = None
            if isinstance(residual, DeferredWrite):
                if (self.streams_at_ends[0] or self.engram is not None or self.cross is not None
                        or (self.prediction_target and self.prediction_site in ('input', 'visits'))
                        or self.cross_pass is not None or not self.hyper_connections.gated):
                    residual = materialize_streams(residual)
                else:
                    residual, written = residual.streams, (residual.output, residual.injection)
            if self.streams_at_ends[0]:
                residual = enter_streams(residual, self.hyper_connections)
            streams, pre = carried_parts(residual, self.hyper_connections)
            if self.engram is not None:
                if attention_metadata is None or attention_metadata.engram_ids is None:
                    raise ValueError("an engram layer reads the bucket ids the model hashes into "
                                     "attention_metadata.engram_ids")
                # The lookup lands before anything reads the streams (V4.1 model.py:1261-1263), each
                # layer reading the call's rows as it masks them (`EngramLayer`, `PLELayer`).
                streams = self.engram_layer(streams, attention_metadata.engram_ids[:, :, self.engram_index],
                                            MixerCall(attention_metadata, decode))
            if self.prediction_site in ('input', 'visits'):
                # V4.1's DSpark reads each target layer's attention input,
                # after its engram (V4.1 inference/model.py:1264-1266).
                self._record_prediction(streams)
            return _Streams(constrain(streams, STREAMS), pre, written)
        if self.residual_site is not None:
            if self.prediction_site == 'visits':
                # The partial block the layer is handed, as Inkling 2's drafter reads a visit (vLLM's
                # Inkling2LoopModel.forward `stack[num_blocks]`, `dew.nn.block_draft`).
                self._record_prediction(residual[:, :, -1:])
            return _Depth(residual[:, :, :-1], residual[:, :, -1], self.residual_site.finished)
        predictions = None if self.altup is None else self.altup_layer.predict(residual, train=train)
        x = residual if self.altup is None or predictions is None else predictions[self.altup.active_idx]
        if self.prediction_site in ('input', 'visits'):
            self._record_prediction(x[:, :, None])
        # The residual stream sits where the batch does, before and after
        # each sublayer: fsdp gathers weights rather than sum partial
        # products, and a row-parallel projection's sum scatters back.
        return _Plain(constrain(x, RESIDUAL), predictions)

    def _pass_read(self, prior_bank, state: _BlockState) -> PassRead | None:
        """A residual-read loop's later pass's layer's read (`PassRead`) among the call's `prior_bank`: its
        feed-forward's read where its sublayers read apart (`ResidualReads.sublayers`), and the stream before
        its read, which its differential attention reads (`_reference`), each of the one residual stream
        (refused over a multi-stream residual), the first refused where the feed-forward reads no stream its
        mixer wrote (a parallel or normed residual)."""
        if not isinstance(prior_bank, PassRead):
            return None
        if not isinstance(state, _Plain) or (prior_bank.apart and (self.wiring.parallel_residual
                                                                   or self.wiring.normed_residual)):
            raise ValueError("a later pass's feed-forward read (ResidualReads.sublayers) and differential "
                             "attention (differential_attention) read the one residual stream, the first "
                             "past its mixer's write: no multi-stream, parallel or normed residual")
        return prior_bank

    def _stream_site(self, state: _Streams, site: Literal["attention", "mlp"]):
        """An mHC site's read of the streams, as `(state, by, mapping, mapped)`: the state it hands on, the
        weights it collapses the streams by, what `_write` needs (its `post` and `comb`) and the site
        itself."""
        spec = self.hyper_connections
        assert spec is not None
        mapped = self.attn_hc if site == "attention" else self.ffn_hc
        pre, post, comb = mapped.mapping(state.streams)
        # Under Single-Pass, a site collapses by the `pre` the site before
        # it computed and hands its own on (V4.1 inference/model.py:968-994).
        by = state.pre if spec.single_pass else pre
        return _Streams(state.streams, pre if spec.single_pass else None), by, (post, comb), mapped

    @nn.nowrap
    def _collapsing(self, site: Literal["attention", "mlp"]) -> CollapsingNorm | None:
        """The pre-norm the sublayer at `site` reads its mHC read through whole, where the read and its norm
        run as one pass over the streams (`_site_read`): a plain mHC site's (not gated, its read
        unscaled), no cross-pass bank merged into the read before its norm, and a norm that takes the
        streams (`CollapsingNorm`); None elsewhere."""
        spec = self.hyper_connections
        if (spec is None or spec.gated or spec.hc_pre_scale != 1.0 or self.cross_pass is not None
                or not self.wiring.pre_norms):
            return None
        norm = (self.input_layernorm if self.attention_norm else None) if site == "attention" else (
            self.post_attention_layernorm if not self.wiring.shared_parallel_norm else None)
        return norm if isinstance(norm, CollapsingNorm) else None

    def _site_read(self, state: _BlockState, site: Literal["attention", "mlp"]):
        """`_read` of the sublayer at `site` and its pre-norm's output, as `(state, input, mapping, normed)`:
        where its norm reads an mHC site's read whole (`_collapsing`), the read and its norm one fused pass
        over the streams, each stream read once (`CollapsingNorm.collapsed`), the normed rows named as a
        pre-norm's are (`prenormed`); elsewhere `_read`'s, `normed` None, which its caller norms."""
        norm = self._collapsing(site)
        if norm is None or not isinstance(state, _Streams):
            held, taken, mapping = self._read(state, site)
            return held, taken, mapping, None
        held, by, mapping, _ = self._stream_site(state, site)
        read, normed = norm.collapsed(state.streams, by, axes=RESIDUAL)
        return held, read, mapping, prenormed(normed)

    def _read(self, state: _BlockState, site: Literal["attention", "mlp"]):
        """What the sublayer at `site` reads, as `(state, input, mapping)`;
        `mapping` is what `_write` needs from the read (mHC's post and comb)."""
        if isinstance(state, _Plain):
            return state, state.x, None
        if isinstance(state, _Streams):
            spec = self.hyper_connections
            assert spec is not None
            if spec.gated:
                gated = self.attn_gated if site == "attention" else self.ffn_gated
                taken = gated(state.streams, None if state.written is None else Injected(*state.written))
                streams = constrain(taken.streams, STREAMS)
                return _Streams(streams, state.pre), taken.read, taken.injection
            held, by, mapping, mapped = self._stream_site(state, site)
            return held, mapped.read(by, state.streams), mapping
        site_spec = self.residual_site
        assert site_spec is not None
        if site == "mlp" and site_spec.query_fed:
            # DCA's feed-forward reads the query's read and the attention output it added (Fig. 4's `Add &
            # Norm`, its norm the block's own feed-forward input norm).
            assert state.query is not None
            return state, state.query + state.partial, None
        if site == "mlp":
            return state, self.mlp_res(sources(state.blocks, state.finished, state.partial)), None
        # The attention reads the mixture of the blocks finished before this
        # layer with the partial it received, or that partial alone before any
        # block is finished (KimiDecoderLayer._forward_attn_residual,
        # modeling_kimi_linear.py:973-1046).
        readers = {self._mixer_sites()[0]: self.attention_res,
                   **(self.site_reads if self.depth_sites else {})}
        if site_spec.reads_alone():
            if self.is_initializing():
                # Layer 0 carries the site like every layer and never reads it
                # (the reference skips it on an empty block list, :987-993); the
                # tree holds it so the checkpoint's tensors have a leaf.
                for reader in readers.values():
                    reader(state.partial[:, :, None])
            reads = dict.fromkeys(readers, state.partial)
        else:
            held = sources(state.blocks, state.finished, state.partial)
            reads = {name: reader(held) for name, reader in readers.items()}
        # Each site's read under `depth_sites` (Inkling 2's full layers), else the one every site takes.
        read = reads if self.depth_sites else next(iter(reads.values()))
        if site_spec.query_fed:
            state = state._replace(query=next(iter(reads.values())))
        if site_spec.opens:
            # A layer that opens a block closes the partial it received into
            # the next slot (or a window, `closed`), and its attention output starts the new partial.
            state = state._replace(blocks=closed(state.blocks, state.partial, site_spec),
                                   finished=state.finished + (not site_spec.windowed))
        return state, read, None

    def _ngpt_rates(self, ngpt: NGPT):
        """nGPT's per-feature step rates, one a sublayer, each stored from its initializer's scale
        (`NGPT.start`), so the step starts at `alpha`."""
        if (self.hyper_connections is not None or self.residual_site is not None or self.altup is not None
                or self.laurel_rank is not None or self.per_layer_input_dim or self.parallel is not None):
            raise ValueError("an nGPT block steps its one residual along the sphere: it takes no "
                             "hyper-connections, depth mixture, altup, laurel, per-layer inputs or "
                             "parallel branch")
        # nGPT's per-feature step rates live on the residual stream, as its norms' scales do.
        start = declared(nn.initializers.constant(ngpt.start), ("embed",))
        self.attn_alpha = self.param('attn_alpha', start, (self.emb_features,), jnp.float32)
        if self.feedforward is not None:
            self.mlp_alpha = self.param('mlp_alpha', start, (self.emb_features,), jnp.float32)

    def _write(self, state: _BlockState, site: Literal["attention", "mlp"], output, mapping, *,
               defer: bool = False) -> _BlockState:
        """The state after the sublayer at `site` adds `output` to it."""
        if isinstance(state, _Plain) and self.wiring.ngpt is not None:
            alpha = self.attn_alpha if site == "attention" else self.mlp_alpha
            # The stepped residual is a fusion boundary. Every later sublayer reads it, and without one
            # XLA's GPU priority fusion clones each earlier sublayer's normalization into every later one, so
            # a deep stack's compile grows with its layers squared (ledger 635).
            stepped_x = jax.lax.optimization_barrier(stepped(state.x, output, alpha, self.wiring.ngpt.step))
            return state._replace(x=constrain(stepped_x, RESIDUAL))
        if isinstance(state, _Plain) and self.wiring.residual_norms:
            norm = self.input_layernorm if site == "attention" else self.post_attention_layernorm
            return state._replace(x=constrain(norm(state.x + output), RESIDUAL))
        if isinstance(state, _Plain):
            stream = scaled(state.x, self.wiring.stream_multiplier)
            return state._replace(x=constrain(stream + output, RESIDUAL))
        if isinstance(state, _Streams):
            assert self.hyper_connections is not None
            if self.hyper_connections.gated:
                if (site == "attention" and self.feedforward is not None) or (site == "mlp" and defer):
                    # The next gated site adds it in its norm (`_read`), which reads the streams once.
                    return state._replace(written=(output, mapping))
                return state._replace(streams=constrain(gated_write(state.streams, mapping, output), STREAMS))
            post, comb = mapping
            return state._replace(streams=constrain(mix_streams(post, comb, output, state.streams), STREAMS))
        site_spec = self.residual_site
        assert site_spec is not None
        opens = site == "attention" and site_spec.opens
        return state._replace(partial=output if opens else state.partial + output)

    def _leave(self, state: _BlockState, train: bool, per_layer_input):
        """The residual the block hands the next one."""
        if isinstance(state, _Streams):
            spec = self.hyper_connections
            assert spec is not None
            if state.written is not None:
                if (self.prediction_target and self.prediction_site == 'output') or self.streams_at_ends[1]:
                    written_out, written_map = state.written
                    streams = constrain(gated_write(state.streams, written_map, written_out), STREAMS)
                    state = state._replace(streams=streams, written=None)
                else:
                    return deferred_write(state.streams, state.written[0], state.written[1],
                                          match_streams=within_scanned_run())
            if self.prediction_site == 'output':
                # V4-Flash-0731's DSpark reads each target layer's output
                # (V4-Flash-0731 inference/model.py:918-921).
                self._record_prediction(state.streams)
            carried = state.streams
            if spec.single_pass:
                assert state.pre is not None
                carried = Carried(state.streams, state.pre)
            if self.streams_at_ends[1]:
                return leave_streams(carried, spec, self.hc_head if self._leaving_head else None)
            return carried
        if isinstance(state, _Depth):
            return jnp.concatenate([state.blocks, state.partial[:, :, None]], axis=2)
        x = state.x
        embeddings = None if per_layer_input is None else per_layer_input.embeddings
        if self.altup is not None and state.predictions is not None:
            corrected = self.altup_layer.correct(state.predictions, x, train=train)
            if self.per_layer_input_dim and embeddings is not None:
                first = corrected[self.altup.active_idx]
                if self.altup.correct_scale:
                    first = self.altup_layer.scale_corrected_output(first)
                # The per-layer residual lands on the copies past the first,
                # the active one left as corrected.
                corrected = corrected.at[1:].add(self._per_layer_residual(first, embeddings))
            return corrected
        if self.per_layer_input_dim and embeddings is not None:
            x = x + self._per_layer_residual(x, embeddings)
        if self.wiring.layer_scalar:
            x = x * self.output_scalar.astype(x.dtype)
        if self.prediction_site == 'output':
            self._record_prediction(x[:, :, None])
        return x

    def _record_prediction(self, streams):
        """Sow a target layer's streams averaged over the copies, when the caller collects
        `prediction_inputs`: a layer outside streams over a range of layers (`HyperConnections.hc_layers`)
        its residual, the mean of its one copy. DSpark's (`draft_context`) holds the layer's last; a block
        drafter's (`visits`) appends each run's, a looped layer's in pass order (`sows_appended`)."""
        if (self.prediction_target and not self.is_initializing()
                and self.is_mutable_collection('prediction_inputs')):
            mean = jnp.mean(streams, axis=2)
            if self.prediction_site == 'visits':
                self.sow('prediction_inputs', 'visits', mean)
            else:
                self.sow('prediction_inputs', 'draft_context', mean,
                         reduce_fn=lambda _, value: value, init_fn=lambda: mean)

    def _mix(self, x, decode: bool, kv_store, attention_metadata, prediction_phase: PredictionPhase,
             train: bool, routes: dict, depth=None, site_inputs=None, reference: Reference | None = None):
        """The token mixer over `x`, called with one `MixerCall`. It is never
        called with a `MIXING` field set that it does not read (`ReadsMixing`),
        which it would compute as if unset. The train flag, a prediction phase
        other than ordinary and the layer's replayed experts reach it only
        when the call carries them, since a mixer with no use for one does not
        take it. `site_inputs` are its sites' past the first (`InputSites`) where a looped pass merged
        its message into each apart, and `reference` the stream a later pass's differential attention reads
        beside its own (`ReadsReference`)."""
        call = MixerCall(attention_metadata, decode, kv_store, depth, site_inputs, reference)
        unread = call.unread(self.self_attn.reads if isinstance(self.self_attn, ReadsMixing) else frozenset())
        if unread:
            raise ValueError(f"{type(self.self_attn).__name__} does not read the call's {', '.join(unread)}, "
                             "and would run it as if unset; give this layer a mixer that reads them")
        with projection_role("mixer"):  # The mixer's projections, as a recipe takes them by role.
            return self.self_attn(
                x,
                call,
                **(_output_statistics(self.self_attn, self.attention_output_norm, x,
                                      direct=self.mixer_conv is None)
                   if self.wiring.output_norms else {}),
                **routes,
                **(
                    {"train": train}
                    if isinstance(self.self_attn, ReadsTrain) and self.self_attn.reads_train
                    else {}
                ),
                **({} if prediction_phase == "ordinary" else {"prediction_phase": prediction_phase}),
            )

    def _feedforward(self, rows, read, routes, train, attention_metadata, decode):
        """The MLP branch through its output norm. A parallel mixture or a
        convolution changes the rows before the norm can take their statistic."""
        with projection_role("mlp"):
            direct = self.parallel is None and self.feedforward_conv is None
            hidden = self.mlp(rows, **self._feedforward_inputs(attention_metadata, rows.shape),
                              **(_output_statistics(self.mlp, self.mlp_output_norm, rows, direct=direct)
                                 if self.wiring.output_norms else {}),
                              **({} if self.parallel is not None else routes),
                              **({"train": train} if isinstance(self.mlp, ReadsTrain)
                                 and self.mlp.reads_train else {}))
            if self.parallel is not None:
                hidden = self.moe(read, hidden, **routes)
        if self.feedforward_conv is not None:
            hidden = self.mlp_conv(hidden, MixerCall(attention_metadata, decode))
        return residual_normed(self.mlp_output_norm, hidden) if self.wiring.output_norms else hidden

    def _feedforward_inputs(self, attention_metadata, shape: tuple[int, ...]) -> dict:
        """The token ids for a hash-routed feed-forward, the media mask, when
        the call has one, for one that routes a media span apart, each token's
        block (`routing_blocks`, over the call's `shape[:2]`) for one that
        routes blocks together, nothing for the rest."""
        blocked = routing_blocks(self.mlp, attention_metadata, shape)
        if blocked:
            return blocked
        if self.media_routed:
            media = None if attention_metadata is None else attention_metadata.media
            return {} if media is None else {"media": media}
        if not self.hash_routed:
            return {}
        if attention_metadata is None or attention_metadata.token_ids is None:
            raise ValueError(
                "a hash-routed layer selects its experts by the token ids, which the "
                "model passes down the stack as attention_metadata.token_ids")
        return {"tokens": attention_metadata.token_ids}

    def _routes(self, per_layer_input: LayerInputs | None) -> tuple[dict, dict]:
        """The layer's replayed experts for its token mixer and for its feed-forward, each the call's
        `routes` where that site routes, nothing without a record. A record keyed by site path
        (`LayerInputs.experts`) gives the feed-forward its `FEEDFORWARD_ROUTES` entry and the mixer its
        `MIXER_ROUTES` entry, or a composed mixer (`RoutesBySite`) each of its sites' entries below it; a
        layer's one record, its one routed site."""
        if per_layer_input is None or per_layer_input.experts is None:
            return {}, {}
        routed = {**routed_children({MIXER_ROUTES: self.self_attn}),
                  **({FEEDFORWARD_ROUTES: (FEEDFORWARD_ROUTES,)} if self.routed else {})}
        if not routed:
            # A dense layer of a routed stack reads none of the stack's record.
            return {}, {}
        parts = partitioned_routes(routed, per_layer_input.experts, per_layer_input.routed)
        mixer, feedforward = ({"routes": parts[site]} if site in parts else {}
                              for site in (MIXER_ROUTES, FEEDFORWARD_ROUTES))
        return mixer, feedforward

    def _per_layer_residual(self, x, per_layer_input):
        """Gemma 3n/4's per-layer residual (modeling_gemma4.py,
        Gemma4TextDecoderLayer): the layer's own gate over x, activated like
        its feed-forward, multiplied by the layer's input signal, projected
        back and normed."""
        gated = gated_product(self.gate_activation)(self.per_layer_input_gate(x), per_layer_input)
        projected = self.per_layer_projection(gated)
        return residual_normed(self.post_per_layer_input_norm, projected)


class MTPBlock(nn.Module):
    """Computes one multi-token-prediction depth: the hidden states of the next depth.

    `enorm` norms the token embeddings and `hnorm` norms the previous hidden
    states. The two are concatenated in that order, projected back to the
    model width, and passed through one decoder block. The released MTP
    weights were trained with this composition. With `hyper_connections`, the
    embedding and the raw residual streams are projected separately
    (`e_proj`, `h_proj`) and summed, the block's streams collapsed after it by
    the trunk's kind of head (`stream_head`: V4's learned one, Qwen4-Exp's
    gated read), the streams normed each by its own scale where the head is
    gated (`RMSNorm(groups=hc_mult)`, as Qwen4-Exp's sites norm them). It ends
    in a final norm where its model's trunk does (`normed`: Qwen4-Exp's none).
    Prediction steps may use a KV cache that is allocated separately from the
    trunk's.
    """
    # The composition of vLLM's deepseek_mtp.py, glm4_moe_mtp.py and qwen3_5_mtp.py.
    mixer: Callable[..., nn.Module]
    feedforward: Callable[..., nn.Module] | None
    emb_features: int
    wiring: BlockWiring
    hyper_connections: HyperConnections | None = None
    normed: bool = True
    norm_eps: float = 1e-5
    scale_offset: bool = False
    scale_after_cast: bool = False
    dropout_rate: float = 0.0
    remat: RematPolicy | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        width = self.emb_features
        return ({'eh_proj': (2 * width, width)} if self.hyper_connections is None else
                {'e_proj': (width, width), 'h_proj': (width, width)})

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Prediction input maps, one decoder block and any learned stream collapse."""
        return self._flops(lengths, counted_flops)

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Prediction input maps and the decoder's learned matrices."""
        return self._flops(lengths, parameter_flops)

    @nn.nowrap
    def _flops(self, lengths, counter) -> float:
        maps = self.projections()
        count = sum(projection_flops(lengths, *shape) for shape in maps.values())
        if self.hyper_connections is not None:
            count += (self.hyper_connections.hc_mult - 1) * projection_flops(lengths, *maps['h_proj'])
            count += stream_head(self.hyper_connections, self.emb_features, self.norm_eps,
                                 parent=None).model_flops(lengths)
        return count + counter(self._decoder(parent=None), lengths)

    def _decoder(self, **scope):
        return DecoderBlock(
            mixer=self.mixer, feedforward=self.feedforward, emb_features=self.emb_features,
            norm_eps=self.norm_eps, scale_offset=self.scale_offset, scale_after_cast=self.scale_after_cast,
            wiring=self.wiring, hyper_connections=self.hyper_connections, dropout_rate=self.dropout_rate,
            remat=self.remat, dtype=self.dtype, precision=self.precision, **scope)

    def setup(self):
        norm = functools.partial(
            RMSNorm, epsilon=self.norm_eps, scale_offset=self.scale_offset,
            scale_after_cast=self.scale_after_cast, dtype=self.dtype)
        self.enorm = norm(name='enorm')
        # A gated head's streams normed each by its own scale, as its sites norm them (`GatedResidual`).
        spec = self.hyper_connections
        self.hnorm = norm(name='hnorm', groups=spec.hc_mult) if spec is not None and spec.gated else norm(
            name='hnorm')
        maps = self.projections()
        def dense(name):
            return Dense(maps[name][1], use_bias=False, dtype=self.dtype, kernel_axes=(None, "embed"),
                         precision=self.precision, name=name, dot_general=float32_dot_general)
        if self.hyper_connections is None:
            self.eh_proj = dense('eh_proj')
        else:
            # Official V4 inference/model.py MTPBlock.forward: project the
            # embedding once and broadcast over independently projected raw
            # residual streams; the trunk's collapsed/normed state is not read.
            self.e_proj = dense('e_proj')
            self.h_proj = dense('h_proj')
            self.hc_head = stream_head(self.hyper_connections, self.emb_features, self.norm_eps,
                                       dtype=self.dtype, precision=self.precision, name='hc_head')
        self.block = self._decoder(name='block')
        self.final_norm = norm(name='final_norm') if self.normed else None

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """The depth's decode cache for `rows` rows: its block's, under the block's name."""
        held = self.block.cache_spec(rows)
        return {'block': held} if held else {}

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """The packed groups its block declares (`ProjectionSites`)."""
        return self.block.projection_groups()

    def __call__(self, hidden, embeds, train: bool = False, attention_metadata=None, decode: bool = False,
                 prediction_phase: PredictionPhase = "ordinary"):
        return self.states(hidden, embeds, train=train, attention_metadata=attention_metadata, decode=decode,
                           prediction_phase=prediction_phase)[0]

    def states(self, hidden, embeds, train: bool = False, attention_metadata=None, decode: bool = False,
               prediction_phase: PredictionPhase = "ordinary"):
        """Return the normalized head input and the state that the next prediction step reads."""
        if self.hyper_connections is None:
            fused = self.eh_proj(jnp.concatenate(
                [self.enorm(embeds), self.hnorm(hidden)], axis=-1))
        else:
            if hidden.ndim != 4 or hidden.shape[-2] != self.hyper_connections.hc_mult:
                raise ValueError("mHC prediction needs the trunk's uncollapsed residual streams")
            fused = self.e_proj(self.enorm(embeds))[:, :, None, :] + self.h_proj(self._streams_normed(hidden))
        predicted = self.block(
            fused, train=train, attention_metadata=attention_metadata, decode=decode,
            prediction_phase=prediction_phase)
        streams = predicted
        if self.hyper_connections is not None:
            predicted = collapse_streams(predicted, self.hc_head)
        normalized = predicted if self.final_norm is None else residual_normed(self.final_norm, predicted)
        return normalized, normalized if self.hyper_connections is None else streams

    def _streams_normed(self, hidden):
        """The trunk's streams `[B, S, hc_mult, D]` normed (`hnorm`): each stream alike, or each by its own
        scale under a gated head, its norm over the streams side by side."""
        spec = self.hyper_connections
        if spec is None or not spec.gated:
            return self.hnorm(hidden)
        return self.hnorm(hidden.reshape(*hidden.shape[:-2], -1)).reshape(hidden.shape)


__all__ = ["DECODER_REMAT", "BlockWiring", "DecoderBlock", "MTPBlock", "Mixture", "RematPolicy",
           "remat_policy", "remat_record"]


def feedforward_factories(model: "CausalTransformer"):
    """Build the three feed-forward factories a layer of `model` can use.

    Returns the dense gated MLP, the routed experts in its place and the
    branch beside it, each a partial that the block calls with a name; the
    mixture builds the routed one (`Mixture.build`) and places it
    (`Mixture.beside_dense`). A model with no mixture gets only the first,
    and None for the other two.
    """
    init_std, output_init_std = model.init_stds
    # Every gated MLP in the model shares the activation and the clamp:
    # the dense feed-forwards, the shared branch and the routed experts.
    gated_mlp = functools.partial(GatedMLP, out_features=model.emb_features,
                                  activation=model.mlp, use_bias=model.mlp_bias,
                                  swiglu_limit=model.swiglu_limit, ngpt=model.ngpt,
                                  init_std=init_std, output_init_std=output_init_std,
                                  dtype=model.dtype, precision=model.precision)
    dense = gated_mlp if model.mlp_multipliers is None else functools.partial(
        gated_mlp, gate_multiplier=float(model.mlp_multipliers[0]),
        down_multiplier=float(model.mlp_multipliers[1]))
    mixture = model.mixture
    if model.mlp == 'swigluoai' and (mixture is None or len(model.sparse_layers) != model.num_layers):
        raise ValueError('swigluoai requires routed experts on every layer')
    if mixture is None:
        return dense, None, None
    # The dense width is read only where the experts take it: layers that differ in it have none.
    width = model.hidden_features if mixture.expert_features is None else mixture.expert_features
    built = mixture.build(
        out_features=model.emb_features, activation=model.mlp, dense=gated_mlp, hidden_features=width,
        swiglu_limit=model.swiglu_limit, init_std=init_std, output_init_std=output_init_std,
        norm_eps=model.norm_eps, scale_offset=model.scale_offset,
        scale_after_cast=model.scale_after_cast, dtype=model.dtype, precision=model.precision)
    # A branch beside the dense feed-forward rides every sparse layer's; one in its place replaces it.
    routed, parallel = (None, built) if mixture.beside_dense else (built, None)
    return dense, routed, parallel


_log = logging.getLogger(__name__)


def forward_remat_signature(policy: RematPolicy) -> Hashable:
    """Forward-affecting aspects of a block's `RematPolicy` (`DecoderBlock.__call__`, `gated_mlp`,
    `projections`, `residuals`, `decoder_stack`): two policies with the same signature trace identical
    forward equations and parameter reads."""
    offloaded = frozenset(policy.offload)
    retained = frozenset(policy.save) | offloaded
    return (
        tuple(recomputed_inside(policy)),
        *forward_policy_decisions(retained, offloaded),
        bool(policy.offload),
        bool(policy.recompute),
        policy.spanned_local,
        policy.spanned_chunk,
        policy.spanned_offload,
    )


def forward_module_key(module) -> Hashable | None:
    """Canonical forward-program identity of `module` (`dew._stated.stated`), collapsing only backward-only
    `RematPolicy` distinctions while preserving `repr=False` and forward-affecting remat fields; `None` when
    `module` has no stated form (`Unestablished`)."""
    from dew._stated import Unestablished, stated

    if isinstance(module, Rematted) and isinstance(module.remat, RematPolicy):
        target = module.clone(remat=None)
        remat_sig: Hashable = forward_remat_signature(module.remat)
    else:
        target = module
        remat_sig = ()
    try:
        return (stated(target, "a forward loss module"), remat_sig)
    except Unestablished as unstated:
        _log.debug("forward loss module has no stated form: %s", str(unstated))
        return None
