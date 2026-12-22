"""Mixture of experts: the router, and the experts as one grouped matmul.

Patterned on MaxText's `RoutedMoE` (`maxtext src/maxtext/layers/moe.py:419`,
Apache 2.0): top-k selection (`:751` `get_topk`), DeepSeek's group-limited
routing, which selects on the biased scores and gates on the unbiased ones
(`:881-908`), its weight scaling (`:835-841`), the aux-loss-free bias update
(`:238-261`) and the grouped matmul over tokens sorted by expert (`:1500`).

The routers reproduced are transformers 5.16.1's `MixtralSparseMoeBlock`
(softmax, top k, renormalise), `DeepseekV3MoE` (sigmoid, select with a bias
inside the best expert groups, renormalise, scale, add a shared expert) and
DeepSeek V4's sqrt(softplus) score and swiglu limit. `tests/test_moe.py`
holds the fp32 parity numbers against `tools/moe_reference.py`'s fixtures.

Parameters follow the Hugging Face sparse layer with the experts stacked:
`mlp/gate/kernel` `[embed, exp]`, `mlp/experts/{gate,up}_proj/kernel` `[exp,
embed, mlp]` and `mlp/experts/down_proj/kernel` `[exp, mlp, embed]`, the
layout `jax.lax.ragged_dot` takes and the `expert` mesh axis shards.
"""

import contextlib
import contextvars
import dataclasses
import functools
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import ClassVar, Protocol, Self, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn, struct
from flax.linen.dtypes import canonicalize_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import SymbolicZero
from jax.sharding import PartitionSpec as P

from dew import _cache, quantization
from dew.batch import Variables
from dew.mesh import (
    EXPERT_AXIS,
    STAGE_AXIS,
    LayoutRefused,
    LogicalAxes,
    batch_axes,
    logical_spec,
    mesh_axes,
    spec_axes,
)
from dew.nn import categorical
from dew.nn.copies import read_narrow
from dew.nn.dense import Dense, amax_history, noted_amax, packed_matrix
from dew.nn.derivative_kinds import KernelGlue, Protected
from dew.nn.derivatives import Realization, Statement, bind, with_tangents_formed_at
from dew.nn.expert_low_rank import LowRank, LowRankSite
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.programs import narrower
from dew.nn.residuals import OFFLOADED, RECOMPUTED, RETAINED, Residual, chain_names, recomputing

from .activations import (
    GatedActivation,
    Situ,
    gated_hook,
    gated_product,
    logistic,
    relu2,
    rounded_gated,
    swiglu_clamped,
)
from .blocks import normal_kernel
from .expert_exchange import (
    WIRES,
    Runs,
    _exchanged,
    _landed,
    _ragged,
    _token_pairs,
    exchange_share,
    exchange_updates,
    overflow_rounds,
    round_exchange,
    wired_round,
)
from .expert_parameters import (
    BANKED_EXPERTS,
    EXPERT_AXES,
    Layered,
    _layered,
    _parameter_specs,
    _read_parameter,
    _read_wide,
    over_experts,
)
from .expert_routes import (
    Gathered,
    Variants,
    _combined_routes,
    _combined_with,
    _inverted,
    _permute,
    _routes,
    _scattered,
    _slot_sums,
    _sums_after,
    _whole_rows,
    capacity_positions,
    expert_order,
    expert_sizes,
    gathered,
)
from .flops import MissingFlopsCount, counted_flops, parameter_flops, projection_flops
from .gated_mlp import fuses_grouped, kept_gated_product, named_gated_product, separate_activation
from .kept_slices import Kept, KeptSite, beside_kept
from .kernels import formats, gemm, generation, projections
from .kernels.combined import Combined
from .kernels.router import ROUTER, RouterCase, routed
from .kernels.selection import select
from .numerics import projection_role, recipe_role
from .precision import (
    at_least_fp32,
    capped_logits,
    exact_float32,
    float32_dot_general,
    float32_einsum,
    fp32_sum,
    rounded_operand,
    softplus,
)
from .protocols import ProjectionGroup, Routes, declared_groups
from .sharding import (
    automatic_axes,
    constrained,
    declared,
    explicit_placement,
    on_shards,
    pipeline_stages,
    placed_for_map,
    typed_mesh,
    whole_along,
)

# 'softmax' normalizes a token's affinities over the experts (Mixtral,
# Qwen3.5); 'sigmoid' scores each expert on its own (DeepSeek V3, GLM, Kimi,
# LLaDA2); 'sqrtsoftplus' is DeepSeek V4's sqrt(softplus(logit))
# (transformers activations.py, SqrtSoftplusActivation), unbounded above
# where a sigmoid saturates.
SCORE_FUNCTIONS = ('softmax', 'sigmoid', 'sqrtsoftplus')

# 'pallas' is the kernels, each launch running the first implementation that takes it
# (`grouped_matmul.GROUPED`) or the one `generation.chosen(grouped_matmul=...)` names ('mosaic',
# 'cutlass'); 'auto' is the kernels where they run the call, else XLA
# (`expert_projection`, through the GEMM template).
GROUPED_MATMULS = ('auto', 'xla', 'pallas')
EXPERT_DISPATCHES = ('auto', 'global', 'exchange')


def exchanges(num_experts: int, shards: int) -> bool:
    """Whether `num_experts` experts over `shards` expert shards exchange their tokens: an expert axis
    greater than one that divides them, each shard holding whole experts."""
    return shards > 1 and not num_experts % shards


def resolved_dispatch(dispatch: str, num_experts: int, shards: int) -> str:
    """The dispatch `dispatch` names for `num_experts` experts over `shards` expert shards: 'auto' the
    exchange where they exchange (`exchanges`), the global dispatch anywhere else, either other as named."""
    if dispatch == 'auto':
        return 'exchange' if exchanges(num_experts, shards) else 'global'
    return dispatch

# What a router writes and reads, by name. Its choices, scores and log partitions are sown under
# `ROUTER_COLLECTION` where a caller opens it, and its balancing bias is a variable of
# `EXPERT_BIAS_COLLECTION`, which the step that balances the load rewrites (`dew.objectives.routing`).
ROUTER_COLLECTION = 'router'

@dataclasses.dataclass
class FixedRouters:
    """What a `fixed_routers` block finds of a trace: the module paths of the routers whose expert weight is
    fixed whatever they score (`weighs_one`) and whose scores' parameters the trace differentiates
    (`trained`), and the module paths of the routers whose statistics a term of its loss reads, a balance
    loss or a z-loss (`balanced`), each where its routing was sown."""

    trained: list[tuple[str, ...]] = dataclasses.field(default_factory=list)
    balanced: set[tuple[str, ...]] = dataclasses.field(default_factory=set)


_FIXED: contextvars.ContextVar[FixedRouters | None] = _cache.outside_pricing(
    contextvars.ContextVar("dew_fixed_routers", default=None))
"""The open `fixed_routers` block's findings, None outside one."""


_PASS_WEIGHTS: contextvars.ContextVar[jax.Array | None] = _cache.traced_ambient(contextvars.ContextVar(
    "dew_router_pass_weights", default=None))
"""The weights a loop's later pass gives its routers' pass rows (`passed_with`), None outside one: a traced
value its layers read, which a reverse applying them again binds again (`_cache.traced_ambient`)."""


@contextlib.contextmanager
def passed_with(weights: jax.Array | None) -> Iterator[None]:
    """Within the block, a loop's later pass's `weights` over its routers' pass rows (`Router.pass_delta`,
    `Loop.router_deltas`): `[rows]` a pass's alike over its tokens, or `[..., rows]` a token's own; None,
    a first pass's, which reads its routers as stored."""
    token = _PASS_WEIGHTS.set(weights)
    try:
        yield
    finally:
        _PASS_WEIGHTS.reset(token)


def pass_weights() -> jax.Array | None:
    """The weights the open later pass gives its routers' pass rows (`passed_with`), None outside one."""
    return _PASS_WEIGHTS.get()


def pass_weighed(path: tuple[str, ...]) -> bool:
    """Whether a looped router's parameter at `path` (its names below its decoder's params) is one a plain
    loop's later pass reads with the pass's own row weights and no operand of its tokens (`pass_change`'s
    weights of one row, `Router.logits`): a router's rows of change (`Router.pass_delta`, GPT OSS's
    `router_pass_delta`), and the kernel a pass's change adds to (an MoE layer's router, `gate`)."""
    return path[-1:] == ("router_pass_delta",) or path[-2:] in (("gate", "kernel"), ("gate", "pass_delta"))


def pass_change(wide: jax.Array, delta: jax.Array, weights: jax.Array, *,
                precision: PrecisionLike = None) -> jax.Array:
    """A router's change of its logits over `wide` (its tokens in at least fp32) on a loop's later pass: its
    rows of change `delta` `[rows, in, experts]` (`Router.pass_delta`) weighed by the pass's `weights`
    (`pass_weights`): a pass's rows alike over its tokens (`[rows]`), a token's own (its time's,
    `ResidualReads.row_weights`), or its row's over each of its tokens (`[B, 1, rows]`, a refined query's row
    times), each row's change of the logits summed in fp32."""
    if weights.ndim == 1:
        kernel = jnp.einsum('r,rde->de', weights, delta)
        return float32_einsum('...d,de->...e', wide, kernel, precision=precision)
    changes = float32_einsum('...d,rde->...re', wide, delta, precision=precision)
    rows = jnp.broadcast_to(weights, (*changes.shape[:-2], weights.shape[-1]))
    return jnp.einsum('...r,...re->...e', rows, changes)


@contextlib.contextmanager
def fixed_routers() -> Iterator[FixedRouters]:
    """Within the block, find the fixed routers a trace trains and whether its loss balances them
    (`FixedRouters`), each as it reports itself (`fixed_router`, `balancing`): no term of a loss but a
    balance loss or a z-loss reaches a fixed router's scores (`dew.objectives.routing.refuse_fixed_routers`).
    A router is trained where the trace differentiates its parameters, whatever path a stack, a pipeline
    or a bank stores them under; a frozen one, a distillation's teacher's among them, is not."""
    found = FixedRouters()
    token = _FIXED.set(found)
    try:
        yield found
    finally:
        _FIXED.reset(token)


def weighs_one(top_k: int, normalized: bool, weight_sum_min: float | None = None, *,
               single_softmax: bool = False) -> bool:
    """Whether a router's weight is 1 whatever it scores: one expert's weight renormalized over itself
    (`top_k` 1, `normalized`), softmax's or a sigmoid's alike (a sigmoid's over itself plus its tiny epsilon),
    unless a floor on the weights' sum (`weight_sum_min`) keeps a small score small; or a softmax over a
    single expert (`single_softmax`), normalized or not."""
    return (top_k == 1 and normalized and not weight_sum_min) or single_softmax


def _unchanged[Tree](report: Callable[[], None], tree: Tree) -> Tree:
    """`tree` itself, whatever reads it."""
    return tree


def _reported[Tree](report: Callable[[], None], tree: Tree) -> Tree:
    """`_differentiated`'s meaning: `tree` itself, `report` called as a derivative differentiates it."""
    report()
    return tree


_differentiated = bind(Statement("test_a_routers_differentiation_report_holds_every_order", meaning=_reported,
                                 nondiff_argnums=(0,)),
                       Realization(_unchanged, kind=Protected()))
"""`tree` itself, calling `report` where a trace differentiates it: the binder differentiates its meaning
only for a differentiated input. Its tangent is the input's, the span kept as it is (`Protected`)."""


def fixed_router(path: tuple[str, ...], params: jax.Array | Variables) -> None:
    """Report the router at module `path`, whose weight is fixed (`weighs_one`), to the open `fixed_routers`
    block, as trained where its trace differentiates `params`, the parameters its scores read
    (`_differentiated`)."""
    found = _FIXED.get()
    if found is not None:
        _differentiated(functools.partial(found.trained.append, tuple(path)), params)


def balancing(routers: Iterable[tuple[str, ...]]) -> None:
    """Report to the open `fixed_routers` block that a term of the loss reads the statistics of `routers`,
    each by the module path its routing was sown at."""
    found = _FIXED.get()
    if found is not None:
        found.balanced.update(tuple(router) for router in routers)
ROUTER_INDICES = 'indices'
ROUTER_SCORES = 'scores'
ROUTER_LOG_Z = 'log_z'
ROUTER_RAN = 'ran'
"""Whether a router's call ran, a bool a row sown beside its choice: True for every call made, False for
one a looped pass given a count per call skipped (`dew.nn.backbones.looping`), whose other sows are
zeros, so a reader of the routers' statistics leaves it out. A row's own, so a pipeline's microbatches
join it by their rows as they join the choices."""
EXPERT_BIAS_COLLECTION = 'moe'
EXPERT_BIAS = 'e_score_correction_bias'

# DeepSeek divides the selected weights by their sum plus this, so a token
# whose sigmoid scores are all zero stays finite
# (modeling_deepseek_v3.py:166, maxtext layers/moe.py:839). In fp32 the term
# changes no bit of a denominator above 1e-12. A softmax's choices renormalize
# as the softmax of their own logits instead (`renormalized_softmax`). A
# router states another as its `weight_sum_epsilon` (LFM2-MoE's 1e-6).
WEIGHT_SUM_EPSILON = 1e-20


def expert_softmax(logits: jax.Array) -> jax.Array:
    """The softmax over the experts, the last axis: each exponential over their sum (`fp32_sum`), as torch's
    softmax sums them. Differentiated as a softmax is (`categorical.probabilities`), as PyTorch's softmax
    backward takes it, never through its division, whose derivatives were most of a sparse decoder's
    programs (row 12805: 258k of the 376k operations its test's programs held)."""
    return _expert_softmax(logits)


def _expert_probabilities(logits: jax.Array) -> jax.Array:
    """`expert_softmax`'s value."""
    shifted = jnp.exp(logits - jax.lax.stop_gradient(jnp.max(logits, axis=-1, keepdims=True)))
    return shifted / fp32_sum(shifted, (shifted.ndim - 1,))[..., None]


def _probabilities_in_dtype(logits: jax.Array) -> jax.Array:
    """`categorical.probabilities` of `logits` rounded to their dtype, as `expert_softmax`'s value is: a
    bfloat16 router's tangent bfloat16 too (`categorical` widens its logits)."""
    return categorical.probabilities(logits).astype(logits.dtype)


_expert_softmax = bind(
    Statement("test_an_expert_softmax_holds_every_order", meaning=_probabilities_in_dtype),
    Realization(_expert_probabilities, kind=Protected()))
"""`expert_softmax`'s value differentiated in its logits as every softmax of Dew's is
(`categorical.probabilities`), at every order."""


def renormalized_softmax(logits: jax.Array, indices: jax.Array) -> jax.Array:
    """The softmax's probabilities at `indices` renormalized to sum to one,
    `[..., k]`: the softmax of the chosen logits alone. Renormalizing the full
    softmax's probabilities instead underflows where a replayed choice
    (`chosen_experts`) sits far below the router's own, to 0 / 0."""
    return expert_softmax(jnp.take_along_axis(logits, indices, axis=-1))


def chosen_experts(selected: Callable[[], jax.Array], shape: tuple[int, ...],
                   routes: Routes | None) -> jax.Array:
    """The experts a router uses: `selected()`, or the replayed record.

    `shape` is `[..., top_k]`, what the router's own choice has. `selected`
    is not traced when a record covers every token.
    """
    if routes is None:
        return selected()
    replayed, covered = routes
    if replayed.shape != shape:
        raise ValueError(
            f"replayed routing is {tuple(replayed.shape)} for {shape[:-1]} "
            f"tokens choosing {shape[-1]} experts each")
    if not jnp.issubdtype(replayed.dtype, jnp.integer):
        raise ValueError(f"replayed routing holds expert ids, got {replayed.dtype}")
    # Engines ship the ids in the narrowest unsigned type that holds them.
    replayed = replayed.astype(jnp.int32)
    if covered is None:
        return replayed
    if covered.shape != shape[:-1]:
        raise ValueError(f"replay coverage is {tuple(covered.shape)} for {shape[:-1]} tokens")
    return jnp.where(covered[..., None], replayed, selected())


@struct.dataclass
class RouterMoments:
    """Additive routed-position statistics for load-times-score loss."""
    scores: jax.Array
    counts: jax.Array
    positions: jax.Array
    top_k: int = struct.field(pytree_node=False)


def global_router_loss(stats: RouterMoments, alpha: float) -> jax.Array:
    """DeepSeek V2 auxiliary loss for each pool of routed positions."""
    scores = stats.scores.astype(at_least_fp32(stats.scores.dtype))
    positions = jax.lax.stop_gradient(stats.positions.astype(scores.dtype))
    counts = jax.lax.stop_gradient(stats.counts.astype(scores.dtype))
    denominator = jnp.where(positions > 0, positions, 1) ** 2 * stats.top_k
    return alpha * scores.shape[-1] * jnp.sum(counts * scores, axis=-1) / denominator


def sequence_router_moments(scores: jax.Array, indices: jax.Array, valid: jax.Array,
                            documents: jax.Array | None = None, *,
                            max_segments: int | None = None) -> RouterMoments:
    """Each document's router moments over its real queries."""
    from dew.nn.scatter import sum_sequence

    rows, length, experts = scores.shape
    scores = scores.astype(at_least_fp32(scores.dtype))
    segments = (1 if documents is None else length) if max_segments is None else max_segments
    documents = jnp.ones((rows, length), jnp.int32) if documents is None else documents

    def moments(row_scores, row_indices, row_valid, row_docs):
        row_owners = jnp.where(row_valid & (row_docs != 0), row_docs - 1, segments)
        summed = jax.ops.segment_sum(jnp.where(row_valid[:, None], row_scores, 0), row_owners, segments)
        counts = jnp.zeros((segments, experts), scores.dtype).at[row_owners[:, None], row_indices].add(
            row_valid[:, None].astype(scores.dtype), mode="drop")
        positions = jax.ops.segment_sum(row_valid.astype(scores.dtype), row_owners, segments)
        return summed, counts, positions

    summed, counts, positions = sum_sequence(
        lambda s, i, v, d: jax.vmap(moments)(s, i, v, d), scores, indices, valid, documents)
    return RouterMoments(summed, counts, positions, indices.shape[-1])


def sequence_router_losses(scores: jax.Array, indices: jax.Array, alpha: float) -> jax.Array:
    """One DeepSeek V2 balance loss per intact sequence (arXiv 2405.04434, section 2.1.4)."""
    stats = sequence_router_moments(scores, indices, jnp.ones(scores.shape[:2], bool))
    return global_router_loss(stats, alpha)[:, 0]


def load_balance_update(counts: jax.Array, rate: jax.typing.ArrayLike) -> jax.Array:
    """Bias displacement from nonnegative per-expert counts.

    Integer counts must individually fit their dtype; their total need not.
    """
    if jnp.issubdtype(counts.dtype, jnp.integer):
        # Narrow count elements do not imply a narrow expert-count divisor.
        minimum = jnp.uint32 if jnp.issubdtype(counts.dtype, jnp.unsignedinteger) else jnp.int32
        counts = counts.astype(jnp.promote_types(counts.dtype, minimum))
        # Partial sums are represented divided by the expert count. Their
        # quotients never exceed the largest count, even when the total does.
        divisor = counts.size
        quotients, remainders = jnp.divmod(counts, divisor)

        def combine(left, right):
            quotient, remainder = left
            other_quotient, other_remainder = right
            gap = divisor - other_remainder
            carry = remainder >= gap
            remainder = jnp.where(carry, remainder - gap, remainder + other_remainder)
            return quotient + other_quotient + carry.astype(counts.dtype), remainder

        zero = jnp.zeros((), counts.dtype)
        average, remainder = jax.lax.reduce(
            (quotients, remainders), (zero, zero), combine, dimensions=(0,))
        direction = jnp.where(counts > average, -1,
                              jnp.where((counts < average) | (remainder > 0), 1, 0))
    else:
        direction = jnp.sign(jnp.sum(counts) / counts.size - counts)
    return jnp.asarray(rate) * direction


def sqrt_softplus(logits: jax.Array) -> jax.Array:
    """DeepSeek V4's score, `sqrt(softplus(logits))`, the plain formula wherever `exp(logits)` is above its
    dtype's epsilon, and below it its tail `exp(logits / 2)`, which the formula equals there to within
    the epsilon: where softplus underflows, the plain formula's derivative, `sqrt`'s at zero, is infinite
    and an unselected expert's zero cotangent made the router's gradient NaN; a selected expert far down
    the tail keeps its score where the plain formula rounded it to zero. Each branch reads only the
    logits its side takes, so neither's derivative is evaluated past its range."""
    tail = jnp.log(jnp.finfo(logits.dtype).eps)
    below = logits < tail
    plain = jnp.sqrt(softplus(jnp.where(below, tail, logits)))
    return jnp.where(below, jnp.exp(jnp.minimum(logits, tail) / 2), plain)


class Router(nn.Module):
    """Choose which experts a token goes to, and with what weight: `[..., k]`.

    The gate projection runs in fp32, as DeepSeek's does
    (`modeling_deepseek_v3.py:146`).

    `expert_bias` is DeepSeek's aux-loss-free balancing bias
    (`e_score_correction_bias`, arXiv 2408.15664), fp32 in the `moe`
    collection. It enters the selection only, so it changes which experts a
    token uses and not what they contribute, and no gradient reaches it.
    `load_balance_update` computes its update and the step that applies it owns
    the write (MaxText `layers/moe.py:965-972` hands it back the same way).
    `bias_in_weights` is LLaDA-MoE's reading of the same buffer: the biased
    scores are also the weights (modeling_lladamoe.py, LLaDAMoESparseMoeBlock).

    `expert_groups` above one is DeepSeek's node limit: a token chooses inside
    the best `groups_per_token` groups, scored by `group_score`, 'top2' (V3's
    `noaux_tc`) or 'max' (V2's `group_limited_greedy`). `normalize_weights` is
    the reference's `norm_topk_prob`; V2's released configs set it false.

    `hash_vocab` makes this DeepSeek V4's hash router (`DeepseekV4HashRouter`,
    modeling_deepseek_v4.py:1045-1073): the experts are the `top_k` entries of a
    fixed `tid2eid` table `[hash_vocab, top_k]` in the `moe` collection at the
    token id the caller passes, weighted by the learned gate. `media_bias` is
    DeepSeek-V4.1's second bias, selecting for image-span tokens in place of
    `expert_bias` (`bias_vl`, model.py:807-820), given the `media` mask.

    `routing_block` with `block_experts` is LLaDA2.2's block routing
    (modeling_llada2_moe.py, LLaDA2MoeGate.block_routing): a block's score for
    an expert is its best token's, and each token chooses among the block's
    `block_experts` best. The caller numbers the blocks (`blocks`,
    `dew.nn.inputs.numbered_blocks`): each row's and each packed document's
    own, of `routing_block` places counted over its real tokens, a partial
    last block routing by its own tokens and padding voting for none. The
    release flattens the batch's rows into one stream before cutting blocks
    and asserts whole ones, so a row's experts there depend on the rows beside
    it; Dew keeps each request's routing its own, which is the release's
    computation wherever a row is whole blocks of real tokens (one row, or
    rows a whole number of blocks long).
    """
    num_experts: int
    in_features: int
    top_k: int
    score_function: str = 'softmax'
    normalize_weights: bool = True
    routed_scaling_factor: float = 1.0
    expert_groups: int = 1
    groups_per_token: int = 1
    group_score: str = 'top2'
    expert_bias: bool = False
    bias_in_weights: bool = False
    media_bias: bool = False
    routing_block: int | None = None
    block_experts: int | None = None
    hash_vocab: int | None = None
    weight_sum_epsilon: float = WEIGHT_SUM_EPSILON
    weight_sum_min: float = 0.0
    """The least a renormalization divides the chosen weights by (ERNIE 4.5's `moe_norm_min`, which
    clamps their sum from below where a biased selection picks weights that sum to less): above 0, the
    chosen weights divide by `max(sum + weight_sum_epsilon, weight_sum_min)`, a softmax's too."""
    excluded_group_score: float | None = None
    """What an expert outside a token's best groups is chosen by (`expert_groups`): None for nothing, never
    chosen (DeepSeek V3's -inf), or the score its reference fills in, A.X-K2's 0.0
    (`masked_fill(..., 0.0)`, modeling_axk2.py:340), which a best group's experts biased below zero rank
    under."""
    logit_softcap: float | None = None
    """Where set, the cap `c` of each gate logit, `tanh(logit / c) * c` before its scores, in float32 as
    the logits are (Laguna's `moe_router_logit_softcapping`, modeling_laguna.py:174-175); every reader of
    the logits (the scores, the z-loss) reads them capped."""
    init_std: float | None = None  # normal std of the kernel; None: lecun normal
    precision: PrecisionLike = None

    kernel_axes: LogicalAxes | None = None
    """Its kernel's logical axes, as its owner declares them where it makes it."""
    pass_rows: int = 0
    """The rows of its change on a loop's later passes (`pass_delta`, `Loop.router_deltas`), none for a router
    no loop repeats."""

    def setup(self):
        if self.group_score not in ('top2', 'max'):
            raise ValueError(
                f"group_score must be 'top2' or 'max', got {self.group_score!r}")
        if self.score_function not in SCORE_FUNCTIONS:
            raise ValueError(
                f"score_function must be one of {list(SCORE_FUNCTIONS)}, got "
                f"{self.score_function!r}")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError(
                f"top_k must be between 1 and num_experts ({self.num_experts}), "
                f"got {self.top_k}")
        if self.expert_groups < 1 or self.num_experts % self.expert_groups:
            raise ValueError(
                f"expert_groups ({self.expert_groups}) must divide num_experts "
                f"({self.num_experts})")
        if not 1 <= self.groups_per_token <= self.expert_groups:
            raise ValueError(
                f"groups_per_token must be between 1 and expert_groups "
                f"({self.expert_groups}), got {self.groups_per_token}")
        if self.expert_groups > 1 and self.group_score == 'top2':
            per_group = self.num_experts // self.expert_groups
            if per_group < 2:
                raise ValueError(
                    "group scores are the sum of a group's two best experts, so "
                    f"a group needs at least two: {self.num_experts} experts in "
                    f"{self.expert_groups} groups leaves {per_group}")
        if self.expert_groups > 1:
            per_group = self.num_experts // self.expert_groups
            if self.groups_per_token * per_group < self.top_k:
                raise ValueError(
                    f"{self.groups_per_token} of {self.expert_groups} groups hold "
                    f"{self.groups_per_token * per_group} experts, fewer than the "
                    f"top_k of {self.top_k}")
        if self.bias_in_weights and not self.expert_bias:
            raise ValueError("bias_in_weights gates on the balancing bias, which expert_bias holds")
        if self.logit_softcap is not None and not self.logit_softcap > 0:
            raise ValueError(f"logit_softcap is a positive cap on the gate logits, or None for none; got "
                             f"{self.logit_softcap}")
        if self.routing_block is None or self.block_experts is None:
            if self.routing_block is not None or self.block_experts is not None:
                raise ValueError("block routing names its block of tokens and the experts a block may use, "
                                 f"got routing_block={self.routing_block} and "
                                 f"block_experts={self.block_experts}")
        else:
            if self.routing_block < 1:
                raise ValueError(f"routing_block counts a block's tokens, got {self.routing_block}")
            if not self.top_k <= self.block_experts <= self.num_experts:
                raise ValueError(
                    f"block_experts must hold the top_k of {self.top_k} and at most the "
                    f"{self.num_experts} experts, got {self.block_experts}")
            if self.expert_groups > 1 or self.hash_vocab is not None:
                raise ValueError("block routing limits a token to its block's experts, so it has no "
                                 "expert groups and no hash table")
        # The kernel is the router's own parameter, not a nested Dense, so
        # the leaf is `gate/kernel` where a Hugging Face sparse layer keeps
        # `gate.weight`.
        self.kernel = self.param(
            'kernel', declared(normal_kernel(self.init_std, nn.initializers.lecun_normal())['kernel_init'],
                               self.kernel_axes), (self.in_features, self.num_experts), jnp.float32)
        if self.pass_rows:
            # A row a later pass of a loop (`Loop.router_deltas`), drawn at zero: a pretrained router routes
            # every pass as it routed the first.
            axes = None if self.kernel_axes is None else ('groups', *self.kernel_axes)
            self.pass_delta = self.param('pass_delta', declared(nn.initializers.zeros, axes),
                                         (self.pass_rows, self.in_features, self.num_experts), jnp.float32)
        if self.expert_bias:
            self.bias = self.variable(
                EXPERT_BIAS_COLLECTION, EXPERT_BIAS, declared(jnp.zeros, ('exp',)),
                (self.num_experts,), jnp.float32)
        if self.media_bias:
            self.bias_vl = self.variable(
                EXPERT_BIAS_COLLECTION, 'media_bias', declared(jnp.zeros, ('exp',)), (self.num_experts,),
                jnp.float32)
        if self.hash_vocab is not None:
            if self.expert_bias or self.expert_groups > 1 or self.routing_block is not None:
                raise ValueError(
                    "hash routing selects by the token table alone, so it has no "
                    "balancing bias, no expert groups and no routing blocks")
            # A token's experts, read by token: whole on every device.
            self.tid2eid = self.variable(
                EXPERT_BIAS_COLLECTION, 'tid2eid', declared(jnp.zeros, (None, None)),
                (self.hash_vocab, self.top_k), jnp.int32)

    def __call__(self, x, tokens=None, media=None, routes: Routes | None = None,
                 blocks=None) -> tuple[jax.Array, jax.Array]:
        """Each token's chosen experts' weights and the experts `[..., top_k]`."""
        weights, indices, _ = self.counted(x, tokens, media, routes, blocks, counting=False)
        return weights, indices

    def counted(self, x, tokens=None, media=None, routes: Routes | None = None, blocks=None, *,
                counting: bool = True) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """`__call__`'s weights and experts, and each expert's count of the slots chosen `[E]` int32 where the
        fused router counts them in its launch (one token row, `kernels.router.routed`'s) and `counting`,
        else None: the group sizes a dispatch of these slots reads (`expert_dispatch`'s `sizes`, row
        14176)."""
        logits = self.logits(x)
        if weighs_one(self.top_k, self.normalize_weights, self.weight_sum_min,
                      single_softmax=self.num_experts == 1 and self.score_function == 'softmax'):
            # Its kernel's scores, and its rows of change where a loop's later passes read them.
            fixed_router(self.path, {'kernel': self.kernel, 'pass_delta': self.pass_delta} if self.pass_rows
                         else self.kernel)
        rows = projections.rows_split(logits)
        case = RouterCase(whole=rows is not None or not automatic_axes(),
                          plain=self._plain(tokens, media, routes, blocks),
                          experts=self.num_experts, top_k=self.top_k, dtype=jnp.dtype(logits.dtype))
        if select(ROUTER, case).kernel == 'fused':
            # Counts are group sizes for a single token globally, never for each shard's first token.
            local = functools.partial(routed, top_k=self.top_k, normalized=self.normalize_weights,
                                      counted=counting and math.prod(logits.shape[:-1]) == 1)
            weights, indices, scores, *counts = (local(logits) if rows is None else
                                                 on_shards(local, rows, (logits,)))
            # Selection captures and the auxiliary loss both read the assembled scores.
            self.selection(scores)
            self._sown(logits, scores, indices)
            return weights * self.routed_scaling_factor, indices, (counts[0] if counts else None)
        scores = self._activated(logits)
        indices = chosen_experts(lambda: self._selected(scores, tokens, media, blocks),
                                 (*scores.shape[:-1], self.top_k), routes)
        self._sown(logits, scores, indices)
        if (self.normalize_weights and self.score_function == 'softmax' and not self.bias_in_weights
                and not self.weight_sum_min):
            weights = renormalized_softmax(logits, indices)
        else:
            gating = scores + self.bias.value if self.bias_in_weights else scores
            weights = jnp.take_along_axis(gating, indices, axis=-1)
            if self.normalize_weights:
                total = jnp.sum(weights, axis=-1, keepdims=True) + self.weight_sum_epsilon
                if self.weight_sum_min:
                    total = jnp.maximum(total, self.weight_sum_min)
                weights = weights / total
        return weights * self.routed_scaling_factor, indices, None

    def _plain(self, tokens, media, routes: Routes | None, blocks) -> bool:
        """Whether this call chooses as a softmax's top-k over its own scores and weighs the chosen by their
        scores or renormalized over them, which the fused router computes (`kernels.router.ROUTER`): no
        balancing bias (a media token's among them), expert groups, hash table, routing blocks, floor on a
        renormalization or replayed choice."""
        return (self.score_function == 'softmax' and not self.expert_bias and self.expert_groups == 1
                and self.hash_vocab is None and self.routing_block is None
                and not (self.normalize_weights and self.weight_sum_min) and routes is None
                and tokens is None and media is None and blocks is None)

    def _sown(self, logits, scores, indices) -> None:
        """The load each expert took, for the step that balances the bias: written only when a caller opens
        the 'router' collection, and never into the tree init returns, where it is not a variable; the V2
        balance loss reads the scores beside the choices, and the router z-loss squares each position's log
        partition."""
        if self.is_initializing():
            return
        self.sow(ROUTER_COLLECTION, ROUTER_INDICES, indices)
        self.sow(ROUTER_COLLECTION, ROUTER_RAN, jnp.ones(indices.shape[:1], bool))
        self.sow(ROUTER_COLLECTION, ROUTER_SCORES, scores)
        self.sow(ROUTER_COLLECTION, ROUTER_LOG_Z, jax.nn.logsumexp(logits, axis=-1))

    def _selected(self, scores, tokens, media, blocks):
        """The experts this router chooses on its own: `[..., top_k]`."""
        if (blocks is None) != (self.routing_block is None):
            raise ValueError("a block router chooses each block's experts together, from the blocks its "
                             "caller numbers (dew.nn.inputs.numbered_blocks), and only a block router "
                             "reads them")
        if self.hash_vocab is not None:
            if tokens is None:
                raise ValueError("hash routing selects by the token ids, which the caller passes")
            # The table as it is held, a host array among them, indexed by traced ids.
            return jnp.asarray(self.tid2eid.value)[jnp.asarray(tokens)]
        if tokens is not None:
            raise ValueError("only a hash router reads the token ids")
        selection = self.selection(scores, media, blocks)
        if self.expert_groups > 1:
            fill = -jnp.inf if self.excluded_group_score is None else self.excluded_group_score
            selection = jnp.where(self.group_mask(selection), selection, fill)
        _, indices = jax.lax.top_k(selection, self.top_k)
        return indices

    def selection(self, scores, media=None, blocks=None):
        """What a token's experts are chosen by before its groups are: its scores with the balancing
        bias (a media token's own bias), and outside each block's shortlist -inf."""
        selection = scores if not self.expert_bias else scores + self.bias.value
        if media is not None:
            selection = jnp.where(media[..., None], scores + self.bias_vl.value, selection)
        if blocks is not None and self.block_experts is not None:
            selection = jnp.where(self.block_mask(selection, blocks, self.block_experts), selection, -jnp.inf)
        return selection

    def logits(self, x):
        """Each token's gate logit for every expert, in fp32 (`at_least_fp32`):
        `[..., num_experts]`. They multiply in IEEE float32 where nothing states a precision
        (`exact_float32`): a top-k choice flips between experts whose logits TF32's rounding moves
        past each other, where the references' float32 routers multiply in IEEE float32. A
        `logit_softcap` caps them (`capped_logits`)."""
        wide, precision = x.astype(at_least_fp32(x.dtype)), exact_float32(self.precision)
        weights = pass_weights() if self.pass_rows else None
        kernel = self.kernel
        if weights is not None and weights.ndim == 1:
            # A pass's rows alike over its tokens: its change of the kernel, one product.
            kernel = kernel + jnp.einsum('r,rde->de', weights, self.pass_delta)
        logits = float32_einsum('...d,de->...e', wide, kernel, precision=precision)
        if weights is not None and weights.ndim > 1:
            logits = logits + pass_change(wide, self.pass_delta, weights, precision=precision)
        return capped_logits(logits, self.logit_softcap)

    def _activated(self, logits):
        if self.score_function == 'softmax':
            return expert_softmax(logits)
        if self.score_function == 'sqrtsoftplus':
            return sqrt_softplus(logits)
        return logistic(logits)

    def group_mask(self, selection):
        """True where an expert sits in one of a token's best groups.

        Patterned on `maxtext layers/moe.py:843` `expert_group_mask`, which
        scores a group by its two best experts. The groups are the expert index
        cut into `expert_groups` contiguous blocks, the layout DeepSeek's
        `n_group` means.
        """
        per_group = self.num_experts // self.expert_groups
        _, groups = jax.lax.top_k(self.group_scores(selection), self.groups_per_token)
        kept = jnp.sum(
            jax.nn.one_hot(groups, self.expert_groups, dtype=jnp.int32), axis=-2)
        return jnp.repeat(kept > 0, per_group, axis=-1)

    def group_scores(self, selection):
        """Each expert group's score, by which a token's best groups are chosen (`group_mask`): its
        best expert's selection score, or its two best's sum. `[..., expert_groups]`."""
        grouped = selection.reshape(*selection.shape[:-1], self.expert_groups,
                                    self.num_experts // self.expert_groups)
        if self.group_score == 'max':
            return jnp.max(grouped, axis=-1)
        best_two, _ = jax.lax.top_k(grouped, 2)
        return jnp.sum(best_two, axis=-1)

    @staticmethod
    def block_mask(selection, blocks, experts: int):
        """True where an expert is one of the `experts` best of its token's block: each block's score
        for an expert is its best token's selection score (the release's `block_routing`). `blocks`
        `[..., S]` numbers each row's blocks from 0 (`numbered_blocks`); a padding token, numbered -1,
        is a block of its own beside them, so it moves no real block's score. A row holds at most as
        many blocks as tokens, so its blocks' scores take the selection's own size, and each block's
        shortlist is written by index, never as a one-hot of its experts. Each row's tokens are read whole
        along the sequence (`whole_along`: an Explicit sequence axis's split gathered, row 17681's review), a
        block's tokens wherever along it they lie."""
        selection = whole_along(selection, selection.ndim - 2)
        *rows, length, count = selection.shape

        def row(scores, ids):
            ids = jnp.where(ids < 0, length, ids)
            best = jax.ops.segment_max(scores, ids, num_segments=length + 1)
            _, allowed = jax.lax.top_k(best, experts)
            kept = jnp.zeros((length + 1, count), bool).at[jnp.arange(length + 1)[:, None], allowed].set(True)
            return kept[ids]

        with typed_mesh(selection):
            flat = jax.vmap(row)(selection.reshape(-1, length, count),
                                 jnp.broadcast_to(blocks, (*rows, length)).reshape(-1, length))
        return flat.reshape(selection.shape)


def _streamed(x: jax.Array | Gathered, compute, *, hooked: bool = True
              ) -> tuple[jax.Array, jax.Array | None, dict]:
    """What a projection of `x` hands the GEMM template: its tokens, the rows it gathers of them (None for
    rows taken whole), and the prologue that scales the rows so read (`Gathered.scales`), formed in the
    compute dtype as `gathered` forms them in the tokens', the same arithmetic where the two are one. Rows
    of tokens in another dtype, or for a product that takes no prologue (not `hooked`: a packed matrix's,
    `gemm._packed_gemm`), are gathered and scaled in theirs, then rounded once to the product's. Rows read
    where they lie take their inverse where the dispatch states it (`Gathered.by_token`, `gemm.gemm`'s
    `gathered`); a packed matrix's product, which takes none, reads them gathered with their reverse
    (`gathered`), no scatter of their cotangent."""
    if not isinstance(x, Gathered):
        return x, None, {}
    back = {} if x.by_token is None else {'gathered': x.by_token}
    if x.scales is None and (hooked or x.by_token is None):
        return x.tokens, x.rows, back
    if x.scales is None or x.tokens.dtype != compute or not hooked:
        return gathered(x), None, {}
    return x.tokens, x.rows, {'prologue': Hook(_scaled, (Side(x.scales.astype(x.tokens.dtype), ('rows',)),)),
                              **back}


def _scaled(rows: jax.Array, scales: jax.Array) -> jax.Array:
    """A scaled stream's rows, each times its scale (`_streamed`'s prologue)."""
    return rows * scales[:, None]


@runtime_checkable
class AcceptsMxFp8[Parameters](Protocol):
    """An expert projection callback that consumes carried `formats.MxFp8` rows directly on non-differentiated
    wired exchanges instead of decoding back to float and re-quantizing (row 17855)."""

    accepts_mxfp8: ClassVar[bool]

    def __call__(self, tokens: jax.Array | formats.MxFp8, sizes: jax.Array, expert_ids: jax.Array,
                 parameters: Parameters) -> "Projected": ...


def _projection_dtype(x, *matrices, dtype):
    """Promote the types of the decoded operands without decoding or
    allocating scalar stand-ins for a packed matrix or wired rows."""
    if dtype is None:
        rows = x.tokens if isinstance(x, Gathered) else x
        source = jnp.bfloat16 if isinstance(rows, formats.MxFp8) else rows
        dtype = jnp.result_type(source, *(w.dtype if isinstance(w, formats.NvFp4) else w
                                           for w in matrices))
        if not jnp.issubdtype(dtype, jnp.inexact):
            dtype = jnp.promote_types(dtype, jnp.float32)
    return canonicalize_dtype(dtype=dtype)


def _plain_rows(x: jax.Array | Gathered | formats.MxFp8, compute: Dtype) -> jax.Array | Gathered:
    return x.decoded(compute) if isinstance(x, formats.MxFp8) else x


def expert_projection(x: jax.Array | Gathered | formats.MxFp8, kernel: jax.Array | formats.NvFp4 | Layered,
                      group_sizes: jax.Array, dtype: Dtype | None, implementation: str,
                      precision: PrecisionLike, bias: jax.Array | None = None,
                      scatter: jax.Array | Combined | None = None,
                      tensor_scale: jax.Array | None = None, recipe: bool = True,
                      contiguous: bool = False) -> jax.Array:
    """The grouped matmul of `x`'s expert-sorted rows, `[rows, in]`, through
    each expert's matrix in `kernel`, `[experts, in, out]`, `group_sizes`
    counting each expert's leading rows, under one precision contract for both
    dispatches. A `Layered` kernel is read at its layer of its stack, in place.

    Operands cast to `dtype` (flax's promotion when None), every contraction
    accumulates in at least fp32 and rounds once to the compute dtype, so a
    split width rounds no partial sum. The tangent is `dx @ Q(kernel) + Q(x) @
    dkernel` with `Q` the rounded operands: a kernel gradient keeps the master
    dtype, an input gradient its input's, both accumulating over the widest of
    the compute, input and kernel dtypes, whatever the placement. `bias`, each
    expert's `[experts, out]` where given, is added to its rows' fp32 sums
    before their one rounding (the template's epilogue, which reads it at each
    row's expert: row 3963), rounded to the compute dtype as an operand is, its
    gradient summed over each expert's rows in at least fp32 before it meets
    the bias's own dtype. `Gathered` rows are read where they lie (`gemm.gemm`'s `gather`, at a stack's
    layer too), scaled in the product's prologue (`_streamed`), but by a run's recipe, which takes them
    gathered; with `scatter`, each output row lands at its entry's row (`gemm.gemm`'s `scatter`, a
    permutation). `tensor_scale`, the rows' NVFP4 tensor scale under a delayed-scaling recipe that takes the
    experts (`ExpertLinear.history`, `projections.recipe_projection`'s), which it requires (row 12721); none
    where not `recipe` (an adapter's factors', `expert_low_rank`, which train in the compute dtype).
    `contiguous`, a bank laid with each expert's depth contiguous, is read where it lies (`_laid`).

    `gemm.gemm` selects each grouped launch where it runs. Both 'auto' and
    'pallas' use this selection. 'xla' forces ragged dot, also the CPU route.
    `generation.chosen(grouped_matmul=...)` requests a particular kernel
    and raises `selection.KernelRefused` if that launch cannot run the call.
    """
    stack, layer = (kernel.stack, kernel.layer) if isinstance(kernel, Layered) else (kernel, None)
    packed = isinstance(stack, formats.NvFp4)
    compute = _projection_dtype(x, stack, *(() if bias is None else (bias,)), dtype=dtype)
    with projection_role("experts"):
        if recipe and recipe_role() is not None and not packed:
            recipe_rows = x if isinstance(x, formats.MxFp8) else jnp.asarray(gathered(x), compute)
            taken = projections.recipe_projection(
                recipe_rows, stack if layer is None else stack[layer], group_sizes,
                out_dtype=compute, bias=None if bias is None else rounded_operand(bias, compute),
                tensor_scale=tensor_scale, rounded_to=compute)
        else:
            taken = None
    if taken is not None:
        return _scattered(taken, scatter)
    tokens, rows, prologue = _streamed(_plain_rows(x, compute), compute, hooked=not packed)
    with _named(implementation):
        # A combined call's product weighs its rows in its own launch's call but where packed, of a stacked
        # layer or biased (`combined.Combined`'s), whose rows are summed after (`_combined_with`).
        apart = _sums_after(scatter, packed or layer is not None or bias is not None)
        out = gemm.gemm(tokens, _laid(stack, contiguous), group_sizes, compute=compute, out_dtype=compute,
                        precision=precision, transpose_rhs=contiguous, layer=layer, gather=rows,
                        scatter=None if apart else scatter, **prologue, **_biased(bias, compute))
        return _combined_with(out, scatter) if isinstance(scatter, Combined) and apart else out


def _biased(bias: jax.Array | None, compute) -> dict:
    """The template's epilogue adding each expert's bias to its rows' sums (`expert_projection`): the bias
    rounded to `compute` as an operand is, held in at least fp32, so its gradient sums each expert's rows so
    before it meets the bias's dtype (`rounded_operand`)."""
    if bias is None:
        return {}
    work = jnp.result_type(bias.dtype, compute, jnp.float32)
    held = jnp.asarray(rounded_operand(bias, compute)).astype(work)
    return {'epilogue': Hook(_plus_bias, (Side(held, ('groups', 'columns')),))}


def _plus_bias(acc: jax.Array, bias: jax.Array) -> jax.Array:
    """An expert's rows' sums plus its bias, before their one rounding (`_biased`)."""
    return acc + bias


def paired_projections(x: jax.Array | Gathered, first: jax.Array | Layered, second: jax.Array | Layered,
                       group_sizes: jax.Array, dtype: Dtype | None, implementation: str,
                       precision: PrecisionLike) -> tuple[jax.Array, jax.Array]:
    """`expert_projection` of the same rows through two expert matrices of one shape (a gate's and an up
    projection's), as one paired product (`gemm.gemm`'s `paired`): a launch that takes the pair reads
    the rows once for both, and the call hands the two products on apart where its launch takes none
    (`grouped_matmul._mosaic_takes`), each under `expert_projection`'s law. On an H100 the pair took 0.79
    to 1.0 of the two products' time at the routings of DeepSeek-V3, Qwen3-30B-A3B and GPT-OSS-20B, its
    outputs theirs bit for bit (FS-3699-PAIRED2-h100, ledger 3699). Both products take one compute dtype,
    the rows' and both matrices' however a matrix is held; two stacks read at one layer index (`Layered`,
    the same index: `ExpertMLP`'s kernels, `_one_layer`) pair at it, read in place, and stacks read at two
    indices each at its own. `Gathered` rows are read and scaled where they lie, as `expert_projection`
    reads them."""
    compute, paired = _paired(x, first, second, dtype)
    first_rows, second_rows = (_apart(x, (first, second), group_sizes, compute, implementation, precision)
                               if paired is None else
                               _paired_call(paired, group_sizes, compute, implementation, precision))
    return first_rows, second_rows


def gated_experts(x: jax.Array | Gathered | formats.MxFp8, gate: jax.Array | Layered, up: jax.Array | Layered,
                  down: jax.Array | Layered, group_sizes: jax.Array, dtype: Dtype | None, implementation: str,
                  precision: PrecisionLike, activation: GatedActivation, limit: float | None,
                  scatter: jax.Array | Combined | None = None,
                  scales: tuple[jax.Array | None, ...] | None = None,
                  noted: Callable[[jax.Array], None] | None = None,
                  adapted: Callable[..., jax.Array] | None = None, contiguous: bool = False) -> jax.Array:
    """A gated expert MLP's output (gate, up and down projections of `x`'s expert-sorted rows, the gated
    product of `activation` between them, clamped by `limit`), as `dew.nn.gated_mlp.fused_products` runs a
    dense one (row 1376): the gate and up projections one paired product, their roundings and their gated
    product its epilogue (`activations.gated_hook`: the product's arithmetic on the tile, no launch of its
    own), the gate's and up's kept under the names a remat policy reads (`Residual.GATE_PROJ`,
    `Residual.UP_PROJ`); the down projection's prologue that gated product of the kept roundings, the
    epilogue's output its formed value (`gemm.gemm`'s `applied`). So neither backward recomputes the pair:
    the paired product's reads its kept roundings, the down projection's its prologue's operands, which a
    policy saving the two names keeps. The gated product's gradient is `gated_hook`'s portable one (its
    activation rounded to the compute dtype, as `GatedMLP`'s fused products take it), check 1 against
    float64 and bitwise the unfused hook's; a dense layer's standalone `norm_swiglu` launch multiplies by
    the unrounded fp32 activation, a bf16 ulp apart where they differ. It runs so where the gated MLP's
    selector chooses its fused kernel for the grouped call (`gated_mlp.fuses_grouped`, row 12847): where
    its price on the target takes it (`gated_mlp.priced`) or the block names it
    (`generation.chosen(gated_mlp='fused')`), and its requirements hold. Where the
    selector takes it apart, or a requirement hands it off (the pair runs apart, `paired_projections`; the
    down projection takes no prologue, a packed bank's NVFP4 product or a run's recipe that takes the
    experts, `expert_projection`;
    the gated product's hook lowers on no launch's epilogue, a `Situ`, an exact GELU's erfc), each
    projection runs on its own and the gated product between them (`gated_product`), but where the run's
    recipe takes all three as one chain (`_recipe_chain`). Every arm's output the compute dtype's.
    `scatter`, `expert_projection`'s. `scales`, the gate's, up's and down's delayed-scaling NVFP4 tensor
    scales (`ExpertLinear.history`, row 12721) where a run's delayed recipe takes the experts, which runs
    them apart, and `noted`, what takes the down projection's rows (their gated product) as its recipe reads
    them. `adapted(index, rows, out, scatter=None)` adds an adapter's update to each projection's output
    (`ExpertProjection.updates`), which no pair, chain or fused product holds: those run apart."""
    compute, paired = _paired(x, gate, up, dtype)
    down_stack, down_layer = (down.stack, down.layer) if isinstance(down, Layered) else (down, None)
    hook = (None if isinstance(activation, Situ) or separate_activation(activation)
            else gated_hook(activation, limit))
    gate_stack = gate.stack if isinstance(gate, Layered) else gate
    # Fused where the gated MLP's selector chooses it (`gated_mlp.GATED_MLP`, row 12847):
    # the pair one product of a layer the down projection's, which takes the gated product as its prologue
    # (no recipe's that takes the experts; an NVFP4 bank's as its formed rows, `gemm.gemm`'s, row 16680),
    # the hook lowering on the template's launches.
    packed = isinstance(gate_stack, formats.NvFp4)
    with _named(implementation):
        # Asked of every call, one whose pair runs apart among them, so the selector reports each grouped
        # MLP's route. A packed bank's matrices are its codes, of no product's shape a launch reads (`None`):
        # a packed pair's no launch of the template's, a packed down bank's the packed launch fused or apart.
        # Asked of the calls the chain makes: its tokens and the gathered rows' indices, its group sizes, the
        # down projection's scatter and the layer of a stack of layers (`_paired_call`'s); whole where those
        # launches read every operand whole as placed (`launched_whole`), which their shapes cannot say: the
        # pair's streamed rows, scales and stacks (`_paired`), the down stack, the sizes and the scatter.
        # The pair's own operands where it pairs (`_streamed`'s: rows gathered and scaled ahead of it read
        # whole, else its tokens, the rows it gathers and the prologue scaling them), as its launch reads
        # them.
        tokens, rows, prologue = (paired[:3] if paired is not None else
                                  (x.tokens, x.rows, {}) if isinstance(x, Gathered) else
                                  (x.codes, None, {}) if isinstance(x, formats.MxFp8) else (x, None, {}))
        # A combined call's rows land in their own order (`combined.Combined`): no permutation's stores.
        permutation = None if isinstance(scatter, Combined) else scatter
        fused = fuses_grouped(
            jax.ShapeDtypeStruct(tokens.shape, compute),
            None if packed else (jax.ShapeDtypeStruct(gate_stack.shape, compute),
                                 None if isinstance(down_stack, formats.NvFp4) else
                                 jax.ShapeDtypeStruct(down_stack.shape, compute)),
            precision, None if isinstance(activation, Situ) else (activation, limit),
            paired=paired is not None and down_layer is paired[-1],
            down_prologue=not _recipe_takes_experts(down_stack),
            whole=launched_whole(paired, down_stack, group_sizes, permutation), group_sizes=group_sizes,
            gather=rows, scatter=permutation, layer=down_layer, prologue=prologue.get('prologue'),
            adapted=adapted is not None)
    # The selector fuses a pair alone, of a gated product with a hook and no adapter's update (its `paired`,
    # `hook` and `unadapted` requirements).
    if paired is None or hook is None or not fused:
        if (hook is not None and scales is None and noted is None and adapted is None
                and (chained := _recipe_chain(x, (gate, up, down), hook, group_sizes, compute)) is not None):
            return _scattered(chained, scatter)
        gate_scale, up_scale, down_scale = scales or (None, None, None)
        gate_rows, up_rows = (_apart(x, (gate, up), group_sizes, compute, implementation, precision,
                                     (gate_scale, up_scale), contiguous)
                              if paired is None else
                              _paired_call(paired, group_sizes, compute, implementation, precision,
                                           contiguous=contiguous))
        if adapted is not None:
            gate_rows, up_rows = adapted(0, x, gate_rows), adapted(1, x, up_rows)
        gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                              checkpoint_name(up_rows, Residual.UP_PROJ))
        hidden = named_gated_product(gated_product(activation)(*swiglu_clamped(gate_rows, up_rows, limit)))
        if noted is not None:
            noted(hidden)

        def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
            return _computed(expert_projection(
                hidden, down, group_sizes, compute, implementation, precision, scatter=landed,
                tensor_scale=down_scale, contiguous=contiguous), compute)

        return down_rows(scatter) if adapted is None else adapted_rows(adapted, 2, hidden, down_rows, scatter)
    gate_rows, up_rows, hidden = _paired_call(
        paired, group_sizes, compute, implementation, precision, epilogue=rounded_gated(hook, compute),
        named=(Residual.GATE_PROJ, Residual.UP_PROJ, None), contiguous=contiguous)
    # Named where a remat policy reads them too, as the down projection's operands (`fused_products`).
    gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                          checkpoint_name(up_rows, Residual.UP_PROJ))
    with _named(implementation):
        # A packed down bank's or a stacked layer's product takes no combine in its call (`_sums_after`).
        apart = _sums_after(scatter, down_layer is not None or isinstance(down_stack, formats.NvFp4))
        out = gemm.gemm(gate_rows, _laid(down_stack, contiguous), group_sizes, compute=compute,
                        out_dtype=compute, precision=precision, transpose_rhs=contiguous, layer=down_layer,
                        scatter=None if apart else scatter,
                        prologue=Hook(hook, (Side(up_rows, ('rows', 'depth')),)), applied=hidden,
                        applied_name=kept_gated_product(explicit=permutation is not None))
    return _computed(_combined_with(out, scatter) if isinstance(scatter, Combined) and apart else out,
                     compute)


def low_rank_added(out: jax.Array, x: jax.Array | Gathered | formats.MxFp8, update: LowRank | None,
                   sizes: jax.Array, dtype: Dtype, implementation: str, precision: PrecisionLike,
                   scatter: jax.Array | None = None) -> jax.Array:
    """`out`, an expert bank's product (`expert_projection`) of the rows `x`, with an adapter's low-rank
    `update` of the same rows added where given, `sizes` counting its groups' (an adapter set's an expert's
    adapters apart), each output row where `scatter` places the product's: its factors' products no
    recipe's, read as stored, its dropout's rows whole."""
    if update is None:
        return out

    def project(rows, factor: jax.Array, counts: jax.Array, scatter: jax.Array | None = None) -> jax.Array:
        return expert_projection(rows, factor, counts, dtype, implementation, precision, scatter=scatter,
                                 recipe=False)

    return update.added(out, x if update.key is None else _whole_rows(x, dtype), project, sizes, scatter)


def adapted_rows(adapted: Callable[..., jax.Array], index: int, rows, product: Callable[..., jax.Array],
                 scatter: jax.Array | Combined | None) -> jax.Array:
    """A last projection's `product` of `rows` with its adapter's update (`adapted`, at its `index`) added to
    each expert's rows, each landed at its slot where `scatter` places them: where `scatter` weighs and sums
    them into their tokens (`Combined`), the update joins each row before that one combine, which adds its
    `initial` (a mixture's shared experts' output) once; an update combined apart added it again (row
    19312)."""
    landed = None if isinstance(scatter, Combined) else scatter
    out = adapted(index, rows, product(landed), landed)
    return _scattered(out, scatter) if isinstance(scatter, Combined) else out


def _apart(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array, compute: Dtype,
           implementation: str, precision: PrecisionLike,
           scales: tuple[jax.Array | None, ...] | None = None, contiguous=False) -> tuple[jax.Array, ...]:
    """`expert_projection` of `x` through each of `kernels` on its own, at its delayed-scaling NVFP4 tensor
    scale of `scales` where given, each output the compute dtype's; under a run's recipe that takes them all
    with no delayed scale, one recipe product of their columns side by side (`_recipe_joined`)."""
    scales = scales or (None,) * len(kernels)
    if all(scale is None for scale in scales) and (
            joined := _recipe_joined(x, kernels, group_sizes, compute)) is not None:
        return joined
    return tuple(_computed(expert_projection(x, kernel, group_sizes, compute, implementation, precision,
                                             tensor_scale=scale, contiguous=contiguous), compute)
                 for kernel, scale in zip(kernels, scales, strict=True))


def _recipe_joined(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array,
                   compute: Dtype) -> tuple[jax.Array, ...] | None:
    """`expert_projection`'s recipe product of `x` through every one of `kernels` as one product of their
    columns side by side (`projections.recipe_joined`): the rows gathered, laid in whole blocks and quantized
    once for them all (an expert MLP's gate and up), the masters' values the compute dtype's where the
    quantization reads them (`rounded_to`), where the run's recipe takes them; None elsewhere (no recipe, one
    it leaves, a packed bank's own product), each then its own projection."""
    if recipe_role() is None or (matrices := _recipe_matrices(kernels)) is None:
        return None
    with projection_role("experts"):
        rows = x if isinstance(x, formats.MxFp8) else jnp.asarray(gathered(x), compute)
        joined = projections.recipe_joined(rows, matrices, group_sizes, out_dtype=compute,
                                           rounded_to=compute)
    return None if joined is None else tuple(_computed(each, compute) for each in joined)


def _recipe_chain(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, hook: Callable,
                  group_sizes: jax.Array, compute: Dtype) -> jax.Array | None:
    """A gated expert MLP's output of `x` through its gate, up and down `kernels` as one chain of the run's
    recipe (`projections.recipe_chain`: the gate and up one product of the rows laid in each group's
    blocks, the hidden activation `hook`'s, quantized in one launch reading both, then the down product),
    the masters' values the compute dtype's where its quantizations read them (`rounded_to`), the gate's
    and up's products kept under the names a remat policy reads, and its hidden activation where the rung
    retains the gated product (`chain_names`), where the recipe takes the chain; None elsewhere (no recipe,
    one taking no chain or none keeping the hidden activation, a packed bank), each projection then its own
    (`_recipe_joined`, `expert_projection`)."""
    if recipe_role() is None or (matrices := _recipe_matrices(kernels)) is None:
        return None
    gate, up, down = matrices
    with projection_role("experts"):
        rows = x if isinstance(x, formats.MxFp8) else jnp.asarray(gathered(x), compute)
        chained = projections.recipe_chain(rows, up, down, hook, out_dtype=compute, gate=gate,
                                           group_sizes=group_sizes, names=chain_names(grouped=True),
                                           rounded_to=compute)
    return None if chained is None else _computed(chained, compute)


def _recipe_matrices(kernels: tuple) -> tuple[jax.Array, ...] | None:
    """Each of `kernels`' matrices as a recipe's product reads them, a stack's at its layer; None where any
    is a packed bank, its own product's."""
    matrices = []
    for kernel in kernels:
        stack = kernel.stack if isinstance(kernel, Layered) else kernel
        if isinstance(stack, formats.NvFp4):
            return None
        matrices.append(stack[kernel.layer] if isinstance(kernel, Layered) else stack)
    return tuple(matrices)


def _paired_call(paired: tuple, group_sizes: jax.Array, compute: Dtype, implementation: str,
                 precision: PrecisionLike, *, epilogue=None, named: tuple = (), contiguous=False) -> tuple:
    """The paired product `_paired` describes (`paired`), its outputs the compute dtype's: the two products,
    or what `epilogue` makes of their accumulators, `named` naming them (`gemm.gemm`'s)."""
    tokens, rows, prologue, first_stack, second_stack, layer = paired
    count = len(named) if named else 2
    hooks = {} if epilogue is None else {"epilogue": Hook(epilogue), "named": named}
    with _named(implementation):
        outputs = gemm.gemm(tokens, _laid(first_stack, contiguous), group_sizes, compute=compute,
                            out_dtype=compute, out_dtypes=(compute,) * count, precision=precision,
                            transpose_rhs=contiguous, paired=_laid(second_stack, contiguous), layer=layer,
                            gather=rows, **prologue, **hooks)
    return tuple(_computed(output, compute) for output in outputs)


def _laid(stack, contiguous: bool):
    """An expert `stack` as it lies: `[..., width, depth]` where depth-contiguous (`transpose_rhs`)."""
    return jnp.swapaxes(stack, -1, -2) if contiguous else stack


def _computed(output: jax.Array, compute: Dtype) -> jax.Array:
    """A projection's output in the compute dtype, whichever arm made it: paired or apart, its dtype the
    same (a no-op where it already is)."""
    return output.astype(compute)


def _paired(x: jax.Array | Gathered | formats.MxFp8, first: jax.Array | Layered, second: jax.Array | Layered,
            dtype: Dtype | None) -> tuple[Dtype, tuple | None]:
    """The compute dtype of a paired product of `first` and `second` over `x` (`paired_projections`: the
    rows' and both matrices' however a matrix is held), and what the product takes: the template's tokens,
    the rows it gathers and its prologue (`_streamed`), both stacks and the layer read; None where the two
    run apart: matrices of two layer indices (or a stack's layer beside a matrix), a
    packed bank (its product the NVFP4 one, which pairs with none), or a run's low-precision recipe that
    takes the experts (`recipe_refusal`); experts the recipe leaves pair as without one."""
    (first_stack, layer), (second_stack, second_layer) = (
        (kernel.stack, kernel.layer) if isinstance(kernel, Layered) else (kernel, None)
        for kernel in (first, second))
    compute = _projection_dtype(x, first_stack, second_stack, dtype=dtype)
    if (layer is not second_layer or isinstance(first_stack, formats.NvFp4)
            or isinstance(second_stack, formats.NvFp4) or _recipe_takes_experts(first_stack)):
        return compute, None
    tokens, rows, prologue = _streamed(_plain_rows(x, compute), compute)
    return compute, (tokens, rows, prologue, first_stack, second_stack, layer)


def _one_layer(kernels: tuple) -> tuple:
    """An `ExpertMLP`'s kernels as its projections read them: a bank's (`Layered`) every one at the first's
    layer index. They are one layer's by construction (`at_iteration` writes the iteration's index beside
    every kernel of the run), which the dispatch hands on as a tracer a kernel (`derivatives.span`), so the
    gate and up projections pair at that one index (`paired_projections`)."""
    if not all(isinstance(kernel, Layered) for kernel in kernels):
        return kernels
    layer = kernels[0].layer
    return tuple(Layered(kernel.stack, layer) for kernel in kernels)


def narrowed_before_dispatch(kernel: jax.Array | formats.NvFp4 | Layered, compute: Dtype) -> bool:
    """Whether an expert bank's stored matrix (`ExpertMLP`'s, `gpt_oss.GptOssExperts`') is cast to `compute`
    before its dispatch reads it: where its float dtype is wider (`programs.narrower`, the rule narrow copies
    and gathers read), outside the dispatch's custom derivative (`_stored_primal`), as a dense projection's
    kernel is cast before its product, through the step's copy where it holds one
    (`dew.nn.copies.read_narrow`). A cast inside, each product's (`gemm.gemm`'s), ran once in the forward and
    again in the backward and its recompute, every step, and no copy could take its place; a gathered loop
    gathered a copy no read took (row 16824). A bank read in place (`Layered`, whose layer the product reads
    where it lies), a packed bank and a matrix a run's low-precision recipe takes (`_recipe_takes_experts`,
    its gradient the master's) are read as stored."""
    return (isinstance(kernel, jax.Array) and narrower(jnp.dtype(compute), kernel.dtype)
            and not _recipe_takes_experts(kernel))


def _recipe_takes_experts(matrix: jax.Array | formats.NvFp4) -> bool:
    """Whether the run's low-precision recipe takes experts of `matrix`'s widths (`recipe_refusal`), in the
    experts' role `expert_projection` multiplies them in, whatever role its caller traces in: never a packed
    bank's, its checkpoint's own codes, frozen, its product the NVFP4 one under any recipe (as
    `expert_projection` multiplies one)."""
    if isinstance(matrix, formats.NvFp4):
        return False
    with projection_role("experts"):
        return projections.recipe_takes(*matrix.shape[-2:])


def kept_apart(kernels: tuple, kept: tuple[Kept | None, ...], updates: Iterable[LowRank | None],
               count: int, variants: int = 1) -> tuple[tuple, tuple[Kept | None, ...]]:
    """An expert layer's banks (`count` experts') and those of the experts an adapter trains whole (`kept`, a
    projection each, rounded to its bank's dtype as a merge holds them) that run apart from them
    (`kept_slices.beside_kept`): in a draw, whose bits are the composed bank's where no recipe scales a bank
    and its rows as one tensor (`_scaled_whole`; a block's scales are its own expert's) and no update drops
    its rows; and an adapter set's (`variants`), whose adapters' own experts no one bank holds. Anywhere else
    none does, the banks holding them (`KeptSite.composed`)."""
    kept = tuple(None if own is None else own._replace(values=own.values.astype(kernel.dtype))
                 for own, kernel in zip(kept, kernels, strict=True))
    site = KeptSite.of(kept, count, variants)
    banks = [kernel.stack if isinstance(kernel, Layered) else kernel for kernel in kernels]
    if site is None or variants > 1 or (_cache.EXPERT_WIRE.value and not any(map(_scaled_whole, banks))
                                        and all(update is None or update.key is None for update in updates)):
        return kernels, kept
    return site.composed(kernels, [own.values for own in kept if own is not None], count), (None,) * len(kept)


def stated_updates(sites: tuple[LowRankSite | None, ...]) -> tuple[LowRankSite | None, ...]:
    """A projection's record of its banks' update `sites` (`ExpertProjection.updates`,
    `value_experts.ValueProjection.updates`): () where no bank has one, so its fused paths read it as none."""
    return sites if any(site is not None for site in sites) else ()


def _scaled_whole(matrix: jax.Array | formats.NvFp4) -> bool:
    """Whether the run's recipe takes experts of `matrix`'s widths under one scale a tensor
    (`projections.Recipe.tensor_scaled`: NVFP4's), which every expert's values and every row's share."""
    held = recipe_role()
    return (held is not None and projections.RECIPES[held[0].recipe].tensor_scaled
            and _recipe_takes_experts(matrix))


@contextlib.contextmanager
def inference_exchanges() -> Iterator[None]:
    """Trace the calls inside as draws (`_cache.EXPERT_WIRE`): a server's step and prefill, a sampler's
    generation, the boundaries that own them, each of which takes no derivative. An expert layer's exchange
    moves its rows there as its recipe's codes and scales (`ExpertMLP`, `rows_wire`); anywhere else, a
    training step writing a cache among them, as they are, whose weight gradient the recipe reads (row
    17329's EP review: a cache's write permission named no draw)."""
    with _cache.EXPERT_WIRE(new_value=True):
        yield


def rows_wire(first: jax.Array | Layered | formats.NvFp4, compute: Dtype, rows: Dtype) -> str | None:
    """The recipe (`WIRES`) whose quantization of an expert layer's rows its first projections read them
    through, which an exchange moves them as (`expert_dispatch`'s `wire`): the run's low-precision recipe
    where it takes experts of `first`'s widths (`_recipe_takes_experts`, never a packed bank's) and
    quantizes each row on its own, for floating rows rounded to the floating compute dtype on the sender
    before encoding (`_rounds`); None elsewhere, the rows moved as they are."""
    held = recipe_role()
    stack = first.stack if isinstance(first, Layered) else first
    if (held is None or held[0].recipe not in WIRES
            or not jnp.issubdtype(jnp.dtype(rows), jnp.floating)
            or not jnp.issubdtype(jnp.dtype(compute), jnp.floating)
            or not _recipe_takes_experts(stack)):
        return None
    return held[0].recipe


def _named(implementation: str) -> contextlib.AbstractContextManager:
    """The launch choice an expert projection's `implementation` names: XLA's ragged dot for 'xla', the
    template's own for 'auto' and 'pallas' (`expert_projection`); any other name is refused."""
    if implementation not in GROUPED_MATMULS:
        raise ValueError(f"implementation must be one of {list(GROUPED_MATMULS)}, got {implementation!r}")
    if implementation != 'xla':
        return contextlib.nullcontext()
    return generation.chosen(**{generation.Choice.GROUPED_MATMUL: 'xla'})




class ExpertLinear(nn.Module):
    """One matrix per expert, `[exp, in_features, features]`; `ExpertMLP`
    reads the kernel and projects tokens sorted by expert through
    `expert_projection`. `kernel_axes` are its logical axes, as its owner
    declares them where it makes it."""
    num_experts: int
    in_features: int
    features: int
    init_std: float | None = None  # normal std of every expert; None: per-expert lecun normal
    kernel_axes: LogicalAxes | None = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """One matrix per dispatched token, not one for every stored expert."""
        return projection_flops(lengths, self.in_features, self.features)

    def setup(self):
        if self.has_variable(BANKED_EXPERTS, 'kernel'):
            # A scanned decode over a bank hands the run's stack and the iteration's layer.
            self.kernel = Layered(self.get_variable(BANKED_EXPERTS, 'kernel'),
                                  self.get_variable(BANKED_EXPERTS, 'layer'))
            self.history = None
            return
        # With the expert dimension as a batch axis, fan_in is per expert and
        # every expert initialises like the matching Dense of a dense MLP. A served checkpoint's packed
        # bank stands in for it where its collection holds one (`dew.nn.dense.packed_matrix`).
        self.kernel = packed_matrix(self, 'kernel', lambda: self.param(
            'kernel',
            declared(normal_kernel(self.init_std, nn.initializers.variance_scaling(
                1.0, 'fan_in', 'truncated_normal', in_axis=-2, out_axis=-1,
                batch_axis=(0,)))['kernel_init'], self.kernel_axes),
            (self.num_experts, self.in_features, self.features), jnp.float32))
        # Its amax history under a delayed-scaling NVFP4 recipe that takes the experts (`dense.amax_history`,
        # row 12721), as a Dense holds its own; a packed bank the recipe never takes holds none.
        with projection_role("experts"):
            self.history = (None if isinstance(self.kernel, formats.NvFp4)
                            else amax_history(self, 'amax_history', (self.in_features, self.features)))

    def low_rank(self) -> LowRank | None:
        """An adapter's update of this bank's products (`dew.lora`, `expert_low_rank`); None for none."""
        return None

    def stacked(self) -> jax.Array | formats.NvFp4 | Layered:
        """The bank (`kept_slices.StackedLeaf`)."""
        return self.kernel

    def slice_axes(self) -> LogicalAxes | None:
        """The axes of the experts an adapter trains whole (`kept_slices.StackedLeaf`): a batch of the bank's
        matrices no mesh axis splits (`groups`), which its dispatch reads whole on every device."""
        return ('groups', *self.kernel_axes[1:]) if self.kernel_axes else None

    def kept(self) -> Kept | None:
        """The experts of this bank an adapter trains whole (`dew.lora`, `kept_slices`); None for none."""
        return None

    def variants(self) -> Variants | None:
        """The adapters a call's rows run over this bank under, of an adapter set of it (`dew.lora`); None
        where every row runs one."""
        return None


def bank_variants(banks: Iterable[ExpertLinear]) -> Variants | None:
    """The adapters a layer's rows run under, of an adapter set over any of its `banks`; None for none."""
    return next((found for bank in banks if (found := bank.variants()) is not None), None)


@dataclasses.dataclass(frozen=True)
class BankReads:
    """What an expert layer's dispatch reads of its banks (`ExpertLinear`, its projections in order) past
    their kernels, `ExpertMLP`'s and `value_experts.RoutedValues`' one wiring of them: the `kernels` as it
    reads them (`kept_apart`), each bank's adapter update (`ExpertLinear.low_rank`), the experts an adapter
    trains whole that run apart (`ExpertLinear.kept`) over their axes (`ExpertLinear.slice_axes`), and the
    adapters its rows run under (`ExpertLinear.variants`), of a layer of `count` experts."""

    kernels: tuple
    updates: tuple[LowRank | None, ...]
    kept: tuple[Kept | None, ...]
    slice_axes: tuple[LogicalAxes | None, ...]
    variants: Variants | None
    count: int

    @classmethod
    def of(cls, banks: Sequence[ExpertLinear], kernels: tuple, count: int) -> Self:
        """The reads of `banks`, `kernels` their kernels as the layer hands them to its dispatch."""
        updates = tuple(bank.low_rank() for bank in banks)
        variants = bank_variants(banks)
        kernels, kept = kept_apart(kernels, tuple(bank.kept() for bank in banks), updates, count,
                                   1 if variants is None else variants.count)
        return cls(kernels, updates, kept, tuple(bank.slice_axes() for bank in banks), variants, count)

    @property
    def each(self) -> int:
        """The groups an expert its dispatch counts: an adapter set's, one an adapter (`Variants`)."""
        return 1 if self.variants is None else self.variants.count

    @property
    def sites(self) -> tuple[LowRankSite | None, ...]:
        """The projection's record of the updates (`stated_updates`)."""
        return stated_updates(tuple(None if update is None else update.site for update in self.updates))

    @property
    def site(self) -> KeptSite | None:
        """The experts kept apart and each projection's own of them (`KeptSite.of`); None for none."""
        return KeptSite.of(self.kept, self.count, self.each)

    def leaves(self) -> tuple[jax.Array, ...]:
        """The dispatch's parameters after the kernels and their scales: each update's factors, then the kept
        experts' matrices."""
        return (*(leaf for update in self.updates if update is not None for leaf in update.leaves()),
                *(own.values for own in self.kept if own is not None))

    def axes(self, banks: Sequence[LogicalAxes]) -> tuple[LogicalAxes, ...]:
        """`leaves`' logical axes, `banks` each bank's kernel's; a kept matrix of a bank naming none whole."""
        return (*(axes for update, bank in zip(self.updates, banks, strict=True) if update is not None
                  for axes in update.axes(bank)),
                *(axes or () for own, axes in zip(self.kept, self.slice_axes, strict=True) if own is not None))


type Projected = tuple[jax.Array, tuple[jax.Array, ...]]
"""What an expert layer's projection hands its dispatch (`expert_dispatch`): a row per slot, and the
largest magnitude among the rows each of its projections holding a delayed-scaling NVFP4 history quantized
(`admitted_amax`), in its own order, () where none holds one: the dispatch takes the largest over its
calls, rounds and devices, and the layer records them (`dense.observed`, row 12721)."""


def admitted_amax(x: jax.Array | Gathered | formats.MxFp8, group_sizes: jax.Array,
                  compute: Dtype) -> jax.Array:
    """The largest magnitude among `x`'s rows a recipe's grouped product quantizes
    (`projections.recipe_projection`): those `group_sizes` admits, the first `sum(group_sizes)` as
    computed in `compute` (a slot capacity dropped, past them, it never quantizes), finite
    (`projections.nvfp4_amax`); its derivative none (row 12721)."""
    rows = _whole_rows(x, compute)
    admitted = jnp.arange(rows.shape[0]) < jnp.sum(group_sizes)
    return jax.lax.stop_gradient(projections.nvfp4_amax(jnp.where(admitted[:, None], rows, 0)))


def expert_dispatch[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        parameter_axes: Sequence[LogicalAxes], *,
        num_experts: int, dispatch: str, output_dtype: Dtype,
        input_weights: jax.Array | None = None, initializing: bool = False,
        capacity_factor: float | None = None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        sizes: jax.Array | None = None, combined: bool = False, initial: jax.Array | None = None,
        wire: str | None = None, wire_dtype: Dtype | None = None, variants: Variants | None = None
        ) -> Projected:
    """Run every routed token through its expert, and return the slots in
    token order, or with `combined` each token's slots weighed by `input_weights` and summed, after its
    `initial` row (`[..., width]`, a mixture's shared experts' output) where given: the sum's first term,
    rounded with the routes' once, its cotangent the token's own.

    `project` takes rows sorted by expert, group sizes, sorted ids and
    expert-major parameters with dimensions `parameter_axes`. Each output
    row has the projection's width. The dispatch also returns the largest
    magnitudes across calls, rounds and devices (`Projected`). Decode may
    index the banks in token order directly (`ExpertProjection.decode`).
    With `combined`, sum the weighted slots in at least fp32. Exchange
    rounds each shard's partial to the output dtype for transport, then
    adds the partials after the initial term (`_exchange_combined`).
    Otherwise `input_weights` scale each expert's input, as Llama 4 does. `x` is `[batch, length, width]` or
    `[tokens, width]`.

    `dispatch='auto'`, the default, is `'exchange'` on an expert mesh axis greater
    than one that divides the experts, where the experts stay in place, and
    `'global'` on any other (ledger 1711: on a 4-way expert mesh, global
    gathered 200,704 bytes of eight experts' weights a step, exchange moved
    4,096). `dispatch='global'` routes the tokens where they are, in a `shard_map` that
    holds them as the residual stream does, so each device runs its own rows
    through every expert on device-local rows, as the Pallas kernels need
    (MaxText's `sparse_matmul_route_and_compute`). `'exchange'` is expert
    parallelism with the expert axis manual: each device sends each shard
    owning experts its slots' rows in one `ragged_all_to_all` and takes them
    back in another (`_exchange_shard`), keeping every slot; a combined
    dispatch's tokens each once to each shard holding any of its experts, its
    slots summed there and one row a token returned (`_exchange_combined`);
    rows the batch axes do not divide are padded. Parameters enter in their stored shards and are
    gathered inside, so gradients leave reduce-scattered.

    `capacity_factor` drops as GShard and MaxText do (`capacity_positions`),
    the same slots under either dispatch and placement, and bounds what a shard
    receives. Parameters take part in at least fp32, so gradients sum across
    devices in fp32 and meet the master dtype once.

    `gathered_project`, `project` as it takes `Gathered` rows (`ExpertMLP`'s),
    is handed the slots of a dispatch that sorts them where they are and
    scales no input as the tokens, the rows each reads and the slots each
    lands at, no sorted copy of the tokens made, and returns its rows in slot
    order, no un-permute (row 1376).

    `sizes`, each expert's count of the slots `indices` routes `[E]` int32 where the routing's producer
    counted them in its own launch (`kernels.router.routed`'s `counted`, row 14176), are the group sizes a
    dispatch that sorts the slots where they are reads in place of counting them again, on one device or on
    a mesh whose every device holds every row. Where a device's slots are not the routing's whole (a
    capacity's dropped slots, an exchange's padding and its shards' counts, rows split over the devices),
    it counts its own, as without them.

    `variants`, an adapter set's rows: `project`'s groups are then each expert's adapters apart
    (`Variants.groups`), its sizes and ids theirs, the slots, their capacity and the shards that own them the
    experts' as without it.

    `wire`, a low-precision recipe (`WIRES`, `rows_wire`) derived automatically in draws when None: exchanges
    move rows as quantized codes and scales (`Wired`, sender-rounded to `wire_dtype` when stated) and decode
    them in the projection; differentiated calls and `wire=None` elsewhere move raw rows."""
    _checked_dispatch(x, indices, input_weights, initial, dispatch=dispatch, combined=combined, wire=wire)
    with typed_mesh(x):
        mesh = jax.sharding.get_abstract_mesh()
        shards = mesh.shape.get(EXPERT_AXIS, 1)
        dispatch = resolved_dispatch(dispatch, num_experts, shards)
        if dispatch == 'exchange' and not initializing and not exchanges(num_experts, shards):
            raise LayoutRefused("exchange dispatch needs an expert mesh axis greater than one "
                             "that divides num_experts")
        if (wire is None and dispatch == 'exchange' and not initializing and bool(_cache.EXPERT_WIRE.value)
                and parameter_axes and expert_bank(parameter_axes[0])
                and isinstance(parameters, tuple) and parameters
                and isinstance(parameters[0], (jax.Array, Layered, formats.NvFp4))
                and (wire_dtype is not None or jnp.dtype(x.dtype) == jnp.dtype(output_dtype))):
            wire = rows_wire(parameters[0], output_dtype if wire_dtype is None else wire_dtype, x.dtype)
        capacity = None
        # A dispatch of no slot queues none (`capacity_positions` reads a sequence's slots).
        if capacity_factor is not None and indices.size:
            positions, capacity = capacity_positions(indices, num_experts, capacity_factor)
            # A dropped slot takes the sentinel id past the last expert, which
            # no group counts and no bucket sends.
            indices = jnp.where(positions < capacity, indices, num_experts)
            # Its dropped slots are counted by no group: the routing's counts no longer its slots'.
            sizes = None
        each = 1 if variants is None else variants.count
        if variants is not None:
            indices, sizes = variants.groups(indices, num_experts), None
        if capacity == 0 or not indices.size:
            return _admitted_none(project, x, indices, parameters, groups=num_experts * each,
                                  output_dtype=output_dtype, combined=combined, initial=initial)
        # The slots and their counts where given, as one argument the dispatch's rule holds undifferentiated.
        routing = indices if sizes is None else (indices, sizes)
        run = functools.partial(
            _dispatched, project, parameter_axes=parameter_axes, num_experts=num_experts, variants=each,
            dispatch=dispatch, output_dtype=output_dtype, initializing=initializing,
            capacity=capacity, gathered_project=gathered_project, combined=combined, wire=wire,
            wire_dtype=wire_dtype)
        if pipeline_stages() > 1:
            # A pipeline's stages trace the dispatch inside their own manual
            # axes, which a jvp rule traced outside them cannot hold.
            return run(x, routing, parameters, input_weights, initial)
        reader = (gathered_project if combined and dispatch != 'exchange' and not initializing
                  and isinstance(gathered_project, ExpertProjection) else None)
        at_rung = functools.partial(_at_rung, run, RECOMPUTED.value, RETAINED.value, OFFLOADED.value,
                                    reader=reader, dropped=capacity is not None)
        return _stored_primal(at_rung, x, routing, parameters, input_weights, initial)


def _checked_dispatch(x: jax.Array, indices: jax.Array, input_weights: jax.Array | None,
                      initial: jax.Array | None, *, dispatch: str, combined: bool, wire: str | None) -> None:
    """Refuse an `expert_dispatch` its arguments do not describe: a wire no recipe names, a dispatch of no
    known kind, routing of other tokens or weights, a combine without weights, an initial term of no
    combined sum of these tokens."""
    if wire is not None and wire not in WIRES:
        raise ValueError(f"an exchange's wire is a recipe of {WIRES}, whose quantization of a row is its "
                         f"own, got {wire!r}")
    if dispatch not in EXPERT_DISPATCHES:
        raise ValueError(f"dispatch must be one of {EXPERT_DISPATCHES}, got {dispatch!r}")
    if indices.shape[:-1] != x.shape[:-1] or (
            input_weights is not None and input_weights.shape != indices.shape):
        raise ValueError(f"routing {indices.shape} does not describe tokens {x.shape}")
    if combined and input_weights is None:
        raise ValueError("a combined dispatch sums each token's slots by their weights, `input_weights`")
    if initial is not None and (not combined or initial.shape[:-1] != x.shape[:-1]):
        raise ValueError(f"an initial term {initial.shape} starts a combined dispatch's sum of each of the "
                         f"tokens {x.shape} (`combined`)")


def _admitted_none(project: Callable, x: jax.Array, indices: jax.Array, parameters, *, groups: int,
                   output_dtype: Dtype, combined: bool, initial: jax.Array | None) -> Projected:
    """`expert_dispatch`'s output where it admits no slot (a capacity keeping none of a sequence too short for
    its experts at its factor, or no token): each token's initial term (`combined`'s, a mixture's shared
    experts'), else zeros, as wide as `project`'s rows, placed as a dispatch's map places its output (the
    tokens' or the slots' logical placement, `_dispatched`), and the largest magnitude each of its projections
    quantized, of no row, zero; no slot exchanged, sorted or projected (row 17671: an exchange of no
    admitted slot divided its rows by its empty share)."""
    rows, observed = jax.eval_shape(project, jax.ShapeDtypeStruct((1, x.shape[-1]), x.dtype),
                                    jax.ShapeDtypeStruct((groups,), jnp.int32),
                                    jax.ShapeDtypeStruct((1,), jnp.int32), parameters)
    width = rows.shape[-1]
    positions = ('activation_batch', 'activation_length')[:x.ndim - 1]
    if combined:
        out = (jnp.zeros((*x.shape[:-1], width), output_dtype) if initial is None
               else initial.astype(output_dtype))
        spec = logical_spec((*positions, 'activation_embed'), out.shape)
    else:
        out = jnp.zeros((*indices.shape, width), output_dtype)
        spec = P(*logical_spec((*positions, None), indices.shape), None)
    if not jax.sharding.get_abstract_mesh().empty:
        (out,) = placed_for_map((spec,), (constrained(out, spec),), spec_axes(spec))
    return out, tuple(jnp.zeros(each.shape, each.dtype) for each in observed)


def _grouped_chosen(run, operands) -> bool:
    """A grouped binding with a matching launch pin or admitted measured pick.
    Probe the dispatch abstractly only while the caller supplies either."""
    from dew.nn.kernels import grouped_matmul, tuning

    if not _cache.KERNEL_PINS.value and not tuning.reads_picks():
        return False
    with gemm.unbuilt(), grouped_matmul.weighed() as calls, generation.routes(alone=True):
        jax.eval_shape(run, *operands)
    return any(op.chosen(ba) is not None for call, _ in calls
               for op, ba in call.bound.values() if isinstance(op, grouped_matmul.MosaicGmm))


def _at_rung(run, recomputed: tuple[str, ...] | None, retained: tuple[str, ...],
             offloaded: tuple[str, ...], *operands, reader, dropped: bool):
    """Trace the launch and its delayed JVP under the same immutable residual policy. A checkpoint
    can linearize the stored primal after the layer that requested its expert activations has returned."""
    with recomputing(recomputed, retained=retained, offloaded=offloaded):
        if reader is not None and _cache.EXPERT_WIRE.value:
            # Weigh the whole banks before the grouped dispatch gathers
            # any tensor partition the active routes can use in place.
            x, routing, parameters, weights, initial = operands
            ids = routing[0] if isinstance(routing, tuple) else routing
            plan = reader.decode(x, ids, parameters, weights, initial, dropped=dropped)
            if plan is not None and not _grouped_chosen(run, operands):
                return plan(), ()
        return run(*operands)


def _stored(run, x, indices, parameters, input_weights, initial):
    """Read the banks in the dispatch's dtype (`narrowed_before_dispatch`).
    The transpose sums gradients over devices in that same dtype."""
    return run(x, indices, parameters, input_weights, initial)


def _stored_meaning(*operands):
    """Even inside generation, differentiate the grouped program at every order."""
    with _cache.EXPERT_WIRE(new_value=False):
        return _stored(*operands)


def expert_compute_dtype(x: jax.Array, *parameters: "jax.Array | formats.NvFp4",
                         dtype: Dtype | None) -> Dtype:
    """The dtype an expert layer computes in: `dtype` when the model names
    one, else flax's promotion of the stream and the parameters, except that
    16-bit parameters are never widened. A wider stream then rounds to them
    and every product accumulates in fp32, as a bf16 checkpoint's reference
    runs it; promoted, each layer's experts were copied to fp32, 14.35 GiB
    of live temporaries serving gpt-oss-20b over four RTX 3090s."""
    compute = _projection_dtype(x, *parameters, dtype=dtype)
    stored = {parameter.dtype for parameter in parameters}
    if dtype is None and len(stored) == 1:
        (kind,) = stored
        # Narrower than the stream, not than the promotion: a bf16 stream over
        # fp16 experts promotes to fp32, and fp16 would overflow its values.
        if (jnp.issubdtype(kind, jnp.floating) and jnp.issubdtype(x.dtype, jnp.floating)
                and jnp.finfo(kind).bits < jnp.finfo(x.dtype).bits):
            return kind
    return compute


def _formed(dx, d_indices, dparameters, dweights, dinitial) -> tuple:
    """`_stored_primal`'s tangents through the rule's dual (`with_tangents_formed_at`, `x` the first, the
    experts' parameters, the input weights and the initial term the rest): reverse mode returns `x`'s
    cotangent only with the experts' gradients formed."""
    leaves, tree = jax.tree.flatten((dx, dparameters, dweights, dinitial),
                                    is_leaf=lambda leaf: isinstance(leaf, SymbolicZero))
    dx, dparameters, dweights, dinitial = jax.tree.unflatten(
        tree, with_tangents_formed_at(tuple(leaves), range(1, len(leaves))))
    return dx, d_indices, dparameters, dweights, dinitial


_stored_primal = bind(Statement("test_a_stored_expert_primal_holds_every_order", meaning=_stored_meaning,
                                nondiff_argnums=(0,)),
                      Realization(_stored, kind=KernelGlue(), schedule=_formed, differentiated_meaning=True))


def expert_bank(axes: LogicalAxes | None) -> bool:
    """Whether a parameter of logical `axes` is an expert bank, `[experts, in, out]` (`EXPERT_AXES`, GPT
    OSS's, value experts'): what an expert dispatch reads, each projection rounding it to the dispatch's
    compute dtype as it reads it, so a gather of it moves that dtype's bits alone (`sharding.narrowly`);
    its biases and a packed bank's scales keep their storage precision."""
    return axes is not None and len(axes) == 3 and axes[0] == 'exp'


def _dispatched[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array | tuple[jax.Array, jax.Array], parameters: Parameters,
        input_weights: jax.Array | None, initial: jax.Array | None = None, *,
        parameter_axes: Sequence[LogicalAxes],
        num_experts: int, variants: int, dispatch: str, output_dtype: Dtype, initializing: bool,
        capacity: int | None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        combined: bool = False, wire: str | None = None, wire_dtype: Dtype | None = None) -> Projected:
    """Dispatch the checked routes, their counts where supplied, and the selected local or exchange map, the
    routes each a group's: an expert's, or one of its `variants`' (`expert_dispatch`)."""
    indices, sizes = indices if isinstance(indices, tuple) else (indices, None)
    groups = num_experts * variants
    mesh = jax.sharding.get_abstract_mesh()
    shards = mesh.shape.get(EXPERT_AXIS, 1)
    exchanging = dispatch == 'exchange' and not initializing and x.size > 0
    all_manual = set(mesh.axis_names) <= set(mesh.manual_axes)
    if not exchanging and (initializing or mesh.empty or all_manual):
        placed = None if mesh.empty or not mesh.explicit_axes else explicit_placement(jax.typeof(x))
        if placed is not None:
            lead = (*placed.spec.partitions, *(None,) * x.ndim)[:x.ndim - 1]
            out_spec = P(*lead, None) if combined else P(*lead, None, None)

            def init_local(rows_in, routed_indices, params_in, weights_in, initial_in, sizes_in):
                return _sorted_locally(
                    project, rows_in, routed_indices, params_in, weights_in, num_experts=groups,
                    gathered_project=gathered_project, sizes=sizes_in, combined=combined,
                    dropped=capacity is not None, initial=initial_in)

            return jax.sharding.auto_axes(
                axes=mesh.explicit_axes, out_sharding=(out_spec, P()),
            )(init_local)(x, indices, parameters, input_weights, initial, sizes)
        return _sorted_locally(project, x, indices, parameters, input_weights, num_experts=groups,
                               gathered_project=gathered_project, sizes=sizes, combined=combined,
                               dropped=capacity is not None, initial=initial)
    rows = x.shape[0]
    if exchanging:
        # Each expert shard sends tokens of its own: the rows are padded until
        # every axis `activation_batch` takes splits them (`batch_axes`), and
        # the padding routes to the sentinel.
        share = math.prod(mesh.shape[axis] for axis in batch_axes(mesh))
        padding = ((0, -rows % share),)
        x = jnp.pad(x, padding + ((0, 0),) * (x.ndim - 1))
        routed = padding + ((0, 0),) * (indices.ndim - 1)
        indices = jnp.pad(indices, routed, constant_values=groups)
        if input_weights is not None:
            input_weights = jnp.pad(input_weights, routed)
        if initial is not None:
            initial = jnp.pad(initial, padding + ((0, 0),) * (initial.ndim - 1))
    positions_axes = ('activation_batch', 'activation_length')[:x.ndim - 1]
    tokens = logical_spec((*positions_axes, 'activation_embed'), x.shape)
    routing = logical_spec((*positions_axes, None), indices.shape)
    manual = spec_axes(tokens)
    # A pipeline's vmapped stage dimension must be manual. With one stage
    # there is no pipeline or corresponding cotangent reduction.
    if pipeline_stages() > 1 and STAGE_AXIS not in mesh.manual_axes:
        manual.add(STAGE_AXIS)
    # Where every axis the map holds is Explicit, a parameter's spec is its type's (`_parameter_specs`).
    explicit = manual <= set(mesh.explicit_axes)
    stored, experts = _parameter_specs(parameters, parameter_axes, manual, explicit=explicit)
    held = jax.tree.unflatten(jax.tree.structure(parameters), stored)
    # Each leaf's narrowest read, a bank's the dispatch's compute dtype (`expert_bank`).
    reads = [output_dtype if expert_bank(axes) else None for axes in parameter_axes]
    owned = [num_experts // shards if exchanging and over_experts(axes) else None for axes in parameter_axes]
    if exchanging:
        # A device projects its own experts: a bank split over the expert axis as it is, or one held whole
        # with its sum over that axis still to take (a gathered loop's copy) read at its own experts.
        if not all(EXPERT_AXIS in {*mesh_axes(entry.partitions[0] if entry.partitions else None),
                                   *entry.reduced} for entry in experts):
            raise LayoutRefused("exchange dispatch holds each device's own experts, so every "
                             "expert parameter splits its expert dimension over the expert "
                             f"axis; the rule table places them {stored}")
        # A combined dispatch's tokens each sent once to each shard holding any of its experts, its slots
        # summed there (`_exchange_combined`); any other's slots each sent (`_exchange_shard`).
        inner = functools.partial(_exchange_combined if combined else _exchange_shard, project,
                                  num_experts=groups, shards=shards, output_dtype=output_dtype,
                                  capacity=capacity, wire=wire, wire_dtype=wire_dtype)
    else:
        inner = functools.partial(_sorted_locally, project, num_experts=groups,
                                  gathered_project=gathered_project, combined=combined,
                                  dropped=capacity is not None)
    # Every device holds every row where no axis larger than one splits them: its slots are the routing's
    # whole, and the routing's counts its groups' sizes (`expert_dispatch`'s `sizes`).
    whole = all(mesh.shape[axis] == 1 for entry in tokens[:-1] for axis in mesh_axes(entry))
    counted = sizes if not exchanging and whole else None

    def body(x, indices, parameters, input_weights, initial, sizes):
        specs = jax.tree.leaves(held, is_leaf=lambda entry: isinstance(entry, (P, Layered)))
        leaves = jax.tree.leaves(parameters, is_leaf=_layered)
        projected, observed = inner(
            x, indices, jax.tree.unflatten(jax.tree.structure(parameters, is_leaf=_layered),
                                           [_read_parameter(*leaf) for leaf in
                                            zip(leaves, specs, reads, owned, strict=True)]),
            input_weights, **({} if sizes is None else {"sizes": sizes}),
            **({} if initial is None else {"initial": initial}))
        # The largest magnitudes over every device's rows, each stage's its own (a pipeline's stages run
        # other layers).
        return projected, jax.lax.pmax(observed, tuple(sorted(manual - {STAGE_AXIS})))

    weighted, counts = None if input_weights is None else routing, None if counted is None else P()
    # The initial term lies as the tokens do, each device's own rows' (`_sorted_locally`'s combine).
    started = None if initial is None else tokens
    # Every operand placed as the map takes it where an axis it holds is Explicit (`sharding.placed_for_map`,
    # as `manual_map` places its own): the rows, the initial term and, on a mixed mesh, the parameters.
    x, indices, parameters, input_weights, initial, counted = placed_for_map(
        (tokens, routing, held, weighted, started, counts),
        (x, indices, parameters, input_weights, initial, counted), manual)
    projected, observed = jax.shard_map(
        body, mesh=mesh, axis_names=manual, in_specs=(tokens, routing, held, weighted, started, counts),
        out_specs=(tokens if combined else P(*routing, None), P()), check_vma=False)(
            x, indices, parameters, input_weights, initial, counted)
    return projected[:rows], observed


def _sorted_locally[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        input_weights: jax.Array | None, *, num_experts: int,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        sizes: jax.Array | None = None, combined: bool = False, dropped: bool = True,
        initial: jax.Array | None = None) -> Projected:
    """Project every slot of `x`'s tokens where they are: sort the slots by
    expert, gather their token rows and put the results back in slot order
    (or hand `gathered_project` the tokens, the rows each slot reads, the
    slot each lands at and each row's input weight where the input is scaled,
    `Gathered`, and take its rows in slot order). A dropped slot's sentinel id
    sorts last, outside every group, and its row comes back zero, where any is `dropped` (a capacity's; a
    routing of none leaves every row the product's own). The groups' sizes are `sizes` where the
    routing counted them (`expert_dispatch`'s), else counted here. `combined`, `input_weights` weigh each
    slot's output and each token's slots are summed (`expert_dispatch`'s): its rows read in the experts'
    order where they lie (`gathered_project`'s `Gathered` of no slots, else gathered ahead, `_routes`),
    projected, each group's rows one contiguous run of the grouped product's output, and summed at their
    slots (`_combined_routes`), no scatter either way and no row of a slot's made in slot order (a
    `Gathered` of slots' last product wrote each row at its slot, a scattered output tile the product's
    own store could not write whole)."""
    top_k = indices.shape[-1]
    tokens = x.reshape(-1, x.shape[-1])
    experts = indices.ravel()
    order = expert_order(experts, num_experts)

    @functools.cache
    def inverse() -> jax.Array:
        # The slots back in their own order, gathered alike forward and back (`_permute`), found once where a
        # reordering reads it: a gathered projection's rows come back in slot order already.
        return _inverted(order)

    def kept(projected: jax.Array, ids: jax.Array) -> jax.Array:
        # A dropped slot's row, in no group, holds whatever the product left there: zeroed where any may be.
        return jnp.where((ids < num_experts)[:, None], projected, 0) if dropped else projected

    sizes = jnp.bincount(experts, length=num_experts) if sizes is None else sizes
    if combined:
        assert input_weights is not None  # the slots' output weights, which `combined` sums them by
        # The routes' rows read where they lie (`gathered_project`'s: no `[slots, width]` copy of the tokens),
        # their cotangent summed back into each token at its rows (`Gathered.by_token`), no slots (the down
        # projection's rows in the experts' order, summed at their slots below); else gathered ahead.
        table, weights = inverse().reshape(-1, top_k), input_weights.reshape(-1, top_k)
        if gathered_project is not None and not dropped:
            # The down projection weighs and sums its rows into their tokens in its own call
            # (`combined.Combined`), its reverse reading each token's cotangent where it lies.
            combine = Combined(order, table, weights, jax.lax.stop_gradient(weights.ravel()[order]),
                               None if initial is None else initial.reshape(-1, initial.shape[-1]))
            summed, observed = gathered_project(Gathered(tokens, order // top_k, combine, by_token=table),
                                                sizes, experts[order], parameters)
            return summed.reshape(*x.shape[:-1], summed.shape[-1]), observed
        rows = Gathered(tokens, order // top_k, None, by_token=table)
        if gathered_project is None:
            projected, observed = project(gathered(rows), sizes, experts[order], parameters)
        else:
            projected, observed = gathered_project(rows, sizes, experts[order], parameters)
        projected = kept(projected, experts[order])
        summed = _combined_routes(projected, weights, order, inverse(),
                                  None if initial is None else initial.reshape(-1, initial.shape[-1]))
        return summed.reshape(*x.shape[:-1], summed.shape[-1]), observed
    weights = None if input_weights is None else _permute(input_weights.ravel(), order, inverse())
    if gathered_project is not None:
        rows = Gathered(tokens, order // top_k, order, weights)
        projected, observed = gathered_project(rows, sizes, experts[order], parameters)
        projected = kept(projected, experts)
        return projected.reshape(*indices.shape, projected.shape[-1]), observed
    # A token's routes gathered in the experts' order, their reverse reading each route's cotangent at its
    # slot and summing a token's routes wide (`_routes`): no scatter of them (row 16826).
    grouped = _routes(tokens, order // top_k, inverse().reshape(-1, top_k))
    if weights is not None:
        grouped = grouped * weights[:, None].astype(grouped.dtype)
    projected, observed = project(grouped, sizes, experts[order], parameters)
    projected = kept(projected, experts[order])
    return _permute(projected, inverse(), order).reshape(*indices.shape, projected.shape[-1]), observed


def _exchange_shard[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        input_weights: jax.Array | None, *, num_experts: int, shards: int,
        output_dtype: Dtype, capacity: int | None, wire: str | None = None,
        wire_dtype: Dtype | None = None) -> Projected:
    """Run one device's share of `expert_dispatch`'s exchange, inside its
    shard_map, its projections' largest magnitudes the largest over its rounds.

    The device sorts its slots by expert and sends each shard its run of them
    in one `ragged_all_to_all`, the shard projects what every device sent it,
    grouped by its experts, and a second one brings each row back where it was
    sent from: XLA's own collective, each row moved once, whatever the routing's
    skew. Every device learns the whole exchange's counts, each device's slots for
    each expert, from one gather of its own (`all_gather`), and so where its rows
    land on each shard, where theirs come back, and each received row's expert,
    as a device sends a shard its rows expert by expert. Each exchange is a round
    of at most a share a pair of devices (`share`, `exchange_share`'s balanced one,
    or what a capacity lets it keep for one shard where that is fewer): a shard's
    receiving buffer holds every device's share once, and a routing skewed past it
    takes further rounds, as many as its largest run needs, each projected and sent
    back before the next, into rows no earlier round wrote. Each run moves as one
    piece an expert of its shard, landing where the shard's rows stand grouped by
    expert (`_landed`), so the projection reads them as they lie and no reordering
    of them is made either way; each piece moves in as many updates as the GPU's
    multiprocessors take (`exchange_updates`), and the reverse moves back over the
    same pieces (`_exchanged`). Under a `wire` its rows move as their recipe's
    quantization (`Wired`), quantized once before the rounds.
    """
    tokens = x.reshape(-1, x.shape[-1])
    slots, per_shard = indices.size, num_experts // shards
    # The most slots one device sends one shard.
    most = slots if capacity is None else min(slots, math.prod(indices.shape[:-2]) * per_shard * capacity)
    share = min(most, exchange_share(slots, shards))
    updates = exchange_updates(share, num_experts)
    order = expert_order(indices.ravel(), num_experts)
    inverse = _inverted(order)
    experts = indices.ravel()[order]

    def routed() -> jax.Array:
        # Each route's cotangent comes back over the exchange in the rows' own dtype, rounded there once, and
        # is read at its slot, a token's routes summed wide (`_routes`): no scatter of them (row 16826).
        send = _routes(tokens, order // indices.shape[-1], inverse.reshape(-1, indices.shape[-1]))
        if input_weights is None:
            return send
        return send * _permute(input_weights.ravel(), order, inverse)[:, None].astype(send.dtype)

    # Every device's slots for every expert, `[sender, expert]` (a dropped slot's sentinel expert sorts last
    # and is sent to no shard), and its slots for every shard, `[sender, receiver]`.
    counts = jax.lax.all_gather(jnp.bincount(experts, length=num_experts + 1)[:num_experts].astype(jnp.int32),
                                EXPERT_AXIS, tiled=False)
    rounds = -(-jnp.max(counts.reshape(shards, shards, per_shard).sum(-1)) // share)

    def runs_of(start: int | jax.Array) -> tuple[Runs, Runs, tuple[jax.Array, jax.Array]]:
        # A round's runs: each sender's next `share` rows of its run to every shard, from `start` into it, and
        # where they land grouped by expert.
        landed = _landed(counts, start, share)
        return landed.sent, landed.received, (landed.groups, landed.grouped)

    expert_dtype = experts.dtype

    def projected(received: jax.Array | formats.MxFp8, parameters,
                  landed: tuple[jax.Array, jax.Array]) -> Projected:
        # A round's rows projected where they landed, in rows of the projection's own width (a value expert's
        # need not be its input's); the padding past the groups is sent back nowhere.
        groups, grouped = landed
        expert_ids = grouped.astype(expert_dtype)
        if isinstance(received, formats.MxFp8):
            assert isinstance(project, AcceptsMxFp8)
            computed, observed = project(received, groups, expert_ids, parameters)
        else:
            computed, observed = project(received, groups, expert_ids, parameters)
        return computed.astype(output_dtype), observed

    returned, observed = _rounds(runs_of, projected, routed, parameters, rounds, share=share, most=most,
                                 slots=slots, landing_rows=shards * share, updates=updates, wire=wire,
                                 wire_dtype=wire_dtype,
                                 wired_mxfp8=isinstance(project, AcceptsMxFp8) and project.accepts_mxfp8)
    # The rows in slot order; a dropped slot's, sent nowhere, stays zero.
    return _permute(returned, inverse, order).reshape(*indices.shape, returned.shape[-1]), observed


def _rounds(runs_of: Callable, projected: Callable, routed: Callable[[], jax.Array], parameters,
            rounds: jax.Array, *, share: int, most: int, slots: int, landing_rows: int, updates: int | None,
            wire: str | None, wire_dtype: Dtype | None, wired_mxfp8: bool = False) -> Projected:
    """An exchange's rounds (`_exchange_shard`, `_exchange_combined`), its `slots` rows sent from `routed()`
    (every slot's row, in the order the exchange sends them; under a `wire`, rounded to `wire_dtype` when
    stated before encoding as its recipe's quantization, `Wired`, matching the first projection's compute
    cast while keeping `send` in its original dtype for differentiated transport and leaving explicit wires
    with `wire_dtype=None` unrounded): each round's runs from its start (`runs_of(start)`, the runs it sends
    and receives and what its projection reads of them), its rows landing in `landing_rows` rows and
    projected there (`projected(rows, parameters, runs)`, its rows and their largest magnitudes),
    the parameters read wide (`_read_wide`); a round `share` rows a pair of devices, as many as the most rows
    a pair holds (`most`: a device's every slot to one shard, or what a capacity lets it keep) may take, each
    past the first taken where the routing needs it (`rounds`, every device's alike, from the gathered
    table). Each round's rows go back over its runs into the rounds' total (`_exchanged`, into rows no other
    round writes), and their largest magnitudes are kept. The rounds past the first run as one bound loop
    (`overflow_rounds`)."""
    leaves, wide, read = _read_wide(parameters)

    def read_projected(rows, leaves, wide, runs):
        return projected(rows, read(leaves, wide), runs)

    use_mxfp8 = wire == 'mxfp8' and wired_mxfp8
    if most <= share:
        send = routed()
        sent, received, held_runs = runs_of(0)
        if wire is not None:
            return wired_round(read_projected, send, leaves, wide, sent, received, held_runs,
                               landing_rows=landing_rows, slots=slots, updates=updates,
                               wire=wire, wire_dtype=wire_dtype, wire_mxfp8=use_mxfp8)
        return round_exchange(read_projected, send, leaves, wide, sent, received, held_runs,
                              landing_rows=landing_rows, slots=slots, updates=updates)

    return overflow_rounds(runs_of, read_projected, routed, rounds, leaves, wide,
                           slots=slots, landing_rows=landing_rows, most_rounds=-(-most // share),
                           share=share, updates=updates, wire=wire, wire_dtype=wire_dtype,
                           wire_mxfp8=use_mxfp8)


def _exchange_combined[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters, input_weights: jax.Array,
        initial: jax.Array | None = None, *, num_experts: int, shards: int, output_dtype: Dtype,
        capacity: int | None, wire: str | None = None, wire_dtype: Dtype | None = None) -> Projected:
    """Run one device's share of a combined exchange (`expert_dispatch`'s `combined`), inside its shard_map:
    each token's row sent once to each shard holding any of its experts (a pair,
    `expert_exchange._token_pairs`), not once a slot, in a `ragged_all_to_all`; each shard projects every slot
    it holds from those rows where they landed, sums a pair's slots there by their weights
    (`combined.weighted`, in at least fp32) and sends that partial sum back rounded to the output dtype, one
    row a pair, as DeepEP's combine sends its partials (a 16-bit run's 16-bit, an fp32 run's fp32: one
    rounding of each partial more than a dispatch summing every slot wide, as each slot's row is rounded on
    the wire); the token sums its pairs' rows wide after its `initial` term (`_combined_routes`, rounded
    once). A token's row and its slots' sums cross the wire once a pair, its routes' share of the bytes the
    shards it reaches over its top-k (about two thirds at a top-8 over 8 shards). The pairs move in rounds,
    each pair whole in one, a round's pairs to a peer at most a share of a pair of devices' slots
    (`exchange_share`'s balanced one, or what a capacity lets it keep) past the last one's first: every array
    of rows a round holds is a round's, forward and back, its tokens' `[shards * share, width]` and its slots'
    `shards` times a share and a token's slots on a shard less one, and the device's own `[slots, width]` sent
    from and returned into; a routing skewed past a share takes further rounds (`_rounds`). A round's slots
    move as their landed rows' places and their weights alone, in pieces an expert (`_landed`, from the
    round's counts, gathered with its runs); under a `wire`, the rows as their recipe's quantization
    (`Wired`)."""
    tokens = x.reshape(-1, x.shape[-1])
    count, top_k = tokens.shape[0], indices.shape[-1]
    per_shard, slots = num_experts // shards, indices.size
    experts = indices.reshape(count, top_k)
    most = slots if capacity is None else min(slots, math.prod(indices.shape[:-2]) * per_shard * capacity)
    share = min(most, exchange_share(slots, shards))
    # The most slots a token has on one shard, its top-k (a route may name an expert twice, a recorded one's),
    # and so the most a round's pairs to a peer hold past its share.
    reach = top_k
    paired = _token_pairs(experts, per_shard, shards, share, -(-most // share))

    def routed() -> jax.Array:
        # Each pair's token row, the pairs peer by peer, each other slot's row past them sent by no run; its
        # reverse sums a token's routes wide (`_routes`).
        return _routes(tokens, paired.order // top_k, paired.inverse.reshape(count, top_k))

    # Each slot by its round, then by expert, as `_landed` moves a round's: its pair's peer, its pair's place
    # in the peer's run, and its weight.
    slot_order = expert_order((paired.slot_round * (num_experts + 1) + experts).ravel(),
                              (-(-most // share) + 1) * (num_experts + 1))
    peer = jnp.minimum(experts.ravel()[slot_order] // per_shard, shards - 1)
    index = paired.in_run[paired.placed.ravel()[slot_order]]
    weights = _permute(input_weights.reshape(-1), slot_order, _inverted(slot_order))
    rounds = jax.lax.pmax(paired.taken, EXPERT_AXIS)
    landing, held = shards * share, shards * (share + reach - 1)
    moves, updates = exchange_updates(share, shards), exchange_updates(share + reach - 1, num_experts)
    me = jax.lax.axis_index(EXPERT_AXIS)

    def runs_of(start: int | jax.Array
                ) -> tuple[Runs, Runs, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
        """A round's runs: each of its pairs' token row to its peer, from the round's table, with that
        table, where each peer's rows land, the pairs before the round, and slot routing indices."""
        now = start // share
        sending = jnp.bincount(paired.peer, (paired.round == now).astype(jnp.int32), length=shards + 1)
        before = jnp.bincount(paired.peer, (paired.round < now).astype(jnp.int32), length=shards + 1)
        counts = jnp.bincount(experts.ravel(), (paired.slot_round == now).ravel().astype(jnp.int32),
                              length=num_experts + 1)
        window = jnp.sum(paired.slot_round < now, dtype=jnp.int32)
        # Every device's pairs to each peer this round, where they start in its buffer, its slots for each
        # expert and where its round's slots start, `[sender, ...]`.
        table = jax.lax.all_gather(jnp.concatenate([sending[:shards], paired.base + before[:shards],
                                                    counts[:num_experts], window[None]]).astype(jnp.int32),
                                   EXPERT_AXIS, tiled=False)
        sizes, starts = table[:, :shards], table[:, shards:2 * shards]
        lands = jnp.cumsum(sizes, axis=0) - sizes
        sent = Runs(starts[me], sizes[me], lands[me])
        received = Runs(lands[:, me], sizes[:, me], starts[:, me])
        return sent, received, (table, lands, before, peer, index)

    expert_dtype = experts.dtype

    def projected(rows: jax.Array | formats.MxFp8, params_and_weights,
                  runs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> Projected:
        """Project a round's landed pairs' slots and sum each pair's weighted slots in at least fp32."""
        cur_parameters, cur_weights = params_and_weights
        cur_me = jax.lax.axis_index(EXPERT_AXIS)
        table, lands, before, cur_peer, cur_index = runs
        landed = _landed(table[:, 2 * shards:-1], 0, share + reach - 1, table[:, -1])
        place = _ragged(lands[cur_me, cur_peer] + cur_index - before[cur_peer], jnp.zeros((held,), jnp.int32),
                        landed.sent, landed.received, updates=updates)
        weight = _exchanged(cur_weights, jnp.zeros((held,), cur_weights.dtype), landed.sent, landed.received,
                            updates=updates)
        grouped = landed.grouped.astype(expert_dtype)
        real = jnp.arange(held, dtype=jnp.int32) < jnp.sum(landed.groups)
        # Each landed row's slots, sorted by row, at most `reach` a row: a row past its slots reads the
        # padding slot past the round's (`held`), whose projection no sum reads and which weighs nothing.
        keys = jnp.where(real, place, landing)
        by_row = expert_order(keys, landing)
        taken = jnp.bincount(keys, length=landing + 1)[:landing]
        first = jnp.cumsum(taken) - taken
        rank = jnp.arange(reach, dtype=jnp.int32)
        within = jnp.where(rank < taken[:, None], by_row[jnp.minimum(first[:, None] + rank, held - 1)], held)
        slot_index = jnp.append(jnp.where(real, place, 0), 0)
        expert_ids = jnp.append(grouped, per_shard)
        if isinstance(rows, formats.MxFp8):
            assert isinstance(project, AcceptsMxFp8)
            slotted = formats.MxFp8(rows.codes[slot_index], rows.scales[slot_index])
            computed, observed = project(slotted, landed.groups, expert_ids, cur_parameters)
        else:
            computed, observed = project(_routes(rows, slot_index, within), landed.groups, expert_ids,
                                         cur_parameters)
        # Each landed row's slots summed, their reverse read at the slots' rows (no scatter): the padding slot
        # and a slot past the groups of no row.
        sums = _slot_sums(computed.astype(jnp.promote_types(computed.dtype, output_dtype)),
                          jnp.append(weight, jnp.zeros((), weight.dtype)),
                          jnp.append(jnp.where(real, place, landing), landing),
                          jnp.where(within < held, within, held + 1))
        return sums.astype(output_dtype), observed

    returned, observed = _rounds(runs_of, projected, routed, (parameters, weights), rounds, share=share,
                                 most=most, slots=slots, landing_rows=landing, updates=moves, wire=wire,
                                 wire_dtype=wire_dtype,
                                 wired_mxfp8=isinstance(project, AcceptsMxFp8) and project.accepts_mxfp8)
    # Each token's pairs' sums after its initial term, a slot leading no pair weighing nothing.
    combined = _combined_routes(returned, paired.lead.astype(jnp.float32), paired.order, paired.inverse,
                                None if initial is None else initial.reshape(count, -1))
    return combined.reshape(*x.shape[:-1], combined.shape[-1]), observed


@dataclasses.dataclass(frozen=True)
class ExpertProjection:
    """`ExpertMLP`'s projections of its dispatched rows (`expert_dispatch`'s `project`), a record of what
    they read: its activation, its grouped products' implementation and precision, its gate's clamp, the
    compute dtype, and which of its projections hold a delayed-scaling NVFP4 history (`ExpertLinear.history`,
    row 12721), whose tensor scales the parameters it is handed hold after its kernels. A record is its
    program's statement, so the dispatch's span (`_stored_primal`) keys every layer's alike; a method of the
    layer bound to its variables stated none, and each call, derivative, rung and plan traced every expert
    layer afresh (row 16953)."""

    activation: GatedActivation
    implementation: str
    precision: PrecisionLike
    swiglu_limit: float | None
    dtype: Dtype
    delayed: tuple[bool, ...]
    updates: tuple[LowRankSite | None, ...] = ()
    """Each projection's adapter update (`ExpertLinear.low_rank`), its factors past the scales."""
    kept: KeptSite | None = None
    """The experts an adapter trains whole (`ExpertLinear.kept`), their matrices last."""
    contiguous: bool = False
    """Whether its banks lie depth-contiguous (a server's), each product reading them so (`_laid`)."""
    variants: int = 1
    """The groups an expert its dispatch counts: an adapter set's, one an adapter (`Variants`)."""
    accepts_mxfp8: ClassVar[bool] = True

    def plain(self) -> Self:
        """The projection of rows no adapter's own experts take (`kept_slices.beside_kept`)."""
        return dataclasses.replace(self, kept=None)

    def alone(self, updates: tuple[LowRankSite | None, ...]) -> Self:
        """The projection of rows an adapter's own experts take, a matrix a group in the layer's own layout,
        with those groups' `updates`."""
        return dataclasses.replace(self, kept=None, contiguous=False, variants=1,
                                   updates=stated_updates(updates))

    def decode(self, tokens, ids, parameters, weights, initial, *, dropped: bool):
        """Plan active local routes before forming a sort or any group tables."""
        from dew.nn.kernels.templates.gemm import routed_vectors

        if (self.implementation != 'auto' or any(self.delayed) or self.updates
                or isinstance(self.activation, Situ)
                or separate_activation(self.activation)
                or self.activation not in ('swiglu', 'geglu', 'relu2')):
            return None
        kernels = _one_layer(parameters[:len(self.delayed)])
        stacked = isinstance(kernels[0], Layered)
        if any(isinstance(w, Layered) != stacked for w in kernels):
            return None
        layer = kernels[0].layer if stacked else None
        banks = tuple(w.stack if stacked else w for w in kernels)
        if any(isinstance(w, formats.NvFp4) or _recipe_takes_experts(w) for w in banks):
            return None
        kept = None if self.kept is None else (
            self.kept, self.kept.banks(kernels, parameters[len(self.delayed):], self.kept.count))
        return routed_vectors.plan(tokens, banks, ids, weights, initial, layer, activation=self.activation,
                                   limit=self.swiglu_limit, dropped=dropped, precision=self.precision,
                                   dtype=jnp.dtype(self.dtype), contiguous=self.contiguous, kept=kept)

    def __call__(self, tokens: jax.Array | Gathered | formats.MxFp8, sizes: jax.Array,
                 expert_ids: jax.Array, parameters: tuple) -> Projected:
        if self.kept is not None:
            return beside_kept(self, self.kept, tokens, sizes, expert_ids, parameters)
        # The banks read an expert's rows whole, an update its adapters' apart.
        grouped, sizes = sizes, expert_sizes(sizes, self.variants)
        kernels = _one_layer(parameters[:len(self.delayed)])
        held = iter(parameters[len(self.delayed):])
        # Each projection's delayed-scaling tensor scale, and the largest magnitude among the rows it
        # quantizes for each holding one, the dispatch's to return (`Projected`): the gate and up
        # projections' its rows', the down projection's its hidden rows'.
        scales = tuple(next(held) if delayed else None for delayed in self.delayed)
        updates = (tuple(None if site is None else site.bound(held) for site in self.updates)
                   if self.updates else (None,) * len(self.delayed))
        hidden_rows: list[jax.Array] = []

        def observed() -> tuple[jax.Array, ...]:
            if not any(self.delayed):
                return ()
            read = admitted_amax(tokens, sizes, self.dtype)
            last = len(self.delayed) - 1
            return tuple(admitted_amax(hidden_rows[0], sizes, self.dtype) if index == last else read
                         for index, delayed in enumerate(self.delayed) if delayed)

        def linear(x: jax.Array | Gathered | formats.MxFp8, kernel: jax.Array,
                   scatter: jax.Array | Combined | None = None,
                   tensor_scale: jax.Array | None = None) -> jax.Array:
            return jnp.asarray(expert_projection(
                x, kernel, sizes, self.dtype, self.implementation, self.precision, scatter=scatter,
                tensor_scale=tensor_scale, contiguous=self.contiguous))

        def adapted(index: int, x, out: jax.Array, scatter: jax.Array | None = None) -> jax.Array:
            return low_rank_added(out, x, updates[index], grouped, self.dtype, self.implementation,
                                  self.precision, scatter)

        # Gathered rows' slots: the last projection writes each row at its slot (`Gathered`).
        slots = tokens.slots if isinstance(tokens, Gathered) else None

        # The same residual names as the dense MLP's, so one remat policy
        # covers both (residuals.RESIDUALS).
        if self.activation == 'relu2':
            up_scale, down_scale = scales
            up = checkpoint_name(adapted(0, tokens, linear(tokens, kernels[0], tensor_scale=up_scale)),
                                 Residual.UP_PROJ)
            hidden_rows.append(relu2(up))

            def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
                return linear(hidden_rows[0], kernels[1], landed, down_scale)

            out = (down_rows(slots) if updates[1] is None
                   else adapted_rows(adapted, 1, hidden_rows[0], down_rows, slots))
            return checkpoint_name(out, Residual.DOWN_PROJ), observed()
        # The gate and up projections read the same rows: one paired product, their gated product its
        # epilogue and the down projection's prologue (`gated_experts`).
        gate, up, down = kernels
        out = checkpoint_name(gated_experts(
            tokens, gate, up, down, sizes, self.dtype, self.implementation, self.precision, self.activation,
            self.swiglu_limit, slots, scales=scales if any(self.delayed) else None,
            noted=hidden_rows.append if self.delayed[-1] else None, contiguous=self.contiguous,
            adapted=adapted if any(update is not None for update in updates) else None), Residual.DOWN_PROJ)
        return out, observed()


def delayed_scales(holders: Iterable) -> tuple[jax.Array, ...]:
    """The delayed-scaling NVFP4 tensor scale of each of `holders`' histories that holds one (`None` where
    none), outside every derivative (an expert projection's state, no parameter of it): what an expert
    dispatch hands its projections beside their kernels (`ExpertProjection`), each axes `()`."""
    return tuple(jax.lax.stop_gradient(projections.delayed_tensor_scale(history.value))
                 for history in holders if history is not None)


class ExpertMLP(nn.Module):
    """The routed experts of one layer: each token through the MLPs its
    router chose.

    Tokens gather into expert order straight from their rows (MaxText's
    `moe_use_direct_token_gather`), the projections run as grouped
    matmuls, and the results return to token order summed with their router
    weights in fp32 (`maxtext layers/moe.py:940` `permute`, `:1101`
    `unpermute`), the dispatch's own combine (`expert_dispatch`'s `combined`:
    on a device's own slots no scatter either way, `_routes` and
    `_combined_routes`). `dispatch` and `capacity_factor` are `expert_dispatch`'s;
    `expert_projection` holds one precision contract under both dispatches.
    Each stored expert matrix wider than the compute dtype is read in it
    before the dispatch, as a dense projection reads its kernel before its
    product (`narrowed_before_dispatch`): through the step's copy of it where
    it holds one, else cast (`dew.nn.copies.read_narrow`), its gradient summed
    across devices in the compute dtype and widened to the master's at that
    read, as a dense kernel's is.

    `relu2` is Nemotron-H's ungated expert: up_proj, squared ReLU, down_proj.
    It allocates no gate and uses two grouped matmuls. Other activations
    keep the gated three-projection path.

    `swiglu_limit` is DeepSeek V4's clamp before the activation
    (`DeepseekV4Experts._apply_gate`): the gate is capped from above and the up
    projection on both sides. `scale_inputs` is Llama 4's placement of the
    routing weight on each expert's input with outputs summed unweighted
    (`Llama4TextMoe.forward`), not the same as weighting outputs, since the gate
    is not linear.
    """
    num_experts: int
    hidden_features: int
    out_features: int
    activation: GatedActivation = 'swiglu'
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    swiglu_limit: float | None = None
    scale_inputs: bool = False
    init_std: float | None = None  # gate/up normal std; None: per-expert lecun normal
    output_init_std: float | None = None  # down normal std; None follows init_std
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Maps for dispatched rows, one row per active expert assignment."""
        if self.capacity_factor is not None:
            raise MissingFlopsCount("ExpertMLP needs the admitted routing counts when capacity drops tokens")
        maps = 2 if self.activation == 'relu2' else 3
        return maps * projection_flops(lengths, self.out_features, self.hidden_features)

    def setup(self):
        if self.swiglu_limit is not None and self.swiglu_limit <= 0:
            raise ValueError(
                f"swiglu_limit caps the gate and up projections, so it is "
                f"positive, got {self.swiglu_limit}; None leaves them unclamped")
        expert = functools.partial(ExpertLinear, num_experts=self.num_experts)
        if self.activation == 'relu2':
            if self.swiglu_limit is not None:
                raise ValueError('swiglu_limit requires gated experts')
        else:
            self.gate_proj = expert(in_features=self.out_features,
                                    features=self.hidden_features, init_std=self.init_std,
                                    name='gate_proj', kernel_axes=EXPERT_AXES['gate_proj'])
        self.up_proj = expert(in_features=self.out_features,
                              features=self.hidden_features, init_std=self.init_std,
                              name='up_proj', kernel_axes=EXPERT_AXES['up_proj'])
        self.down_proj = expert(in_features=self.hidden_features,
                                features=self.out_features, name='down_proj',
                                kernel_axes=EXPERT_AXES['down_proj'],
                                init_std=(self.init_std if self.output_init_std is None
                                          else self.output_init_std))

    @nn.nowrap
    def _projections(self) -> tuple[ExpertLinear, ...]:
        """The layer's projections in the order it runs them."""
        if self.activation == 'relu2':
            return self.up_proj, self.down_proj
        return self.gate_proj, self.up_proj, self.down_proj

    def __call__(self, x: jax.Array, weights: jax.Array, indices: jax.Array,
                 sizes: jax.Array | None = None, initial: jax.Array | None = None) -> jax.Array:
        """The routed experts' rows of `x` weighed and summed, each slot of `indices` its expert's; `sizes`,
        where its router counted them, each expert's count of the slots (`expert_dispatch`'s); `initial`, each
        token's sum's first term where given (a mixture's shared experts' output), added in the combine's
        one wide sum where it is in the dispatch's compute dtype, the sum's own, else after it, as where the
        inputs are scaled (`scale_inputs`)."""
        if weights.shape != indices.shape:
            raise ValueError(f"routing {indices.shape} does not describe weights {weights.shape}")
        names = ('up_proj', 'down_proj') if self.activation == 'relu2' else tuple(EXPERT_AXES)
        kernels = tuple(getattr(self, name).kernel for name in names)
        # One compute dtype for every projection, named rather than
        # inferred inside the dispatch from matrices cast or as stored.
        compute = expert_compute_dtype(x, *(kernel.stack if isinstance(kernel, Layered) else kernel
                                            for kernel in kernels), dtype=self.dtype)
        kernels = tuple(read_narrow(getattr(self, name), 'kernel', kernel, compute)
                        if narrowed_before_dispatch(kernel, compute) else kernel
                        for name, kernel in zip(names, kernels, strict=True))
        histories = tuple(layer.history for layer in self._projections())
        # Each projection's adapter update, its factors carried after the scales, and the experts it trains
        # whole that run apart, their matrices last (`BankReads`).
        reads = BankReads.of(self._projections(), kernels, self.num_experts)
        kernels = reads.kernels
        contiguous = all(projections.depth_contiguous(projections.kernel_path(getattr(self, name)))
                         for name in names)
        project = ExpertProjection(self.activation, self.implementation, self.precision, self.swiglu_limit,
                                   compute, tuple(history is not None for history in histories), reads.sites,
                                   reads.site, contiguous, reads.each)
        scales = delayed_scales(histories)
        joined = (initial if initial is not None and not self.scale_inputs
                  and initial.dtype == jnp.dtype(compute) else None)
        # Each leaf's axes: a packed bank's four its own (`quantization.expert_leaf_axes`), a scale's none.
        axes = (*(leaf for kernel, name in zip(kernels, names, strict=True)
                  for leaf in quantization.expert_leaf_axes(kernel, EXPERT_AXES[name])), *((),) * len(scales),
                *reads.axes(tuple(EXPERT_AXES[name] for name in names)))
        slots, observed = expert_dispatch(
            project, x, indices, (*kernels, *scales, *reads.leaves()), axes, num_experts=self.num_experts,
            dispatch=self.dispatch, initializing=self.is_initializing(), output_dtype=compute,
            input_weights=weights, capacity_factor=self.capacity_factor, gathered_project=project,
            sizes=sizes, combined=not self.scale_inputs, initial=joined, wire_dtype=compute,
            variants=reads.variants)
        # What each projection holding a history quantized, the largest over the dispatch's calls, rounds and
        # devices, recorded here, outside its transformations (row 12721).
        held = [layer for layer in self._projections() if layer.history is not None]
        for layer, amax in zip(held, observed, strict=True):
            noted_amax(layer, 'amax_history', amax)
        if not self.scale_inputs:
            # The dispatch weighed and summed each token's slots (`expert_dispatch`'s `combined`).
            summed = slots
        else:
            # Llama 4's slots, their inputs weighed, summed unweighted.
            summed = jnp.sum(slots.astype(at_least_fp32(slots.dtype)), axis=-2).astype(slots.dtype)
        return summed if initial is None or joined is not None else summed + initial


class SparseMLP(nn.Module):
    """A router over `num_experts` MLPs, `top_k` of them per token.

    Goes where `GatedMLP` goes and holds the submodules a Hugging Face sparse
    layer names: `gate`, `experts`, and with `shared` (a factory taking a name)
    `shared_experts`, the dense branch every token takes, added to the routed
    output as `DeepseekV3MoE` does. `shared_gate` weights it by a learned
    scalar sigmoid, as Qwen3_5MoeSparseMoeBlock does.

    `latent_features` is Kimi K3's latent MoE (`KimiSparseMoeBlock`,
    modeling_kimi_linear.py:762-838 of moonshotai/Kimi-K3 at f831ab6): the
    router reads the full width, `routed_expert_down_proj` narrows to the
    latent width the experts run at, and their weighted sum goes through
    `latent_norm` and `routed_expert_up_proj` back to `out_features`. The shared
    branch reads the full width.
    """
    num_experts: int
    top_k: int
    hidden_features: int
    out_features: int
    activation: GatedActivation = 'swiglu'
    implementation: str = 'auto'
    dispatch: str = 'auto'
    capacity_factor: float | None = None
    score_function: str = 'softmax'
    normalize_weights: bool = True
    routed_scaling_factor: float = 1.0
    expert_groups: int = 1
    groups_per_token: int = 1
    group_score: str = 'top2'
    expert_bias: bool = False
    bias_in_weights: bool = False
    media_bias: bool = False
    routing_block: int | None = None
    block_experts: int | None = None
    hash_vocab: int | None = None
    weight_sum_epsilon: float = WEIGHT_SUM_EPSILON
    weight_sum_min: float = 0.0
    router_softcap: float | None = None
    excluded_group_score: float | None = None
    swiglu_limit: float | None = None
    scale_inputs: bool = False
    shared: Callable[..., nn.Module] | None = None
    shared_gate: bool = False
    init_std: float | None = None
    """Normal std of the router and the experts' gate and up kernels, one std
    as lm-engine's MoE draws them (`up_std`); None keeps the modules' own."""
    output_init_std: float | None = None
    """Normal std of the experts' down kernels; None follows init_std."""
    latent_features: int | None = None
    latent_norm: Callable[..., nn.Module] | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    pass_rows: int = 0
    """Its router's rows of change on a loop's later passes (`Router.pass_rows`), none outside a loop."""

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Router, active expert assignments and the shared branch, never all experts."""
        return self._flops(lengths, counted_flops)

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        return self._flops(lengths, parameter_flops)

    @nn.nowrap
    def _flops(self, lengths, counter) -> float:
        width = self.out_features if self.latent_features is None else self.latent_features
        expert = ExpertMLP(num_experts=self.num_experts, hidden_features=self.hidden_features,
                           out_features=width, activation=self.activation,
                           capacity_factor=self.capacity_factor, parent=None)
        count = (projection_flops(lengths, self.out_features, self.num_experts)
                 + self.top_k * expert.model_flops(lengths))
        if not self.scale_inputs and counter is counted_flops:
            # The experts' outputs combine at their own width, the latent one before its up projection.
            count += projection_flops(lengths, self.top_k, width)
        if self.latent_features is not None:
            count += 2 * projection_flops(lengths, self.out_features, self.latent_features)
        if self.shared is not None:
            count += counter(self.shared(parent=None), lengths)
            if self.shared_gate:
                count += projection_flops(lengths, self.out_features, 1)
        return count

    def setup(self):
        self.gate = Router(num_experts=self.num_experts,
                           in_features=self.out_features, top_k=self.top_k,
                           score_function=self.score_function,
                           normalize_weights=self.normalize_weights,
                           routed_scaling_factor=self.routed_scaling_factor,
                           expert_groups=self.expert_groups,
                           groups_per_token=self.groups_per_token,
                           group_score=self.group_score,
                           expert_bias=self.expert_bias,
                           bias_in_weights=self.bias_in_weights,
                           media_bias=self.media_bias,
                           routing_block=self.routing_block,
                           block_experts=self.block_experts,
                           weight_sum_epsilon=self.weight_sum_epsilon, weight_sum_min=self.weight_sum_min,
                           logit_softcap=self.router_softcap, excluded_group_score=self.excluded_group_score,
                           hash_vocab=self.hash_vocab, init_std=self.init_std,
                           # Its experts split as the experts it chooses do.
                           kernel_axes=("embed", "exp"), precision=self.precision,
                           pass_rows=self.pass_rows, name='gate')
        width = self.out_features if self.latent_features is None else self.latent_features
        self.experts = ExpertMLP(
            num_experts=self.num_experts, hidden_features=self.hidden_features,
            out_features=width, activation=self.activation,
            implementation=self.implementation, dispatch=self.dispatch,
            capacity_factor=self.capacity_factor,
            swiglu_limit=self.swiglu_limit,
            scale_inputs=self.scale_inputs,
            init_std=self.init_std, output_init_std=self.output_init_std,
            dtype=self.dtype, precision=self.precision, name='experts')
        if self.latent_features is not None:
            dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                      dot_general=float32_dot_general)
            self.routed_expert_down_proj = dense(self.latent_features, name='routed_expert_down_proj',
                                                 kernel_axes=("embed", None))
            self.routed_expert_up_proj = dense(self.out_features, name='routed_expert_up_proj',
                                               kernel_axes=(None, "embed"))
            if self.latent_norm is not None:
                self.routed_expert_norm = self.latent_norm(name='routed_expert_norm')
        if self.shared_gate and self.shared is None:
            raise ValueError("shared_gate requires a shared expert")
        if self.shared is not None:
            self.shared_experts = self.shared(name='shared_experts')
            if self.shared_gate:
                self.shared_expert_gate = Dense(
                    1, use_bias=False, dtype=self.dtype, precision=self.precision,
                    name='shared_expert_gate', **normal_kernel(self.init_std), kernel_axes=("embed", None),
                    dot_general=float32_dot_general)

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """The packed groups its shared branch declares (`ProjectionSites`);
        the routed experts keep their stacked kernels."""
        return () if self.shared is None else declared_groups(self.shared_experts)

    @property
    def routes_experts(self) -> bool:
        """It takes a layer's replayed experts (`RoutesExperts`)."""
        return True

    def __call__(self, x, tokens=None, media=None, routes: Routes | None = None, blocks=None):
        # The router's counts of its slots where it counts them, the experts' group sizes (row 14176).
        weights, indices, sizes = self.gate.counted(x, tokens, media, routes, blocks)
        shared = None
        if self.shared is not None:
            shared = self.shared_experts(x)
            if self.shared_gate:
                with projection_role("shared_gate"):  # The gate keeps the run's dtypes under a recipe.
                    shared = shared * logistic(self.shared_expert_gate(x))
        if self.latent_features is None:
            # The shared experts' output is the routed sum's first term, added in the combine's one wide sum
            # (`expert_dispatch`'s `initial`): formed before the dispatch, it is ready when the combine is.
            return self.experts(x, weights, indices, sizes, initial=shared)
        routed = self.experts(self.routed_expert_down_proj(x), weights, indices, sizes)
        if self.latent_norm is not None:
            routed = self.routed_expert_norm(routed)
        routed = self.routed_expert_up_proj(routed)
        return routed if shared is None else routed + shared
