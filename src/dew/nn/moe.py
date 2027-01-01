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
from typing import ClassVar, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.linen.dtypes import canonicalize_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import SymbolicZero
from jax.sharding import PartitionSpec as P

from dew import _cache, quantization
from dew._records import scoped
from dew._rime.composites import common as rime_common
from dew.batch import Variables
from dew.mesh import STAGE_AXIS, LayoutRefused, LogicalAxes, logical_spec, spec_axes, spec_partitions
from dew.nn import expert_low_rank
from dew.nn.copies import WideCopy, read_narrow
from dew.nn.dense import Dense, amax_history, captures_any_method, noted_amax, packed_matrix
from dew.nn.derivative_kinds import KernelGlue, Protected
from dew.nn.derivatives import Realization, Statement, bind, with_tangents_formed_at
from dew.nn.expert_low_rank import LowRank
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.programs import narrower
from dew.nn.residuals import OFFLOADED, RECOMPUTED, RETAINED, Residual, chain_names, recomputing
from dew.nn.sharding import launched_whole

from .activations import (
    GatedActivation,
    gated_hook,
    gated_product,
    logistic,
    relu2,
    rounded_gated,
    swiglu_clamped,
)
from .blocks import normal_kernel
from .coded_rows import ExpertForms, by_row, expert_projections, layer_forms, projection_form
from .expert_exchange import (
    WIRES,
    MxFp8Only,
    Runs,
    _exchanged,
    _landed,
    _ragged,
    _token_pairs,
    checked_dispatch,
    exchange_share,
    exchanged_rows,
    landed_places,
    overflow_rounds,
    round_exchange,
    rounds_taken,
    wired_round,
)
from .expert_parameters import (
    BANKED_EXPERTS,
    EXPERT_AXES,
    Layered,
    _parameter_specs,
    _read_parameters,
    _read_wide,
    banks_placed_over,
    expert_bank,
    expert_banks,
    own_split,
    recipe_takes_experts,
)
from .expert_routes import (
    Gathered,
    RowPlacement,
    Variants,
    WeighsHidden,
    _combined_routes,
    _inverted,
    _permute,
    _routes,
    _scattered,
    _slot_sums,
    _sums_after,
    _whole_rows,
    capacity_positions,
    entered_rows,
    exchange_axes,
    exchanges,
    expert_axes,
    expert_order,
    expert_sizes,
    gathered,
    input_operands,
    routed_order,
    row_order,
    rows_placed as rows_placed,
    slot_tokens,
    weighed_by,
    weighs_hidden,
    with_row_axes,
    zeroes_ungrouped,
)
from .expert_rules import held_places, placed_rows, ruled, ruled_map, ruled_product, slot_places
from .expert_shares import bank_shares, gated_shares, on_shares, own_bias, summed_landed
from .flops import MissingFlopsCount, counted_flops, parameter_flops, projection_flops
from .gated_mlp import down_plan, fuses_grouped, named_gated_product, separate_activation
from .kept_slices import BankProjection, BankReads, Kept, bank_variants, beside_kept
from .kernels import formats, gemm, generation, projections, xla_products
from .kernels.combined import Combined
from .kernels.grouped_rows import Gather
from .kernels.router import ROUTER, WEIGHT_SUM_EPSILON, RouterCase, RouterForm, routed
from .kernels.selection import select
from .numerics import projection_role, recipe_role
from .own_experts import own_projects
from .parameters import stored_param
from .pass_rules import RowWeights, weighed_rows
from .precision import (
    at_least_fp32,
    capped_logits,
    exact_float32,
    float32_dot_general,
    rounded_operand,
    widened,
)
from .protocols import ProjectionGroup, Routes, declared_groups
from .sharding import (
    constrained,
    declared,
    explicit_placement,
    held_manual,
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
# (`grouped_matmul.GROUPED`) or the one `generation.chosen(grouped_matmul=...)` names ('rime');
# 'auto' is the kernels where they run the call, else XLA
# (`expert_projection`, through the GEMM template).
GROUPED_MATMULS = ('auto', 'xla', 'pallas')

# The choices that decide an expert product's kernel: a dense bank's and an MXFP8 one's, an NVFP4 one's, and
# an FP8 release's over its codes.
EXPERT_PRODUCTS = (generation.Choice.GROUPED_MATMUL, generation.Choice.NVFP4, generation.Choice.BLOCKWISE_FP8)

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


_FIXED: contextvars.ContextVar[FixedRouters | None] = _cache.collecting(_cache.outside_pricing(
    contextvars.ContextVar("dew_fixed_routers", default=None)), "trained")
"""The open `fixed_routers` block's findings, None outside one: a collection a trace adds its trained routers
to (`_cache.collecting`), so a held span taken in another block adds the routers it found to that block's,
as its trace did to its own (a span's report, `_differentiated`, runs as it traces, never as it is taken)."""


_PASS_WEIGHTS: contextvars.ContextVar[RowWeights | None] = _cache.traced_ambient(contextvars.ContextVar(
    "dew_router_pass_weights", default=None))
"""The weights a loop's later pass gives its routers' pass rows (`passed_with`), None outside one: a traced
value its layers read, which a reverse applying them again binds again (`_cache.traced_ambient`)."""


@contextlib.contextmanager
def passed_with(weights: RowWeights | None) -> Iterator[None]:
    """Within the block, a loop's later pass's `weights` over its routers' pass rows (`Router.pass_delta`,
    `Loop.router_deltas`): `[rows]` a pass's alike over its tokens, or `[..., rows]` a token's own, either as
    the run of rows it weighs (`ActiveRows`); None, a first pass's, which reads its routers as stored."""
    with _cache.ambient_at(_PASS_WEIGHTS, weights):
        yield


def pass_weights() -> RowWeights | None:
    """The weights the open later pass gives its routers' pass rows (`passed_with`), None outside one, read
    as a fact of their types (`_cache.read_ambient`)."""
    return _cache.read_ambient(_PASS_WEIGHTS)


def pass_weighed(path: tuple[str, ...]) -> bool:
    """Whether a looped router's parameter at `path` (its names below its decoder's params) is one a plain
    loop's later pass reads with the pass's own row weights and no operand of its tokens (`pass_change`'s
    weights of one row, `Router.logits`): a router's rows of change (`Router.pass_delta`, GPT OSS's
    `router_pass_delta`), and the kernel a pass's change adds to (an MoE layer's router, `gate`)."""
    return path[-1:] == ("router_pass_delta",) or path[-2:] in (("gate", "kernel"), ("gate", "pass_delta"))


def pass_change(wide: jax.Array, delta: jax.Array, weights: RowWeights, *,
                precision: PrecisionLike = None) -> jax.Array:
    """A router's change of its logits over `wide` (in at least fp32) on a loop's later pass: contracts 1D
    `[rows]` or per-batch `[B, 1, ..., rows]` weights into `delta` before multiplying `wide`, and reduces
    per-token `[..., rows]` weights elementwise over projected rows (`xla_products.weighed_small_product`)."""
    weighed, sliced = weighed_rows(weights, delta)
    return xla_products.weighed_small_product(wide, sliced, weighed, precision=precision)


@contextlib.contextmanager
def fixed_routers() -> Iterator[FixedRouters]:
    """Within the block, find the fixed routers a trace trains and whether its loss balances them
    (`FixedRouters`), each as it reports itself (`fixed_router`, `balancing`): no term of a loss but a
    balance loss or a z-loss reaches a fixed router's scores (`dew.objectives.routing.refuse_fixed_routers`).
    A router is trained where the trace differentiates its parameters, whatever path a stack, a pipeline
    or a bank stores them under; a frozen one, a distillation's teacher's among them, is not."""
    found = FixedRouters()
    with scoped(_FIXED, found):
        yield found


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
    if _FIXED.get() is not None:
        _differentiated(functools.partial(_trained, tuple(path)), params)


def _trained(path: tuple[str, ...]) -> None:
    """Report the router at `path` to the block open where a trace differentiates it (`fixed_router`): read
    as the report runs, so a span traced apart collects it apart and a block taking that span again
    (`_cache.collecting`)."""
    found = _FIXED.get()
    if found is not None:
        found.trained.append(path)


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

def chosen_experts(selected: Callable[[], jax.Array], shape: tuple[int, ...],
                   routes: Routes | None) -> jax.Array:
    """The experts a router uses: `selected()`, or the replayed record.

    `shape` is `[..., top_k]`, what the router's own choice has. `selected`
    is not traced when a record covers every token."""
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


def _all_rows(rows: P) -> bool:
    """Whether each device holds the full token set used by the router's histogram."""
    mesh = jax.sharding.get_abstract_mesh()
    return all(mesh.shape[axis] == 1 for axis in spec_axes(rows))


class Router(nn.Module):
    """Choose which experts a token goes to, and with what weight: `[..., k]`.

    The gate projection runs in fp32, as DeepSeek's does
    (`modeling_deepseek_v3.py:146`).

    `expert_bias` is DeepSeek's aux-loss-free balancing bias
    (`e_score_correction_bias`, arXiv 2408.15664), fp32 in the `moe`
    collection. It enters the selection only, so it changes which experts a
    token uses and not what they contribute, and no gradient reaches it.
    `router_losses.load_balance_update` computes its update and the step that
    applies it owns the write (MaxText `layers/moe.py:965-972` hands it back the same way).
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
    rows a whole number of blocks long)."""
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
        drawn = normal_kernel(self.init_std, nn.initializers.lecun_normal())['kernel_init']
        self.kernel = stored_param(self, 'kernel', declared(drawn, self.kernel_axes),
                                   (self.in_features, self.num_experts), jnp.float32)
        if self.pass_rows:
            # A row a later pass of a loop (`Loop.router_deltas`), drawn at zero: a pretrained router routes
            # every pass as it routed the first.
            axes = None if self.kernel_axes is None else ('groups', *self.kernel_axes)
            self.pass_delta = stored_param(self, 'pass_delta', declared(nn.initializers.zeros, axes),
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
        fused router counts all rows on the device. A split dispatch counts its own slots locally."""
        logits = self.logits(x)
        if weighs_one(self.top_k, self.normalize_weights, self.weight_sum_min,
                      single_softmax=self.num_experts == 1 and self.score_function == 'softmax'):
            # Its kernel's scores, and its rows of change where a loop's later passes read them.
            fixed_router(self.path, {'kernel': self.kernel, 'pass_delta': self.pass_delta} if self.pass_rows
                         else self.kernel)
        rows = projections.rows_split(logits)
        form = self.form
        bias = self.bias.value if self.expert_bias else None
        side = () if bias is None else (bias,)
        counted = counting and (rows is None or _all_rows(rows))
        local_logits = logits if rows is None else projections.device_rows(logits, rows)
        launched = rime_common.launch(routed, local_logits, *side, form=form, counted=counted)
        case = RouterCase(whole=rows is not None or launched_whole(logits, *side),
                          own=self._chooses_by_scores(tokens, media, routes, blocks),
                          dtype=jnp.dtype(logits.dtype), launch=launched)
        if select(ROUTER, case).kernel == 'rime':
            local = functools.partial(routed, **dict(launched.attrs))
            if rows is None:
                choices = local(logits, *side)
            else:
                outputs = (rows, rows, rows, P()) if counted else rows
                choices = on_shards(local, rows, (logits, *side), whole=(1,), out_specs=outputs)
            weights, indices, scores, *counts = choices
            # Selection captures and the auxiliary loss both read the assembled scores.
            if captures_any_method(self):
                selection = self.selection(scores)
                if self.expert_groups > 1:
                    self.group_mask(selection)
            self._sown(logits, scores, indices)
            return weights * self.routed_scaling_factor, indices, (counts[0] if counts else None)
        scores = form.scores(logits)
        indices = chosen_experts(lambda: self._selected(scores, tokens, media, blocks),
                                 (*scores.shape[:-1], self.top_k), routes)
        self._sown(logits, scores, indices)
        weights = form.weighed(logits, scores, bias, indices)
        return weights * self.routed_scaling_factor, indices, None

    @property
    def form(self) -> RouterForm:
        """How this router chooses and weighs its experts (`kernels.router.RouterForm`), XLA's arithmetic
        and Rime's launch's alike."""
        return RouterForm(self.top_k, self.score_function, self.normalize_weights, self.expert_bias,
                          self.bias_in_weights, self.expert_groups, self.groups_per_token, self.group_score,
                          self.excluded_group_score, self.weight_sum_epsilon, self.weight_sum_min)

    def _chooses_by_scores(self, tokens, media, routes: Routes | None, blocks) -> bool:
        """Whether this call chooses on its own scores alone, by its form (`form`), which the fused router
        computes (`kernels.router.ROUTER`): no hash table, routing blocks, replayed choice or media tokens'
        bias."""
        return (self.hash_vocab is None and self.routing_block is None and routes is None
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
            selection = self.form.grouped(selection, self.group_mask(selection))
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
        past each other, where the references' float32 routers multiply in IEEE float32. States and a kernel
        both stored in bf16 multiply as they lie: fp32 holds each of their products whole, so widening them
        first computes no other. A `logit_softcap` caps them (`capped_logits`)."""
        wide, precision = widened(x), exact_float32(self.precision)
        weights = pass_weights() if self.pass_rows else None
        if weights is None:
            score = functools.partial(xla_products.small_product, '...d,de->...e')
            stored = self.precision is None and jnp.result_type(x, self.kernel) == jnp.bfloat16
            logits = (score(x, self.kernel, dtype=jnp.bfloat16) if stored
                      else score(wide, self.kernel, precision=precision))
        else:
            weighed, delta = weighed_rows(weights, self.pass_delta)
            logits = xla_products.weighed_small_product(wide, delta, weighed, base=self.kernel,
                                                        precision=precision)
        return capped_logits(logits, self.logit_softcap)

    def group_mask(self, selection):
        """True where an expert sits in one of a token's best groups of their scores (`group_scores`,
        `RouterForm.group_mask`): a method of its own, so a capture of a router's choice reads it."""
        return self.form.group_mask(self.group_scores(selection), self.num_experts)

    def group_scores(self, selection):
        """Each expert group's score, by which a token's best groups are chosen (`RouterForm.group_scores`):
        `[..., expert_groups]`, a method of its own, so a capture of a router's choice reads it."""
        return self.form.group_scores(selection)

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
              ) -> tuple[jax.Array, jax.Array | Gather | None, dict]:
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
    inference = bool(_cache.EXPERT_WIRE.value)
    back = {} if x.by_token is None or inference else {'gathered': x.by_token}
    if x.scales is None and (hooked or not back):
        return x.tokens, x.rows, back
    if x.scales is None or not hooked:
        return gathered(x), None, {}
    token_dt = x.token_dtype or jnp.dtype(x.tokens.dtype)
    if x.token_dtype is not None or x.tokens.dtype != compute:
        from dew.nn import float_bits
        from dew.nn.kernels._gemm.hooks import ScaledRows

        # Only hand `ScaledRows` to GEMM when `lhs.astype(compute)` preserves `token_dt` losslessly; when
        # genuine wider tokens (e.g. fp32 -> bf16 compute) multiply before narrowing, keep `gathered(x)`.
        if not float_bits.dtype_lossless_in(token_dt, compute):
            return gathered(x), None, {}
        return x.tokens, x.rows, {'prologue': Hook(ScaledRows(token_dt), (Side(x.scales, ('rows',)),)),
                                  **back}
    return x.tokens, x.rows, {'prologue': Hook(_scaled, (Side(x.scales.astype(x.tokens.dtype), ('rows',)),)),
                              **back}


def _scaled(rows: jax.Array, scales: jax.Array) -> jax.Array:
    """A scaled stream's rows, each times its scale (`_streamed`'s prologue)."""
    return rows * scales[:, None].astype(rows.dtype)


@runtime_checkable
class AcceptsMxFp8[Parameters](Protocol):
    """An expert projection callback that consumes carried `formats.MxFp8` rows directly on non-differentiated
    wired exchanges instead of decoding back to float and re-quantizing (row 17855)."""

    accepts_mxfp8: ClassVar[bool]

    def __call__(self, tokens: jax.Array | formats.MxFp8, sizes: jax.Array, expert_ids: jax.Array,
                 parameters: Parameters) -> "Projected": ...


@runtime_checkable
class AcceptsWideCopy(Protocol):
    """An expert projection callback whose kernels and factors accept explicit `WideCopy` pairs during
    multi-round overflowing exchanges so grouped GEMM backward accumulates directly in `master.dtype`."""

    accepts_wide_copy: ClassVar[bool]


_PACKED_EXPERTS = formats.PACKED_BANKS
type _ExpertKernel = jax.Array | formats.PackedBank


def _projection_dtype(x, *matrices, dtype):
    """Promote the types of the decoded operands without decoding or
    allocating scalar stand-ins for a packed matrix or wired rows."""
    if dtype is None:
        rows = x.tokens if isinstance(x, Gathered) else x
        source = jnp.bfloat16 if isinstance(rows, formats.MxFp8) else rows
        dtype = jnp.result_type(source, *(w if isinstance(w, jax.Array) else w.dtype for w in matrices))
        if not jnp.issubdtype(dtype, jnp.inexact):
            dtype = jnp.promote_types(dtype, jnp.float32)
    return canonicalize_dtype(dtype=dtype)


def _plain_rows(x: jax.Array | Gathered | formats.MxFp8, compute: Dtype) -> jax.Array | Gathered:
    return x.decoded(compute) if isinstance(x, formats.MxFp8) else x


def expert_projection(x: jax.Array | Gathered | formats.MxFp8, kernel: _ExpertKernel | WideCopy | Layered,
                      group_sizes: jax.Array | None, dtype: Dtype | None, implementation: str,
                      precision: PrecisionLike, bias: jax.Array | None = None,
                      scatter: jax.Array | Combined | None = None, tensor_scale: jax.Array | None = None,
                      recipe: bool = True, weight_axes: LogicalAxes | None = None,
                      partial: tuple[str, ...] = (), row_scales: jax.Array | None = None, wide: bool = False,
                      owned: bool | None = None) -> jax.Array:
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
    `weight_axes`, the kernel's logical axes: where a mesh axis the partitioner holds splits its matrices,
    each device projects through its own share of them (`expert_shares.on_shares`); within such a map
    `partial` names the axes its share of their depth is cut along, over which its sums are added.
    `row_scales` `[rows]`, fp32 (`coded_rows.CodedRows.scales`), multiply each row's sums before their one
    rounding. `wide` returns the sums unrounded, in at least fp32. A quantization's rule over the layer
    forms the product itself (`expert_rules.ruled`, `owned` where the layer admitted it already), but an
    adapter's factors' (not `recipe`), trained in float.

    `gemm.gemm` selects each grouped launch where it runs. Both 'auto' and
    'pallas' use this selection. 'xla' forces ragged dot, also the CPU route.
    `generation.chosen(grouped_matmul=...)` requests a particular kernel
    and raises `selection.KernelRefused` if that launch cannot run the call.
    """
    stack, layer = (kernel.stack, kernel.layer) if isinstance(kernel, Layered) else (kernel, None)
    packed = isinstance(stack, _PACKED_EXPERTS)
    compute = _projection_dtype(x, stack, *(() if bias is None else (bias,)), dtype=dtype)
    if isinstance(bias, WideCopy):
        bias = bias.read_wide()
    if recipe and group_sizes is not None:
        # The kernels this projection's `implementation` names, a rule's ownership read under them.
        with _named(implementation):
            owned = ruled((kernel,)) if owned is None else owned
        if owned:
            matrices = ((kernel,) if isinstance(kernel, quantization.Annotated)  # served (`served_bank`)
                        else _recipe_matrices((kernel,)))
            assert matrices is not None
            return _scattered(ruled_product(_whole_rows(x, compute), matrices[0], group_sizes, compute,
                                            precision, bias=bias, row_scales=row_scales, wide=wide), scatter)
    if (group_sizes is not None and weight_axes is not None
            and (shares := bank_shares(kernel, weight_axes, precision=precision)) is not None):
        def projected(x, kernels, sizes, landed, bias):
            (share,) = kernels
            return expert_projection(x, share, sizes, compute, implementation, precision, bias=bias,
                                     scatter=landed, recipe=recipe, partial=shares.depth,
                                     wide=wide or row_scales is not None, owned=owned)

        if row_scales is not None:
            sums = on_shares(projected, (shares,), _plain_rows(x, compute), (kernel,), group_sizes)
            return _scattered(by_row(sums, row_scales).astype(compute), scatter)
        return on_shares(projected, (shares,), _plain_rows(x, compute), (kernel,), group_sizes, scatter, bias)
    with projection_role("experts"):
        if recipe and recipe_role() is not None and (matrices := _recipe_matrices((kernel,))) is not None:
            recipe_rows = x if isinstance(x, formats.MxFp8) else jnp.asarray(gathered(x), compute)
            taken = projections.recipe_projection(
                recipe_rows, matrices[0], group_sizes,
                out_dtype=compute, bias=None if bias is None else rounded_operand(bias, compute),
                tensor_scale=tensor_scale, rounded_to=compute)
        else:
            taken = None
    if taken is not None:
        return _scattered(taken, scatter)
    tokens, rows, prologue = _streamed(_plain_rows(x, compute), compute, hooked=not packed)
    with _named(implementation):
        # A combined call's product weighs its rows in its own launch's call but where packed, of a stacked
        # layer or biased (`combined.Combined`'s), or a partial sum, whose rows are summed after
        # (`expert_shares.summed_landed`).
        apart = _sums_after(scatter, packed or layer is not None or bias is not None or bool(partial)
                            or row_scales is not None)
        summed = at_least_fp32(compute) if wide else compute
        after: dict = (_biased(own_bias(bias, partial), compute) if row_scales is None else
                       {'epilogue': Hook(by_row, (Side(row_scales, ('rows',)),))})
        out = gemm.gemm(tokens, stack, group_sizes, compute=compute,
                        out_dtype=at_least_fp32(compute) if partial else summed,
                        precision=precision, layer=layer, gather=rows,
                        scatter=None if apart else scatter, **prologue, **after)
        return summed_landed(out, partial, summed, scatter if apart else None)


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


def paired_projections(x: jax.Array | Gathered, first: _ExpertKernel | Layered,
                       second: _ExpertKernel | Layered, group_sizes: jax.Array, dtype: Dtype | None,
                       implementation: str, precision: PrecisionLike) -> tuple[jax.Array, jax.Array]:
    """`expert_projection` of the same rows through two expert matrices of one shape (a gate's and an up
    projection's), as one paired product (`gemm.gemm`'s `paired`): a launch that takes the pair reads the rows
    once for both, and the call hands the two products on apart where its launch takes none
    (`grouped_matmul.APART`), each under `expert_projection`'s law. Both products take one compute dtype, the
    rows' and both matrices' however a matrix is held; two stacks read at one layer index (`Layered`, the same
    index: `ExpertMLP`'s kernels, `_one_layer`) pair at it, read in place, and stacks read at two indices each
    at its own. `Gathered` rows are read and scaled where they lie, as `expert_projection` reads them."""
    with _named(implementation):
        compute, paired = _paired(x, first, second, dtype, owned := ruled((first, second)))
    first_rows, second_rows = (_apart(x, (first, second), group_sizes, compute, implementation, precision,
                                      owned=owned) if paired is None else
                               _paired_call(paired, group_sizes, compute, implementation, precision))
    return first_rows, second_rows


class Adapters(NamedTuple):
    """An expert MLP's projections' low-rank updates (`LowRank`, None for a projection an adapter leaves
    alone), in its projections' order, over its dispatch's rows, `sizes` counting its groups' (an adapter
    set's an expert's adapters apart): each factor's product a grouped one in `dtype` under `implementation`
    and `precision` (`expert_projection`), no recipe's, its factors read as stored, its dropout's rows
    whole."""

    updates: tuple[LowRank | None, ...]
    sizes: jax.Array
    dtype: Dtype
    implementation: str
    precision: PrecisionLike

    def adapts(self, *indices: int) -> bool:
        """Whether an update adds to any of the projections at `indices`."""
        return any(self.updates[index] is not None for index in indices)

    def added(self, index: int, x: jax.Array | Gathered | formats.MxFp8, out: jax.Array,
              scatter: jax.Array | Combined | None = None,
              partial: tuple[str, ...] = ()) -> jax.Array:
        """`out`, the projection at `index`'s product of the rows `x`, with its update added where it takes
        one, each output row where `scatter` places the product's (`LowRank.added`)."""
        update = self.updates[index]
        if update is None:
            return out
        return update.added(out, self._rows(x, update), self._project, self.sizes, scatter, partial=partial)

    def paired(self, x: jax.Array | Gathered | formats.MxFp8, outs: tuple[jax.Array, jax.Array]
               ) -> tuple[jax.Array, jax.Array]:
        """A gated MLP's gate and up products of the rows `x` (`outs`), each with its update added, the two
        through one product of their `a` where both take one (`LowRank.paired`)."""
        first, second = self.updates[0], self.updates[1]
        if first is None or second is None:
            return self.added(0, x, outs[0]), self.added(1, x, outs[1])
        return first.paired(second, outs, self._rows(x, first, second), self._project, self.sizes)

    def paired_gated(self, x: jax.Array | Gathered | formats.MxFp8, outs: tuple[jax.Array, jax.Array],
                     hook: Callable) -> tuple[jax.Array, jax.Array, jax.Array | None]:
        """`paired` fusing `hook(gate, up)` into the adapter `prior=` store epilogue when eligible."""
        def land(rows, factor, counts, prior, other, *, other_is_gate: bool):
            compute = _projection_dtype(rows, factor, dtype=self.dtype)
            with _named(self.implementation):
                return _cache.unintercepted(expert_low_rank.prior_gated_product)(
                    rows, factor, counts, prior, other, hook=hook,
                    other_is_gate=other_is_gate, compute=compute, precision=self.precision)

        return expert_low_rank.paired_gated_updates(
            self.updates[0], self.updates[1], outs,
            lambda *ups: self._rows(x, *ups), self._project, self.sizes, land)

    def _rows(self, x: jax.Array | Gathered | formats.MxFp8, *updates: LowRank
              ) -> jax.Array | Gathered | formats.MxFp8:
        """`x` as `updates` read it: whole where any draws its dropout over it."""
        return x if all(update.key is None for update in updates) else _whole_rows(x, self.dtype)

    def _project(self, rows, factor: jax.Array | WideCopy, counts: jax.Array | None,
                 scatter: jax.Array | Combined | None = None,
                 prior: jax.Array | None = None,
                 partial: tuple[str, ...] = (), deferred: bool = True) -> jax.Array:
        if prior is not None:
            assert scatter is None and isinstance(rows, jax.Array)
            compute = _projection_dtype(rows, factor, dtype=self.dtype)
            with _named(self.implementation):
                return _cache.unintercepted(expert_low_rank.prior_product)(
                    rows, factor, counts, prior, compute=compute, precision=self.precision, deferred=deferred)
        # Trained in float, as QLoRA trains them, whatever rule quantizes the bank's own products.
        return _cache.unintercepted(expert_projection)(
            rows, factor, counts, self.dtype, self.implementation, self.precision, scatter=scatter,
            recipe=False, partial=partial)


def gated_experts(x: jax.Array | Gathered | formats.MxFp8, gate: _ExpertKernel | Layered,
                  up: _ExpertKernel | Layered, down: _ExpertKernel | Layered, group_sizes: jax.Array,
                  dtype: Dtype | None, implementation: str, precision: PrecisionLike,
                  activation: GatedActivation, limit: float | None,
                  scatter: jax.Array | Combined | None = None,
                  scales: tuple[jax.Array | None, ...] | None = None,
                  noted: Callable[[jax.Array], None] | None = None,
                  adapted: Adapters | None = None,
                  partial: tuple[str, ...] = (), owned: bool | None = None) -> jax.Array:
    """A gated expert MLP's output (gate, up, down projections of `x`'s expert-sorted rows with `activation`,
    clamped by `limit`), fusing gate+up+activation when `gated_mlp.fuses_grouped` chooses fused (via the GEMM
    template's `gated_hook`), else running apart (`_apart` +
    `gated_product` + `expert_projection`) or through a recipe chain (`_recipe_chain`). Outputs keep
    `compute` dtype; `scatter`, `scales`, `noted`, and `adapted` match `expert_projection`. Where a mesh axis
    the partitioner holds splits the hidden features, each device runs the whole MLP over its own share of
    them in one map (`expert_shares.gated_shares`), `partial` there the axes the down projection's sums are
    added over; an MLP whose rows a call reads between its products maps each product on its own."""
    with _named(implementation):
        # The kernels the MLP's `implementation` names, a rule's ownership read under them.
        owned = ruled((gate, up, down)) if owned is None else owned
        compute, paired = _paired(x, gate, up, dtype, owned)
    if (scales is None and noted is None and not owned
            and (shares := gated_shares(gate, up, down, precision=precision)) is not None):
        return _gated_on_shares(
            shares, x, gate, up, down, group_sizes, compute, implementation, precision,
            activation, limit, scatter, adapted=adapted, partial=partial, owned=owned)
    if paired is not None and bank_shares(gate, EXPERT_AXES['gate_proj'], precision=precision) is not None:
        paired = None
    down_stack, down_layer = (down.stack, down.layer) if isinstance(down, Layered) else (down, None)
    hook = None if separate_activation(activation) else gated_hook(activation, limit)
    gate_stack = gate.stack if isinstance(gate, Layered) else gate
    packed = isinstance(gate_stack, _PACKED_EXPERTS)
    with _named(implementation):
        # Asked of every call so the selector reports each grouped MLP's route; `whole` tracks whether the
        # launches read every operand whole.
        tokens, rows, prologue = (paired[:3] if paired is not None else
                                  (x.tokens, x.rows, {}) if isinstance(x, Gathered) else
                                  (x.codes, None, {}) if isinstance(x, formats.MxFp8) else (x, None, {}))
        permutation = None if isinstance(scatter, Combined) else scatter
        whole = launched_whole(paired, down_stack, group_sizes, permutation)
        adapted_pair = adapted is not None and adapted.adapts(0, 1)
        down_adapted = adapted is not None and adapted.adapts(2)
        adapter_b = (expert_low_rank.gated_b_spec(adapted.updates[0], adapted.updates[1], adapted.sizes,
                                                  compute)
                     if adapted_pair and adapted is not None and scales is None and noted is None
                     and not isinstance(down_stack, formats.MxFp8Bank) else None)
        fused = fuses_grouped(
            jax.ShapeDtypeStruct(tokens.shape, compute),
            None if packed else (jax.ShapeDtypeStruct(gate_stack.shape, compute),
                                 None if isinstance(down_stack, _PACKED_EXPERTS) else
                                 jax.ShapeDtypeStruct(down_stack.shape, compute)),
            precision, (activation, limit),
            paired=paired is not None and down_layer is paired[-1],
            down_prologue=not recipe_takes_experts(down_stack), whole=whole, group_sizes=group_sizes,
            gather=rows, scatter=permutation, layer=down_layer, prologue=prologue.get('prologue'),
            adapted=adapted_pair, adapter_b=adapter_b, down_adapted=down_adapted)
    def _down_apart(rows: jax.Array, tensor_scale: jax.Array | None = None) -> jax.Array:
        def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
            return expert_projection(
                rows, down, group_sizes, compute, implementation, precision, scatter=landed,
                tensor_scale=tensor_scale, weight_axes=EXPERT_AXES['down_proj'], partial=partial, owned=owned)

        out = adapted_rows(adapted, 2, rows, down_rows, scatter, partial=partial)
        return _computed(out, compute, scatter)

    # The selector chooses `fused` for unadapted pairs or `adapted_fused` for adapted `prior=` epilogues.
    if paired is None or hook is None or not fused or isinstance(down_stack, formats.MxFp8Bank):
        combined = (scatter if isinstance(scatter, Combined) and not partial and scatter.places is None
                    else None)
        if (hook is not None and scales is None and noted is None and adapted is None
                and (chained := _recipe_chain(x, (gate, up, down), hook, group_sizes, compute,
                                              scatter=combined)) is not None):
            return chained if combined is not None else _scattered(chained, scatter)
        gate_scale, up_scale, down_scale = scales or (None, None, None)
        gate_rows, up_rows = (_apart(x, (gate, up), group_sizes, compute, implementation, precision,
                                     (gate_scale, up_scale),
                                     (EXPERT_AXES['gate_proj'], EXPERT_AXES['up_proj']), owned)
                              if paired is None else
                              _paired_call(paired, group_sizes, compute, implementation, precision))
        if adapted is not None:
            gate_rows, up_rows = adapted.paired(x, (gate_rows, up_rows))
        gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                              checkpoint_name(up_rows, Residual.UP_PROJ))
        hidden = named_gated_product(gated_product(activation)(*swiglu_clamped(gate_rows, up_rows, limit)))
        if noted is not None:
            noted(hidden)
        return _down_apart(hidden, down_scale)
    if adapted_pair:
        assert adapted is not None
        gate_rows, up_rows = _paired_call(paired, group_sizes, compute, implementation, precision)
        gate_rows, up_rows, hidden_fwd = adapted.paired_gated(x, (gate_rows, up_rows), hook)
        assert hidden_fwd is not None
    else:
        gate_rows, up_rows, hidden_fwd = _paired_call(
            paired, group_sizes, compute, implementation, precision, epilogue=rounded_gated(hook, compute),
            named=(Residual.GATE_PROJ, Residual.UP_PROJ, None))
    # Named where a remat policy reads them too, as the down projection's operands (`fused_products`).
    gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                          checkpoint_name(up_rows, Residual.UP_PROJ))
    plan = down_plan(dense=False, down_adapted=down_adapted, explicit_scatter=permutation is not None)
    if not plan.uses_down_gemm:
        hidden = named_gated_product(gemm.formed_rows(hook, compute, gate_rows, (up_rows,), hidden_fwd))
        return _down_apart(hidden)
    with _named(implementation):
        # A packed down bank's or a stacked layer's product takes no combine in its call (`_sums_after`).
        apart = _sums_after(scatter, down_layer is not None or isinstance(down_stack, _PACKED_EXPERTS)
                            or bool(partial))
        out = gemm.gemm(gate_rows, down_stack, group_sizes, compute=compute,
                        out_dtype=at_least_fp32(compute) if partial else compute, precision=precision,
                        layer=down_layer, scatter=None if apart else scatter,
                        prologue=Hook(hook, (Side(up_rows, ('rows', 'depth')),)), applied=hidden_fwd,
                        applied_name=plan.applied_name)
        out = summed_landed(out, partial, compute, scatter if apart else None)
    return _computed(out, compute, scatter)


def _gated_on_shares(
        shares, x: jax.Array | Gathered | formats.MxFp8, gate: _ExpertKernel | Layered,
        up: _ExpertKernel | Layered, down: _ExpertKernel | Layered, group_sizes: jax.Array,
        compute: Dtype, implementation: str, precision: PrecisionLike, activation: GatedActivation,
        limit: float | None, scatter: jax.Array | Combined | None, *, adapted: Adapters | None,
        partial: tuple[str, ...], owned: bool, run: Callable | None = None) -> jax.Array:
    """Run `gated_experts`, or `run` of its arguments, admitted already (`owned`), over each device's
    `shares` of `gate`/`up`/`down`, carrying any gate, up and down LoRA factors: the map's rows placed as it
    enters them (`on_shares`); its hidden rows, the down projection's, vary too along the enclosing axes its
    gate, up and group sizes vary along (`entered_rows`), and along the hidden axes its sums add over
    (`partial`, which its adapter's rows read as their placement, `adapted_rows`)."""
    hidden_axes, width_axes = shares[-1].depth, shares[-1].width
    hidden_rows = entered_rows((gate, up, group_sizes), jax.sharding.get_abstract_mesh()).varying
    extra = (((), ()) if adapted is None
             else expert_low_rank.share_extra(adapted.updates, adapted.sizes, hidden_axes, width_axes))

    def own(x, kernels, sizes, landed, bias, *rest):
        del bias
        gates, ups, downs = _one_layer(kernels)
        local_ad = None
        if adapted is not None:
            local_updates, local_sizes = expert_low_rank.unpack_share_updates(adapted.updates, rest)
            local_ad = Adapters(local_updates, local_sizes, adapted.dtype, adapted.implementation,
                                adapted.precision)
        with with_row_axes(hidden_rows):
            return (run or gated_experts)(x, gates, ups, downs, sizes, compute, implementation, precision,
                                          activation, limit, landed, adapted=local_ad,
                                          partial=(*partial, *hidden_axes), owned=owned)

    return on_shares(own, shares, _plain_rows(x, compute), (gate, up, down), group_sizes, scatter,
                     extra=extra)


def adapted_rows(adapted: Adapters | None, index: int, rows, product: Callable[..., jax.Array],
                 scatter: jax.Array | Combined | None, *, partial: tuple[str, ...] = ()) -> jax.Array:
    """A last projection's `product` of `rows`, each landed at its slot where `scatter` places it, with its
    adapter's update (`adapted`, at its `index`) added where it takes one (`Adapters.added`): where
    `scatter` weighs and sums the rows into their tokens (`Combined`), both base and adapter accumulate into
    one wide token sum with `initial` added once before one final round to the compute dtype (row 19312)."""
    if adapted is None or not adapted.adapts(index):
        return product(scatter)
    with with_row_axes(partial):
        if isinstance(scatter, Combined):
            held = expert_low_rank.wide_combine(scatter, adapted.dtype)
            return _computed(adapted.added(index, rows, product(held), held, partial=partial), adapted.dtype,
                             scatter)
        return adapted.added(index, rows, product(scatter), scatter, partial=partial)


def _apart(x: jax.Array | Gathered | formats.MxFp8, kernels: tuple, group_sizes: jax.Array, compute: Dtype,
           implementation: str, precision: PrecisionLike, scales: tuple[jax.Array | None, ...] | None = None,
           axes: tuple[LogicalAxes | None, ...] | None = None, owned: bool | None = None
           ) -> tuple[jax.Array, ...]:
    """`expert_projection` of `x` through each of `kernels` on its own, at its delayed-scaling NVFP4 tensor
    scale of `scales` where given, each output the compute dtype's; under a run's recipe that takes them all
    with no delayed scale, one recipe product of their columns side by side (`_recipe_joined`)."""
    scales = scales or (None,) * len(kernels)
    axes = axes or (None,) * len(kernels)
    if all(scale is None for scale in scales) and (
            joined := _recipe_joined(x, kernels, group_sizes, compute)) is not None:
        return joined
    return tuple(_computed(expert_projection(x, kernel, group_sizes, compute, implementation, precision,
                                             tensor_scale=scale, weight_axes=ax, owned=owned), compute)
                 for kernel, scale, ax in zip(kernels, scales, axes, strict=True))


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
                  group_sizes: jax.Array, compute: Dtype, *, scatter=None) -> jax.Array | None:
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
        rows = (x if (isinstance(x, formats.MxFp8)
                      or (isinstance(x, Gathered) and x.scales is None and x.by_token is not None
                          and (x.token_dtype is None or x.token_dtype == compute)))
                else jnp.asarray(gathered(x), compute))
        chained = projections.recipe_chain(rows, up, down, hook, out_dtype=compute, gate=gate,
                                           group_sizes=group_sizes, names=chain_names(grouped=True),
                                           rounded_to=compute, scatter=scatter)
    return None if chained is None else _computed(chained, compute)


def _recipe_matrices(kernels: tuple) -> tuple[jax.Array, ...] | None:
    """Each of `kernels`' matrices as a recipe's product reads them, a stack's at its layer and a
    `WideCopy` bound through `read_wide`; None where any is a packed bank, its own product's."""
    matrices = []
    for kernel in kernels:
        stack = kernel.stack if isinstance(kernel, Layered) else kernel
        if not isinstance(stack, (jax.Array, WideCopy)):
            return None
        weight = stack.read_wide() if isinstance(stack, WideCopy) else stack
        matrices.append(weight[kernel.layer] if isinstance(kernel, Layered) else weight)
    return tuple(matrices)


def _paired_call(paired: tuple, group_sizes: jax.Array, compute: Dtype, implementation: str,
                 precision: PrecisionLike, *, epilogue=None, named: tuple = ()) -> tuple:
    """The paired product `_paired` describes (`paired`), its outputs the compute dtype's: the two products,
    or what `epilogue` makes of their accumulators, `named` naming them (`gemm.gemm`'s)."""
    tokens, rows, prologue, first_stack, second_stack, layer = paired
    count = len(named) if named else 2
    hooks = {} if epilogue is None else {"epilogue": Hook(epilogue), "named": named}
    with _named(implementation):
        outputs = gemm.gemm(tokens, first_stack, group_sizes, compute=compute,
                            out_dtype=compute, out_dtypes=(compute,) * count, precision=precision,
                            paired=second_stack, layer=layer, gather=rows, **prologue, **hooks)
    return tuple(_computed(output, compute) for output in outputs)


def _computed(output: jax.Array, compute: Dtype, landed: jax.Array | Combined | None = None) -> jax.Array:
    """A projection's output in the compute dtype, whichever arm made it: paired or apart, its dtype the
    same (a no-op where it already is); a wide combine's (`landed`, `Combined.wide`) its accumulator, which
    its caller rounds once with its other terms (the devices' own experts' sums)."""
    return output if isinstance(landed, Combined) and landed.wide else output.astype(compute)


def _paired(x: jax.Array | Gathered | formats.MxFp8, first: _ExpertKernel | Layered,
            second: _ExpertKernel | Layered, dtype: Dtype | None, owned: bool) -> tuple[Dtype, tuple | None]:
    """The compute dtype of a paired product of `first` and `second` over `x` (`paired_projections`: the
    rows' and both matrices' however a matrix is held), and what the product takes: the template's tokens,
    the rows it gathers and its prologue (`_streamed`), both stacks and the layer read; None where the two
    run apart: matrices of two layer indices (or a stack's layer beside a matrix), a
    packed bank (its product the NVFP4 one, which pairs with none), a run's low-precision recipe that takes
    the experts (`recipe_refusal`), or a quantization's rule that does (`owned`, as the layer was admitted,
    `expert_rules.ruled`); experts the recipe leaves pair as without one."""
    (first_stack, layer), (second_stack, second_layer) = (
        (kernel.stack, kernel.layer) if isinstance(kernel, Layered) else (kernel, None)
        for kernel in (first, second))
    compute = _projection_dtype(x, first_stack, second_stack, dtype=dtype)
    if (layer is not second_layer or isinstance(first_stack, _PACKED_EXPERTS)
            or isinstance(second_stack, _PACKED_EXPERTS) or recipe_takes_experts(first_stack) or owned):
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


def narrowed_before_dispatch(kernel: _ExpertKernel | Layered, compute: Dtype) -> bool:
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
            and not recipe_takes_experts(kernel))


@contextlib.contextmanager
def inference_exchanges() -> Iterator[None]:
    """Trace the calls inside as draws (`_cache.EXPERT_WIRE`): a server's step and prefill, a sampler's
    generation, the boundaries that own them, each of which takes no derivative. An expert layer's exchange
    moves its rows there as its recipe's codes and scales (`ExpertMLP`, `rows_wire`); anywhere else, a
    training step writing a cache among them, as they are, whose weight gradient the recipe reads (row
    17329's EP review: a cache's write permission named no draw)."""
    with _cache.EXPERT_WIRE(new_value=True):
        yield


def rows_wire(first: _ExpertKernel | Layered, compute: Dtype, rows: Dtype) -> str | None:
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
            or not recipe_takes_experts(stack)):
        return None
    return held[0].recipe


def _named(implementation: str) -> contextlib.AbstractContextManager:
    """The launches an expert projection's `implementation` names: XLA's for 'xla', whichever choice decides
    its bank's product (`EXPERT_PRODUCTS`), each choice's own for 'auto' and 'pallas'
    (`expert_projection`); any other name is refused."""
    if implementation not in GROUPED_MATMULS:
        raise ValueError(f"implementation must be one of {list(GROUPED_MATMULS)}, got {implementation!r}")
    if implementation != 'xla':
        return contextlib.nullcontext()
    return generation.chosen(**dict.fromkeys(EXPERT_PRODUCTS, 'xla'))


class ExpertLinear(nn.Module):
    """One matrix per expert, `[exp, in_features, features]`; `ExpertMLP`
    reads the kernel and projects tokens sorted by expert through
    `expert_projection`. `kernel_axes` are its logical axes, as its owner
    declares them where it makes it, and `dispatch` the dispatch its owner's mixture states, which its box
    names (`sharding.ExpertBox`)."""
    num_experts: int
    in_features: int
    features: int
    init_std: float | None = None  # normal std of every expert; None: per-expert lecun normal
    kernel_axes: LogicalAxes | None = None
    dispatch: str = 'auto'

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
        self.kernel = packed_matrix(self, 'kernel', lambda: stored_param(
            self, 'kernel',
            declared(normal_kernel(self.init_std, nn.initializers.variance_scaling(
                1.0, 'fan_in', 'truncated_normal', in_axis=-2, out_axis=-1,
                batch_axis=(0,)))['kernel_init'], self.kernel_axes, self.dispatch),
            (self.num_experts, self.in_features, self.features), jnp.float32))
        # Its amax history under a delayed-scaling NVFP4 recipe that takes the experts (`dense.amax_history`,
        # row 12721), as a Dense holds its own; a packed bank the recipe never takes holds none.
        with projection_role("experts"):
            self.history = (None if isinstance(self.kernel, _PACKED_EXPERTS)
                            else amax_history(self, 'amax_history', (self.in_features, self.features)))

    def low_rank(self) -> LowRank | None:
        """An adapter's update of this bank's products (`dew.lora`, `expert_low_rank`); None for none."""
        return None

    def served(self, kernel: jax.Array, how) -> quantization.Annotated:
        """Its `kernel` stored quantized by `how`, here where it is declared (`expert_rules.served_bank`)."""
        return quantization.stored_quantized(self, 'kernel', kernel, how)

    def stacked(self) -> _ExpertKernel | Layered:
        """The bank (`kept_slices.StackedLeaf`)."""
        return self.kernel

    def slice_axes(self, count: int) -> LogicalAxes | None:
        """The axes of the `count` experts an adapter trains whole (`kept_slices.StackedLeaf`): a batch of the
        bank's matrices no mesh axis splits (`groups`), which its dispatch reads whole on every device."""
        del count  # A batch of matrices whatever its count.
        return ('groups', *self.kernel_axes[1:]) if self.kernel_axes else None

    def kept(self) -> Kept | None:
        """The experts of this bank an adapter trains whole (`dew.lora`, `kept_slices`); None for none."""
        return None

    def variants(self) -> Variants | None:
        """The adapters a call's rows run over this bank under, of an adapter set of it (`dew.lora`); None
        where every row runs one."""
        return None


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
        wire: str | None = None, wire_dtype: Dtype | None = None, variants: Variants | None = None,
        summed_dtype: Dtype | None = None) -> Projected:
    """Run every routed token through its expert, and return the slots in
    token order, or with `combined` each token's slots weighed by `input_weights` and summed, after its
    `initial` row (`[..., width]`, a mixture's shared experts' output) where given: the sum's first term,
    rounded with the routes' once, its cotangent the token's own, in `output_dtype` or `summed_dtype` where
    given (GPT-OSS's, its rows' promotion with their weights), each combine then kept wide until it.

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

    `dispatch='auto'`, the default, is `'exchange'` where the axes the rules split the experts over
    (`expert_axes`: the expert axis, fsdp, or both) and their parameters are placed over
    (`banks_placed_over`: a bank the layout keeps whole, none) hold more than one device, where the experts
    stay in place, and `'global'` on any other (ledger 1711: on a 4-way expert mesh, global gathered
    200,704 bytes of eight experts' weights a step, exchange moved 4,096; rows 16442, 16509: an FSDP8 step
    gathered every layer's 256 experts, 24.4% of its time). `dispatch='global'` routes the tokens where they
    are, in a `shard_map` that holds them as the residual stream does, so each device runs its own rows
    through every expert on device-local rows, as the Pallas kernels need (MaxText's
    `sparse_matmul_route_and_compute`). Where an axis splitting the experts' banks splits none of the rows
    (rows no batch axis divides, or a batch axis's share no other divides), each of its devices projects its
    rows through its own experts alone, their outputs summed once (`own_experts.OwnExperts`).
    `'exchange'` is expert parallelism with the exchange's axes manual: each device sends each shard owning
    experts its slots' rows in one `ragged_all_to_all` and takes them back in another (`_exchange_shard`),
    keeping every slot; a combined dispatch's tokens each once to each shard holding any of its experts, its
    slots summed there and one row a token returned (`_exchange_combined`);
    rows the batch axes do not divide are padded. Its banks are read where they lie; any other parameter, and
    a global dispatch's banks, enter in their stored shards and are gathered inside, so gradients leave
    reduce-scattered.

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

    Under a recipe scaling its products currently (NVFP4's current scaling), each product `project` calls
    takes its tensor scales from what one device sees: its rows' from the rows it is handed (a device's own,
    an exchange round's), its matrix's from the bank's share the device holds; the 16-wide block scales carry
    the local range, so a mesh holds check 1 against one device, not bit for bit, and no collective runs
    inside `project`, whose branches need not agree across devices (row 19404).

    `variants`, an adapter set's rows: `project`'s groups are then each expert's adapters apart
    (`Variants.groups`), its sizes and ids theirs, the slots, their capacity and the shards that own them the
    experts' as without it.

    `wire`, a low-precision recipe (`WIRES`, `rows_wire`) derived automatically in draws when None: exchanges
    move rows as quantized codes and scales (`Wired`, sender-rounded to `wire_dtype` when stated) and decode
    them in the projection; differentiated calls and `wire=None` elsewhere move raw rows."""
    checked_dispatch(x, indices, input_weights, initial, parameters, parameter_axes, num_experts=num_experts,
                     dispatch=dispatch, combined=combined, wire=wire)
    with typed_mesh(x):
        axes = _exchanged_over(parameters, parameter_axes, num_experts=num_experts, dispatch=dispatch,
                               initializing=initializing)
        dispatch = 'exchange' if axes else 'global'
        if (wire is None and dispatch == 'exchange' and not initializing and bool(_cache.EXPERT_WIRE.value)
                and parameter_axes and expert_bank(parameter_axes[0])
                and isinstance(parameters, tuple) and parameters
                and isinstance(parameters[0], (jax.Array, Layered, *_PACKED_EXPERTS))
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
        summed = summed_dtype if combined and summed_dtype not in (None, output_dtype) else None
        if capacity == 0 or not indices.size:
            return _admitted_none(project, x, indices, parameters, groups=num_experts * each,
                                  output_dtype=summed or output_dtype, combined=combined, initial=initial)
        # The slots and their counts where given, as one argument the dispatch's rule holds undifferentiated.
        routing = indices if sizes is None else (indices, sizes)
        outer_rows = entered_rows(input_operands(x), jax.sharding.get_abstract_mesh())
        run = functools.partial(
            _dispatched, project, parameter_axes=parameter_axes, num_experts=num_experts, variants=each,
            axes=axes, dispatch=dispatch, output_dtype=output_dtype, initializing=initializing,
            capacity=capacity, gathered_project=gathered_project, combined=combined, wire=wire,
            wire_dtype=wire_dtype, outer_rows=outer_rows, summed=summed)
        if pipeline_stages() > 1:
            # A pipeline's stages trace the dispatch inside their own manual
            # axes, which a jvp rule traced outside them cannot hold.
            return run(x, routing, parameters, input_weights, initial)
        at_rung = functools.partial(_at_rung, run, RECOMPUTED.value, RETAINED.value, OFFLOADED.value)
        return _stored_primal(at_rung, x, routing, parameters, input_weights, initial)


def _exchanged_over(parameters, parameter_axes: Sequence[LogicalAxes], *, num_experts: int, dispatch: str,
                    initializing: bool) -> tuple[str, ...]:
    """The mesh axes an `expert_dispatch` exchanges its rows over, none for the global dispatch: of those the
    rules split its experts over (`expert_axes`: the expert axis, fsdp, or both), the ones their parameters
    are placed over (`banks_placed_over`: a bank the layout keeps whole splits over none), as its stated
    `dispatch` resolves there (`exchange_axes`, the one decision a run's memory and placement read for its
    banks). An exchange stated where no such axes divide the experts is refused."""
    mesh = jax.sharding.get_abstract_mesh()
    axes = exchange_axes(dispatch, num_experts, banks_placed_over(
        parameters, parameter_axes, expert_axes(num_experts, mesh), mesh), mesh)
    if dispatch == 'exchange' and not initializing and not exchanges(
            num_experts, math.prod(mesh.shape[axis] for axis in axes)):
        raise LayoutRefused("exchange dispatch needs mesh axes greater than one that the rules split "
                            "num_experts over (`expert_axes`: the expert axis, fsdp, or both) and the "
                            "experts' parameters are placed over (`banks_placed_over`)")
    return axes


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
        (out,) = placed_for_map((spec,), (constrained(out, spec),), held_manual(spec_axes(spec)))
    return out, tuple(jnp.zeros(each.shape, each.dtype) for each in observed)


def _at_rung(run, recomputed: tuple[str, ...] | None, retained: tuple[str, ...],
             offloaded: tuple[str, ...], *operands):
    """Trace the launch and its delayed JVP under the same immutable residual policy. A checkpoint
    can linearize the stored primal after the layer that requested its expert activations has returned."""
    with recomputing(recomputed, retained=retained, offloaded=offloaded):
        return run(*operands)


def _stored(run, x, indices, parameters, input_weights, initial):
    """Read the banks in the dispatch's dtype (`narrowed_before_dispatch`).
    The transpose sums gradients over devices in that same dtype."""
    return run(x, indices, parameters, input_weights, initial)


def _stored_meaning(*operands):
    """Even inside generation, differentiate the grouped program at every order."""
    with _cache.EXPERT_WIRE(new_value=False):
        return _stored(*operands)


def expert_compute_dtype(x: jax.Array, *parameters: _ExpertKernel, dtype: Dtype | None) -> Dtype:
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


def _dispatch_local(project, x, indices, parameters, input_weights, initial, sizes, ordinals, *,
                    groups: int, gathered_project, combined: bool, dropped: bool, mesh,
                    outer_rows: RowPlacement, summed: Dtype | None = None) -> Projected:
    def local(x, indices, parameters, input_weights, initial, sizes, ordinals):
        return _sorted_locally(project, x, indices, parameters, input_weights, num_experts=groups,
                               gathered_project=gathered_project, sizes=sizes, combined=combined,
                               dropped=dropped, initial=initial, ordinals=ordinals, summed=summed)

    operands = (x, indices, parameters, input_weights, initial, sizes, ordinals)
    with with_row_axes(outer_rows.varying, replicated=outer_rows.replicated):
        placed = None if mesh.empty or not mesh.explicit_axes else explicit_placement(jax.typeof(x))
        if placed is None:
            return local(*operands)
        lead = (*placed.spec.partitions, *(None,) * x.ndim)[:x.ndim - 1]
        out_spec = P(*lead, None) if combined else P(*lead, None, None)
        return jax.sharding.auto_axes(axes=mesh.explicit_axes, out_sharding=(out_spec, P()))(local)(*operands)


def _dispatch_inner[Parameters](
        exchanging: bool, combined: bool, experts: Sequence, stored: Sequence,
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected], *,
        groups: int, axes: tuple[str, ...], output_dtype: Dtype, capacity: int | None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None,
        wire: str | None, wire_dtype: Dtype | None, summed: Dtype | None = None) -> Callable:
    """Select the per-device dispatch body and validate exchange expert ownership."""
    if not exchanging:
        return functools.partial(_sorted_locally, project, num_experts=groups,
                                 gathered_project=gathered_project, combined=combined,
                                 dropped=capacity is not None, summed=summed)
    if any(own_split(entry, axes) is None for entry in experts):
        raise LayoutRefused(
            f"exchange dispatch holds each device's own experts, so every expert parameter splits its expert "
            f"dimension over the exchange's axes {axes}, or a leading part of them and sums over the rest; "
            f"the rule table places them {stored}")
    shared = {"num_experts": groups, "axes": axes, "output_dtype": output_dtype,
              "capacity": capacity, "wire": wire, "wire_dtype": wire_dtype}
    if combined:
        return functools.partial(_exchange_combined, project, gathered_project=gathered_project,
                                 summed=summed, **shared)
    return functools.partial(_exchange_shard, project, **shared)


def _dispatched[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array | tuple[jax.Array, jax.Array], parameters: Parameters,
        input_weights: jax.Array | None, initial: jax.Array | None = None, *,
        parameter_axes: Sequence[LogicalAxes],
        num_experts: int, variants: int, axes: tuple[str, ...], dispatch: str, output_dtype: Dtype,
        initializing: bool, capacity: int | None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        combined: bool = False, wire: str | None = None, wire_dtype: Dtype | None = None,
        outer_rows: RowPlacement | None = None, summed: Dtype | None = None) -> Projected:
    """Dispatch the checked routes, their counts where supplied, and the selected local or exchange map, the
    routes each a group's: an expert's, or one of its `variants`' (`expert_dispatch`); an exchange over the
    `axes` the experts split over (`expert_axes`), each device's experts the run its linear index over them
    names."""
    indices, sizes = indices if isinstance(indices, tuple) else (indices, None)
    groups = num_experts * variants
    mesh = jax.sharding.get_abstract_mesh()
    if outer_rows is None:
        outer_rows = entered_rows(input_operands(x), mesh)
    shards = math.prod(mesh.shape[axis] for axis in axes)
    exchanging = dispatch == 'exchange' and not initializing and x.size > 0
    all_manual = set(mesh.axis_names) <= set(mesh.manual_axes)
    depths = [(bank.stack if isinstance(bank, Layered) else bank).shape[-2]
              for bank in expert_banks(parameters, parameter_axes)]
    if not exchanging and (initializing or mesh.empty or all_manual):
        ranked = held_places(None, x.shape[:-1], (), None, x.dtype, depths, outer_rows)
        return _dispatch_local(project, x, indices, parameters, input_weights, initial, sizes, ranked,
                               groups=groups, gathered_project=gathered_project, combined=combined,
                               dropped=capacity is not None, mesh=mesh, outer_rows=outer_rows, summed=summed)
    positions = ('activation_batch', 'activation_length')[:x.ndim - 1]
    routed_positions = x.shape[:-1]
    held_rows = exchanged_rows((x, indices, input_weights, initial), positions,
                               axes if exchanging else None, groups)
    (x, indices, input_weights, initial), (tokens, routing) = held_rows.operands, held_rows.mapped
    split = spec_axes(tokens)
    order = row_order(tokens, x.shape[:-1], mesh)
    ordinals = held_places(held_rows, routed_positions, order, axes if exchanging else None, x.dtype, depths,
                           outer_rows)
    # A pipeline's vmapped stage dimension must be manual. With one stage
    # there is no pipeline or corresponding cotangent reduction.
    if pipeline_stages() > 1 and STAGE_AXIS not in mesh.manual_axes:
        split.add(STAGE_AXIS)
    if not split and mesh.size > 1:
        # Rows every device holds whole: where axes split the experts' banks, each device projects its own
        # experts' rows, else each product maps its banks' shares itself.
        project, gathered_project = own_projects(project, gathered_project, parameters, parameter_axes,
                                                 num_experts, groups, output_dtype, mesh, combined=combined)
        return _dispatch_local(project, x, indices, parameters, input_weights, initial, sizes, ordinals,
                               groups=groups, gathered_project=gathered_project, combined=combined,
                               dropped=capacity is not None, mesh=mesh, outer_rows=outer_rows, summed=summed)
    manual = held_manual(split)  # The one set the parameters' specs, operands' placement and map read.
    # Where every axis the map holds is Explicit, a parameter's spec is its type's (`_parameter_specs`).
    explicit = manual <= set(mesh.explicit_axes)
    stored, experts = _parameter_specs(parameters, parameter_axes, manual, explicit=explicit)
    held = jax.tree.unflatten(jax.tree.structure(parameters), stored)
    if not exchanging:
        # The banks' experts split by axes the map leaves, which split none of its rows: each device of them
        # projects its own experts' rows.
        project, gathered_project = own_projects(project, gathered_project, parameters, parameter_axes,
                                                 num_experts, groups, output_dtype, mesh, manual,
                                                 combined=combined)
    inner = _dispatch_inner(exchanging, combined, experts, stored, project, groups=groups, axes=axes,
                            output_dtype=output_dtype, capacity=capacity, gathered_project=gathered_project,
                            wire=wire, wire_dtype=wire_dtype, summed=summed)
    # Every device holds every row where no axis larger than one splits them: its slots are the routing's
    # whole, and the routing's counts its groups' sizes (`expert_dispatch`'s `sizes`).
    counted = sizes if not exchanging and _all_rows(routing) else None

    # The axes splitting the routed rows, a pipeline's stage none of them (its stages run other layers).
    rows_axes = tuple(sorted(split - {STAGE_AXIS}))
    map_var = frozenset(split) | (frozenset(axes) if exchanging else frozenset())
    map_rep = frozenset(manual) - map_var
    dispatch_var = (*outer_rows.varying, *sorted(map_var))
    dispatch_rep = (*outer_rows.replicated, *sorted(map_rep))

    def body(x, indices, parameters, input_weights, initial, sizes, ordinals):
        # Each product's current scales its own rows' as this device sees them (`expert_dispatch`): no
        # collective inside `project`, whose branches each device takes by its own rows, but a rule's over its
        # experts, whose statistics span each expert's rows on every device (`expert_rules.ruled_product`).
        # An adapter's groups read where they lie at this device's index over the exchange's axes
        # (`expert_routes.Groups.first`).
        with (_cache.EXCHANGED(new_value=axes if exchanging else ()),
              _cache.ROWS_SPLIT(new_value=rows_axes if order is None else order),
              with_row_axes(dispatch_var, replicated=dispatch_rep)):
            projected, observed = inner(
                x, indices, _read_parameters(parameters, held, parameter_axes, output_dtype,
                                             num_experts // shards if exchanging else None, axes),
                input_weights, **({} if sizes is None else {"sizes": sizes}),
                **({} if initial is None else {"initial": initial}),
                **({} if ordinals is None else {"ordinals": ordinals}))
        # The largest magnitudes over every device's rows.
        return projected, jax.lax.pmax(observed, rows_axes)

    weighted, counts = None if input_weights is None else routing, None if counted is None else P()
    # The initial term lies as the tokens do, each device's own rows' (`_sorted_locally`'s combine).
    started = None if initial is None else tokens
    # The positions' places lie as the tokens do.
    ranked = None if ordinals is None else P(*spec_partitions(tokens, x.ndim)[:-1])
    in_specs = (tokens, routing, held, weighted, started, counts, ranked)
    # Every operand placed as the map takes it where an axis it holds is Explicit (`sharding.placed_for_map`,
    # as `manual_map` places its own): the rows, the initial term and, on a mixed mesh, the parameters.
    operands = placed_for_map(in_specs, (x, indices, parameters, input_weights, initial, counted, ordinals),
                              manual)
    out_specs = (tokens if combined else P(*routing, None), P())

    def mapped(*operands, mesh=mesh):
        return jax.shard_map(body, mesh=mesh, axis_names=manual, in_specs=in_specs, out_specs=out_specs,
                             check_vma=False)(*operands)

    projected, observed = ruled_map(mapped, mesh, manual, out_specs)(*operands)
    return held_rows.back(projected, routed=not combined), observed


def _sorted_locally[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        input_weights: jax.Array | None, *, num_experts: int,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        sizes: jax.Array | None = None, combined: bool = False, dropped: bool = True,
        initial: jax.Array | None = None, ordinals: jax.Array | None = None,
        summed: Dtype | None = None) -> Projected:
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
    own store could not write whole). The slots project in the block of their places in the routed positions'
    order where `ordinals` gives the positions' (`expert_rules.placed_rows`)."""
    top_k = indices.shape[-1]
    tokens = x.reshape(-1, x.shape[-1])
    experts = indices.ravel()
    ordered, fused_bounds, fused_inverse = routed_order(experts, num_experts)
    order = ordered.slots
    with placed_rows(None if ordinals is None else slot_places(ordinals, top_k)[order]):

        @functools.cache
        def inverse() -> jax.Array:
            # The slots back in their own order, gathered alike forward and back (`_permute`), found once
            # where a reordering reads it: a gathered projection's rows come back in slot order already.
            return _inverted(order) if fused_inverse is None else fused_inverse

        def kept(projected: jax.Array, ids: jax.Array) -> jax.Array:
            # A dropped slot's row, in no group, holds whatever the product left there: zeroed where any may
            # be.
            return jnp.where((ids < num_experts)[:, None], projected, 0) if dropped else projected

        if sizes is None:
            sizes = (ordered.runs(num_experts)[1] if fused_bounds is None
                     else fused_bounds[1:] - fused_bounds[:-1])
        if combined:
            assert input_weights is not None  # the slots' output weights, which `combined` sums them by
            # The routes' rows read where they lie (`gathered_project`'s: no `[slots, width]` copy of the
            # tokens), their cotangent summed back into each token at its rows (`Gathered.by_token`), no slots
            # (the down projection's rows in the experts' order, summed at their slots below); else gathered
            # ahead.
            table = inverse().reshape(-1, top_k)
            first = None if initial is None else initial.reshape(-1, initial.shape[-1])
            by, weights = weighed_by(project, input_weights.reshape(-1, top_k))
            if by is not None:
                assert isinstance(project, WeighsHidden)
                by, gathered_project = _permute(by.ravel(), order, inverse()), project
            if gathered_project is not None and (not dropped or zeroes_ungrouped(gathered_project)):
                # The down projection weighs and sums its rows into their tokens in its own call
                # (`combined.Combined`), its reverse reading each token's cotangent where it lies; a dropped
                # slot's row its zeros (`ZeroesUngrouped`), the devices' own experts' summed first.
                slot_weights = jax.lax.stop_gradient(weights.ravel()[order])
                combine = Combined(order, table, weights, slot_weights, first, wide=summed is not None)
                rows = Gathered(tokens, slot_tokens(order, top_k), combine, by_token=table, weights=by)
                out, observed = gathered_project(rows, sizes, ordered.ids, parameters)
                return _summed_as(out, summed).reshape(*x.shape[:-1], out.shape[-1]), observed
            rows = Gathered(tokens, slot_tokens(order, top_k), None, by_token=table, weights=by)
            if gathered_project is None:
                projected, observed = project(gathered(rows), sizes, ordered.ids, parameters)
            else:
                projected, observed = gathered_project(rows, sizes, ordered.ids, parameters)
            projected = kept(projected, ordered.ids)
            out = _combined_routes(projected, weights, order, inverse(), first, wide=summed is not None)
            return _summed_as(out, summed).reshape(*x.shape[:-1], out.shape[-1]), observed
        weights = None if input_weights is None else _permute(input_weights.ravel(), order, inverse())
        if gathered_project is not None:
            rows = Gathered(tokens, slot_tokens(order, top_k), order, weights,
                            by_token=inverse().reshape(-1, top_k))
            projected, observed = gathered_project(rows, sizes, ordered.ids, parameters)
            projected = kept(projected, experts)
            return projected.reshape(*indices.shape, projected.shape[-1]), observed
        # A token's routes gathered in the experts' order, their reverse reading each route's cotangent at its
        # slot and summing a token's routes wide (`_routes`): no scatter of them (row 16826).
        grouped = _routes(tokens, slot_tokens(order, top_k), inverse().reshape(-1, top_k))
        if weights is not None:
            grouped = grouped * weights[:, None].astype(grouped.dtype)
        projected, observed = project(grouped, sizes, ordered.ids, parameters)
        projected = kept(projected, ordered.ids)
        return _permute(projected, inverse(), order).reshape(*indices.shape, projected.shape[-1]), observed


def _summed_as(out: jax.Array, summed: Dtype | None) -> jax.Array:
    """A combined dispatch's wide sums in the dtype asked of them (`expert_dispatch`'s `summed_dtype`), one
    rounding of an accumulator wider still (float64 routes' weights'); as they are where none is asked."""
    return out if summed is None else out.astype(summed)


def _exchange_shard[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        input_weights: jax.Array | None, *, num_experts: int, axes: tuple[str, ...],
        output_dtype: Dtype, capacity: int | None, wire: str | None = None,
        wire_dtype: Dtype | None = None, ordinals: jax.Array | None = None) -> Projected:
    """Run one device's share of `expert_dispatch`'s exchange over `axes`, inside its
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
    of them is made either way. The reverse sends the same pieces back
    (`_exchanged`). Under a `wire` its rows move as their recipe's
    quantization (`Wired`), quantized once before the rounds. Where `ordinals`
    gives the routed positions' places, each row's place moves with it over the
    same pieces, and a round projects in the block of them (`expert_rules.placed_rows`).
    """
    tokens = x.reshape(-1, x.shape[-1])
    shards = math.prod(map(jax.lax.axis_size, axes))
    slots, per_shard = indices.size, num_experts // shards
    # The most slots one device sends one shard.
    most = slots if capacity is None else min(slots, math.prod(indices.shape[:-2]) * per_shard * capacity)
    share = min(most, exchange_share(slots, shards))
    ordered = expert_order(indices.ravel(), num_experts)
    order, experts = ordered
    inverse = _inverted(order)

    def routed() -> jax.Array:
        # Each route's cotangent comes back over the exchange in the rows' own dtype, rounded there once, and
        # is read at its slot, a token's routes summed wide (`_routes`): no scatter of them (row 16826).
        send = _routes(tokens, order // indices.shape[-1], inverse.reshape(-1, indices.shape[-1]))
        if input_weights is None:
            return send
        return send * _permute(input_weights.ravel(), order, inverse)[:, None].astype(send.dtype)

    # Every device's slots for every expert, `[sender, expert]` (a dropped slot's sentinel expert sorts last
    # and is sent to no shard), and its slots for every shard, `[sender, receiver]`.
    counts = jax.lax.all_gather(ordered.runs(num_experts)[1], axes, tiled=False)
    rounds = rounds_taken(jnp.max(counts.reshape(shards, shards, per_shard).sum(-1)), share)

    # Each sent row's place in the routed positions' order, sent as the row is.
    places = None if ordinals is None else slot_places(ordinals, indices.shape[-1])[order]

    def runs_of(start: int | jax.Array
                ) -> tuple[Runs, Runs, tuple[jax.Array, jax.Array, jax.Array | None]]:
        # A round's runs: each sender's next `share` rows of its run to every shard, from `start` into it, and
        # where they land grouped by expert, with their places where the rows carry them.
        landed = _landed(counts, start, share, axes=axes)
        arrived = landed_places(places, shards * share, landed, axes=axes)
        return landed.sent, landed.received, (landed.groups, landed.grouped, arrived)

    expert_dtype = experts.dtype

    def projected(received: jax.Array | formats.MxFp8, parameters,
                  landed: tuple[jax.Array, jax.Array, jax.Array | None]) -> Projected:
        # A round's rows projected where they landed, in rows of the projection's own width (a value expert's
        # need not be its input's); the padding past the groups is sent back nowhere.
        groups, grouped, arrived = landed
        expert_ids = grouped.astype(expert_dtype)
        with placed_rows(arrived):
            if isinstance(received, formats.MxFp8):
                assert isinstance(project, AcceptsMxFp8)
                computed, observed = project(received, groups, expert_ids, parameters)
            else:
                computed, observed = project(received, groups, expert_ids, parameters)
        return computed.astype(output_dtype), observed

    returned, observed = _rounds(runs_of, projected, routed, parameters, rounds, share=share, most=most,
                                 slots=slots, landing_rows=shards * share, axes=axes,
                                 wire=wire, wire_dtype=wire_dtype, project=project)
    # The rows in slot order; a dropped slot's, sent nowhere, stays zero.
    return _permute(returned, inverse, order).reshape(*indices.shape, returned.shape[-1]), observed


def _rounds(runs_of: Callable, projected: Callable, routed: Callable[[], jax.Array], parameters,
            rounds: jax.Array, *, share: int, most: int, slots: int, landing_rows: int,
            axes: tuple[str, ...], wire: str | None, wire_dtype: Dtype | None,
            project: Callable) -> Projected:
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
    (`overflow_rounds`), a wire's rows in each form `project` takes (`AcceptsMxFp8`, `MxFp8Only`)."""
    accepts_wide = isinstance(project, AcceptsWideCopy) and project.accepts_wide_copy
    leaves, wide, read = _read_wide(parameters, deferred=most > share, accepts_wide=accepts_wide)

    def read_projected(rows, leaves, wide, runs):
        with with_row_axes(axes):
            return projected(rows, read(leaves, wide), runs)

    # Rows carried as codes state no routing weights beside them.
    use_mxfp8 = (wire == 'mxfp8' and isinstance(project, AcceptsMxFp8) and project.accepts_mxfp8
                 and not weighs_hidden(project))
    takes_rows = not (isinstance(project, MxFp8Only) and project.mxfp8_only)
    if most <= share:
        send = routed()
        sent, received, held_runs = runs_of(0)
        if wire is not None:
            return wired_round(read_projected, send, leaves, wide, sent, received, held_runs,
                               landing_rows=landing_rows, slots=slots, axes=axes,
                               wire=wire, wire_dtype=wire_dtype, wire_mxfp8=use_mxfp8, takes_rows=takes_rows)
        return round_exchange(read_projected, send, leaves, wide, sent, received, held_runs,
                              landing_rows=landing_rows, slots=slots, axes=axes)

    return overflow_rounds(runs_of, read_projected, routed, rounds, leaves, wide,
                           slots=slots, landing_rows=landing_rows, most_rounds=rounds_taken(most, share),
                           share=share, axes=axes, wire=wire, wire_dtype=wire_dtype,
                           wire_mxfp8=use_mxfp8, takes_rows=takes_rows)


def _combined_round_rows[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None,
        rows: jax.Array | formats.MxFp8, slot_index: jax.Array, within: jax.Array,
        groups: jax.Array, expert_ids: jax.Array, parameters: Parameters,
        by: jax.Array | None) -> Projected:
    """Run one combined exchange round's expert projection for `rows`."""
    if isinstance(rows, formats.MxFp8):
        assert isinstance(project, AcceptsMxFp8)
        return project(formats.MxFp8(rows.codes[slot_index], rows.scales[slot_index]),
                       groups, expert_ids, parameters)
    if by is not None:
        assert isinstance(project, WeighsHidden)
        return project(Gathered(rows, slot_index, None, by_token=within, weights=by),
                       groups, expert_ids, parameters)
    if gathered_project is not None:
        return gathered_project(Gathered(rows, slot_index, None, by_token=within),
                                groups, expert_ids, parameters)
    return project(_routes(rows, slot_index, within), groups, expert_ids, parameters)


def _exchange_combined[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters, input_weights: jax.Array,
        initial: jax.Array | None = None, *, num_experts: int, axes: tuple[str, ...], output_dtype: Dtype,
        capacity: int | None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        wire: str | None = None, wire_dtype: Dtype | None = None,
        ordinals: jax.Array | None = None, summed: Dtype | None = None) -> Projected:
    """Run one device's share of a combined exchange (`expert_dispatch`'s `combined`) over `axes`, inside its
    shard_map: each token's row sent once to each shard holding any of its experts (a pair,
    `expert_exchange._token_pairs`), not once a slot, in a `ragged_all_to_all`; each shard projects every slot
    it holds from those rows where they landed, sums a pair's slots there by their weights
    (`combined.weighted`, in at least fp32) and sends that partial sum back rounded to the output dtype (the
    tokens' sums' where wider, `summed`), one row a pair, as DeepEP's combine sends its partials (a 16-bit
    run's 16-bit, an fp32 run's fp32: one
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
    (`Wired`); each slot's place in the routed positions' order beside it where `ordinals` gives them."""
    tokens = x.reshape(-1, x.shape[-1])
    count, top_k = tokens.shape[0], indices.shape[-1]
    shards = math.prod(map(jax.lax.axis_size, axes))
    per_shard, slots = num_experts // shards, indices.size
    experts = indices.reshape(count, top_k)
    most = slots if capacity is None else min(slots, math.prod(indices.shape[:-2]) * per_shard * capacity)
    share = min(most, exchange_share(slots, shards))
    # The most slots a token has on one shard, its top-k (a route may name an expert twice, a recorded one's),
    # and so the most a round's pairs to a peer hold past its share.
    reach = top_k
    most_rounds = rounds_taken(most, share)
    paired = _token_pairs(experts, per_shard, shards, share, most_rounds)
    pair_k = paired.lead.shape[-1]
    pair_slots = count * pair_k

    def routed() -> jax.Array:
        # Each pair's token row, the pairs peer by peer, each other slot's row past them sent by no run; its
        # reverse sums a token's routes wide (`_routes`).
        return _routes(tokens, slot_tokens(paired.order, pair_k), paired.inverse.reshape(count, pair_k))

    # Each slot by its round, then by expert, as `_landed` moves a round's: its pair's peer, its pair's place
    # in the peer's run, and its weight.
    slot_order = expert_order((paired.slot_round * (num_experts + 1) + experts).ravel(),
                              (most_rounds + 1) * (num_experts + 1)).slots
    peer = jnp.minimum(experts.ravel()[slot_order] // per_shard, shards - 1)
    index = paired.in_run[paired.placed.ravel()[slot_order]]
    weights = _permute(input_weights.reshape(-1), slot_order, _inverted(slot_order))
    rounds = jax.lax.pmax(paired.taken, axes)
    landing, held = shards * min(count, share), shards * (share + reach - 1)
    me = jax.lax.axis_index(axes)

    def runs_of(start: int | jax.Array) -> tuple[Runs, Runs, tuple]:
        """A round's runs, from its table: each pair's token row to its peer, and what its slots read."""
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
                                   axes, tiled=False)
        sizes, starts = table[:, :shards], table[:, shards:2 * shards]
        lands = jnp.cumsum(sizes, axis=0) - sizes
        sent = Runs(starts[me], sizes[me], lands[me])
        received = Runs(lands[:, me], sizes[:, me], starts[:, me])
        places = None if ordinals is None else slot_places(ordinals, top_k)[slot_order]
        return sent, received, (table, lands, before, peer, index, places)

    def projected(rows: jax.Array | formats.MxFp8, cur_parameters, runs: tuple) -> Projected:
        """Project a round's landed pairs' slots and sum each pair's weighted slots in at least fp32: the
        slots' `weights` read as they are, never a parameter's wide copy (`_rounds`' `read`), which no
        exchange moves."""
        cur_me = jax.lax.axis_index(axes)
        table, lands, before, cur_peer, cur_index, cur_places = runs
        landed = _landed(table[:, 2 * shards:-1], 0, share + reach - 1, table[:, -1], axes=axes)
        place = _ragged(lands[cur_me, cur_peer] + cur_index - before[cur_peer], jnp.zeros((held,), jnp.int32),
                        landed.sent, landed.received, axes=axes)
        weight = _exchanged(weights, jnp.zeros((held,), weights.dtype), landed.sent, landed.received,
                            axes=axes)
        real = jnp.arange(held, dtype=jnp.int32) < jnp.sum(landed.groups)
        # Each landed row's slots, sorted by row, at most `reach` a row: a row past its slots reads the
        # padding slot past the round's (`held`), whose projection no sum reads and which weighs nothing.
        by_row = expert_order(jnp.where(real, place, landing), landing)
        first, taken = by_row.runs(landing)
        rank = jnp.arange(reach, dtype=jnp.int32)
        within = jnp.where(rank < taken[:, None],
                           by_row.slots[jnp.minimum(first[:, None] + rank, held - 1)], held)
        slot_index = jnp.append(jnp.where(real, place, 0), 0)
        expert_ids = jnp.append(landed.grouped.astype(experts.dtype), per_shard)
        by, summing = weighed_by(project, jnp.append(weight, jnp.zeros((), weight.dtype)))
        with placed_rows(landed_places(cur_places, held + 1, landed, axes=axes)):  # the padding's none
            computed, observed = _combined_round_rows(
                project, gathered_project, rows, slot_index, within, landed.groups, expert_ids,
                cur_parameters, by)
        # Each landed row's slots summed, their reverse read at the slots' rows (no scatter): the padding slot
        # and a slot past the groups of no row.
        # Rounded for the trip back to the rows' dtype, or to the one each token's sum rounds to (`summed`).
        sums = _slot_sums(computed.astype(jnp.promote_types(computed.dtype, summed or output_dtype)), summing,
                          jnp.append(jnp.where(real, place, landing), landing),
                          jnp.where(within < held, within, held + 1))
        return sums.astype(summed or output_dtype), observed

    returned, observed = _rounds(runs_of, projected, routed, parameters, rounds, share=share,
                                 most=most, slots=pair_slots, landing_rows=landing, axes=axes,
                                 wire=wire, wire_dtype=wire_dtype, project=project)
    # Each token's pairs' sums after its initial term, a slot leading no pair weighing nothing.
    combined = _combined_routes(returned, paired.lead.astype(jnp.float32), paired.order, paired.inverse,
                                None if initial is None else initial.reshape(count, -1))
    return combined.reshape(*x.shape[:-1], combined.shape[-1]), observed


@dataclasses.dataclass(frozen=True, kw_only=True)
class ExpertProjection(BankProjection):
    """`ExpertMLP`'s projections of its dispatched rows, by its activation and its gate's clamp beside what
    every expert layer's read."""

    activation: GatedActivation
    swiglu_limit: float | None
    input_format: ExpertForms = None
    """The formats each product's input rows round to (`ExpertMLP.input_format`)."""

    @property
    def weighs_hidden(self) -> bool:
        """MXFP8's powers of two do not follow a row's routing weight, which its release multiplies in before
        rounding the hidden rows its down projection reads (vLLM's `ops/activation.py`); a scale of the rows'
        own largest does."""
        return projection_form(self.input_format, 'down_proj') == 'mxfp8'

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
                   tensor_scale: jax.Array | None = None,
                   weight_axes: LogicalAxes | None = None) -> jax.Array:
            return jnp.asarray(expert_projection(
                x, kernel, sizes, self.dtype, self.implementation, self.precision, scatter=scatter,
                tensor_scale=tensor_scale, weight_axes=weight_axes))

        adapted = (Adapters(updates, grouped, self.dtype, self.implementation, self.precision)
                   if any(update is not None for update in updates) else None)

        # Gathered rows' slots: the last projection writes each row at its slot (`Gathered`).
        slots = tokens.slots if isinstance(tokens, Gathered) else None
        if self.input_format is not None:
            from .coded_experts import coded_experts

            return coded_experts(tokens, kernels, sizes, self.dtype, self.implementation, self.precision,
                                 self.activation, self.swiglu_limit, self.input_format, slots, adapted), ()

        # The same residual names as the dense MLP's, so one remat policy
        # covers both (residuals.RESIDUALS).
        if self.activation == 'relu2':
            up_scale, down_scale = scales
            up = linear(tokens, kernels[0], tensor_scale=up_scale, weight_axes=EXPERT_AXES['up_proj'])
            up = checkpoint_name(up if adapted is None else adapted.added(0, tokens, up), Residual.UP_PROJ)
            hidden_rows.append(relu2(up))

            def down_rows(landed: jax.Array | Combined | None) -> jax.Array:
                return linear(hidden_rows[0], kernels[1], landed, down_scale, EXPERT_AXES['down_proj'])

            out = adapted_rows(adapted, 1, hidden_rows[0], down_rows, slots)
            return checkpoint_name(out, Residual.DOWN_PROJ), observed()
        # The gate and up projections read the same rows: one paired product, their gated product its
        # epilogue and the down projection's prologue (`gated_experts`).
        gate, up, down = kernels
        out = checkpoint_name(gated_experts(
            tokens, gate, up, down, sizes, self.dtype, self.implementation, self.precision, self.activation,
            self.swiglu_limit, slots, scales=scales if any(self.delayed) else None,
            noted=hidden_rows.append if self.delayed[-1] else None, adapted=adapted), Residual.DOWN_PROJ)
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

    `input_format` is the format each product's input rows round to, or each projection's own
    (`coded_rows.expert_forms`, `coded_experts`), None as they are."""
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
    input_format: ExpertForms = None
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
        expert = functools.partial(ExpertLinear, num_experts=self.num_experts, dispatch=self.dispatch)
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
        project = ExpertProjection(
            self.implementation, self.precision, compute, tuple(history is not None for history in histories),
            reads.sites, reads.site, reads.each, activation=self.activation, swiglu_limit=self.swiglu_limit,
            input_format=layer_forms(self.input_format, expert_projections(self.activation)))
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
        # The dispatch weighed and summed each token's slots (`expert_dispatch`'s `combined`); Llama 4's
        # slots, their inputs weighed, are summed unweighted.
        summed = jnp.sum(widened(slots), axis=-2).astype(slots.dtype) if self.scale_inputs else slots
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
    branch reads the full width."""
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
    expert_inputs: ExpertForms = None
    """The formats its experts round their input rows to (`ExpertMLP.input_format`)."""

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
            input_format=self.expert_inputs, dtype=self.dtype, precision=self.precision, name='experts')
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
        # Capacity drops change the slots, and adapter sets group them by (expert, adapter).
        count = self.capacity_factor is None and bank_variants(self.experts._projections()) is None
        weights, indices, sizes = self.gate.counted(x, tokens, media, routes, blocks, counting=count)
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
