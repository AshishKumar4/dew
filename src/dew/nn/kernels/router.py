"""The MoE router's choice and weights (`RouterForm`), in XLA (`dew.nn.moe.Router`) and in one launch a
layer (`ROUTER`, Rime's `rime.router`) alike: a token's gate logits, XLA's float32 product
(`dew.nn.moe.Router.logits`), scored by the router's function (the experts' softmax, `expert_softmax`; each
expert's logistic; DeepSeek V4's `sqrt_softplus`), its `top_k` chosen on those scores with its balancing
bias added where it has one, inside its best expert groups where it groups them, ties going to the lower
expert as `lax.top_k` takes them, and weighed by the chosen scores (the bias added where it weighs by it),
renormalized where it renormalizes: a softmax's chosen logits' own softmax (`renormalized_softmax`), any
other's over their sum plus its epsilon, at least its floor. XLA's router spent 13 launches a layer on these
at an MoE decode step (row 14176: the scores, their sum and its division, the gather, the top-k's sort and
slice), 27.4% of an MoE B1 decode step's glue. Differentiated as XLA's router is, at the kernel's own
choices: its scores' and chosen weights' derivatives the router's own (`RouterForm.weighed`), whatever order
asks.
"""

import dataclasses
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites as _rime_composites, rows_dispatch as _rime_rows
from dew.nn import categorical
from dew.nn.activations import logistic
from dew.nn.derivative_kinds import KernelGlue, Protected
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.precision import fp32_sum, softplus

from . import generation
from .generation import INHERENT, Choice
from .selection import Kernel, Op, Requirement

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
    (`moe.chosen_experts`) sits far below the router's own, to 0 / 0."""
    return expert_softmax(jnp.take_along_axis(logits, indices, axis=-1))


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


@dataclasses.dataclass(frozen=True)
class RouterForm:
    """How a router chooses its `top_k` experts and weighs them (`dew.nn.moe.Router`'s, which validates
    it): its scores' function ('softmax', 'sigmoid', 'sqrtsoftplus'); whether it chooses on its balancing
    bias added to them (`biased`, DeepSeek's `e_score_correction_bias`) and weighs by it too
    (`bias_in_weights`, LLaDA-MoE's); its experts cut into `expert_groups` contiguous groups, a token
    choosing inside its best `groups_per_token` (each group scored by its best expert's selection score,
    'max', or its best two's sum, 'top2'), an expert outside them chosen by `excluded_group_score`, never
    where None (DeepSeek V3's -inf); and whether its chosen weights renormalize (`normalized`): over their
    sum plus `weight_sum_epsilon`, at least `weight_sum_min` where that is above zero, a softmax's as its
    chosen logits' own softmax where neither the bias nor a floor weighs them."""

    top_k: int
    score_function: str = 'softmax'
    normalized: bool = True
    biased: bool = False
    bias_in_weights: bool = False
    expert_groups: int = 1
    groups_per_token: int = 1
    group_score: str = 'top2'
    excluded_group_score: float | None = None
    weight_sum_epsilon: float = WEIGHT_SUM_EPSILON
    weight_sum_min: float = 0.0

    @property
    def softmax_renormalized(self) -> bool:
        """Whether its chosen weights are its chosen logits' own softmax (`renormalized_softmax`)."""
        return (self.normalized and self.score_function == 'softmax' and not self.bias_in_weights
                and not self.weight_sum_min)

    def scores(self, logits: jax.Array) -> jax.Array:
        """Each expert's score of a token's `[..., E]` logits."""
        if self.score_function == 'softmax':
            return expert_softmax(logits)
        if self.score_function == 'sqrtsoftplus':
            return sqrt_softplus(logits)
        return logistic(logits)

    def group_scores(self, selection: jax.Array) -> jax.Array:
        """Each expert group's score, by which a token's best groups are chosen (`group_mask`): its best
        expert's selection score, or its two best's sum. `[..., expert_groups]`."""
        experts = selection.shape[-1]
        grouped = selection.reshape(*selection.shape[:-1], self.expert_groups, experts // self.expert_groups)
        if self.group_score == 'max':
            return jnp.max(grouped, axis=-1)
        best_two, _ = jax.lax.top_k(grouped, 2)
        return jnp.sum(best_two, axis=-1)

    def group_mask(self, group_scores: jax.Array, experts: int) -> jax.Array:
        """True where an expert sits in one of a token's best groups of their `group_scores`.

        Patterned on `maxtext layers/moe.py:843` `expert_group_mask`, which scores a group by its two best
        experts. The groups are the expert index cut into `expert_groups` contiguous blocks, the layout
        DeepSeek's `n_group` means.
        """
        _, groups = jax.lax.top_k(group_scores, self.groups_per_token)
        kept = jnp.sum(jax.nn.one_hot(groups, self.expert_groups, dtype=jnp.int32), axis=-2)
        return jnp.repeat(kept > 0, experts // self.expert_groups, axis=-1)

    def grouped(self, selection: jax.Array, mask: jax.Array) -> jax.Array:
        """`selection` outside a token's best groups (`mask`, `group_mask`'s) its `excluded_group_score`."""
        fill = -jnp.inf if self.excluded_group_score is None else self.excluded_group_score
        return jnp.where(mask, selection, fill)

    def chosen(self, scores: jax.Array, bias: jax.Array | None) -> jax.Array:
        """A token's `top_k` experts `[..., top_k]` by its `scores` with the balancing `bias` added where
        it has one, inside its best groups where it groups its experts."""
        selection = scores if bias is None else scores + bias
        if self.expert_groups > 1:
            selection = self.grouped(selection, self.group_mask(self.group_scores(selection),
                                                                selection.shape[-1]))
        return jax.lax.top_k(selection, self.top_k)[1]

    def weighed(self, logits: jax.Array, scores: jax.Array, bias: jax.Array | None,
                indices: jax.Array) -> jax.Array:
        """The weights `[..., top_k]` of the experts at `indices`: their scores (the `bias` added where it
        weighs by it), renormalized where it renormalizes, a softmax's as its chosen logits' softmax."""
        if self.softmax_renormalized:
            return renormalized_softmax(logits, indices)
        gating = scores + bias if self.bias_in_weights and bias is not None else scores
        weights = jnp.take_along_axis(gating, indices, axis=-1)
        if not self.normalized:
            return weights
        total = jnp.sum(weights, axis=-1, keepdims=True) + self.weight_sum_epsilon
        if self.weight_sum_min:
            total = jnp.maximum(total, self.weight_sum_min)
        return weights / total

    def attrs(self) -> dict:
        """`rime.router`'s attributes of this form: its own epsilon none where a softmax renormalizes as its
        chosen logits' softmax, which adds none."""
        attrs = {'top_k': self.top_k, 'renormalize': self.normalized, 'score_function': self.score_function,
                 'has_bias': self.biased, 'bias_in_weights': self.bias_in_weights,
                 'expert_groups': self.expert_groups, 'groups_per_token': self.groups_per_token,
                 'group_score': self.group_score, 'weight_sum_min': float(self.weight_sum_min),
                 'weight_sum_epsilon': 0.0 if self.softmax_renormalized else float(self.weight_sum_epsilon)}
        if self.excluded_group_score is not None:
            attrs['excluded_group_score'] = float(self.excluded_group_score)
        return attrs


@dataclasses.dataclass(frozen=True)
class RouterCase:
    """A router as the router selector reads it (`ROUTER`): whether each shard sees complete rows (`whole`),
    whether it chooses on its own scores (`own`: no hash, block, replay or media choice), its logits'
    `dtype` and the `launch` its dispatch gives Rime's planner, including the choice of experts and bias."""

    whole: bool
    own: bool
    dtype: np.dtype
    launch: _rime_composites.Launch | None = None


SUPPORTS: tuple[Requirement[RouterCase], ...] = (
    Requirement('placement', lambda case: case.whole,
                "the router needs a complete row of expert scores on each device", row='ledger 1306'),
    Requirement('routing', lambda case: case.own,
                "the router chooses otherwise than on its own scores (a hash table, routing blocks, replayed "
                "choices, a media token's bias)", row=INHERENT),
    Requirement('dtype', lambda case: case.dtype == np.dtype(np.float32),
                lambda case: f"{case.dtype} logits; the kernel reads the router's float32", row=INHERENT),
)

RIME_ROUTER = _rime_rows.rime_kernel(SUPPORTS, _rime_rows.launch_declined, "router")

ROUTER: Op[RouterCase] = Op(
    Choice.ROUTER, (RIME_ROUTER, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The router selector: Rime's launch on a GPU, else XLA's router; a GPU's call Rime's launch refuses (a
router it does not compute, its planner's, or a jaxlib lowering no Rime composite) XLA's with that refusal on
its route."""


def routed(logits: jax.Array, bias: jax.Array | None = None, *, form: RouterForm,
           counted: bool = False) -> tuple[jax.Array, ...]:
    """A router's choice by `form` over `[..., E]` float32 logits (and its balancing `bias` `[E]` where the
    form chooses on one) on Rime's launch: `(weights, indices, scores)`, the first two `[..., top_k]`, the
    scores `[..., E]`; with `counted` (one token row), then each expert's count of the row's chosen slots
    `[E]` int32."""
    *leading, experts = logits.shape
    if counted and math.prod(leading) != 1:
        raise ValueError(f"the router counts one token row's choices, and these logits hold "
                         f"{math.prod(leading)} rows")
    flat = logits.reshape(-1, experts)
    biased = () if bias is None else (bias,)
    weights, indices, scores, *counts = _differentiated(form, counted)(flat, *biased)
    held = [weights.reshape(*leading, form.top_k), indices.reshape(*leading, form.top_k),
            scores.reshape(*leading, experts)]
    return tuple(held + counts)


def _routing(form: RouterForm, counted: bool, logits: jax.Array, *bias: jax.Array,
             **attrs) -> tuple[jax.Array, ...]:
    """`rime.router`'s decomposition, the router's own arithmetic by `form` over `[T, E]` logits and its
    bias where it has one: `(weights, indices int32, scores, *counts)`. Its attributes state `form`."""
    del attrs
    given = bias[0] if bias else None
    scores = form.scores(logits)
    indices = form.chosen(scores, given).astype(jnp.int32)
    weights = form.weighed(logits, scores, given, indices)
    if not counted:
        return weights, indices, scores
    counts = jnp.zeros((logits.shape[-1],), jnp.int32).at[indices.reshape(-1)].add(1)
    return weights, indices, scores, counts


def _launched(form: RouterForm, counted: bool, logits: jax.Array, *bias: jax.Array) -> tuple[jax.Array, ...]:
    """`rime.router`'s launch by `form` over `[T, E]` logits and its bias where it has one."""
    accurate = generation.numerics().forms == "accurate"
    return _rime_composites.router(logits, *bias, meaning=functools.partial(_routing, form, counted),
                                   emit_counts=counted, accurate=accurate, **form.attrs())


@functools.cache
def _differentiated(form: RouterForm, counted: bool = False):
    """`rime.router` by `form` over `[T, E]` logits (and its bias) with the router's own tangent."""
    def meaning(logits, *bias, value):
        # The kernel's own choices read again: the scores and the chosen weights the router's own
        # arithmetic's at them (`RouterForm.weighed`), its derivatives every softmax's and logistic's of
        # Dew's; in the kernel's own dtypes.
        weights, indices, scores, *counts = value
        scored = form.scores(logits)
        chosen = form.weighed(logits, scored, bias[0] if bias else None, indices)
        return (chosen.astype(weights.dtype), indices, scored.astype(scores.dtype), *counts)

    return bind(Statement("test_the_fused_router_holds_every_order", meaning=meaning, reads_value=True),
                Realization(functools.partial(_launched, form, counted), kind=KernelGlue()))
