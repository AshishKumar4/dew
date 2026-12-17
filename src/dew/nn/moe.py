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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn, struct
from flax.linen.dtypes import canonicalize_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name
from jax.custom_derivatives import SymbolicZero, zero_from_primal
from jax.sharding import PartitionSpec as P

from dew import _cache, quantization
from dew.batch import Variables, leaves_by_path
from dew.mesh import (
    EXPERT_AXIS,
    STAGE_AXIS,
    LayoutRefused,
    LogicalAxes,
    batch_axes,
    kept_axes,
    logical_spec,
    mesh_axes,
    spec_axes,
)
from dew.nn import categorical
from dew.nn.copies import compute_read, read_narrow
from dew.nn.dense import Dense, amax_history, noted_amax, packed_matrix
from dew.nn.derivative_kinds import KernelGlue, Protected, Surrogate
from dew.nn.derivatives import Realization, Reverse, Statement, bind, with_tangents_formed_at
from dew.nn.kernels.templates.gemm import launched_whole
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.programs import narrower
from dew.nn.residuals import RECOMPUTED, RETAINED, Residual, chain_names, recomputing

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
from .expert_routes import (
    _combined_routes,
    _combined_with,
    _inverted,
    _permute,
    _routes,
    _sums_after,
    expert_order,
)
from .flops import MissingFlopsCount, counted_flops, parameter_flops, projection_flops
from .gated_mlp import fuses_grouped, kept_gated_product, named_gated_product
from .kernels import formats, gemm, generation, projections
from .kernels.combined import Combined, weighted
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
    declared,
    explicit_placement,
    gathered_whole,
    mapped_part,
    on_shards,
    placed_for_map,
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


def exchange_share(slots: int, shards: int) -> int:
    """The most rows one exchange round moves from a device of `slots` slots to one of `shards` shards
    (`_exchange_shard`, before what a capacity lets it keep): its balanced share. A shard's receiving buffer
    holds every sender's share once, and XLA keeps an exchange's buffers in the collectives' own memory, which
    a share past the balanced one (half again, so a run a token past it took one round) overflowed at an
    expert-parallel step's start. A pair's run past it takes further rounds of it."""
    return -(-slots // shards)


def exchange_updates(rows: int, pieces: int) -> int | None:
    """How many updates `_exchanged` cuts each of a device's `pieces` into: XLA's ragged all-to-all runs one
    block of 128 threads an update (`RaggedAllToAll`'s thunk, its runtime's ragged_all_to_all.cc), so one
    piece an expert keeps a GPU to as many blocks as there are experts, 8 of a B300's 148 multiprocessors at
    eight. A GPU's piece is cut into the fewest updates, a power of two, that put two blocks on each of its
    multiprocessors over the pieces, at most a row each (`rows`, the most a piece holds); one where its target
    states no multiprocessors, or no GPU runs it; None where a CPU runs it, which moves each peer's pieces as
    one block (`_blocked`)."""
    if generation.backend() == 'cpu':
        return None
    target = generation.gpu_target() if generation.backend() == 'gpu' else None
    if target is None or target.multiprocessors is None:
        return 1
    wanted = -(-2 * target.multiprocessors // pieces)
    return max(1, min(rows, 1 << (wanted - 1).bit_length()))


class Runs(NamedTuple):
    """One device's runs of an exchange over the expert axis (`_exchanged`), as many a peer, peer by peer:
    where each starts in this device's own buffer (`here`), its rows (`sizes`) and where it starts in the
    peer's (`there`). An exchange's sent runs and received runs are its reverse's received and sent."""

    here: jax.Array
    sizes: jax.Array
    there: jax.Array


WIRES = ('blockwise_fp8', 'mxfp8')
"""The low-precision recipes whose quantization of a row is the row's own (blockwise FP8's 1 x 128 tiles at
power-of-two scales, MXFP8's 1 x 32 blocks at E8M0 scales), so an exchange moves an expert layer's rows as
their codes and scales (`Wired`), which its projection quantizing the landed rows again reads exactly: a
row's codes times its scales quantize to the same values (a 1 x 128 tile's largest code 224 at half its
scale, its codes doubled). NVFP4's tensor scale is every row's together, its rows moved as they are."""


class Wired(NamedTuple):
    """Rows an exchange moves as a recipe's quantization of them (`_exchanged`'s `wired`): each row's codes'
    bytes and its scales' after them, `[rows, depth + scale bytes]` uint8 (`wired_rows`), so one exchange
    moves a row's codes and scales by its one index, and the recipe (`WIRES`)."""

    payload: jax.Array
    recipe: str


def wired_rows(recipe: str, rows: jax.Array) -> Wired:
    """`rows` (`[count, depth]`) as `recipe`'s quantization of each (`WIRES`): blockwise FP8's E4M3 codes
    and fp32 power-of-two scales a 1 x 128 tile (`projections.rows_quantized`), or MXFP8's E4M3 codes and E8M0
    scales a 32-wide block (`formats.MxFp8.quantized`), their bytes side by side a row: a bf16 row's bytes
    about halved."""
    if recipe == 'blockwise_fp8':
        codes, scales = projections.rows_quantized(rows)
    else:
        quantized = formats.MxFp8.quantized(rows)
        codes, scales = quantized.codes, quantized.scales
    parts = [jax.lax.bitcast_convert_type(part, jnp.uint8) for part in (codes, scales)]
    return Wired(jnp.concatenate([part.reshape(rows.shape[0], math.prod(part.shape[1:])) for part in parts],
                                 axis=-1), recipe)


def wire_decoded(recipe: str, payload: jax.Array, depth: int, dtype: Dtype) -> jax.Array:
    """Rows of `depth` values from their `recipe` quantization's bytes (`wired_rows`'s `payload`), each code
    times its scale in `dtype`: exact, an E4M3 code times a power of two being held by any float of eight
    exponent bits wherever it is normal there; a row of zero bytes zero."""
    codes = jax.lax.bitcast_convert_type(payload[:, :depth], jnp.float8_e4m3fn)
    held = payload[:, depth:]
    if recipe == 'mxfp8':
        return formats.MxFp8(codes, jax.lax.bitcast_convert_type(held, jnp.float8_e8m0fnu)).decoded(dtype)
    scales = jax.lax.bitcast_convert_type(held.reshape(held.shape[0], held.shape[1] // 4, 4), jnp.float32)
    blocks = codes.astype(jnp.float32).reshape(codes.shape[0], scales.shape[1], -1) * scales[..., None]
    return blocks.reshape(codes.shape).astype(dtype)


def _exchanged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
               updates: int | None, wired: Wired | None = None) -> jax.Array:
    """`output` with `operand`'s `sent` runs exchanged into it over the expert axis, each peer's `received`
    runs landing where they start here (`_ragged`, each run cut into `updates` updates). Its rows the exchange
    writes hold zeros in `output` (a fresh buffer, or one an earlier round of the exchange wrote elsewhere),
    so it is `output` plus the exchange into zeros (the meaning, `_exchange`): its reverse sends the
    cotangent's received runs back as they came over the held runs alone, with no exchange of their offsets
    and no mask of the rows written, and passes the cotangent to `output` whole. With `wired`, the operand's
    rows move as their recipe's quantization (`Wired`, its bytes a row about half a bf16 row's) and land
    decoded (`_wired_exchange`), the reverse the operand's own exchange's."""
    if wired is None:
        return _exchange(updates)(operand, output, *sent, *received)
    return _wired_exchange(updates, wired.recipe)(operand, wired.payload, output, *sent, *received)


@functools.cache
def _exchange(updates: int | None) -> Callable:
    """`_exchanged` of `updates` updates a run, bound with its reverse (`bind`'s stated reverse)."""
    def moved(operand, output, *runs):
        return _ragged(operand, output, Runs(*runs[:3]), Runs(*runs[3:]), updates=updates)

    def meaning(operand, output, *runs):
        return output + moved(operand, jnp.zeros_like(output), *runs)

    def pulled(saved, operands, cotangent, live):
        del saved
        operand, sent, received = operands[0], Runs(*operands[2:5]), Runs(*operands[5:])

        def cotangent_of(index: int):
            if index == 0:
                return _ragged(cotangent, jnp.zeros_like(operand), received, sent, updates=updates)
            return cotangent if index == 1 else zero_from_primal(operands[index])

        return tuple(cotangent_of(index) for index in live)

    return bind(Statement("test_an_expert_exchange_holds_every_order", meaning=meaning),
                Realization(moved, pulled=pulled))


@functools.cache
def _wired_exchange(updates: int | None, recipe: str) -> Callable:
    """`_exchanged` of rows moved as `recipe`'s quantization of them (`Wired`), `updates` updates a run,
    bound with its reverse (a surrogate's, `bind`'s reverse law): its value the operand's quantized rows'
    bytes exchanged and decoded where they land (`wire_decoded`), its reverse the operand's own exchange's,
    the cotangent's received runs sent back over the held runs in the rows' own dtype, straight through the
    rounding, as the recipe's product takes its rows' cotangent through its own quantization."""
    def value(operand, payload, output, *runs):
        del operand
        sent, received = Runs(*runs[:3]), Runs(*runs[3:])
        landed = _ragged(payload, jnp.zeros((output.shape[0], payload.shape[1]), payload.dtype), sent,
                         received, updates=updates)
        return output + wire_decoded(recipe, landed, output.shape[-1], output.dtype)

    def forward(operand, payload, output, *runs):
        # The operand's rows and dtype alone (no width), and the runs, for the reverse.
        return value(operand, payload, output, *runs), (operand[:, :0], runs)

    def backward(saved, cotangent):
        held, runs = saved
        sent, received = Runs(*runs[:3]), Runs(*runs[3:])
        rows = jnp.zeros((held.shape[0], cotangent.shape[-1]), held.dtype)
        returned = _ragged(cotangent.astype(held.dtype), rows, received, sent, updates=updates)
        return (returned, None, cotangent, *(None,) * len(runs))

    return bind(Statement("test_a_wired_expert_exchange_holds_every_reverse_order",
                          law=Reverse(forward, backward)), Realization(value, kind=Surrogate()))


def _ragged(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs, *,
            updates: int | None) -> jax.Array:
    """`jax.lax.ragged_all_to_all` over the expert axis of `operand`'s `sent` runs into `output`, each peer's
    `received` runs landing where they start here, each run cut into `updates` updates of a run's length over
    them (`exchange_updates`), the last ones short or empty: each row moved once to the place it moves to
    whole, so the result is the whole run's. A receiver cuts what it receives as its sender cuts what it
    sends, both from the run's length. Where `updates` is None, a CPU's, each peer's runs move as one block
    (`_blocked`)."""
    if updates is None:
        return _blocked(operand, output, sent, received)
    if updates == 1:
        return jax.lax.ragged_all_to_all(operand, output, *sent, received.sizes, axis_name=EXPERT_AXIS)
    step = jnp.arange(updates, dtype=sent.sizes.dtype)

    def cut(sizes: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Each run's updates from its start, `[shards, updates]` flattened run by run, and their sizes: an
        # empty one's start the run's end, within what the run reads and writes.
        length = -(-sizes // updates)
        starts = jnp.minimum(step[None, :] * length[:, None], sizes[:, None])
        return starts, jnp.clip(sizes[:, None] - starts, 0, length[:, None]).ravel()

    starts, sending = cut(sent.sizes)
    _, receiving = cut(received.sizes)
    return jax.lax.ragged_all_to_all(operand, output, (sent.here[:, None] + starts).ravel(), sending,
                                     (sent.there[:, None] + starts).ravel(), receiving, axis_name=EXPERT_AXIS)


def _blocked(operand: jax.Array, output: jax.Array, sent: Runs, received: Runs) -> jax.Array:
    """`_ragged` on a CPU: each peer's `sent` runs read back to back into one block of the operand's rows,
    the blocks moved in one all-to-all, and each peer's `received` runs written where they land here. A CPU's
    ragged all-to-all moves every run padded to the operand's rows (JAX's `_padded_ragged_all_to_all`), so a
    peer's runs move as one run of it does, however many they are (an exchange's pieces, `_landed`)."""
    peers, block = jax.lax.axis_size(EXPERT_AXIS), operand.shape[0]

    def placed(runs: Runs) -> tuple[jax.Array, jax.Array]:
        # Each place of each peer's block, `[peers, block]`: the row here of the run holding it, the runs
        # back to back from the block's first place, and whether one holds it.
        sizes = runs.sizes.reshape(peers, -1)
        ends = jnp.cumsum(sizes, axis=1)
        at = jnp.arange(block, dtype=sizes.dtype)
        run = jax.vmap(lambda bounds: jnp.searchsorted(bounds, at, side='right'))(ends)
        starts = runs.here.reshape(peers, -1) - (ends - sizes)
        held = run < sizes.shape[1]
        return jnp.take_along_axis(starts, jnp.minimum(run, sizes.shape[1] - 1), axis=1) + at, held

    rows, held = placed(sent)
    blocks = operand[jnp.where(held, rows, 0)]
    blocks = jnp.where(jnp.expand_dims(held, tuple(range(2, blocks.ndim))), blocks, 0)
    arrived = jax.lax.all_to_all(blocks, EXPERT_AXIS, 0, 0)
    rows, held = placed(received)
    return output.at[jnp.where(held, rows, output.shape[0]).ravel()].set(
        arrived.reshape(-1, *operand.shape[1:]).astype(output.dtype), mode='drop')


class Landed(NamedTuple):
    """A round of `_exchange_shard` on one device, run by run cut into its pieces, one a receiving shard's
    expert (`[shards * experts a shard]`, peer by peer): the pieces it sends (`sent`) and those it receives
    (`received`, its own experts', the exchange's reverse's sent), each expert's rows it receives
    (`groups`) and each received row's expert (`grouped`, the experts' count past them)."""

    sent: Runs
    received: Runs
    groups: jax.Array
    grouped: jax.Array


def _landed(counts: jax.Array, start, share: int) -> Landed:
    """Where a round of `_exchange_shard` moves its rows, from the exchange's counts alone (`counts`,
    `[sender, expert]`, the slots each device holds for each expert): each sender's run to each shard sorted
    by the shard's experts, the round's window of `share` rows of it from `start`, cut into one piece an
    expert. A piece lands on its shard where its rows stand grouped by expert, sender by sender within an
    expert, so the shard's projection reads its received rows as they lie, the padding past them; it comes
    back where it was sent from."""
    shards = counts.shape[0]
    pieces = counts.reshape(shards, shards, -1)
    ends = jnp.cumsum(pieces, axis=-1)
    begins = ends - pieces
    # Each piece's rows in the window, `[sender, receiver, expert]`, from its first one there (an empty
    # piece's start within its run, as XLA checks every update's offset).
    taken = jnp.maximum(jnp.minimum(ends, start + share) - jnp.maximum(begins, start), 0)
    lows = jnp.minimum(jnp.maximum(begins, start), ends)
    # Where each piece starts on its sender, after the sender's runs for every earlier shard, and where it
    # lands on its receiver: after the receiver's earlier experts' groups and the expert's earlier senders.
    table = pieces.sum(-1)
    here = (jnp.cumsum(table, axis=1) - table)[..., None] + lows
    groups = taken.sum(0)
    there = (jnp.cumsum(groups, axis=-1) - groups)[None] + jnp.cumsum(taken, axis=0) - taken
    me = jax.lax.axis_index(EXPERT_AXIS)
    sent = Runs(here[me].ravel(), taken[me].ravel(), there[me].ravel())
    received = Runs(there[:, me].ravel(), taken[:, me].ravel(), here[:, me].ravel())
    mine = groups[me]
    at = jnp.arange(shards * share, dtype=jnp.int32)
    grouped = jnp.searchsorted(jnp.cumsum(mine), at, side='right').astype(jnp.int32)
    return Landed(sent, received, mine, grouped)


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
    rows, length, experts = scores.shape
    scores = scores.astype(at_least_fp32(scores.dtype))
    segments = (1 if documents is None else length) if max_segments is None else max_segments
    documents = jnp.ones((rows, length), jnp.int32) if documents is None else documents
    owners = jnp.where(valid & (documents != 0), documents - 1, segments)

    def moments(row_scores, row_indices, row_valid, row_owners):
        summed = jax.ops.segment_sum(jnp.where(row_valid[:, None], row_scores, 0), row_owners, segments)
        counts = jnp.zeros((segments, experts), scores.dtype).at[row_owners[:, None], row_indices].add(
            row_valid[:, None].astype(scores.dtype), mode="drop")
        positions = jax.ops.segment_sum(row_valid.astype(scores.dtype), row_owners, segments)
        return RouterMoments(summed, counts, positions, indices.shape[-1])

    return jax.vmap(moments)(scores, indices, valid, owners)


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
        shortlist is written by index, never as a one-hot of its experts."""
        *rows, length, count = selection.shape

        def row(scores, ids):
            ids = jnp.where(ids < 0, length, ids)
            best = jax.ops.segment_max(scores, ids, num_segments=length + 1)
            _, allowed = jax.lax.top_k(best, experts)
            kept = jnp.zeros((length + 1, count), bool).at[jnp.arange(length + 1)[:, None], allowed].set(True)
            return kept[ids]

        flat = jax.vmap(row)(selection.reshape(-1, length, count),
                             jnp.broadcast_to(blocks, (*rows, length)).reshape(-1, length))
        return flat.reshape(selection.shape)


BANKED_EXPERTS = 'banked_experts'
"""The collection a run over a bank in device memory hands its experts' kernels in: each `ExpertLinear`'s
kernel the bank's whole `[layers, experts, in, out]` and the layer read (`experts_apart`, `at_iteration`),
read where it lies (`Layered`)."""


class Layered(struct.PyTreeNode):
    """An expert kernel read in place from a bank: the run's stack `[layers, experts, in, out]` (or a
    packed load's stacked NVFP4 banks, `formats.NvFp4.layer`) and the layer read, which the GEMM template
    reads where it lies (`gemm.gemm`'s `layer`) rather than as a slice copied out a layer at a time (1.2 GB
    a layer at Qwen3-30B-A3B's experts, half a decode step on an H100)."""

    stack: "jax.Array | formats.NvFp4"
    layer: jax.Array

    @property
    def dtype(self) -> jnp.dtype:
        return self.stack.dtype


def _expert_kernel(path: tuple[str, ...]) -> bool:
    """Whether a run's parameter at `path` is an `ExpertMLP`'s expert kernel (`EXPERT_AXES`)."""
    return len(path) >= 3 and path[-1] == 'kernel' and path[-2] in EXPERT_AXES and path[-3] == 'experts'


def _layered(value) -> bool:
    return isinstance(value, Layered)


def holds_experts(params: Mapping) -> bool:
    """Whether a banked run's `params` hold an `ExpertMLP`'s expert kernels (`experts_apart`)."""
    return any(map(_expert_kernel, leaves_by_path(params)))


def experts_apart(variables: Mapping[str, Mapping]) -> dict:
    """A banked run's `params` and `BANKED_EXPERTS` collections with its experts' kernels moved from the
    first to the second, at their paths, so the run reads the rest a layer at a time and hands the kernels
    whole to every layer (`at_iteration`)."""
    params: dict = {}
    moved: dict = {}
    for keys, leaf in leaves_by_path(variables.get('params', {})).items():
        node = moved if _expert_kernel(keys) else params
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = leaf
    return {'params': params, BANKED_EXPERTS: moved}


def at_iteration(variables: Mapping[str, Mapping], layer: jax.Array) -> dict:
    """The `BANKED_EXPERTS` collection with `layer`, the layer of the run read, beside each kernel, as
    its `ExpertLinear` reads them (`Layered`)."""
    def indexed(tree: Mapping) -> dict:
        if 'kernel' in tree:
            return {**tree, 'layer': layer}
        return {key: indexed(value) for key, value in tree.items()}

    return {BANKED_EXPERTS: indexed(variables.get(BANKED_EXPERTS, {}))}


class Gathered(NamedTuple):
    """Expert-sorted rows read where they lie: row `i` is `tokens[rows[i]]`, slot `slots[i]`, times
    `scales[i]` where a dispatch scales its input (Llama 4's `scale_inputs`: each slot's routing weight)
    (`_sorted_locally`'s slots, for a project that takes them: `expert_dispatch`'s `gathered_project`). The
    expert projections multiply them through the template's gathered rows (`gemm.gemm`'s `gather`: Mosaic
    GPU's producer reads each slot's token where it lies, no sorted copy of the tokens made, row 1376), a
    scale in the product's prologue on the rows so read (row 12306), any other use reading them gathered
    (`gathered`); the last projection writes each row at its slot (`gemm.gemm`'s `scatter`), the slots in
    token order, or, with no `slots`, its rows in the experts' order as they lie (a dropping combined
    dispatch's, which sums them at their slots), or, `slots` a `combined.Combined`, its rows weighed and
    summed into their tokens in its own call (a combined dispatch's). `by_token`, `[tokens, top_k]`, each
    token's rows (the gather's inverse), where the dispatch states it: the rows' cotangent read at them and
    summed back into each token wide (`gemm.gemm`'s `gathered`, `routed.routes_summed`), no scatter of its
    routes' rows into it (row 16705)."""

    tokens: jax.Array
    rows: jax.Array
    slots: jax.Array | Combined | None
    scales: jax.Array | None = None
    by_token: jax.Array | None = None


def gathered(x: jax.Array | Gathered) -> jax.Array:
    """`x`'s rows, gathered where they are `Gathered`, each times its scale in the tokens' dtype."""
    if not isinstance(x, Gathered):
        return x
    # Rows stating each token's routes (`Gathered.by_token`) gathered with their reverse (`_routes`): no
    # scatter of the rows' cotangent into the tokens.
    rows = x.tokens[x.rows] if x.by_token is None else _routes(x.tokens, x.rows, x.by_token)
    return rows if x.scales is None else rows * x.scales[:, None].astype(rows.dtype)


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


def expert_projection(x: jax.Array | Gathered, kernel: jax.Array | formats.NvFp4 | Layered,
                      group_sizes: jax.Array, dtype: Dtype | None, implementation: str,
                      precision: PrecisionLike, bias: jax.Array | None = None,
                      scatter: jax.Array | Combined | None = None,
                      tensor_scale: jax.Array | None = None) -> jax.Array:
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
    experts (`ExpertLinear.history`, `projections.recipe_projection`'s), which it requires (row 12721).

    `gemm.gemm` selects each grouped launch where it runs. Both 'auto' and
    'pallas' use this selection. 'xla' forces ragged dot, also the CPU route.
    `generation.chosen(grouped_matmul=...)` requests a particular kernel
    and raises `selection.KernelRefused` if that launch cannot run the call.
    """
    stack, layer = (kernel.stack, kernel.layer) if isinstance(kernel, Layered) else (kernel, None)
    packed = isinstance(stack, formats.NvFp4)
    compute = canonicalize_dtype(x.tokens if isinstance(x, Gathered) else x, _held(stack),
                                 *(() if bias is None else (bias,)), dtype=dtype)
    # The run's low-precision recipe takes the experts' product where their role takes it, the matrices'
    # values the compute dtype's, rounded where the recipe's quantization reads the master
    # (`recipe_projection`'s `rounded_to`: no copy of a bank made), so their gradient keeps the master
    # dtype. A stack's layer is cut only for it: elsewhere the grouped matmul reads the layer in place. A
    # packed bank is its checkpoint's own codes, frozen, its product the NVFP4 one (`gemm.nvfp4_product`)
    # under any recipe.
    with projection_role("experts"):
        recipe = (None if recipe_role() is None or packed else projections.recipe_projection(
            jnp.asarray(gathered(x), compute), stack if layer is None else stack[layer], group_sizes,
            out_dtype=compute, bias=None if bias is None else rounded_operand(bias, compute),
            tensor_scale=tensor_scale, rounded_to=compute))
    if recipe is not None:
        return _scattered(recipe, scatter)
    tokens, rows, prologue = _streamed(x, compute, hooked=not packed)
    with _named(implementation):
        # A combined call's product weighs its rows in its own launch's call but where packed, of a stacked
        # layer or biased (`combined.Combined`'s), whose rows are summed after (`_combined_with`).
        apart = _sums_after(scatter, packed or layer is not None or bias is not None)
        out = gemm.gemm(tokens, stack, group_sizes, compute=compute, out_dtype=compute, precision=precision,
                        layer=layer, gather=rows, scatter=None if apart else scatter, **prologue,
                        **_biased(bias, compute))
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


def gated_experts(x: jax.Array | Gathered, gate: jax.Array | Layered, up: jax.Array | Layered,
                  down: jax.Array | Layered, group_sizes: jax.Array, dtype: Dtype | None, implementation: str,
                  precision: PrecisionLike, activation: GatedActivation, limit: float | None,
                  scatter: jax.Array | Combined | None = None,
                  scales: tuple[jax.Array | None, ...] | None = None,
                  noted: Callable[[jax.Array], None] | None = None) -> jax.Array:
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
    them."""
    compute, paired = _paired(x, gate, up, dtype)
    down_stack, down_layer = (down.stack, down.layer) if isinstance(down, Layered) else (down, None)
    hook = None if isinstance(activation, Situ) else gated_hook(activation, limit)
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
                                  (x.tokens, x.rows, {}) if isinstance(x, Gathered) else (x, None, {}))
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
            gather=rows, scatter=permutation, layer=down_layer, prologue=prologue.get('prologue'))
    # The selector fuses a pair alone, of a gated product with a hook (its `paired` and `hook` requirements).
    if paired is None or hook is None or not fused:
        if (hook is not None and scales is None and noted is None
                and (chained := _recipe_chain(x, (gate, up, down), hook, group_sizes, compute)) is not None):
            return _scattered(chained, scatter)
        gate_scale, up_scale, down_scale = scales or (None, None, None)
        gate_rows, up_rows = (_apart(x, (gate, up), group_sizes, compute, implementation, precision,
                                     (gate_scale, up_scale))
                              if paired is None else
                              _paired_call(paired, group_sizes, compute, implementation, precision))
        gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                              checkpoint_name(up_rows, Residual.UP_PROJ))
        hidden = named_gated_product(gated_product(activation)(*swiglu_clamped(gate_rows, up_rows, limit)))
        if noted is not None:
            noted(hidden)
        return _computed(expert_projection(hidden, down, group_sizes, compute, implementation, precision,
                                           scatter=scatter, tensor_scale=down_scale), compute)
    gate_rows, up_rows, hidden = _paired_call(
        paired, group_sizes, compute, implementation, precision, epilogue=rounded_gated(hook, compute),
        named=(Residual.GATE_PROJ, Residual.UP_PROJ, None))
    # Named where a remat policy reads them too, as the down projection's operands (`fused_products`).
    gate_rows, up_rows = (checkpoint_name(gate_rows, Residual.GATE_PROJ),
                          checkpoint_name(up_rows, Residual.UP_PROJ))
    with _named(implementation):
        # A packed down bank's or a stacked layer's product takes no combine in its call (`_sums_after`).
        apart = _sums_after(scatter, down_layer is not None or isinstance(down_stack, formats.NvFp4))
        out = gemm.gemm(gate_rows, down_stack, group_sizes, compute=compute, out_dtype=compute,
                        precision=precision, layer=down_layer, scatter=None if apart else scatter,
                        prologue=Hook(hook, (Side(up_rows, ('rows', 'depth')),)), applied=hidden,
                        applied_name=kept_gated_product(explicit=permutation is not None))
    return _computed(_combined_with(out, scatter) if isinstance(scatter, Combined) and apart else out,
                     compute)


def _apart(x: jax.Array | Gathered, kernels: tuple, group_sizes: jax.Array, compute: Dtype,
           implementation: str, precision: PrecisionLike,
           scales: tuple[jax.Array | None, ...] | None = None) -> tuple[jax.Array, ...]:
    """`expert_projection` of `x` through each of `kernels` on its own, at its delayed-scaling NVFP4 tensor
    scale of `scales` where given, each output the compute dtype's; under a run's recipe that takes them all
    with no delayed scale, one recipe product of their columns side by side (`_recipe_joined`)."""
    scales = scales or (None,) * len(kernels)
    if all(scale is None for scale in scales) and (
            joined := _recipe_joined(x, kernels, group_sizes, compute)) is not None:
        return joined
    return tuple(_computed(expert_projection(x, kernel, group_sizes, compute, implementation, precision,
                                             tensor_scale=scale), compute)
                 for kernel, scale in zip(kernels, scales, strict=True))


def _recipe_joined(x: jax.Array | Gathered, kernels: tuple, group_sizes: jax.Array,
                   compute: Dtype) -> tuple[jax.Array, ...] | None:
    """`expert_projection`'s recipe product of `x` through every one of `kernels` as one product of their
    columns side by side (`projections.recipe_joined`): the rows gathered, laid in whole blocks and quantized
    once for them all (an expert MLP's gate and up), the masters' values the compute dtype's where the
    quantization reads them (`rounded_to`), where the run's recipe takes them; None elsewhere (no recipe, one
    it leaves, a packed bank's own product), each then its own projection."""
    if recipe_role() is None or (matrices := _recipe_matrices(kernels)) is None:
        return None
    with projection_role("experts"):
        joined = projections.recipe_joined(jnp.asarray(gathered(x), compute), matrices, group_sizes,
                                           out_dtype=compute, rounded_to=compute)
    return None if joined is None else tuple(_computed(each, compute) for each in joined)


def _recipe_chain(x: jax.Array | Gathered, kernels: tuple, hook: Callable, group_sizes: jax.Array,
                  compute: Dtype) -> jax.Array | None:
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
        chained = projections.recipe_chain(jnp.asarray(gathered(x), compute), up, down, hook,
                                           out_dtype=compute, gate=gate, group_sizes=group_sizes,
                                           names=chain_names(), rounded_to=compute)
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


def _scattered(rows: jax.Array, scatter: jax.Array | Combined | None) -> jax.Array:
    """A recipe's output `rows` landed as `expert_projection`'s `scatter` says: each at its entry's row (a
    permutation), weighed and summed into its token (`Combined`), or as they are."""
    if isinstance(scatter, Combined):
        return _combined_with(rows, scatter)
    return rows if scatter is None else jnp.zeros_like(rows).at[scatter].set(rows, unique_indices=True)


def _paired_call(paired: tuple, group_sizes: jax.Array, compute: Dtype, implementation: str,
                 precision: PrecisionLike, *, epilogue=None, named: tuple = ()) -> tuple[jax.Array, ...]:
    """The paired product `_paired` describes (`paired`), its outputs the compute dtype's: the two products,
    or what `epilogue` makes of their accumulators, `named` naming them (`gemm.gemm`'s)."""
    tokens, rows, prologue, first_stack, second_stack, layer = paired
    count = len(named) if named else 2
    hooks = {} if epilogue is None else {"epilogue": Hook(epilogue), "named": named}
    with _named(implementation):
        outputs = gemm.gemm(tokens, first_stack, group_sizes, compute=compute, out_dtype=compute,
                            out_dtypes=(compute,) * count, precision=precision, paired=second_stack,
                            layer=layer, gather=rows, **prologue, **hooks)
    return tuple(_computed(output, compute) for output in outputs)


def _computed(output: jax.Array, compute: Dtype) -> jax.Array:
    """A projection's output in the compute dtype, whichever arm made it: paired or apart, its dtype the
    same (a no-op where it already is)."""
    return output.astype(compute)


def _paired(x: jax.Array | Gathered, first: jax.Array | Layered, second: jax.Array | Layered,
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
    compute = canonicalize_dtype(x.tokens if isinstance(x, Gathered) else x, _held(first_stack),
                                 _held(second_stack), dtype=dtype)
    if (layer is not second_layer or isinstance(first_stack, formats.NvFp4)
            or isinstance(second_stack, formats.NvFp4) or _recipe_takes_experts(first_stack)):
        return compute, None
    tokens, rows, prologue = _streamed(x, compute)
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


def rows_wire(first: jax.Array | Layered | formats.NvFp4, compute: Dtype, rows: Dtype) -> str | None:
    """The recipe (`WIRES`) whose quantization of an expert layer's rows its first projections read them
    through, which an exchange moves them as (`expert_dispatch`'s `wire`): the run's low-precision recipe
    where it takes experts of `first`'s widths (`_recipe_takes_experts`, never a packed bank's) and
    quantizes each row on its own, the rows of the compute dtype the projections read them in; None
    elsewhere, the rows moved as they are."""
    held = recipe_role()
    stack = first.stack if isinstance(first, Layered) else first
    if (held is None or held[0].recipe not in WIRES or jnp.dtype(rows) != jnp.dtype(compute)
            or not _recipe_takes_experts(stack)):
        return None
    return held[0].recipe


def _held(kernel):
    """What an expert matrix's compute dtype reads of `kernel` (`canonicalize_dtype`, which takes arrays): a
    packed bank's dtype, the one its decode yields (`formats.NvFp4.dtype`), as a scalar of it, else the
    array."""
    return jnp.zeros((), kernel.dtype) if isinstance(kernel, formats.NvFp4) else kernel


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


def capacity_positions(indices: jax.Array, num_experts: int,
                       capacity_factor: float) -> tuple[jax.Array, int]:
    """Each routed slot's place in its expert's queue, and how many places a
    queue keeps.

    `indices` is `[..., length, top_k]`, each leading row one sequence. A
    sequence queues its slots at each expert in token order (a token's choices
    are distinct experts). A queue keeps MaxText's `expert_capacity_per_batch`
    (`layers/moe.py` `generate_masks`): `max(ceil(length * top_k / num_experts)
    * capacity_factor, capacity_factor)`, truncated. Counting within a sequence
    makes the dropped slots a property of the batch and not of its placement.
    """
    *_, length, top_k = indices.shape
    capacity = int(max(math.ceil(length * top_k / num_experts) * capacity_factor,
                       capacity_factor))
    flat = indices.reshape(-1, length * top_k)
    order = expert_order(flat, num_experts, axis=-1, stable=True)
    queued = jnp.take_along_axis(flat, order, axis=-1)
    counts = jax.vmap(functools.partial(jnp.bincount, length=num_experts))(flat)
    starts = jnp.cumsum(counts, axis=-1) - counts
    places = jnp.arange(length * top_k) - jnp.take_along_axis(starts, queued, axis=-1)
    rows = jnp.arange(flat.shape[0])[:, None]
    positions = jnp.zeros_like(flat).at[rows, order].set(places, unique_indices=True)
    return positions.reshape(indices.shape), capacity


type Projected = tuple[jax.Array, tuple[jax.Array, ...]]
"""What an expert layer's projection hands its dispatch (`expert_dispatch`): a row per slot, and the
largest magnitude among the rows each of its projections holding a delayed-scaling NVFP4 history quantized
(`admitted_amax`), in its own order, () where none holds one: the dispatch takes the largest over its
calls, rounds and devices, and the layer records them (`dense.observed`, row 12721)."""


def admitted_amax(x: jax.Array | Gathered, group_sizes: jax.Array, compute: Dtype) -> jax.Array:
    """The largest magnitude among `x`'s rows a recipe's grouped product quantizes
    (`projections.recipe_projection`): those `group_sizes` admits, the first `sum(group_sizes)` as
    computed in `compute` (a slot capacity dropped, past them, it never quantizes), finite
    (`projections.nvfp4_amax`); its derivative none (row 12721)."""
    rows = jnp.asarray(gathered(x), compute)
    admitted = jnp.arange(rows.shape[0]) < jnp.sum(group_sizes)
    return jax.lax.stop_gradient(projections.nvfp4_amax(jnp.where(admitted[:, None], rows, 0)))


def _largest(first: tuple[jax.Array, ...], second: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
    return tuple(jnp.maximum(one, other) for one, other in zip(first, second, strict=True))


def expert_dispatch[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters,
        parameter_axes: Sequence[LogicalAxes], *,
        num_experts: int, dispatch: str, output_dtype: Dtype,
        input_weights: jax.Array | None = None, initializing: bool = False,
        capacity_factor: float | None = None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        sizes: jax.Array | None = None, combined: bool = False,
        initial: jax.Array | None = None, wire: str | None = None) -> Projected:
    """Run every routed token through its expert, and return the slots in
    token order, or with `combined` each token's slots weighed by `input_weights` and summed, after its
    `initial` row (`[..., width]`, a mixture's shared experts' output) where given: the sum's first term,
    rounded with the routes' once, its cotangent the token's own.

    `project` takes rows sorted by expert, the group sizes, the sorted expert
    ids and the expert-major parameters, and returns a row per slot, of its own
    width, which may differ from the tokens' (MoVA's values,
    `dew.nn.value_experts`), with its projections' largest magnitudes (`Projected`),
    which the dispatch returns beside the slots, each the largest over its calls,
    rounds and devices; `parameter_axes` names the parameters' dimensions.
    The caller owns the activation and biases, and the output weights but where
    `combined`: then `input_weights` are each slot's output weight and the dispatch
    returns `[..., width]`, each token's slots summed by them in at least fp32,
    where it sorts the slots on each device without gathering them in the
    product (`_sorted_locally`, no scatter either way), and over an exchange's
    slots in token order. Otherwise `input_weights` scale each expert's input,
    as Llama 4 does. `x` is `[batch, length, width]` or `[tokens, width]`.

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

    `wire`, a low-precision recipe (`WIRES`) whose quantization of each row `project` reads the rows through
    first (`rows_wire`): an exchange moves the rows as that quantization's codes and scales, about half a
    bf16 row's bytes, and the shard's projection reads them decoded, exactly as it would have read them
    (`Wired`); their cotangents come back in the rows' dtype. None moves them as they are.
    """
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
    mesh = jax.sharding.get_abstract_mesh()
    shards = mesh.shape.get(EXPERT_AXIS, 1)
    dispatch = resolved_dispatch(dispatch, num_experts, shards)
    if dispatch == 'exchange' and not initializing and not exchanges(num_experts, shards):
        raise LayoutRefused("exchange dispatch needs an expert mesh axis greater than one "
                         "that divides num_experts")
    capacity = None
    if capacity_factor is not None:
        positions, capacity = capacity_positions(indices, num_experts, capacity_factor)
        # A dropped slot takes the sentinel id past the last expert, which
        # no group counts and no bucket sends.
        indices = jnp.where(positions < capacity, indices, num_experts)
        # Its dropped slots are counted by no group: the routing's counts no longer its slots'.
        sizes = None
    # The slots and their counts where given, as one argument the dispatch's rule holds undifferentiated.
    routing = indices if sizes is None else (indices, sizes)
    run = functools.partial(
        _dispatched, project, parameter_axes=parameter_axes, num_experts=num_experts,
        dispatch=dispatch, output_dtype=output_dtype, initializing=initializing,
        capacity=capacity, gathered_project=gathered_project, combined=combined, wire=wire)
    if mesh.shape.get(STAGE_AXIS, 1) > 1:
        # A pipeline's stages trace the dispatch inside their own manual
        # axes, which a jvp rule traced outside them cannot hold.
        return run(x, routing, parameters, input_weights, initial)
    at_rung = functools.partial(_at_rung, run, RECOMPUTED.value, RETAINED.value)
    return _stored_primal(at_rung, x, routing, parameters, input_weights, initial)


def _at_rung(run, recomputed: tuple[str, ...] | None, retained: tuple[str, ...], *operands):
    """Trace the launch and its delayed JVP under the same immutable residual policy. A checkpoint
    can linearize the stored primal after the layer that requested its expert activations has returned."""
    with recomputing(recomputed, retained=retained):
        return run(*operands)


def _stored(run, x, indices, parameters, input_weights, initial):
    """`run` over the parameters as handed in, and differentiated over them as
    its products read them: an expert's gradient takes the dtype its dispatch
    reads the matrix in (the compute dtype's, read before the dispatch,
    `narrowed_before_dispatch`) and sums across devices in it, as a dense
    kernel's does. Widened to fp32 for its derivative, a bf16 read's gradient
    was reduce-scattered in fp32, twice a dense one's bytes (row 16705). A
    kernel's glue (`_stored_primal`, `dew.nn.derivatives.bind`), the whole
    expert layer, which the algebra pass rewrites as any other math around its
    launches (a protected span would hold every MoE layer out of the pass), its
    experts' gradients formed before its input's (`_formed`)."""
    return run(x, indices, parameters, input_weights, initial)


def expert_compute_dtype(x: jax.Array, *parameters: "jax.Array | formats.NvFp4",
                         dtype: Dtype | None) -> Dtype:
    """The dtype an expert layer computes in: `dtype` when the model names
    one, else flax's promotion of the stream and the parameters, except that
    16-bit parameters are never widened. A wider stream then rounds to them
    and every product accumulates in fp32, as a bf16 checkpoint's reference
    runs it; promoted, each layer's experts were copied to fp32, 14.35 GiB
    of live temporaries serving gpt-oss-20b over four RTX 3090s."""
    compute = canonicalize_dtype(x, *map(_held, parameters), dtype=dtype)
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


_stored_primal = bind(Statement("test_a_stored_expert_primal_holds_every_order", meaning=_stored,
                                nondiff_argnums=(0,)),
                      Realization(_stored, kind=KernelGlue(), schedule=_formed))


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
        num_experts: int, dispatch: str, output_dtype: Dtype, initializing: bool,
        capacity: int | None,
        gathered_project: Callable[[Gathered, jax.Array, jax.Array, Parameters], Projected] | None = None,
        combined: bool = False, wire: str | None = None) -> Projected:
    """`expert_dispatch` past its checks, over the parameters it is given, `indices` the slots or the slots
    and their counts (`expert_dispatch`'s `sizes`), which a dispatch sorting them where they are reads
    alone; `combined`, its `input_weights` the slots' output weights and `initial` its sums' first term;
    `wire`, the recipe an exchange moves the rows as (`expert_dispatch`'s)."""
    indices, sizes = indices if isinstance(indices, tuple) else (indices, None)
    mesh = jax.sharding.get_abstract_mesh()
    shards = mesh.shape.get(EXPERT_AXIS, 1)
    exchanging = dispatch == 'exchange' and not initializing and x.size > 0
    if not exchanging and (initializing or mesh.empty):
        return _sorted_locally(project, x, indices, parameters, input_weights, num_experts=num_experts,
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
        indices = jnp.pad(indices, routed, constant_values=num_experts)
        if input_weights is not None:
            input_weights = jnp.pad(input_weights, routed)
        if initial is not None:
            initial = jnp.pad(initial, padding + ((0, 0),) * (initial.ndim - 1))
    positions_axes = ('activation_batch', 'activation_length')[:x.ndim - 1]
    tokens = logical_spec((*positions_axes, 'activation_embed'), x.shape)
    routing = logical_spec((*positions_axes, None), indices.shape)
    manual = spec_axes(tokens)
    # A pipeline vmaps its stages with spmd_axis_name=stage, and a vmapped
    # shard_map can split the new dimension only over an axis it holds
    # manual; the operands, which name no stage, are replicated over it.
    # A stage axis of one runs no pipeline (`pipeline_stages`) and stays
    # automatic: held manual, it would have the map's transpose psum the
    # tokens' cotangents over it in their own dtype, and XLA's CPU compiler
    # aborts on such a bf16 all-reduce (its AllReducePromotion clones only a
    # binary reducer, and JAX wraps this one's add in a sharding constraint).
    if mesh.shape.get(STAGE_AXIS, 1) > 1 and STAGE_AXIS not in mesh.manual_axes:
        manual.add(STAGE_AXIS)
    # Where every axis the map holds is Explicit, a parameter's spec is its type's (`_parameter_specs`).
    explicit = manual <= set(mesh.explicit_axes)
    stored, experts = _parameter_specs(parameters, parameter_axes, manual, explicit=explicit)
    held = jax.tree.unflatten(jax.tree.structure(parameters), stored)
    # Each leaf's narrowest read, a bank's the dispatch's compute dtype (`expert_bank`).
    reads = [output_dtype if expert_bank(axes) else None for axes in parameter_axes]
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
                                  num_experts=num_experts, shards=shards, output_dtype=output_dtype,
                                  capacity=capacity, wire=wire)
    else:
        inner = functools.partial(_sorted_locally, project, num_experts=num_experts,
                                  gathered_project=gathered_project, combined=combined,
                                  dropped=capacity is not None)
    # Every device holds every row where no axis larger than one splits them: its slots are the routing's
    # whole, and the routing's counts its groups' sizes (`expert_dispatch`'s `sizes`).
    whole = all(mesh.shape[axis] == 1 for entry in tokens[:-1] for axis in mesh_axes(entry))
    counted = sizes if not exchanging and whole else None
    read = functools.partial(_read_parameter, own_experts=num_experts // shards if exchanging else None)

    def body(x, indices, parameters, input_weights, initial, sizes):
        specs = jax.tree.leaves(held, is_leaf=lambda entry: isinstance(entry, (P, Layered)))
        leaves = jax.tree.leaves(parameters, is_leaf=_layered)
        projected, observed = inner(
            x, indices, jax.tree.unflatten(jax.tree.structure(parameters, is_leaf=_layered),
                                           [read(*leaf) for leaf in zip(leaves, specs, reads, strict=True)]),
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
    # The kernels carry no manual-axis type, so this map does not check them;
    # MaxText hosts its gmm the same way.
    projected, observed = jax.shard_map(
        body, mesh=mesh, axis_names=manual, in_specs=(tokens, routing, held, weighted, started, counts),
        out_specs=(tokens if combined else P(*routing, None), P()), check_vma=False)(
            x, indices, parameters, input_weights, initial, counted)
    return projected[:rows], observed


def _parameter_specs(parameters, parameter_axes: Sequence[LogicalAxes], manual: set[str], *,
                     explicit: bool) -> tuple[list[P], list[P]]:
    """An expert dispatch's parameters' specs in its map over the `manual` axes, each leaf's in the order
    of `jax.tree.leaves(parameters)` (a `Layered` kernel's stack's and its layer's), and each parameter's
    experts' (a `Layered` stack's past its layers' dimension, where it holds them). A leaf typed over the
    map's Explicit axes (`explicit`) enters it as its type places it: a looped block's gathered copy
    (`sharding.gathered_over`) whole, its sum over the axes its passes read it across still to take, so no
    pass gathers it again and its gradient leaves each pass a partial sum, reduce-scattered once after the
    loop. Any other as the rule table places it, the partitioner placing it so."""
    def spec(leaf: jax.Array, axes: LogicalAxes) -> P:
        placed = explicit_placement(jax.typeof(leaf)) if explicit and isinstance(leaf, jax.Array) else None
        return mapped_part(logical_spec(axes, leaf.shape) if placed is None else placed.spec, manual)

    stored, experts = [], []
    for parameter, axes in zip(jax.tree.leaves(parameters, is_leaf=_layered), parameter_axes, strict=True):
        if _layered(parameter):
            stack = spec(parameter.stack, (None, *axes))
            stored += [stack, P()]
            experts.append(stack.update(partitions=stack.partitions[1:]))
        elif not axes:
            # A projection's state beside its experts (a delayed tensor scale, `delayed_scales`): whole.
            stored.append(P())
        else:
            stored.append(spec(parameter, axes))
            experts.append(stored[-1])
    return stored, experts


def _read_parameter(parameter, spec, dtype: Dtype | None, *, own_experts: int | None):
    """A parameter leaf of an expert dispatch as its projections read it on a device of its map, its spec
    there `spec` (a `Layered` kernel's its stack's and its layer's): gathered whole along each axis the spec
    splits, a bank's in its readers' `dtype` (`sharding.narrowly`), whose transpose reduces and scatters the
    master gradient before any rounding. An exchange's (`own_experts`, the experts each device holds) at
    this device's experts, which the expert axis gathers none of: a copy held whole over that axis, its sum
    over it still to take, read at them."""
    if _layered(parameter):
        spec = spec.stack.update(partitions=spec.stack.partitions[1:])
    # A copy held whole over the expert axis read at this device's experts, as many as `own`.
    own = own_experts if own_experts is not None and EXPERT_AXIS in spec.reduced else None
    if own_experts is not None:
        spec = kept_axes(spec, lambda axis: axis != EXPERT_AXIS)
    if not spec_axes(spec) and own is None:
        return parameter
    if _layered(parameter):
        parameter = jax.lax.dynamic_index_in_dim(parameter.stack, parameter.layer, keepdims=False)
    if own is not None:
        parameter = jax.lax.dynamic_slice_in_dim(parameter, jax.lax.axis_index(EXPERT_AXIS) * own, own)
    return gathered_whole(parameter, spec, dtype)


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
        output_dtype: Dtype, capacity: int | None, wire: str | None = None) -> Projected:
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
    # Each route's cotangent comes back over the exchange in the rows' own dtype, rounded there once, and is
    # read at its slot, a token's routes summed wide (`_routes`): no scatter of them (row 16826).
    send = _routes(tokens, order // indices.shape[-1], inverse.reshape(-1, indices.shape[-1]))
    if input_weights is not None:
        send = send * _permute(input_weights.ravel(), order, inverse)[:, None].astype(send.dtype)
    # Every device's slots for every expert, `[sender, expert]` (a dropped slot's sentinel expert sorts last
    # and is sent to no shard), and its slots for every shard, `[sender, receiver]`.
    counts = jax.lax.all_gather(jnp.bincount(experts, length=num_experts + 1)[:num_experts].astype(jnp.int32),
                                EXPERT_AXIS, tiled=False)
    rounds = -(-jnp.max(counts.reshape(shards, shards, per_shard).sum(-1)) // share)
    read = _read_wide(parameters)
    wired = None if wire is None else wired_rows(wire, send)

    def exchanged(start: int | jax.Array, returned: jax.Array | None) -> Projected:
        """One round: each sender's next `share` rows of its run to every shard, from `start` into it,
        projected there and sent back into `returned`, or, for the first round, into rows of the projection's
        own width (a value expert's need not be its input's)."""
        landed = _landed(counts, start, share)
        received = _exchanged(send, jnp.zeros((shards * share, tokens.shape[-1]), send.dtype), landed.sent,
                              landed.received, updates=updates, wired=wired)
        grouped = landed.grouped.astype(experts.dtype)
        computed, observed = project(received, landed.groups, grouped, read())
        if returned is None:
            returned = jnp.zeros((slots, computed.shape[-1]), output_dtype)
        # Each piece back where it was sent from; the padding past the groups is sent nowhere.
        return _exchanged(computed.astype(output_dtype), returned, landed.received, landed.sent,
                          updates=updates), observed

    returned, observed = _rounds(exchanged, rounds, share, most)
    # The rows in slot order; a dropped slot's, sent nowhere, stays zero.
    return _permute(returned, inverse, order).reshape(*indices.shape, returned.shape[-1]), observed


def _rounds(exchanged: Callable, rounds: jax.Array, share: int, most: int) -> Projected:
    """An exchange's rounds (`_exchange_shard`, `_exchange_combined`): `exchanged(start, held)` from each
    round's start, a round `share` rows a pair of devices, the first's `held` None and each later one's the
    rounds' before it, as many as the most rows a pair holds (`most`: a device's every slot to one shard, or
    what a capacity lets it keep) may take, each past the first taken where the routing needs it (`rounds`,
    every device's alike, from the gathered table); a round's largest magnitudes kept beside the earlier
    rounds'."""
    def round_of(index, held):
        def taken(held):
            moved, observed = exchanged(index * share, held[0])
            return moved, _largest(held[1], observed)

        return jax.lax.cond(index < rounds, taken, lambda held: held, held)

    first = exchanged(0, None)
    return first if most <= share else jax.lax.fori_loop(1, -(-most // share), round_of, first)


def _exchange_combined[Parameters](
        project: Callable[[jax.Array, jax.Array, jax.Array, Parameters], Projected],
        x: jax.Array, indices: jax.Array, parameters: Parameters, input_weights: jax.Array,
        initial: jax.Array | None = None, *, num_experts: int, shards: int, output_dtype: Dtype,
        capacity: int | None, wire: str | None = None) -> Projected:
    """Run one device's share of a combined exchange (`expert_dispatch`'s `combined`), inside its shard_map:
    each token's row sent once to each shard holding any of its experts, not once a slot, in one
    `ragged_all_to_all`; each shard projects every slot it holds from those rows where they landed, sums a
    token's slots there by their weights (`combined.weighted`, in at least fp32) and sends that partial sum
    back rounded to the output dtype, one row for each token it took, as DeepEP's combine sends its partials
    (a 16-bit run's 16-bit, an fp32 run's fp32: one rounding of each partial more than a dispatch summing
    every slot wide, as each slot's row is rounded on the wire); the token sums its shards' rows wide after
    its `initial` term (`_combined_routes`, rounded once). A token's row and its slots' sums cross the wire
    once a shard, its
    routes' share of the bytes the shards it reaches over its top-k (about two thirds at a top-8 over 8
    shards). The slots themselves move as their landed rows' places and their weights alone, round by round
    as `_exchange_shard` moves its rows (`_landed`, `exchange_share`); a token reaches a shard at most once,
    so its rows move in one round, into a buffer of the shard's `shards` times the device's tokens rows; under
    a `wire`, as their recipe's quantization (`Wired`)."""
    tokens = x.reshape(-1, x.shape[-1])
    count, top_k = tokens.shape[0], indices.shape[-1]
    per_shard = num_experts // shards
    experts = indices.reshape(count, top_k)
    # Each slot's shard, a dropped slot's sentinel expert at none (`shards`), and each token's shards.
    shard = jnp.minimum(experts // per_shard, shards)
    present = jnp.zeros((count, shards + 1), bool).at[jnp.arange(count)[:, None], shard].set(True)[:, :shards]
    # Each (token, shard) place a row of the token's buffer: the present first, shard by shard in token order,
    # then the absent, which no run sends.
    places = jnp.arange(count * shards, dtype=jnp.int32).reshape(count, shards)
    keyed = jnp.where(present, jnp.arange(shards, dtype=jnp.int32) * count + jnp.arange(count)[:, None],
                      shards * count + places)
    order = jnp.argsort(keyed.ravel()).astype(jnp.int32)
    inverse = _inverted(order)
    send = _routes(tokens, order // shards, inverse.reshape(count, shards))
    # Every device's tokens for every shard, `[sender, receiver]`, and its slots for every expert.
    held_counts = jnp.bincount(experts.ravel(), length=num_experts + 1)[:num_experts]
    table = jax.lax.all_gather(jnp.concatenate([present.sum(0), held_counts]).astype(jnp.int32), EXPERT_AXIS,
                               tiled=False)
    pairs, counts = table[:, :shards], table[:, shards:]
    me = jax.lax.axis_index(EXPERT_AXIS)
    starts, lands = jnp.cumsum(pairs, axis=1) - pairs, jnp.cumsum(pairs, axis=0) - pairs
    sent, received = Runs(starts[me], pairs[me], lands[me]), Runs(lands[:, me], pairs[:, me], starts[:, me])
    landed_rows = _exchanged(send, jnp.zeros((shards * count, tokens.shape[-1]), send.dtype), sent,
                             received, updates=exchange_updates(count, shards),
                             wired=None if wire is None else wired_rows(wire, send))
    # Each slot, sorted by expert as `_landed` moves them: the row its token's run lands at on its shard, and
    # its weight.
    slots = experts.size
    slot_order = expert_order(experts.ravel(), num_experts)
    slot_inverse = _inverted(slot_order)
    sorted_shard = shard.ravel()[slot_order]
    kept_shard = jnp.minimum(sorted_shard, shards - 1)
    at = (lands[me, kept_shard] + inverse[(slot_order // top_k) * shards + kept_shard]
          - starts[me, kept_shard]).astype(jnp.int32)
    weights = _permute(input_weights.reshape(-1), slot_order, slot_inverse)
    most = slots if capacity is None else min(slots, math.prod(indices.shape[:-2]) * per_shard * capacity)
    share = min(most, exchange_share(slots, shards))
    updates = exchange_updates(share, num_experts)
    rounds = -(-jnp.max(counts.reshape(shards, shards, per_shard).sum(-1)) // share)
    read = _read_wide(parameters)
    held, landing = shards * share, shards * count

    def exchanged(start, summed: jax.Array | None) -> Projected:
        """One round: each sender's next `share` slots to every shard, from `start`, projected there from the
        rows their tokens landed at, their weighted sums added into their tokens' rows (`summed`, the earlier
        rounds' sums where given)."""
        landed = _landed(counts, start, share)
        place = _ragged(at, jnp.zeros((held,), at.dtype), landed.sent, landed.received, updates=updates)
        weight = _exchanged(weights, jnp.zeros((held,), weights.dtype), landed.sent, landed.received,
                            updates=updates)
        grouped = landed.grouped.astype(experts.dtype)
        real = grouped < per_shard
        # Each landed row's slots, sorted by row, at most a top-k a row: a row past its slots reads the
        # padding slot past the round's (`held`), whose projection no sum reads and which weighs nothing.
        keys = jnp.where(real, place, landing)
        by_row = jnp.argsort(keys).astype(jnp.int32)
        taken = jnp.bincount(keys, length=landing + 1)[:landing]
        first = jnp.cumsum(taken) - taken
        rank = jnp.arange(top_k, dtype=jnp.int32)
        within = jnp.where(rank < taken[:, None], by_row[jnp.minimum(first[:, None] + rank, held - 1)], held)
        rows = _routes(landed_rows, jnp.append(jnp.where(real, place, 0), 0), within)
        computed, observed = project(rows, landed.groups, jnp.append(grouped, per_shard), read())
        sums = weighted(computed, within, jnp.where(within < held, jnp.append(weight, 0)[within], 0),
                        summed).astype(output_dtype)
        return sums, observed

    summed, observed = _rounds(exchanged, rounds, share, most)
    # Each token's rows back where they were sent from, then its shards' sums after its initial term.
    returned = _exchanged(summed, jnp.zeros((count * shards, summed.shape[-1]), summed.dtype), received, sent,
                          updates=exchange_updates(count, shards))
    combined = _combined_routes(returned, present.astype(jnp.float32), order, inverse,
                                None if initial is None else initial.reshape(count, -1))
    return combined.reshape(*x.shape[:-1], combined.shape[-1]), observed


def _read_wide[Parameters](parameters: Parameters) -> Callable[[], Parameters]:
    """`parameters` as each round of an exchange reads them (`_exchange_shard`): every 16-bit matrix through
    its value widened once before the rounds (`copies.compute_read`), its bits its own and each round's
    cotangent widened to fp32 at that round's read, so the rounds' gradients sum in fp32 and round once to the
    matrix's dtype, where summed as the matrix every round past the second rounded the sum again. Its
    forward reads the matrix alone: the widened value's one reader is the reverse's. A bank read in place
    (`Layered`), a packed one and any other leaf are read as they are."""
    leaves, tree = jax.tree.flatten(parameters,
                                    is_leaf=lambda value: isinstance(value, Layered | formats.NvFp4))
    wide = [leaf.astype(jnp.float32) if isinstance(leaf, jax.Array) and leaf.dtype.itemsize == 2
            and jnp.issubdtype(leaf.dtype, jnp.floating) else None for leaf in leaves]

    def read() -> Parameters:
        return jax.tree.unflatten(tree, [leaf if held is None else compute_read(held, leaf)
                                         for leaf, held in zip(leaves, wide, strict=True)])
    return read


EXPERT_AXES: Mapping[str, LogicalAxes] = {
    'gate_proj': ('exp', 'embed', 'mlp'),
    'up_proj': ('exp', 'embed', 'mlp'),
    'down_proj': ('exp', 'mlp', 'embed'),
}
"""The stacked expert kernels' axes, in the order `ExpertMLP` projects through them."""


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

    def __call__(self, tokens: jax.Array | Gathered, sizes: jax.Array, _expert_ids: jax.Array,
                 parameters: tuple) -> Projected:
        kernels = _one_layer(parameters[:len(self.delayed)])
        held = iter(parameters[len(self.delayed):])
        # Each projection's delayed-scaling tensor scale, and the largest magnitude among the rows it
        # quantizes for each holding one, the dispatch's to return (`Projected`): the gate and up
        # projections' its rows', the down projection's its hidden rows'.
        scales = tuple(next(held) if delayed else None for delayed in self.delayed)
        hidden_rows: list[jax.Array] = []

        def observed() -> tuple[jax.Array, ...]:
            if not any(self.delayed):
                return ()
            read = admitted_amax(tokens, sizes, self.dtype)
            last = len(self.delayed) - 1
            return tuple(admitted_amax(hidden_rows[0], sizes, self.dtype) if index == last else read
                         for index, delayed in enumerate(self.delayed) if delayed)

        def linear(x: jax.Array | Gathered, kernel: jax.Array, scatter: jax.Array | Combined | None = None,
                   tensor_scale: jax.Array | None = None) -> jax.Array:
            return jnp.asarray(expert_projection(
                x, kernel, sizes, self.dtype, self.implementation, self.precision, scatter=scatter,
                tensor_scale=tensor_scale))

        # Gathered rows' slots: the last projection writes each row at its slot (`Gathered`).
        slots = tokens.slots if isinstance(tokens, Gathered) else None

        # The same residual names as the dense MLP's, so one remat policy
        # covers both (residuals.RESIDUALS).
        if self.activation == 'relu2':
            up_scale, down_scale = scales
            up = checkpoint_name(linear(tokens, kernels[0], tensor_scale=up_scale), Residual.UP_PROJ)
            hidden_rows.append(relu2(up))
            out = checkpoint_name(linear(hidden_rows[0], kernels[1], slots, down_scale), Residual.DOWN_PROJ)
            return out, observed()
        # The gate and up projections read the same rows: one paired product, their gated product its
        # epilogue and the down projection's prologue (`gated_experts`).
        gate, up, down = kernels
        out = checkpoint_name(gated_experts(
            tokens, gate, up, down, sizes, self.dtype, self.implementation, self.precision, self.activation,
            self.swiglu_limit, slots, scales=scales if any(self.delayed) else None,
            noted=hidden_rows.append if self.delayed[-1] else None), Residual.DOWN_PROJ)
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
        project = ExpertProjection(self.activation, self.implementation, self.precision, self.swiglu_limit,
                                   compute, tuple(history is not None for history in histories))
        scales = delayed_scales(histories)
        joined = (initial if initial is not None and not self.scale_inputs
                  and initial.dtype == jnp.dtype(compute) else None)
        # Each leaf's axes: a packed bank's four its own (`quantization.expert_leaf_axes`), a scale's none.
        axes = (*(leaf for kernel, name in zip(kernels, names, strict=True)
                  for leaf in quantization.expert_leaf_axes(kernel, EXPERT_AXES[name])), *((),) * len(scales))
        # Its rows moved as the run's recipe quantizes them where its projections read them so (`rows_wire`).
        slots, observed = expert_dispatch(
            project, x, indices, (*kernels, *scales), axes, num_experts=self.num_experts,
            dispatch=self.dispatch, initializing=self.is_initializing(), output_dtype=compute,
            input_weights=weights, capacity_factor=self.capacity_factor, gathered_project=project,
            sizes=sizes, combined=not self.scale_inputs, initial=joined,
            wire=None if any(scales) else rows_wire(kernels[0], compute, x.dtype))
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
