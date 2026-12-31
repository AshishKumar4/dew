"""Cross entropy that never holds the whole logits tensor.

The forward walks the vocabulary in `chunks` tiles, keeping four numbers per
token, six with the argmax, rather than a row of `vocab`: float32, or the
states' own dtype where it is wider (`dew.nn.precision.at_least_fp32`), as
every accumulation here is. It is
exact: logsumexp over a concatenation is `logaddexp` of the parts', the target
logit lives in exactly one chunk, and a strict comparison over chunks taken in vocabulary order keeps
the lowest index among equals, which is `jnp.argmax`'s rule on the whole row.

The backward recomputes each `[token_tile, vocab_tile]` block of logits from
the states, the head and the saved row normalizer, so neither the logits nor
their cotangent is ever wider than one tile. The full-width head gradient is
an output, not a temporary. The two-dimensional recomputing VJP is Tokamax's
(`linear_softmax_cross_entropy_loss/chunked_xla.py`, `21c5828`); the fp32
projection, the softcap, the tie rule and the differentiable log partition are
this loss's own.

The normalizer is each row's maximum and its sum of exponentials scaled to
it, not log Z, whose rounding, |log Z| ulps, would reach every probability and
the vocabulary bias's gradient, their sum. The forward walks the backward's
column tiles, as XLA rounds a product of another width otherwise. At
Qwen3-0.6B's head (2,048 bf16 tokens, 1,024 features, 151,936 fp32 columns,
four chunks) on one RTX 4080 under the trainer's compiler options, forward
and backward took 43.1 ms against 44.4 with the forward in whole chunks at a
(1024, 8192) tile, and 35.6 against 36.3 at (4096, 8192), holding 0.18 and
0.41 GiB of temporaries against 0.18 and 0.42.

Each head's backward is its own, and its forward derivative JAX's of its tiled
forward, a tangent that transposes to that backward (`linear_tangent`). On one
RTX 4080, fp32, 1,024 tokens by 2,816 features by 262,144 columns in four
chunks, the default tile runs the head forward and backward in 250 ms holding
1.07 GiB of temporaries, against 249 ms and 3.55 GiB for recomputing whole
chunks.
"""

import collections
import contextlib
import contextvars
import dataclasses
import functools
import logging
import math
from collections.abc import Callable, Hashable, Iterator
from typing import TYPE_CHECKING, NamedTuple, overload

import jax
import jax.numpy as jnp
from jax._src.core import InternalMutableArrayEffect, NamedAxisEffect
from jax.ad_checkpoint import checkpoint_name
from jax.core import Tracer, eval_jaxpr
from jax.custom_derivatives import zero_from_primal
from jax.sharding import NamedSharding, PartitionSpec as P

from dew import _cache
from dew._records import JSON, scoped
from dew.batch import thaw
from dew.mesh import logical_spec, mesh_axes, spec_axes
from dew.nn.categorical import (
    TokenGate,
    label_logit,
    label_terms,
    logits_cotangent,
    rescaled,
    segment_partition,
    supported_likelihoods,
    target_loss,
)
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import Realization, Statement, bind, contracted, linear_tangent, with_gradients_formed
from dew.nn.precision import (
    added_to,
    at_least_fp32,
    bf16_held_product,
    bf16_product,
    capped_logits,
    exact_float32,
    float32_einsum,
    fp32_sum,
    paired_sum,
    rounds_to_bf16,
    running_sum,
    running_total,
    scaled_logits,
    weighted_total,
    widened,
    widened_reduction,
)
from dew.nn.programs import narrower
from dew.nn.protocols import (
    HEAD_SCOPE,
    WHOLE_LOGITS,
    AffineHead,
    HiddenStates,
    Lacks,
    LogitsFromHidden,
    OutputTable,
    StatesVocabulary,
    forward_method,
    head_table,
    logits_width,
)
from dew.nn.scatter import gather_positions, token_placed
from dew.nn.sharding import (
    coplace_leading,
    explicit_placement,
    manual_map,
    narrowly,
    pack_axes,
    spec_partitions,
    sums_taken,
    whole_along,
)
from dew.objectives.lm.selected import drop_pull, selected_block_step, selected_scoring, wide_zeros_like

if TYPE_CHECKING:
    from dew.nn.kernels.hooks import Hook


def tile_columns(vocab_size: int, chunks: int, columns: int) -> int:
    """The positive column width for the requested vocabulary partition, capped at `columns`.

    `_over_tiles` walks the full-width tiles and any short tail. More chunks
    than columns use one-column tiles, without empty tiles or padding.
    """
    if chunks < 1:
        raise ValueError(f"a vocabulary needs at least one chunk, got {chunks}")
    return min(columns, max(1, -(-vocab_size // chunks)))


BF16 = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
WIDE_BF16 = (BF16.name, BF16.name)
"""The bf16 algorithm named for each operand, which every product takes as `BF16` (`precision_names`): a
head's whose logits are its fp32 sums (`OutputTable.wide`), where `BF16`'s round to bf16."""


Terms = tuple[jax.Array, jax.Array | None, jax.Array]
"""Each token's loss, top-1 column (None unless asked for) and log Z."""


def _operand_dtype(precision: jax.lax.PrecisionLike, work: jnp.dtype):
    """The dtype the head's operands take: bf16 under the bf16 algorithm, the
    work dtype (`at_least_fp32` of the states') otherwise."""
    return jnp.bfloat16 if precision in (BF16, WIDE_BF16) else work


def _head_product(head: OutputTable, states) -> jax.lax.PrecisionLike:
    """The product a head's tiles take `states`, what its `OutputTable.states` gave, at: the bf16 algorithm
    where the head's compute dtype (the states' where it states none) rounds to bf16 (`rounds_to_bf16`), its
    logits rounded too unless the head is `wide`, else exact fp32 at the head's precision."""
    compute = states.dtype if head.compute is None else head.compute
    if not rounds_to_bf16(compute, head.precision):
        return exact_float32(head.precision)
    return WIDE_BF16 if head.wide else BF16


def cotangent_operand_bytes(product: jax.lax.PrecisionLike, logits: jnp.dtype) -> int:
    """The bytes per logit a tiled head holds its `logits`' cotangent in for its backward's products where
    they take it in bf16 parts: the exact float32 products of the lowering's rule (`gemm_route.part_counts`,
    three parts at IEEE float32), each part two bytes (`dew.nn.kernels.gemm._in_parts`), and its float32
    form, which the product the partitioner takes whole reads; none where the head's `product`
    takes its operands whole (the bf16 algorithm's, a float32 one at the default precision) or its logits
    are float64, whose cotangent is the logits' own width. `product` is the one a step's trace took
    (`head_products`), never one read off what the head stores. What a fit search prices a tiled head's
    call by: at IEEE float32, ten bytes a logit, three bf16 parts and their float32 form."""
    from dew.nn.kernels.gemm_route import part_counts

    counts = part_counts(logits, logits, product)
    return 0 if counts is None else 4 + 2 * counts[0]


_HEAD_PRODUCTS: contextvars.ContextVar[list[jax.lax.PrecisionLike | None] | None] = _cache.untraced(
    contextvars.ContextVar("head_products", default=None))


_WHOLE_TEMPLATED: contextvars.ContextVar[list[bool] | None] = _cache.untraced(
    contextvars.ContextVar("whole_templated", default=None))


def head_products[T](trace: Callable[[], T]) -> tuple[T, jax.lax.PrecisionLike | None]:
    """`trace()`'s result and the product the head it scored took (`_head_product` over the states its
    table reads, where `chunked_cross_entropy` or `fused_head_loss` decides it): None where it scored none
    through a table (its exact logits, `head_cross_entropy`), scored heads at two products, or traced
    nothing anew (JAX's trace cache), so a price read off it is refused rather than guessed."""
    observed: list[jax.lax.PrecisionLike | None] = []
    with scoped(_HEAD_PRODUCTS, observed):
        traced = trace()
    # A head scored through its exact logits notes None, which leaves no one product either way.
    taken = set(observed)
    return traced, next(iter(taken)) if len(taken) == 1 else None


def templated_heads[T](trace: Callable[[], T]) -> tuple[T, bool]:
    """`trace()`'s result and whether each head it scored whole would take the template's gradients tiled
    (`_noted_template`), none whole or none traced anew (JAX's trace cache) reading False: what a cold fit
    search reads off its start's loss trace before it lowers any step (`dew.training.memory.tiled_start`)."""
    templated: list[bool] = []
    with scoped(_WHOLE_TEMPLATED, templated):
        traced = trace()
    return traced, bool(templated) and all(templated)


_log = logging.getLogger(__name__)
_TRUNK_CACHE: contextvars.ContextVar[collections.OrderedDict[Hashable, tuple] | None] = _cache.untraced(
    contextvars.ContextVar("lm_loss_shape_trunks", default=None))
_TRUNK_EFFECTS = (NamedAxisEffect, InternalMutableArrayEffect)


@contextlib.contextmanager
def caching_trunks(cache: collections.OrderedDict[Hashable, tuple]) -> Iterator[None]:
    """Reuse `LMObjective._trunk` traces via `eval_jaxpr` across head-tile changes inside `_loss_shape`."""
    with scoped(_TRUNK_CACHE, cache):
        yield


def cached_trunk(objective, params, prepared, inputs, *, train: bool, rngs, opened: list[str], packing,
                 layers, progress, model, depths: bool, watched: bool):
    """Run `objective._trunk_raw` once per `(canonical model, inputs, context)` inside `caching_trunks`,
    replaying its closed jaxpr via `eval_jaxpr` so changing `head_tile` never retraces the backbone."""
    cache = _TRUNK_CACHE.get()
    if cache is None:
        return objective._trunk_raw(params, prepared, inputs, train=train, rngs=rngs, opened=opened,
                                    packing=packing, layers=layers, progress=progress, model=model,
                                    depths=depths, watched=watched)
    from dew.nn.backbones.decoder_block import forward_module_key
    from dew.nn.kernels import options as kernel_options
    from dew.nn.sharding import _SCHEDULE

    target_model = objective.model if model is None else model
    model_key = forward_module_key(target_model)
    if model_key is None:
        return objective._trunk_raw(params, prepared, inputs, train=train, rngs=rngs, opened=opened,
                                    packing=packing, layers=layers, progress=progress, model=model,
                                    depths=depths, watched=watched)
    leaves, in_tree = jax.tree.flatten((params, prepared, inputs, rngs, packing, progress))
    dyn_pos = tuple(i for i, leaf in enumerate(leaves) if isinstance(leaf, jax.Array))
    dyn_vals = [leaves[i] for i in dyn_pos]
    static_leaves = tuple(None if isinstance(leaf, jax.Array) else leaf for leaf in leaves)
    key: Hashable = (model_key, train, tuple(opened), tuple(layers), depths, watched, in_tree,
                     dyn_pos, static_leaves, tuple(jax.typeof(v) for v in dyn_vals),
                     kernel_options.trace_context(facts_apart=True))
    try:
        hash(key)
    except TypeError as unhashable:
        _log.debug("trunk replay key unhashable; tracing directly: %s", str(unhashable))
        return objective._trunk_raw(params, prepared, inputs, train=train, rngs=rngs, opened=opened,
                                    packing=packing, layers=layers, progress=progress, model=model,
                                    depths=depths, watched=watched)
    schedule = _SCHEDULE.get()
    fresh: dict[str, tuple] = {}

    def made():
        before = False if schedule is None else schedule.pipelined
        if schedule is not None:
            schedule.pipelined = False
        out_meta: list[tuple] = []

        def traced_fn(*arrays):
            filled = list(static_leaves)
            for pos, leaf_array in zip(dyn_pos, arrays, strict=True):
                filled[pos] = leaf_array
            p_in, prep_in, inp_in, rng_in, pack_in, prog_in = jax.tree.unflatten(in_tree, filled)
            out = objective._trunk_raw(p_in, prep_in, inp_in, train=train, rngs=rng_in, opened=opened,
                                       packing=pack_in, layers=layers, progress=prog_in, model=model,
                                       depths=depths, watched=watched)
            out_leaves, out_tree = jax.tree.flatten(out)
            arr_pos = tuple(i for i, leaf in enumerate(out_leaves) if isinstance(leaf, jax.Array))
            out_meta.append((out_tree, tuple(None if isinstance(leaf, jax.Array) else leaf
                                             for leaf in out_leaves), arr_pos))
            return [out_leaves[i] for i in arr_pos]

        closed = jax.make_jaxpr(traced_fn)(*dyn_vals)
        pipelined = False if schedule is None else schedule.pipelined
        if schedule is not None:
            schedule.pipelined = before or pipelined
        traced_trunk = (closed, out_meta[0], pipelined)
        fresh["traced"] = traced_trunk
        holdable = (not any(isinstance(c, Tracer) for c in closed.consts)
                    and all(isinstance(eff, _TRUNK_EFFECTS) for eff in closed.effects))
        return traced_trunk if holdable else None

    held = _cache.holding(cache, key, made, 8)
    taken = fresh.get("traced") or held
    if taken is None:
        return objective._trunk_raw(params, prepared, inputs, train=train, rngs=rngs, opened=opened,
                                    packing=packing, layers=layers, progress=progress, model=model,
                                    depths=depths, watched=watched)
    closed, (out_tree, out_static, arr_pos), pipelined = taken
    if schedule is not None:
        schedule.pipelined = schedule.pipelined or pipelined
    replayed = eval_jaxpr(closed.jaxpr, closed.consts, *dyn_vals)
    restored = list(out_static)
    for pos, leaf_array in zip(arr_pos, replayed, strict=True):
        restored[pos] = leaf_array
    return jax.tree.unflatten(out_tree, restored)


def _observed[P: jax.lax.PrecisionLike | None](product: P) -> P:
    """`product`, which the head being traced takes, noted where a trace observes its head
    (`head_products`)."""
    if (held := _HEAD_PRODUCTS.get()) is not None:
        held.append(product)
    return product


def _logits_cotangent(cotangent, precision: jax.lax.PrecisionLike):
    """The logits' cotangent as both backward products read it.

    Under the bf16 algorithm the logits are bf16 values (`_tile_logits`),
    and their cotangent is rounded to bf16 once, as the gradient of torch
    autocast's bf16 logits is: the state product and the head's own read
    that one copy. Otherwise it stays in its own dtype, fp32 or wider. The
    cast is round-to-nearest-even, as `bf16_dot_general` rounds its operands."""
    return cotangent.astype(jnp.bfloat16) if precision is BF16 else cotangent


def reads_states(model) -> bool:
    """Whether `model` scores its final states (`HiddenStates`) through a head
    that takes them: a matrix (`AffineHead`) or its exact head
    (`LogitsFromHidden`). One that does not gives its logits only from its
    tokens (`Logits`), which a loss then scores whole (`logits_cross_entropy`)."""
    return isinstance(model, HiddenStates) and isinstance(model, AffineHead | LogitsFromHidden)


def refuse_without_logits(model, objective: str) -> None:
    """Refuse a model `objective` reads no logits from: no head over its final
    states (`reads_states`), no logits from its tokens (`Logits`) and no
    forward that gives them (`forward_method`)."""
    if not reads_states(model) and forward_method(model, "logits") is None:
        raise Lacks("logits",
                    f"{objective} scores a model's logits, and a {type(model).__name__} gives none: no head "
                    f"over its final states (HiddenStates with AffineHead or LogitsFromHidden), no Logits "
                    f"and no forward")


def read_method(model) -> str | None:
    """The method a loss reads `model` by (`final_read`): its `hidden_states` where it scores its final
    states through a head (`reads_states`), else its `logits` or its own forward (`forward_method`)."""
    return "hidden_states" if reads_states(model) else forward_method(model, "logits")


def final_read(model, variables, *args, **kwargs):
    """`model.apply(variables, *args, **kwargs)` reading what a loss scores:
    the final states of a model that scores them through a head
    (`reads_states`), else the logits it gives from its tokens: its `logits`
    (`Logits`), or a native module's own forward (`forward_method`), which must
    give `[B, S, vocab]`, its `vocab_size` where it declares one (`StatesVocabulary`): a
    forward that gives anything else (its hidden states) is refused by name
    here, not read as logits by the loss."""
    method = read_method(model)
    read = model.apply(variables, *args, method=method, **kwargs)
    if method == "__call__":
        _refuse_unlike_logits(model, read)
    return read


def _refuse_unlike_logits(model, read) -> None:
    """Refuse what a model's forward gave (`final_read`'s read, beside its sown collections where any were
    opened) unless it is `[B, S, vocab]`, `vocab` the width of its logits where it declares its vocabulary
    (`logits_width`: a head scoring fewer ids than its table holds rows, `output_vocab`, scores those)."""
    logits = read[0] if isinstance(read, tuple) else read
    vocabulary = logits_width(model) if isinstance(model, StatesVocabulary) else None
    if jnp.ndim(logits) != 3 or (isinstance(vocabulary, int) and jnp.shape(logits)[-1] != vocabulary):
        raise ValueError(f"a {type(model).__name__} has no `logits`, so its `__call__` is read as its "
                         f"logits, [B, S, vocab{'' if vocabulary is None else f' = {vocabulary}'}], and "
                         f"it gives {jnp.shape(logits)}; define `logits` to say what the loss scores")


def model_logits(model, variables, read) -> jax.Array:
    """`model`'s logits of what `final_read` gave over `variables`: of its
    final states, the matrix `AffineHead.output_table` gives
    (`OutputTable.logits`), or the model's exact head (`LogitsFromHidden`)
    where no matrix alone is the head; a model that gives its logits from
    its tokens gave them already."""
    if not reads_states(model):
        return read
    # A run's frozen leaves are read among its parameters, as its head's are (`head_table`).
    variables = thaw(variables)
    table = head_table(model, variables)
    if table is None:
        return model.apply(variables, read, method="logits_from_hidden")
    return table.logits(read)


def _without(logits, first, excluded, *, value: float = -jnp.inf):
    """`logits` of the columns from `first` on, with column `excluded` (a
    traced id) given no mass: -inf, so its probability is 0, or `value`. With
    None the logits pass untouched and the program holds no comparison."""
    if excluded is None:
        return logits
    columns = first + jax.lax.broadcasted_iota(jnp.int32, logits.shape, logits.ndim - 1)
    return jnp.where(columns == excluded, value, logits)


class _Columns(NamedTuple):
    """A head's per-column terms past its product (`OutputTable.scale` and `bias`), each `[vocab]`
    at the loss's work dtype or None, which a tile slices, a mesh gathers and a backward
    differentiates together."""
    scale: jax.Array | None
    bias: jax.Array | None

    @classmethod
    def of(cls, head: OutputTable, dtype) -> "_Columns":
        vocab = head.vocab
        columns = cls(*(None if terms is None else jnp.asarray(terms, dtype)
                        for terms in (head.scale, head.bias)))
        if any(terms.shape != (vocab,) for terms in jax.tree.leaves(columns)):
            raise ValueError('scale and bias must have one entry per vocabulary column')
        return columns

    def logits(self, product):
        return scaled_logits(product, self.scale, self.bias)

    def sliced(self, first, count) -> "_Columns":
        return jax.tree.map(lambda terms: jax.lax.dynamic_slice_in_dim(terms, first, count), self)


def _token_sum(shape: tuple[int, ...], dtype, count: int, tile: int) -> jax.Array:
    """An empty running sum over `count` tokens' (or a vocabulary's columns') gradients taken `tile` a
    product (`added_to`, `running_total`): where it takes more additions than each product sums terms, a
    double-float pair
    and the plain sum beside it for an overflowed term's infinity (`compensated_total`) on every
    backend, else `running_sum`'s. Fewer additions than each product's terms round less than that
    product, which a whole head's one product rounds once; more come to dominate it. On an A100, 171
    tiles of 3 tokens left a tiled head's bias gradient 2.16 times as far from float64 as the whole
    logits' and its head gradient 1.60 times, 0.50 paired, where 8 tiles of 64 left the head 0.63
    times unpaired (SF-a100-numerics-diag), and 43 tiles of a 128-token fp32 fused head left its scale
    and bias 1.5 times. A default tile, 1024 or 4096 tokens, pairs nothing: paired at an H100's four
    1024-token tiles, a bf16 Qwen3-0.6B head at 4096 tokens took 51.0 ms against 27.9 unpaired (node
    receipts SF-time-fix@h100, SF-time2-bf16@h100). A state gradient over a 248320-word vocabulary's
    tiles, paired on every backend, carried its three forms [3, tokens, features] stacked anew each tile,
    which XLA copied whole each vocabulary tile on an sm103 step (6 GB four times a step); carried apart,
    as a tuple of its forms, each tile updates its own in place."""
    tiles = -(-count // tile)
    return paired_sum(shape, dtype) if tiles > tile else running_sum(shape, dtype)


def _tile_logits(states, matrix, precision: jax.lax.PrecisionLike):
    """Uncapped `[tokens, features] @ [columns, features].T` in at least fp32,
    over operands already in the dtype the head multiplies in. Under the
    bf16 algorithm it is the model's own bf16 product (`bf16_product`, as
    `dew.nn.precision.head_product` takes it), so each logit rounds alike."""
    if precision is BF16:
        return bf16_product('td,vd->tv', states, matrix)
    return float32_einsum('td,vd->tv', states, matrix.astype(states.dtype),
                      precision=precision, preferred_element_type=at_least_fp32(states.dtype))


def _whole_logits(states, matrix, precision: jax.lax.PrecisionLike) -> jax.Array:
    """The whole head's `[tokens, vocab]` product as `_tile_logits` forms it, a bf16 head's held as bf16:
    its values are bf16's (`bf16_product`), so where no device splits its contraction (`_contracted_whole`)
    a GPU's product writes them as bf16 from its fp32 sums, and the fp32 product is never held beside its
    rounding (a Qwen3.5-4B step at 8 x 4096 tokens on one H100 held both at its peak, 30.3 and 15.2 GiB).
    A split contraction sums its shards' partials in fp32 before it rounds, as XLA's partitioner sums them
    in the product's own type. Its readers widen it where they read it."""
    if precision is not BF16:
        return _tile_logits(states, matrix, precision)
    # The bf16 head's values (`bf16_product`'s), held as bf16 by the one rule (`precision.bf16_held_product`).
    return bf16_held_product(states, matrix, (((1,), (1,)), ((), ())), whole=_contracted_whole())


def _contracted_whole() -> bool:
    """Whether no device splits a product's contraction as it traces, proved by the mesh in context: every
    axis of it that is not manual is one device (a step on one GPU, which the trainer traces under its mesh,
    a `shard_map`'s body over every axis). With none in context nothing proves it: a program's devices are
    its arguments' shardings', which no trace reads."""
    mesh = jax.sharding.get_abstract_mesh()
    return not mesh.empty and all(size == 1 for name, size in mesh.shape.items()
                                  if name not in mesh.manual_axes)


def _online_softmax(first, second):
    """The online softmax's combine of two parts of a row, each `(maximum, total, rest)`: the larger
    maximum, and each part's two sums of exponentials rescaled to it and added. A function of the module,
    the one object every row's `jax.lax.reduce` carries as its combine: JAX traces it once a type, and what
    reads the reduction's equation knows it by this function (check 2's contract, tests/certified.py).

    The larger maximum carries no derivative, as `jax.nn.logsumexp` holds its own: every value the row's
    terms form is the same at any shift, so each sum's derivative is taken with its maximum held, each
    element's `exp(x - m) dx`, and no tangent of a maximum enters to cancel against its sums' (a vocabulary
    tiled row's forward-mode derivative, merged over its tiles, adds positive terms alone)."""
    larger = jax.lax.stop_gradient(jnp.maximum(first[0], second[0]))
    total = rescaled(first[0], first[1], larger) + rescaled(second[0], second[1], larger)
    beside = rescaled(first[0], first[2], larger) + rescaled(second[0], second[2], larger)
    return larger, total, beside


def _online_softmax_predicted(first, second):
    """`_online_softmax` with the maximum's column riding fourth, the lesser column on a tie."""
    combined = _online_softmax(first, second)
    keep = (first[0] > second[0]) | ((first[0] == second[0]) & (first[3] < second[3]))
    return (*combined, jnp.where(keep, first[3], second[3]))


def _row_terms(logits, predict: bool, labels, *, picked: bool = False):
    """Each row's logsumexp, with `predict` its maximum and the first
    column that holds it, and its maximum, the sum of exponentials scaled to
    it and the sum over the rest of the row (`labels`' column left out) scaled
    to it, from one pass over the row.

    The running maximum, the two sums scaled to it and the maximum's column
    ride together through `jax.lax.reduce`, so the row is
    read once, rather than once for the maximum and again for the sum. As
    a single reduction over the row, on an RTX 4080 (jax 0.11.2), fp32
    logits of 4096 x 151936 took 3.9 ms against `jax.nn.logsumexp` and
    `jnp.argmax`'s 7.6, and 8192 x 50304 2.6 against 5.0.
    """
    combine = _online_softmax_predicted if predict else _online_softmax
    axis = logits.ndim - 1
    # A vocabulary column is int32 whatever the run's default integer width.
    columns = jax.lax.broadcasted_iota(jnp.int32, logits.shape, axis)
    # The rest of the row leaves each row's target column out, so the target's entry is its rest summed
    # directly, never its share less one (`_softmax_cotangent`).
    operands = [logits, jnp.ones_like(logits), (columns != labels[..., None]).astype(logits.dtype)]
    starts = [-jnp.inf, 0, 0]
    if predict:
        operands.append(columns)
        starts.append(jnp.iinfo(jnp.int32).max)

    def reduced(labels, *operands):
        initial = tuple(jnp.array(start, operand.dtype)
                        for start, operand in zip(starts, operands, strict=True))
        peak, mass, rest, *columns = jax.lax.reduce(operands, initial, combine, (operands[0].ndim - 1,))
        target = label_logit(operands[0], labels)
        first = target if picked else target_loss(peak, mass, target)
        return first, peak + jnp.log(mass), peak, mass, rest, *columns

    # Dew's CPU test setting takes the row's sums in float64 (`widened_reduction`); a run, one fused pass.
    first, log_z, peak, mass, rest, *best = widened_reduction(reduced, labels, *operands)
    return first, log_z, ((peak, best[0]) if predict else None), (peak, mass, rest)


class _ChunkTerms(NamedTuple):
    """One tile's target logit, its best logit and column when a prediction
    is asked for, and its maximum, the sum of exponentials scaled to it and
    the sum over the rest of its row (the target's column left out), from
    which its rows' log partitions and cotangents follow (`_forward`)."""
    picked: jax.Array
    best: jax.Array | None
    column: jax.Array | None
    peak: jax.Array
    mass: jax.Array
    rest: jax.Array


def _chunk_terms(hidden, head_chunk, targets, start: int,
                 softcap: float | None, precision: jax.lax.PrecisionLike,
                 predict: bool, temperature: float, excluded, columns: _Columns) -> _ChunkTerms:
    """One tile's `_ChunkTerms`, its columns from `start` on."""
    logits = _without(capped_logits(columns.logits(_tile_logits(hidden, head_chunk, precision)),
                                    softcap, temperature), start, excluded)
    picked, _, top, normalizer = _row_terms(logits, predict, targets - start, picked=True)
    if top is None:
        return _ChunkTerms(picked, None, None, *normalizer)
    return _ChunkTerms(picked, top[0], top[1] + start, *normalizer)


def _over_tiles(carry, count: int, width: int, body: Callable):
    """`body(start, carry, size)` over `count` rows in `width`-row tiles."""
    full, tail = divmod(count, width)
    if full:
        carry = jax.lax.fori_loop(
            0, full, lambda i, inner: body(i * width, inner, width), carry)
    if tail:
        # A slice size is a compile-time constant, so the short last tile is
        # its own trace and cannot join the loop over the full ones.
        carry = body(full * width, carry, tail)
    return carry


def _forward(hidden, table, targets, excluded, chunks: int, tile: tuple[int, int],
             softcap, precision: jax.lax.PrecisionLike, predict: bool, temperature: float, columns: _Columns,
             picked: bool = False):
    """Losses, or with `picked` the targets' logits, top-1 columns (None
    unless `predict`) and log partitions, a token tile at a time, and apart
    from them each row's maximum, the sum of its exponentials scaled to it and
    the sum over the rest of the row, scaled likewise. The vocabulary tiles
    carry only those; a row's log partition is formed from them once, after
    its last tile."""
    features = table.shape[1]
    flat = hidden.reshape(-1, features)
    labels = targets.reshape(-1)
    token_tile, width = tile[0], tile_columns(table.shape[0], chunks, tile[1])
    work = at_least_fp32(hidden.dtype)
    operands = _operand_dtype(precision, work)
    # Once, not per token tile: every tile multiplies the same rounded table,
    # and a conversion inside the loop reads the fp32 table once per tile.
    table = table.astype(operands)
    from dew.nn.kernels import linear_ce

    # Its selector reads the operands' dtype and the head's form (`_head_form`: its terms beyond Rime's loss
    # refused under `terms`): an unsupported one keeps this program, or refuses a `linear_ce='rime'` pin (row
    # 20110). Predictions are its launch's (`best`: each row's first column at its maximum, as `_row_terms`
    # takes them).
    ran = linear_ce.fused_linear_ce(
        flat.astype(operands), table, labels, bias=columns.bias, precision=precision, best=predict,
        form=_head_form(excluded, softcap, temperature, columns, picked=picked))
    if ran is not None:
        loss, peak, mass, rests, *best = (value.reshape(targets.shape) for value in ran)
        return (loss, best[0] if predict else None, peak + jnp.log(mass)), (peak, mass, rests)

    def tokens(start, outputs, size):
        states = jax.lax.dynamic_slice_in_dim(flat, start, size).astype(operands)
        picked_targets = jax.lax.dynamic_slice_in_dim(labels, start, size)

        def vocabulary(first, carry, count):
            terms = _chunk_terms(
                states, jax.lax.dynamic_slice_in_dim(table, first, count),
                picked_targets, first, softcap, precision, predict, temperature, excluded,
                columns.sliced(first, count))
            peak = jnp.maximum(carry[1], terms.peak)
            merged = (carry[0] + terms.picked, peak,
                      rescaled(carry[1], carry[2], peak) + rescaled(terms.peak, terms.mass, peak),
                      rescaled(carry[1], carry[3], peak) + rescaled(terms.peak, terms.rest, peak))
            if terms.best is None or terms.column is None:
                return merged
            better = terms.best > carry[4]
            return (*merged, jnp.where(better, terms.best, carry[4]),
                    jnp.where(better, terms.column, carry[5]))

        initial = (jnp.zeros((size,), work), jnp.full((size,), -jnp.inf, work),
                   jnp.zeros((size,), work), jnp.zeros((size,), work))
        if predict:
            initial += (jnp.full((size,), -jnp.inf, work), jnp.zeros((size,), jnp.int32))
        target_logit, peak, mass, rests, *top = _over_tiles(initial, table.shape[0], width, vocabulary)
        total = peak + jnp.log(mass)
        loss = target_logit if picked else target_loss(peak, mass, target_logit)
        values = (loss, total, peak, mass, rests, *top[1:])
        return tuple(jax.lax.dynamic_update_slice_in_dim(out, value, start, axis=0)
                     for out, value in zip(outputs, values, strict=True))

    count = labels.shape[0]
    outputs = (jnp.zeros((count,), work),) * 5
    if predict:
        outputs += (jnp.zeros((count,), jnp.int32),)
    losses, log_z, peak, mass, rests, *predicted = (value.reshape(targets.shape) for value in
                                                    _over_tiles(outputs, count, token_tile, tokens))
    return (losses, predicted[0] if predict else None, log_z), (peak, mass, rests)


def _shared_partition(outputs, normalizer, group: tuple[str, ...]):
    """A head's outputs and its rows' maximum, sum of exponentials scaled to it and rest of the sum
    (`_row_terms`), those of the whole row where `group` names the axes the vocabulary is split over
    (`_vocabulary_split`): the shards' sums moved to the largest maximum and added, and log Z formed from
    them once. Each shard's softmax then takes its columns' shares, and the target's entry from the rest,
    against the whole row's maximum and sums, as the whole head's are. The first output must be the
    target's logit (`picked`), which another shard's columns do not move; the whole row's is the sum of
    the shards' (one holds it), and the loss is taken from it against the whole row's maximum and sum
    (`dew.nn.categorical.target_loss`), so neither term rounds at the logits' magnitude before the
    subtraction that cancels them, where log Z less the target did."""
    if not group:
        return outputs, normalizer
    first, best, log_z = outputs
    peak, mass, rests = normalizer
    # A row's terms are free of the shift its sums are taken against, so the largest maximum takes no
    # tangent, and each shard moves its sums to it by its own maximum's (`rescaled`).
    larger = jax.lax.pmax(jax.lax.stop_gradient(peak), group)
    mass = jax.lax.psum(rescaled(peak, mass, larger), group)
    rests = jax.lax.psum(rescaled(peak, rests, larger), group)
    loss = target_loss(larger, mass, jax.lax.psum(first, group))
    outputs = (loss.reshape(first.shape), best, (larger + jnp.log(mass)).reshape(log_z.shape))
    return outputs, (larger, mass, rests)


def _shared_cotangents(cotangents, group: tuple[str, ...]):
    """A head's output cotangents with the loss's and log Z's summed over `group`: the whole row's loss
    and log Z are every shard's outputs (`_shared_partition`), and each device's cotangent of them is
    that of its own tokens, which the shards' columns all move. The loss is log Z less the target's
    logit, so its cotangent reaches the target's logit negated and log Z's as it is, the softmax's
    shares and the target's one-hot each from its own term (`_softmax_cotangent`'s `picked`)."""
    if not group:
        return cotangents
    first, best, partition = cotangents
    loss = jax.lax.psum(first, group)
    return -loss, best, jax.lax.psum(partition, group) + loss


def _capped(raw, cap, columns: _Columns, temperature: float):
    """A tile's logits from its fp32 head product `raw`, through the per-column terms, the softcap and
    the temperature (`capped_logits`), and the pullback `_head_backward` takes their cotangent through:
    the one head calculus the bounded, whole and fused heads share, each a schedule over it. The cap's
    gradient sums the logits' shares of it, rounded once (`fp32_sum`), in the cap's own shape: the
    plain reduction its transpose is rounds as it goes, and over a whole head's logits sat 1.58 times
    as far from float64 as the tiled head's sums of its tiles' on a CPU without YNNPACK's fusions."""
    if cap is None:
        return jax.vjp(lambda raw, cap, terms: capped_logits(terms.logits(raw), cap, temperature), raw, cap,
                       columns)
    logits, pullback = jax.vjp(lambda raw, caps, terms: capped_logits(terms.logits(raw), caps, temperature),
                               raw, jnp.broadcast_to(jnp.asarray(cap, raw.dtype), raw.shape), columns)

    shape = jnp.shape(cap)
    lead = raw.ndim - len(shape)
    # The axes the cap broadcasts along: those it lacks, and those it holds once.
    axes = (*range(lead), *(lead + axis for axis, size in enumerate(shape) if size == 1))

    def pulled(cotangent):
        d_raw, d_caps, d_terms = pullback(cotangent)
        d_cap = fp32_sum(d_caps, axes).reshape(shape)
        return d_raw, d_cap.astype(jnp.asarray(cap).dtype), d_terms

    return logits, pulled


def _head_backward(pullback, cotangent, product_matrix, states, precision: jax.lax.PrecisionLike, work,
                   width: int | None = None):
    """A tile's gradients from its logits' `cotangent` (`_softmax_cotangent`): pulled back through the
    terms and the cap (`_capped`'s `pullback`) to the product's, rounded once as both backward products
    read it (`_logits_cotangent`), then the state gradient against `product_matrix` (over its column
    tiles of `width` where given, `_state_product`) and the head's against `states`, the forward's
    operands; and the cap's and the per-column terms' gradients. Returns `(d_states, d_matrix, d_cap,
    d_terms)`."""
    d_raw, d_cap, d_terms = pullback(cotangent)
    d_raw = _logits_cotangent(d_raw, precision)
    d_states = _state_product(d_raw, product_matrix, precision, work, width)
    d_matrix = float32_einsum('tv,td->vd', d_raw, states, precision=precision, preferred_element_type=work)
    return d_states, d_matrix, d_cap, d_terms


def _gather_axes(table: jax.Array, axes: tuple[tuple[str, ...], tuple[str, ...]]) -> jax.Array:
    """Gather a sharded vocabulary table over `(group, widths)` along axes 1 then 0."""
    group, widths = axes
    if widths:
        table = jax.lax.all_gather(table, widths, axis=1, tiled=True)
    if group:
        table = jax.lax.all_gather(table, group, axis=0, tiled=True)
    return table


def _scatter_axes(d_table: jax.Array, axes: tuple[tuple[str, ...], tuple[str, ...]]) -> jax.Array:
    """Reduce-scatter a full vocabulary gradient back to its `(group, widths)` shard."""
    group, widths = axes
    if group:
        d_table = jax.lax.psum_scatter(d_table, group, scatter_dimension=0, tiled=True)
    if widths:
        d_table = jax.lax.psum_scatter(d_table, widths, scatter_dimension=1, tiled=True)
    return d_table


def _gather_columns(columns, group: tuple[str, ...]):
    if not group:
        return columns
    return jax.tree.map(lambda terms: jax.lax.all_gather(terms, group, axis=0, tiled=True), columns)


class _TableGather(NamedTuple):
    """Single ordered table-movement plan for sharded LM heads (`chunked._distributed`, rows 18904, 19149):
    gathers along `steps` (`(axis, axes)` pairs, columns then vocabulary) in `narrow` dtype when given, and
    derives its reverse `scatter` directly as the reversed `psum_scatter` sequence."""

    steps: tuple[tuple[int, tuple[str, ...]], ...]
    narrow: jnp.dtype | None
    factors: tuple[int, int]

    @classmethod
    def of(cls, group: tuple[str, ...], widths: tuple[str, ...], mesh, *,
           narrow: jnp.dtype | None = None) -> "_TableGather":
        steps = tuple((axis, axes) for axis, axes in ((1, widths), (0, group)) if axes)
        factors = (math.prod(mesh.shape[a] for a in group), math.prod(mesh.shape[a] for a in widths))
        return cls(steps, narrow, factors)

    def full_shape(self, shard: jax.Array) -> tuple[int, int]:
        return shard.shape[0] * self.factors[0], shard.shape[1] * self.factors[1]

    def gather(self, shard: jax.Array) -> jax.Array:
        table = shard if self.narrow is None else shard.astype(self.narrow)
        for axis, axes in self.steps:
            table = jax.lax.all_gather(table, axes, axis=axis, tiled=True)
        return table

    def scatter(self, grad: jax.Array) -> jax.Array:
        for axis, axes in reversed(self.steps):
            grad = jax.lax.psum_scatter(grad, axes, scatter_dimension=axis, tiled=True)
        return grad


_NarrowGather = _TableGather


def _bounded_head(hidden, table, targets, excluded, chunks: int, tile: tuple[int, int], softcap,
                  precision: jax.lax.PrecisionLike, predict: bool, temperature: float, columns: _Columns,
                  picked: bool, group: tuple[str, ...], gather: _NarrowGather | None = None):
    """`_forward`'s outputs behind a backward that recomputes its logits a tile at a time
    (`_bounded_head_bwd`), a launch of the tiled forward itself (`bind`), whose forward mode and higher orders
    are JAX's of it."""
    statics = (chunks, tile, precision, predict, temperature, picked, group, gather)
    primal = functools.partial(_bounded_head_impl, *statics)
    return bind(Statement("test_the_lm_heads_hold_every_order_of_their_gradient", meaning=primal),
                Realization(primal, launch=True, primal=primal,
                            forward=functools.partial(_bounded_head_fwd, *statics),
                            pulled=functools.partial(_bounded_head_bwd, *statics)))(
        hidden, table, targets, excluded, softcap, columns)


def _bounded_head_impl(chunks: int, tile: tuple[int, int], precision: jax.lax.PrecisionLike, predict: bool,
                       temperature: float, picked: bool, group: tuple[str, ...],
                       gather: _NarrowGather | None, hidden, table, targets, excluded, softcap,
                       columns: _Columns):
    """`_forward`'s outputs, each row's partition the whole row's over `group` (`_shared_partition`)."""
    return _bounded_head_fwd(chunks, tile, precision, predict, temperature, picked, group, gather,
                             hidden, table, targets, excluded, softcap, columns)[0]


def _bounded_head_fwd(chunks, tile, precision, predict, temperature, picked, group,
                      gather: _NarrowGather | None, hidden, table, targets, excluded, softcap, columns):
    # What the backward reads beyond the operands is two numbers per token and a row's rest (plus the narrow
    # gathered table when `gather` streams BF16 directly without widening to FP32).
    active = table if gather is None else gather.gather(table)
    outputs, normalizer = _shared_partition(
        *_forward(hidden, active, targets, excluded, chunks, tile, softcap, precision, predict, temperature,
                  columns, picked), group)
    return outputs, (normalizer if gather is None else (normalizer, active))


def _accumulate_vocab_tile_bwd(
    v_first, gradients, *, stored: jax.Array, stored_dtype, table_live: bool,
    flat: jax.Array, labels: jax.Array, peaks: jax.Array, masses: jax.Array, rests: jax.Array,
    d_loss: jax.Array, d_partition: jax.Array, columns_tile: _Columns, columns_template: _Columns,
    softcap, precision: jax.lax.PrecisionLike, temperature: float, excluded, work, operands,
    count: int, token_tile: int, first_col: int | jax.Array = 0, picked: bool = False,
    fused: bool = False, weights: jax.Array | None = None,
    map_labels: Callable[[jax.Array], jax.Array] | None = None,
    extra_cotangent: Callable[
        [int | jax.Array, int, jax.Array, jax.Array, jax.Array], jax.Array] | None = None,
    beside: Callable[[int | jax.Array, int], "Hook"] | None = None,
    scatter_table: Callable[[jax.Array], jax.Array] | None = None,
    scatter_columns: Callable[[_Columns], _Columns] | None = None,
    write_table: Callable[[jax.Array, jax.Array, int | jax.Array], jax.Array] | None = None,
    write_columns: Callable[[_Columns, _Columns, int | jax.Array], _Columns] | None = None,
):
    """Shared vocabulary-tile backward accumulator for `_bounded_head_bwd` and `_distill_bwd`: where `fused`,
    each token tile's gradients through Rime's GEMMs (`linear_ce.head_tile_gradients`), the
    further cotangent of its logits a loss adds (`beside` of the tile's first token and its size: a
    distillation's forward KL) formed in the same epilogue; else through `extra_cotangent`, added to the
    cross entropy's over the logits recomputed in `work`."""
    d_states, d_table, d_cap, d_columns = gradients
    tile_vocab, features = stored.shape
    # Cast once per vocabulary tile rather than once per token tile, a bf16 head's held as bf16 (row 18904).
    matrix = stored.astype(operands)

    def tokens(start, carry, size):
        def active(inner):
            d_st, d_mat, d_c, d_tile = inner
            token_peak = jax.lax.dynamic_slice_in_dim(peaks, start, size)
            token_mass = jax.lax.dynamic_slice_in_dim(masses, start, size)
            token_rest = jax.lax.dynamic_slice_in_dim(rests, start, size)
            token_loss = jax.lax.dynamic_slice_in_dim(d_loss, start, size)
            token_partition = jax.lax.dynamic_slice_in_dim(d_partition, start, size)
            raw_labels = jax.lax.dynamic_slice_in_dim(labels, start, size)
            tile_labels = raw_labels if map_labels is None else map_labels(raw_labels)
            h_slice = jax.lax.dynamic_slice_in_dim(flat, start, size)
            if fused:
                from dew.nn.kernels import linear_ce

                states_tile, matrix_tile, bias_tile = linear_ce.head_tile_gradients(
                    h_slice.astype(operands), matrix, tile_labels - first_col,
                    token_peak, token_mass, token_rest, token_loss, token_partition, bias=columns_tile.bias,
                    beside=None if beside is None else beside(start, size), picked=picked)
                cap_tile, terms_tile = None, _Columns(None, bias_tile)
            else:
                logits, pullback = _capped(_tile_logits(h_slice.astype(operands), matrix, precision), softcap,
                                           columns_tile, temperature)
                cotangent = _softmax_cotangent(logits, first_col, excluded, token_peak, token_mass,
                                               token_rest, tile_labels, token_loss, token_partition, picked)
                if extra_cotangent is not None:
                    cotangent = cotangent + extra_cotangent(start, size, logits, token_peak, token_mass)
                states_tile, matrix_tile, cap_tile, terms_tile = _head_backward(
                    pullback, cotangent, matrix, h_slice.astype(operands), precision, work)
            d_tile = jax.tree.map(added_to, d_tile, terms_tile)
            prior = tuple(jax.lax.dynamic_slice_in_dim(form, start, size) for form in d_st)
            d_st = tuple(jax.lax.dynamic_update_slice_in_dim(form, added, start, axis=0)
                         for form, added in zip(d_st, added_to(prior, states_tile), strict=True))
            if d_c is not None and cap_tile is not None:
                d_c = added_to(d_c, cap_tile)
            return d_st, (None if d_mat is None else added_to(d_mat, matrix_tile)), d_c, d_tile

        if weights is None:
            return active(carry)
        weighed = jnp.any(jax.lax.dynamic_slice_in_dim(weights, start, size, axis=0) != 0)
        return jax.lax.cond(weighed, active, lambda inner: inner, carry)

    d_states, d_matrix, d_cap, d_tile = _over_tiles(
        (d_states,
         tuple(_token_sum((tile_vocab, features), work, count, token_tile)) if table_live else None,
         d_cap, jax.tree.map(lambda terms: _token_sum((tile_vocab,), work, count, token_tile),
                             columns_template)),
        count, token_tile, tokens)
    if d_table is not None and d_matrix is not None:
        table_part = running_total(d_matrix).astype(stored_dtype)
        if scatter_table is not None:
            table_part = scatter_table(table_part)
        d_table = (jax.lax.dynamic_update_slice_in_dim(d_table, table_part, v_first, axis=0)
                   if write_table is None else write_table(d_table, table_part, v_first))
    col_part = jax.tree.map(running_total, d_tile)
    if scatter_columns is not None:
        col_part = scatter_columns(col_part)
    d_columns = (jax.tree.map(
        lambda whole, part: jax.lax.dynamic_update_slice_in_dim(whole, part, v_first, 0),
        d_columns, col_part) if write_columns is None else write_columns(d_columns, col_part, v_first))
    return d_states, d_table, d_cap, d_columns


def _bounded_head_bwd(chunks, tile, precision, predict, temperature, picked, group,
                      gather: _NarrowGather | None, saved, operands, cotangents, live):
    """Pull the cotangents back through logits recomputed one tile at a time.

    The outer loop walks vocabulary tiles carrying `(d_states, d_table,
    d_cap, d_columns)`: the full-width state gradient, the head gradient
    stored tile by tile, the softcap's and the per-column terms'. The inner
    loop walks token tiles carrying `(d_states, d_matrix, d_cap, d_tile)`,
    where `d_matrix` and `d_tile` accumulate one vocabulary tile's head and
    per-column gradients in fp32 before they are stored, paired over many
    short token tiles (`_token_sum`).
    """
    del predict  # Argmax has no gradient.
    hidden, table, targets, excluded, softcap, columns = operands
    stored_dtype = table.dtype
    if gather is None:
        normalizer, active = saved, table
    else:
        normalizer, active = saved
    work = at_least_fp32(hidden.dtype)
    operands = _operand_dtype(precision, work)
    loss_cotangent, _, partition_cotangent = _shared_cotangents(cotangents, group)
    # The logits are recomputed from operands that hold the forward's values,
    # in the forward's column tiles, so they are the logits its normalizer
    # summed: XLA rounds a product of another width otherwise.
    token_tile, vocab_tile = tile[0], tile_columns(active.shape[0], chunks, tile[1])
    features = active.shape[1]
    flat = hidden.reshape(-1, features)
    labels = targets.reshape(-1)
    peaks, masses, rests = (value.reshape(-1) for value in normalizer)
    d_loss = loss_cotangent.reshape(-1)
    d_partition = partition_cotangent.reshape(-1)
    count = labels.shape[0]
    fused = _fused_gradients(flat, active, labels, operands, excluded, softcap, columns, precision,
                             temperature, picked)

    def vocabulary(first, gradients, width):
        return _accumulate_vocab_tile_bwd(
            first, gradients, stored=jax.lax.dynamic_slice_in_dim(active, first, width, axis=0),
            stored_dtype=stored_dtype, table_live=True, flat=flat, labels=labels,
            peaks=peaks, masses=masses, rests=rests, d_loss=d_loss, d_partition=d_partition,
            columns_tile=columns.sliced(first, width), columns_template=columns,
            softcap=softcap, precision=precision, temperature=temperature, excluded=excluded,
            work=work, operands=operands, count=count, token_tile=token_tile, first_col=first,
            picked=picked, fused=fused)

    d_states, d_table, d_cap, d_columns = _over_tiles(
        # The state gradient over the vocabulary tiles, as few additions as each product sums columns
        # unpaired (`_token_sum`), its forms carried apart.
        (tuple(_token_sum(flat.shape, work, active.shape[0], vocab_tile)),
         jnp.zeros(active.shape, stored_dtype),
         None if softcap is None else running_sum(jnp.shape(softcap), work),
         jax.tree.map(lambda terms: jnp.zeros(terms.shape, work), columns)),
        active.shape[0], vocab_tile, vocabulary)
    d_columns = jax.tree.map(lambda gradient, terms: gradient.astype(terms.dtype), d_columns, columns)
    d_states = running_total(d_states)
    d_cap = None if d_cap is None else running_total(d_cap).astype(jnp.asarray(softcap).dtype)
    d_states, (d_table, d_cap, d_columns) = with_gradients_formed(
        d_states.reshape(hidden.shape).astype(hidden.dtype), (d_table, d_cap, d_columns))
    if gather is not None:
        d_table = gather.scatter(d_table)
    return _live((d_states, d_table, zero_from_primal(targets), zero_from_primal(excluded), d_cap, d_columns),
                 live)


def _head_form(excluded, softcap, temperature, columns: _Columns, *, picked: bool = False):
    """The head's form as Rime's fused loss reads it (`linear_ce.HeadForm`): what it excludes, tempers,
    scales, biases and caps, and whether its rows' first term is their target's logit (`picked`,
    `_vocabulary_split`)."""
    from dew.nn.kernels import linear_ce

    return linear_ce.HeadForm(excluded=excluded is not None, tempered=temperature != 1.0,
                              scaled=columns.scale is not None, biased=columns.bias is not None,
                              capped=softcap is not None, picked=picked)


def _fused_gradients(states, table, labels, operands, excluded, softcap, columns: _Columns, precision,
                     temperature: float, picked: bool) -> bool:
    """Whether a head's gradients take the template's products a vocabulary tile at a time
    (`linear_ce.head_tile_gradients`, `_bounded_head_bwd`): wherever its fused loss takes it, asked of the
    head's form (`linear_ce.takes_head_gradients`, `_head_form`) and its column bias, which the products'
    epilogue adds, including vocabulary shards (`picked`, row 20044). Read once a call, as it traces."""
    from dew.nn.kernels import linear_ce

    form = _head_form(excluded, softcap, temperature, columns, picked=picked)
    return linear_ce.takes_head_gradients(states, table, labels, columns.bias, dtype=operands,
                                          precision=precision, form=form)


def _noted_template(hidden, table, targets, excluded, softcap, columns: _Columns, precision,
                    temperature: float, picked: bool) -> None:
    """Note, where a trace observes its heads (`templated_heads`), whether this head scored whole would take
    the template's gradients tiled (`_fused_gradients`, its tiled backward's own selector, on the operands
    it reads here): what a fit search starts the head at (`dew.training.memory.tiled_start`). Asked as the
    step's trace selects, which draws nothing: the loss's shape-only trace it is read off draws
    (`dew.training.trainer.Trainer._loss_shape`), where every selector takes its generic program."""
    if (held := _WHOLE_TEMPLATED.get()) is not None:
        operands = _operand_dtype(precision, at_least_fp32(hidden.dtype))
        with _cache.DRAWING(0):
            held.append(_fused_gradients(hidden.reshape(-1, table.shape[1]), table, targets.reshape(-1),
                                         operands, excluded, softcap, columns, precision, temperature,
                                         picked))


def _live(cotangents, live: tuple[int, ...]) -> tuple:
    """The cotangents of the operands' leaves at `live` alone, those a reverse pass differentiates, as a
    launch's own pullback returns them (`Realization.pulled`), a tuple as its higher order's are."""
    every = jax.tree.leaves(cotangents)
    return tuple(every[index] for index in live)


def _softmax_cotangent(logits, first, excluded, peaks, masses, rests, labels, d_first, d_partition,
                       picked: bool = False):
    """The cotangent of a row tile of logits whose first column is `first`:
    its share of the softmax times the loss's and the partition's
    cotangents, the target's entry taken from the rest of its row; with
    `picked`, where the first output is the target's logit, the share times
    the partition's alone, plus that output's at the target. The share is
    taken against the whole row's maximum and sum of exponentials scaled to
    it, so a tile needs no renormalisation, where dividing by an exponentiated
    log Z would carry log Z's rounding into every share. The cotangent over the
    sum is one number a row, so each column's exponential rounds once more, in
    its product with it, as autodiff of `jax.nn.logsumexp` takes it: a share
    divided out and then scaled rounds twice, which held 61 of a
    vocabulary-split head's 8192 gradient elements more than twice as far from
    float64 as that reference's over 52 orders of its columns, against 5.

    The loss's part of the target's entry is the categorical's label entry
    (`dew.nn.categorical.label_entry`) of the target's share and the rest of its
    row's, `rests` (the row's exponentials scaled to its maximum, the target's
    column left out): its share less one while the share is at most a half,
    else minus the rest, arXiv:2610.31642's eq. 7, which keeps it once the share
    rounds to 1. The partition's part is the target's own share, never 1 less
    the rest, which an unlikely target's share would cancel to 0. Without
    `picked` the entry is `d_partition * p_t + d_first * label_entry`; with it,
    `d_first + d_partition * p_t` taken as `(d_first + d_partition) * p_t -
    d_first * label_entry`, where the loss's cotangents `d_first =
    -d_partition` leave the label entry alone and the partition's alone leaves
    its share. A target outside the tile one-hots to zero rather than to a
    wrapped column. The target's entry is taken of its row's one exponential, not of the whole tile's."""
    exponentials = jnp.exp(_without(logits, first, excluded) - peaks[:, None])
    # A target at the excluded column scores a constant +inf, which no logit moves.
    selected = _without(jax.nn.one_hot(labels - first, logits.shape[-1], dtype=bool), first,
                        excluded, value=False)
    share, _ = logits_cotangent(exponentials, masses, rests, d_first, d_partition, picked=picked)
    at = jnp.clip(labels - first, 0, logits.shape[-1] - 1)[:, None]
    _, target = logits_cotangent(jnp.take_along_axis(exponentials, at, axis=-1), masses, rests, d_first,
                                 d_partition, picked=picked)
    return jnp.where(selected, target, share)


def _whole_head_terms(hidden, table, targets, excluded, softcap, precision, predict, temperature,
                      columns: _Columns, picked: bool):
    """The whole `[tokens, vocab]` product in at least fp32, each row's
    maximum, the sum of exponentials scaled to it and the rest of the row's
    sum scaled likewise (`_row_terms`), and what `_forward` returns of the
    logits: losses, the top-1 column (None unless `predict`), log Z. They come
    from the one launch that stores its bf16 logits as it takes its rows' terms
    of them (`linear_ce.head_terms`) where its selector takes the head's form
    (`_head_form`, row 20044), so the logits are
    written once and never read back whole for their terms (a reduction that
    took over half the product's time on an H100 at a 248320-word head)."""
    operands = _operand_dtype(precision, at_least_fp32(hidden.dtype))
    flat = hidden.reshape(-1, table.shape[1]).astype(operands)
    labels = targets.reshape(-1)
    # The whole logits under the whole head's name (`HEAD_SCOPE`), the product itself named too
    # (`WHOLE_LOGITS`): what a tiled head holds a tile of alone, where the table's cast, its per-token
    # results and its gradients are its own as much as this head's.
    table = table.astype(operands)
    from dew.nn.kernels import linear_ce

    with jax.named_scope(HEAD_SCOPE):
        stored = linear_ce.head_terms(
            flat, table, labels, best=predict, precision=precision,
            form=_head_form(excluded, softcap, temperature, columns, picked=picked))
    if stored is not None:
        loss, peak, mass, rest, first, held = stored
        with jax.named_scope(HEAD_SCOPE):
            raw = checkpoint_name(held, WHOLE_LOGITS)
        # The first column holding each row's maximum, as `_row_terms` predicts: the launch's own, which no
        # reduction reads the stored logits back for.
        best = None if first is None else first.reshape(targets.shape)
        return raw, (peak, mass, rest), (loss.reshape(targets.shape), best,
                                         (peak + jnp.log(mass)).reshape(targets.shape))
    with jax.named_scope(HEAD_SCOPE):
        raw = checkpoint_name(_whole_logits(flat, table, precision), WHOLE_LOGITS)
        logits = _without(capped_logits(columns.logits(widened(raw)), softcap, temperature), 0, excluded)
    first, log_z, top, normalizer = _row_terms(logits, predict, labels, picked=picked)
    best = None if top is None else top[1].reshape(targets.shape)
    return raw, normalizer, (first.reshape(targets.shape), best, log_z.reshape(targets.shape))


def _whole_head(hidden, table, targets, excluded, softcap, chunks: int, precision: jax.lax.PrecisionLike,
                predict: bool, temperature: float, columns: _Columns, picked: bool, group: tuple[str, ...],
                gather: _NarrowGather | None = None):
    """The whole head's outputs behind a backward that keeps its logits (`_whole_head_bwd`; a bf16 head's as
    bf16, `_whole_logits`), which a derivative's own forward forms whole; with nothing to differentiate, the
    tiled forward over one vocabulary tile, a token tile's logits at a time, so an evaluation or a scoring
    pass holds no whole logits, and a tangent is that tiled forward's (`linear_tangent`)."""
    statics = (chunks, precision, predict, temperature, picked, group, gather)
    primal = functools.partial(_whole_head_impl, *statics)
    # A rule of its own, not a launch (`bind`): a launch's span is kernel glue, which the algebra
    # rewrites as any math, where the whole head's backward keeps its bf16 logits' arithmetic as written
    # (`Protected`, `_whole_logits`).
    return contracted("test_the_lm_heads_hold_every_order_of_their_gradient")(
        linear_tangent(functools.partial(_whole_head_fwd, *statics),
                       functools.partial(_whole_head_bwd, *statics), primal, primal=primal,
                       kind=Protected()))(hidden, table, targets, excluded, softcap, columns)


def _whole_head_impl(chunks, precision, predict, temperature, picked, group,
                     gather: _NarrowGather | None, hidden, table, targets, excluded, softcap, columns):
    """The tiled forward over one vocabulary tile (`_bounded_head_impl`)."""
    active = table if gather is None else gather.gather(table)
    return _bounded_head_impl(chunks, (1024, active.shape[0]), precision, predict, temperature, picked,
                              group, None, hidden, active, targets, excluded, softcap, columns)


def _whole_head_fwd(chunks, precision, predict, temperature, picked, group,
                    gather: _NarrowGather | None, hidden, table, targets, excluded, softcap, columns):
    del chunks
    active = table if gather is None else gather.gather(table)
    raw, normalizer, outputs = _whole_head_terms(hidden, active, targets, excluded, softcap, precision,
                                                 predict, temperature, columns, picked)
    outputs, normalizer = _shared_partition(outputs, normalizer, group)
    # The product before the per-column terms and the cap is kept (a bf16 head's as bf16, `_whole_logits`),
    # so the backward multiplies nothing it did not have to: the state and head products alone.
    return outputs, ((raw, normalizer) if gather is None else (raw, normalizer, active))


def _whole_head_bwd(chunks, precision, predict, temperature, picked, group,
                    gather: _NarrowGather | None, saved, operands, cotangents):
    """The same gradient `_bounded_head_bwd` takes tile by tile, from the kept
    logits: the logits' cotangent as `_logits_cotangent` gives it to both
    products, the head's gradient accumulated in fp32 once, and an fp32 head's
    state gradient over the tiled head's column tiles (`_state_product`); the
    logits and their cotangent under the whole head's name (`HEAD_SCOPE`)."""
    del predict
    hidden, table, targets, excluded, softcap, columns = operands
    if gather is None:
        (raw, (peaks, masses, rests)), active = saved, table
    else:
        raw, (peaks, masses, rests), active = saved
    loss_cotangent, _, partition_cotangent = _shared_cotangents(cotangents, group)
    work = at_least_fp32(hidden.dtype)
    operands = _operand_dtype(precision, work)
    features = active.shape[1]
    flat, labels = hidden.reshape(-1, features), targets.reshape(-1)
    with jax.named_scope(HEAD_SCOPE):
        logits, pullback = _capped(widened(raw), softcap, columns, temperature)
        d_logits = _softmax_cotangent(logits, 0, excluded, peaks, masses, rests, labels,
                                      loss_cotangent.reshape(-1), partition_cotangent.reshape(-1), picked)
    width = None if precision in (BF16, WIDE_BF16) else tile_columns(
        active.shape[0], chunks, chunked_tile()[1])
    d_states, d_table, d_cap, d_columns = _head_backward(
        pullback, d_logits, active.astype(operands), flat.astype(operands), precision, work, width)
    grad_table = d_table.astype(table.dtype)
    d_states, (grad_table, d_cap, d_columns) = with_gradients_formed(
        d_states.reshape(hidden.shape).astype(hidden.dtype), (grad_table, d_cap, d_columns))
    if gather is not None:
        grad_table = gather.scatter(grad_table)
    return d_states, grad_table, zero_from_primal(targets), zero_from_primal(excluded), d_cap, d_columns


def _state_product(d_raw, table, precision, work, width: int | None) -> jax.Array:
    """The state gradient `d_raw @ table` over the vocabulary: one product, or with `width` the sum of
    its column tiles' products as the tiled head sums them (`running_sum`). On an A100 an fp32 whole
    head's one product over 2053 columns sat 1.47 to 1.50 times as far from float64 as the tiled
    head's, and its former 1024-column blocks, summed as a double-float pair, 2.0 times; its column
    tiles are those the tiled head walks by default (`chunked_tile`). A bf16 head keeps one product,
    as exact as the tiled head's."""
    if width is None or table.shape[0] <= width:
        return float32_einsum('tv,vd->td', d_raw, table, precision=precision, preferred_element_type=work)

    def columns(first, running, size):
        return added_to(running, float32_einsum(
            'tv,vd->td', jax.lax.dynamic_slice_in_dim(d_raw, first, size, axis=1),
            jax.lax.dynamic_slice_in_dim(table, first, size), precision=precision,
            preferred_element_type=work))

    return running_total(_over_tiles(tuple(_token_sum((d_raw.shape[0], table.shape[1]), work, table.shape[0],
                                                      width)), table.shape[0], width, columns))


def chunked_tile() -> tuple[int, int]:
    """The chunked head's `(tokens, columns)` tile, 4096 x 8192: fewer, larger tiles are faster for as long
    as their fp32 logits fit beside the step, and 4096 tokens beat 1024 on every GPU measured. On an H100,
    Qwen3-0.6B's head (vocabulary 151936, 1024 wide, 4096 tokens, bf16) took 13.4 ms forward and backward
    at 4096 x 8192 against 19.9 at 1024 x 8192 (16.5 at 2048, 13.4 at 8192), and Qwen3.5-4B's (248320, 2560
    wide, 24576 tokens) 282 against 350 ms (305 at 2048, 272 at 8192 for 0.26 GB more), 1.30 GB of
    temporaries (JS-headtile-h100-f5a0f8bef). On one A100, Qwen3-0.6B's took 48.7 ms at 4096 x 8192 and 60.2
    ms at 1024 x 8192, at 0.46 and 0.21 GiB of temporaries. On an RTX 4080, a whole training step at those
    widths (2 layers, bf16): at 4096 tokens 114.6 ms against 123.4 at 1024 x 8192, 119.7 at 2048 x 8192 and
    116.6 at 4096 x 4096; at 8192 tokens 219.1 against 228.3 (1024 x 8192), 227.8 (2048 x 16384) and 219.3
    (8192 x 4096) with less memory. The whole logits beat the 4096 x 8192 tile where they fit once the step
    compiles without XLA's Triton GEMM fusions (`GpuTarget.triton_gemm_fusions`): 53.5 against
    65.5 ms at 2048 tokens, 93.4 against 110.2 at 4096. With the fusions, exactly 4096 whole took 286.0 ms.
    No TPU is measured."""
    return 4096, 8192


def token_spec(shape: tuple[int, ...]) -> P:
    """How the loss splits `[batch, length, ...]` targets over the mesh in
    context: rows and positions where the rule table puts the hidden's, then
    over every other axis whose shards the tokens still divide into, the
    minor end of the rows first. A token's loss reads no other token, so
    splitting the tokens further only slices a replicated operand."""
    mesh = jax.sharding.get_abstract_mesh()
    names = ("activation_batch", "activation_length", *[None] * len(shape))[:len(shape)]
    spec = logical_spec(names, shape)
    entries = [list(mesh_axes(entry)) for entry in spec_partitions(spec, len(shape))]
    for axis in mesh.axis_names:
        if (mesh.shape[axis] == 1 or axis in mesh.manual_axes
                or any(axis in entry for entry in entries)):
            continue
        for size, entry in zip(shape[:2], entries, strict=False):
            if size % (math.prod(mesh.shape[name] for name in entry) * mesh.shape[axis]) == 0:
                entry.append(axis)
                break
    return P(*(entry[0] if len(entry) == 1 else tuple(entry) or None for entry in entries))


def chunked_cross_entropy(hidden, head: OutputTable, targets, chunks: int, *,
                          tile: tuple[int, int] | None = chunked_tile(),
                          predict: bool = True, temperature: float = 1.0,
                          excluded: int | None = None) -> Terms:
    """Per-token cross entropy of `head.logits(hidden)`, its top-1 column
    and its log partition, the head contracted in tiles.

    `hidden` is `[..., features]` states in any dtype, `head` the table in
    its stored dtype (each tile upcasts its own slice; the products are
    accumulated in fp32), `targets` the `[...]` int32 ids. Returns the
    per-token losses, the argmax prediction (None
    when `predict` is False, which skips the argmax: 0.77 ms of the head's
    8.0 on a TPU v6e) and the row's logsumexp (log Z, which PaLM's z-loss
    squares), all shaped like `targets`, each of the two float outputs carrying its own gradient. The
    caller owns the weighting and the mean, and with them the padding id.

    The backward keeps the head it was given. A `vocab_major` head is
    `[vocab, features]`, the way a tied embedding table is stored, and the
    value kept is the parameter itself; a `[features, vocab]` head is
    transposed here first, and what the backward keeps is that transposed
    array (`head_table` on the backbone hands out the stored orientation).

    The states pass the head's input quantizer first, and the product follows
    the head's compute dtype (the states' where it names none), forward and
    backward: bf16 compute at the default precision multiplies the head as
    bf16 and accumulates in fp32, and fp32 compute multiplies it as stored.
    The softmax, the logsumexp and the loss are fp32 either way, or the
    states' dtype where it is wider (a float64 reference's).

    The softcap is elementwise, so capping a tile and capping the row agree. `tile` is a `(tokens, columns)`
    block: both passes walk tokens in the first and columns in the second
    or a chunk, whichever is narrower, and the backward holds nothing
    wider, so it is the only knob on the backward's temporaries. On a CPU
    under Dew's wide arithmetic (`dew.nn.precision.WIDE_CPU_ARITHMETIC`, its
    test setting) the backward's running sums of the state and head gradients
    keep what each tile's addition drops (`dew.nn.precision.running_sum`),
    three times their bytes, so they round once as the whole head's products do.
    The default is the measured one (`chunked_tile`); a tile wider than the input is one
    tile. A `tile` of None keeps the whole logits for the backward (a bf16
    head's as bf16, its values bf16's) instead of recomputing them; which is
    faster depends on the workload and the compiler's options: on one A100,
    Qwen3-0.6B's head at 4096 tokens took 33.1 ms with the logits held, at
    4.6 GiB, against 60.2 ms tiled, where on
    an RTX 4080 at 4096 tokens under XLA's Triton GEMM fusions the whole step
    took 286.0 ms against 114.6 ms at a 4096 x 8192 tile (docs/performance.md;
    `LMObjective.head_tile`).
    `temperature` divides the capped logits (`OutputTable.logits`), which
    scores the draws of a sampler at that temperature. `excluded` is a
    column the distribution gives no mass, left out of the partition and the
    prediction in every tile: a masked diffusion model's mask token, which
    MDLM's SUBS parameterization never predicts. A target there scores +inf.
    At None, the default, the compiled program holds no trace of it.

    On a mesh every device scores its own tokens (`token_spec`): the token
    tiles are dynamic slices in a loop, which GSPMD would only compute on a
    replicated operand, so the split is a `shard_map`. Where the head's
    vocabulary is split over axes that split the tokens too, and the tokens
    of such a group take fewer bytes than the head, the head stays split
    (`_vocabulary_split`): each device scores every token of its group
    against its own columns, and only the tokens, their per-token terms and
    the tokens' gradient cross devices. Otherwise the head is gathered whole
    on each device, and its gradient is the one sum that crosses devices.
    """
    hidden, vocab_major = head.states(hidden), head.vocab_major
    columns = _Columns.of(head, at_least_fp32(hidden.dtype))
    features = head.matrix.shape[1 if vocab_major else 0]
    if hidden.shape[-1] != features:
        raise ValueError(
            f"hidden states are {hidden.shape[-1]} wide and the head is {features}")
    if hidden.shape[:-1] != targets.shape:
        raise ValueError(
            f"{targets.shape} targets for {hidden.shape[:-1]} hidden states")
    if tile is not None and (len(tile) != 2 or min(tile) < 1):
        raise ValueError(f"{tile} is not a positive (tokens, columns) tile")

    # A traced cap keeps `final_logit_softcap` differentiable; the head is
    # held vocabulary-major so a column tile is a row slice.
    cap = None if head.softcap is None else jnp.asarray(head.softcap, at_least_fp32(hidden.dtype))
    held = _read_table(head, hidden)
    product = _observed(_head_product(head, hidden))

    def scored(hidden, table, targets, excluded, cap, columns, *, picked: bool = False,
               group: tuple[str, ...] = (), gather: _NarrowGather | None = None):
        if tile is None:
            noted = table if gather is None else jax.ShapeDtypeStruct(gather.full_shape(table), gather.narrow)
            _noted_template(hidden, noted, targets, excluded, cap, columns, product, float(temperature),
                            picked)
            return _whole_head(hidden, table, targets, excluded, cap, chunks, product, predict,
                               float(temperature), columns, picked, group, gather=gather)
        return _bounded_head(hidden, table, targets, excluded, chunks, tile, cap, product,
                             predict, float(temperature), columns, picked, group, gather=gather)

    def column_logits(states, rows, cap, columns):
        """The capped logit of each state against its own row of the head,
        as the head's tiles score it."""
        operands = _operand_dtype(product, at_least_fp32(states.dtype))
        logits = jax.vmap(lambda state, row: _tile_logits(
            state[None].astype(operands), row[None], product)[0, 0])(states, rows)
        return capped_logits(columns.logits(logits), cap, temperature)

    left_out = None if excluded is None else jnp.asarray(excluded, jnp.int32)
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return scored(hidden, held.read, targets, left_out, cap, columns)
    return _sharded_head(mesh, hidden, held, targets, left_out, cap, columns, scored, column_logits,
                         predict=predict)


@dataclasses.dataclass(frozen=True)
class ProbabilityWeights:
    """Dynamic fine-tuning's weighting of each target's cross entropy (Wu et al., "On the Generalization of
    SFT", arXiv 2508.05629, eq. 7): `-sg(p) log p`, the target's probability held still, at least `floor`
    (`held`). Its target's true probability, whatever else a loss adds to its cross entropy (a z-loss, which
    it leaves unweighted). `normalized` divides a step's loss by its targets' weights summed in place of
    their count, `w / mean(w)` over the step's targets (`dew.objectives.base.Ratio`'s mass, pooled over its
    microbatches and devices), so its rate is the unweighted loss's; else by their count, as the paper's
    loss. A fused head weighs each token in the chunk that scores it (`fused_head_loss`), its gradient
    taken there; every other head's per-token losses carry it as their cotangent."""
    floor: float = 0.0
    normalized: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.floor <= 1.0:
            raise ValueError(f"a probability weight's floor is a probability, in [0, 1], not {self.floor}")

    def held(self, losses: jax.Array) -> jax.Array:
        """Each target's weight from its cross entropy `losses` (`-log p`): `max(sg(p), floor)`."""
        return jnp.maximum(jax.lax.stop_gradient(jnp.exp(-losses)), jnp.asarray(self.floor, losses.dtype))

    def weighed(self, weights: jax.Array, losses: jax.Array) -> jax.Array:
        """Each target's detached weight in the loss: `weights * max(sg(p), floor)`, at least float32."""
        width = at_least_fp32(jnp.result_type(weights.dtype, losses.dtype))
        return weights.astype(width) * self.held(losses.astype(width))

    def setting_record(self) -> dict[str, JSON]:
        """The weighting as an objective's training record states it (`Objective.training_record`), so a
        resume under another is refused as another computation."""
        return {"floor": self.floor, "normalized": self.normalized}


def _fused_terms(hidden, table, labels, weights, z_loss: float, cap, columns: _Columns, chunk: int,
                 precision: jax.lax.PrecisionLike, predict: bool, temperature: float, excluded,
                 gradients: bool, probability: ProbabilityWeights | None = None):
    """`fused_head_loss`'s per-token terms, a `chunk` of tokens at a time
    against the whole vocabulary, and with `gradients` the loss's gradients
    taken in the same chunk: the states', the head's (fp32 until every chunk
    is in) and the per-column terms'. A chunk the template's launch takes
    (`linear_ce.head_terms`, selected on the chunk's operands and the head's
    form, `_head_form`) holds its logits as that launch stores them, bf16, its
    rows' terms taken in the same launch, and its gradients formed from them by
    XLA's cotangent and products; with no gradients, the launch takes its rows'
    terms alone (`linear_ce.fused_linear_ce`, its bias too), storing no logits."""
    count, features = hidden.shape
    work = at_least_fp32(hidden.dtype)
    operands = _operand_dtype(precision, work)
    # Once, not per chunk: every chunk multiplies the same rounded table, a bf16 head's held as bf16, never
    # widened to fp32 beside it (row 18904).
    matrix = table.astype(operands)
    from dew.nn.kernels import linear_ce

    # Each chunk's launch is selected on its own operands and the head's form.
    form = _head_form(excluded, cap, temperature, columns)

    def tokens(start, carry, size):
        outputs, d_table, d_columns = carry
        sliced = jax.lax.dynamic_slice_in_dim(hidden, start, size)
        targets = jax.lax.dynamic_slice_in_dim(labels, start, size)
        given, stored = sliced.astype(operands), None
        if gradients:
            # The chunk's bf16 logits stored by the launch that takes its rows' terms of them, where one runs.
            stored = linear_ce.head_terms(given, matrix, targets, best=predict, precision=precision,
                                          form=form)
            ran = None if stored is None else stored[:5]
        else:
            found = linear_ce.fused_linear_ce(given, matrix, targets, bias=columns.bias, precision=precision,
                                              form=form, best=predict)
            ran = None if found is None else (*found[:4], found[4] if predict else None)
        if ran is not None:
            loss, peaks, masses, rests, first = ran
            log_z = peaks + jnp.log(masses)
            # The first column holding each row's maximum, as `_row_terms` predicts: the launch's own, which
            # no reduction reads the stored logits back for (beside the cotangent's, 2 ms of an H100's
            # 2048-token chunk of a 248320-word head).
            top = None if first is None else (peaks, first)
            backward = None
            if stored is not None:
                # Its cotangent formed once from the stored logits and read by XLA's products: a prologue
                # forming it in each product forms it again for every tile of the product's columns.
                logits, pullback = _capped(widened(stored[5]), None, columns, 1.0)
                backward = functools.partial(_chunk_gradients, logits, pullback, None, targets, matrix,
                                             sliced, operands, precision, work)
        else:
            logits, pullback = _capped(_tile_logits(sliced.astype(operands), matrix, precision), cap, columns,
                                       temperature)
            # One masked row for the partition and the target: a target at the excluded column scores
            # +inf, as the chunked heads score it, and its gradient moves no logit.
            loss, log_z, top, (peaks, masses, rests) = _row_terms(_without(logits, 0, excluded), predict,
                                                                  targets)
            backward = functools.partial(_chunk_gradients, logits, pullback, excluded, targets, matrix,
                                         sliced, operands, precision, work)
        values = [loss, log_z]
        if predict:
            assert top is not None
            values.append(top[1])
        if gradients:
            weight, *apart = (jax.lax.dynamic_slice_in_dim(each, start, size).astype(work)
                              for each in weights)
            # The z-loss's own weights where its loss gives them apart (`fused_head_loss`'s `z_weights`), the
            # cross entropy's but by no probability.
            z_weight = apart[0] if apart else weight
            if probability is not None:
                weight = weight * probability.held(loss.astype(work))
            z_cotangent = (jnp.where(z_weight != 0, 2 * z_loss * log_z * z_weight, 0) if z_loss
                           else jnp.zeros_like(weight))
            # A chunk with gradients holds its launch's stored logits, or its own (`backward` either way).
            assert backward is not None
            d_states, d_matrix, terms = backward(peaks, masses, rests, weight, z_cotangent)
            d_columns = jax.tree.map(added_to, d_columns, terms)
            values.append(d_states)
            # Summed over the token tiles as the bounded head sums them (`_token_sum`).
            d_table = added_to(d_table, d_matrix)
        outputs = tuple(jax.lax.dynamic_update_slice_in_dim(out, value, start, axis=0)
                        for out, value in zip(outputs, values, strict=True))
        return outputs, d_table, d_columns

    outputs = (jnp.zeros((count,), work),) * 2
    if predict:
        outputs += (jnp.zeros((count,), jnp.int32),)
    if gradients:
        outputs += (jnp.zeros((count, features), work),)
    d_table = _token_sum(table.shape, work, count, chunk) if gradients else None
    d_columns = (jax.tree.map(lambda terms: _token_sum(terms.shape, work, count, chunk), columns)
                 if gradients else None)
    outputs, d_table, d_columns = _over_tiles((outputs, d_table, d_columns), count, chunk, tokens)
    summed = None if d_columns is None else jax.tree.map(running_total, d_columns)
    return outputs, None if d_table is None else running_total(d_table), summed


def _chunk_gradients(logits, pullback, excluded, targets, matrix, states, operands, precision, work, peaks,
                     masses, rests, weight, z_cotangent):
    """A chunk's gradients from its logits on XLA: their cotangent (`_softmax_cotangent`) through the
    head's backward products (`_head_backward`), the states', the head's and the per-column terms'."""
    cotangent = _softmax_cotangent(logits, 0, excluded, peaks, masses, rests, targets, weight, z_cotangent)
    d_states, d_matrix, _, terms = _head_backward(pullback, cotangent, matrix, states.astype(operands),
                                                  precision, work)
    return d_states, d_matrix, terms


def _fused_total(losses, log_z, weights: tuple[jax.Array, ...], z_loss: float,
                 probability: ProbabilityWeights | None = None):
    """The weighted sum of the losses and the z-loss, summed as `Objective.row_mean` sums: the losses'
    weights, each by its probability where it weighs them (`ProbabilityWeights`), and, where given apart,
    the z-loss's (`fused_head_loss`'s `z_weights`), the losses' own by no probability."""
    weight, *apart = weights
    if probability is not None:
        apart, weight = apart or [weight], probability.weighed(weight, losses)
    active = weight != 0
    kept_losses = jnp.where(active, losses, 0)
    if not apart:
        terms = (kept_losses + z_loss * jnp.square(jnp.where(active, log_z, 0)) if z_loss else kept_losses)
        return weighted_total(terms, weight, 0)[0]
    (z_weight,) = apart
    total = weighted_total(kept_losses, weight, 0)[0]
    return total + z_loss * weighted_total(jnp.square(jnp.where(z_weight != 0, log_z, 0)), z_weight, 0)[0]


def _fused(hidden, table, labels, weights, columns, z_loss: float, cap, chunk: int,
           precision: jax.lax.PrecisionLike, predict: bool, temperature: float, excluded: int | None,
           probability: ProbabilityWeights | None, gather: _NarrowGather | None = None):
    """The weighted sum and each token's terms (`_fused_terms`), the sum's gradients taken in the forward
    and scaled by its cotangent in reverse (`_fused_bwd`), a launch (`bind`) whose forward mode and higher
    orders are JAX's of the sum with the weights and the per-token terms carrying no derivative, as in
    reverse (`_fused_moved`)."""
    statics = (z_loss, cap, chunk, precision, predict, temperature, excluded, probability, gather)
    fused = functools.partial(_fused_impl, *statics)
    return bind(Statement("test_the_lm_heads_hold_every_order_of_their_gradient",
                          meaning=functools.partial(_fused_moved, *statics)),
                Realization(fused, launch=True, primal=fused, forward=functools.partial(_fused_fwd, *statics),
                            pulled=functools.partial(_fused_bwd, *statics)))(
        hidden, table, labels, weights, columns)


def _fused_impl(z_loss, cap, chunk, precision, predict, temperature, excluded, probability,
                gather: _NarrowGather | None, hidden, table, labels, weights, columns):
    active = table if gather is None else gather.gather(table)
    (losses, log_z, *predicted), _, _ = _fused_terms(
        hidden, active, labels, weights, z_loss, cap, columns, chunk, precision, predict, temperature,
        excluded, gradients=False)
    return (_fused_total(losses, log_z, weights, z_loss, probability),
            (losses, predicted[0] if predict else None, log_z))


def _fused_moved(z_loss, cap, chunk, precision, predict, temperature, excluded, probability,
                 gather: _NarrowGather | None, hidden, table, labels, weights, columns):
    """`_fused_impl` with what its backward gives no gradient held still: the weights, and each token's
    terms beside the sum."""
    full = table if gather is None else gather.gather(table)
    total, terms = _fused_impl(z_loss, cap, chunk, precision, predict, temperature, excluded, probability,
                               None, hidden, full, labels, jax.lax.stop_gradient(weights), columns)
    return total, jax.lax.stop_gradient(terms)


def _fused_fwd(z_loss, cap, chunk, precision, predict, temperature, excluded, probability,
               gather: _NarrowGather | None, hidden, table, labels, weights, columns):
    active = table if gather is None else gather.gather(table)
    (losses, log_z, *rest), d_table, d_columns = _fused_terms(
        hidden, active, labels, weights, z_loss, cap, columns, chunk, precision, predict, temperature,
        excluded, gradients=True, probability=probability)
    predicted, d_states = (rest[0], rest[1]) if predict else (None, rest[0])
    total = _fused_total(losses, log_z, weights, z_loss, probability)
    return (total, (losses, predicted, log_z)), (d_states, d_table, d_columns)


def _fused_bwd(z_loss, cap, chunk, precision, predict, temperature, excluded, probability,
               gather: _NarrowGather | None, saved, operands, cotangents, live):
    """The gradients the forward took, times the total's cotangent; the
    per-token outputs carry none."""
    d_states, d_table, d_columns = saved
    hidden, table, labels, weights, _ = operands
    scale = cotangents[0]
    grad_table = (scale * d_table).astype(table.dtype)
    d_states, (grad_table, d_columns) = with_gradients_formed(
        (scale * d_states).astype(hidden.dtype),
        (grad_table, jax.tree.map(lambda gradient: scale * gradient, d_columns)))
    if gather is not None:
        grad_table = gather.scatter(grad_table)
    return _live((d_states, grad_table, zero_from_primal(labels), zero_from_primal(weights), d_columns), live)


FUSED_LOGIT_BYTES = 2 << 30
"""The fp32 logits one chunk of `fused_head_loss` holds, when no tile asks
for fewer tokens: the most tokens, a power of two, whose logits fit. On an
A100 and an H100, at Qwen3.5-0.8B's head (1024 wide, vocabulary 248320,
12288 tokens, bf16) 2048 tokens a chunk took 123.9 and 49.6 ms against
1024's 129.3 and 56.3 and 4096's 126.3, and at the 8B's (4096 wide,
128256, 4096 tokens) the one chunk this allows took 58.1 ms on the A100
against 2048's 70.8."""


def fused_tokens(tokens: int, vocab: int, tile: tuple[int, int] | None = None) -> int:
    """`fused_head_loss`'s chunk: `FUSED_LOGIT_BYTES` of fp32 logits, at most
    `tile`'s tokens and every token."""
    fitting = 1 << max(FUSED_LOGIT_BYTES // (4 * vocab), 1).bit_length() - 1
    return min(tokens, fitting, tokens if tile is None else tile[0])


def fused_head_loss(hidden, head: OutputTable, targets, weights, *, z_loss: float = 0.0,
                    z_weights: jax.Array | None = None, tile: tuple[int, int] | None = None,
                    predict: bool = True, temperature: float = 1.0, excluded: int | None = None,
                    probability: ProbabilityWeights | None = None) -> tuple[jax.Array, Terms]:
    """The weighted sum of `head.logits(hidden)`'s cross entropies at
    `targets` and PaLM's z-loss, sum of w (ce + z_loss log Z^2), with each
    token's loss, top-1 column (None unless `predict`) and log Z beside it.
    `z_weights` weigh the z-loss's terms apart from the cross entropy's, sum of
    w ce + z_loss sum of v log Z^2 (`[...]` like `targets`, no gradient): a
    loss that scales one head's cross entropy by a share its z-loss takes whole
    (the final exit of a looped decoder whose loss weighs its passes); the
    cross entropy's `weights` where None.

    Only the sum carries a gradient, and its gradient is taken in the forward
    pass, Liger's fused linear cross entropy: a chunk of tokens
    (`fused_tokens`, `tile`'s tokens at most) scores the whole vocabulary,
    then pulls its softmax back through the head at once, three products a
    chunk and no logits recomputed or held beyond the chunk. The backward
    scales those gradients by the sum's cotangent. The sum is a loss's
    numerator (`Ratio.total`), with no 1/sum(w) in it, so microbatches pool
    by mass; `weights` (`[...]` like `targets`) are known in the forward and
    carry no gradient. The products, the softmax and the rounding are
    `chunked_cross_entropy`'s whole head's, the states through the head's
    input quantizer; the softcap is the head's own, a constant. Under
    `jax.checkpoint` the forward and its gradients run again with the rest
    of the scope, so a step keeps the head outside its rematerialized
    blocks, as `LMObjective`'s does. On a mesh every device sums its own
    tokens against the head gathered whole, the sums added after, and the
    head's gradient leaves reduce-scattered (`_sharded_head`). `excluded` is
    a column the softmax gives no mass, as in `chunked_cross_entropy`.
    `probability` weighs each token's cross entropy by its own probability
    held still (`ProbabilityWeights`) in the chunk that scores it, its
    z-loss by `weights` alone.
    """
    weighing = (weights,) if z_weights is None else (weights, z_weights)
    if hidden.shape[:-1] != targets.shape or any(each.shape != targets.shape for each in weighing):
        raise ValueError(f"{hidden.shape[:-1]} states, {targets.shape} targets and "
                         f"{[each.shape for each in weighing]} weights")
    states = head.states(hidden)
    precision = _observed(_head_product(head, states))
    held = _read_table(head, states)
    columns = _Columns.of(head, at_least_fp32(states.dtype))
    statics = (float(z_loss), head.softcap)

    def summed(hidden, table, targets, excluded, cap, columns, *, gather: _NarrowGather | None = None):
        del excluded, cap  # Static here, closed over below.
        labels, *weighed = targets
        vocab_rows = table.shape[0] if gather is None else gather.full_shape(table)[0]
        chunk = fused_tokens(labels.size, vocab_rows, tile)
        total, (losses, predicted, log_z) = _fused(
            hidden.reshape(-1, hidden.shape[-1]), table, labels.reshape(-1),
            tuple(jax.lax.stop_gradient(each.reshape(-1)) for each in weighed), columns, *statics, chunk,
            precision, predict, float(temperature), None if excluded_column is None else int(excluded_column),
            probability, gather=gather)
        shaped = None if predicted is None else predicted.reshape(labels.shape)
        return total, (losses.reshape(labels.shape), shaped, log_z.reshape(labels.shape))

    excluded_column = excluded
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return summed(states, held.read, (targets, *weighing), None, None, columns)
    shares, terms = _sharded_head(mesh, states, held, (targets, *weighing), None, None, columns, summed,
                                  None, predict=predict)
    return jnp.sum(shares), terms


def head_cross_entropy(model, variables, read, targets, chunks: int, *, tile: tuple[int, int] | None,
                       predict: bool = True, temperature: float = 1.0, excluded: int | None = None) -> Terms:
    """The cross entropy of what `final_read` gave, `read`, against `targets`.

    Final states are scored through `model`'s head over `variables`
    (`chunked_cross_entropy`) in `tile`, the head policy's (`dew.objectives.lm.head`; None keeps the
    whole logits): the matrix `AffineHead.output_table` gives,
    its scale, bias, softcap and precision included. Where no matrix alone is the
    head (a prediction head past the final states, an adapter's factors on
    it), the model's exact logits (`LogitsFromHidden`), and the logits a
    model gives from its tokens, are scored whole: that holds the fp32
    `[..., vocab]` logits for the backward pass, a vocabulary-sized row per
    token, which the tiled head never does.
    """
    table = head_table(model, variables) if reads_states(model) else None
    if table is not None:
        return chunked_cross_entropy(read, table, targets, chunks, tile=tile, predict=predict,
                                     temperature=temperature, excluded=excluded)
    _observed(None)
    return logits_cross_entropy(model_logits(model, variables, read), targets,
                                predict=predict, temperature=temperature, excluded=excluded)


def logits_cross_entropy(logits, targets, *, predict: bool = True, temperature: float = 1.0,
                         excluded: int | None = None):
    """`chunked_cross_entropy`'s per-token losses, top-1 columns and log
    partitions, of whole `[..., vocab]` logits, in fp32 or wider (a float64
    reference's), as the tiled head sums, and over `temperature`, with column
    `excluded` given no mass. Its derivative is the categorical's own
    (`dew.nn.categorical.label_terms`), the tiled head's rule."""
    logits = _without(widened(logits) / temperature, 0,
                      None if excluded is None else jnp.asarray(excluded, jnp.int32))
    losses, log_z = label_terms(logits, targets)
    return losses, jnp.argmax(logits, axis=-1) if predict else None, log_z


class Distilled(NamedTuple):
    """A frozen teacher's reading beside a student's own terms, its head and the student's scored in one pass
    (`head_distillation`): the teacher's per-position cross entropy, each position's `KL(q || p)` at the
    distillation's temperature, where the teacher's scores are finite, and an optional detached per-token
    cross-entropy gate."""

    reference_losses: jax.Array
    divergence: jax.Array
    finite: jax.Array
    gate: jax.Array | None = None


HeadRead = Callable[[jax.Array, jax.Array, jax.Array, bool], tuple[Terms, Distilled]]
"""A student's head scored by its caller (`dew.objectives.base.Objective.predict`'s `terms`): from the final
states, the targets, their weights and whether the top-1 column is asked, each target's `Terms`, with the
teacher's reading beside them (`Distilled`)."""


class _Table(NamedTuple):
    """A head's table vocabulary-major, as its products over a device's states read it (`_read_table`):
    `read`, through the step's compute copy where they round it to bf16 (`OutputTable.product_matrix`),
    what they take where nothing gathers it; `stored`, the scored matrix as stored, and `narrow`, the dtype
    they read it in where that is narrower, which a mesh's head gathers as `read`'s bits, its cotangent
    pulled back to `stored` at `stored`'s width, each rank's summed with the others' unrounded
    (`_sharded_head`, `dew.nn.sharding.narrowly`)."""

    read: jax.Array
    stored: jax.Array
    narrow: jnp.dtype | None


def _read_table(head: OutputTable, states: jax.Array) -> _Table:
    """`head`'s table as its products over `states` read it (`_Table`): every head's one read of its table
    (row 17397: a distillation read the stored fp32 matrix past the narrow read and gathered it whole; its
    review: the narrow read gathered, its ranks' cotangents rounded before they met), gathered in the dtype
    its product takes its operands in (`_operand_dtype`), an untied fp32 table's under the bf16 algorithm
    bf16 (row 17558: it read no narrow copy, and was gathered in fp32, twice the bytes its product reads)."""
    # A table held as its rows' codes decoded once for both reads (`OutputTable.decoded`).
    head = head.decoded()
    read, stored = head.product_matrix(states), head.scored_matrix()
    gathered = jnp.dtype(_operand_dtype(_head_product(head, states), read.dtype))
    narrow = gathered if narrower(gathered, stored.dtype) else None
    if not head.vocab_major:
        read, stored = read.T, stored.T
    return _Table(read, stored, narrow)


def head_distillation(hidden, head: OutputTable, targets, weights, reference, reference_head: OutputTable,
                      kept, temperature, *, tile: tuple[int, int], predict: bool,
                      excluded: int | None = None, gate: TokenGate = "none") -> tuple[Terms, Distilled]:
    """Both heads read in one vocab-tiled pass (`_tiled_distillation`): the student's per-token `Terms` of
    `targets` from `head`'s logits of its final states `hidden`, as `chunked_cross_entropy` takes them (the
    top-1 column only where `predict` asks), and `Distilled`: the frozen teacher's cross entropy from
    `reference_head`'s logits of `reference` (which take no gradient), and each position's `KL(q || p)`, `p`
    and `q` the student's and the teacher's categoricals over `temperature` (a scalar or `[B, S]`), where
    `kept` (the teacher's states finite before its head) holds and the teacher's logits are all finite too,
    the teacher's logits 0 at a position it leaves out, whose terms are so finite (row 10984). A column
    `excluded` takes no mass on either side.

    Each side's head is applied once per vocabulary tile (`tile = (token_tile, vocab_tile)`), so neither
    model's `[B, S, vocab]` logits are held, saving only compact per-token normalizers for the fused CE+KL
    backward. A position slice whose `weights` are all 0 scores nothing, its terms 0. On a mesh each device
    scores its own tokens against both tables gathered whole before the tiles, the head's gradient
    reduce-scattered (`_sharded_head`)."""
    hidden, reference = head.states(hidden), jax.lax.stop_gradient(reference_head.states(reference))
    if hidden.shape[:-1] != targets.shape or reference.shape[:-1] != targets.shape:
        raise ValueError(f"{hidden.shape[:-1]} and {reference.shape[:-1]} states for {targets.shape} targets")
    held, reference_read = _read_table(head, hidden), _read_table(reference_head, reference)
    # The frozen reference's table in the dtype its product reads it in, before a mesh's map gathers it: it
    # takes no gradient, so no adjoint reads it wider (row 17558's review: an untied fp32 teacher gathered
    # fp32 to be read in bf16).
    other = (reference_read.read if reference_read.narrow is None
             else reference_read.read.astype(reference_read.narrow))
    if held.read.shape[0] != other.shape[0]:
        raise ValueError(f"the KL compares two distributions column by column, and the head scores "
                         f"{held.read.shape[0]} ids where the reference's scores {other.shape[0]}")
    work = at_least_fp32(hidden.dtype)
    products = _head_product(head, hidden), _head_product(reference_head, reference)
    cap = None if head.softcap is None else jnp.asarray(head.softcap, work)
    unit_temp = isinstance(temperature, (int, float)) and float(temperature) == 1.0
    # The temperature at its own width, at least fp32: a float64 one under x64 kept whole, as the whole
    # logits' KL divides by it (row 10978's review: one cast to fp32 states turned 1e-50 into 0). A scalar
    # one goes into a mesh's map whole and is spread over each device's own tokens there (row 17396).
    temperature = widened(temperature)

    def scored(hidden, table, read, excluded, cap, columns, reference_table, *,
               table_axes=((), ()), ref_axes=((), ()), vocab_group=(), vocab_group_size: int = 1,
               table_group_size: int = 1, ref_group_size: int = 1):
        from ._distill_tiled import _tiled_distillation

        targets, weights, kept, temperatures, reference = read
        temperatures = jnp.broadcast_to(temperatures, targets.shape)
        mapped = _tiled_distillation(
            hidden, table, targets, weights, kept, temperatures, reference, excluded, cap,
            columns, reference_table[0], reference_table[1], tile=tile, products=products,
            ref_cap=reference_head.softcap, predict=predict, gate=gate, unit_temp=unit_temp,
            table_axes=table_axes, ref_axes=ref_axes, vocab_group=vocab_group,
            vocab_group_size=vocab_group_size, table_group_size=table_group_size,
            ref_group_size=ref_group_size)
        losses, top, log_z, *rest = mapped
        return (losses, top if predict else None, log_z, *rest)

    columns = _Columns.of(head, work)
    reference_table = (jax.lax.stop_gradient(other),
                       jax.lax.stop_gradient(_Columns.of(reference_head, at_least_fp32(reference.dtype))))
    read = (targets, weights, kept, temperature, reference)
    left_out = None if excluded is None else jnp.asarray(excluded, jnp.int32)
    extra_outputs = 3 if gate == "none" else 4
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        outputs = scored(hidden, held.read, read, left_out, cap, columns, reference_table)
    else:
        outputs = _sharded_head(mesh, hidden, held, read, left_out, cap, columns, scored, None,
                                predict=predict, reference=reference_table, reference_outputs=extra_outputs)
    if gate == "none":
        losses, top, log_z, taught, divergence, finite = outputs
        assert (losses is not None and log_z is not None and taught is not None
                and divergence is not None and finite is not None)
        return (losses, top, log_z), Distilled(taught, divergence, finite)
    losses, top, log_z, taught, divergence, gated, finite = outputs
    assert (losses is not None and log_z is not None and taught is not None
            and divergence is not None and gated is not None and finite is not None)
    return (losses, top, log_z), Distilled(taught, divergence, finite, gated)


@overload
def _sharded_head(mesh, hidden, held: _Table, targets, excluded, cap, columns, head,
                  column_logits: Callable, *, predict: bool) -> Terms: ...


@overload
def _sharded_head(mesh, hidden, held: _Table, targets, excluded, cap, columns, head, column_logits: None, *,
                  predict: bool, reference: None = None) -> tuple[jax.Array, Terms]: ...


@overload
def _sharded_head(mesh, hidden, held: _Table, targets, excluded, cap, columns, head, column_logits: None, *,
                  predict: bool, reference: tuple[jax.Array, _Columns],
                  reference_outputs: int = 3) -> tuple[jax.Array | None, ...]: ...


def _sharded_head(mesh, hidden, held: _Table, targets, excluded, cap, columns, head, column_logits, *,
                  predict: bool, reference: tuple[jax.Array, _Columns] | None = None,
                  reference_outputs: int = 3):
    """`head` on a mesh: each device scores its own tokens in a `shard_map`,
    against the head's own columns where they stay split (`_vocabulary_split`)
    or the head gathered whole (`chunked_cross_entropy`). A `head` with no
    `column_logits` returns a sum over its tokens before their outputs
    (`fused_head_loss`), each device's share of it out along the token axes,
    and gathers the head whole. `targets` may be a tuple of arrays whose leading `[batch, length]`
    dimensions are alike, split alike. A `reference`, a second head's vocabulary-major table and its
    per-column terms (`head_distillation`'s), is gathered whole as the head is, `head` takes it last and
    returns the student's terms and the teacher's reading per token. The head's table (`held`) is read as
    its products read it where nothing gathers it, and gathered from its stored shards in the dtype they
    read it in, its gradient summed over the ranks at the stored width (`_Table`, `narrowly`)."""
    sums = column_logits is None and reference is None
    table = held.read
    operands = (hidden, table, targets, excluded, cap, columns, *(() if reference is None else (reference,)))
    spec = token_spec(jax.tree.leaves(targets)[0].shape)
    # Each of `targets` split as the tokens are, but a scalar one (a distillation's temperature), whole.
    read = jax.tree.map(lambda each: spec if jnp.ndim(each) else P(), targets)
    axes = spec_axes(spec)
    if not axes:
        return head(*operands)
    # The head arrives in its own shards on the token axes and is gathered
    # whole inside, so its gradient leaves reduce-scattered onto them rather
    # than summed whole. Unchecked, the transpose sums the cotangents of
    # what reaches every token shard alike, the head over the axes that do
    # not split it and the cap, over the shards; checked, the tile loops'
    # carries, which start from constants, would have to be told they vary.
    def split_by(table) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The token axes that split a table's vocabulary and its features (a spec drops its trailing
        unsplit dimensions; both of the table's count), matching `Layout`'s `state_spec` over `EXPERT_AXIS`
        and `SEQUENCE_AXIS` as well as `FSDP_AXIS`."""
        from dew.distributed.placement import state_spec

        entries = state_spec(lambda m: logical_spec(("vocab", "embed"), table.shape, mesh=m), mesh)
        group, widths = (tuple(axis for axis in mesh_axes(entry) if axis in axes)
                         for entry in spec_partitions(entries, 2))
        return group, widths

    def whole(table, columns, kept: tuple[tuple[str, ...], tuple[str, ...]], narrow=None):
        """A table and its per-column terms gathered over the token axes that split them via the shared
        ordered `_TableGather` movement plan, the table's bits in `narrow` where given (`narrowly`)."""
        group, widths = kept
        plan = _TableGather.of(group, widths, mesh)
        return narrowly(plan.gather, table, narrow), _gather_columns(columns, group)

    group, widths = split_by(table)
    other = None if reference is None else split_by(reference[0])
    size = math.prod(mesh.shape[axis] for axis in group)
    token_shards = math.prod(mesh.shape[axis] for axis in axes)
    state_bytes = hidden.size * hidden.dtype.itemsize
    if reference is not None:
        ref_states = targets[4]
        state_bytes += ref_states.size * ref_states.dtype.itemsize
    s_bytes = table.dtype.itemsize if held.narrow is None else jnp.dtype(held.narrow).itemsize
    ref_bytes = 0 if reference is None else reference[0].size * reference[0].dtype.itemsize
    table_bytes = table.size * s_bytes + ref_bytes
    can_split = not sums and bool(group) and (other is None or other[0] == group)
    split = can_split and (state_bytes // token_shards * size < table_bytes)
    moved = widths if split else (*widths, *group)
    table, narrow = (held.stored, held.narrow) if moved else (table, None)
    if moved:
        operands = (hidden, table, *operands[2:])
    narrow_gather = (
        _TableGather.of(group, widths, mesh, narrow=jnp.dtype(narrow))
        if (not split and reference is None and narrow is not None
            and narrower(jnp.dtype(narrow), table.dtype) and (group or widths))
        else None)

    def local(hidden, table, targets, excluded, cap, columns, *gathered):
        if other is not None:
            (reference_table, reference_columns), = gathered
            if split:
                return head(hidden, table, targets, excluded, cap, columns,
                            (reference_table, reference_columns),
                            table_axes=((), widths), ref_axes=((), other[1]),
                            vocab_group=group, vocab_group_size=size)
            ref_size = math.prod(mesh.shape[axis] for axis in other[0])
            return head(hidden, table, targets, excluded, cap, columns,
                        (reference_table, reference_columns),
                        table_axes=(group, widths), ref_axes=other,
                        table_group_size=size, ref_group_size=ref_size)
        if split:
            return _vocabulary_split(hidden, whole(table, None, ((), widths), narrow)[0], targets, excluded,
                                     cap, columns, group, head, column_logits)
        if narrow_gather is not None:
            got = head(hidden, table, targets, excluded, cap, _gather_columns(columns, group),
                       gather=narrow_gather)
            return (got[0].reshape(1), got[1]) if sums else got
        table, columns = whole(table, columns, (group, widths), narrow)
        got = head(hidden, table, targets, excluded, cap, columns)
        return (got[0].reshape(1), got[1]) if sums else got

    # Hold every axis manual (CPU AllReducePromotion aborts on sharding-constrained reducers).
    alone = tuple(axis for axis in mesh.axis_names if mesh.shape[axis] == 1 and axis not in mesh.manual_axes)

    def naming(entry):
        return (*mesh_axes(entry), *alone) or None

    def placed(table, columns):
        vocabulary, features = (entry or None for entry in split_by(table))
        return P(naming(vocabulary), features), jax.tree.map(lambda _: P(naming(vocabulary)), columns)

    outputs = (spec, spec if predict else None, spec,
               *((spec,) * reference_outputs if reference is not None else ()))
    inputs = (P(naming(spec[0]), *spec[1:], None), placed(table, columns)[0], read, P(), P(),
              placed(table, columns)[1], *(() if reference is None else (placed(*reference),)))
    returned = (P(tuple(sorted(axes)) + alone), outputs) if sums else outputs
    return manual_map(local, inputs, returned)(*operands)


def _vocabulary_split(hidden, table, targets, excluded, cap, columns, group: tuple[str, ...],
                       head, column_logits):
    """`head` inside a `shard_map` over a vocabulary split `group` ways: every
    token of the group against this device's rows of the head, the per-token
    terms combined over the group, and this device's own tokens returned.

    Megatron-LM's parallel cross entropy (Shoeybi et al., 2019). The log
    partition is formed once from the shards' maxima and sums of
    exponentials, combined in the head (`_shared_partition`), so each
    shard's softmax shares round against the whole row's as the whole
    head's do, where a logsumexp of the shards' own log partitions gave
    every column of a shard the rounding of that shard's share of the row.
    The loss is taken in the head from the target's logit, the sum of
    theirs (one shard holds it), against the row's maximum and sum
    (`dew.nn.categorical.target_loss`); the prediction is the best of their
    best columns. Differentiated through the
    shard_map as written, and correct unchecked: after the combine each
    device keeps its own tokens, so a psum's cotangent, summed over the
    group, is every device's share of it, as the head sums log Z's
    (`_shared_cotangents`), and the gather's transpose scatters the states'
    gradient back to the devices that hold them. The head's gradient never
    leaves its device.
    """
    features = hidden.shape[-1]
    count = targets.size
    states = jax.lax.all_gather(hidden.reshape(count, features), group, axis=0, tiled=True)
    offset = jax.lax.axis_index(group) * table.shape[0]
    labels = jax.lax.all_gather(targets.reshape(count), group, axis=0, tiled=True) - offset
    # The excluded column, like the targets, in this device's own numbering.
    local_excluded = None if excluded is None else excluded - offset
    # The head picks each token's target logit (`picked`) and takes the loss from it over the group
    # (`_shared_partition`); its backward gives a shard's softmax the shard's share w of the row's mass
    # and the target's one-hot apart, each from its own term (`_shared_cotangents`), where the loss's
    # gradient would reach it as (1 + (w - 1)), which rounds away the low bits of a small share.
    losses, predicted, whole = head(states, table, labels, local_excluded, cap, columns, picked=True,
                                    group=group)
    start = jax.lax.axis_index(group) * count

    def own(value):
        return jax.lax.dynamic_slice_in_dim(value, start, count).reshape(targets.shape)

    if predicted is not None:
        best = jax.lax.stop_gradient(column_logits(
            states, jnp.take(table, predicted, axis=0), cap,
            jax.tree.map(lambda terms: jnp.take(terms, predicted, axis=0), columns)))
        top = jax.lax.pmax(best, group)
        # The lowest column among the shards that reach the best logit, as an
        # argmax over the whole row picks the first.
        predicted = own(jax.lax.pmin(jnp.where(best == top, predicted + offset,
                                               jnp.iinfo(jnp.int32).max), group))
    return own(losses), predicted, own(whole)


SUPPORT_BLOCK = 1 << 15
"""Kept ids one rematerialized step of `support_log_probs` scores, over all rows."""


def support_log_probs(hidden, head: OutputTable, targets, support_ids, support_columns, *,
                      temperature: float = 1.0):
    """Each target's log-probability renormalized over its recorded sampling support.

    Keep-sampling-mask (DeepSeek-V3.2 section 3.1; slime 5bae5bb `loss.py`
    `_build_topp_keep_mask` masks the tempered logits outside the rollout's
    top-p set to -inf before its log-softmax): a target drawn by a top-k or
    top-p sampler scores `l_t - logsumexp_{v in S} l_v` with `l` the capped
    logits over `temperature`, the engine's filtered log-probability.

    `hidden` is `[B, S, features]` target states and `targets` `[B, S]` ids.
    The support is ragged within each row: `support_ids` `[B, C]` holds a
    row's kept ids back to back and `support_columns` `[B, C]` the column of
    the target each belongs to, both -1 on padding, so the arrays shard with
    their rows. Only those columns of the head are scored, `SUPPORT_BLOCK`
    entries at a time and rematerialized in the backward pass, as
    `head.logits` scores them. Returns the log-probs, `-inf` for a target
    outside its support, and whether each target had one; a target with none
    scores 0.0 here.
    """
    targets_orig = targets
    kept = support_ids.shape[1]
    block = max(1, min(kept, SUPPORT_BLOCK // targets.shape[0]))
    blocks = -(-kept // block)
    pad = blocks * block - kept
    padded_entries = targets.shape[0] * blocks * block
    support_ids = whole_along(support_ids, 1)
    support_columns = whole_along(support_columns, 1)
    hidden, table, scale, bias, wide, (drop_v, drop_e), gathered = selected_scoring(
        head, hidden,
        state_positions=padded_entries, chosen_entries=padded_entries,
        chosen_sample=support_ids, shared_lead=1)
    ref_placed = explicit_placement(jax.typeof(hidden)) or explicit_placement(jax.typeof(support_ids))
    if ref_placed is not None:
        explicit = set(ref_placed.mesh.explicit_axes)
        hidden, support_ids = coplace_leading(hidden, support_ids, explicit, lead=1)
        hidden, support_columns = coplace_leading(hidden, support_columns, explicit, lead=1)
        hidden, targets = coplace_leading(hidden, targets, explicit, lead=1)
    ids = jnp.pad(support_ids, ((0, 0), (0, pad)), constant_values=-1)
    columns = jnp.pad(support_columns, ((0, 0), (0, pad)), constant_values=-1)

    def _run_primal(h_in, t_in, sc_in, bs_in, ids_in, cols_in):
        t_w, sc_w, bs_w = gathered(t_in, sc_in, bs_in)

        @jax.checkpoint
        def chunk(args):
            chosen, owner = args
            state = gather_positions(h_in, jnp.maximum(owner, 0))
            return selected_block_step(
                head, 'bcd,bcd->bc', temperature, wide, state, jnp.maximum(chosen, 0), t_w, sc_w, bs_w)

        pieces = (ids_in.reshape(-1, blocks, block).swapaxes(0, 1),
                  cols_in.reshape(-1, blocks, block).swapaxes(0, 1))
        return jax.lax.map(chunk, pieces).swapaxes(0, 1).reshape(ids_in.shape)

    needs_wide = any(x is not None and x.dtype != wide for x in (hidden, table, scale, bias))
    if not needs_wide:
        all_logits = _run_primal(hidden, table, scale, bias, ids, columns)
        out, present = _over_supports(all_logits, ids, columns, targets)
        return token_placed(out, targets_orig), token_placed(present, targets_orig)

    def _fwd(h_in, t_in, sc_in, bs_in, ids_in, cols_in):
        return _run_primal(h_in, t_in, sc_in, bs_in, ids_in, cols_in), ()

    def _bwd(_saved, operands, d_all_logits):
        h_in, t_in, sc_in, bs_in, ids_in, cols_in = operands
        t_w, sc_w, bs_w = gathered(t_in, sc_in, bs_in)
        acc0 = (wide_zeros_like(h_in, wide), wide_zeros_like(t_w, wide),
                None if sc_w is None else wide_zeros_like(sc_w, wide),
                None if bs_w is None else wide_zeros_like(bs_w, wide))

        def bwd_chunk(carry, piece):
            ah, at, asc, abs_ = carry
            chosen, owner, dl_b = piece
            safe_own = jnp.maximum(owner, 0)
            st_b = gather_positions(h_in, safe_own)
            d_st_w, at, asc, abs_ = selected_block_step(
                head, 'bcd,bcd->bc', temperature, wide, st_b, jnp.maximum(chosen, 0), t_w, sc_w, bs_w,
                d_logits=dl_b, acc=(at, asc, abs_))
            _, pull_h = jax.vjp(lambda x: gather_positions(x, safe_own), ah)
            return (ah + pull_h(d_st_w)[0], at, asc, abs_), None

        pieces = (ids_in.reshape(-1, blocks, block).swapaxes(0, 1),
                  cols_in.reshape(-1, blocks, block).swapaxes(0, 1),
                  d_all_logits.reshape(-1, blocks, block).swapaxes(0, 1))
        (acc_h, acc_t, acc_sc, acc_bs), _ = jax.lax.scan(bwd_chunk, acc0, pieces)
        d_t = drop_pull(acc_t, t_in, drop_v, drop_e).astype(t_in.dtype)
        d_sc = (None if sc_in is None or acc_sc is None
                else drop_pull(acc_sc, sc_in, drop_v).astype(sc_in.dtype))
        d_bs = (None if bs_in is None or acc_bs is None
                else drop_pull(acc_bs, bs_in, drop_v).astype(bs_in.dtype))
        d_h, (d_t, d_sc, d_bs) = with_gradients_formed(acc_h.astype(h_in.dtype), (d_t, d_sc, d_bs))
        return (d_h, d_t, d_sc, d_bs, zero_from_primal(ids_in), zero_from_primal(cols_in))

    scored_blocks = contracted("test_the_lm_heads_hold_every_order_of_their_gradient")(
        linear_tangent(_fwd, _bwd, _run_primal, primal=_run_primal, kind=Protected()))
    out, present = _over_supports(scored_blocks(hidden, table, scale, bias, ids, columns), ids, columns,
                                  targets)
    return token_placed(out, targets_orig), token_placed(present, targets_orig)


def oprd_surrogate_loss(hidden, head: OutputTable, targets, support_ids, teacher_log_probs, ascent_weights, *,
                        temperature: float = 1.0) -> tuple[jax.Array, dict[str, jax.Array]]:
    """On-policy reverse distillation's projected surrogate over each token's top-K support `S_t`: summed over
    the tokens, `-sum_{k in S_t} sg(max(0, <g_t, d_t>) d_{t,k}) z_{t,k}`, its gradient in the logits `z` the
    policy's ascent `g_t = c_t (e_{y_t} - pi_t)` (`c_t` the token's `ascent_weights`, the policy loss's
    `-d total / d log pi_t`) moved along `d_t`, the unit reverse-KL descent toward the teacher on the
    support, `-pi_t (r_t - E_pi[r_t])` normed, `r = log pi - log pi_teacher`, where the two agree
    (`<g_t, d_t> > 0`) and not at all where they do not. `pi` and the teacher's `teacher_log_probs` are each
    renormalized on the support in at least float32; the coefficient is held still, so only `z` carries a
    derivative.

    `hidden` `[B, S, features]`, `targets` `[B, S]` (a negative id ignored), `support_ids` `[B, S, K]` (-1 on
    padding), `teacher_log_probs` `[B, S, K]`, `ascent_weights` `[B, S]`. Only the support's head rows are
    scored, through the head's own product (`head_product`), a block of tokens at a time within
    `SUPPORT_BLOCK` entries and rematerialized in the backward pass, as `support_log_probs` scores them: no
    `[B, S, vocab]` logits, nor a `[B, S, K, features]` gather across blocks. Returns the loss and, over the
    tokens it moves, the share whose ascent agrees with the descent (`oprd/agree_frac`) and the mean
    projection (`oprd/proj_mean`)."""
    def descent(z, ids, labels, teacher, ascent):
        return _projected_descent(z, labels, ids, teacher, ascent)

    pieces = ((targets, -1), (teacher_log_probs, 0), (ascent_weights, 0))
    sums = support_sums(hidden, head, support_ids, pieces, descent, count=4, temperature=temperature)
    return _projected_result(*sums)


def support_sums(hidden, head: OutputTable, support_ids, pieces, per_block, *, count: int,
                 temperature: float = 1.0) -> tuple[jax.Array, ...]:
    """`count` sums over each token's support logits: `per_block(z, ids, *pieces)` of a block of tokens'
    tempered logits `z` `[B, b, K]` of the head's rows for their `support_ids` `[B, S, K]` (-1 on padding),
    each of `pieces` `(value [B, S, ...], fill)` the block's rows of it, summed over the blocks at the logits'
    width, at least float32. Only the support's head rows are scored, through the head's own product
    (`head_product`), a block of tokens at a time within `SUPPORT_BLOCK` entries and rematerialized in the
    backward pass: no `[B, S, vocab]` logits, nor a `[B, S, K, features]` gather across blocks. The one
    scan
    on-policy reverse distillation (`oprd_surrogate_loss`) and score centering (`centered_score_loss`) sum
    their terms by."""
    rows, width, kept = support_ids.shape
    block = max(1, min(width, SUPPORT_BLOCK // max(1, rows * kept)))
    blocks = -(-width // block)
    pad = blocks * block - width
    padded_positions = rows * blocks * block
    hidden, table, scale, bias, wide, (drop_v, drop_e), gathered = selected_scoring(
        head, hidden,
        state_positions=padded_positions, chosen_entries=padded_positions * kept,
        chosen_sample=support_ids, shared_lead=2)
    ref_placed = explicit_placement(jax.typeof(hidden)) or explicit_placement(jax.typeof(support_ids))
    if ref_placed is not None:
        explicit = set(ref_placed.mesh.explicit_axes)
        hidden, support_ids = coplace_leading(hidden, support_ids, explicit, lead=2)
        pieces = tuple((coplace_leading(hidden, value, explicit, lead=2)[1], fill) for value, fill in pieces)

    def pieced(value, fill):
        padded = jnp.pad(value, [(0, 0), (0, pad)] + [(0, 0)] * (value.ndim - 2), constant_values=fill)
        return padded.reshape(rows, blocks, block, *value.shape[2:]).swapaxes(0, 1)

    def unpieced(stacked, orig):
        flat = stacked.swapaxes(0, 1).reshape(rows, blocks * block, *orig.shape[2:])
        return flat if pad == 0 else flat[:, :width]

    piece_vals = tuple(value for value, _ in pieces)
    piece_fills = tuple(fill for _, fill in pieces)
    diff_flags = tuple(jnp.issubdtype(jnp.result_type(v), jnp.inexact) for v in piece_vals)

    def _run_primal(h_in, t_in, sc_in, bs_in, ids_in, *p_in):
        t_w, sc_w, bs_w = gathered(t_in, sc_in, bs_in)
        zero = jnp.zeros((), wide)

        @jax.checkpoint
        def chunk(carried, piece):
            states, ids, *given = piece
            logits = selected_block_step(
                head, 'btd,btkd->btk', temperature, wide, states, jnp.maximum(ids, 0), t_w, sc_w, bs_w)
            sums = per_block(logits, ids, *given)
            return tuple(each + value.astype(each.dtype)
                         for each, value in zip(carried, sums, strict=True)), None

        read = (pieced(h_in, 0), pieced(ids_in, -1),
                *(pieced(v, f) for v, f in zip(p_in, piece_fills, strict=True)))
        return jax.lax.scan(chunk, (zero,) * count, read)[0]

    needs_wide = any(x is not None and x.dtype != wide for x in (hidden, table, scale, bias))
    if not needs_wide:
        return _run_primal(hidden, table, scale, bias, support_ids, *piece_vals)

    def _fwd(*operands):
        return _run_primal(*operands), ()

    def _bwd(_saved, operands, d_sums):
        h_in, t_in, sc_in, bs_in, ids_in, *p_in = operands
        t_w, sc_w, bs_w = gathered(t_in, sc_in, bs_in)
        acc0 = (wide_zeros_like(t_w, wide),
                None if sc_w is None else wide_zeros_like(sc_w, wide),
                None if bs_w is None else wide_zeros_like(bs_w, wide))

        def bwd_chunk(carry, piece):
            at, asc, abs_ = carry
            states_b, ids_b, *given_b = piece
            safe_ids = jnp.maximum(ids_b, 0)
            z_b, block_res = selected_block_step(
                head, 'btd,btkd->btk', temperature, wide, states_b, safe_ids, t_w, sc_w, bs_w,
                return_residuals=True)
            diff_g = tuple(v for v, diff in zip(given_b, diff_flags, strict=True) if diff)

            def block_out(z, *dg):
                it = iter(dg)
                full_g = tuple(next(it) if diff else orig
                               for orig, diff in zip(given_b, diff_flags, strict=True))
                sums = per_block(z, ids_b, *full_g)
                return tuple(value.astype(d.dtype) for value, d in zip(sums, d_sums, strict=True))

            _, pull_block = jax.vjp(block_out, z_b, *diff_g)
            d_z_b, *d_diff_b = pull_block(d_sums)
            d_st_w, at, asc, abs_ = selected_block_step(
                head, 'btd,btkd->btk', temperature, wide, states_b, safe_ids, t_w, sc_w, bs_w,
                d_logits=d_z_b, acc=(at, asc, abs_), residuals=block_res)
            return (at, asc, abs_), (d_st_w.astype(h_in.dtype), *d_diff_b)

        read = (pieced(h_in, 0), pieced(ids_in, -1),
                *(pieced(v, f) for v, f in zip(p_in, piece_fills, strict=True)))
        (acc_t, acc_sc, acc_bs), (d_h_blocks, *d_diff_blocks) = jax.lax.scan(bwd_chunk, acc0, read)
        d_t = drop_pull(acc_t, t_in, drop_v, drop_e).astype(t_in.dtype)
        d_sc = (None if sc_in is None or acc_sc is None
                else drop_pull(acc_sc, sc_in, drop_v).astype(sc_in.dtype))
        d_bs = (None if bs_in is None or acc_bs is None
                else drop_pull(acc_bs, bs_in, drop_v).astype(bs_in.dtype))
        diff_it = iter(d_diff_blocks)
        d_pieces = tuple(unpieced(next(diff_it), orig) if diff else zero_from_primal(orig)
                         for orig, diff in zip(p_in, diff_flags, strict=True))
        d_h, (d_t, d_sc, d_bs) = with_gradients_formed(unpieced(d_h_blocks, h_in), (d_t, d_sc, d_bs))
        return (d_h, d_t, d_sc, d_bs, zero_from_primal(ids_in), *d_pieces)

    summed = contracted("test_the_lm_heads_hold_every_order_of_their_gradient")(
        linear_tangent(_fwd, _bwd, _run_primal, primal=_run_primal, kind=Protected()))
    return summed(hidden, table, scale, bias, support_ids, *piece_vals)


def centered_score_loss(hidden, head: OutputTable, targets, head_ids, head_log_probs, log_probs,
                        ascent_weights, *, temperature: float = 1.0
                        ) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Score centering's correction to a policy gradient (Marek and Ryabinin, "Score Centering Stabilizes
    Off-policy Reinforcement Learning", eq. 8), summed over the tokens: `sum_t c_t sum_{v in H_t} sg(q_v - rho
    p_v) log p_v`, `H_t` the sampler's head at token `t` (`head_ids` `[B, S, K]`, -1 past it), `q` its
    probabilities (`head_log_probs`), `p` the policy's, `rho` the sampler's tail mass over the policy's
    held still, and `c_t` the token's `ascent_weights`, the policy loss's `-d total / d log p_y`: the
    score's expectation under the sampler subtracted from the policy's ascent `c_t grad log p_y`, so a
    sampler that drifts from the policy moves it by no constant. Each head entry's log-probability is read
    as `z_v - z_y + log p_y` from the token's own (`log_probs` `[B, S]`, the policy's likelihood of its
    `targets`, a negative id ignored), so it is normalized as the policy's likelihood is, derivative and all;
    the logits `z` of the head and the target scored blockwise as `support_sums` scores them. Returns the
    correction and the mean of the sampler's tail mass over the tokens it moves (`centering/tail`)."""
    ids = jnp.concatenate([head_ids, jnp.where(targets >= 0, targets, -1)[..., None]], axis=-1)
    pieces = ((head_log_probs, -jnp.inf), (log_probs, 0), (ascent_weights, 0))
    sums = support_sums(hidden, head, ids, pieces, _centered, count=3, temperature=temperature)
    return _centered_result(*sums)


def logits_centered_score_loss(logits, targets, head_ids, head_log_probs, log_probs, ascent_weights, *,
                               temperature: float = 1.0) -> tuple[jax.Array, dict[str, jax.Array]]:
    """`centered_score_loss` over a head no matrix gives: `[B, S, vocab]` logits, whose head and target
    entries are read and tempered in at least float32."""
    ids = jnp.concatenate([head_ids, jnp.where(targets >= 0, targets, -1)[..., None]], axis=-1)
    z = jnp.take_along_axis(logits, jnp.maximum(ids, 0), axis=-1)
    return _centered_result(*_centered(widened(z) / temperature, ids, head_log_probs,
                                       log_probs, ascent_weights))


def _centered(z, ids, sampler, log_probs, ascent):
    """Score centering's sums over `[..., K + 1]` logits `z` of the head's `K` ids and the target last
    (`centered_score_loss`): its correction, the sampler's tail mass summed over the tokens it moves, and
    their count."""
    wide = at_least_fp32(z.dtype)
    head, target = ids[..., :-1], ids[..., -1]
    moving = (target >= 0) & (ascent != 0)
    valid = (head >= 0) & moving[..., None]
    gaps = jnp.where(valid, z[..., :-1].astype(wide) - z[..., -1:].astype(wide), 0.0)
    own = jnp.where(moving, log_probs, 0.0).astype(wide)
    p = jax.lax.stop_gradient(jnp.where(valid, jnp.exp(gaps + own[..., None]), 0.0))
    q = jnp.where(valid, jnp.exp(sampler), 0.0)
    q_tail = jnp.maximum(1.0 - jnp.sum(q, axis=-1), 0.0)
    p_tail = jnp.maximum(1.0 - jnp.sum(p, axis=-1), 0.0)
    rho = jnp.where(p_tail > 0, q_tail / jnp.where(p_tail > 0, p_tail, 1.0), 0.0)
    weights = jax.lax.stop_gradient(jnp.where(moving, ascent.astype(wide), 0.0)[..., None]
                                    * jnp.where(valid, q - rho[..., None] * p, 0.0))
    # Each entry's `sg(c (q_v - rho p_v)) log p_v` with `log p_v = (z_v - z_y) + log p_y`, the token's own
    # log-probability, which every entry shares, added once a token.
    correction = jnp.sum(weights * gaps) + jnp.sum(jnp.sum(weights, axis=-1) * own)
    return correction, jnp.sum(jnp.where(moving, q_tail, 0.0)), jnp.sum(moving)


def _centered_result(correction, tail, moving) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Score centering's correction and the sampler's mean tail mass over the tokens it moves."""
    moved = jnp.maximum(moving, 1).astype(correction.dtype)
    return correction, {"centering/tail": tail.astype(correction.dtype) / moved}


def logits_oprd_surrogate_loss(logits, targets, support_ids, teacher_log_probs, ascent_weights, *,
                               temperature: float = 1.0) -> tuple[jax.Array, dict[str, jax.Array]]:
    """`oprd_surrogate_loss` over a head no matrix gives: `[B, S, vocab]` logits, the model's exact head's
    (`LogitsFromHidden`) or its own (`Logits`), whose support entries are read and tempered in at least
    float32, as `logits_support_log_probs` reads them."""
    z = jnp.take_along_axis(logits, jnp.maximum(support_ids, 0), axis=-1)
    return _projected_result(*_projected_descent(widened(z) / temperature, targets,
                                                 support_ids, teacher_log_probs, ascent_weights))


def _projected_descent(z, labels, ids, teacher, ascent):
    """The projected surrogate's sums over `[..., K]` support logits `z` (`oprd_surrogate_loss`): its loss,
    the tokens whose ascent agrees with the descent, the tokens it moves, and their projections' sum."""
    valid = (ids >= 0) & (labels >= 0)[..., None] & (ascent != 0)[..., None]
    moving = jnp.any(valid, axis=-1)
    wide = at_least_fp32(z.dtype)
    log_pi = jax.nn.log_softmax(jnp.where(valid, z.astype(wide), -jnp.inf), axis=-1, where=valid)
    log_teacher = jax.nn.log_softmax(jnp.where(valid, teacher.astype(wide), -jnp.inf), axis=-1, where=valid)
    pi = jnp.where(valid, jnp.exp(log_pi), 0.0)
    ratio = jnp.where(valid, log_pi - log_teacher, 0.0)
    raw = jnp.where(valid, -pi * (ratio - jnp.sum(pi * ratio, axis=-1, keepdims=True)), 0.0)
    direction = raw / jnp.sqrt(jnp.sum(raw * raw, axis=-1, keepdims=True) + jnp.finfo(wide).tiny)
    target = valid & (ids == labels[..., None])
    ascending = jnp.where(valid, ascent.astype(wide)[..., None] * (target.astype(wide) - pi), 0.0)
    projection = jnp.where(moving, jnp.sum(ascending * direction, axis=-1), 0.0)
    agreeing = jnp.maximum(projection, 0.0)
    coefficient = jax.lax.stop_gradient(agreeing[..., None] * direction)
    loss = -jnp.sum(coefficient * jnp.where(valid, z.astype(wide), 0.0))
    return loss, jnp.sum(moving & (projection > 0)), jnp.sum(moving), jnp.sum(agreeing)


def _projected_result(loss, agree, active, projected) -> tuple[jax.Array, dict[str, jax.Array]]:
    """The projected surrogate's loss and its stats over the tokens it moves (`oprd_surrogate_loss`)."""
    moved = jnp.maximum(active, 1).astype(loss.dtype)
    return loss, {"oprd/agree_frac": agree.astype(loss.dtype) / moved, "oprd/proj_mean": projected / moved}


def _paired_logits_gather(logits: jax.Array, support_columns: jax.Array,
                          support_ids: jax.Array) -> jax.Array:
    """Gather the `[B, C]` scalar `(column, vocab)` entries from `logits` `[B, S, V]` without materializing
    `[B, C, V]` or all-gathering the vocabulary dimension (row 18925)."""
    logits = sums_taken(logits)
    wide = at_least_fp32(logits.dtype)
    placed = explicit_placement(jax.typeof(logits))
    if placed is not None:
        explicit = set(placed.mesh.explicit_axes)
        b_axes, s_axes, v_axes = (
            tuple(a for a in mesh_axes(entry) if a in explicit)
            for entry in spec_partitions(placed.spec, 3)
        )
        if b_axes or s_axes or v_axes:
            mesh = placed.mesh
            support_columns = whole_along(support_columns, 1)
            support_ids = whole_along(support_ids, 1)
            row_spec = P(pack_axes(b_axes), None)
            row_sharding = NamedSharding(mesh, row_spec)
            support_columns = jax.sharding.reshard(support_columns, row_sharding)
            support_ids = jax.sharding.reshard(support_ids, row_sharding)
            reduce_axes = s_axes + v_axes
            in_spec = P(pack_axes(b_axes), pack_axes(s_axes), pack_axes(v_axes))

            def local_gather(lg, cols, ids):
                b_local, s_local, v_local = lg.shape
                s_off = jax.lax.axis_index(s_axes) * s_local if s_axes else jnp.int32(0)
                v_off = jax.lax.axis_index(v_axes) * v_local if v_axes else jnp.int32(0)
                mine = ((cols >= s_off) & (cols < s_off + s_local)
                        & (ids >= v_off) & (ids < v_off + v_local))
                ls = jnp.clip(cols - s_off, 0, s_local - 1)
                lv = jnp.clip(ids - v_off, 0, v_local - 1)
                picked = jnp.where(mine, lg[jnp.arange(b_local)[:, None], ls, lv].astype(wide),
                                   jnp.zeros((), wide))
                return jax.lax.psum(picked, axis_name=reduce_axes) if reduce_axes else picked

            return jax.shard_map(
                local_gather, mesh=mesh, axis_names=frozenset(b_axes + reduce_axes),
                in_specs=(in_spec, row_spec, row_spec), out_specs=row_spec, check_vma=False,
            )(logits, support_columns, support_ids)
    safe_cols = jnp.clip(support_columns, 0, logits.shape[1] - 1)
    safe_ids = jnp.clip(support_ids, 0, logits.shape[2] - 1)
    valid = (support_columns >= 0) & (support_ids >= 0)
    picked = logits[jnp.arange(logits.shape[0])[:, None], safe_cols, safe_ids].astype(wide)
    return jnp.where(valid, picked, jnp.zeros((), wide))


def logits_support_log_probs(logits, targets, support_ids, support_columns, *, temperature: float = 1.0):
    """`support_log_probs` over a head no matrix gives: `[B, S, vocab]`
    logits, the model's exact head's (`LogitsFromHidden`) or its own
    (`Logits`), whose recorded support entries are read and renormalized in at
    least float32 (`at_least_fp32`), a float64 head's in float64."""
    kept = _paired_logits_gather(logits, support_columns, support_ids)
    return _over_supports(kept / temperature, support_ids, support_columns, targets)


def _over_supports(logits, ids, columns, targets):
    """Each target's `[B, C]` support entries' logits, renormalized within its support; -1 columns pad."""
    targets_orig = targets
    width = targets.shape[1]

    def row(logits, ids, columns, labels):
        real = columns >= 0
        segment = jnp.where(real, columns, width)
        _, _, present = segment_partition(logits, segment, width)
        match = real & (ids == labels)
        inside = jax.ops.segment_max(match.astype(jnp.int32), segment, num_segments=width + 1)[:width] > 0
        likelihood = supported_likelihoods(logits, segment, match, width)
        return jnp.where(present, jnp.where(inside, likelihood, -jnp.inf), 0.0), present

    def run_rows(lg, id_, col, tg):
        return jax.vmap(row)(lg, id_, col, gather_positions(tg, jnp.maximum(col, 0)))

    logits, ids, columns, targets = (whole_along(x, 1) for x in (logits, ids, columns, targets))
    placed = explicit_placement(jax.typeof(logits))
    if placed is not None:
        explicit = set(placed.mesh.explicit_axes)
        logits, ids = coplace_leading(logits, ids, explicit, lead=1)
        logits, columns = coplace_leading(logits, columns, explicit, lead=1)
        logits, targets = coplace_leading(logits, targets, explicit, lead=1)
        placed = explicit_placement(jax.typeof(logits))
        assert placed is not None
        row_axes = tuple(a for a in mesh_axes(spec_partitions(placed.spec, 2)[0]) if a in explicit)
        if row_axes:
            spec = P(pack_axes(row_axes), None)
            out, present = jax.shard_map(
                run_rows, mesh=placed.mesh, axis_names=frozenset(row_axes),
                in_specs=(spec,) * 4, out_specs=(spec, spec), check_vma=False,
            )(logits, ids, columns, targets)
            return token_placed(out, targets_orig), token_placed(present, targets_orig)
    out, present = run_rows(logits, ids, columns, targets)
    return token_placed(out, targets_orig), token_placed(present, targets_orig)
