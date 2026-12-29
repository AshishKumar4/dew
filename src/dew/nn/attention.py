"""Attend over queries, keys and values: one kernel path for every attention module.

`AttentionImpl` names the kernels, `resolve_implementation` takes one per trace, and
`scaled_dot_product_attention` and `attention_kernel` run it, with `reference_attention` the portable
path. The masks a call reads live in `dew.nn.attention_masks`, the sequence-parallel wrappers in
`dew.nn.attention_parallel`, the TPU routes in `dew.nn.attention_tpu`, the norms in `dew.nn.norms`,
and the modules built on them in `dew.nn.attention_blocks`.
"""

import contextlib
import dataclasses
import functools
import importlib
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, get_args, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from flax.linen.dtypes import promote_dtype
from jax._src import core as jax_core
from jax.ad_checkpoint import checkpoint_name
from jax.extend import core
from jax.interpreters import mlir
from jax.typing import DTypeLike

from dew import _cache, _facts
from dew._rime import composites
from dew._rime.rows_dispatch import target_sm
from dew.mesh import (
    explicit_placement,
    kept_axes,
    mesh_axes,
    sequence_whole,
    spec_partitions,
    whole_along,
    with_partitions,
)
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Reverse, Statement, bind, with_tangents_formed_at
from dew.nn.kernels.hooks import NO_HOOK, Hook, Side
from dew.nn.programs import holes, own_preset
from dew.nn.residuals import Residual, coalesced_context

from .attention_kernels import (
    ATTENTION,
    BLOCKWISE,
    DECODE,
    RIME_ATTENDED,
    RIME_NAMES,
    VALUE_BLOCK,
    AttentionCase,
    cudnn_packs,
    decodes,
    flash_target,
    primal_alone,
    reverse_only,
    splash_takes,
    unlowered,
)
from .attention_masks import (
    KeyBits,
    combined_attention_mask,
    key_spans,
    repeat_kv_heads,
    visibility_mask,
    visible_rows,
    with_key_lengths,
    with_key_starts,
)
from .attention_parallel import (
    check_rows,
    four_dimensional,
    launched,
    on_attention_shards,
    pad_rows,
    sequence_parallel_attention,
    shard_heads,
    split_with_queries,
    tensor_shards,
    visibility_axes,
    visibility_refused,
)
from .attention_tpu import compact_mask, splash_grid, splash_inputs, tpu_attention, tpu_visibility
from .decode_geometry import folded_attention, folds, grouped_query, grouped_rows
from .documents import (
    CrossDocuments,
    cross_document_mask,
    document_ids,
    document_offsets,
    own_runs,
    packed_runs,
    query_order,
    with_documents,
)
from .inputs import cu_seqlens
from .kernels import generation
from .kernels.generation import Route, bf16_dot_runs
from .kernels.selection import Unlowerable, decided, forced, select, selected
from .kernels.xla_products import committed_context
from .precision import (
    EXACT_FLOAT32,
    at_least_fp32,
    at_precision,
    capped_logits,
    configurable_precision,
    configured_precision,
    declares_fp32_products,
    exact_products,
    float32_einsum,
    fp32_sum,
    sums_in_float64,
)
from .precision_values import asks_default_precision, effective_precision
from .sharding import SCORES, concatenated, sequence_shards, typed_mesh, varying_like
from .visibility import window_sides

if TYPE_CHECKING:
    from dew._rime import composites

    from .activations import Gated
    from .rope import RimePrologued

AttentionImpl = Literal["auto", "reference", "xla", "cudnn", "triton", "flash", "tpu", "rime",
                        "flash_inference", "cudnn_inference"]
"""Names which kernel an attention call runs.

A run names it once for every attention layer it traces (`generation.chosen(attention=...)`, a run's
`Diagnostics.kernels`, `chosen_attention`); a call names its own (`scaled_dot_product_attention`'s
`implementation`). No model holds one.

'reference' is the portable einsum and softmax, and the only path that reads
dtype, precision and force_fp32_for_softmax. 'xla' and 'cudnn' are
`jax.nn.dot_product_attention`'s own two. 'triton' is tokamax's Pallas-Triton
flash kernel (`triton_attention`). 'flash' is FlashAttention (`flash_attention`),
FlashAttention-3 on Hopper and FlashAttention-2 elsewhere, from the
dew_flash_attn wheel (docs/installation.md). 'tpu' is the
pallas splash kernel, with the older pallas flash kernel behind it for the
calls splash's mask descriptor cannot carry.
'rime' is Rime's attention (`attention_rime.attend`): the call's visibility as spans, its bias in one of
Rime's forms, a softcap, sinks and dropout, on Rime's native launch on a GPU and its meaning in XLA
elsewhere, which walks the keys a block at a time. 'auto' takes it on every GPU where its plan admits the
call's launches (`attention_kernels._attention_preferred`, `RIME_SUPPORTS`). 'flash_inference' and
'cudnn_inference' run FlashAttention's or cuDNN's forward for a call no derivative is taken of and Rime's
for one differentiated (`attention_kernels.primal_alone`): every kernel the attention selector holds is
named here, so a run naming any of them (`dew.kernels.use(attention="flash_inference")`) traces.
'auto', every module's default, resolves per trace (`resolve_implementation`),
so a configuration logged as 'auto' runs on the next machine too: the attention selector (`ATTENTION`,
`dew.nn.kernels.selection.select`) takes the call's declared old route where a receipt measured it faster,
else Rime's, where its requirements hold (each kernel's `SUPPORTS`), else the first of flash,
triton, cuDNN, splash, xla and the reference path that takes it; a call of few
positions over key lengths is the decode selector's (`DECODE`). Validity reaches
the kernels as coordinates (causality, a window, documents, key lengths); an
arbitrary mask only the generic paths take. A call off the kernel the target's
row measured fastest is logged at INFO once a process with the reason, and
every choice is reported as the target's route (`dew.nn.kernels.generation.route`).
"""


def attention_implementation(name: str) -> AttentionImpl:
    """`name` as the `AttentionImpl` it names, a recorded or a user's value; refused unless it names
    one."""
    for implementation in get_args(AttentionImpl):
        if name == implementation:
            return implementation
    raise ValueError(f"Unknown attention implementation: {name}; one of {', '.join(get_args(AttentionImpl))}")


def chosen_attention() -> AttentionImpl:
    """The attention kernel the run's context names for every attention layer it traces
    (`generation.chosen(attention=...)`), 'auto' where none does: what a layer resolves its calls under
    (`resolve_implementation`), read at its trace."""
    return attention_implementation(forced(generation.Choice.ATTENTION) or "auto")


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class KeyColumns:
    """A value that is its keys' leading `width` columns (`key[..., :width]`), passed as
    `scaled_dot_product_attention`'s `value`: an absorbed latent attention's (DeepSeek's key its latent and
    rotary columns, its value the latent). Rime's Mosaic forward reads it from the key's slot, the
    keys loaded once (`attention_rime.attend`'s `value_dim`); every other path takes the slice. A static
    pytree node, its width no leaf, so a jitted call's value of it stays a width, never a tracer."""

    width: int


class SeparableBias(NamedTuple):
    """An additive bias of a query's term and a key's, `rows[b, h, q] + columns[b, h, k]`, `rows`
    `[B or 1, H or 1, Q]` and `columns` `[B or 1, H or 1, K]`: FoX's cumulative log forget gate at the query
    less the key's (`forgetting_attention`). Rime's attention reads the pair as a query and a key score
    parameter, the logits adding their sum (`composites.Bias`), so a logit takes their difference and not
    each term's magnitude; every other route takes it written out (`dense`)."""

    rows: jax.Array
    columns: jax.Array

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """The `[B or 1, H or 1, Q, K]` bias it writes out (`dense`)."""
        rows, columns = jnp.shape(self.rows), jnp.shape(self.columns)
        return max(rows[0], columns[0]), max(rows[1], columns[1]), rows[2], columns[2]

    @property
    def dtype(self) -> jnp.dtype:
        return jnp.result_type(self.rows, self.columns)

    def dense(self) -> jax.Array:
        """The bias written out, `[B or 1, H or 1, Q, K]`."""
        return self.rows[..., :, None] + self.columns[..., None, :]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BandBias:
    """An additive bias held within a band of `W` keys about each query, `values` `[B or 1, H or 1, Q, W]`: a
    query's column `c` the bias of key `origin + c`, by its `origins` `[B or 1, Q]` int32, every key outside
    its band biased by nothing, as Rime's attention reads it (`composites.band_dense`): an input-conditioned
    relative bias (Inkling 2's, `attention_terms.relative_band`) at `Q extent` entries a head, where its
    `[B, H, Q, K]` writing out holds 96 GiB at 32768 keys. Every route takes it written out (`dense`)."""

    values: jax.Array
    origins: jax.Array

    @property
    def shape(self) -> tuple[int, ...]:
        """Its values' shape, `[B or 1, H or 1, Q, W]`."""
        return self.values.shape

    @property
    def dtype(self):
        """Its values' dtype."""
        return self.values.dtype

    def dense(self, keys: int) -> jax.Array:
        """The bias written out over `keys`, `[B or 1, H or 1, Q, K]` (`composites.band_dense`)."""
        return composites.band_dense(self.values, self.origins, jnp.arange(keys, dtype=jnp.int32))


@runtime_checkable
class RouteBias(Protocol):
    """A bias that states both forms a route may take: its band (`band`, a `BandBias` Rime's attention reads a
    tile at a time) and its writing out over the call's keys (`dense`), the route taking the form it reads
    (`scaled_dot_product_attention`: the band on Rime's attention outside forward mode, written out everywhere
    else). The resolution reads its band's `shape` and `dtype` alone, as a `BandBias`'s, so a route that
    writes the bias out traces no band."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> jnp.dtype: ...

    def band(self) -> BandBias: ...

    def dense(self, keys: int) -> jax.Array: ...


def dense_bias(bias, keys: int | None = None):
    """`bias` as an array a route adds to its logits: a `SeparableBias` written out (`SeparableBias.dense`),
    a `BandBias` or a `RouteBias` over `keys` (their `dense`), any other as it is."""
    if isinstance(bias, BandBias | RouteBias):
        if keys is None:
            raise ValueError("a band bias is written out over the call's keys, which its caller states")
        return bias.dense(keys)
    return bias.dense() if isinstance(bias, SeparableBias) else bias


def widen_value_heads(query, value):
    """Zero-pad `value`'s head axis out to the query's width.

    `jax.nn.dot_product_attention` refuses a value narrower than the key, which
    is DeepSeek's latent attention (`v_head_dim` 128 against a 192-wide query in
    every released V2/V3 config). Each value column is its own sum, so a zero
    column gives a zero output column the caller crops; transformers 5.16.1 pads
    FlashAttention the same way (integrations/flash_attention.py:63). A wider
    value raises: padding the query and key would move the kernel's 1/sqrt(d)
    off the query's width.
    """
    width, v_width = query.shape[-1], value.shape[-1]
    if v_width > width:
        raise ValueError(
            "fused attention runs one head width for the keys and the values, "
            f"and a value head of {v_width} is wider than the query head of "
            f"{width}: the kernel would scale the logits by the padded width. "
            "Use the reference implementation (dew.kernels.use(attention='reference')).")
    return jnp.pad(value, ((0, 0),) * (value.ndim - 1) + ((0, width - v_width),))


def cudnn_attention(query, key, value, bias, mask, causal, sliding_window,
                    key_value_seq_lengths=None, segment_ids=None, max_segments: int | None = None):
    """Run jax's cudnn flash attention over any sequence length.

    cudnn has no backward pass for an odd query or key length (77 CLIP text
    tokens, most text-plus-image sequences), so one zero row pads it even. The
    padded query row is sliced off and the padded key hidden by the kernel's
    key_value_seq_lengths, which never reach past the real keys.
    tests/test_kernels.py pins the equality with the xla path. On a mesh it
    runs per shard (`on_attention_shards`). Packed rows, a call's own
    `segment_ids` `[B, S]` with at most `max_segments` documents a row and
    nothing else hiding keys (`attention_kernels.cudnn_packs`), run as cuDNN's packed sequences
    (`packed_runs`: each document, and each row's padding after them, a
    sequence), as FlashAttention runs them, the padded row in none.
    """
    if segment_ids is not None:
        assert max_segments is not None, "cuDNN packs a call's documents bounded alone (`cudnn_packs`)"
        return _cudnn_packed(query, key, value, causal, sliding_window, segment_ids, max_segments)
    q_len, kv_len = query.shape[-3], key.shape[-3]
    # jax's cudnn call takes a mask or bias only at the full [.., Q, K]
    # (check_layout in jax/_src/cudnn/fused_attention_stablehlo.py), so a
    # key-padding mask broadcast over the queries, [B, 1, 1, K], is widened.
    def spanning(x):
        return None if x is None else jnp.broadcast_to(x, (*x.shape[:-2], q_len, kv_len))
    mask, bias = spanning(mask), spanning(bias)
    q_pad, kv_pad = q_len % 2, kv_len % 2
    if q_pad or kv_pad:
        query = pad_rows(query, q_pad)
        key, value = pad_rows(key, kv_pad), pad_rows(value, kv_pad)
        # Masks and biases broadcast over [B, H, Q, K]; only the last two
        # dimensions grow, and a padded query row or key column sees nothing.
        def pad_tail(x, fill):
            return jnp.pad(x, ((0, 0),) * (x.ndim - 2) + ((0, q_pad), (0, kv_pad)),
                           constant_values=fill)
        mask = None if mask is None else pad_tail(mask, fill=False)
        bias = None if bias is None else pad_tail(bias, 0)
    kv_lengths = key_value_seq_lengths
    if kv_lengths is None and kv_pad:
        kv_lengths = jnp.full(key.shape[:1], kv_len, jnp.int32)

    local = functools.partial(_jax_nn, causal=causal, sliding_window=sliding_window, implementation='cudnn')
    out = on_attention_shards(local, query, key, value,
                    bias=(None if bias is None else four_dimensional(bias), SCORES),
                    mask=(None if mask is None else four_dimensional(mask), SCORES),
                    key_value_seq_lengths=(kv_lengths, ("activation_batch",)))
    return out[:, :q_len] if q_pad else out


def _cudnn_packed(query, key, value, causal: bool, sliding_window, segment_ids, max_segments: int):
    """`cudnn_attention` of packed rows (`packed_runs`) through jax's cuDNN attention's packed layout (its
    ragged offsets, `fused_attention_stablehlo.dot_product_attention`), at jax.nn's scale and masks: a
    sequence's padding ends it, causality and a window behind the query within it."""
    from jax._src.cudnn import fused_attention_stablehlo as cudnn

    length = query.shape[-3]
    offsets, lengths = packed_runs(segment_ids, max_segments + 1)
    pad = length % 2
    if pad:
        query, key, value = (pad_rows(x, pad) for x in (query, key, value))
    # A window behind the query alone reaches cuDNN (`attention_kernels.CUDNN_SUPPORTS`).
    behind = None if sliding_window is None else window_sides(causal, sliding_window)[0] + 1

    def local(query, key, value, offsets, lengths):
        out = cudnn.dot_product_attention(
            query, key, value, None, None, lengths, lengths, offsets, offsets,
            scale=1.0 / math.sqrt(query.shape[-1]),
            mask_type=cudnn.MaskType.PADDING_CAUSAL if causal else cudnn.MaskType.PADDING,
            sliding_window_length=behind)
        assert isinstance(out, jax.Array), "its FP8 path alone returns the amaxes beside the output"
        return out

    out = on_attention_shards(local, query, key, value, offsets=(offsets, ("activation_batch", None)),
                              lengths=(lengths, ("activation_batch", None)))
    return out[:, :length] if pad else out


def _jax_nn(query, key, value, bias=None, mask=None, key_value_seq_lengths=None, *, causal: bool,
            sliding_window, implementation: Literal["xla", "cudnn"]):
    """jax.nn's attention of the call on its `implementation`, 'xla' or 'cudnn': a window of (l, r) keeps
    the l keys before the query and the r after it, the sides `window_sides` counts."""
    return jax.nn.dot_product_attention(
        query, key, value, bias=bias, mask=mask, is_causal=causal,
        key_value_seq_lengths=key_value_seq_lengths,
        local_window_size=None if sliding_window is None else window_sides(causal, sliding_window),
        implementation=implementation)


def flash_attention(query, key, value, causal: bool, sliding_window=None, sinks=None, segment_ids=None,
                    max_segments: int | None = None):
    """FlashAttention (dew_flash_attn, kernels/flash_attn) over `[B, S, H, D]`
    arrays at jax.nn's default scale: FlashAttention-3 on Hopper and
    FlashAttention-2 elsewhere. A window keeps the keys `window_sides` counts,
    and `sinks` `[H]` puts one value-free logit a head in each row's
    denominator. Packed rows, `segment_ids` `[B, S]` with at most
    `max_segments` documents a row, run as the kernel's varlen sequences: each
    document, and each row's padding after them, one sequence over the
    flattened tokens. Its causal mask is aligned to the last key, where
    jax.nn's is aligned to the first, so a causal call is square, or reads
    another sequence's documents, each document's queries aligned to its last
    keys (`CrossDocuments`), which it orders by id. On a mesh it
    runs per shard (`on_attention_shards`). What it takes is its requirements'
    (`attention_kernels.FLASH_SUPPORTS`), which the selector holds a call to before it runs here."""
    flash = importlib.import_module('dew_flash_attn')
    # The GPU the call lowers for, a compile-only one's where a step compiles ahead (`flash_target`).
    flash.targeting(flash_target)
    window = (-1, -1) if sliding_window is None else window_sides(causal, sliding_window)

    def local(query, key, value, sinks=None, segment_ids=None, key_segment_ids=None):
        if segment_ids is None or max_segments is None:
            return flash.flash_mha(query, key, value, is_causal=causal, window_size=window, sinks=sinks)
        rows, length = segment_ids.shape
        order = None
        if key_segment_ids is not None:
            # Another sequence's documents run as packed sequences in id order, padding after them:
            # the keys arrive so (a cache's), and the queries go so and come back in their own.
            order = query_order(segment_ids)
            query = jnp.take_along_axis(query, order[:, :, None, None], axis=1)
            segment_ids = jnp.take_along_axis(segment_ids, order, axis=1)
        flat = (query.reshape(rows * length, *query.shape[2:]),
                *(x.reshape(-1, *x.shape[2:]) for x in (key, value)))
        if key_segment_ids is None:
            # A call's own documents are its runs, whatever their ids (`own_runs`).
            begins, firsts = own_runs(segment_ids, max_segments + 1)
            offsets, own_keys = cu_seqlens(begins, rows * (max_segments + 1), firsts=firsts), {}
        else:
            # Another sequence's documents pair with the queries' by id, sequence i each side's
            # document i. FA3 takes a positive bound on the keys' lengths, which an empty key array
            # has none of.
            offsets, key_offsets = (document_offsets(ids, max_segments)
                                    for ids in (segment_ids, key_segment_ids))
            own_keys = {"key_cu_seqlens": key_offsets, "key_max_seqlen": max(1, key_segment_ids.shape[1])}
        out = flash.flash_mha_varlen(*flat, offsets, length, is_causal=causal, window_size=window,
                                     sinks=sinks, **own_keys)
        out = out.reshape(rows, length, *out.shape[1:])
        if order is None:
            return out
        back = jnp.zeros_like(order).at[jnp.arange(rows)[:, None], order].set(jnp.arange(length)[None, :])
        return jnp.take_along_axis(out, back[:, :, None, None], axis=1)

    queries, keys = (None, None) if segment_ids is None else document_ids(segment_ids)
    if queries is not None and keys is not None and (
            query.shape[:-2] != queries.shape or key.shape[:-2] != keys.shape
            or value.shape[:-2] != keys.shape):
        # Packed rows run flattened into one run of tokens, where rows of another count or length can
        # flatten to as many tokens and be read as the next row's.
        raise ValueError(
            f"packed flash attention reads each token by its document's id: queries {query.shape[:-2]} "
            f"beside ids {queries.shape}, keys {key.shape[:-2]} and values {value.shape[:-2]} beside ids "
            f"{keys.shape}")
    return on_attention_shards(local, query, key, value, sinks=(sinks, ("activation_heads",)),
                      segment_ids=(queries, ("activation_batch", None)),
                      key_segment_ids=(keys if isinstance(segment_ids, CrossDocuments) else None,
                                       ("activation_batch", None)))


def _triton_tile(query, resident, streamed, config, *, backward, measured, causal=False):
    """Fit tokamax's power-of-two tiles to one block's shared memory.

    Both VJP sweeps hold two operand panels on each axis (K/V and Q/dO), a transposed
    probability tile and three pipelined fp32 row statistics. Forward holds Q beside
    the staged K/V panels. The Pallas loads pad the head width to a power of two.
    Keep the resident axis a multiple of the inner one on the causal VJP diagonal.
    """
    from jax.experimental import pallas as pl

    from .kernels.targets import WARP_PRODUCT_ROWS

    target = generation.gpu_target()
    budget = generation.shared_budget(target)
    sm = target.multiprocessor
    threads = config.num_warps * sm.warp_threads
    word = jnp.dtype(jnp.float32).itemsize
    registers = word * min(sm.block_registers, threads * sm.thread_registers)
    stages = config.num_stages
    size = query.dtype.itemsize
    width = pl.next_power_of_2(query.shape[-1])
    panel, accumulator = width * size, width * word
    if causal:
        # The masked half-tiles stop at a full tile boundary. An asymmetric tune
        # in the other direction would skip part of dQ or repeat part of dK/dV.
        streamed = math.gcd(resident, streamed)
    while resident > 1 or streamed > 1:
        if backward:
            panels = 2 * (resident + streamed * max(1, stages - 1))
            stats = 3 * streamed * (stages - 1) * word
            # dK/dV holds K, V and both sums. Q, dO and its transpose feed the
            # products that form P, dP, dS and their transposed tiles.
            live = 2 * resident * (panel + accumulator) + 3 * streamed * panel
            live += 4 * resident * streamed * word
        else:
            panels = resident + streamed * stages
            stats = resident * (stages - 1) * size
            # Q and the running sum stay live across the loop. Budget each
            # pipelined K/V load and the transpose feeding QK, beside S and P.
            live = resident * (panel + accumulator) + 3 * streamed * panel * stages
            live += 2 * resident * streamed * word
        # A measured tile already paid for its register pressure. Only shrink an
        # unmeasured one for it, down to one warp product on each axis.
        fits = measured or live <= registers or max(resident, streamed) <= WARP_PRODUCT_ROWS
        if fits and panels * panel + resident * streamed * size + stats <= budget:
            break
        if not fits and not backward:
            # Keep the forward's tile aspect as the QK and PV products
            # shrink together. A narrow K tile alone replicates its fragment
            # over the query warps, spilling even at a half-full register file.
            resident = max(resident // 2, WARP_PRODUCT_ROWS)
            streamed = max(streamed // 2, WARP_PRODUCT_ROWS)
        elif resident > streamed:
            resident //= 2
        else:
            streamed //= 2
    return resident, streamed


def _triton_selected(op, operands, *, backward, **options):
    """Ask the original op about the actual AD arm and batch, then fit the selected config."""
    import tokamax
    from tokamax._src.batching import capture_batched_args

    @capture_batched_args
    def selected(*values, batched_args):
        bound = op.bind(*batched_args.args, **options)
        if tokamax.config.autotuning_cache_miss_fallback.value == "heuristics":
            timings = bound.cached_autotuning_data
            measured = timings is not None and bool(timings.items())
            config = timings.fastest_config if measured else bound.heuristics_config
        else:
            config, measured = bound.default_config, True
        fit = functools.partial(_triton_tile, config=config, backward=backward, measured=measured)
        if backward:
            query = values[3]
            mask = options["mask"]
            causal = mask is not None and mask.is_causal
            n1, m1 = fit(query, config.block_n1, config.block_m1, causal=causal)
            m2, n2 = fit(query, config.block_m2, config.block_n2, causal=causal)
            tile = dataclasses.replace(config, block_m1=m1, block_n1=n1, block_m2=m2, block_n2=n2)
        else:
            q, k = fit(values[0], config.block_q, config.block_k)
            tile = dataclasses.replace(config, block_q=q, block_k=k)
        output = op.replace(config=tile)(*values, **options)
        if options.get("return_residuals"):
            # Tokamax batches the saved operands with the result. In particular a key
            # shared across mapped queries is batched when its pullback is tuned.
            out, residuals = output
            return out, (residuals, out, *values)
        return output

    return selected(*operands)


def triton_attention(query, key, value, causal: bool):
    """tokamax's Pallas-Triton flash kernel over `[B, S, H, D]` arrays, with the selected
    forward and backward tiles fitted to the GPU and jax.nn's default scale of 1/sqrt(D).

    It takes grouped key heads and any length itself. A Pallas call has no
    partitioning rule, so on a mesh it runs per shard (`on_attention_shards`).

    The queries reach it scaled once, at its scale 1: its forward and dQ
    sweep scale the queries but its dK/dV sweep the keys (tokamax 0.0.15,
    pallas_triton_vjp), so at large logits that sweep's scores round apart
    from the forward's and the weights it rebuilds from the forward's
    residuals diverge exponentially at large logits.
    """
    from tokamax._src.ops.attention.pallas_triton import PallasTritonFlashAttention

    op = PallasTritonFlashAttention()
    options = {"logits_scale": 1., "is_causal": causal, "precision": None}

    def primal(q, k, v):
        return _triton_selected(op, (q, k, v), backward=False, **options)

    def forward(q, k, v):
        return _triton_selected(op, (q, k, v), backward=False, return_residuals=True, **options)

    def backward(saved, dout):
        residuals, out, q, k, v = saved
        bound = op.bind(q, k, v, **options)
        grads = _triton_selected(op.vjp, (residuals, out, dout, q, k, v), backward=True, **bound.kwargs)
        return grads["q"], grads["k"], grads["v"]

    local = bind(Statement("test_a_fused_attention_kernel_holds_every_order", law=Reverse(forward, backward)),
                 Realization(primal, kind=KernelGlue()))
    return on_attention_shards(local, query * query.shape[-1] ** -0.5, key, value)


def products_precision(dtype, precision) -> str:
    """The precision Rime's attention launches multiply a call's queries of `dtype` at `precision` (stated, or
    the run's, `precision_values.effective_precision`) by: "highest" for fp32 operands a call declares IEEE
    fp32 products of, its fp32 operands split into TF32 parts, else "default", TF32's for fp32 operands. Their
    launches, their planner's question and their meaning take it alike."""
    fp32 = jnp.dtype(dtype) == jnp.float32 and declares_fp32_products(effective_precision(precision))
    return "highest" if fp32 else "default"


def _planned_by_its_caller(sm: str) -> None:
    """The planner's verdict on a call whose caller plans the launches it runs itself (`attention_case`'s
    `planned`): none of its own to ask."""
    del sm


def _kernel_bias(bias, keys: int, resolved: str):
    """The bias the call's kernel (`resolved`) takes, one rule for its dispatch and Rime's planner probe
    (`_rime_declined`): Rime's launch a route's as its band and any other as it is, outside a forward-mode
    block; every other kernel, and Rime's within one, its dense form (`dense_bias`)."""
    if resolved != 'rime' or _cache.FORWARD_MODE_ATTENTION.value:
        return dense_bias(bias, keys)
    return bias.band() if isinstance(bias, RouteBias) else bias


def _hooked_output(output_hook: Hook | None, fill) -> bool:
    """Whether the call's kernel takes its output hook, one rule for its dispatch and Rime's planner probe
    (`_rime_declined`): a declared entrywise one (`hooks.declared_entrywise`, a model's gate), on a call of no
    fill outside a forward-mode block."""
    from dew.nn.kernels.hooks import declared_entrywise

    return (output_hook is not None and fill is None and not _cache.FORWARD_MODE_ATTENTION.value
            and declared_entrywise(output_hook.fn))


def _rime_declined(query, key, value, *, causal: bool, sliding_window, bias, dropout: bool, filled: bool,
                   in_key: bool, prologues, output_hook: Hook | None,
                   **operands) -> Callable[[str], str | None]:
    """Why Rime's planner on a target declines a call's own launches (`composites.verdict`, keyed by the
    launch itself: what it closes over), asked once for every call alike: `rime_attention` of its operands
    as its dispatch hands Rime's route them (its prologues kept for the launch, `_prologues_kept`; a route
    bias as its band; the output hook the dispatch hands the launch, whose gate it takes; a fill's statics
    and a dropping call's at an abstract seed and its places), forward and, for operands of one batch,
    reverse, traced abstractly in the call's own mesh context, so that each device's launches are planned at
    its shard's shapes and its target's facts. None where the planner takes every one."""
    from dew._rime import composites

    fill = 0.0 if filled else None
    output = output_hook if _hooked_output(output_hook, fill) else None
    launched_bias = _kernel_bias(bias, key.shape[-3], 'rime')
    seed = jax.ShapeDtypeStruct((2,), jnp.uint32) if dropout else None

    def step(query, key, value, seed):
        query, key, kept, keyed = _prologues_kept(query, key, prologues, 'rime', fill=fill, in_key=in_key)

        def attended(query, key, value):
            return rime_attention(query, key, value, causal, sliding_window, bias=launched_bias, fill=fill,
                                  in_key=keyed, prologues=kept, output=output,
                                  dropout_rate=0.5 if dropout else 0.0, dropout_seed=seed, **operands)

        if jnp.shape(query)[:-3] != jnp.shape(key)[:-3]:
            # Queries reading keys of other rows (a server's rows over a pool's) are a forward alone: the
            # launch's reverse takes operands of one batch.
            return attended(query, key, value)
        out, pull = jax.vjp(attended, query, key, value)
        return out, pull(out)

    return lambda sm: composites.verdict(sm, step, step, query, key, value, seed)


def rime_attention(query, key, value, causal: bool, sliding_window, *, sinks, softcap, segment_ids,
                   lengths, starts, block_groups=None, image_groups=None, key_valid=None, key_runs=None,
                   places=None, query_slots=None, dropout_rate=0.0, dropout_seed=None,
                   dropout_places=None, bias=None, fill: float | None = None, in_key: bool = False,
                   prologues: tuple[Hook, Hook] | None = None, output: Hook | None = None,
                   decoding: bool = False, precision=None, key_sources: int | None = None):
    """The call on Rime's launch (`attention_rime.attend`) over its visibility as spans (`key_spans`): its
    causality, window, documents (`segment_ids`, or `CrossDocuments` aligned to their last keys), key lengths
    and starts, block and image groups, and key validity and counted places, with probability dropout at
    `dropout_rate` drawn from `dropout_seed` at the call's global places. A softcap caps each logit; a
    `bias` is added after it in Rime's form of its terms (`composites.Bias`): one a key's `[B or 1, H or 1, 1,
    K]` (ALiBi's, over the keys' logical places), a dense one `[B or 1, H or 1, Q, K]`, a `SeparableBias`'s
    query and key terms (FoX's), a band's values beside their origins; sinks are a logit of no value a head
    or a query and head. A `fill` (`mask_fill`) is every hidden key's logit; a call that hides no key, a
    fill's among them, reads a row of no mass NaN, as jax.nn's softmax does (`KeySpans.excluded`). Its
    query prologue (QK-norm, RoPE) and its `output` gate run in the launch, its keys normed before it and
    rotated as it is launched (`rope.rime_prologues`, `_rime_gate`); a quantized model's call takes its
    prologues and gate in XLA around Rime's quantized launch, whose rule quantizes the prologued operands. A
    decode step the decode selector chose (`decoding`, `attention_kernels.DECODE`) runs Rime's decode
    launches over its keys as a dense cache (`attention_rime.decode`), its prologues and gate in XLA around
    them. On a mesh it runs per shard (`on_attention_shards`): the key heads repeat until the
    tensor axes split them, the sinks split with their heads, and the ids, lengths, starts, groups,
    validity and places with their rows. Its requirements (`attention_kernels.RIME_SUPPORTS`) keep it off a
    sharded sequence axis. An fp32 call declaring IEEE fp32 products (`precision`, stated or the run's)
    computes at the launch's highest precision (`products_precision`).
    """
    from dew._rime import composites
    from dew.nn.kernels.hooks import output_hooked_rows, prologued

    from . import attention_rime
    from .activations import Gated
    from .rope import rime_prologues

    if sinks is not None and sinks.shape not in ((query.shape[2],), query.shape[:3]):
        raise ValueError(f"sinks hold one logit a query head, or one a query and head, got {sinks.shape}")
    quantized = quantized_rule(sinks is not None, bool(dropout_rate))
    if quantized == 'reference':
        raise ValueError("Rime's quantized launch computes a quantized model's attention under an int8 rule "
                         "of Qwix's dynamic absmax, no sinks and no dropout; the reference path computes the "
                         "rest")

    def local(query, key, value, sinks=None, segment_ids=None, lengths=None, starts=None,
              block_groups=None, image_groups=None, key_valid=None, key_runs=None, places=None,
              query_slots=None, global_rows=None, global_heads=None, seed=None, bias=None, rows_bias=None,
              columns_bias=None, band_values=None, band_origins=None, **prologue_sides):
        batch, queries, keys = query.shape[0], query.shape[1], key.shape[1]
        spans = key_spans(queries, keys, causal, sliding_window, segment_ids, lengths, starts,
                          block_groups=block_groups, image_groups=image_groups, key_valid=key_valid,
                          key_runs=key_runs, places=places, query_slots=query_slots, rows=batch)
        dropping = _rime_dropping(dropout_rate, seed, dropout_places, global_rows, global_heads)
        form = _rime_bias(bias, rows_bias, columns_bias, band_values, band_origins)
        # The reference path's exclusion (`reference_attention`'s `excluded`, `KeySpans.excluded`): a fill's
        # call hides no key.
        spans = dataclasses.replace(spans, excluded=spans.form != "full" and fill is None)
        sites = ("query", "key")
        hooks = None if prologues is None else tuple(
            _sided(hook, site, prologue_sides) for site, hook in zip(sites, prologues, strict=True))
        gate = None if output is None else _sided(output, "output", prologue_sides)
        if quantized:
            from . import attention_quantized

            # A quantized model's products on Rime's quantized launch (A3), of its prologued operands.
            if hooks is not None:
                query = prologued(query, hooks[0].fn, hooks[0].sides)
                key = prologued(key, hooks[1].fn, hooks[1].sides)
            out = attention_quantized.attend(query, key, value, spans, bias=form, softcap=softcap, fill=fill)
            return (out if gate is None else output_hooked_rows(out, gate.fn, gate.sides)).astype(value.dtype)
        if decoding:
            if hooks is not None:
                query = prologued(query, hooks[0].fn, hooks[0].sides)
                key = prologued(key, hooks[1].fn, hooks[1].sides)
            keyed = in_key and (hooks is None or hooks[1].fn is None)
            cache = composites.DecodeCache(key, None if keyed else value,
                                           value_dim=value.shape[-1] if keyed else None)
            out = attention_rime.decode(query, cache, spans, sinks=sinks, softcap=softcap,
                                        precision=precision)
            return (out if gate is None else output_hooked_rows(out, gate.fn, gate.sides)).astype(value.dtype)
        fused, keyed = {}, in_key
        if hooks is not None:
            launched = rime_prologues(hooks[0], hooks[1], query, key)
            query, key = launched.query, launched.key
            keyed = in_key and _values_kept(launched, value.shape[-1])
            fused = {"prologue": launched.prologue, "key_angles": launched.key_angles,
                     "key_rope": launched.key_rope, "scale": query.shape[-1] ** -0.5 * launched.factor}
        # Rime's launch gates its output (`_rime_gate`); any other entrywise hook its output takes past it.
        launched_gate = (_rime_gate(gate.fn, gate.sides) if gate is not None and isinstance(gate.fn, Gated)
                         else None)
        width, products = value.shape[-1] if keyed else None, products_precision(query.dtype, precision)
        rounded = (gate is None or launched_gate is not None) and value.dtype == query.dtype
        if key_sources is not None and spans.bits is None and spans.lengths is None:
            out = attention_rime.attend_apart(query, key, None if keyed else value, spans, key_sources,
                                              dropping, sinks, launched_gate, bias=form, softcap=softcap,
                                              fill=fill, value_dim=width, precision=products, fused=fused)
        else:
            out, _ = attention_rime.attend(query, key, None if keyed else value, spans, bias=form, fill=fill,
                                           dropout=dropping, sinks=sinks, softcap=softcap, value_dim=width,
                                           gate=launched_gate, precision=products, rounded=rounded, **fused)
        if gate is not None and launched_gate is None:
            out = output_hooked_rows(out, gate.fn, gate.sides)
        return out.astype(value.dtype)
    # Rime's launches have no partitioning rule, so each shard runs them on its own rows and heads. A
    # dropping call's draw takes each shard's global rows and heads from the query's own split
    # (`on_attention_shards`'s coordinates), so it does not depend on the mesh or on the rules of the other
    # axes.
    def split(name: str, held) -> tuple:
        # Each visibility id split on its rank's axes (`visibility_axes`): a shared one whole.
        return held, None if held is None else visibility_axes(name, held)

    return on_attention_shards(local, query, key, value, coordinates=dropout_seed is not None,
                      sinks=(sinks, ("activation_heads",) if sinks is None or sinks.ndim == 1
                             else ("activation_batch", "activation_length", "activation_heads")),
                      segment_ids=split("segment_ids", segment_ids),
                      lengths=split("key_value_seq_lengths", lengths),
                      starts=split("key_value_seq_starts", starts),
                      block_groups=split("block_groups", block_groups),
                      image_groups=split("image_groups", image_groups),
                      key_valid=split("key_valid", key_valid),
                      key_runs=split("key_runs", key_runs), places=split("places", places),
                      query_slots=split("query_slots", query_slots), seed=(dropout_seed, (None,)),
                      **_bias_sides(bias, query.shape[1], key.shape[1]), **_side_shards(prologues, output))


def _rime_dropping(rate: float, seed, places, rows, heads) -> "composites.Dropping | None":
    """A dropping call's draw on Rime's launch at `rate` from `seed`, at the call's global places: a
    sequence exchange's slice's (`attention_rime.DropPlaces`), else its shard's global `rows` and `heads`."""
    from dew._rime import composites

    if seed is not None and places is not None:
        return composites.Dropping(rate, seed, places.rows, places.heads, places.queries, places.keys)
    if seed is not None and rows is not None and heads is not None:
        return composites.Dropping(rate, seed, rows, heads)
    return None


def _rime_bias(bias, rows_bias, columns_bias, band_values, band_origins) -> "composites.Bias | None":
    """A call's bias in Rime's form of its terms (`composites.Bias`), from its shard's sides
    (`_bias_sides`): a separable bias's query and key terms, a band's values beside their origins, a key's
    `[B or 1, H or 1, K]` or a dense one."""
    from dew._rime import composites

    if rows_bias is not None and columns_bias is not None:
        return composites.Bias("separable", (rows_bias, columns_bias))
    if band_values is not None and band_origins is not None:
        return composites.Bias("band", (band_values,), band_origins)
    if bias is None:
        return None
    if bias.shape[2] == 1:
        return composites.Bias("key", (bias[:, :, 0],))
    return composites.Bias("dense", (bias,))


def _bias_sides(bias, queries: int, keys: int) -> dict:
    """A call's bias as `on_attention_shards` splits it, each side beside its axes: a dense bias broadcast
    over its keys, a separable bias's query and key terms, a band's values and their origins. One query's
    band broadcast over the call's queries is its key vector written out, O(K), as every route reads it
    (`BandBias.dense`), each query its one row's."""
    if isinstance(bias, BandBias) and bias.values.shape[2] == 1 and queries > 1:
        bias = bias.dense(keys)
    separable = bias if isinstance(bias, SeparableBias) else None
    banded = bias if isinstance(bias, BandBias) else None
    dense = None if isinstance(bias, SeparableBias | BandBias) else bias
    origins = None if banded is None else banded.origins
    return {"bias": (None if dense is None else jnp.broadcast_to(dense, (*jnp.shape(dense)[:3], keys)),
                     _bias_axes(dense)),
            "rows_bias": (None if separable is None else separable.rows,
                          _bias_axes(None if separable is None else separable.rows)[:3]),
            "columns_bias": (None if separable is None else separable.columns,
                             _bias_axes(None if separable is None else separable.columns)[:3]),
            "band_values": (None if banded is None else banded.values,
                            _bias_axes(None if banded is None else banded.values)),
            "band_origins": (origins, ("activation_batch" if origins is not None and origins.shape[0] > 1
                                       else None, None))}


def _values_kept(launched: "RimePrologued", width: int) -> bool:
    """Whether the keys `launched` gives Rime's launch hold the call's values as their leading `width`
    columns still: keys as given (`RimePrologued.keys_as_given`), rotated in no column of those."""
    if not launched.keys_as_given or launched.key_angles is None:
        return launched.keys_as_given
    spared = launched.key.shape[-1] - 2 * launched.key_angles[0].shape[-1]
    return launched.key_rope[1] == "trailing" and spared >= width


def _rime_gate(gated: "Gated", sides: tuple[Side, ...]) -> "composites.Gate":
    """An output gate (`activations.Gated`, over its one side's values) as Rime's launch takes it, in its
    epilogue."""
    from dew._rime import composites

    (side,) = sides
    return composites.Gate(side.value, gated.activation)


def _sided(hook: Hook, site: str, sides: dict) -> Hook:
    """`hook` over its sides as a shard holds them (`sides`, named for `site` and place, `_side_shards`)."""
    return Hook(hook.fn, tuple(Side(sides[f"{site}_{n}"], side.axes) for n, side in enumerate(hook.sides)))


def _side_shards(prologues: tuple[Hook, Hook] | None, output: Hook | None) -> dict:
    """A Rime call's prologues' and output hook's sides as `on_attention_shards` takes them, each named
    for its site and place (`rime_attention`'s `local` rebuilds them): a batch or head extent above one
    split as the call's rows or query heads, a shared one (1) and every other axis whole."""
    names = {"batch": "activation_batch", "heads": "activation_heads"}

    def axes(side: Side) -> tuple[str | None, ...]:
        extents = zip(side.axes, jnp.shape(side.value), strict=True)
        return tuple(names.get(axis) if extent > 1 else None for axis, extent in extents)

    sites = [*(() if prologues is None else zip(("query", "key"), prologues, strict=True)),
             *(() if output is None else (("output", output),))]
    return {f"{site}_{n}": (side.value, axes(side))
            for site, hook in sites for n, side in enumerate(hook.sides)}


def _bias_axes(bias: jax.Array | None) -> tuple[str | None, ...]:
    """A Rime call's bias's axes on the mesh: its batch rows and heads split with the call's where it
    holds one a row and a head, and shared whole where it holds one for them all (`hooks.shared_place`:
    T5's `[1, H, Q, K]` table read by every row, never broadcast); none for a call without one. A
    `SeparableBias`'s term, `[B or 1, H or 1, Q or K]`, takes the first three."""
    if bias is None:
        return (None,) * 4
    rows, heads = jnp.shape(bias)[:2]
    return ("activation_batch" if rows > 1 else None, "activation_heads" if heads > 1 else None, None, None)


def weighted_values(equation, weights, value, *, precision=None) -> jax.Array:
    """The probability-value product, with the probabilities in the value's dtype.

    An fp32 softmax leaves fp32 probabilities, and `jnp.einsum` promotes to
    the wider operand, so multiplying them by a bf16 value would run both
    sides at the fp32 rate - forward and backward, since the product's
    cotangent is then fp32 too. Rounding the probabilities first is what
    `jax.nn.dot_product_attention` does on its own xla path
    (`probs.astype(key.dtype)`), so the two paths multiply alike; the softmax
    that produced them still reduced in fp32, which is where the precision
    was needed.

    `equation` is flax's value product, '...hqk,...khd->...qhd'; a CPU under
    Dew's tests sums an fp32 one in float64 and rounds once (`precision.accumulated`).
    A CPU's fp32 product over more keys than `VALUE_BLOCK`, summed in fp32, sums
    each block of keys apart and joins the blocks' sums (`fp32_sum`): one dot over a long fp32 sum
    accumulates more rounding error than blocked CPU summation. The one dot stays where its sum is already one
    float64 sum rounded once (`precision.sums_in_float64`), on an accelerator,
    for a 16-bit product, and where a mesh's Explicit axes split the keys (a
    block of them need not divide the split). jax.nn's xla attention, which
    takes it in one dot, hands a CPU's fp32 call over more keys to the
    reference path that forms it here (`attention_kernels.XLA_SUPPORTS`).
    """
    if equation != '...hqk,...khd->...qhd':
        raise ValueError(f"weighted_values takes flax's value product, got {equation!r}")
    weights = weights.astype(value.dtype)
    keys = value.shape[-3]
    split = [jax.typeof(value).sharding.spec, jax.typeof(weights).sharding.spec]
    keys_split = any(len(spec) > axis and spec[axis] is not None
                     for spec, axis in zip(split, (value.ndim - 3, weights.ndim - 1), strict=True))
    if (value.dtype != jnp.float32 or keys <= VALUE_BLOCK or keys_split
            or sums_in_float64(weights, value)):
        return float32_einsum(equation, weights, value, precision=precision)

    def whole(weights, value):
        return float32_einsum(equation, weights, value, precision=precision)

    def blocked(weights, value):
        sums = [float32_einsum(equation, weights[..., start:start + VALUE_BLOCK],
                               value[..., start:start + VALUE_BLOCK, :, :], precision=precision)
                for start in range(0, keys, VALUE_BLOCK)]
        return fp32_sum(jnp.stack(sums), (0,))

    # Called eagerly, dispatch on the operands' committed platform rather than the ambient default.
    with committed_context((weights, value)):
        return jax.lax.platform_dependent(weights, value, cpu=blocked, default=whole)


class Products(NamedTuple):
    """`reference_attention`'s two products apart, as a kernel's portable rule states each (Splash's,
    `_splash_portable`): the logits' precision (`scores`), their sums' dtype where it names one (`logits`:
    the query's and key's own operands, fp32 sums), the value product's precision (`values`), and its dtype
    where it names one (`weighted`: the weights unrounded and the values widened to it, the query and key
    left in theirs)."""

    scores: jax.lax.PrecisionLike
    values: jax.lax.PrecisionLike
    logits: DTypeLike | None = None
    weighted: DTypeLike | None = None


def scaled_operands(query: jax.Array, key: jax.Array, *, wide_logits: bool = False,
                    scale_logits: bool = False,
                    query_scale: float | None = None) -> tuple[jax.Array, jax.Array]:
    """The query and key the reference path's logits are the product of (`reference_attention`), in their
    common dtype: widened to fp32 under `wide_logits`, as they are under `scale_logits` (both scaled with
    their product, `scored`), else the query scaled first in its dtype, by 1/sqrt(D) or `query_scale`."""
    dtype = query.dtype
    if wide_logits:
        return query.astype(at_least_fp32(dtype)), key.astype(at_least_fp32(dtype))
    if scale_logits:
        return query, key
    if query_scale is None:
        return query / jnp.sqrt(query.shape[-1]).astype(dtype), key
    return query * jnp.asarray(query_scale, dtype), key


def unscaled_scores(subscripts: str, query: jax.Array, key: jax.Array, *, precision, dtype,
                    scale_logits: bool = False) -> jax.Array:
    """The reference path's product of `scaled_operands`' query and key (`reference_attention`), `dtype`
    the call's operands' own before `scaled_operands` widened any: at the scores' precision (`Products`),
    its sums in the logits' dtype; under `scale_logits` jax.nn's fp32 sums at the dot algorithm it names for
    `dtype`'s 16-bit operands (`_jax_nn_algorithm`, read off `dtype`, never the widened operands': a bf16
    call's preset kept under wide logits too), never rounded to their dtype."""
    keywords, plain = _scores_dot(precision, dtype, scale_logits)
    return (jnp.einsum if plain else float32_einsum)(subscripts, query, key, **keywords)


def _scores_dot(precision, dtype, scale_logits: bool) -> tuple[dict, bool]:
    """`unscaled_scores`' dot: its einsum's precision and preferred type, and whether jax.nn's own einsum
    takes them (a 16-bit call's named dot algorithm under `scale_logits`) rather than Dew's products."""
    products = precision if isinstance(precision, Products) else Products(precision, precision)
    formed = at_least_fp32(dtype) if scale_logits else products.logits
    algorithm = _jax_nn_algorithm(dtype, products.scores) if scale_logits else None
    if algorithm is None:
        return {"precision": products.scores, "preferred_element_type": formed}, False
    return {"precision": algorithm, "preferred_element_type": formed}, True


def scored(subscripts: str, query: jax.Array, key: jax.Array, *, precision, dtype, wide_logits: bool = False,
           scale_logits: bool = False, query_scale: float | None = None) -> jax.Array:
    """The reference path's logits of `scaled_operands`' query and key (`reference_attention`), `dtype` the
    call's operands' own: their product (`unscaled_scores`), then under `wide_logits` or `scale_logits` the
    call's scale, 1/sqrt(D) or `query_scale`: jax.nn's form as jax.nn writes it, op for op, which a program's
    own attention written out is equal to."""

    def product(query, key):
        return unscaled_scores(subscripts, query, key, precision=precision, dtype=dtype,
                               scale_logits=scale_logits)

    if not (wide_logits or scale_logits):
        return product(query, key)
    return product(query, key) * (query.shape[-1] ** -0.5 if query_scale is None else query_scale)


def reference_scores(query: jax.Array, key: jax.Array, subscripts: str, *, precision=None,
                     wide_logits: bool = False, scale_logits: bool = False) -> jax.Array:
    """The reference path's logits of `query` and `key` (`reference_attention`), formed as it forms them,
    operand scaling, product and scale after: a computation that trains toward the attention's own weights
    reads its logits here (MSA's teacher off Rime's walk, `block_sparse.msa_scores`)."""
    dtype = query.dtype
    query, key = scaled_operands(query, key, wide_logits=wide_logits, scale_logits=scale_logits)
    return scored(subscripts, query, key, precision=precision, dtype=dtype, wide_logits=wide_logits,
                  scale_logits=scale_logits)


def reference_attention(query, key, value, *, mask=None, bias=None, sinks=None, softcap=None, dtype=None,
                        precision=None, force_fp32_for_softmax=True, dropout_rate=0.0, dropout_seed=None,
                        dropout_places=None, wide_logits=False, scale_logits=False, mask_fill=None,
                        query_scale=None, logit_floor=None, skipped=None, excluded=False):
    """Attend over [B, S, H, D] in plain XLA ops, every score policy on one pipeline.

    It is flax's reference attention, op for op: the query scaled by
    1/sqrt(D) in its dtype, the logits, the additive `bias`, the structural
    `mask`, the softmax (in at least fp32 under `force_fp32_for_softmax`), a
    probability draw at `dropout_rate` from `dropout_seed`, each weight its own
    (at its global places where a sequence exchange holds a slice of the call,
    `dropout_places`), and the value product (`weighted_values`). Gemma 2's `softcap` squashes the
    scaled logits into (-softcap, softcap) before the bias and mask
    (modeling_gemma2.py:192-208), and `sinks` `[H]` put one value-free logit
    per head in the softmax's denominator (`sink_softmax`). Keys and values
    may carry fewer heads. Without sinks they repeat to the query's, as flax
    repeats them, which keeps flax's rounding, but in jax.nn's form
    (`scale_logits`), whose query heads group over their key head as jax.nn's
    do (`_grouped_as_jax_nn`) where the values share the keys' heads (a call
    whose values carry the query's heads, as Z-Image's joint attention's, has
    no group of jax.nn's to match); with sinks the query heads
    group over their key head and no key or value repeats, as the decode
    selector (`attention_kernels.decodes`) needs where it routes a sink
    layer here rather than to Rime's decode, which takes sinks on a
    GPU. `wide_logits` computes the logits from the query and keys widened to
    at least fp32 and scales them after the product, as DeepSeek V4 does
    (modeling_deepseek_v4.py:708-736); the value product stays in the inputs'
    dtype. `scale_logits` forms the logits of the query and keys in their own
    dtype as fp32 (the product's preferred type, at the dot algorithm jax.nn
    names for 16-bit operands, `_jax_nn_algorithm`) and scales them after it, by
    `D ** -0.5` in fp32, the mask and softmax reading them in fp32: jax.nn's xla
    form (`jax.nn.dot_product_attention`) and the fused kernels' own, where
    flax's scales the query before the product and rounds its logits to its
    dtype. `mask_fill`, a float, is every masked logit, `where(mask, logits,
    mask_fill)` before the softmax, as jax.nn's `_apply_masks` fills (its
    -0.7 times fp32's largest) and a written-out program its own (-inf, its
    dtype's least); None fills as flax does, its dtype's least, and -inf beside
    sinks. `excluded`, where `mask_fill` is None, weighs a masked key nothing
    (-inf) and a masked row of no mass (every logit -inf) zero, as Rime's attention and the kernels
    exclude it: a visible key whose own logit is its dtype's least is never
    tied by a masked one, and a visible score that is not a number stays one.

    A kernel's portable rule states its own walk (Splash's, `splash._splash_portable`):
    `query_scale`, the scale its query takes in place of `D ** -0.5` (1 where the query comes scaled);
    `logit_floor`, its softmax's starting maximum (`m = max(m, floor)`, a walk's start, beneath which a
    logit's weight underflows: a mask fill of 0 over logits of -200 weighs zero, not their mean), the sinks'
    own where it has them; `skipped` `[H or 1, Q // b, K]`, the keys a query block of `b` rows never visits
    (a tile a block-sparse walk skips), -inf after the mask fill and zeroed out of the keys and values each
    block's products read, so a skipped key's non-finite value or tangent never forms `0 * NaN`, a row of no
    weight left 0; and `precision` its two products' apart (`Products`).
    """
    from .attention_rime import dropout_keep

    products = precision if isinstance(precision, Products) else Products(precision, precision)
    values_precision = products.values
    if products.weighted is None:
        query, key, value = promote_dtype(query, key, value, dtype=dtype)
    else:
        (query, key), value = promote_dtype(query, key, dtype=dtype), value.astype(products.weighted)
    dtype = query.dtype
    *rows, length, heads, width = query.shape
    kv_heads, keys = key.shape[-2], key.shape[-3]
    grouped = kv_heads != heads and value.shape[-2] == kv_heads
    if (scale_logits and sinks is None and not dropout_rate and grouped and skipped is None
            and query_scale is None and logit_floor is None and products.weighted is None):
        attend = functools.partial(reference_attention, softcap=softcap, precision=precision,
                                   force_fp32_for_softmax=force_fp32_for_softmax, wide_logits=wide_logits,
                                   scale_logits=True, mask_fill=mask_fill, excluded=excluded)
        return _grouped_as_jax_nn(attend, query, key, value, mask, bias)
    scaled_query, scoring = scaled_operands(query, key, wide_logits=wide_logits, scale_logits=scale_logits,
                                            query_scale=query_scale)
    logits_of = functools.partial(scored, precision=products, dtype=dtype, wide_logits=wide_logits,
                                  scale_logits=scale_logits, query_scale=query_scale)

    if skipped is not None:
        value, logits = _skipped_logits(logits_of, scaled_query, scoring, value, skipped)
    elif sinks is None:
        scoring, value = repeat_kv_heads(scoring, heads), repeat_kv_heads(value, heads)
        logits = logits_of('...qhd,...khd->...hqk', scaled_query, scoring)
    elif kv_heads == 1:
        # One key/value head: keep query heads as a free dim beside the rows instead of a size-one batch
        # dim, avoiding an extra query transpose in XLA.
        logits = logits_of('...tgd,...sd->...gts', scaled_query, scoring[..., 0, :])
    else:
        grouped = scaled_query.reshape(*rows, length, kv_heads, heads // kv_heads, width)
        logits = logits_of('...tkgd,...skd->...kgts', grouped, scoring).reshape(*rows, heads, length, keys)
    if softcap is not None:
        logits = capped_logits(logits, softcap)
    if bias is not None:
        logits = logits + bias
    weights = _weights(logits, mask=mask, mask_fill=mask_fill, skipped=skipped, sinks=sinks,
                       logit_floor=logit_floor, wide=force_fp32_for_softmax, dtype=dtype, excluded=excluded)
    if dropout_rate:
        if dropout_seed is None:
            raise ValueError("training attention dropout requires dropout_seed")
        # The keep bits are the draw's, shared with the kernels; the scale 1 / (1 - rate) takes the product's
        # wide dtype, rounded once from its double (a bf16 scale biases every kept weight).
        # The weights round once, to their dtype.
        wide = at_least_fp32(dtype)
        keep = dropout_keep(dropout_seed, dropout_rate, weights.shape, dropout_places)
        scale = jnp.asarray(1.0 / (1.0 - dropout_rate), wide)
        weights = (weights.astype(wide) * jnp.where(keep, scale, 0)).astype(dtype)
    return _weighted(weights, value, skipped=skipped, sinks=sinks, precision=values_precision)


def _weights(logits: jax.Array, *, mask, mask_fill, skipped, sinks, logit_floor, wide: bool, dtype,
             excluded: bool = False) -> jax.Array:
    """`reference_attention`'s weights of its `logits` `[..., H, Q, K]`: masked (`mask_fill`, -inf beside
    `sinks` or where `excluded`), a walk's `skipped` keys -inf after, then softmaxed beside the sinks, from
    `logit_floor`, or from the row's own maximum, in fp32 at least where `wide` (`force_fp32_for_softmax`).
    An `excluded` row of no mass (every logit -inf) of a masked call, sinkless and walked by none, weighs
    zero."""
    heads, length = logits.shape[-3], logits.shape[-2]
    empty = None
    if mask is not None:
        # Beside a sink a masked key is -inf, so it weighs nothing whatever the sink's logit: the sink
        # keeps every row's denominator finite. Without one the finite floor keeps a row every key
        # masks a number, as flax's does, unless `excluded`: its masked keys -inf.
        if mask_fill is None:
            mask_fill = -jnp.inf if sinks is not None or excluded else jnp.finfo(dtype).min
        # Cast scalar fills at the promoted dtype before `where` so Python floats emit typed constants
        # rather than an f32-to-bf16 convert (whose non-constant bf16 broadcast aborts LLVM AVX2 codegen
        # when fused with a widening convert). Preserve JAX's weak-float fp32 first rounding for finite
        # Python floats when x64 is off, while leaving array fills on normal promotion.
        if isinstance(mask_fill, (bool, int, float, np.generic)):
            promoted = jnp.result_type(logits, mask_fill)
            if type(mask_fill) is float and not jax.config.jax_enable_x64 and math.isfinite(mask_fill):
                with np.errstate(over="ignore"):
                    mask_fill = np.float32(mask_fill)
            mask_fill = jnp.asarray(mask_fill, promoted)
        logits = jnp.where(mask, logits, mask_fill)
    if excluded and mask is not None and sinks is None and logit_floor is None and skipped is None:
        # A masked row of no mass, every logit -inf (its keys masked, or a visible one's bias -inf),
        # softmaxed over a dummy row of 0 (finite, its gradient none) and weighed zero after, as the
        # launch's guarded reduction weighs it; a visible NaN score is the NaN it is. A call that hides no
        # key keeps jax.nn's softmax op for op, which a program's own attention written out is equal to.
        empty = jnp.all(logits == -jnp.inf, axis=-1, keepdims=True)
        logits = jnp.where(empty, jnp.zeros((), logits.dtype), logits)
    if skipped is not None:
        rows_per_block = length // skipped.shape[-2]
        logits = jnp.where(jnp.repeat(skipped, rows_per_block, axis=-2),
                           jnp.asarray(-jnp.inf, logits.dtype), logits)
    walked = logit_floor is not None or skipped is not None
    if sinks is not None and sinks.shape not in ((heads,), (*logits.shape[:-3], logits.shape[-2], heads)):
        raise ValueError(f"sinks hold one logit a query head, or one a query and head, got {sinks.shape}")
    if sinks is not None and not walked:
        widest = jnp.promote_types(logits.dtype, sinks.dtype)
        return sink_softmax(logits, sinks, at_least_fp32(widest) if wide else None)
    if walked:
        # A walk's softmax: from its starting maximum (the floor, the sink beside it), a row of no weight
        # none, never NaN, even when its sink and every key are -inf.
        widest = jnp.promote_types(logits.dtype, sinks.dtype) if sinks is not None else logits.dtype
        weights = _floored_softmax(logits.astype(at_least_fp32(widest)) if wide else logits,
                                   -jnp.inf if logit_floor is None else logit_floor, sinks)
        return weights if wide else weights.astype(dtype)
    if wide and dtype != jnp.float32:
        weights = jax.nn.softmax(logits.astype(at_least_fp32(dtype)))
    else:
        # A bias wider than the logits widens them; the softmax runs there and its weights round after.
        weights = jax.nn.softmax(logits).astype(dtype)
    return weights if empty is None else jnp.where(empty, jnp.zeros((), weights.dtype), weights)


def _weighted(weights: jax.Array, value: jax.Array, *, skipped, sinks, precision) -> jax.Array:
    """`reference_attention`'s output: its `weights` `[..., H, Q, K]` times `value` (`[..., K, KV, Dv]`, its
    heads repeated where it went through `repeat_kv_heads`), each query block's over the keys it visits where
    a walk `skipped` some, grouped by key head beside `sinks` (`[..., Q, H, Dv]`)."""
    if skipped is not None:
        heads, kv_heads = weights.shape[-3], value.shape[-2]
        if kv_heads == heads:
            return _by_query_block(
                lambda weights_of, visited: weighted_values(
                    '...hqk,...khd->...qhd', weights_of, _visited(visited, value), precision=precision),
                weights, skipped, query_axis=-2, out_axis=-3)
        # Grouped by key head (`_skipped_logits`' keys whole, a mask every head shares).
        *rows, _, length, keys = weights.shape
        grouped = weights.reshape(*rows, kv_heads, heads // kv_heads, length, keys)
        # The weights in the values' dtype, as `weighted_values` takes them, over the grouped product, its
        # key and group axes flattened in the product's own leading shape (rows broadcast).
        out = _by_query_block(
            lambda weights_of, visited: float32_einsum(
                '...kgqs,...skd->...qkgd', weights_of.astype(value.dtype), _visited(visited, value),
                precision=precision),
            grouped, skipped, query_axis=-2, out_axis=-4)
        return out.reshape(*out.shape[:-3], heads, out.shape[-1])
    if sinks is None:
        return weighted_values('...hqk,...khd->...qhd', weights, value, precision=precision)
    *rows, heads, length, keys = weights.shape
    kv_heads = value.shape[-2]
    if kv_heads == 1:
        return float32_einsum('...gts,...sd->...tgd', weights.astype(value.dtype), value[..., 0, :],
                              precision=precision)
    groups = weights.astype(value.dtype).reshape(*rows, kv_heads, heads // kv_heads, length, keys)
    return float32_einsum('...kgts,...skd->...tkgd', groups, value, precision=precision).reshape(
        *rows, length, heads, value.shape[-1])


def sink_softmax(logits: jax.Array, sinks: jax.Array, dtype: DTypeLike | None = None) -> jax.Array:
    """Softmax of `logits` `[..., heads, queries, keys]` with a value-free sink logit in its denominator
    (`sink_column`), evaluated at `dtype` when given. Reverse mode recomputes weights and forces the sink
    gradient before returning the logit cotangent so per-layer softmax weights do not stay live."""
    def portable(logits, sinks):
        combined = concatenated((logits, sink_column(sinks, logits.shape)), axis=-1)
        if dtype is not None:
            combined = combined.astype(dtype)
        return jax.nn.softmax(combined, axis=-1)[..., :-1]

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=portable),
                Realization(portable, launch=True))(logits, sinks)


def sink_column(sinks: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    """`sinks` as `[..., heads, queries, 1]` beside logits of `shape`: `[heads]` or
    `[batch, queries, heads]`."""
    column = sinks[:, None, None] if sinks.ndim == 1 else jnp.swapaxes(sinks, -1, -2)[..., None]
    return jnp.broadcast_to(column, (*shape[:-1], 1))


def _floored_softmax(logits: jax.Array, floor, sinks: jax.Array | None = None) -> jax.Array:
    """The softmax of `logits` `[..., H, Q, K]` over the keys from a starting maximum `floor`
    (`reference_attention`'s `logit_floor`) and the sink beside them where given (`sink_column`): `m = max(m,
    floor, sink)`, each weight `exp(logit - m)` over their sum and the sink's `exp(sink - m)`, a row of no
    weight 0, its maximum -inf shifting by none."""
    most = jnp.maximum(jnp.max(logits, axis=-1, initial=-jnp.inf), jnp.asarray(floor, logits.dtype))
    sink = None if sinks is None else sink_column(sinks.astype(logits.dtype), logits.shape)[..., 0]
    if sink is not None:
        most = jnp.maximum(most, sink)
    shift = jnp.where(jnp.isfinite(most), most, 0.0)
    exponentials = jnp.exp(logits - shift[..., None])
    total = jnp.sum(exponentials, axis=-1)
    if sink is not None:
        total = total + jnp.where(jnp.isfinite(most), jnp.exp(sink - shift), 0.0)
    return jnp.where(total[..., None] > 0, exponentials / jnp.where(total > 0, total, 1.0)[..., None], 0.0)


def _visited(visited: jax.Array, operand: jax.Array) -> jax.Array:
    """`operand`'s keys or values `[..., K, KV, D]` a query block visits (`visited` `[K, H or 1, 1]`), the
    rest zero, so a skipped key's non-finite entry or tangent never forms `0 * NaN`."""
    return jnp.where(visited, operand, jnp.zeros((), operand.dtype))


def _skipped_logits(logits_of: Callable, query: jax.Array, key: jax.Array, value: jax.Array,
                    skipped: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`reference_attention`'s logits `[..., H, Q, K]` where a walk `skipped` keys `[H or 1, Q // b, K]`:
    each query block's products over the keys it visits alone (`_by_query_block`), and the values its
    weights then read. A mask every head shares (`H or 1` one) groups the query heads by key head without
    repeating keys or values; a per-head mask repeats them so each head zeroes its own keys."""
    heads, kv_heads = query.shape[-2], key.shape[-2]
    if skipped.shape[-3] != 1 or kv_heads == heads:
        key, value = repeat_kv_heads(key, heads), repeat_kv_heads(value, heads)
        return value, _by_query_block(
            lambda rows_of, visited: logits_of('...qhd,...khd->...hqk', rows_of, _visited(visited, key)),
            query, skipped, query_axis=-3, out_axis=-2)
    *rows, length, _, width = query.shape
    grouped = query.reshape(*rows, length, kv_heads, heads // kv_heads, width)
    logits = _by_query_block(
        lambda rows_of, visited: logits_of('...qkgd,...skd->...kgqs', rows_of, _visited(visited, key)),
        grouped, skipped, query_axis=-4, out_axis=-2)
    # The key and group axes flattened in the scan's own leading shape (its rows broadcast the operands').
    return value, logits.reshape(*logits.shape[:-4], heads, *logits.shape[-2:])


def _by_query_block(product: Callable, operand: jax.Array, skipped: jax.Array, *, query_axis: int,
                    out_axis: int) -> jax.Array:
    """`product(block, visited)` over each query block of `operand` (its queries along `query_axis`, in
    blocks of `Q // skipped.shape[-2]`), `visited` `[K, H or 1, 1]` the keys `skipped` `[H or 1, Q // b, K]`
    leaves that block, in one scan, its blocks' outputs joined along `out_axis` (`reference_attention`'s
    `skipped`: the keys and values zeroed a block at a time, no `[Q, K, D]` formed)."""
    blocks = skipped.shape[-2]
    axis = operand.ndim + query_axis
    split = operand.reshape(*operand.shape[:axis], blocks, operand.shape[axis] // blocks,
                            *operand.shape[axis + 1:])
    visited = jnp.moveaxis(jnp.logical_not(skipped), -2, 0)

    def step(_, pair):
        block, seen = pair
        return None, product(block, jnp.swapaxes(seen, 0, 1)[..., None])

    _, outs = jax.lax.scan(step, None, (jnp.moveaxis(split, axis, 0), visited))
    joined = jnp.moveaxis(outs, 0, out_axis - 1)
    at = joined.ndim + out_axis - 1
    return joined.reshape(*joined.shape[:at], joined.shape[at] * joined.shape[at + 1], *joined.shape[at + 2:])


def _grouped_as_jax_nn(attend: Callable, query, key, value, mask, bias) -> jax.Array:
    """`attend` (the reference's jax.nn form, `scale_logits`) over query heads grouped as jax.nn groups them
    (`_dot_product_attention_xla`): the query `[..., T, K, G, D]`, a mask or bias of every head
    `[..., K, G, T, S]` (one shared by the heads read whole), the call mapped over the group with the keys
    and values whole, so each product is one dot over the grouped batch and no key or value repeats; out
    `[..., T, H, Dv]`."""
    *rows, length, heads, width = query.shape
    kv_heads = key.shape[-2]
    groups = heads // kv_heads

    def grouped(operand):
        # A mask's or bias's axis of the group, its heads split as the query's; None where the heads share it.
        if operand is None or jnp.ndim(operand) < 3 or jnp.shape(operand)[-3] == 1:
            return operand, None
        *leading, _, queries, keys = jnp.shape(operand)
        return jnp.reshape(operand, (*leading, kv_heads, groups, queries, keys)), len(leading) + 1

    (mask, mask_axis), (bias, bias_axis) = grouped(mask), grouped(bias)
    axis = len(rows) + 2
    each = jax.vmap(lambda query, mask, bias: attend(query, key, value, mask=mask, bias=bias),
                    in_axes=(axis, mask_axis, bias_axis), out_axes=axis)
    out = each(query.reshape(*rows, length, kv_heads, groups, width), mask, bias)
    return out.reshape(*rows, length, heads, value.shape[-1])


def _jax_nn_algorithm(dtype, precision) -> jax.lax.DotAlgorithmPreset | None:
    """The dot algorithm jax.nn's xla attention names for its logits' product
    (`_dot_product_attention_core`), which the reference's jax.nn form
    (`scale_logits`) declares as jax.nn does: a 16-bit operand's own product
    with fp32 sums (`dew.nn.programs.own_preset`) where the
    call states no precision above the default for its operands
    (`asks_default_precision`: 'tensorfloat32' among it) and the platform it is placed
    on lowers it (`placed_platform`: bf16's everywhere but a GPU before
    `BF16_GPU`, `bf16_dot_runs`; fp16's on a GPU alone, where a CPU's dot and
    a TPU's refuse it, jax.nn's own attention with them); None otherwise, the
    call's own precision taking the product."""
    if not asks_default_precision(precision, dtype=dtype):
        return None
    if (dtype == jnp.bfloat16 and bf16_dot_runs()) or (
            dtype == jnp.float16 and generation.placed_platform() == 'gpu'):
        return own_preset(dtype)
    return None

def scaled_dot_product_attention(query, key, value, dtype=None, precision=None,
                                 force_fp32_for_softmax=True, implementation: AttentionImpl = 'auto',
                                 causal=False, sliding_window=None, mask=None, bias=None, wide_logits=False,
                                 sinks=None, softcap=None, segment_ids=None, max_segments=None,
                                 key_value_seq_lengths=None, dropout_rate=0.0,
                                 dropout_rng=None, deterministic=True, key_segment_ids=None,
                                 key_value_seq_starts=None, block_groups=None, image_groups=None,
                                 key_valid=None, key_runs=None, places=None, query_slots=None,
                                 scale_logits=False, mask_fill: float | None = None,
                                 route: Route | None = None, deciding: list[Route] | None = None,
                                 query_prologue: Hook | None = None, key_prologue: Hook | None = None,
                                 output_hook: Hook | None = None, context_named: bool = False,
                                 key_sources: int | None = None):
    """Attend over [B, S, H, D] queries, keys and values: [B, S, H, Dv] out.

    `implementation` names the kernel (`AttentionImpl`, dispatched by `attention_kernel`, whose
    `route` and `deciding` these are); the parameter tree never depends on it. Keys and
    values may carry fewer heads (grouped-query attention) and the value a narrower head width
    (DeepSeek's latent attention, `widen_value_heads`), so kernel selection reads the query alone.

    `causal` restricts query i to keys 0..i, top-left aligned like jax's
    is_causal, and `sliding_window=w` to the w most recent of those, or
    without `causal` to the keys within w - 1 of i (`window_sides`); both read
    the row index, so a decode step against a cache passes `mask` instead.
    `bias` is additive and broadcasts to [B, H, Q, K] (T5's position table) or is a
    `SeparableBias` (FoX's) or a `BandBias` (a bias within a band of keys about each
    query, Inkling 2's relative one). `sinks` is one learned value-free logit per query head
    in the denominator. `softcap` is Gemma 2's tanh on the scaled logits. `wide_logits`
    forms them wide, which the reference alone does (`reference_only`). `scale_logits`
    applies the scale `D ** -0.5` to the fp32 logits after the product (jax.nn's
    and the fused kernels' form) where by default the query in its dtype takes it
    before (flax's): the reference path's arithmetic alone, which every route takes
    as the default's (`reference_attention`). `mask_fill`, a float (-inf
    included), is the logit of every key a row may not see, the whole call's
    visibility masked so (its causality, window, mask, documents, lengths), as
    jax.nn's and a written-out program's `where(mask, logits, fill)` before the
    softmax: a row that sees no key reads every value alike under a finite fill
    and NaN under -inf, and a finite fill within reach of a row's logits weighs
    its masked keys (`_filled`). None, the default, gives a row that sees no key
    exactly zero and weighs a masked key nothing (`visible_rows`). A sequence
    axis above one takes no fill: its exchanges' partial states hold no masked
    key. `segment_ids` `[B, S]`
    keeps each packed document to itself, 0 as padding (`document_mask`), and
    `max_segments`, static, bounds the documents a row holds
    (`Coordinates.max_segments`), which flash's packed sequences need.
    `key_segment_ids` `[B, K]` are the keys' own where they are not the
    queries (`CrossDocuments`): each query reads its document's keys, and
    under causality or a window a document's queries are its last keys, in
    order (a cache call's tokens, appended after the keys their row held).
    `key_value_seq_lengths` `[B]` ends each row's keys, which cuDNN skips; a
    mask that only ends rows early costs cuDNN a dense bias per head, so pass
    lengths for right padding. `key_value_seq_starts` `[B]`, below the
    lengths, starts each row's keys there: a windowed decode step's cache,
    which Rime's attention reads from the window's first block and every other path
    as the mask they mean.
    `block_groups` and `image_groups` `[B, K]` number the keys' blocks, -1
    outside any: under causality a block's query also sees its block whole,
    an image's its later keys within the window (`attention_masks.spans`).
    `key_valid` `[B, K]` marks the real keys, or `[B, H, K]` each query head's own (`[B, 1, K]` is
    every head's), `key_runs` `[B, Q, R, 2]` each query's key intervals, whose
    union it may see (or that union packed 32 keys a word, `KeyBits`), `places` `[B, S]` the places a
    window counts (`counted_places`), and `query_slots` `[B, S]` a cached call's queries'
    own keys (the slots its cache stores them at, -1 for padding), whose blocks they read
    whole. Rime's attention reads these as its spans (`key_spans`); every other path takes
    the mask they mean (`visibility_mask`). `key_sources` is how many of the keys, the first, lie in a
    source of their own (a looped block's first pass's, `dew.nn.mixers.pass_keys`), every key run within
    one source: Rime's attention takes each source in a launch of its own and merges their finished
    states (`attention_rime.attend_apart`), so none joins them; every other path reads them as laid.

    A mesh sequence axis above one runs `sequence_parallel_attention`. Active dropout draws each weight
    from `dropout_rng` on the route the selector takes for it (`reference`, or `rime` where named),
    at its global place on a sequence axis above one, and refuses explicit fused kernels. The
    result carries the checkpoint name `Residual.ATTENTION_OUTPUT`, so a remat policy
    can save it instead of replaying the kernel (`remat_block` in dit.py).
    A `value` given as `KeyColumns(width)` is the keys' leading `width` columns: Rime's attention reads it in
    the key's slot, every other path the slice.
    `query_prologue` and `key_prologue` (`hooks.prologued`'s, QK-norm and RoPE) are one
    function on every route: in Rime's kernels where it can, else before the call (`_prologues_kept`);
    `output_hook` (`hooks.output_hooked`'s) on its output: a gate declared entrywise (`activations.Gated`) in
    Rime's launch, on its fp32 output before narrowing, where no forward-mode derivative is taken of the call;
    any other hook, and a gate on another arm or under forward mode, past the call on its output
    (`_output_applied`)."""
    with typed_mesh(query):
        return _scaled_dot_product_attention_body(
            query, key, value, dtype=dtype, precision=precision,
            force_fp32_for_softmax=force_fp32_for_softmax, implementation=implementation, causal=causal,
            sliding_window=sliding_window, mask=mask, bias=bias, wide_logits=wide_logits, sinks=sinks,
            softcap=softcap, segment_ids=segment_ids, max_segments=max_segments,
            key_value_seq_lengths=key_value_seq_lengths, dropout_rate=dropout_rate,
            dropout_rng=dropout_rng, deterministic=deterministic, key_segment_ids=key_segment_ids,
            key_value_seq_starts=key_value_seq_starts, block_groups=block_groups,
            image_groups=image_groups, key_valid=key_valid, key_runs=key_runs, places=places,
            query_slots=query_slots, scale_logits=scale_logits, mask_fill=mask_fill, route=route,
            deciding=deciding, query_prologue=query_prologue, key_prologue=key_prologue,
            output_hook=output_hook, context_named=context_named, key_sources=key_sources)


def _scaled_dot_product_attention_body(
        query, key, value, *, dtype, precision, force_fp32_for_softmax, implementation: AttentionImpl,
        causal, sliding_window, mask, bias, wide_logits, sinks, softcap, segment_ids, max_segments,
        key_value_seq_lengths, dropout_rate, dropout_rng, deterministic, key_segment_ids,
        key_value_seq_starts, block_groups, image_groups, key_valid, key_runs, places, query_slots,
        scale_logits, mask_fill: float | None, route: Route | None, deciding: list[Route] | None,
        query_prologue: Hook | None, key_prologue: Hook | None, output_hook: Hook | None,
        context_named: bool = False, key_sources: int | None = None):
    value, in_key = _value_of(key, value)
    # Retain shared axes before a sequence exchange or any device transfer.
    mask = compact_mask(mask)
    shards = sequence_shards()
    if shards == 1:
        # Whole sequences, which an Explicit mesh may have typed split over its sequence axis (one device on
        # it, or under `whole`): that axis off every operand, its other axes kept.
        (query, key, value, mask, bias, segment_ids, key_segment_ids, block_groups, image_groups, key_valid,
         key_runs, places, query_slots) = sequence_whole((
             query, key, value, mask, bias, segment_ids, key_segment_ids, block_groups, image_groups,
             key_valid, key_runs, places, query_slots))
        if shared := _token_axes(query) & _token_axes(key):
            # Queries' and keys' positions split over an axis besides, which their logits would hold twice:
            # that axis off both, each device still taking its own queries' rows over the axes they alone
            # split; every id, read at queries and keys alike, its positions whole, its rows and heads kept.
            query, key, value = (_tokens_without(each, shared) for each in (query, key, value))
            # A dense mask or bias placed as the logits are, the queries' and keys' axes their own.
            queries, keys = _token_axes(query), _token_axes(key)
            mask, bias = (_pairwise_aligned(each, queries, keys) for each in (mask, bias))
            (segment_ids, key_segment_ids, block_groups, image_groups, key_valid, key_runs, places,
             query_slots) = (_positions_whole(name, held) for name, held in (
                    ("segment_ids", segment_ids), ("key_segment_ids", key_segment_ids),
                    ("block_groups", block_groups), ("image_groups", image_groups), ("key_valid", key_valid),
                    ("key_runs", key_runs), ("places", places), ("query_slots", query_slots)))
    query, key, prologues, in_key = _prologues_kept(
        query, key, (query_prologue, key_prologue), keep=shards == 1, in_key=in_key)
    mask_fill = _fill_of(mask_fill, shards)
    words = _dropping(dropout_rate, deterministic, dropout_rng)
    segment_ids = _documents_of(segment_ids, key_segment_ids)
    # Every row- and head-scoped id the call's, before any route, fold or split reads it.
    check_rows(query.shape, {name: ids for name, ids in {
        "segment_ids": segment_ids, "key_value_seq_lengths": key_value_seq_lengths,
        "key_value_seq_starts": key_value_seq_starts, "block_groups": block_groups,
        "image_groups": image_groups, "key_valid": key_valid, "key_runs": key_runs, "places": places,
        "query_slots": query_slots}.items() if ids is not None})
    if not causal and key_runs is None:
        # A call that sees every key sees its groups'; one over runs reads its blocks whole past its
        # window.
        block_groups = image_groups = None
    if sliding_window is None:
        places = None
    visibility = None
    if shards > 1:
        spanned = {"block_groups": block_groups, "image_groups": image_groups, "key_valid": key_valid,
                   "key_runs": key_runs, "places": places, "query_slots": query_slots}
        causal, sliding_window, mask, key_value_seq_lengths, materialized, visibility = _sequence_sharded(
            query, key, shards, causal=causal, sliding_window=sliding_window, mask=mask, spanned=spanned,
            segment_ids=segment_ids, lengths=key_value_seq_lengths, starts=key_value_seq_starts)
        if materialized or (visibility and implementation == 'cudnn'):
            implementation = kernel_for_materialized_mask(
                implementation, query, key, dtype=dtype, precision=precision,
                force_fp32_for_softmax=force_fp32_for_softmax, wide_logits=wide_logits)
    kernel = functools.partial(
        attention_kernel, dtype=dtype, precision=precision,
        force_fp32_for_softmax=force_fp32_for_softmax, implementation=implementation,
        softcap=softcap, wide_logits=wide_logits, scale_logits=scale_logits, mask_fill=mask_fill,
        in_key=in_key, max_segments=max_segments, route=route, deciding=deciding, prologues=prologues,
        # A sequence exchange hands each shard's kernel every key in its order, the sources' bound kept.
        key_sources=key_sources)
    rate = dropout_rate if words is not None else 0.0
    if shards > 1:
        out = _output_applied(sequence_parallel_attention(
            kernel, query, key, value, shards, causal=causal,
            sliding_window=sliding_window, mask=mask, bias=dense_bias(bias, key.shape[-3]), sinks=sinks,
            key_value_seq_lengths=key_value_seq_lengths,
            dropout_rate=rate, dropout_seed=words, visibility=visibility), output_hook)
        if context_named:
            out = checkpoint_name(out, Residual.CONTEXT)
    else:
        out = kernel(query, key, value, causal=causal, sliding_window=sliding_window,
                     mask=mask, bias=bias, sinks=sinks, segment_ids=segment_ids,
                     key_value_seq_lengths=key_value_seq_lengths,
                     key_value_seq_starts=key_value_seq_starts, block_groups=block_groups,
                     image_groups=image_groups, key_valid=key_valid, key_runs=key_runs, places=places,
                     query_slots=query_slots, dropout_rate=rate, dropout_seed=words,
                     output_hook=output_hook, context_named=context_named)
    return checkpoint_name(out, Residual.ATTENTION_OUTPUT)


def _token_axes(x: jax.Array) -> set[str]:
    """The mesh axes an Explicit placement splits `x`'s positions `[B, S, ...]` over, none off one."""
    placed = explicit_placement(jax.typeof(x))
    return set() if placed is None else set(mesh_axes(spec_partitions(placed.spec, x.ndim)[1]))


def _tokens_without(x: jax.Array, axes: set[str]) -> jax.Array:
    """`x` `[B, S, ...]` with its positions on none of the mesh `axes` (`mesh.kept_axes`), every other
    placement as it was; itself where they split none of its positions (a value placed on no mesh, or
    replicated, beside queries and keys an Explicit mesh splits)."""
    if not _token_axes(x) & axes:
        return x
    placed = explicit_placement(jax.typeof(x))
    entries = list(spec_partitions(placed.spec, x.ndim))
    position = jax.sharding.PartitionSpec(entries[1])
    entries[1] = kept_axes(position, lambda axis: axis not in axes).partitions[0]
    return jax.sharding.reshard(x, jax.sharding.NamedSharding(placed.mesh, with_partitions(
        placed.spec, tuple(entries))))


def _pairwise_aligned(x, queries: set[str], keys: set[str]):
    """A dense mask or bias `x`, broadcast to the logits `[..., Q, K]` (a scalar, `[K]`, `[Q, K]` and on),
    with its queries' positions, where it holds them, on none but the axes `queries` names and its keys' on
    none but those of `keys` (the logits' own placement, `mesh.kept_axes`), every other placement as it was;
    itself where it holds no other (a mask of another form, one placed nowhere)."""
    placed = explicit_placement(jax.typeof(x)) if isinstance(x, jax.Array) else None
    if placed is None:
        return x
    entries = list(spec_partitions(placed.spec, x.ndim))
    for dim, allowed in ((-2, queries), (-1, keys))[max(0, 2 - x.ndim):]:
        position = jax.sharding.PartitionSpec(entries[dim])
        entries[dim] = kept_axes(position, allowed.__contains__).partitions[0]
    if tuple(entries) == tuple(spec_partitions(placed.spec, x.ndim)):
        return x
    return jax.sharding.reshard(x, jax.sharding.NamedSharding(placed.mesh, with_partitions(
        placed.spec, tuple(entries))))


def _positions_whole(name: str, held):
    """Visibility id `name`'s `held` (a tree of arrays, or None) with every dimension whole but those its
    rows and query heads lie on (`visibility_axes`: a `[K]` validity's one dimension, a `[B, H, K]`
    validity's keys, a run list's queries and runs, packed bits' words and queries all whole; rows and heads
    as placed): what a call of whole sequences reads where its queries' and keys' positions share an axis."""
    def whole(leaf, logical: tuple):
        placed = explicit_placement(jax.typeof(leaf)) if isinstance(leaf, jax.Array) else None
        if placed is None:
            return leaf
        entries = spec_partitions(placed.spec, leaf.ndim)
        kept = tuple(entry if axis is not None else None
                     for entry, axis in zip(entries, logical, strict=True))
        if kept == tuple(entries):
            return leaf
        return jax.sharding.reshard(leaf, jax.sharding.NamedSharding(placed.mesh, with_partitions(
            placed.spec, kept)))

    return None if held is None else jax.tree.map(whole, held, visibility_axes(name, held))


def _output_applied(out: jax.Array, hook: Hook | None) -> jax.Array:
    """A call's output `[B, S, H, Dv]` under its output hook (`hooks.output_hooked`), itself where none."""
    from dew.nn.kernels.hooks import output_hooked_rows

    if hook is None:
        return out
    return output_hooked_rows(out, hook.fn, hook.sides)


def dispatched_route(query, key, value, **call) -> Route:
    """The route `scaled_dot_product_attention(query, key, value, **call)` takes, decided where its dispatch
    decides it (`attention_kernel`, at a sequence exchange's instance's own geometry, after the call's
    visibility and named kernel are taken as the exchange takes them), the dispatch traced abstractly
    and nothing run or reported: what a caller hands both to the call (`route=`, which runs and reports
    it as it is) and to a computation beside it reading the route its call takes (MSA's teacher,
    `block_sparse.msa_scores`), one decision, its refusal and what forced it whole."""
    decided: list[Route] = []
    jax.eval_shape(lambda query, key, value: scaled_dot_product_attention(query, key, value, deciding=decided,
                                                                           **call), query, key, value)
    if not decided or any(each != decided[0] for each in decided):
        raise ValueError(f"an attention call decides one route, not {decided}")
    return decided[0]


def _value_of(key: jax.Array, value) -> tuple[jax.Array, bool]:
    """A call's value as an array, and whether it was given as its keys' leading columns (`KeyColumns`):
    then their slice, within the keys' width."""
    if not isinstance(value, KeyColumns):
        return value, False
    if not 0 < value.width <= key.shape[-1]:
        raise ValueError(f"a value of the keys' leading {value.width} columns is within the keys' "
                         f"{key.shape[-1]}")
    return key[..., :value.width], True


def _filled_bits(mask, key_runs, fill: float | None, queries: int, keys: int):
    """A filled call's (`mask_fill`) mask and runs: a fill weighs each run's hidden keys (Rime's `fill`),
    which packed keys' bits (`KeyBits`) state none of, so such a call's bits join its mask as the keys they
    mean."""
    if fill is None or not isinstance(key_runs, KeyBits):
        return mask, key_runs
    packed = visibility_mask(queries, keys, causal=False, sliding_window=None, key_runs=key_runs)
    return (packed if mask is None else jnp.logical_and(mask, packed)), None


def _fill_of(mask_fill, shards: int) -> float | None:
    """A call's `mask_fill` as a float, checked: a number or -inf, and none over a sequence axis above one,
    whose exchanges' partial states weigh a masked key nothing where a fill weighs it."""
    if mask_fill is None:
        return None
    fill = float(mask_fill)
    if fill != fill:
        raise ValueError("mask_fill is a masked key's logit, a number or -inf, not NaN")
    if shards > 1:
        raise ValueError("a sequence axis above one takes no mask_fill: its exchanges' partial states "
                         "weigh a masked key nothing, which a fill weighs")
    return fill


def _read_nothing(out: jax.Array, live: jax.Array | None) -> jax.Array:
    """`out` with each row that sees no key (`visible_rows`) exactly zero. Its
    cotangent is zero there too, so no kernel's backward reads those rows."""
    return out if live is None else jnp.where(live, out, jnp.zeros((), out.dtype))


def _fill_weighed(ran: Callable[..., jax.Array], fill: float, query, key,
                  facts: dict) -> Callable[[], jax.Array]:
    """The arm that weighs a call's `fill` itself: Rime's attention where it takes the call (its `fill`), or
    its meaning blockwise does (`BLOCKWISE`), else the reference."""
    case = attention_case(query, key, named='rime', **facts)
    if ATTENTION.kernel('rime').refused(case) is None:
        return functools.partial(ran, 'rime', fill)
    if ATTENTION.kernel(BLOCKWISE.name).refused(case) is None:
        def blockwise() -> jax.Array:
            with composites.meaning():
                return ran('rime', fill)
        return blockwise
    return functools.partial(ran, 'reference', fill)


def _filled(ran: Callable[[], jax.Array], filled: Callable[[], jax.Array], fill: float, live, query, key,
            value, *, bias, sinks, softcap, precision, dropping: bool) -> jax.Array:
    """A call's output where every key a row may not see has the logit `fill` (`mask_fill`), exactly the
    portable path's (`reference_attention`'s `where(mask, logits, fill)`): the fused kernel (`ran()`)
    weighs a masked key nothing, which the fill weighs too wherever it lies past fp32's exp from the row's
    logits (`_fill_weighs`: none of the call's logits comes within 105 of it), so its rows that see a key
    are the portable path's, and a row that sees none (`live`, `visible_rows`) reads every value alike
    under a finite fill (`_unread`: each key's logit the fill, beside a head's sink) and NaN under -inf,
    beside sinks 0, whose denominator the sink holds (the value's gradient NaN with it, every key's, as the
    portable path's NaN weights give it). Where the fill may weigh a masked key of a row that sees one (a
    fill above some logit, or within 105 below it), or a dropping call has a row that sees none (its draw
    weighs the uniform weights' keys), the call runs `filled()`, a kernel that weighs the fill itself (the
    launch's `fill`, else the portable path), decided as it runs."""
    if fill == -jnp.inf:
        if sinks is not None or live is None:
            return _read_nothing(ran(), live)
        out = ran()
        unread = _unread(value.astype(out.dtype), query.shape[-2], jnp.nan, None, precision)
        return jnp.where(live, out, unread)
    weighs = _fill_weighs(fill, query, key, bias, softcap)
    if dropping and live is not None:
        weighs = weighs | ~jnp.all(live)

    def fused() -> jax.Array:
        out = ran()
        return out if live is None else jnp.where(
            live, out, _unread(value.astype(out.dtype), query.shape[-2], fill, sinks, precision))

    return jax.lax.cond(weighs, filled, fused)


def _fill_weighs(fill: float, query, key, bias, softcap) -> jax.Array:
    """Whether a masked key's logit `fill` may weigh beside a row's logits: whether it lies above the least
    any logit may be, less 105 (fp32's exp of past -103.97 is 0, so the portable path's softmax weighs the
    fill nothing below that) and a margin for the logits' rounding. The least is the product's own bound,
    each query's and key's norms' product at the call's scale (Cauchy-Schwarz), within a `softcap`, plus the
    bias's least."""
    def norm(x):
        return jnp.max(jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)), axis=-1)))

    reach = norm(query) * norm(key) * query.shape[-1] ** -0.5
    if softcap is not None:
        reach = jnp.minimum(reach, softcap)
    least_bias = (jnp.minimum(jnp.min(bias.values.astype(jnp.float32)), 0.0) if isinstance(bias, BandBias)
                  else jnp.min(jnp.asarray(dense_bias(bias), jnp.float32))) if bias is not None else 0.0
    least = -reach if bias is None else least_bias - reach
    return fill > least - 105.0 - jnp.abs(least) * 2.0 ** -6


def _unread(value, heads: int, fill: float, sinks, precision) -> jax.Array:
    """A row's output where it sees no key, `[B, 1, H, Dv]` in the value's dtype: each of the call's keys'
    logit `fill`, so each head weighs its values alike, beside its sink (`sinks` `[H]`) each key's weight
    `e^fill` against the sink's `e^sink`. Each value is weighed before the sum, by the portable path's
    grouped value product (`reference_attention`'s: the weights in the value's dtype, each key head's
    values read by its query heads in place), so values whose sum overflows read their finite mean as that
    path reads them; NaN where `fill` is NaN, whose gradient is NaN at every value."""
    *rows, keys, kv_heads, width = value.shape
    if sinks is not None and sinks.ndim != 1:
        raise ValueError("a row seeing no key under a finite fill reads a head's sink, not a query's: "
                         "fill a query's sinks' masked keys -inf")
    if fill != fill:
        share = jnp.full((heads,), jnp.nan, jnp.float32)
    elif sinks is None:
        share = jnp.full((heads,), 1.0 / keys, jnp.float32)
    else:
        sink = jnp.asarray(sinks, jnp.float32)
        peak = jnp.maximum(sink, fill)
        weight = jnp.exp(fill - peak)
        share = weight / (jnp.exp(sink - peak) + keys * weight)
    groups = share.reshape(kv_heads, heads // kv_heads, 1, 1).astype(value.dtype)
    weights = jnp.broadcast_to(groups, (*rows, kv_heads, heads // kv_heads, 1, keys))
    return float32_einsum('...kgts,...skd->...tkgd', weights, value, precision=precision).reshape(
        *rows, 1, heads, width)


def _fused_attention(query, key, value, bias, mask, causal, sliding_window, implementation, *,
                     softcap, sinks, segment_ids, key_value_seq_lengths, max_segments=None,
                     key_value_seq_starts=None, block_groups=None, image_groups=None, key_valid=None,
                     key_runs=None, places=None, query_slots=None, dropout_rate=0.0, dropout_seed=None,
                     dropout_places=None, mask_fill=None, in_key: bool = False, tpu_descriptor=None,
                     prologues: tuple[Hook, Hook] | None = None, output: Hook | None = None,
                     decoding: bool = False, precision=None, key_sources: int | None = None):
    """Run the kernel `implementation` names, at the query's head width: the executor of what the
    attention selector chose (`resolve_implementation`, `_attention_kernel`), which held the call to
    the kernel's requirements (`attention_kernels.ATTENTION`) before it reaches here.

    A narrower value rides in padded and its columns come back out, at no runtime branch, except that the
    launch takes its own value width. `key_value_seq_lengths` reaches cudnn, xla and Rime's attention as
    lengths and 'tpu' as the mask it means; `key_value_seq_starts` reaches Rime's attention and the decode
    kernel alone, and the groups, key validity and places Rime's alone (`_attention_kernel` folds them
    into the mask elsewhere), as `mask_fill`, every hidden key's logit (`rime_attention`'s `fill`), an
    `output` hook Rime's attention alone (`attention_kernel` gives it no other), and the call's `precision`
    its products (`products_precision`).
    """
    v_head_dim = value.shape[-1]
    if v_head_dim != query.shape[-1] and implementation != 'rime':
        value = widen_value_heads(query, value)

    if implementation == 'cudnn':
        out = cudnn_attention(query, key, value, bias, mask, causal, sliding_window, key_value_seq_lengths,
                              segment_ids, max_segments)
    elif implementation == 'triton':
        out = triton_attention(query, key, value, causal)
    elif implementation == 'flash':
        out = flash_attention(query, key, value, causal, sliding_window, sinks, segment_ids, max_segments)
    elif implementation == 'xla' and folds(query, key, bias, mask, causal, sliding_window):
        # Key lengths and the prefix mask they mean take one path here, so where no lengths-only
        # kernel takes the call the two forms agree bitwise. Its derivative is the reference path's: the
        # folded form's cross-head products degrade fp32 gradient accuracy.
        visible = (mask if key_value_seq_lengths is None
                   else with_key_lengths(mask, key_value_seq_lengths, key.shape[-3]))
        held = () if visible is None else (visible,)

        def folded(query, key, value, *visible):
            return folded_attention(query, key, value, *visible)

        def folded_reference(query, key, value, *visible):
            return reference_attention(query, key, value, mask=visible[0] if visible else None,
                                       scale_logits=True)

        from dew._rime.composites.common import xla_passthrough

        out = xla_passthrough(
            lambda q, k, v, *vis: forward_differentiable(
                folded, folded_reference, q, k, v, *vis, primal_alone=True),
            query, key, value, *held)
    elif implementation == 'xla':
        # Its softmax takes the textbook derivative y (g - sum(y g)) (`jax.softmax_custom_jvp`, which jax
        # ships off), exactly zero for a query that reads one key, as torch's and the reference path's.
        # The default differentiates `exp(x - max) / sum`, whose g / e - g e / e^2 is zero only where that
        # key's e is exactly 1, and XLA:CPU contracts the scaled logit and the subtraction of the max
        # into one FMA, which leaves e at 1 +- a rounding of the logit, so a rounding's worth of query
        # and key gradient there. The values are the same bits either way.
        def _xla_attn(q, k, v, b, m, kvl):
            with jax.softmax_custom_jvp(new_val=True):
                return _jax_nn(q, k, v, b, m, kvl, causal=causal,
                               sliding_window=sliding_window, implementation='xla')

        from dew._rime.composites.common import xla_passthrough

        out = xla_passthrough(_xla_attn, query, key, value, bias, mask, key_value_seq_lengths)
    elif implementation == 'rime':
        out = rime_attention(query, key, value, causal, sliding_window, sinks=sinks, softcap=softcap,
                                 segment_ids=segment_ids, lengths=key_value_seq_lengths,
                                 starts=key_value_seq_starts, block_groups=block_groups,
                                 image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
                                 places=places, query_slots=query_slots, dropout_rate=dropout_rate,
                                 dropout_seed=dropout_seed, dropout_places=dropout_places, bias=bias,
                                 fill=mask_fill, in_key=in_key, prologues=prologues, output=output,
                                 decoding=decoding, precision=precision, key_sources=key_sources)
    else:  # 'tpu'
        out = tpu_attention(query, key, value, bias, mask, causal, sliding_window,
                            softcap=softcap, sinks=sinks, segment_ids=segment_ids,
                            interpret=generation.backend() != 'tpu', descriptor=tpu_descriptor)
    return out if v_head_dim == out.shape[-1] else out[..., :v_head_dim]


@contextlib.contextmanager
def forward_mode_attention():
    """Trace the attention calls inside for `jax.jvp`.

    Splash takes its own derivative at every order. TPU Flash and GPU
    kernels with only a reverse-mode rule need a forward-mode tangent.
    Inside this context each such call keeps the fused kernel for its value and
    takes its tangent from the reference path's JVP, which materializes the
    `[B, H, Q, K]` probabilities once. Consistency models (sCM, rCM) run their
    JVP inside it and train outside it, on the fused backward.
    """
    with _cache.FORWARD_MODE_ATTENTION(1):
        yield


def _named_context(out, route: Route, output_hook, dropout_seed, mask_fill, quantized: str | None):
    """Tag attention `out` with `Residual.CONTEXT` unless Rime's differentiated forward
    (`attention_rime.attend`, which `route` ran: Rime's attention, no decode step's launches) already tagged
    it `ATTENTION_KEPT` in the active rung's matching save/offload tier: an ungated call Rime's attention
    runs as its own attention, not a quantized model's (`quantized`, `quantized_rule`:
    `attention_quantized.attend`, whose forward keeps no `ATTENTION_KEPT`, its context the rung's to save or
    offload as named, row 19290)."""
    attended = route.kernel in RIME_ATTENDED and route.choice is not generation.Choice.DECODE
    coalesced = (attended and not quantized and output_hook is None and dropout_seed is None
                 and mask_fill is None and not _cache.FORWARD_MODE_ATTENTION.value
                 and coalesced_context())
    return out if coalesced else checkpoint_name(out, Residual.CONTEXT)


def _regrouped(query, key, route: Route | None, implementation: str,
               facts: dict) -> tuple[bool, Route | None]:
    """Whether a one-token step of grouped query heads takes its heads as query positions (`grouped_query`),
    and the route the call takes as it holds them where it does not: its keys' lengths alone hide its keys,
    and its route is another kernel's (cuDNN's, XLA's) than Rime's decode, which packs a grouped query's
    heads itself. A route asked of the call here is decided once, published where the call takes it."""
    hidden = ("mask", "bias", "sinks", "segment_ids", "key_valid", "key_runs", "block_groups", "image_groups",
              "places", "query_slots")
    if (facts["key_value_seq_lengths"] is None or query.shape[-3] != 1 or facts["causal"]
            or facts["sliding_window"] is not None or query.shape[-2] <= key.shape[-2]
            or query.shape[-2] % key.shape[-2] or facts["dropout"]
            or any(facts[name] is not None for name in hidden)):
        return False, route
    if route is None and implementation in ('auto', 'rime'):
        decided = resolve_implementation(implementation, query, key, published=False, **facts)
        return decided.kernel not in RIME_ATTENDED, decided
    return route is None or route.kernel not in RIME_ATTENDED, route


def attention_kernel(query, key, value, dtype=None, precision=None,
                     force_fp32_for_softmax=True, implementation: AttentionImpl = 'auto',
                     causal=False, sliding_window=None, mask=None, bias=None, sinks=None,
                     softcap=None, segment_ids=None, max_segments=None, key_value_seq_lengths=None,
                     key_value_seq_starts=None, block_groups=None, image_groups=None, key_valid=None,
                     key_runs=None, places=None, query_slots=None, dropout_rate=0.0, dropout_seed=None,
                     dropout_places=None, wide_logits: bool = False, scale_logits: bool = False,
                     mask_fill: float | None = None, in_key: bool = False,
                     route: Route | None = None, deciding: list[Route] | None = None,
                     prologues: tuple[Hook, Hook] | None = None, output_hook: Hook | None = None,
                     context_named: bool = False, key_sources: int | None = None):
    """Resolve one route and share it across the call and its derivatives.

    A sequence exchange can supply its resolved route or collect one in `deciding`.
    `visible_rows` zeros rows with no keys unless `_filled` gives them a masked logit.
    An eligible output hook runs in the kernel's epilogue. All other paths apply it once
    after attention, including a call with no tiles.
    """
    if sliding_window is not None and sliding_window < 1:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    # Every entry's dispatch (`scaled_dot_product_attention`'s, a sequence exchange's, a direct call's).
    mask, key_runs = _filled_bits(mask, key_runs, mask_fill, query.shape[-3], key.shape[-3])
    lengths, starts = key_value_seq_lengths, key_value_seq_starts
    facts = {"dtype": dtype, "precision": precision, "force_fp32_for_softmax": force_fp32_for_softmax,
             "softcap": softcap, "sinks": sinks, "causal": causal, "sliding_window": sliding_window,
             "mask": mask, "bias": bias, "segment_ids": segment_ids, "max_segments": max_segments,
             "key_value_seq_lengths": lengths, "key_value_seq_starts": starts, "block_groups": block_groups,
             "image_groups": image_groups, "key_valid": key_valid, "key_runs": key_runs, "places": places,
             "query_slots": query_slots, "dropout": dropout_seed is not None,
             "dropout_places": dropout_places, "wide_logits": wide_logits,
             "value": value, "filled": mask_fill is not None, "in_key": in_key, "prologues": prologues,
             "output_hook": output_hook, "key_sources": key_sources}
    regrouped, decided = _regrouped(query, key, route, implementation, facts)
    if regrouped:
        query, key, prologues, in_key = _prologues_kept(query, key, prologues, keep=False, in_key=in_key)
        # The grouped call carries key lengths and starts alone, so a call masking its keys otherwise
        # (key validity, runs, block or image groups, counted places) takes the whole path.
        # The key heads repeated as each shard would hold them (`on_attention_shards`), so the tensor axes
        # split the groups as they split the query heads.
        key, value = split_with_queries(key, value, tensor_shards(query))
        packed = _grouped_hook(output_hook, query.shape[:3], key.shape[-2])
        out = grouped_query(functools.partial(
            attention_kernel, dtype=dtype, precision=precision, force_fp32_for_softmax=force_fp32_for_softmax,
            implementation=implementation, softcap=softcap, key_value_seq_lengths=key_value_seq_lengths,
            key_value_seq_starts=key_value_seq_starts, wide_logits=wide_logits, scale_logits=scale_logits,
            mask_fill=mask_fill, in_key=in_key, route=route, deciding=deciding, output_hook=packed),
            query, key, value)
        out = out if packed is not None or output_hook is None else _output_applied(out, output_hook)
        return checkpoint_name(out, Residual.CONTEXT) if context_named else out
    route = decided
    if route is None:
        route = resolve_implementation(implementation, query, key, published=deciding is None, **facts)
    elif deciding is None:
        generation.published(route)
    if deciding is not None or (route.kernel == "tpu" and (not query.shape[-3] or not key.shape[-3])):
        empty = jnp.zeros_like(query, shape=(*query.shape[:-1], value.shape[-1]))
        out = varying_like(empty, query, key, value)
        if deciding is not None:
            deciding.append(route)
            return out
        out = _output_applied(out, output_hook)
        return checkpoint_name(out, Residual.CONTEXT) if context_named else out
    resolved = 'rime' if route.kernel in RIME_ATTENDED else route.kernel
    gate = None
    if mask is not None and (resolved == "tpu" or generation.backend() == "tpu"):
        mask, key_valid, key_runs, gate = tpu_visibility(
            mask, key_valid, key_runs, filled=mask_fill is not None)
    query, key, prologues, in_key = _prologues_kept(query, key, prologues, resolved, fill=mask_fill,
                                                    in_key=in_key)
    bias = _kernel_bias(bias, key.shape[-3], resolved)
    if resolved != 'tpu':
        lengths = None if lengths is None else jnp.asarray(lengths, jnp.int32)
        starts = None if starts is None else jnp.asarray(starts, jnp.int32)
    call = functools.partial(
        _attention_kernel, dtype=dtype, precision=precision, force_fp32_for_softmax=force_fp32_for_softmax,
        causal=causal, sliding_window=sliding_window, softcap=softcap, max_segments=max_segments,
        dropout_rate=dropout_rate, wide_logits=wide_logits, scale_logits=scale_logits, in_key=in_key,
        decoding=route.choice is generation.Choice.DECODE and route.kernel != BLOCKWISE.name,
        key_sources=key_sources)
    # Pass every array operand into `forward_differentiable` explicitly rather than closing over integer or
    # bool tracers, which nested `custom_jvp` calls cannot lower as constants.
    operands, operands_of = holes(
        {"mask": mask, "segment_ids": segment_ids, "lengths": lengths, "starts": starts,
         "block_groups": block_groups, "image_groups": image_groups, "key_valid": key_valid,
         "key_runs": key_runs, "places": places, "query_slots": query_slots, "dropout_seed": dropout_seed,
         "dropout_places": dropout_places}, lambda leaf: isinstance(leaf, jax.Array | np.ndarray))
    # Rime's launch zeroes a row that sees no key itself (`_ran`); every other arm reads which do.
    on_rime = (resolved == 'rime' and mask_fill is None and not _cache.FORWARD_MODE_ATTENTION.value
                 and primal_alone(resolved) is None)
    live = None if on_rime else visible_rows(
        query.shape[-3], key.shape[-3], causal, sliding_window, mask, segment_ids, lengths, starts,
        block_groups=block_groups, image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
        places=places, query_slots=query_slots)

    # A declared entrywise output hook (a model's gate) every arm takes; any other the call's output takes
    # past it all (`_Arms`).
    hooked = gate is None and _hooked_output(output_hook, mask_fill)
    sides, hook_of = holes(output_hook if hooked else None, lambda _: True)
    kept, prologues_of = holes(prologues, lambda _: True)
    alive, live_of = holes(live, lambda leaf: isinstance(leaf, jax.Array | np.ndarray))
    counts = (len(operands), len(operands) + len(sides), len(operands) + len(sides) + len(kept))
    parameters = (3, 4, *range(5 + counts[1], 5 + counts[2]))
    ran = functools.partial(_ran, _Arms(
        call, resolved, (query, key, value, bias, sinks), (*operands, *sides, *kept, *alive), counts,
        operands_of, hook_of, prologues_of, live_of, hooked, causal, parameters))

    with (composites.meaning() if route.kernel == BLOCKWISE.name else contextlib.nullcontext()):
        if mask_fill is None:
            out = ran()
        elif resolved == 'reference':
            out = ran(fill=mask_fill)
        else:
            weighed = _fill_weighed(ran, mask_fill, query, key, facts)
            out = _filled(ran, weighed, mask_fill, live, query, key, value, bias=bias, sinks=sinks,
                          softcap=softcap, precision=precision, dropping=dropout_seed is not None)
    out = _read_nothing(out, gate)
    out = out if hooked or output_hook is None else _output_applied(out, output_hook)
    return _named_context(out, route, output_hook, dropout_seed, mask_fill,
                          quantized_rule(sinks is not None, bool(dropout_rate))) if context_named else out


class _Arms(NamedTuple):
    """What every arm of a call (`_ran`) shares: the executor `call` (`_attention_kernel`) and the kernel it
    resolved to, the call's `arrays` (query, key, value, bias, sinks) and its other `operands` (its array
    operands, the output hook's sides, the kept prologues' sides and the rows that see a key, split at
    `counts`), each passed into `forward_differentiable` explicitly rather than closed over (integer and bool
    tracers lower as no constants in a nested `custom_jvp`, and a differentiated call's gradients reach every
    side), what rebuilds them (`operands_of`, `hook_of`, `prologues_of`, `live_of`: the rows that see a key,
    `visible_rows`), whether a declared output hook rides the arms (`hooked`), causality, and the positions of
    the call's parameters (its bias, its sinks, its prologues' sides). A traced arm closes over none of them:
    a tracer it closed over outlives its trace in the derivative's held program (row 16549)."""

    call: Callable
    resolved: str
    arrays: tuple
    operands: tuple
    counts: tuple[int, int, int]
    operands_of: Callable
    hook_of: Callable
    prologues_of: Callable
    live_of: Callable
    hooked: bool
    causal: bool
    parameters: tuple[int, ...]


def _ran(arms: _Arms, kernel: str | None = None, fill: float | None = None) -> jax.Array:
    """The call on `kernel`, the one it resolved to by default, every key it hides at the logit `fill` (the
    reference's and Rime's) where given, else a row that sees no key whatever it gives. A hooked
    call (`_Arms.hooked`) takes its hook (a gate) in Rime's launch, its derivative the launch's own, past
    every other arm."""
    kernel = arms.resolved if kernel is None else kernel
    first, second, third = arms.counts

    def on(implementation: str, mask_fill: float | None = None, fallback: str | None = None,
           takes: bool = False):
        def run(query, key, value, bias, sinks, *extra):
            extra, given, held, alive = extra[:first], extra[first:second], extra[second:third], extra[third:]
            hook, taken = arms.hook_of(given), arms.prologues_of(held)
            # An arm this host lowers for no GPU of the target (`attention_kernels.unlowered`) stages its
            # output's shapes (`unlowered_launch`), refused if kept and eliminated under `nn.remat`.
            if fallback is not None and (why := unlowered(implementation)) is not None:
                like = jax.eval_shape(on(fallback), query, key, value, bias, sinks, *extra, *given, *held,
                                      *alive)
                return unlowered_launch(generation.Choice.ATTENTION, implementation, why, like)
            out = arms.call(query, key, value, bias=bias, sinks=sinks, implementation=implementation,
                            mask_fill=mask_fill, output=hook if takes else None, prologues=taken,
                            **arms.operands_of(extra))
            # A row that sees no key reads nothing before the hook: Rime's spans exclude it, its row
            # zero in the launch (`KeySpans.excluded`); every other kernel's is zeroed here, a select whose
            # transpose would pass over the whole cotangent again.
            if mask_fill is None and implementation != 'rime':
                out = _read_nothing(out, arms.live_of(alive))
            return out if hook is None or takes else _output_applied(out, hook)
        return run

    split = primal_alone(kernel)
    if split is not None:
        primal, differentiated = split
        return forward_differentiable(on(primal, fallback=differentiated),
                                      on(differentiated, takes=arms.hooked and differentiated == 'rime'),
                                      *arms.arrays, *arms.operands, primal_alone=True,
                                      parameters=arms.parameters)
    fused = on(kernel, fill, takes=arms.hooked and kernel == 'rime')
    if not _cache.FORWARD_MODE_ATTENTION.value or not reverse_only(kernel):
        return fused(*arms.arrays, *arms.operands)
    return forward_differentiable(fused, on('reference', fill), *arms.arrays, *arms.operands,
                                  parameters=arms.parameters)


def _grouped_hook(hook: Hook | None, rows: tuple[int, ...], kv_heads: int) -> Hook | None:
    """A declared entrywise output hook (`hooks.declared_entrywise`) with its output sides
    `[B, 1, H, Dv]` laid as a grouped decode step lays its output (`decode_geometry.grouped_rows`), where each
    holds the call's every row and head (`rows`, its query's `(B, 1, H)`); None for any other, whose hook the
    call applies past its rows' ungrouping."""
    from dew.nn.kernels.hooks import Kind, declared_entrywise

    if hook is None or not declared_entrywise(hook.fn) or any(
            side.axes != Kind.OUTPUT or jnp.shape(side.value)[:3] != rows for side in hook.sides):
        return None
    if rows[2] == kv_heads:
        return hook
    return Hook(hook.fn, tuple(Side(grouped_rows(side.value, kv_heads), side.axes) for side in hook.sides))


def _prologues_kept(query, key, prologues: tuple[Hook | None, Hook | None] | None,
                    resolved: str | None = None, *, fill: float | None = None,
                    keep: bool | None = None, in_key: bool = False):
    """`query`, `key`, `prologues` and `in_key` as the call runs them: normalize `(query, key)` prologues
    to `(Hook, Hook) | None` and keep them for Rime's kernels where `keep` holds (or, when `keep` is
    None, where `resolved` runs the whole call on Rime's attention with shared key-head prologue sides), else
    apply them to `query` and `key` eagerly and clear `in_key` if a key prologue transformed `key`."""
    if prologues is None or (prologues[0] is None and prologues[1] is None):
        return query, key, None, in_key
    pair = (prologues[0] or NO_HOOK, prologues[1] or NO_HOOK)
    if keep is None:
        shared = all(extent == 1 for side in pair[1].sides
                     for axis, extent in zip(side.axes, jnp.shape(side.value), strict=True)
                     if axis == "heads")
        keep = (resolved == 'rime' and fill is None and shared
                and primal_alone(resolved) is None
                and not (_cache.FORWARD_MODE_ATTENTION.value and reverse_only(resolved)))
    if keep:
        return query, key, pair, in_key
    return *_prologued(query, key, pair), None, in_key and pair[1].fn is None


def _prologued(query: jax.Array, key: jax.Array, prologues: tuple[Hook, Hook]) -> tuple[jax.Array, jax.Array]:
    """`query` and `key` under their prologues (`hooks.prologued`), as a route that takes none applies them
    first."""
    from dew.nn.kernels.hooks import prologued

    query_hook, key_hook = prologues
    return (prologued(query, query_hook.fn, query_hook.sides), prologued(key, key_hook.fn, key_hook.sides))


def _dropping(rate: float, deterministic: bool, rng) -> jax.Array | None:
    """Dropout seed words when a call drops its weights (`0 < rate < 1`, not `deterministic`, `rng` given),
    else None."""
    if not 0 <= rate < 1:
        raise ValueError(f"dropout_rate must be within [0, 1), got {rate}")
    if not rate or deterministic:
        return None
    if rng is None:
        raise ValueError("training attention dropout requires dropout_rng")
    from .attention_rime import dropout_seed

    return dropout_seed(rng)


def _documents_of(segment_ids, key_segment_ids):
    """A call's documents: its `segment_ids`, or beside the keys' own (`CrossDocuments`)."""
    if key_segment_ids is None:
        return segment_ids
    if segment_ids is None:
        raise ValueError("key_segment_ids are the keys' documents beside the queries' segment_ids")
    return CrossDocuments(segment_ids, key_segment_ids)


# A kernel's launch this host lowers for no GPU of the target, staged as its output's shapes alone and
# refused, named, where a program keeps it as it lowers (`selection.Unlowerable`): a split kernel's arm a
# rematerialized block stages before it is differentiated, whose differentiated program never lowers it.
_unlowered_p = core.Primitive("dew_unlowered_kernel")
_unlowered_p.multiple_results = True
_unlowered_p.def_abstract_eval(lambda *_, avals, choice, kernel, why: avals)


def _refused(*_, avals, choice, kernel, why):
    raise Unlowerable(choice, kernel, why)


_unlowered_p.def_impl(_refused)
mlir.register_lowering(_unlowered_p, lambda ctx, *_, avals, choice, kernel, why: _refused(
    choice=choice, kernel=kernel, why=why, avals=avals))


def unlowered_launch[Tree](choice: str, kernel: str, why: str, like: Tree) -> Tree:
    """A launch of `kernel` this host lowers for no GPU of the target (`why`), its output `like`'s tree of
    shapes (`jax.eval_shape` of a kernel computing the same function): staged, a program that keeps it
    refuses it, named, as it lowers, and one whose derivative replaces it (a split kernel's primal under
    `nn.remat`) never lowers it."""
    leaves, tree = jax.tree.flatten(like)
    avals = tuple(jax_core.ShapedArray(leaf.shape, leaf.dtype, sharding=jax_core.get_cur_mesh_sharding())
                  for leaf in leaves)
    outputs = _unlowered_p.bind(avals=avals, choice=str(choice), kernel=kernel, why=why)
    return jax.tree.unflatten(tree, outputs)


def forward_differentiable(value, tangent, *arrays, precision: str | None = None, primal_alone: bool = False,
                           parameters: tuple[int, ...] = ()):
    """`value(*arrays)`, whose JVP is `tangent`'s: a kernel that defines only
    its reverse-mode derivative, or none, takes its derivatives from a
    reference computing the same function, reverse mode as the transposed JVP.
    `precision` is the kernel's own arithmetic, which the reference's products
    take too (`jax.default_matmul_precision`), so a kernel of IEEE fp32 products
    is not differentiated by TF32 ones; None leaves the products at the
    caller's. Only the arrays a derivative moves are the reference's tangents: a known zero stays
    out of its derivative, where a product's own derivative (`dew.nn.precision.accumulated`'s on a
    CPU) takes its moving operands alone. With `primal_alone`, `value` runs a call no derivative is taken
    of, and a differentiated call's output is `tangent`'s too: its forward and its derivatives one
    kernel's (a split route's FlashAttention or cuDNN forward beside Rime's training, `primal_alone`). The
    arrays at `parameters` are the call's parameters (a bias, the sinks), whose gradients reverse mode
    forms with the others' cotangents (`derivatives.with_tangents_formed_at`)."""
    def meaning(*arrays):
        with contextlib.nullcontext() if precision is None else _facts.at_matmul_precision(precision):
            return tangent(*arrays)

    # The live tangents formed with the parameters' (`with_tangents_formed_at`): reverse mode returns the
    # others' cotangents only with theirs formed.
    def formed(*tangents):
        return with_tangents_formed_at(tuple(tangents), parameters)

    attend = bind(Statement("test_a_fused_attention_call_in_forward_mode_holds_every_order", meaning=meaning),
                  Realization(value, kind=KernelGlue(), schedule=formed, differentiated_meaning=primal_alone))
    return attend(*arrays)


def _attention_kernel(query, key, value, *, bias, sinks, implementation, dtype, precision,
                      force_fp32_for_softmax, causal, sliding_window, mask, softcap,
                      segment_ids, max_segments, lengths, starts, block_groups=None, image_groups=None,
                      key_valid=None, key_runs=None, places=None, query_slots=None, dropout_rate=0.0,
                      dropout_seed=None, dropout_places=None, wide_logits: bool = False,
                      scale_logits: bool = False, mask_fill: float | None = None, in_key: bool = False,
                      prologues: tuple[Hook, Hook] | None = None, output: Hook | None = None,
                      decoding: bool = False, key_sources: int | None = None):
    """Run one whole-sequence attention call on the kernel `attention_kernel` resolved, a decode step's where
    the decode selector chose it (`decoding`, `attention_kernels.DECODE`).

    Splash uses static intervals and packed IDs directly
    and Rime accepts dynamic spans too. Flash and cuDNN take packed sequences where their indexing
    matches the call. Other routes combine visibility into the mask. The reference and Rime also
    accept a masked logit fill, handled by `_filled` for other kernels.
    """
    if implementation != 'rime':
        # A separable bias reaches Rime's attention as its two terms alone, a band as its band
        # (`rime_attention`).
        bias = dense_bias(bias, key.shape[-3])
        if prologues is not None:
            query, key = _prologued(query, key, prologues)
            prologues = None
    visibility = {"block_groups": block_groups, "image_groups": image_groups, "key_valid": key_valid,
                  "key_runs": key_runs, "places": places, "query_slots": query_slots}
    aligned = isinstance(segment_ids, CrossDocuments) and (causal or sliding_window is not None)
    tpu_descriptor = None
    q_len, kv_len = query.shape[-3], key.shape[-3]
    if implementation == 'tpu' and splash_takes(
            q_len, kv_len, bias=bias is not None, query_sinks=sinks is not None and sinks.ndim > 1):
        tpu_descriptor, segment_ids = splash_inputs(
            query.shape[0], q_len, kv_len, shard_heads(query), causal, sliding_window, mask, segment_ids,
            key_value_seq_lengths=lengths, key_value_seq_starts=starts, **visibility)
    if tpu_descriptor is not None:
        mask = None
        causal, sliding_window, lengths, starts = False, None, None, None
    elif implementation != 'rime' and any(x is not None for x in visibility.values()):
        mask = visibility_mask(q_len, kv_len, causal, sliding_window, mask,
                               segment_ids, lengths, starts, **visibility)
        causal, sliding_window, segment_ids, lengths, starts = False, None, None, None, None
    if implementation != 'rime':
        block_groups = image_groups = key_valid = key_runs = places = query_slots = None
    # Another sequence's documents under causality or a window align each document's queries with
    # its last keys (`CrossDocuments`), which splash does not; elsewhere the mask carries them.
    packed = (implementation == 'rime' or (implementation == 'tpu' and not aligned)
              or (implementation == 'flash' and max_segments is not None)
              or (implementation == 'cudnn' and segment_ids is not None and cudnn_packs(
                  not isinstance(segment_ids, CrossDocuments), max_segments is not None,
                  any(x is not None for x in (mask, bias, lengths, starts)))))
    if segment_ids is not None and not packed:
        if aligned:
            inside = cross_document_mask(segment_ids, causal=causal, sliding_window=sliding_window)
            mask = inside if mask is None else jnp.logical_and(mask, inside)
            causal, sliding_window = False, None
        else:
            mask = with_documents(mask, segment_ids)
        # cuDNN takes the documents it runs no packed sequences of as their mask, an additive bias
        # (`kernel_for_materialized_mask`): a cache's aligned ones as it took a cache's mask, a call's own
        # unbounded ones where cuDNN is named.
        segment_ids = None

    def reference(query, key, value, bias, sinks, mask, segment_ids):
        if segment_ids is not None:
            mask = with_documents(mask, segment_ids)
        mask = combined_attention_mask(query.shape[-3], key.shape[-3], causal, sliding_window, mask)
        # The default (`mask_fill` None) excludes a hidden key as Rime's attention and the kernels do
        # (`excluded`), where its dtype's least would tie a visible key whose own logit was that least.
        return reference_attention(query, key, value, mask=mask, bias=bias, sinks=sinks, softcap=softcap,
                                   dtype=dtype, precision=score_precision(precision),
                                   force_fp32_for_softmax=force_fp32_for_softmax, wide_logits=wide_logits,
                                   scale_logits=scale_logits, mask_fill=mask_fill, dropout_rate=dropout_rate,
                                   dropout_seed=dropout_seed, dropout_places=dropout_places,
                                   excluded=mask_fill is None)

    plain = implementation == "reference" or (implementation == "xla" and (
        sinks is not None or softcap is not None or dropout_seed is not None))
    if (plain or implementation == "tpu") and lengths is not None:
        mask = with_key_lengths(mask, lengths, kv_len)
        lengths = None
    if implementation != "rime":
        mask = with_key_starts(mask, starts, kv_len)
        starts = None
    if plain:
        return reference(query, key, value, bias, sinks, mask, segment_ids)

    def fused(query, key, value, bias, sinks, mask, segment_ids):
        return _fused_attention(query, key, value, bias, mask, causal, sliding_window,
                                implementation, softcap=softcap, sinks=sinks,
                                segment_ids=segment_ids, max_segments=max_segments,
                                key_value_seq_lengths=lengths, key_value_seq_starts=starts,
                                block_groups=block_groups, image_groups=image_groups, key_valid=key_valid,
                                key_runs=key_runs, places=places, query_slots=query_slots,
                                dropout_rate=dropout_rate, dropout_seed=dropout_seed,
                                dropout_places=dropout_places, mask_fill=mask_fill, in_key=in_key,
                                tpu_descriptor=tpu_descriptor, prologues=prologues, output=output,
                                decoding=decoding, precision=precision, key_sources=key_sources)
    # Standalone reverse-only kernels need to hold the precision over their backward trace.
    # TPU Flash handles that at its own launch. Splash binds its own products at every order.
    operands = (query, key, value, bias, sinks, mask, segment_ids)
    if reverse_only(implementation) and not asks_default_precision(precision):
        return at_precision(precision, parameters=(3, 4))(fused)(*operands)
    with configured_precision(precision):
        if implementation == 'tpu' and tpu_descriptor is None and _cache.FORWARD_MODE_ATTENTION.value:
            return forward_differentiable(fused, reference, *operands, parameters=(3, 4))
        return fused(*operands)


def score_precision(precision: jax.lax.PrecisionLike) -> jax.lax.PrecisionLike:
    """The precision the reference path forms a call's logits at, the call's `precision` stated: the
    accurate form's IEEE fp32, never a GPU's TF32 nor a narrowing preset, under
    the run's accurate numerics; the stated one otherwise (JAX's configured one where None). A computation
    that trains toward the attention's own weights reads its logits at it (MSA's teacher,
    `block_sparse.msa_query_kls`)."""
    return EXACT_FLOAT32 if generation.numerics().accurate else precision


def reference_only(query, dtype, precision, force_fp32_for_softmax, wide_logits: bool = False) -> bool:
    """Whether a call asks for arithmetic only the reference path performs.

    The four are what every fused kernel's requirements refuse
    (`attention_kernels`' arithmetic requirement): a matmul precision, stated
    or the run's configured one, that whole products of the query's dtype
    with fp32 sums do not compute (`exact_products`: a dot algorithm that
    narrows the operands or widens them; any level, a 16-bit operand's
    exact products at 'highest' among them) or that no config names (a
    pair, a dot algorithm: `configurable_precision`), which a fused kernel
    whose products take none of their own runs at (`_attention_kernel`), a
    softmax outside fp32, a compute dtype other than the inputs', and logits
    formed from queries and keys widened to at least fp32 (`wide_logits`).
    """
    return (not exact_products(precision, query.dtype) or not configurable_precision(precision)
            or not force_fp32_for_softmax
            or (dtype is not None and jnp.dtype(dtype) != query.dtype)
            or wide_logits)


def quantized_rule(sinks: bool, dropout: bool = False) -> str | None:
    """`AttentionCase.quantized`'s kernel for a call with `sinks` or `dropout`: Rime's quantized
    attention where a quantized model's rule owning its products takes it, the reference path where it does
    not; None where no rule owns them or it quantizes no activation."""
    from . import attention_quantized

    rule = attention_quantized.quantizing()
    if rule is None:
        return None
    return 'rime' if attention_quantized.takes(rule) and not (sinks or dropout) else 'reference'

def attention_case(query, key, *, value=None, dtype=None, precision=None, force_fp32_for_softmax=True,
                   softcap=None,
                   sinks=None, causal=False, sliding_window=None, mask=None, bias=None, segment_ids=None,
                   max_segments=None, key_value_seq_lengths=None, key_value_seq_starts=None,
                   block_groups=None, image_groups=None, key_valid=None, key_runs=None, places=None,
                   query_slots=None, dropout: bool = False, dropout_places=None, wide_logits: bool = False,
                   named: str = 'auto', filled: bool = False, in_key: bool = False,
                   prologues: tuple[Hook | None, Hook | None] | None = None, output_hook: Hook | None = None,
                   planned: bool = True, key_sources: int | None = None) -> AttentionCase:
    """The `AttentionCase` of a call `scaled_dot_product_attention` takes under the `named`
    `AttentionImpl`, which decides whether splash might run it; its values `value`'s width, a key's where
    the call names none (values as wide as keys), read as the keys' leading columns where `in_key`
    (`KeyColumns`). On a GPU Rime targets, under a name Rime's launch may take, Rime's planner is asked,
    when a selector asks its plan, of the very launches the call's dispatch makes of its operands,
    `prologues` and `output_hook` (`AttentionCase.declined`, `_rime_declined`): a quantized model's launch,
    or the attention launch; unless `planned` is False, a call whose caller plans the launches it runs
    itself (a work list's, `KVStore.attends_rows`), or runs none of Rime's (a masked call's), whose case
    asks Rime's planner nothing (`_planned_by_its_caller`)."""
    tpu = named == "tpu" or generation.backend() == "tpu"
    if tpu:
        mask, key_valid, key_runs, _ = tpu_visibility(mask, key_valid, key_runs, filled=filled, abstract=True)
    cross = isinstance(segment_ids, CrossDocuments)
    q_len, kv_len = query.shape[-3], key.shape[-3]
    laid = (None if bias is None else bias.shape if isinstance(bias, SeparableBias | RouteBias)
            else jnp.shape(bias))
    # Groups a call reads under causality, or past the window of its runs (`scaled_dot_product_attention`).
    grouped = ((bool(causal) or key_runs is not None)
               and (block_groups is not None or image_groups is not None))
    case = AttentionCase(
        queries=q_len, keys=kv_len, rows=math.prod(query.shape[:-3]), heads=query.shape[-2],
        kv_heads=key.shape[-2],
        head_dim=query.shape[-1], value_dim=(key if value is None else value).shape[-1],
        dtype=jnp.dtype(query.dtype), key_dtype=jnp.dtype(key.dtype),
        value_dtype=jnp.dtype((key if value is None else value).dtype),
        causal=bool(causal), window=sliding_window,
        documents=None if segment_ids is None else 'cross' if cross else 'own',
        aligned=cross and (causal or sliding_window is not None), max_segments=max_segments,
        lengths=key_value_seq_lengths is not None, starts=key_value_seq_starts is not None,
        blocks=grouped, runs=key_runs is not None,
        spans_only=(grouped or key_valid is not None or key_runs is not None or query_slots is not None
                    or (places is not None and sliding_window is not None)),
        mask=mask is not None, bias=bias is not None,
        bias_hook=(bias is not None and laid is not None and len(laid) == 4
                   and laid[-2] in (1, query.shape[1]) and laid[0] in (1, query.shape[0])
                   and laid[1] in (1, query.shape[2])
                   and jnp.dtype(bias.dtype).itemsize <= 4),
        dense_bias=(laid is not None and len(laid) == 4 and laid[-2] > 1
                    and not isinstance(bias, SeparableBias | BandBias | RouteBias)),
        separable_bias=isinstance(bias, SeparableBias | BandBias | RouteBias),
        sinks=sinks is not None, query_sinks=sinks is not None and np.ndim(sinks) > 1, softcap=softcap,
        arithmetic=reference_only(query, dtype, precision, force_fp32_for_softmax, wide_logits),
        products=products_precision(query.dtype, precision),
        # jax.nn's xla attention rounds float64 softmax to fp32 and names BF16_BF16_F32 on pre-sm80 GPUs.
        narrows=(query.dtype == jnp.float64 or (
            query.dtype == jnp.bfloat16 and generation.backend() == 'gpu' and not bf16_dot_runs())),
        shards=sequence_shards(), dropout=dropout, form=generation.numerics().forms,
        quantized=quantized_rule(sinks is not None, dropout), filled=filled, in_key=in_key,
        # A device's launch on a mesh, `[B, T, N, D]` calls' (`on_attention_shards` splits those alone).
        launch=launched(query, key) if query.ndim == 4 else None)
    if tpu and case.splash_mask:
        rows, heads, _ = case.launched
        grid = splash_grid(heads, causal, sliding_window, mask, segment_ids,
                           key_value_seq_lengths=key_value_seq_lengths,
                           key_value_seq_starts=key_value_seq_starts, block_groups=block_groups,
                           image_groups=image_groups, key_valid=key_valid,
                           key_runs=key_runs, places=places, query_slots=query_slots)
        if grid is not None:
            batches, planes = grid
            case = dataclasses.replace(case, splash_bytes=min(rows, batches) * min(heads, planes)
                                        * q_len * kv_len * jnp.dtype(bool).itemsize)
    if not planned:
        case = dataclasses.replace(case, declined=_planned_by_its_caller)
    elif named in RIME_NAMES and target_sm() is not None:
        # Traced only where a selector asks Rime's plan of it (attention's Rime kernels, a quantized model's
        # decode step), never a decode step's own planner (`attention_kernels._decode_refusal`).
        case = dataclasses.replace(case, declined=_rime_declined(
            query, key, key if value is None else value, causal=bool(causal), sliding_window=sliding_window,
            bias=bias, dropout=dropout, filled=filled, in_key=in_key, prologues=prologues,
            output_hook=output_hook, sinks=sinks, softcap=softcap,
            segment_ids=segment_ids, lengths=key_value_seq_lengths, starts=key_value_seq_starts,
            block_groups=block_groups, image_groups=image_groups, key_valid=key_valid, key_runs=key_runs,
            places=places, query_slots=query_slots, dropout_places=dropout_places, precision=precision,
            key_sources=key_sources))
    return case


def resolve_implementation(implementation: AttentionImpl, query, key, *, value=None, dtype=None,
                           precision=None, force_fp32_for_softmax=True, softcap=None, sinks=None,
                           causal=False, sliding_window=None, mask=None, bias=None, segment_ids=None,
                           max_segments=None,
                           key_value_seq_lengths=None, key_value_seq_starts=None, block_groups=None,
                           image_groups=None, key_valid=None, key_runs=None, places=None, query_slots=None,
                           dropout: bool = False, dropout_places=None, wide_logits: bool = False,
                           filled: bool = False,
                           in_key: bool = False, prologues: tuple[Hook | None, Hook | None] | None = None,
                           output_hook: Hook | None = None, published: bool = True,
                           key_sources: int | None = None) -> Route:
    """The route an `AttentionImpl` takes for this call (`Route.kernel`, `Route.forced` what forced it),
    as the attention selector
    reports it (`select`, over `attention_case`): 'auto' takes the kernel the target's row measured
    fastest for the call where it takes it, else the first that does; a named kernel is forced, and
    raises where it does not take the call (xla handing what it cannot honour to the reference path).
    A call of few positions over key lengths is the decode selector's (`DECODE`); a named xla lowers it
    there as jax.nn's own lowering of a decode step, unless `generation.chosen(decode='xla')` names the
    folded attention. A kernel this host cannot lower for an assumed GPU raises (`selection.Unlowerable`).
    Unless `published`, the route is reported nowhere (`selection.decided`): a call's decision read ahead
    of its dispatch (`dispatched_route`), which its dispatch then runs and reports. Its `prologues` and
    `output_hook`, those its dispatch hands Rime's launch, are what Rime's planner is asked of
    (`attention_case`)."""
    attention_implementation(implementation)
    case = attention_case(query, key, value=value, dtype=dtype, precision=precision,
                          force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap, sinks=sinks,
                          causal=causal, sliding_window=sliding_window, mask=mask, bias=bias,
                          segment_ids=segment_ids, max_segments=max_segments,
                          key_value_seq_lengths=key_value_seq_lengths,
                          key_value_seq_starts=key_value_seq_starts, block_groups=block_groups,
                          image_groups=image_groups, key_valid=key_valid, key_runs=key_runs, places=places,
                          query_slots=query_slots, dropout=dropout, dropout_places=dropout_places,
                          wide_logits=wide_logits, named=implementation, filled=filled, in_key=in_key,
                          prologues=prologues, output_hook=output_hook, key_sources=key_sources)
    chosen = select if published else decided
    if not (decodes(case) and implementation in ('auto', 'cudnn', 'xla')):
        return chosen(ATTENTION, case, None if implementation == 'auto' else implementation)
    if implementation == 'xla':
        # An explicit xla's decode step: xla's lowering of it, a decode choice `chosen` names overriding it;
        # what xla hands off, XLA's walk of it blockwise where its scores would not fit, else the reference.
        return chosen(DECODE, case, preference=('xla', BLOCKWISE.name, 'reference'))
    return chosen(DECODE, case, {'auto': None, 'cudnn': 'cudnn'}[implementation])


def _sequence_sharded(query, key, shards: int, *, causal, sliding_window, mask, segment_ids, lengths, starts,
                      spanned: dict):
    """A call's visibility as the sequence exchange takes it (`sequence_parallel_attention`). Where the
    exchange passes them (`visibility_refused`, the predicate it reads too), the call's per-token ids
    (documents, key starts, `spanned`'s block and image groups, key validity, runs, places and query slots)
    travel as its `visibility`: whole beside the all-to-all's whole sequences, or beside the gather's whole
    keys, each striped query reading them at its slot; no dense `[B, 1, S, S]` mask. Elsewhere
    (a cross call the gather takes) each id is the mask it means, its causality, window, documents, key
    lengths and starts among them where `spanned` holds any (`visibility_mask`), and the documents travel
    as the mask they stand for, causality and the window folded in beside them. Returns the causality,
    window, mask and key lengths it takes, whether it materialized a mask its kernel must take
    (`kernel_for_materialized_mask`), and the visibility ids, which a call naming cuDNN takes on that masked
    kernel too (cuDNN takes no mask; its kernel would build one)."""
    queries, keys = query.shape[-3], key.shape[-3]
    ids = {name: x for name, x in {"segment_ids": segment_ids, "key_value_seq_starts": starts,
                                   **spanned}.items() if x is not None}
    slotted = causal or sliding_window is not None
    if ids and visibility_refused(query, key, shards, ids, slotted=slotted) is None:
        return causal, sliding_window, mask, lengths, False, ids
    if any(x is not None for x in spanned.values()):
        mask = visibility_mask(queries, keys, causal, sliding_window, mask, segment_ids, lengths, starts,
                               **spanned)
        return False, None, mask, None, True, None
    built = False
    if isinstance(segment_ids, CrossDocuments) and (causal or sliding_window is not None):
        aligned = cross_document_mask(segment_ids, causal=causal, sliding_window=sliding_window)
        mask = aligned if mask is None else jnp.logical_and(aligned, mask)
        causal, sliding_window, segment_ids, built = False, None, None, True
    if starts is not None:
        mask, built = with_key_starts(mask, starts, keys), True
    if segment_ids is not None:
        documents = with_documents(mask, segment_ids)
        mask = combined_attention_mask(queries, keys, causal, sliding_window, documents)
        return False, None, mask, lengths, True, None
    return causal, sliding_window, mask, lengths, built, None


def kernel_for_materialized_mask(implementation: AttentionImpl, query, key, *, dtype=None, precision=None,
                                 force_fp32_for_softmax=True, wide_logits: bool = False) -> AttentionImpl:
    """The kernel a call that built an explicit mask runs: a kernel the call names, which runs the mask as
    xla does, cuDNN as its dense bias where it takes the call, else refused by its own requirements (a
    pinned kernel kept); else the attention selector's (`_masked_kernel`): one a run's context forces
    (`generation.chosen`), else the xla kernel, the reference path where xla hands the call on.

    cuDNN has no mask argument: jax hands it a bool mask as an additive bias of
    -2**41 in the compute dtype (`combine_bias_and_mask` in
    jax/_src/cudnn/fused_attention_stablehlo.py), and `check_is_flash_attention`
    then refuses an odd length while training. The xla kernel masks by
    exclusion with the same fp32 softmax, at 83.6 ms and 5.80 GiB a step against
    cuDNN's fixed window at 75.8 ms and 4.99 GiB
    (docs/concepts/language_models.md).
    """
    if implementation not in ('auto', 'cudnn', 'xla'):
        return implementation
    if implementation == 'cudnn':
        # Named: its built mask as its dense bias (jax's `combine_bias_and_mask`), or its own refusal.
        return _masked_kernel(implementation, 'cudnn', query, key, ('cudnn',), dtype=dtype,
                              precision=precision, force_fp32_for_softmax=force_fp32_for_softmax,
                              as_bias=True, wide_logits=wide_logits)
    return _masked_kernel(implementation, None if implementation == 'auto' else 'xla', query, key,
                          ('xla', 'reference'), dtype=dtype, precision=precision,
                          force_fp32_for_softmax=force_fp32_for_softmax, wide_logits=wide_logits)


def mask_kernel(implementation: AttentionImpl, query, key, *, as_bias: bool, dtype=None, precision=None,
                force_fp32_for_softmax=True, softcap=None, sinks: bool = False,
                wide_logits: bool = False) -> AttentionImpl:
    """The kernel a call that built its mask runs, decided where the call builds it: where the mask suits
    cuDNN's dense bias (`as_bias`: a window's band, a forward-only cache call over several queries) and the
    call chooses ('auto') or names cudnn, cuDNN where it takes the call, then xla (a call cuDNN cannot
    honour: sinks, a dtype or a width it refuses, a GPU this process does not place it on), then the
    reference path; elsewhere `kernel_for_materialized_mask`'s. A kernel a run's context forces
    (`generation.chosen`) is taken as forced."""
    if not (as_bias and implementation in ('auto', 'cudnn')):
        return kernel_for_materialized_mask(implementation, query, key, dtype=dtype, precision=precision,
                                            force_fp32_for_softmax=force_fp32_for_softmax,
                                            wide_logits=wide_logits)
    return _masked_kernel(implementation, None if implementation == 'auto' else implementation, query, key,
                          ('cudnn', 'xla', 'reference'), dtype=dtype, precision=precision,
                          force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap, sinks=sinks,
                          as_bias=True, wide_logits=wide_logits)


def _masked_kernel(implementation: AttentionImpl, named: str | None, query, key,
                   preference: tuple[str, ...], *, dtype, precision, force_fp32_for_softmax, softcap=None,
                   sinks: bool = False, as_bias: bool = False, wide_logits: bool = False) -> AttentionImpl:
    """The attention selector's kernel for a call of `implementation` with a mask (`selection.selected`,
    reporting nothing: the dispatch that runs it reports its route): `named` where it takes the call, else
    one a run's context forces, else `preference`'s first that takes it, the reference path where xla hands
    it on (`attention_kernels.XLA_SUPPORTS`). A mask the call hands cuDNN as its dense bias (`as_bias`, as
    jax's cuDNN path takes a mask, `combine_bias_and_mask`) is that bias to the selector, its rows' own;
    any other an arbitrary mask (`AttentionCase.mask`), which cuDNN is measured slower at."""
    form = {"bias": True, "dense_bias": True} if as_bias else {"mask": True}
    case = dataclasses.replace(
        attention_case(query, key, dtype=dtype, precision=precision,
                       force_fp32_for_softmax=force_fp32_for_softmax, softcap=softcap,
                       sinks=True if sinks else None, wide_logits=wide_logits, named=implementation,
                       planned=False),
        **form)
    return attention_implementation(selected(ATTENTION, case, named, preference=preference).name)
