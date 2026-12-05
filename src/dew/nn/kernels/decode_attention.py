"""A decode step's attention over a row's own keys, as a Pallas kernel for CUDA.

A serving step decodes every slot of its cache. jax.nn's xla attention, and
the folded form that reads the cache in its own layout
(`dew.nn.decode_geometry.folded_attention`), compute every row over the cache's
whole capacity, idle rows and the slots past a row's length included.
Each program here takes one row, one key head and one of the slices its keys
are cut into (`Split`), and reads only the blocks of the row's span of
keys, from its first (a sliding window's, where the layer has one) to its
length, with an online softmax over them: flash decoding. A windowed layer's
decode had built a mask instead and run jax.nn's xla attention, which
transposed the whole cache at every step: 5.5 of an H100's 21.8 ms decode
step of a 4B model with 42 windowed layers at 64 slots. One slice a row
writes the output itself; more write each slice's fp32 sums, its running
maximum and its softmax's total, which XLA combines (`decode_launch._combined`). A decode
step of a few rows over a long context launches rows x heads programs, two
for one row of Qwen3.5's attention on a GPU of 108 or 132 multiprocessors;
slices fill the GPU, as many as its multiprocessors hold (`decode_launch._heuristic`). Six
of Qwen3.5-0.8B's 256-wide layers at a 384-slot capacity, 128 rows with 16
drawing, took 0.28 ms against the folded form's 1.12 and jax.nn's 2.40 on an
RTX 4080, and 0.20 against 0.33 and 0.41 at 32 rows (docs/performance.md).
Its body is whole-block arithmetic and dots, so a Mosaic GPU port takes it
as is.

The arithmetic is jax.nn's but for the order of its sums: fp32 logits of
the operands, the scale after, an fp32 softmax, its probabilities in the
value's dtype for the value product, which accumulates in fp32 and is
normalized at the end rather than before the product, the slices' sums
combined in fp32 before it. Both products name
the highest precision, so fp32 operands multiply in IEEE fp32 whatever the
default precision, where Triton's default is one TF32 product.

`attend_paged` is the same kernel over a paged cache: a program takes one
row and one key head with the query heads that share it, and reads the row's
pages through its page table. JAX's GPU paged kernel
(`jax.experimental.pallas.ops.gpu.paged_attention`) stores its unnormalized
sums and its split partials in the query's dtype and divides by a bf16
denominator, three roundings where this has one.

A row reads at least one key: an idle slot reads its first.
"""

import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew import _facts
from dew.nn.decode_geometry import grouped_query
from dew.nn.precision import FP32_PRODUCTS
from dew.nn.precision_values import precision_names

from .generation import INHERENT, cuda_at_least
from .selection import Kernel, Refusal, Requirement

if TYPE_CHECKING:
    from dew.nn.attention_kernels import AttentionCase
    from dew.nn.kv_cache import PagedCase

BLOCK = 32
"""The keys a cache holds whole blocks of, and a page at most (`SUPPORTS`, `PAGED_GEOMETRY`): the least a step
of the loop reads (`step_keys`)."""
KEY_STEP_BYTES = 8192
"""The bytes of keys a step of the loop reads, but a compensated walk's (`step_keys`): 32 keys 128 wide at 16
bits, 64 at width 64. ET-DBLOCK (H100 SXM and PCIe, A100, 21 decode shapes each, three reversed rounds): at
width 64 a step of 64 keys against 32 took 0.72 to 0.97 of the time on an H100, 0.76 to 1.01 on a PCIe and
0.87 to 1.00 on an A100; at width 128, 32 keys held their place, wider steps 1.00 to 1.07."""
QUERIES = 16
"""Query positions a program holds: the fewest a tensor-core dot takes."""
WARPS = 4
DTYPES = (jnp.float32, jnp.bfloat16, jnp.float16)
"""The dtypes it attends in: its products' own precision, accumulated in fp32."""


def step_keys(dtype, width: int, keys: int | None = None) -> int:
    """The keys a step of the loop reads over values of `dtype` and keys `width` wide: those whose tile holds
    `KEY_STEP_BYTES`, at least `BLOCK`, and over a dense cache of `keys` the most of them, in whole `BLOCK`s,
    that divide it, so no step reads past it; or one chain of a compensated walk's (`algebra.CHUNK`, fp32's,
    `algebra.compensates`), whose step then sums its product whole, where a step of `BLOCK` keys would split
    its value tile in registers, a layout change through shared memory (116736 bytes at 256-wide fp32 heads,
    past an sm120 block's 101376)."""
    from .templates import attention_algebra as algebra

    if algebra.compensates(dtype):
        return algebra.CHUNK
    most = max(BLOCK, KEY_STEP_BYTES // (width * jnp.dtype(dtype).itemsize))
    if keys is None:
        return most
    return next(step for step in range(most, BLOCK - 1, -BLOCK) if keys % step == 0)

MAX_SPLITS = 32
"""The most slices a launch cuts a row's keys into (`Split`), held to the float64 gate on the GPU."""

@dataclasses.dataclass(frozen=True)
class Split:
    """A decode launch's config: the slices each row's keys are cut into, a program each, in whole
    steps of the loop."""
    splits: int


def _widths(head_dim: int) -> bool:
    """Whether the kernels take heads `head_dim` wide: a power of two from 16 to 256."""
    return head_dim & (head_dim - 1) == 0 and 16 <= head_dim <= 256


def _power_width(case: "AttentionCase") -> bool:
    return _widths(case.head_dim)


_Need = Requirement["AttentionCase"]
"""A requirement of an `AttentionCase`, the decode selector's case."""


def fast_form() -> bool:
    """Whether a direct cache or selection walk may use its fast-only arithmetic on this call."""
    from .generation import numerics

    return numerics().forms == "fast"


FAST_FORM = Requirement[object]('form', lambda case: fast_form(), "the decode kernel has no accurate form",
                               row=INHERENT)


def run_products(case: "AttentionCase") -> bool:
    """Whether a decode kernel computes the products the run declares where the call states none
    (`jax_default_matmul_precision`, a run's `Numerics.matmul`; a call's own non-default precision is its
    `arithmetic`). JAX's default leaves them to the backend, which any kernel's are. A declaration names
    them: fp32 operands in IEEE fp32 (`highest`, F32_F32_F32), which the decode kernels compute (the decode
    kernel's highest precision, the template's exact parts), not TF32's or bf16 passes', which xla's
    attention honors; 16-bit operands summed in fp32, every declaration but an algorithm summing narrower."""
    names = precision_names(_facts.configured("jax_default_matmul_precision")) - {"DEFAULT"}
    if not names:
        return True
    if jnp.dtype(case.dtype) == jnp.dtype(jnp.float32):
        return names <= FP32_PRODUCTS
    return not any(name.endswith(("_BF16", "_F16")) for name in names)


PRODUCTS = _Need('products', run_products,
                 lambda case: f"the run declares products ({_facts.configured("jax_default_matmul_precision")}) the "
                              f"decode kernels do not compute for {case.dtype} operands: xla's attention "
                              "honors them", row=INHERENT)
"""The run's declared products a decode kernel computes (`run_products`), the decode selector's kernels'
requirement beside the call's own `arithmetic`: no kernel replaces a declaration with its own products."""


CUDA = Requirement[object]('capability', lambda case: cuda_at_least(8, 0),
                           "the decode kernel needs a CUDA GPU of sm80 or later", row=INHERENT)


@dataclasses.dataclass(frozen=True)
class IndexedKernel[C](Kernel[C]):
    """A paged or selected attention kernel: only an otherwise admitted call derives its launch."""

    tiles: Requirement[C] = dataclasses.field(kw_only=True)

    def refusals(self, case: C, forced: bool = False) -> Iterator[Refusal]:
        facts = super().refusals(case, forced)
        if (first := next(facts, None)) is not None:
            # A named rejection can be inspected after its target or numerics scope has exited. Retain the
            # cheap reasons under the original scope; a rejected call has no launch to plan or diagnose.
            others = tuple(facts) if forced else facts
            yield first
            yield from others
        elif (reason := self.tiles.check(case)) is not None:
            yield reason


SUPPORTS = (
    CUDA,
    _Need('queries', lambda case: case.heads % case.kv_heads == 0
          and case.queries * (case.heads // case.kv_heads) <= QUERIES,
          lambda case: f"the call's {case.queries} query positions of {case.heads} query heads over "
                       f"{case.kv_heads} key heads are past the {QUERIES} rows a program holds",
          row=INHERENT),
    _Need('width', _power_width,
          lambda case: f"the heads are {case.head_dim} wide, not a power of two from 16 to 256",
          row='roadmap: decode kernel widths'),
    _Need('capacity', lambda case: case.keys % BLOCK == 0,
          lambda case: f"the cache holds {case.keys} keys, not whole blocks of {BLOCK}",
          row='roadmap: decode kernel capacities'),
    _Need('dtype', lambda case: case.dtype == case.key_dtype and case.dtype in DTYPES,
          lambda case: f"the queries are {case.dtype} over {case.key_dtype} keys; the kernel takes one of "
                       "fp32, bf16 and fp16 on both, float64 going to the reference path", row=INHERENT),
    _Need('arithmetic', lambda case: not case.arithmetic,
          "the call asks for arithmetic only the reference path computes", row=INHERENT),
    PRODUCTS,
)
"""The decode kernel's requirements of a call the decode selector serves (`dew.nn.attention_kernels.DECODE`,
over an `AttentionCase`): a GPU Dew's Triton kernels run on, at most `QUERIES` positions, a
power-of-two width from 16 to 256, a capacity of whole blocks, one of its dtypes on both sides and the
run's declared products (`PRODUCTS`)."""


def _spans(lengths: jax.Array, starts: jax.Array | None) -> jax.Array:
    """Each row's first key and its length, `[rows, 2]` int32."""
    lengths = jnp.asarray(lengths, jnp.int32)
    starts = jnp.zeros_like(lengths) if starts is None else jnp.asarray(starts, jnp.int32)
    return jnp.stack([starts, lengths], axis=1)


def attend(query: jax.Array, key: jax.Array, value: jax.Array, lengths: jax.Array, starts=None, *,
           softcap: float | None = None, sinks: jax.Array | None = None, natural: bool | None = None,
           interpret: bool = False) -> jax.Array:
    """Attention of `query` `[B, T, N, D]` over the keys from `starts` `[B]`
    (0 where None) to `lengths` `[B]` of `key` and `value` `[B, S, K, D]`, a
    query head reading the key head it shares with `N // K` others, `[B, T, N,
    D]` out, `interpret` running it on the CPU. A row reads only the blocks its
    keys fill, so a window over a long cache costs the window. Each row's start
    is below its length. A key head's query heads are its query positions, so
    the call's positions times its group are at most `QUERIES`. A `softcap`
    bounds the scaled logits (`softcap · tanh(logit / softcap)`, Gemma 2's);
    `sinks` `[N]` put one value-free logit a head in each row's softmax;
    `natural` keeps the logits natural (`algebra.Forward.base2`; None: for fp32
    operands alone, `decode_launch._spec`). Its Pallas call has no derivative:
    `dew.nn.attention` differentiates it as the attention it stands in for. A
    cache of no keys gives the empty result (`_empty`), no launch."""
    if key.shape[1] == 0:
        return _empty(query, value)
    sunk = None if sinks is None else _row_sinks(sinks, key.shape[2], query.shape[1])

    def launched(grouped, key, value):
        from dew.nn.kernels import decode_launch

        # A key head's query heads as its query positions, `t * group + g` for head `k * group + g`.
        rows = grouped.shape[1]
        padded = jnp.pad(grouped, ((0, 0), (0, QUERIES - rows), (0, 0), (0, 0)))
        out = decode_launch.DECODE(padded, key, value, _spans(lengths, starts), sunk, interpret=interpret,
                                   softcap=softcap, natural=natural)
        return out[:, :rows]

    return grouped_query(launched, query, key, value)


def _empty(query: jax.Array, value: jax.Array) -> jax.Array:
    """A decode step's output over a cache of no keys, the reference's value product over none, sinks or
    not (`attention_sinks`): zero, `query`'s shape at the values' width, before any launch forms a split
    config over no steps (audit K6: none fit, an IndexError on an A100 and an H100)."""
    return jnp.zeros((*query.shape[:-1], value.shape[-1]), query.dtype)


def _row_sinks(sinks: jax.Array, kv_heads: int, positions: int) -> jax.Array:
    """Each key head's query rows' sinks `[kv_heads, QUERIES]` from the query heads' `sinks` `[N]`: row
    `t * group + g` of key head `k` is query head `k * group + g`'s, a row past the call's -inf, which
    no softmax counts."""
    rows = jnp.tile(sinks.astype(jnp.float32).reshape(kv_heads, -1), (1, positions))
    return jnp.pad(rows, ((0, 0), (0, QUERIES - rows.shape[1])), constant_values=-jnp.inf)


def _paged_geometry(case: "PagedCase") -> bool:
    return (case.heads % case.kv_heads == 0 and case.heads // case.kv_heads <= QUERIES
            and _widths(case.head_dim) and case.page_size is not None
            and case.page_size & (case.page_size - 1) == 0 and case.page_size <= BLOCK)


PAGED_GEOMETRY = Requirement["PagedCase"](
    'geometry', _paged_geometry,
    "the paged decode kernel reads at most `QUERIES` query heads a key head, a power-of-two width from 16 "
    "to 256 and a power-of-two page of at most `BLOCK` keys", row='roadmap: decode kernel widths')
"""What `attend_paged` needs of a paged decode step (`dew.nn.kv_cache.PagedCase`), which the paged
selector's GPU kernel declares (`dew.nn.kv_cache.TRITON_PAGED_SUPPORTS`)."""


def attend_paged(query: jax.Array, key_pages: jax.Array, value_pages: jax.Array, table: jax.Array,
                 lengths: jax.Array, starts=None, *, softcap: float | None = None,
                 sinks: jax.Array | None = None, natural: bool | None = None,
                 interpret: bool = False) -> jax.Array:
    """Attention of one query a row `[rows, heads, D]` over the keys from
    `starts` `[rows]` (0 where None) to `lengths` `[rows]` of that row's pages,
    `table` `[rows, per_row]` naming them in the `[kv_heads, pages, page_size,
    D]` pools; a query head reads the key head it shares with `heads //
    kv_heads` others; a `softcap` bounds the scaled logits and `sinks` `[heads]`
    join each row's softmax and `natural` keeps the logits natural as `attend`'s.
    `[rows, heads, D]` out, `interpret`
    running it on the CPU. A table of no pages gives the empty result
    (`_empty`), no launch."""
    if table.shape[1] == 0:
        return _empty(query, value_pages)
    rows, heads, width = query.shape
    kv_heads, _, page_size, _ = key_pages.shape
    # The table padded to whole steps of pages (`step_keys`), each read where its padding names page 0.
    group, pages = heads // kv_heads, max(step_keys(value_pages.dtype, width) // page_size, 1)
    grouped = jnp.pad(query.reshape(rows, kv_heads, group, width),
                      ((0, 0), (0, 0), (0, QUERIES - group), (0, 0)))
    table = jnp.pad(table, ((0, 0), (0, -table.shape[1] % pages)))
    sunk = None if sinks is None else _row_sinks(sinks, kv_heads, 1)
    from dew.nn.kernels import decode_launch

    out = decode_launch.PAGED_DECODE(grouped, key_pages, value_pages, table, _spans(lengths, starts), sunk,
                                     interpret=interpret, softcap=softcap, natural=natural)
    return out[:, :, :group].reshape(rows, heads, width)
