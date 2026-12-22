"""Paged-cache decode attention (`attend_paged`) and shared decode selector requirements (`FAST_FORM`,
`PRODUCTS`, `CUDA`, `IndexedKernel`).

Each program handles one batch row, one KV head (with its shared query heads), and one key slice (`Split`),
reading only that row's active pages via its page table with online fp32 softmax. Multiple slices emit fp32
partials combined by `decode_launch._combined`; contiguous-cache decode lives in `templates.attention_decode`.
"""

import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew import _facts
from dew.nn.precision import FP32_PRODUCTS
from dew.nn.precision_values import precision_names

from .generation import INHERENT, cuda_at_least
from .selection import Kernel, Refusal, Requirement

if TYPE_CHECKING:
    from dew.nn.attention_kernels import AttentionCase
    from dew.nn.kv_cache import PagedCase
    from dew.nn.kv_formats import ScalePair

BLOCK = 32
KEY_STEP_BYTES = 8192
QUERIES = 16
"""The fewest query rows a paged decode program's products take (Triton's `tl.dot`'s least M): a key head's
query heads pad to a power of two of at least these (`query_rows`)."""
WARPS = 4


def query_rows(group: int) -> int:
    """The query rows a paged decode program holds for a key head's `group` query heads: a power of two
    (Triton's tensors') of at least `QUERIES`."""
    return max(QUERIES, 1 << max(0, group - 1).bit_length())


def step_keys(dtype, width: int) -> int:
    """Keys per loop step: `KEY_STEP_BYTES` floored at `BLOCK`."""
    return max(BLOCK, KEY_STEP_BYTES // (width * jnp.dtype(dtype).itemsize))


def step_pages(pool: jax.Array) -> int:
    """Number of pages read together from the key and value pools."""
    return max(1, step_keys(pool.dtype, pool.shape[-1]) // pool.shape[2])


def page_steps(pool: jax.Array) -> int:
    """The steps a page of more keys than a step reads takes (`step_keys`), each a slice of it, both powers
    of two; one where a step reads whole pages (`step_pages`)."""
    return max(1, pool.shape[2] // step_keys(pool.dtype, pool.shape[-1]))


def step_block(pool: jax.Array) -> int:
    """The keys a step reads: its whole pages' (`step_pages`), or a slice of one page (`page_steps`)."""
    return step_pages(pool) * pool.shape[2] // page_steps(pool)


@dataclasses.dataclass(frozen=True)
class Split:
    """Decode launch split count across a row's key steps."""
    splits: int


def _widths(head_dim: int) -> bool:
    """A power-of-two width (Triton's tensors') of at least `tl.dot`'s least depth, its least rows'
    (`QUERIES`)."""
    return head_dim & (head_dim - 1) == 0 and head_dim >= QUERIES


_Need = Requirement["AttentionCase"]


def fast_form() -> bool:
    """Whether the current numerics scope permits fast-only decode arithmetic."""
    from .generation import numerics

    return numerics().forms == "fast"


FAST_FORM = Requirement[object]('form', lambda case: fast_form(), "the decode kernel has no accurate form",
                               row=INHERENT)


def run_products(case: "AttentionCase") -> bool:
    """Whether decode kernels honor the run's declared default matmul precision for `case.dtype`."""
    names = precision_names(_facts.matmul_precision()) - {"DEFAULT"}
    if not names:
        return True
    if jnp.dtype(case.dtype) == jnp.dtype(jnp.float32):
        return names <= FP32_PRODUCTS
    return not any(name.endswith(("_BF16", "_F16")) for name in names)


PRODUCTS = _Need('products', run_products,
                 lambda case: f"the run declares products ({_facts.matmul_precision()}) the "
                              f"decode kernels do not compute for {case.dtype} operands: xla's attention "
                              "honors them", row=INHERENT)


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


def _spans(lengths: jax.Array, starts: jax.Array | None) -> jax.Array:
    lengths = jnp.asarray(lengths, jnp.int32)
    starts = jnp.zeros_like(lengths) if starts is None else jnp.asarray(starts, jnp.int32)
    return jnp.stack([starts, lengths], axis=1)


def _row_sinks(sinks: jax.Array, kv_heads: int, held: int) -> jax.Array:
    rows = sinks.astype(jnp.float32).reshape(kv_heads, -1)
    return jnp.pad(rows, ((0, 0), (0, held - rows.shape[1])), constant_values=-jnp.inf)


PAGED_GEOMETRY: Requirement["PagedCase"] = Requirement["PagedCase"](
    'geometry',
    lambda case: (case.heads % case.kv_heads == 0 and _widths(case.head_dim) and case.page_size is not None
                  and case.page_size & (case.page_size - 1) == 0),
    "the paged decode kernel reads a key head's whole query heads, a power-of-two width of at least 16 and "
    "power-of-two pages: Triton's tensors and `tl.dot`'s least depth",
    row=INHERENT)


def attend_paged(query: jax.Array, key_pages: jax.Array, value_pages: jax.Array, table: jax.Array,
                 lengths: jax.Array, starts=None, *, softcap: float | None = None,
                 sinks: jax.Array | None = None, scales: "ScalePair | None" = None,
                 interpret: bool = False) -> jax.Array:
    """Single-query paged decode attention `[rows, heads, D]` over `[kv_heads, pages, page_size, D]` pools
    (plain 16-bit/fp32 pools, or OCP block-32 E8M0 MXFP8 code pools with paired `scales: ScalePair` of
    `[kv_heads, pages, page_size, D/32]` scales decoded per tile inside the paged walk, row 19379)."""
    if table.shape[1] == 0:
        return jnp.zeros((*query.shape[:-1], value_pages.shape[-1]), query.dtype)
    rows, heads, width = query.shape
    kv_heads = key_pages.shape[0]
    # The table padded to whole steps of pages (`step_keys`), each read where its padding names page 0.
    group, pages = heads // kv_heads, step_pages(value_pages)
    held = query_rows(group)
    grouped = jnp.pad(query.reshape(rows, kv_heads, group, width),
                      ((0, 0), (0, 0), (0, held - group), (0, 0)))
    table = jnp.pad(table, ((0, 0), (0, -table.shape[1] % pages)))
    sunk = None if sinks is None else _row_sinks(sinks, kv_heads, held)
    from dew.nn.kernels import decode_launch
    from dew.nn.kv_formats import ScalePair

    raw_scales = None if scales is None else ScalePair(
        jax.lax.bitcast_convert_type(scales.keys, jnp.uint8),
        jax.lax.bitcast_convert_type(scales.values, jnp.uint8))
    out = decode_launch.PAGED_DECODE(grouped, key_pages, value_pages, table, _spans(lengths, starts), sunk,
                                     scales=raw_scales, interpret=interpret, softcap=softcap)
    return out[:, :, :group].reshape(rows, heads, width)
