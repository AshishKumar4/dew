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

BLOCK = 32
KEY_STEP_BYTES = 8192
QUERIES = 16
WARPS = 4
MAX_SPLITS = 32


def step_keys(dtype, width: int) -> int:
    """Keys per loop step: `algebra.CHUNK` for compensated fp32, else `KEY_STEP_BYTES` floored at `BLOCK`."""
    from .templates import attention_algebra as algebra

    if algebra.compensates(dtype):
        return algebra.CHUNK
    return max(BLOCK, KEY_STEP_BYTES // (width * jnp.dtype(dtype).itemsize))


def step_pages(pool: jax.Array) -> int:
    """Number of pages read together from the key and value pools."""
    return max(1, step_keys(pool.dtype, pool.shape[-1]) // pool.shape[2])


@dataclasses.dataclass(frozen=True)
class Split:
    """Decode launch split count across a row's key steps."""
    splits: int


def _widths(head_dim: int) -> bool:
    return head_dim & (head_dim - 1) == 0 and 16 <= head_dim <= 256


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


def _row_sinks(sinks: jax.Array, kv_heads: int) -> jax.Array:
    rows = sinks.astype(jnp.float32).reshape(kv_heads, -1)
    return jnp.pad(rows, ((0, 0), (0, QUERIES - rows.shape[1])), constant_values=-jnp.inf)


PAGED_GEOMETRY: Requirement["PagedCase"] = Requirement["PagedCase"](
    'geometry',
    lambda case: (case.heads % case.kv_heads == 0 and case.heads // case.kv_heads <= QUERIES
                  and _widths(case.head_dim) and case.page_size is not None
                  and case.page_size & (case.page_size - 1) == 0 and case.page_size <= BLOCK),
    "the paged decode kernel reads at most `QUERIES` query heads a key head, a power-of-two width from 16 "
    "to 256 and a power-of-two page of at most `BLOCK` keys", row='roadmap: decode kernel widths')


def attend_paged(query: jax.Array, key_pages: jax.Array, value_pages: jax.Array, table: jax.Array,
                 lengths: jax.Array, starts=None, *, softcap: float | None = None,
                 sinks: jax.Array | None = None, interpret: bool = False) -> jax.Array:
    """Single-query paged decode attention `[rows, heads, D]` over `[kv_heads, pages, page_size, D]` pools."""
    if table.shape[1] == 0:
        return jnp.zeros((*query.shape[:-1], value_pages.shape[-1]), query.dtype)
    rows, heads, width = query.shape
    kv_heads = key_pages.shape[0]
    # The table padded to whole steps of pages (`step_keys`), each read where its padding names page 0.
    group, pages = heads // kv_heads, step_pages(value_pages)
    grouped = jnp.pad(query.reshape(rows, kv_heads, group, width),
                      ((0, 0), (0, 0), (0, QUERIES - group), (0, 0)))
    table = jnp.pad(table, ((0, 0), (0, -table.shape[1] % pages)))
    sunk = None if sinks is None else _row_sinks(sinks, kv_heads)
    from dew.nn.kernels import decode_launch

    out = decode_launch.PAGED_DECODE(grouped, key_pages, value_pages, table, _spans(lengths, starts), sunk,
                                     interpret=interpret, softcap=softcap)
    return out[:, :, :group].reshape(rows, heads, width)
