"""A lightning indexer's scores on a GPU (`sparse_selection.summed_agreements`' launch): each query's
`sum_h relu(q_h . k) * scale` against every key, its heads' agreements formed and summed in registers.

XLA forms the agreements `[B, S, H, T]` (`index_agreements`) as one product, writes them and reads them back
for their relu and head sum, the scores `H` times smaller (row 17199: a QSA layer's 8.59 GB of fp32 at 32768
queries over 8192 windows and 8 heads, 240.5 GB of a 28-layer step). A program here takes a block of queries
and of keys: each head's 16-bit product on the tensor cores, summed in fp32, its relu added to the block's
scores, which alone it writes (DeepGEMM's `fp8_mqa_logits`, a V3.2 indexer's, holds its heads alike). It takes
its heads in a loop, so the memory it holds is the same at any count of them."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from dew.nn.kernels import launches
from dew.nn.kernels.templates import outputs
from dew.nn.paged_entries import PagedEntries

QUERIES = 64
"""The most queries a program scores: a call of fewer scores as many as the least power of two at or past its
own, 16 at least (an mma.sync tile's rows), so a decode step's one query reads 16 rows, not 64 (row 17334)."""
KEYS = 128
"""The keys a program scores each of its queries against."""


def indexer_scores(query, keys: jax.Array | PagedEntries, scale: float, *, live: jax.Array | None = None,
                   offset: jax.Array | int = 0, window_count: int | None = None,
                   interpret: bool = False):
    """`sum_h relu(query[:, :, h] . keys) * scale` `[B, S, chunk]` in fp32 of 16-bit `query` `[B, S, H, D]`
    against the keys every query shares, `keys` `[B, T, D]`, or a paged cache's where they lie
    (`PagedEntries`, its tables naming pages of its whole pool), each read through its row's table, over the
    slice `[offset, offset + chunk)` (`chunk = T` when `window_count is None`): each head's product summed in
    fp32, as `index_agreements`' fp32 product of 16-bit values is, exactly, but for the order of its sums. A
    row's keys past its `live` `[B]` first are neither read, a table's page past them none of its row's, nor
    multiplied where a program's are all past them, and score zero. A tile's contraction the least power of
    two at or past `D` and 16, its loads indexed by rows and lanes and masked past the operands' own, the
    lanes past `D` loaded as zeros, which add nothing to a product: the operands as they are, no padded
    copy."""
    rows, length, heads, width = query.shape
    paged = keys if isinstance(keys, PagedEntries) else None
    if isinstance(keys, PagedEntries):
        held_keys, total = (keys.pool, keys.table), keys.count
        count = outputs.axis(keys.table, 1).sized(total if window_count is None else window_count)
    else:
        held_keys, total = (keys,), keys.shape[1]
        count = outputs.axis(keys, 1) if window_count is None else outputs.axis(keys, 1).sized(window_count)
    chunk = count.size
    if chunk == 0 or rows == 0 or length == 0:
        return jnp.zeros((rows, length, chunk), jnp.float32)
    reach = max(16, pl.next_power_of_2(width))
    tile = max(16, min(QUERIES, pl.next_power_of_2(length)))
    has_offset = not (isinstance(offset, int) and offset == 0)
    operands = (query, *held_keys, *(() if live is None else (live,)),
                *((jnp.asarray(offset, jnp.int32).reshape(1),) if has_offset else ()))

    def kernel(query_ref, keys_ref, *refs):
        *sides, out_ref = refs
        table_ref, rest = (sides[0], sides[1:]) if paged is not None else (None, sides)
        live_ref, rest = (rest[0], rest[1:]) if live is not None else (None, rest)
        off_ref = rest[0] if has_offset else None
        row, place, block = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        lanes, at = jnp.arange(reach), place * tile + jnp.arange(tile)
        local_key = block * KEYS + jnp.arange(KEYS)
        base = (0 if off_ref is None else off_ref[0]) + block * KEYS
        key = base + jnp.arange(KEYS)
        held, used = at < length, (lanes < width)[None, :]
        in_chunk = (local_key < chunk) & (key < total)
        within = in_chunk if live_ref is None else (in_chunk & (key < live_ref[row]))

        def scored():
            # The masks read none of the queries, keys or lanes past the operands' own.
            safe_key = jnp.where(within, key, 0)
            if paged is None:
                where = (row, safe_key[:, None])
            else:
                assert table_ref is not None
                column, in_page = paged.places(safe_key)
                page = triton.load(table_ref.at[row, column], mask=within, other=0)
                where = (page[:, None], in_page[:, None])
            taken = triton.load(keys_ref.at[(*where, lanes[None, :])], mask=within[:, None] & used, other=0)
            # Turned outside the loop: Triton stages a product's operand where its value is made, so the keys
            # turned within it would be written to shared memory again for every head.
            asking, turned = held[:, None] & used, taken.T

            def add_head(head, summed):
                asked = triton.load(query_ref.at[row, at[:, None], head, lanes[None, :]],
                                    mask=asking, other=0)
                return summed + jnp.maximum(jnp.dot(asked, turned, preferred_element_type=jnp.float32), 0.0)

            # A loop, never unrolled: a Blackwell product accumulates in tensor memory, a tile's in 64 of
            # its 512 columns, and unrolled heads each held their own, so 16 of them asked for 1024 and XLA
            # refused the kernel. The loop reuses one head's, or two heads' where Triton pipelines it, a
            # head's queries staged while the head before multiplies.
            return jax.lax.fori_loop(0, heads, add_head, jnp.zeros((tile, KEYS), jnp.float32)) * scale

        scores = scored() if live_ref is None else jax.lax.cond(
            base < live_ref[row], scored, lambda: jnp.zeros((tile, KEYS), jnp.float32))
        triton.store(out_ref.at[row, pl.ds(place * tile, tile), pl.ds(block * KEYS, KEYS)], scores,
                     mask=held[:, None] & (local_key < chunk)[None, :])

    dtype = held_keys[0].dtype
    moved = (query.size * query.dtype.itemsize + rows * chunk * width * dtype.itemsize
             + 4 * rows * length * chunk)
    return launches.pallas_call(
        kernel, name="indexer_scores", grid=(rows, pl.cdiv(length, tile), pl.cdiv(chunk, KEYS)),
        out_shape=outputs.output(jnp.float32, outputs.axis(query, 0), outputs.axis(query, 1), count),
        interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=2),
        cost_estimate=pl.CostEstimate(flops=2 * rows * length * heads * chunk * width, transcendentals=0,
                                      bytes_accessed=moved))(*operands)
