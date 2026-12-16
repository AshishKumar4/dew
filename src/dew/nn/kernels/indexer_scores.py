"""A lightning indexer's scores on a GPU (`sparse_selection.summed_agreements`' launch): each query's
`sum_h relu(q_h . k) * scale` against every key, its heads' agreements formed and summed in registers.

XLA forms the agreements `[B, S, H, T]` (`index_agreements`) as one product, writes them and reads them back
for their relu and head sum, the scores `H` times smaller (row 17199: a QSA layer's 8.59 GB of fp32 at 32768
queries over 8192 windows and 8 heads, 240.5 GB of a 28-layer step). A program here takes a block of queries
and of keys: each head's 16-bit product on the tensor cores, summed in fp32, its relu added to the block's
scores, which alone it writes (DeepGEMM's `fp8_mqa_logits`, a V3.2 indexer's, holds its heads alike)."""
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from dew.nn.kernels import launches
from dew.nn.kernels.templates import outputs

QUERIES = 64
"""The queries a program scores."""
KEYS = 128
"""The keys a program scores each of its queries against."""


def indexer_scores(query, keys, scale: float, *, interpret: bool = False):
    """`sum_h relu(query[:, :, h] . keys) * scale` `[B, S, T]` in fp32 of 16-bit `query` `[B, S, H, D]`
    against the keys every query shares, `keys` `[B, T, D]`: each head's product summed in fp32, as
    `index_agreements`' fp32 product of 16-bit values is, exactly, but for the order of its sums. A tile's
    contraction the least power of two at or past `D` and 16: a whole one's lanes sliced, as a tile loads
    them contiguously; a wider one's indexed, those past `D` loaded as zeros, which add nothing to a
    product. The operands as they are, a query's heads its lanes' runs of `D`."""
    rows, length, heads, width = query.shape
    total = keys.shape[1]
    reach = max(16, pl.next_power_of_2(width))
    flat = query.reshape(rows, length, heads * width)

    def kernel(query_ref, keys_ref, out_ref):
        row, tile, block = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        lanes, at = jnp.arange(reach), tile * QUERIES + jnp.arange(QUERIES)
        key = block * KEYS + jnp.arange(KEYS)
        held, within, used = at < length, key < total, (lanes < width)[None, :]

        def loaded(ref, first: int, count: int, place, offset: int, kept):
            # `count` entries of the row's from `first` (their places `place`), the tile's lanes from
            # `offset`; the mask reads none of the entries or lanes past the operand's own.
            if reach == width:
                return triton.load(ref.at[row, pl.ds(first, count), pl.ds(offset, width)],
                                   mask=jnp.broadcast_to(kept[:, None], (count, width)), other=0)
            return triton.load(ref.at[row, place[:, None], offset + lanes[None, :]],
                               mask=kept[:, None] & used, other=0)

        taken = loaded(keys_ref, block * KEYS, KEYS, key, 0, within)
        summed = jnp.zeros((QUERIES, KEYS), jnp.float32)
        for head in range(heads):
            asked = loaded(query_ref, tile * QUERIES, QUERIES, at, head * width, held)
            summed += jnp.maximum(jnp.dot(asked, taken.T, preferred_element_type=jnp.float32), 0.0)
        triton.store(out_ref.at[row, pl.ds(tile * QUERIES, QUERIES), pl.ds(block * KEYS, KEYS)],
                     summed * scale, mask=held[:, None] & within[None, :])

    moved = query.size * query.dtype.itemsize + keys.size * keys.dtype.itemsize + 4 * rows * length * total
    return launches.pallas_call(
        kernel, name="indexer_scores", grid=(rows, pl.cdiv(length, QUERIES), pl.cdiv(total, KEYS)),
        out_shape=outputs.output(jnp.float32, outputs.axis(flat, 0), outputs.axis(flat, 1),
                                 outputs.axis(keys, 1)),
        interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=2),
        cost_estimate=pl.CostEstimate(flops=2 * rows * length * heads * total * width, transcendentals=0,
                                      bytes_accessed=moved))(flat, keys)
