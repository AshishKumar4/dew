"""A selection's keys packed as bits on a GPU (`sparse_selection.selected_bits`' launch): each query's words
written where the template's walks read them, `[B, W, Q]`, a block of queries at a time.

XLA lays the packing out as its consumer's words, the words' queries minor: each output word a query's 32
gathers down the selection's columns, a query's row apart from its neighbour's (row 17106: 6.13 ms of a B200's
QSA step at 32768 queries, beside its top-k mask's 5.78 ms and its attention's 3.16 ms). A program here
takes a block of queries and of words: a word's 32 keys' entries read once, each bit's choices gathered along
its queries' rows of the selection (a word's keys' entries adjacent), its words written along the queries."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from dew.nn.kernels import launches
from dew.nn.kernels.templates import outputs

QUERIES = 64
"""The queries a program packs."""
WORDS = 8
"""The words a program packs for each of its queries, 32 keys each."""


def packed_bits(chosen, entry, own=None, documents=None, *, interpret: bool = False):
    """The words `[B, W, Q]` (int32, bit `b` of word `w` key `32 w + b`) of a selection `chosen` `[B, Q, T]`:
    key `k`'s bit its entry's choice (`entry` `[B, 32 W]`, outside `[0, T)` none), or within its query's own
    run (`own` `[B, Q, 2]`, where given), and where `documents` `([B, Q], [B, 32 W])` are given, only for the
    queries of its id, a key of id 0 none's (`sparse_selection._packed_xla`'s bits)."""
    rows, queries, entries = chosen.shape
    words = entry.shape[-1] // 32
    operands = (chosen.astype(jnp.int8), entry.astype(jnp.int32),
                *(() if own is None else (own.astype(jnp.int32),)),
                *(() if documents is None else tuple(ids.astype(jnp.int32) for ids in documents)))

    def kernel(chosen_ref, entry_ref, *refs):
        own_ref, *ids, out_ref = (None, *refs) if own is None else refs
        row, block, tile = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        query = tile * QUERIES + jnp.arange(QUERIES)
        word = block * WORDS + jnp.arange(WORDS)
        held, within = query < queries, word < words
        # Each query's own run `[first, last)`, where given.
        run = None if own_ref is None else tuple(
            triton.load(own_ref.at[row, query, end], mask=held, other=0)[:, None] for end in (0, 1))
        own_id = triton.load(ids[0].at[row, query], mask=held, other=0)[:, None] if ids else None

        def pack_active():
            packed = jnp.zeros((QUERIES, WORDS), jnp.int32)
            for bit in range(32):
                key = word * 32 + bit
                at = triton.load(entry_ref.at[row, key], mask=within, other=-1)
                named = (at >= 0) & (at < entries)
                if ids:
                    key_id = triton.load(ids[1].at[row, key], mask=within, other=0)[None, :]
                    same_doc = (key_id == own_id) & (key_id != 0)
                    load_mask = held[:, None] & named[None, :] & same_doc
                else:
                    same_doc = None
                    load_mask = held[:, None] & named[None, :]
                seen = triton.load(chosen_ref.at[row, query[:, None], jnp.clip(at, 0, entries - 1)[None, :]],
                                   mask=load_mask, other=0) != 0
                if run is not None:
                    seen = seen | ((key[None, :] >= run[0]) & (key[None, :] < run[1]))
                if same_doc is not None:
                    seen = seen & same_doc
                packed = packed | jnp.where(seen, jnp.left_shift(jnp.int32(1), bit), 0)
            return packed

        if ids:
            # Skip the 32-bit gather loop whenever this query tile's nonzero document IDs have an empty
            # interval overlap with this word block's nonzero document IDs (sound for arbitrary ID ordering).
            block_keys = block * (WORDS * 32) + jnp.arange(WORDS * 32)
            k_within = block_keys < words * 32
            k_ids = triton.load(ids[1].at[row, block_keys], mask=k_within, other=0)
            assert own_id is not None
            q_vec = own_id[:, 0]
            q_live, k_live = held & (q_vec != 0), k_within & (k_ids != 0)
            hi = jnp.int32(jnp.iinfo(jnp.int32).max)
            lo = jnp.int32(jnp.iinfo(jnp.int32).min)
            q_min, q_max = jnp.min(jnp.where(q_live, q_vec, hi)), jnp.max(jnp.where(q_live, q_vec, lo))
            k_min, k_max = jnp.min(jnp.where(k_live, k_ids, hi)), jnp.max(jnp.where(k_live, k_ids, lo))
            overlap = jnp.any(q_live) & jnp.any(k_live) & (q_min <= k_max) & (k_min <= q_max)
            packed = jax.lax.cond(overlap, pack_active, lambda: jnp.zeros((QUERIES, WORDS), jnp.int32))
        else:
            packed = pack_active()
        triton.store(out_ref.at[row, word[:, None], query[None, :]], packed.T,
                     mask=within[:, None] & held[None, :])

    moved = sum(operand.size * operand.dtype.itemsize for operand in operands) + 4 * rows * words * queries
    selection = operands[0]
    return launches.pallas_call(
        kernel, name="packed_bits", grid=(rows, pl.cdiv(words, WORDS), pl.cdiv(queries, QUERIES)),
        out_shape=outputs.output(jnp.int32, outputs.axis(selection, 0), words, outputs.axis(selection, 1)),
        interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=1),
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=moved))(*operands)
