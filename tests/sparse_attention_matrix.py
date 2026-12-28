"""Sparse latent attention's check-1 matrix: `sparse_selection.SPARSE`'s decode on Rime's launch on par with
the blocked XLA reference (`sparse_selection.blocked_context`)."""

import functools

import jax
import jax.numpy as jnp
from kernel_matrix import AXES, matrix_cell
from reference_error import assert_as_exact

from dew.nn import sparse_selection
from dew.nn.precision import at_least_fp32
from dew.nn.kernels import generation, selection

CHOICES = frozenset({"sparse_attention", "top_k", "indexer_scores", "selected_bits"})
"""The `generation.CHOICES` entries the family runs, which the matrices' own test reads with every other
family's: the indexer's scores, the top-k mask and the keys' bits that select a sparse layer's keys
(`sparse_selection.INDEXER_SCORES`, `TOP_K`, `SELECTED_BITS`) beside its step."""
KERNELS = {"sparse_attention": frozenset({"rime"}), "top_k": frozenset({"rime"}),
           "indexer_scores": frozenset({"rime"}), "selected_bits": frozenset({"rime"})}
"""The non-generic kernels run under test: `sparse_attention`'s Rime decode by the cells; `top_k`'s Rime
launch by tests/test_sparse_attention.py's top-k mask checks, bit for bit its sorted selection's mask, its
meaning traced for an H100 and, by the attention kernels' GPU flow, launched on a GPU, and compiled for one
as a single launch without a spill; `indexer_scores`' Rime launch by the cells (`_indexer_scores_on_par`:
dense keys and a paged cache's live windows, launched on each GPU), by its meaning's parity with the
written scores, dense and paged, and its one launch compiled on every GPU at any count of heads; and
`selected_bits`' Rime launch by its meaning's bits, its own launch on a B300 and its placement on an
Explicit mesh."""

BATCH, LENGTH, HEADS, RANK, ROPE, TOP_K = 2, 4, 4, 32, 32, 4
SCALE = (RANK + ROPE) ** -0.5
SEEDS = 8


def _dtype(name: str):
    return jnp.bfloat16 if name == "bfloat16" else jnp.float16


def _case(combination: dict[str, str]) -> sparse_selection.SparseCase:
    dtype = _dtype(combination["dtype"])
    return sparse_selection.SparseCase(
        heads=HEADS, rank=RANK, rope=ROPE, top_k=TOP_K,
        dtypes=(dtype, dtype, dtype, dtype), rows=BATCH * LENGTH,
        pool_keys=BATCH * LENGTH, scale=SCALE,
    )


def supported(combination: dict[str, str]) -> bool:
    """Whether `sparse_selection.SPARSE` selects Rime's decode for `combination` on its GPU."""
    with generation.assumed(combination["generation"]):
        return selection.select(sparse_selection.SPARSE, _case(combination)).kernel == "rime"


CASES = (
    ("sm90", "bfloat16"),
    ("sm90", "float16"),
    ("sm80", "bfloat16"),
    ("sm80", "float16"),
)
"""The cells' cases in `AXES['sparse_attention']`'s order: every `(generation, dtype)` pair served."""


def _draw(dtype, seed: int):
    keys = jax.random.split(jax.random.key(seed), 5)
    absorbed = jax.random.normal(keys[0], (BATCH, LENGTH, HEADS, RANK), dtype)
    query_rot = jax.random.normal(keys[1], (BATCH, LENGTH, HEADS, ROPE), dtype)
    latent = jax.random.normal(keys[2], (BATCH, LENGTH, RANK), dtype)
    rot = jax.random.normal(keys[3], (BATCH, LENGTH, ROPE), dtype)
    indices = jnp.broadcast_to(jnp.arange(TOP_K, dtype=jnp.int32), (BATCH, LENGTH, TOP_K))
    return absorbed, query_rot, latent, rot, indices


@matrix_cell("sparse_attention", CASES)
def a_sparse_attention_step_is_on_par(case: tuple[str, ...]) -> None:
    """`sparse_selection.rime_context` on `case`'s GPU on par with `blocked_context` (check 1), and the
    indexer's scores that select its keys on par with the scores written out (`_indexer_scores_on_par`)."""
    combination = dict(zip(AXES["sparse_attention"], case, strict=True))
    dtype = _dtype(combination["dtype"])
    ours_fn = sparse_selection.rime_context(SCALE, None, LENGTH)
    ref_fn = functools.partial(sparse_selection.blocked_context, scale=SCALE, block=LENGTH)

    def run(*operands):
        with generation.chosen(sparse_attention="rime"):
            return ours_fn(*operands)

    with generation.assumed(combination["generation"]):
        assert_as_exact(jax.jit(run), jax.jit(ref_fn), functools.partial(_draw, dtype),
                        f"sparse_attention {'-'.join(case)}", seeds=SEEDS)
    _indexer_scores_on_par(case)


WINDOWS, PER, SIZE = 64, 4, 64
"""An indexer cell's windows a row, and its paged cache's entry and page (`PagedEntries`: `SIZE // PER`
entries a page)."""


def _scores_draw(dtype, paged: bool, seed: int):
    """An indexer cell's queries `[B, L, H, R]`, keys (a dense `[B, WINDOWS, R]`, or a paged cache's pool and
    each row's table, its pages in no row's order) and each row's live windows."""
    keys = jax.random.split(jax.random.key(seed), 3)
    query = jax.random.normal(keys[0], (BATCH, LENGTH, HEADS, RANK), dtype)
    live = jnp.asarray([WINDOWS, WINDOWS // 2 + 3], jnp.int32)
    if not paged:
        return query, jax.random.normal(keys[1], (BATCH, WINDOWS, RANK), dtype), live
    pages = BATCH * WINDOWS * PER // SIZE
    pool = jax.random.normal(keys[1], (pages, SIZE // PER, RANK), dtype)
    table = jax.random.permutation(keys[2], pages).reshape(BATCH, pages // BATCH).astype(jnp.int32)
    return query, pool, table, live


def _written_scores(query, *keys_and_live, paged: bool):
    """The scores written out on their own: each live window's key (a paged cache's at its table's page and
    its place in it), each head's agreement with it past its relu, summed over the heads and scaled; zero
    past a row's live windows; at fp32 at least, and at the operands' own width past it (a truth arm's
    widened float64 kept)."""
    if paged:
        pool, table, live = keys_and_live
        at = jnp.arange(WINDOWS)
        keys = pool[table[:, at // (SIZE // PER)], at % (SIZE // PER)]
    else:
        keys, live = keys_and_live
    width = at_least_fp32(query.dtype)
    wide = jnp.einsum("blhr,bwr->blhw", query.astype(width), keys.astype(width))
    scores = jnp.sum(jnp.maximum(wide, 0), axis=2) * SCALE
    return jnp.where(jnp.arange(WINDOWS) < live[:, None, None], scores, 0)


def _indexer_scores_on_par(case: tuple[str, ...]) -> None:
    """`sparse_selection.summed_agreements` on `case`'s GPU over dense keys and a paged cache's live
    windows, on par with the scores written out on their own (`_written_scores`, check 1), its program
    compiled for that GPU holding Rime's indexer launch as Rime's binary (read at the executable, as a
    prepared run's stored program is, never by a trace's routes)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, compiling
    from dew.nn.paged_entries import PagedEntries

    combination = dict(zip(AXES["sparse_attention"], case, strict=True))
    dtype = _dtype(combination["dtype"])
    for paged in (False, True):
        def ours(query, *keys_and_live, paged=paged):
            if paged:
                pool, table, live = keys_and_live
                keys = PagedEntries(pool, table, PER, SIZE)
            else:
                keys, live = keys_and_live
            return sparse_selection.summed_agreements(query, keys, SCALE, live=live)

        with generation.assumed(combination["generation"]):
            assert_as_exact(jax.jit(ours), jax.jit(functools.partial(_written_scores, paged=paged)),
                            functools.partial(_scores_draw, dtype, paged),
                            f"indexer_scores {'-'.join(case)} {'paged' if paged else 'dense'}", seeds=SEEDS)
        shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype),
                              _scores_draw(dtype, paged, 0))
        compiled = compiling.xla_compiled(lowered_for(jax.jit(ours), shapes, combination["generation"]), None)
        found = assembled.binaries(compiled)
        assert any(binary.kind == "rime" and "indexer" in binary.kernel for binary in found), [
            binary.kernel for binary in found]
