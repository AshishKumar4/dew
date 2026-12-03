"""A query row that sees no key reads nothing, on every attention implementation.

Its output is exactly zero and so is its query's gradient, and it adds
nothing to any key's or value's gradient. A kernel left to such a row
softmaxes its masked logits into the mean of the values, and Splash's
backward recomputes that uniform weight into its query's and its keys'
gradients. Two ways a row sees no key: an explicit mask with an all-false
row, and a packed row's padding (segment id 0), which `document_mask` keeps
from every key. Each implementation is held to the float64 attention of
tests/attention_oracle.py, which defines such a row as zero: on par (check 1)
with the reference attention at the drawn dtype, fp32 and the GPU kernels'
bf16, every entry sized by its float64 terms (`attention_on_par`). A row
whose own key is cut but whose block runs on reads its block's later keys
(`block_groups`). A row that sees keys but weighs none of them (each logit -inf, a bias's or a fill's) of a
call that hides no key reads NaN, its derivative NaN, as jax.nn's softmax reads it, on the reference path
and on every template mainloop alike; a masked call's reads zero (row 14116).
"""

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tier_wire
from arm_arithmetic import drawn_on_the_host
from attention_oracle import attention_on_par, exact_value_and_grads, kept, packed_ids, qkv, value_and_grads
from reference_error import FEWEST_SEEDS

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.precision import FP32_SUMS


def masked():
    """Rows 10-19 and 200-209 keep no key; rows 130 on keep only the first 128 keys."""
    mask = np.ones((1, 1, 256, 256), bool)
    mask[..., 130:, 128:] = False
    mask[..., 10:20, :] = False
    mask[..., 200:210, :] = False
    return {"mask": mask}, np.r_[10:20, 200:210]


def padded():
    """Two packed rows of 256 that end in padding."""
    return {"causal": True, "segment_ids": packed_ids((100, 84, 50), (30, 190, 10))}, None


CASES = {"mask": masked, "padding": padded}
CPU = [("reference", "mask"), ("xla", "mask"), ("tpu", "mask"),
       ("reference", "padding"), ("xla", "padding"), ("tpu", "padding")]
GPU = [("cudnn", "mask"), ("cudnn", "padding"), ("flash", "padding")]


def dead_rows(structure, dead):
    """`[B, S]` true where a query row keeps no key."""
    if dead is not None:
        rows = np.zeros((2, 256), bool)
        rows[:, dead] = True
        return rows
    return np.asarray(structure["segment_ids"]) == 0


def run(implementation, case, dtype):
    structure, dead = CASES[case]()
    query, key, value = qkv((2, 256, 4, 64), dtype)
    extra = {"max_segments": 4} if implementation == "flash" else {}
    found = value_and_grads(implementation, query, key, value, **structure, **extra)
    truth = exact_value_and_grads(query, key, value, **structure)
    rows = dead_rows(structure, dead)
    assert rows.any()
    for name, array in zip(("output", "query gradient"), found[:2], strict=True):
        assert not np.any(array[rows]), f"{implementation} {case}: a row seeing no key has a nonzero {name}"
    return query, key, value, structure, found, truth


SEEDS = dict.fromkeys(CPU, 8)
"""Each CPU implementation's declared draws against the fp32 reference attention (check 1), by its case:
sized by `seeds_for` paired on armada."""


@pytest.mark.parametrize("implementation, case", CPU, ids=[f"{i}-{c}" for i, c in CPU])
def test_a_row_that_sees_no_key_reads_nothing(implementation, case):
    """Each CPU implementation: a row that sees no key has a zero output and query gradient, and its output
    and gradients are on par (check 1) with the fp32 reference attention's from float64 over drawn
    operands and cotangents."""
    structure = run(implementation, case, jnp.float32)[3]
    _on_par(implementation, case, structure, jnp.float32, SEEDS[implementation, case])


def _on_par(implementation: str, case: str, structure: dict, dtype, seeds: int) -> None:
    """`implementation`'s output and gradients over `structure` on par (check 1) with the reference
    attention's at the drawn `dtype`, from float64, over drawn `dtype` operands and cotangents."""
    shape = (2, 256, 4, 64)
    extra = {"max_segments": 4} if implementation == "flash" else {}

    def drawn(seed):
        cotangent = jax.random.normal(jax.random.fold_in(jax.random.key(93), seed), shape, dtype)
        return (*qkv(shape, dtype, seed=seed), cotangent)

    def draw(seed):
        return drawn_on_the_host(drawn, seed)

    def attended(implementation, **options):
        def attend(q, k, v):
            return scaled_dot_product_attention(q, k, v, implementation=implementation, **structure,
                                                **options)
        return attend

    def reference(*drawn):
        # The 'tpu' row interprets the TPU kernel on this CPU: its reference sums as the target does (fp32),
        # not as the CPU's policy does.
        with jax.default_matmul_precision(FP32_SUMS) if implementation == "tpu" else contextlib.nullcontext():
            return attended("reference", precision=jax.lax.Precision.HIGHEST)(*drawn)

    # The truth attention written out over the keys each query keeps, every entry sized by its float64 terms
    # (`attention_on_par`): a document's first query keeps one key, its query gradient held to delta's
    # rounding against dP, not to its own zero.
    attention_on_par(attended(implementation, **extra), reference, draw, f"{implementation} {case}",
                     keep=kept(256, 256, **structure), seeds=seeds)


@pytest.mark.parametrize("implementation, case", GPU, ids=[f"{i}-{c}" for i, c in GPU])
def a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels(implementation, case,
                                                                         without_deterministic_ops):
    """Each fused GPU kernel, bf16: a row that sees no key has a zero output and query gradient, and its
    output and gradients are on par (check 1) with the bf16 reference attention's from float64; a GPU tier
    part's prepare compiles its sites alone, its run checking the dead rows too."""
    _on_par(implementation, case, CASES[case]()[0], jnp.bfloat16, FEWEST_SEEDS)
    if not tier_wire.preparing():
        run(implementation, case, jnp.bfloat16)


MASSLESS = (1, 40, 4, 2, 64, 64)
"""A call's rows, queries, query heads, key heads, width and keys: two query heads a key head, the queries
past none of the mainloops' tiles, so each pads them."""


HALF = jnp.asarray([MASSLESS[-1] // 2], jnp.int32)
"""A masked call's key lengths: each row's first half of the keys, a power of two of them."""

FORMS = ("unmasked", "masked")
"""A call of no mask, which reads a row of no mass NaN; one over `HALF` of its keys, which excludes it
(`KeySpans.excluded`)."""


MAINLOOPS = ("portable", "triton", "mosaic sm90", "mosaic sm80")


