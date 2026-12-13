"""A vocabulary head's IEEE fp32 product over a table stored as bf16 (`dew.nn.kernels.head_product`, row
14390): on par with XLA's widened fp32 product (check 1, interpreted here; native on the GPU tier through
the head's route, tests/head_matrix.py), its gradient XLA's own, and launched by the head's fp32 branch alone
where named and served (`head_product.HEAD`)."""
import contextlib

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh

from dew.nn import precision
from dew.nn.kernels import generation

VOCAB, DEPTH = 256, 128

ROWS = (1, 8, 15, 16, 32)
"""A B1's, a B8's, the last elementwise rows padded to a dot's 16, a dot's 16 and a B32's."""


def _reference(subscripts: str, states, table):
    return jnp.einsum(subscripts, states, table, precision=jax.lax.Precision.HIGHEST,
                      preferred_element_type=jnp.float32)


def _truth(subscripts: str, states, table):
    return jnp.einsum(subscripts, states.astype(jnp.float64), table.astype(jnp.float64),
                      precision=jax.lax.Precision.HIGHEST)


def _draw(rows: int, vocab_major: bool, vocab: int = VOCAB, depth: int = DEPTH):
    """A draw of `rows` fp32 states and a bf16 table, host arrays (a GPU tier's prepare places nothing)."""
    def draw(seed):
        rng = np.random.default_rng(14390 + seed)
        states = rng.normal(size=(rows, depth)).astype(np.float32)
        table = rng.normal(size=(vocab, depth)) / np.sqrt(depth)
        return states, np.asarray(table if vocab_major else table.T, dtype=jnp.bfloat16)
    return draw


def _subscripts(vocab_major: bool) -> str:
    return "...d,vd->...v" if vocab_major else "...d,dv->...v"


def _launched_kernels(states, table, chosen: str | None, asked=None, *, fn=None, mesh=None) -> list[str]:
    """The kinds of kernel the head's product (`fn`, the head's route by default) lowers to for an H100 over
    `mesh` (one device's by default), as the lowered program's reader reads them (`lowered.kernel_launches`).
    """
    from dew.nn.kernels.lowered import kernel_launches

    def head(states, table):
        return precision.head_product("...d,vd->...v", states, table, asked)

    mesh = mesh or generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(head=chosen) if chosen else contextlib.nullcontext()):
        lowered = jax.jit(fn or head).trace(states, table).lower(lowering_platforms=("cuda",))
    return [call.kind for call, _ in kernel_launches(lowered)]


def test_the_heads_fp32_branch_launches_only_where_chosen_over_a_bf16_table():
    """An fp32 head over a table stored as bf16 lowers to the head's Triton launch where `head` is chosen
    'pallas' at IEEE fp32, asked by the call or configured (the suite's 'highest', `ACCURATE`'s); at the
    default choice, at the fast forms' default precision (`precision.exact_float32`'s TF32), under an
    explicitly requested algorithm, over an fp32 table, or with states whose depth is not the table's (a
    contraction XLA's einsum broadcasts), the head keeps XLA's product, as it does for a training step's
    thousands of states the launch is named for (`head_product.HEAD` hands them to XLA)."""
    states = jax.ShapeDtypeStruct((1, DEPTH), jnp.float32)
    table = jax.ShapeDtypeStruct((VOCAB, DEPTH), jnp.bfloat16)
    assert _launched_kernels(states, table, "pallas") == ["triton"]
    assert _launched_kernels(states, table, "pallas", precision.EXACT_FLOAT32) == ["triton"]
    assert "triton" not in _launched_kernels(states, table, None)
    with jax.default_matmul_precision("default"):
        assert "triton" not in _launched_kernels(states, table, "pallas")
    tf32 = jax.lax.DotAlgorithmPreset.TF32_TF32_F32
    assert "triton" not in _launched_kernels(states, table, "pallas", tf32)
    assert "triton" not in _launched_kernels(states, jax.ShapeDtypeStruct((VOCAB, DEPTH), jnp.float32),
                                             "pallas")
    assert "triton" not in _launched_kernels(jax.ShapeDtypeStruct((1, 1), jnp.float32), table, "pallas")
    training = jax.ShapeDtypeStruct((8192, DEPTH), jnp.float32)
    assert "triton" not in _launched_kernels(training, table, "pallas")
    # A B8 head whole blocks of its own program alone (64 words 32 deep), not of a dotted one's.
    small = (jax.ShapeDtypeStruct((8, 32), jnp.float32), jax.ShapeDtypeStruct((64, 32), jnp.bfloat16))
    assert _launched_kernels(*small, "pallas") == ["triton"]


