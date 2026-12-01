"""A vocabulary head's IEEE fp32 product over a table stored as bf16 (`dew.nn.kernels.head_product`, row
14390): on par with XLA's widened fp32 product (check 1, interpreted here; native on the GPU tier through
the head's route, tests/head_matrix.py), its gradient XLA's own, and launched by the head's fp32 branch alone
where named and served (`head_product.HEAD`)."""
import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh
from reference_error import assert_as_exact

from dew.nn import precision
from dew.nn.kernels import generation, head_product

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


@pytest.mark.parametrize("vocab_major", [True, False], ids=["vocab-major", "depth-major"])
@pytest.mark.parametrize("rows", ROWS)
def test_the_head_launch_holds_check_1_against_xlas_fp32_product(rows, vocab_major):
    """The launch's logits (interpreted) on par with XLA's IEEE fp32 product over the widened table, from
    float64 truth, at a B1's to a B32's rows either side of a dot's 16, its table either way it lies."""
    subscripts = _subscripts(vocab_major)
    reference = functools.partial(_reference, subscripts)
    launched = functools.partial(head_product.product, subscripts=subscripts, reference=reference,
                                 interpret=True)
    assert_as_exact(launched, jax.jit(reference), _draw(rows, vocab_major), f"head product {rows} rows",
                    seeds=8, truth_fn=functools.partial(_truth, subscripts))


def test_the_head_launchs_gradient_is_its_references():
    """The launch's derivative is its reference's (`head_product.product`'s, declared through
    `derivatives.declared_derivative`): the states' and the table's cotangents bit for bit what the reference
    expression's own derivative gives."""
    subscripts = "...d,vd->...v"
    reference = functools.partial(_reference, subscripts)
    states, table = _draw(8, vocab_major=True)(0)
    weights = jnp.asarray(np.random.default_rng(1).normal(size=(8, VOCAB)), jnp.float32)
    launched = functools.partial(head_product.product, subscripts=subscripts, reference=reference,
                                 interpret=True)
    ours, theirs = (jax.grad(lambda s, t, f=f: jnp.sum(f(s, t) * weights), argnums=(0, 1))(states, table)
                    for f in (launched, reference))
    for mine, its in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(its))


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
    'pallas' at IEEE fp32; at the default choice, under an explicitly requested algorithm, over an fp32
    table, or with states whose depth is not the table's (a contraction XLA's einsum broadcasts), the head
    keeps XLA's product, as it does for a training step's thousands of states the launch is named for
    (`head_product.HEAD` hands them to XLA)."""
    states = jax.ShapeDtypeStruct((1, DEPTH), jnp.float32)
    table = jax.ShapeDtypeStruct((VOCAB, DEPTH), jnp.bfloat16)
    assert _launched_kernels(states, table, "pallas") == ["triton"]
    assert "triton" not in _launched_kernels(states, table, None)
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


@pytest.mark.mesh(devices=2)
def test_the_head_launches_per_shard_under_a_manual_axis_and_not_under_an_automatic_one():
    """Over a mesh of two devices the head's route launches its kernel per shard where the states' axis is
    manual (a `shard_map`, each device on its own rows) and keeps XLA's product where it is automatic: a
    kernel reads its operands whole (`sharding.automatic_axes`), where its launch would be refused as it
    traces."""
    from jax.sharding import PartitionSpec

    states = jax.ShapeDtypeStruct((4, DEPTH), jnp.float32)
    table = jax.ShapeDtypeStruct((VOCAB, DEPTH), jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:2]), ("data",)), "sm90")

    def head(states, table):
        return precision.head_product("...d,vd->...v", states, table, None)

    manual = jax.shard_map(head, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec()),
                           out_specs=PartitionSpec("data"))
    assert _launched_kernels(states, table, "pallas", fn=manual, mesh=mesh) == ["triton"]
    assert "triton" not in _launched_kernels(states, table, "pallas", fn=head, mesh=mesh)


def test_a_support_replays_rows_over_a_bf16_table_keep_xlas_product():
    """A support replay's gathered rows (`support_log_probs`' `bcd,bcd->bc`, a rank-three bf16 table) through
    the head's fp32 branch at IEEE fp32 keep XLA's product, the launch named or not: its selector hands a
    table of no vocabulary head's subscripts to XLA's product, where reading its shape as a head's raised
    (theme 45's review P1)."""
    states = jnp.full((2, 3, DEPTH), 0.5, jnp.float32)
    table = jnp.full((2, 3, DEPTH), 2.0, jnp.bfloat16)
    for chosen in (None, "pallas"):
        with generation.chosen(head=chosen) if chosen else contextlib.nullcontext():
            out = precision.head_product("bcd,bcd->bc", states, table, jax.lax.Precision.HIGHEST)
        np.testing.assert_array_equal(np.asarray(out), np.full((2, 3), DEPTH, np.float32))

