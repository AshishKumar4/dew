"""The pallas splash kernel behind the attention kernel 'tpu': what it computes and
which calls it takes.

Splash is a TPU kernel that pallas also runs under its Mosaic interpreter,
forward and backward: off a TPU `tpu_attention` asks for the interpreter, and
the CPU runs this file's functional cases there. The TPU tier runs the same
file compiled, forward and backward, including its 2048-token training shapes
and its VMEM-sensitive cases (the `on_tpu` ones); `tools/qualify_splash.py`
times the TPU path besides.

Parity is check 1: each case's output and gradients against the 'reference'
attention kernel (the einsum and softmax path) from a float64 truth.
"""


import attention_kernels_matrix as kernels_matrix
import decode_matrix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import float64_weights, kept, packed_ids, qkv, value_and_grads
from gpu_flow import cells_of, run_cells
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.documents import document_mask

on_tpu = pytest.mark.tpu(reason="needs a TPU; the interpreter covers the rest here")


SHARDED_SEEDS = 8
"""The per-shard contract's declared draws (check 1, `sharded.assert_runs_per_shard`), sized by
`seeds_for`: the fewest for which one device compared with itself resolves the factor."""


def _on_par_on_a_tpu(q_shape, kv_shape, dtype, structure, label: str, *, sunk: bool = False, bias=None):
    """Splash compiled by Mosaic on a TPU, its output and every gradient (the sinks' included), held to check
    1 over fresh draws and cotangents against XLA's own attention of the same operands at the precision a TPU
    runs it (DEFAULT), the truth attention written out in float64 on the host's CPU (`float64_weights`, its
    derivative anchored; JAX_PLATFORMS=tpu,cpu), the rows a packed call's padding holds (`live`) read as
    zero by all three."""
    structure = dict(structure)
    live = structure.pop("live", None)
    softcap = structure.pop("softcap", None)
    keep = kept(q_shape[1], (kv_shape or q_shape)[1], **structure)
    group = np.arange(q_shape[2]) // (q_shape[2] // (kv_shape or q_shape)[2])

    def draw(seed):
        # Host arrays, which the gate widens to float64 on the host for the truth; the arms take them onto
        # the TPU as they run.
        query, _, _ = qkv(q_shape, dtype, seed=10 * seed)
        _, key, value = qkv(kv_shape or q_shape, dtype, seed=10 * seed + 1)
        sinks = 2.0 + jax.random.normal(jax.random.PRNGKey(10 * seed + 2), (q_shape[2],), jnp.float32)
        cotangent = jax.random.normal(jax.random.PRNGKey(10 * seed + 3), q_shape, dtype)
        return tuple(np.asarray(x) for x in (query, key, value, *((sinks,) if sunk else ()), cotangent))

    def read(out):
        return out if live is None else jnp.where(jnp.asarray(live)[:, :, None, None], out, 0)

    def attend(implementation, **options):
        def run(query, key, value, *sinks):
            return read(scaled_dot_product_attention(
                query, key, value, implementation=implementation, sinks=sinks[0] if sinks else None,
                softcap=softcap, **({} if bias is None else {"bias": bias}), **structure, **options))
        return with_gradients(run)

    @as_given
    def truth(*inputs):
        # On the host's CPU, which runs float64 a TPU does not: inputs, bias and kept rows brought there.
        host = jax.devices("cpu")[0]
        with jax.enable_x64(new_val=True), jax.default_device(host):
            wide_bias = None if bias is None else jnp.asarray(np.asarray(bias, np.float64))

            def exact(query, key, value, *sinks):
                weights, _ = float64_weights(query, key, keep, sinks[0] if sinks else None, softcap,
                                             anchored=True, bias=wide_bias)
                out = jnp.einsum("bhqk,bkhd->bqhd", weights, value[:, :, group])
                return out if live is None else jnp.where(np.asarray(live)[:, :, None, None], out, 0)

            wide = [jnp.asarray(np.asarray(x, np.float64)) for x in inputs]
            return [np.asarray(x) for x in jax.jit(with_gradients(exact))(*wide)]

    assert_as_exact(attend('tpu'), attend('reference', precision=jax.lax.Precision.DEFAULT), draw,
                    f"{label}, {jnp.dtype(dtype).name}", seeds=FEWEST_SEEDS, truth_fn=truth)


@on_tpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("call", ["causal", "softcap", "sinks", "packed_window"])
def test_the_mosaic_kernel_is_on_par_at_a_length_only_a_tpu_affords(dtype, call):
    """Splash at a decoder's training shape, 2048 keys and a 128-wide head over grouped keys, compiled on a
    TPU for each argument the kernel takes (`_on_par_on_a_tpu`): Mosaic compiles its tiling, lane padding
    and block skipping for real, which the interpreter does not exercise."""
    structure: dict = {"causal": True}
    if call == "softcap":
        structure["softcap"] = 1.0
    elif call == "packed_window":
        segment_ids = packed_ids((700, 600, 500), (1000, 1000), length=2048)
        structure.update(sliding_window=256, segment_ids=segment_ids, live=segment_ids != 0)
    _on_par_on_a_tpu((2, 2048, 8, 128), (2, 2048, 2, 128), dtype, structure, f"splash at 2048 keys, {call}",
                     sunk=call == "sinks")


@on_tpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_the_flash_fallback_keeps_packed_documents_apart_by_their_segment_ids(dtype):
    """A bias keeps an explicit 'tpu' off splash, onto the flash kernel, which reads the segment ids rather
    than a [B, H, S, S] mask bias (`_on_par_on_a_tpu`)."""
    bias = 0.5 * jax.random.normal(jax.random.PRNGKey(5), (1, 4, 1024, 1024), jnp.float32)
    segment_ids = packed_ids((300, 500, 100), (1000,), length=1024)
    structure = {"causal": True, "segment_ids": segment_ids, "live": segment_ids != 0}
    _on_par_on_a_tpu((2, 1024, 4, 128), None, dtype, structure, "the flash fallback", bias=bias.astype(dtype))


ORACLE_CASES = {
    "full": ((2, 256, 4, 64), None, {}),
    "causal": ((2, 256, 4, 64), None, {"causal": True}),
    "window": ((2, 256, 4, 64), None, {"causal": True, "sliding_window": 64}),
    "bidirectional-window": ((2, 256, 4, 64), None, {"sliding_window": 64}),
    "grouped": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True}),
    "cross": ((2, 256, 4, 64), (2, 512, 4, 64), {}),
    "softcap": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True, "softcap": 1.0}),
    "sinks": ((2, 256, 8, 64), (2, 256, 2, 64), {"causal": True, "sinks": True}),
    "sinks-window": ((2, 256, 8, 64), (2, 256, 2, 64),
                     {"causal": True, "sliding_window": 128, "sinks": True}),
    "mask": ((2, 256, 4, 64), None, {"causal": True, "mask": True}),
    "packed-window": ((2, 256, 4, 64), None, {"causal": True, "sliding_window": 64, "segment_ids": True}),
}


def oracle_layout(case: str) -> tuple[tuple, tuple | None, dict, bool]:
    """`ORACLE_CASES[case]`'s query and key shapes, its structure materialized (a dense mask of packed
    documents; segment ids and the rows they keep live) and whether it takes sinks, which each site draws."""
    q_shape, kv_shape, structure = ORACLE_CASES[case]
    structure = dict(structure)
    sunk = structure.pop("sinks", False)
    if structure.pop("mask", False):
        structure["mask"] = np.asarray(document_mask(packed_ids((100, 84, 72))[:1]))[:, None]
    if structure.pop("segment_ids", False):
        structure["segment_ids"] = packed_ids((100, 84, 50), (30, 190, 10))
        structure["live"] = structure["segment_ids"] != 0
    return q_shape, kv_shape, structure, sunk


@on_tpu
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("case", ORACLE_CASES)
def test_splash_is_on_par_on_a_tpu(case, dtype):
    """Splash compiled by Mosaic on a TPU, in fp32 and in bf16, its production dtype, its output and every
    gradient (the sinks' included, whose D is the dQ kernel's own, not the rounded output's) held to check 1
    over fresh draws against XLA's own attention of the same operands at the precision a TPU runs it
    (DEFAULT, as Splash's fp32 matmuls run), truth in float64 on the host. Interpreted on a CPU, a
    kernel's dots are XLA:CPU's, not the kernel's: its dV is bit for bit XLA:CPU's `lax.dot` of the
    weights transposed by the output cotangent, which XLA:CPU sums 2.6 times less exactly than the
    reference's contraction of the same operands over their leading axes, so the CPU sites above hold
    the function and this one the numerics, over every one of their cases (`oracle_layout`). The float64
    truth takes the host's CPU backend beside the TPU (JAX_PLATFORMS=tpu,cpu, as the TPU tier and
    tools/qualify_splash.py start it)."""
    q_shape, kv_shape, structure, sunk = oracle_layout(case)
    _on_par_on_a_tpu(q_shape, kv_shape, dtype, structure, f"splash on a tpu, {case}", sunk=sunk)


@on_tpu
@pytest.mark.parametrize("dtype, width, softcap", [
    (jnp.bfloat16, 128, True), (jnp.float32, 128, True), (jnp.float32, 256, False),
    (jnp.bfloat16, 256, True)], ids=["bf16-softcap", "fp32-softcap", "fp32-256", "bf16-256-softcap"])
def test_splash_compiles_within_a_tpus_scoped_vmem(dtype, width, softcap):
    """Splash's forward and backward over 2048 tokens, compiled by Mosaic on this TPU and run, every output
    and gradient finite: within its scoped VMEM, where a v5e's 16 MiB refused the fused backward's fp32
    softcap at width 128 at 18.6 MiB and width 256 at 16.2 to 22.3 MiB until its blocks were sized to it
    (`splash.block_sizes`)."""
    query, key, value = qkv((1, 2048, 2, width), dtype)
    capped = {"softcap": 30.0} if softcap else {}
    found = value_and_grads('tpu', query, key, value, causal=True, **capped)
    assert all(np.isfinite(array).all() for array in found)


@on_tpu
def test_the_attention_kernels_matrix_holds_on_this_tpu():
    """The attention op's kernels' check-1 matrix (tests/kernel_matrix.py) on the TPU tier: splash's training
    step through the public call on par with the reference path at every pair of axis values it serves,
    each cell on its own TPU (`attention_kernels_matrix`)."""
    run_cells(cells_of(kernels_matrix.a_kernels_training_step_is_on_par))


@on_tpu
def test_the_decode_matrix_holds_on_this_tpu():
    """Decode's check-1 matrix (tests/kernel_matrix.py) on the TPU tier: a paged pool's decode step through
    jax's Pallas paged attention on par with the reference path at every pair of axis values it serves, each
    cell on its own TPU (`decode_matrix`)."""
    run_cells(cells_of(decode_matrix.a_decode_step_is_on_par))


@on_tpu
@pytest.mark.parametrize(("width", "precision"), [(64, None), (128, "highest")],
                         ids=["default-64", "highest-128"])
def test_a_paged_decode_step_on_this_tpu_falls_back_where_jaxs_kernel_refuses(width, precision):
    """A bf16 paged decoder step on this TPU (`CausalTransformer` -> `CausalSelfAttention`, rows 7385,
    10142, 10760, 10761, 10825) at a width (64) or precision (`'highest'` on v5e/v6e) where
    `kv_cache.TPU_PAGED_SUPPORTS` refuses jax's Pallas paged attention: on par with the compact cache's
    reference decode (check 1) through the layer's gathered fallback where refused, and through `tpu` where
    a newer TPU's MXU takes fp32-by-bf16."""
    from decode_matrix import assert_paged_decode_on_par

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels import generation
    def model(layout, dtype):
        return CausalTransformer(vocab_size=64, emb_features=width * 2, num_layers=1, num_heads=4,
                                 num_kv_heads=2, head_dim=width, mlp_features=width * 2, max_seq_len=32,
                                 dtype=dtype, kv_cache=layout)

    served = width % 128 == 0 and (precision is None or generation.gpu_target().fp32_by_bf16_precise)
    with jax.default_matmul_precision(precision), generation.routes() as routes:
        assert_paged_decode_on_par(model, f"a paged decode step {width} wide at {precision}",
                                   steps=6, seeds=8, ref_impl="reference")
    assert (("paged_decode", "tpu") in {(found.choice, found.kernel) for found in routes}) == served


