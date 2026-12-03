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

import functools

import attention_kernels_matrix as kernels_matrix
import decode_matrix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import (
    exact_value_and_grads,
    float64_weights,
    kept,
    packed_ids,
    qkv,
    reference,
    value_and_grads,
)
from generation_support import INTERPRETS
from gpu_flow import cells_of, run_cells
from reference_error import (
    FEWEST_SEEDS,
    as_given,
    assert_as_exact,
    assert_computes_the_oracle,
    with_gradients,
)

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.documents import document_mask
from dew.nn.precision import FP32_SUMS

on_tpu = pytest.mark.tpu(reason="needs a TPU; the interpreter covers the rest here")

SPLASH_SEEDS = {"cross": 32, "sinks": 64, "sinks-window": 32}
"""The interpreted kernel's check-1 sites' declared seeds past the fewest (`FEWEST_SEEDS`), by oracle case:
every case sized by `seeds_for` on armada's CPUs (2026-11-14, size-splash at 314eef0fe73), the sinks'
cases with their sinks' gradient, Dew paired with the reference (2026-11-22, row 1569)."""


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


@INTERPRETS
@pytest.mark.parametrize("shared,nonlinear", [(False, False), (True, False), (True, True)],
                         ids=["per-head", "broadcast-batch-and-head", "non-additive-tile"])
def test_packed_tpu_bias_is_widened_on_the_tile_in_both_gradient_walks(shared, nonlinear):
    """A BF16 T5 bias over partial tiles and two documents per row. Check the output and every
    cotangent, including the sum into the shared bias, against the same call on the reference."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention as template, attention_mosaic
    from dew.nn.kernels.templates.hooks import Hook, Side

    rows, tokens, heads, width = 2, 135, 3, 64
    segments = packed_ids((43, 90), (71, 64), length=tokens)
    visible = (segments != 0)[:, :, None, None]
    bias_shape = (1, 1, tokens, tokens) if shared else (rows, heads, tokens, tokens)

    def draw(seed):
        q, k, v = qkv((rows, tokens, heads, width), jnp.bfloat16, seed=seed)
        bias = 0.5 * jax.random.normal(jax.random.key(2 * seed + 1), bias_shape)
        dy = jax.random.normal(jax.random.key(2 * seed + 2), q.shape)
        return q, k, v, bias.astype(q.dtype), dy.astype(q.dtype)

    def reference(q, k, v, bias):
        if nonlinear:
            bias = jnp.square(bias.astype(jnp.result_type(bias, jnp.float32)))
        out = scaled_dot_product_attention(q, k, v, bias=bias, causal=True, segment_ids=segments,
                                           sliding_window=64, implementation="reference")
        return jnp.where(visible, out, 0)

    def mosaic_step(q, k, v, bias, dy):
        spans = template.spans(tokens, tokens, rows, causal=True, segment_ids=segments, sliding_window=64)
        def score(x, q_pos, k_pos, side):
            del q_pos, k_pos
            # Squaring at BF16 and widening afterwards would lose the derivative's/integrand's bits.
            return x + jnp.square(side)
        fn = score if nonlinear else template.Biased(None)
        hooks = template.Hooks(score=Hook(fn, (Side(bias, template.Kind.TILE),)))
        with generation.assumed("v5e", interpreted=True):
            out, *saved = attention_mosaic.forward(q, k, v, spans, hooks, interpret=True,
                                                   residuals=template.Kept.SPLIT)
            grads = attention_mosaic.backward(q, k, v, spans, hooks, jnp.where(visible, dy, 0),
                                              residuals=tuple(saved), interpret=True)
        return jnp.where(visible, out, 0), grads.query, grads.key, grads.value, grads.score_params[0]

    assert_as_exact(jax.jit(mosaic_step), jax.jit(with_gradients(reference)), draw,
                    f"TPU BF16 packed score side, shared={shared}, nonlinear={nonlinear}", seeds=FEWEST_SEEDS)


@INTERPRETS
@pytest.mark.parametrize("shared,banded", [(False, False), (True, False), (False, True)],
                         ids=["per-head", "shared", "tile-and-band"])
def test_rectangular_tpu_score_gradients_keep_masks_head_scales_and_query_order(shared, banded):
    """A unique writer owns one key block and query tile, even when its gradient is shared afterwards.
    Some dP exceed FP32, but each dBias is representable. The signed cotangent changes at every row."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention as template, attention_mosaic
    from dew.nn.kernels.templates.hooks import Hook, Side

    batch, queries, keys, heads, width = 2, 131, 259, 2, 128
    lengths = np.array([128, 256], np.int32)
    pos = np.where(np.arange(keys) % 2, -1.0, 1.0)
    cot = np.where(np.arange(queries) % 2, -1.0, 1.0)
    cot[0] = 0.0
    v_exp = np.array([[90, 90], [-5, 40]])
    do_exp = np.array([[40, 36], [5, 84]])
    q = jnp.zeros((batch, queries, heads, width), jnp.bfloat16)
    k = jnp.zeros((batch, keys, heads, width), q.dtype)
    v = k.at[..., 0].set(jnp.asarray(np.ldexp(pos[None, :, None], v_exp[:, None, :]), q.dtype))
    dy = q.at[..., 0].set(jnp.asarray(np.ldexp(cot[None, :, None], do_exp[:, None, :]), q.dtype))
    # Distinguish a read at (q,k) from its transpose, but keep each score equal: side * side is 1.
    signs = np.where((np.arange(queries)[:, None] + 2 * np.arange(keys)) % 5 < 2, -1., 1.)
    shape = (1, 1, queries, keys) if shared else (batch, heads, queries, keys)
    bias = jnp.asarray(np.broadcast_to(signs, shape), q.dtype)
    spans = template.spans(queries, keys, batch, lengths=jnp.asarray(lengths))

    def pull(q, k, v, bias, dy):
        hooks = template.Hooks(score=Hook(lambda s, q, k, dense: s + dense * dense,
                                         (Side(bias, template.Kind.TILE),)))
        if banded:
            # Band column 256 is key zero; its first half must remain unwritten.
            band = jnp.zeros((batch, heads, queries, 512), bias.dtype)
            origins = jnp.full((batch, 1, queries), -256, jnp.int32)
            sides = (Side(bias, template.Kind.TILE), Side(band, template.Kind.BAND),
                     Side(origins, template.Kind.QUERY))
            def mixed(logits, q_pos, k_pos, dense, stripe, origin):
                return logits + dense * dense + 2 * stripe
            hooks = template.Hooks(score=Hook(mixed, sides))
        _, *saved = attention_mosaic.forward(q, k, v, spans, hooks, interpret=True,
                                            residuals=template.Kept.SPLIT)
        grad = attention_mosaic.backward(q, k, v, spans, hooks, dy, residuals=tuple(saved), interpret=True)
        return grad.score_params[:2] if banded else grad.score_params[:1]

    with generation.assumed("v5e", interpreted=True):
        got = jax.jit(pull)(q, k, v, bias, dy)
    # Scores are equal and visible values have zero mean, so dS = dO·V / length on each live key.
    by_head = np.ldexp(cot[:, None] * pos[None, :], (v_exp + do_exp)[:, :, None, None])
    by_head *= (np.arange(keys) < lengths[:, None])[:, None, None, :] / lengths[:, None, None, None]
    dense_grad = by_head * (2 * signs)
    expected = dense_grad.sum(axis=(0, 1), keepdims=True) if shared else dense_grad
    np.testing.assert_array_equal(got[0], jnp.asarray(expected, q.dtype))
    if banded:
        expected_band = np.zeros((batch, heads, queries, 512))
        expected_band[..., 256:] = 2 * by_head[..., :256]
        np.testing.assert_array_equal(got[1], jnp.asarray(expected_band, q.dtype))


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


def with_fp32_sums(function):
    """`function` run with its fp32 products summed in fp32 (`FP32_SUMS`), as an accelerator sums."""
    def run(*arguments, **keywords):
        with jax.default_matmul_precision(FP32_SUMS):
            return function(*arguments, **keywords)
    return run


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


@pytest.mark.parametrize("case", ORACLE_CASES)
def test_splash_agrees_with_the_reference_the_oracle_holds(case):
    """Splash in fp32, forward and every gradient (the sinks' included), on
    par from float64 with the fp32 reference attention it replaces, summed as
    the kernel's target sums (check 1 over drawn operands, the truth attention
    computed in float64 apart from every Dew path, `exact_value_and_grads`),
    whose own arithmetic in float64 is first held to that truth. Each argument
    the kernel takes, grouped key heads among them. Interpreted on a CPU, a
    kernel's dots are XLA:CPU's, not the kernel's, so its numerics on its own
    hardware are held by `test_splash_is_on_par_on_a_tpu`. The sinks'
    gradient is a leaf of the same check over its drawn sinks (row 1569,
    where 52 head-unit orders of one draw held it).
    """
    q_shape, kv_shape, structure, sunk = oracle_layout(case)
    query, _, _ = qkv(q_shape, jnp.float32)
    _, key, value = qkv(kv_shape or q_shape, jnp.float32, seed=1)
    if sunk:
        structure["sinks"] = 2.0 + jax.random.normal(jax.random.PRNGKey(2), (q_shape[2],), jnp.float32)
    splash = value_and_grads('tpu', query, key, value, **structure)
    with jax.enable_x64(new_val=True):
        wide = {name: jnp.asarray(np.asarray(x, np.float64)) if name == "sinks" else x
                for name, x in structure.items()}
        widened = (jnp.asarray(np.asarray(x, np.float64)) for x in (query, key, value))
        twin = value_and_grads('reference', *widened, force_fp32_for_softmax=False, **wide)
    names = ("output", "query", "key", "value", "sinks")[:len(splash)]
    truth = exact_value_and_grads(query, key, value, **structure)
    # Splash interprets the TPU kernel on this CPU: its reference sums as the target does (fp32),
    # not as the CPU's policy does.
    with jax.default_matmul_precision(FP32_SUMS):
        expected = reference(query, key, value, **structure)
    for name, mine, theirs, wide_theirs, want in zip(names, splash, expected, twin, truth, strict=True):
        assert mine.shape == theirs.shape == want.shape, name
        # A key's logit sums the head width, its weight the keys.
        assert_computes_the_oracle(wide_theirs, want, f"{case} {name}",
                                   roundings=query.shape[-1] + key.shape[1])

    def draw(seed):
        query, _, _ = qkv(q_shape, jnp.float32, seed=2 * seed)
        _, key, value = qkv(kv_shape or q_shape, jnp.float32, seed=2 * seed + 1)
        if not sunk:
            return query, key, value
        return query, key, value, 2.0 + jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(2), seed),
                                                          (q_shape[2],), jnp.float32)

    def leaves(run):
        @as_given
        def judged_leaves(query, key, value, *sinks):
            given = {**{name: value for name, value in structure.items() if name != "sinks"},
                     **({"sinks": sinks[0]} if sinks else {})}
            return tuple(run(query, key, value, **given))
        return judged_leaves

    assert_as_exact(leaves(functools.partial(value_and_grads, 'tpu')), leaves(with_fp32_sums(reference)),
                    draw, f"interpreted splash, {case}", seeds=SPLASH_SEEDS.get(case, FEWEST_SEEDS),
                    truth_fn=leaves(exact_value_and_grads))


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


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("axes", [{"data": 2}, {"tensor": 2}, {"data": 2, "tensor": 2}],
                         ids=["rows", "heads", "rows-and-heads"])
@pytest.mark.parametrize("kernel", ["splash", "flash"])
def test_the_tpu_kernels_lower_for_a_tpu_on_a_mesh_that_splits_rows_or_heads(axes, kernel):
    """jax refuses to lower a Mosaic kernel the partitioner would have to split ("Mosaic kernels
    cannot be automatically partitioned"), so on a v6e mesh splitting rows, heads or both, each
    kernel of the attention kernel 'tpu', splash and the flash kernel a bias sends a call to, lowers
    forward and backward as each shard's rows and heads (`sharded.tpu_lowering`); sinks and a bias
    split with their heads."""
    from sharded import placed, tpu_lowering, tpu_mesh

    mesh = tpu_mesh(**axes)
    rows, heads = ("data" if "data" in axes else None), ("tensor" if "tensor" in axes else None)
    query = placed(jax.ShapeDtypeStruct((4, 256, 4, 128), jnp.bfloat16), mesh, rows, None, heads)
    key = placed(jax.ShapeDtypeStruct((4, 256, 2, 128), jnp.bfloat16), mesh, rows, None, heads)
    extra = (placed(jax.ShapeDtypeStruct((4,), jnp.float32), mesh, heads) if kernel == "splash"
             else placed(jax.ShapeDtypeStruct((1, 4, 256, 256), jnp.float32), mesh, None, heads))

    def loss(q, k, v, extra):
        call = {"sinks": extra} if kernel == "splash" else {"bias": extra}
        out = scaled_dot_product_attention(q, k, v, implementation='tpu', causal=True, **call)
        return jnp.sum(out.astype(jnp.float32) ** 2)

    tpu_lowering(jax.grad(loss, argnums=(0, 1, 2, 3)), (query, key, key, extra), mesh)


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


def test_splash_mixed_derivatives_read_no_omitted_key():
    """An omitted tile's keys (`block_mask == 0`) reach no derivative: 256 queries over 256 keys whose mask
    visits the first 128 alone, the rest NaN in keys and values, finite visible operands; dQ's pullback moved
    along its output cotangent (forward over reverse, the portable rule's) stays finite, where the omitted
    keys entered the scores' contraction and their transpose met a score cotangent of zero (`0 * NaN`)."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask

    from dew.nn.kernels import splash

    visible = np.zeros((256, 256), bool)
    visible[:, :128] = True
    mask = splash_attention_mask.MultiHeadMask([splash_attention_mask.NumpyMask(visible)])
    blocks = splash.BlockSizes(128, 128, 128, 128, 128, 128, 128, 128)
    kernel = splash.make_splash_mha(mask, block_sizes=blocks, interpret=True)
    rng = np.random.default_rng(2654)
    query = jnp.asarray(rng.normal(size=(1, 256, 128)), jnp.float32)
    key = jnp.asarray(rng.normal(size=(1, 256, 128)), jnp.float32).at[:, 128:].set(jnp.nan)
    value = jnp.asarray(rng.normal(size=(1, 256, 128)), jnp.float32).at[:, 128:].set(jnp.nan)
    cotangent = jnp.ones((1, 256, 128), jnp.float32)

    def query_gradient(q, ct):
        _, pull = jax.vjp(lambda x: kernel(x, key, value), q)
        return pull(ct)[0]

    _, moved = jax.jvp(query_gradient, (query, cotangent), (jnp.zeros_like(query), cotangent))
    assert np.isfinite(np.asarray(moved)).all()
