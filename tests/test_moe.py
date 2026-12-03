"""Mixture of experts: router parity, the grouped matmul and the balancing
bias. The decoder that grows experts and the expert mesh axis are in
tests/test_moe_decoder.py.

The parity fixtures come from transformers 5.16.1 through
tools/moe_reference.py: `MixtralSparseMoeBlock` for softmax routing and the
block output, `DeepseekV3MoE` for sigmoid scores, the selection bias, the
group limit and the shared expert, and DeepSeek V4's router and experts for
sqrt(softplus) scores and the swiglu limit. Everything runs at fp32 on CPU,
and each parity test states its tolerance and the largest difference
observed.

Slot order inside a token's top-k carries no meaning: the reference calls
`torch.topk(sorted=False)` and both implementations sum over the k slots, so
the comparisons sort each token's slots by expert id first.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.moe import ExpertMLP

pytestmark = pytest.mark.kernel

ROUTER_TOLERANCE = 1e-6
"""A router's gate values against the reference's, at fp32 on CPU: the largest observed
difference is 1.79e-07, from the gate matmul reading a transposed kernel."""
OUTPUT_TOLERANCE = 2e-5
"""An expert block's output against the reference's, at fp32 on CPU: the largest observed
difference is 7.63e-06 on outputs that reach 34.9, the summation order's spread."""


# --------------------------------------------------------------------------
# Router parity against transformers 5.16.1
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The aux-loss-free balancing bias
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The grouped matmul
# --------------------------------------------------------------------------


@pytest.mark.parametrize("scale_inputs", [False, True])
def test_experts_served_from_packed_banks_are_on_par_with_their_values_dense(scale_inputs):
    """An expert layer whose matrices are packed NVFP4 banks in its `QUANTIZATION` collection, no parameter
    beside them (a served 4-bit checkpoint's, row 4516: `dew.nn.dense.packed_matrix`), multiplied as NVFP4
    products (`gemm.nvfp4_product`): on par with the layer holding the banks' values as dense parameters in
    the same compute dtype, bf16 (check 1, truth the values in float64). A layer scaling its inputs by their
    routing weights (Llama 4's) hands the packed products its rows scaled, as no packed product takes a
    prologue (`moe._streamed`)."""
    from arm_arithmetic import float64_held
    from packed_experts import packed_banks
    from reference_error import assert_as_exact

    from dew.quantization import QUANTIZATION

    # An NVFP4 matrix's depth is whole stages (`formats.NVFP4_STAGE`, 256).
    experts, width, hidden, tokens, top_k = 4, 256, 256, 24, 2
    shapes = (("gate_proj", (width, hidden)), ("up_proj", (width, hidden)), ("down_proj", (hidden, width)))
    banks = {name: packed_banks(experts, *shape, seed) for seed, (name, shape) in enumerate(shapes)}
    dense = {"params": {name: {"kernel": jnp.asarray(values)} for name, (_, values) in banks.items()}}
    packed = {QUANTIZATION: {name: {"kernel": bank} for name, (bank, _) in banks.items()}}

    def layer(dtype):
        return ExpertMLP(num_experts=experts, hidden_features=hidden, out_features=width, dtype=dtype,
                         scale_inputs=scale_inputs)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        x = jax.random.normal(streams[0], (tokens, width), jnp.bfloat16)
        indices = jax.random.randint(streams[1], (tokens, top_k), 0, experts)
        return x, jax.random.uniform(streams[2], (tokens, top_k), jnp.float32, 0.25, 1.0), indices

    assert_as_exact(jax.jit(lambda *inputs: layer(None).apply(packed, *inputs)),
                    jax.jit(lambda *inputs: layer(jnp.bfloat16).apply(dense, *inputs)), draw,
                    f"packed experts{', inputs scaled' if scale_inputs else ''}", seeds=8,
                    truth_fn=lambda *inputs: layer(None).apply(float64_held(dense), *inputs))


@pytest.mark.parametrize("part", [
    pytest.param("values", id="values"),
    pytest.param("gradients", id="gradients", marks=pytest.mark.check1_shards(seeds=8, per_task=2)),
])
def test_a_layers_paired_and_scaled_expert_products_are_one_launch_as_exact_as_apart(part, request):
    """A stack's layer's gate and up projections over a scaled stream (`Gathered.scales`, Llama 4's scaled
    input) are, on an H100's routes, one paired launch (`paired_projections`) taking both whole stacks, the
    layer's offset into them, the rows' table and the scale in its prologue: no copy of the rows gathered or
    scaled, nor of the layer's matrices sliced (`grouped_matmul.weighed`, its route the template's). Its
    outputs and its gradients of the tokens, both stacks and the scales are as exact as the products of the
    rows gathered and scaled and the layer's matrices sliced, each multiplied apart, both from float64
    truth (check 1; row 12306). The kernels run interpreted on this CPU, as the H100's: the binding and the
    values one case (16 s), the gradients another, their draws in map tasks of two (128 s a task of four).
    """
    from generation_support import here
    from map_judge import marked_seeds
    from reference_error import as_given, assert_as_exact, with_gradients

    from dew.nn import moe
    from dew.nn.kernels import gemm, generation, grouped_matmul

    layers, experts, depth, width, tokens, top_k = 2, 2, 128, 256, 68, 2
    slots = tokens * top_k
    sizes = jnp.asarray([70, 66], jnp.int32)
    order = np.random.default_rng(12306).permutation(slots).astype(np.int32)
    rows, where = jnp.asarray(order // top_k), jnp.arange(slots, dtype=jnp.int32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(tokens, depth)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(layers, experts, depth, width)) / 8, jnp.bfloat16)
                  for _ in range(2)),
                jnp.asarray(rng.uniform(0.25, 1.0, size=slots), jnp.float32),
                tuple(jnp.asarray(rng.normal(size=(slots, width)), jnp.bfloat16) for _ in range(2)))

    def dew(x, gate, up, scales):
        layer = jnp.asarray(1, jnp.int32)
        return moe.paired_projections(moe.Gathered(x, rows, where, scales), moe.Layered(gate, layer),
                                      moe.Layered(up, layer), sizes, jnp.bfloat16, "auto", None)

    # This process's own platform, read before `generation.assumed` states another.
    on_a_cpu = here() == "cpu"

    def launched(x, gate, up, scales):
        # The paired call `dew` makes (its binding asserted below) run as the H100's launch: on a GPU the
        # projections themselves; on this CPU the template's interpreter over the same hand-off
        # (`moe._streamed`), which product code never asks for (`interpret_on_cpu`).
        if not on_a_cpu:
            return dew(x, gate, up, scales)
        tokens, gather, prologue = moe._streamed(moe.Gathered(x, rows, where, scales), jnp.bfloat16)
        return gemm.gemm(tokens, gate, sizes, compute=jnp.bfloat16, out_dtype=jnp.bfloat16,
                         out_dtypes=(jnp.bfloat16, jnp.bfloat16), paired=up, layer=jnp.asarray(1, jnp.int32),
                         gather=gather, **prologue, interpret_on_cpu=True)

    def plain(x, gate, up, scales, wide=jnp.float32, out=jnp.bfloat16):
        # The rows scaled as the prologue scales them, in the products' dtype; float64 truth rounds nothing.
        scaled = (x[rows] * scales.astype(x.dtype)[:, None] if wide == jnp.float32
                  else x[rows].astype(wide) * scales.astype(wide)[:, None]).astype(wide)

        def projected(stack):
            return jnp.concatenate([scaled[:70] @ stack[1, 0].astype(wide),
                                    scaled[70:] @ stack[1, 1].astype(wide)]).astype(out)
        return projected(gate), projected(up)

    def valued(f):
        """`f` of the drawn inputs but the cotangent."""
        return lambda x, gate, up, scales, cotangent: f(x, gate, up, scales)

    truth = functools.partial(plain, wide=jnp.float64, out=jnp.float64)
    with generation.assumed("sm90", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        with grouped_matmul.weighed() as calls:
            jax.eval_shape(dew, *draw(0)[:4])
        paired = [(next(iter(call.bound.values()))[1].arguments, kernel) for call, kernel in calls
                  if next(iter(call.bound.values()))[1].arguments["paired"] is not None]
        assert paired, [kernel for _, kernel in calls]
        for arguments, kernel in paired:
            assert kernel == "mosaic", kernel
            assert arguments["kernel"].shape == arguments["paired"].shape == (layers * experts, depth, width)
            assert arguments["first"] is not None and arguments["gather"].shape == (slots,)
            assert arguments["tokens"].shape == (tokens, depth) and arguments["hooks"].prologue is not None
        label = "a layer's paired experts over scaled rows"
        if part == "gradients":
            # The gradients eagerly, as the Mosaic interpreters' ordered callbacks need (`as_given`).
            assert_as_exact(as_given(with_gradients(launched)), jax.jit(with_gradients(plain)), draw,
                            f"{label}, gradients", seeds=marked_seeds(request),
                            truth_fn=with_gradients(truth))
            return
        with generation.routes() as routes:
            assert_as_exact(jax.jit(valued(launched)), jax.jit(valued(plain)), draw, label, seeds=8,
                            truth_fn=valued(truth))
        assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}

    # Stacks read at two indices are each read at its own: no pair, the second stack at its layer.
    with grouped_matmul.weighed() as calls:
        jax.eval_shape(lambda x, gate, up, scales: moe.paired_projections(
            moe.Gathered(x, rows, where, scales), moe.Layered(gate, jnp.asarray(0, jnp.int32)),
            moe.Layered(up, jnp.asarray(1, jnp.int32)), sizes, jnp.bfloat16, "auto", None), *draw(0)[:4])
    assert all(next(iter(call.bound.values()))[1].arguments["paired"] is None for call, _ in calls)
    x, gate, up, scales, _ = draw(0)
    _, apart = moe.paired_projections(moe.Gathered(x, rows, where, scales), moe.Layered(gate, jnp.asarray(0)),
                                      moe.Layered(up, jnp.asarray(1)), sizes, jnp.bfloat16, "xla", None)
    np.testing.assert_array_equal(np.asarray(apart), np.asarray(plain(x, gate, up, scales)[1]))


def _gated_case():
    """A gated expert layer's rows, routing and three kernel stacks (two layers of two experts each) for
    `moe.gated_experts`, the layer index each projection reads: [slots, depth] rows of 68 tokens at top 2,
    sorted by expert, [layers, experts, depth, width] gate and up stacks and a [layers, experts, width,
    depth] down stack."""
    from dew.nn import moe

    layers, experts, depth, width, tokens, top_k = 2, 2, 128, 256, 68, 2
    slots = tokens * top_k
    order = np.random.default_rng(1376).permutation(slots).astype(np.int32)
    rows, where = jnp.asarray(order // top_k), jnp.arange(slots, dtype=jnp.int32)
    sizes = jnp.asarray([70, 66], jnp.int32)
    layer = jnp.asarray(1, jnp.int32)

    def draw(seed: int, dtype=jnp.bfloat16):
        rng = np.random.default_rng(seed)
        return (jnp.asarray(rng.normal(size=(tokens, depth)), dtype),
                *(jnp.asarray(rng.normal(size=shape) / 8, dtype)
                  for shape in ((layers, experts, depth, width),) * 2 + ((layers, experts, width, depth),)))

    def gated(x, gate, up, down, limit=None, activation="swiglu", *, scatter=None):
        kernels = (moe.Layered(kernel, layer) for kernel in (gate, up, down))
        return moe.gated_experts(moe.Gathered(x, rows, where), *kernels, sizes, x.dtype, "auto", None,
                                 activation, limit, scatter=scatter)

    def apart(x, gate, up, down, limit=None):
        # Each projection on its own, the gated product between them, as before the fused form.
        stream = moe.Gathered(x, rows, where)
        gate_rows, up_rows = (moe.expert_projection(stream, moe.Layered(kernel, layer), sizes, x.dtype,
                                                    "auto", None) for kernel in (gate, up))
        hidden = moe.gated_product("swiglu")(*moe.swiglu_clamped(gate_rows, up_rows, limit))
        return moe.expert_projection(hidden, moe.Layered(down, layer), sizes, x.dtype, "auto", None)

    return draw, gated, apart, (slots, depth, width)
