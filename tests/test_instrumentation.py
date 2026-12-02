"""Throughput accounting, the FLOP count and the profiler hook.

None of the performance work is evaluable without these numbers, so they get
the same treatment as the training maths.
"""

import itertools
import json
import os
import pathlib
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, TimingRegression as Regression, batches as batches
from flax import linen as nn
from jax.sharding import NamedSharding, PartitionSpec as P
from recording import RecordingTracker

from dew._cache import autotune_dir, enable_compilation_cache
from dew.data.dataset import Loader
from dew.distributed.batches import shard_batch
from dew.objectives.lm import LMObjective
from dew.registry import models
from dew.telemetry.instrumentation import StepFlops, compiled_flops, hlo_flops, step_flops
from dew.training import Trainer
from dew.training.interval import Interval

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


def make_trainer(**kwargs):
    return Trainer(Regression(), optax.adam(1e-3), key=jax.random.key(0), **kwargs)


def token_batches(batch, seq, vocab):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, vocab, size=(batch, seq + 1)).astype(np.int32)
    while True:
        yield {"text": tokens}


def lm_trainer(*, vocab, width, layers, heads, ratio, seq):
    """The language-model trainer, replicated so the step is the whole batch."""
    model = models.build('causal_transformer', vocab_size=vocab, emb_features=width,
                         num_layers=layers, num_heads=heads, mlp_features=ratio * width,
                         max_seq_len=seq)
    return Trainer(LMObjective(model, seq), optax.adam(1e-3), key=jax.random.key(0))


def test_compiled_flops_is_per_device_under_spmd():
    devices = jax.devices()
    mesh = jax.make_mesh((len(devices),), ("data",), devices=devices)
    split = NamedSharding(mesh, P("data"))
    replicated = NamedSharding(mesh, P())
    batch, width = len(devices), 32
    x = jax.device_put(jnp.ones((batch, width)), split)
    weight = jax.device_put(jnp.ones((width, width)), replicated)
    executable = jax.jit(
        lambda values, kernel: values @ kernel,
        in_shardings=(split, replicated), out_shardings=split,
    ).lower(x, weight).compile()

    whole_batch_flops = 2 * batch * width * width
    assert compiled_flops(executable) == pytest.approx(
        whole_batch_flops / len(devices))


# --------------------------------------------------------------------------
# What the FLOP count counts
# --------------------------------------------------------------------------

def test_compiled_flops_counts_a_convolution():
    """A 3x3 convolution costs one multiply-add per output element, kernel tap
    and input feature: 2 B Ho Wo Co Kh Kw Ci. XLA's own cost analysis reports
    less, because it drops the taps that land on the padding."""
    batch, size, in_features, out_features, kernel = 4, 16, 8, 16, 3
    model = nn.Conv(out_features, (kernel, kernel), use_bias=False)
    images = jnp.ones((batch, size, size, in_features))
    params = model.init(jax.random.PRNGKey(0), images)
    executable = jax.jit(model.apply).lower(params, images).compile()

    analytic = (2 * batch * size * size * out_features
                * kernel * kernel * in_features)
    assert compiled_flops(executable) == pytest.approx(analytic, rel=0.01)


def test_compiled_flops_counts_a_convolutions_gradients():
    """The backward of a strided convolution on the CPU lane, against the
    analytic backward FLOPs of one convolution.

    The input gradient and the kernel gradient each cost the multiply-adds of
    the forward: every output element's MAC contributes to exactly one input
    element through one output element (dgrad), and to exactly one kernel
    weight (wgrad), so the total is 2 B Ho Wo Co Kh Kw Ci for each. XLA emits
    dgrad as a convolution with `lhs_dilate` set to the stride, whose dilated
    positions are zeros no kernel multiplies, and wgrad as a convolution whose
    window is the input's spatial extent; this is what pins both of those
    reductions: a stride-2 dgrad counted without the dilation division reads
    1,179,648 instead of 589,824, and the assertion fails.
    """
    batch, size, in_features, out_features, kernel, stride = 4, 16, 8, 16, 3, 2
    model = nn.Conv(out_features, (kernel, kernel), strides=stride,
                   use_bias=False)
    images = jnp.ones((batch, size, size, in_features))
    params = model.init(jax.random.PRNGKey(0), images)

    grads = jax.jit(jax.grad(
        lambda p, x: jnp.sum(model.apply(p, x)), argnums=(0, 1)
    )).lower(params, images).compile()

    out = -(-size // stride)  # SAME padding
    forward = (2 * batch * out * out * out_features
               * kernel * kernel * in_features)
    assert compiled_flops(grads) == pytest.approx(2 * forward, rel=0.01)


def test_compiled_flops_counts_a_matmul_and_its_gradient():
    """2 M K N for the forward matmul, and the same again for the one weight
    gradient a loss over its output needs."""
    rows, contracted, columns = 128, 64, 256
    values = jnp.ones((rows, contracted))
    kernel = jnp.ones((contracted, columns))
    forward = jax.jit(lambda a, b: a @ b).lower(values, kernel).compile()
    with_gradient = jax.jit(jax.grad(lambda b, a: jnp.sum((a @ b) ** 2))).lower(
        kernel, values).compile()

    analytic = 2 * rows * contracted * columns
    assert compiled_flops(forward) == pytest.approx(analytic, rel=0.01)
    assert compiled_flops(with_gradient) == pytest.approx(2 * analytic, rel=0.01)


def test_a_remats_recomputed_forward_counts_once_in_the_models_flops():
    """A block under `jax.checkpoint` runs its forward again in the backward:
    the hardware FLOPs count both runs, and the model's count the step as it
    would run without the remat, matmul for matmul."""
    from dew.telemetry.instrumentation import step_flops

    def loss(weights, values, block):
        hidden = values
        for weight in weights:
            hidden = block(hidden, weight)
        return jnp.sum(hidden ** 2)

    def layer(hidden, weight):
        return jnp.tanh(hidden @ weight)

    weights = [jnp.full((64, 64), 0.01) for _ in range(3)]
    values = jnp.ones((32, 64))
    plain = jax.jit(jax.grad(lambda w, x: loss(w, x, layer))).lower(weights, values).compile()
    rematted = jax.jit(jax.grad(lambda w, x: loss(w, x, jax.checkpoint(layer)))).lower(
        weights, values).compile()

    once, twice = step_flops(plain), step_flops(rematted)
    assert once.model == once.hardware
    assert twice.model == pytest.approx(once.hardware)
    assert twice.hardware > twice.model


def test_compiled_flops_matches_the_transformer_flop_formula():
    """The whole language-model step against the closed form for it.

    With B the batch, S the sequence, T = B S tokens, d the width, f the MLP
    width, L the layers, V the vocabulary, H heads of width D:

        N_matmul = d V + L (4 d^2 + 3 d f)
        F_step   = 6 T N_matmul + 12 L B S^2 H D

    Six FLOPs per parameter per token is the forward matmul plus its two
    gradients; the attention term is the two score matmuls forward and their
    four backward products. The vocabulary head is tied, so it is one d by V
    matrix. Nothing elementwise is in here: no optimizer, no EMA, no softmax,
    no loss reduction (docs/research/benchmark-parity.md:44-61).
    """
    width, layers, heads, vocab, ratio = 128, 2, 4, 512, 4
    batch, seq = 8, 64
    head_dim, hidden = width // heads, ratio * width
    trainer = lm_trainer(vocab=vocab, width=width, layers=layers, heads=heads, ratio=ratio,
                         seq=seq)
    state, _, _ = trainer.place()
    trainer.compile(
        state, shard_batch(trainer.device_mesh, next(token_batches(batch, seq, vocab))))

    per_layer = 4 * width * width + 3 * width * hidden
    matmuls = width * vocab + layers * per_layer
    analytic = (6 * batch * seq * matmuls
                + 12 * layers * batch * seq * seq * heads * head_dim)
    # rel=0.05 is slack for XLA rewriting a matmul pair into one fused call or
    # splitting one over tiles, not for a missing term: on this CPU lane the
    # measured count lands on the closed form exactly (956,301,312 vs
    # 956,301,312, largest observed difference 0 FLOPs in 956 million). The
    # step is partitioned over the eight devices, so the count is per device.
    assert trainer.step_flops is not None
    assert trainer.step_flops.hardware * jax.device_count() == pytest.approx(analytic, rel=0.05)


def a_fused_attention_counts_the_pairs_its_mask_computes(window):
    """A causal kernel computes about half the scores, a sliding window fewer: the forward's two
    products and the backward's four count one multiply-add per pair it reaches, head and width, the
    model's work, and the hardware's adds the backward's recomputed `Q K^T`, which the kernel kept off
    memory (row 3948). On an H100 FlashAttention-3 counted the whole square of a causal call, twice its
    work."""
    batch, length, heads, width = 1, 256, 2, 128
    shape = jax.ShapeDtypeStruct((batch, length, heads, width), jnp.bfloat16)
    spans = {} if window is None else {"local_window_size": (window, 0)}

    def attend(q, k, v):
        return jax.nn.dot_product_attention(q, k, v, implementation="cudnn", is_causal=True, **spans)

    def loss(q, k, v):
        return attend(q, k, v).astype(jnp.float32).sum()

    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * batch * heads * pairs * width
    forward = step_flops(jax.jit(attend).lower(shape, shape, shape).compile())
    both = step_flops(jax.jit(jax.grad(loss, argnums=(0, 1, 2))).lower(shape, shape, shape).compile())
    assert forward is not None and (forward.model, forward.hardware) == (2 * product, 2 * product)
    assert both is not None and (both.model, both.hardware) == ((2 + 4) * product, (2 + 4 + 1) * product)


def _flash_module(target, stated, *, length=64, heads=2, query_width=192, value_width=128) -> str:
    """A module of one call to FlashAttention's `target` as the wheel states its operands (`stated`,
    `dew_flash_attn.TARGETS`): what comes before its query (a backward's output gradient), then the
    query, key and value, batched `[1, length, heads, width]`, or packed `[length, heads, width]`
    between two arrays of cumulative offsets."""
    batched = "" if stated.packed else "1,"
    layout = "{2,1,0}" if stated.packed else "{3,2,1,0}"
    widths = [value_width] * stated.query + [query_width, query_width, value_width]
    arrays = [f"bf16[{batched}{length},{heads},{width}]{layout}" for width in widths]
    offsets = ["s32[2]{0}", "s32[2]{0}"] if stated.packed else []
    parameters = "\n".join(f"  %a{index} = {array} parameter({index})"
                           for index, array in enumerate(arrays + offsets))
    operands = ", ".join(f"%a{index}" for index in range(len(arrays) + len(offsets)))
    return f"""HloModule step

ENTRY %main {{
{parameters}
  %call = ({arrays[stated.query]}) custom-call({operands}), custom_call_target="{target}", \
api_version=API_VERSION_TYPED_FFI
  ROOT %zero = f32[] constant(0)
}}
"""


def test_a_fused_attention_counts_its_value_product_at_the_values_width():
    """`Q K^T` and its two backward products run at the query's width, `P V` and its two at the
    value's, which a model may set apart (MiMo's 192 and 128): each of FlashAttention's batched
    calls, as the wheel states its operands, counts each product at its own width, and a backward's
    recomputed `Q K^T` in the hardware's count alone."""
    flash = pytest.importorskip("dew_flash_attn")
    length, heads, query_width, value_width = 64, 2, 192, 128
    product = 2 * heads * length * length
    batched = {target: stated for target, stated in flash.TARGETS.items() if not stated.packed}
    assert {stated.backward for stated in batched.values()} == {False, True}
    for target, stated in batched.items():
        counted = hlo_flops(_flash_module(target, stated))
        assert counted is not None and counted.unsized == 0, target
        assert counted.model == (2 if stated.backward else 1) * product * (query_width + value_width), target
        # The backward recomputes its scores, `Q K^T` at the query's width, the hardware's work alone.
        assert counted.hardware == counted.model + stated.backward * product * query_width, target


def test_a_packed_attention_is_counted_as_unsized_work_never_as_zero():
    """A FlashAttention call over packed sequences reads their lengths from cumulative offsets at run
    time, so no shape in the module states its pairs: each such call the wheel states is an unsized
    launch, and the utilizations it leaves are lower bounds, never a count of zero work for it."""
    flash = pytest.importorskip("dew_flash_attn")
    packed = {target: stated for target, stated in flash.TARGETS.items() if stated.packed}
    assert {stated.backward for stated in packed.values()} == {False, True}
    for target, stated in packed.items():
        counted = hlo_flops(_flash_module(target, stated))
        assert counted is not None and (counted.model, counted.hardware, counted.unsized) == (0, 0, 1), target
        assert set(counted.utilizations(1, 1.0, peak=1.0)) == {"train/unsized_kernels"}, target


def _cudnn_attention(config: str) -> str:
    """A module of one cuDNN fused attention forward over `[1, 256, 2, 128]` query, key and value, its backend
    config `config`."""
    return f"""HloModule step

ENTRY %main () -> f32[] {{
  %q = bf16[1,256,2,128]{{3,2,1,0}} parameter(0)
  %k = bf16[1,256,2,128]{{3,2,1,0}} parameter(1)
  %v = bf16[1,256,2,128]{{3,2,1,0}} parameter(2)
  %attention = (bf16[1,2,256,128]{{3,1,2,0}}, u8[0]{{0}}) custom-call(%q, %k, %v), \
custom_call_target="__cudnn$fmhaSoftmax", backend_config={config}
  ROOT %zero = f32[] constant(0)
}}
"""


@pytest.mark.parametrize("spaced", [False, True], ids=["as written", "as an executable states it"])
@pytest.mark.parametrize("window", [None, 64])
def test_a_cudnn_attention_counts_the_pairs_its_stated_mask_computes(window, spaced):
    """cuDNN's fused attention states its mask in its JSON backend config, `mask_type` and a
    `sliding_window_length` of the window's left side and the query's own key: a causal call counts the
    keys up to each query, a windowed one those within its window, whether its JSON is compact, as a module
    is written, or spaced, as XLA prints the proto an executable's module holds (`ProtoToHumanReadableJson`;
    an A100's and a GH200's causal calls counted their whole square, row 5256)."""
    length = 256
    stated = {"cudnn_fmha_backend_config": {"mask_type": "CAUSAL",
                                            "sliding_window_length": 0 if window is None else window + 1}}
    config = json.dumps(stated, indent=1 if spaced else None, separators=None if spaced else (",", ":"))
    counted = hlo_flops(_cudnn_attention(config))
    pairs = sum(min(row, length if window is None else window) + 1 for row in range(length))
    product = 2 * 2 * pairs * 128
    assert counted is not None and (counted.model, counted.hardware) == (2 * product, 2 * product)


def test_a_library_call_is_counted_by_what_its_target_computes():
    """XLA's library calls are counted by what each target computes: cuDNN's F8 attention backward as a
    backward, its four products and the recomputed one; a CUB sort as no matmul, sized at zero; and a
    cuBLAS triangular solve, which is no GEMM, as unsized rather than as a product of its shapes."""
    module = """HloModule step

ENTRY %main () -> f32[] {
  %q = f8e4m3fn[1,64,2,128]{3,2,1,0} parameter(0)
  %k = f8e4m3fn[1,64,2,128]{3,2,1,0} parameter(1)
  %v = f8e4m3fn[1,64,2,128]{3,2,1,0} parameter(2)
  %a = f32[32,32]{1,0} parameter(3)
  %b = f32[32,8]{1,0} parameter(4)
  %keys = u32[1024]{0} parameter(5)
  %backward = (bf16[1,64,2,128]{3,2,1,0}) custom-call(%q, %k, %v), \
custom_call_target="__cudnn$fmhaSoftmaxBackwardF8"
  %sorted = (u32[1024]{0}, u8[4096]{0}) custom-call(%keys), custom_call_target="xla.gpu.ext.cub_sort_keys"
  %solved = (f32[32,8]{1,0}, s8[1024]{0}) custom-call(%a, %b), custom_call_target="__cublas$triangularSolve"
  ROOT %zero = f32[] constant(0)
}
"""
    counted = hlo_flops(module)
    product = 2 * 2 * 64 * 64 * 128
    assert counted is not None
    assert (counted.model, counted.hardware, counted.unsized) == (4 * product, 5 * product, 1)


UNSIZED = """HloModule step

ENTRY %main (p0: f32[8,16], p1: f32[16,4]) -> f32[8,4] {
  %p0 = f32[8,16]{1,0} parameter(0)
  %p1 = f32[16,4]{1,0} parameter(1)
  %pallas_call.1 = (f32[8,16]{1,0}) custom-call(%p0), custom_call_target="__gpu$xla.gpu.triton"
  %pallas_call.2 = (f32[8,16]{1,0}) custom-call(%p0), custom_call_target="__gpu$xla.gpu.triton"
  ROOT %dot.1 = f32[8,4]{1,0} dot(%p0, %p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
"""


BOUNDED_KERNEL = """HloModule step

ENTRY %main (p0: f32[8,16]) -> (f32[8,16], f32[8,16]) {
  %p0 = f32[8,16]{1,0} parameter(0)
  %bounded = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 3000}}}", \
frontend_attributes={dew_bounded="1",dew_model_flops="2000"}
  %exact = f32[8,16]{1,0} custom-call(%p0), custom_call_target="tpu_custom_call", \
backend_config="{\\"custom_call_config\\": {\\"cost_estimate\\": {\\"flops\\": 1000}}}"
  ROOT %pair = (f32[8,16]{1,0}, f32[8,16]{1,0}) tuple(%bounded, %exact)
}
"""


def test_a_kernel_declaring_its_statement_the_most_makes_the_count_an_upper_bound():
    """A Pallas kernel that declares the work it states the most its data takes (`BOUNDED`: a grouped GEMM's,
    whose groups' sizes are data) is counted at that statement as a bound's (`StepFlops.bounded`, its
    hardware's), its model's share as declared, beside a kernel stating its work exactly: the step's
    utilizations named upper bounds (row 14274)."""
    flops = hlo_flops(BOUNDED_KERNEL)
    assert (flops.model, flops.hardware, flops.bounded) == (3000.0, 4000.0, 3000.0)
    assert flops.bound == "_upper_bound"


def test_a_kernel_the_hlo_does_not_size_makes_the_hardware_count_a_named_lower_bound():
    """A Pallas kernel's Triton call states no work, so the count holds the matmul alone and says
    how many launches it left out; its utilizations are then reported as lower bounds, never under
    the names of a complete count."""
    flops = hlo_flops(UNSIZED)
    assert (flops.model, flops.hardware, flops.unsized) == (2 * 8 * 16 * 4, 2 * 8 * 16 * 4, 2)
    assert StepFlops(1.0, 2.0).utilizations(1, 1.0, peak=1.0) == {"train/hlo_flops_util": 1.0,
                                                                   "train/hfu": 2.0}
    assert StepFlops(2.0, 4.0, 6.0).utilizations(2, 1.0, peak=1.0) == {
        "train/hlo_flops_util_lower_bound": 1.0, "train/hfu_lower_bound": 2.0, "train/unsized_kernels": 3.0}


def test_compiled_flops_counts_every_iteration_of_a_scanned_body():
    """A scanned stack runs its body once per iteration. The count has to be
    the run's, not the body's: cost analysis reports the body's."""
    rows, width, steps = 8, 32, 6

    def scanned(kernel, values):
        return jax.lax.scan(lambda carry, _: (carry @ kernel, None),
                            values, None, length=steps)[0]

    executable = jax.jit(scanned).lower(
        jnp.ones((width, width)), jnp.ones((rows, width))).compile()
    assert compiled_flops(executable) == pytest.approx(
        steps * 2 * rows * width * width)


def test_a_loop_bounded_by_a_counter_beside_a_predicate_counts_at_most_its_trips():
    """A loop whose condition is a counted bound and another predicate, `(i < 1) & taken`
    (`attention_algebra.once`, the guards' rare walk; a walk over the segments its data holds), runs its
    body at most the counted trips: its matmul counted once, as an upper bound's (`StepFlops.bounded`),
    the utilizations it leaves named upper bounds, where a loop its counter alone ends counts the same
    work exactly; a count with work both uncounted and bounded is named neither bound. A loop whose
    condition holds no counted bound beside its predicate counts no FLOPs, unbounded."""
    rows, width = 8, 32

    def counted(kernel, values, taken):
        return jax.lax.while_loop(lambda state: (state[0] < 1) & taken,
                                  lambda state: (state[0] + 1, state[1] @ kernel),
                                  (jnp.int32(0), values))[1]

    def uncounted(kernel, values, taken):
        return jax.lax.while_loop(lambda state: state[0] & taken,
                                  lambda state: (jnp.zeros((), bool), state[1] @ kernel),
                                  (taken, values))[1]

    def exact(kernel, values, taken):
        return jax.lax.fori_loop(0, 1, lambda _, state: state @ kernel, values)

    arguments = (jnp.ones((width, width)), jnp.ones((rows, width)), jnp.ones((), bool))
    bounded = step_flops(jax.jit(counted).lower(*arguments).compile())
    assert (bounded.hardware, bounded.bounded) == (2 * rows * width * width, 2 * rows * width * width)
    assert bounded.utilizations(1, 1.0, peak=1.0) == {"train/hlo_flops_util_upper_bound": bounded.model,
                                                       "train/hfu_upper_bound": bounded.hardware}
    counted_exactly = step_flops(jax.jit(exact).lower(*arguments).compile())
    assert (counted_exactly.hardware, counted_exactly.bounded) == (bounded.hardware, 0.0)
    assert StepFlops(1.0, 2.0, 1.0, 2.0).utilizations(1, 1.0, peak=1.0) == {
        "train/hlo_flops_util_estimate": 1.0, "train/hfu_estimate": 2.0, "train/unsized_kernels": 1.0}
    assert compiled_flops(jax.jit(uncounted).lower(*arguments).compile()) is None


def test_each_bounds_logged_utilization_reads_back_with_its_bound():
    """A utilization the trainer logs under the name its count's bound gives it (`StepFlops.utilizations`:
    train/hfu_upper_bound where a loop was counted at its stated bound) is read back, value and bound alike,
    by the one reader of logged utilizations (`logged_utilization`, the profile report's), for every bound;
    an interval that logged none reads none (train 1025's F3: the report read train/hfu alone, so a bounded
    step's HFU was None)."""
    from dew.telemetry.instrumentation import BOUND_MARKS, logged_utilization

    for unsized, bounded in itertools.product((0.0, 1.0), repeat=2):
        flops = StepFlops(1.0, 2.0, unsized, bounded)
        logged = flops.utilizations(1, 1.0, peak=1.0)
        assert logged_utilization(logged, "hfu") == (2.0, flops.bound)
        assert logged_utilization(logged, "hlo_flops_util") == (1.0, flops.bound)
    assert {StepFlops(1.0, 2.0, unsized, bounded).bound
            for unsized, bounded in itertools.product((0.0, 1.0), repeat=2)} == set(BOUND_MARKS)
    assert logged_utilization({"train/mfu": 0.5}, "hfu") is None


def test_a_conditional_counts_the_branch_of_the_most_flops():
    """A conditional runs one of its branches (an XLA `conditional`): its FLOPs are its largest branch's,
    two matmuls where the other branch runs one, not the three every branch summed counts (the scaled
    attention forward's kernel beside its common one, `attention_algebra.may_scale`)."""
    rows, width = 8, 32

    def branched(kernel, values, taken):
        return jax.lax.cond(taken, lambda: values @ kernel, lambda: (values @ kernel) @ kernel)

    arguments = (jnp.ones((width, width)), jnp.ones((rows, width)), jnp.ones((), bool))
    assert compiled_flops(jax.jit(branched).lower(*arguments).compile()) == 2 * (2 * rows * width * width)


def test_fit_reports_throughput_to_the_tracker():
    """The logging tick carries the throughput numbers along with the loss."""
    tracker = RecordingTracker()
    make_trainer(tracker=tracker).fit(
        Loader(lambda partition: batches(), None, batch=BATCH, records=None), steps=3, log_every=1)

    ticks = [p for _, p in tracker.scalars if "train/samples_per_sec" in p]
    assert len(ticks) == 3, "no throughput was logged"
    assert all(p["train/step_time_ms"] > 0 for p in ticks)
    assert all(p["train/samples_per_sec"] > 0 for p in ticks)


class Pending(np.ndarray):
    """A step's loss the test says is computed or not (`is_ready`), as one on the devices says."""

    finished = False

    def is_ready(self) -> bool:
        return self.finished


def test_a_log_its_reader_reads_late_ends_where_the_loop_saw_its_step_done():
    """A log whose step had not finished at its take ends its interval where the loop first saw the step
    done as it stepped (`Interval.seen`), not where a reader that runs late reads it: read after the loop
    took the next log, whose step was done at its take, it leaves that next interval its own seconds and
    rates, which a read's own clock would leave none (row 2786: a loaded process's last tick logged no
    `train/step_time_ms`, and a test gated on each tick's waited on one that never came)."""
    interval = Interval(last_log_time=time.time(), last_saved=None)
    first, second = (np.asarray(1.0).view(Pending) for _ in range(2))

    def take(step, loss):
        return interval.take(step, loss, {}, np.asarray(a=True), (None, None), {}, {})

    early = take(1, first)
    first.finished = True
    time.sleep(0.05)
    interval.seen()
    seen = time.time()
    time.sleep(0.05)
    second.finished = True
    late = take(2, second)
    time.sleep(0.05)
    # The reader reads the first log only now, after the loop took the second.
    _, _, done = early.read(None, None)
    _, elapsed, _ = late.read(None, done)
    assert done <= seen and elapsed >= 0.05
    # A step found done at its take notes every watched step before it, though the earlier one has not yet
    # said so, no later than itself.
    fourth, fifth = (np.asarray(1.0).view(Pending) for _ in range(2))
    pending = take(4, fourth)
    fifth.finished = True
    found = take(5, fifth)
    _, _, before = pending.read(None, done)
    assert found.done is not None and before <= found.done
    found.read(None, before)
    # A step the loop notes done after its log was read is noted for no log: nothing waits on it.
    third = np.asarray(1.0).view(Pending)
    take(6, third).read(None, done)
    third.finished = True
    interval.seen()
    assert not interval.finished and not interval.watched



def test_a_logs_finiteness_verdict_stops_the_loop_whatever_an_older_report_holds():
    """A read whose steps were not finite stops the loop at the next tick (`LogWriter.raise_failure`), its
    verdict delivered apart from reporting: an older log's report a slow tracker holds does not hold it
    back, nor does the loop step past more than one unchecked interval (row 9022: the verdict sat behind
    the older report while the loop dispatched on)."""
    from dew.training.interval import LogWriter

    writer, held = LogWriter(), threading.Event()

    def stopped():
        raise RuntimeError("not finite")

    try:
        writer.submit(lambda: 1, lambda value: held.wait(), lambda: True)
        writer.submit(stopped, lambda value: None, lambda: True)
        writer.submit(lambda: 3, lambda value: None, lambda: True)
        with pytest.raises(RuntimeError):
            writer.raise_failure(wait=False)
    finally:
        held.set()
        writer.close()

class TickGatedTracker(RecordingTracker):
    """Marks each step's tick, so an input can start a batch's delay only
    when the loop is about to ask for it: the loop reads a step's log once
    the next step is dispatched, just before it asks for the batch after."""

    def __init__(self, steps):
        super().__init__()
        self.ticked = [threading.Event() for _ in range(steps + 1)]

    def log(self, scalars, step):
        super().log(scalars, step)
        if "train/step_time_ms" in scalars:
            self.ticked[step].set()


def test_fit_reports_the_wait_on_input_and_a_later_compile():
    """An input slower than the step shows as train/data_wait_ms, and a batch
    of a shape the loop has not met, a later phase's its loader states
    (`Loader.batches`), compiles inside its tick, which reports the compile as
    train/compile_s; the ticks that compiled nothing report none.

    Each batch's 100 ms delay starts at the tick of the step two before the
    one it feeds, read as the step before is dispatched, when the loop is
    about to ask for it, so the loop waits nearly all of it however long its
    own work between reads takes. A delay that ran beside the loop's work
    would leave a wait of 100 ms less that work, which a loaded runner
    stretched past 58 ms."""
    steps = 10
    tracker = TickGatedTracker(steps)

    def slow():
        rng = np.random.default_rng(0)
        for index, rows in enumerate(itertools.chain([BATCH] * 2, itertools.repeat(2 * BATCH))):
            if 1 < index <= steps:
                tracker.ticked[index - 1].wait()
            time.sleep(0.1)
            x = rng.normal(size=(rows, FEATURES)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    make_trainer(tracker=tracker).fit(
        Loader(lambda partition: slow(), None, batch=BATCH, records=None, batches=(BATCH, 2 * BATCH)),
        steps=steps, log_every=1)

    ticks = [p for _, p in tracker.scalars if "train/step_time_ms" in p]
    assert len(ticks) == 10
    waits = [p["train/data_wait_ms"] for p in ticks]
    assert min(waits[-4:]) >= 50, waits
    assert [("train/compile_s" in p) for p in ticks] == [False, False, True] + [False] * 7
    assert ticks[2]["train/compile_s"] > 0


def test_the_gpu_autotuners_picks_persist_beside_the_executables_for_this_xla(tmp_path, monkeypatch):
    """A later compile of the same fusions takes the picks without measuring
    them; a directory the run names is its own."""
    previous = jax.config.jax_compilation_cache_dir
    try:
        monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_autotune_level=4")
        enable_compilation_cache(str(tmp_path / "cache"))
        picks = pathlib.Path(autotune_dir(str(tmp_path / "cache")))
        assert os.environ["XLA_FLAGS"].split() == [
            "--xla_gpu_autotune_level=4", f"--xla_gpu_per_fusion_autotune_cache_dir={picks}"]
        assert picks.is_dir()
        named = "--xla_gpu_per_fusion_autotune_cache_dir=/elsewhere"
        monkeypatch.setenv("XLA_FLAGS", named)
        enable_compilation_cache(str(tmp_path / "cache"))
        assert os.environ["XLA_FLAGS"] == named
    finally:
        jax.config.update("jax_compilation_cache_dir", previous)


def a_run_prepared_on_a_gpu_keeps_its_picks_where_the_policy_puts_them(tmp_path):
    """A run `prepare_process` readies with no directory of its own caches under the user's cache
    directory, and its GPU compile writes the autotuner's picks to this jaxlib's own directory there
    (`autotune_dir`), which its XLA_FLAGS name before the backend opens; JAX puts none of its own in
    the cache directory, whose picks would serve every jaxlib alike."""
    import subprocess
    import sys

    program = (
        "from dew.training import prepare_process\n"
        "prepare_process(multi_host=False)\n"
        "import jax, jax.numpy as jnp\n"
        "a = jnp.ones((512, 512), jnp.bfloat16)\n"
        "jax.jit(lambda x: jax.nn.relu(x @ x.T) @ x)(a).block_until_ready()\n"
        "print(jax.config.jax_compilation_cache_dir)\n"
    )
    env = {key: value for key, value in os.environ.items()
           if key not in ("XLA_FLAGS", "JAX_COMPILATION_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE")}
    env.update(XLA_FLAGS="--xla_gpu_autotune_level=4", XDG_CACHE_HOME=str(tmp_path))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env,
                          timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    cache = pathlib.Path(done.stdout.strip().splitlines()[-1])
    assert cache.is_relative_to(tmp_path)
    picks = pathlib.Path(autotune_dir(str(cache)))
    assert any(path.is_file() for path in picks.rglob("*"))
    assert not (cache / "xla_gpu_per_fusion_autotune_cache_dir").exists()


@pytest.mark.mesh(devices=8)
def test_the_collectives_of_a_compiled_step_are_counted_with_the_bytes_they_move():
    """A step over eight devices that gathers an f32 array whole and sums an int32 one across them:
    the shared parser names both collectives (`collective`) and the bytes each result holds, and
    the cluster diagnostic counts each once, an async pair by its `-done`, with those bytes."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tool_support import load

    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    mesh = Mesh(np.asarray(jax.devices()[:8]), ("data",))

    def step(gathered, summed):
        whole = jax.lax.all_gather(gathered, "data", tiled=True)
        return whole, jax.lax.psum(summed, "data")

    # The gathered whole is the same on every device, which shard_map cannot infer of an all_gather.
    mapped = jax.shard_map(step, mesh=mesh, in_specs=(P("data"), P("data")), out_specs=(P(), P()),
                           check_vma=False)
    # f32, as a CPU's collectives move bf16 widened.
    gathered = jax.device_put(jnp.ones((64, 32), jnp.float32), NamedSharding(mesh, P("data")))
    summed = jax.device_put(jnp.ones((8, 16), jnp.int32), NamedSharding(mesh, P("data")))
    text = jax.jit(mapped).lower(gathered, summed).compile().as_text()
    instructions = hlo_instructions(text).values()
    found = {collective(instruction.op) for instruction in instructions} - {None}
    assert found == {"all-gather", "all-reduce"}
    counted = load("cluster_vs_gpu").collectives(text)
    assert {kind: (entry["ops"], entry["bytes"]) for kind, entry in counted.items()} == {
        "all-gather": (1, 64 * 32 * 4), "all-reduce": (1, 16 * 4)}


def test_an_instructions_result_is_read_as_its_element_type_and_dimensions():
    """A compiled program that rounds an f32 array to bf16 reads an f32 parameter of the array's
    dimensions and makes a bf16 result of them; a tuple's result names no element type."""
    from dew.telemetry.instrumentation import hlo_instructions

    x = jnp.ones((3, 5), jnp.float32)
    text = jax.jit(lambda x: (x.astype(jnp.bfloat16), jnp.sum(x))).lower(x).compile().as_text()
    instructions = hlo_instructions(text).values()
    results = {(instruction.op, instruction.element, instruction.dims) for instruction in instructions}
    assert ("parameter", "f32", (3, 5)) in results
    assert any(element == "bf16" and dims == (3, 5) for _, element, dims in results), results
    tuples = [element for op, element, _ in results if op == "tuple"]
    assert tuples and not any(tuples), results


def test_a_collectives_bytes_are_as_xla_sizes_its_sub_byte_and_packed_results():
    """An XLA dump's all-gather of int4 arrays: one per byte unpacked, a scalar's included, and two per
    byte where the layout packs them (`E(4)`), each rounded up to a whole byte."""
    from dew.telemetry.instrumentation import hlo_instructions

    module = """HloModule gathered

ENTRY %main {
  %p = s4[3]{0} parameter(0)
  %q = u4[] parameter(1)
  %r = s4[3]{0:E(4)} parameter(2)
  %s = bf16[1,3]{1,0} parameter(3)
  %started = ((s4[3]{0}, u4[], s4[3]{0:E(4)}, bf16[1,3]{1,0}), (s4[3]{0}, u4[], s4[3]{0:E(4)}, \
bf16[2,3]{1,0})) all-gather-start(%p, %q, %r, %s), dimensions={0}
  ROOT %gathered = (s4[3]{0}, u4[], s4[3]{0:E(4)}, bf16[2,3]{1,0}) all-gather-done(%started)
}"""
    assert hlo_instructions(module)["gathered"].buffers == (3, 1, 2, 12)


def test_a_collectives_device_groups_are_read_in_every_form_xla_prints():
    """Each form a CPU step's compiled HLO prints a collective's groups in, read as the positions
    in the device assignment that take part together: listed, an iota laid out and transposed,
    over a mesh's named axes, a permute's pairs, and every device at once; a collective-reduce's
    as any collective's."""
    from dew.telemetry.instrumentation import hlo_instructions

    module = """HloModule groups

%add (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

ENTRY %main {
  %p = f32[8]{0} parameter(0)
  %listed = f32[8]{0} all-reduce(%p), replica_groups={{0,1},{4,5},{2,3},{6,7}}, to_apply=%add
  %iota = f32[8]{0} all-reduce(%p), replica_groups=[4,2]<=[2,2,2]T(2,1,0), to_apply=%add
  %named = f32[32]{0} all-gather(%p), replica_groups=mesh['fsdp'=4,'sequence'=2] {'fsdp'}, dimensions={0}
  %pairs = f32[8]{0} collective-permute(%p), source_target_pairs={{1,0},{3,2},{5,4},{7,6}}
  %every = f32[8]{0} all-reduce(%p), replica_groups={}, to_apply=%add
  ROOT %reduced = f32[8]{0} collective-reduce(%p), replica_groups={{0,1,2,3},{4,5,6,7}}, to_apply=%add
}"""
    from dew.telemetry.trace import collective

    assert {name: instruction.groups for name, instruction in hlo_instructions(module).items()
            if collective(instruction.op)} == {
        "listed": ((0, 1), (4, 5), (2, 3), (6, 7)),
        "iota": ((0, 4), (2, 6), (1, 5), (3, 7)),
        "named": ((0, 2, 4, 6), (1, 3, 5, 7)),
        "pairs": ((1, 0), (3, 2), (5, 4), (7, 6)),
        "every": (),
        "reduced": ((0, 1, 2, 3), (4, 5, 6, 7))}


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("saved", "again"), [(False, 128), (True, 0)], ids=["recomputed", "saved"])
def test_a_modules_weight_gathers_are_its_arguments_in_its_forward_and_its_backward(saved, again):
    """A product of a weight split over two devices and gathered whole per device, its loss and gradients
    taken under a remat: the weight's whole 128 bytes gathered in the forward, and gathered again in the
    backward where its remat recomputes the gathered copy for the input's gradient, never where the remat
    saves it; the gather of an activation beside it counts in neither (`weight_gathers`)."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.telemetry.instrumentation import entry_weights, weight_gathers

    mesh = jax.make_mesh((2,), ("fsdp",), devices=jax.devices()[:2])
    rows = P("fsdp", None)
    weight = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=NamedSharding(mesh, rows))
    inputs = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, rows))

    def local(weight, inputs):
        whole = checkpoint_name(jax.lax.all_gather(weight, "fsdp", axis=0, tiled=True), "whole")
        return jnp.sum(jax.lax.all_gather(inputs @ whole, "fsdp", axis=0, tiled=True))

    policy = (jax.checkpoint_policies.save_only_these_names("whole") if saved
              else jax.checkpoint_policies.nothing_saveable)
    # The gathered sum is the same on every device, which shard_map cannot infer of an all_gather.
    layer = jax.checkpoint(jax.shard_map(local, mesh=mesh, in_specs=(rows, rows), out_specs=P(),
                                         check_vma=False), policy=policy)
    # The loss beside its gradients, as a step's is: its forward runs, not only the recompute a remat runs.
    compiled = jax.jit(jax.value_and_grad(layer, argnums=(0, 1))).trace(weight, inputs).lower().compile()
    assert weight_gathers(compiled, entry_weights(compiled, [True, False])) == {
        "forward": 128, "backward": again, "unknown": 0}


@pytest.mark.mesh(devices=2)
def test_a_gather_of_a_batchs_input_counts_in_no_weights_gathers():
    """A step's arguments a weight, an input it gathers whole before its product, and an argument it never
    reads (JAX prunes it, the entry's parameters numbered past it), its loss and gradients taken under a remat
    that saves nothing: the weight's 128 bytes gathered in its forward and again in its backward's
    recompute; the input's gathers, of an argument as directly as the weight's, are a batch's and count in
    neither (train 1581's F1: every argument was read as a weight). Read with the arguments' origins
    unknown, the weight's gathers are unread, never none."""
    from dew.telemetry.instrumentation import entry_weights, weight_gathers

    mesh = jax.make_mesh((2,), ("fsdp",), devices=jax.devices()[:2])
    rows = P("fsdp", None)
    unread = jax.ShapeDtypeStruct((3,), jnp.float32, sharding=NamedSharding(mesh, P()))
    weight = jax.ShapeDtypeStruct((8, 4), jnp.float32, sharding=NamedSharding(mesh, rows))
    inputs = jax.ShapeDtypeStruct((4, 8), jnp.float32, sharding=NamedSharding(mesh, rows))

    def local(weight, inputs):
        whole = jax.lax.all_gather(weight, "fsdp", axis=0, tiled=True)
        return jnp.sum(jax.lax.all_gather(inputs, "fsdp", axis=0, tiled=True) @ whole)

    layer = jax.checkpoint(jax.shard_map(local, mesh=mesh, in_specs=(rows, rows), out_specs=P(),
                                         check_vma=False), policy=jax.checkpoint_policies.nothing_saveable)

    def step(unread, weight, inputs):
        del unread
        return jax.value_and_grad(layer, argnums=(0, 1))(weight, inputs)

    compiled = jax.jit(step).trace(unread, weight, inputs).lower().compile()
    assert weight_gathers(compiled, entry_weights(compiled, [False, True, False])) == {
        "forward": 128, "backward": 128, "unknown": 0}
    unknown = weight_gathers(compiled, entry_weights(compiled, [None, None, None]))
    assert unknown is not None and unknown["forward"] == unknown["backward"] == 0 < unknown["unknown"]


GATHERS = """HloModule step

%wrapped (p: f32[4,8]) -> f32[8,8] {
  %p = f32[4,8]{1,0} parameter(0)
  ROOT %gathered = f32[8,8]{1,0} all-gather(%p), channel_id=1, replica_groups={{0,1}}, dimensions={0}, \
use_global_device_ids=true
}

%fused (q: f32[4,8]) -> f32[8,8] {
  %q = f32[4,8]{1,0} parameter(0)
  ROOT %gathered.1 = f32[8,8]{1,0} all-gather(%q), channel_id=2, replica_groups={{0,1}}, dimensions={0}, \
use_global_device_ids=true, metadata={op_name="jit(step)/transpose(jvp(layer))/all_gather"}
}

ENTRY %main (w0: f32[4,8], w1: f32[4,8], bank: f32[3,4,8], index: s32[], w2: f32[4,8]) -> f32[] {
  %w0 = f32[4,8]{1,0} parameter(0)
  %w1 = f32[4,8]{1,0} parameter(1)
  %bank = f32[3,4,8]{2,1,0} parameter(2)
  %index = s32[] parameter(3)
  %w2 = f32[4,8]{1,0} parameter(4)
  %start = ((f32[4,8]{1,0}), f32[8,8]{1,0}, s32[]) async-start(%w0), calls=%wrapped, \
metadata={op_name="jit(step)/jvp(layer)/all_gather"}
  %done = f32[8,8]{1,0} async-done(%start)
  %zero = s32[] constant(0)
  %slice = f32[1,4,8]{2,1,0} dynamic-slice(%bank, %index, %zero, %zero), dynamic_slice_sizes={1,4,8}
  %member = f32[4,8]{1,0} reshape(%slice)
  %combined = (f32[8,8]{1,0}, f32[8,8]{1,0}) all-gather(%w1, %member), channel_id=3, replica_groups={{0,1}}, \
dimensions={0}, use_global_device_ids=true, metadata={op_name="jit(step)/jvp(layer)/all_gather"}
  %first = f32[8,8]{1,0} get-tuple-element(%combined), index=0, \
metadata={op_name="jit(step)/transpose(jvp(layer))/all_gather"}
  %second = f32[8,8]{1,0} get-tuple-element(%combined), index=1
  %viewed = f32[4,8]{1,0} bitcast(%w2)
  %fusion = f32[8,8]{1,0} fusion(%viewed), kind=kCustom, calls=%fused
  %activation = f32[4,8]{1,0} add(%w0, %w1)
  %other = f32[8,8]{1,0} all-gather(%activation), channel_id=4, replica_groups={{0,1}}, dimensions={0}, \
use_global_device_ids=true
  ROOT %out = f32[] constant(0)
}
"""
"""A step's module gathering each of five weights' 128-byte shards whole, 256 bytes each: one through XLA's
generic async wrapping of its gather, in its forward; two combined into one gather, the first's element
named in the backward, the second (a bank's member, a dynamic slice of it) in neither; one in a fusion that
gathers, in its backward; and an activation's sum of two of them, which no weight gathers."""


def test_a_modules_weight_gathers_are_read_through_async_combined_and_fused_gathers():
    """`weight_gathers` reads a weight's gather wherever XLA puts it: wrapped in a generic async op, combined
    with another's into one variadic gather, each by its own tuple element's phase and in neither where its
    element says none, and inside a fusion through the fusion's parameters; a bank's member through its
    dynamic slice; never an activation's (`GATHERS`)."""
    from dew.telemetry.instrumentation import weight_gathers

    # Its weights the entry's parameters 0, 1, 2 and 4; its index (3) none.
    weights = {0: True, 1: True, 2: True, 3: False, 4: True}
    assert weight_gathers(GATHERS, lambda number, element: weights.get(number)) == {
        "forward": 256, "backward": 512, "unknown": 256}
