"""Mosaic attention's launches at pinned tiles: a column split, a rewalk and a shared key stream each compute
what the plain walk does, a refused config steps down, and a packed step states its launches' cost to XLA."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, lowers
from kernel_compile import lowered_for
from test_attention_mosaic import WGMMA, _pinned, _sd

from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels.templates import assembled, attention as template, attention_mosaic, refusals
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.numerics import Numerics

pytestmark = pytest.mark.kernel


def _bound_forward(q, k, spans, *, kept=template.Kept.NONE, natural=attention_mosaic.NATURAL, **kw):
    return attention_mosaic.bind_forward(q, k, k, spans, None, scale=None, natural=natural, residuals=kept,
                                          in_key=False, **kw)


def test_a_column_split_forward_applies_an_output_hook_that_reads_a_whole_row():
    """A B200's forward split into two launches of 64 value columns under an output hook that reads the whole
    row (a mean over its 128 columns): the hook waits for both launches, so the output is on par with the
    reference's from float64 (check 1), where a launch applying it to its own columns takes half a row's
    mean."""
    from reference_error import assert_as_exact

    spans = template.spans(256, 256, 1, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family="tcgen05.chunks", columns=64)
    hooks = template.Hooks(
        score=Hook(lambda s, q_pos, k_pos: s + (k_pos - q_pos).astype(s.dtype) * 0.01, ()),
        output=Hook(lambda out: jnp.tanh(out - jnp.mean(out, axis=-1, keepdims=True)), ()))

    def draw(seed):
        rng = np.random.default_rng([0x18772, seed])
        return tuple(jnp.asarray(rng.normal(size=(1, 256, heads, 128)) * 0.5, jnp.bfloat16)
                     for heads in (8, 2, 2))

    def split(q, k, v):
        with generation.assumed("sm100", interpreted=True), _pinned(tiles):
            return attention_mosaic.forward(q, k, v, spans, hooks=hooks, natural=False, accurate=False,
                                            interpret=True)

    assert_as_exact(jax.jit(split), jax.jit(lambda q, k, v: template.reference(q, k, v, spans, hooks)), draw,
                    "a column-split forward under a whole row's output hook", seeds=8)


@COMPILES_ON_CPU
@pytest.mark.parametrize("approximate", [True, False], ids=["a tanh after the split", "a tanh in the score"])
@pytest.mark.parametrize("target", [pytest.param(chip, marks=lowers(chip)) for chip in ("sm100", "sm103")])
def test_a_hooks_transcendental_in_a_split_walk_runs_exactly_and_spills_none(target, approximate):
    """The column-split forward under the fast forms, compiled for a Blackwell: two launches, none spilling,
    whose own exponentials the hardware approximates, but in no launch that runs a transcendental of the
    caller's hook: a score's tanh is computed exactly, and one after the split runs in neither launch."""
    ramp = Hook(lambda s, q_pos, k_pos: s + (k_pos - q_pos).astype(s.dtype) * 0.01, ())
    hooks = (template.Hooks(score=Hook(lambda s, q_pos, k_pos: jnp.tanh(s), ())) if not approximate else
             template.Hooks(score=ramp, output=Hook(
                 lambda out: jnp.tanh(out - jnp.mean(out, axis=-1, keepdims=True)), ())))
    operands = [_sd(1, 256, heads, 128) for heads in (8, 2, 2)]
    spans = template.spans(256, 256, 1, causal=True)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family="tcgen05.chunks", columns=64)

    def split(q, k, v):
        return attention_mosaic.forward(q, k, v, spans, hooks=hooks, natural=False, accurate=False)

    with generation.assumed(target), _pinned(tiles), refusals.scope():
        kernels = [equation for equation in programs.equations(jax.make_jaxpr(split)(*operands).jaxpr)
                   if equation.primitive in programs.NATIVE_KERNELS]
        binaries = assembled.binaries(lowered_for(split, tuple(operands), target).compile())
    assert [kernel.params["compiler_params"].approx_math for kernel in kernels] == [approximate] * 2, kernels
    assert binaries and not any(binary.spills or binary.frame for binary in binaries), binaries


@INTERPRETS
@pytest.mark.parametrize("kept", list(template.Kept))
def test_a_rewalk_on_fewer_consumers_reads_the_last_query_and_its_own_keys(kept):
    """Row 129 in a third consumer's tile reads its own keys when rewalking on two consumers."""
    queries, keys = 129, 193
    q = jnp.zeros((1, queries, 4, 64), jnp.bfloat16).at[:, -1, :, 0].set(2**20)
    k = jnp.zeros((1, keys, 2, 64), q.dtype).at[..., 0].set(1).at[:, -1, :, 0].set(2)
    heads = jnp.asarray([1, 2], q.dtype)[:, None]
    v = jnp.broadcast_to(heads, k.shape).at[:, 64:].multiply(8).at[:, -1].set(-4 * heads)
    qids = jnp.ones((1, queries), jnp.int32).at[:, -1].set(2)
    kids = jnp.ones((1, keys), jnp.int32).at[:, 64:].set(2)
    spans = template.KeySpans(jnp.zeros_like(qids), jnp.full_like(qids, keys), qids, kids, keys)
    tiles = attention_mosaic.Tiles(64, 64, 2, 3, family=WGMMA, relaunch_k=64, relaunch_consumers=2)
    with generation.assumed("sm90", interpreted=True), _pinned(tiles):
        attended = attention_mosaic.forward(q, k, v, spans, residuals=kept, interpret=True)
    out = attended if kept is template.Kept.NONE else attended[0]
    expected = jnp.broadcast_to(jnp.repeat(heads, 2, axis=0), q.shape).at[:, -1].multiply(-4)
    np.testing.assert_array_equal(out, expected)
    if kept is not template.Kept.NONE:
        _, maximum, total, anchors, split = attended
        assert maximum.shape == total.shape == anchors.shape == (1, 4, queries)
        assert isinstance(split, template.Split) and split.others.shape == (1, 4, queries, 64)
        np.testing.assert_array_equal(total[0, :, -1], 1)


@INTERPRETS
def test_sm80_two_consumer_shared_forward_matches_single_consumer():
    """sm80 two-consumer shared-KV `64x64 s1` d256 forward matches single-consumer bit-for-bit."""
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(19), 3)
    q = (jax.random.normal(kq, (1, 128, 2, 256)) * 0.2).astype(jnp.bfloat16)
    k = (jax.random.normal(kk, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    v = (jax.random.normal(kv, (1, 128, 1, 256)) * 0.2).astype(jnp.bfloat16)
    sp = template.spans(128, 128, 1, causal=True)
    with generation.assumed("sm80", interpreted=True):
        with _pinned(attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")):
            o1 = attention_mosaic.forward(q, k, v, sp, interpret=True)
            r1 = attention_mosaic.forward(q, k, v, sp, residuals=template.Kept.SPLIT, interpret=True)
        with _pinned(attention_mosaic.Tiles(64, 64, 1, 2, family="mma.sync")):
            o2 = attention_mosaic.forward(q, k, v, sp, interpret=True)
            r2 = attention_mosaic.forward(q, k, v, sp, residuals=template.Kept.SPLIT, interpret=True)
    np.testing.assert_array_equal(o2, o1)
    for a, b in zip(r2[:3], r1[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    s1, s2 = r1[4], r2[4]
    assert isinstance(s1, template.Split) and isinstance(s2, template.Split)
    np.testing.assert_array_equal(s2.others, s1.others)


def test_a_blackwell_training_forward_a_compile_refuses_steps_down_to_a_priced_offer():
    """A B200's training forward (32 heads over 8 at width 64, causal, its residuals kept for the backward)
    whose walk a compile refuses twice (its kernel spilling, `refusals.refuse_launch`): its derivation steps
    down to another legal walk each time."""

    q, k = _sd(1, 4096, 32, 64), _sd(1, 4096, 8, 64)
    with generation.assumed("sm100"):
        op, ba = attention_mosaic.bind_forward(q, k, k, template.spans(4096, 4096, 1, causal=True), None,
                                               scale=None, natural=attention_mosaic.NATURAL,
                                               residuals=template.Kept.SPLIT, scaled=False, in_key=False)
        first = taken = op.remaining(ba)
        assert isinstance(first, attention_mosaic.Tiles), first
        # The derivation's offer as it launches (its mode resolved) is what a compile refuses.
        for _ in range(2):
            refusals.refuse_launch(op, ba, taken, {"attention_forward"})
            taken = op.remaining(ba)
        assert isinstance(taken, attention_mosaic.Tiles), taken
        assert op.legal(ba, taken, generation.gpu_target()), taken
    assert taken.main_walk() != first.main_walk(), taken


@COMPILES_ON_CPU
@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_document_packed_calls_launches_each_state_xla_their_walks_dense_cost(forms):
    """An H100's document-packed grouped training step (spans: its walked tiles are its documents', which
    price no launch, `attention_mosaic_program.walks`) states XLA's cost analysis a cost on each of its
    launches: every tile of its walk dense, each logit an exponential and the products the launch computes
    (the backward's recomputed scores and cotangents among them, an accurate split's dQ and dK in each part
    of their cotangents and its dQ's keyed sums beside them, row 16835), every array it moves once (the
    gradients the fused backward adds into its operands' buffers included); and declares that estimate no
    count of its work to Dew's FLOP count (`instrumentation.UNSIZED`)."""
    from dew.nn.attention import scaled_dot_product_attention
    from dew.nn.kernels.templates import attention_algebra
    from dew.telemetry.instrumentation import UNSIZED

    documents = jnp.repeat(jnp.asarray([[1, 2]], jnp.int32), 512, axis=1)

    def loss(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, segment_ids=documents,
                                            implementation="template").astype(jnp.float32).sum()

    q, kv = _sd(1, 1024, 4, 64), _sd(1, 1024, 2, 64)
    with generation.assumed("sm90"), generation.run_precision(Numerics(forms=forms)):
        traced = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2)))(q, kv, kv)
        # The parts the kernels' cotangents are issued in (`formed_parts`, the products they call).
        parts = len(tuple(attention_algebra.formed_parts(jnp.zeros((8, 8), jnp.float32), jnp.bfloat16,
                                                         accurate=forms == "accurate")))
    launches = {}
    for equation in programs.equations(traced.jaxpr):
        if equation.primitive in programs.NATIVE_KERNELS:
            meshes = equation.params.get("meshes") or (None,)
            name = getattr(meshes[0], "kernel_name", None) or equation.params.get("name")
            launches[str(name)] = (equation.params.get("cost_estimate"),
                                   (equation.ctx.xla_metadata or {}).get(UNSIZED))
    logits = 1024 * 1024 * 4
    # Queries, keys, values and the output's cotangent in bf16, beside the fp32 gradients each launch writes.
    read = 2 * (2 * q.size + 2 * kv.size)
    # Each backward launch's least columns a logit (its scores' and dP's, then the products it adds) and the
    # gradients it writes.
    least = {"attention_dkv_fused": (3 * 64 + 2 * 64, q.size + 2 * kv.size),
             "attention_dq": (64 + 64 + 64 * (parts + 1), q.size),
             "attention_dkv": (64 + 64 + 64 * parts + 64, 2 * kv.size)}
    backwards = {name.split("__")[0]: estimate for name, (estimate, _) in launches.items()
                 if "attention_d" in name}
    assert set(backwards) == ({"attention_dq", "attention_dkv"} if forms == "accurate"
                              else {"attention_dkv_fused"}), launches
    # The fast form's forward one walk; the accurate form's anchored walk and rescues are their own rows'.
    stated = {name: each for name, each in launches.items() if forms == "fast" or "attention_d" in name}
    assert all(estimate is not None and estimate.transcendentals >= logits and unsized == "1"
               for estimate, unsized in stated.values()), stated
    forwards = [estimate for name, (estimate, _) in stated.items() if "forward" in name]
    assert forms == "accurate" or forwards, launches
    assert all(estimate.flops >= 2 * logits * (64 + 64) for estimate in forwards), forwards
    for kernel, estimate in backwards.items():
        columns, written = least[kernel]
        assert (estimate.flops >= 2 * logits * columns
                and estimate.bytes_accessed >= read + 4 * written), (kernel, estimate)
