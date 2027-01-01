"""The fused gated MLP (`dew.nn.gated_mlp`): its products, and its selector's call site in `GatedMLP`."""


import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, generations, on_the_host, runs as on_generation
from reference_error import assert_as_exact, with_gradients

from dew.nn import activations
from dew.nn.backbones.decoder_block import NormSpec
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.gated_mlp import fused_products
from dew.nn.kernels import fused_gemm, generation

ROWS, FEATURES, HIDDEN = 136, 128, 256
"""Rows no tile divides, the features a gated MLP reads and writes, its hidden width."""


def _draw(seed, dtype=jnp.bfloat16):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(ROWS, FEATURES)), dtype),
            jnp.asarray(rng.normal(size=(FEATURES, HIDDEN)) / np.sqrt(FEATURES), dtype),
            jnp.asarray(rng.normal(size=(FEATURES, HIDDEN)) / np.sqrt(FEATURES), dtype),
            jnp.asarray(rng.normal(size=(HIDDEN, FEATURES)) / np.sqrt(HIDDEN), dtype),
            jnp.asarray(rng.normal(size=(ROWS, FEATURES)), dtype))


SEEDS = 8
SITU = activations.Situ(0.25, 0.5)
"""A SiTU whose caps the projections drawn here reach."""


def _apart(activation, limit, *, truth: bool = False):
    """The gated MLP's three products apart, as `GatedMLP` runs them: each projection one dot rounded once,
    the gated product's rounded arithmetic (`activations.gated_product`, clamped by `limit`), the down
    projection; as `truth`, in float64 with nothing rounded."""
    product = activations.gated_product(activation, implementation="xla")

    def run(x, gate, up, down):
        if truth:
            x, gate, up, down = (each.astype(jnp.float64) for each in (x, gate, up, down))
        g, u = activations.swiglu_clamped(x @ gate, x @ up, limit)
        hidden = product(g, u)
        return hidden @ down

    return run


@COMPILES_ON_CPU
def test_a_scanned_block_saves_the_output_projection_with_its_rms_statistic():
    from kernel_compile import lowered_for

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.lowered import kernel_launches

    depth, tokens, layers = 12352, 4096, 2
    model = CausalTransformer(vocab_size=1024, num_layers=layers, emb_features=depth, mlp_features=4096,
                              num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                              dtype=jnp.bfloat16, sandwich_norms=True, remat=REMAT_POLICIES["save_out_proj"])
    ids = jax.ShapeDtypeStruct((1, tokens), jnp.int32)

    def loss(params, x):
        return jnp.asarray(model.apply(params, x, train=True, method=model.hidden_states), jnp.float32).sum()

    # Rime's attention named, as a host whose cuDNN plans with no device alone lowers a B300's default.
    with (generation.chosen(layer_scan="scanned", attention="rime"),
          jax.default_matmul_precision("tensorfloat32")):
        params = jax.eval_shape(model.init, jax.random.key(0), ids)
        lowered = lowered_for(jax.value_and_grad(loss), (params, ids), "sm103")
    products = kernel_launches(lowered)

    def projections(width):
        return sum(count for call, count in products
                   if (((1, width, depth), "bf16") in call.signature[0]
                       or ((width, depth), "bf16") in call.signature[0])
                   and ((depth // fused_gemm.SUMMED.divisor, tokens), "f32") in call.signature[1])

    assert projections(2048) == layers
    assert projections(4096) == 2 * layers


@COMPILES_ON_CPU
@pytest.mark.parametrize(("depth", "emitted", "bias"), [(2048, 2, False), (6656, 2, False),
                                                         (12352, 2, False), (12352, 2, True)])
def test_sandwich_rms_statistics_are_stored_by_both_output_projections(depth, emitted, bias):
    from flax import linen as nn
    from kernel_compile import lowered_for

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.mlp import GatedMLP
    from dew.telemetry import hlo

    hidden, tokens = 4096, 4096
    model = CausalTransformer(vocab_size=1024, num_layers=1, emb_features=depth, mlp_features=hidden,
                              num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                              dtype=jnp.bfloat16, sandwich_norms=True, o_proj_bias=bias, mlp_bias=bias)
    block, = model.counted_blocks()
    x = jax.ShapeDtypeStruct((1, tokens, depth), jnp.bfloat16)
    params = jax.eval_shape(block.init, jax.random.key(0), x)

    def train(params, x, dy):
        y, pull = jax.vjp(lambda p, rows: block.apply(p, rows, train=True), params, x)
        return y, pull(dy)

    # Rime's attention named, as a host whose cuDNN plans with no device alone lowers a B300's default.
    with jax.default_matmul_precision("tensorfloat32"), generation.chosen(attention="rime"):
        lowered = lowered_for(train, (params, x, x), "sm103")
        compiled = lowered.compile()
    # The ordinary norms read each input once. For a wide masked row that
    # they must replay, both projections' partial sums reach the norm and
    # only the two pre-norms still reduce full residual rows.
    blocks = (depth // fused_gemm.SUMMED.divisor, tokens)
    module, = hlo.compiled_modules(compiled)
    partials = [op for op in hlo.instructions(module) if op.entry and op.opcode == "get-tuple-element"
                and tuple(op.proto.shape.dimensions) == blocks]
    assert len(partials) == emitted
    assert sum(count for call, count in kernel_launches(lowered)
               if ((tokens, depth), "bf16") in call.signature[0]
               and ((tokens,), "f32") not in call.signature[0]
               and ((tokens,), "f32") in call.signature[1]) == 4 - emitted
    if depth == 2048 and not bias:
        import gemm_matrix

        with generation.chosen(attention="rime"):
            gemm_matrix.assert_compiled_stored_squares_feed_reduction("sm100", "float16")

    # A custom projection owns its call even when the following norm can
    # consume statistics. Its implementation need not expose Dense fields.
    def wrapped(width, *, name, **kwargs):
        return nn.Sequential([nn.Dense(width), jnp.negative], name=name)

    layer = GatedMLP(hidden_features=16, out_features=8, activation=jax.nn.relu, linear=wrapped)
    values = jnp.arange(24, dtype=jnp.float32).reshape(3, 8)
    variables = layer.init(jax.random.key(5), values)
    np.testing.assert_array_equal(layer.apply(variables, values, _squares=_read_for(values)),
                                  layer.apply(variables, values))


def _read_for(x, **options):
    from dew.nn.norms import RMSNorm

    norm = RMSNorm(**options)
    return norm.apply({"params": {"scale": jnp.ones(x.shape[-1], jnp.float32)}}, x, method=norm.square_read)


@pytest.mark.parametrize(("implementation", "depth", "choices", "gpu", "expected"), [
    ("auto", 12352, {"gemm_epilogue": "xla"}, "sm103", False),
    ("pallas", 12352, {}, "sm103", False),
    ("xla", 12352, {"gemm_epilogue": "fused"}, "sm103", "refused"),
    ("rime", 2056, {"gemm_epilogue": "fused"}, "sm103", "refused"),
    ("rime", 2048, {"gemm_epilogue": "fused"}, "sm103", True),
    ("auto", 2048, {"gemm_epilogue": "fused"}, "sm103", True),
    ("auto", 2048, {"gemm_epilogue": "fused", "grouped_matmul": "xla"}, "sm103", "refused"),
    ("auto", 2048, {"gemm_epilogue": "fused"}, "sm90", "refused"),
    ("rime", 2048, {"gemm_epilogue": "fused"}, None, ["rime_target", "capability"]),
])
def test_sandwich_statistics_respect_both_the_epilogue_and_the_norm_choice(
        implementation, depth, choices, gpu, expected):
    """A projection stores its rows' squares for the norm after it where its epilogue and the norm take them;
    an epilogue named fused that does not apply is refused by its selector, never dropped: a norm reading no
    supplied total, an output no whole summed blocks wide, an explicit portable product, an H100's Rime GEMM,
    which sums no epilogue output, or a CPU, where a norm asked onto Rime falls back to XLA for want of a GPU
    and the epilogue's refusals say so."""
    from dew.nn.kernels.projections import squared_product
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.norms import Squared

    rows = jax.ShapeDtypeStruct((4096, 2048), jnp.bfloat16)

    def project(x, matrix, residual):
        request = _read_for(residual, implementation=implementation)
        if request is None:
            return None
        return squared_product(x, matrix, None, request, precision=None)

    matrix = jax.ShapeDtypeStruct((rows.shape[1], depth), rows.dtype)
    residual = rows.update(shape=(rows.shape[0], depth))
    with (generation.assumed(gpu) if gpu else on_the_host(), jax.default_matmul_precision("tensorfloat32"),
          generation.chosen(**choices)):
        if expected == "refused" or isinstance(expected, list):
            with pytest.raises(KernelRefused) as refused:
                jax.eval_shape(project, rows, matrix, residual)
            assert expected == "refused" or [each.code for each in refused.value.refusals] == expected
            return
        result = jax.eval_shape(project, rows, matrix, residual)
    assert isinstance(result, Squared) == expected


@COMPILES_ON_CPU
@pytest.mark.parametrize("stated", ["assumed", "mesh"])
def test_a_refusals_later_reasons_are_the_refused_calls_wherever_they_are_read(stated):
    """An epilogue named fused over a width no whole summed blocks fill is refused at its first need; the
    needs after it, the norm's own launch and the product's, are asked as the refusal is read. Read once the
    call's scopes have closed and another norm kernel stands, on another GPU or none, they answer as they do
    within the call's, whose GPU is one assumed or its mesh's alone."""
    from dew.nn.kernels.projections import squared_product
    from dew.nn.kernels.selection import KernelRefused

    rows, matrix = (jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in ((4096, 2048), (2048, 2064)))
    residual = rows.update(shape=(4096, 2064))

    def project(x, matrix, residual):
        return squared_product(x, matrix, None, _read_for(residual), precision=None)

    mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm103", 1)), ("data",))
    target = generation.assumed("sm103") if stated == "assumed" else jax.set_mesh(mesh)
    with (target, jax.default_matmul_precision("tensorfloat32"),
          generation.chosen(gemm_epilogue="fused")):
        with pytest.raises(KernelRefused) as within:
            jax.eval_shape(project, rows, matrix, residual)
        reasons = within.value.refusals
        with pytest.raises(KernelRefused) as after:
            jax.eval_shape(project, rows, matrix, residual)
    with (generation.assumed("sm80" if stated == "assumed" else None),
          generation.chosen(rms_norm="xla")):
        assert after.value.refusals == reasons
    assert reasons[0].code == "columns"


def _output_norms_skipped(next_fun, args, kwargs, context):
    """A Flax interceptor (`nn.intercept_methods`) returning each output norm's rows as it takes them, so the
    norms create and read no scale."""
    from dew.nn.norms import NormSite

    if context.method_name == "__call__" and context.module.name in (NormSite.ATTENTION_OUTPUT,
                                                                       NormSite.MLP_OUTPUT):
        return args[0]
    return next_fun(*args, **kwargs)


def _sandwich_mixer(kind: str) -> dict:
    """The decoder fields that make a sandwich block's one layer a `kind` mixer's (a case's `mixer_kind`)."""
    from dew.nn.kda import KimiDeltaAttentionMixer
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.nn.mixers.lightning import LightningAttentionMixer
    from dew.nn.mixers.mamba import MambaMixer
    from dew.nn.mixers.mamba2 import Mamba2Mixer
    from dew.nn.mixers.mamba3 import Mamba3Mixer
    from dew.nn.mixers.short_conv import ShortConvMixer
    from dew.nn.mla import MLAMixer

    mixers = {
        "gdn": GatedDeltaNetMixer(linear_num_key_heads=8, linear_num_value_heads=16,
                                  linear_key_head_dim=128, linear_value_head_dim=128),
        "kda": KimiDeltaAttentionMixer(linear_num_heads=16, linear_head_dim=128),
        "mla": MLAMixer(q_lora_rank=256, kv_lora_rank=256, qk_nope_head_dim=64,
                        qk_rope_head_dim=64, v_head_dim=128),
        "mamba": MambaMixer(intermediate_size=2048, state_size=16, time_step_rank=64, conv_kernel=4),
        "mamba2": Mamba2Mixer(num_heads=32, head_dim=64, state_size=64, n_groups=1, chunk_size=64),
        "mamba3": Mamba3Mixer(expand=1, head_dim=64, state_size=64, n_groups=1, chunk_size=64),
        "short_conv": ShortConvMixer(conv_L_cache=4),
        "lightning": LightningAttentionMixer(num_hidden_layers=2),
    }
    return {"kinds": {kind: LayerKind(mixer=mixers[kind])}, "layer_types": (kind,)}


@pytest.mark.parametrize(("gpu", "named", "around", "fields", "expected"), [
    ("sm103", {"gemm_epilogue": "fused"}, None, {}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "gdn"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "kda"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "mla"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "mamba"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "mamba2"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "mamba3"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "short_conv"}, "stored"),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mixer_kind": "lightning"}, "stored"),
    ("sm90", {"gemm_epilogue": "fused"}, None, {}, ["rime_plan"]),
    ("sm103", {"gemm_epilogue": "fused", "grouped_matmul": "xla"}, None, {}, ["stage"]),
    ("sm103", {"gemm_epilogue": "fused"}, "captured", {}, ["observed"]),
    ("sm103", {"gemm_epilogue": "fused"}, "intercepted", {}, ["observed"]),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"dtype": jnp.float32}, ["narrow"]),
    ("sm103", {"gemm_epilogue": "fused"}, "fp8 mlp", {}, ["recipe"]),
    ("sm103", {"gemm_epilogue": "fused", "grouped_matmul": "xla", "rms_norm": "xla"}, None,
     {"emb_features": 2064}, ["stage", "columns", "consumer"]),
    (None, {"gemm_epilogue": "fused", "rms_norm": "rime"}, None,
     {"emb_features": 2064, "pre_norms": False, "qk_norm": False}, ["columns", "rime_target", "capability"]),
    (None, {"rms_norm": "rime"}, None, {"pre_norms": False, "qk_norm": False},
     ["rime_target", "rime_target"]),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"norm_type": "layer"}, ["consumer"]),
    ("sm103", {"gemm_epilogue": "fused", "grouped_matmul": "xla"}, None, {"norm_type": "layer"},
     ["stage", "consumer"]),
    ("sm103", {"gemm_epilogue": "fused"}, None,
     {"norms": {"mlp_output_norm": NormSpec(groups=2)}}, ["consumer"]),
    ("sm103", {"gemm_epilogue": "fused"}, None, {"mlp_multipliers": (1.0, 0.5)}, ["producer"]),
    ("sm103", {"gemm_epilogue": "fused"}, None,
     {"kinds": {"full_attention": LayerKind(mixer_conv=4)}, "norm_type": "layer"}, ["producer", "consumer"]),
    ("sm103", {}, "captured", {}, "apart"),
    ("sm103", {}, "intercepted", {}, "apart"),
    ("sm103", {}, "fp8 mlp", {}, "chained"),
])
def test_a_sandwich_decoders_named_fused_epilogue_stores_its_squares_or_is_refused(
        gpu, named, around, fields, expected):
    """A bf16 sandwich decoder block's training step under a block's kernels (`dew.kernels.Kernels`) naming
    the stored epilogue fused: Blackwell's launches store both output projections' squares; an H100's, whose
    Rime GEMM sums no epilogue output, an explicit portable product, a capture of the block's intermediates or
    an interceptor of its output norms, which must read the projections' original rows, a float32 block,
    whose projections no one GEMM stands in for, and a blockwise FP8 recipe of the MLP's, whose chain stores
    no consumer, refuse it. So does a block whose output norm takes no sum of squares, a layer norm or one
    over groups, or reads no projection's own rows, scaled past it or convolved. Every refusal of the call is
    readable (`KernelRefused.refusals`), the norms never run apart silently: a width no whole summed blocks
    fill and a norm named onto XLA beside a portable product, and on a CPU the refusals of the norm and of
    the product, each named onto Rime, beside the width's. Unnamed, the epilogue leaves a norm named onto a
    kernel that refuses it to raise its own refusal; a captured or intercepted block keeps its original rows,
    its norms apart, an intercepted norm's scale never created nor read; an FP8 MLP keeps its recipe's one
    chain."""
    from flax import linen as nn

    from dew import kernels
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.derivative_kinds import Surrogate
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.norms import NormSite
    from dew.nn.numerics import LowPrecision, Numerics
    from dew.nn.programs import equations

    depth, tokens = 2048, 4096
    overrides = dict(fields)
    if (mixer_kind := overrides.pop("mixer_kind", None)) is not None:
        overrides.update(_sandwich_mixer(mixer_kind))
    model = CausalTransformer(vocab_size=1024, num_layers=1, emb_features=depth, mlp_features=4096,
                              num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                              dtype=jnp.bfloat16, sandwich_norms=True).clone(**overrides)
    block, = model.counted_blocks()
    x = jax.ShapeDtypeStruct((1, tokens, model.emb_features), model.dtype)
    layer_inputs = None
    if mixer_kind == "lightning":
        from dew.nn.inputs import LayerInputs

        layer_inputs = LayerInputs(depth=jnp.zeros((1, tokens), jnp.int32))

    def around_block():
        if around == "intercepted":
            return nn.intercept_methods(_output_norms_skipped)
        if around == "fp8 mlp":
            return generation.run_precision(Numerics(low_precision=LowPrecision(recipe="blockwise_fp8",
                                                                                roles=("mlp",))))
        return contextlib.nullcontext()

    with around_block():
        params = jax.eval_shape(block.init, jax.random.key(0), x, per_layer_input=layer_inputs)
    assert (NormSite.ATTENTION_OUTPUT in params["params"]) == (around != "intercepted")

    def applied(p, rows):
        if around == "captured":
            return block.apply(p, rows, train=True, per_layer_input=layer_inputs,
                               capture_intermediates=True, mutable=["intermediates"])[0]
        with around_block():
            return block.apply(p, rows, train=True, per_layer_input=layer_inputs)

    def train(params, x, dy):
        y, pull = jax.vjp(applied, params, x)
        return y, pull(dy)

    # A GPU's bf16 decoder names Rime's attention: a B300's default is cuDNN's (an fp32 one's is none of it).
    rime = {"attention": "rime"} if gpu is not None and "dtype" not in fields else {}
    with kernels.use(kernels.Kernels(**named, **rime)), jax.default_matmul_precision("tensorfloat32"):
        if isinstance(expected, list):
            target = generation.assumed(gpu) if gpu else on_the_host()
            with target, pytest.raises(KernelRefused) as refused:
                jax.eval_shape(train, params, x, x)
            assert refused.value.choice == next(iter(named))
            assert [refusal.code for refusal in refused.value.refusals] == expected, refused.value.refusals
            return
        if expected == "chained":
            with generation.assumed(gpu):
                graph = jax.make_jaxpr(applied)(params, x)
            assert len([eq for eq in equations(graph) if isinstance(eq.params.get("kind"), Surrogate)]) == 1
            return
        from kernel_compile import lowered_for

        lowered = lowered_for(train, (params, x, x), gpu)
    # Both output projections, the attention's of its heads' rows and the MLP's of its hidden rows, store
    # their squares' block sums beside their rows; or, apart, neither.
    summed = ((depth // fused_gemm.SUMMED.divisor, tokens), "f32")
    storing = {call.signature[0][0] for call, _ in kernel_launches(lowered) if summed in call.signature[1]}
    if expected == "apart":
        assert not storing, storing
        return
    assert {((tokens, 16 * 128), "bf16"), ((tokens, 4096), "bf16")} <= storing, storing
    if "mixer_kind" in fields:
        from dew.nn.kernels import assembled
        from dew.telemetry.instrumentation import declined_launches

        compiled = lowered.compile()
        assert not declined_launches(compiled), declined_launches(compiled)
        rime_bins = [bin_info for bin_info in assembled.binaries(compiled) if bin_info.kind == "rime"]
        assert rime_bins and all(bin_info.frame == 0 and bin_info.registers > 0 for bin_info in rime_bins), (
            rime_bins)


def test_sandwich_hybrid_row_sharded_epilogue_and_overridden_mla_output():
    """A 2-device FSDP row-sharded 2-layer `GatedDeltaNet` + `CausalSelfAttention` hybrid sandwich step
    on `sm103` stores fused output-projection squares on both layers with zero stack spills; a
    `MultiHeadLatentAttention` subclass overriding legacy `_output(self, attention, gating)` opts out of
    `writes_squares` and executes without unexpected keyword errors."""
    import functools

    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from kernel_compile import compiling_for
    from reference_error import assert_rows_near

    from dew import kernels
    from dew.distributed.placement import Layout
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import WritesSquares
    from dew.nn.kernels import assembled, refusals
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.nn.mla import MLAMixer, MultiHeadLatentAttention
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.telemetry.instrumentation import declined_launches
    from dew.training import MeshSpec

    # 1. 2x sm103 FSDP row-sharded (`fsdp=2`) 2-layer GDN + Attention hybrid sandwich step.
    depth, tokens = 2048, 4096
    mesh = MeshSpec(fsdp=2).build(compile_only_gpus("sm103", 2))
    layout = Layout(min_shard=1)
    gdn = GatedDeltaNetMixer(linear_num_key_heads=8, linear_num_value_heads=16,
                             linear_key_head_dim=128, linear_value_head_dim=128)
    hybrid = CausalTransformer(vocab_size=1024, num_layers=2, emb_features=depth, mlp_features=4096,
                               num_heads=16, num_kv_heads=4, head_dim=128, max_seq_len=tokens,
                               dtype=jnp.bfloat16, sandwich_norms=True,
                               kinds={"gdn": LayerKind(mixer=gdn)},
                               layer_types=("gdn", "full_attention"))
    ids = jax.ShapeDtypeStruct((2, tokens), jnp.int32)
    raw_vars = jax.eval_shape(hybrid.init, jax.random.key(0), ids)
    axes_table = boxed_axes(raw_vars)
    h_vars = nn.unbox(raw_vars)

    def hybrid_loss(params, tok):
        logits = hybrid.apply(params, tok, train=True)
        assert isinstance(logits, jax.Array)
        return jnp.sum(logits.astype(jnp.float32))

    with (compiling_for("sm103", mesh), jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES),
          placing(layout), boxed(axes_table),
          kernels.use(kernels.Kernels(gemm_epilogue="fused", attention="rime")),
          jax.default_matmul_precision("tensorfloat32"), refusals.scope()):
        placed_vars = jax.tree.map(
            lambda leaf, sharding: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding),
            h_vars, layout.shardings(mesh, raw_vars))
        placed_ids = jax.ShapeDtypeStruct(ids.shape, ids.dtype, sharding=NamedSharding(mesh, P("fsdp", None)))
        lowered = jax.jit(jax.value_and_grad(hybrid_loss)).trace(placed_vars, placed_ids).lower()
        compiled = lowered.compile()
    assert not declined_launches(compiled), declined_launches(compiled)
    summed = ((depth // fused_gemm.SUMMED.divisor, tokens), "f32")
    stored = [call.signature[0][0] for call, _ in kernel_launches(lowered) if summed in call.signature[1]]
    assert stored.count(((tokens, 16 * 128), "bf16")) >= 2 and stored.count(((tokens, 4096), "bf16")) >= 2, (
        stored)
    rime_bins = [bin_info for bin_info in assembled.binaries(compiled) if bin_info.kind == "rime"]
    assert rime_bins and all(bin_info.frame == 0 and bin_info.registers > 0 for bin_info in rime_bins), (
        rime_bins)

    # 2. Subclass overriding legacy `_output(self, attention, gating)` opts out without `TypeError`.
    class _ScaledMLA(MultiHeadLatentAttention):
        def _output(self, attention, gating):
            return 2.0 * super()._output(attention, gating)

    @dataclasses.dataclass(frozen=True)
    class _ScaledMLAMixer(MLAMixer):
        def build(self, ctx):
            factory = super().build(ctx)
            return functools.partial(_ScaledMLA, **factory.keywords)

    base_mla = MLAMixer(q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8,
                        v_head_dim=8)
    scaled_mla = _ScaledMLAMixer(q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8,
                                 v_head_dim=8)
    m_base = CausalTransformer(vocab_size=64, num_layers=1, emb_features=32, mlp_features=64,
                               num_heads=4, num_kv_heads=4, head_dim=16, max_seq_len=8,
                               dtype=jnp.bfloat16, sandwich_norms=True,
                               kinds={"mla": LayerKind(mixer=base_mla)}, layer_types=("mla",))
    m_scaled = m_base.clone(kinds={"mla": LayerKind(mixer=scaled_mla)})
    b_base, = m_base.counted_blocks()
    b_scaled, = m_scaled.counted_blocks()
    rng = np.random.default_rng(20922)
    x_s = jnp.asarray(rng.normal(size=(1, 8, 32)).astype(np.float32), jnp.bfloat16)
    v_s = nn.unbox(b_base.init(jax.random.key(1), x_s))
    def _writes(block):
        return isinstance(block.self_attn, WritesSquares) and block.self_attn.writes_squares

    assert b_base.apply(v_s, method=_writes)
    assert not b_scaled.apply(v_s, method=_writes)
    y_base = b_base.apply(v_s, x_s, method=lambda block, rows: block.self_attn(rows))
    y_scaled = b_scaled.apply(v_s, x_s, method=lambda block, rows: block.self_attn(rows))
    assert isinstance(y_base, jax.Array) and isinstance(y_scaled, jax.Array)
    assert_rows_near(np.asarray(y_scaled, np.float64).reshape(-1, 32),
                     np.asarray(2.0 * y_base, np.float64).reshape(-1, 32),
                     "overridden MLA _output observable", scaled=1e-5)
    # Full sandwich block executes cleanly without passing `squares` to legacy `_output`.
    out_block = b_scaled.apply(v_s, x_s, train=True)
    assert isinstance(out_block, jax.Array) and out_block.shape == x_s.shape


def test_the_gated_mlp_retains_the_named_down_input():
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import Residual, recomputing

    rows, gate, up, down, _ = _draw(0)
    name = Residual.GATED_PRODUCT

    def block(x, gate, up, down):
        with recomputing((), retained=(name,)):
            return fused_products(x, (gate, up, down), "swiglu")

    with generation.chosen(grouped_matmul="xla"):
        pinned = jax.checkpoint(block, policy=jax.checkpoint_policies.save_only_these_names(name))
        kept = saved_residuals(pinned, rows, gate, up, down)
    shapes = [aval.shape for aval, source in kept if isinstance(aval, ShapedArray) and str(name) in source]
    assert shapes == [(rows.shape[0], gate.shape[-1])]


@pytest.mark.parametrize("decoder_scope", [False, True], ids=["plain", "decoder-without-local-remat"])
def test_a_down_only_pull_keeps_named_projections_under_a_plain_checkpoint(decoder_scope):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import recomputing

    rows, gate, up, down, _ = _draw(0)
    names = ("first_projection", "second_projection", "output_projection")

    def block(rows, gate, up, down):
        frozen = tuple(map(jax.lax.stop_gradient, (rows, gate, up)))
        with recomputing(() if decoder_scope else None):
            return fused_products(frozen[0], (*frozen[1:], down), "swiglu", names=names)

    pinned = jax.checkpoint(block, policy=jax.checkpoint_policies.save_only_these_names(*names[:2]))
    with generation.chosen(grouped_matmul="xla"):
        kept = saved_residuals(pinned, rows, gate, up, down)
    for label in names[:2]:
        assert any(label in source and isinstance(aval, ShapedArray)
                   and aval.shape == (rows.shape[0], gate.shape[-1]) for aval, source in kept)


def _minimal_remat():
    """`minimal` remat's checkpoint policy, the residuals recomputed inside it and those it keeps."""
    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside

    policy = REMAT_POLICIES["minimal"]
    return policy, recomputed_inside(policy), (*policy.save, *policy.offload)


def _fused_rematted(rows, gate, up, down):
    """`fused_products` under `minimal` remat through its `jax.checkpoint` boundary, as a decoder runs it."""
    from dew.nn.residuals import recomputing

    policy, recomp, retained = _minimal_remat()

    def block(r, g, u, d):
        with recomputing(recomp, retained=retained):
            return fused_products(r, (g, u, d), "swiglu")
    return jax.checkpoint(block, policy=policy.checkpoint_policy())(rows, gate, up, down)


def _hvp(fn, *, wide: bool = False):
    """`fn`'s forward-over-reverse along a tangent of its rows, in float64 where `wide`."""
    def run(r, g, u, d, tangent):
        if wide:
            r, g, u, d, tangent = (each.astype(jnp.float64) for each in (r, g, u, d, tangent))

        def loss(x):
            acc = jnp.float64 if wide else jnp.float32
            return jnp.sum(fn(x, g, u, d).astype(acc) * tangent.astype(acc))

        return jax.jvp(jax.grad(loss), (r,), (tangent,))
    return run


def _held_to_check_1(fn, label: str) -> None:
    """`fn`'s value, first-order gradients and forward-over-reverse held to check 1 against the gated MLP
    apart, float64 the truth."""
    apart, truth = (with_gradients(_apart("swiglu", None, truth=t)) for t in (False, True))
    assert_as_exact(with_gradients(fn), jax.jit(apart), _draw, label, seeds=SEEDS, truth_fn=truth)
    assert_as_exact(_hvp(fn), jax.jit(_hvp(_apart("swiglu", None))), _draw, f"{label} hvp", seeds=SEEDS,
                    truth_fn=_hvp(_apart("swiglu", None, truth=True), wide=True))


def test_fused_mlp_under_minimal_remat_through_xla_holds_check_1_as_one_program_on_every_generation():
    """Under `minimal` remat with XLA's products the fused form is one program on sm80, sm90 and sm100, so it
    holds check 1 once for all three."""
    import rime as _rime
    from jax.extend.core import ClosedJaxpr

    from dew.nn.programs import equations

    def constants(closed: ClosedJaxpr) -> list[tuple]:
        """Every constant `closed` and the programs it calls capture, by value: what lowering hoists into
        the executable's arguments rather than writes out."""
        held = list(closed.consts)
        for equation in equations(closed.jaxpr):
            for value in equation.params.values():
                held += [const for each in (value if isinstance(value, (tuple, list)) else (value,))
                         if isinstance(each, ClosedJaxpr) for const in each.consts]
        return [(str(array.dtype), array.shape, array.tobytes()) for array in map(np.asarray, held)]

    drawn = _draw(0)
    programs = {}
    for name in ("sm80", "sm90", "sm100"):
        # Each program's structure (its equations, parameters and nested programs, canonicalized in Rime,
        # which names each trace's own callables by place alone) and the constants it captures by value.
        with generation.assumed(name), generation.chosen(grouped_matmul="xla"):
            programs[name] = [
                (_rime.canonical_parameter_key(closed, domain="dew.test.gated_mlp.v1")[0], constants(closed))
                for closed in (jax.make_jaxpr(fn)(*drawn)
                               for fn in (with_gradients(_fused_rematted), _hvp(_fused_rematted)))
            ]
    assert programs["sm90"] == programs["sm80"] == programs["sm100"]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        _held_to_check_1(_fused_rematted, "fused swiglu minimal remat checkpoint")


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_fused_mlp_over_named_xla_products_hands_off_for_that_naming(generation_name):
    """A fused gated MLP asked for (`gated_mlp="fused"`) where the run names XLA for grouped products
    (`grouped_matmul="xla"`) hands off apart, its route's refusal that naming, the GEMM selector's own
    route carried through admission: neither the template's capability on the target, which the run never
    asked for, nor a preference the selector did not make (row 16749)."""
    from dew.nn import gated_mlp

    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    with (generation.assumed(generation_name), generation.chosen(gated_mlp="fused", grouped_matmul="xla"),
          generation.routes() as found):
        assert not gated_mlp.fuses_grouped(rows, (gate, down), None, ("swiglu", None))
    [route] = [route for route in found if route.choice == "gated_mlp"]
    assert (route.kernel, route.refusal.code) == ("apart", "named")


@on_generation("sm103")
def test_a_b300_stating_a_gather_fact_prices_its_expert_pairs_rows_by_their_gather4_instructions():
    """A die's gathered step costs its TMA four-row gathers at the die's measured gather fact
    (`Clocked.gather`, row 17069), never a share fitted to one timing: a 256-expert bank of 2048 to 512
    experts over a step's top-8 routed tokens on a B300 stating a slow gather (20 ns an instruction) runs
    apart, whose fused pair stages 64 columns a CTA and so gathers its rows once a column tile where each
    projection apart gathers them once at 512; stating a fast one (1 ps), it runs fused, as where it states
    none."""
    from dew.nn import gated_mlp
    from dew.nn.kernels import targets

    tokens = jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16)
    routed = jax.ShapeDtypeStruct((8 * 24576,), jnp.int32)
    experts = (jax.ShapeDtypeStruct((256, 2048, 512), jnp.bfloat16),
               jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16))
    counts = jax.ShapeDtypeStruct((256,), jnp.int32)
    b300 = targets.TARGETS["sm103"]

    def preferred(per_gather: float) -> list:
        clocks = dataclasses.replace(b300.clocks, gather=(0.0, per_gather))
        stated = b300.replace(clocked={**b300.clocked, b300.device_kind: clocks})
        assert stated.gather_latency == (0.0, per_gather)
        with generation.assumed(stated), generation.routes() as routes:
            gated_mlp.fuses_grouped(tokens, experts, None, ("swiglu", None), group_sizes=counts,
                                    gather=routed)
        return [route.preferred for route in routes if route.choice == "gated_mlp"]

    # Rime's `b_parts=2` paired grouped GEMM shares each gathered activation tile across both gate and up
    # at full column tile width, strictly preferring fused across both slow and fast gather latencies.
    assert preferred(20e-9) == ["fused"]
    assert preferred(1e-12) == ["fused"]


@pytest.mark.parametrize("generation_name", generations("sm90", "sm103"))
@pytest.mark.parametrize(("activation", "limit", "bias"), [
    ("swiglu", None, False),
    ("geglu", None, False),
    ("swiglu", 1.5, True),
    pytest.param(SITU, None, False, id="situ"),
])
def test_fused_gated_mlp_routes_paired_products_through_rime_b_parts_2(
        generation_name, activation, limit, bias):
    """Dense gated MLPs route `gated_mlp="fused"` through Rime's `b_parts=2` composite across SwiGLU, GeGLU,
    SiTU, clamped and biased forms, matching the separate projections' outputs and gradients."""
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.mlp import GatedMLP

    layer = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, activation=activation,
                     swiglu_limit=limit, use_bias=bias, dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((2, 64, FEATURES), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), x)
    device = generation.compile_only_gpus(generation_name)[0]
    with (generation.assumed(generation_name), jax.default_device(device),
          generation.chosen(gated_mlp="fused"), generation.routes() as routes):
        operands = params
        if bias:
            from flax import linen as nn

            from dew.distributed.placement import Layout, placed_shapes
            from dew.nn.protocols import COPIES

            mesh = jax.sharding.Mesh(np.array([device]), ("data",))
            layout = Layout(host_parameters=("params/gate_proj/kernel", "params/up_proj/bias",
                                             "params/down_proj/bias"))
            variables = nn.unbox(params)
            copy = jax.ShapeDtypeStruct((FEATURES, HIDDEN), jnp.bfloat16)
            variables = {**variables, COPIES: {"up_proj": {"kernel": copy}}}
            operands = placed_shapes(variables, layout.offloaded(mesh, variables))
        lowered = jax.jit(layer.apply).lower(operands, x)
        if bias:
            from dew.telemetry import hlo
            from dew.telemetry.instrumentation import element_type

            compiled = lowered.compile()
            stats = compiled.memory_analysis()
            host_bytes = (FEATURES * HIDDEN + HIDDEN + FEATURES) * jnp.dtype(jnp.float32).itemsize
            assert stats is not None and stats.host_argument_size_in_bytes == host_bytes, stats
            # The derivative keeps the master argument, but the forward product
            # reads the resident up projection's narrow copy, never its master.
            module, = hlo.compiled_modules(compiled)
            entry = [op for op in hlo.instructions(module) if op.entry]
            read = {name for op in entry for name in op.operands}
            up = {element_type(op.proto.shape) for op in entry
                  if op.opcode == "parameter" and op.name in read and not op.proto.shape.layout.memory_space
                  and tuple(op.proto.shape.dimensions) == (FEATURES, HIDDEN)}
            assert up == {"bf16"}, up
    assert ("gated_mlp", "fused") in {(route.choice.value, route.kernel) for route in routes}
    paired_calls = [call for call in kernel_calls(lowered)
                    if call.kind == "rime" and call.name.split("__")[0] == "gemm"
                    and len(call.signature[0]) >= 3
                    and call.signature[0][1] == call.signature[0][2]]
    assert paired_calls, kernel_calls(lowered)

    def draw_layer(seed):
        rng = np.random.default_rng(seed)
        arr = jax.tree.map(lambda s: jnp.asarray(rng.standard_normal(s.shape) * 0.1, s.dtype), params)
        inp = jnp.asarray(rng.standard_normal(x.shape) * 0.1, x.dtype)
        cot = jnp.asarray(rng.standard_normal(x.shape) * 0.1, x.dtype)
        return arr, inp, cot

    def fused_run(p, inp):
        with (generation.assumed(generation_name),
              generation.chosen(gated_mlp="fused", grouped_matmul="rime"),
              generation.routes() as run_routes):
            out = layer.apply(p, inp)
        assert ("gated_mlp", "fused") in {(r.choice.value, r.kernel) for r in run_routes}, run_routes
        return out

    def apart_run(p, inp):
        with (generation.assumed(generation_name),
              generation.chosen(gated_mlp="apart", swiglu="xla")):
            return layer.apply(p, inp)

    truth_layer = layer.clone(dtype=jnp.float64)

    def truth_run(p, inp):
        p64 = jax.tree.map(lambda v: jnp.asarray(v, jnp.float64), p)
        return truth_layer.apply(p64, jnp.asarray(inp, jnp.float64))

    assert_as_exact(with_gradients(fused_run), jax.jit(with_gradients(apart_run)), draw_layer,
                    f"fused {activation} limit={limit} bias={bias}", seeds=SEEDS,
                    truth_fn=with_gradients(truth_run))


def _check_adapted_mixed_set(moe, base_vars, x, x_spec, cot, rng, device):
    """Mixed-side `AdapterSet` (`gate` per-expert `uses_prior=True`, `up` shared multi-variant
    `uses_prior=False`): `gate` owns `PriorGated` after `up` runs, matching `apart` forward and backward."""
    from reference_error import assert_rows_near

    from dew.lora import AdapterSet, LoRA
    from dew.nn.kernels.lowered import kernel_calls

    gate_ad = LoRA(rank=16, modules=("experts.gate_proj",)).apply(moe, base_vars, key=2)
    up_ad = LoRA(rank=16, modules=("experts.up_proj",), expert_groups=2).apply(moe, base_vars, key=3)
    mixed_set = AdapterSet.of({"gate": gate_ad, "up": up_ad})
    mixed_vars = jax.tree.map(
        lambda leaf: (jnp.asarray(rng.standard_normal(leaf.shape) * 0.05, leaf.dtype)
                      if leaf.ndim == 4 and 16 in leaf.shape else leaf),
        mixed_set.variables)
    ad_rows = jnp.asarray([0, 1], jnp.int32)

    def set_loss(v, inp):
        return jnp.sum(jnp.asarray(mixed_set.model.apply(v, inp, adapters=ad_rows), jnp.float32) * cot)

    with generation.assumed("sm103"), jax.default_device(device), generation.routes() as set_routes:
        mv_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), mixed_vars)
        ad_spec = jax.ShapeDtypeStruct(ad_rows.shape, ad_rows.dtype)
        set_fwd = jax.jit(lambda v, inp, ar: mixed_set.model.apply(v, inp, adapters=ar)).lower(
            mv_specs, x_spec, ad_spec)
        jax.jit(jax.value_and_grad(set_loss, argnums=(0, 1))).lower(mv_specs, x_spec).compile()
    set_gated = [r for r in set_routes if r.choice == "gated_mlp"]
    assert set_gated and all(r.kernel == "adapted_fused" and r.refusal is None
                             for r in set_gated), set_gated
    assert not [c for c in kernel_calls(set_fwd) if c.kind == "rime" and "swiglu" in c.name]
    with generation.assumed("sm103"):
        set_val, (set_gv, set_gx) = jax.value_and_grad(set_loss, argnums=(0, 1))(mixed_vars, x)
    with generation.assumed("sm103"), generation.chosen(gated_mlp="apart", swiglu="xla"):
        ref_val, (ref_gv, ref_gx) = jax.value_and_grad(set_loss, argnums=(0, 1))(mixed_vars, x)
    assert_rows_near(np.asarray(set_val, np.float32)[None], np.asarray(ref_val, np.float32)[None],
                     "mixed AdapterSet loss", scaled=2e-2)
    assert_rows_near(np.asarray(set_gx, np.float32), np.asarray(ref_gx, np.float32),
                     "mixed AdapterSet dx", scaled=2e-2)
    for leaf_f, leaf_a in zip(jax.tree.leaves(set_gv), jax.tree.leaves(ref_gv), strict=True):
        assert_rows_near(np.asarray(leaf_f, np.float32), np.asarray(leaf_a, np.float32),
                         "mixed AdapterSet dv", scaled=2e-2)


def _check_adapted_refusals_and_remat(moe, base_vars, x_spec, device):
    """Explicit incompatible `gated_mlp="adapted_fused"` raises `KernelRefused` while auto hands off to
    `apart`, and scanned + 2-device sharded `RematPolicy(save/offload=(Residual.GATED_PRODUCT,))` with a
    live down adapter names and offloads the shared formed residual once across down and its adapter."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.lora import LoRA
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture, RematPolicy
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.mlp import GatedMLP
    from dew.nn.programs import equations
    from dew.nn.residuals import Residual
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    full_ad = LoRA(rank=16, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj"),
                   expert_groups=2).apply(moe, base_vars, key=4)
    full_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), full_ad.variables)
    dense_mlp = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16)
    dense_specs = jax.eval_shape(dense_mlp.init, jax.random.key(0), x_spec)
    with generation.assumed("sm103"), jax.default_device(device):
        with generation.chosen(gated_mlp="adapted_fused", grouped_matmul="xla"), pytest.raises(
                KernelRefused):
            jax.eval_shape(full_ad.model.apply, full_specs, x_spec)
        with generation.chosen(grouped_matmul="xla"), generation.routes() as auto_xla_routes:
            jax.eval_shape(full_ad.model.apply, full_specs, x_spec)
        assert any(r.choice == "gated_mlp" and r.kernel == "apart" for r in auto_xla_routes), auto_xla_routes
        with generation.chosen(gated_mlp="adapted_fused"), pytest.raises(KernelRefused) as unadapted_err:
            jax.eval_shape(dense_mlp.apply, dense_specs, x_spec)
        assert unadapted_err.value.first.code == "adapted"

    mesh2 = MeshSpec(fsdp=2).build(generation.compile_only_gpus("sm103", 2))
    whole2 = NamedSharding(mesh2, P())
    row2 = NamedSharding(mesh2, P("fsdp", None))
    base_tok = jax.ShapeDtypeStruct((4, 32), jnp.int32)
    tok_spec = jax.ShapeDtypeStruct((4, 32), jnp.int32, sharding=row2)
    device_counts: list[int] = []
    for policy, expect_offload in (
        (RematPolicy(save=(Residual.GATE_PROJ, Residual.UP_PROJ, Residual.GATED_PRODUCT)), False),
        (RematPolicy(save=(Residual.GATE_PROJ, Residual.UP_PROJ), offload=(Residual.GATED_PRODUCT,)), True),
    ):
        dec = CausalTransformer(
            vocab_size=64, emb_features=FEATURES, num_layers=2, num_heads=4, num_kv_heads=2,
            head_dim=FEATURES // 4, mlp_features=HIDDEN, max_seq_len=32, dtype="bfloat16",
            mixture=Mixture(experts=4, top_k=2, dispatch="global"), remat=policy,
        )
        with generation.chosen(attention="rime", layer_scan="scanned"):
            base_dec = nn.unbox(jax.eval_shape(dec.init, jax.random.key(0), base_tok))
            ad_dec = LoRA(rank=16, modules=("experts.gate_proj", "experts.up_proj", "experts.down_proj"),
                          expert_groups=2).apply(dec, base_dec, key=5)
            dec_abs = jax.tree.map(lambda s: jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=whole2),
                                   ad_dec.variables)
            p_abs = dec_abs["params"]
            rest_abs = {k: v for k, v in dec_abs.items() if k != "params"}
            axes_table = boxed_axes(jax.eval_shape(ad_dec.model.init, jax.random.key(0), base_tok))
        with (jax.set_mesh(mesh2), generation.assumed("sm103"),
              generation.chosen(attention="rime", layer_scan="scanned"),
              nn.logical_axis_rules(DEFAULT_RULES), boxed(axes_table), placing(Layout(min_shard=1))):
            def _dec_loss(p, r, tok, *, m=ad_dec.model):
                return jnp.sum(jnp.asarray(m.apply({**r, "params": p}, tok, train=True), jnp.float32))

            fwd_jaxpr = jax.make_jaxpr(_dec_loss)(p_abs, rest_abs, tok_spec)
            lin = jax.eval_shape(
                lambda p, r: jax.linearize(lambda pp: _dec_loss(pp, r, tok_spec), p)[1], p_abs, rest_abs)
        hosted_hidden = [
            leaf.shape for leaf in jax.tree.leaves(lin)
            if (jax.typeof(leaf).memory_space != jax.memory.Space.Device
                and leaf.shape and leaf.shape[-1] == HIDDEN)
        ]
        device_hidden = [
            leaf.shape for leaf in jax.tree.leaves(lin)
            if (jax.typeof(leaf).memory_space == jax.memory.Space.Device
                and leaf.shape and leaf.shape[-1] == HIDDEN)
        ]
        assert (len(hosted_hidden) == 1 if expect_offload else not hosted_hidden), hosted_hidden
        device_counts.append(len(device_hidden))
        named_gated = [
            eq for eq in equations(fwd_jaxpr.jaxpr)
            if eq.primitive.name == "name" and eq.params.get("name") == Residual.GATED_PRODUCT
        ]
        assert len(named_gated) == 1, named_gated
    assert device_counts[1] == device_counts[0] - 1, device_counts


def _check_tp_adapted_fusion():
    """Gate/up-adapted MoE on `MeshSpec(tensor=2)` enters `_gated_on_shares` (replicated A, hidden-sharded
    B), selects `adapted_fused` natively on `sm103` (auto and explicit pin), and matches 1-device float64
    forward + backward VJP across `group_size=1` and `group_size=2` (row 21545)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.mesh import DEFAULT_RULES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.expert_low_rank import LowRank, LowRankSite
    from dew.nn.expert_routes import Gathered, _inverted, expert_order, slot_tokens
    from dew.nn.kernels.combined import Combined
    from dew.nn.moe import Adapters, gated_experts
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    tp_gpu = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", 2))
    tp_dec = CausalTransformer(
        vocab_size=64, emb_features=FEATURES, num_layers=1, num_heads=4, num_kv_heads=2,
        head_dim=FEATURES // 4, mlp_features=HIDDEN, max_seq_len=32, dtype="bfloat16",
        mixture=Mixture(experts=4, top_k=2),
    )
    tp_tok = jax.ShapeDtypeStruct((2, 32), jnp.int32)
    tp_base = nn.unbox(jax.eval_shape(tp_dec.init, jax.random.key(0), tp_tok))
    tp_ad = LoRA(rank=16, modules=("experts.gate_proj", "experts.up_proj"), expert_groups=2).apply(
        tp_dec, tp_base, key=6)
    tp_axes = boxed_axes(jax.eval_shape(tp_ad.model.init, jax.random.key(0), tp_tok))
    tp_layout = Layout(min_shard=1)
    with boxed(tp_axes):
        tp_placed = tp_layout.shardings(tp_gpu, tp_ad.variables)
    tp_vars = jax.tree.map(lambda a, sh: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=sh),
                           tp_ad.variables, tp_placed)
    tp_tok_sh = jax.ShapeDtypeStruct(tp_tok.shape, jnp.int32, sharding=NamedSharding(tp_gpu, P()))
    for pin in ({}, {"gated_mlp": "adapted_fused"}):
        with (jax.set_mesh(tp_gpu), nn.logical_axis_rules(DEFAULT_RULES), placing(tp_layout),
              boxed(tp_axes), generation.assumed("sm103"),
              generation.chosen(grouped_matmul="rime", attention="rime", **pin),
              jax.default_matmul_precision("default"), generation.routes() as tp_routes):
            tp_low = jax.jit(lambda v, t: tp_ad.model.apply(v, t)).lower(tp_vars, tp_tok_sh)
        tp_gated = [r for r in tp_routes if r.choice == "gated_mlp"]
        assert tp_gated and all(r.kernel == "adapted_fused" and r.refusal is None
                                for r in tp_gated), tp_gated
        tp_low.compile()

    tp_cpu = MeshSpec(tensor=2).build(jax.devices()[:2])
    rng_tp = np.random.default_rng(21545)
    with jax.enable_x64(new_val=True):
        t_n, k_n, e_n, d_n, h_n = 4, 2, 4, 8, 8
        routed = jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1]], jnp.int32)
        ord_t = expert_order(routed.ravel(), e_n)
        tab_t = _inverted(ord_t.slots).reshape(t_n, k_n)
        sz_t = ord_t.runs(e_n)[1]
        x_t = jnp.asarray(rng_tp.standard_normal((t_n, d_n)), jnp.float64)
        gw_t = jnp.asarray(rng_tp.standard_normal((e_n, d_n, h_n)) * 0.25, jnp.float64)
        uw_t = jnp.asarray(rng_tp.standard_normal((e_n, d_n, h_n)) * 0.25, jnp.float64)
        dw_t = jnp.asarray(rng_tp.standard_normal((e_n, h_n, d_n)) * 0.25, jnp.float64)
        wt_t = jnp.asarray(rng_tp.uniform(0.2, 0.8, (t_n, k_n)), jnp.float64)
        ini_t = jnp.asarray(rng_tp.standard_normal((t_n, d_n)) * 0.1, jnp.float64)
        ct_t = jnp.asarray(rng_tp.standard_normal((t_n, d_n)), jnp.float64)
        for gs in (1, 2):
            ga = jnp.asarray(rng_tp.standard_normal((e_n // gs, d_n, 2)) * 0.25, jnp.float64)
            gb = jnp.asarray(rng_tp.standard_normal((e_n // gs, 2, h_n)) * 0.25, jnp.float64)
            ua = jnp.asarray(rng_tp.standard_normal((e_n // gs, d_n, 2)) * 0.25, jnp.float64)
            ub = jnp.asarray(rng_tp.standard_normal((e_n // gs, 2, h_n)) * 0.25, jnp.float64)
            da = jnp.asarray(rng_tp.standard_normal((e_n // gs, h_n, 2)) * 0.25, jnp.float64)
            db = jnp.asarray(rng_tp.standard_normal((e_n // gs, 2, d_n)) * 0.25, jnp.float64)
            site = LowRankSite(0.75, group_size=gs)

            def tp_fwd(x_, g_, u_, d_, wt_, ini_, ga_, gb_, ua_, ub_, da_, db_, *, site=site):
                c_ = Combined(ord_t.slots, tab_t, wt_, jax.lax.stop_gradient(wt_.ravel()[ord_t.slots]), ini_)
                r_ = Gathered(x_, slot_tokens(ord_t.slots, k_n), c_, by_token=tab_t)
                ad_ = Adapters((LowRank(site, ga_, gb_), LowRank(site, ua_, ub_),
                                LowRank(site, da_, db_)), sz_t, jnp.float64, "xla",
                               jax.lax.Precision.HIGHEST)
                return gated_experts(r_, g_, u_, d_, sz_t, jnp.float64, "xla",
                                     jax.lax.Precision.HIGHEST, "swiglu", None, c_, adapted=ad_)

            def tp_vjp(*xs, fn=tp_fwd):
                out_, pull_ = jax.vjp(fn, *xs)
                return out_, pull_(ct_t)

            args_tp = (x_t, gw_t, uw_t, dw_t, wt_t, ini_t, ga, gb, ua, ub, da, db)
            want_o, want_g = tp_vjp(*args_tp)
            with jax.set_mesh(tp_cpu), nn.logical_axis_rules(DEFAULT_RULES):
                got_o, got_g = jax.jit(tp_vjp)(*args_tp)
            assert_rows_near(got_o, want_o, f"tp_all_gs{gs}_out", scaled=1e-12)
            for grad_at, (gg, wg) in enumerate(zip(got_g, want_g, strict=True)):
                assert_rows_near(gg.reshape(-1, gg.shape[-1]), wg.reshape(-1, wg.shape[-1]),
                                 f"tp_all_gs{gs}_g{grad_at}", scaled=1e-12)
    _check_tp_scale_inputs_rounding(tp_cpu)
    _check_tp_scale_inputs_wide_cancellation(tp_cpu)
    _check_tp_scale_inputs_preserves_gathered_prologue()


def _check_tp_scale_inputs_wide_cancellation(tp_cpu):
    """BF16 gated `ExpertMLP(scale_inputs=True)` on `MeshSpec(tensor=2)` keeps token and routing-weight
    cotangents in fp32 across the fused `_scaled` prologue until the TP shard reduction, so shard
    contributions `1 + 2^-12` and `-1` cancel to `2^-12` instead of `0` (row 21611)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.mesh import DEFAULT_RULES
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout

    layer = ExpertMLP(num_experts=1, hidden_features=4, out_features=2,
                      scale_inputs=True, dtype=jnp.bfloat16)
    x_c = jnp.asarray([[1.0, 1.0]], jnp.bfloat16)
    w_c = jnp.asarray([[1.0]], jnp.float32)
    idx_c = jnp.asarray([[0]], jnp.int32)
    # Two TP shards (hidden 0..1 on shard 0, hidden 2..3 on shard 1): silu(32) == 32 and silu'(32) == 1 in
    # fp32, so shard 0 contributes +(1 + 2^-12) to each coordinate and shard 1 contributes -1; summing in
    # fp32 before BF16 rounding yields exact 2^-12 on d_x and 2^-11 on d_w (0 if rounded per shard).
    gate_w = jnp.zeros((1, 2, 4), jnp.bfloat16).at[0, 1, :3].set(32.0)
    up_w = jnp.zeros((1, 2, 4), jnp.bfloat16)
    up_w = up_w.at[0, 0, 0].set(1.0).at[0, 0, 1].set(2.0**-6).at[0, 0, 2].set(1.0)
    down_w = jnp.zeros((1, 4, 2), jnp.bfloat16)
    down_w = down_w.at[0, 0, 0].set(2.0**-5).at[0, 1, 0].set(2.0**-11).at[0, 2, 0].set(-2.0**-5)
    v_abs = jax.eval_shape(layer.init, jax.random.key(0), x_c, w_c, idx_c)
    axes, layout = boxed_axes(v_abs), Layout(min_shard=1)
    v_c = {"params": {"gate_proj": {"kernel": gate_w}, "up_proj": {"kernel": up_w},
                      "down_proj": {"kernel": down_w}}}

    def loss(x_in, w_in, v_in):
        return layer.apply(v_in, x_in, w_in, idx_c)[0, 0].astype(jnp.float32)

    dx_ref, dw_ref = jax.jit(jax.grad(loss, argnums=(0, 1)))(x_c, w_c, v_c)
    with boxed(axes):
        sh_v = layout.shardings(tp_cpu, nn.unbox(v_abs))
    rep = NamedSharding(tp_cpu, P())
    v_tp = jax.tree.map(jax.device_put, v_c, sh_v)
    x_tp, w_tp = jax.device_put(x_c, rep), jax.device_put(w_c, rep)
    with jax.set_mesh(tp_cpu), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes):
        dx_tp, dw_tp = jax.jit(jax.grad(loss, argnums=(0, 1)))(x_tp, w_tp, v_tp)
        # JVP/VJP duality across `WideScalePrologue` on TP: directional derivative along (dx, dw) matches
        # <VJP, (dx, dw)> without truncating the tangent to BF16 before the projection.
        tx_tp = jax.device_put(jnp.asarray([[1.0, 1.0]], jnp.bfloat16), rep)
        tw_tp = jax.device_put(jnp.asarray([[0.5]], jnp.float32), rep)
        _, dy_jvp = jax.jit(lambda x_in, w_in: jax.jvp(
            lambda xi, wi: loss(xi, wi, v_tp), (x_in, w_in), (tx_tp, tw_tp)))(x_tp, w_tp)
    assert float(dx_tp[0, 0]) == float(dx_ref[0, 0]) == 2.0**-12, (float(dx_tp[0, 0]), float(dx_ref[0, 0]))
    assert_rows_near(np.asarray(dw_tp, np.float32), np.asarray(dw_ref, np.float32),
                     "tp_scale_inputs_dw_ref", scaled=1e-5)
    assert_rows_near(np.asarray(dw_tp, np.float32), np.asarray([[2.0**-11]], np.float32),
                     "tp_scale_inputs_dw_cancel", scaled=1e-5)
    dual_vjp = float(jnp.sum(dx_tp.astype(jnp.float32) * tx_tp.astype(jnp.float32))
                     + jnp.sum(dw_tp * tw_tp))
    assert float(dy_jvp) == 3.0 * 2.0**-12, (float(dy_jvp), dual_vjp)
    assert_rows_near(np.asarray([[float(dy_jvp)]], np.float32), np.asarray([[dual_vjp]], np.float32),
                     "tp_scale_inputs_jvp_vjp_duality", scaled=1e-5)


def _check_tp_scale_inputs_preserves_gathered_prologue():
    """BF16 `ExpertMLP(scale_inputs=True)` on `MeshSpec(tensor=2)` keeps `Gathered` unmaterialized across
    `on_shares` AND inside `shard_map` (passing `gather` + `ScaledRows` prologue into GEMM with zero dense
    `[routed_slots, input_width]` `gathered(x)` buffer inside `shard_map`, row 21646), and removes
    `Gathered._replace` (row 21650)."""
    from flax import linen as nn
    from jax.core import ShapedArray
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew._rime.composites import gemm as rime_gemm
    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs
    from dew.nn.expert_routes import Gathered
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout, MeshSpec

    assert not hasattr(Gathered, "_replace")
    layer = ExpertMLP(num_experts=4, hidden_features=HIDDEN, out_features=FEATURES,
                      scale_inputs=True, dtype=jnp.bfloat16)
    x_s = jax.ShapeDtypeStruct((32, FEATURES), jnp.bfloat16)
    w_s = jax.ShapeDtypeStruct((32, 2), jnp.float32)
    idx_s = jax.ShapeDtypeStruct((32, 2), jnp.int32)
    v_abs = jax.eval_shape(layer.init, jax.random.key(0), x_s, w_s, idx_s)
    axes, layout = boxed_axes(v_abs), Layout(min_shard=1)
    tp_gpu = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", 2, 268 << 30))
    rep = NamedSharding(tp_gpu, P())
    with boxed(axes):
        sh_v = layout.shardings(tp_gpu, nn.unbox(v_abs))
    v_sh = jax.tree.map(lambda a, s: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=s),
                        nn.unbox(v_abs), sh_v)
    x_sh = jax.ShapeDtypeStruct(x_s.shape, x_s.dtype, sharding=rep)
    w_sh = jax.ShapeDtypeStruct(w_s.shape, w_s.dtype, sharding=rep)
    idx_sh = jax.ShapeDtypeStruct(idx_s.shape, idx_s.dtype, sharding=rep)
    w1_sh = jax.ShapeDtypeStruct((32, 1), jnp.float32, sharding=rep)
    idx1_sh = jax.ShapeDtypeStruct((32, 1), jnp.int32, sharding=rep)
    with (jax.set_mesh(tp_gpu), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes),
          generation.assumed("sm103")):
        traced = jax.make_jaxpr(layer.apply)(v_sh, x_sh, w_sh, idx_sh)
        low2 = jax.jit(layer.apply).lower(v_sh, x_sh, w_sh, idx_sh)
        low1 = jax.jit(layer.apply).lower(v_sh, x_sh, w1_sh, idx1_sh)
    shard_eqns = [e for e in programs.equations(traced.jaxpr) if e.primitive.name == "shard_map"]
    assert shard_eqns, traced.jaxpr.eqns
    all_shapes = [
        [v.aval.shape for v in e.invars if isinstance(v.aval, ShapedArray)]
        for e in shard_eqns
    ]
    assert any((32, FEATURES) in shapes for shapes in all_shapes), all_shapes
    assert all((64, FEATURES) not in shapes for shapes in all_shapes), all_shapes
    # Inside `shard_map`, `_streamed` hands `x.tokens, x.rows` + `ScaledRows` directly to `gemm` without
    # pre-materializing `[64, FEATURES]` before `gemm`'s platform dispatch. When Rime exposes
    # `routed_prologue_a`, verify the lowered `sm103` call emits `routed_prologue_a = true` and the
    # compiled `sm103` HLO contains zero `[64, FEATURES]` `gather` (excluding the dead CPU branch that
    # `jax.make_jaxpr` retains inside `platform_dependent`); on older Rime wheels, `gathered_rows` +
    # `prologue_a` is declined rather than silently misindexing `weights[gather[slot]]` on `top_k=1`.
    for e in shard_eqns:
        bad = [eq for eq in e.params["jaxpr"].eqns if eq.primitive.name == "gather"
               and any(isinstance(v.aval, ShapedArray) and v.aval.shape == (64, FEATURES)
                       for v in eq.outvars)]
        assert not bad, bad
    gmm2 = [c for c in kernel_calls(low2, unrun=True) if c.kind == "rime" and c.name == "grouped_gmm"]
    if rime_gemm.ROUTED_PROLOGUE_A:
        from dew.telemetry import hlo

        assert any('gather_mode = "gathered_rows"' in c.config and 'prologue_a =' in c.config
                   and 'routed_prologue_a = true' in c.config for c in gmm2), gmm2
        compiled_mod, = hlo.compiled_modules(low2.compile())
        hlo_gathers = [op for op in hlo.instructions(compiled_mod)
                       if op.opcode == "gather" and tuple(op.proto.shape.dimensions) == (64, FEATURES)]
        assert not hlo_gathers, hlo_gathers
    else:
        gmm1 = [c for c in kernel_calls(low1, unrun=True) if c.kind == "rime" and c.name == "grouped_gmm"]
        assert not any('gather_mode = "gathered_rows"' in c.config and 'prologue_a =' in c.config
                       for c in (*gmm1, *gmm2)), (gmm1, gmm2)
    _check_routed_prologue_a_addressing(tp_gpu)


def _check_routed_prologue_a_addressing(tp_gpu):
    """Row-independent gathered prologues (e.g. depth-only scales) stay on native `rime.grouped_gmm`
    without `routed_prologue_a` even on Rime wheels lacking `routed_prologue_a`, and `_grouped_gmm_decomp`
    honors `routed_prologue_a=False` (source-row `gather[slot]`) vs `True` (routed-slot `slot`)."""
    from dew._rime import hooks as rime_hooks
    from dew._rime.composites.gemm import _grouped_gmm_decomp
    from dew.nn.kernels import gemm
    from dew.nn.kernels.hooks import Hook, Side
    from dew.nn.kernels.lowered import kernel_calls

    gpu1 = tp_gpu.devices.flat[0]
    mesh1 = jax.sharding.Mesh([gpu1], ("data",))
    sh1 = jax.sharding.NamedSharding(mesh1, jax.sharding.PartitionSpec())
    x_g = jax.ShapeDtypeStruct((32, FEATURES), jnp.bfloat16, sharding=sh1)
    w_g = jax.ShapeDtypeStruct((4, FEATURES, HIDDEN), jnp.bfloat16, sharding=sh1)
    sz_g = jax.ShapeDtypeStruct((4,), jnp.int32, sharding=sh1)
    idx_g = jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh1)
    col_s = jax.ShapeDtypeStruct((FEATURES,), jnp.bfloat16, sharding=sh1)
    with jax.set_mesh(mesh1), generation.assumed("sm103"):
        low_col = jax.jit(lambda x_, w_, sz_, ix_, s_: gemm.gemm(
            x_, w_, sz_, gather=ix_, out_dtype=jnp.bfloat16,
            prologue=Hook(lambda v, c: v * c, (Side(s_, ("depth",)),)),
        )).lower(x_g, w_g, sz_g, idx_g, col_s)
    col_calls = [c for c in kernel_calls(low_col, unrun=True)
                 if c.kind == "rime" and c.name == "grouped_gmm"]
    assert any('gather_mode = "gathered_rows"' in c.config and 'prologue_a =' in c.config
               and 'routed_prologue_a = true' not in c.config for c in col_calls), col_calls

    # Decomposition honors source-row (`routed_prologue_a=False`) vs routed-slot (`True`) addressing.
    a_v = jnp.asarray([[1.0, 0.0], [3.0, 0.0]], jnp.float32)
    w_v = jnp.asarray([[[1.0, 0.0], [0.0, 1.0]]], jnp.float32)
    off_v = jnp.asarray([0, 2], jnp.int32)
    perm_v = jnp.asarray([1, 0], jnp.int32)
    row_s = jnp.asarray([2.0, 5.0], jnp.float32)
    prog = rime_hooks.program(
        lambda v, s: v * s[:, None], 1, [(jax.ShapeDtypeStruct((2,), jnp.float32), ("rows",))],
        ("rows", "depth"), jnp.float32, (jnp.float32,), tile=(2, 2),
    ).text
    assert rime_hooks.reads_rows(prog)
    out_src = _grouped_gmm_decomp(
        a_v, w_v, off_v, perm_v, row_s, epilogue="plain", scale_mode="none",
        gather_mode="gathered_rows", accumulate=False, uses_pdl=False, accurate=False,
        b_layout="nk", prologue_a=prog, routed_prologue_a=False)
    out_rtd = _grouped_gmm_decomp(
        a_v, w_v, off_v, perm_v, row_s, epilogue="plain", scale_mode="none",
        gather_mode="gathered_rows", accumulate=False, uses_pdl=False, accurate=False,
        b_layout="nk", prologue_a=prog, routed_prologue_a=True)
    # perm=[1, 0]: gathered rows [3, 0] & [1, 0]; source scales [5, 2] -> [15, 2], routed [2, 5] -> [6, 5].
    assert np.array_equal(np.asarray(out_src)[:, 0], np.asarray([15.0, 2.0], np.float32)), out_src
    assert np.array_equal(np.asarray(out_rtd)[:, 0], np.asarray([6.0, 5.0], np.float32)), out_rtd


def _check_tp_scale_inputs_rounding(tp_cpu):
    """`ExpertMLP(scale_inputs=True)` with BF16 tokens, FP32 route weights, and gate/up LoRA on
    `MeshSpec(tensor=2)` preserves single-device BF16 scale and multiply rounding under both BF16 compute
    (`1.75 * bf16(0.50146484375) == 0.875`) and mixed FP32 compute (`[1+2^-7, -1] * 0.50390625`)."""
    import functools

    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.mesh import DEFAULT_RULES
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.training import Layout

    class _ScaledExperts(nn.Module):
        compute_dtype: object
        scale_inputs: bool = True

        @nn.compact
        def __call__(self, x_v, w_v, idx_v):
            return ExpertMLP(num_experts=4, hidden_features=16, out_features=16,
                             scale_inputs=self.scale_inputs, dtype=self.compute_dtype,
                             name="experts")(x_v, w_v, idx_v)

    def eval_loss(model, base_v, idx_v, ct_v, p, x_, w_):
        out = jnp.asarray(model.apply({**base_v, "params": p}, x_, w_, idx_v))
        return jnp.sum(out.astype(jnp.float32) * ct_v), out

    idx_in = jnp.asarray([[0, 2], [1, 3], [0, 3], [2, 1]], jnp.int32)
    layout, rep = Layout(min_shard=1), NamedSharding(tp_cpu, P())
    cases = (
        (jnp.bfloat16, jnp.full((4, 16), 1.75, jnp.bfloat16), jnp.full((4, 2), 0.50146484375, jnp.float32),
         5e-4, 2e-2),
        (jnp.float32, jnp.tile(jnp.asarray([1.0 + 2.0**-7, -1.0], jnp.bfloat16), (4, 8)),
         jnp.full((4, 2), 0.50390625, jnp.float32), 1e-5, 1e-4),
    )
    for compute_dt, x_in, w_in, out_tol, grad_tol in cases:
        layer = _ScaledExperts(compute_dt)
        base_vars = nn.unbox(layer.init(jax.random.key(0), x_in, w_in, idx_in))
        adapted = LoRA(rank=4, modules=("experts.gate_proj", "experts.up_proj")).apply(
            layer, base_vars, key=7)
        rng = np.random.default_rng(21545)
        params = jax.tree_util.tree_map_with_path(
            lambda path, leaf, _dt=compute_dt, _r=rng: (
                jnp.ones(leaf.shape, leaf.dtype)
                if _dt == jnp.float32 and path[-1].key == "lora_A"
                else jnp.asarray(_r.standard_normal(leaf.shape) * 0.25, leaf.dtype)
                if path[-1].key == "lora_B" else leaf),
            adapted.variables["params"],
        )
        all_vars = {**adapted.variables, "params": params}
        axes = boxed_axes(jax.eval_shape(adapted.model.init, jax.random.key(0), x_in, w_in, idx_in))
        ct = jnp.asarray(rng.standard_normal((4, 16)), jnp.float32)

        (want_l, want_o), want_g = jax.jit(jax.value_and_grad(
            functools.partial(eval_loss, adapted.model, all_vars, idx_in, ct),
            argnums=(0, 1, 2), has_aux=True))(params, x_in, w_in)
        with boxed(axes):
            sh_vars = layout.shardings(tp_cpu, all_vars)
        p_sh = jax.tree.map(jax.device_put, params, sh_vars["params"])
        all_sh = {**jax.tree.map(jax.device_put, all_vars, sh_vars), "params": p_sh}
        x_sh, w_sh, idx_sh, ct_sh = (jax.device_put(a, rep) for a in (x_in, w_in, idx_in, ct))
        with jax.set_mesh(tp_cpu), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes):
            (got_l, got_o), got_g = jax.jit(jax.value_and_grad(
                functools.partial(eval_loss, adapted.model, all_sh, idx_sh, ct_sh),
                argnums=(0, 1, 2), has_aux=True))(p_sh, x_sh, w_sh)
        assert_rows_near(np.asarray(got_o, np.float32), np.asarray(want_o, np.float32),
                         f"tp_scale_inputs_out {compute_dt}", scaled=out_tol)
        assert_rows_near(np.asarray([[got_l]], np.float32), np.asarray([[want_l]], np.float32),
                         f"tp_scale_inputs_loss {compute_dt}", scaled=out_tol)
        for pos, (gg, wg) in enumerate(zip(jax.tree.leaves(got_g[0]), jax.tree.leaves(want_g[0]),
                                           strict=True)):
            assert_rows_near(np.asarray(gg, np.float32).reshape(-1, gg.shape[-1]),
                             np.asarray(wg, np.float32).reshape(-1, wg.shape[-1]),
                             f"tp_scale_inputs_param_grad {compute_dt}[{pos}]", scaled=grad_tol)
        # Compare `d_x` (mixed FP32) and `d_w` against the independent float64 truth (`x64` over the
        # bf16-rounded routed rows with straight-through derivative) where TP FP32 reduction beats 1-device.
        with jax.enable_x64(new_val=True):
            layer64 = _ScaledExperts(jnp.float64, scale_inputs=compute_dt != jnp.float32)
            ad64 = LoRA(rank=4, modules=("experts.gate_proj", "experts.up_proj")).apply(
                layer64, jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), base_vars), key=7)
            v64 = {**jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), ad64.variables),
                   "params": jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), params)}
            if compute_dt == jnp.float32:
                def loss64_st(x64, w64, *, _m=ad64.model, _v=v64, _ct=ct):
                    total = jnp.zeros_like(x64)
                    ones_1 = jnp.ones((x64.shape[0], 1), jnp.float64)
                    for r_idx in range(w64.shape[1]):
                        scaled = x64 * w64[:, r_idx:r_idx + 1]
                        st_rows = scaled + jax.lax.stop_gradient(
                            scaled.astype(jnp.bfloat16).astype(jnp.float64) - scaled)
                        total = total + jnp.asarray(_m.apply(_v, st_rows, ones_1, idx_in[:, r_idx:r_idx + 1]))
                    return jnp.sum(total * jnp.asarray(_ct, jnp.float64))

                dx64, dw64 = jax.grad(loss64_st, argnums=(0, 1))(
                    jnp.asarray(x_in, jnp.float64), jnp.asarray(w_in.astype(jnp.bfloat16), jnp.float64))
            else:
                dw64 = jax.grad(
                    lambda w_, _m=ad64.model, _v=v64, _x=x_in, _ct=ct: jnp.sum(
                        jnp.asarray(_m.apply(_v, jnp.asarray(_x, jnp.float64), w_, idx_in))
                        * jnp.asarray(_ct, jnp.float64)))(
                            jnp.asarray(w_in.astype(jnp.bfloat16), jnp.float64))
        if compute_dt == jnp.float32:
            # Ordered BF16 ULP distance `<= 1` per entry against `bf16(dx64)` (zero slack for 2-ULP drift).
            g_bf, r_bf = jnp.asarray(got_g[1], jnp.bfloat16), jnp.asarray(dx64, jnp.bfloat16)
            assert np.all(np.isfinite(np.asarray(g_bf, np.float32)))
            g_u, r_u = (np.asarray(a.view(jnp.uint16), np.int32) for a in (g_bf, r_bf))
            g_ord, r_ord = (np.where(u >= 0x8000, 0x8000 - u, u) for u in (g_u, r_u))
            diffs = set(np.unique(g_ord - r_ord).tolist())
            assert diffs <= {-1, 0, 1}, diffs
            assert_rows_near(np.asarray(got_g[2], np.float32), np.asarray(dw64, np.float64),
                             "tp_scale_inputs_dw_vs_f64 float32", scaled=grad_tol)
        else:
            assert_rows_near(np.asarray(got_g[1], np.float32), np.asarray(want_g[1], np.float32),
                             f"tp_scale_inputs_dx {compute_dt}", scaled=grad_tol)
            assert_rows_near(np.asarray(got_g[2], np.float32), np.asarray(dw64, np.float64),
                             "tp_scale_inputs_dw_vs_f64", scaled=1.5e-2)


@pytest.mark.mesh(devices=2)
@on_generation("sm103")
def test_adapted_expert_mlp_fuses_activation_into_adapter_epilogue_and_down_prologue_on_sm103():
    """ShLoRA-adapted expert MLPs (`gate_proj`/`up_proj`, with or without `down_proj`, `expert_groups=2` or
    `1`) on Blackwell `sm103` fold the gated activation into the adapter `b` `prior=` store epilogue and
    retain `fused_down`'s prologue with zero standalone `rime.swiglu` launches, while matching `apart`
    forward and gradients and keeping forced `gated_mlp="fused"` refused."""
    from flax import linen as nn
    from reference_error import assert_rows_near

    from dew.lora import LoRA
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.moe import SparseMLP

    moe = SparseMLP(
        num_experts=4, top_k=2, hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16)
    x_spec = jax.ShapeDtypeStruct((2, 32, FEATURES), jnp.bfloat16)
    rng = np.random.default_rng(21451)
    x = jnp.asarray(rng.standard_normal(x_spec.shape) * 0.1, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal(x_spec.shape), jnp.float32)
    base_vars = nn.unbox(moe.init(jax.random.key(0), x))
    device = generation.compile_only_gpus("sm103")[0]

    for modules, groups in (
        (("experts.gate_proj", "experts.up_proj"), 2),
        (("experts.gate_proj", "experts.up_proj", "experts.down_proj"), 1),
    ):
        adapter = LoRA(rank=16, modules=modules, expert_groups=groups).apply(moe, base_vars, key=1)
        adapted_vars = jax.tree.map(
            lambda leaf: (jnp.asarray(rng.standard_normal(leaf.shape) * 0.05, leaf.dtype)
                          if leaf.ndim == 3 and 16 in leaf.shape else leaf),
            adapter.variables)

        def step_loss(v, inp, *, model=adapter.model):
            return jnp.sum(jnp.asarray(model.apply(v, inp), jnp.float32) * cot)

        with generation.assumed("sm103"), jax.default_device(device), generation.routes() as routes:
            v_specs = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), adapted_vars)
            lowered_fwd = jax.jit(adapter.model.apply).lower(v_specs, x_spec)
            lowered_bwd = jax.jit(jax.value_and_grad(step_loss, argnums=(0, 1))).lower(v_specs, x_spec)
            lowered_bwd.compile()
        gated_routes = [r for r in routes if r.choice == "gated_mlp"]
        assert gated_routes and all(r.kernel == "adapted_fused" and r.refusal is None
                                    for r in gated_routes), gated_routes
        fwd_calls = kernel_calls(lowered_fwd)
        assert not [c for c in fwd_calls if c.kind == "rime" and "swiglu" in c.name], fwd_calls
        assert any(c.kind == "rime" and c.name.split("__")[0] in ("gemm", "grouped_gmm")
                   for c in fwd_calls), fwd_calls
        if "experts.down_proj" not in modules:
            assert not [c for c in kernel_calls(lowered_bwd) if c.kind == "rime" and "swiglu" in c.name]

        with generation.assumed("sm103"):
            fused_val, (fused_gv, fused_gx) = jax.value_and_grad(step_loss, argnums=(0, 1))(adapted_vars, x)
        with generation.assumed("sm103"), generation.chosen(gated_mlp="apart", swiglu="xla"):
            apart_val, (apart_gv, apart_gx) = jax.value_and_grad(step_loss, argnums=(0, 1))(adapted_vars, x)
        assert_rows_near(np.asarray(fused_val, np.float32)[None], np.asarray(apart_val, np.float32)[None],
                         f"shlora {modules} g={groups} loss", scaled=2e-2)
        assert_rows_near(np.asarray(fused_gx, np.float32), np.asarray(apart_gx, np.float32),
                         f"shlora {modules} g={groups} dx", scaled=2e-2)
        for leaf_f, leaf_a in zip(jax.tree.leaves(fused_gv), jax.tree.leaves(apart_gv), strict=True):
            assert_rows_near(np.asarray(leaf_f, np.float32), np.asarray(leaf_a, np.float32),
                             f"shlora {modules} g={groups} dv", scaled=2e-2)
        with generation.chosen(gated_mlp="fused"), pytest.raises(KernelRefused) as refused:
            adapter.model.apply(adapted_vars, x)
        assert refused.value.first.code == "unadapted"

    _check_adapted_down_pricing()
    _check_adapted_mixed_set(moe, base_vars, x, x_spec, cot, rng, device)
    _check_adapted_refusals_and_remat(moe, base_vars, x_spec, device)
    _check_tp_adapted_fusion()


def _check_adapted_down_pricing():
    """`down_adapted=True` prices the plain unhooked down GEMM that `_down_apart` actually runs through
    `adapted_plan` / `priced(case)` under the active `kept_gated_product` remat policy (row 21612)."""
    with generation.assumed("sm103"):
        from dew.nn.gated_mlp import GATED_MLP, adapted_plan, grouped_case, priced as mlp_priced
        from dew.nn.kernels import selection
        from dew.nn.residuals import Residual, recomputing

        case_plain = grouped_case(
            jax.ShapeDtypeStruct((64, FEATURES), jnp.bfloat16),
            (jax.ShapeDtypeStruct((4, FEATURES, HIDDEN), jnp.bfloat16),
             jax.ShapeDtypeStruct((4, HIDDEN, FEATURES), jnp.bfloat16)),
            None, ("swiglu", None), paired=True, down_prologue=True, whole=True,
            group_sizes=jax.ShapeDtypeStruct((4,), jnp.int32), adapted=True,
            adapter_b=(jax.ShapeDtypeStruct((16, HIDDEN), jnp.bfloat16), None, True),
            down_adapted=False)
        case_da = dataclasses.replace(case_plain, down_prologue=False, down_adapted=True)
        with recomputing(()):
            ret_plain, ret_da = adapted_plan(case_plain), adapted_plan(case_da)
            assert mlp_priced(case_da) == "adapted_fused"
            assert selection.select(GATED_MLP, case_da).kernel == "adapted_fused"
        with recomputing((Residual.GATED_PRODUCT,)):
            rec_plain, rec_da = adapted_plan(case_plain), adapted_plan(case_da)
            assert mlp_priced(case_da) == "adapted_fused"
            assert selection.select(GATED_MLP, case_da).kernel == "adapted_fused"
        assert ret_plain is not None and ret_da is not None and rec_plain is not None and rec_da is not None
        assert ret_plain.retained_hidden and ret_da.retained_hidden
        assert not rec_plain.retained_hidden and not rec_da.retained_hidden
        assert (ret_plain.fused_seconds is not None and ret_da.fused_seconds is not None
                and ret_da.fused_seconds > ret_plain.fused_seconds)
        assert (rec_plain.fused_seconds is not None and rec_da.fused_seconds is not None
                and rec_da.fused_seconds > rec_plain.fused_seconds > ret_plain.fused_seconds)


def _check_low_rank_f16_precision(linear_cls, tp_cpu, c_rep, c_col):
    """`Dense(dtype=float32, precision=F16_F16_F16)` and BF16 input-adjoint under `F16_F16_F16` (1-device and
    Explicit `tensor=2` column-sharded) keep single F16 accumulation (`1 + 2^-12 == 1`) in forward,
    meaning/JVP, and backward (row 21609)."""
    from dew.lora import LoRA
    from dew.nn.kernels import low_rank

    dense_f16 = linear_cls(4, jnp.float32, jax.lax.DotAlgorithmPreset.F16_F16_F16)
    x1 = jnp.asarray([[1.0, 1.0, 0.0, 0.0]], jnp.float32)
    base_v = {"params": {"proj": {"kernel": jnp.zeros((4, 4), jnp.float32).at[0, 0].set(1.0)}}}
    ad_f16 = LoRA(rank=1, alpha=1.0, modules=("proj",)).apply(dense_f16, base_v, key=0)
    ad_v = {**ad_f16.variables, "params": {"proj": {
        "lora_A": jnp.zeros((4, 1), jnp.float32).at[1, 0].set(1.0),
        "lora_B": jnp.zeros((1, 4), jnp.float32).at[0, 0].set(2.0**-12),
    }}}
    with (jax.default_matmul_precision("F32_F32_F32"), generation.assumed("sm103"),
          generation.chosen(low_rank="fused"), generation.routes() as rts_f16):
        y_fused = jax.jit(ad_f16.model.apply)(ad_v, x1)
        y_jvp, dy_jvp = jax.jit(lambda x_in: jax.jvp(
            lambda z: ad_f16.model.apply(ad_v, z), (x_in,), (x_in,)))(x1)
    assert any(r.choice == "low_rank" and r.kernel == "fused" for r in rts_f16), rts_f16
    assert float(y_fused[0, 0]) == 1.0, float(y_fused[0, 0])
    assert float(y_jvp[0, 0]) == 1.0 and float(dy_jvp[0, 0]) == 1.0, (float(y_jvp[0, 0]), float(dy_jvp[0, 0]))
    # Base=1 in col 0, adapter=2^-8+2^-12 via col 2 (different TP shards on tensor=2): single F16 sum
    # rounds to BF16 midpoint (1+2^-8 -> even 1.0), whereas split per-shard FP32 psum rounds to 1+2^-7.
    k_b = jnp.zeros((4, 4), jnp.bfloat16).at[0, 0].set(1.0)
    a_b = jnp.zeros((4, 1), jnp.bfloat16).at[0, 0].set(2.0**-8 + 2.0**-12)
    b_b = jnp.zeros((1, 4), jnp.bfloat16).at[0, 2].set(1.0)
    x_b = jnp.zeros((1, 4), jnp.bfloat16)
    ct_b = jnp.asarray([[1.0, 0.0, 1.0, 0.0]], jnp.bfloat16)
    with generation.assumed("sm103"), generation.chosen(low_rank="fused"):
        _, pull_b = jax.vjp(
            lambda z: low_rank.low_rank(
                z, k_b, a_b, b_b, 1.0, out_dtype=jnp.bfloat16,
                precision=jax.lax.DotAlgorithmPreset.F16_F16_F16),
            x_b)
        (dx_b,) = jax.jit(pull_b)(ct_b)
    assert float(dx_b[0, 0]) == 1.0, float(dx_b[0, 0])
    with jax.set_mesh(tp_cpu), generation.chosen(low_rank="fused"):
        _, pull_tp = jax.vjp(
            lambda z: low_rank.low_rank(
                z, jax.device_put(k_b, c_col), jax.device_put(a_b, c_rep),
                jax.device_put(b_b, c_col), 1.0, out_dtype=jnp.bfloat16,
                precision=jax.lax.DotAlgorithmPreset.F16_F16_F16),
            jax.device_put(x_b, c_rep))
        (dx_tp,) = jax.jit(pull_tp)(jax.device_put(ct_b, c_col))
    assert float(dx_tp[0, 0]) == 1.0, float(dx_tp[0, 0])


def _check_train_2710_lora_and_scaled_contracts(ad_bf):
    """Witness Train 2710 contracts: 2D Explicit `(fsdp=2, tensor=2)` `reduced={'fsdp'}` in `low_rank`
    (21649), forward-plain `down_case` + fused-hook `down_adapted` without `rime.swiglu` (21647/21648), and
    genuine FP32 tokens -> BF16 compute multiply-before-narrowing in forward and `dW` (21646)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.distributed.placement import MeshSpec
    from dew.lora import LoRA
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.moe import ExpertMLP

    mesh_2d = MeshSpec(fsdp=2, tensor=2).build(generation.compile_only_gpus("sm103", 4, 268 << 30))
    exp_2d = Mesh(mesh_2d.devices, mesh_2d.axis_names,
                  axis_types=(AxisType.Explicit,) * len(mesh_2d.axis_names))
    g2_x = NamedSharding(exp_2d, P("fsdp", None))
    g2_col_red = NamedSharding(exp_2d, P(None, "tensor", reduced=frozenset({"fsdp"})))
    g2_a_red = NamedSharding(exp_2d, P(None, None, reduced=frozenset({"fsdp"})))
    v_2d = {
        "frozen": {"proj": {"kernel": jax.ShapeDtypeStruct((128, 256), jnp.bfloat16, sharding=g2_col_red)}},
        "params": {"proj": {
            "lora_A": jax.ShapeDtypeStruct((128, 16), jnp.bfloat16, sharding=g2_a_red),
            "lora_B": jax.ShapeDtypeStruct((16, 256), jnp.bfloat16, sharding=g2_col_red),
        }},
    }
    x_2d = jax.ShapeDtypeStruct((32, 128), jnp.bfloat16, sharding=g2_x)
    def _loss_2d(v, x_):
        return jnp.sum(jnp.asarray(ad_bf.model.apply(v, x_)).astype(jnp.float32))

    with (jax.set_mesh(exp_2d), generation.assumed("sm103"), generation.chosen(low_rank="fused"),
          generation.routes() as routes_2d):
        out_2d = jax.eval_shape(ad_bf.model.apply, v_2d, x_2d)
        low_2d = jax.jit(ad_bf.model.apply).lower(v_2d, x_2d)
        (_, (gv_2d, gx_2d)) = jax.eval_shape(jax.value_and_grad(_loss_2d, argnums=(0, 1)), v_2d, x_2d)
        low_2d_vg = jax.jit(jax.value_and_grad(_loss_2d, argnums=(0, 1))).lower(v_2d, x_2d)
    assert out_2d.sharding.spec == P("fsdp", "tensor"), out_2d.sharding
    assert gx_2d.sharding.spec == P("fsdp", None), gx_2d.sharding
    assert gv_2d["frozen"]["proj"]["kernel"].sharding.spec == P(None, "tensor", unreduced=frozenset({"fsdp"}))
    assert gv_2d["params"]["proj"]["lora_A"].sharding.spec == P(None, None, unreduced=frozenset({"fsdp"}))
    assert gv_2d["params"]["proj"]["lora_B"].sharding.spec == P(None, "tensor", unreduced=frozenset({"fsdp"}))
    assert any(r.choice == "low_rank" and r.kernel == "fused" for r in routes_2d), routes_2d
    g2_calls = [c for c in kernel_calls(low_2d, unrun=True) if c.kind == "rime" and c.name == "gemm"]
    assert len(g2_calls) >= 2 and all(shape[-1] == 128 for c in g2_calls for shape, _ in c.signature[1])
    g2_vg_calls = [c for c in kernel_calls(low_2d_vg, unrun=True) if c.kind == "rime" and c.name == "gemm"]
    assert len(g2_vg_calls) > len(g2_calls) and any("hook" in c.config for c in g2_vg_calls), g2_vg_calls

    class _DownAdapted(nn.Module):
        @nn.compact
        def __call__(self, x_v, w_v, idx_v):
            return ExpertMLP(num_experts=4, hidden_features=HIDDEN, out_features=FEATURES,
                             dtype=jnp.bfloat16, name="experts")(x_v, w_v, idx_v)

    em = _DownAdapted()
    xm = jax.ShapeDtypeStruct((32, FEATURES), jnp.bfloat16)
    wm = jax.ShapeDtypeStruct((32, 2), jnp.float32)
    im = jax.ShapeDtypeStruct((32, 2), jnp.int32)
    vm = nn.unbox(jax.eval_shape(em.init, jax.random.key(0), xm, wm, im))
    ad_down = LoRA(rank=16, modules=("experts.gate_proj", "experts.down_proj")).apply(em, vm, key=5)
    v_down = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), ad_down.variables)
    with (generation.assumed("sm103"), generation.chosen(gated_mlp="adapted_fused"),
          generation.routes() as routes_da):
        low_da = jax.jit(jax.value_and_grad(
            lambda v, x_, w_, i_: jnp.sum(
                jnp.asarray(ad_down.model.apply(v, x_, w_, i_)).astype(jnp.float32))
        )).lower(v_down, xm, wm, im)
    assert any(r.choice == "gated_mlp" and r.kernel == "adapted_fused" for r in routes_da), routes_da
    assert not any(c.kind == "rime" and c.name == "swiglu" for c in kernel_calls(low_da, unrun=True))

    sc_bf = ExpertMLP(num_experts=1, hidden_features=4, out_features=2, scale_inputs=True,
                      dtype=jnp.bfloat16)
    x_f32 = jnp.full((1, 2), 1.0 + 2.0**-9, jnp.float32)
    w_f32 = jnp.full((1, 1), 1.0 + 2.0**-9, jnp.float32)
    i_one = jnp.zeros((1, 1), jnp.int32)
    eye_g = jnp.zeros((1, 2, 4), jnp.bfloat16).at[0, 0, 0].set(32.0)
    eye_u = jnp.zeros((1, 2, 4), jnp.bfloat16).at[0, 0, 0].set(1.0)
    eye_d = jnp.zeros((1, 4, 2), jnp.bfloat16).at[0, 0, 0].set(2.0**-5)
    v_sc = {"params": {"gate_proj": {"kernel": eye_g}, "up_proj": {"kernel": eye_u},
                       "down_proj": {"kernel": eye_d}}}
    (_, out_sc), grad_sc = jax.jit(jax.value_and_grad(
        lambda v: (jnp.sum(o := jnp.asarray(sc_bf.apply(v, x_f32, w_f32, i_one)).astype(jnp.float32)), o),
        has_aux=True))(v_sc)
    expected_scaled = float(jnp.asarray((1.0 + 2.0**-9) ** 2, jnp.bfloat16))
    expected_out = float(jnp.asarray(expected_scaled * expected_scaled, jnp.bfloat16))
    assert expected_scaled == 1.0 + 2.0**-7 and float(out_sc[0, 0]) == expected_out, (
        float(out_sc[0, 0]), expected_out)
    assert float(grad_sc["params"]["up_proj"]["kernel"][0, 0, 0]) == expected_out, grad_sc
    # `pair_case` forwards `prologue` and its side specs so `GatedCase.launch_refusal()` reflects
    # `grouped_matmul` prologue admission (declined when `not ROUTED_PROLOGUE_A`, admitted on `rc.19+`).
    from dew._rime.composites import gemm as rime_gemm
    from dew.nn.gated_mlp import grouped_case
    from dew.nn.kernels.hooks import Hook, Side
    from dew.nn.moe import _scaled

    sc_case = grouped_case(
        jax.ShapeDtypeStruct((32, FEATURES), jnp.bfloat16),
        (jax.ShapeDtypeStruct((4, FEATURES, HIDDEN), jnp.bfloat16),
         jax.ShapeDtypeStruct((4, HIDDEN, FEATURES), jnp.bfloat16)),
        None, ("swiglu", None), whole=True,
        group_sizes=jax.ShapeDtypeStruct((4,), jnp.int32),
        gather=jax.ShapeDtypeStruct((64,), jnp.int32),
        prologue=Hook(_scaled, (Side(jax.ShapeDtypeStruct((64,), jnp.bfloat16), ("rows",)),)),
    )
    with generation.assumed("sm103"):
        sc_refusal = sc_case.launch_refusal()
    if not rime_gemm.ROUTED_PROLOGUE_A:
        assert sc_refusal is not None, "row-addressed gathered prologue must refuse without ROUTED_PROLOGUE_A"
    else:
        assert sc_refusal is None, sc_refusal


@pytest.mark.mesh(devices=2)
def test_low_rank_f16_precision_and_explicit_tp_column_sharding():
    """`low_rank` preserves single-accumulation declared dot arithmetic (`F16_F16_F16`, row 21609) and runs
    per-shard base+rank GEMMs with co-located `plus_prior` on column-sharded Explicit TP (`Kernels(low_rank=
    'fused')`, row 21610)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
    from reference_error import assert_rows_near

    from dew.distributed.placement import MeshSpec
    from dew.lora import LoRA
    from dew.nn.dense import Dense
    from dew.nn.kernels import low_rank
    from dew.nn.kernels.lowered import kernel_calls

    class _Linear(nn.Module):
        features: int
        dtype: object
        precision: object = None

        @nn.compact
        def __call__(self, x_in):
            return Dense(self.features, use_bias=False, dtype=self.dtype,
                         precision=self.precision, name="proj")(x_in)

    cpu_raw = MeshSpec(tensor=2).build(jax.devices()[:2])
    tp_cpu = Mesh(cpu_raw.devices, cpu_raw.axis_names,
                  axis_types=(AxisType.Explicit,) * len(cpu_raw.axis_names))
    c_rep, c_col = NamedSharding(tp_cpu, P()), NamedSharding(tp_cpu, P(None, "tensor"))
    _check_low_rank_f16_precision(_Linear, tp_cpu, c_rep, c_col)

    # Row 21610: BF16 LoRA Dense with column-sharded base+B on Explicit `MeshSpec(tensor=2)` runs fused
    # per-shard on `sm103` (zero `KernelRefused`, zero all-gather) and matches 1-device forward + backward.
    dense_bf = _Linear(256, jnp.bfloat16)
    rng = np.random.default_rng(21610)
    x_bf = jnp.asarray(rng.standard_normal((32, 128)) * 0.2, jnp.bfloat16)
    ct_bf = jnp.asarray(rng.standard_normal((32, 256)), jnp.float32)
    v_bf = nn.unbox(dense_bf.init(jax.random.key(0), x_bf))
    ad_bf = LoRA(rank=16, alpha=16.0, modules=("proj",)).apply(dense_bf, v_bf, key=1)
    ad_bf_v = {**ad_bf.variables, "params": {"proj": {
        "lora_A": jnp.asarray(rng.standard_normal((128, 16)) * 0.1, jnp.bfloat16),
        "lora_B": jnp.asarray(rng.standard_normal((16, 256)) * 0.1, jnp.bfloat16),
    }}}
    gpu_raw = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", 2, 268 << 30))
    tp_gpu = Mesh(gpu_raw.devices, gpu_raw.axis_names,
                  axis_types=(AxisType.Explicit,) * len(gpu_raw.axis_names))
    g_rep, g_col = NamedSharding(tp_gpu, P()), NamedSharding(tp_gpu, P(None, "tensor"))
    v_gpu = {
        "frozen": {"proj": {"kernel": jax.ShapeDtypeStruct((128, 256), jnp.bfloat16, sharding=g_col)}},
        "params": {"proj": {
            "lora_A": jax.ShapeDtypeStruct((128, 16), jnp.bfloat16, sharding=g_rep),
            "lora_B": jax.ShapeDtypeStruct((16, 256), jnp.bfloat16, sharding=g_col),
        }},
    }
    x_gpu = jax.ShapeDtypeStruct((32, 128), jnp.bfloat16, sharding=g_rep)
    with (jax.set_mesh(tp_gpu), generation.assumed("sm103"), generation.chosen(low_rank="fused"),
          generation.routes() as routes):
        low_tp = jax.jit(ad_bf.model.apply).lower(v_gpu, x_gpu)
    assert any(r.choice == "low_rank" and r.kernel == "fused" for r in routes), routes
    gemm_calls = [c for c in kernel_calls(low_tp, unrun=True) if c.kind == "rime" and c.name == "gemm"]
    assert len(gemm_calls) >= 2 and any("hook" in c.config for c in gemm_calls), gemm_calls
    assert all(shape[-1] == 128 for c in gemm_calls for shape, _ in c.signature[1]), gemm_calls
    _check_train_2710_lora_and_scaled_contracts(ad_bf)

    def loss_fn(p_in, k_in, x_in):
        y = low_rank.low_rank(x_in, k_in, p_in["a"], p_in["b"], 1.0, out_dtype=jnp.bfloat16)
        return jnp.sum(y.astype(jnp.float32) * ct_bf), y

    p_ref = {"a": ad_bf_v["params"]["proj"]["lora_A"], "b": ad_bf_v["params"]["proj"]["lora_B"]}
    k_ref = ad_bf_v["frozen"]["proj"]["kernel"]
    (_, y_ref), g_ref = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(
        p_ref, k_ref, x_bf)
    p_tp = {"a": jax.device_put(p_ref["a"], c_rep), "b": jax.device_put(p_ref["b"], c_col)}
    k_tp, x_tp = jax.device_put(k_ref, c_col), jax.device_put(x_bf, c_rep)
    with jax.set_mesh(tp_cpu):
        (_, y_tp), g_tp = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True))(
            p_tp, k_tp, x_tp)
    np.testing.assert_array_equal(np.asarray(y_tp), np.asarray(y_ref))
    for gg, wg in zip(jax.tree.leaves(g_tp), jax.tree.leaves(g_ref), strict=True):
        assert_rows_near(np.asarray(gg, np.float32), np.asarray(wg, np.float32),
                         "tp_low_rank_grad", scaled=1e-2)


@pytest.mark.parametrize("generation_name", generations("sm90", "sm103"))
def test_experts_gated_by_situ_run_fused_as_their_products_apart(generation_name):
    """A mixture whose experts SiTU gates (Kimi K3's, Inkling 2's) forms its gate, up and activation in one
    paired launch where the fused MLP is named, its output and gradients on par with the products apart
    (check 1)."""
    from dew.nn.moe import ExpertMLP

    experts, tokens, chosen = 6, 48, 2
    layer = ExpertMLP(num_experts=experts, hidden_features=HIDDEN, out_features=FEATURES, activation=SITU,
                      dtype=jnp.bfloat16)
    choice = np.random.default_rng(3)
    indices = jnp.asarray(np.stack([choice.permutation(experts)[:chosen] for _ in range(tokens)]), jnp.int32)
    weights = jnp.asarray(choice.dirichlet(np.ones(chosen), tokens), jnp.float32)

    def draw(seed):
        rng = np.random.default_rng(seed)
        banks = {name: {"kernel": jnp.asarray(rng.normal(size=(experts, *shape)) / np.sqrt(shape[0]),
                                              jnp.bfloat16)}
                 for name, shape in (("gate_proj", (FEATURES, HIDDEN)), ("up_proj", (FEATURES, HIDDEN)),
                                     ("down_proj", (HIDDEN, FEATURES)))}
        return (banks, *(jnp.asarray(rng.normal(size=(tokens, FEATURES)), jnp.bfloat16) for _ in range(2)))

    def named(choices):
        def run(banks, x):
            with (generation.assumed(generation_name), generation.chosen(**choices),
                  generation.routes() as routes):
                out = layer.apply({"params": banks}, x, weights, indices)
            assert {route.kernel for route in routes if route.choice == "gated_mlp"} == {choices["gated_mlp"]}
            return out
        return with_gradients(run)

    def exact(banks, x):
        wide = jax.tree.map(lambda each: each.astype(jnp.float64), (banks, x))
        return layer.clone(dtype=jnp.float64).apply({"params": wide[0]}, wide[1], weights, indices)

    assert_as_exact(named({"gated_mlp": "fused", "grouped_matmul": "rime"}),
                    jax.jit(named({"gated_mlp": "apart"})), draw, "fused SiTU experts", seeds=SEEDS,
                    truth_fn=with_gradients(exact))
