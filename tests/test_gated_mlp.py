"""The fused gated MLP (`dew.nn.gated_mlp`): its products, and its selector's call site in `GatedMLP`."""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, generations
from reference_error import assert_as_exact, with_gradients

from dew.nn import activations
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


@COMPILES_ON_CPU
def test_a_tensor_split_expert_mlp_scaling_its_inputs_reads_each_routed_row_where_it_lies():
    """A bf16 `ExpertMLP(scale_inputs=True)` of two routes a token on two sm103s of a tensor axis, compiled:
    its gate and up run Rime's grouped launch over the tokens' rows gathered in place
    (`gather_mode="gathered_rows"`), each routed slot's input scale read at its slot
    (`routed_prologue_a`), and the compiled program gathers no routed rows `[routes, features]` of its own
    (row 21661)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.moe import ExpertMLP
    from dew.nn.sharding import boxed, boxed_axes, placing
    from dew.telemetry import hlo
    from dew.training import Layout, MeshSpec

    tokens, routes = 32, 2
    layer = ExpertMLP(num_experts=4, hidden_features=HIDDEN, out_features=FEATURES, scale_inputs=True,
                      dtype=jnp.bfloat16)
    shapes = (jax.ShapeDtypeStruct((tokens, FEATURES), jnp.bfloat16),
              jax.ShapeDtypeStruct((tokens, routes), jnp.float32),
              jax.ShapeDtypeStruct((tokens, routes), jnp.int32))
    abstract = jax.eval_shape(layer.init, jax.random.key(0), *shapes)
    axes, layout = boxed_axes(abstract), Layout(min_shard=1)
    mesh = MeshSpec(tensor=2).build(generation.compile_only_gpus("sm103", 2, 268 << 30))
    whole = NamedSharding(mesh, PartitionSpec())
    with boxed(axes):
        placed = layout.shardings(mesh, nn.unbox(abstract))
    variables = jax.tree.map(lambda leaf, sharding: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                                                          sharding=sharding),
                             nn.unbox(abstract), placed)
    inputs = [jax.ShapeDtypeStruct(each.shape, each.dtype, sharding=whole) for each in shapes]
    with (jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), placing(layout), boxed(axes),
          generation.assumed("sm103")):
        lowered = jax.jit(layer.apply).lower(variables, *inputs)
    launches = [call.config for call in kernel_calls(lowered, unrun=True) if call.kind == "rime"
                and call.name == "grouped_gmm"]
    assert any('gather_mode = "gathered_rows"' in config and "prologue_a =" in config
               and "routed_prologue_a = true" in config for config in launches), launches
    module, = hlo.compiled_modules(lowered.compile())
    gathered = [op.name for op in hlo.instructions(module) if op.opcode == "gather"
                and tuple(op.proto.shape.dimensions) == (tokens * routes, FEATURES)]
    assert not gathered, gathered
