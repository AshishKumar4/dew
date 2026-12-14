"""The fused gated MLP (`dew.nn.gated_mlp`): its products on the GEMM template's rules for a formed operand
interpreted as a GPU on a CPU (its training step compiled within resources and under remat:
tests/test_gemm_formed.py), and its selector's call site in `GatedMLP`."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, generations, lowers
from reference_error import assert_as_exact, with_gradients
from test_gemm_formed import FEATURES, HIDDEN, _draw

from dew.nn import activations
from dew.nn.gated_mlp import fused_products, wide_products
from dew.nn.kernels import generation

SEEDS = 8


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


def test_a_gated_mlps_case_runs_at_the_dtype_its_products_run_and_its_price_routes_it():
    """Price the actual product dtype and retained outputs. The unbiased H100 layer
    and ordinary Blackwell training fuse. Bias or an explicit separate route keeps them apart."""
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.gated_mlp import _paired_cheaper, gated_case
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import recomputing
    from tools.timing_cases import DENSE, TOKENS

    x = jnp.zeros((2, 64, FEATURES), jnp.bfloat16)
    for dtype, runs in ((None, jnp.float32), (jnp.bfloat16, jnp.bfloat16)):
        layer = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=dtype)
        bound = layer.bind(layer.init(jax.random.key(0), x.astype(jnp.float32)))
        assert gated_case(x, (bound.gate_proj, bound.up_proj, bound.down_proj), "swiglu").dtype == runs, dtype

    def routes_of(layer, rows=x, *, choice=None, **named):
        params = jax.eval_shape(layer.init, jax.random.key(0), rows)
        with generation.assumed("sm90"), generation.chosen(**named), generation.routes() as routes:
            jax.eval_shape(layer.apply, params, rows)
        return sorted((route.choice, route.kernel) for route in routes if (route.choice == "gated_mlp") == (
            choice == "gated_mlp"))

    plain = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16)
    assert routes_of(plain, gated_mlp="apart") == routes_of(plain.clone(gate_multiplier=0.5))
    hidden, depth = DENSE["qwen3.5-4b down"]
    step = GatedMLP(hidden_features=hidden, out_features=depth, dtype=jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((TOKENS, depth), jnp.bfloat16)
    _paired_cheaper.cache_clear()
    with jax.default_matmul_precision("default"):
        routed = [routes_of(layer, rows, choice="gated_mlp")
                  for layer in (step, step, step.clone(use_bias=True))]
    assert routed == [[("gated_mlp", "fused")]] * 2 + [[("gated_mlp", "apart")]], routed
    assert _paired_cheaper.cache_info().misses == 1
    with jax.default_matmul_precision("highest"):
        routes_of(step, rows, choice="gated_mlp")
    assert _paired_cheaper.cache_info().misses == 2
    # A plain recompute context supplies no retained product. Training a decoder without
    # a checkpoint keeps the down projection's input, so its producer can write it.
    with jax.default_matmul_precision("default"), recomputing(()):
        assert routes_of(step, rows, choice="gated_mlp") == [("gated_mlp", "apart")]
    decoder = CausalTransformer(vocab_size=64, num_layers=1, emb_features=depth, mlp_features=hidden,
                                num_heads=16, head_dim=128, max_seq_len=128, dtype=jnp.bfloat16)
    block, = decoder.counted_blocks()
    batch = rows.update(shape=(TOKENS // 128, 128, depth))
    params = jax.eval_shape(block.init, jax.random.key(0), batch)
    with generation.assumed("sm103"), jax.default_matmul_precision("default"), generation.routes() as routes:
        jax.eval_shape(lambda p, x: block.apply(p, x, train=True), params, batch)
    assert [r.kernel for r in routes if r.choice == "gated_mlp"] == ["fused"]


@pytest.mark.parametrize("products", [fused_products, wide_products], ids=["paired", "wide"])
def test_the_gated_mlp_retains_the_named_down_input(products):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import Residual, recomputing

    rows, gate, up, down, _ = _draw(0)
    name = Residual.GATED_PRODUCT

    def block(x, gate, up, down):
        with recomputing((), retained=(name,)):
            return products(x, (gate, up, down), "swiglu")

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


def _wide_rematted(rows, gate, up, down):
    """`wide_products` under `minimal` remat through its `jax.checkpoint` boundary, as a decoder runs it."""
    from dew.nn.residuals import recomputing

    policy, recomp, retained = _minimal_remat()

    def block(r, g, u, d):
        with recomputing(recomp, retained=retained):
            return wide_products(r, (g, u, d), "swiglu")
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


def test_wide_mlp_under_minimal_remat_through_xla_holds_check_1_as_one_program_on_every_generation():
    """Under `minimal` remat with XLA's products the wide form is one program on sm80, sm90 and sm100, so it
    holds check 1 once for all three."""
    from jax.extend.core import ClosedJaxpr

    from dew.algebra.terms import jaxpr_digest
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
        # Each program's structure (its equations, parameters and nested programs, `jaxpr_digest`'s digest,
        # which names each trace's own callables by place alone) and the constants it captures by value.
        with generation.assumed(name), generation.chosen(grouped_matmul="xla"):
            programs[name] = [(jaxpr_digest(closed)[0], constants(closed)) for closed in (
                jax.make_jaxpr(fn)(*drawn) for fn in (with_gradients(_wide_rematted), _hvp(_wide_rematted)))]
    assert programs["sm90"] == programs["sm80"] == programs["sm100"]
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="xla"):
        _held_to_check_1(_wide_rematted, "wide swiglu minimal remat checkpoint")


@pytest.mark.parametrize("generation_name", generations("sm90", "sm100", "sm103"))
def test_the_retained_paired_mlp_holds_check_1_on_each_generations_template(generation_name):
    """The paired gate and up product with its retained SwiGLU epilogue (`fused_products` with the gated
    product retained: a decoder's training under no checkpoint, which keeps it), on each generation's
    template launches, holds check 1 on its value, every first-order gradient and forward-over-reverse."""
    from dew.nn.residuals import Residual, recomputing

    def retained(r, g, u, d):
        with recomputing((), retained=(Residual.GATED_PRODUCT,)):
            return fused_products(r, (g, u, d), "swiglu", interpret_on_cpu=True)

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _held_to_check_1(retained, f"retained paired swiglu mosaic on {generation_name}")
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90", "sm100"))
def test_wide_mlp_under_minimal_remat_holds_check_1_and_saves_wide_residual_only(generation_name):
    """Under `minimal` remat (saving gate/up while recomputing `Residual.GATED_PRODUCT`), `wide_products`
    on each generation's template launches holds check 1 on value, all first-order gradients and
    forward-over-reverse, its checkpoint saving only the wide `[rows, 2 * hidden]` residual."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import recomputing

    _, recomp, retained = _minimal_remat()
    rows, gate, up, down, _ = _draw(0)
    with generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"):
        kept = saved_residuals(_wide_rematted, rows, gate, up, down)
    shapes = {aval.shape for aval, _ in kept if isinstance(aval, ShapedArray)}
    assert (rows.shape[0], 2 * gate.shape[-1]) in shapes
    assert (rows.shape[0], gate.shape[-1]) not in shapes

    def minimal_wide(r, g, u, d):
        with recomputing(recomp, retained=retained):
            return wide_products(r, (g, u, d), "swiglu", interpret_on_cpu=True)

    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          generation.routes() as routes):
        _held_to_check_1(minimal_wide, f"wide swiglu minimal remat mosaic on {generation_name}")
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}


def test_a_wide_mlps_training_multiplies_its_16_bit_operands_in_16_bits():
    """Row 1958: every product of the wide form's sm80 reverse takes 16-bit operands."""
    from dew.nn.mlp import GatedMLP
    from dew.nn.programs import equations
    from dew.nn.residuals import recomputing

    layer = GatedMLP(hidden_features=256, out_features=128, activation="swiglu", dtype=jnp.bfloat16)
    rows = jnp.ones((64, 128), jnp.bfloat16)
    params = jax.eval_shape(layer.init, jax.random.key(0), rows)

    def train(params, rows):
        y, pull = jax.vjp(layer.apply, params, rows)
        return pull(y)

    with (generation.assumed(generation.gpu_target("sm80")), generation.chosen(gated_mlp="wide"),
          recomputing(())):
        program = jax.make_jaxpr(train)(params, rows)
    products = [equation for equation in equations(program.jaxpr)
                if equation.primitive is jax.lax.dot_general_p]
    assert products
    for equation in products:
        assert all(atom.aval.dtype == jnp.bfloat16 for atom in equation.invars), equation


@COMPILES_ON_CPU
@pytest.mark.parametrize("target", ["sm90", "sm80"])
def test_wide_mlp_minimal_remat_lowers_one_wide_forward_gemm(target):
    """At Qwen3.5-4B width under `minimal` remat, `wide_products` runs one wide forward GEMM (never
    recomputing the 18,432-wide GEMM in backward) and one plain down dX; forward-only minimal decode
    writes only the narrowed `[rows, hidden]` output."""
    from kernel_compile import lowered_for

    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing
    from tools.timing_cases import DENSE, TOKENS

    hidden, depth = DENSE["qwen3.5-4b down"]
    layer = GatedMLP(hidden_features=hidden, out_features=depth, activation="swiglu", dtype=jnp.bfloat16)
    policy = REMAT_POLICIES["minimal"]
    recomp = recomputed_inside(policy)
    retained = (*policy.save, *policy.offload)

    def forward(params, rows):
        with recomputing(recomp, retained=retained):
            return layer.apply(params, rows)

    rematted = jax.checkpoint(forward, policy=policy.checkpoint_policy())

    def pullback(params, rows, dy):
        val, pull = jax.vjp(rematted, params, rows)
        return val, pull(dy)

    def minimal_decode(params, rows):
        with recomputing(recomp, retained=()):
            return layer.apply(params, rows)

    x = jax.ShapeDtypeStruct((TOKENS, depth), jnp.bfloat16)
    params = {"params": {f"{n}_proj": {"kernel": jax.ShapeDtypeStruct(s, jnp.bfloat16)}
                         for n, s in (("gate", (depth, hidden)), ("up", (depth, hidden)),
                                      ("down", (hidden, depth)))}}
    with generation.chosen(gated_mlp="wide"):
        if target == "sm80":
            def ordinary(params, rows, dy):
                with recomputing(()):
                    y, pull = jax.vjp(layer.apply, params, rows)
                    return y, pull(dy)

            for child in ({}, {"grouped_matmul": "mosaic"}):
                with generation.chosen(**child):
                    dense = kernel_launches(lowered_for(ordinary, (params, x, x), target))
                assert sum(n for c, n in dense if c.kind == "mosaic_gpu") == 1, dense
                assert any(c.name and "swiglu_backward" in c.name for c, _ in dense), dense
            # A clamped activation uses both wide and down Mosaic products, on the ordinary rung and on
            # one retaining the gated product. A checkpoint outside the layer's choice must not retrace
            # either forward launch against the standalone XLA rule.
            clamped = layer.clone(swiglu_limit=7.0)
            for saved in ((), (Residual.GATED_PRODUCT,)):
                def remat_train(params, rows, dy, saved=saved):
                    def block(p, x):
                        with recomputing((), retained=saved):
                            return clamped.apply(p, x)

                    policy = jax.checkpoint_policies.save_only_these_names(*saved)
                    y, pull = jax.vjp(jax.checkpoint(block, policy=policy), params, rows)
                    return y, pull(dy)

                remat_calls = kernel_launches(lowered_for(remat_train, (params, x, x), target))
                for width, outputs in ((depth, 2 * hidden), (hidden, depth)):
                    assert any(c.kind == "mosaic_gpu" and (TOKENS, width) in c.operands
                               and (1, width, outputs) in c.operands for c, _ in remat_calls), (
                        saved, remat_calls)
        launches = kernel_launches(lowered_for(pullback, (params, x, x), target))
        eval_launches = kernel_launches(lowered_for(rematted, (params, x), target))
        decode_launches = kernel_launches(lowered_for(minimal_decode, (params, x), target))
    wide_fwd_runs = sum(times for c, times in launches if c.kind == "mosaic_gpu"
                        and (TOKENS, depth) in c.operands and (1, depth, 2 * hidden) in c.operands)
    assert wide_fwd_runs == 1, launches
    down_dx = [(c, times) for c, times in launches if c.kind == "mosaic_gpu"
               and (1, hidden, depth) in c.operands and (TOKENS, depth) in c.operands
               and c.signature is not None and any(s == (TOKENS, hidden) for s, _ in c.signature[1])]
    assert sum(times for _, times in down_dx) == 1, down_dx
    assert all(c.operands.count((TOKENS, hidden)) == 0 for c, _ in down_dx), down_dx
    assert all(c.signature is not None and len(c.signature[1]) == 1 for c, _ in down_dx), down_dx
    for label, fwd_launches in (("minimal-eval", eval_launches), ("minimal-decode", decode_launches)):
        wide_fwd = [(c, times) for c, times in fwd_launches if c.kind == "mosaic_gpu"
                    and (TOKENS, depth) in c.operands and (1, depth, 2 * hidden) in c.operands]
        assert sum(times for _, times in wide_fwd) == 1, (label, wide_fwd)
        assert wide_fwd[0][0].signature is not None
        assert wide_fwd[0][0].signature[1] == (((TOKENS, hidden), "bf16"),), (
            label, wide_fwd[0][0].signature)


@COMPILES_ON_CPU
def test_hopper_production_fused_mlp_uses_chained_dx_and_plain_down_dx():
    """At Hopper Qwen3.5-4B width, fused MLP training compiles spill-free, uses plain down dX matching
    the standalone down-dX tile, and uses 1-accumulator `chained` gate+up dX matching the standalone
    gate-dX tile (never 2-accumulator `joined` or tile-shrinking pulled down dX)."""
    from fla_gdn_support import KernelCase
    from kernel_compile import compile_mosaic_kernels, lowered_for, mosaic_failures

    from dew.nn.backbones.decoder_block import REMAT_POLICIES, recomputed_inside
    from dew.nn.kernels import gemm, tuning
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.kernels.templates.gemm import tiling
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing
    from tools.timing_cases import DENSE, TOKENS

    hidden, depth = DENSE["qwen3.5-4b down"]
    layer = GatedMLP(hidden_features=hidden, out_features=depth, activation="swiglu", dtype=jnp.bfloat16)
    x = jax.ShapeDtypeStruct((TOKENS, depth), jnp.bfloat16)
    params = {"params": {f"{n}_proj": {"kernel": jax.ShapeDtypeStruct(s, jnp.bfloat16)}
                         for n, s in (("gate", (depth, hidden)), ("up", (depth, hidden)),
                                      ("down", (hidden, depth)))}}

    # Compile first so Mosaic dumps fresh PTX before in-process module caching.
    def retained_step(params, rows, dy):
        with recomputing((), retained=(Residual.GATED_PRODUCT,)):
            val, pull = jax.vjp(layer.apply, params, rows)
            return val, pull(dy)

    with generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"):
        found = compile_mosaic_kernels(
            [KernelCase("sm90 fused 4b train", lambda: (retained_step, (params, x, x)))], "sm90")
    assert found and not mosaic_failures(found), "\n".join(mosaic_failures(found))

    def plain_dx_tile(lhs_shape: tuple[int, int], rhs_shape: tuple[int, int]) -> tiling.Tiles:
        lhs = jax.ShapeDtypeStruct(lhs_shape, jnp.bfloat16)
        rhs = jax.ShapeDtypeStruct(rhs_shape, jnp.bfloat16)
        with generation.chosen(grouped_matmul="mosaic"), tuning.seen() as plain_seen:
            lowered_for(lambda a, b: gemm.gemm(a, b, None, transpose_rhs=True, out_dtype=jnp.bfloat16),
                        (lhs, rhs), "sm90")
        (obs,) = plain_seen
        assert isinstance(obs.config, tiling.Tiles), obs.config
        return obs.config

    plain_down_tile = plain_dx_tile((TOKENS, depth), (hidden, depth))
    plain_gate_tile = plain_dx_tile((TOKENS, hidden), (depth, hidden))

    for rung in ("minimal", "ordinary", "retained"):
        minimal = rung == "minimal"
        policy = REMAT_POLICIES["minimal"] if minimal else None
        recomp = recomputed_inside(policy)
        retained = (Residual.GATED_PRODUCT,) if rung == "retained" else (
            (*policy.save, *policy.offload) if policy is not None else ())

        def forward(params, rows, _recomp=recomp, _ret=retained):
            with recomputing(_recomp, retained=_ret):
                return layer.apply(params, rows)

        fn = jax.checkpoint(forward, policy=policy.checkpoint_policy()) if minimal else forward

        def pullback(params, rows, dy, _fn=fn):
            val, pull = jax.vjp(_fn, params, rows)
            return val, pull(dy)

        with generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"), tuning.seen() as seen:
            launches = kernel_launches(lowered_for(pullback, (params, x, x), "sm90"))
        if rung != "minimal":
            # Ordinary paired output exposes just gate and up to SwiGLU. Explicitly retaining hidden
            # instead internalizes those projections in the differentiated producer.
            paired_weights = (1, depth, hidden)
            with generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"):
                eval_launches = kernel_launches(lowered_for(fn, (params, x), "sm90"))
            arities = (1, 3) if rung == "retained" else (2, 2)
            for programs, arity in zip((eval_launches, launches), arities, strict=True):
                pair = [(call, times) for call, times in programs if call.kind == "mosaic_gpu"
                        and call.operands.count(paired_weights) == 2 and (TOKENS, depth) in call.operands
                        and any(shape == (TOKENS, hidden) for shape, _ in call.signature[1])]
                assert sum(times for _, times in pair) == 1, pair
                signature = pair[0][0].signature
                assert signature[1] == (((TOKENS, hidden), "bf16"),) * arity, pair
        down_dx = [(c, times) for c, times in launches if c.kind == "mosaic_gpu"
                   and (1, hidden, depth) in c.operands and (TOKENS, depth) in c.operands
                   and c.signature is not None and any(s == (TOKENS, hidden) for s, _ in c.signature[1])]
        assert sum(times for _, times in down_dx) == 1, (minimal, down_dx)
        assert all(c.operands.count((TOKENS, hidden)) == 0 for c, _ in down_dx), (minimal, down_dx)
        down_seen = [obs for obs in seen
                     if obs.arguments.arguments.get("trans_rhs")
                     and getattr(obs.arguments.arguments.get("tokens"), "shape", None) == (TOKENS, depth)
                     and getattr(obs.arguments.arguments.get("kernel"), "shape", None) == (1, hidden, depth)]
        assert len(down_seen) == 1 and down_seen[0].config == plain_down_tile, (minimal, down_seen)
        dx_seen = [obs for obs in seen
                   if obs.arguments.arguments.get("trans_rhs")
                   and getattr(obs.arguments.arguments.get("tokens"), "shape", None) == (TOKENS, hidden)]
        assert len(dx_seen) == 1 and dx_seen[0].arguments.arguments.get("chained"), (minimal, dx_seen)
        assert dx_seen[0].arguments.arguments.get("joined") is None, (minimal, dx_seen)
        cfg = dx_seen[0].config
        assert isinstance(cfg, tiling.Tiles), cfg
        assert (cfg.family == plain_gate_tile.family and cfg.programs >= plain_gate_tile.programs
                and cfg.block_m * cfg.block_n >= plain_gate_tile.block_m * plain_gate_tile.block_n
                and cfg.stages >= plain_gate_tile.stages), (cfg, plain_gate_tile)


@lowers("sm90")
def test_paired_dx_prefers_chained_on_aligned_depth_and_falls_back_to_joined_unaligned():
    """`_one_launch` selects 1-accumulator `chained` for equal-shape paired dX when depth is a whole
    step, and falls back cleanly to `joined` when depth is unaligned or when `layer` (`first`) is a
    traced banked-layer index."""
    from dew.nn.kernels import gemm, tuning

    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def dx_forms(width: int) -> tuple[bool, bool]:
        shapes = (jax.ShapeDtypeStruct((256, 128), jnp.bfloat16),
                  *(jax.ShapeDtypeStruct((128, width), jnp.bfloat16) for _ in range(2)))

        def loss(x, gate, up):
            g, u = gemm.gemm(x, gate, None, paired=up, out_dtype=jnp.bfloat16,
                             out_dtypes=(jnp.bfloat16, jnp.bfloat16))
            return jnp.sum(g.astype(jnp.float32) * u.astype(jnp.float32))

        with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
              jax.default_matmul_precision("default"), generation.chosen(grouped_matmul="mosaic"),
              tuning.seen() as seen):
            jax.jit(jax.grad(loss)).trace(*shapes).lower(lowering_platforms=("cuda",))
        dx = [obs.arguments.arguments for obs in seen
              if obs.arguments.arguments.get("trans_rhs")
              and obs.arguments.arguments.get("kernel") is not None]
        assert len(dx) == 1, dx
        return bool(dx[0].get("chained")), dx[0].get("joined") is not None

    assert dx_forms(256) == (True, False)
    assert dx_forms(200) == (False, True)

    def banked_loss(x, gate_bank, up_bank, sizes, first):
        g, u = gemm.gemm(x, gate_bank, sizes, paired=up_bank, layer=first, out_dtype=jnp.bfloat16,
                         out_dtypes=(jnp.bfloat16, jnp.bfloat16))
        return jnp.sum(g.astype(jnp.float32) * u.astype(jnp.float32))

    bank_shapes = (
        jax.ShapeDtypeStruct((256, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 2, 128, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 2, 128, 256), jnp.bfloat16),
        jax.ShapeDtypeStruct((2,), jnp.int32),
        jax.ShapeDtypeStruct((), jnp.int32),
    )
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          jax.default_matmul_precision("default"), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as banked_seen):
        jax.jit(jax.grad(banked_loss)).trace(*bank_shapes).lower(lowering_platforms=("cuda",))
    banked_dx = [obs.arguments.arguments for obs in banked_seen
                 if obs.arguments.arguments.get("trans_rhs")
                 and obs.arguments.arguments.get("kernel") is not None]
    assert len(banked_dx) == 1, banked_dx
    assert not banked_dx[0].get("chained") and banked_dx[0].get("joined") is not None


@lowers("sm90")
def test_keeps_tile_counts_grouped_waves_and_honors_legal_pins():
    """`_keeps_tile` counts per-group tiles on the Mosaic walk (refusing a tile drop that crosses a wave
    boundary across groups) and compares `taken()` configs so a shared legal pin keeps its epilogue."""
    from dew.nn.kernels import gemm, gemm_route, grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    def add_epilogue(acc, side):
        return acc + side

    options = {"transpose_rhs": True, "interpret_on_cpu": False, "precision": None, "dense": False,
               "first": None, "gather": None}
    bf16 = jnp.dtype(jnp.bfloat16)
    lhs_g = jax.ShapeDtypeStruct((512, 128), bf16)
    rhs_g = jax.ShapeDtypeStruct((26, 512, 128), bf16)
    sizes_g = jax.ShapeDtypeStruct((26,), jnp.int32)
    side_g = jax.ShapeDtypeStruct((512, 512), bf16)
    wide_tile = tiling.Tiles(64, 256, 64, 4, 8, warpgroups=1, cluster=1, family="wgmma")
    narrow_tile = tiling.Tiles(64, 128, 64, 4, 8, warpgroups=1, cluster=1, family="wgmma")
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        plain_call, plain_prod = gemm._gemm_call(
            lhs_g, rhs_g, sizes_g, None, (), (), None, (), (), (bf16,), several=False,
            transpose_rhs=True, interpret=False, precision=None, dense=False, paired=None, first=None,
            gather=None, scatter=None, summed_as=())
        hooked_call, hooked_prod = gemm._gemm_call(
            lhs_g, rhs_g, sizes_g, None, (), (), add_epilogue, (side_g,), (("rows", "columns"),),
            (bf16,), several=False, transpose_rhs=True, interpret=False, precision=None,
            dense=False, paired=None, first=None, gather=None, scatter=None, summed_as=())
        p_case = grouped_matmul.grouped_case(*plain_call, product=plain_prod, whole=True)
        h_case = grouped_matmul.grouped_case(*hooked_call, product=hooked_prod, whole=True)
        p_op, p_ba = p_case.call.bound[grouped_matmul.MOSAIC.name]
        h_op, h_ba = h_case.call.bound[grouped_matmul.MOSAIC.name]
        assert gemm_route._tile_waves(p_case, p_ba, wide_tile)[0] == 1
        assert gemm_route._tile_waves(h_case, h_ba, narrow_tile)[0] == 2
        with tuning.pinned({(p_op, p_op.keyed(p_ba).autotuning_cache_key): wide_tile,
                            (h_op, h_op.keyed(h_ba).autotuning_cache_key): narrow_tile}):
            assert not gemm_route._keeps_launch(
                lhs_g, rhs_g, sizes_g, add_epilogue, (side_g,), (bf16,), (), options)

        # On Qwen3.5-4B down dX, unpinned multi-side epilogue shrinks the tile and is refused, whereas a
        # shared legal pin accepted by both plain and hooked keeps the epilogue.
        dense_opts = {**options, "dense": True}
        lhs_d = jax.ShapeDtypeStruct((8192, 2560), bf16)
        rhs_d = jax.ShapeDtypeStruct((1, 9216, 2560), bf16)
        sizes_d = jax.ShapeDtypeStruct((1,), jnp.int32)
        gate_d = jax.ShapeDtypeStruct((8192, 9216), bf16)
        up_d = jax.ShapeDtypeStruct((8192, 9216), bf16)

        def pulled(acc, g, u):
            return acc * activations.silu(g) + u, acc * u

        assert not gemm_route._keeps_launch(
            lhs_d, rhs_d, sizes_d, pulled, (gate_d, up_d), (bf16, bf16), (), dense_opts)
        h_dense_call, h_dense_prod = gemm._gemm_call(
            lhs_d, rhs_d, sizes_d, None, (), (), pulled, (gate_d, up_d),
            (("rows", "columns"), ("rows", "columns")), (bf16, bf16), several=True,
            transpose_rhs=True, interpret=False, precision=None, dense=True, paired=None, first=None,
            gather=None, scatter=None, summed_as=())
        hd_case = grouped_matmul.grouped_case(*h_dense_call, product=h_dense_prod, whole=True)
        hd_op, hd_ba = hd_case.call.bound[grouped_matmul.MOSAIC.name]
        assert isinstance(hd_op, grouped_matmul.MosaicGmm)
        shared_tile = hd_op.derived(hd_ba, hd_case.call.target)
        assert shared_tile is not None
        with tuning.pinned({grouped_matmul.MosaicGmm: shared_tile}):
            assert gemm_route._keeps_launch(
                lhs_d, rhs_d, sizes_d, pulled, (gate_d, up_d), (bf16, bf16), (), dense_opts)


@lowers("sm90")
def test_a_fused_expert_mlps_paired_launch_takes_the_tile_the_pair_apart_takes():
    """A fused expert MLP's paired gate and up launch (a 256-expert bank of 2048 to 512 experts over a step's
    top-8 routed tokens, on an H100) reads its three outputs out a chunk of columns at a time, so it takes the
    tile the pair apart takes: read out whole, a consumer's registers held 64 of apart's 128 columns, which
    gathered the rows twice as often and trained the fused chain slower than apart (row 16713)."""
    from dew.nn import moe
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    module = moe.ExpertMLP(num_experts=256, hidden_features=512, out_features=2048, dtype=jnp.bfloat16)
    shapes = (jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((24576, 8), jnp.float32), jax.ShapeDtypeStruct((24576, 8), jnp.int32))
    params = jax.eval_shape(module.init, jax.random.key(0), *shapes)

    def paired_columns(named: str) -> list[int]:
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gated_mlp=named),
              tuning.seen() as seen):
            jax.eval_shape(module.apply, params, *shapes)
        tiles = [each.config for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)
                 and each.arguments.arguments.get("paired") is not None]
        return [tile.block_n for tile in tiles if isinstance(tile, tiling.Tiles)]

    assert paired_columns("fused") == paired_columns("apart") == [128]


@pytest.mark.parametrize("generation_name", generations("sm90", "sm103"))
def test_a_grouped_gated_expert_mlp_is_priced_fused_and_honors_named_and_handoff_gates(generation_name):
    """A grouped expert MLP (row 12847) is weighed by its price as its launches run it, its routed rows
    gathered and every expert's matrices read: a 256-expert bank of 2048 to 512 experts over a step's top-8
    routed tokens runs fused by default, its preference priced, never refused unweighed (row 16713). Named
    apart it runs apart; a fused piece the template refuses hands it off apart, under the template's row."""
    from dew.nn import gated_mlp

    swiglu = ("swiglu", None)
    tokens = jax.ShapeDtypeStruct((24576, 2048), jnp.bfloat16)
    routed = jax.ShapeDtypeStruct((8 * 24576,), jnp.int32)
    experts = (jax.ShapeDtypeStruct((256, 2048, 512), jnp.bfloat16),
               jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16))
    counts = jax.ShapeDtypeStruct((256,), jnp.int32)
    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    with generation.assumed(generation_name):
        with generation.routes() as default_routes:
            assert gated_mlp.fuses_grouped(tokens, experts, None, swiglu, group_sizes=counts, gather=routed)
        assert [(route.kernel, route.preferred) for route in default_routes
                if route.choice == "gated_mlp"] == [("fused", "fused")]
        with generation.chosen(gated_mlp="apart"):
            assert not gated_mlp.fuses_grouped(tokens, experts, None, swiglu, group_sizes=counts,
                                               gather=routed)
        with generation.chosen(gated_mlp="fused"):
            with generation.routes() as named_routes:
                assert gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
            assert [route.kernel for route in named_routes if route.choice == "gated_mlp"] == ["fused"]
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, paired=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, down_prologue=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, None)
            assert not gated_mlp.fuses_grouped(rows, None, None, swiglu)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, ("geglu_exact", None))
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, whole=False)
            # The template's own refusal of a launch, under the GEMM row that tracks lifting it.
            split = gated_mlp.FUSED.refused(
                gated_mlp.grouped_case(rows, (gate, down), None, swiglu, whole=False))
            assert split.code != "launched" and split.row != generation.INHERENT
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, swiglu)
        # Named CUTLASS refuses paired epilogue / down prologue hooks and must hand off to `apart`.
        with generation.chosen(grouped_matmul="cutlass", gated_mlp="fused"):
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
        with generation.chosen(grouped_matmul="mosaic", gated_mlp="fused"):
            assert gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu)
            # Explicit group_sizes, gather/scatter tables, and stacked 4D layer banks pass through cleanly.
            sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
            table = jax.ShapeDtypeStruct((256,), jnp.int32)
            gate_4d = jax.ShapeDtypeStruct((2, 4, 128, 256), jnp.bfloat16)
            down_4d = jax.ShapeDtypeStruct((2, 4, 256, 128), jnp.bfloat16)
            assert gated_mlp.fuses_grouped(rows, (gate_4d, down_4d), None, swiglu,
                                           group_sizes=sizes, gather=table, scatter=table, layer=0)
            # Forced grouped Mosaic never escapes `KernelRefused` before GATED_MLP's handoff.
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, swiglu, whole=False)
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, swiglu)


