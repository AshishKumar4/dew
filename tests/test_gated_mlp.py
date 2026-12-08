"""The fused gated MLP (`dew.nn.gated_mlp`): its products on the GEMM template's rules for a formed operand
interpreted as a GPU on a CPU (its training step compiled within resources and under remat:
tests/test_gemm_formed.py), and its selector's call site in `GatedMLP`."""

import dataclasses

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


def test_a_gated_mlps_case_runs_at_the_dtype_its_products_run_and_asks_nothing_apart():
    """The fused MLP's selector reads the dtype its products run at, the promotion of the input and the
    kernels (`gated_case`, `canonicalize_dtype`): fp32 for bf16 rows over fp32 kernels with no dtype set,
    bf16 where the layer states it, so a receipt's cell names the products it timed. And a `GatedMLP` its
    selector runs apart (no cell, nothing named) asks no launch of its products fused: its routes are those
    of the same products apart where nothing could fuse them (a scaled gate), its gated MLP's own aside."""
    from dew.nn.gated_mlp import gated_case
    from dew.nn.mlp import GatedMLP

    x = jnp.zeros((2, 64, FEATURES), jnp.bfloat16)
    for dtype, runs in ((None, jnp.float32), (jnp.bfloat16, jnp.bfloat16)):
        layer = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=dtype)
        bound = layer.bind(layer.init(jax.random.key(0), x.astype(jnp.float32)))
        case = gated_case(x, (bound.gate_proj, bound.up_proj, bound.down_proj), "swiglu")
        assert case.dtype == runs, dtype

    def routes_of(layer):
        params = jax.eval_shape(layer.init, jax.random.key(0), x)
        with generation.assumed("sm90"), generation.routes() as routes:
            jax.eval_shape(layer.apply, params, x)
        return sorted((route.choice, route.kernel) for route in routes if route.choice != "gated_mlp")

    plain = GatedMLP(hidden_features=HIDDEN, out_features=FEATURES, dtype=jnp.bfloat16)
    assert routes_of(plain) == routes_of(plain.clone(gate_multiplier=0.5))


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


def test_4b_gh200_selects_paired_only_for_its_measured_geometries_and_rungs():
    from dew.nn.mlp import GatedMLP
    from dew.nn.residuals import Residual, recomputing
    from tools.timing_cases import DENSE, TOKENS

    hidden, depth = DENSE["qwen3.5-4b down"]
    shape = jax.ShapeDtypeStruct
    weights = {"params": {f"{n}_proj": {"kernel": shape(s, jnp.bfloat16)} for n, s in
                          (("gate", (depth, hidden)), ("up", (depth, hidden)), ("down", (hidden, depth)))}}

    def route(*, device="NVIDIA GH200 480GB", tokens=TOKENS, keep=True, limit=None, precision=None,
              products=False):
        layer = GatedMLP(hidden_features=hidden, out_features=depth, dtype=jnp.bfloat16, swiglu_limit=limit)

        def train(weights, rows):
            y, pull = jax.vjp(layer.apply, weights, rows)
            return pull(y)

        with (jax.default_matmul_precision(precision), generation.assumed(generation.gpu_target(device)),
              generation.routes() as routes,
              recomputing((), retained=(Residual.GATED_PRODUCT,) if keep else ())):
            jax.eval_shape(train if products else layer.apply, weights, shape((tokens, depth), jnp.bfloat16))
        if products:
            return {entry.kernel for entry in routes if entry.choice == "grouped_matmul"}
        return [entry.kernel for entry in routes if entry.choice == "gated_mlp"]

    assert route() == ["fused"]
    # The measured cell's training step, its reverse mode's products too, runs M-AL-15's Mosaic launches.
    assert route(products=True) == {"mosaic"}
    assert route(tokens=TOKENS // 2) == ["apart"]
    # The ordinary rung's measured cell (M-AL-16): paired, its products Mosaic's.
    assert route(keep=False) == ["fused"]
    assert route(keep=False, products=True) == {"mosaic"}
    assert route(keep=False, tokens=TOKENS // 2) == ["apart"]
    # The A100's ordinary rung's measured cell (M-AL-17): wide; its retaining rung and other geometries apart.
    a100 = "NVIDIA A100-SXM4-40GB"
    assert route(device=a100, keep=False) == ["wide"]
    assert route(device=a100) == ["apart"]
    assert route(device=a100, keep=False, tokens=TOKENS // 2) == ["apart"]
    assert route(device="NVIDIA H100 80GB HBM3") == ["apart"]
    assert route(limit=7.0) == ["apart"]
    assert route(precision="highest") == ["apart"]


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
    """Under `minimal` remat with XLA's products, `wide_products` through its `jax.checkpoint` boundary (CPU
    Mosaic's interpreter emits an ordered effect remat refuses, so the template's launches are held apart,
    below) is one program on sm80, sm90 and sm100, its value, gradients and forward-over-reverse alike, so
    it holds check 1 once for all three."""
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
    """Row 1958: the wide form's training step on an sm80 (its packed pull, `_wide_packed_rule`) multiplies
    no 16-bit operand in a wider dtype: every product of its reverse mode takes 16-bit operands, as a 16-bit
    layer's does (`dense._widened_tangent`), where its dense pull's fp32 sum transposed into fp32 GEMMs
    behind upcasts (an A100's 1.579 training ratio)."""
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


@pytest.mark.parametrize("generation_name", generations("sm90", "sm100"))
def test_grouped_gated_experts_selector_defaults_apart_and_honors_named_and_handoff_gates(generation_name):
    """Grouped expert MLPs (`gated_mlp.fuses_grouped`, row 12847) default to `'apart'` without a receipt,
    run `'fused'` when named on supported 3D expert kernels (both under the default grouped selector and
    under `grouped_matmul='mosaic'`), and hand off cleanly to `'apart'` when `paired`, `down_prologue`,
    `hook`, `whole`, or `launched` fails."""
    from dew.nn import gated_mlp

    rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    hook = activations.gated_hook("swiglu")
    with generation.assumed(generation_name):
        with generation.routes() as default_routes:
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook)
        assert [route.kernel for route in default_routes if route.choice == "gated_mlp"] == ["apart"]
        with generation.chosen(gated_mlp="fused"):
            with generation.routes() as named_routes:
                assert gated_mlp.fuses_grouped(rows, (gate, down), None, hook)
            assert [route.kernel for route in named_routes if route.choice == "gated_mlp"] == ["fused"]
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook, paired=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook, down_prologue=False)
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, None)
            assert not gated_mlp.fuses_grouped(rows, None, None, hook)
            assert not gated_mlp.fuses_grouped(
                rows, (gate, down), None, activations.gated_hook("geglu_exact"))
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook, whole=False)
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, hook)
        # Named CUTLASS refuses paired epilogue / down prologue hooks and must hand off to `apart`.
        with generation.chosen(grouped_matmul="cutlass", gated_mlp="fused"):
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook)
        with generation.chosen(grouped_matmul="mosaic", gated_mlp="fused"):
            assert gated_mlp.fuses_grouped(rows, (gate, down), None, hook)
            # Explicit group_sizes, gather/scatter tables, and stacked 4D layer banks pass through cleanly.
            sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
            table = jax.ShapeDtypeStruct((256,), jnp.int32)
            gate_4d = jax.ShapeDtypeStruct((2, 4, 128, 256), jnp.bfloat16)
            down_4d = jax.ShapeDtypeStruct((2, 4, 256, 128), jnp.bfloat16)
            assert gated_mlp.fuses_grouped(rows, (gate_4d, down_4d), None, hook,
                                           group_sizes=sizes, gather=table, scatter=table, layer=0)
            # Forced grouped Mosaic never escapes `KernelRefused` before GATED_MLP's handoff.
            assert not gated_mlp.fuses_grouped(rows, (gate, down), None, hook, whole=False)
            with jax.enable_x64():
                wide_rows = jax.ShapeDtypeStruct((256, 128), jnp.float64)
                assert not gated_mlp.fuses_grouped(wide_rows, (gate, down), None, hook)


def test_a_grouped_mlps_cell_is_its_own_geometry_alone():
    """A grouped gated expert MLP keys its own cell (`GatedCase.cell`, the key a receipt declares in
    `FUSED_CELLS`): its device, dtype, the extents of the tables its launches gather the rows and scatter
    their output by, whether its gathered rows are scaled, its rows, its expert banks and its rung, its gated
    product an unclamped SwiGLU. So a receipt for one call is read by no other: not the call gathering where
    the receipt's read sorted rows, not other rows, not the same tokens routed to more experts each, not its
    rows scaled, not inside another rung, and never a dense MLP's; a clamped gated product, or one under a
    default matmul precision, keys no cell."""
    from dew.nn import gated_mlp
    from dew.nn.residuals import recomputing

    sorted_rows = jax.ShapeDtypeStruct((256, 128), jnp.bfloat16)
    tokens = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    gate = jax.ShapeDtypeStruct((4, 128, 256), jnp.bfloat16)
    down = jax.ShapeDtypeStruct((4, 256, 128), jnp.bfloat16)
    slots = {top_k: jax.ShapeDtypeStruct((128 * top_k,), jnp.int32) for top_k in (2, 4)}
    hook = activations.gated_hook("swiglu")
    calls = {"sorted": {}, "more rows": {"rows": jax.ShapeDtypeStruct((512, 128), jnp.bfloat16)},
             **{f"gathered, top {top_k}": {"rows": tokens, "gather": table, "scatter": table}
                for top_k, table in slots.items()},
             "gathered, top 2, scaled": {"rows": tokens, "gather": slots[2], "scatter": slots[2],
                                         "scaled_rows": True}}

    def cell(rows=sorted_rows, **given):
        return gated_mlp.grouped_case(rows, (gate, down), None, hook,
                                      **{"unclamped_swiglu": True, **given}).cell[1]

    # A dense MLP of the sorted call's rows and one expert's widths.
    dense = dataclasses.replace(
        gated_mlp.grouped_case(sorted_rows, (gate, down), None, hook, unclamped_swiglu=True), grouped=False,
        kernels=tuple(jax.ShapeDtypeStruct(bank.shape[1:], bank.dtype) for bank in (gate, down)))
    with generation.assumed("sm90"):
        assert cell() is None, "a default matmul precision (the suite's) keys no cell"
        # A cell is measured at the products' own precision.
        with jax.default_matmul_precision(None):
            cells = {name: cell(**given) for name, given in calls.items()}
            assert None not in cells.values() and len(set(cells.values())) == len(calls), cells
            assert cell(**calls["sorted"]) == cells["sorted"]
            assert cell(unclamped_swiglu=False) is None
            with recomputing(()):
                assert cell() is not None and cell() not in cells.values()
            assert dense.cell[1] is not None and dense.cell[1] not in cells.values()
