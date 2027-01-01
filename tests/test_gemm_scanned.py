"""A stacked decoder's GEMM launch: a scanned one's derivative keeps a layer's weight as the scan holds it,
forwarded from the stacked weights to the reverse pass (row 14192); a pipelined one's stages launch on their
own devices."""

import contextlib
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn
from float64_terms import scan_groups
from jax.core import ShapedArray
from jax.sharding import Mesh

from dew.mesh import DEFAULT_RULES
from dew.nn import programs
from dew.nn.kernels import generation

pytestmark = pytest.mark.kernel


def _shape(var) -> tuple[int, ...]:
    """A program variable's shape, an array's (`ShapedArray`) or none."""
    return tuple(var.aval.shape) if isinstance(var.aval, ShapedArray) else ()


def _relaid(var, jaxpr):
    """The input of `jaxpr` whose entries `var` holds laid out again, through operations that only move
    entries (`programs.rearranges`: an operation of a result an operand, a barrier's, each its own operand's;
    any other, a split's, its first's) and the calls XLA inlines (`programs.called`), else None."""
    made = {out: eqn for eqn in jaxpr.eqns for out in eqn.outvars}
    while programs.computed(var) and var in made:
        eqn = made[var]
        if programs.rearranges(eqn.primitive):
            paired = len(eqn.outvars) == len(eqn.invars)
            var = eqn.invars[eqn.outvars.index(var) if paired else 0]
            continue
        body = programs.called(eqn)
        inner = None if body is None else _relaid(body.outvars[eqn.outvars.index(var)], body)
        if inner is None:
            return None
        var = eqn.invars[body.invars.index(inner)]
    return var if var in jaxpr.invars else None


def _scanned(jaxpr) -> tuple[list[tuple[int, ...]], list[tuple[tuple[int, ...], tuple[int, ...]]]]:
    """Per-step shapes of every scan's stacked matrices, at any depth (a scanned decoder's layer weights),
    plus (output, weight) shape pairs for outputs re-laying one: copies forwarded for the reverse pass."""
    weights, copies = [], []
    for eqn in programs.equations(jaxpr):
        if eqn.primitive is not jax.lax.scan_p:
            continue
        body = programs.scan_body(eqn).jaxpr
        constants, carries = scan_groups(eqn)
        stacked = [var for var in body.invars[constants + carries:] if len(_shape(var)) >= 2]
        weights.extend(_shape(var) for var in stacked)
        for out in body.outvars[carries:]:
            source = _relaid(out, body)
            if source in stacked and math.prod(_shape(out)) == math.prod(_shape(source)):
                copies.append((_shape(out), _shape(source)))
    return weights, copies


def _decoder_gradient(**overrides):
    """The jaxpr of a scanned Qwen3.5 decoder's loss gradient over bfloat16 weights, traced for a
    compile-only H100, and the routes its products took; `overrides` patch `qwen35-tiny`'s config."""
    from dew.interop.hf_decoders import decoder_config, translate_config
    from dew.nn.backbones.layer_names import stacked_rows
    from dew.registry import models

    config = json.loads((Path(__file__).parent / "fixtures/hf/qwen35-tiny/config.json").read_text())
    translated = translate_config(decoder_config({**config, **overrides}))
    layers, length = 8, 128
    fields = {**translated, "max_seq_len": length, "num_layers": layers, "remat": None,
              "layer_types": tuple(translated["layer_types"]) * (layers // len(translated["layer_types"]))}
    model = models.build("causal_transformer", **fields, dtype="bfloat16")
    tokens = jnp.zeros((2, length), jnp.int32)
    # Its attention XLA's, whose launch would plan and certify a Mosaic walk the products' scan never reads
    # (a third of the trace's CPU), and its short conv XLA's, whose launch's pullback reads the taps the layer
    # slices from its stored [D, 1, K] weight (a D x K residual a layer, apart from the products): the weights
    # a scan stacks are the projections'.
    with (generation.chosen(layer_scan="scanned", attention="xla", short_conv="xla"),
          nn.logical_axis_rules(DEFAULT_RULES)):
        def staged(key):
            params = nn.unbox(model.init(key, tokens))["params"]
            params = jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16) if leaf.ndim >= 2 else leaf, params)
            [site] = model.stage_sites({"params": params}, 1)
            return site.view.stage_form("params", params, stacked_rows)

        # The weights' shapes alone: the gradient is traced, never run, so no initializer runs op by op.
        params = jax.eval_shape(staged, jax.random.key(0))

        def loss(params, tokens):
            return jnp.sum(jnp.asarray(model.apply({"params": params}, tokens), jnp.float32))

        target = Mesh(np.asarray(generation.compile_only_gpus("sm90", 1, 2**34)).reshape(1), ("data",))
        with (generation.assumed("sm90", portable=True), jax.set_mesh(target),
              generation.routes() as routes):
            closed = jax.make_jaxpr(jax.grad(loss))(params, tokens)
    return closed.jaxpr, list(routes)


def test_a_scanned_decoders_gradient_stacks_no_copy_of_a_layers_weight():
    """`gemm.gemm`: a dense matrix's one group (`w[None]`) outside the launch's derivative was a value the
    step made, which the derivative kept: the scan stacked a grouped copy of every layer's weights, a
    large share of a cold Qwen3.5-4B start's peak on a GH200 (row 14192)."""
    jaxpr, routes = _decoder_gradient()
    launched = [route for route in routes if route.choice == generation.Choice.GROUPED_MATMUL]
    assert any(route.kernel != "xla" for route in launched), routes
    weights, copies = _scanned(jaxpr)
    assert weights, "the decoder's scan reads its layers' weights a step at a time"
    assert len(copies) == 0, f"stacked copies (a step's, its weight's): {sorted(set(copies))}"


# Each mesh and each recipe once.
@pytest.mark.parametrize("axes, recipe", [({"stage": 2, "sequence": 2}, "mxfp8"), ({"stage": 2}, None)],
                         ids=["stage-sequence-mxfp8", "stage-None"])
def test_a_pipelined_decoders_stages_launch_their_products_per_device(axes, recipe):
    """A decoder pipelined over compile-only sm103 GPUs (`MeshSpec(stage=2)`, its tokens split on a sequence
    axis besides): each stage's products take their launch on its own devices, forward and for its weights'
    gradients, the stage's vmap laying its lanes on the stage axis (`sharding.vmapped_axes`) as its row
    kernels' maps do, where the axis the context leaves automatic left every product to XLA's
    (`projections.rows_split`), the norms' and attention's launches beside them; its mixers' and MLPs' MXFP8
    recipe products alike, their map placed as the layer's tokens lie (`projections._recipe_map`), each
    device's scaled products reading their codes, each MLP's hidden activation coded by its own launch
    (`MX_QUANTIZE`) until Rime's GEMM stores an epilogue's MX codes, the gate's and up's product's then (row
    20046)."""
    from test_frontier_composition import SEQ, SHAPE, VOCAB, lowered_step

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics
    from dew.training import MeshSpec

    model = CausalTransformer(**{**SHAPE, "dtype": "bfloat16"}, num_layers=4)
    numerics = contextlib.nullcontext() if recipe is None else generation.run_precision(Numerics(
        DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(recipe=recipe, roles=("mixer", "mlp"))))
    # Rime's attention named, as a host whose cuDNN plans with no device alone lowers a B300's default.
    with numerics, generation.chosen(attention="rime"), generation.routes() as routes:
        lowered = lowered_step(model, "sm103", math.prod(axes.values()), MeshSpec(**axes), SEQ)
        # A recipe's products are its own choice's (`gemm.MXFP8`).
        choice = generation.Choice.GROUPED_MATMUL if recipe is None else generation.Choice.MXFP8
        products = [route for route in routes if route.choice == choice and route.target == "sm103"]
        stranded = [(route.choice, route.site) for route in routes if route.target == "sm103"
                    and route.refusal is not None and route.refusal.code == "placement"]
    assert products and not stranded, stranded
    # The layers' matrices (none of the vocabulary's, whose head runs outside the stages), as a launch reads
    # them or forms their gradient: a product reads one and returns rows; a weight's gradient returns one.
    variables = jax.eval_shape(model.init, jax.random.key(0), jnp.ones((1, SEQ), jnp.int32))
    matrices = {tuple(leaf.shape[-2:]) for leaf in jax.tree.leaves(nn.unbox(variables))
                if leaf.ndim >= 2 and VOCAB not in leaf.shape}

    def reads(arrays) -> bool:
        return any(tuple(shape[-2:]) in matrices for shape, _ in arrays)

    calls = [call for call, _ in kernel_launches(lowered) if call.kind in ("mosaic_gpu", "rime")]
    assert any(reads(call.signature[1]) for call in calls), calls
    # Under the recipe a product reads the matrix's codes, laid in its blocks, not the matrix.
    coded = [call for call in calls if any(kind.startswith("f8") for _, kind in call.signature[0])]
    plain = [call for call in calls if reads(call.signature[0]) and not reads(call.signature[1])]
    assert (coded if recipe else plain) and bool(coded) == (recipe is not None), calls
    # No product's launch writes codes: a recipe's hidden activation is coded by a quantizer of its own (row
    # 20046, Rime's `block_quantize`, whose codes are its outputs), as projections apart leave it, their
    # products' launches bf16.
    gated = [call for call in calls if call.name != "block_quantize"
             and any(kind == "ui8" or kind.startswith("f8") for _, kind in call.signature[1])]
    assert not gated, gated
