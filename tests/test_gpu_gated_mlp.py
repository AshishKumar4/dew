"""Native Check 1 for the gated MLP matrix and named routes at a published model width."""

import generation_support
import jax.numpy as jnp
import kernel_matrix
import pytest
from arm_arithmetic import ahead_on_the_host, drawn_on_the_host
from arm_store import ShapedAlike
from contract_support import normal_draw, normal_drawn
from gpu_flow import cells_of, in_parts, parted, run_cells
from reference_error import assert_as_exact, with_gradients
from test_algebra_fusion import gated_projection

from dew import algebra
from dew.nn.kernels import generation
from dew.nn.mlp import GatedMLP
from tools.timing_cases import DENSE, TOKENS

SEEDS = 8
MATRIX_PARTS = 2


@pytest.mark.gpu(reason="the gated MLP matrix must execute both fused forms on their native GPUs")
@pytest.mark.generations("sm90", "sm100")
@in_parts(MATRIX_PARTS)
def test_the_gated_mlp_matrix_holds_on_this_gpu(part):
    run_cells(parted(cells_of(kernel_matrix.check("gated_mlp")), part, MATRIX_PARTS))


@pytest.mark.gpu(reason="the model-width wide and paired products must hold on their native launches")
@pytest.mark.generations("sm80", "sm90", "sm100")
@pytest.mark.parametrize(("target", "form", "keep"), [
    ("sm80", "wide", False), ("sm80", "wide", None), ("sm80", "wide", True),
    ("sm90", "wide", False), ("sm100", "wide", False), ("sm90", "fused", None),
    *((target, "fused", keep) for target in ("sm90", "sm100") for keep in (False, True)),
])
def test_a_model_width_gated_mlp_holds_native_check_1(target, form, keep):
    if generation_support.here() != target:
        pytest.skip(f"this launch is qualified on {target}")
    hidden, width = DENSE["qwen3.5-4b down"]
    layer = GatedMLP(hidden_features=hidden, out_features=width, dtype=jnp.bfloat16)

    def parameters(gate, up, down):
        return {"params": {"gate_proj": {"kernel": gate}, "up_proj": {"kernel": up},
                           "down_proj": {"kernel": down}}}

    @ShapedAlike
    def draw(seed):
        gate, up = normal_draw([1958, seed], (width, hidden), (width, hidden), scale=width ** -0.5,
                               dtype=jnp.bfloat16)
        down, = normal_draw([1959, seed], (hidden, width), scale=hidden ** -0.5, dtype=jnp.bfloat16)
        x, dy = normal_draw([1960, seed], (TOKENS, width), (TOKENS, width), dtype=jnp.bfloat16)
        return parameters(gate, up, down), x, dy

    from dew.nn.residuals import Residual, recomputing

    def under(route, call):
        def arm(*args):
            choices = {"grouped_matmul": "mosaic"} if route == "fused" else {}
            with (generation.chosen(gated_mlp=route, **choices), generation.routes() as routes,
                  recomputing((Residual.GATED_PRODUCT,) if keep is False else (),
                              retained=(Residual.GATED_PRODUCT,) if keep else ())):
                result = call(*args)
            assert {entry.kernel for entry in routes if entry.choice == "gated_mlp"} == {route}
            return result
        return arm

    run = with_gradients(layer.apply)
    truth = with_gradients(layer.clone(dtype=jnp.float64).apply)
    assert_as_exact(under(form, run), under("apart", run), draw, f"{target} {form} Qwen3.5-4B MLP",
                    seeds=SEEDS, truth_fn=truth)


@pytest.mark.gpu(reason="the grouped gated products must hold on the native launch")
@pytest.mark.generations("sm90", "sm100", "sm103")
def test_the_native_gated_expert_chain_holds_check_1():
    """The grouped gated chain's fused launch (`gated_mlp="fused"` over `grouped_matmul="mosaic"`) holds
    check 1 against its projections apart on an sm90, sm100 or sm103 GPU, which its file shares with an A100's
    cells (rows 15058, 15059: an A100 ran it and took the chain apart). Its routing, sizes and layer, which
    its arms close over, are made on the host in the prepare and the run alike, so each arm is one program
    in both (rows 15052, 15060: made on the GPU in the run, the arms closed over arrays placed elsewhere
    than the prepare's, and the run found none of the programs its prepare compiled)."""
    from test_moe import _gated_case

    from dew.nn.residuals import recomputing

    if generation_support.here() not in ("sm90", "sm100", "sm103"):
        pytest.skip("the fused chain's launch is qualified on sm90, sm100 and sm103")
    with ahead_on_the_host(wherever=True):
        drawn, gated, apart, (rows, depth, _) = _gated_case()

    def draw(seed):
        (cotangent,) = normal_draw([1376, seed], (rows, depth), dtype=jnp.bfloat16)
        return (*drawn_on_the_host(drawn, seed), cotangent)

    def run(*operands):
        with (generation.chosen(grouped_matmul="mosaic", gated_mlp="fused"),
              generation.routes() as routes, recomputing(())):
            out = with_gradients(gated)(*operands)
        assert {entry.kernel for entry in routes if entry.choice == "gated_mlp"} == {"fused"}
        assert {entry.kernel for entry in routes if entry.choice == "grouped_matmul"} == {"mosaic"}
        return out

    def truth(*operands):
        with generation.chosen(grouped_matmul="xla", gated_mlp="apart"):
            return with_gradients(apart)(*(arg.astype(jnp.float64) for arg in operands))

    assert_as_exact(run, with_gradients(apart), draw, "native grouped gated MLP", seeds=SEEDS, truth_fn=truth)


@pytest.mark.gpu(reason="the fused gated producer and its gradients must hold on the launch's own GPU")
@pytest.mark.generations("sm90")
def test_a_native_gated_projection_prologue_holds_check_1():
    if generation_support.here() != "sm90":
        pytest.skip("the gated projection's side-tile prologue is qualified on sm90")
    hidden, width = DENSE["qwen3.5-4b down"]
    dims = ((256, hidden), (256, hidden), (hidden, width), (256, width))

    def run(*args):
        with generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused"), generation.routes() as routes:
            out = with_gradients(algebra.rewritten(gated_projection, kernels=True))(*args)
        assert any(r.choice == "gemm_prologue" and r.kernel == "fused" for r in routes)
        return out

    def truth(*args):
        return gated_projection(*(arg.astype(jnp.float64) for arg in args))

    assert_as_exact(run, with_gradients(gated_projection), normal_drawn(3422, *dims, dtype=jnp.bfloat16),
                    "native gated projection prologue", seeds=SEEDS, truth_fn=with_gradients(truth))
