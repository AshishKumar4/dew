"""GPU-only attention kernel cells (`gpu_flow`): small-page/verify decode, paged decode contracts,
Triton/Mosaic stability families, and decode derivatives across the two active parts."""

import functools

import pytest
import test_attention_decode_template as decode_template
import test_attention_stability as stability
import test_contracts_attention as contracts
import test_decode_attention as decode
from gpu_flow import Cell, run_cells

pytestmark = pytest.mark.gpu(reason="each kernel's GPU route: Triton, Mosaic and the decode kernels")

FINITE_AT_RUN = ("no check-1 site: the stability rule's finiteness (`stability.assert_finite`), its kernel "
                 "run and its outputs held against the host's float64 truth, which a prepare's compile-only "
                 "GPU cannot run")

RESUMED_OVERFLOW = "a resumed state beside an overflowing column"
SUBNORMAL_SHARE = "a subnormal share of an overflowing row, bfloat16"
NEAR_KEYS_BF16 = "keys an ulp apart, bfloat16"
MASKED_OUTLIER_BF16 = "small values beside unseen ones near fp32's largest, bfloat16"


def _paged_cells() -> list[Cell]:
    """Sub-tile paged decode cells on GPUs that gather small pages (`16` and `4` keys)."""
    return [Cell(f"a paged decode step of {page}-key pages is on par",
                 functools.partial(decode_template.a_paged_decode_step_of_small_pages_is_on_par, page))
            for page in decode_template.served_small_pages() if page in (16, 4)]


def _contract_or_verify_cells() -> list[Cell]:
    """Declared paged-decode contract edges (`contracts.EDGES`, Hopper) plus verify fallback on GPUs without
    small-page gathers."""
    held = contracts.test_the_paged_decode_kernel_holds_every_order
    edges = [Cell(f"the template's paged decode holds every order: {edge}",
                  functools.partial(held, edge, "template_paged"), "sm90")
             for edge in contracts.EDGES]
    if decode_template.served_small_pages():
        return edges
    return [*edges, Cell("a verify block of 16 through the route is on par",
                         functools.partial(decode_template.a_verify_block_through_the_route_is_on_par, 16))]


def test_the_attention_kernels_run_on_this_gpu_part3():
    run_cells([
        *_paged_cells(),
        Cell(f"the Pallas-Triton backward reads a scaled forward's rows whatever its pass: "
             f"{RESUMED_OVERFLOW}",
             functools.partial(stability.frozen_triton_unsplit_is_finite, RESUMED_OVERFLOW),
             at_run=FINITE_AT_RUN),
        Cell(f"the Mosaic backward in two launches is finite at fp32's edges: {SUBNORMAL_SHARE}",
             functools.partial(stability.default_is_finite, SUBNORMAL_SHARE, "mosaic two launches"), "sm90",
             at_run=FINITE_AT_RUN),
        Cell("a decode step's sinks take their gradient and tangent through the dispatch: plain",
             functools.partial(
                 decode.a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch, None)),
    ])


def test_the_attention_kernels_run_on_this_gpu_part6():
    run_cells([
        *_contract_or_verify_cells(),
        Cell(f"the Pallas-Triton mainloop's default is finite at fp32's edges: {RESUMED_OVERFLOW}",
             functools.partial(stability.default_is_finite, RESUMED_OVERFLOW, "triton"),
             at_run=FINITE_AT_RUN),
        Cell(f"the Mosaic mainloop's default is finite at fp32's edges: {NEAR_KEYS_BF16}",
             functools.partial(stability.default_is_finite, NEAR_KEYS_BF16, "mosaic"), "sm90",
             at_run=FINITE_AT_RUN),
        Cell(f"the Mosaic backward in two launches is finite at fp32's edges: {MASKED_OUTLIER_BF16}",
             functools.partial(stability.default_is_finite, MASKED_OUTLIER_BF16, "mosaic two launches"),
             "sm90", at_run=FINITE_AT_RUN),
        Cell("a decode call naming cuDNN differentiates under deterministic ops",
             decode.a_decode_call_naming_cudnn_differentiates_under_deterministic_ops),
    ])
