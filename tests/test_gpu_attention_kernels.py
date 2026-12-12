"""GPU-only attention kernel cells (`gpu_flow`): small-page/verify decode, paged decode contracts,
all `GPU_ONLY` / `GPU_TRITON_FAMILIES` stability obligations, Hopper Mosaic edge finiteness, and decode
derivatives explicitly composed across the two active parts."""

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

SUBNORMAL_SHARE = "a subnormal share of an overflowing row, bfloat16"
NEAR_KEYS_BF16 = "keys an ulp apart, bfloat16"
MASKED_OUTLIER_BF16 = "small values beside unseen ones near fp32's largest, bfloat16"


def _paged_cells() -> list[Cell]:
    """Sub-tile paged decode cells (`16` and `4` keys) on GPUs whose bundle gathers rows."""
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


def _stability_cells(slot: int) -> list[Cell]:
    """Split every CPU-excluded `GPU_ONLY` and `GPU_TRITON_FAMILIES` arm across the two active parts
    (`slot` 0 or 1) so every GPU generation covers every GPU-only obligation."""
    accurate = sorted(stability.GPU_ONLY["accurate"])[slot::2]
    frozen = sorted(stability.GPU_ONLY["frozen rows"])[slot::2]
    triton = stability.GPU_TRITON_FAMILIES[slot::2]
    decoded = sorted(stability.GPU_ONLY["decode"])[slot::2]
    return [
        *(Cell(f"the accurate form is finite and as exact as the reference at fp32's edges: {family} {name}",
               functools.partial(stability.accurate_is_as_exact, family, name))
          for family, name in accurate),
        *(Cell(f"the Pallas-Triton backward reads a scaled forward's rows whatever its pass: {family}",
               functools.partial(stability.frozen_triton_unsplit_is_finite, family), at_run=FINITE_AT_RUN)
          for family in frozen),
        *(Cell(f"the Pallas-Triton mainloop's default is finite at fp32's edges: {family}",
               functools.partial(stability.default_is_finite, family, "triton"), at_run=FINITE_AT_RUN)
          for family in triton),
        *(Cell(f"decode is finite and as exact as the reference at fp32's edges: {family}",
               functools.partial(stability.decode_is_as_exact, family))
          for family in decoded),
    ]


def test_the_attention_kernels_run_on_this_gpu_part3():
    run_cells([
        *_paged_cells(),
        *_stability_cells(0),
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
        *_stability_cells(1),
        Cell(f"the Mosaic mainloop's default is finite at fp32's edges: {NEAR_KEYS_BF16}",
             functools.partial(stability.default_is_finite, NEAR_KEYS_BF16, "mosaic"), "sm90",
             at_run=FINITE_AT_RUN),
        Cell(f"the Mosaic backward in two launches is finite at fp32's edges: {MASKED_OUTLIER_BF16}",
             functools.partial(stability.default_is_finite, MASKED_OUTLIER_BF16, "mosaic two launches"),
             "sm90", at_run=FINITE_AT_RUN),
        Cell("a decode call naming cuDNN differentiates under deterministic ops",
             decode.a_decode_call_naming_cudnn_differentiates_under_deterministic_ops),
    ])
