"""GPU-only attention kernel cells (`gpu_flow`): small-page/verify decode, paged decode contracts,
all `GPU_ONLY` / `GPU_TRITON_FAMILIES` stability obligations, Hopper Mosaic edge finiteness, decode
derivatives and a sparse selection's launches, explicitly composed across the two active parts."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_attention_decode_template as decode_template
import test_attention_stability as stability
import test_contracts_attention as contracts
import test_decode_attention as decode
import test_sparse_attention as sparse
from gpu_flow import Cell, repeats_bit_for_bit, run_cells

from dew.nn.attention import scaled_dot_product_attention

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
    """The paged-decode contract's cell (Hopper) plus verify fallback on GPUs without small-page gathers."""
    held = contracts.test_the_paged_decode_kernel_holds_every_order
    edges = [Cell("the template's paged decode holds every order",
                  functools.partial(held, None, "template_paged"), "sm90")]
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


def a_shared_bias_step_repeats_bit_for_bit() -> None:
    """Shared-bias bf16 causal training step repeats bit-for-bit under deterministic ops (row 6132)."""
    rng = np.random.default_rng(2620)
    shape = (4, 2048, 8, 64)

    def normal(scale: float = 1.0):
        return jnp.asarray(scale * rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)

    query, key, value, cotangent = normal(), normal(0.3), normal(), normal()
    bias = jnp.asarray(0.5 * rng.standard_normal((1, 8, 1, 2048), dtype=np.float32))

    @jax.jit
    def step(q, k, v, b, cot):
        _, pull = jax.vjp(lambda q_, k_, v_, b_: scaled_dot_product_attention(
            q_, k_, v_, bias=b_, causal=True, implementation="template"), q, k, v, b)
        return pull(cot)

    repeats_bit_for_bit(step, query, key, value, bias, cotangent, runs=6,
                        names=[f"the {name}'s gradient" for name in ("query", "key", "value", "bias")])


def test_the_attention_kernels_run_on_this_gpu_part3():
    run_cells([
        *_paged_cells(),
        *_stability_cells(0),
        Cell(f"the Mosaic backward in two launches is finite at fp32's edges: {SUBNORMAL_SHARE}",
             functools.partial(stability.default_is_finite, SUBNORMAL_SHARE, "mosaic two launches"), "sm90",
             at_run=FINITE_AT_RUN),
        Cell("a step with a bias every row shares repeats bit for bit: a key bias",
             a_shared_bias_step_repeats_bit_for_bit,
             at_run="no check-1 site: six runs of one step its run computes and compares bit for bit"),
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
        Cell("a selection's top-k mask and its keys' bits by their launches are the sorted selection's",
             functools.partial(sparse.a_top_k_mask_is_its_selection_and_its_keys_bits_are_its_runs, "mosaic",
                               interpreted=False),
             at_run="no check-1 site: its run compares the masks bit for bit with the sorted selection's"),
    ])
