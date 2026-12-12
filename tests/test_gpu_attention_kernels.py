"""GPU-only attention kernel cells (`gpu_flow`): Triton/Mosaic stability families, paged decode contracts,
small-page/verify decode, dropout finiteness, shared-bias determinism, and decode derivatives."""

import functools
from collections.abc import Sequence

import attention_triton_stages as triton_stages
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_attention_decode_template as decode_template
import test_attention_dropout as dropout
import test_attention_stability as stability
import test_contracts_attention as contracts
import test_decode_attention as decode
from gpu_flow import Cell, cells_of, parted, repeats_bit_for_bit, run_cells

from dew.nn.attention import scaled_dot_product_attention

pytestmark = pytest.mark.gpu(reason="each kernel's GPU route: Triton, Mosaic and the decode kernels")

KERNEL_PARTS = 8
FINITE_AT_RUN = ("no check-1 site: the stability rule's finiteness (`stability.assert_finite`), its kernel "
                 "run and its outputs held against the host's float64 truth, which a prepare's compile-only "
                 "GPU cannot run")


def a_shared_bias_step_repeats_bit_for_bit(bias_shape: tuple, kv_heads: int = 8) -> None:
    """Shared-bias bf16 causal training step repeats bit-for-bit under deterministic ops."""
    rng = np.random.default_rng(2620)
    batch, length, heads, width = 4, 2048, 8, 64

    def normal(*shape, scale=1.0):
        return jnp.asarray(scale * rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)

    shape, kv_shape = (batch, length, heads, width), (batch, length, kv_heads, width)
    query, key, value, cotangent = (
        normal(*shape), normal(*kv_shape, scale=0.3), normal(*kv_shape), normal(*shape))
    bias = jnp.asarray(0.5 * rng.standard_normal((1, heads, *bias_shape), dtype=np.float32))

    @jax.jit
    def step(q, k, v, b, cot):
        _, pull = jax.vjp(lambda q_, k_, v_, b_: scaled_dot_product_attention(
            q_, k_, v_, bias=b_, causal=True, implementation="template"), q, k, v, b)
        return pull(cot)

    repeats_bit_for_bit(step, query, key, value, bias, cotangent, runs=6,
                        names=[f"the {name}'s gradient" for name in ("query", "key", "value", "bias")])


def _heaviest_apart(frozen: Sequence[Cell]) -> tuple[list[Cell], list[Cell]]:
    """Order longest GPU prepares across `KERNEL_PARTS` so `part3` keeps 16/4-key pages, `part6` keeps
    declared `contracts.EDGES` alone on small-page GPUs (`sm89`/`sm90`/`sm100`), and `part6` keeps a verify
    block on GPUs without small-page gathers (`sm80`/`sm86`). Returns `(placed, deferred_frozen)`."""
    held = contracts.test_the_paged_decode_kernel_holds_every_order
    every_order = [Cell(f"the template's paged decode holds every order: {edge}",
                        functools.partial(held, edge, "template_paged"), "sm90")
                   for edge in contracts.EDGES]
    pages = [Cell(f"a paged decode step of {page}-key pages is on par",
                  functools.partial(decode_template.a_paged_decode_step_of_small_pages_is_on_par, page))
             for page in decode_template.served_small_pages()]
    verify = [Cell(f"a verify block of {drafts} through the route is on par",
                   functools.partial(decode_template.a_verify_block_through_the_route_is_on_par, drafts))
              for drafts in (4, 8, 16)]
    if not pages:
        return [*every_order, *verify], list(frozen)
    sixteen, four, one = pages
    # Three `triton_stages` prefix cells place slots 3 and 11 in `part3` and slot 6 in `part6`. Keep
    # `sixteen` at 3, declared `every_order` starting at 6, and `four` at 11 using only declared checks.
    between = [verify[2], one, *frozen]
    gap = max(0, 5 - len(every_order))
    return [sixteen, *verify[:2], *every_order, *between[:gap], four, *between[gap:]], []


def _kernels(part: int) -> None:
    """Run `part` of `KERNEL_PARTS` (append new cells at end to preserve prepare cache keys)."""
    frozen = [Cell(f"the Pallas-Triton backward reads a scaled forward's rows whatever its pass: {family}",
                   functools.partial(stability.frozen_triton_unsplit_is_finite, family), at_run=FINITE_AT_RUN)
              for family in sorted(stability.GPU_ONLY["frozen rows"])]
    placed, tail_frozen = _heaviest_apart(frozen)
    run_cells(parted([
        *cells_of(triton_stages.a_prescaled_tritons_backward_is_on_par_and_repeats_on_an_h100, "sm90"),
        *placed,
        *(Cell(f"the Pallas-Triton mainloop's default is finite at fp32's edges: {family}",
               functools.partial(stability.default_is_finite, family, "triton"), at_run=FINITE_AT_RUN)
          for family in stability.GPU_TRITON_FAMILIES),
        *(Cell(f"the accurate form is finite and as exact as the reference at fp32's edges: {family} {name}",
               functools.partial(stability.accurate_is_as_exact, family, name))
          for family, name in sorted(stability.GPU_ONLY["accurate"])),
        *tail_frozen,
        *(Cell(f"decode is finite and as exact as the reference at fp32's edges: {family}",
               functools.partial(stability.decode_is_as_exact, family))
          for family in sorted(stability.GPU_ONLY["decode"])),
        *(Cell(f"the Mosaic mainloop's default is finite at fp32's edges: {family}",
               functools.partial(stability.default_is_finite, family, "mosaic"), "sm90", at_run=FINITE_AT_RUN)
          for family in stability.mosaic_families()),
        *(Cell(f"the Mosaic backward in two launches is finite at fp32's edges: {family}",
               functools.partial(stability.default_is_finite, family, "mosaic two launches"), "sm90",
               at_run=FINITE_AT_RUN)
          for family in stability.hookless_families()),
        *(Cell(f"a step with a bias every row shares repeats bit for bit: {name}",
               functools.partial(a_shared_bias_step_repeats_bit_for_bit, shape, kv_heads),
               at_run="no check-1 site: six runs of one step its run computes and compares bit for bit")
          for name, shape, kv_heads in (("a tile of the logits", (2048, 2048), 8),
                                        ("a key bias", (1, 2048), 8),
                                        ("a tile of the logits over grouped heads", (2048, 2048), 2))),
        Cell("a dropping route call on a GPU runs finite",
             dropout.a_dropping_route_call_on_a_gpu_runs_finite,
             at_run="no check-1 site: one route call run and its output's finiteness asserted, which a "
                    "prepare's compile-only GPU cannot run"),
        *(Cell(f"a decode step's sinks take their gradient and tangent through the dispatch: {name}",
               functools.partial(
                   decode.a_decode_steps_sinks_take_their_gradient_and_tangent_through_the_dispatch, softcap))
          for name, softcap in (("plain", None), ("softcap", decode.SOFTCAP))),
        Cell("the decode kernel's attention differentiates as the folded attention",
             decode.attention_the_decode_kernel_takes_differentiates_as_the_folded_attention),
        Cell("a decode call naming cuDNN differentiates under deterministic ops",
             decode.a_decode_call_naming_cudnn_differentiates_under_deterministic_ops),
        Cell("a decode step's value tangent is finite past its raw products",
             decode.a_decode_steps_value_tangent_is_finite_past_its_raw_products,
             at_run="no check-1 site: one tangent its run computes and compares exactly"),
    ], part, KERNEL_PARTS))


def test_the_attention_kernels_run_on_this_gpu_part3():
    _kernels(3)


def test_the_attention_kernels_run_on_this_gpu_part6():
    _kernels(6)
