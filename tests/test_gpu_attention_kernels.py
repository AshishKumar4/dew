"""Attention's kernels on the GPU (G14, the owner's rule: no unit tests on GPUs), the kernels flow of
tests/test_gpu_attention.py's routes in a file of its own, run in one process a part (`gpu_flow`), each cell
its own file's property:

- The Pallas-Triton template's default form finite where the reference is at fp32's edges for the families
  too slow to interpret (test_attention_stability), its accurate form as exact as the reference there, and
  its prescaled backward on an H100.
- The Mosaic mainloop's default form, and its backward in two launches, finite where the reference is at
  fp32's edges over every family it takes, on an H100 (test_attention_stability).
- The template's paged decode at every order of its derivatives (test_contracts_attention), a verify block
  through the route and a paged decode step of pages fewer than a key tile holds
  (test_attention_decode_template).
- A dropping route call on a GPU runs finite (test_attention_dropout).
- The template's training step with a bias every row shares, run again under the lane's deterministic ops,
  gives every gradient bit for bit the same (`a_shared_bias_step_repeats_bit_for_bit`, ledger 2620).
- A decode step's sinks take their gradient and tangent through the dispatch, plain and softcapped; the
  decode kernel's attention differentiates as the folded attention (test_decode_attention).

Its parts are tests of their own (`KERNEL_PARTS`), so a GPU tier's prepare cuts the file into them before any
run of it is timed, a test a group (tools/armada/prepares.py's `gpu_tests`, which counts a file's marked test
functions where no record names its tests).
"""

import functools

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


def a_shared_bias_step_repeats_bit_for_bit(bias_shape: tuple, kv_heads: int = 8) -> None:
    """A bf16 causal training step through the template at a sequence of 2048, its bias of `bias_shape`
    shared by every batch row (a tile of each head's logits, or a key bias), its 8 query heads over
    `kv_heads` key heads, the same program on the same inputs run six times under the lane's deterministic
    ops (tests/lane_environment.py), the second compiled afresh: every gradient, the bias's own included,
    the same bits as the first run's, as kernel-templates.md promises a schedule's reproducibility (ledger
    2620; a key head's dK/dV programs write each grouped query head's bias gradient, row 2645). Only a
    GPU's atomics reorder, so only a GPU can fail it."""
    rng = np.random.default_rng(2620)
    batch, length, heads, width = 4, 2048, 8, 64

    def normal(*shape, scale=1.0):
        return jnp.asarray(scale * rng.standard_normal(shape, dtype=np.float32), jnp.bfloat16)

    shape, kv_shape = (batch, length, heads, width), (batch, length, kv_heads, width)
    query, key, value, cotangent = (normal(*shape), normal(*kv_shape, scale=0.3), normal(*kv_shape),
                                    normal(*shape))
    bias = jnp.asarray(0.5 * rng.standard_normal((1, heads, *bias_shape), dtype=np.float32))

    @jax.jit
    def step(query, key, value, bias, cotangent):
        _, pull = jax.vjp(lambda q, k, v, b: scaled_dot_product_attention(
            q, k, v, bias=b, causal=True, implementation="template"), query, key, value, bias)
        return pull(cotangent)

    repeats_bit_for_bit(step, query, key, value, bias, cotangent, runs=6,
                        names=[f"the {name}'s gradient" for name in ("query", "key", "value", "bias")])


KERNEL_PARTS = 8
"""The kernels flow's parts, each a test of its own below: 310 s whole on a GH200 (MAINGPU-709ddea7a). Eight,
its cells every eighth (`parted`), so each of its prepare's longest compiles is a part's of its own: the
template's paged decode at every order, 141 to 209 s an edge, and a paged decode step of 16-key pages, 269
s, beside its Pallas-Triton prescaled cases, 45 to 107 s each (at four parts of tests/test_gpu_attention.py,
part 3 held an edge's orders and the 16-key step and passed its 495 s prepare deadline, and every part met its
cap with cells left to its run: base e87953729's tests/test_gpu_attention.py#8/21@prepare-sm90, its cells
timed on scratch fa4a9c8e6d and c371760b8b)."""

FINITE_AT_RUN = ("no check-1 site: the stability rule's finiteness (`stability.assert_finite`), its kernel "
                 "run and its outputs held against the host's float64 truth, which a prepare's compile-only "
                 "GPU cannot run")


def _heaviest_apart() -> list[Cell]:
    """The kernels flow's longest compiles in the order that leaves its four heaviest a part alone and pairs
    the rest (every eighth, after the Pallas-Triton prescaled cases at its parts 0 to 2), by their sm90
    prepare's measured seconds (trains 1577's #1/8 to #8/8 and e87953729's per-cell timings): the template's
    paged decode at every order, about 140 to 210 s an edge, and the verify block of 16 drafts, which beside
    the normal edge left itself and two lighter cells to its run by its prepare's cell cap (part 3: 369 s,
    against 122 to 242 s for the other seven parts), alone; the paged decode steps of 16 and 4 keys a page
    (part 6: 134 s, part 7: 122 s) together; the 1-key step and the verify blocks of 4 and 8 drafts with the
    prescaled cases, as before."""
    held = contracts.test_the_paged_decode_kernel_holds_every_order
    every_order = {edge: Cell(f"the template's paged decode holds every order: {edge}",
                              functools.partial(held, edge, "template_paged"), "sm90")
                   for edge in contracts.EDGES}
    pages = [Cell(f"a paged decode step of {page}-key pages is on par",
                  functools.partial(decode_template.a_paged_decode_step_of_small_pages_is_on_par, page))
             for page in decode_template.served_small_pages()]
    verify = [Cell(f"a verify block of {drafts} through the route is on par",
                   functools.partial(decode_template.a_verify_block_through_the_route_is_on_par, drafts))
              for drafts in (4, 8, 16)]
    if not pages:
        return [*every_order.values(), *verify]
    sixteen, four, one = pages
    largest, least, normal = (every_order[edge] for edge in ("near the largest", "near the least normal",
                                                             "normal"))
    return [sixteen, largest, least, normal, verify[2], one, verify[0], verify[1], four]


def _kernels(part: int) -> None:
    """Part `part` of every kernel cell below on this GPU (`gpu_flow.run_cells`), each one's failure kept and
    all raised together, a part's share of them (`parted`); the Mosaic cells on an H100 alone."""
    run_cells(parted([
        # The Pallas-Triton dK/dV launch's prescaled query on an H100: right and repeating (the pipeliner's
        # race, attention_triton_stages).
        *cells_of(triton_stages.a_prescaled_tritons_backward_is_on_par_and_repeats_on_an_h100, "sm90"),
        # Its longest compiles first, a part's first cell each (`parted`, every eighth), its four heaviest a
        # part alone and the lighter paired (`_heaviest_apart`). A cell's part is its place's: one placed
        # between others moves every cell after it into another part, whose prepare record main's does not
        # match (train 1482); a new cell goes last.
        *_heaviest_apart(),
        *(Cell(f"the Pallas-Triton mainloop's default is finite at fp32's edges: {family}",
               functools.partial(stability.default_is_finite, family, "triton"), at_run=FINITE_AT_RUN)
          for family in stability.GPU_TRITON_FAMILIES),
        # The stability cases whose kernel interpreted passes the CPU suite's target (`GPU_ONLY`), compiled.
        *(Cell(f"the accurate form is finite and as exact as the reference at fp32's edges: {family} {name}",
               functools.partial(
                   stability.test_the_accurate_form_is_finite_and_as_exact_as_the_reference_at_fp32s_edges,
                   family, name))
          for family, name in sorted(stability.GPU_ONLY["accurate"])),
        *(Cell(f"the Pallas-Triton backward reads a scaled forward's rows whatever its pass: {family}",
               functools.partial(
                   stability.test_the_frozen_triton_backward_reads_a_scaled_forwards_rows_whatever_its_pass,
                   family), at_run=FINITE_AT_RUN)
          for family in sorted(stability.GPU_ONLY["frozen rows"])),
        *(Cell(f"decode is finite and as exact as the reference at fp32's edges: {family} {form}",
               functools.partial(stability.test_decode_is_finite_and_as_exact_as_the_reference_at_fp32s_edges,
                                 family, form))
          for family, form in sorted(stability.GPU_ONLY["decode"])),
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


def test_the_attention_kernels_run_on_this_gpu_part0():
    _kernels(0)

def test_the_attention_kernels_run_on_this_gpu_part1():
    _kernels(1)

def test_the_attention_kernels_run_on_this_gpu_part2():
    _kernels(2)

def test_the_attention_kernels_run_on_this_gpu_part3():
    _kernels(3)

def test_the_attention_kernels_run_on_this_gpu_part4():
    _kernels(4)

def test_the_attention_kernels_run_on_this_gpu_part5():
    _kernels(5)

def test_the_attention_kernels_run_on_this_gpu_part6():
    _kernels(6)

def test_the_attention_kernels_run_on_this_gpu_part7():
    _kernels(7)
