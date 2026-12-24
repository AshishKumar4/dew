"""Check 2's native certificates for the fused template kernels (ledger row 2084, kernel-templates.md §9):
each native kernel's output held element by element to the exact products of its operands, on the GPU that
compiles it, never to another implementation's error. The recurrence template's gated delta rule with a
decay a head, each record its launches store between them held inside its launch step's enclosure on the
native records the step reads (`recurrence_witness`), its faults a dropped carry, a state rounded to bf16
where fp32 is held, the decay from rounded cumulative sums and an off-by-one chunk boundary. The attention
template's Mosaic forward, each online-softmax state its certify launch stores after a key tile and its
output held inside one plain step's enclosure on the state before it (`attention_witness`), full, causal,
windowed, over packed documents and capped, its faults a dropped rescale, a maximum from the wrong tile,
sums rounded to bf16, a mask off by one key, a window's or the documents' records held as one undivided
call's and a cap's read; and its fast backward's gradients held to their enclosures from the forward's
stored residuals, capped too, its faults a wrong scale, a sixty-fourth off, a mask and a cap."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import recurrence_witness as rw
import tier_wire
from attention_witness import (
    ACCURATE_FORMS,
    FORMS,
    assert_backward_faults_refused,
    assert_backward_witnessed,
    assert_contracted_row_held,
    assert_faults_refused,
    assert_logit_past_its_maximum_held,
    assert_witnessed,
)
from gpu_flow import Cell, in_parts, run_cells
from interval_certificates import PLAIN_EXPONENTS, Lane, exp2_reach, exp_reach, tanh_reach
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from native_certificates import PTX_EX2
from reference_error import ahead_arm

from dew.nn.kernels import generation
from dew.nn.kernels.templates.recurrence import mainloop

pytestmark = pytest.mark.gpu(reason="a native kernel, certified on the GPU that compiles it")


def mosaic_exp2(semantics: str, function=jnp.exp2, approx: bool = True):
    """Mosaic GPU's `function` (`exp2`) on fp32 operands, a multiple of 128 of them, in a kernel lowered with
    `semantics` (`plgpu.LoweringSemantics`' name: Lane, mma.sync's bundle's; Warpgroup, wgmma's) under
    `approx_math` where `approx` (a launch of no hook its approximation refuses, `approximate`; a capped
    score's tanh takes none), beside each operand's product with 2^-100 (whether a product below the normal
    range flushes)."""
    def body(x_ref, out_ref, tiny_ref):
        span = pl.ds(jax.lax.axis_index("x") * 128, 128)
        value = x_ref[span]
        out_ref[span] = function(value)
        tiny_ref[span] = value * np.float32(2.0 ** -100)

    def run(x):
        f32 = jax.ShapeDtypeStruct(np.shape(x), jnp.float32)
        params = plgpu.CompilerParams(approx_math=approx,
                                      lowering_semantics=getattr(plgpu.LoweringSemantics, semantics))
        kernel = plgpu.kernel(body, out_type=(f32, f32), grid=(np.size(x) // 128,), grid_names=("x",),
                              compiler_params=params)
        # Compiled in a tier's prepare and run in its run, one label a shape (`ahead_arm`, row 8497).
        named = f"Mosaic GPU's {function.__name__}{'' if approx else ', exact'}, {semantics}"
        ran = ahead_arm(jax.jit(kernel), f"{named}, {np.size(x)} operands")
        return tuple(np.asarray(out, np.float64) for out in ran(np.asarray(x, np.float32)))

    return run


@functools.cache
def mosaic_lane() -> Lane:
    """The arithmetic the recurrence mainloop's launches run in on this GPU, probed natively in each lowering
    its bundles take: `exp2`'s reach (`interval_certificates.exp2_reach`), approximated or not, over the
    accurate forms' fractions and a plain decay's whole exponent (`PLAIN_EXPONENTS`), at most PTX's
    (`PTX_EX2`, past it a finding); `tanh`'s unapproximated (`interval_certificates.tanh_reach`, a
    capped attention score's); `exp`'s unapproximated (`interval_certificates.exp_reach`, an accurate
    backward's weights', `attention_gradient.below`), which keeps every subnormal weight (its probe refusing
    a flushed one: no lowering under test grants itself the flush); and whether an fp32 product below the
    normal range
    flushes (2^-30 times 2^-100); a 16-bit call's. Its fp32 adds, multiplies, contractions and casts to bf16
    and fp16 round to nearest, subnormals kept (row 2084's link 3 probe, both GPUs and lowerings)."""
    reaches, flushes, tanh_reaches, exp_reaches = [], False, [], []
    for semantics in ("Lane", "Warpgroup"):
        for approx in (True, False):
            run = mosaic_exp2(semantics, approx=approx)
            # The accurate forms' fractions and a plain decay's whole exponent (`PLAIN_EXPONENTS`).
            for low, high in ((-2.0, 2.0), PLAIN_EXPONENTS):
                reaches.append(exp2_reach(lambda x, run=run: run(x)[0], low, high))
            flushes |= bool(np.any(run(np.full(128, 2.0 ** -30, np.float32))[1] == 0))
        tanh_run = mosaic_exp2(semantics, jnp.tanh, approx=False)
        tanh_reaches.append(tanh_reach(lambda x, run=tanh_run: run(x)[0]))
        exp_run = mosaic_exp2(semantics, jnp.exp, approx=False)
        exp_reaches.append(exp_reach(lambda x, run=exp_run: run(x)[0], flushes=False))
    # The witness takes the ISA's stated reach, the probes within it, not the sampled one; tanh's and exp's,
    # which no instruction states (LLVM's expansions, taking no approximation), their sampled ones.
    assert max(reaches) <= PTX_EX2, reaches
    return Lane(PTX_EX2, flushes, mainloop.block_of(mainloop.family_of(jnp.bfloat16)), plain_reach=PTX_EX2,
                tanh_reach=max(tanh_reaches), exp_reach=max(exp_reaches), exp_flushes=False)


def the_recurrence_templates_records_certify_natively_a_step_at_a_time(generation_name, regime):
    """Every record of the recurrence template's native bf16 call of three chunks and two value heads on one
    key head, forced (`generation.chosen`, `recurrence_witness.recorded`), lies inside its launch step's
    enclosure on the native records the step reads, each chunk's from the fp32 memory it enters, under each
    regime of decay (`REGIMES`): its inverses, weighted keys, corrected values, outputs, and stored and fp32
    memories; the certify build is the production program bit for bit, and each chunk's stored entering
    memory is the fp32 memory the chunks before it leave, rounded as stored (end_j == start_{j+1})."""
    with generation.assumed(generation_name):
        run = rw.recorded(*rw.draw(0, regime, heads=2))
    # Its one run recorded: a GPU tier's prepare gives it zeros, which judge nothing (as the attention
    # witness's, row 9546); judged there, the cell went unprepared, its run compiling on its GPU (row 7882).
    if tier_wire.preparing():
        return
    held = rw.witness(run, mosaic_lane())
    for name in rw.RECORDS:
        assert np.all(held[name]), (name, np.mean(held[name]))


def the_recurrence_step_witness_refuses_a_dropped_carry_and_a_state_rounded_to_bf16_natively(
        generation_name):
    """The native step witness's carry faults, each refused where it lands
    (`recurrence_witness.assert_carry_faults_refused`): a dropped carry and a state rounded to bf16 where
    fp32 is held."""
    with generation.assumed(generation_name):
        rw.assert_carry_faults_refused(mosaic_lane(), heads=2)


def the_recurrence_witness_refuses_rounded_cumulative_sums_and_an_off_by_one_boundary(
        generation_name):
    """The native step witness's step faults, each refused where it lands
    (`recurrence_witness.assert_step_faults_refused`): decays from a difference of fp32 cumulative sums
    (row 2066's defect) and each chunk's boundary a token early."""
    with generation.assumed(generation_name):
        rw.assert_step_faults_refused(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_a_write_gate_on_the_keys_side_natively(generation_name):
    """The native step witness where the write gate takes the keys' side
    (`recurrence_witness.assert_keys_gated_witnessed`, Mamba2's SSD under the fast forms): a native bf16 call
    of two value heads, every record it keeps inside its step's enclosure, and a kernel reading every write
    gate as one refused."""
    with generation.assumed(generation_name):
        rw.assert_keys_gated_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_values_passed_in_parts_natively(generation_name):
    """The native step witness where the launches hold the values they pass in parts
    (`recurrence_witness.assert_parts_witnessed`): native fp32 calls with the delta rule and without it, and a
    bf16 call without it unrounded, of two value heads, every record inside its step's enclosure, and the fp32
    call run in bf16 refused."""
    with generation.assumed(generation_name):
        rw.assert_parts_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_the_inference_forward_natively(generation_name):
    """The native step witness of a bf16 forward no gradient follows
    (`recurrence_witness.assert_inference_witnessed`): with the delta rule and without it, two value heads,
    its states then output launches at its own tiles (`Tiles.forward`), its native configurations' records
    each inside its step's enclosure, as the interpreted witness holds them (row 10665)."""
    with generation.assumed(generation_name):
        rw.assert_inference_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_the_delta_rules_fast_backward_natively(generation_name):
    """The native step witness of the delta rule's fast backward
    (`recurrence_witness.assert_backward_witnessed`): every record each launch keeps, for a native bf16 call
    of two value heads, inside its step's enclosure."""
    with generation.assumed(generation_name):
        rw.assert_backward_witnessed(mosaic_lane(), heads=2)


def the_recurrence_witness_holds_a_decay_a_key_dimensions_fast_backward_natively(generation_name, heads):
    """The native step witness of a decay a key dimension's fast backward
    (`recurrence_witness.assert_key_backward_witnessed`): every record each launch keeps, for a native bf16
    call of `heads` value heads on one key head, inside its step's enclosure: two, whose finished queries'
    and keys' gradients land fp32 for their key head's sum, and one, Kimi Linear's, whose land in bf16
    (`mainloop.finished_form`, row 11954)."""
    with generation.assumed(generation_name):
        rw.assert_key_backward_witnessed(mosaic_lane(), heads=heads)


def the_recurrence_witness_holds_a_decay_a_key_dimension_natively(generation_name, width):
    """The native step witness under a decay a key dimension
    (`recurrence_witness.assert_key_decays_witnessed`): a native bf16 call of two value heads, every record
    inside its step's enclosure, and a kernel reading each token's mean decay for all its keys refused, at
    `width` keys (128 its prefix a running sum down each column, 64 the doubling scan)."""
    with generation.assumed(generation_name):
        rw.assert_key_decays_witnessed(mosaic_lane(), heads=2, width=width)


def the_attention_templates_states_certify_natively_a_step_at_a_time(generation_name, form):
    """Every online-softmax state the attention template's certify launch stores after a key tile, and its
    output, lies inside its step's enclosure on the state before it, under `form`: full, causal, windowed or
    over packed documents (`attention_witness.assert_witnessed`), at this GPU's `ex2` (PTX's reach)."""
    with generation.assumed(generation_name):
        assert_witnessed(0, form, interpret=False, lane=mosaic_lane())


def the_attention_backwards_gradients_certify_natively(generation_name, form, backward):
    """Every gradient of the attention template's `backward` ('fast', or 'accurate': two launches) under
    `form` lies inside its enclosure from the forward's stored residuals
    (`attention_witness.assert_backward_witnessed`), at this GPU's `ex2` (PTX's reach)."""
    with generation.assumed(generation_name):
        assert_backward_witnessed(0, form, interpret=False, lane=mosaic_lane(),
                                  accurate=backward == "accurate")


def the_attention_backward_witness_refuses_its_faults_natively(generation_name):
    """The backward witness's faults, each refused where it lands natively
    (`attention_witness.assert_backward_faults_refused`)."""
    with generation.assumed(generation_name):
        assert_backward_faults_refused(interpret=False, lane=mosaic_lane())


def the_attention_backward_holds_its_logits_past_their_maximum_natively(generation_name):
    """The backward witness holds a native call's weights past one: a full row whose fold's FMA keeps its
    product's residual past the stored maximum (`attention_witness.assert_contracted_row_held`), and two
    launches over a row whose recomputed logit passes it (`assert_logit_past_its_maximum_held`, the GPU
    tier's deterministic ops)."""
    with generation.assumed(generation_name):
        assert_contracted_row_held(interpret=False, lane=mosaic_lane())
        assert_logit_past_its_maximum_held(interpret=False, lane=mosaic_lane())


def the_attention_witness_refuses_its_faults_natively(generation_name):
    """The attention step witness's faults, each refused where it lands natively
    (`attention_witness.assert_faults_refused`): a dropped rescale, a maximum from the wrong tile, sums
    rounded to bf16, a mask off by one key, and a window's or the documents' records held as one undivided
    call's."""
    with generation.assumed(generation_name):
        assert_faults_refused(interpret=False, lane=mosaic_lane())


GENERATIONS = ("sm80", "sm90")
"""The lanes' GPU generations, each cell run under its own (`gpu_flow.Cell`)."""
RECURRENCE_GENERATIONS = (*GENERATIONS, "sm100")
"""The recurrence template's: the lanes' and a B200's, whose tcgen05 launches a native window certifies."""
SIGNS = {True: "gaussian", False: "same sign"}


def cell(check, *args) -> Cell:
    """`check` on `args` as one cell of the flow, labelled by its name and arguments, run under the
    generation among them (`gpu_flow.Cell`), its kernels Mosaic GPU's."""
    shown = [SIGNS[arg] if isinstance(arg, bool) else getattr(arg, "__name__", str(arg)) for arg in args]
    generation = next((arg for arg in args if arg in RECURRENCE_GENERATIONS), None)
    return Cell(f"{check.__name__.replace('_', ' ')}: {' '.join(shown)}", functools.partial(check, *args),
                generation, mosaic=True)


FLOWS = {
    # The recurrence's cells three flows: together they outlasted a prepare's group cap on sm90 (564 to 667 s
    # a train, then past the cap's 794 s at main 44d36fe6a06, its task 1524 interrupted with no report).
    "recurrence records": lambda: [
        cell(the_recurrence_templates_records_certify_natively_a_step_at_a_time, g, r)
        for g in RECURRENCE_GENERATIONS for r in rw.REGIMES],
    "recurrence witnesses": lambda: [
        *(cell(the_recurrence_step_witness_refuses_a_dropped_carry_and_a_state_rounded_to_bf16_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_refuses_rounded_cumulative_sums_and_an_off_by_one_boundary, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_a_decay_a_key_dimension_natively, g, w)
          for g in RECURRENCE_GENERATIONS for w in (64, 128)),
        *(cell(the_recurrence_witness_holds_a_write_gate_on_the_keys_side_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_values_passed_in_parts_natively, g)
          for g in RECURRENCE_GENERATIONS)],
    "recurrence passes": lambda: [
        *(cell(the_recurrence_witness_holds_the_inference_forward_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_the_delta_rules_fast_backward_natively, g)
          for g in RECURRENCE_GENERATIONS),
        *(cell(the_recurrence_witness_holds_a_decay_a_key_dimensions_fast_backward_natively, g, heads)
          for g in RECURRENCE_GENERATIONS for heads in (1, 2))],
    # The attention template's forward and backward cells a flow each: together a prepare's compile of them
    # set a train's wall (row 15253).
    "attention": lambda: [
        *(cell(the_attention_templates_states_certify_natively_a_step_at_a_time, g, form)
          for g in GENERATIONS for form in FORMS),
        *(cell(the_attention_witness_refuses_its_faults_natively, g)
          for g in GENERATIONS)],
    "attention backward": lambda: [
        *(cell(the_attention_backwards_gradients_certify_natively, g, form, "fast")
          for g in GENERATIONS for form in FORMS),
        *(cell(the_attention_backwards_gradients_certify_natively, g, form, "accurate")
          for g in GENERATIONS for form in ACCURATE_FORMS),
        *(cell(the_attention_backward_witness_refuses_its_faults_natively, g)
          for g in GENERATIONS),
        *(cell(the_attention_backward_holds_its_logits_past_their_maximum_natively, g)
          for g in GENERATIONS)],
}
"""The flows the native cells run in (`gpu_flow.run_cells`), a family's links each: a GPU part runs each
flow's cells in one batch, and a prepare's compile of one flow is a task of its own, the whole module's one
outlasting a prepare's task timeout (Train 1247's P01b, 27 minutes on sm90)."""


@in_parts(FLOWS)
def test_the_native_kernels_certify_on_this_gpu(part):
    """Check 2's native certificates of the template kernels on this GPU, a part a family (`gpu_flow`:
    no unit tests on GPUs; `in_parts` by name): every cell of `part` on each generation this
    device runs, its products admitted, its exact sums a depth step at a time, and each injected fault
    refused, each cell's failure kept and all raised together (row 12845: the flow's one way to split)."""
    run_cells(FLOWS[part]())
