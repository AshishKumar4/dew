"""Check 2's native witness for the Mosaic attention template (tests/attention_witness.py, rows 2084 (f) and
6130), on Mosaic GPU's interpreter: the forward's certify launch's states and output inside their step
enclosures (nulls), full, causal, windowed, over packed documents and capped, and each fault the witness
exists for refused at its elements: a dropped rescale, a maximum from the wrong tile, sums rounded to bf16
where the walk holds fp32, a mask off by one key, a window's or the documents' records held as one
undivided call's, and a cap's read; and the fast backward's gradients inside their enclosures, capped
too, its faults (a wrong scale, a sixty-fourth off, a mask, a cap) refused. A GPU's native launches run
the same checks in the native certificates' flow (tests/test_native_certificates.py)."""

import numpy as np
import pytest
from attention_witness import (
    FORMS,
    SHAPE,
    ForwardProducts,
    assert_backward_faults_refused,
    assert_faults_refused,
    assert_two_launches_held_to_their_own_d,
    assert_witnessed,
    attention_lane,
    emulated_exp2,
    launched,
    mask_of,
    operands,
    refused,
    walk_factor,
    witnessed,
)
from interval_certificates import Iv, exp2, within


def test_each_stored_state_holds_and_each_fault_is_refused():
    """Every forward form's stored states and output lie in their step enclosures (draw 0), and every
    forward fault is refused at its elements (draw 2), sharing `_certified_interpreted` compiles and
    `attention_lane` in one process so the five interpreted Mosaic forwards compile once."""
    q, k, _ = operands(0)
    products = ForwardProducts(q, k)
    for form in FORMS:
        assert_witnessed(0, form, interpret=True, products=products)
    with pytest.raises(ValueError):
        assert_witnessed(2, "full", interpret=True, products=products)
    assert_faults_refused(interpret=True)


def test_a_lagging_walk_holds_its_enclosure_and_its_exact_maximums_reading_is_refused():
    """The certify launch's walk at its production lag (`algebra.Forward.lag`) holds the step enclosures that
    model it; read as an exact maximum's walk, its records are refused. Its keys grow along the sequence, so
    a later key tile's peak passes a row's maximum within the lag, where the walk keeps that maximum."""
    q, k, v = operands(0)
    ramp = np.linspace(1.0, 2.0, SHAPE[1], dtype=np.float32)[None, :, None, None]
    k = (np.asarray(k, np.float32) * ramp).astype(k.dtype)
    records = launched(q, k, v, "full", interpret=True, site="lagging")
    assert records["lag"] is not None
    for name, (held, inside) in witnessed(q, k, v, mask_of("full"), records).items():
        assert held.any() and inside[held].all(), name

    # A row whose next tile's exact peak passes its maximum within the lag keeps that maximum.
    keys = np.repeat(np.asarray(k, np.float64), SHAPE[2] // k.shape[2], 2)
    logits = np.einsum("bqhd,bkhd->bhqk", np.asarray(q, np.float64), keys) * walk_factor(SHAPE[3])
    peaks = logits.reshape(*logits.shape[:3], -1, records["tile"]).max(-1).transpose(0, 1, 3, 2)
    m = records["m"]
    assert np.any((m[:, :, 1:] == m[:, :, :-1]) & (peaks[:, :, 1:] > m[:, :, :-1])), "the lag kept no maximum"
    assert refused(witnessed(q, k, v, mask_of("full"), dict(records, lag=None)), "m")


def test_the_lanes_exponential_lies_in_its_enclosure_and_past_the_special_function_units():
    """`emulated_exp2`'s enclosure holds `exponentials.emulated_exp2` over the walk's exponents (0 at and
    below -127), and the special-function units' enclosure (`exp2`) does not hold all of them: a tile's
    emulated columns, which the witness reads from the launch (`lanes_taken`), need their own."""
    import jax

    from dew.nn.kernels.templates import exponentials

    x = np.concatenate([np.linspace(-130.0, 0.0, 4001, dtype=np.float32), np.float32([-127.0, -126.5])])
    found = np.asarray(jax.jit(exponentials.emulated_exp2)(x), np.float64)
    lane = attention_lane()
    held = emulated_exp2(Iv(x.astype(np.float64), x.astype(np.float64)), lane)
    assert within(found, held).all()
    assert not within(found, exp2(Iv(x.astype(np.float64), x.astype(np.float64)), lane)).all()


def test_two_launches_are_held_to_their_own_refined_d(with_deterministic_ops):
    """Two launches' gradients held to their own schedule, and each fault of them refused on that single
    interpreted launch (`attention_witness.TWO_LAUNCH_FAULTS`)."""
    assert_two_launches_held_to_their_own_d(interpret=True)


def test_each_backward_fault_is_refused_at_its_elements():
    """Every backward fault refused on the deduplicated interpreted launches
    (`assert_backward_faults_refused`)."""
    assert_backward_faults_refused(interpret=True)


