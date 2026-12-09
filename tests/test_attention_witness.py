"""Check 2's native witness for the Mosaic attention template (tests/attention_witness.py, rows 2084 (f) and
6130), on Mosaic GPU's interpreter: the forward's certify launch's states and output inside their step
enclosures (nulls), full, causal, windowed, over packed documents and capped, and each fault the witness
exists for refused at its elements: a dropped rescale, a maximum from the wrong tile, sums rounded to bf16
where the walk holds fp32, a mask off by one key, a window's or the documents' records held as one
undivided call's, and a cap's read; and the fast backward's gradients inside their enclosures, capped
too, its faults (a wrong scale, a sixty-fourth off, a mask, a cap) refused. A GPU's native launches run
the same checks in the native certificates' flow (tests/test_native_certificates.py)."""

import pytest
from attention_witness import (
    FORMS,
    ForwardProducts,
    assert_backward_faults_refused,
    assert_faults_refused,
    assert_two_launches_held_to_their_own_d,
    assert_witnessed,
    operands,
)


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


def test_two_launches_are_held_to_their_own_refined_d(with_deterministic_ops):
    """Two launches' gradients held to their own schedule, and each fault of them refused on that single
    interpreted launch (`attention_witness.TWO_LAUNCH_FAULTS`)."""
    assert_two_launches_held_to_their_own_d(interpret=True)


def test_each_backward_fault_is_refused_at_its_elements():
    """Every backward fault refused on the deduplicated interpreted launches
    (`assert_backward_faults_refused`)."""
    assert_backward_faults_refused(interpret=True)


