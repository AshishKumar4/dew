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
    BACKWARD_FAULTS,
    FAULTS,
    FORMS,
    TWO_LAUNCH_FAULTS,
    assert_backward_faults_refused,
    assert_faults_refused,
    assert_two_launches_held_to_their_own_d,
    assert_witnessed,
)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("seed", [0])
def test_each_stored_state_and_the_output_lie_in_their_step_enclosures(form, seed):
    assert_witnessed(seed, form, interpret=True)


@pytest.mark.parametrize("fault", FAULTS)
def test_each_fault_is_refused_at_its_elements(fault):
    assert_faults_refused(interpret=True, faults=(fault,))


@pytest.mark.parametrize("fault", [None, *TWO_LAUNCH_FAULTS], ids=["held", *TWO_LAUNCH_FAULTS])
def test_two_launches_are_held_to_their_own_refined_d(fault, with_deterministic_ops):
    """Two launches' gradients held to their own schedule, and each fault of them refused, as the fused
    launch's (its D and denominator) at dK, apart (`attention_witness.TWO_LAUNCH_FAULTS`)."""
    assert_two_launches_held_to_their_own_d(interpret=True, held=fault is None,
                                            faults=() if fault is None else (fault,))


@pytest.mark.parametrize("fault", BACKWARD_FAULTS)
def test_each_backward_fault_is_refused_at_its_elements(fault):
    assert_backward_faults_refused(interpret=True, faults=(fault,))


