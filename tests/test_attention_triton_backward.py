"""The Pallas-Triton mainloop's backward (`attention_triton.backward`) and the plain-JAX one's over the
template core's call forms and runs, on par with `attention.reference` from float64 in both forms, here
interpreted and on a GPU: tests/test_attention_triton.py's helpers, a module of its own so a GPU tier's
prepare of a file a unit fits its deadline (row 12671)."""
import jax.numpy as jnp
import pytest
from test_attention_template import CASES, RUN_CASES
from test_attention_triton import BACKWARD_FORMS, PINNED, TEMPLATE_FORMS, check_backward, check_backward_each

from dew.nn.kernels.templates import attention_triton

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")


_BACKWARD_FORM_BATCHES = [BACKWARD_FORMS[:len(BACKWARD_FORMS) // 2],
                          BACKWARD_FORMS[len(BACKWARD_FORMS) // 2:]]


@pytest.mark.parametrize("config", PINNED[:1], ids=str)
@pytest.mark.parametrize("forms", _BACKWARD_FORM_BATCHES, ids=["part-a", "part-b"])
def test_the_backward_is_on_par_over_every_call_form(forms, config):
    """Each call form's keys, fp32, no hooks, at a pinned dQ and dK/dV config, in both default and accurate
    forms sharing one reference per draw (each config's tiles walk the forms alike;
    tests/test_attention_triton.py's pinned configs take the rest)."""
    for form in forms:
        check_backward_each(CASES[form], (), jnp.float32, [(config, None)], forms=TEMPLATE_FORMS)


@pytest.mark.parametrize("config", PINNED[:1], ids=str)
def test_the_plain_backward_is_on_par_over_runs(config):
    """Each query's runs on the plain-JAX mainloop: its query walk takes its ranges as the forward does, and
    its key walk reads the query blocks some range of which holds its keys, in both default and accurate
    forms sharing one reference per draw."""
    for form in RUN_CASES:
        check_backward_each(RUN_CASES[form], (), jnp.float32, [(config, None)], mainloop="portable",
                            forms=TEMPLATE_FORMS)


_OTHER_CALL_FORMS = tuple(f for f in CASES if f not in BACKWARD_FORMS)
_OTHER_FORM_BATCHES = [_OTHER_CALL_FORMS[i:i + 4] for i in range(0, len(_OTHER_CALL_FORMS), 4)]


@pytest.mark.parametrize("forms", _OTHER_FORM_BATCHES,
                         ids=[f"part-{i}" for i in range(len(_OTHER_FORM_BATCHES))])
def test_the_backward_is_on_par_over_the_core_s_other_call_forms(forms):
    """The rest of the template core's call forms, the dK/dV launch at warps and stages of its own."""
    for form in forms:
        check_backward(CASES[form], (), jnp.float32, PINNED[0], attention_triton.Tiles(32, 32, 8, 3))
