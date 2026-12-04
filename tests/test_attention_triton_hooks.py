"""The Pallas-Triton mainloop's backward (`attention_triton.backward`) under every score hook, its
parameters' and initial state's gradients on par with `attention.reference` from float64 in both forms,
here interpreted and on a GPU: tests/test_attention_triton.py's helpers, a module of its own so a GPU
tier's prepare of a file a unit fits its deadline (row 12671: this sweep alone took 2,954 s of its file's
6,746)."""
import pytest
from test_attention_template import CASES
from test_attention_triton import DTYPE_IDS, PINNED, SCORE_HOOKS, TEMPLATE_FORMS, check_backward

from dew.nn.kernels.templates import attention_triton

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")


HOOKED_DTYPES = [(name, dtype) for name in SCORE_HOOKS for dtype in attention_triton.DTYPES
                 if dtype == attention_triton.DTYPES[0] or name == "softcap-sinks-alibi"]
"""Each score hook in the mainloop's first dtype, and the hooks combined (a softcap, sinks and slopes at
once: every parameter kind's gradient beside the initial state's) in each other: a hook's arithmetic is
its dtype's alone where the backward's own products are."""


@pytest.mark.parametrize("options", TEMPLATE_FORMS.values(), ids=TEMPLATE_FORMS)
@pytest.mark.parametrize(("hooks", "dtype"), HOOKED_DTYPES,
                         ids=[f"{name}-{DTYPE_IDS[attention_triton.DTYPES.index(dtype)]}"
                              for name, dtype in HOOKED_DTYPES])
def test_the_backward_is_on_par_under_every_score_hook(hooks, dtype, options):
    """Each score hook over causal packed documents under a window: the gradients of its parameters and
    of the initial state too, in both forms."""
    hooks = SCORE_HOOKS[hooks]
    check_backward(CASES["causal-documents-window"], hooks, dtype, PINNED[0], **options)
