"""The layers' gates and gated norm in the chunked op (row 1967): a gated delta net's chunked call on the
hooks its decode token takes, and Kimi delta attention's decay's gate law, on par with the recurrence a token
at a time, and a gated norm after a chunked call, its forms over their groups and the fused kernel it
names."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn import norms
from dew.nn.kernels import generation
from dew.nn.mixers.mamba2 import MambaRMSNormGated

MAMBA_FORMS = {'gate after wide': (False, False), 'gate after rounded': (False, True),
               'gate first wide': (True, False), 'gate first rounded': (True, True)}
"""`OutputNorm`'s `(gate_first, rounded)` forms, `MambaRMSNormGated`'s four."""


@pytest.mark.parametrize('heads', [1, 2], ids=['a group a head', 'a group over two heads'])
@pytest.mark.parametrize('form', MAMBA_FORMS.values(), ids=MAMBA_FORMS)
def test_an_output_norms_form_is_mamba2s_gated_norm_over_its_groups(form, heads):
    """`norms.output_normed` over bf16 rows of four heads of 64 values, each `OutputNorm` form (the gate
    first or after, the weight wide or the normalized rows rounded first), its group a head or two
    (`OutputNorm.heads`): bit for bit `MambaRMSNormGated` with as many groups (`groups` 4 or 2) in the
    matching form (`gate_after`, `scale_wide`), one arithmetic (`norms.gated_norm_rows`) for the layers' gated
    norms and the launch's."""
    gate_first, rounded = form
    rng = np.random.default_rng(1473)
    out, z = (jnp.asarray(rng.standard_normal((2, 3, 4, 64)), jnp.bfloat16) for _ in range(2))
    weight = jnp.asarray(1 + rng.standard_normal(256) / 8, jnp.float32)
    norm = norms.OutputNorm(1e-5, 'silu', gate_first=gate_first, rounded=rounded, heads=heads)
    found = norms.output_normed(norm, out, z, weight.reshape(4, 64), jnp.bfloat16, jnp.float32)
    layer = MambaRMSNormGated(1e-5, groups=4 // heads, gate_after=not gate_first, scale_wide=not rounded)
    expected = layer.apply({'params': {'weight': weight}}, out.reshape(2, 3, 256), z.reshape(2, 3, 256))
    np.testing.assert_array_equal(np.asarray(found.reshape(2, 3, 256), np.float32),
                                  np.asarray(expected, np.float32))


def test_a_gate_first_norm_after_a_chunked_call_takes_the_fused_kernel_it_is_named():
    """A gate-first norm (`OutputNorm.gate_first`, Mamba-2's form) after a chunked call: XLA's off a GPU, and
    Rime's launch on an H100 where a call names it (`dew.kernels.use(rms_norm='rime')`), whose rows gate
    before the norm as every gated form's do."""
    from dew import kernels

    norm = norms.OutputNorm(1e-6, 'silu', gate_first=True)
    out, z = (jnp.ones((1, 2, 1, 8), jnp.bfloat16) for _ in range(2))

    def normed():
        return norms.output_normed(norm, out, z, jnp.ones((8,), jnp.float32), jnp.bfloat16, jnp.float32)

    def routed() -> list[str]:
        with generation.routes() as found:
            jax.eval_shape(normed)
        return [route.kernel for route in found if route.choice == generation.Choice.RMS_NORM]

    assert routed() == ['xla']
    with generation.assumed('sm90'), kernels.use(rms_norm='rime'):
        assert routed() == ['rime']
