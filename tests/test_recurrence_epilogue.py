"""The layers' gates and gated norm in the chunked op (row 1967): a gated delta net's chunked call on the
hooks its decode token takes, and Kimi delta attention's decay's gate law, on par with the recurrence a token
at a time, and the recurrence template's output launch taking the norm (`templates.recurrence.output.Normed`),
on par with the norm after the launches."""


import jax
import jax.numpy as jnp
import pytest

from dew.nn import norms
from dew.nn.kernels import generation
from dew.nn.kernels.templates import resources
from dew.nn.kernels.templates.recurrence import mainloop, template

NORM_FORMS = {
    'norm before gate': {},
    'gate before norm, weight rounded': {'gate_first': True, 'rounded': True},
}
"""The epilogue's norm forms (`norms.OutputNorm`): Qwen3-Next's and Kimi's, and Mamba-2's
`MambaRMSNormGated`'s."""


def epilogue_norm(form: dict | None = None) -> norms.OutputNorm:
    """`epilogue_run`'s sigmoid-gated norm of `form` (`NORM_FORMS`), its output read back in bf16."""
    return norms.OutputNorm(1e-6, 'sigmoid', read_in='bfloat16', **(form or {}))


def epilogue_tiles(block: int, residents: resources.Residents | None = None) -> mainloop.Tiles:
    """`epilogue_run`'s tiles at the output launch's value `block`, its launches' programs a multiprocessor at
    most `residents`."""
    return mainloop.Tiles(32, 1, block_o=block, chunk=64, residents=residents or resources.Residents())


def epilogue_run(block: int, fused: bool, form: dict | None = None,
                 residents: resources.Residents | None = None):
    """The template's rule at the output launch's value `block` (`template.mosaic_rule`, interpreted off a
    GPU) with the sigmoid-gated norm of `form` (`NORM_FORMS`) in its output launch (`fused`), or after its
    launches (`norms.output_normed`), its launches' programs a multiprocessor at most `residents`: its output,
    a forward without a gradient's (a training call's norm follows its launches, `template.trained_form`)."""
    norm, tiles = epilogue_norm(form), epilogue_tiles(block, residents)

    def output(q, k, v, g, beta, z, weight):
        if fused:
            out, _ = template.mosaic_rule(q, k, v, g, beta, tiles=tiles, scale=0.125, normed=norm, gate=z,
                                          weight=weight)
            return out
        out, _ = template.mosaic_rule(q, k, v, g, beta, tiles=tiles, scale=0.125)
        return norms.output_normed(norm, out, z, weight, jnp.bfloat16, jnp.float32)

    return output


def test_a_norm_form_the_fused_kernel_lacks_is_xlas_alone():
    """A gate-first norm (`OutputNorm.gate_first`, Mamba-2's form) after a chunked call: XLA's, its route
    reported with the form's refusal, and refused where a call names the fused kernel for it
    (`dew.kernels.use(rms_norm='pallas')`), never run as another kernel's arithmetic (train 1473's head
    review)."""
    from dew import kernels
    from dew.nn.kernels.selection import KernelRefused

    norm = norms.OutputNorm(1e-6, 'silu', gate_first=True)
    out, z = (jnp.ones((1, 2, 1, 8), jnp.bfloat16) for _ in range(2))

    def normed():
        return norms.output_normed(norm, out, z, jnp.ones((8,), jnp.float32), jnp.bfloat16, jnp.float32)

    with generation.routes() as found:
        jax.eval_shape(normed)
    assert [route.kernel for route in found if route.choice == generation.Choice.RMS_NORM] == ['xla'], found
    # On an H100's facts, so the form is the kernel's first refusal (off a GPU its capability's is).
    with generation.assumed('sm90'), kernels.use(rms_norm='pallas'), pytest.raises(KernelRefused) as refused:
        jax.eval_shape(normed)
    assert refused.value.first.code == 'form'


