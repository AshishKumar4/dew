"""The tanh GELU (`gelu_tanh`) and its gradient on par with torch's from its float64 run (check 1), a site
main's CI found red (its gradient 2.2 times torch's error after the logistic's derived default slope)."""

import jax
import numpy as np
from reference_error import as_given, assert_as_exact, with_gradients

GELU_TANH_SEEDS = 8
"""Check 1's declared seeds for the tanh GELU, sized by `seeds_for` on armada."""


def test_the_tanh_gelu_and_its_gradient_are_as_exact_as_torchs():
    """The tanh GELU (`gelu_tanh`, Hugging Face's gelu_pytorch_tanh) in fp32: its value and its input's
    gradient under a drawn cotangent are on par with torch's `gelu(approximate='tanh')` from its float64
    run (check 1), over drawn inputs at scale 4, which reach both tails: where the positive tail's
    sigmoid rounds to 1, from x near 5, the gradient keeps the term autodiff of the sigmoid drops."""
    import torch
    from reference_error import torch_with_gradients

    from dew.nn.activations import gelu_tanh

    def draw(seed):
        rng = np.random.default_rng([0x6E, seed])
        return tuple((scale * rng.standard_normal((64, 256))).astype(np.float32) for scale in (4, 1))

    def named(run):
        """`run`'s value and gradient by name."""
        return as_given(lambda *inputs: dict(zip(("value", "gradient"), run(*inputs), strict=True)))

    def theirs(dtype):
        pulled = torch_with_gradients(lambda x: torch.nn.functional.gelu(x, approximate="tanh"))
        return named(lambda x, cotangent: pulled(np.asarray(x, dtype), np.asarray(cotangent, dtype)))

    assert_as_exact(named(jax.jit(with_gradients(gelu_tanh))), theirs(np.float32), draw, "the tanh gelu",
                    seeds=GELU_TANH_SEEDS, truth_fn=theirs(np.float64))
