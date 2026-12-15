"""Run a reduction's derived forms over a sequence of tiles."""

from dew.algebra.forms import Derived


def shaped(tile: dict) -> dict:
    return {name: (value.shape, value.dtype) for name, value in tile.items()}


def walked(forms: Derived, tiles: list[dict], product=None, stepped=None):
    state = forms.init(shaped(tiles[0]))
    for tile in tiles:
        state = forms.step(state, tile, product=product, stepped=stepped)
    return state


def swiglu_pulled(dtype):
    """A mixture's SwiGLU prologue's pullback as `gemm._prologue_pulled` traces it on a product's tiles in
    `dtype`: the gate's and up's cotangents from the accumulator's, each row's routed mask beside."""
    import jax
    import jax.numpy as jnp

    from dew.nn.activations import gated_hook
    from dew.nn.kernels import gemm

    meaning = gemm._meaning_of(gated_hook("swiglu"))

    def formed(x, up):
        return meaning(x.astype(dtype), up).astype(dtype)

    def pulled(acc, gate, up, active):
        gradients = jax.vjp(formed, gate, up)[1](acc.astype(dtype))
        return tuple(jnp.where(active[:, None] != 0, each, 0) for each in gradients)

    return pulled
