"""Run a reduction's derived forms over a sequence of tiles."""

from dew.algebra.forms import Derived


def shaped(tile: dict) -> dict:
    return {name: (value.shape, value.dtype) for name, value in tile.items()}


def walked(forms: Derived, tiles: list[dict], product=None, stepped=None):
    state = forms.init(shaped(tiles[0]))
    for tile in tiles:
        state = forms.step(state, tile, product=product, stepped=stepped)
    return state


def recurrence_tiles(*, apart=0):
    """The four recurrence maps used to exercise reduction derivation and class reuse."""
    import jax
    import jax.numpy as jnp

    from dew.algebra import Reduction
    from dew.nn.kernels.recurrence_algebra import score_products, tile_indices

    def pairs(products, decays, scales):
        rows, cols = tile_indices(products.shape)
        return jnp.where(rows > cols, products * decays * scales[:, None], 0.0)

    def scores(products, decays, scales):
        rows, cols = tile_indices(products.shape)
        keep = rows >= cols if not apart else jax.lax.div(rows, apart) > jax.lax.div(cols, apart)
        return score_products(products, decays, keep, scales)

    tile = ("rows", "columns")
    factors = dict.fromkeys(("products", "decays"), tile)
    return {
        "pairs": Reduction(pairs, {**factors, "scales": ("rows",)}, "columns"),
        "scores": Reduction(scores, {**factors, "scales": ("columns",)}, "columns"),
        "key": Reduction(lambda word, strength: word * strength,
                         dict.fromkeys(("word", "strength"), tile), "columns"),
        "band": Reduction(lambda row, key, pair: row * key * pair,
                          dict.fromkeys(("row", "key", "pair"), tile), "columns"),
    }


