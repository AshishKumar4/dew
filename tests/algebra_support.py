"""Run a reduction's derived forms on one tile or a sequence of tiles."""

from dew.algebra import SATURATION, derive, walks
from dew.algebra.forms import Derived


def shaped(tile: dict) -> dict:
    return {name: (value.shape, value.dtype) for name, value in tile.items()}


def walked(forms: Derived, tiles: list[dict], product=None, stepped=None):
    state = forms.init(shaped(tiles[0]))
    for tile in tiles:
        state = forms.step(state, tile, product=product, stepped=stepped)
    return state


def one_tile(declaration: derive.Reduction, tile: dict):
    forms = walks.derive(declaration, accurate=False, saturation=SATURATION)
    shapes = shaped(tile)
    return forms.finish(forms.step(forms.init(shapes), tile), tile, shapes=shapes)
