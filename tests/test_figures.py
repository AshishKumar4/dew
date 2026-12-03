"""`dew.figures`' charts as the tutorials and docs draw them from their runs' values, each read back from its
SVG as a reader sees it: what each mark's place, size, fill and animation say of the values given."""

import re
from fractions import Fraction
from xml.etree import ElementTree

import numpy as np

from dew import figures

SVG = "{http://www.w3.org/2000/svg}"


def read(figure: figures.Figure) -> ElementTree.Element:
    """The figure's SVG as a notebook shows it (`_repr_html_`), parsed."""
    return ElementTree.fromstring(figure._repr_html_())


def keyframes(root: ElementTree.Element, element: ElementTree.Element) -> list[tuple[float, str]]:
    """Each (percent of the loop, declarations) step of `element`'s animation, from the figure's
    stylesheet."""
    name = re.search(r"animation:(\S+)", element.get("style", ""))[1]
    block = re.search(rf"@keyframes {name}\{{(.*?)\}}\}}", root.find(f"{SVG}style").text)[1] + "}"
    steps = re.findall(r"([\d.]+)%\{([^}]*)\}", block)
    return [(float(percent), declarations) for percent, declarations in steps]


CELL = Fraction(1, 200)
"""Half a hundredth: a place the figure writes stands for one within this of it on each axis."""


def cell(point: tuple[Fraction, Fraction]) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """The square of places a written `point` stands for."""
    return (point[0] - CELL, point[1] - CELL), (point[0] + CELL, point[1] + CELL)


def test_one_frame_of_images_takes_its_caption_still():
    """One frame of images with its caption is a still grid, its caption drawn without animation, where
    animating the caption on the still figure's zero-second loop raised."""
    batch = np.full((2, 4, 4, 3), 128, np.uint8)
    still = read(figures.images([batch], captions=["sample"], columns=2, size=16))
    assert "@keyframes" not in still.find(f"{SVG}style").text
    assert "sample" in {text.text for text in still.iter(f"{SVG}text")}


def test_token_rows_are_as_wide_as_their_text_and_filled_as_asked():
    """Each token's box holds its text, at least `cell` wide (a wider `cell` widens a short token's box
    alone); a "none" fill leaves an outline; each row's note sits beside the widest row; with `seconds`, the
    rows appear one after another."""
    rows = [["<bos>", "a"], ["a_long_token", "b", "c"]]
    fills = [["accent_fill", "none"], ["tint0", "tint1", "none"]]
    root = read(figures.tokens(rows, fills=fills, notes=["prompt", "completion"], cell=27, seconds=4.0))
    boxes = list(root.iter(f"{SVG}rect"))
    widths = [float(box.get("width")) for box in boxes]
    texts = [text for text in root.iter(f"{SVG}text") if text.text in {t for row in rows for t in row}]
    for box, width, text in zip(boxes, widths, texts, strict=True):
        assert float(box.get("x")) < float(text.get("x")) < float(box.get("x")) + width
    # The short tokens' boxes alike, the longest token's the widest, and a row's boxes side by side.
    by_token = dict(zip((text.text for text in texts), widths, strict=False))
    assert by_token["a"] == by_token["b"] == by_token["c"] < by_token["<bos>"] < by_token["a_long_token"]
    row = [float(box.get("x")) for box in boxes[2:]]
    assert all(left + width <= right for left, width, right in zip(row, widths[2:], row[1:], strict=False))
    outlined = ["stroke:none" not in box.get("style") for box in boxes]
    assert outlined == [fill == "none" for row in fills for fill in row]
    # `cell` is a floor: drawn 13 wider, each short token's box is 13 wider, the long one's as it was.
    wider = read(figures.tokens(rows, fills=fills, cell=40))
    grown = [float(box.get("width")) - width
             for box, width in zip(wider.iter(f"{SVG}rect"), widths, strict=True)]
    assert grown == [13.0 if token in {"a", "b", "c"} else 0.0 for row in rows for token in row]
    notes = {text.text: float(text.get("x")) for text in root.iter(f"{SVG}text")
             if text.text in {"prompt", "completion"}}
    right = max(float(box.get("x")) + width for box, width in zip(boxes, widths, strict=True))
    assert notes["prompt"] == notes["completion"] > right
    groups = [group for group in root.iter(f"{SVG}g") if "animation" in group.get("style", "")]
    first, second = ([percent for percent, declarations in keyframes(root, group)
                      if "opacity:1" in declarations] for group in groups)
    assert min(first) < min(second)
