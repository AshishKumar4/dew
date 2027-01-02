"""Image transform tests: the augmentation field, mode by mode.

Ground truth, measured against torchvision 0.28 in a throwaway venv: the
previous torchvision v2 pipelines returned plain numpy arrays UNCHANGED
(`v2.RandomHorizontalFlip(p=1.0)(img) is img`), and both image sources feed
cv2-decoded uint8 HWC numpy arrays. Augmentation was therefore a silent
no-op before; it is live now, which is a training data distribution change,
not parity.

These tests run in the bare venv: a subprocess test proves nothing in the
module's import or construction path reaches torchvision.
"""

import random

import cv2
import numpy as np
import pytest
from data_support import CAPTION_TEMPLATES, FLIP_JITTER, keep_captions

from dew.data import Loading, Memory, images, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.images import EncodeCaptions
from dew.data.sources.codec import pack_dict_of_byte_arrays

LABELS = ("pink rose", "yellow tulip", "white lily", "blue orchid")
SCALE = 48
DRAWS = 32


def _synthetic_image(seed=0):
    return np.random.RandomState(seed).randint(0, 256, (37, 53, 3), dtype=np.uint8)


def _element_for(kind, seed=0):
    image = _synthetic_image(seed)
    if kind == "tfds":
        return {"image": image, "label": 2}
    encoded = cv2.imencode(".jpg", image)[1].tobytes()
    return pack_dict_of_byte_arrays({"jpg": encoded, "txt": b"a yellow tulip"})


def _spec(kind):
    """Labelled pixels, captioned from CAPTION_TEMPLATES by their label, or encoded ArrayRecord bytes
    captioned by their own text: `_read`'s rows and caption."""
    rows = [_element_for(kind)] * DRAWS
    if kind == "tfds":
        return {"rows": rows, "caption": images.caption(templates=CAPTION_TEMPLATES, classes=LABELS)}
    return {"rows": rows}


def _read(rows, *, augment=FLIP_JITTER, caption=None, staging_size=None, seed=0, batch=8):
    """An epoch of `rows` resized to SCALE pixels, staged at `staging_size` where given, captioned
    by `caption`, else by their own caption or text, and through the host `augment` steps, read by
    index in a run's order under `seed`, a record at a time with its caption as words."""
    chain = Memory(rows).shuffle(seed).repeat().pipe(
        presets.images, SCALE, batch=batch, augment=augment, staging_size=staging_size, rejects=False,
        caption=caption or images.caption(), host=(EncodeCaptions(keep_captions),))
    data = compile(chain, read="indexed", seed=seed, loading=Loading(workers=0, threads=1, read_buffer=2))
    stream = data.train(DataPartition())
    try:
        return [{name: column[index] for name, column in row.items()}
                for _ in range(data.steps_per_epoch) for row in (next(stream),)
                for index in range(batch)]
    finally:
        stream.close()


# ---------------------------------------------------------------------------------
# torchvision is gone from the import and construction paths
# ---------------------------------------------------------------------------------


# The images a loader's reader threads decode together, first import of cv2
# included: cv2's import is not safe to share out, since one that fails in one
# thread leaves the others a half-built module (`module 'cv2' has no attribute
# 'INTER_AREA'`). What the loader promises is that OpenCV is in place before
# its readers start, in the process that opens it and in a spawned worker.


# ---------------------------------------------------------------------------------
# The augmentation field
# ---------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------
# Seeding: augmentation follows the record rng alone
# ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["tfds", "gcs"])
def test_augmentation_and_caption_repeat_from_the_same_record_rng(kind):
    """The same record must get the same augmentation and the same caption
    whatever the worker or process count, and neither global RNG may move."""
    numpy_state = np.random.get_state()[1]
    python_state = random.getstate()
    one = _read(**_spec(kind), seed=7)
    # an unrelated record in between must not disturb the next one
    _read(**_spec(kind), seed=999)
    two = _read(**_spec(kind), seed=7)

    for left, right in zip(one, two, strict=True):
        np.testing.assert_array_equal(left["image"], right["image"])
        assert left["caption"] == right["caption"]
    assert np.array_equal(numpy_state, np.random.get_state()[1])
    assert random.getstate() == python_state
