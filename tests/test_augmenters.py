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
from data_support import CAPTION_TEMPLATES, FLIP_JITTER, keep_captions, parse_grain_flags

from dew.data import Loading, Memory, images, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.images import EncodeCaptions
from dew.data.sources.codec import pack_dict_of_byte_arrays, unpack_dict_of_byte_arrays

parse_grain_flags()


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


def _resized(kind, element):
    """The deterministic prefix of random_map: decode, convert, resize.
    For arrayrecord, `element` is still the packed byte blob the transform unpacks."""
    if kind == "tfds":
        image = element["image"]
    else:
        records = unpack_dict_of_byte_arrays(element)
        decoded = cv2.imdecode(
            np.frombuffer(records["jpg"], dtype=np.uint8), cv2.IMREAD_UNCHANGED
        )
        image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (SCALE, SCALE), interpolation=cv2.INTER_AREA)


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

@pytest.mark.parametrize("kind", ["tfds", "gcs"])
def test_none_mode_returns_the_resized_image_bit_identical(kind):
    element = _element_for(kind)
    for out in _read(**_spec(kind), augment=False):
        assert out["image"].dtype == np.uint8
        np.testing.assert_array_equal(out["image"], _resized(kind, element))
        if kind == "gcs":
            assert out["caption"] == "a yellow tulip"
        else:
            assert out["caption"] in {template.format(LABELS[2]) for template in CAPTION_TEMPLATES}


@pytest.mark.parametrize("kind", ["tfds", "gcs"])
def test_flip_only_mode_returns_only_the_image_or_its_mirror(kind):
    element = _element_for(kind)
    base = _resized(kind, element)
    mirror = base[:, ::-1, :]
    outcomes = set()
    for row in _read(**_spec(kind), augment=images.Flip()):
        out = row["image"]
        assert out.dtype == np.uint8
        assert out.shape == base.shape
        assert np.array_equal(out, base) or np.array_equal(out, mirror)
        outcomes.add("same" if np.array_equal(out, base) else "mirror")

    assert outcomes == {"same", "mirror"}


@pytest.mark.parametrize("kind", ["tfds", "gcs"])
def test_flip_jitter_mode_keeps_shape_and_dtype_and_changes_statistics(kind):
    element = _element_for(kind)
    base = _resized(kind, element)
    mirror = base[:, ::-1, :]
    outputs = [row["image"] for row in _read(**_spec(kind))]

    for out in outputs:
        assert out.dtype == np.uint8  # ColorJitter must not promote to float
        assert out.shape == base.shape

    # the jitter is live: some draw is neither the image nor its mirror
    assert any(not np.array_equal(o, base) and not np.array_equal(o, mirror)
               for o in outputs)
    # and records are not all augmented the same way
    assert not all(np.array_equal(o, outputs[0]) for o in outputs)
    # pixel statistics actually move
    assert any(abs(int(o.mean()) - int(base.mean())) > 1 for o in outputs)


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


