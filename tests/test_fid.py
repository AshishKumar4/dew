"""The Frechet distance, FID and the InceptionV3 weights it reads.

The Frechet distance itself is checked against closed forms that need no
weights and against pytorch-fid's on its own statistics. The end-to-end
InceptionV3 path downloads the FID checkpoint and is network-marked: it is
held to pytorch-fid's features and distance on the published weights
(tests/fixtures/inception/pytorch_fid_reference.npz, written by
tools/pytorch_fid_reference.py). The offline case reads the drawn
sixteenth-width extractor committed under tests/fixtures/inception. The
weights loader reads arrays alone, by a pinned digest.
"""

from pathlib import Path

import jax
import numpy as np
import pytest

from dew.artifacts import ImageGrid
from dew.data.dataset import DataPartition
from dew.eval import FID

FLOWERS = "datasets/nkirschi/oxford-flowers@a37b1891609c0376fa81eced756e7863e1bd873b"
"""Oxford Flowers 102 as published Parquet on the Hub, at a pinned commit."""

PYTORCH_FID = Path(__file__).resolve().parent / "fixtures" / "inception" / "pytorch_fid_reference.npz"


def pytorch_fid_reference():
    """pytorch-fid 0.3.0's features and FID on its published weights, written by
    tools/pytorch_fid_reference.py: set "a" at 64x64 (upsampled to 299) and
    set "b" scored at 400x400 (downsampled), with the arrays both sides read."""
    reference = np.load(PYTORCH_FID)
    upscale = int(reference["upscale_b"])
    scored_b = np.repeat(np.repeat(reference["images_b"], upscale, axis=1), upscale, axis=2)
    return reference, reference["images_a"], scored_b


# pytorch-fid's BasicConv2d leaves by the names jax-fid's pickle gives them.
@pytest.mark.network
def test_fid_is_far_smaller_between_halves_of_real_data_than_against_noise():
    """The calibration the metric exists for: two disjoint halves of the same
    photographs score close, unrelated noise scores far.

    Measured on Oxford Flowers at 64px with the released weights, 64 images a
    side (TFDS's copy, bilinear): 123 between halves against 505 for noise. The absolute number is
    finite-sample bias, not the distance between the halves, and it falls with
    the sample count on the same photographs: 176 at 16 a side, 89 at 128, 63
    at 256, 41 at 512, while noise stays near 500 throughout. A comparison
    therefore needs the consumed population counts alongside its FID value.
    """
    from dew.data import Loading, presets
    from dew.data.compile import compile
    from dew.data.sources import source
    from dew.inputs import unit_range

    # Oxford Flowers' published Parquet copy, read and resized by dew.data's images preset: no
    # dataset preparation, which TFDS runs through TensorFlow. The halves are the run's own, so it
    # holds out nothing.
    photographs = source(f"hf://{FLOWERS}").shuffle(0, window=64).repeat().pipe(presets.images, 64, batch=128)
    data = compile(photographs, read="streamed", loading=Loading(workers=0, threads=1, read_buffer=2))
    stream = data.train(DataPartition())
    try:
        photos = np.asarray(next(stream)["image"])
    finally:
        stream.close()
    metric = FID()
    first, second = photos[:64], photos[64:]
    noise = jax.random.normal(jax.random.PRNGKey(1), (64, 64, 64, 3)).clip(-1.0, 1.0)

    halves = metric.finalize(metric(ImageGrid(unit_range(first)), {"image": second}))
    unrelated = metric.finalize(metric(ImageGrid(noise), {"image": second}))
    itself = metric.finalize(metric(ImageGrid(unit_range(second)), {"image": second}))

    assert abs(itself) < 1.0, f"the same images do not score zero: {itself:.3f}"
    assert halves < 0.5 * unrelated, f"halves {halves:.1f} against noise {unrelated:.1f}"
