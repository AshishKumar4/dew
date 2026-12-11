"""Attention stability suite (`testing.md`): one behavioural witness per documented numerical guarantee
at fp32/bf16/fp16 edges across portable, Triton, Mosaic, and decode mainloops."""

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from arm_arithmetic import Truth, ahead_on_the_host
from attention_oracle import anchored_softmax, exact_attention
from generation_support import here, interprets
from reference_error import FEWEST_SEEDS, as_given, assert_as_exact, widened, with_gradients
from ties import assert_merges_no_ties

from dew.nn.documents import CrossDocuments
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_decode,
    attention_mosaic,
    attention_portable,
    attention_route,
    attention_triton,
    mosaic_sm90,
)
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.kernels.templates.narrowing import narrowing_settled

PINS = {
    attention_triton.TritonForward: attention_triton.Tiles(32, 32, 4, 2),
    attention_triton.TritonBackward: attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
}
INTERPRETED = interprets()
ON_HOPPER = here() == "sm90"
TWO_LAUNCHES = attention_mosaic.BackwardTiles(64, 64, 2, 1, fused=False, family="wgmma")
ROWS, RESUMED, SINK_ROWS, SPLIT_KEYS = 32, 128, 2, 1024
DROP_RATE = 0.25
FINITE_SEEDS = 16
FORMS = {"default": None, "natural": True}
ACCURATE = {"natural": True, "accurate": True}


@dataclasses.dataclass(frozen=True)
class Family:
    """Adversarial stability family with draw generator, visibility mask, spans, and contract flags."""

    draw: Callable[[int], tuple]
    keep: np.ndarray
    spans: dict = dataclasses.field(default_factory=dict)
    empty: np.ndarray | None = None
    folded: bool = True
    overflows: bool = False
    dtype: str = "float32"
    splits: int = 1
    decode_only: bool = False
    query_first: bool = False
    drawn_in: Callable[[str], Callable[[int], tuple]] | None = None
    decode_forward: bool = True

    def retyped(self, dtype: str) -> "Family":
        draw = self.draw if self.drawn_in is None else self.drawn_in(dtype)
        return dataclasses.replace(self, draw=draw, dtype=dtype)


def _bucket(shape: tuple) -> int:
    return 1 << max(math.prod(shape) - 1, 0).bit_length()


@functools.partial(jax.jit, static_argnums=1)
def _streams(seed, count: int):
    return jax.random.split(jax.random.key(seed), count)


@functools.partial(jax.jit, static_argnums=1)
def _normal_drawn(stream, size: int):
    return jax.random.normal(stream, (size,))


def _normal(seed: int, *shapes) -> list[np.ndarray]:
    shapes = tuple(map(tuple, shapes))
    with ahead_on_the_host(wherever=True):
        streams = _streams(seed, len(shapes))
        return [np.array(_normal_drawn(stream, _bucket(shape)), np.float32)[:math.prod(shape)].reshape(shape)
                for stream, shape in zip(streams, shapes, strict=True)]


@functools.partial(jax.jit, static_argnums=3)
def _uniform_drawn(seed, low, high, size: int):
    return jax.random.uniform(jax.random.key(seed), (size,), jnp.float32, low, high)


def _uniform(seed: int, low: float, high: float, shape=()) -> np.ndarray:
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    with ahead_on_the_host(wherever=True):
        return np.asarray(_uniform_drawn(seed, low, high, _bucket(shape)))[:math.prod(shape)].reshape(shape)


SEEDS = {
    "ties at scale 1/4": 64,
    "a logit near fp32's largest at scale 1/4": 8,
    "values at fp32's largest over 256 equal keys": 8,
    "a small weight on a large value, float32": 128,
    "a weight at the exponent's edge on a large value, bfloat16": 64,
    "a cotangent on a small column beside an overflowing one": 64,
    "an anchor-relative share beside an overflowing column": 8,
    "a subnormal share of an overflowing row, bfloat16": 32,
    "a row of no keys": 8,
    "causal queries before every key": 8,
    "a row that overflows beside one that does not": 8,
    "two finite slices whose merge overflows": 8,
    "values at fp32's largest across a split decode's slices": 8,
    "a resumed state beside an overflowing column": 32,
    "fp16 values near their largest beside a state near fp32's largest": 32,
    "keys an ulp apart, float32": 32,
    "keys an ulp apart, bfloat16": 32,
    "keys near fp32's largest at equal logits": 32,
    "a far maximum in a later key tile": 8,
    "a decode step's sink and one key": 32,
    "a decode step's sink near fp32's largest and one key": 8,
    "a product past fp32's largest before a small scale, float32": 8,
    "documents of one key": 8,
    "a share in bf16's subnormal band, the denominator's rest in a later tile": 32,
    "small values beside unseen ones near fp32's largest, bfloat16": 16,
    "a row of small values beside one that overflows in its tile, float32": 16,
}


def _first(sizes: np.ndarray, width: int) -> np.ndarray:
    sizes = np.asarray(sizes, np.float32)
    out = np.zeros((*sizes.shape, 1, width), np.float32)
    out[..., 0, 0] = sizes
    return out


def _causal(queries: int, keys: int, rows: int = 1) -> np.ndarray:
    return np.broadcast_to(np.tril(np.ones((queries, keys), bool)), (rows, 1, queries, keys))


def _kept(queries: int, keys: int, rows: int = ROWS) -> np.ndarray:
    return np.ones((rows, 1, queries, keys), bool)


def _ties(width: int, cotangent: float) -> Callable[[int], tuple]:
    def draw(seed: int):
        top = _uniform(seed, 2.0 ** 30, 2.0 ** 31, (ROWS,))
        below = top.copy()
        for row, ulps in enumerate(np.asarray(_uniform(seed + 1, 1, 5, (ROWS,)), np.int32)):
            for _ in range(ulps):
                below[row] = np.nextafter(below[row], np.float32(0))
        value = _first(_uniform(seed + 2, -1.0, 1.0, (ROWS, 2)), width)
        dout = _first(_uniform(seed + 3, -1.0, 1.0, (ROWS, 1)) * np.float32(cotangent), width)
        keys = _first(np.stack([top, below], axis=1) * np.float32(np.sqrt(width)), width)
        return _first(np.ones((ROWS, 1), np.float32), width), keys, value, None, dout

    return draw


def _small_weight(dtype, *, queries: int, logits: tuple[float, float], sizes: tuple[float, float] | None,
                  rows: int = 128, cases: int = 1, decode_only: bool = False) -> Family:
    count = queries * cases

    def draw(seed):
        size = (np.full((rows, count), 4.0, np.float32) if sizes is None
                else _uniform(seed + 4, *sizes, (rows, count)))
        key = np.zeros((rows, 32, 1, 16), np.float32)
        key[:, 1:2 * cases:2, 0, 0] = -_uniform(seed, *logits, (rows, cases))
        value = np.zeros((rows, 32, 1, 16), np.float32)
        value[:, 1:2 * cases:2, 0, 0] = 2.0 ** np.floor(_uniform(seed + 1, 120.0, 127.0, (rows, cases)))
        value[:, :2 * cases, 0, 1:] = _uniform(seed + 3, -1.0, 1.0, (rows, 2 * cases, 15))
        (dout,) = _normal(seed + 2, (rows, count, 1, 16))
        return _first(size, 16), key, value, None, dout * np.float32(2.0 ** -4)

    query_ids = np.repeat(np.arange(1, cases + 1, dtype=np.int32), queries)
    key_ids = np.zeros(32, np.int32)
    key_ids[:2 * cases] = np.repeat(np.arange(1, cases + 1, dtype=np.int32), 2)
    seen = np.broadcast_to((query_ids[:, None] == key_ids[None, :]) & (key_ids[None, :] > 0),
                           (rows, 1, count, 32)).copy()
    spans = ({"lengths": np.full(rows, 2)} if cases == 1 else
             {"segment_ids": CrossDocuments(np.tile(query_ids, (rows, 1)), np.tile(key_ids, (rows, 1)))})
    return Family(draw, seen, spans, dtype=dtype, decode_only=decode_only)


def _mixed_columns(seed: int, rows: int = 128, small: tuple[float, float] = (5e29, 1e30), *,
                   small_cotangent: bool = True):
    key = np.zeros((rows, 5, 1, 16), np.float32)
    key[:, 4, 0, 0] = -_uniform(seed, 80.0, 86.0, (rows,))
    value = np.zeros((rows, 5, 1, 16), np.float32)
    value[:, :4, 0, 0] = _uniform(seed + 1, 2.5e38, 3.4e38, (rows, 4))
    value[:, 4, 0, 1] = _uniform(seed + 2, *small, (rows,))
    (dout,) = _normal(seed + 3, (rows, 1, 1, 16))
    if small_cotangent:
        dout[..., 0] = 0.0
        dout[..., 2:] = 0.0
    return _first(np.full((rows, 1), 4.0, np.float32), 16), key, value, None, dout * np.float32(2.0 ** -8)


def _subnormal_share(seed: int, rows: int = 64):
    key = np.zeros((rows, 256, 1, 16), np.float32)
    key[:, :255, 0, 0] = -_uniform(seed + 5, 0.0, 1.0, (rows, 255))
    key[:, :255, 0, 1:] = _normal(seed, (rows, 255, 15))[0]
    key[:, 255, 0, 0] = -_uniform(seed + 1, 84.0, 88.0, (rows,))
    value = np.zeros((rows, 256, 1, 16), np.float32)
    value[:, :255, 0, 0] = _uniform(seed + 2, 2.9e38, 3.3e38, (rows, 255))
    value[:, 255, 0, 1] = _uniform(seed + 3, 5e37, 1e38, (rows,))
    dout = np.zeros((rows, 1, 1, 16), np.float32)
    dout[..., 1] = _normal(seed + 4, (rows, 1, 1))[0] * np.float32(0.25)
    return _first(np.full((rows, 1), 4.0, np.float32), 16), key, value, None, dout


def _subnormal_band(seed: int, rows: int = 64):
    keys, third = 64, 32
    other = _uniform(seed, 1.0 / 200, 0.5, (rows,))
    share = 2.0 ** _uniform(seed + 1, -133.0, -126.0, (rows,))
    key = np.zeros((rows, keys, 1, 16), np.float32)
    key[:, :, 0, 0] = -1e4
    key[:, 0, 0, 0] = 0.0
    key[:, 1, 0, 0] = np.log(share * (1.0 + other))
    key[:, third, 0, 0] = np.log(other)
    value = np.zeros((rows, keys, 1, 16), np.float32)
    value[:, 1, 0, 0] = _uniform(seed + 2, 2.0 ** 127, 3.3e38, (rows,))
    value[:, 0, 0, 1] = _uniform(seed + 4, 2.9e38, 3.3e38, (rows,))
    (dout,) = _normal(seed + 3, (rows, 1, 1, 16))
    return _first(np.full((rows, 1), 4.0, np.float32), 16), key, value, None, dout * np.float32(2.0 ** -4)


def _band_seen() -> tuple[np.ndarray, dict]:
    ids = np.zeros(64, np.int32)
    ids[[0, 1, 32]] = 1
    seen = np.broadcast_to(ids[None, :] == 1, (64, 1, 1, 64)).copy()
    return seen, {"segment_ids": CrossDocuments(np.ones((64, 1), np.int32), np.tile(ids, (64, 1)))}


def _extremes(dtype: str) -> tuple[float, float]:
    held = ml_dtypes.finfo(dtype)
    largest = 1.0 if float(held.max) >= 3.3e38 else float(held.max) / float(np.finfo(np.float32).max)
    least = float(held.smallest_normal)
    return largest, 0.0 if least <= 2.0 ** -125 else float(np.log2(least)) + 126.0


def _small_and_large(seed: int, rows: int, dtype: str) -> np.ndarray:
    largest, shift = _extremes(dtype)
    value = np.zeros((rows, 8, 1, 16), np.float32)
    value[:, :4, 0, 0] = 2.0 ** (_uniform(seed, -125.0, -120.0, (rows, 4)) + np.float32(shift))
    value[:, :4, 0, 1:] = _uniform(seed + 1, -1.0, 1.0, (rows, 4, 15)) * np.float32(2.0 ** (shift - 120))
    value[:, 4:, 0, 0] = _uniform(seed + 2, 2.5e38, 3.3e38, (rows, 4)) * np.float32(largest)
    return value


def _masked_outlier(seed: int, rows: int = 64, *, dtype: str = "bfloat16", every_column: bool = False):
    value = _small_and_large(seed, rows, dtype)
    (dout,) = _normal(seed + 3, (rows, 1, 1, 16))
    if not every_column:
        dout[..., 0] = 0.0
    return (np.zeros((rows, 1, 1, 16), np.float32), np.zeros((rows, 8, 1, 16), np.float32),
            value, None, dout)


def _separated_rows(seed: int, rows: int = 64, *, dtype: str = "float32"):
    value = _small_and_large(seed, rows, dtype)
    (dout,) = _normal(seed + 3, (rows, 2, 1, 16))
    return (np.zeros((rows, 2, 1, 16), np.float32), np.zeros((rows, 8, 1, 16), np.float32),
            value, None, dout * np.float32(2.0 ** -8))


SEPARATED = CrossDocuments(np.tile(np.asarray([1, 2], np.int32), (64, 1)),
                           np.tile(np.asarray([1] * 4 + [2] * 4, np.int32), (64, 1)))
SEPARATED_SEEN = (SEPARATED.query[:, None, :, None] == SEPARATED.key[:, None, None, :]).copy()


def _anchor_relative(seed: int, rows: int = 64):
    key = np.zeros((rows, 33, 1, 16), np.float32)
    key[:, :32, 0, 0] = _uniform(seed, -10.0, -9.0, (rows, 32))
    key[:, 32, 0, 0] = 40.0
    value = np.zeros((rows, 33, 1, 16), np.float32)
    value[:, :32, 0, 0] = _uniform(seed + 1, 2.5e38, 3.4e38, (rows, 32))
    value[:, :32, 0, 1] = _uniform(seed + 2, 1.5, 2.5, (rows, 32))
    value[:, 32, 0, 1] = _uniform(seed + 3, 0.5, 1.5, (rows,))
    dout = np.zeros((rows, 1, 1, 16), np.float32)
    dout[..., 1] = _uniform(seed + 4, 0.5, 1.5, (rows, 1, 1))
    return _first(np.full((rows, 1), 4.0, np.float32), 16), key, value, None, dout


def _near_max_logit(width: int):
    def draw(seed):
        size = _uniform(seed, 1e38, 3e38, (ROWS, 1))
        key = _first(_uniform(seed + 1, 0.5, 1.0, (ROWS, 1)), width)
        value, dout = _normal(seed + 2, (ROWS, 1, 1, width), (ROWS, 1, 1, width))
        return _first(size, width), key, value, None, dout

    return draw


def _at_the_limit(keys: int):
    def draw(seed):
        value = _uniform(seed, 3.4e38, float(np.finfo(np.float32).max), (ROWS, keys, 1, 16)).copy()
        value[:, :, 0, 0] = np.finfo(np.float32).max
        value[:, :, 0, 1] = np.nextafter(np.finfo(np.float32).max, np.float32(0))
        (dout,) = _normal(seed + 1, (ROWS, 1, 1, 16))
        return (np.zeros((ROWS, 1, 1, 16), np.float32), np.zeros((ROWS, keys, 1, 16), np.float32),
                value, None, dout * np.float32(2.0 ** -8))

    return draw


def _drawn(queries, keys, width=16, rows=ROWS, size=1.0, heads=2):
    def draw(seed):
        query, key, value, dout = _normal(
            seed, (rows, queries, heads, width), (rows, keys, heads, width),
            (rows, keys, heads, width), (rows, queries, heads, width))
        return query * np.float32(size), key, value, None, dout

    return draw


def _with_sinks(base, low, high):
    def draw(seed):
        query, key, value, _, dout = base(seed)
        return query, key, value, _uniform(seed + 7, low, high, (query.shape[2],)), dout

    return draw


def _beside(seed):
    query, key, value, dout = _normal(seed, *[(ROWS, 6, 1, 16)] * 4)
    query[:, :2], query[:, :2, 0, 0], query[:, 2:] = 0.0, 1.0, 0.0
    key[:, 0], key[:, 1], key[:, 1, 0, 0] = 0.0, 0.0, -87.0 * 4
    value[:, 0, 0, 0] = _uniform(seed + 5, 5e37, 1e38, (ROWS,))
    value[:, 1, 0, 1] = _uniform(seed + 6, 5e29, 1e30, (ROWS,))
    value[:, 2:, 0, 0] = _uniform(seed + 7, 9e37, 1e38, (ROWS, 4))
    return query, key, value, None, dout * np.float32(2.0 ** -8)


def _slices(seed):
    value = np.array(_uniform(seed, 6e36, 1e37, (ROWS, 64, 1, 16)))
    (dout,) = _normal(seed + 1, (ROWS, 1, 1, 16))
    return (np.zeros((ROWS, 1, 1, 16), np.float32), np.zeros((ROWS, 64, 1, 16), np.float32),
            value, None, dout * np.float32(2.0 ** -8))


def _split_at_the_limit(seed):
    width = 64
    query = np.zeros((2, 1, 1, width), np.float32)
    query[..., 0] = 1.0
    logits = np.full((2, SPLIT_KEYS), -1000.0, np.float32)
    logits[:, 0] = 0.0
    logits[:, -1] = -np.log(29.0) * _uniform(seed, 0.9, 1.1, (2,))
    key = np.zeros((2, SPLIT_KEYS, 1, width), np.float32)
    key[:, :, 0, 0] = logits * np.float32(np.sqrt(width))
    value = np.zeros((2, SPLIT_KEYS, 1, width), np.float32)
    value[:, [0, SPLIT_KEYS - 1]] = _uniform(seed + 1, 3.4e38, float(np.finfo(np.float32).max),
                                             (2, 2, 1, width))
    (dout,) = _normal(seed + 2, (2, 1, 1, width))
    return query, key, value, None, dout * np.float32(2.0 ** -8)


def _resumed_beside_overflow(seed):
    m = _uniform(seed, -1.0, 1.0, (RESUMED, 1, 1))
    acc = np.zeros((RESUMED, 1, 1, 16), np.float32)
    acc[..., 1] = _uniform(seed + 1, -1.0, 1.0, (RESUMED, 1, 1))
    value = np.zeros((RESUMED, 2, 1, 16), np.float32)
    value[..., 0] = _uniform(seed + 2, 2.9e38, 3.4e38, (RESUMED, 2, 1))
    value[..., 2:] = _uniform(seed + 3, -1.0, 1.0, (RESUMED, 2, 1, 14))
    key, cotangent = _normal(seed + 4, (RESUMED, 2, 1, 16), (RESUMED, 1, 1))
    dout = np.zeros((RESUMED, 1, 1, 16), np.float32)
    dout[..., 1] = cotangent
    state = (m.astype(np.float32), np.ones((RESUMED, 1, 1), np.float32), acc)
    return np.zeros((RESUMED, 1, 1, 16), np.float32), key, value, state, dout


def _fp16_beside_a_large_state(seed):
    total = 2.0 ** np.floor(_uniform(seed, 124.0, 127.0, (RESUMED, 1, 1)))
    acc = np.zeros((RESUMED, 1, 1, 16), np.float32)
    acc[..., 0] = total * _uniform(seed + 1, 2.0, 2.5, (RESUMED, 1, 1))
    acc[..., 1:] = total[..., None] * _uniform(seed + 2, -1.0, 1.0, (RESUMED, 1, 1, 15))
    value = np.zeros((RESUMED, 2, 1, 16), np.float32)
    value[..., 0] = _uniform(seed + 3, 6.0e4, 6.5e4, (RESUMED, 2, 1))
    value[..., 1:] = _uniform(seed + 4, -1.0, 1.0, (RESUMED, 2, 1, 15))
    key, dout = _normal(seed + 5, (RESUMED, 2, 1, 16), (RESUMED, 1, 1, 16))
    state = (np.zeros((RESUMED, 1, 1), np.float32), total.astype(np.float32), acc)
    return np.zeros((RESUMED, 1, 1, 16), np.float32), key, value, state, dout * np.float32(2.0 ** -4)


def _near_keys(dtype: str):
    bits = 7 if dtype == "bfloat16" else 23

    def draw(seed):
        query, key, value, dout = _normal(
            seed, (ROWS, 1, 1, 16), (ROWS, 1, 1, 16), (ROWS, 2, 1, 16), (ROWS, 1, 1, 16))
        key = np.concatenate([key, key * np.float32(1.0 + 2.0 ** -bits)], axis=1)
        return query * np.float32(4.0), key, value * np.float32(1e4), None, dout

    return draw


def _large_keys(seed):
    key = np.zeros((ROWS, 8, 1, 16), np.float32)
    key[..., 0] = _uniform(seed, 1.7e38, 3.4e38, (ROWS, 8, 1))
    value, dout = _normal(seed + 1, (ROWS, 8, 1, 16), (ROWS, 1, 1, 16))
    return np.zeros((ROWS, 1, 1, 16), np.float32), key, value, None, dout


def _far_maximum_in_a_later_tile(seed: int, rows: int = 64):
    query = np.zeros((rows, 1, 1, 16), np.float32)
    query[..., 0] = 4.0
    key = np.zeros((rows, 64, 1, 16), np.float32)
    key[:, :32, 0, 0] = -_uniform(seed, 88.0, 92.0, (rows, 32))
    key[:, 32:, 0, 1:] = _normal(seed + 1, (rows, 32, 15))[0]
    value, dout = _normal(seed + 2, (rows, 64, 1, 16), (rows, 1, 1, 16))
    return query, key, value, None, dout


def _product_past_largest(seed: int):
    query = np.zeros((ROWS, 1, 1, 16), np.float32)
    query[..., 0] = np.float32(2.0 ** 127) * _uniform(seed, 0.5, 1.0, (ROWS, 1, 1))
    key = np.zeros((ROWS, 2, 1, 16), np.float32)
    key[:, :, 0, 0] = _uniform(seed + 1, 4.0, 6.0, (ROWS, 2))
    value, dout = _normal(seed + 2, (ROWS, 2, 1, 16), (ROWS, 1, 1, 16))
    return query, key, value, None, dout


def _families() -> dict[str, Family]:
    small = functools.partial(_small_weight, queries=8, logits=(16.0, 21.0), sizes=(3.0, 5.0))
    edge = functools.partial(_small_weight, queries=1, logits=(80.0, 87.0), sizes=None, rows=64, cases=16)
    lengths = np.tile([4, 0], ROWS // 2)
    empty = np.broadcast_to((lengths > 0)[:, None, None, None], (ROWS, 1, 4, 4))
    before = _causal(4, 4, ROWS) & (np.arange(4) >= 2)
    docs = np.tile(np.asarray([[1, 1, 2, 2, 2, 2]], np.int32), (ROWS, 1))
    ids = np.tile(np.asarray([[1, 2, 3, 3]], np.int32), (ROWS, 1))
    return {
        "ties at scale 1/4": Family(_ties(16, 1.0), _kept(1, 2), folded=False),
        "a logit near fp32's largest at scale 1/4": Family(_near_max_logit(16), _kept(1, 1), folded=False),
        "values at fp32's largest over 256 equal keys": Family(
            _at_the_limit(256), _kept(1, 256), folded=False, overflows=True),
        "a small weight on a large value, float32": dataclasses.replace(small("float32"), folded=False),
        "a weight at the exponent's edge on a large value, bfloat16": edge("bfloat16"),
        "a cotangent on a small column beside an overflowing one": Family(
            functools.partial(_mixed_columns, small_cotangent=True), np.ones((128, 1, 1, 5), bool),
            folded=False, overflows=True),
        "an anchor-relative share beside an overflowing column": Family(
            _anchor_relative, np.ones((64, 1, 1, 33), bool), folded=False, overflows=True,
            decode_forward=False),
        "a subnormal share of an overflowing row, bfloat16": Family(
            _subnormal_share, np.ones((64, 1, 1, 256), bool), folded=False, overflows=True,
            dtype="bfloat16", decode_forward=False),
        "keys near fp32's largest at equal logits": Family(_large_keys, _kept(1, 8), decode_forward=False),
        "a far maximum in a later key tile": Family(
            _far_maximum_in_a_later_tile, np.ones((64, 1, 1, 64), bool), decode_forward=False),
        "a product past fp32's largest before a small scale, float32": Family(
            _product_past_largest, _kept(1, 2), folded=False, query_first=True),
        "keys an ulp apart, float32": Family(_near_keys("float32"), _kept(1, 2), decode_forward=False),
        "keys an ulp apart, bfloat16": Family(
            _near_keys("bfloat16"), _kept(1, 2), dtype="bfloat16", decode_forward=False),
        "a share in bf16's subnormal band, the denominator's rest in a later tile": Family(
            _subnormal_band, *_band_seen(), folded=False, dtype="bfloat16"),
        "small values beside unseen ones near fp32's largest, bfloat16": Family(
            _masked_outlier, np.broadcast_to(np.arange(8) < 4, (64, 1, 1, 8)).copy(),
            {"lengths": np.full(64, 4)}, dtype="bfloat16",
            drawn_in=lambda dt: functools.partial(_masked_outlier, dtype=dt)),
        "a row of small values beside one that overflows in its tile, float32": Family(
            _separated_rows, SEPARATED_SEEN, {"segment_ids": SEPARATED}, folded=False, overflows=True,
            dtype="float32", drawn_in=lambda dt: functools.partial(_separated_rows, dtype=dt)),
        "a row of no keys": Family(
            _drawn(4, 4), empty, {"lengths": lengths},
            empty=np.broadcast_to((lengths == 0)[:, None], (ROWS, 4))),
        "causal queries before every key": Family(
            _drawn(4, 4), before, {"causal": True, "starts": np.full(ROWS, 2)},
            empty=np.broadcast_to(np.asarray([True, True, False, False]), (ROWS, 4))),
        "a row that overflows beside one that does not": Family(
            _beside, docs[:, None, :, None] == docs[:, None, None, :], {"segment_ids": docs},
            folded=False, overflows=True),
        "two finite slices whose merge overflows": Family(
            _slices, _kept(1, 64), splits=2, folded=False, overflows=True),
        "values at fp32's largest across a split decode's slices": Family(
            _split_at_the_limit, _kept(1, SPLIT_KEYS, rows=2), splits=4, overflows=True, decode_only=True),
        "a resumed state beside an overflowing column": Family(
            _resumed_beside_overflow, np.ones((RESUMED, 1, 1, 2), bool), folded=False, overflows=True),
        "fp16 values near their largest beside a state near fp32's largest": Family(
            _fp16_beside_a_large_state, np.ones((RESUMED, 1, 1, 2), bool), dtype="float16"),
        "a decode step's sink and one key": Family(
            _with_sinks(_drawn(1, 1, rows=SINK_ROWS, heads=32), -3.0, 3.0),
            _kept(1, 1, SINK_ROWS), folded=True),
        "a decode step's sink near fp32's largest and one key": Family(
            _with_sinks(_drawn(1, 1, rows=SINK_ROWS, heads=32), 1e38, 3e38),
            _kept(1, 1, SINK_ROWS), folded=False),
        "documents of one key": Family(
            _drawn(4, 4), _causal(4, 4, ROWS) & (ids[:, None, :, None] == ids[:, None, None, :]),
            {"causal": True, "segment_ids": ids}),
    }


FAMILIES = _families()
FAMILY_RUNS = [(family, form) for family in FAMILIES for form in FORMS
               if form == "natural" or FAMILIES[family].folded]
TEMPLATE_FAMILIES = [family for family in FAMILIES if not FAMILIES[family].decode_only]


@functools.cache
def _drawn_first(family: str) -> tuple:
    return FAMILIES[family].draw(0)


def _freeze_value(value):
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, CrossDocuments):
        return ("cross", _freeze_value(value.query), _freeze_value(value.key))
    if isinstance(value, (tuple, list)):
        return ("seq", tuple(_freeze_value(entry) for entry in value))
    return ("scalar", value)


def _thaw_value(frozen):
    tag = frozen[0]
    if tag == "ndarray":
        _, shape, dtype_str, raw = frozen
        return np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()
    if tag == "cross":
        return CrossDocuments(_thaw_value(frozen[1]), _thaw_value(frozen[2]))
    if tag == "seq":
        return tuple(_thaw_value(entry) for entry in frozen[1])
    return frozen[1]


def _spans_key(spans: dict) -> tuple:
    return tuple((name, _freeze_value(value)) for name, value in sorted(spans.items()))


def _spans_from_key(spans_key: tuple, query, key) -> template.KeySpans:
    def placed(frozen):
        value = _thaw_value(frozen)
        if isinstance(value, CrossDocuments):
            return CrossDocuments(jnp.asarray(value.query), jnp.asarray(value.key))
        return jnp.asarray(value) if isinstance(value, np.ndarray) else value

    return template.spans(query.shape[1], key.shape[1], query.shape[0],
                          **{name: placed(frozen) for name, frozen in spans_key})


def _spans(family: Family, query, key) -> template.KeySpans:
    return _spans_from_key(_spans_key(family.spans), query, key)


def _hooks(query, extra) -> template.Hooks | None:
    if extra is None:
        return None
    if isinstance(extra, tuple):
        return template.Hooks(initial=template.Initial(*extra))
    batch, queries, _, width = query.shape
    return template.Hooks(initial=template.sinks(extra, batch, queries, width))


def _cast(family: Family, draw: Callable[[int], tuple]) -> Callable[[int], tuple]:
    def cast(seed: int):
        query, key, value, extra, dout = draw(seed)
        with ahead_on_the_host(wherever=True):
            dtype = jnp.dtype(family.dtype)
            query, key, value, dout = (jnp.asarray(x, dtype) for x in (query, key, value, dout))
            return query, key, value, jax.tree.map(jnp.asarray, extra), dout

    return cast


def _resumed_attention(query, key, value, state, keep, *, anchored: bool, round_logits=None):
    wide = jnp.promote_types(query.dtype, jnp.float32)
    m, total, acc = (jnp.asarray(x, wide) for x in state)
    query, key = query.astype(wide), key.astype(wide)
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) / jnp.sqrt(jnp.asarray(query.shape[-1], wide))
    if round_logits is not None:
        logits = logits + jax.lax.stop_gradient(logits.astype(round_logits).astype(logits.dtype) - logits)
    logits = jnp.where(keep, logits, -jnp.inf)
    if anchored:
        joined = jnp.concatenate([(m + jnp.log(total))[..., None], logits], axis=-1)
        weights = anchored_softmax(joined)
        weighted = jnp.einsum("bhqk,bkhd->bhqd", weights[..., 1:].astype(value.dtype), value,
                              preferred_element_type=wide)
        out = (acc / total[..., None]) * weights[..., :1] + weighted
    else:
        top = jnp.maximum(m, jnp.max(logits, axis=-1))
        prior = total * jnp.exp(m - top)
        exp_logits = jnp.exp(logits - top[..., None])
        denom = prior + jnp.sum(exp_logits, axis=-1)
        weighted = jnp.einsum("bhqk,bkhd->bhqd", (exp_logits / denom[..., None]).astype(value.dtype),
                              value, preferred_element_type=wide)
        out = (acc / total[..., None]) * (prior / denom)[..., None] + weighted
    return jnp.swapaxes(out, 1, 2)


@functools.cache
def _cached_reference_attend(keep_key: tuple, dtype_name: str, query_first: bool, *, anchored: bool,
                             round_logits=None) -> Callable:
    keep = _thaw_value(keep_key)
    cpu_float16 = jnp.dtype(dtype_name) == jnp.float16 and jax.default_backend() == "cpu"
    jax_holds = not anchored and np.asarray(keep).any(-1).all() and not cpu_float16

    def attend(query, key, value, extra):
        if isinstance(extra, tuple):
            out = _resumed_attention(query, key, value, extra, keep, anchored=anchored,
                                     round_logits=round_logits)
        elif extra is None and jax_holds and query_first:
            scale = query.shape[-1] ** -0.5
            assert float(np.log2(scale)).is_integer()
            out = jax.nn.dot_product_attention(query * jnp.asarray(scale, query.dtype), key, value,
                                               scale=1.0, mask=jnp.asarray(keep), implementation="xla")
        elif extra is None and jax_holds:
            out = jax.nn.dot_product_attention(query, key, value, mask=jnp.asarray(keep),
                                               implementation="xla")
        else:
            out = exact_attention(query, key, value, extra, keep=keep, anchored=anchored,
                                  round_logits=round_logits)
        return out.astype(query.dtype)

    return attend


@functools.cache
def _cached_reference_fn(keep_key: tuple, dtype_name: str, query_first: bool, *, anchored: bool,
                         round_logits=None) -> Callable:
    return with_gradients(_cached_reference_attend(
        keep_key, dtype_name, query_first, anchored=anchored, round_logits=round_logits))


@functools.cache
def _jitted_reference_attend(keep_key: tuple, dtype_name: str, query_first: bool, *, anchored: bool,
                             round_logits=None) -> Callable:
    return as_given(jax.jit(_cached_reference_attend(
        keep_key, dtype_name, query_first, anchored=anchored, round_logits=round_logits)))


@functools.cache
def _jitted_reference(keep_key: tuple, dtype_name: str, query_first: bool, *, anchored: bool,
                      round_logits=None) -> Callable:
    return as_given(jax.jit(_cached_reference_fn(
        keep_key, dtype_name, query_first, anchored=anchored, round_logits=round_logits)))


def _reference_key(family: Family) -> tuple[tuple, str, bool]:
    return _freeze_value(np.asarray(family.keep)), jnp.dtype(family.dtype).name, bool(family.query_first)


def _reference(family: Family, *, anchored: bool, round_logits=None) -> Callable:
    return _cached_reference_attend(*_reference_key(family), anchored=anchored, round_logits=round_logits)


def _differentiated(forward: Callable, backward: Callable) -> Callable:
    @jax.custom_vjp
    def attend(query, key, value, initial):
        return forward(query, key, value, initial)

    def saved(query, key, value, initial):
        return forward(query, key, value, initial), (query, key, value, initial)

    def pulled(operands, dout):
        grads = backward(*operands, dout)
        return grads.query, grads.key, grads.value, grads.initial

    attend.defvjp(saved, pulled)
    return attend


def _dropping(query) -> template.Hooks:
    batch, _, heads, _ = query.shape
    return template.Hooks(drop=template.Dropout(
        jax.random.bits(jax.random.PRNGKey(7), (2,), jnp.uint32),
        jnp.arange(batch, dtype=jnp.int32), jnp.arange(heads, dtype=jnp.int32), DROP_RATE))


def _differentiable_from_key(spans_key: tuple, forward: Callable, backward: Callable, *,
                             dropping: bool = False) -> Callable:
    def run(query, key, value, extra):
        spans, hooks = _spans_from_key(spans_key, query, key), _hooks(query, extra)
        drop = _dropping(query).drop if dropping else None

        def ahead(query, key, value, initial):
            return forward(query, key, value, spans, template.Hooks(initial=initial, drop=drop))

        def back(query, key, value, initial, dout):
            return backward(query, key, value, spans, template.Hooks(initial=initial, drop=drop), dout)

        return _differentiated(ahead, back)(query, key, value, None if hooks is None else hooks.initial)

    return run


@functools.cache
def _jitted_mainloop(name: str, spans_key: tuple, options_key: tuple, *, dropping: bool = False) -> Callable:
    options = dict(options_key)
    forward_options = {key: value for key, value in options.items() if key in ("natural", "scale")}
    tiles = attention_portable.Tiles(32, 32, attention_triton.BLOCK)
    mainloop = functools.partial(_differentiable_from_key, spans_key, dropping=dropping)

    def triton_forward(*operands):
        with tuning.pinned(PINS):
            return attention_triton.forward(*operands, interpret=INTERPRETED, **forward_options)

    def triton_backward(*operands):
        with tuning.pinned(PINS):
            return attention_triton.backward(*operands, interpret=INTERPRETED, **options)

    def mosaic_forward(*operands):
        return attention_mosaic.forward(*operands, **forward_options)

    def mosaic_backward(query, key, value, spans, hooks, dout):
        kept = attention_mosaic.forward(
            query, key, value, spans, hooks, residuals=template.Kept.SPLIT, **forward_options)[1:]
        return attention_mosaic.backward(query, key, value, spans, hooks, dout, residuals=kept, **options)

    def two_launch_backward(*operands):
        with tuning.pinned({attention_mosaic.MosaicBackward: TWO_LAUNCHES}):
            return mosaic_backward(*operands)

    if name == "portable":
        fn = mainloop(functools.partial(attention_portable.xla_mainloop, tiles, **forward_options),
                      functools.partial(attention_portable.backward, tiles, **options))
    elif name == "triton":
        fn = mainloop(triton_forward, triton_backward)
    elif name == "mosaic":
        fn = mainloop(mosaic_forward, mosaic_backward)
    elif name == "mosaic two launches":
        fn = mainloop(mosaic_forward, two_launch_backward)
    else:
        raise KeyError(name)
    return jax.jit(with_gradients(fn))


def _mosaic_takes(family: Family, drawn: tuple) -> bool:
    query, _, value, extra, _ = drawn
    hooks = jax.eval_shape(_hooks, query, extra)
    return attention_mosaic.refused(
        jnp.dtype(family.dtype), query.shape[-1], value.shape[-1], hooks,
        backward=True, family=mosaic_sm90.WGMMA) is None


def _mainloop_names(family: Family, options: dict, *, dropping: bool = False) -> tuple[str, ...]:
    names = ["portable"] if dropping else ["triton", "portable"]
    if ON_HOPPER and _mosaic_takes(family, family.draw(0)):
        names.append("mosaic")
        if not options and family.draw(0)[3] is None:
            names.append("mosaic two launches")
    return tuple(names)


def _mainloops(family: Family, options: dict, *, dropping: bool = False) -> dict[str, Callable]:
    spans_key = _spans_key(family.spans)
    options_key = tuple(sorted(options.items()))
    return {name: _jitted_mainloop(name, spans_key, options_key, dropping=dropping)
            for name in _mainloop_names(family, options, dropping=dropping)}


@functools.cache
def _cached_truth(truth_fn: Callable, device) -> Truth:
    return Truth(truth_fn, device)


@functools.cache
def _cached_dropping_truth(spans_key: tuple) -> Callable:
    def truth(query, key, value, extra):
        del extra
        return template.reference(query, key, value, _spans_from_key(spans_key, query, key), _dropping(query))

    return with_gradients(truth)


def _held_empty(empty, found, label: str) -> None:
    rows = np.asarray(empty)
    for leaf, array in zip(("output", "dq"), found[:2], strict=True):
        np.testing.assert_array_equal(np.asarray(array, np.float32)[rows], 0.0, err_msg=f"{label} {leaf}")


def assert_finite(dew_fn: Callable | Mapping[str, Callable], truth_fn, draw, label: str, *, seeds: int,
                  empty=None, evaluated: Mapping[int, tuple] | None = None) -> None:
    """Assert every leaf of `dew_fn` is finite wherever the rounded float64 truth is."""
    arms = dew_fn if isinstance(dew_fn, Mapping) else {"": dew_fn}
    truth_of = None
    for seed in range(seeds):
        if evaluated is not None and seed in evaluated:
            inputs, _, _, truth = evaluated[seed]
        else:
            inputs = draw(seed)
            if truth_of is None:
                truth_of = _cached_truth(truth_fn, jax.local_devices(backend="cpu")[0])
            with jax.enable_x64(new_val=True):
                truth = jax.tree.leaves(truth_of(*widened(jax.device_get(inputs))))
        for arm, fn in arms.items():
            arm_label = f"{label} ({arm})" if arm else label
            outputs = fn(*inputs)
            if empty is not None:
                _held_empty(empty, outputs, f"{arm_label} seed {seed}")
            for (path, mine), wide in zip(jax.tree_util.tree_leaves_with_path(outputs), truth, strict=True):
                mine = np.asarray(mine)
                rounded = np.asarray(wide, np.float64).astype(mine.dtype)
                lost = np.isfinite(rounded.astype(np.float32)) & ~np.isfinite(mine.astype(np.float32))
                assert not lost.any(), f"{arm_label}{jax.tree_util.keystr(path)} seed {seed}"


GPU_ONLY = {
    "accurate": {
        ("a small weight on a large value, float32", "triton"),
        ("a resumed state beside an overflowing column", "triton"),
        ("a cotangent on a small column beside an overflowing one", "triton"),
    },
    "frozen rows": {
        "a resumed state beside an overflowing column",
        "a cotangent on a small column beside an overflowing one",
    },
    "decode": set(),
}
GPU_TRITON_FAMILIES = (
    "a small weight on a large value, float32",
    "a cotangent on a small column beside an overflowing one",
    "a resumed state beside an overflowing column",
)


def _each_once(arms: list[tuple[str, str]]) -> list[tuple[str, str]]:
    taken: dict[str, int] = {}
    chosen = []
    for family in dict.fromkeys(family for family, _ in arms):
        names = [name for each, name in arms if each == family]
        name = min(names, key=lambda n: taken.get(n, 0))
        taken[name] = taken.get(name, 0) + 1
        chosen.append((family, name))
    chosen += [next(arm for arm in arms if arm[1] == name)
               for name in dict.fromkeys(name for _, name in arms) if name not in taken]
    return chosen


def _structure_key(family: str) -> tuple:
    spec = FAMILIES[family]
    return _spans_key(spec.spans), _reference_key(spec)


def _family_weight(family: str, *, cap: int | None = None, factor: int = 1) -> int:
    spec = FAMILIES[family]
    seeds = SEEDS[family] if cap is None else min(SEEDS[family], cap)
    return seeds * max(1, spec.keep.shape[-1] // 64) * factor


def _bucket_batches(entries: Sequence, key_fn: Callable, *, limit: int = 6,
                    weight_fn: Callable | None = None, max_weight: int | None = None,
                    order_fn: Callable | None = None) -> list[tuple]:
    grouped: dict[object, list] = {}
    for entry in entries:
        grouped.setdefault(key_fn(entry), []).append(entry)
    groups = list(grouped.values())
    if order_fn is not None:
        groups.sort(key=lambda grp: order_fn(grp[0]))
    chunks: list[list] = []
    for grp in groups:
        chunk: list = []
        chunk_w = 0
        for entry in grp:
            w = 1 if weight_fn is None else weight_fn(entry)
            if chunk and (len(chunk) >= limit or (max_weight is not None and chunk_w + w > max_weight)):
                chunks.append(chunk)
                chunk, chunk_w = [], 0
            chunk.append(entry)
            chunk_w += w
        if chunk:
            chunks.append(chunk)
    batches: list[list] = []
    weights: list[int] = []
    for chunk in chunks:
        w = len(chunk) if weight_fn is None else sum(weight_fn(entry) for entry in chunk)
        placed = False
        for slot, batch in enumerate(batches):
            if len(batch) + len(chunk) <= limit and (max_weight is None or weights[slot] + w <= max_weight):
                batch.extend(chunk)
                weights[slot] += w
                placed = True
                break
        if not placed:
            batches.append(list(chunk))
            weights.append(w)
    return [tuple(batch) for batch in batches]


ACCURATE_ARMS = _each_once([(family, name) for family in TEMPLATE_FAMILIES
                            for name in _mainloop_names(FAMILIES[family], ACCURATE)
                            if (family, name) not in GPU_ONLY["accurate"]])
ACCURATE_BATCHES = _bucket_batches(
    ACCURATE_ARMS, lambda arm: _structure_key(arm[0]), limit=6,
    weight_fn=lambda arm: _family_weight(arm[0]), max_weight=256,
    order_fn=lambda arm: (arm[1], FAMILIES[arm[0]].dtype))
assert {family for family, _ in ACCURATE_ARMS} == set(TEMPLATE_FAMILIES)


def accurate_is_as_exact(family: str, name: str):
    """Check 1 + no-tie-merging witness for `family` in accurate form, returning evaluated draws."""
    seeds, spec = SEEDS[family], FAMILIES[family]
    draw = _cast(spec, spec.draw)
    ref_key = _reference_key(spec)
    reference = _jitted_reference(*ref_key, anchored=False)
    truth = _cached_reference_fn(*ref_key, anchored=True)
    rounded = _cached_reference_fn(*ref_key, anchored=True, round_logits=jnp.float32)
    label = f"{family}: {name} accurate {spec.dtype}"
    differentiated = _mainloops(spec, ACCURATE)[name]
    held = None if spec.empty is None else lambda outputs, _in: _held_empty(spec.empty, outputs, label)
    evaluated = assert_as_exact(differentiated, reference, draw, label, seeds=seeds, truth_fn=truth,
                                held=held, returns=True)
    assert_merges_no_ties(differentiated, reference, truth, draw, label, seeds=seeds,
                          rounded_fn=rounded, evaluated=evaluated)
    return evaluated


def default_is_finite(family_name: str, mainloop_name: str) -> None:
    seeds, family = min(SEEDS[family_name], FINITE_SEEDS), FAMILIES[family_name]
    assert_finite(_mainloops(family, {})[mainloop_name],
                  _cached_reference_fn(*_reference_key(family), anchored=True),
                  _cast(family, family.draw), f"{family_name}: {mainloop_name} default {family.dtype}",
                  seeds=seeds, empty=family.empty)


def frozen_triton_unsplit_is_finite(family: str) -> None:
    seeds, spec = min(SEEDS[family], FINITE_SEEDS), FAMILIES[family]
    unsplit = _jitted_mainloop("triton", _spans_key(spec.spans), (("split", False),), dropping=False)
    assert_finite(unsplit, _cached_reference_fn(*_reference_key(spec), anchored=True),
                  _cast(spec, spec.draw), f"triton unsplit {spec.dtype}", seeds=seeds)


@functools.cache
def mosaic_families() -> tuple[str, ...]:
    return tuple(f for f in TEMPLATE_FAMILIES if _mosaic_takes(FAMILIES[f], _drawn_first(f)))


@functools.cache
def hookless_families() -> tuple[str, ...]:
    return tuple(f for f in mosaic_families() if _drawn_first(f)[3] is None)


@functools.cache
def _jitted_template_decode(lengths_key: tuple | None) -> Callable:
    lengths = None if lengths_key is None else _thaw_value(lengths_key)

    def decoded(query, key, value, sinks):
        count = np.full(query.shape[0], key.shape[1]) if lengths is None else lengths
        spans = template.spans(1, key.shape[1], query.shape[0], lengths=jnp.asarray(count, jnp.int32))
        hooks = (None if sinks is None
                 else template.Hooks(initial=template.sinks(sinks, query.shape[0], 1, value.shape[-1])))
        target = generation.assumed("sm90") if INTERPRETED else contextlib.nullcontext()
        with target, jax.default_matmul_precision("default"):
            return attention_decode.attend(query, key, value, spans, hooks, interpret=INTERPRETED)

    return jax.jit(decoded)


def _decoded(family: Family) -> tuple[Callable, Callable]:
    lengths = family.spans.get("lengths")
    decoded = _jitted_template_decode(None if lengths is None else _freeze_value(lengths))
    return decoded, lambda seed: _cast(family, family.draw)(seed)[:4]


def decode_is_as_exact(family: str) -> None:
    seeds, spec = SEEDS[family], FAMILIES[family]
    decoded, forward = _decoded(spec)
    ref_key = _reference_key(spec)
    assert_as_exact(decoded, _jitted_reference_attend(*ref_key, anchored=False), forward,
                    f"{family}: template decode {spec.dtype}", seeds=seeds,
                    truth_fn=_cached_reference_attend(*ref_key, anchored=True))


DECODED = [(family, form) for family, form in FAMILY_RUNS
           if FAMILIES[family].decode_forward and _drawn_first(family)[0].shape[1] == 1
           and _drawn_first(family)[0].shape[3] >= 16 and not isinstance(_drawn_first(family)[3], tuple)
           and not (form == "natural" and jnp.dtype(FAMILIES[family].dtype) == jnp.float32)]
TEMPLATE_DECODED = list(dict.fromkeys(
    family for family, _ in DECODED if not FAMILIES[family].decode_only or FAMILIES[family].splits > 1))
TEMPLATE_DECODED_BATCHES = _bucket_batches(
    TEMPLATE_DECODED, _structure_key, limit=4,
    weight_fn=lambda f: _family_weight(f, factor=(2 if FAMILIES[f].dtype == "float32" else 1)),
    max_weight=256, order_fn=lambda f: (FAMILIES[f].dtype, FAMILIES[f].splits))


@pytest.mark.parametrize("batch", ACCURATE_BATCHES,
                         ids=[f"batch-{slot}-{len(b)}" for slot, b in enumerate(ACCURATE_BATCHES)])
def test_the_accurate_and_default_forms_hold_at_fp32s_edges(batch):
    """Accurate Check 1 + no-tie-merging and default-form finiteness sharing float64 truths per batch."""
    seen_default: set[str] = set()
    for family, name in batch:
        evaluated = accurate_is_as_exact(family, name)
        if family in seen_default:
            continue
        seen_default.add(family)
        spec = FAMILIES[family]
        mainloops = _mainloops(spec, {})
        arms: dict[str, Callable] = {"portable": mainloops["portable"]}
        if spec.overflows:
            if family not in GPU_TRITON_FAMILIES:
                arms["triton"] = mainloops["triton"]
            if family not in GPU_ONLY["frozen rows"]:
                arms["triton unsplit"] = _jitted_mainloop("triton", _spans_key(spec.spans),
                                                          (("split", False),), dropping=False)
        assert_finite(arms, _cached_reference_fn(*_reference_key(spec), anchored=True),
                      _cast(spec, spec.draw), f"{family}: default {spec.dtype}",
                      seeds=min(SEEDS[family], FINITE_SEEDS), empty=spec.empty, evaluated=evaluated)


@pytest.mark.skipif(not INTERPRETED and here() != "sm90",
                    reason="the template's decode runs on warpgroup MMA's Mosaic mainloop")
@pytest.mark.parametrize("batch", TEMPLATE_DECODED_BATCHES,
                         ids=[f"batch-{slot}-{len(b)}" for slot, b in enumerate(TEMPLATE_DECODED_BATCHES)])
def test_the_template_decode_is_finite_and_as_exact_as_the_reference_at_fp32s_edges(batch):
    """Template decode (`attention_decode.attend`) Check 1 + finiteness over forward decode edge families."""
    for family in batch:
        decode_is_as_exact(family)


def test_the_default_form_under_dropout_is_finite_where_the_truth_is_at_fp32s_edges():
    """Row 8652: dropout 4/3 multiplier stays finite on single-tile, multi-tile, and mixed-row overflows."""
    for family in ("a cotangent on a small column beside an overflowing one",
                   "values at fp32's largest over 256 equal keys",
                   "a row that overflows beside one that does not"):
        spec = FAMILIES[family]
        assert_finite(_mainloops(spec, {}, dropping=True), _cached_dropping_truth(_spans_key(spec.spans)),
                      _cast(spec, spec.draw), f"{family}: dropping {spec.dtype}",
                      seeds=min(SEEDS[family], FINITE_SEEDS), empty=spec.empty)


def _check_mosaic_fp32_limit(*, interpreted: bool) -> None:
    name = "values at fp32's largest over 256 equal keys"
    seeds, family = SEEDS[name], FAMILIES[name]
    spans_key = _spans_key(family.spans)

    def forward(query, key, value, extra):
        del extra
        spans = _spans_from_key(spans_key, query, key)
        if interpreted:
            with generation.assumed("sm90"), jax.default_matmul_precision("default"):
                return attention_mosaic.forward(query, key, value, spans, None, interpret=True)
        with generation.chosen(attention_mainloop="mosaic"), jax.default_matmul_precision("default"):
            return attention_route.attend(query, key, value, spans, None)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(forward), as_given(jax.jit(_reference(family, anchored=False))),
                        lambda seed: _cast(family, family.draw)(seed)[:4],
                        f"mosaic forward at fp32's limit ({name})", seeds=seeds,
                        truth_fn=_reference(family, anchored=True))
    if not interpreted:
        assert any(found.choice == "attention_mainloop" and found.kernel == "mosaic" for found in routes)


@pytest.mark.cpu(reason="interpreted on the CPU lane")
def test_the_mosaic_forward_of_values_at_fp32s_largest_is_as_exact_as_the_reference_interpreted():
    _check_mosaic_fp32_limit(interpreted=True)


@pytest.mark.gpu(reason="native on Hopper")
@pytest.mark.skipif(not ON_HOPPER, reason="compiled natively on Hopper (row 6881)")
def test_the_mosaic_forward_of_values_at_fp32s_largest_is_as_exact_as_the_reference_native():
    _check_mosaic_fp32_limit(interpreted=False)


MAINLOOPS = ("portable", "triton", *(("mosaic", "decode") if INTERPRETED else ()))


def test_an_fp16_mean_of_values_at_fp16s_largest_is_finite():
    """Narrowed fp16 weights over 1001 max-fp16 values (with sink -20) stay at 65504 across all mainloops."""
    keys, width = 1001, 64
    logit = np.float32(8 * np.log(0.50035))
    high = np.float16(logit)

    def run_group(rows: int, heads: int, modes: tuple[tuple[str, bool], ...], sink: float | None):
        query = jnp.zeros((rows, 1, heads, width), jnp.float16).at[..., :2].set(1)
        key = (jnp.zeros((rows, keys, heads, width), jnp.float16).at[:, 1:, :, 0].set(high)
               .at[:, 1:, :, 1].set(np.float16(logit - np.float32(high))))
        value = jnp.full((rows, keys, heads, width), jnp.finfo(jnp.float16).max, jnp.float16)
        spans = template.spans(1, keys, rows)
        hooks = template.Hooks(initial=None if sink is None else template.sinks(
            jnp.full((heads,), sink, jnp.float32), rows, 1, width))
        arm_keys = [f"{m}-{'train' if tr else 'infer'}" for m, tr in modes]

        def ours(q, k, v):
            outputs = {}
            for key_name, (mainloop, training) in zip(arm_keys, modes, strict=True):
                kept = template.Kept.SPLIT if training else template.Kept.NONE
                if mainloop == "portable":
                    out = attention_portable.xla_mainloop(
                        attention_portable.Tiles(8, 8, 8), q, k, v, spans, hooks, residuals=training)
                elif mainloop == "triton":
                    with tuning.pinned(PINS):
                        out = attention_triton.forward(
                            q, k, v, spans, hooks, residuals=kept, interpret=INTERPRETED)
                elif mainloop == "mosaic":
                    with generation.assumed("sm90"):
                        out = attention_mosaic.forward(q, k, v, spans, hooks, interpret=True, residuals=kept)
                else:
                    with generation.assumed("sm90"):
                        out = attention_decode.attend(q, k, v, spans, hooks, interpret=True)
                outputs[key_name] = out[0] if training else out
            return outputs[arm_keys[0]] if len(arm_keys) == 1 else outputs

        def reference(q, k, v):
            ref = template.reference(q, k, v, spans, hooks)
            return ref if len(arm_keys) == 1 else dict.fromkeys(arm_keys, ref)

        assert_as_exact(jax.jit(ours), jax.jit(reference), lambda _s: (query, key, value),
                        f"an fp16 mean at fp16's largest ({rows}x{heads} sink={sink})", seeds=FEWEST_SEEDS)

    single = tuple((m, tr) for m in MAINLOOPS if m != "decode" for tr in (False, True))
    run_group(1, 1, single, -20.0)
    run_group(1, 1, tuple((m, False) for m in MAINLOOPS if m in ("portable", "mosaic")), None)
    if "decode" in MAINLOOPS:
        run_group(17, 8, (("decode", False),), -20.0)


def test_a_quotient_narrows_to_16_bits_as_its_exact_value_does():
    """Row 9544: `narrowing_settled`, `midpoint_settled`, `settled_store`, and BF16 subnormal exact ties."""
    ties_by_dtype = {
        "float16": [65520.0, 1.5 * 2.0 ** -14 + 2.0 ** -25, 3 * 2.0 ** -25, 2.0 ** -25, 1000.25, -65520.0],
        "bfloat16": [(2 - 2.0 ** -8) * 2.0 ** 127, 1 + 2.0 ** -8, -(1 + 3 * 2.0 ** -8) * 2.0 ** 100,
                     (1 + 2.0 ** -8) * 2.0 ** -126],
    }
    for dtype, tie_points in ties_by_dtype.items():
        narrow = jnp.dtype(dtype)
        rng = np.random.default_rng([9544, len(dtype)])
        divisors = np.append(np.float32(np.ldexp(1 + rng.random(64), rng.integers(-6, 7, 64))),
                             np.float32(1 - 2.0 ** -24))
        tie, divisor = (np.ravel(x) for x in np.meshgrid(np.asarray(tie_points, np.float64),
                                                         divisors, indexing="ij"))
        divisor = divisor.astype(np.float32)
        centre = np.float32(tie * divisor)
        acc = np.concatenate([np.nextafter(centre, -np.inf), centre, np.nextafter(centre, np.inf)])
        divisor, tie, centre = (np.tile(x, 3) for x in (divisor, tie, centre))
        finite = np.isfinite(centre) & np.isfinite(acc) & (np.abs(acc) >= np.finfo(np.float32).tiny)
        acc, divisor, tie = acc[finite], divisor[finite], tie[finite]
        rounded = np.asarray(jnp.asarray(acc) / jnp.asarray(divisor))
        settled = narrowing_settled(jnp.asarray(rounded), jnp.asarray(acc), jnp.asarray(divisor), narrow)
        found = np.asarray(settled.astype(narrow).astype(jnp.float32), np.float64)
        exact = acc.astype(np.float64) / divisor.astype(np.float64)

        def narrowed(x, *, target=narrow):
            return np.asarray(jnp.asarray(np.float32(x)).astype(target).astype(jnp.float32), np.float64)

        nearer, further = (narrowed(np.nextafter(np.float32(tie), np.float32(np.sign(tie) * side)))
                           for side in (0.0, np.inf))
        expected = np.where(exact == tie, narrowed(tie),
                            np.where(np.abs(exact) < np.abs(tie), nearer, further))
        np.testing.assert_array_equal(found, expected)
        midpoint = np.abs(tie) > jnp.finfo(narrow).max
        alone = algebra.midpoint_settled(jnp.asarray(rounded), jnp.asarray(acc), jnp.asarray(divisor), narrow)
        np.testing.assert_array_equal(
            np.asarray(alone.astype(narrow).astype(jnp.float32), np.float64)[midpoint], expected[midpoint])
        registered = algebra.Forward("full", 1, ids=False, scale=1.0, narrowed=narrow, registered=True)
        extra_acc = np.asarray([np.inf, -np.inf, np.nan, 0.0, -0.0], np.float32)
        extra_div = np.asarray([1.0, 2.0, 1.0, 0.0, 1.0], np.float32)
        all_acc = jnp.asarray(np.concatenate([acc, extra_acc]))
        all_div = jnp.asarray(np.concatenate([divisor, extra_div]))
        with np.errstate(all="ignore"):
            all_out = jnp.asarray(np.concatenate([rounded, extra_acc / extra_div]))
        sat = template.saturated(all_out, algebra.finite(all_acc), narrow)
        settled_held = algebra.settled_store(registered, sat, all_acc, all_div, hooked=False, held=narrow)
        np.testing.assert_array_equal(
            np.asarray(settled_held).view(np.uint32),
            np.asarray(algebra.midpoint_settled(sat, all_acc, all_div, narrow)).view(np.uint32))
        np.testing.assert_array_equal(
            np.asarray(algebra.settled_store(registered, jnp.asarray(rounded), jnp.asarray(acc),
                                             jnp.asarray(divisor), hooked=False, held=None)).view(np.uint32),
            np.asarray(alone).view(np.uint32))
        assert narrowing_settled(jnp.float32(jnp.finfo(narrow).max), jnp.float32(65522.0),
                                 jnp.float32(1.0), narrow) == jnp.finfo(narrow).max
        if narrow == jnp.bfloat16:
            settle_jit = jax.jit(lambda q, a, d: narrowing_settled(q, a, d, jnp.bfloat16))
            exact_sub = np.float32(511.0 * 2.0 ** -135)
            sub_out = np.asarray(settle_jit(
                jnp.asarray([511.0 / 512.0] * 3, jnp.float32),
                jnp.asarray([np.nextafter(exact_sub, np.float32(0.0)), exact_sub,
                             np.nextafter(exact_sub, np.float32(np.inf))], jnp.float32),
                jnp.asarray([2.0 ** -126] * 3, jnp.float32)).astype(jnp.bfloat16), np.float32)
            np.testing.assert_array_equal(sub_out, np.asarray([255.0 / 256.0, 1.0, 1.0], np.float32))
            tiny_tie = np.float32(2.0 ** -134)
            tiny_out = np.asarray(settle_jit(
                jnp.asarray([tiny_tie] * 3, jnp.float32),
                jnp.asarray([np.nextafter(tiny_tie, np.float32(0.0)), tiny_tie,
                             np.nextafter(tiny_tie, np.float32(np.inf))], jnp.float32),
                jnp.ones((3,), jnp.float32)).astype(jnp.bfloat16), np.float32)
            np.testing.assert_array_equal(tiny_out, np.asarray([0.0, 0.0, 2.0 ** -133], np.float32))


def test_exact_edge_invariants_and_structural_program_sharing():
    """Infinite-value hold, quantized codes, fold-guard resumed state, saturated bf16 score cotangents,
    negative scales past fold reach, raw-fold decode, and row 7274 structural program sharing."""
    # Infinite value hold + zero tangent/grad at fp32 infinite mean.
    q16 = jnp.zeros((1, 1, 1, 8), jnp.float16)
    one, two = template.spans(1, 1, 1), template.spans(1, 2, 1)
    inf16 = jnp.full((1, 1, 1, 8), jnp.inf, jnp.float16)
    assert bool(jnp.all(template.reference(q16, q16, inf16, one) == jnp.inf))
    assert bool(jnp.all(jnp.isnan(template.reference(
        q16, jnp.zeros((1, 2, 1, 8), jnp.float16), jnp.concatenate([inf16, -inf16], axis=1), two))))
    z32, inf32 = jnp.zeros((1, 1, 1, 8), jnp.float32), jnp.full((1, 1, 1, 8), jnp.inf, jnp.float32)
    primal, tangent = jax.jvp(
        lambda v: template.reference(z32, z32, v, one), (inf32,), (jnp.ones_like(inf32),))
    grad = jax.grad(lambda v: jnp.sum(template.reference(z32, z32, v, one)))(inf32)
    assert bool(jnp.all(primal == jnp.inf)) and bool(jnp.all(tangent == 0)) and bool(jnp.all(grad == 0))

    # Quantized call codes past fp16's largest stay unclamped.
    q_q = jnp.zeros((1, 1, 1, 64), jnp.float16)
    v_q = jnp.full((1, 1, 1, 64), 1024, jnp.float16)
    h_q = template.Hooks(output=Hook(lambda out: out / 128), rounds=127.5)
    tiles = attention_portable.Tiles(8, 8, 8)
    assert_as_exact(
        jax.jit(lambda q, k, v: {
            "infer": attention_portable.xla_mainloop(tiles, q, k, v, one, h_q, residuals=False),
            "train": attention_portable.xla_mainloop(tiles, q, k, v, one, h_q, residuals=True)[0]}),
        jax.jit(lambda q, k, v: dict.fromkeys(("infer", "train"), template.reference(q, k, v, one, h_q))),
        lambda _s: (q_q, q_q, v_q), "a quantized call's codes", seeds=FEWEST_SEEDS)

    # Resumed state under fold guard stays finite.
    m0, big = 24576.005859375, 1023.0 * 2.0 ** 118

    def f1(fill):
        return jnp.zeros((1, 1, 1, 16), jnp.float32).at[..., 0].set(fill)

    q_r, k_r, v_r, do_r = f1(4.0), f1(m0), f1(big), f1(2.0 ** -8)
    state_r = (jnp.full((1, 1, 1), m0, jnp.float32), jnp.ones((1, 1, 1), jnp.float32), f1(big))
    fam_r = Family(lambda _s: (q_r, k_r, v_r, state_r, do_r), np.ones((1, 1, 1, 1), bool))
    assert all(np.isfinite(np.asarray(leaf, np.float32)).all()
               for leaf in jax.tree.leaves(_mainloops(fam_r, {})["portable"](q_r, k_r, v_r, state_r, do_r)))

    # Score cotangent past bf16's largest keeps gradients finite and dK == 0.
    def bf16_row(*fills):
        return jnp.zeros((1, len(fills), 1, 16), jnp.bfloat16).at[:, :, 0, 0].set(jnp.asarray(fills))

    q_b, k_b = bf16_row(0.0), bf16_row(1 / 128, -1 / 128)
    v_b, do_b = bf16_row(2.0 ** 126, -2.0 ** 126), bf16_row(1.0)
    z1, z2 = np.zeros((1, 1, 1, 16), np.float32), np.zeros((1, 2, 1, 16), np.float32)
    fam_b = Family(lambda _s: (z1, z2, z2, None, z1), np.ones((1, 1, 1, 2), bool), dtype="bfloat16")
    for options in ({"scale": 7.99}, {"scale": 7.99, **ACCURATE}):
        for name, mainloop in _mainloops(fam_b, options).items():
            _, *grads = mainloop(q_b, k_b, v_b, None, do_b)
            assert all(np.isfinite(np.asarray(leaf, np.float32)).all() for leaf in grads[:3]), name
            np.testing.assert_array_equal(np.asarray(grads[1], np.float32), 0.0)

    # Negative scales past fold reach stay natural and finite.
    for scale in (-1.0, -2.0, -0.75):
        product = 3e38 / abs(scale) if abs(scale) > 1 else 3e38
        q_n, k_n, v_n, do_n = f1(product), f1(1.0), f1(2.0), f1(1.0)
        fam_n = Family(
            lambda _s, q=q_n, k=k_n, v=v_n, d=do_n: (q, k, v, None, d), np.ones((1, 1, 1, 1), bool))
        for mainloop in _mainloops(fam_n, {"scale": scale}).values():
            out, *grads = mainloop(q_n, k_n, v_n, None, do_n)
            np.testing.assert_array_equal(np.asarray(out), np.asarray(v_n))
            assert all(np.isfinite(np.asarray(leaf)).all() for leaf in grads[:3])

    # Row 1955: decode raw fold stays exact past fold reach.
    q_d = jnp.zeros((1, 1, 1, 16), jnp.bfloat16).at[0, 0, 0, 0].set(2.0 ** 15).at[0, 0, 0, 1].set(1.0)
    k_d = jnp.zeros((1, 2, 1, 16), jnp.bfloat16).at[0, :, 0, 0].set(2.0 ** 15).at[0, 1, 0, 1].set(128.0)
    v_d = jnp.zeros((1, 2, 1, 16), jnp.bfloat16).at[0, 0, 0, 0].set(1.0).at[0, 1, 0, 1].set(1.0)
    logits = np.asarray([2.0 ** 28, 2.0 ** 28 + 32])
    truth_d = np.zeros(16, np.float64)
    truth_d[:2] = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
    np.testing.assert_array_equal(
        np.asarray(_jitted_template_decode(None)(q_d, k_d, v_d, None)[0, 0, 0]),
        np.asarray(truth_d.astype(jnp.bfloat16)))

    # Row 7274: identical-structure stability families share jitted programs and CPU Truths.
    buckets: dict[tuple, list[Family]] = {}
    for name in TEMPLATE_FAMILIES:
        fam = FAMILIES[name]
        buckets.setdefault((_spans_key(fam.spans), _reference_key(fam)), []).append(fam)
    first_fam, second_fam = next(group for group in buckets.values() if len(group) >= 2)[:2]
    assert _mainloops(first_fam, {})["portable"] is _mainloops(second_fam, {})["portable"]
    assert _mainloops(first_fam, ACCURATE)["portable"] is _mainloops(second_fam, ACCURATE)["portable"]
    truth_a = _cached_reference_fn(*_reference_key(first_fam), anchored=True)
    truth_b = _cached_reference_fn(*_reference_key(second_fam), anchored=True)
    cpu = jax.local_devices(backend="cpu")[0]
    assert truth_a is truth_b and _cached_truth(truth_a, cpu) is _cached_truth(truth_b, cpu)
    spanned = next(FAMILIES[n] for n in TEMPLATE_FAMILIES
                   if _spans_key(FAMILIES[n].spans) != _spans_key(first_fam.spans))
    assert _mainloops(first_fam, {})["portable"] is not _mainloops(spanned, {})["portable"]


def _check_subnormal_split_share():
    spans256 = template.spans(1, 256, 64)

    @jax.jit
    def triton_fwd(query, key, value, *_):
        with tuning.pinned(PINS):
            return attention_triton.forward(
                query, key, value, spans256, residuals=True, natural=True, interpret=INTERPRETED)

    @jax.jit
    def portable_fwd(query, key, value, *_):
        return attention_portable.xla_mainloop(
            attention_portable.Tiles(32, 32, attention_triton.BLOCK),
            query, key, value, spans256, residuals=True, natural=True)

    arms_s = (("triton", triton_fwd), ("portable", portable_fwd))
    arm_names = ("triton", "portable")

    def share_of(attend, drawn):
        _, _, total, _, split_s = attend(*drawn)
        return ((np.asarray(split_s.others[..., 1], np.float64)
                 * np.exp2(np.asarray(split_s.shift, np.float64)))
                / np.asarray(total, np.float64))[..., None]

    def ref_share(query, key, value, *_):
        narrow = np.asarray(jnp.einsum("bqhd,bkhd->bhqk", jnp.asarray(query, jnp.float32),
                                       jnp.asarray(key, jnp.float32)) / 4.0)
        w = np.exp(narrow - narrow.max(axis=-1, keepdims=True))
        return (w[..., 255] / w.sum(axis=-1) * np.asarray(value, np.float32)[:, 255, 0, 1][:, None, None]
                )[..., None].astype(np.float64)

    def exact_share(query, key, value, *_):
        logits = np.einsum("bqhd,bkhd->bhqk", np.asarray(query, np.float64),
                           np.asarray(key, np.float64)) / 4.0
        w = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return (w[..., 255] / w.sum(axis=-1)
                * np.asarray(value, np.float64)[:, 255, 0, 1][:, None, None])[..., None]

    for dtype, seeds in (("float32", 8), ("bfloat16", 16)):
        draw_s = _cast(Family(_subnormal_share, np.ones((64, 1, 1, 256), bool), dtype=dtype),
                       _subnormal_share)
        sample = draw_s(0)
        exp_anchors = np.einsum("bqhd,bkhd->bhqk", np.asarray(sample[0], np.float64),
                                np.asarray(sample[1], np.float64)).argmax(axis=-1)
        for name, attend in arms_s:
            np.testing.assert_array_equal(np.asarray(attend(*sample)[3]), exp_anchors, err_msg=name)
        assert_as_exact(
            as_given(lambda *drawn: {name: share_of(attend, drawn) for name, attend in arms_s}),
            as_given(lambda *drawn: dict.fromkeys(arm_names, ref_share(*drawn))), draw_s,
            f"triton+portable {dtype} subnormal share", seeds=seeds,
            truth_fn=as_given(lambda *drawn: dict.fromkeys(arm_names, exact_share(*drawn))))


def test_unseen_outliers_subnormal_band_small_scale_and_split_share():
    """Rows 5278/subnormal band/2^-80 scale/element-wise subnormal split share across mainloops."""
    for dtype in ("float32", "bfloat16"):
        fam = dataclasses.replace(
            FAMILIES["small values beside unseen ones near fp32's largest, bfloat16"],
            dtype=dtype, draw=functools.partial(_masked_outlier, dtype=dtype, every_column=True))
        arms = {f"{m} {form}": fn for form, opts in (("default", {}), ("accurate", ACCURATE))
                for m, fn in _mainloops(fam, opts).items()}
        assert_finite(arms, _cached_reference_fn(*_reference_key(fam), anchored=True),
                      _cast(fam, fam.draw), f"unseen outlier {dtype}", seeds=16)

    band_name = "a share in bf16's subnormal band, the denominator's rest in a later tile"
    band = FAMILIES[band_name]
    draw_band = _cast(band, band.draw)
    q0, k0, v0, _, _ = draw_band(0)
    *_, split = attention_portable.xla_mainloop(
        attention_portable.Tiles(32, 32, attention_triton.BLOCK), q0, k0, v0, _spans(band, q0, k0),
        residuals=True)
    assert np.all(np.asarray(split.shift) > 0)

    def ref_norm_first(query, key, value, _extra):
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key, preferred_element_type=jnp.float32)
        logits = logits.astype(query.dtype).astype(jnp.float32) * query.shape[-1] ** -0.5
        weights = jax.nn.softmax(jnp.where(jnp.asarray(band.keep), logits, -jnp.inf), axis=-1)
        return jnp.einsum("bhqk,bkhd->bqhd", weights.astype(value.dtype), value,
                          preferred_element_type=jnp.float32).astype(query.dtype)

    def ref_unnorm(query, key, value, _extra):
        logits = jnp.where(jnp.asarray(band.keep),
                           jnp.einsum("bqhd,bkhd->bhqk", query, key, preferred_element_type=jnp.float32)
                           * query.shape[-1] ** -0.5, -jnp.inf)
        weights = jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True))
        sums = jnp.einsum("bhqk,bkhd->bqhd", weights.astype(value.dtype), value,
                          preferred_element_type=jnp.float32)
        return (sums / jnp.swapaxes(weights.sum(axis=-1), 1, 2)[..., None]).astype(query.dtype)

    assert_as_exact(
        _mainloops(band, {})["portable"], as_given(jax.jit(with_gradients(_reference(band, anchored=False)))),
        draw_band, f"{band_name}: portable against references", seeds=SEEDS[band_name],
        truth_fn=_cached_reference_fn(*_reference_key(band), anchored=True),
        also={"normalized first": as_given(jax.jit(with_gradients(ref_norm_first))),
              "unnormalized": as_given(jax.jit(with_gradients(ref_unnorm)))})

    small_scale = 2.0 ** -80
    base_small = Family(_drawn(16, 64, rows=8), _kept(16, 64, rows=8))
    ref_small = with_gradients(lambda q, k, v, _e: jax.nn.dot_product_attention(
        q, k, v, scale=small_scale, implementation="xla").astype(q.dtype))
    exact_small = with_gradients(lambda q, k, v, _e: exact_attention(
        q * (q.shape[-1] ** 0.5 * small_scale), k, v, anchored=True))
    for dtype in ("float32", "bfloat16"):
        fam = dataclasses.replace(base_small, dtype=dtype)
        arms = {f"{form}-{name}": fn for form, opts in (("default", {}), ("accurate", ACCURATE))
                for name, fn in _mainloops(fam, {"scale": small_scale, **opts}).items()}
        names = tuple(arms)
        assert_as_exact(
            lambda *inputs, active=arms: {k: fn(*inputs) for k, fn in active.items()},
            as_given(jax.jit(lambda *inputs, ks=names: dict.fromkeys(ks, ref_small(*inputs)))),
            _cast(fam, fam.draw), f"{names} {dtype} at scale 2^-80", seeds=8,
            truth_fn=lambda *inputs, ks=names: dict.fromkeys(ks, exact_small(*inputs)))

    _check_subnormal_split_share()


@pytest.mark.gpu(reason="the ambient fp16 preset a GPU's product takes")
def test_a_bf16_call_of_wide_logits_scaled_after_keeps_its_bf16_product():
    """`reference_attention` keeps bf16 dot preset under ambient `F16_F16_F32` for wide logits."""
    from reference_error import ahead_arm

    from dew.nn.attention import reference_attention

    query = np.zeros((1, 2, 1, 8), jnp.bfloat16)
    query[..., 0] = 2.0 ** 20
    key = (query.astype(np.float32) * 2.0 ** -40).astype(jnp.bfloat16)
    value = np.ones((1, 2, 1, 8), jnp.bfloat16)

    def attended(q, k, v):
        with jax.default_matmul_precision("F16_F16_F32"):
            return reference_attention(q, k, v, dtype=jnp.bfloat16, wide_logits=True, scale_logits=True)

    out = ahead_arm(jax.jit(attended), "bf16 wide logits scaled after")(query, key, value)
    assert np.isfinite(np.asarray(out, np.float32)).all()
