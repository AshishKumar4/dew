"""`hooks.Parted`: a prologue over rows of column ranges side by side (a model's streams `[..., streams,
depth]` laid `[rows, streams * depth]`, summed into one projection), each range read where it lies by the
template's launches, held to check 1 against XLA's program of the streams split and summed."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, tuning
from dew.nn.kernels.templates.gemm.hooks import Parted
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.programs import held_bytes

pytestmark = pytest.mark.kernel

SIZES = (0, 70, 1, 129, 56, 0)
ROWS, DEPTH, WIDTH = sum(SIZES), 128, 128
SEEDS = 8


def _wide(x):
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def stream_sum(*streams):
    """The streams' sum, formed at least in fp32 and rounded once to their dtype."""
    return functools.reduce(jnp.add, map(_wide, streams)).astype(streams[0].dtype)


def weighted_sum(*operands):
    """The streams (`operands`' first half) each scaled by its row weights (`[rows]`, the second half), summed
    at least in fp32 and rounded once to their dtype: a hyper-connection's streams read into a layer."""
    streams, weights = operands[:len(operands) // 2], operands[len(operands) // 2:]
    terms = (_wide(each) * weight[:, None] for each, weight in zip(streams, weights, strict=True))
    return functools.reduce(jnp.add, terms).astype(streams[0].dtype)


def _parted(x, w, weights: tuple, sizes, parts: int, **options):
    """`gemm.gemm` of `x`'s `parts` column ranges summed (weighted by `weights`, a `[rows]` vector each, where
    given) by `w`."""
    prologue = Hook(Parted(weighted_sum if weights else stream_sum, parts),
                    tuple(Side(weight, ("rows",)) for weight in weights))
    return gemm.gemm(x, w, sizes, prologue=prologue, out_dtype=x.dtype, **options)


def _summed_product(x, w, *weights, sizes, parts: int, wide):
    """The streams of `x` split, scaled, summed and rounded to `x`'s dtype, then multiplied in `wide`."""
    streams = [each.astype(wide) for each in jnp.split(x, parts, axis=-1)]
    terms = streams if not weights else [each * weight.astype(wide)[:, None]
                                         for each, weight in zip(streams, weights, strict=True)]
    rows = functools.reduce(jnp.add, terms).astype(x.dtype).astype(wide)
    out = jnp.dot(rows, w.astype(wide)) if sizes is None else jax.lax.ragged_dot(rows, w.astype(wide), sizes)
    return out.astype(x.dtype)


def _draw(parts: int, weighted: bool, matrix: tuple | None = None):
    """A seed's rows of `parts` ranges, a matrix of shape `matrix` where given, a `[rows]` weight a range
    where `weighted`, and a cotangent `[rows, WIDTH]`."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        weights = tuple(jnp.asarray(rng.uniform(0.5, 1.5, size=(ROWS,)), jnp.float32)
                        for _ in range(parts if weighted else 0))
        matrices = () if matrix is None else (
            jnp.asarray(rng.normal(size=matrix) / np.sqrt(parts * DEPTH), jnp.bfloat16),)
        return (jnp.asarray(rng.normal(size=(ROWS, parts * DEPTH)), jnp.bfloat16), *matrices, *weights,
                jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))

    return draw


def _held_with_gradients(parts: int, sizes, kernel: str | None, *, weighted: bool = False):
    """`gemm.gemm` of rows of `parts` ranges summed, its value and gradients, on `kernel`'s launches
    (interpreted; None: whichever the selector takes), held to check 1 against the streams split, summed and
    multiplied; the ranged launches it took, each launch's kind and ranges."""
    matrix = (len(SIZES), DEPTH, WIDTH) if sizes is not None else (DEPTH, WIDTH)

    def dew(x, w, *rest):
        *weights, cotangent = rest

        def product(x, w, *weights):
            return _parted(x, w, weights, sizes, parts, interpret_on_cpu=True)

        with generation.chosen(**({} if kernel is None else {"grouped_matmul": kernel})):
            y, pull = jax.vjp(product, x, w, *weights)
            return (y, *pull(cotangent))

    def plain(x, w, *rest, wide=jnp.float32):
        *weights, cotangent = rest
        product = functools.partial(_summed_product, sizes=sizes, parts=parts, wide=wide)
        y, pull = jax.vjp(product, x, w, *weights)
        return (y, *pull(cotangent))

    draw = _draw(parts, weighted, matrix)
    with generation.assumed("sm90"):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        assert_as_exact(dew, jax.jit(plain), draw, f"{parts} ranges on {kernel}", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))
    return _ranged(launched)


def _ranged(launched, *, gathered: bool = False) -> set:
    """Each launch with a prologue among `launched` (`tuning.seen`'s), of rows a table gathers where
    `gathered`: its kind and its rows' ranges."""
    return {(type(each.op), each.arguments.arguments["hooks"].ranges) for each in launched
            if each.arguments.arguments["hooks"].prologue is not None
            and (not gathered or each.arguments.arguments.get("gather") is not None)}


@INTERPRETS
def test_sixteen_streams_summed_into_a_product_hold_check_1():
    """No cap on the ranges: sixteen streams summed into a dense product, on whichever route an sm90's
    selector takes, its value and gradients on par with the streams split and summed (check 1)."""
    _held_with_gradients(16, None, None)


def test_eight_ranges_summed_each_read_at_its_first_use_hold_three_tiles():
    """`programs.held_bytes` of a prologue's tiles with its side tiles read at their first
    use (`delayed`): eight ranges summed hold three tiles at once (the sum so far, the next range and its
    widened value), where read from the start all eight are held beside the first one widened; a prologue
    returning a side tile as it is (one range of two) holds that one, loaded as its output is read."""
    tiles = (jax.ShapeDtypeStruct((64, 128), jnp.bfloat16),) * 8
    jaxpr = jax.make_jaxpr(stream_sum)(*tiles).jaxpr

    def tiled(var):
        return int(var.aval.shape == tiles[0].shape)

    late = held_bytes(jaxpr, jaxpr.eqns, delayed=jaxpr.invars[1:], weight=tiled)
    assert (late, held_bytes(jaxpr, jaxpr.eqns, weight=tiled)) == (3, 9)
    direct = jax.make_jaxpr(lambda first, side: side)(*tiles[:2]).jaxpr
    assert held_bytes(direct, direct.eqns, delayed=direct.invars[1:], weight=tiled) == 1


