"""Chunked central moments hold their derivative laws at every float32 exponent edge."""

import jax.numpy as jnp
import pytest
from contract_support import EDGES, ORDER_SETS, assert_contract, normal_draw

from dew.algebra import moments
from dew.nn.derivatives import Realization, Statement, bind

# Give each first order a task of its own. Keep reverse-over-reverse split at the placement boundary.
_ORDERS = (
    *(pytest.param((order,), "both", id=order) for order in ORDER_SETS["first orders"]),
    *(pytest.param(orders, "both", id=name) for name, orders in ORDER_SETS.items()
      if name not in ("first orders", "grad of grad")),
    pytest.param(("grad of grad",), "local", marks=pytest.mark.fresh_process, id="grad of grad-local"),
    pytest.param(("grad of grad",), "mesh", marks=pytest.mark.fresh_process, id="grad of grad-mesh"),
)


def _weighted(x, w):
    return moments.chunked_moments(x, w, tile=4, mode="walk")


def _covariance(x, y, w):
    return moments.chunked_covariance(x, y, w, tile=4, mode="merge")


def _weights(weights, scale):
    return ((jnp.abs(weights) + 0.25) * scale).at[:, 0].set(0.0)


_SECOND = frozenset({"jvp of grad", "jvp of grad, nested jit", "jvp of grad, remat", "jvp of grad, scanned",
                     "grad of grad-mesh"})
"""The weighted walk's orders whose program, both gradients' leaves at once, peaked at 6.9 to 9.1 GiB of a
CI container's 10 (armada at main 448d44837, alone in a fresh process; Train 1357's OOM kill at 10.0 GiB):
each runs a leaf at a time (`result_leaf`), its program the leaf's own."""


@pytest.mark.parametrize(("orders", "placement"),
                         [case for case in _ORDERS
                          if case.id != "grad of grad-local" and case.id not in _SECOND])
def test_the_weighted_moments_walk_holds_every_order(orders, placement):
    _weighted_contract(orders, placement, EDGES)


def _value_gradient(result):
    value, _ = result
    return value


def _weighted_contract(orders, placement, edges, *, result_leaf=None):
    x, _, w = normal_draw(9045, (2, 8), (2, 8), (2, 8))
    dx, _, dw = normal_draw(9046, (2, 8), (2, 8), (2, 8))
    c_mean, _, c_var = normal_draw(9047, (2,), (2,), (2,))
    for edge, scale in edges.items():
        assert_contract(_weighted, (x * scale, _weights(w, scale)), (dx * scale, dw * scale), (c_mean, c_var),
                        f"chunked moments {edge}", plain_fn=moments.weighted_moments,
                        truth_fn=moments.weighted_moments, taking=orders, placement=placement,
                        result_leaf=result_leaf)


@pytest.mark.parametrize(("orders", "placement"), _ORDERS)
def test_the_covariance_merge_holds_every_order(orders, placement):
    x, y, w = normal_draw(9045, (2, 8), (2, 8), (2, 8))
    dx, dy, dw = normal_draw(9046, (2, 8), (2, 8), (2, 8))
    c_mx, c_my, c_cov = normal_draw(9047, (2,), (2,), (2,))
    for edge, scale in EDGES.items():
        assert_contract(_covariance, (x * scale, y * scale, _weights(w, scale)),
                        (dx * scale, dy * scale, dw * scale), (c_mx, c_my, c_cov),
                        f"chunked covariance {edge}", plain_fn=moments.weighted_covariance,
                        truth_fn=moments.weighted_covariance,
                        taking=orders, placement=placement)


def _weighted_mean(x, w):
    """`x`'s mean under one weight `w` for every entry, broadcast over them."""
    return moments.weighted_moments(x, jnp.broadcast_to(w, x.shape))[0]


_LAUNCHED_MEAN = bind(Statement("test_a_launch_of_a_weighted_mean_holds_every_order", meaning=_weighted_mean),
                      Realization(_weighted_mean, launch=True))
"""The weighted mean as a launch bound by its meaning (`derivatives.bind`'s launch arm): its value and every
derivative XLA's of the meaning, a walk of weighted moments under its law (`dew.algebra.forms.WalkLaw`)."""


def test_a_launch_of_a_weighted_mean_holds_every_order():
    """A launch whose meaning walks the weighted moments of a vector under one weight broadcast over it: its
    reverse sums the weight's cotangent over the vector, so its pullback is widened
    (`widening.wide_pullback`) and the walk's span bound again with its classification alone, a plain
    protected span, its law stated of the operands it was bound over (row 15982: the law's kind rebuilt bare
    raised). Every order, at each edge, finite where the meaning's own derivatives are."""
    x, dx = normal_draw(15982, (8,), (8,))
    for edge, scale in EDGES.items():
        assert_contract(_LAUNCHED_MEAN, (x * scale, jnp.float32(0.75)), (dx * scale, jnp.float32(0.5)),
                        jnp.float32(1.5), f"a launched weighted mean {edge}", plain_fn=_weighted_mean)
