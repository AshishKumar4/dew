"""The Sinkhorn kernel's check-1 matrix, one of the kernel families': a hyper-connection's or a cross-pass
memory's mixing matrices, each `[H, H]` row's softmax normalized by Sinkhorn's alternating sums
(`norm_swiglu.softmax_sinkhorn`), forward and backward through the kernel on par with XLA's loop from float64.

The kernel under test is Rime's launch (`rime.sinkhorn`), named where the cells run it (its selector,
`norm_swiglu.SINKHORN`, takes it wherever its planner does): the cells' `CHOICES` are `sinkhorn`.

What the route serves is read from the selector itself: the normalization traced for its shapes as the case's
generation with the kernel named, the route its choice reports the kernel.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew.nn.hyper_connections import sinkhorn
from dew.nn.kernels import generation, norm_swiglu, selection

LEAD = (3, 257)
"""A call's leading axes, its matrices: a step's batch and tokens, a ragged count of them."""
ITERS, EPS = 10, 1e-6
"""The normalization's alternations and its sums' epsilon, a hyper-connection's and a memory's."""
CHOICES = frozenset({"sinkhorn"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run
`sinkhorn` `rime` and every choice outside `CHOICES` at XLA."""
KERNELS = {"sinkhorn": frozenset({"rime"})}
"""The kernels under test of each choice the cells run: Rime's Sinkhorn launch."""
WIDE = ("sm90", 9, 20)
"""A hyper-connection's mixing past eight streams on an H100, nine at twenty alternations
(`HyperConnections(hc_mult=9, hc_sinkhorn_iters=20)`, rows 19446 and 19725), which its selector's own pick
takes to Rime's launch (`a_wide_mixings_own_pick_is_on_par`)."""


def portable(logits, iters: int = ITERS):
    """The normalization as XLA computes it: the softmax plus `EPS`, then Sinkhorn's sums."""
    return sinkhorn(jax.nn.softmax(logits) + EPS, iters=iters, eps=EPS)


@functools.cache
def _portable_at(iters: int):
    """`portable` at `iters` alternations, one function a count, the launch's meaning."""
    return portable if iters == ITERS else functools.partial(portable, iters=iters)


def _entry(kernel: str | None, iters: int = ITERS):
    """The normalization as its caller takes it, its selector asked (`norm_swiglu.sinkhorn_kernel`), `kernel`
    named, or the selector's own pick where None."""
    meaning = _portable_at(iters)

    def call(logits):
        with generation.chosen(**({} if kernel is None else {"sinkhorn": kernel})):
            if norm_swiglu.sinkhorn_kernel("auto", logits, iters, EPS) == "rime":
                return norm_swiglu.softmax_sinkhorn(logits, iters, EPS, meaning)
            return meaning(logits)
    return call


def _shape(case: dict[str, str]) -> tuple[int, ...]:
    size = int(case["size"])
    return (*LEAD, size, size)


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case`, as its family's covering asks: the normalization traced for its
    shapes as its generation, the kernel named, reports the kernel for `sinkhorn` (a refusal, a call it does
    not serve)."""
    spec = jax.ShapeDtypeStruct(_shape(case), jnp.dtype(case["dtype"]))
    try:
        routes = traced_routes(case["generation"], with_gradients(_entry("rime")), spec, spec)
    except selection.KernelRefused:
        return False
    return {route.kernel for route in routes if route.choice == "sinkhorn"} == {"rime"}


CASES = (
    ('sm90', 'float32', '4'),
    ('sm90', 'float32', '5'),
    ('sm90', 'bfloat16', '4'),
    ('sm90', 'bfloat16', '5'),
    ('sm80', 'float32', '4'),
    ('sm80', 'float32', '5'),
    ('sm80', 'bfloat16', '4'),
    ('sm80', 'bfloat16', '5'),
)
"""Each supported Rime launch, with its axis values in `AXES` order."""


@matrix_cell("sinkhorn", CASES)
def a_sinkhorn_normalized_softmax_is_on_par(case: tuple[str, ...]) -> None:
    """The normalization of `case` on its GPU through the kernel, forward and backward, on par with XLA's loop
    (check 1) from float64 truth. The routes it records run `sinkhorn` `rime` and every other choice at
    XLA."""
    combination = dict(zip(AXES["sinkhorn"], case, strict=True))
    shape, dtype = _shape(combination), jnp.dtype(combination["dtype"])

    def draw(seed):
        rng = np.random.default_rng(16710 + seed)
        return (2.0 * rng.normal(size=shape)).astype(dtype), rng.normal(size=shape).astype(dtype)

    def truth(logits, cotangent):
        with jax.default_device(jax.devices("cpu")[0]):
            return with_gradients(portable)(logits, cotangent)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_entry("rime"))), jax.jit(with_gradients(_entry("xla"))),
                        draw, "-".join(case), seeds=32, truth_fn=truth)
    ran_alone(routes, ("sinkhorn", "rime"), CHOICES)


def a_wide_mixings_own_pick_is_on_par() -> None:
    """A mixing of `WIDE`'s streams and alternations on its H100, no kernel named: the selector's own pick is
    Rime's launch, and its forward and backward are on par with XLA's loop (check 1) from float64 truth."""
    generation_name, size, iters = WIDE
    shape = (*LEAD, size, size)

    def draw(seed):
        rng = np.random.default_rng(19446 + seed)
        return (2.0 * rng.normal(size=shape)).astype(np.float32), rng.normal(size=shape).astype(np.float32)

    def truth(logits, cotangent):
        with jax.default_device(jax.devices("cpu")[0]):
            return with_gradients(_portable_at(iters))(logits, cotangent)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_entry(None, iters))),
                        jax.jit(with_gradients(_entry("xla", iters))), draw,
                        f"{generation_name}: {size} streams, {iters} alternations", seeds=32, truth_fn=truth)
    ran_alone(routes, ("sinkhorn", "rime"), CHOICES)
