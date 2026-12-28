"""The Sinkhorn kernel's check-1 matrix, one of the kernel families': a hyper-connection's or a cross-pass
memory's mixing matrices, each `[H, H]` row's softmax normalized by Sinkhorn's alternating sums
(`norm_swiglu.softmax_sinkhorn`), forward and backward through the kernel on par with XLA's loop from float64.

The kernel under test is Rime's launch (`rime.sinkhorn`), named where the cells run it (its selector,
`norm_swiglu.SINKHORN`, takes it wherever its planner does): the cells' `CHOICES` are `sinkhorn`.

What the route serves is read from the selector itself: the normalization traced for its shapes as the case's
generation with the kernel named, the route its choice reports the kernel.
"""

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
"""A hyper-connection site past eight streams on an H100, nine at twenty alternations
(`HyperConnections(hc_mult=9, hc_sinkhorn_iters=20)`, rows 19446 and 19725), whose comb its selector's own
pick takes to Rime's launches (`a_wide_sites_comb_runs_rimes_launches_on_par`)."""


def portable(logits):
    """The normalization as XLA computes it: the softmax plus `EPS`, then Sinkhorn's sums."""
    return sinkhorn(jax.nn.softmax(logits) + EPS, iters=ITERS, eps=EPS)


def _entry(kernel: str):
    """The normalization as its caller takes it, its selector asked (`norm_swiglu.sinkhorn_kernel`), `kernel`
    named."""
    def call(logits):
        with generation.chosen(sinkhorn=kernel):
            if norm_swiglu.sinkhorn_kernel("auto", logits, ITERS, EPS) == "rime":
                return norm_swiglu.softmax_sinkhorn(logits, ITERS, EPS, portable)
            return portable(logits)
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


def a_wide_sites_comb_runs_rimes_launches_on_par() -> None:
    """`WIDE`'s hyper-connection site's comb on its H100 through the public call (`HyperConnection.comb`, its
    production axes), nothing named: its compiled program runs Rime's Sinkhorn forward and backward as native
    launches, and both are on par with the comb under XLA's loop (check 1) from float64 truth."""
    from kernel_compile import native_kernels

    from dew.nn.hyper_connections import HyperConnection, HyperConnections
    from dew.nn.kernels import assembled

    generation_name, streams, iters = WIDE
    site = HyperConnection(HyperConnections(hc_mult=streams, hc_sinkhorn_iters=iters), emb_features=64)
    shape = (*LEAD, streams, streams)

    def comb(logits):
        return site.apply({}, logits, method=HyperConnection.comb)

    def named(kernel):
        def run(*operands):
            with generation.chosen(sinkhorn=kernel):
                return with_gradients(comb)(*operands)
        return run

    def draw(seed):
        rng = np.random.default_rng(19446 + seed)
        return (2.0 * rng.normal(size=shape)).astype(np.float32), rng.normal(size=shape).astype(np.float32)

    def truth(logits, cotangent):
        with jax.default_device(jax.devices("cpu")[0]):
            return named("xla")(logits, cotangent)

    own = jax.jit(with_gradients(comb))
    # Its compiled program runs Rime's Sinkhorn forward and backward as native launches, neither inlined as
    # XLA's loop.
    native = native_kernels(assembled.binaries(own.lower(*draw(0)).compile()))
    assert {"rime_rows_sinkhorn_fwd", "rime_rows_sinkhorn_bwd"} <= native, native
    with generation.routes() as routes:
        assert_as_exact(own, jax.jit(named("xla")), draw, f"{generation_name}: {streams} streams, {iters} "
                        "alternations", seeds=32, truth_fn=truth)
    ran_alone(routes, ("sinkhorn", "rime"), CHOICES)
