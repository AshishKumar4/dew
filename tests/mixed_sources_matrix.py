"""The mixed sources' check-1 matrix, one of the kernel families': a depth read's sources scored and weighed
in one pass over them (`mixed_sources.mixed_sources`), an anchored read's departure and a mixture's, forward
and backward through Rime's launch on par with XLA's arithmetic from float64, its sources in bfloat16 and
float32.

The kernel under test is Rime's launch (`rime.mixed_sources`), named where the cells run it: the cells'
`CHOICES` are `mixed_sources`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import generation, mixed_sources, selection

SOURCES, TABLE_ROWS, LEAD, WIDTH = 3, 2, (2, 9), 256
"""A read's sources, its table rows (queries), its sources' leading axes (a batch's rows and a ragged count of
its tokens) and its width: two column tiles of a warpgroup's 128 threads."""
CHOICES = frozenset({"mixed_sources"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run
`mixed_sources` `rime` and every choice outside `CHOICES` at XLA."""
KERNELS = {"mixed_sources": frozenset({"rime"})}
"""The kernels under test of each choice the cells run: the mixed read's launch."""


def _entry(kind: str, kernel: str):
    """The read as its caller takes it, its kernel named: its sources, a batch row's row weights, its queries,
    starts and identity table, and an anchored read's bias."""
    def call(sources, at, queries, starts, known, *bias):
        with generation.chosen(mixed_sources=kernel):
            return mixed_sources.mixed_sources(tuple(sources), at, queries, kind=kind, starts=starts,
                                               bias=bias[0] if bias else None, known=known, norm_eps=1e-6,
                                               scaled=True)
    return call


def _specs(case: dict[str, str]) -> tuple:
    """`case`'s operands and the departure's cotangent, abstract: sources of its dtype, fp32 tables (an
    anchored read's bias a row a source), an fp32 departure."""
    dtype, f32 = jnp.dtype(case["dtype"]), jnp.float32
    bias = ((jax.ShapeDtypeStruct((TABLE_ROWS, SOURCES, WIDTH), f32),) if case["kind"] == "anchored" else ())
    return ((jax.ShapeDtypeStruct((*LEAD, WIDTH), dtype),) * SOURCES,
            jax.ShapeDtypeStruct((LEAD[0], 1, TABLE_ROWS), f32),
            jax.ShapeDtypeStruct((TABLE_ROWS, WIDTH), f32), jax.ShapeDtypeStruct((SOURCES,), f32),
            jax.ShapeDtypeStruct((TABLE_ROWS, SOURCES), f32), *bias,
            (jax.ShapeDtypeStruct((*LEAD, WIDTH), f32),))


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case`, as its family's covering asks: the read traced for its shapes as its
    generation, the kernel named, reports the kernel for `mixed_sources` (a refusal, a call it does not
    serve)."""
    try:
        routes = traced_routes(case["generation"], with_gradients(_entry(case["kind"], "rime")),
                               *_specs(case))
    except selection.KernelRefused:
        return False
    return {route.kernel for route in routes if route.choice == "mixed_sources"} == {"rime"}


CASES = (
    ('sm90', 'bfloat16', 'anchored'),
    ('sm90', 'float32', 'mixture'),
    ('sm80', 'bfloat16', 'mixture'),
    ('sm80', 'float32', 'anchored'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(the matrices' covering of the family, regenerated where the axes or the route's support change)."""


@matrix_cell("mixed_sources", CASES)
def a_mixed_read_is_on_par(case: tuple[str, ...]) -> None:
    """The read of `case` on its GPU through the launch, forward and backward, on par with XLA's arithmetic
    (check 1) from float64 truth. The routes it records run `mixed_sources` `rime` and every other choice
    at XLA."""
    combination = dict(zip(AXES["mixed_sources"], case, strict=True))
    specs = _specs(combination)

    def draw(seed):
        rng = np.random.default_rng(seed)
        # Shares far from their neighbours' rounding: small queries and bias, row weights in (0, 1).
        drawn = jax.tree.map(lambda spec: rng.normal(size=spec.shape).astype(spec.dtype), specs)
        sources, at, queries, starts, known, *rest = drawn
        at, starts = (rng.uniform(size=np.shape(each)).astype(np.float32) for each in (at, starts))
        return (sources, at, queries * 0.1, starts, known, *(each * 0.1 for each in rest[:-1]), rest[-1])

    def truth(*operands):
        with jax.default_device(jax.devices("cpu")[0]):
            return with_gradients(_entry(combination["kind"], "xla"))(*operands)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_entry(combination["kind"], "rime"))),
                        jax.jit(with_gradients(_entry(combination["kind"], "xla"))), draw, "-".join(case),
                        seeds=32, truth_fn=truth)
    ran_alone(routes, ("mixed_sources", "rime"), CHOICES)
