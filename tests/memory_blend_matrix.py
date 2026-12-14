"""The memory blend's check-1 matrix, one of the kernel families': a cross-pass memory's lanes mixed by each
token's Sinkhorn-normalized matrix and blended toward the pass's total at the lanes' rates
(`norm_swiglu.memory_blend`), forward and backward through the kernel on par with XLA's arithmetic from
float64, at a narrow width and a 2048-wide stream's.

The kernel under test is the Pallas one, named where the cells run it (its selector,
`norm_swiglu.MEMORY_BLEND`, takes XLA's arithmetic until a receipt measures it): the cells' `CHOICES` are
`memory_blend`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import generation, norm_swiglu, selection

LANES, ROWS = 4, (2, 37)
"""A memory's lanes and a call's rows: a step's batch and a ragged count of its tokens."""
CHOICES = frozenset({"memory_blend"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run
`memory_blend` `pallas` and every choice outside `CHOICES` at XLA."""
KERNELS = {"memory_blend": frozenset({"pallas"})}
"""The kernels under test of each choice the cells run: the memory blend's kernel."""


def portable(lanes, mixing, rate, total):
    """The blend as XLA computes it: the lanes mixed by the matrix, each blended toward the total at its rate,
    rounded once to the lanes' dtype."""
    mixed = jnp.einsum('...ij,j...d->i...d', mixing, lanes)
    beta = jnp.moveaxis(rate, -1, 0)[..., None]
    return ((1 - beta) * mixed + beta * total[None]).astype(lanes.dtype)


def _entry(kernel: str):
    """The blend as its caller takes it, its selector asked (`norm_swiglu.blend_kernel`), `kernel` named."""
    def call(lanes, mixing, rate, total):
        with generation.chosen(memory_blend=kernel):
            if norm_swiglu.blend_kernel("auto", lanes, mixing, rate, total) == "pallas":
                return norm_swiglu.memory_blend(lanes, mixing, rate, total, portable)
            return portable(lanes, mixing, rate, total)
    return call


def _specs(case: dict[str, str]) -> tuple:
    """`case`'s operands and the output's cotangent, abstract: lanes and a total of its dtype, an fp32 matrix
    and fp32 rates."""
    dtype, width = jnp.dtype(case["dtype"]), int(case["width"])
    lanes = jax.ShapeDtypeStruct((LANES, *ROWS, width), dtype)
    return (lanes, jax.ShapeDtypeStruct((*ROWS, LANES, LANES), jnp.float32),
            jax.ShapeDtypeStruct((*ROWS, LANES), jnp.float32), jax.ShapeDtypeStruct((*ROWS, width), dtype),
            lanes)


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case`, as its family's covering asks: the blend traced for its shapes as its
    generation, the kernel named, reports the kernel for `memory_blend` (a refusal, a call it does not
    serve)."""
    try:
        routes = traced_routes(case["generation"], with_gradients(_entry("pallas")), *_specs(case))
    except selection.KernelRefused:
        return False
    return {route.kernel for route in routes if route.choice == "memory_blend"} == {"pallas"}


CASES = (
    ('sm90', 'bfloat16', '64'),
    ('sm90', 'bfloat16', '2048'),
    ('sm90', 'float32', '64'),
    ('sm90', 'float32', '2048'),
    ('sm80', 'bfloat16', '64'),
    ('sm80', 'bfloat16', '2048'),
    ('sm80', 'float32', '64'),
    ('sm80', 'float32', '2048'),
)
"""The cells' cases, each its axis values in `AXES`' order: every combination the route serves."""


@matrix_cell("memory_blend", CASES)
def a_memory_blend_is_on_par(case: tuple[str, ...]) -> None:
    """The blend of `case` on its GPU through the kernel, forward and backward, on par with XLA's arithmetic
    (check 1) from float64 truth. The routes it records run `memory_blend` `pallas` and every other choice
    at XLA."""
    combination = dict(zip(AXES["memory_blend"], case, strict=True))
    specs = _specs(combination)

    def draw(seed):
        rng = np.random.default_rng(seed)
        lanes, logits, rate, total, cotangent = (rng.normal(size=spec.shape) for spec in specs)
        mixing = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
        rate = 1 / (1 + np.exp(-rate))
        return tuple(value.astype(spec.dtype) for value, spec in
                     zip((lanes, mixing, rate, total, cotangent), specs, strict=True))

    def truth(*operands):
        with jax.default_device(jax.devices("cpu")[0]):
            return with_gradients(portable)(*operands)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(with_gradients(_entry("pallas"))), jax.jit(with_gradients(_entry("xla"))),
                        draw, "-".join(case), seeds=32, truth_fn=truth)
    ran_alone(routes, ("memory_blend", "pallas"), CHOICES)
