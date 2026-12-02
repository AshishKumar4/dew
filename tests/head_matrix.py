"""The vocabulary head's check-1 matrix (tests/kernel_matrix.py): a decode step's or a serving slot's fp32
states over a tied bf16 embedding through the head's route (`precision.head_product`, its selector
`head_product.HEAD`, row 14390), its launch reading the table as stored on par with XLA's widened fp32
product, its logits and both cotangents, from the same product in float64.

The kernel under test is the head's launch, named where the cells run it (no receipt yet qualifies it, so its
selector takes it by name alone): the cells' `CHOICES` are `head`.

What the route serves is read from the head's own selector: the product traced for its shapes as the case's
generation with the launch named, the route its choice reports the launch.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import pinned
from gpu_flow import cell
from jax.sharding import Mesh
from kernel_matrix import AXES
from reference_error import assert_as_exact

from dew.nn import precision
from dew.nn.kernels import generation

VOCAB, DEPTH = 4096, 1024
"""The head's vocabulary and its states' depth."""
SEEDS = 8
CHOICES = frozenset({"head"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run `head`
`pallas` and every choice outside `CHOICES` at XLA."""
KERNELS = {"head": frozenset({"pallas"})}
"""The kernels under test of each choice the cells run: the head's launch over its bf16 table."""


def _subscripts(case: dict[str, str]) -> str:
    return "...d,vd->...v" if case["layout"] == "vocab-major" else "...d,dv->...v"


def _shapes(case: dict[str, str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    rows = int(case["rows"])
    return (rows, DEPTH), ((VOCAB, DEPTH) if case["layout"] == "vocab-major" else (DEPTH, VOCAB))


def _head(case: dict[str, str], kernel: str):
    """The head's logits and the states' and table's cotangents under a drawn weighting, `head` named
    `kernel`: one `jax.vjp` of the route, so the logits it reports are the ones it differentiates."""
    subscripts = _subscripts(case)

    def logits_of(states, table):
        return precision.head_product(subscripts, states, table, jax.lax.Precision.HIGHEST)

    def head(states, table, weights):
        with generation.chosen(head=kernel):
            logits, pullback = jax.vjp(logits_of, states, table)
        return logits, pullback(weights)
    return head


def _truth(case: dict[str, str]):
    """The same product and cotangents in float64, the table's bf16 values widened."""
    subscripts = _subscripts(case)

    def truth(states, table, weights):
        def logits(states, table):
            return jnp.einsum(subscripts, states, table, precision=jax.lax.Precision.HIGHEST)

        wide = (jnp.asarray(states, jnp.float64), jnp.asarray(table, jnp.float64))
        return logits(*wide), jax.grad(lambda s, t: jnp.sum(logits(s, t) * weights), argnums=(0, 1))(*wide)
    return truth


def _drawn(case: dict[str, str]):
    """A seed's fp32 states, bf16 table and the logits' weighting: host NumPy arrays, so a GPU tier's prepare
    computes on no device."""
    states_shape, table_shape = _shapes(case)

    def draw(seed):
        rng = np.random.default_rng(14390 + seed)
        states = rng.standard_normal(states_shape).astype(np.float32)
        table = (rng.standard_normal(table_shape) / np.sqrt(DEPTH)).astype(jnp.bfloat16)
        weights = rng.standard_normal((states_shape[0], VOCAB)).astype(np.float32)
        return states, table, weights
    return draw


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its head traced for its shapes as its
    generation within an abstract mesh of one of its devices, the launch named, reports `pallas` for
    `head`."""
    states_shape, table_shape = _shapes(case)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), case["generation"])
    with (generation.assumed(case["generation"]), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(head="pallas"), generation.routes() as routes):
        def head(states, table):
            return precision.head_product(_subscripts(case), states, table, jax.lax.Precision.HIGHEST)

        jax.eval_shape(head, jax.ShapeDtypeStruct(states_shape, jnp.float32),
                       jax.ShapeDtypeStruct(table_shape, jnp.bfloat16))
    return [route.kernel for route in routes if route.choice == "head"] == ["pallas"]


CASES = (
    ('sm90', '1', 'vocab-major'),
    ('sm90', '8', 'depth-major'),
    ('sm90', '32', 'vocab-major'),
    ('sm80', '1', 'depth-major'),
    ('sm80', '8', 'vocab-major'),
    ('sm80', '32', 'depth-major'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("head")`, regenerated where the axes or the route's support change)."""


@cell("head", covers=lambda case: dict(zip(AXES["head"], case, strict=True)))
@pytest.mark.parametrize("case", [pytest.param(case, marks=pinned(case[0])) for case in CASES], ids="-".join)
def a_heads_logits_are_on_par(case: tuple[str, ...]) -> None:
    """The head of `case` on its GPU with its launch on par with XLA's widened fp32 product (check 1): its
    logits and the states' and the table's cotangents, from the same product in float64. Each arm's routes
    run `head` as it names it, and every other choice at XLA."""
    combination = dict(zip(AXES["head"], case, strict=True))
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_head(combination, "pallas")), jax.jit(_head(combination, "xla")),
                        _drawn(combination), "-".join(case), seeds=SEEDS, truth_fn=_truth(combination))
    # Each arm's head ran the kernel it named (`Route.forced`), the launch's `pallas` and the reference's
    # `xla`, and every other choice XLA.
    head = {(found.forced, found.kernel) for found in routes if found.choice == "head"}
    unnamed = sorted({(found.choice, found.kernel) for found in routes
                      if found.choice not in CHOICES and found.kernel != "xla"})
    assert head == {("pallas", "pallas"), ("xla", "xla")} and not unnamed, (sorted(head), unnamed)
