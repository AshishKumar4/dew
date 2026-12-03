"""Dew's algebraic rewrite of a program (`dew.algebra`, docs/design/algebra.md): a jaxpr held as an e-graph,
its rules applied, and the cheapest form under the cost model extracted, which computes the program's values.
The rewritten programs are held to the accuracy gate against the unrewritten ones (check 1), every rule to its
own left side, and the rewrite to one output for one input in any process."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew import algebra
from dew.nn.kernels.templates import report

SOURCE = Path(__file__).resolve().parents[1] / "src"


def rows(seed: int, *shapes) -> tuple[jax.Array, ...]:
    """Rows of `shapes` drawn from `seed`, in float32."""
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in shapes)


def traces_cheaper(traced, *operands) -> bool:
    """Whether tracing `traced` splices a form the model prices cheaper than the region as traced (the
    rewrite report's `spliced` and `before`/`after`): what a rewrite is, read from the pass's own record, not
    from the operations the rewritten program happens to hold."""
    with report.refusals():
        jax.make_jaxpr(traced)(*operands)
        return any(made.spliced and made.after < made.before for made in report.rewrites())


def cheaper_spliced(program, *operands) -> bool:
    """Whether tracing `program` rewritten splices a cheaper form (`traces_cheaper`)."""
    return traces_cheaper(algebra.rewritten(program), *operands)


def count_above(x, a):
    return jnp.sum((x > a).astype(x.dtype), axis=-1)


def two_sums(x, y, a):
    """Two exact floating counts of different masks, a legal single-pass reduction."""
    return count_above(x, a) + count_above(y, a)


def test_each_rule_holds_its_right_side_to_its_left_side():
    """Every registered rule's right side is on par with its left side against the float64 truth (check 1),
    over drawn and adversarial operands, as its set states its instances (`algebra.rules.instances`)."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        assert_as_exact(jax.jit(right), jax.jit(left), draw, name, seeds=16)


def test_each_rule_holds_its_rounding_class_on_its_adversarial_families():
    """Each registered rule on its adversarial families (`rules.Drawn.adversarial`: rows of zero, one
    element a row, cancelling and near-equal operands), by its set's rounding class (docs/design/algebra.md
    §3): an `exact` or `bounded` rule's right side is on par with its left against the float64 truth
    (check 1) on every one; a `reorders` rule's is finite wherever its left side is and exactly zero wherever
    its left side is."""
    for name, (left, right, draw) in algebra.rules.instances().items():
        rounding = algebra.rules.qualified()[name.split(": ", 1)[0]].rounding
        written, made = jax.jit(left), jax.jit(right)
        for family, drawn in draw.adversarial().items():
            if rounding != "reorders":
                assert_as_exact(made, written, drawn, f"{name}, {family}", seeds=16)
                continue
            for seed in range(4):
                operands = drawn(seed)
                reference, value = np.asarray(written(*operands)), np.asarray(made(*operands))
                assert np.isfinite(value[np.isfinite(reference)]).all(), (name, family, seed)
                assert not value[reference == 0].any(), (name, family, seed)


def test_each_rewrites_right_side_holds_check_2():
    """Each registered rewrite's right side (`rules.instances`), run one operation at a time, holds every
    element within its operation's certified contract (check 2, tests/certified.py; docs/design/algebra.md
    §3: at each rule's site), on the first rows of its own draws."""
    from certified import assert_certified

    for name, (_, right, draw) in algebra.rules.instances().items():
        def rows(seed, draw=draw):
            return tuple(operand[:8] if operand.ndim else operand for operand in draw(seed))
        assert_certified(right, rows, name, seeds=2)


LARGEST = float(np.finfo(np.float32).max)


def filled(*given):
    """Float32 operands, each a shape and its fill or its rows."""
    return tuple(jnp.full(shape, value, jnp.float32) if np.ndim(value) == 0
                 else jnp.broadcast_to(jnp.asarray(value, jnp.float32), shape) for shape, value in given)


"""Programs a reordering rule rewrites whose rewritten intermediate would pass float32's largest where the
program's never does, each with its operands (a, x, y)."""


"""A fresh process lowering a rewritten program whose windows the engine saturates, extracts and splices:
two sums of a shared bounded factor, and two scaled contractions of one right operand."""


"""Complex values whose parts a rewrite that is no identity changes: negative zeros and infinities."""


