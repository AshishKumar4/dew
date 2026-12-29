"""Error-aware extraction (`tools.algebra.error.choose`, docs/design/algebra.md §1.5): the candidate forms the
e-graph proposes, each admitted by the accuracy gate (check 1, `assert_as_exact`, the one owner of the
policy), and the cheapest admitted chosen: the log-sum-exp fold, `log1p` and `expm1` where the form as
written loses digits."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew import _cache, algebra
from dew.parity import GateFailure
from tools.algebra.error import choose

SHAPE = (8, 16)


def softmax_with_lse(s, m, t):
    """A softmax's probabilities through its saved log-sum-exp, the logits large: `m + log t` rounds into a
    value of the logits' size (a derived attention backward's `exp(s - lse)`)."""
    return jnp.exp(s - (m + jnp.log(t)))


def logits(seed):
    """Logits near a thousand with their rows' maximum and a total of a hundred terms or fewer."""
    rng = np.random.default_rng(seed)
    m = np.full(SHAPE, 1000.0, np.float32)
    s = (m - rng.uniform(0.0, 8.0, SHAPE)).astype(np.float32)
    t = rng.uniform(1.0, 100.0, SHAPE).astype(np.float32)
    return jnp.asarray(s), jnp.asarray(m), jnp.asarray(t)


def small(seed):
    """Values a millionth in size, whose digits `1 + x` rounds away."""
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.uniform(1e-7, 1e-5, SHAPE).astype(np.float32)),)


OPERANDS = (jax.ShapeDtypeStruct(SHAPE, jnp.float32),)


def gate(function, draw, seeds: int = 8):
    """The gate a candidate is admitted by (`choose`'s `admits`): whether it is as exact as a reference from
    `function`'s float64 truth over `draw`'s seeds (check 1)."""
    def admits(candidate, reference) -> bool:
        try:
            assert_as_exact(jax.jit(candidate), jax.jit(reference), draw, "a candidate form", seeds=seeds,
                            truth_fn=function)
        except GateFailure:
            return False
        return True

    return admits


def test_the_accurate_policy_takes_the_log_sum_exp_fold_whose_error_its_written_form_misses():
    """The accurate softmax uses `exp(s - m) / t` without a logarithm,
    under default numerics the cheapest admitted candidate."""
    admits = gate(softmax_with_lse, logits)
    accurate = choose(softmax_with_lse, OPERANDS * 3, accurate=True, saturation=algebra.SATURATION,
                      admits=admits)
    assert not admits(softmax_with_lse, accurate.chosen.function)
    default = choose(softmax_with_lse, OPERANDS * 3, accurate=False, saturation=algebra.SATURATION,
                     admits=admits)
    admitted = [candidate for candidate in default.candidates
                if candidate.name == "as written" or admits(candidate.function, softmax_with_lse)]
    assert default.chosen.seconds == min(candidate.seconds for candidate in admitted)


def test_a_contractions_normalization_moves_to_its_cheaper_side_where_its_error_holds():
    """A causal attention backward's dV, queries first: the unnormalized probabilities, normalized by each
    query's total along the contraction, take the totals to the narrower cotangent, on par with the form as
    written and priced below it."""
    keys, width = 256, 64

    def normalized(exponentials, totals, cotangent):
        return jnp.dot(exponentials / totals[None, :], cotangent, precision=jax.lax.Precision.HIGHEST)

    def causal(seed):
        rng = np.random.default_rng(seed)
        logits = np.where(np.tri(keys, dtype=bool), rng.standard_normal((keys, keys)) * 8.0, -np.inf)
        exponentials = np.exp(logits - logits.max(-1, keepdims=True))
        return tuple(jnp.asarray(value, jnp.float32) for value in (
            exponentials.T, exponentials.sum(-1), rng.standard_normal((keys, width))))

    operands = tuple(jax.ShapeDtypeStruct(shape, jnp.float32)
                     for shape in ((keys, keys), (keys,), (keys, width)))
    admits = gate(normalized, causal)
    choice = choose(normalized, operands, accurate=False, saturation=algebra.SATURATION, admits=admits)
    (written,) = [candidate for candidate in choice.candidates if candidate.name == "as written"]
    assert choice.chosen.seconds < written.seconds
    assert admits(choice.chosen.function, normalized)


@pytest.mark.parametrize("target", [None, "v5e"], ids=["here", "a TPU"])
@pytest.mark.parametrize("function", [lambda x: jnp.log(1.0 + x), lambda x: jnp.exp(x) - 1.0],
                         ids=["log of one plus", "exp minus one"])
def test_a_small_values_digits_are_kept_by_its_stable_form(function, target):
    """`log(1 + x)` and `exp(x) - 1` of a millionth take their stable forms under the accurate policy, priced
    here or for a TPU."""
    admits = gate(function, small)
    with _cache.ALGEBRA(dataclasses.replace(_cache.ALGEBRA.value, target=target)):
        choice = choose(function, OPERANDS, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert not admits(function, choice.chosen.function)


def test_a_form_an_equation_outside_the_language_reads_is_the_one_its_candidate_computes():
    """`log(1 + x)` read by a strided slice is priced and computed in its stable form."""
    def sliced(x):
        return jnp.log(1.0 + x)[:, ::2]

    admits = gate(sliced, small)
    choice = choose(sliced, OPERANDS, accurate=True, saturation=algebra.SATURATION, admits=admits)
    assert not admits(sliced, choice.chosen.function)


def test_a_reciprocal_chain_past_the_views_degree_is_never_written_dividing_past_it():
    """A reciprocal squared 16 times is read as an atom past the factored view's degree (row 15818)."""
    from dew._rime import terms
    from tools.algebra import factored

    def chain(x):
        made = 1.0 / x
        for _ in range(16):
            made = made * made
        return made

    def divisions(found):
        seen, count, frontier = set(), 0, list(found)
        while frontier:
            term = frontier.pop()
            if (key := terms.key(term)) in seen:
                continue
            seen.add(key)
            args = terms.args_of(term, terms.Term.binary)
            count += args is not None and terms.text(args[1]) == "div"
            frontier.extend(terms.arguments(term))
        return count

    region = terms.region(jax.make_jaxpr(chain)(jax.ShapeDtypeStruct((4,), jnp.float32)))
    roots = [root for root in region.outputs if root is not None]
    found = factored.normalized(region, roots) or roots
    assert divisions(found) <= factored.DEGREE, divisions(found)
