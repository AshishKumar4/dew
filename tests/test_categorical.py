"""The categorical distribution's one owner (`dew.nn.categorical`): every log-likelihood Dew takes
computes in at least float32 and keeps float64 logits in float64, masks the classes a row does not
hold, a class of no probability adding no term in value or gradient, and each form agrees with the
others; a label's log probability through the token owner (`dew.nn.categorical.token_log_probs`) is
float64's own for a float64 model, and a ragged row's segments normalize as each segment alone."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, with_gradients

from dew.nn import categorical

MASKED_SEEDS = 8
"""Check 1's declared seeds for a masked row against the row of its held classes alone."""
MASKED_FORM_SEEDS = {"divergence": 32, "ranked probability": 16}
"""The masked forms whose paired sizing takes more than `MASKED_SEEDS` on the suite's host level (the
gate's qualification run at main 0aed05577f7, ledger 5698): their declared seeds."""


def logits(dtype, shape=(3, 7), seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal(shape) * 4, dtype)


def held_target(width: int) -> jax.Array:
    """A soft target over a row's four leading classes, none on the classes past them."""
    return jnp.zeros((3, width)).at[:, :4].set(jnp.asarray([0.1, 0.2, 0.3, 0.4]))


FORMS = {
    "cross entropy": lambda rows, where: categorical.cross_entropy(rows, jnp.asarray([0, 3, 2]), where),
    "divergence": lambda rows, where: categorical.kl_divergence(rows, rows[::-1] * 0.5, where),
    "entropy": lambda rows, where: categorical.entropy(rows, where),
    "brier": lambda rows, where: categorical.brier(rows, held_target(rows.shape[-1]), where),
    "spherical": lambda rows, where: categorical.spherical(rows, held_target(rows.shape[-1]), where),
    "ranked probability": lambda rows, where: categorical.ranked_probability(
        rows, held_target(rows.shape[-1]), where),
}


@pytest.mark.parametrize("form", sorted(FORMS))
def test_a_masked_class_adds_no_term_in_value_or_gradient(form):
    """A form over a row whose last classes `where` excludes is the form over the held classes alone
    (check 1, both arms compiled alike), and its gradient is the held classes' with zeros at the
    excluded ones, where `0 * log 0` would put NaN; the entropy holds a -inf logit's class at no term
    as it holds an excluded one."""
    held = jnp.arange(7) < 4
    of = FORMS[form]
    def masked(rows):
        return of(rows, held)

    def alone(rows):
        return of(rows[:, :4], None)

    assert_as_exact(masked, alone, lambda seed: (logits(jnp.float32, seed=seed),), form,
                    seeds=MASKED_FORM_SEEDS.get(form, MASKED_SEEDS))
    rows = logits(jnp.float32)
    gradient = np.asarray(jax.grad(lambda rows: of(rows, held).sum())(rows))
    assert np.all(np.isfinite(gradient)) and np.all(gradient[:, 4:] == 0)
    if form == "entropy":
        filtered = jnp.where(held, rows, -jnp.inf)
        np.testing.assert_array_equal(categorical.entropy(filtered), categorical.entropy(rows, held))
        through = jax.grad(lambda rows: categorical.entropy(rows).sum())(filtered)
        assert np.all(np.isfinite(np.asarray(through)))


GROUP_SEEDS = 64
"""Check 1's declared seeds for a group's divergence and its gradient, sized on the suite's host level
(the gate's qualification run at main 0aed05577f7, ledger 5698)."""
AGREEING_SEEDS = 32
"""Check 1's declared seeds for agreeing members' divergence, sized alike."""


def drawn(seed: int):
    """Two windows of four question slots of five options each: two groups in the first window (one of
    three members, one of two whose second member maps one option to no canonical key), one in the
    second, an ungrouped question and a padded slot, logits wide enough to set the answers apart."""
    rng = np.random.default_rng([0xC0, seed])
    logits = jnp.asarray(rng.standard_normal((2, 4, 5)) * 3, jnp.float32)
    options = jnp.asarray([[[1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 0, 0]],
                           [[1, 1, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]], bool)
    groups = jnp.asarray([[0, 0, 1, 0], [0, 0, -1, -1]], jnp.int32)
    canonical = jnp.asarray([[[0, 1, 2, -1, -1], [2, 0, 1, -1, -1], [1, 0, -1, 2, -1], [1, 2, 0, -1, -1]],
                             [[0, 1, -1, -1, -1], [1, 0, -1, -1, -1], [-1, -1, -1, -1, -1],
                              [-1, -1, -1, -1, -1]]], jnp.int32)
    cotangent = tuple(jnp.asarray(rng.standard_normal((2, 4)), jnp.float32) for _ in range(2))
    return logits, options, groups, canonical, cotangent


def written_out(logits, options, groups, canonical):
    """The divergence written out: each member's softmax over its mapped slots summed onto the
    canonical options by a one-hot product, the group's mean, and each member's KL from it over its
    group's size; each member's share of its group its inverse size."""
    mapped = options & (canonical >= 0)
    any_mapped = jnp.any(mapped, -1, keepdims=True)
    peak = jnp.max(jnp.where(mapped, logits, -jnp.inf), -1, keepdims=True)
    p = jnp.where(mapped, jnp.exp(jnp.where(mapped, logits, 0.0) - jnp.where(any_mapped, peak, 0.0)), 0.0)
    p = p / jnp.where(any_mapped, jnp.sum(p, -1, keepdims=True), 1.0)
    onehot = (canonical[..., None] == jnp.arange(logits.shape[-1])) & mapped[..., None]
    answers = jnp.einsum("bqk,bqkc->bqc", p, onehot.astype(p.dtype))
    member = (groups >= 0) & any_mapped[..., 0]
    same = (groups[..., :, None] == groups[..., None, :]) & member[..., :, None] & member[..., None, :]
    size = jnp.sum(same, -1).astype(p.dtype)
    mean = jnp.einsum("bqr,brc->bqc", same.astype(p.dtype), answers) / jnp.maximum(size, 1)[..., None]
    counted = (answers > 0) & member[..., None]
    terms = jnp.where(counted, answers * (jnp.log(jnp.where(counted, answers, 1))
                                          - jnp.log(jnp.where(counted, mean, 1))), 0.0)
    return (jnp.where(member, jnp.sum(terms, -1) / jnp.maximum(size, 1), 0.0),
            jnp.where(member, 1 / jnp.maximum(size, 1), 0.0))


def test_a_softmax_over_logits_in_parts_is_the_softmax_of_them_joined():
    """The softmax along an axis over logits that lie apart (`categorical.parted_softmax`: a depth read's
    sources, a drafted block's keys beside its context's) is on par with the softmax of the parts joined,
    their gradients too, a part of no entry and one whose every entry is -inf among them (check 1)."""
    from contract_support import normal_drawn

    counts = (2, 1, 0, 3, 1)
    ends = np.cumsum(counts)[:-1]

    def laid(parts):
        return [part * 8 if at != 3 else jnp.full_like(part, -jnp.inf) for at, part in enumerate(parts)]

    def weighed(weights, parts):
        return {"weights": jnp.concatenate(weights, axis=1),
                "sum": sum(jnp.sum(weight * part) for weight, part in zip(weights, parts, strict=True))}

    def parted(*parts):
        return weighed(categorical.parted_softmax(laid(parts), 1), parts)

    def joined(*parts):
        whole = jax.nn.softmax(jnp.concatenate(laid(parts), axis=1), axis=1)
        return weighed(jnp.split(whole, ends, axis=1), parts)

    def stepped(form):
        def run(*parts):
            out, pull = jax.vjp(lambda *given: form(*given)["sum"], *parts)
            return {**form(*parts), "gradients": [each for each in pull(jnp.ones_like(out)) if each.size]}

        return jax.jit(run)

    draw = normal_drawn(0x50F7, *((3, count, 5) for count in counts))
    assert_as_exact(stepped(parted), stepped(joined), draw, "a softmax over logits in parts", seeds=16)


def test_the_group_divergence_is_its_groups_jensen_shannon_divergence():
    """Each member's share of its group's generalized Jensen-Shannon divergence, and its share of the
    group, are on par from float64 with the divergence written out (check 1), their gradients under
    drawn cotangents too; every member's shares of a group sum to its divergence and to one."""
    def dew(logits, options, groups, canonical, cotangent):
        return with_gradients(lambda logits: divergence_of(logits, options, groups, canonical))(
            logits, cotangent)

    def reference(logits, options, groups, canonical, cotangent):
        return with_gradients(lambda logits: written_out(logits, options, groups, canonical))(
            logits, cotangent)

    assert_as_exact(dew, reference, drawn, "group divergence",
                    seeds=GROUP_SEEDS)
    logits, options, groups, canonical, _ = drawn(0)
    divergence, members = (np.asarray(value) for value in categorical.group_divergence(logits, groups,
                                                                                       canonical, options))
    for window, group in ((0, 0), (0, 1), (1, 0)):
        held = np.asarray(groups[window]) == group
        count = int(held.sum())
        assert np.array_equal(members[window][held], np.full(count, np.float32(1) / np.float32(count)))
        assert divergence[window][held].sum() >= 0
    assert np.all(members[np.asarray(groups) < 0] == 0) and np.all(divergence[np.asarray(groups) < 0] == 0)


def agreeing(seed: int):
    """A group of two members that give one answer over the canonical options: the second shows the
    first's options in another order, its slots mapped back onto the first's canonical options."""
    rng = np.random.default_rng([0xA6, seed])
    first = rng.standard_normal(4) * 3
    order = rng.permutation(4)
    logits = jnp.asarray(np.stack([first, first[order]])[None], jnp.float32)
    canonical = jnp.asarray(np.stack([np.arange(4), order])[None], jnp.int32)
    return logits, jnp.ones((1, 2, 4), bool), jnp.asarray([[0, 0]], jnp.int32), canonical


def divergence_of(logits, options, groups, canonical):
    """`group_divergence` over the draws' arguments, in their order."""
    return categorical.group_divergence(logits, groups, canonical, options)


def test_members_that_agree_have_no_divergence_and_extreme_logits_stay_finite():
    """Members that give one answer over the canonical options, in other slot orders, have a divergence
    whose float64 truth is zero, met on par (check 1); logits of a thousand keep the divergence and its
    gradient finite."""
    assert_as_exact(divergence_of, written_out, agreeing,
                    "agreeing members", seeds=AGREEING_SEEDS)
    logits, options, groups, canonical = agreeing(0)
    apart = canonical.at[0, 1].set(jnp.arange(4))
    divergence, _ = categorical.group_divergence(logits * 1000, groups, apart, options)
    gradient = jax.grad(lambda x: divergence_of(x, options, groups, apart)[0].sum())(logits * 1000)
    assert bool(jnp.all(jnp.isfinite(divergence))) and bool(jnp.all(jnp.isfinite(gradient)))


SUPPORT_SEEDS = 64
"""Check 1's declared seeds for a recorded support's rescoring against the sampler's own likelihoods."""


def supported(seed: int, temperature: float = 0.7):
    """Two rows of six positions over a sixteen-id vocabulary, logits spread wide enough that most
    positions' best id holds nearly all of its support, each position's support its six best ids (as a
    top-k sampler keeps) and its target drawn from them at `temperature`, as the sampler draws it: most
    often the best, whose likelihood lies near zero."""
    rng = np.random.default_rng([0x5E9, seed])
    rows, width, vocab, kept = 2, 6, 16, 6
    logits = rng.standard_normal((rows, width, vocab)) * 5
    best = np.argsort(-logits, axis=-1)[..., :kept]
    scaled = np.take_along_axis(logits, best, axis=-1) / temperature
    chances = np.exp(scaled - scaled.max(-1, keepdims=True))
    chances /= chances.sum(-1, keepdims=True)
    drawn = (rng.random((rows, width, 1)) > np.cumsum(chances, -1)).sum(-1, keepdims=True).clip(0, kept - 1)
    targets = np.take_along_axis(best, drawn, axis=-1)[..., 0]
    ids = best.reshape(rows, width * kept)
    columns = np.repeat(np.arange(width), kept)[None].repeat(rows, axis=0)
    return (jnp.asarray(logits, jnp.float32), jnp.asarray(targets, jnp.int32), jnp.asarray(ids, jnp.int32),
            jnp.asarray(columns, jnp.int32))


def test_a_supports_rescoring_is_as_exact_as_the_samplers_own_likelihood():
    """A target's likelihood renormalized over its recorded support (`logits_support_log_probs`, GRPO's
    packed rescoring of an adapted head) is as exact as the sampler's own over the same logits filtered to
    it (`token_log_probs`, its behavior likelihood), and so is its gradient under drawn cotangents (check
    1), most targets nearly all of their support's mass: taken as the target's logit less its support's
    log partition it rounded at the logits' magnitude, and its support's mass summed its small terms into
    the maximum's 1, where the sampler rounds at the likelihood's (row 16005: 1.8 times as far from
    float64 on the policy the rescoring replays)."""
    from dew.objectives.lm.chunked import logits_support_log_probs

    temperature = 0.7

    def drawn(seed):
        cotangent = np.random.default_rng([0xC07, seed]).standard_normal((2, 6))
        return (*supported(seed, temperature), jnp.asarray(cotangent, jnp.float32))

    def rescored(logits, targets, ids, columns, cotangent):
        return with_gradients(lambda logits: logits_support_log_probs(
            logits, targets, ids, columns, temperature=temperature)[0])(logits, cotangent)

    def sampled(logits, targets, ids, columns, cotangent):
        held = jnp.zeros(logits.shape, bool).at[jnp.arange(logits.shape[0])[:, None], columns, ids].set(True)
        return with_gradients(lambda logits: categorical.token_log_probs(
            jnp.where(held, logits / temperature, -jnp.inf), targets))(logits, cotangent)

    assert_as_exact(rescored, sampled, drawn, "support rescoring", seeds=SUPPORT_SEEDS)


SOFTMAX_PLACEMENTS = ("a checked map's rows", "an explicit class split",
                      "explicit rows beside a replicated direction")
"""Where `categorical.softmax_tangent`'s probabilities lie beside its direction, each a stated mechanism of
its typing the direction as the probabilities vary and placing it: in a checked `shard_map` whose rows split
across two devices beside a direction held whole (`varying_like`: its unsummed pullback reached JAX's
replicated accumulator); classes an Explicit axis splits in both (its pivot: a concatenation of the
class-split terms with their replicated pivot was refused); and rows an Explicit axis splits beside a
replicated direction (`placed_like`: the pullback's split placement reached the replicated accumulator)."""


@pytest.mark.mesh
@pytest.mark.parametrize("placement", SOFTMAX_PLACEMENTS)
def test_a_softmax_tangents_direction_is_typed_and_placed_as_its_probabilities_vary(placement):
    """`categorical.softmax_tangent` at each placement (`SOFTMAX_PLACEMENTS`): the direction's gradient (and
    at the class split the tangent) the unsharded call's, bit for bit, and placed as the direction, at dyadic
    operands whose every product and sum is exact however a program fuses them."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    probability = jnp.asarray([[0.5, 0.25, 0.125, 0.125], [0.125, 0.5, 0.25, 0.125],
                               [0.25, 0.25, 0.25, 0.25], [0.5, 0.125, 0.25, 0.125]])
    weights = jnp.asarray([[1.0, -2.0, 4.0, 2.0], [-1.0, 3.0, 2.0, 1.0], [2.0, 1.0, -3.0, 1.0],
                           [4.0, -4.0, 1.0, 2.0]])
    direction = jnp.asarray([[2.0, -1.0, 1.0, 4.0], [1.0, 1.0, -2.0, 3.0], [-4.0, 2.0, 1.0, 0.0],
                             [3.0, 0.0, -1.0, 1.0]])

    def weighed(probability, weights, along):
        return jnp.sum(categorical.softmax_tangent(probability, along) * weights)

    if placement == "a checked map's rows":
        mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
        held = direction[:2]
        split = jax.shard_map(lambda p, w, d: jax.lax.psum(weighed(p, w, d), "data"), mesh=mesh,
                              in_specs=(PartitionSpec("data"), PartitionSpec("data"), PartitionSpec()),
                              out_specs=PartitionSpec(), check_vma=True)
        found = (jax.jit(jax.grad(split, argnums=2))(probability, weights, held),)
        whole = (jax.grad(lambda d: weighed(probability[:2], weights[:2], d)
                          + weighed(probability[2:], weights[2:], d))(held),)
        placed = None
    else:
        classes = placement == "an explicit class split"
        mesh = jax.make_mesh((2,), ("class" if classes else "data",), axis_types=(AxisType.Explicit,),
                             devices=jax.devices()[:2])

        def both(probability, weights, along):
            gradient = jax.grad(lambda d: weighed(probability, weights, d))(along)
            return (categorical.softmax_tangent(probability, along), gradient) if classes else (gradient,)

        whole = both(probability, weights, direction)
        split = PartitionSpec(None, "class") if classes else PartitionSpec("data")
        with jax.set_mesh(mesh):
            operands = [jax.device_put(each, NamedSharding(mesh, split)) for each in (probability, weights)]
            along = jax.device_put(direction, NamedSharding(mesh, split if classes else PartitionSpec()))
            found = jax.jit(both)(*operands, along)
        placed = along.sharding
    for got, want in zip(found, whole, strict=True):
        assert placed is None or got.sharding.is_equivalent_to(placed, 2), got.sharding
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_a_softmaxs_pullback_takes_the_forms_its_primal_ran_under_wherever_it_is_applied():
    """A softmax's pullback (`categorical.probabilities`' reverse, a router's among them) takes the forms its
    primal ran under, wherever it is applied: made under the default forms, PyTorch's softmax backward,
    `p (g - sum p g)`, whose tied class beside a pivot of one rounds `1 - 1.03e-9` to one and takes no share
    (as PyTorch's does), even applied under the accurate forms; made under the accurate forms, its pivoted
    form, the tied class's share kept, even applied after them (row 16500: every router's backward took the
    exact form; its review: the pullback read the forms where it was applied)."""
    from dew.nn.kernels.generation import run_precision
    from dew.nn.numerics import Numerics

    accurate = Numerics(forms="accurate")
    logits = jnp.asarray([0.0, 0.0, -20.0], jnp.float32)
    cotangent = jnp.asarray([1.0, 1.0, 0.0], jnp.float32)
    probability = np.asarray(categorical.probabilities(logits), np.float64)
    share = np.float32(probability[1] * probability[2] / probability.sum())
    _, plain = jax.vjp(categorical.probabilities, logits)
    with run_precision(accurate):
        _, pivoted = jax.vjp(categorical.probabilities, logits)
        (plain_pulled,) = plain(cotangent)
    (pivoted_pulled,) = pivoted(cotangent)
    assert np.asarray(plain_pulled)[1] == 0 and np.asarray(pivoted_pulled)[1] == share, (plain_pulled,
                                                                                          pivoted_pulled)
