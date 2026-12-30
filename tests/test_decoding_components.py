"""Transforms and criteria against their reference implementations.

The oracles are the Transformers 5.16.1 processors and criteria in
`transformers/generation/logits_process.py` and `stopping_criteria.py`, run on
CPU in float32, one call per row over that row's unpadded token ids. Dew reads
a padded buffer with a validity mask instead, so every case here pads its rows
on different sides: a transform that read the buffer instead of the row's own
history disagrees immediately.
"""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from transformers.generation.logits_process import EncoderRepetitionPenaltyLogitsProcessor

from dew.sampling import decoding
from dew.sampling.decoding import StepState

VOCAB = 17
PROMPT = 5
BUDGET = 4


def rows(prompts, drawn, sides=("left", "right")):
    """A `StepState` whose rows hold their own unpadded history.

    Prompts pad on alternating sides and the draw slots above `step` stay
    invalid, so nothing but the row's real tokens may reach a transform.
    """
    count = len(prompts)
    tokens = np.zeros((count, PROMPT + BUDGET), np.int32)
    valid = np.zeros((count, PROMPT + BUDGET), bool)
    step = np.zeros(count, np.int32)
    for row, (prompt, drew) in enumerate(zip(prompts, drawn, strict=True)):
        start = PROMPT - len(prompt) if sides[row % len(sides)] == "left" else 0
        tokens[row, start:start + len(prompt)] = prompt
        valid[row, start:start + len(prompt)] = True
        tokens[row, PROMPT:PROMPT + len(drew)] = drew
        valid[row, PROMPT:PROMPT + len(drew)] = True
        step[row] = len(drew)
        # Slots the row has not drawn yet hold a token outside the history, so
        # a transform reading the buffer instead of the mask would penalize it.
        tokens[row, PROMPT + len(drew):] = VOCAB - 1 - row
    return StepState(tokens=jnp.asarray(tokens), valid=jnp.asarray(valid),
                     step=jnp.asarray(step), active=jnp.ones(count, bool),
                     keys=jax.random.split(jax.random.key(0), count), prompt_width=PROMPT)


def histories(prompts, drawn):
    return [list(prompt) + list(drew) for prompt, drew in zip(prompts, drawn, strict=True)]


def logits_of(count, seed=0):
    return jnp.asarray(np.asarray(jax.random.normal(jax.random.key(seed), (count, VOCAB)),
                                  np.float32))


def reference(processor, ids, logits):
    """One Transformers call per row, over that row's unpadded ids."""
    out = []
    for row, history in enumerate(ids):
        scores = torch.tensor(np.asarray(logits)[row:row + 1].copy())
        result = processor(torch.tensor([history], dtype=torch.long), scores)
        out.append(result.detach().numpy()[0])
    return np.stack(out)


def applied(native, state, logits):
    """The transform through the same composition `generate` compiles."""
    return np.asarray(jax.jit(decoding.chain((native,)))(state, logits))


def agrees(native, processor, prompts, drawn, seed=0, tolerance=1e-7):
    logits = logits_of(len(prompts), seed)
    got = applied(native, rows(prompts, drawn), logits)
    want = reference(processor, histories(prompts, drawn), logits)
    kept = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), kept)
    largest = float(np.max(np.abs(np.where(kept, got, 0.0) - np.where(kept, want, 0.0))))
    assert largest <= tolerance, f"largest difference {largest:g} above {tolerance:g}"
    return largest


PROMPTS = [[3, 3, 9, 1], [7, 2, 5, 2, 7]]
DRAWN = [[9, 1, 3], [2]]


@pytest.mark.parametrize("penalty", [0.7, 1.5])
def test_prompt_repetition_penalty_reads_only_the_prompt(penalty):
    logits = logits_of(len(PROMPTS))
    state = rows(PROMPTS, DRAWN)
    got = applied(decoding.PromptRepetitionPenalty(penalty), state, logits)
    want = np.stack([
        EncoderRepetitionPenaltyLogitsProcessor(
            penalty, torch.tensor([prompt], dtype=torch.long))(
                torch.tensor([prompt], dtype=torch.long),
                torch.tensor(np.asarray(logits)[row:row + 1].copy())).numpy()[0]
        for row, prompt in enumerate(PROMPTS)])
    # Each score one float32 product or quotient by the inverted penalty, the reference's own operation
    # on the same values, or left as it is: the same numbers bit for bit.
    np.testing.assert_array_equal(got, want)


def _in_turn(logits, k: int, p: float):
    """`logits` filtered by `TopK` of `k` and then `TopP` of `p`, each as it filters alone."""
    kept = decoding.TopK(k)(None, logits).astype(jnp.float32)
    return decoding.TopP.apply(1.0 - p, None, kept)


def _near_the_bound(logits, k: int, p: float) -> np.ndarray:
    """Each entry whose cumulative mass, as `TopP` sums it after `TopK`, straddles the mass `TopP` leaves
    out within the bound two float32 sums of it in other orders differ by (`reduction_straddles`): an entry
    the fused filter, which sums the kept entries alone, may decide otherwise, every other alike."""
    from reference_error import reduction_straddles

    kept = np.asarray(decoding.TopK(k)(None, logits).astype(jnp.float32))
    order = np.argsort(kept, axis=-1, kind="stable")
    ascending = np.take_along_axis(kept, order, axis=-1).astype(np.float64)
    shares = np.exp(ascending - ascending.max(axis=-1, keepdims=True))
    mass = np.cumsum(shares / shares.sum(axis=-1, keepdims=True), axis=-1)
    near = np.zeros(kept.shape, bool)
    # An entry the top-k filtered, of no mass, filtered by both.
    straddles = reduction_straddles(mass, 1.0 - p, kept.shape[-1]) & np.isfinite(ascending)
    np.put_along_axis(near, order, straddles, axis=-1)
    return near


def _widest(shape) -> int:
    """A compiled instruction's `shape`'s widest dimension, its tuple's parts' among them."""
    return max([*shape.dimensions, *(_widest(part) for part in shape.tuple_shapes)], default=0)


def _assert_as_in_turn(got, logits, k: int, p: float, where: str) -> None:
    """`got` the fused filter of `logits` as `TopK` then `TopP` filter it in turn, entry for entry, but where
    an entry's cumulative mass lies within a rounding of the bound (`_near_the_bound`), those few."""
    want = np.asarray(jax.jit(_in_turn, static_argnums=(1, 2))(logits, k, p))
    near = _near_the_bound(logits, k, p)
    assert np.count_nonzero(near) <= near.shape[0], where
    np.testing.assert_array_equal(np.asarray(got)[~near], want[~near], err_msg=where)
    assert np.isfinite(np.asarray(got)).any(axis=-1).all(), where


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float64"])
@pytest.mark.parametrize("tied", [False, True], ids=["drawn", "tied"])
def test_a_top_k_followed_by_a_top_p_filters_as_one_as_the_two_filter_in_turn(tied, dtype):
    """A chain whose top-k a top-p follows (`decoding.LogitsChain`, `top_k_top_p_kept`) keeps every entry the
    two keep in turn (`TopK` then `TopP`'s sort of the whole row), its entries their own and every other
    filtered, but where an entry's cumulative mass lies within a rounding of the bound: over drawn rows, and
    over rows of few values, ties at the `k`th kept by top-k and the tail's ties left out from the lowest
    index, at a top-k past the row's width and a top-p of one among the choices; in float64, scores a float32
    rounds alike kept or filtered as top-k compares them, in their own dtype (row 17288's review: they were
    cast first, so more ties at the cutoff survived); no sort of the row (row 17288: the top-p sorted every
    entry, the `k` kept and every filtered one). A subclass of either keeps its own call, in turn."""
    rng = np.random.default_rng(17288)
    width = 97
    drawn = rng.integers(-3, 4, (64, width)) if tied else rng.normal(scale=2.0, size=(64, width))
    with jax.enable_x64(dtype == "float64"):
        if dtype == "float64":
            # Scores a float32 rounds alike: their own dtype tells them apart.
            drawn = drawn + rng.integers(0, 3, drawn.shape) * 2.0 ** -40
        logits = jnp.asarray(drawn, dtype)
        for k in (1, 4, 13, width + 3):
            for p in (0.15, 0.6, 0.93, 1.0):
                chained = decoding.chain((decoding.TopK(k), decoding.as_pytree(decoding.TopP(p))))
                _assert_as_in_turn(jax.jit(chained)(None, logits), logits, k, p, f"k {k}, p {p}")

    class Own(decoding.TopK):
        def __call__(self, state, logits):
            return jnp.where(jnp.arange(logits.shape[-1]) % 2 == 0, decoding.FILTER, logits)

    chained = decoding.chain((Own(4), decoding.TopP(0.6)))
    odd = np.asarray(jax.jit(chained)(None, jnp.asarray(rng.normal(size=(4, width)), jnp.float32)))
    assert np.isneginf(odd[:, ::2]).all()


def test_a_fused_top_k_and_top_p_keeps_coalesced_ties_and_unordered_rows_as_the_two_in_turn():
    """The fused filter (`top_k_top_p_kept`) keeps what `TopK` then `TopP` keep in turn where float32 rounds
    float64 scores onto the cutoff from above, the tied entries left out by their places, not by top-k's
    ranking of their own values; and a row keeping a NaN or an infinity, whose nucleus `TopP` finds none of,
    keeps it for a later transform to repair (`RemoveInvalidValues`) (row 17288's review: the fused filter
    left out the coalesced entries by top-k's order, and filtered the NaN, which the repair then read as the
    float floor rather than zero); and ties at the cutoff whose share of the mass rounds to none, a cold
    row's, left out as their cumulative sum of zero leaves them, under a top-p of one too (row 17384's
    review: their count was read as zero over zero)."""
    with jax.enable_x64():
        logits = jnp.asarray([[1.0, 1.0, 1.00000001]], jnp.float64)
        chained = decoding.chain((decoding.TopK(2), decoding.as_pytree(decoding.TopP(0.25))))
        np.testing.assert_array_equal(np.asarray(jax.jit(chained)(None, logits)),
                                      np.asarray(jax.jit(_in_turn, static_argnums=(1, 2))(logits, 2, 0.25)))
    cold = jnp.asarray([[0.0, -120.0, -120.0, -130.0], [-120.0, 0.0, -120.0, -120.0]], jnp.float32)
    for p in (1.0, 0.9):
        chained = decoding.chain((decoding.TopK(3), decoding.as_pytree(decoding.TopP(p))))
        np.testing.assert_array_equal(np.asarray(jax.jit(chained)(None, cold)),
                                      np.asarray(jax.jit(_in_turn, static_argnums=(1, 2))(cold, 3, p)))
    drawn = np.random.default_rng(17288).normal(scale=2.0, size=(2, 31))
    drawn[0, 5], drawn[1, 3] = np.nan, np.inf
    logits = jnp.asarray(drawn, jnp.float32)
    repaired = decoding.RemoveInvalidValues()
    chained = decoding.chain((decoding.TopK(4), decoding.as_pytree(decoding.TopP(0.6)), repaired))
    in_turn = repaired(None, jax.jit(_in_turn, static_argnums=(1, 2))(logits, 4, 0.6))
    np.testing.assert_array_equal(np.asarray(jax.jit(chained)(None, logits)), np.asarray(in_turn))


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("rows_axis", ["Explicit", "Auto"])
def test_a_top_k_followed_by_a_top_p_over_a_split_vocabulary_filters_each_shard_where_it_lies(rows_axis):
    """A chain whose top-k a top-p follows (`top_k_top_p_kept`) over logits a served batch's rows and an
    Explicit axis its vocabulary split, the rows' axis Explicit too or Auto (a mixed mesh's data), filters
    each entry where it lies, as the two in turn filter the whole row off the mesh: over drawn rows, and rows
    whose ties at the cutoff span both vocabulary shards, the tail's left out by their places across the
    shards in one pass; its collectives gather no row's vocabulary, only the shards' `k` candidates and
    their counts, and it loops over nothing, each entry compared where it lies with its row's last left out
    (row 17288's review: a map over the rows alone gathered every row's vocabulary onto each device; row
    17384: a map over every axis gathered the Auto axis's rows; row 17387: the tied tail's places were found
    by a search a vocabulary scan and a collective a step; row 17468: what it left out was scattered into a
    mask its shard wide; row 17660: the check was dropped with the top-p alone's, whose order's cut loops)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.telemetry import hlo

    rng = np.random.default_rng(17289)
    width, k = 212, 9
    drawn = np.concatenate([rng.normal(scale=2.0, size=(4, width)), rng.integers(-2, 2, (4, width))])
    logits = jnp.asarray(drawn, jnp.float32)
    chained = decoding.chain((decoding.TopK(k), decoding.as_pytree(decoding.TopP(0.8))))
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), axis_types=(AxisType[rows_axis], AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        rows = jax.device_put(logits, NamedSharding(mesh, P("data", "tensor")))
        step = jax.jit(lambda logits: chained(None, logits))
        compiled = step.lower(rows).compile()
        got = step(rows)
    _assert_as_in_turn(jax.device_get(got), logits, k, 0.8, "split")

    ops = [each for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)]
    gathered = [(each.opcode, _widest(each.proto.shape)) for each in ops
                if each.opcode.startswith("all-gather")]
    assert gathered and all(size < width // 2 for _, size in gathered), gathered
    assert not [each.opcode for each in ops if each.opcode in ("while", "scatter")]


def _summed_over_shards(jaxpr) -> tuple[int, int]:
    """The sums over a mesh's shards (`psum`) a call of `jaxpr` runs, those its loops' steps run and the rest
    apart: a scan's body's as many times as it steps, a branch's the most of its branches', any other
    program's within it once."""
    from jax.extend.core import Jaxpr

    looped = once = 0
    for equation in jaxpr.eqns:
        name = equation.primitive.name
        if name.startswith("psum"):
            once += 1
        elif name == "scan":
            looped += equation.params["length"] * sum(_summed_over_shards(equation.params["jaxpr"].jaxpr))
        else:
            programs = ([each.jaxpr for each in equation.params["branches"]] if name == "cond"
                        else [program for value in equation.params.values()
                              if isinstance(program := getattr(value, "jaxpr", value), Jaxpr)])
            counts = [_summed_over_shards(program) for program in programs]
            if counts:
                taken = max(counts, key=sum) if name == "cond" else tuple(map(sum, zip(*counts, strict=True)))
                looped, once = looped + taken[0], once + taken[1]
    return looped, once


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("rows_axis", ["Explicit", "Auto"])
@pytest.mark.parametrize("columns", ["tensor", None], ids=["split vocabulary", "whole vocabulary"])
@pytest.mark.parametrize("transform", [decoding.Typical(0.6), decoding.TopH(0.5)], ids=["typical", "top_h"])
def test_an_entropy_filter_over_split_scores_keeps_what_it_keeps_off_the_mesh(transform, columns, rows_axis):
    """`Typical` and `TopH` over logits whose rows a mesh splits, by an Explicit axis or an Auto one, their
    vocabulary split too or whole on each shard: each row keeps the entries it keeps off the mesh, at their
    own scores, over drawn rows and rows of ties (row 19586: JAX refused the scatter by row that put their
    choice back)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    rng = np.random.default_rng(19586)
    drawn = np.concatenate([rng.normal(scale=2.0, size=(4, 212)), rng.integers(-2, 2, (4, 212))])
    logits = jnp.asarray(drawn, jnp.float32)
    alone = np.asarray(jax.jit(lambda logits: transform(None, logits))(logits))
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), axis_types=(AxisType[rows_axis], AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        split = jax.device_put(logits, NamedSharding(mesh, P("data", columns)))
        got = jax.jit(lambda logits: transform(None, logits))(split)
    np.testing.assert_array_equal(np.asarray(got), alone)
    assert 0 < np.isfinite(alone).sum() < alone.size


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("rows_axis", ["Explicit", "Auto"])
def test_a_top_p_alone_over_a_split_vocabulary_filters_each_row_as_off_the_mesh(rows_axis):
    """A sampling policy's top-p with no top-k (`Sampling(top_p=)`'s chain, `TopP` alone) over logits a
    served batch's rows and an Explicit axis its vocabulary split, the rows' axis Explicit too or Auto,
    filters each entry where it lies as `TopP` filters the whole row off the mesh (`nucleus_kept`): over drawn
    rows, and rows whose ties span both vocabulary shards; in the scores' own precision, float64 scores a
    float32 rounds alike kept apart as `TopP` keeps them, and of bfloat16 rows of one tied score at a top-p
    of zero the last entry kept; its collectives gather no row's vocabulary (row 17469: its sort of the row
    was refused the split axis; its review: the fused filter's every entry a candidate gathered each row's
    vocabulary and weighed float32 casts, and a bfloat16 cap of the tied count left out the last entry); and
    over the shards it sums once a pass of the cut of its scores' order, 8 passes of a float32 order's 32 bits
    4 at a time, and four times besides, the row's total and its tied tail (row 17592: a halving summed once a
    bit, each sum after a read of the whole shard; row 17662: a ninth pass cut nothing). So does it over rows
    split alone, each row's vocabulary whole (JAX refused the scatter that put its sorted tail back)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.sampling import Sampling
    from dew.telemetry import hlo

    rng = np.random.default_rng(17469)
    width = 212
    drawn = np.concatenate([rng.normal(scale=2.0, size=(4, width)), rng.integers(-2, 2, (4, width))])
    logits = jnp.asarray(drawn, jnp.float32)
    chained = decoding.chain(Sampling(temperature=1.0, top_p=0.8).transforms())
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), axis_types=(AxisType[rows_axis], AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        rows = jax.device_put(logits, NamedSharding(mesh, P("data", "tensor")))
        step = jax.jit(lambda logits: chained(None, logits))
        compiled = step.lower(rows).compile()
        got = step(rows)
        whole = step(jax.device_put(logits, NamedSharding(mesh, P("data", None))))
    # Its top-k keeping every entry, `TopP` alone off the mesh.
    _assert_as_in_turn(jax.device_get(got), logits, width, 0.8, "top-p alone, split")
    _assert_as_in_turn(jax.device_get(whole), logits, width, 0.8, "top-p alone, its rows alone split")
    with jax.set_mesh(mesh):
        graph = jax.make_jaxpr(lambda logits: chained(None, logits))(rows)
    assert _summed_over_shards(graph.jaxpr) == (8, 4), _summed_over_shards(graph.jaxpr)
    ops = [each for module in hlo.compiled_modules(compiled) for each in hlo.instructions(module)]

    # A shard's vocabulary is half the row's: no gather holds as many.
    gathered = [(each.opcode, _widest(each.proto.shape)) for each in ops
                if each.opcode.startswith("all-gather") and _widest(each.proto.shape) >= width // 2]
    assert not gathered, gathered
    with jax.enable_x64():
        # Each shard one of a row's two scores, which a float32 rounds alike: the higher kept, as off it.
        close = jnp.asarray([[1.00000001, 1.0], [1.0, 1.00000001]], jnp.float64)
        nucleus = decoding.TopP(0.4)
        with jax.set_mesh(mesh):
            split = jax.jit(lambda logits: nucleus(None, logits))(
                jax.device_put(close, NamedSharding(mesh, P("data", "tensor"))))
        whole = nucleus(None, close)
        assert split.dtype == whole.dtype == jnp.float64
        np.testing.assert_array_equal(np.asarray(split), np.asarray(whole))
        assert np.isfinite(np.asarray(whole)).tolist() == [[True, False], [False, True]]
    # Rows of one tied score whose share, in bfloat16, fits every entry: each row's last kept alone.
    tied, every = jnp.zeros((2, 512), jnp.bfloat16), decoding.TopP(0.0)
    with jax.set_mesh(mesh):
        split = jax.jit(lambda logits: every(None, logits))(
            jax.device_put(tied, NamedSharding(mesh, P("data", "tensor"))))
    whole = every(None, tied)
    assert split.dtype == whole.dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(split, np.float32), np.asarray(whole, np.float32))
    kept = [np.flatnonzero(np.isfinite(row)).tolist() for row in np.asarray(whole, np.float32)]
    assert kept == [[511], [511]], kept


def test_a_policy_says_whether_it_reads_the_tokens_its_rows_hold():
    """A policy of scores, counts (a length's among them) and its last draw alone reads no row's tokens, one
    that penalizes, bans or stops by them does, and so does a caller's own transform or criterion that looks
    at them, in a step of any count of rows it may draw: a server writes its prompts into its rows'
    histories for those alone."""
    def last_seen(state, logits):
        """A caller's own: the token drawn last scores a little less."""
        return logits.at[jnp.arange(state.rows), state.tokens[:, -1]].add(-1.0)

    def beside(state, logits):
        """A caller's own, which looks at the rows' tokens where it draws several rows alone."""
        return last_seen(state, logits) if state.rows > 1 else logits

    def reads(transforms, *stopping, rows=(4, 2, 1)) -> bool:
        return decoding.reads_history(transforms, decoding.Finishing.of(stopping), rows=rows,
                                      width=PROMPT + BUDGET, vocab=VOCAB)

    scores = (decoding.Temperature(0.7), decoding.TopK(5), decoding.TopP(0.9), decoding.MinP(0.1))
    stops = (decoding.EndOfSequence(jnp.asarray([3])), decoding.MaxNewTokens(4))
    assert not reads(scores, *stops) and not reads((decoding.Greedy(),), *stops)
    assert not reads((*scores, decoding.MinLength(4, jnp.asarray([3]))), decoding.MaxLength(6))
    for transform in (decoding.RepetitionPenalty(1.2), decoding.FrequencyPenalty(0.5),
                      decoding.NoRepeatNGram(2), last_seen, beside):
        assert reads((*scores, transform), *stops), transform
    assert not reads((*scores, beside), *stops, rows=(1,))
    assert reads(scores, lambda state, token: state.tokens[:, -2] == token)
