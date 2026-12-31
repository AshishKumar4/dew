"""A block drafter's settled seam (row 13317): one speculative block run as `strategies.block_step` runs it,
its drafted candidates controlled so its rows keep their own counts of the block, the target's accepted prefix
kept of the block's one verify and recorded into the drafter's windows as the block settles itself
(`DecodeOps.verify`, `DecodeOps.commit`, `DecodeOps.record`); then the drafter's next draft from it, against
the same draft from a fresh prefill of each row's fed history: its emitted tokens but its last, which its next
block feeds first (`DecoderState.pending`)."""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from arm_forms import dew_path
from jax.experimental import checkify
from model_support import draft_taps
from reference_error import as_given, assert_as_exact, widened

from dew.layout import coordinates as laid_out
from dew.nn.inputs import ModelInputs
from dew.sampling import Sampling, Speculative, decoding, generate
from dew.sampling.decoding import StepState
from dew.sampling.strategies import block_step, drafting_state
from dew.sampling.text import decode_ops, drafting_depths, prefill_state

DSPARK = Path(__file__).parent / "fixtures" / "hf" / "deepseek-v4-dspark-tiny"


def longrope_drafter():
    """The tiny DeepSeek V4-Flash-0731 (`DSPARK`) with its DSpark block drafter over a trunk of plain
    attention whose rotary switches tables past its sixth position (LongRoPE), the drafter's own sliding
    V4 kind rotating under YaRN, which V4's attention takes where it refuses LongRoPE. Its trunk is the
    three layers the drafter reads and one before them, where the checkpoint holds six: a rebuild
    crosses every layer alike, and each fewer layer is less of the speculative program to compile
    (ledger 4286)."""
    from dew.interop import Pretrained
    from dew.nn.backbones.layer_plan import LayerKind
    from dew.nn.mixers.attention import AttentionMixer
    from dew.nn.rope import LongRopeScaling, YarnScaling

    model = Pretrained.load(DSPARK, weights=False, dtype="float32").model
    drafter = model.dspark.layer_type
    head = model.head_dim or model.emb_features // model.num_heads
    pairs = int(head * (model.partial_rotary_factor or 1.0)) // 2
    assert model.dspark is not None
    layers = len(model.dspark.target_layers) + 1

    def kept(indices: tuple[int, ...] | None) -> tuple[int, ...] | None:
        return None if indices is None else tuple(index for index in indices if index < layers)

    mixture = model.mixture and dataclasses.replace(model.mixture, layers=kept(model.mixture.layers),
                                                    hash_layers=kept(model.mixture.hash_layers))
    return model.clone(
        num_layers=layers, mixture=mixture,
        dspark=dataclasses.replace(model.dspark, target_layers=tuple(range(1, layers))),
        layer_types=("trunk",) * layers,
        kinds={"trunk": LayerKind(mixer=AttentionMixer()),
               drafter: dataclasses.replace(model.kinds[drafter], rope_scaling=YarnScaling(
                   factor=4.0, original_max_position_embeddings=8))},
        rope_scaling=LongRopeScaling(short_factor=(1.0,) * pairs,
                                     long_factor=tuple(2.0 + pair for pair in range(pairs)),
                                     original_max_position_embeddings=6))


def opened(model, params, prompts, sampling: Sampling, budget: int, ops=None):
    """A decode of `sampling` after `prompts`, each row to draw `budget` tokens, as its loop finds it: the
    strategy, and what one takes, the prefill's state, the rows' step, `ops` (the model's own where None),
    the chain and the rule that ends a row."""
    transforms, finishing, plan = sampling.components()
    if ops is None:
        ops = decode_ops(model, params, 0, drafting_depths(model, plan))
    state, real = prefill_state(model, params, ModelInputs(prompts), ops)
    rows, width = prompts.shape
    step = StepState(tokens=jnp.pad(prompts, ((0, 0), (0, budget))),
                     valid=jnp.pad(jnp.ones(prompts.shape, bool), ((0, 0), (0, budget))),
                     step=jnp.zeros(rows, jnp.int32), active=real,
                     keys=jax.random.split(jax.random.key(0), rows), prompt_width=width,
                     budget=jnp.full(rows, budget, jnp.int32))
    return plan, (drafting_state(state, plan), step, ops, decoding.chain(transforms),
                  decoding.finish(finishing))


def drawn(model, params, prompts, sampling: Sampling, budget: int, ops=None) -> jax.Array:
    """The `budget` tokens a decode of `sampling` draws after each of `prompts`, traced (`opened`)."""
    plan, given = opened(model, params, prompts, sampling, budget, ops)
    return plan(*given, budget, 1).tokens


def checked(program):
    """`program` compiled, a call's device checks raised on the host, as a decode loop's caller runs it."""
    compiled = jax.jit(checkify.checkify(program, errors=checkify.user_checks))

    @as_given
    def run(*inputs):
        error, leaves = compiled(*inputs)
        error.throw()
        return leaves

    return run


def _fed_back(draft, fed):
    """The logits at each place of the block `draft` drafts by the choice it is handed, the token fed back at
    each place `fed`'s (`[rows, places]`), so no place's logits decide the next's input: each place's logits a
    continuous function of what the drafter reads."""
    logits = []

    def choose(index, scores):
        logits.append(scores)
        return fed[:, min(index, fed.shape[1] - 1)]

    draft(choose)
    return {f"draft {index}": scores for index, scores in enumerate(logits)}


def _draft(ops, state, first, fed):
    """The drafter's logits at each place of its next block from `state`, drafted from each row's `first`
    token (`_fed_back`)."""
    return _fed_back(functools.partial(ops.draft, state, first), fed)


def _controlled(ops, proposals):
    """`ops` whose drafter proposes `proposals` `[rows, B - 1]` as a block's candidates after the target's
    own first (each place's logits all but the proposal's -inf, drawn as the block draws them), its states
    and caches its own."""
    def draft(state, first, choose):
        def chosen(index, scores):
            if index < proposals.shape[1]:
                picked = jnp.arange(scores.shape[-1])[None, :] == proposals[:, index, None]
                scores = jnp.where(picked, jnp.zeros_like(scores), jnp.full_like(scores, -jnp.inf))
            return choose(index, scores)

        ops.draft(state, first, chosen)

    return dataclasses.replace(ops, draft=draft)


def _arms(model, params, *, mask_on_host: bool):
    """The block's next draft and the fresh one (the module doc), each compiled once, over a draw's prompts
    `[rows, P]`, the target's greedy walk after them `[rows, B + 2]`, each row's count of the block's slots
    it keeps (the first row all `B + 1`, the others fewer) and the tokens fed back to the next draft: the
    next draft's logits at each place, and the block's emitted tokens (-1 past a row's count), which the
    fresh arm takes as the walk's. With `mask_on_host`, the fresh prefill reads its rows' real tokens on
    the host, as a sparse attention's prefill does (DSpark's), and runs as given; otherwise it is compiled
    whole. Each arm's next token its own logits' greedy choice (`next`), which opens its next draft."""
    ops = decode_ops(model, params, 0, 0)

    def settled_draft(prompts, greedy, counts, fed):
        rows, block = prompts.shape[0], greedy.shape[1] - 2
        # The drafted candidates the walk's own, but where a row's count stops it: there a token the walk's
        # is not, which the target rejects, replacing it with its own.
        depth = jnp.arange(1, block)[None, :]
        walked = greedy[:, 1:block]
        proposals = jnp.where(depth == counts[:, None] - 1, jnp.where(walked == 0, 1, 0), walked)
        policy = Sampling(temperature=0.0, strategy=Speculative(block=block))
        plan, (state, start, *rules) = opened(model, params, prompts, policy, block + 1,
                                              _controlled(ops, proposals))
        settled = block_step(state, start, jnp.zeros(rows, bool), plan, *rules, block + 1)
        # The next token the settled block's own logits choose (greedy), which opens its next draft: a block
        # that kept stale logits opens it, and chooses it, apart from the fresh prefill's.
        first = jnp.argmax(settled.state.logits, axis=-1).astype(jnp.int32)
        return {**_draft(ops, settled.state, first, fed), "next": first,
                "emitted": jnp.where(settled.kept, settled.tokens, -1)}

    replayed = checked(settled_draft)

    def history(prompts, greedy, counts):
        """Each row's fed history, the prompt and its emitted tokens but its last (`DecoderState.pending`),
        left-padded to one width, its real ones, and its emitted tokens as the block lays them."""
        xp = np if mask_on_host else jnp
        kept = greedy[:, :-1]
        joined = xp.concatenate([prompts, kept], axis=1)
        counts = xp.asarray(counts)
        source = xp.arange(joined.shape[1])[None, :] - (kept.shape[1] - (counts[:, None] - 1))
        valid = source >= 0
        emitted = xp.where(xp.arange(kept.shape[1])[None, :] < counts[:, None], kept, -1)
        return xp.where(valid, xp.take_along_axis(joined, xp.maximum(source, 0), axis=1), 0), valid, emitted

    def prefilled(ids, valid, emitted, greedy, counts, fed):
        inputs = ModelInputs(jnp.asarray(ids, jnp.int32), {"attention_mask": jnp.asarray(valid)})
        state = prefill_state(model, params, inputs, ops)[0]
        first = jnp.argmax(state.logits, axis=-1).astype(jnp.int32)
        return {**_draft(ops, state, first, jnp.asarray(fed)), "next": first,
                "emitted": jnp.asarray(emitted)}

    if not mask_on_host:
        return replayed, jax.jit(lambda prompts, greedy, counts, fed: prefilled(
            *history(prompts, greedy, counts), greedy, counts, fed))

    @as_given
    def fresh(prompts, greedy, counts, fed):
        return prefilled(*history(prompts, greedy, counts), greedy, counts, fed)

    return replayed, fresh


def _assert_drafts_alike(dew, fresh, wide, draw, label: str, *, seeds: int) -> None:
    """Check 1 of the drafts `dew` makes against `fresh`'s, `wide` their float64 truth, over `draw`; and the
    token that opens each (`next`) the same one, read off the draws check 1 evaluated, which holds integers by
    their distance."""
    @as_given
    def truth(*inputs):
        with jax.enable_x64(new_val=True):
            return wide(*inputs)

    evaluated = assert_as_exact(dew, dew_path(fresh), draw, label, seeds=seeds, truth_fn=truth,
                                returns=True)
    for seed, drawn in (evaluated or {}).items():
        ours = {jax.tree_util.keystr(path): leaf for path, leaf in drawn.dew}
        reference = dict(zip(sorted(ours), drawn.reference, strict=True))
        np.testing.assert_array_equal(ours["['next']"], reference["['next']"],
                                      err_msg=f"{label}, seed {seed}")


def assert_replay_drafts_as_a_prefill(model, params, draw, label: str, *, seeds: int,
                                      mask_on_host: bool = False) -> None:
    """The drafter's next draft after one speculative block whose rows kept their own counts (`_arms`'
    replayed) on par with its draft after a fresh prefill of each row's history, from that prefill's float64
    run, and the block's emitted tokens the greedy walk's, each row's count of them (check 1, over `draw`'s
    prompts, counts and fed tokens): two of Dew's programs, held so and not bit for bit."""
    replayed, fresh = _arms(model, params, mask_on_host=mask_on_host)
    with jax.enable_x64(new_val=True):
        _, wide = _arms(model.clone(dtype=jnp.float64), widened(params), mask_on_host=mask_on_host)

    _assert_drafts_alike(replayed, fresh, wide, draw, label, seeds=seeds)


def _chained_arms(model, params, block: int):
    """The drafts along a chain of blocks of `block` candidates, each row keeping its own count of each, in
    two programs over a draw's prompts `[rows, P]`, the target's greedy walk after them, the counts
    `[blocks, rows]` (the target's own first token among them) and the tokens fed back to each draft: the
    logits before each block (`_fed_back`) and the token that opens it (`next`), stacked by block. The first
    decodes, each block's draft reading the windows the prefill and the blocks before it left; the second
    drafts each uncached, from the walk's taps in one call of the target and the tokens before it alone."""
    ops = decode_ops(model, params, 0, 0)

    def chained(prompts, greedy, counts, fed):
        budget, depth = greedy.shape[1] + block, jnp.arange(1, block)[None, :]
        policy = Sampling(temperature=0.0, strategy=Speculative(block=block))
        plan, (state, step, _, *rules) = opened(model, params, prompts, policy, budget, ops)

        def stepped(carry, kept):
            state, step, terminated, origin = carry
            walked = jnp.take_along_axis(greedy, origin[:, None] + depth, axis=1)
            # The walk's own candidates, but the one after a row's count, which the target rejects.
            proposals = jnp.where(depth == kept[:, None], jnp.where(walked == 0, 1, 0), walked)
            drawn = jnp.argmax(state.logits, axis=-1).astype(jnp.int32)
            first = jnp.where(state.pending >= 0, state.pending, drawn)
            drafts = {**_draft(ops, state, first, fed), "next": first}
            left = block_step(state, step, terminated, plan, _controlled(ops, proposals), *rules, budget)
            return (left.state, left.step, left.terminated, origin + kept), drafts

        rows = prompts.shape[0]
        opening = (state, step, jnp.zeros(rows, bool), jnp.zeros(rows, jnp.int32))
        return jax.lax.scan(stepped, opening, counts)[1]

    def whole(prompts, greedy, counts, fed):
        ids = jnp.concatenate([prompts, greedy], axis=1)
        context = draft_taps(model, params, ids)

        def drafted(origin):
            first = jnp.take_along_axis(greedy, origin[:, None], axis=1)[:, 0]
            before = jnp.arange(ids.shape[1])[None, :] < prompts.shape[1] + origin[:, None]
            return {**_fed_back(lambda choose: model.apply(
                params, context, first, decode=False, choose=choose, method="draft",
                coordinates=laid_out(before.shape, valid=before)), fed), "next": first}

        return jax.lax.map(drafted, jnp.cumsum(counts, axis=0) - counts)

    return checked(chained), jax.jit(whole)


def assert_chained_blocks_draft_as_whole_calls(model, params, draw, label: str, *, block: int,
                                               seeds: int) -> None:
    """Every draft along a chain of speculative blocks whose rows keep their own counts on par with the
    uncached draft of its row's history, from that draft's float64 run, each opened by the walk's token
    (`_chained_arms`; check 1, over `draw`'s prompts, walks, counts and fed tokens)."""
    chained, whole = _chained_arms(model, params, block)
    with jax.enable_x64(new_val=True):
        _, wide = _chained_arms(model.clone(dtype=jnp.float64), widened(params), block)

    _assert_drafts_alike(chained, whole, wide, draw, label, seeds=seeds)


def greedy_walk(model, params):
    """The target's greedy walk of `steps` tokens after each of a draw's prompts (`generate` at zero
    temperature, a token a step), as a block's draw reads it (`block_draw`)."""
    def walked(prompts: np.ndarray, steps: int) -> np.ndarray:
        drawn = generate(model, params, ModelInputs(jnp.asarray(prompts)), steps, key=jax.random.key(0),
                         sampling=Sampling(temperature=0.0))
        return np.asarray(drawn.tokens)[:, prompts.shape[1]:].astype(np.int32)

    return walked


def block_draw(walk, rows: np.ndarray, prompt: int, block: int, generator: np.random.Generator):
    """A block's draw from token `rows` `[2, >= prompt + block]`: the prompt, the target's greedy walk of
    `block + 2` tokens after it (`walk`, `greedy_walk`'s), the first row keeping all `block + 1` of the
    block's slots and the second fewer (from two, `generator`'s), and the tokens fed back to the next draft,
    the rows' own after the prompt."""
    prompts = rows[:, :prompt].astype(np.int32)
    counts = np.asarray([block + 1, generator.integers(2, block + 1)], np.int32)
    return prompts, walk(prompts, block + 2), counts, rows[:, prompt:prompt + block].astype(np.int32)
