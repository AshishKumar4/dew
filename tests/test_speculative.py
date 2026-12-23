"""Speculative decoding: the emitted law, and the cache the block leaves behind.

The law is checked on a real model's own draws: a block's tokens, whatever its
draft proposed, are drawn as the target alone draws them, the acceptance, the
residual after a rejection and the bonus together, held to the target's own
chances by the sampling gate (tests/sampling_gate.py). The cache is checked
against greedy sampling on real models: with a zero temperature the target's
point mass wins every rejection, so a block has to emit exactly the greedy
walk, which it can only do if the state it keeps after a rejection is the
state the accepted prefix would have left.
"""


import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import checkify
from model_support import attending, decoder
from reference_error import assert_rows_near

from dew.sampling import Sampling, Speculative, TreeShape, TreeSpeculative, generate


def predictor(kind="attention", **overrides):
    """A tiny decoder that also carries prediction depths."""
    return decoder(kind).clone(**{"max_seq_len": 16, "num_nextn_predict_layers": 1, **overrides})


def longrope_predictor(kind="attention"):
    """`predictor` whose rotary switches tables past its sixth position (LongRoPE), its cached keys
    stale beyond it (`cache_rebuild_position`)."""
    from dew.nn.rope import LongRopeScaling

    return predictor(kind, rope_scaling=LongRopeScaling(short_factor=(1.0, 1.0, 1.0, 1.0),
                                                        long_factor=(2.0, 3.0, 4.0, 5.0),
                                                        original_max_position_embeddings=6))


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


LONGROPE_DRAFTING = {"depth": (longrope_predictor, 1), "drafter": (longrope_drafter, 0)}
"""The decoders that draft across a LongRoPE change, each with the prediction depths a drafting
decode runs (`decode_ops`): a prediction depth's, and a block drafter's, which runs none."""


def greedy_walk(model, params, prompts, steps: int) -> np.ndarray:
    """The greedy walk's `steps` tokens after each of `prompts`: the prompt's prefill, then a token at a
    time, each its last logits' argmax, through the decode the decode loops run (`decode_ops`), one
    compiled step a token."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    ops = decode_ops(model, params, 0, 0)

    def step(state, _):
        token = jnp.argmax(state.logits, axis=-1).astype(prompts.dtype)
        return ops.advance(state, token, jnp.ones(token.shape[0], bool)), token

    @jax.jit
    def walk(prompts):
        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        return jnp.moveaxis(jax.lax.scan(step, state, None, length=steps)[1], 0, 1)

    return np.asarray(walk(prompts))


LONGROPE_CASES = [(np.asarray([[1, 2, 3], [7, 8, 9]], np.int32), 6),
                  (np.asarray([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], np.int32), 2)]
"""Two rows' prompts that cross LongRoPE's change past their third token, and two that start at it, each
with its budget."""


@attending("reference")
@pytest.mark.parametrize("case", range(len(LONGROPE_CASES)))
@pytest.mark.parametrize("kind", ["attention", "recurrent", "dspark"])
def test_speculation_across_a_longrope_rebuild_reproduces_the_greedy_walk(kind, case):
    """A LongRoPE crossing rebuilds every cache the decode keeps (`decode_ops`), a prediction depth's or
    a block drafter's with the trunk's, so speculating across it at zero temperature emits the greedy
    walk (`greedy_walk`). A row whose candidates would cross feeds its block's first token alone and walks
    the one after it (`strategies.block_step`), crossing in the block's one verify; a prompt that starts so
    walks a token a block and still fills its budget. Each case a test of its own, its programs its own
    (ledger 3892: DSpark's two took 168 s in one test)."""
    model, params = longrope_speculator(kind)
    held, steps = LONGROPE_CASES[case]
    prompts = jnp.asarray(held)
    speculated = generate(model, params, prompts, steps, key=jax.random.key(1),
                          sampling=Sampling(temperature=0, strategy=Speculative(block=3)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens)[:, prompts.shape[1]:],
                                  greedy_walk(model, params, prompts, steps))
    np.testing.assert_array_equal(np.asarray(speculated.lengths), steps)


def controlled_depths(ops, walk: jax.Array, prompt: int, wrong: jax.Array):
    """`ops` whose prediction depth drafts the target's greedy walk `walk` `[rows, places]` after a prompt
    of `prompt` tokens, but a token off it at each response place a row's `wrong` `[rows, places]` marks,
    which the target refuses, so each row keeps its own count of each block: each draft's logits all -inf
    but its candidate's, its states and caches its own."""
    propose = ops.propose

    def controlled(state, hidden, tokens, embeds, valid, positions, depth, phase):
        state, logits, states = propose(state, hidden, tokens, embeds, valid, positions, depth, phase)
        if phase != "draft":
            return state, logits, states
        # The candidate after the token fed at `positions` sits at the response place past it.
        place = jnp.clip(positions + 1 - prompt, 0, walk.shape[1] - 1)
        rows = jnp.arange(walk.shape[0])[:, None]
        token = jnp.where(wrong[rows, place], (walk[rows, place] + 1) % logits.shape[-1], walk[rows, place])
        picked = jnp.arange(logits.shape[-1]) == token[..., None]
        return state, jnp.where(picked, 0.0, -jnp.inf).astype(logits.dtype), states

    return dataclasses.replace(ops, propose=controlled)


@attending("reference")
@pytest.mark.parametrize("kind", ["attention", "recurrent", "parallel", "fused", "fused one-tap"])
def test_a_block_keeps_what_its_one_verify_accepts_and_emits_the_greedy_walk(kind, request):
    """A block feeds each row's pending token and its candidates to the target once (`block_step`) and
    keeps the states after the tokens it accepts (`DecodeOps.commit`): at zero temperature, its prediction
    depth drafting the greedy walk but where a row's pattern puts a token off it (no candidate, every third
    place, every candidate), so the rows keep their own counts of each block, every row emits the greedy
    walk (`greedy_walk`), a gated delta net's state and convolution window, and a Mamba-2 branch's beside
    attention, each as its accepted tokens left it, a fused token's verify (`delta_decode="fused"`, its state
    written once and its accepted tokens folded at the commit, `FusedSteps`, row 19341) too; and a block runs
    the target once (row 17289)."""
    import contextlib

    from dew.nn.inputs import ModelInputs
    from dew.nn.kernels import generation
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.sampling import decoding
    from dew.sampling.decoding import StepState
    from dew.sampling.strategies import block_step
    from dew.sampling.text import decode_ops, prefill_state

    if kind.startswith("fused"):
        # A gated delta net at a head's widths its fused decode kernel takes, interpreted off a GPU; one of a
        # one-tap conv, whose fold steps a token at a time, its history none (`recurrence._one_tap`).
        stack = contextlib.ExitStack()
        request.addfinalizer(stack.close)
        stack.enter_context(generation.chosen(delta_decode="fused"))
        model = predictor(mixer=GatedDeltaNetMixer(
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128,
            linear_value_head_dim=128, **({"linear_conv_kernel_dim": 1} if kind == "fused one-tap" else {})))
    else:
        model = predictor(kind)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32)
    (rows, prompt), steps, block = prompts.shape, 8, 3
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    walk = greedy_walk(model, params, prompts, steps + block)
    places = np.arange(walk.shape[1])
    wrong = np.stack([np.zeros(places.shape, bool), places % 3 == 1, np.ones(places.shape, bool)])
    plan = Speculative(block=block)
    transforms, finishing, _ = Sampling(temperature=0.0, strategy=plan).components()
    chain, finish = decoding.chain(transforms), decoding.finish(finishing)
    verified = []

    def ops_of():
        ops = controlled_depths(decode_ops(model, params, 0, 1), jnp.asarray(walk), prompt,
                                jnp.asarray(wrong))

        def counted(*args, **options):
            verified.append(options)
            return ops.verify(*args, **options)

        return dataclasses.replace(ops, verify=counted)

    def opened(prompts):
        ops = ops_of()
        state, real = prefill_state(model, params, ModelInputs(prompts), ops)
        start = StepState(tokens=jnp.concatenate([prompts, jnp.zeros((rows, steps), jnp.int32)], axis=1),
                          valid=jnp.concatenate([jnp.ones(prompts.shape, bool),
                                                 jnp.zeros((rows, steps), bool)], axis=1),
                          step=jnp.zeros(rows, jnp.int32), active=real,
                          keys=jax.random.split(jax.random.key(0), rows), prompt_width=prompt)
        return ops, state, start

    def speculated(prompts):
        ops, state, start = opened(prompts)
        return plan(state, start, ops, chain, finish, steps, 1).tokens

    error, tokens = jax.jit(checkify.checkify(speculated, errors=checkify.user_checks))(prompts)
    error.throw()
    np.testing.assert_array_equal(np.asarray(tokens), walk[:, :steps])
    verified.clear()

    def one_block(prompts):
        ops, state, start = opened(prompts)
        return block_step(state, start, jnp.zeros(rows, bool), plan, ops, chain, finish, steps).tokens

    jax.eval_shape(checkify.checkify(one_block, errors=checkify.user_checks), prompts)
    assert [options.get("staging") for options in verified] == [True]


def longrope_speculator(kind: str):
    """`kind`'s model whose rotary changes tables past its sixth position, and its variables."""
    model = longrope_drafter() if kind == "dspark" else longrope_predictor(kind)
    return model, jax.jit(model.init)(jax.random.key(0), jnp.asarray(LONGROPE_CASES[0][0]))


def stretch_verified(model, params, depths):
    """The state and logits a stretch verified from a prompt's prefill leaves (`DecodeOps.verify`), the
    decode running `depths` prediction depths, compiled once."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    ops = decode_ops(model, params, 0, depths)

    @jax.jit
    def verified(prompts, stretch):
        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        return ops.verify(state, stretch, jnp.ones(stretch.shape, bool))[:2]

    return verified


CROSSING_SEEDS = {"depth": 8, "drafter": 8}
"""The crossing checks' declared draws of prompts and stretches (check 1), each decoder's the most
either check took, sized by `seeds_for` paired on armada."""


@attending("reference")
@pytest.mark.parametrize("drafting", LONGROPE_DRAFTING)
def test_a_block_across_a_longrope_change_answers_each_token_as_the_walk_does(drafting):
    """A stretch verified from before LongRoPE's change to past it answers each of its tokens as the
    walk a token at a time does (`decode_ops`): the one that reaches the change at the short table over
    the cache as it stands, those past it from the history rebuilt at the long, each token's logits as
    near the walk's float64 run as the walk's own (check 1, over drawn prompts and stretches)."""
    from reference_error import as_given, assert_as_exact, widened

    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    build, depths = LONGROPE_DRAFTING[drafting]
    model = build()
    params = jax.jit(model.init)(jax.random.key(0), jnp.ones((2, 3), jnp.int32))

    def walk(model, params):
        """The prompt's prefill, then the stretch a token at a time, each token's logits."""
        ops = decode_ops(model, params, 0, depths)

        def advanced(state, token):
            state = ops.advance(state, token, jnp.ones(token.shape[0], bool))
            return state, state.logits

        @jax.jit
        def walked(prompts, stretch):
            # One token a step of a loop, as the decode's own loop carries its state: one program of a
            # step, whatever the stretch.
            state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
            return jnp.moveaxis(jax.lax.scan(advanced, state, stretch.T)[1], 0, 1)

        return lambda prompts, stretch: np.asarray(walked(jnp.asarray(prompts), jnp.asarray(stretch)))

    verified = stretch_verified(model, params, depths)

    with jax.enable_x64(new_val=True):
        wide = walk(model.clone(dtype=jnp.float64), widened(params))

    @as_given
    def truth(prompts, stretch):
        with jax.enable_x64(new_val=True):
            return wide(prompts, stretch)

    def draw(seed):
        # Five prompt tokens, so the stretch's first reaches the change at the sixth and the rest pass it.
        rng = np.random.default_rng([0x1899, 1, seed])
        return tuple(rng.integers(1, model.vocab_size, (2, width)).astype(np.int32) for width in (5, 3))

    assert_as_exact(as_given(lambda prompts, stretch: np.asarray(verified(prompts, stretch)[1])),
                    as_given(walk(model, params)), draw, f"a {drafting}'s block across a LongRoPE change",
                    seeds=CROSSING_SEEDS[drafting], truth_fn=truth)


@attending("reference")
@pytest.mark.parametrize("kind", ["recurrent"])
def test_tree_speculation_across_a_longrope_rebuild_reproduces_the_greedy_walk(kind):
    """A tree drafted by a prediction depth's picks or by a block drafter's, a pass a leaf's path
    (`chain_tree`), verified across a LongRoPE crossing at zero temperature, emits the greedy walk: a row
    whose tree would cross the change keeps none of it and walks its block's one token, as a chain's
    block does (`test_speculation_across_a_longrope_rebuild_reproduces_the_greedy_walk`)."""
    model, params = longrope_speculator(kind)
    held, steps = LONGROPE_CASES[0]
    prompts = jnp.asarray(held)
    speculated = generate(model, params, prompts, steps, key=jax.random.key(1),
                          sampling=Sampling(temperature=0, strategy=TreeSpeculative(TreeShape.widths(2, 1))))
    np.testing.assert_array_equal(np.asarray(speculated.tokens)[:, prompts.shape[1]:],
                                  greedy_walk(model, params, prompts, steps))
    np.testing.assert_array_equal(np.asarray(speculated.lengths), steps)


LAW_ROWS, LAW_SEEDS, LAW_TEMPERATURE = 512, 8, 4.0
"""The law's draws: each seed a call of `LAW_ROWS` copies of one prompt, every row drawn apart, at a
temperature that spreads the tiny decoder's chances over every token, so each pair is drawn often enough
to be counted (`sampling_gate.FEWEST_EXPECTED`)."""


@pytest.mark.parametrize("plan, top", [(Speculative(block=3), None), (Speculative(block=3), 5),
                                       (Speculative(block=4, price=0.1), None)],
                         ids=["whole", "top-k", "priced"])
def test_a_blocks_first_two_tokens_are_drawn_as_the_target_draws_them(plan, top):
    """Speculation changes how a token is drawn, never its law: a block's first two tokens, the target's
    own draw and the one its draft proposed after it (accepted at the ratio of the two distributions or
    replaced from their difference), are drawn as the target alone draws them, the pair at the chance the
    target's float64 run gives the first token times the second's given it, over every pair of a 13-token
    vocabulary, or of the likeliest `top` a top-k keeps (the sampling gate); and so where a row drafts by its
    own depth, short of the plan's block. The draft is the model's own prediction depth, untrained, so it
    proposes off the target's law and the acceptance has to undo it."""
    from sampling_gate import assert_draws_as_declared

    model = predictor()
    prompt, params, chances = pair_law(model, top)
    vocab, kept = model.vocab_size, chances > 0
    rows = jnp.broadcast_to(prompt, (LAW_ROWS, 3))

    def counts(seed):
        drawn = generate(model, params, rows, 2, key=jax.random.key(seed),
                         sampling=Sampling(temperature=LAW_TEMPERATURE, top_k=top, strategy=plan))
        tokens = np.asarray(drawn.tokens)[:, 3:5]
        pairs = np.bincount(tokens[:, 0] * vocab + tokens[:, 1], minlength=vocab * vocab)
        assert not pairs[~kept].any()
        return pairs[kept]

    assert_draws_as_declared(counts, chances[kept], "a speculative block's first two tokens", seeds=LAW_SEEDS)


@pytest.mark.parametrize("top, p", [(3, None), (3, 0.7), (1, None), (13, None)])
def test_a_draft_of_a_chains_few_tokens_and_what_a_rejection_draws_make_the_targets_law(top, p):
    """A draft under a top-k proposes among exactly `k` tokens, the first places of scores tied at the cutoff,
    where the target keeps every one tied: taken at the ratio of the two and replaced, where turned down, by
    the target's less the draft's (`strategies.less`), each token comes at the target's own chance (arXiv
    2211.17192, algorithm 1), over scores of a few values, most of them tied, and with a top-p after it. A
    row that turned none down reads the target's own."""
    from dew.sampling import decoding
    from dew.sampling.decoding import StepState, TopK, TopP
    from dew.sampling.strategies import less

    transforms = decoding.chain(decoding.components([TopK(top), *([] if p is None else [TopP(p)])]))
    scores = np.random.default_rng(0).integers(0, 4, (2, 64, 13)).astype(np.float32) / 2
    step = StepState(jnp.zeros((64, 1), jnp.int32), jnp.ones((64, 1), bool), jnp.zeros(64, jnp.int32),
                     jnp.ones(64, bool), jax.random.split(jax.random.key(0), 64))
    target, kept = transforms(step, jnp.asarray(scores[0])), transforms.kept(step, jnp.asarray(scores[1]))
    assert kept is not None and kept.ids.shape == (64, top)
    q = np.zeros((64, 13))
    np.put_along_axis(q, np.asarray(kept.ids), np.asarray(jax.nn.softmax(kept.scores), np.float64), axis=1)
    law = np.asarray(jax.nn.softmax(target), np.float64)
    taken = np.minimum(q, law)
    replaced = np.asarray(jax.nn.softmax(less(target, kept, jnp.ones(64, bool))), np.float64)
    assert_rows_near(taken + (1 - taken.sum(axis=1, keepdims=True)) * replaced, law, "a block's law",
                     scaled=1e-6)
    np.testing.assert_array_equal(less(target, kept, jnp.zeros(64, bool)), target)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("rows_axis", ["Explicit", "Auto"])
@pytest.mark.parametrize("top, p", [(3, None), (3, 0.7), (1, None), (60, None)])
def test_a_draft_over_a_split_vocabulary_holds_the_tokens_it_holds_off_the_mesh(top, p, rows_axis):
    """A draft under a top-k over logits an Explicit axis splits by vocabulary, the rows' axis Explicit too or
    Auto (row 19575: it held the whole vocabulary there): the tokens and scores it holds off the mesh, scores
    tied across the shards and a `k` wider than one of them among them, and the target less it as it is there
    in the rows that turned a candidate down, each shard correcting its own tokens. No collective is as wide
    as a shard of a row's vocabulary where the draft's tokens are few."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P

    from dew.sampling import decoding
    from dew.sampling.decoding import StepState, TopK, TopP
    from dew.sampling.strategies import less
    from dew.telemetry import hlo

    width = 104
    transforms = decoding.chain(decoding.components([TopK(top), *([] if p is None else [TopP(p)])]))
    scores = np.random.default_rng(0).integers(0, 9, (2, 8, width)).astype(np.float32) / 2
    step = StepState(jnp.zeros((8, 1), jnp.int32), jnp.ones((8, 1), bool), jnp.zeros(8, jnp.int32),
                     jnp.ones(8, bool), jax.random.split(jax.random.key(0), 8))
    rejected = jnp.arange(8) % 3 > 0

    def drafted(target, proposed):
        kept = transforms.kept(step, proposed)
        assert kept is not None and kept.ids.shape == (8, top)
        return kept, less(target, kept, rejected)

    alone = drafted(*map(jnp.asarray, scores))
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), axis_types=(AxisType[rows_axis], AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        split = [jax.device_put(each, NamedSharding(mesh, P("data", "tensor"))) for each in scores]
        run = jax.jit(drafted)
        compiled = run.lower(*split).compile()
        found = run(*split)
    np.testing.assert_array_equal(found[0].ids, alone[0].ids)
    np.testing.assert_array_equal(found[0].scores, alone[0].scores)
    assert_rows_near(np.asarray(jax.nn.softmax(jnp.asarray(np.asarray(found[1])))),
                     np.asarray(jax.nn.softmax(alone[1])), "the target less the draft", scaled=1e-6)
    accepted = ~np.asarray(rejected)
    np.testing.assert_array_equal(np.asarray(found[1])[accepted], np.asarray(alone[1])[accepted])
    if top < 10:
        widest = [max(shape.dimensions, default=1) for module in hlo.compiled_modules(compiled)
                  for each in hlo.instructions(module) if each.opcode.startswith(("all-gather", "all-reduce"))
                  for shape in (each.proto.shape, *each.proto.shape.tuple_shapes)]
        assert widest and max(widest) < width // 2, widest


@pytest.mark.parametrize("top", [1, 3, 13])
def test_a_rejection_with_nothing_left_of_the_target_draws_as_the_target(top):
    """A draft alike to the target leaves nothing of it once taken away, or a rounding's sliver of some token
    of its own, so a row a rounding rejects in still holds a distribution over the target's tokens to draw
    from, the target's own where nothing at all is left, as a one-token draft leaves."""
    from dew._distributions import wellformed
    from dew.sampling import decoding
    from dew.sampling.decoding import StepState, TopK
    from dew.sampling.strategies import less

    transforms = decoding.chain([TopK(top)])
    rng = np.random.default_rng(0)
    # No two scores of a row alike, so the target keeps the draft's own tokens and none beside them.
    scores = jnp.asarray(rng.permuted(np.tile(np.arange(13, dtype=np.float32) / 3, (64, 1)), axis=1))
    step = StepState(jnp.zeros((64, 1), jnp.int32), jnp.ones((64, 1), bool), jnp.zeros(64, jnp.int32),
                     jnp.ones(64, bool), jax.random.split(jax.random.key(0), 64))
    target, kept = transforms(step, scores), transforms.kept(step, scores)
    assert kept is not None
    alike = kept._replace(scores=jnp.take_along_axis(target, kept.ids, axis=1))
    replaced = less(target, alike, jnp.ones(64, bool))
    assert jnp.all(wellformed(replaced))
    assert not jnp.any(jnp.isfinite(replaced) & ~jnp.isfinite(target))
    if top == 1:
        np.testing.assert_array_equal(replaced, target)


def test_a_draft_under_a_top_k_draws_among_its_few_tokens():
    """A block of four under a top-k draws noise for the vocabulary twice, the target's first token and the
    one that ends the block, and for each candidate its draft proposes over the `k` alone; without a top-k,
    for every one of them over the vocabulary."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.sampling.decoding import TopK

    model = predictor()
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompt)

    def widths(*logits) -> list[int]:
        block = block_program(model, params, prompt.shape, Speculative(block=4), logits)
        traced = jax.make_jaxpr(block)(prompt)
        drawn = [equation.outvars[0].aval for equation in programs.equations(traced.jaxpr)
                 if equation.primitive.name == "random_bits"]
        return [bits.shape[-1] for bits in drawn if isinstance(bits, ShapedArray) and bits.shape]

    few, whole = widths(TopK(5)), widths()
    assert few.count(model.vocab_size) == 2 and few.count(5) == 3, few
    assert whole.count(model.vocab_size) == 5, whole


def pair_law(model, top: int | None = None):
    """A prompt of three tokens, `model`'s parameters drawn over it, and the chance of each pair of the
    two tokens after it (`[V * V]`, the first's id times V plus the second's) at `LAW_TEMPERATURE`, from
    the model's float64 run, of its likeliest `top` tokens where given: the law a speculative strategy's
    first two draws are held to."""
    from reference_error import widened

    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompt)
    vocab = model.vocab_size
    with jax.enable_x64(new_val=True):
        wide, wide_params = model.clone(dtype=jnp.float64), widened(params)

        def chances(scores):
            least = -jnp.inf if top is None else jax.lax.top_k(scores, top)[0][..., -1:]
            return jax.nn.softmax(jnp.where(scores < least, -jnp.inf, scores) / LAW_TEMPERATURE, axis=-1)

        first = chances(wide.apply(wide_params, prompt)[0, -1])
        pairs = jnp.concatenate([jnp.broadcast_to(prompt, (vocab, 3)), jnp.arange(vocab)[:, None]], axis=1)
        second = chances(wide.apply(wide_params, pairs)[:, -1])
        return prompt, params, np.asarray(first[:, None] * second).reshape(-1)


def test_a_prediction_depths_final_norm_is_its_own_whatever_the_trunks():
    """A prediction depth norms its output before the shared head as its own setting says (`mtp_final_norm`),
    whatever the trunk's `final_norm`: a trunk with none keeps its depth's norm, and a depth stated normless
    (Qwen4-Exp's) holds none (row 17290's review: the depth's norm followed the trunk's, a run's learned depth
    norm dropped on its resume)."""
    ids = jnp.zeros((1, 4), jnp.int32)

    def normed(**fields) -> bool:
        params = jax.eval_shape(predictor("attention", **fields).init, jax.random.key(0), ids)["params"]
        return "final_norm" in params["mtp_0"]

    assert normed(final_norm=False) and not normed(mtp_final_norm=False)


def test_a_media_decoder_over_streams_drafts_from_the_streams_its_prediction_depth_reads():
    """A media-reading decoder (`MultimodalTransformer`) whose text decoder carries Qwen4-Exp's gated residual
    streams, its prediction depth over streams of its own (`mtp_hyper_connections`), hands the depth the
    uncollapsed streams (`hidden_and_mtp_inputs`): its init draws the depth over them, its speculative decode
    drafts with the depth and emits the greedy walk, and its objective trains the depth from the streams its
    forward sows (`prediction_inputs/states`) (row 17376: the wrapper handed on the collapsed states)."""
    from flax import linen as nn

    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective

    streams = HyperConnections(hc_mult=2, head="gated", hc_lowrank=4)
    text = predictor("attention", hyper_connections=streams, mtp_hyper_connections=streams, pre_norms=False,
                     final_norm=False, mtp_final_norm=False)
    model = MultimodalTransformer(
        text, SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, image_size=8,
                           patch_size=4),
        GemmaProjector(text_width=16, patches_per_side=2, tokens_per_side=1), family="gemma3",
        image_token_id=1)
    prompts = jnp.asarray([[2, 3, 4], [5, 6, 7]], jnp.int32)
    params = nn.unbox(jax.jit(model.init)(jax.random.key(0), prompts))
    speculated = generate(model, params, prompts, 6, key=jax.random.key(0),
                          sampling=Sampling(temperature=0, strategy=Speculative(block=3)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens)[:, prompts.shape[1]:],
                                  greedy_walk(model, params, prompts, 6))
    objective = LMObjective(model, prompts.shape[1] - 1, mtp_weight=0.5)
    step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=None)
    grads = jax.grad(lambda params: objective.scalar_loss(params, {"text": prompts}, step)[0])(params)
    depth = grads["params"][model.wraps]["mtp_0"]
    assert all(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(depth["hc_head"]))


def test_a_cross_attending_decoder_drafting_with_its_depth_emits_its_greedy_walk():
    """A decoder reading a context through cross-attention and drafting with its prediction depth
    (`Speculative`) emits the walk it draws a token at a time: its staged verify writes no document counter
    a continuation of one document leaves as it stands (`cross_attention._held`; row 17417: the verify wrote
    the row's last document after its last token alone, which a staged call refuses, at its first block)."""
    from flax import linen as nn

    from dew.nn.cross_attention import CrossAttention
    from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs

    model = predictor("attention", cross_attention=CrossAttention(layer_ids=(0,), context_length=4,
                                                                  context_features=6))
    params = nn.unbox(model.init(jax.random.key(0), jnp.ones((2, 3), jnp.int32)))
    # Its blocks' gates away from zero, so the context moves the draws.
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: jnp.full_like(leaf, 0.8) if path[-1].key.startswith("alpha_") else leaf, params)
    rng = np.random.default_rng(17417)
    inputs = ModelInputs(jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32), conditioning={
        CONTEXT: jnp.asarray(rng.standard_normal((2, 4, 6)), jnp.float32),
        CONTEXT_LENGTHS: jnp.asarray([4, 2], jnp.int32)})

    def drawn(**strategy) -> np.ndarray:
        return np.asarray(generate(model, params, inputs, 6, key=jax.random.key(0),
                                   sampling=Sampling(temperature=0, **strategy)).tokens)

    np.testing.assert_array_equal(drawn(strategy=Speculative(block=3)), drawn())


def test_a_row_holding_its_pending_token_draws_no_opening_token():
    """A row whose last block left its token pending (`DecoderState.pending`) feeds it as its block's first
    candidate and draws none at the block's opening: under a chain no draw of which repeats a token
    (`NoRepeatNGram(1)` after `TopK(1)`), the opening draw from the logits before the pending token, over a
    history already holding it, was left nothing to draw and refused, though its draw was discarded (row
    17289's review). A decoder whose every layer is silent, its stream the token's embedding, and whose
    head reads each token as the next, walks without a repeat, and its speculative walk draws its tokens."""
    from flax import linen as nn

    from dew.sampling.decoding import NoRepeatNGram, TopK

    model = predictor("attention", tie_embeddings=False)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    drawn_params = nn.unbox(jax.jit(model.init)(jax.random.key(0), prompts))["params"]
    # Every layer and depth silent but its norms, its stream the token's embedding, a row a token.
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf if "scale" in jax.tree_util.keystr(path) else jnp.zeros_like(leaf),
        drawn_params)
    tokens = jnp.eye(model.vocab_size, model.emb_features)
    params["embed_tokens"]["embedding"] = tokens
    params["lm_head"]["kernel"] = jnp.roll(tokens, 1, axis=0).T
    sampling = Sampling(logits=(TopK(1), NoRepeatNGram(1)))
    walked = generate(model, {"params": params}, prompts, 6, key=jax.random.key(1), sampling=sampling)
    # Each token's successor, its row's history holding none of them.
    np.testing.assert_array_equal(np.asarray(walked.tokens)[:, 3:], prompts[:, -1:] + np.arange(1, 7))
    speculated = generate(model, {"params": params}, prompts, 6, key=jax.random.key(1),
                          sampling=dataclasses.replace(sampling, strategy=Speculative(block=2)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens), np.asarray(walked.tokens))


def block_program(model, params, shape, plan, logits, *, depths=None, budget: int = 4):
    """One speculative block of a prompt's rows, `shape` of them by their width, under the chain `logits`,
    each row drafting as deep as `depths` says where given, as a function of the prompts: its checks' error,
    its tokens `[rows, block + 1]` and which of them it emitted."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling import decoding
    from dew.sampling.decoding import StepState
    from dew.sampling.strategies import block_step, drafting_state
    from dew.sampling.text import decode_ops, drafting_depths, prefill_state

    transforms, finishing, _ = Sampling(logits=logits, strategy=plan).components()
    ops = decode_ops(model, params, 0, drafting_depths(model, plan))
    rows, width = shape

    def drawn(prompts):
        state, real = prefill_state(model, params, ModelInputs(prompts), ops)
        state = drafting_state(state, plan)
        if depths is not None:
            state = dataclasses.replace(state, acceptance=jnp.asarray(
                [[0, 0, depth] for depth in depths], jnp.float32))
        row = StepState(tokens=jnp.pad(prompts, ((0, 0), (0, budget))),
                        valid=jnp.pad(jnp.ones(prompts.shape, bool), ((0, 0), (0, budget))),
                        step=jnp.zeros(rows, jnp.int32), active=real,
                        keys=jax.random.split(jax.random.key(0), rows), prompt_width=width,
                        budget=jnp.full(rows, budget, jnp.int32))
        block = block_step(state, row, jnp.zeros(rows, bool), plan, ops, decoding.chain(transforms),
                           decoding.finish(finishing), budget)
        return block.tokens, block.kept

    return checkify.checkify(drawn, errors=checkify.user_checks)


def one_block(model, params, prompts, plan, logits, *, depths=None):
    """The tokens and the emitted ones of `block_program` over `prompts`."""
    program = block_program(model, params, prompts.shape, plan, logits, depths=depths)
    error, (tokens, kept) = jax.jit(program)(prompts)
    error.throw()
    return np.asarray(tokens), np.asarray(kept)


def test_a_row_past_its_own_draft_draws_as_an_active_row_beside_one_that_drafts_deeper():
    """A row that drafts one token, in a block as wide as the row beside it drafts: the token it draws after
    its own is drawn by a chain that sees the row active, as the walk's is (row 19431: it saw the row idle
    past its own draft, so a guided or penalized row drew there by a free row's scores)."""
    from flax import struct

    from dew.sampling.decoding import TopK

    @struct.dataclass
    class NextWhereDrawing:
        """The scores of each token's successor in a row still drawing, its own in one that is not."""

        def __call__(self, state, logits):
            return jnp.where(state.active[:, None], jnp.roll(logits, 1, axis=-1), logits)

    model = predictor()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    logits = (NextWhereDrawing(), TopK(1))
    walked = np.asarray(generate(model, params, prompts, 4, key=jax.random.key(1),
                                 sampling=Sampling(logits=logits)).tokens)[:, 3:]
    tokens, kept = one_block(model, params, prompts, Speculative(block=3, price=0.5), logits, depths=(1, 3))
    assert kept[0].sum() == 2 and kept[1].sum() >= 2
    for row in range(2):
        emitted = tokens[row][kept[row]]
        np.testing.assert_array_equal(emitted, walked[row, :len(emitted)])


def test_a_block_runs_its_chain_once_a_distribution():
    """A speculative block of four runs its chain over the four scores its candidates are judged by, the one
    its last token is drawn from and the three it drafted by, no draft's again for the token a rejection
    draws (row 19437: a filter over the vocabulary run twice)."""
    from flax import struct

    runs = []

    @struct.dataclass
    class Counted:
        """Scores as they are, each run counted as it is traced."""

        def __call__(self, state, logits):
            runs.append(logits.shape)
            return logits

    model = predictor()
    prompts = jnp.asarray([[1, 2, 3]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    one_block(model, params, prompts, Speculative(block=4), (Counted(),))
    assert len(runs) == 8


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _Counted:
    """Kept steps (`staged_steps.FoldsSteps`) whose fold adds ten a kept token to the state it starts from,
    recording each run of it, and whose rows fed their `valid` tokens."""

    valid: jax.Array

    @property
    def fed(self) -> jax.Array:
        return jnp.sum(self.valid, axis=-1)

    def folded(self, leaves, kept):
        jax.debug.callback(lambda kept: _FOLDS.append(np.asarray(kept)), kept)
        (state,) = leaves
        return (state + 10.0 * kept[:, None],)


_FOLDS: list = []


def test_a_commit_folds_the_rows_that_keep_a_part_of_what_they_fed():
    """A commit of a staged call's kept steps (`staged_steps.committed`, `folded_leaves`): a row
    keeping none of its tokens holds what it held, one keeping every token it fed (a budget-limited row's
    two of a three-wide block among them) or rebuilt (`whole`) what the call left, and the rest their fold,
    which runs over theirs alone (every other row's count none) and not at all where no row keeps a part
    (row 19341's review: a row's extent was read off the block's width, the fold handed every row's count
    and run for every block)."""
    from dew.nn.staged_steps import STEPS, Folding, committed

    valid = jnp.asarray([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1]], bool)
    before, after = ({"layer": {"state": jnp.full((5, 2), value)}} for value in (0.0, 99.0))
    steps = {"layer": {STEPS: Folding(_Counted(valid), ("state",))}}
    whole = jnp.asarray([False, False, False, False, True])

    def kept(*counts):
        _FOLDS.clear()
        state = committed(before, after, steps, jnp.asarray(counts), whole)["layer"]["state"]
        jax.effects_barrier()
        return np.asarray(state[:, 0]), [list(each) for each in _FOLDS]

    state, folds = kept(0, 2, 1, 3, 1)
    np.testing.assert_array_equal(state, [0.0, 99.0, 10.0, 99.0, 99.0])
    assert folds == [[0, 0, 1, 0, 0]], folds
    state, folds = kept(0, 2, 3, 3, 1)
    np.testing.assert_array_equal(state, [0.0, 99.0, 99.0, 99.0, 99.0])
    assert folds == [], folds


def test_a_staged_verify_takes_the_fused_token_where_a_lone_tokens_wave_would_not():
    """On a B300 (148 SMs), a gated delta net's state of 8 rows by 32 value heads 128 wide fills more than
    a wave: a decode call's one token runs the step alone, and a staged call's tokens (a verify's) the fused
    token, which steps them in one launch, each state read and written once a call (row 19394: a staged
    call chose as a lone token does, and ran a launch a token)."""
    from dew._rime import composites as rime_composites
    from dew.nn.kernels import generation
    from dew.nn.linear import decode_kernel

    state = jax.ShapeDtypeStruct((8, 32, 128, 128), jnp.float32)
    step_kernel = "rime" if rime_composites.rime_composites_supported() else "step"
    with generation.assumed("sm103"):
        assert decode_kernel(state, groups=16, fuses=True) == step_kernel
        assert decode_kernel(state, groups=16, fuses=True, tokens=4) == "fused"


def _committing(model):
    """A staged verify of each row's tokens (`DecodeOps.verify`) and the commit keeping the first `kept` of
    them (`DecodeOps.commit`), its cache, as one program of `(params, state, tokens, kept)`."""
    from dew.sampling.text import decode_ops

    def committing(params, state, tokens, kept):
        ops = decode_ops(model, params, 0, None)
        after = ops.verify(state, tokens, jnp.ones(tokens.shape, bool), rebuilds=False, staging=True)[0]
        return ops.commit(state, after, kept).cache

    return committing

def test_a_one_tap_staged_verify_and_its_commit_step_their_tokens_in_one_launch():
    """A gated delta net of a one-tap conv (`linear_conv_kernel_dim=1`, no history between its tokens), its
    fused token named, lowered for an sm103: a staged verify of three tokens and a commit folding a part of
    them each step their tokens in one launch a layer (`recurrence_steps`, the commit's state-only), every
    token's conv scaled first, and none a launch a token (row 19462: its zero-width history held no block,
    and each token ran a launch of its own, the state read and written a token)."""
    from dew.nn.inputs import ModelInputs
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import reached_calls
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.sampling.text import decode_ops, prefill_state

    mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128,
                               linear_value_head_dim=128, linear_conv_kernel_dim=1)
    model = decoder().clone(mixer=mixer, max_seq_len=16)
    rows, block = 4, 3
    ids = jnp.ones((rows, 8), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    state = jax.eval_shape(lambda params: prefill_state(model, params, ModelInputs(ids),
                                                        decode_ops(model, params, 0, None))[0], params)

    committing = _committing(model)

    with generation.assumed("sm103"), generation.chosen(delta_decode="fused"):
        lowered = jax.jit(committing).trace(params, state, jnp.zeros((rows, block), jnp.int32),
                                            jnp.ones(rows, jnp.int32)).lower(lowering_platforms=("cuda",))
    names = sorted({call.name.split("__l")[0] for call in reached_calls(lowered) if call.kind == "mosaic_gpu"
                    and call.name.startswith("recurrence_step")})
    assert names == ["recurrence_steps", "recurrence_steps_state"], names

def test_a_staged_verify_runs_each_token_through_the_decode_tokens_kernel():
    """A staged call's tokens (a speculative block's one verify, `kv_cache.staged`) run through the fused
    step a decode token takes on a GPU (`held_scan`'s `token`, `decode_kernel`), every token of the call in
    its one launch a layer (`recurrence.steps`), not a launch a token: lowered for an sm103, the verify
    reaches as many launches that read the layer's state, its conv's history and taps as a decode token
    does (the token's Rime's staged step of it where Rime takes it, `recurrence._rime_staged`; the verify's,
    keeping its last state alone, the template's, which writes it once), each over the whole call's tokens,
    and every other launch the token reaches, the same kernel (its name and its module) over the same typed
    operands and results; the fused step named for both (`delta_decode`, whose preference is the step
    alone) (row
    17289's review: its tokens ran the portable recurrence or the stepped rule alone, the decode token's
    fused kernel switched off by the staging; row 17420: a launch's target and shapes alone matched another
    kernel's of them, and a launch no run reaches counted; row 17467: the selector's step, which reads the
    state alone, ran in both)."""
    import collections

    from dew.nn.inputs import ModelInputs
    from dew.nn.kernels import generation
    from dew.nn.kernels.lowered import reached_calls
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer
    from dew.sampling.text import decode_ops, prefill_state

    # A gated delta net at a head's widths its fused decode kernel takes.
    mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128,
                               linear_value_head_dim=128)
    model = decoder().clone(mixer=mixer, max_seq_len=16)
    # Two tokens, one fewer than its conv holds, so no operand of the history's stands for the tokens'.
    rows, block = 4, 2
    ids = jnp.ones((rows, 8), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    state = jax.eval_shape(lambda params: prefill_state(model, params, ModelInputs(ids),
                                                        decode_ops(model, params, 0, None))[0], params)

    def decoded(params, state, token):
        return decode_ops(model, params, 0, None).advance(state, token, jnp.ones(rows, bool)).logits

    def verified(params, state, tokens):
        return decode_ops(model, params, 0, None).verify(state, tokens, jnp.ones(tokens.shape, bool),
                                                         rebuilds=False, staging=True)[1]

    committing = _committing(model)

    calls = []
    with generation.assumed("sm103"), generation.chosen(delta_decode="fused"):
        for step, width in ((decoded, ()), (verified, (block,)), (committing, (block,))):
            given = (jnp.zeros((rows, *width), jnp.int32),
                     *((jnp.ones(rows, jnp.int32),) if step is committing else ()))
            lowered = jax.jit(step).trace(params, state, *given).lower(lowering_platforms=("cuda",))
            # Each Mosaic or Rime launch some run reaches (every arm of a conditional, none behind a loop of
            # no trips) by its kernel's name and module and the typed arrays it reads and returns.
            calls.append(collections.Counter((call.name, call.ir, call.signature)
                                             for call in reached_calls(lowered)
                                             if call.kind in ("mosaic_gpu", "rime")))
    token, staged, commit = calls
    # The layer's state `[B, Hv, Dk, Dv]`, its conv's history `[B, taps - 1, width]` and its taps `[width,
    # taps]`, which the fused step reads beside the token's gates and norm, the step alone the state.
    cache = jax.tree.leaves(state.cache)
    states = {leaf.shape for leaf in cache if leaf.ndim == 4}
    histories = {leaf.shape for leaf in cache if leaf.ndim == 3}
    taps = {(width, kept + 1) for _, kept, width in histories}

    def fused(calls) -> list:
        return [call for call in calls if all(any(shape in shapes for shape, _ in call[2][0])
                                              for shapes in (states, histories, taps))]

    listed = [[(name, signature) for name, _, signature in each] for each in (token, staged)]
    steps, verifies = fused(token), fused(staged)
    assert steps and len(verifies) == len(steps), listed
    whole = {(rows, block, width) for _, _, width in histories}
    assert all(whole & {shape for shape, _ in call[2][0]} for call in verifies), listed
    # The state and the history after the call's last token alone, written once (`FusedSteps`, row 19341:
    # the state after each token, a leading axis of them, written and one kept).
    assert not any(shape[:1] == (block,) and shape[1:] in states | histories
                   for call in verifies for shape, _ in call[2][1]), listed
    assert staged >= token - collections.Counter({call: token[call] for call in steps}), listed
    # The commit's fold of a row's accepted tokens: a launch a layer, its results the state and the history
    # alone, no output (row 19341's review: the commit replayed every token's conv, update, readout and
    # norm and wrote an output it dropped).
    folds = fused(commit - staged)
    assert folds and all({shape for shape, _ in call[2][1]} <= states | histories for call in folds), [
        signature for _, _, signature in folds]


@pytest.mark.parametrize("layout", ["packed", "gapped"])
def test_a_held_convs_history_after_each_token_is_the_one_its_tokens_up_to_it_leave(layout):
    """A held convolution's history after each token of a staged call (`held_conv1d(each=True)`,
    `stream_histories`) is the history the call's tokens up to it leave (`held_conv1d`'s), read off the
    call's own stream: of a packed call, the token's own document's entries alone; of a call with gaps, its
    real tokens', a padding token's the token's before (row 17421: a second stream, unpacked and padded its
    own way, read them)."""
    from dew.nn.linear import held_conv1d

    rng = np.random.default_rng(17421)
    x = jnp.asarray(rng.standard_normal((2, 5, 3)), jnp.float32)
    held = jnp.asarray(rng.standard_normal((2, 3, 3)), jnp.float32)
    taps = jnp.asarray(rng.standard_normal((3, 4)), jnp.float32)
    valid, segments = {"packed": (None, jnp.asarray([[1, 1, 2, 2, 2], [1, 1, 1, 1, 2]], jnp.int32)),
                       "gapped": (jnp.asarray([[1, 0, 1, 1, 0], [1, 1, 0, 1, 1]], bool), None)}[layout]
    _, each = held_conv1d(x, taps, valid, held, segments=segments, each=True)
    for token in range(x.shape[1]):
        upto = slice(0, token + 1)
        _, history = held_conv1d(x[:, upto], taps, None if valid is None else valid[:, upto], held,
                                 segments=None if segments is None else segments[:, upto])
        np.testing.assert_array_equal(np.asarray(each[token]), np.asarray(history))


def test_a_staged_call_keeps_no_overwrite_of_its_last_token_alone():
    """Under a staged call (a speculative block's one verify, `kv_cache.staged`), a cache leaf written after
    the call's last token alone is refused, since a commit keeping fewer of its tokens would keep the
    rejected ones' write in it: a leaf kept after each token (a leading axis of them, in `STAGED`) and one
    written at its tokens' places behind the row's cursor (`positioned`) are taken (row 17289's review: a
    mixer's rolling state written so was committed as the call left it)."""
    from flax import linen as nn

    from dew.nn.kv_cache import STAGED, Opened, cache_variables, is_staged, kept, staged

    class Rolling(nn.Module):
        written: str

        @nn.compact
        def __call__(self, x):
            held = cache_variables(self, {"state": Opened((x.shape[0],), jnp.float32)})["state"]
            steps = held.value + jnp.cumsum(x, axis=1).T
            every = self.written == "every token" and is_staged()
            kept(held, steps if every else steps[-1], "state", positioned=self.written == "positioned")
            return x

    x = jnp.ones((2, 3), jnp.float32)
    for written in ("every token", "positioned", "after the call"):
        module = Rolling(written)
        cache = module.apply({}, x, mutable=["cache"])[1]
        with staged():
            if written == "after the call":
                with pytest.raises(ValueError):
                    module.apply(cache, x, mutable=["cache", STAGED])
                continue
            _, held = module.apply(cache, x, mutable=["cache", STAGED])
        assert (STAGED in held) == (written == "every token"), (written, held)


def _drawn_away(params):
    """`params` each drawn a little away from its init, where a residual read's gates and a block's output
    projections are zero and its passes would compute alike."""
    leaves, tree = jax.tree.flatten(params)
    return jax.tree.unflatten(tree, [
        leaf + 0.05 * jax.random.normal(key, leaf.shape, leaf.dtype)
        for leaf, key in zip(leaves, jax.random.split(jax.random.key(1), len(leaves)), strict=True)])


def test_an_euler_loops_draft_walks_its_first_passes_short_and_verifies_every_pass():
    """A speculative draft through the first passes of an Euler loop (`Loop.euler`, each pass moving its state
    a share of the loop's steps) runs those passes alone, the short walk it asks for: its step writes the
    more of the cache the more passes it runs and less than a step of every pass, its logits other than
    every pass's, and the blocks it drafts emit the greedy walk each verify of every pass checks (row 17290's
    review: the draft was refused, as a count that would leave the block's output short)."""
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    model = predictor("attention", num_nextn_predict_layers=0, loop=Loop(4, step_norm=False, euler=True))
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = _drawn_away(jax.jit(model.init)(jax.random.key(0), prompts))
    ops = decode_ops(model, params, 0, None)
    state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
    token, active = jnp.asarray([7, 8], jnp.int32), jnp.ones(2, bool)

    def written(after) -> int:
        pairs = zip(jax.tree.leaves(after.cache), jax.tree.leaves(state.cache), strict=True)
        return sum(int(np.sum(np.asarray(new) != np.asarray(old))) for new, old in pairs)

    drafts = [ops.shallow(state, token, active, passes) for passes in (1, 2, 3)]
    full = ops.advance(state, token, active)
    counts = [written(drafted) for drafted, _ in drafts]
    assert 0 < counts[0] < counts[1] < counts[2] < written(full), counts
    assert drafts[1][1].shape == full.logits.shape
    assert not np.array_equal(np.asarray(drafts[1][1]), np.asarray(full.logits))
    speculated = generate(model, params, prompts, 6, key=jax.random.key(0),
                          sampling=Sampling(temperature=0, strategy=Speculative(block=3, draft_passes=2)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens)[:, prompts.shape[1]:],
                                  greedy_walk(model, params, prompts, 6))


def test_a_block_drafting_loops_every_pass_asked_speculates_as_none_asked():
    """A looped decoder drafting its blocks with a Markov block drafter (`MarkovBlockDraft`, whose speculative
    decode records its target's visits) asked for every pass of its loop (`generate`'s `loop_passes`, a
    server's request's) speculates as one asked for none (row 17291's review: every pass asked of
    `generate` was refused as a count skipping them)."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.block_draft import MarkovBlockDraft

    # Two layers looped thrice: six visits, the drafter reading the second and the final states.
    draft = MarkovBlockDraft(layers=1, num_heads=2, num_kv_heads=1, head_dim=16, mlp_features=32,
                             block_size=3, taps=(1, 6), markov_rank=4, rope_theta=10000.0, norm_eps=1e-6)
    model = predictor("attention", num_layers=2, num_nextn_predict_layers=0, loop=Loop(3, step_norm=False),
                      block_draft=draft)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = _drawn_away(jax.jit(model.init)(jax.random.key(0), prompts))
    sampling = Sampling(temperature=0, strategy=Speculative(block=3))
    drawn = [np.asarray(generate(model, params, prompts, 6, key=jax.random.key(0), sampling=sampling,
                                 loop_passes=asked).tokens) for asked in (None, 3, [3, 3])]
    for tokens in drawn[1:]:
        np.testing.assert_array_equal(tokens, drawn[0])
    server = Server.from_task(TextGeneration(model, params, sampling=sampling), slots=2, capacity=16)
    tickets = [server.submit(np.asarray(prompts[0]), 6, key=0, loop_passes=asked) for asked in (None, 3)]
    server.run()
    whole, every = (ticket.result().host().tokens for ticket in tickets)
    np.testing.assert_array_equal(every, whole)


@pytest.mark.parametrize(("taps", "fewest"), [((1, 6), 1), ((3, 6), 2)],
                         ids=["the first pass's second layer", "the second pass's"])
def test_a_block_drafting_loop_speculates_at_fewer_passes_its_taps_reach_as_it_walks(taps, fewest):
    """A looped decoder drafting its blocks with a Markov block drafter, whose taps name its target's visits
    in a forward's order (`MarkovBlockDraft`, two layers looped thrice: six visits), speculates at each count
    of its passes from the fewest whose forward records every tapped visit (`drafted_passes`: the pass a
    tapped looped layer's visit runs in, its final states at every count), a row's own count among them, as
    it walks a token at a time at that count (`generate`'s `loop_passes`, a server's request's), at zero
    temperature its shortened target's walk; a fewer count is refused as it is asked (row 17499: every count
    fewer than the loop's was refused as skipping the visits the drafter reads). A cached forward at traced
    counts checked no fewer than the floor (`CheckedPasses`) records each row's drafter context as one of
    every row at that row's count does; one program traced so refuses a raw count, or one checked at a
    lower floor, where a row's could skip a tapped visit (its review: a row below the floor recorded a
    skipped pass's visit as its own, a raw count trusted as checked)."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.block_draft import CheckedPasses, MarkovBlockDraft
    from dew.sampling import Sample

    draft = MarkovBlockDraft(layers=1, num_heads=2, num_kv_heads=1, head_dim=16, mlp_features=32,
                             block_size=3, taps=taps, markov_rank=4, rope_theta=10000.0, norm_eps=1e-6)
    model = predictor("attention", num_layers=2, num_nextn_predict_layers=0, loop=Loop(3, step_norm=False),
                      block_draft=draft)
    assert model.drafted_passes == fewest
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = _drawn_away(jax.jit(model.init)(jax.random.key(0), prompts))

    def recorded(passes) -> jax.Array:
        # The drafter's context a cached forward of the prompts at `passes` records (`draft_context`).
        _, updated = model.apply(params, prompts, decode=True, loop_passes=passes,
                                 mutable=["cache", "prediction_inputs"])
        return model.apply(params, updated["prediction_inputs"], method="draft_context")

    mixed, traced = jnp.asarray([fewest, 3], jnp.int32), jax.jit(recorded)
    held = np.asarray(traced(CheckedPasses(mixed, fewest)))
    # Each row's context as the one program records it for every row at one count, bit for bit: a prompt's at
    # the short count apart from its own at every pass, so each row's is its own count's.
    short, every = (np.asarray(traced(CheckedPasses(jnp.full((2,), count, jnp.int32), fewest)))
                    for count in (fewest, 3))
    assert not any(np.array_equal(short[row], every[row]) for row in range(2))
    np.testing.assert_array_equal(held[0], short[0])
    np.testing.assert_array_equal(held[1], every[1])
    if fewest > 1:
        with pytest.raises(ValueError):
            recorded(fewest - 1)
        # The program the checked counts traced, called again: its floor no proof of these.
        for unchecked in (mixed, CheckedPasses(mixed, fewest - 1)):
            with pytest.raises(ValueError):
                traced(unchecked)
    speculating, walking = (Sampling(temperature=0, strategy=strategy)
                            for strategy in (Speculative(block=3), Sample()))

    def drawn(sampling, asked) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 6, key=jax.random.key(0), sampling=sampling,
                                   loop_passes=asked).tokens)

    for asked in (fewest, [fewest, 3]):
        np.testing.assert_array_equal(drawn(speculating, asked), drawn(walking, asked), err_msg=str(asked))
    if fewest > 1:
        with pytest.raises(ValueError):
            drawn(speculating, fewest - 1)
    server = Server.from_task(TextGeneration(model, params, sampling=speculating), slots=2, capacity=16)
    ticket = server.submit(np.asarray(prompts[0]), 6, key=0, loop_passes=fewest)
    server.run()
    served = ticket.result().host()
    np.testing.assert_array_equal(served.tokens[0, served.prompt_width:],
                                  drawn(walking, fewest)[0, prompts.shape[1]:])
    if fewest > 1:
        with pytest.raises(ValueError):
            server.submit(np.asarray(prompts[0]), 6, key=0, loop_passes=fewest - 1)


def looped_predictor():
    """A tiny decoder of two layers its loop runs three times over (`Loop`, Ouro's whole stack looped), with
    no prediction depth: a loop's own first passes draft for it (`Speculative.draft_passes`)."""
    from dew.nn.backbones.decoder_stack import Loop

    return predictor("attention", num_layers=2, num_nextn_predict_layers=0, loop=Loop(3, step_norm=False))


@pytest.mark.parametrize("passes", [1, 2])
def test_a_loops_first_passes_draft_blocks_that_emit_the_greedy_walk(passes):
    """A looped decoder drafting each block's candidates through its loop's first passes (LoopSpec,
    `Speculative.draft_passes`: the model itself run through them and its head, `DecodeOps.shallow`) and
    verifying them through every pass in one staged call, at zero temperature, emits the greedy walk of
    every pass (row 17290)."""
    model = looped_predictor()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    plan = Speculative(block=3, draft_passes=passes)
    speculated = generate(model, params, prompts, 6, key=jax.random.key(0),
                          sampling=Sampling(temperature=0, strategy=plan))
    np.testing.assert_array_equal(np.asarray(speculated.tokens)[:, prompts.shape[1]:],
                                  greedy_walk(model, params, prompts, 6))


SAMPLED_DRAFT_SEEDS = 8


@attending("reference")
@pytest.mark.parametrize(("passes", "same"), [(3, 3), (2, 1)], ids=["a whole Heun step", "its first stage"])
def test_a_draft_of_a_sampled_loops_first_passes_runs_its_plans_first_evaluations_alone(passes, same):
    """A draft through the first passes of a residual-read loop walking by a sampler of its own (Heun's,
    `Loop.sampler`) runs the first evaluations of the loop's plan alone, each at its own time
    (`_Passes.sampled`), the head reading the walk where they leave it: its logits the loop's uncached
    forward's at the count that walk stands at (check 1, over drawn prompts and tokens, its weights drawn
    away from their init, and no coda, whose cache a prefill writes at every pass), a whole Heun step's at
    its own, a first stage's, which moves no state, the first pass's alone; each later evaluation's cache
    entries as the prefill left them and each earlier one's written, the first stage's among them (row
    17290's review: the draft ran every evaluation of the plan, writing every later pass's cache, at the
    cost of the whole model; and a first stage's raw output reached the layers after the block)."""
    from reference_error import as_given, assert_as_exact, widened

    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.backbones.layer_names import group_layers
    from dew.nn.inputs import ModelInputs
    from dew.nn.pass_rules import ResidualReads, TimeReads
    from dew.sampling.text import decode_ops, prefill_state

    loop = Loop(5, layers=(1, 4), step_norm=False, sampler="heun", rule=ResidualReads(1, TimeReads(3)))
    model = predictor("attention", num_layers=4, num_nextn_predict_layers=0, loop=loop)
    params = jax.jit(model.init)(jax.random.key(0), jnp.ones((2, 3), jnp.int32))
    # Every weight drawn away from its init (the reads' gates zero there), so each evaluation's read of the
    # walk moves what it computes.
    params = _drawn_away(params)

    @jax.jit
    def drafted(prompts, token):
        ops = decode_ops(model, params, 0, None)
        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        return state, *ops.shallow(state, token, jnp.ones(token.shape[0], bool), passes)

    def forward(model, params):
        return lambda prompts, token: np.asarray(model.apply(
            params, jnp.concatenate([jnp.asarray(prompts), jnp.asarray(token)[:, None]], axis=1),
            loop_passes=same)[:, -1])

    with jax.enable_x64(new_val=True):
        wide = forward(model.clone(dtype=jnp.float64), widened(params))

    @as_given
    def truth(prompts, token):
        with jax.enable_x64(new_val=True):
            return wide(prompts, token)

    def draw(seed):
        rng = np.random.default_rng([0x1729, seed])
        return (rng.integers(1, model.vocab_size, (2, 3)).astype(np.int32),
                rng.integers(1, model.vocab_size, (2,)).astype(np.int32))

    assert_as_exact(as_given(lambda prompts, token: np.asarray(drafted(prompts, token)[2])),
                    as_given(forward(model, params)), draw, f"a Heun loop's draft through {passes} passes",
                    seeds=SAMPLED_DRAFT_SEEDS, truth_fn=truth)

    def by_layer(cache) -> dict[int, list[np.ndarray]]:
        # Each layer's entries, a run's (`layers_4_7`) cut from its stack, whose leading axis its layers are.
        held: dict[int, list[np.ndarray]] = {}
        for name, entry in cache.items():
            layers = group_layers(name) or ()
            for leaf in jax.tree.leaves(entry):
                for place, index in enumerate(layers):
                    held.setdefault(index, []).append(np.asarray(leaf[place] if len(layers) > 1 else leaf))
        return held

    before, after = (by_layer(each.cache) for each in drafted(*draw(0))[:2])
    # The block's later evaluations' layers after the trunk's four, three an evaluation: those the draft runs,
    # and the plan's rest, which it does not reach.
    ran, beyond = range(4, 4 + 3 * (passes - 1)), range(4 + 3 * (passes - 1), 4 + 3 * (loop.steps - 1))
    assert set(ran) | set(beyond) <= set(before)
    for index in ran:
        assert any(not np.array_equal(new, old) for new, old in zip(after[index], before[index], strict=True))
    for index in beyond:
        assert all(np.array_equal(new, old) for new, old in zip(after[index], before[index], strict=True))


def test_a_draft_of_a_loops_first_passes_writes_their_caches_alone():
    """A draft's step through a loop's first passes (`DecodeOps.shallow`) hands back the cache tree of every
    pass as the decode keeps it, each leaf of its shape, having written the more of it the more passes it
    runs and less than a step of every pass: no later pass's cache read or written; one of every pass, a
    model that loops none, and no pass at all are refused (row 17290)."""
    from dew.nn.inputs import ModelInputs
    from dew.sampling.text import decode_ops, prefill_state

    model = looped_predictor()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)
    ops = decode_ops(model, params, 0, None)
    state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
    token, active = jnp.asarray([7, 8], jnp.int32), jnp.ones(2, bool)

    def written(after) -> int:
        assert jax.tree.structure(after.cache) == jax.tree.structure(state.cache)
        pairs = list(zip(jax.tree.leaves(after.cache), jax.tree.leaves(state.cache), strict=True))
        assert all(new.shape == old.shape for new, old in pairs)
        return sum(int(np.sum(np.asarray(new) != np.asarray(old))) for new, old in pairs)

    drafted = [written(ops.shallow(state, token, active, passes)[0]) for passes in (1, 2)]
    assert 0 < drafted[0] < drafted[1] < written(ops.advance(state, token, active))
    with pytest.raises(ValueError):
        ops.shallow(state, token, active, 3)
    with pytest.raises(ValueError):
        Speculative(block=3, draft_passes=0)
    plain = predictor("attention", num_nextn_predict_layers=0)
    with pytest.raises(ValueError):
        generate(plain, jax.jit(plain.init)(jax.random.key(0), prompts), prompts, 4, key=jax.random.key(0),
                 sampling=Sampling(temperature=0, strategy=Speculative(block=3, draft_passes=1)))


def test_a_head_wider_than_the_vocabulary_holds_every_token_then_none():
    """A head asking for more tokens than the vocabulary holds (`Sampling(head=...)` past a small
    vocabulary) records every token, likeliest first, then -1 and -inf (`strategies.Head.of`; row 17549: its
    top-k asked for more entries than the scores hold, and its trace failed)."""
    from dew.sampling.strategies import Head

    scores = jnp.log(jnp.asarray([[0.2, 0.5, 0.3]], jnp.float32))
    head = jax.jit(Head.of, static_argnums=1)(scores, 5)
    np.testing.assert_array_equal(np.asarray(head.ids), [[1, 2, 0, -1, -1]])
    log_probs = np.asarray(head.log_probs)
    assert np.isfinite(log_probs[0, :3]).all() and np.isneginf(log_probs[0, 3:]).all(), log_probs


def test_a_draws_head_is_its_distributions_likeliest_tokens_whichever_strategy_draws():
    """A policy asking for a head (`Sampling.head`) records at each drawn slot the likeliest tokens of the
    distribution that drew it and their log-probabilities (`strategies.Head`), -1 and -inf past those it
    gives mass and at every slot past a row's draws: at zero temperature its one drawn token at zero, a
    speculative walk's as the plain walk's; under a top-k of three, the three it keeps, the drawn token among
    them (row 17291: score centering reads a sampler's head)."""
    model = predictor("attention")
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompts)

    def drawn(**options):
        sampling = Sampling(head=4, **options)
        drew = generate(model, params, prompts, 6, key=jax.random.key(1), sampling=sampling)
        tokens, lengths = np.asarray(drew.tokens)[:, prompts.shape[1]:], np.asarray(drew.lengths)
        valid = np.arange(tokens.shape[1]) < lengths[:, None]
        return tokens, valid, np.asarray(drew.head_ids), np.asarray(drew.head_log_probs)

    tokens, valid, ids, log_probs = drawn(temperature=0.0)
    np.testing.assert_array_equal(ids[..., 0], np.where(valid, tokens, -1))
    np.testing.assert_array_equal(log_probs[..., 0], np.where(valid, 0.0, -np.inf))
    assert (ids[..., 1:] == -1).all() and np.isneginf(log_probs[..., 1:]).all()
    for plain, speculated in zip((ids, log_probs), drawn(temperature=0.0, strategy=Speculative(block=2))[2:],
                                 strict=True):
        np.testing.assert_array_equal(speculated, plain)
    tokens, valid, ids, log_probs = drawn(temperature=1.0, top_k=3)
    assert ((ids[..., :3] >= 0) == valid[..., None]).all() and (ids[..., 3] == -1).all(), ids
    assert (np.any(ids == tokens[..., None], axis=-1) == valid).all()
    assert (np.diff(log_probs[..., :3], axis=-1)[valid] <= 0).all(), log_probs
