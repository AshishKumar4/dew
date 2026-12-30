"""Speculative decoding: the emitted law, and the cache the block leaves behind.

The law is checked on a real model's own draws: a block's tokens, whatever its draft proposed, are drawn as
the target alone draws them, the acceptance, the residual after a rejection and the bonus together, held to
the target's own chances by the sampling gate (tests/sampling_gate.py). The cache is checked against greedy
sampling: with a zero temperature the target's point mass wins every rejection, so a block has to emit
exactly the greedy walk, which it can only do if the state it keeps after a rejection is the state the
accepted prefix would have left.
"""

import collections
import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn, struct
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from jax.experimental import checkify
from jax.sharding import PartitionSpec
from kernel_compile import Expected, lowered_for
from model_support import attending, decoder, initialized, moved
from reference_error import as_given, assert_as_exact, assert_rows_near, widened
from speculative_support import checked, drawn, longrope_drafter, opened

from dew.nn import programs
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.inputs import CONTEXT, CONTEXT_LENGTHS, ModelInputs
from dew.nn.kernels import generation
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.sampling import Sampling, Speculative, TreeShape, TreeSpeculative, decoding, generate
from dew.sampling.decoding import NoRepeatNGram, StepState, TopK, TopP
from dew.sampling.strategies import DecodeOps, DecoderState, Head, block_step, less
from dew.sampling.text import decode_ops, prefill_state
from dew.telemetry.instrumentation import hlo_instructions

GREEDY = Sampling(temperature=0.0)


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


def tapped(taps: tuple[int, ...]):
    """A looped decoder drafting its blocks with a Markov block drafter, whose `taps` name its target's
    visits in a forward's order: two layers looped thrice, six visits."""
    from dew.nn.block_draft import MarkovBlockDraft

    draft = MarkovBlockDraft(layers=1, num_heads=2, num_kv_heads=1, head_dim=16, mlp_features=32,
                             block_size=3, taps=taps, markov_rank=4, rope_theta=10000.0, norm_eps=1e-6)
    return predictor(num_layers=2, num_nextn_predict_layers=0, loop=Loop(3, step_norm=False),
                     block_draft=draft)


def looping(**loop):
    """A looped decoder that drafts with its own loop's first passes, no depth of its own."""
    return predictor(num_layers=2, num_nextn_predict_layers=0, loop=Loop(**{"steps": 3, "step_norm": False,
                                                                            **loop}))


CROSSING, STARTING = ([[1, 2, 3], [7, 8, 9]], 6), ([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], 2)
"""Two rows' prompts that cross LongRoPE's change past their third token, and two that start at it, each with
its budget."""
BLOCK = Speculative(block=3)
DRAFTING = {
    "longrope": (longrope_predictor, CROSSING, (BLOCK,)),
    "longrope tree": (lambda: longrope_predictor("recurrent"), CROSSING,
                      (TreeSpeculative(TreeShape.widths(2, 1)),)),
    "longrope from the change": (lambda: longrope_predictor("recurrent"), STARTING, (BLOCK,)),
    "longrope block drafter": (longrope_drafter, CROSSING, (BLOCK,)),
    "first passes": (looping, CROSSING, tuple(Speculative(block=3, draft_passes=count) for count in (1, 2))),
    "euler passes": (lambda: looping(steps=4, euler=True), CROSSING, (Speculative(block=3, draft_passes=2),)),
}
"""Each decoder that drafts its own way: its model, two prompts and their budget, and the strategies it drafts
by: depths, a tree and a block drafter across LongRoPE's change of tables, and a loop's first passes."""


@attending("reference")
@pytest.mark.parametrize("kind", DRAFTING)
def test_a_decoder_drafting_its_own_way_emits_its_greedy_walk(kind):
    """At zero temperature a speculative decode fills its budget with the walk drawn a token at a time. A
    LongRoPE crossing rebuilds every cache the decode keeps, a prediction depth's or a block drafter's with
    the trunk's: a row whose candidates would cross feeds its block's first token alone and walks the one
    after it, crossing in the block's one verify, a row whose tree would keeps none of it, and a prompt that
    starts there walks a token a block. A loop's first passes, or an Euler loop's, draft what every pass
    verifies (row 17290)."""
    build, (prompts, steps), strategies = DRAFTING[kind]
    model, prompts = build(), jnp.asarray(prompts, jnp.int32)
    params = moved(initialized(model, prompts), jax.random.key(1), 0.05)

    def draws(**strategy):
        return generate(model, params, prompts, steps, key=jax.random.key(1),
                        sampling=Sampling(temperature=0, **strategy))

    walk = draws().tokens
    for strategy in strategies:
        speculated = draws(strategy=strategy)
        np.testing.assert_array_equal(speculated.tokens, walk)
        np.testing.assert_array_equal(speculated.lengths, steps)


@pytest.mark.parametrize(("taps", "fewest"), [((1, 6), 1), ((3, 6), 2)],
                         ids=["the first pass's second layer", "the second pass's"])
def test_a_block_drafting_loop_speculates_at_each_count_of_passes_its_taps_reach(taps, fewest):
    """A looped decoder whose block drafter reads some of its visits (`tapped`) speculates at each count of
    its passes from the fewest that records them all (`drafted_passes`), a row's own among them, as it walks
    a token at a time at that count, for `generate` and for a server's request; a fewer count is refused as
    it is asked (row 17499), and every pass asked is none asked (row 17291's review). A program traced at
    counts checked no fewer than the floor records each row's drafter context as its own count's, and refuses
    a raw count or one checked at a lower floor, where a row's could skip a tapped visit."""
    from dew.inference import TextGeneration
    from dew.inference.serving import Server
    from dew.nn.block_draft import CheckedPasses

    model, prompts = tapped(taps), jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    assert model.drafted_passes == fewest
    params = moved(initialized(model, prompts), jax.random.key(1), 0.05)
    speculating = Sampling(temperature=0, strategy=BLOCK)

    def draws(sampling, passes) -> np.ndarray:
        return np.asarray(generate(model, params, prompts, 6, key=jax.random.key(0), sampling=sampling,
                                   loop_passes=passes).tokens)[:, 3:]

    for asked in (None, 3, fewest, [fewest, 3]):
        np.testing.assert_array_equal(draws(speculating, asked), draws(GREEDY, asked), err_msg=str(asked))
    server = Server.from_task(TextGeneration(model, params, sampling=speculating), slots=2, capacity=16)
    tickets = [server.submit(np.asarray(prompts[0]), 6, key=0, loop_passes=asked)
               for asked in (None, 3, fewest)]
    server.run()
    for ticket, count in zip(tickets, (3, 3, fewest), strict=True):
        np.testing.assert_array_equal(ticket.result().host().tokens[0, 3:], draws(GREEDY, count)[0])

    @jax.jit
    def recorded(passes) -> jax.Array:
        _, updated = model.apply(params, prompts, decode=True, loop_passes=passes,
                                 mutable=["cache", "prediction_inputs"])
        return model.apply(params, updated["prediction_inputs"], method="draft_context")

    mixed, short, every = (np.asarray(recorded(CheckedPasses(jnp.asarray(counts, jnp.int32), fewest)))
                           for counts in ([fewest, 3], [fewest] * 2, [3, 3]))
    assert not any(np.array_equal(short[row], every[row]) for row in range(2))
    np.testing.assert_array_equal(mixed, np.stack([short[0], every[1]]))
    if fewest > 1:
        counts = jnp.asarray([fewest, 3], jnp.int32)
        for refused in (lambda: draws(speculating, fewest - 1), lambda: recorded(counts),
                        lambda: recorded(CheckedPasses(counts, fewest - 1)),
                        lambda: server.submit(np.asarray(prompts[0]), 6, key=0, loop_passes=fewest - 1)):
            with pytest.raises(ValueError):
                refused()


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


def delta_net(taps: int = 4, heads: int = 4):
    """A gated delta net at a head's widths its fused decode kernel takes, its conv of `taps`."""
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer

    return GatedDeltaNetMixer(linear_num_key_heads=heads // 2, linear_num_value_heads=heads,
                              linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=taps)


@attending("reference")
@pytest.mark.parametrize("kind", ["recurrent", "parallel", "fused", "fused one-tap"])
def test_a_block_keeps_what_its_one_verify_accepts_and_emits_the_greedy_walk(kind):
    """A block feeds each row's pending token and its candidates to the target once and keeps the states
    after the tokens it accepts (`DecodeOps.commit`; row 17289): its depth drafting the greedy walk but
    where a row's pattern puts a token off it (no candidate, every third place, every candidate), so the
    rows keep their own counts of each block, every row emits the greedy walk: a gated delta net's state and
    convolution window, a Mamba-2 branch's beside attention, and a fused token's verify, its state written
    once and its accepted tokens folded at the commit (row 19341), over a conv of four taps or of one, whose
    history is none."""
    from delta_decode_matrix import REFERENCES
    from generation_support import interprets

    fused = kind.startswith("fused")
    if fused and not generation.xla_lowers():
        pytest.skip("it names a kernel in one of XLA's languages, none of which Rime's plugin compiles")
    model = predictor(mixer=delta_net(1 if "one-tap" in kind else 4)) if fused else predictor(kind)
    prompts, steps = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32), 8
    # A fused token is Rime's staged step, at an H100 assumed off a GPU, where its launch lowers to its
    # composite's meaning; the other choices a token reaches at their references, as the decode matrix's.
    with (generation.assumed("sm90" if fused and interprets() else None),
          generation.chosen(**({"delta_decode": "fused", **REFERENCES} if fused else {}))):
        # Moved, so a token hangs on the state and not on the token before it alone.
        params = moved(initialized(model, prompts), jax.random.key(1), 0.3)
        walk = checked(lambda prompts: drawn(model, params, prompts, GREEDY, steps + BLOCK.block))(prompts)
        places = np.arange(walk.shape[1])
        wrong = np.stack([np.zeros(places.shape, bool), places % 3 == 1, np.ones(places.shape, bool)])
        ops, verified = decode_ops(model, params, 0, 1), []

        def counted(*args, **options):
            verified.append(options.get("staging"))
            return ops.verify(*args, **options)

        controlled = controlled_depths(dataclasses.replace(ops, verify=counted), walk, 3, jnp.asarray(wrong))
        policy = Sampling(temperature=0.0, strategy=BLOCK)
        speculated = checked(
            lambda prompts: drawn(model, params, prompts, policy, steps, controlled))(prompts)
        verified.clear()
        jax.eval_shape(checkify.checkify(one_block(model, params, policy, ops=controlled),
                                         errors=checkify.user_checks), prompts)
    np.testing.assert_array_equal(speculated, walk[:, :steps])
    assert verified == [True]


def kimi_delta(taps: int = 4, heads: int = 4):
    """Kimi delta attention at a head's widths Rime's staged step takes, its conv of `taps`."""
    from dew.nn.kda import KimiDeltaAttentionMixer

    return KimiDeltaAttentionMixer(linear_num_heads=heads, linear_head_dim=128, linear_conv_kernel_dim=taps)


def mamba2(taps: int = 4, heads: int = 4):
    """Mamba-2 at a head's widths Rime's staged step takes (its state 128 wide, its values 64), one group of B
    and C, its conv of `taps`."""
    from dew.nn.mixers.mamba2 import Mamba2Mixer

    return Mamba2Mixer(num_heads=heads, head_dim=64, state_size=128, n_groups=1, conv_kernel=taps)


@attending("reference")
@pytest.mark.parametrize("mixer", [delta_net, kimi_delta, mamba2],
                         ids=["gated delta net", "kimi delta attention", "mamba-2"])
def test_a_verify_with_rimes_decode_named_steps_its_tokens_on_rimes_staged_step(mixer):
    """A gated delta net, Kimi delta attention and Mamba-2 decoding with Rime's decode named (`delta_decode`
    'rime', its conv and norm beside the staged step, `linear.SteppedToken`) on an H100: a speculative block's
    one verify steps its tokens in one staged launch a layer over the whole block (not a launch a token, nor
    the chunked op), and so does the commit's fold of the rows keeping a part of them; every row of a block
    decode emits the greedy walk."""
    from dew.nn.kernels.lowered import kernel_launches, reached_calls

    model = predictor(mixer=mixer(4))
    prompts, steps = jnp.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9]], jnp.int32), 8
    rows, block = len(prompts), BLOCK.block

    def committed(params, state, tokens, kept):
        after, *_ = staged_verify(model, params, state, tokens)
        return decode_ops(model, params, 0, None).commit(state, after, kept).cache

    named = {"delta_decode": "rime", "gated_delta_rule": "xla", "ssd": "xla"}
    with generation.assumed("sm90"), generation.chosen(**named):
        params = moved(initialized(model, prompts), jax.random.key(1), 0.3)
        walk = checked(lambda prompts: drawn(model, params, prompts, GREEDY, steps + BLOCK.block))(prompts)
        policy = Sampling(temperature=0.0, strategy=BLOCK)
        speculated = checked(lambda prompts: drawn(model, params, prompts, policy, steps))(prompts)
        state = jax.eval_shape(lambda params: prefill_state(model, params, ModelInputs(prompts),
                                                            decode_ops(model, params, 0, None))[0], params)
        tokens = jnp.zeros((rows, block), jnp.int32)
        verify, commit = (jax.jit(step).trace(params, state, *given).lower(lowering_platforms=("cuda",))
                          for step, given in ((functools.partial(staged_verify, model), (tokens,)),
                                              (committed, (tokens, jnp.ones(rows, jnp.int32)))))
    np.testing.assert_array_equal(speculated, walk[:, :steps])

    def stepping(calls) -> collections.Counter:
        # Each Rime step by its name and the token rows `[rows, tokens]` its queries hold.
        return collections.Counter((call.name, call.operands[0][:2]) for call in calls
                                   if call.kind == "rime" and call.name.startswith("recurrence_step"))

    # One staged launch a layer over the verify's whole block, as often as a run makes them (a loop's trips
    # each: a launch a token loops over the block); the commit's fold one more a layer over the block, the
    # kept tokens alone stepping (each launch the fold's branch may reach, the verify's set apart).
    layers, whole = model.num_layers, ("recurrence_step_staged", (rows, block))
    launched = [(call, times) for call, times in kernel_launches(verify) if stepping([call])]
    assert stepping(call for call, _ in launched) == {whole: len(launched)}, launched
    assert sum(times for _, times in launched) == layers, launched
    folded = stepping(reached_calls(commit)) - stepping(reached_calls(verify))
    assert folded == {whole: layers}, folded


@attending("reference")
def test_a_width_one_verify_with_rimes_decode_named_steps_on_the_step_its_selector_admitted():
    """A staged verify one token wide (`Speculative.schedule` choosing a block of one at two rows) of a gated
    delta net whose fp32 state's values are 512 wide, Rime's decode named on an H100: its token steps on
    Rime's plain step (`rime.recurrence_step`), the form its decode selector admitted
    (`linear._rime_decode_declined`), once a layer, and on no template step (`recurrence.steps`' kernel
    carried into its launch)."""
    from dew.nn.kernels.lowered import kernel_launches
    from dew.nn.mixers.gated_delta_net import GatedDeltaNetMixer

    mixer = GatedDeltaNetMixer(linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=128,
                               linear_value_head_dim=512, linear_conv_kernel_dim=4)
    model, rows = predictor(mixer=mixer), 2
    prompts = jnp.ones((rows, 3), jnp.int32)
    with generation.assumed("sm90"), generation.chosen(delta_decode="rime", gated_delta_rule="xla"):
        params = jax.eval_shape(model.init, jax.random.key(0), prompts)
        state = jax.eval_shape(lambda params: prefill_state(model, params, ModelInputs(prompts),
                                                            decode_ops(model, params, 0, None))[0], params)
        states = {leaf.dtype for leaf in jax.tree.leaves(state.cache) if leaf.ndim == 4}
        assert states == {jnp.dtype("float32")}, states
        lowered = jax.jit(functools.partial(staged_verify, model)).trace(
            params, state, jnp.zeros((rows, 1), jnp.int32)).lower(lowering_platforms=("cuda",))
    steps = [(call.kind, call.name, times) for call, times in kernel_launches(lowered)
             if call.name.startswith("recurrence_step") and call.kind in ("rime", "mosaic_gpu")]
    assert {(kind, name) for kind, name, _ in steps} == {("rime", "recurrence_step")}, steps
    assert sum(times for *_, times in steps) == model.num_layers, steps


@attending("reference")
def test_a_block_across_a_longrope_change_answers_each_token_as_the_walk_does():
    """A stretch verified from before LongRoPE's change to past it answers each of its tokens as the walk a
    token at a time does: the one that reaches the change at the short table over the cache as it stands,
    those past it from the history rebuilt at the long, each token's logits as near the walk's float64 run
    as the walk's own (check 1, over drawn prompts and stretches)."""
    model = longrope_predictor()
    params = initialized(model, jnp.ones((2, 3), jnp.int32))

    def answered(model, params, *, whole: bool):
        def run(prompts, stretch):
            ops = decode_ops(model, params, 0, 1)
            state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
            if whole:
                return ops.verify(state, stretch, jnp.ones(stretch.shape, bool))[1]

            def advanced(state, token):
                state = ops.advance(state, token, jnp.ones(token.shape[0], bool))
                return state, state.logits

            return jnp.moveaxis(jax.lax.scan(advanced, state, stretch.T)[1], 0, 1)

        return as_given(jax.jit(run))

    with jax.enable_x64(new_val=True):
        wide = answered(model.clone(dtype=jnp.float64), widened(params), whole=False)

    @as_given
    def truth(prompts, stretch):
        with jax.enable_x64(new_val=True):
            return wide(prompts, stretch)

    def draw(seed):
        # Five prompt tokens, so the stretch's first reaches the change at the sixth and the rest pass it.
        rng = np.random.default_rng([0x1899, 1, seed])
        return tuple(rng.integers(1, model.vocab_size, (2, width)).astype(np.int32) for width in (5, 3))

    assert_as_exact(answered(model, params, whole=True), answered(model, params, whole=False), draw,
                    "a depth's block across a LongRoPE change", seeds=8, truth_fn=truth)


LAW_ROWS, LAW_SEEDS, LAW_TEMPERATURE = 512, 8, 4.0
"""The law's draws: each seed a call of `LAW_ROWS` copies of one prompt, every row drawn apart, at a
temperature that spreads the tiny decoder's chances over every token, so each pair is drawn often enough
to be counted (`sampling_gate.FEWEST_EXPECTED`)."""


def pair_law(model, top: int | None = None):
    """A prompt of three tokens, `model`'s parameters drawn over it, and the chance of each pair of the
    two tokens after it (`[V * V]`, the first's id times V plus the second's) at `LAW_TEMPERATURE`, from
    the model's float64 run, of its likeliest `top` tokens where given: the law a speculative strategy's
    first two draws are held to."""
    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    params = initialized(model, prompt)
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


@pytest.mark.parametrize("plan, top", [(BLOCK, None), (Speculative(block=4, price=0.1), 5)],
                         ids=["whole", "priced top-k"])
def test_a_blocks_first_two_tokens_are_drawn_as_the_target_draws_them(plan, top):
    """Speculation changes how a token is drawn, never its law: a block's first two tokens, the target's
    own draw and the one its draft proposed after it (accepted at the ratio of the two distributions or
    replaced from their difference), come as the target alone draws them, the pair at the chance the
    target's float64 run gives the first token times the second's given it, over every pair of a 13-token
    vocabulary, or of the likeliest `top` a top-k keeps where a row drafts by its own depth, short of the
    plan's block (the sampling gate). The draft is the model's own depth, untrained, so it proposes off the
    target's law and the acceptance has to undo it."""
    from sampling_gate import assert_draws_as_declared

    model = predictor()
    prompt, params, chances = pair_law(model, top)
    vocab, kept = model.vocab_size, chances > 0
    rows = jnp.broadcast_to(prompt, (LAW_ROWS, 3))

    def counts(seed):
        pairs = np.asarray(generate(model, params, rows, 2, key=jax.random.key(seed), sampling=Sampling(
            temperature=LAW_TEMPERATURE, top_k=top, strategy=plan)).tokens)[:, 3:5]
        found = np.bincount(pairs[:, 0] * vocab + pairs[:, 1], minlength=vocab * vocab)
        assert not found[~kept].any()
        return found[kept]

    assert_draws_as_declared(counts, chances[kept], "a speculative block's first two tokens", seeds=LAW_SEEDS)


def chain_of(top: int, p: float | None):
    """The chain of a top-k and, where given, a top-p after it."""
    return decoding.chain(decoding.components([TopK(top), *([] if p is None else [TopP(p)])]))


def drawing(rows: int) -> StepState:
    """`rows` rows still drawing, none with a token yet."""
    return StepState(jnp.zeros((rows, 1), jnp.int32), jnp.ones((rows, 1), bool), jnp.zeros(rows, jnp.int32),
                     jnp.ones(rows, bool), jax.random.split(jax.random.key(0), rows))


@pytest.mark.parametrize("top, p", [(3, None), (3, 0.7), (1, None), (13, None)])
def test_a_draft_of_a_chains_few_tokens_and_what_a_rejection_draws_make_the_targets_law(top, p):
    """A draft under a top-k proposes among exactly `k` tokens, where the target keeps every one tied at the
    cutoff: taken at the ratio of the two and replaced, where turned down, by the target's less the draft's
    (`strategies.less`), each token comes at the target's own chance (arXiv 2211.17192, algorithm 1), over
    scores most of them tied. A row that turned none down reads the target's own. A draft alike to the
    target leaves nothing of it, or a rounding's sliver of its own tokens, and a row a rounding rejects in
    still holds a distribution over them, the target's own where nothing is left."""
    from dew._distributions import wellformed

    transforms, step, rng = chain_of(top, p), drawing(64), np.random.default_rng(0)
    scores = rng.integers(0, 4, (2, 64, 13)).astype(np.float32) / 2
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
    # No two scores of a row alike, so the target keeps the draft's own tokens and none beside them.
    apart = jnp.asarray(rng.permuted(np.tile(np.arange(13, dtype=np.float32) / 3, (64, 1)), axis=1))
    target, kept = transforms(step, apart), transforms.kept(step, apart)
    alike = kept._replace(scores=jnp.take_along_axis(target, kept.ids, axis=1))
    left = less(target, alike, jnp.ones(64, bool))
    assert jnp.all(wellformed(left)) and not jnp.any(jnp.isfinite(left) & ~jnp.isfinite(target))
    if top == 1:
        np.testing.assert_array_equal(left, target)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("top, p, rows_axis", [(3, 0.7, "Explicit"), (1, None, "Auto"), (60, None, "Auto")])
def test_a_draft_over_a_split_vocabulary_holds_the_tokens_it_holds_off_the_mesh(top, p, rows_axis):
    """A draft under a top-k over logits an Explicit axis splits by vocabulary, the rows' axis Explicit too or
    Auto (row 19575: it held the whole vocabulary there): the tokens and scores it holds off the mesh, scores
    tied across the shards and a `k` wider than one of them among them, and the target less it as it is there
    in the rows that turned a candidate down. No collective is as wide as a shard of a row's vocabulary where
    the draft's tokens are few."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.telemetry import hlo

    width, transforms, step = 104, chain_of(top, p), drawing(8)
    scores = np.random.default_rng(0).integers(0, 9, (2, 8, width)).astype(np.float32) / 2
    rejected = jnp.arange(8) % 3 > 0

    def drafted(target, proposed):
        kept = transforms.kept(step, proposed)
        assert kept is not None and kept.ids.shape == (8, top)
        return kept, less(target, kept, rejected)

    (kept, left) = drafted(*map(jnp.asarray, scores))
    mesh = jax.make_mesh((2, 2), ("data", "tensor"), axis_types=(AxisType[rows_axis], AxisType.Explicit),
                         devices=jax.devices()[:4])
    with jax.set_mesh(mesh):
        split = jax.device_put(list(scores), NamedSharding(mesh, PartitionSpec("data", "tensor")))
        run = jax.jit(drafted)
        compiled, (found, corrected) = run.lower(*split).compile(), run(*split)
    jax.tree.map(np.testing.assert_array_equal, (found.ids, found.scores), (kept.ids, kept.scores))
    laws = [np.asarray(jax.nn.softmax(jnp.asarray(np.asarray(each)))) for each in (corrected, left)]
    assert_rows_near(*laws, "the target less the draft", scaled=1e-6)
    np.testing.assert_array_equal(np.asarray(corrected)[~np.asarray(rejected)], left[~rejected])
    if top < 10:
        widest = [max(shape.dimensions, default=1) for module in hlo.compiled_modules(compiled)
                  for each in hlo.instructions(module) if each.opcode.startswith(("all-gather", "all-reduce"))
                  for shape in (each.proto.shape, *each.proto.shape.tuple_shapes)]
        assert widest and max(widest) < width // 2, widest


def test_a_prediction_depths_final_norm_is_its_own_whatever_the_trunks():
    """A prediction depth norms its output before the shared head as its own setting says (`mtp_final_norm`),
    whatever the trunk's `final_norm`: a trunk with none keeps its depth's norm, and a depth stated normless
    holds none (row 17290's review)."""
    def normed(**fields) -> bool:
        params = jax.eval_shape(predictor(**fields).init, jax.random.key(0), jnp.zeros((1, 4), jnp.int32))
        return "final_norm" in params["params"]["mtp_0"]

    assert normed(final_norm=False) and not normed(mtp_final_norm=False)


def test_a_media_decoder_over_streams_drafts_from_the_streams_its_prediction_depth_reads():
    """A media-reading decoder whose text decoder carries gated residual streams, its prediction depth over
    streams of its own, hands the depth the uncollapsed streams (row 17376: it handed on the collapsed
    states): its init draws the depth over them, its speculative decode emits the greedy walk, and its
    objective trains the depth from the streams its forward sows."""
    from dew.nn.hyper_connections import HyperConnections
    from dew.nn.multimodal import MultimodalTransformer
    from dew.nn.vision import GemmaProjector, SiglipVision
    from dew.objectives.base import Step
    from dew.objectives.lm import LMObjective

    streams = HyperConnections(hc_mult=2, head="gated", hc_lowrank=4)
    text = predictor(hyper_connections=streams, mtp_hyper_connections=streams, pre_norms=False,
                     final_norm=False, mtp_final_norm=False)
    vision = SiglipVision(hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, image_size=8,
                          patch_size=4)
    model = MultimodalTransformer(text, vision, GemmaProjector(text_width=16, patches_per_side=2,
                                                               tokens_per_side=1),
                                  family="gemma3", image_token_id=1)
    prompts = jnp.asarray([[2, 3, 4], [5, 6, 7]], jnp.int32)
    params = initialized(model, prompts)
    walk, speculated = (generate(model, params, prompts, 6, key=jax.random.key(0), sampling=Sampling(
        temperature=0, strategy=strategy)).tokens for strategy in (None, BLOCK))
    np.testing.assert_array_equal(speculated, walk)
    objective = LMObjective(model, prompts.shape[1] - 1, mtp_weight=0.5)
    step = Step(step=jnp.asarray(0), key=jax.random.key(1), ema=None)
    grads = jax.grad(lambda params: objective.scalar_loss(params, {"text": prompts}, step)[0])(params)
    assert all(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(
        grads["params"][model.wraps]["mtp_0"]["hc_head"]))


def test_a_cross_attending_decoder_drafting_with_its_depth_emits_its_greedy_walk():
    """A decoder reading a context through cross-attention and drafting with its prediction depth emits the
    walk it draws a token at a time: its staged verify writes no document counter a continuation of one
    document leaves as it stands (row 17417: the verify wrote it after its last token alone, which a staged
    call refuses)."""
    from dew.nn.cross_attention import CrossAttention

    model = predictor(cross_attention=CrossAttention(layer_ids=(0,), context_length=4, context_features=6))
    # Its blocks' gates away from zero, so the context moves the draws.
    params = moved(initialized(model, jnp.ones((2, 3), jnp.int32)), jax.random.key(1), 0.5)
    context = jnp.asarray(np.random.default_rng(17417).standard_normal((2, 4, 6)), jnp.float32)
    inputs = ModelInputs(jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32), conditioning={
        CONTEXT: context, CONTEXT_LENGTHS: jnp.asarray([4, 2], jnp.int32)})
    walk, speculated = (generate(model, params, inputs, 6, key=jax.random.key(0), sampling=Sampling(
        temperature=0, strategy=strategy)).tokens for strategy in (None, BLOCK))
    np.testing.assert_array_equal(speculated, walk)


def test_a_row_holding_its_pending_token_draws_no_opening_token():
    """A row whose last block left its token pending feeds it as its block's first candidate and draws none
    at the block's opening: under a chain no draw of which repeats a token (`NoRepeatNGram(1)` after
    `TopK(1)`), the opening draw, over a history already holding that token, was left nothing to draw and
    refused, though its draw was discarded (row 17289's review). A decoder whose every layer is silent, its
    stream the token's embedding, and whose head reads each token as the next walks without a repeat, and
    its speculative walk draws its tokens."""
    model = predictor(tie_embeddings=False)
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf if "scale" in jax.tree_util.keystr(path) else jnp.zeros_like(leaf),
        initialized(model, prompts)["params"])
    tokens = jnp.eye(model.vocab_size, model.emb_features)
    params["embed_tokens"]["embedding"] = tokens
    params["lm_head"]["kernel"] = jnp.roll(tokens, 1, axis=0).T
    walk, speculated = (generate(
        model, {"params": params}, prompts, 6, key=jax.random.key(1),
        sampling=Sampling(logits=(TopK(1), NoRepeatNGram(1)), strategy=strategy)).tokens
        for strategy in (None, Speculative(block=2)))
    # Each token's successor, its row's history holding none of them.
    np.testing.assert_array_equal(walk[:, 3:], prompts[:, -1:] + np.arange(1, 7))
    np.testing.assert_array_equal(speculated, walk)


def staged_verify(model, params, state, tokens):
    """`model`'s staged call of `tokens` (a speculative block's one verify) from its decode `state`, every
    token fed."""
    return decode_ops(model, params, 0, None).verify(state, tokens, jnp.ones(tokens.shape, bool),
                                                     rebuilds=False, staging=True)


def one_block(model, params, sampling: Sampling, *, depths=None, ops=None):
    """The first block a speculative decode of `sampling` runs after its prompts, each row drafting as deep
    as `depths` says where given, traced: its tokens `[rows, block + 1]` and which it emitted."""
    def run(prompts):
        plan, (state, step, *rules) = opened(model, params, prompts, sampling, 4, ops)
        if depths is not None:
            state = dataclasses.replace(state, acceptance=jnp.asarray(
                [[0, 0, depth] for depth in depths], jnp.float32))
        block = block_step(state, step, jnp.zeros(len(prompts), bool), plan, *rules, 4)
        return block.tokens, block.kept

    return run


def test_a_row_past_its_own_draft_draws_as_an_active_row_beside_one_that_drafts_deeper():
    """A row that drafts one token, in a block as wide as the row beside it drafts: the token it draws after
    its own is drawn by a chain that sees the row active, as the walk's is (row 19431: it saw the row idle
    past its own draft, so a guided or penalized row drew there by a free row's scores)."""
    @struct.dataclass
    class NextWhereDrawing:
        """The scores of each token's successor in a row still drawing, its own in one that is not."""

        def __call__(self, state, logits):
            return jnp.where(state.active[:, None], jnp.roll(logits, 1, axis=-1), logits)

    model = predictor()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = initialized(model, prompts)
    logits = (NextWhereDrawing(), TopK(1))
    walk = np.asarray(generate(model, params, prompts, 4, key=jax.random.key(1),
                               sampling=Sampling(logits=logits)).tokens)[:, 3:]
    tokens, kept = map(np.asarray, checked(one_block(
        model, params, Sampling(logits=logits, strategy=Speculative(block=3, price=0.5)),
        depths=(1, 3)))(prompts))
    assert kept[0].sum() == 2 and kept[1].sum() >= 2
    for row, own in enumerate(kept):
        np.testing.assert_array_equal(tokens[row][own], walk[row, :own.sum()])


@COMPILES_ON_CPU
@pytest.mark.parametrize("shards", [1, 2])
def test_a_greedy_block_judges_its_verified_logits_where_they_lie(shards):
    """At zero temperature a block of a served batch, 256 rows of 8 candidates over 151,936 tokens, judges
    the target's bf16 logits in the walks of its reductions: compiled for an sm103 it holds no fp32 copy of
    any slot of them, where a point mass a slot and its scores were two at a time, and where two devices split
    the vocabulary none of a row's scores cross between them, only what each device's share comes to."""
    rows, block, vocab = 256, 8, 151936
    chain, finishing, plan = Sampling(temperature=0.0, strategy=Speculative(block=block)).components()

    def judged(opening, verified, drafted):
        def draft(state, token, choose):
            for at in range(block - 1):
                choose(at, drafted)

        ops = DecodeOps(advance=None, reindex=None, draft=draft,
                        verify=lambda state, *fed, **how: (state, verified, None),
                        commit=lambda before, after, kept: after)
        count = jnp.zeros(rows, jnp.int32)
        step = StepState(jnp.zeros((rows, 64), jnp.int32), jnp.zeros((rows, 64), bool), count,
                         jnp.ones(rows, bool), jax.random.split(jax.random.key(0), rows),
                         prompt_width=32, budget=count + 32)
        made = block_step(DecoderState(cache={}, logits=opening), step, jnp.zeros(rows, bool), plan, ops,
                          decoding.chain(chain), decoding.finish(finishing), 32)
        return made.tokens, made.kept, made.raw, made.state.pending

    split = "tensor" if shards > 1 else None
    program = lowered_for(
        checkify.checkify(judged, errors=checkify.user_checks),
        tuple(jax.ShapeDtypeStruct(shape, jnp.bfloat16) for shape in (
            (rows, vocab), (rows, block, vocab), (rows, vocab))), "sm103",
        Expected(axes=(("tensor", shards),), specs=(
            PartitionSpec(None, split), PartitionSpec(None, None, split), PartitionSpec(None, split)),
            launches=frozenset())).compile()
    # One slot in fp32, the draft's own, which its chain reads.
    assert program.memory_analysis().temp_size_in_bytes < 1.5 * 4 * rows * vocab // shards
    crossed = [(op.op, op.shapes) for op in hlo_instructions(program).values()
               if op.op.startswith(("all-", "collective-", "reduce-scatter"))]
    assert bool(crossed) == (shards > 1)
    assert not [each for each in crossed if any(vocab // shards in shape for shape in each[1])], crossed


@pytest.mark.parametrize("top", [None, 5])
def test_a_block_runs_its_chain_once_a_distribution_and_drafts_among_its_few_tokens(top):
    """A speculative block runs its chain once for each distribution it reads: the scores each candidate and
    its last token are judged by, and in the loop that drafts them those each was drafted by, none again for
    the token a rejection draws (row 19437). It draws noise as wide as the vocabulary for the target's first
    token and the one that ends the block, and for each candidate its draft proposes under a top-k over the
    `k` alone."""
    runs, block = [], 4

    @struct.dataclass
    class Counted:
        """Scores as they are, each run counted as it is traced."""

        def __call__(self, state, logits):
            runs.append(logits.shape)
            return logits

    model, prompt = predictor(), jnp.asarray([[1, 2, 3]], jnp.int32)
    params = initialized(model, prompt)
    policy = Sampling(logits=(Counted(),) if top is None else (TopK(top),), strategy=Speculative(block=block))
    traced = jax.make_jaxpr(checkify.checkify(one_block(model, params, policy),
                                              errors=checkify.user_checks))(prompt)
    drew = [out.aval.shape for equation in programs.equations(traced.jaxpr)
            if equation.primitive.name == "random_bits"
            for out in equation.outvars if isinstance(out.aval, ShapedArray)]
    widths = collections.Counter(shape[-1] for shape in drew if shape)
    # The drafts' one loop body beside the verify's slots.
    if top is None:
        assert len(runs) == (block + 1) + 1 and widths[model.vocab_size] == 1 + 2, (runs, widths)
    else:
        assert (widths[model.vocab_size], widths[top]) == (2, 1), widths


@pytest.mark.parametrize("model, plan", [
    (lambda: predictor(), {}), (lambda: predictor(num_nextn_predict_layers=2), {}),
    (lambda: looping(), {"draft_passes": 1})], ids=["a depth", "two depths", "a loop's first pass"])
def test_a_blocks_program_holds_a_draft_step_once_however_many_tokens_it_drafts(model, plan):
    """A block that drafts six tokens holds as many matrix products as one that drafts four: each prediction
    depth's block, or the loop's first passes, one body its drafts share (row 19928: unrolled, a program held
    one for every token a block drafts, more than a scanned stack's own layers)."""
    decoder, prompt = model(), jnp.asarray([[1, 2, 3]], jnp.int32)
    params = initialized(decoder, prompt)

    def products(block: int) -> int:
        policy = Sampling(temperature=0, strategy=Speculative(block=block, **plan))
        traced = jax.make_jaxpr(checkify.checkify(one_block(decoder, params, policy),
                                                  errors=checkify.user_checks))(prompt)
        return sum(each.primitive.name == "dot_general" for each in programs.equations(traced.jaxpr))

    assert products(7) == products(5)


@pytest.mark.parametrize("counts, state, folds", [
    ((0, 2, 1, 3, 1), (0.0, 99.0, 10.0, 99.0, 99.0), [[0, 0, 1, 0, 0]]),
    ((0, 2, 3, 3, 1), (0.0, 99.0, 99.0, 99.0, 99.0), [])], ids=["a part of one row", "no part"])
def test_a_commit_folds_the_rows_that_keep_a_part_of_what_they_fed(counts, state, folds):
    """A commit of a staged call's kept steps (`staged_steps.committed`): a row keeping none of its tokens
    holds what it held, one keeping every token it fed (a budget-limited row's two of three among them) or
    rebuilt (`whole`) what the call left, and the rest their fold, which runs over theirs alone, and not at
    all where no row keeps a part (row 19341's review)."""
    from dew.nn.staged_steps import STEPS, Folding, committed

    ran = []

    @struct.dataclass
    class TenAToken:
        """Kept steps (`staged_steps.FoldsSteps`) whose fold adds ten a kept token to the state it starts
        from, and whose rows fed their `valid` tokens."""

        valid: jax.Array

        @property
        def fed(self) -> jax.Array:
            return jnp.sum(self.valid, axis=-1)

        def folded(self, leaves, kept):
            jax.debug.callback(lambda kept: ran.append(kept.tolist()), kept)
            return (leaves[0] + 10.0 * kept[:, None],)

    valid = jnp.asarray([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1]], bool)
    before, after = ({"layer": {"state": jnp.full((5, 2), value)}} for value in (0.0, 99.0))
    left = committed(before, after, {"layer": {STEPS: Folding(TenAToken(valid), ("state",))}},
                     jnp.asarray(counts), jnp.asarray([False, False, False, False, True]))
    jax.effects_barrier()
    np.testing.assert_array_equal(left["layer"]["state"][:, 0], state)
    assert ran == folds, ran


@pytest.mark.parametrize("named, taps, heads, rows", [
    ("fused", 4, 4, 4), ("fused", 1, 4, 4), (None, 4, 32, 8)],
    ids=["fused", "one tap", "a state past a wave"])
def test_a_staged_verify_and_its_commit_each_step_their_tokens_in_one_launch_a_layer(named, taps, heads,
                                                                                     rows):
    """Each layer verifies the block in a single step and commits just its final state.

    Check the convolution, the per-head gated norm and the remaining per-token kernels.
    The verify may fuse the norm into the same step that reads the recurrent state.
    """
    from dew.nn.kernels.lowered import reached_calls

    # One token fewer than the conv holds, so no operand of the history's stands for the tokens'.
    model, block = decoder().clone(mixer=delta_net(taps, heads), max_seq_len=16), 2
    ids = jnp.ones((rows, 8), jnp.int32)
    params = jax.eval_shape(model.init, jax.random.key(0), ids)
    state = jax.eval_shape(lambda params: prefill_state(model, params, ModelInputs(ids),
                                                        decode_ops(model, params, 0, None))[0], params)

    def decoded(params, state, token):
        return decode_ops(model, params, 0, None).advance(state, token, jnp.ones(rows, bool)).logits

    verified = functools.partial(staged_verify, model)

    def committed(params, state, tokens, kept):
        after, *_ = verified(params, state, tokens)
        return decode_ops(model, params, 0, None).commit(state, after, kept).cache

    def launched(step, *given) -> collections.Counter:
        # Preserve each reachable kernel's operand types and multiplicity.
        with generation.assumed("sm103"), generation.chosen(**({"delta_decode": named} if named else {})):
            lowered = jax.jit(step).trace(params, state, *given).lower(lowering_platforms=("cuda",))
        return collections.Counter((call.name, call.ir, call.signature) for call in reached_calls(lowered)
                                   if call.kind in ("mosaic_gpu", "rime"))

    tokens, kept = jnp.zeros((rows, block), jnp.int32), jnp.ones(rows, jnp.int32)
    token, staged = launched(decoded, tokens[:, 0]), launched(verified, tokens)
    folded = launched(committed, tokens, kept) - staged
    cache = jax.tree.leaves(state.cache)
    states, histories = ({leaf.shape for leaf in cache if leaf.ndim == ndim} for ndim in (4, 3))
    # The conv's taps `[width, taps]`, which a lone token's conv reads in a launch of its own beside its step.
    filters = {(width, held + 1) for _, held, width in histories}
    # A four-tap stage's one launch reads the conv's history and its taps beside the state, and the whole
    # call's tokens `[rows, block, width]`; a one-tap conv's holds no history, its tokens scaled first
    # (`recurrence._one_tap`), its launch reading their queries, keys and values.
    convolved = (histories, filters) if taps > 1 else ()
    streams = {(rows, block, width) for _, _, width in histories}

    def reading(calls, shapes) -> list:
        return [call for call in calls.elements() if any(shape in shapes for shape, _ in call[2][0])]

    def stepping(calls) -> list:
        return reading(calls, states)

    def convolving(calls) -> list:
        # A conv of its own: its taps read apart from the state.
        return [call for call in reading(calls, filters) if call not in reading(calls, states)]

    listed = [[(name, signature) for name, _, signature in calls] for calls in (token, staged, folded)]
    layers = model.num_layers
    assert [len(stepping(calls)) for calls in (staged, folded)] == [layers] * 2, listed
    assert not convolving(staged) and not convolving(folded), listed
    for _, _, (reads, _) in stepping(staged) + stepping(folded):
        assert all({shape for shape, _ in reads} & shapes for shapes in convolved), listed
    assert named is None or len(stepping(token)) == layers, listed
    for _, _, (reads, writes) in stepping(staged):
        read = {shape for shape, _ in reads}
        assert read & streams if taps > 1 else any(shape[:2] == (rows, block) for shape in read), listed
        assert not any(shape[:1] == (block,) and shape[1:] in states | histories
                       for shape, _ in writes), listed
    for _, _, (_, writes) in stepping(folded):
        assert {shape for shape, _ in writes} <= states | histories, listed
    # A single-token decode can run the per-head norm separately. The staged recurrence
    # consumes its gate and scale directly, returning the normed output for the whole block.
    fused = collections.Counter()
    for _, _, (reads, writes) in stepping(staged):
        # recurrence_step_staged takes the epilogue's gate and weight together.
        (shape, dtype), weight = reads[-2:]
        if shape[:3] == (rows, block, heads) and weight[0] == shape[3:]:
            assert (shape, dtype) in writes, listed
            fused[((rows * heads, *shape[3:]), dtype), weight] += 1

    def per_call(call):
        name, ir, (reads, writes) = call

        def tokens_of(arrays):
            return tuple(((rows * block, *shape[1:]) if shape[:1] == (rows,) else shape, dtype)
                         for shape, dtype in arrays)

        return name, ir, (tokens_of(reads), tokens_of(writes))

    others = token - collections.Counter(reading(token, states | histories | filters))
    expected, gates = collections.Counter(), collections.Counter()
    for call in others.elements():
        name, _, (reads, writes) = call
        if name == "row_norm_fwd" and len(reads) == 3 and reads[0][0][:1] == (rows * heads,):
            x, weight, gate = reads
            assert gate == x == writes[0], listed
            gates[gate, weight] += 1
        else:
            expected[per_call(call)] += 1
    assert fused >= gates and staged >= expected, (gates - fused, expected - staged, listed)


@pytest.mark.parametrize("valid, segments", [
    (None, [[1, 1, 2, 2, 2], [1, 1, 1, 1, 2]]), ([[1, 0, 1, 1, 0], [1, 1, 0, 1, 1]], None)],
    ids=["packed", "gapped"])
def test_a_held_convs_history_after_each_token_is_the_one_its_tokens_up_to_it_leave(valid, segments):
    """A held convolution's history after each token of a staged call (`held_conv1d(each=True)`) is the one
    the call's tokens up to it leave: of a packed call, the token's own document's entries alone; of a call
    with gaps, its real tokens', a padding token's the token's before (row 17421)."""
    from dew.nn.linear import held_conv1d

    rng = np.random.default_rng(17421)
    x, held, taps = (jnp.asarray(rng.standard_normal(shape), jnp.float32)
                     for shape in ((2, 5, 3), (2, 3, 3), (3, 1, 4)))
    valid = None if valid is None else jnp.asarray(valid, bool)
    segments = None if segments is None else jnp.asarray(segments, jnp.int32)
    _, each = held_conv1d(x, taps, valid, held, segments=segments, each=True)
    for upto in range(1, x.shape[1] + 1):
        _, history = held_conv1d(x[:, :upto], taps, None if valid is None else valid[:, :upto], held,
                                 segments=None if segments is None else segments[:, :upto])
        np.testing.assert_array_equal(each[upto - 1], history)


@pytest.mark.parametrize("written", ["every token", "positioned", "after the call"])
def test_a_staged_call_keeps_no_overwrite_of_its_last_token_alone(written):
    """Under a staged call a cache leaf written after the call's last token alone is refused, since a commit
    keeping fewer of its tokens would keep the rejected ones' write in it: a leaf kept after each token (a
    leading axis of them, in `STAGED`) and one written at its tokens' places behind the row's cursor
    (`positioned`) are taken (row 17289's review)."""
    from dew.nn.kv_cache import STAGED, Opened, cache_variables, is_staged, kept, staged

    class Rolling(nn.Module):
        @nn.compact
        def __call__(self, x):
            held = cache_variables(self, {"state": Opened((x.shape[0],), jnp.float32)})["state"]
            steps = held.value + jnp.cumsum(x, axis=1).T
            kept(held, steps if written == "every token" and is_staged() else steps[-1], "state",
                 positioned=written == "positioned")
            return x

    x = jnp.ones((2, 3), jnp.float32)
    cache = Rolling().apply({}, x, mutable=["cache"])[1]
    refusal = pytest.raises(ValueError) if written == "after the call" else contextlib.nullcontext()
    with staged(), refusal:
        _, held = Rolling().apply(cache, x, mutable=["cache", STAGED])
        assert (STAGED in held) == (written == "every token"), held


@pytest.mark.parametrize("euler", [False, True], ids=["whole passes", "euler"])
def test_a_draft_through_a_loops_first_passes_writes_the_entries_of_the_passes_it_runs(euler):
    """A draft's step through a loop's first passes (`DecodeOps.shallow`) hands back the cache tree of every
    pass as the decode keeps it, having written the more of it the more passes it runs and less than a step
    of every pass, its logits other than that step's; one of every pass, a plan of none and a model with no
    loop to draft through are refused (row 17290)."""
    model = looping(steps=4, euler=True) if euler else looping()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = moved(initialized(model, prompts), jax.random.key(1), 0.05)
    ops = decode_ops(model, params, 0, None)
    state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
    token, active = jnp.asarray([7, 8], jnp.int32), jnp.ones(2, bool)

    def written(after) -> int:
        return sum(jax.tree.leaves(jax.tree.map(lambda new, old: int(jnp.sum(new != old)), after.cache,
                                                state.cache)))

    drafts = [ops.shallow(state, token, active, count) for count in range(1, model.loop.steps)]
    full = ops.advance(state, token, active)
    counts = [0, *(written(drafted) for drafted, _ in drafts), written(full)]
    assert all(np.diff(counts) > 0), counts
    assert not np.array_equal(drafts[-1][1], full.logits)
    plain, first = predictor(num_nextn_predict_layers=0), Speculative(block=3, draft_passes=1)
    for refused in (lambda: ops.shallow(state, token, active, model.loop.steps),
                    lambda: Speculative(block=3, draft_passes=0),
                    lambda: generate(plain, initialized(plain), prompts, 4, key=jax.random.key(0),
                                     sampling=Sampling(temperature=0, strategy=first))):
        with pytest.raises(ValueError):
            refused()


@attending("reference")
def test_a_draft_of_a_sampled_loops_first_passes_runs_its_plans_first_evaluations_alone():
    """A draft through the first passes of a loop walking by Heun's sampler runs the first evaluations of the
    loop's plan alone, each at its own time: its logits the loop's uncached forward's at the count that walk
    stands at (check 1, over drawn prompts and tokens), a whole Heun step's at three passes, and a first
    stage's, which moves no state, the first pass's alone; each later evaluation's cache entries stay as the
    prefill left them and each earlier one's are written (row 17290's review: the draft ran every evaluation
    of the plan, and a first stage's raw output reached the layers after the block)."""
    from dew.nn.backbones.layer_names import group_layers

    # No coda, whose cache a prefill writes at every pass; the weights away from their init, where the reads'
    # gates are zero and no evaluation's read of the walk moves what it computes.
    loop = Loop(5, layers=(1, 4), step_norm=False, sampler="heun", rule=ResidualReads(1, TimeReads(3)))
    model = predictor(num_layers=4, num_nextn_predict_layers=0, loop=loop)
    params = moved(initialized(model), jax.random.key(1), 0.05)
    stands_at = {3: 3, 2: 1}

    @jax.jit
    def drafted(prompts, token):
        ops = decode_ops(model, params, 0, None)
        state, _ = prefill_state(model, params, ModelInputs(prompts), ops)
        return state.cache, {passes: ops.shallow(state, token, jnp.ones(token.shape[0], bool), passes)
                             for passes in stands_at}

    def forward(model, params):
        def run(prompts, token):
            ids = jnp.concatenate([jnp.asarray(prompts), jnp.asarray(token)[:, None]], axis=1)
            return {str(passes): model.apply(params, ids, loop_passes=same)[:, -1]
                    for passes, same in stands_at.items()}

        return as_given(jax.jit(run))

    with jax.enable_x64(new_val=True):
        wide = forward(model.clone(dtype=jnp.float64), widened(params))

    @as_given
    def truth(prompts, token):
        with jax.enable_x64(new_val=True):
            return wide(prompts, token)

    def draw(seed):
        rng = np.random.default_rng([0x1729, seed])
        return tuple(rng.integers(1, model.vocab_size, shape).astype(np.int32) for shape in ((2, 3), (2,)))

    assert_as_exact(as_given(lambda *given: {str(passes): logits for passes, (_, logits)
                                             in drafted(*given)[1].items()}),
                    forward(model, params), draw, "a Heun loop's draft through its first passes", seeds=8,
                    truth_fn=truth)

    def by_layer(cache) -> dict[int, list[np.ndarray]]:
        # Each layer's entries, a run's (`layers_4_7`) cut from its stack, whose leading axis its layers are.
        held = collections.defaultdict(list)
        for name, entry in cache.items():
            layers = group_layers(name) or ()
            for leaf in jax.tree.leaves(entry):
                for place, index in enumerate(layers):
                    held[index].append(np.asarray(leaf[place] if len(layers) > 1 else leaf))
        return held

    prefilled, drafts = drafted(*draw(0))
    before = by_layer(prefilled)
    for passes, (state, _) in drafts.items():
        after = by_layer(state.cache)
        # The block's later evaluations' layers after the trunk's four, three an evaluation.
        for index in range(4, 4 + 3 * (loop.steps - 1)):
            same = [np.array_equal(new, old) for new, old in zip(after[index], before[index], strict=True)]
            assert not all(same) if index < 4 + 3 * (passes - 1) else all(same), (passes, index)


def test_a_draws_head_is_its_distributions_likeliest_tokens_whichever_strategy_draws():
    """A policy asking for a head (`Sampling.head`) records at each drawn slot the likeliest tokens of the
    distribution that drew it and their log-probabilities, -1 and -inf past those it gives mass and at every
    slot past a row's draws: at zero temperature its one drawn token at zero, a speculative walk's as the
    plain walk's; under a top-k of three, the three it keeps, the drawn token among them (row 17291). A head
    wider than the vocabulary holds every token, then none (row 17549)."""
    model = predictor()
    prompts = jnp.asarray([[1, 2, 3], [4, 5, 6]], jnp.int32)
    params = initialized(model, prompts)

    def heads(**options):
        drew = generate(model, params, prompts, 6, key=jax.random.key(1),
                        sampling=Sampling(head=4, **options))
        tokens = np.asarray(drew.tokens)[:, 3:]
        return (tokens, np.arange(tokens.shape[1]) < np.asarray(drew.lengths)[:, None],
                np.asarray(drew.head_ids), np.asarray(drew.head_log_probs))

    tokens, valid, ids, log_probs = heads(temperature=0.0)
    np.testing.assert_array_equal(ids[..., 0], np.where(valid, tokens, -1))
    np.testing.assert_array_equal(log_probs[..., 0], np.where(valid, 0.0, -np.inf))
    assert (ids[..., 1:] == -1).all() and np.isneginf(log_probs[..., 1:]).all()
    np.testing.assert_equal(heads(temperature=0.0, strategy=Speculative(block=2))[2:], (ids, log_probs))
    tokens, valid, ids, log_probs = heads(temperature=1.0, top_k=3)
    assert ((ids[..., :3] >= 0) == valid[..., None]).all() and (ids[..., 3] == -1).all(), ids
    assert (np.any(ids == tokens[..., None], axis=-1) == valid).all()
    assert (np.diff(log_probs[..., :3], axis=-1)[valid] <= 0).all(), log_probs
    whole = jax.jit(Head.of, static_argnums=1)(jnp.log(jnp.asarray([[0.2, 0.5, 0.3]], jnp.float32)), 5)
    np.testing.assert_array_equal(whole.ids, [[1, 2, 0, -1, -1]])
    assert np.isfinite(whole.log_probs[0, :3]).all() and np.isneginf(whole.log_probs[0, 3:]).all()
