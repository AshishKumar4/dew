"""Speculative decoding: the emitted law, and the cache the block leaves behind.

The law is checked on a real model's own draws: a block's tokens, whatever its
draft proposed, are drawn as the target alone draws them, the acceptance, the
residual after a rejection and the bonus together, held to the target's own
chances by the sampling gate (tests/sampling_gate.py). The cache is checked
against greedy sampling on real models: with a zero temperature the target's
point mass wins every rejection, so a block has to emit exactly the greedy
walk, which it can only do if the state it replays after a rejection is the
state the accepted prefix would have left.
"""


import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending, decoder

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
    walk (`greedy_walk`). A row whose candidates would cross keeps none and walks its block's one token
    (`strategies.block_step`), crossing in the replay of what the block emits; a prompt that starts so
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


def pair_law(model):
    """A prompt of three tokens, `model`'s parameters drawn over it, and the chance of each pair of the
    two tokens after it (`[V * V]`, the first's id times V plus the second's) at `LAW_TEMPERATURE`, from
    the model's float64 run: the law a speculative strategy's first two draws are held to."""
    from reference_error import widened

    prompt = jnp.asarray([[1, 2, 3]], jnp.int32)
    params = jax.jit(model.init)(jax.random.key(0), prompt)
    vocab = model.vocab_size
    with jax.enable_x64(new_val=True):
        wide, wide_params = model.clone(dtype=jnp.float64), widened(params)
        first = jax.nn.softmax(wide.apply(wide_params, prompt)[0, -1] / LAW_TEMPERATURE)
        pairs = jnp.concatenate([jnp.broadcast_to(prompt, (vocab, 3)), jnp.arange(vocab)[:, None]], axis=1)
        second = jax.nn.softmax(wide.apply(wide_params, pairs)[:, -1] / LAW_TEMPERATURE, axis=-1)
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
