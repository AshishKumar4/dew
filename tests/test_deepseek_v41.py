"""DeepSeek-V4.1-Flash against the release's own inference code.

deepseek-v41-tiny comes from tools/deepseek_v41_reference.py: the release's inference/model.py at dba1be0a
(DeepSeek-V4.1-Flash) run in fp32 over the torch stand-ins for its kernels. kernels.npz holds the release's
own tilelang kernels' outputs (`--kernels`, on a GPU), which Dew's quantizers and the stand-ins are held to
bit for bit on bf16 input.

tests/test_deepseek_v41_recorded.py holds Dew to the release's recorded runs (recording.npz).

reference.npz and reference_f64.npz hold one seed's run and its float64 run, which the comparisons by
`rounding` still read.
"""

import functools
import json

import deepseek_v41_support
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from deepseek_v41_support import TINY
from model_support import attending, decode_through, float64_twin
from quantized_basis import dequantized_in_own_basis
from reference_error import as_given, assert_as_exact, dew_path, distance, widened

from dew.nn.deepseek_v4 import DRAFT_CONTEXT, DeepseekV4Attention, DSparkAttention
from dew.nn.inputs import MixerCall, ModelInputs
from dew.nn.kv_cache import KVCache
from dew.nn.precision import at_least_fp32
from dew.nn.rope import rotary_freqs
from dew.nn.sharding import down_projection
from dew.nn.visibility import visible
from dew.sampling import Sampling, Speculative, generate
from tools.deepseek_v41_numerics import next_token_loss

TRUTH = np.load(TINY / "reference_f64.npz")
source = pytest.fixture(scope="module")(deepseek_v41_support.source)


def rounding(name: str) -> float:
    """The reference's own RMS distance from the float64 truth for `name`:
    the fp32 rounding two runs of one computation may each carry FACTOR
    times of."""
    return distance(np.load(TINY / "vision.npz")[name] if name.startswith("vision_")
                    else np.load(TINY / "reference.npz")[name], TRUTH[name])


QAT_SEEDS = 2
"""The quantization-aware step's draws of ids that check 2 certifies, each certified whole: its every
primitive, executed alone, is within its own operation's contract, so a draw's every element holds. Each
draw a test of its own, where the two took 298 s in one (train 1003, row 7449)."""


@attending("reference")
@pytest.mark.parametrize("seed", range(QAT_SEEDS))
def test_a_quantization_aware_step_is_never_wrong(source, monkeypatch, seed):
    """The tiny's quantization-aware training step, its activations rounding through the release's quantizers
    with the straight-through estimator (`dew.nn.derivatives.straight_through`, docs/design/training.md
    Quantization-aware training): its loss, its gradient in every parameter and its parameters after one SGD
    step, over drawn ids, each primitive within its own operation's contract (check 2,
    `certified.assert_certified`), traced as its users run it, without the suite's wide CPU arithmetic. No
    reference trains the release, which is inference code: the step is held to its own contract, element by
    element."""
    import optax
    from certified import assert_certified

    from dew.nn.precision import WIDE_CPU_ARITHMETIC

    loaded, _, reference = source
    shape = reference["input_ids"].shape
    optimizer = optax.sgd(2.0 ** -4)

    def step(params, ids):
        value, gradient = jax.value_and_grad(next_token_loss(loaded.model, loaded.variables, ids))(params)
        updates, _ = optimizer.update(gradient, optimizer.init(params), params)
        return value, gradient, optax.apply_updates(params, updates)

    def draw(seed):
        vocabulary = json.loads((TINY / "config.json").read_text())["text_config"]["vocab_size"]
        ids = np.random.default_rng([4796, seed]).integers(3, vocabulary - 1, shape)
        return loaded.variables["params"], jnp.asarray(ids, jnp.int32)

    # The program its users run: the suite's wide CPU arithmetic (float64 sums and reductions) is the
    # suite's alone, and check 2 holds float formats of the lane's own.
    monkeypatch.delenv(WIDE_CPU_ARITHMETIC, raising=False)
    assert_certified(step, lambda _: draw(seed), f"a quantization-aware step, draw {seed}", seeds=1)


@pytest.fixture(scope="module")
@attending("reference")
def padded_walk(source):
    """The reference's prompt beside its second row cut by three tokens and padded on the left by them, as
    arrays: `(tokens, valid, alone, steps, walk)`, `alone` the cut row unpadded, `walk` the batch's greedy
    tokens as long as the reference's, decoded once for the cells that read it (`shared_setup`: the
    speculative walk compared against it decoded it again, 183 s in train 1174's CI, row 11721)."""
    loaded, plain, reference = source
    ids, prompt = jnp.asarray(reference["input_ids"]), int(reference["decode_prompt"])
    steps, pad = reference["generated"].shape[1], 3
    alone = ids[1:, :prompt - pad]
    tokens = jnp.stack([ids[0, :prompt], jnp.pad(alone[0], (pad, 0))])
    valid = jnp.arange(prompt)[None] >= jnp.asarray([[0], [pad]])
    walk = generate(plain, loaded.variables, ModelInputs(tokens, {"attention_mask": valid}), steps,
                    key=jax.random.key(1), sampling=Sampling(temperature=0))
    return tokens, valid, alone, steps, walk.tokens


@attending("reference")
@pytest.mark.shared_setup("padded_walk")
def test_speculative_decoding_drafts_with_dspark_and_emits_the_greedy_walk(source, padded_walk):
    """At zero temperature every rejected draft is replaced by the target's
    own token, so Speculative decoding with DSpark's blocks emits the greedy
    walk (`padded_walk`'s), a left-padded row included."""
    loaded, plain, _ = source
    tokens, valid, _, steps, walk = padded_walk
    speculated = generate(plain, loaded.variables, ModelInputs(tokens, {"attention_mask": valid}), steps,
                          key=jax.random.key(1), sampling=Sampling(temperature=0,
                                                                   strategy=Speculative(block=3)))
    np.testing.assert_array_equal(np.asarray(speculated.tokens), np.asarray(walk))
    np.testing.assert_array_equal(np.asarray(speculated.lengths), steps)


DRAFT_SEEDS = 8
"""The cached draft's declared check-1 seeds against the uncached one, sized by `seeds_for` on armada."""


@attending("reference")
def test_the_decode_ops_draft_what_dspark_drafts_over_the_history(source):
    """After a prefill and a verified stretch whose rows keep different
    counts, the block the decode ops draft is the one the drafter drafts
    uncached over each row's real history: the prompt's and the stretch's
    context reach its windows at their own positions. Over drawn rows whose
    drafted tokens clear their greedy choice, and whose trunk's and drafter's
    selections (its indexer top-k, candidate pool and routing) clear theirs,
    by `selection_margins.MARGIN` in the float64 run, so every run chooses
    alike, the cached block's logits are on par with the uncached ones from
    the float64 drafter's (check 1, ledger 2739). Each side is one compiled
    program, where run op by op they took two minutes of the test on armada
    (3820); the float64 run that clears a draw is its truth, one program, not
    a float32 one to clear it beside a float64 one to judge it (ledger 4374)."""
    import selection_margins
    from arm_arithmetic import Truth, widened

    from dew.sampling.text import decode_ops, prefill_state

    loaded, plain, reference = source
    shape, prompt = reference["input_ids"].shape, int(reference["decode_prompt"])
    counts = (3, 1)
    kept = jnp.asarray(counts)

    def drafted(variables, ids):
        drawn = ids[:, prompt + 3]
        ops = decode_ops(plain, variables, 0, 0)
        assert ops.record is not None and ops.draft is not None and ops.verify is not None
        state, _ = prefill_state(plain, variables, ModelInputs(ids[:, :prompt]), ops)
        keep = jnp.arange(3)[None, :] < kept[:, None]
        state, _, context = ops.verify(state, ids[:, prompt:prompt + 3], keep)
        assert context is not None
        state = ops.record(state, context, keep)
        scored = []

        def choose(index, logits):
            scored.append(logits)
            return jnp.argmax(logits, axis=-1)

        ops.draft(state, drawn, choose)
        return jnp.stack(scored, 1)

    def histories(ids):
        """Each row's real history and the token its draft starts from."""
        return [(ids[row:row + 1, :prompt + counts[row]], ids[row:row + 1, prompt + 3])
                for row in range(ids.shape[0])]

    def uncached(model, apply=None):
        """The drafter's block over each row's real history, uncached; by `apply`, `model.apply` or a
        capture of it (`selection_margins.capturing`), with what each call captured."""
        apply = apply or model.apply

        def drafted_alone(variables, ids):
            rows, captured = [], []
            for history, token in histories(ids):
                _, trunk = apply(variables, history, mutable=["prediction_inputs"])
                whole = model.apply(variables, trunk["prediction_inputs"], method="draft_context")
                block, drafter = apply(variables, whole, token, method=lambda module, whole, token: (
                    module.draft(whole, token, decode=False)), mutable=[])
                rows.append(block[1][0])
                captured += [trunk, drafter]
            return jnp.stack(rows), captured
        return drafted_alone

    def logits(drafted_alone):
        return lambda variables, ids: drafted_alone(variables, ids)[0]

    # One float64 program for the uncached block and every selection it makes, the trunk's and the
    # drafter's, as the gate runs a truth (`Truth`): a draw's selections clear in it, and the block it
    # computes is the draw's truth.
    wide = float64_twin(plain)
    selecting = Truth(uncached(wide, functools.partial(selection_margins.capturing, wide)))
    truths: dict[bytes, jax.Array] = {}

    def clears(inputs):
        with jax.enable_x64(new_val=True):
            block, captured = selecting(*widened(inputs))
        truths[np.asarray(inputs[1]).tobytes()] = block
        smallest = float(np.min(selection_margins.top_margin(np.asarray(block), 1)))
        for selections in captured:
            smallest = min(smallest, selection_margins.margin(loaded.model_config, selections,
                                                              "dspark draft"))
        return smallest > selection_margins.MARGIN

    variables = jax.tree.map(jnp.asarray, loaded.variables)

    def draw(seed):
        ids = np.random.default_rng([0x2739, seed]).integers(0, plain.vocab_size, shape).astype(np.int32)
        return variables, jnp.asarray(ids)

    @as_given
    def truth(variables, ids):
        """The float64 block the draw cleared over (`clears`)."""
        return truths[np.asarray(ids).tobytes()]

    assert_as_exact(drafted, dew_path(logits(uncached(plain))), selection_margins.clearing(draw, clears),
                    "dspark draft", seeds=DRAFT_SEEDS, truth_fn=truth)


@attending("reference")
@pytest.mark.parametrize("quantized", [None, "int8", "float8_e4m3fn"])
def test_a_paged_window_cache_decodes_what_the_compact_cache_decodes(source, quantized):
    """The tiny V4.1 checkpoint's window cache takes the decoder's layout: paged, it draws the compact
    cache's greedy tokens at the same format, full precision and quantized, its compressors' entries,
    buffers and index keys kept compact beside it."""
    loaded, plain, reference = source
    prompts = jnp.asarray(reference["input_ids"])[:, :7]

    def decoded(layout: KVCache) -> np.ndarray:
        return np.asarray(generate(plain.with_kv_cache(layout), loaded.variables, prompts, 9,
                                   key=jax.random.key(1), sampling=Sampling(temperature=0)).tokens)

    np.testing.assert_array_equal(decoded(KVCache(quantized=quantized, page_size=4)),
                                  decoded(KVCache(quantized=quantized)))


@attending("reference")
@pytest.mark.parametrize("quantized", [None, "int8", "float8_e4m3fn"])
def test_a_paged_drafting_cache_drafts_what_the_compact_cache_drafts(source, quantized):
    """The DSpark drafter's window cache takes the decoder's layout: after a prefill and a verified
    stretch recorded into it, a paged cache drafts the compact cache's logits at the same format, bit
    for bit, both drafted in one program, its context written as the stage's keys and values and read
    back in their basis. Op by op the two drafts took 110 s of the test (ledger 3903)."""
    from dew.sampling.text import decode_ops, prefill_state

    loaded, plain, reference = source
    ids, prompt = jnp.asarray(reference["input_ids"]), int(reference["decode_prompt"])

    def drafted(layout: KVCache, variables, ids):
        model = plain.with_kv_cache(layout)
        ops = decode_ops(model, variables, 0, 0)
        state, _ = prefill_state(model, variables, ModelInputs(ids[:, :prompt]), ops)
        keep = jnp.arange(3)[None, :] < jnp.asarray([3, 1])[:, None]
        state, _, context = ops.verify(state, ids[:, prompt:prompt + 3], keep)
        state = ops.record(state, context, keep)
        scored = []

        def choose(index, logits):
            scored.append(logits)
            return jnp.argmax(logits, axis=-1)

        ops.draft(state, ids[:, prompt + 3], choose)
        return jnp.stack(scored, 1)

    np.testing.assert_array_equal(*jax.jit(lambda variables, ids: [
        drafted(layout, variables, ids)
        for layout in (KVCache(quantized=quantized, page_size=4), KVCache(quantized=quantized))])(
            loaded.variables, ids))


def uncached_window_steps(module, variables, hidden, quantized: str):
    """A sliding V4 layer's per-step outputs over `hidden` with no cache: every position's
    projections computed once, the shared window head dequantized in its own basis as the keys
    and, where a rotated layout keeps it twice, unrotated as the values (a float8 layout stores
    it once, its values its keys), and each step's query attending its window of the slots up
    to its own in a cache-shaped row, so a cached decode is held to a computation that never
    enters the stored basis."""
    def steps(m, x):
        batch, length, _ = x.shape
        capacity = m.max_seq_len
        positions = jnp.broadcast_to(jnp.arange(length)[None], (batch, length))
        cos, sin = rotary_freqs(positions, m.rope_dim, m.rope_theta, rope_scaling=m.rope_scaling,
                                dtype=at_least_fp32(x.dtype))
        place = down_projection(x, m.q_lora_rank + m.head_dim)
        query, _ = m._queries(x, cos, sin, place)
        head = m._window_keys(x, cos, sin, place)
        keys = dequantized_in_own_basis(head, quantized, keys=True)
        values = keys if quantized != "int8" else dequantized_in_own_basis(head, quantized, keys=False)
        slots = jnp.arange(capacity)

        def slotted(values):
            """`values` [B, length, D] in `capacity` slots, zero past them, as an unwritten
            cache slot reads."""
            return jnp.pad(values, ((0, 0), (0, capacity - length), (0, 0)))

        keys, values = slotted(keys), slotted(values)
        outputs = []
        for step in range(length):
            written = (slots <= step)[None, :, None]
            allowed = jnp.broadcast_to(
                ((slots <= step) & (step - slots < m.sliding_window))[None, None], (batch, 1, capacity))
            outputs.append(m._attend(query[:, step:step + 1], jnp.where(written, keys, 0),
                                     jnp.where(written, values, 0), allowed,
                                     cos[:, step:step + 1], sin[:, step:step + 1]))
        return jnp.concatenate(outputs, axis=1)

    return module.apply(variables, hidden, method=lambda m, x: steps(m, x))


WINDOW_CACHE_SEEDS = 8
"""A quantized window cache's decode against the computation in the own basis: one function in two
programs, whose errors from float64 pair draw by draw, resolved at the fewest seeds (`FEWEST_SEEDS`)."""


@pytest.mark.parametrize("quantized", ["int8", "float8_e4m3fn"])
def test_a_quantized_window_cache_decodes_what_dequantizing_in_the_own_basis_computes(quantized):
    """A sliding V4 layer's quantized window cache, its shared head stored as keys and values
    and its keys read back plain, held to no cache at all: each step as the layer computes it
    over the head dequantized in its own basis (`dequantized_in_own_basis`, plain jnp from the
    layout's rule), on par (check 1). Dropping the plain read-back leaves the int8 keys in their
    rotated basis and moves every step off this computation, where a paged-against-compact
    comparison at one format reads them back plain on both arms."""
    module = DeepseekV4Attention(emb_features=32, num_heads=2, head_dim=16, q_lora_rank=8, o_groups=1,
                                 o_lora_rank=8, rope_dim=8, sliding_window=3, max_seq_len=16,
                                 kv_cache=KVCache(quantized=quantized))
    variables = {"params": module.init(jax.random.key(3), jnp.zeros((2, 1, 32)),
                                       MixerCall(decode=True))["params"]}
    wide, held = float64_twin(module), widened(variables)

    def draw(seed):
        return (jax.random.normal(jax.random.key(seed), (2, 6, 32)),)

    # The cached decode and the computation in the own basis are two programs: check 1, from the latter's
    # float64 twin.
    assert_as_exact(lambda hidden: decode_through(module, variables, hidden, prefill=1)[0],
                    dew_path(lambda hidden: uncached_window_steps(module, variables, hidden, quantized)),
                    draw,
                    f"a {quantized} window cache's decode", seeds=WINDOW_CACHE_SEEDS,
                    truth_fn=lambda hidden: uncached_window_steps(wide, held, hidden, quantized))


DRAFTING = DSparkAttention(emb_features=32, num_heads=2, head_dim=16, q_lora_rank=8, o_groups=1,
                           o_lora_rank=8, rope_dim=8, sliding_window=4, max_seq_len=16)
"""A small DSpark stage's attention, its window shorter than the context it drafts after."""


def cached_draft(module, variables, context, block):
    """A DSpark stage's draft of `block` after `context`, cached: the context written by an empty block,
    then the block drafted after it with none."""
    writing = MixerCall(decode=True, kv_store={DRAFT_CONTEXT: context})
    # The call that allocates the cache writes nothing (`cache_positions`), as a decoder's first does.
    state = {**module.init(jax.random.key(0), block, writing), "params": variables["params"]}
    _, written = module.apply(state, block[:, :0], writing, mutable=["cache"])
    return module.apply({**state, "cache": written["cache"]}, block, MixerCall(decode=True))


def uncached_own_basis_draft(module, variables, context, block, quantized: str):
    """The draft as the cached stage computes it, its context's shared head never entering the stored
    basis: the head projected at the context's slots and dequantized in its own basis as the keys and,
    where a rotated layout keeps it twice, unrotated as the values (`dequantized_in_own_basis`), in a
    cache-shaped row, and the block attending its window of them and all of itself."""
    def drafted(m, context, x):
        batch, written = context.shape[:2]
        slots = jnp.broadcast_to(jnp.arange(written)[None], (batch, written))
        freqs = rotary_freqs(slots, m.rope_dim, m.rope_theta, rope_scaling=m.rope_scaling,
                             dtype=at_least_fp32(context.dtype))
        head = m._window_keys(context, *freqs, down_projection(context, m.head_dim))
        keys = dequantized_in_own_basis(head, quantized, keys=True)
        values = keys if quantized != "int8" else dequantized_in_own_basis(head, quantized, keys=False)
        padding = ((0, 0), (0, m.max_seq_len - written), (0, 0))
        keys, values = jnp.pad(keys, padding), jnp.pad(values, padding)
        last = jnp.full((batch,), written - 1)
        places = jnp.arange(m.max_seq_len)[None]
        length = x.shape[1]
        positions = last[:, None] + 1 + jnp.arange(length)
        cos, sin = rotary_freqs(positions, m.rope_dim, m.rope_theta, rope_scaling=m.rope_scaling,
                                dtype=at_least_fp32(x.dtype))
        place = down_projection(x, m.q_lora_rank + m.head_dim)
        query, _ = m._queries(x, cos, sin, place)
        window = visible(last[:, None], places, causal=True, window=m.sliding_window)
        allowed = jnp.concatenate([jnp.broadcast_to(window[:, None], (batch, length, m.max_seq_len)),
                                   jnp.ones((batch, length, length), bool)], axis=-1)
        own = m._window_keys(x, cos, sin, place)
        return m._attend(query, jnp.concatenate([keys, own], axis=1),
                         jnp.concatenate([values, own], axis=1), allowed, cos, sin)

    return module.apply(variables, context, block, method=drafted)


@pytest.mark.parametrize("quantized", ["int8", "float8_e4m3fn"])
def test_a_quantized_drafting_cache_drafts_what_dequantizing_in_the_own_basis_computes(quantized):
    """A DSpark stage's quantized window cache, the target's context stored as its shared head and its
    keys read back plain (`held.plain`), held to no cache at all: the block drafted over the context's
    head dequantized in its own basis (`uncached_own_basis_draft`), bit for bit. Dropping the plain
    read-back leaves the int8 keys in their rotated basis and moves the draft off this computation, where
    a paged-against-compact comparison at one format reads them back plain on both arms."""
    module = DRAFTING.clone(kv_cache=KVCache(quantized=quantized))
    context = jax.random.normal(jax.random.key(7), (2, 6, 32))
    block = jax.random.normal(jax.random.key(8), (2, 3, 32))
    variables = {"params": module.init(jax.random.key(3), block,
                                       MixerCall(decode=True, kv_store={DRAFT_CONTEXT: context}))["params"]}
    decoded = jax.jit(lambda variables, context, block: cached_draft(module, variables, context, block))
    own = jax.jit(lambda variables, context, block: uncached_own_basis_draft(
        module, variables, context, block, quantized))
    np.testing.assert_array_equal(np.asarray(decoded(variables, context, block)),
                                  np.asarray(own(variables, context, block)))


